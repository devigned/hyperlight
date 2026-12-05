// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The Hyperlight Authors.

//! KVM entry and interrupt delivery for SMP partitions.

use kvm_bindings::{
    KVM_CAP_SPLIT_IRQCHIP, KVM_MP_STATE_RUNNABLE, kvm_enable_cap, kvm_mp_state,
    kvm_userspace_memory_region,
};
#[cfg(test)]
use kvm_ioctls::VcpuExit;
use kvm_ioctls::{Cap, Kvm, VcpuFd, VmFd};
use parking_lot::Mutex;

use crate::hypervisor::epoch::{Epoch, Worker};
use crate::mem::shared_mem::{HostSharedMemory, SharedMemory};
use crate::{Result, new_error};

mod boot;
mod image;
#[cfg(test)]
mod pt_boot;
#[cfg(test)]
mod stepwait;
pub(crate) use boot::SmpSandbox;

pub(super) struct Partition {
    vm: VmFd,
    #[cfg(test)]
    profile: Option<pt_boot::Backing>,
    #[cfg(test)]
    runtime: Option<crate::mem::shared_mem::GuestSharedMemory>,
    image: Option<image::Backing>,
    initrd: Option<crate::mem::shared_mem::ReadonlySharedMemory>,
    scratch_gpa: u64,
    scratch: HostSharedMemory,
    count: usize,
    kicks: std::sync::Arc<Kicks>,
    epoch: std::sync::Arc<Epoch>,
}

struct Kicks {
    signal: libc::c_int,
    targets: Vec<Mutex<Option<usize>>>,
}

impl Kicks {
    fn require_unblocked(&self) -> Result<()> {
        let mut mask = std::mem::MaybeUninit::uninit();
        // SAFETY: A null set queries this thread's signal mask into valid storage.
        let rc = unsafe {
            libc::pthread_sigmask(libc::SIG_SETMASK, std::ptr::null(), mask.as_mut_ptr())
        };
        if rc != 0 {
            return Err(std::io::Error::from_raw_os_error(rc).into());
        }
        // SAFETY: pthread_sigmask initialized mask and the configured signal is valid.
        if unsafe { libc::sigismember(mask.as_ptr(), self.signal) } != 0 {
            return Err(new_error!("SMP worker blocks its KVM interrupt signal"));
        }
        Ok(())
    }

    fn send(&self, mask: u8) -> Result<()> {
        for (id, slot) in self.targets.iter().enumerate() {
            if mask & (1 << id) == 0 {
                continue;
            }
            let target = slot.lock();
            if let Some(thread) = *target {
                // SAFETY: Registration is removed by this thread before it
                // exits. The guard keeps its pthread ID valid through the call.
                let rc = unsafe { libc::pthread_kill(thread as libc::pthread_t, self.signal) };
                if rc != 0 {
                    return Err(new_error!(
                        "kick vCPU {id}: {}",
                        std::io::Error::from_raw_os_error(rc)
                    ));
                }
            }
        }
        Ok(())
    }
}

struct Registered<'a>(&'a Mutex<Option<usize>>);

impl Drop for Registered<'_> {
    fn drop(&mut self) {
        *self.0.lock() = None;
    }
}

impl Partition {
    fn send_ipi(vm: &VmFd, epoch: &Epoch, count: usize, payload: u32) -> Result<()> {
        let target = payload & 0xffff;
        let vector = payload >> 16;
        if target >= count as u32 || !(32..=255).contains(&vector) {
            return Err(new_error!(
                "invalid physical IPI target {target} or vector {vector}"
            ));
        }
        let delivered = vm
            .signal_msi(kvm_bindings::kvm_msi {
                address_lo: hyperlight_common::layout::XAPIC_BASE_GPA as u32 | (target << 12),
                data: vector,
                ..Default::default()
            })
            .map_err(|e| new_error!("inject physical IPI: {e}"))?;
        if delivered == 0 {
            return Err(new_error!("KVM blocked physical IPI"));
        }
        if target != 0 {
            epoch.wake(target as usize)?;
        }
        Ok(())
    }

    #[cfg(test)]
    fn cancel(&self, deadline: std::time::Instant) -> Result<()> {
        self.epoch
            .cancel_runs(deadline, |mask| self.kicks.send(mask))
    }

    fn new(
        kvm: &Kvm,
        count: usize,
        scratch: HostSharedMemory,
        gpa: u64,
        config: &crate::sandbox::SandboxConfiguration,
    ) -> Result<Self> {
        if !(2..=8).contains(&count) || count > kvm.get_max_vcpus() {
            return Err(new_error!("unsupported KVM vCPU count {count}"));
        }
        // A window pins the entire partition and denies unrestricted host access.
        scratch.with_partition_run(|| ())?;
        let vm = kvm
            .create_vm()
            .map_err(|e| new_error!("create SMP VM: {e}"))?;
        for (cap, name) in [
            (Cap::SplitIrqchip, "SPLIT_IRQCHIP"),
            (Cap::SignalMsi, "SIGNAL_MSI"),
            (Cap::MpState, "MP_STATE"),
            (Cap::ImmediateExit, "IMMEDIATE_EXIT"),
            (Cap::UserMemory, "USER_MEMORY"),
            (Cap::ReadonlyMem, "READONLY_MEM"),
            (Cap::X86MsrFilter, "X86_MSR_FILTER"),
        ] {
            if !kvm.check_extension(cap) {
                return Err(new_error!("missing KVM capability {name}"));
            }
        }
        vm.enable_cap(&kvm_enable_cap {
            cap: KVM_CAP_SPLIT_IRQCHIP,
            args: [24, 0, 0, 0],
            ..Default::default()
        })
        .map_err(|e| new_error!("enable split irqchip: {e}"))?;
        if !config.get_guest_msrs().is_empty() {
            return Err(new_error!("SMP boot does not support custom guest MSRs"));
        }
        vm.set_msr_filter(
            kvm_ioctls::MsrFilterDefaultAction::DENY,
            &[kvm_ioctls::MsrFilterRange {
                flags: kvm_ioctls::MsrFilterRangeFlags::READ,
                base: crate::hypervisor::regs::MSR_TSC_AUX,
                msr_count: 1,
                bitmap: &[1],
            }],
        )
        .map_err(|e| new_error!("configure SMP MSR filter: {e}"))?;
        // Reserve Intel's real-mode TSS and identity page outside the fixture slot.
        vm.set_tss_address(0xfffb_d000)
            .map_err(|e| new_error!("set TSS address: {e}"))?;
        vm.set_identity_map_address(crate::mem::layout::KVM_IDENTITY_MAP_GPA)
            .map_err(|e| new_error!("set identity map address: {e}"))?;
        let slot = kvm_userspace_memory_region {
            slot: 0,
            flags: 0,
            guest_phys_addr: gpa,
            memory_size: scratch.mem_size() as u64,
            userspace_addr: scratch.base_ptr() as u64,
        };
        // SAFETY: Scratch owns the page-aligned guarded mapping. The VM and
        // its private vCPU fds drop before the final scratch window.
        unsafe { vm.set_user_memory_region(slot) }
            .map_err(|e| new_error!("map SMP scratch: {e}"))?;
        crate::signal_handlers::setup_signal_handlers(config)?;
        let epoch = std::sync::Arc::new(Epoch::new(count, &scratch)?);
        Ok(Self {
            epoch,
            vm,
            #[cfg(test)]
            profile: None,
            #[cfg(test)]
            runtime: None,
            image: None,
            initrd: None,
            scratch_gpa: gpa,
            scratch,
            count,
            kicks: std::sync::Arc::new(Kicks {
                signal: libc::SIGRTMIN() + i32::from(config.get_interrupt_vcpu_sigrtmin_offset()),
                targets: (0..count).map(|_| Mutex::new(None)).collect(),
            }),
        })
    }

    fn cpu(&self, id: u8) -> Result<Cpu<'_>> {
        if usize::from(id) >= self.count {
            return Err(new_error!("invalid vCPU id {id}"));
        }
        let fd = self
            .vm
            .create_vcpu(id.into())
            .map_err(|e| new_error!("create vCPU {id}: {e}"))?;
        Ok(self.bind(id, fd))
    }

    fn bind(&self, id: u8, fd: VcpuFd) -> Cpu<'_> {
        Cpu {
            fd,
            scratch: self.scratch.clone(),
            _vm: &self.vm,
            target: &self.kicks.targets[usize::from(id)],
            kicks: &self.kicks,
            epoch: &self.epoch,
            id,
        }
    }
}

struct Cpu<'a> {
    epoch: &'a Epoch,
    id: u8,
    fd: VcpuFd,
    scratch: HostSharedMemory,
    _vm: &'a VmFd,
    target: &'a Mutex<Option<usize>>,
    kicks: &'a Kicks,
}

impl Cpu<'_> {
    fn topology(kvm: &Kvm, id: u32, count: u32) -> Result<kvm_bindings::CpuId> {
        use kvm_bindings::{CpuId, KVM_CPUID_FLAG_SIGNIFCANT_INDEX, kvm_cpuid_entry2};
        let base =
            super::KvmVm::guest_cpuid(kvm).map_err(|e| new_error!("get guest CPUID: {e}"))?;
        let max_leaf = base
            .as_slice()
            .iter()
            .find(|e| e.function == 0)
            .ok_or_else(|| new_error!("missing basic CPUID leaf"))?
            .eax;
        let mut entries = base.as_slice().to_vec();
        entries.retain(|e| !matches!(e.function, 0xb | 0x1f));
        for e in &mut entries {
            match e.function {
                1 => {
                    e.ebx = (e.ebx & 0xffff) | (count << 16) | (id << 24);
                    e.edx |= 1 << 28;
                }
                0x8000_0008 => {
                    e.ecx =
                        (e.ecx & !0xf0ff) | (count - 1) | (count.next_power_of_two().ilog2() << 12)
                }
                0x8000_001e => {
                    e.eax = id;
                    e.ebx = id;
                    e.ecx = 0;
                }
                _ => {}
            }
        }
        for function in [0xb, 0x1f].into_iter().filter(|v| *v <= max_leaf) {
            for (index, shift, n, ty) in [
                (0, 0, 1, 1),
                (1, count.next_power_of_two().ilog2(), count, 2),
                (2, 0, 0, 0),
            ] {
                entries.push(kvm_cpuid_entry2 {
                    function,
                    index,
                    flags: KVM_CPUID_FLAG_SIGNIFCANT_INDEX,
                    eax: shift,
                    ebx: n,
                    ecx: index | (ty << 8),
                    edx: id,
                    ..Default::default()
                });
            }
        }
        CpuId::from_entries(&entries).map_err(|e| new_error!("build SMP CPUID: {e}"))
    }

    fn boot_long_mode(
        &mut self,
        kvm: &Kvm,
        root: u64,
        regs: kvm_bindings::kvm_regs,
        gs_base: u64,
        cpl0_syscall_entry: Option<u64>,
    ) -> Result<()> {
        use kvm_bindings::{Msrs, kvm_msr_entry};
        let id = u32::from(self.id);
        self.fd
            .set_cpuid2(&Self::topology(kvm, id, self.kicks.targets.len() as u32)?)
            .map_err(|e| new_error!("set SMP CPUID: {e}"))?;
        let mut sregs =
            crate::hypervisor::regs::CommonSpecialRegisters::standard_64bit_defaults(root);
        sregs.apic_base =
            hyperlight_common::layout::XAPIC_BASE_GPA | if id == 0 { 0x900 } else { 0x800 };
        sregs.gs.base = gs_base;
        self.fd
            .set_sregs(&(&sregs).into())
            .map_err(|e| new_error!("set SMP special registers: {e}"))?;
        let mut lapic = self
            .fd
            .get_lapic()
            .map_err(|e| new_error!("read LAPIC: {e}"))?;
        for (reg, value) in [
            (0x80, 0u32),
            (0xf0, 0x1ff),
            (0x320, 1 << 16),
            (0x330, 1 << 16),
            (0x340, 1 << 16),
            (0x350, 1 << 16),
            (0x360, 1 << 16),
            (0x370, 1 << 16),
        ] {
            lapic.regs[reg..reg + 4].copy_from_slice(&value.to_le_bytes().map(|b| b as i8));
        }
        self.fd
            .set_lapic(&lapic)
            .map_err(|e| new_error!("install LAPIC: {e}"))?;
        let msrs = Msrs::from_entries(&[kvm_msr_entry {
            index: crate::hypervisor::regs::MSR_TSC_AUX,
            data: id.into(),
            ..Default::default()
        }])
        .map_err(|e| new_error!("build TSC_AUX: {e}"))?;
        if self
            .fd
            .set_msrs(&msrs)
            .map_err(|e| new_error!("set TSC_AUX: {e}"))?
            != 1
        {
            return Err(new_error!("KVM did not set TSC_AUX for vCPU {id}"));
        }
        self.fd
            .set_regs(&regs)
            .map_err(|e| new_error!("set SMP registers: {e}"))?;
        if let Some(entry) = cpl0_syscall_entry {
            use crate::hypervisor::regs::{MSR_LSTAR, MSR_SFMASK, MSR_STAR};
            // Kernel CS 0x08, SS 0x10. The CPL0 ABI returns with a near jump.
            let star = (8 << 48) | (8 << 32);
            // Mask TF, IF, DF, NT and AC before touching the thread stack.
            let mask = (1 << 8) | (1 << 9) | (1 << 10) | (1 << 14) | (1 << 18);
            let entries =
                [(MSR_STAR, star), (MSR_LSTAR, entry), (MSR_SFMASK, mask)].map(|(index, data)| {
                    kvm_msr_entry {
                        index,
                        data,
                        ..Default::default()
                    }
                });
            let msrs = Msrs::from_entries(&entries)
                .map_err(|e| new_error!("build CPL0 syscall MSRs: {e}"))?;
            if self
                .fd
                .set_msrs(&msrs)
                .map_err(|e| new_error!("set CPL0 syscall MSRs: {e}"))?
                != entries.len()
            {
                return Err(new_error!("incomplete CPL0 syscall MSRs for vCPU {id}"));
            }
        }
        self.runnable()
    }

    /// Retry an interrupted entry through the admission gate. Never replay a
    /// queue transaction: acquire the copy permit before advancing any cursor.
    #[cfg(test)]
    fn run_notification(
        &mut self,
        worker: &mut Worker<'_, crate::mem::virtq::G2hConsumer>,
        registry: &crate::sandbox::host_funcs::FunctionRegistry,
        dims: hyperlight_common::layout::QueueDims,
        copy_timeout: std::time::Duration,
    ) -> Result<()> {
        let kicks = self.kicks;
        let epoch = self.epoch;
        loop {
            let result = self.cycle(worker, |exit, queue| {
                if !matches!(exit, VcpuExit::IoOut(port, data) if port == hyperlight_common::outb::OutBAction::VirtqNotify as u16 && data == [0; 4]) {
                    return Err(new_error!("expected G2H queue notification"));
                }
                crate::sandbox::outb::handle_g2h(queue, dims, registry, || {
                    epoch.pause_for_copy(std::time::Instant::now() + copy_timeout, |mask| kicks.send(mask))
                        .map_err(|e| crate::sandbox::outb::HandleOutbError::ReadHostFunctionCall(e.to_string()))
                }).map_err(|e| new_error!("G2H notification: {e}"))
            });
            if !matches!(&result, Err(crate::HyperlightError::VmmSysError(e)) if e.errno() == libc::EINTR)
            {
                return result;
            }
        }
    }

    /// Complete a pending `KVM_EXIT_IO` without executing the following
    /// instruction. Only after this entry may the host install a resume RIP.
    fn retire_io<L>(&mut self, worker: &mut Worker<'_, L>) -> Result<()> {
        worker.check_cpu(self.epoch, self.id.into())?;
        worker.cycle(
            || {
                self.scratch.with_partition_run(|| {
                    self.fd.set_kvm_immediate_exit(1);
                    let result = match self.fd.run() {
                        Err(e) if e.errno() == libc::EINTR => Ok(()),
                        Err(e) => Err(new_error!("retire KVM I/O: {e}")),
                        Ok(exit) => Err(new_error!("unexpected exit retiring KVM I/O: {exit:?}")),
                    };
                    self.fd.set_kvm_immediate_exit(0);
                    result
                })
            },
            |result, _| result?,
        )?
    }

    fn runnable(&self) -> Result<()> {
        self.fd
            .set_mp_state(kvm_mp_state {
                mp_state: KVM_MP_STATE_RUNNABLE,
            })
            .map_err(|e| new_error!("set runnable MP state: {e}"))
    }

    #[cfg(test)]
    fn cycle<L, T>(
        &mut self,
        worker: &mut Worker<'_, L>,
        handle: impl FnOnce(VcpuExit<'_>, &mut L) -> Result<T>,
    ) -> Result<T> {
        worker.check_cpu(self.epoch, self.id.into())?;
        worker.cycle(
            || {
                self.scratch.with_partition_run(|| {
                    // SAFETY: pthread_self identifies this worker for the duration of KVM_RUN.
                    *self.target.lock() = Some(unsafe { libc::pthread_self() } as usize);
                    let _registered = Registered(self.target);
                    self.fd.run()
                })
            },
            |exit, lease| handle(exit?.map_err(crate::HyperlightError::VmmSysError)?, lease),
        )?
    }
}

#[cfg(test)]
mod tests {
    use kvm_bindings::kvm_regs;

    use super::*;
    use crate::hypervisor::epoch::ParkExit;
    use crate::mem::shared_mem::ExclusiveSharedMemory;

    /// Compile the SMP test guest with extra sources and compiler arguments.
    /// Returns the ELF and its `step` call.
    pub(super) fn smp_fixture(
        extra: &[(&str, &str)],
        args: &[String],
    ) -> (
        Vec<u8>,
        hyperlight_common::flatbuffer_wrappers::function_call::FunctionCall,
    ) {
        use hyperlight_common::flatbuffer_wrappers::function_call::{
            FunctionCall, FunctionCallType,
        };
        use hyperlight_common::flatbuffer_wrappers::function_types::{
            FunctionCallResult, ParameterValue, ReturnType, ReturnValue,
        };
        use hyperlight_common::transport::{EncodedMessage, ExternalValues, MsgKind};

        let dir = tempfile::tempdir().unwrap();
        for (name, text) in extra {
            std::fs::write(dir.path().join(name), text).unwrap();
        }
        let path = dir.path().join("boot");
        let source = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../tests/smp_guest");
        let mut buf = Vec::new();
        let mut ext = ExternalValues::new();
        let call = FunctionCall::new(
            "echo".into(),
            Some(vec![ParameterValue::UInt(7)]),
            FunctionCallType::Host,
            ReturnType::UInt,
        );
        let ctrl = call.encode(&mut buf, &mut ext).unwrap();
        let request = EncodedMessage::new(MsgKind::Request, 1, ctrl, ext).unwrap();
        std::fs::write(
            dir.path().join("request.bin"),
            request.chunks().flatten().copied().collect::<Vec<_>>(),
        )
        .unwrap();
        let result = FunctionCallResult::new(Ok(ReturnValue::UInt(17)));
        let mut ext = ExternalValues::new();
        let ctrl = result.encode(&mut buf, &mut ext).unwrap();
        let response = EncodedMessage::new(MsgKind::Response, 1, ctrl, ext).unwrap();
        std::fs::write(
            dir.path().join("reply.bin"),
            response.chunks().flatten().copied().collect::<Vec<_>>(),
        )
        .unwrap();
        let step = FunctionCall::new(
            "step".into(),
            Some(vec![ParameterValue::UInt(7)]),
            FunctionCallType::Guest,
            ReturnType::UInt,
        );
        let mut ext = ExternalValues::new();
        let ctrl = step.encode(&mut buf, &mut ext).unwrap();
        let wire = EncodedMessage::new(MsgKind::Request, 1, ctrl, ext).unwrap();
        std::fs::write(
            dir.path().join("step.bin"),
            wire.chunks().flatten().copied().collect::<Vec<_>>(),
        )
        .unwrap();
        let mut ext = ExternalValues::new();
        let spin = FunctionCall::new(
            if args.iter().any(|a| a == "-DPREFLIGHT_NEXT") {
                "next"
            } else {
                "spin"
            }
            .into(),
            Some(vec![ParameterValue::UInt(7)]),
            FunctionCallType::Guest,
            ReturnType::UInt,
        );
        let ctrl = spin.encode(&mut buf, &mut ext).unwrap();
        let wire = EncodedMessage::new(MsgKind::Request, 1, ctrl, ext).unwrap();
        std::fs::write(
            dir.path().join("spin.bin"),
            wire.chunks().flatten().copied().collect::<Vec<_>>(),
        )
        .unwrap();
        let mut ext = ExternalValues::new();
        let second = FunctionCallResult::new(Ok(ReturnValue::UInt(18)));
        let ctrl = second.encode(&mut buf, &mut ext).unwrap();
        let wire = EncodedMessage::new(MsgKind::Response, 1, ctrl, ext).unwrap();
        std::fs::write(
            dir.path().join("reply2.bin"),
            wire.chunks().flatten().copied().collect::<Vec<_>>(),
        )
        .unwrap();
        let cc = std::process::Command::new("cc")
            .current_dir(dir.path())
            .args([
                "-O2",
                "-ffreestanding",
                "-fno-pie",
                "-fno-stack-protector",
                "-mno-red-zone",
                "-nostdlib",
                "-static",
                "-no-pie",
                "-Wl,--build-id=none",
                "-o",
            ])
            .arg(&path)
            .arg(source.join("boot.S"))
            .arg(source.join("queues.c"))
            .args(extra.iter().map(|(name, _)| dir.path().join(name)))
            .args(args)
            .output()
            .unwrap();
        assert!(
            cc.status.success(),
            "{}",
            String::from_utf8_lossy(&cc.stderr)
        );
        (std::fs::read(path).unwrap(), step)
    }

    #[test]
    #[ignore = "requires Linux x86-64 KVM and a native ELF assembler"]
    fn parallel_elf_boot() {
        use std::time::{Duration, Instant};

        use hyperlight_common::flatbuffer_wrappers::function_types::ReturnValue;

        let (bytes, step) = smp_fixture(&[], &[]);
        {
            use goblin::elf::program_header::PT_LOAD;
            let elf = goblin::elf::Elf::parse(&bytes).unwrap();
            let rw = elf
                .program_headers
                .iter()
                .find(|p| p.p_type == PT_LOAD && p.is_write())
                .unwrap();
            let stack = (rw.p_vaddr + rw.p_memsz) & !15;
            let valid = [elf.entry, elf.entry, stack, rw.p_vaddr, 0, 0, 0, 0];
            let mut cfg = crate::sandbox::SandboxConfiguration::default();
            cfg.set_num_vcpus(2).unwrap();
            cfg.set_scratch_size(4 << 20);
            let image =
                image::Image::load(bytes.clone(), cfg, image::Privatization::HostCow, false)
                    .unwrap();
            assert!(image.ap_registers(1, valid).is_ok());
            for index in 0..4 {
                let mut block = valid;
                block[index] = 1 << 48;
                assert!(image.ap_registers(1, block).is_err());
            }
        }
        for count in 2..=8 {
            use std::sync::{Arc, OnceLock};
            let handle_cell =
                Arc::new(OnceLock::<Arc<dyn crate::hypervisor::InterruptHandle>>::new());
            let callback_handle = handle_cell.clone();
            let arrived = Arc::new((
                std::sync::Mutex::new((0u32, false)),
                std::sync::Condvar::new(),
            ));
            let callbacks = arrived.clone();
            let mut funcs = crate::HostFunctions::empty();
            funcs
                .register_concurrent_host_function("echo", move |value: u32| {
                    let mut n = callbacks.0.lock().unwrap();
                    if n.0 == count {
                        return Ok(value + 10);
                    }
                    n.0 += 1;
                    if n.1 && n.0 == count {
                        let killer = callback_handle.get().unwrap();
                        assert!(killer.kill());
                        assert!(!killer.dropped());
                    }
                    callbacks.1.notify_all();
                    let (n, _) = callbacks
                        .1
                        .wait_timeout_while(n, Duration::from_secs(2), |n| n.0 < count)
                        .unwrap();
                    assert_eq!(n.0, count);
                    Ok(value + 10)
                })
                .unwrap();
            let mut sandbox = crate::SandboxBuilder::from_bytes(bytes.clone())
                .num_vcpus(count)
                .unwrap()
                .scratch_size(4 << 20)
                .host_functions(funcs)
                .prepare_smp_reference(None, false)
                .unwrap();
            let handle = sandbox.interrupt_handle();
            handle_cell.set(handle.clone()).unwrap();
            for attempt in 0..if count == 2 { 3 } else { 2 } {
                let cancel = count == 2 && attempt == 1;
                *arrived.0.lock().unwrap() = (0, cancel);
                assert!(!handle.kill());
                let result = sandbox.boot(Instant::now() + Duration::from_secs(5));
                assert!(!handle.dropped());
                if cancel {
                    assert!(matches!(
                        result,
                        Err(crate::HyperlightError::ExecutionCanceledByHost())
                    ));
                    continue;
                }
                let regs = result.unwrap();
                assert_eq!(regs.rbx, u64::from(40 + count));
                assert_eq!(regs.rcx, u64::from(count - 1));
                for expected in [17, 18] {
                    let result = sandbox
                        .call(&step, Instant::now() + Duration::from_secs(5))
                        .unwrap();
                    assert_eq!(result.into_inner().unwrap(), ReturnValue::UInt(expected));
                }
            }
            drop(sandbox);
            assert!(handle.dropped());
            assert!(!handle.kill());
        }
        let timeout = Duration::from_secs(5);
        let mut sandbox = crate::SandboxBuilder::from_bytes(bytes.clone())
            .num_vcpus(2)
            .unwrap()
            .scratch_size(4 << 20)
            .concurrent_host_function("echo", |n: u32| Ok(n + 10))
            .build_kvm_smp(timeout)
            .unwrap();
        assert!(matches!(
            sandbox.snapshot(),
            Err(crate::HyperlightError::GuestNotSmpResumeCapable)
        ));
        assert!(sandbox.call::<u32>("step", "x".repeat(32 << 10)).is_err());
        assert!(sandbox.status().is_ready());
        assert_eq!(sandbox.call::<u32>("step", 7u32).unwrap(), 17);
        assert_eq!(sandbox.call::<u32>("step", 7u32).unwrap(), 18);
        assert!(sandbox.status().is_ready());
        let calls = std::sync::atomic::AtomicUsize::new(0);
        let mut sandbox = crate::SandboxBuilder::from_bytes(bytes.clone())
            .num_vcpus(2)
            .unwrap()
            .scratch_size(4 << 20)
            .concurrent_host_function("echo", move |n: u32| {
                assert_ne!(calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst), 2);
                Ok(n + 10)
            })
            .build_kvm_smp(Duration::from_secs(30))
            .unwrap();
        let start = Instant::now();
        let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            sandbox.call::<u32>("step", 7u32)
        }));
        assert!(panic.is_err());
        assert!(start.elapsed() < timeout);
        assert!(sandbox.status().is_unrecoverable());
        for cancel_callback in [true, false] {
            use std::sync::atomic::{AtomicUsize, Ordering};
            use std::sync::mpsc;
            let (entered, ready) = mpsc::sync_channel(0);
            let (release, hold) = mpsc::sync_channel(0);
            let hold = parking_lot::Mutex::new(hold);
            let calls = AtomicUsize::new(0);
            let builder = crate::SandboxBuilder::from_bytes(bytes.clone())
                .num_vcpus(2)
                .unwrap()
                .scratch_size(4 << 20)
                .concurrent_host_function("echo", move |n: u32| {
                    if calls.fetch_add(1, Ordering::SeqCst) == 3 {
                        entered.send(()).unwrap();
                        if cancel_callback {
                            hold.lock().recv_timeout(Duration::from_secs(5)).unwrap();
                        }
                    }
                    Ok(n + 10)
                });
            let mut cfg = crate::sandbox::SandboxConfiguration::default();
            cfg.set_num_vcpus(2).unwrap();
            cfg.set_scratch_size(4 << 20);
            let mut cpu = builder.prepare_smp_reference(None, false).unwrap();
            let running = cpu.cpu_in_run(0);
            cpu.boot(Instant::now() + timeout).unwrap();
            let mut sandbox = crate::Sandbox::from_smp(cpu, cfg, timeout);
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join("unsupported");
            assert!(matches!(
                sandbox.capture_smp_checkpoint(&path, &Default::default()),
                Err(crate::HyperlightError::GuestNotSmpResumeCapable)
            ));
            assert!(!path.exists());
            let handle = sandbox.interrupt_handle();
            assert_eq!(sandbox.call::<u32>("step", 7u32).unwrap(), 17);
            std::thread::scope(|scope| {
                let join = scope.spawn(|| sandbox.call::<u32>("spin", 7u32));
                ready.recv_timeout(timeout).unwrap();
                if !cancel_callback {
                    let deadline = Instant::now() + timeout;
                    while !running() {
                        assert!(Instant::now() < deadline);
                        std::thread::yield_now();
                    }
                }
                assert!(handle.kill());
                if cancel_callback {
                    assert!(!join.is_finished());
                    release.send(()).unwrap();
                }
                assert!(matches!(
                    join.join().unwrap(),
                    Err(crate::HyperlightError::ExecutionCanceledByHost())
                ));
            });
            assert!(sandbox.status().is_unrecoverable());
            assert!(matches!(
                sandbox.snapshot(),
                Err(crate::HyperlightError::GuestNotSmpResumeCapable)
            ));
            assert!(matches!(
                sandbox.call::<u32>("step", 7u32),
                Err(crate::HyperlightError::UnrecoverableSandbox)
            ));
        }
    }

    #[test]
    #[ignore = "requires Linux x86-64 KVM and a native ELF assembler"]
    fn cancel_during_ap_interrupt_handler() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::mpsc;
        use std::time::{Duration, Instant};

        let (bytes, _) = smp_fixture(
            &[],
            &["-DHOLD_TEST_ISR".into(), "-DSNAPSHOT_QUEUE_ABI".into()],
        );
        let (entered, handler) = mpsc::sync_channel(1);
        let callbacks = AtomicUsize::new(0);
        let mut sandbox = crate::SandboxBuilder::from_bytes(bytes)
            .num_vcpus(2)
            .unwrap()
            .scratch_size(4 << 20)
            .concurrent_host_function("echo", move |n: u32| {
                if callbacks.fetch_add(1, Ordering::SeqCst) == 3 {
                    entered.send(()).unwrap();
                }
                Ok(n + 10)
            })
            .prepare_smp_reference(None, false)
            .unwrap();
        let timeout = Duration::from_secs(5);
        sandbox.wait_for_park = true;
        sandbox.boot(Instant::now() + timeout).unwrap();
        let running = sandbox.cpu_in_run(1);
        let mut sandbox = sandbox.into_sandbox(timeout);
        let handle = sandbox.interrupt_handle();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("checkpoint");
        let pin = sandbox
            .capture_smp_checkpoint(&path, &Default::default())
            .unwrap();
        let deadline = Instant::now() + timeout;
        std::thread::scope(|scope| {
            let thread = scope.spawn(|| sandbox.call::<u32>("step", 7u32));
            handler.recv_timeout(timeout).unwrap();
            while !running() {
                assert!(Instant::now() < deadline);
                std::thread::yield_now();
            }
            assert!(handle.kill());
            assert!(matches!(
                thread.join().unwrap(),
                Err(crate::HyperlightError::ExecutionCanceledByHost())
            ));
        });
        assert!(sandbox.status().is_unrecoverable());
        assert!(!handle.kill());
        sandbox.restore_smp_checkpoint(&path, pin).unwrap();
        assert_eq!(sandbox.call::<u32>("step", 7u32).unwrap(), 17);
    }

    #[test]
    #[ignore = "requires Linux x86-64 KVM and a native ELF assembler"]
    fn pre_ap_cpu_metadata_roundtrip() {
        use std::time::{Duration, Instant};

        use crate::sandbox::snapshot::smp::{PartitionConfig, VcpuConfig};
        let (bytes, _) = smp_fixture(
            &[],
            &[
                "-DPRE_AP_BOUNDARY".into(),
                "-DSNAPSHOT_QUEUE_ABI".into(),
                "-DSTART_AP_ON_RESUME".into(),
                "-DCHECK_FPU_RESET".into(),
            ],
        );
        let elf = goblin::elf::Elf::parse(&bytes).unwrap();
        let symbol = |name| {
            elf.syms
                .iter()
                .find(|s| elf.strtab.get_at(s.st_name) == Some(name))
                .unwrap()
                .st_value
        };
        let bsp = (symbol("dispatch"), symbol("bsp_stack_top"), 0);
        let callbacks = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let observed = callbacks.clone();
        let mut sandbox = crate::SandboxBuilder::from_bytes(bytes)
            .num_vcpus(2)
            .unwrap()
            .scratch_size(4 << 20)
            .concurrent_host_function("echo", move |n: u32| {
                observed.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                Ok(n + 10)
            })
            .prepare_smp_reference(None, false)
            .unwrap();
        sandbox
            .boot(Instant::now() + Duration::from_secs(5))
            .unwrap();
        let cpu = sandbox.captured_cpus().unwrap();
        assert!(matches!(
            sandbox.capture_reference(usize::MAX),
            Err(crate::HyperlightError::MemoryRequestTooBig(..))
        ));
        assert!(matches!(
            sandbox.capture_reference(0),
            Err(crate::HyperlightError::MemoryRequestTooSmall(..))
        ));
        assert!(matches!(cpu.vcpus[1], VcpuConfig::Offline { id: 1 }));
        let boundary = |id| (id == 0).then_some(bsp);
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("cpus.json");
        std::fs::write(&path, serde_json::to_vec(&cpu).unwrap()).unwrap();
        let bytes = std::fs::read(path).unwrap();
        let mut loaded = PartitionConfig::from_json(&bytes).unwrap();
        loaded.validate(2, boundary).unwrap();
        assert_eq!(loaded.tsc, cpu.tsc);
        assert!(loaded.validate(3, boundary).is_err());
        loaded.guest_features = 1;
        assert!(loaded.validate(2, boundary).is_err());
        loaded.guest_features = cpu.guest_features;
        assert!(loaded.validate(2, |_| None).is_err());
        loaded.vcpus.swap(0, 1);
        assert!(loaded.validate(2, boundary).is_err());
        assert!(PartitionConfig::from_json(&vec![b' '; 65537]).is_err());
        let mut sandbox = sandbox.into_sandbox(Duration::from_secs(5));
        assert_eq!(sandbox.call::<u32>("step", 7u32).unwrap(), 17);
        let path = dir.path().join("checkpoint");
        let options = crate::sandbox::snapshot::SnapshotOptions::default().scratch_size(2 << 20);
        let pin = sandbox.capture_smp_checkpoint(&path, &options).unwrap();
        assert_eq!(callbacks.load(std::sync::atomic::Ordering::Relaxed), 1);
        sandbox.restore_smp_checkpoint(&path, pin).unwrap();
        assert_eq!(sandbox.call::<u32>("step", 7u32).unwrap(), 18);
        assert_eq!(callbacks.load(std::sync::atomic::Ordering::Relaxed), 3);
    }

    const BULK_PAGES: usize = 7680;

    #[test]
    #[ignore = "requires Linux x86-64 KVM and a native ELF assembler"]
    fn eager_snapshot_retains_state_and_fresh_boot() {
        use std::time::{Duration, Instant};

        use hyperlight_common::flatbuffer_wrappers::function_types::ReturnValue;

        let (bytes, step) = smp_fixture(
            &[],
            &["-DPRE_AP_BOUNDARY".into(), "-DSNAPSHOT_QUEUE_ABI".into()],
        );
        let mut sandbox = bulk_sandbox(&bytes, image::Privatization::Eager);
        let deadline = || Instant::now() + Duration::from_secs(5);
        let call = |sandbox: &mut SmpSandbox| {
            sandbox
                .call(&step, deadline())
                .unwrap()
                .into_inner()
                .unwrap()
        };
        sandbox.boot(deadline()).unwrap();
        assert_eq!(call(&mut sandbox), ReturnValue::UInt(17));
        let saved = persisted_checkpoint(&mut sandbox, 2 << 20);
        for _ in 0..2 {
            sandbox.restore_reference(&saved).unwrap();
            assert_eq!(call(&mut sandbox), ReturnValue::UInt(18));
        }
        sandbox.boot(deadline()).unwrap();
        assert_eq!(call(&mut sandbox), ReturnValue::UInt(17));
    }

    #[test]
    #[ignore = "requires Linux x86-64 KVM and a native ELF assembler"]
    fn resume_capable_guest_rebinds_queues_across_generations() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::time::{Duration, Instant};

        use hyperlight_common::flatbuffer_wrappers::function_types::ReturnValue;

        let (bytes, step) = smp_fixture(
            &[],
            &["-DSNAPSHOT_QUEUE_ABI".into(), "-DDISTINCT_AP_ROOT".into()],
        );
        let elf = goblin::elf::Elf::parse(&bytes).unwrap();
        let base = elf
            .program_headers
            .iter()
            .filter(|p| p.p_type == goblin::elf::program_header::PT_LOAD)
            .map(|p| p.p_vaddr)
            .min()
            .unwrap();
        let counter_offset = elf
            .syms
            .iter()
            .find(|s| elf.strtab.get_at(s.st_name) == Some("counter"))
            .unwrap()
            .st_value
            - base;
        let callbacks = Arc::new(AtomicUsize::new(0));
        let seen = callbacks.clone();
        let mut sandbox = crate::SandboxBuilder::from_bytes(bytes)
            .num_vcpus(2)
            .unwrap()
            .scratch_size(4 << 20)
            .concurrent_host_function("echo", move |n: u32| {
                seen.fetch_add(1, Ordering::Relaxed);
                Ok(n + 10)
            })
            .prepare_smp_reference(None, false)
            .unwrap();
        let deadline = || Instant::now() + Duration::from_secs(5);
        sandbox.wait_for_park = true;
        sandbox.boot(deadline()).unwrap();
        sandbox.publish_test_generation(1).unwrap();
        assert_eq!(
            sandbox
                .call(&step, deadline())
                .unwrap()
                .into_inner()
                .unwrap(),
            ReturnValue::UInt(17)
        );
        assert_eq!(callbacks.load(Ordering::Relaxed), 4);
        let counter = sandbox.image().layout.get_guest_code_gpa() as u64 + counter_offset;
        let mut sandbox = sandbox.into_sandbox(Duration::from_secs(5));
        let finder: crate::sandbox::PtRootFinder = Box::new(move |image, scratch, bsp| {
            use hyperlight_common::layout::SCRATCH_TOP_ALLOCATOR_OFFSET;
            let mut value = [0; 4];
            image.read_exact(counter, &mut value)?;
            assert_eq!(u32::from_le_bytes(value), 42);
            assert!(image.read_exact(u64::MAX, &mut value).is_err());
            let offset = scratch.len() - SCRATCH_TOP_ALLOCATOR_OFFSET as usize;
            let end = u64::from_le_bytes(scratch[offset..offset + 8].try_into().unwrap());
            Ok(vec![bsp, end - 8192])
        });
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("checkpoint");
        sandbox.set_pt_root_finder(finder);
        let size = crate::sandbox::snapshot::SnapshotOptions::default().scratch_size(8 << 20);
        let pin = sandbox.capture_smp_checkpoint(&path, &size).unwrap();
        assert_eq!(sandbox.call::<u32>("step", 7u32).unwrap(), 18);
        assert_eq!(callbacks.load(Ordering::Relaxed), 6);
        sandbox.restore_smp_checkpoint(&path, pin).unwrap();
        assert_eq!(sandbox.call::<u32>("step", 7u32).unwrap(), 18);
        assert_eq!(callbacks.load(Ordering::Relaxed), 8);
        sandbox.set_pt_root_finder(Box::new(|_, _, _| Ok(vec![])));
        assert!(matches!(
            sandbox.capture_smp_checkpoint(dir.path().join("omitted"), &size),
            Err(crate::HyperlightError::InvalidSmpSnapshot {
                reason: "unaccounted scratch root"
            })
        ));
        assert!(sandbox.status().is_ready());
    }
    const BULK_TAG: u64 = 0x5a5a_0000_0000_0000;

    /// 30 MiB of page-tagged `.data`, and a hook that checks the first
    /// `TOUCH + READ` pages hold baseline bytes and writes the first `TOUCH`.
    fn bulk_fixture(
        touch: usize,
        read: usize,
    ) -> (
        Vec<u8>,
        usize,
        hyperlight_common::flatbuffer_wrappers::function_call::FunctionCall,
    ) {
        let bulk = format!(
            ".data\n.balign 4096\n.global bulk\nbulk:\n.set i, 0\n.rept {BULK_PAGES}\n\
             .quad {BULK_TAG:#x} + i\n.fill 4088, 1, 0xa5\n.set i, i + 1\n.endr\n"
        );
        let hook = format!(
            "extern unsigned long bulk[];\n\
             void touch_bulk(void) {{\n\
             volatile unsigned long *b = bulk;\n\
             for (unsigned long i = 0; i < {}UL; i++) {{\n\
             volatile unsigned long *p = b + i * 512;\n\
             if (p[0] != {BULK_TAG:#x}UL + i || p[511] != 0xa5a5a5a5a5a5a5a5UL)\n\
             __builtin_trap();\n\
             if (i < {touch}UL) p[0] = 0x1111000000000000UL + i;\n\
             }}\n}}\n",
            touch + read
        );
        let (bytes, step) = smp_fixture(&[("bulk.S", &bulk), ("hook.c", &hook)], &[]);
        let elf = goblin::elf::Elf::parse(&bytes).unwrap();
        let base = elf
            .program_headers
            .iter()
            .filter(|p| p.p_type == goblin::elf::program_header::PT_LOAD)
            .map(|p| p.p_vaddr & !0xfff)
            .min()
            .unwrap();
        let bulk = elf
            .syms
            .iter()
            .find(|s| elf.strtab.get_at(s.st_name) == Some("bulk"))
            .unwrap()
            .st_value;
        (bytes, ((bulk - base) / 4096) as usize, step)
    }

    fn bulk_sandbox(bytes: &[u8], mode: image::Privatization) -> SmpSandbox {
        let mut cfg = crate::sandbox::SandboxConfiguration::default();
        cfg.set_num_vcpus(2).unwrap();
        cfg.set_scratch_size(4 << 20);
        SmpSandbox::with_privatization(bytes.to_vec(), cfg, mode, echo_registry(), None, false)
            .unwrap()
    }

    #[test]
    #[ignore = "requires Linux x86-64 KVM and a native ELF assembler"]
    fn cpl0_syscall_on_bsp_and_ap() {
        let timeout = std::time::Duration::from_secs(5);
        let builder = |bytes| {
            crate::SandboxBuilder::from_bytes(bytes)
                .num_vcpus(2)
                .unwrap()
                .scratch_size(4 << 20)
                .concurrent_host_function("echo", |n: u32| Ok(n + 10))
        };
        let (ordinary, _) = smp_fixture(&[], &[]);
        assert!(
            builder(ordinary)
                .build_kvm_smp_with_cpl0_syscalls(timeout, None)
                .err()
                .unwrap()
                .to_string()
                .contains("invalid SMP CPL0 syscall entry")
        );
        let (elf, _) = smp_fixture(
            &[],
            &["-DTEST_CPL0_SYSCALL".into(), "-DSNAPSHOT_QUEUE_ABI".into()],
        );
        let mut sandbox = builder(elf)
            .build_kvm_smp_with_cpl0_syscalls(timeout, None)
            .unwrap();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("checkpoint");
        let pin = format!("sha256:{}", "0".repeat(64)).parse().unwrap();
        for error in [
            sandbox
                .capture_smp_checkpoint(&path, &Default::default())
                .unwrap_err(),
            sandbox.restore_smp_checkpoint(&path, pin).unwrap_err(),
        ] {
            assert!(error.to_string().contains("CPL0 syscall entry"), "{error}");
        }
        assert!(!path.exists());
        assert_eq!(sandbox.call::<u32>("step", 7u32).unwrap(), 17);
    }

    #[test]
    #[ignore = "requires Linux x86-64 KVM and a native ELF assembler"]
    fn initrd_boot_rejects_checkpoints_and_retains_calls() {
        check_initrd_boot(crate::mem::layout::KVM_SMP_INITRD_GPA, 4097);
    }

    #[test]
    #[ignore = "requires Linux x86-64 KVM and a native ELF assembler"]
    fn high_initrd_boot_rejects_checkpoints_and_retains_calls() {
        check_initrd_boot(crate::mem::layout::KVM_SMP_HIGH_INITRD_GPA, 71_412_736);
    }

    fn check_initrd_boot(gpa: u64, len: usize) {
        let (elf, _) = smp_fixture(
            &[],
            &[
                "-DSNAPSHOT_QUEUE_ABI".into(),
                format!("-DTEST_INITRD_GPA={gpa:#x}ULL"),
                format!("-DTEST_INITRD_LEN={len}"),
            ],
        );
        let mut archive = vec![3; len];
        archive[len - 1] = 7;
        let mut sandbox = crate::SandboxBuilder::from_bytes(elf)
            .num_vcpus(2)
            .unwrap()
            .scratch_size(4 << 20)
            .concurrent_host_function("echo", |n: u32| Ok(n + 10))
            .build_kvm_smp_with_initrd(std::time::Duration::from_secs(5), gpa, archive)
            .unwrap();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("checkpoint");
        let pin = format!("sha256:{}", "0".repeat(64)).parse().unwrap();
        for error in [
            sandbox
                .capture_smp_checkpoint(&path, &Default::default())
                .unwrap_err(),
            sandbox.restore_smp_checkpoint(&path, pin).unwrap_err(),
        ] {
            assert!(error.to_string().contains("external initrd"), "{error}");
        }
        assert!(!path.exists());
        assert_eq!(sandbox.call::<u32>("step", 7u32).unwrap(), 17);
    }

    #[test]
    #[ignore = "requires Linux x86-64 KVM and a native ELF assembler"]
    fn private_fixed_runtime_ram() {
        check_runtime_slot(image::RUNTIME_GPA, image::RUNTIME_BYTES, 4 << 20);
    }

    #[test]
    #[ignore = "requires Linux x86-64 KVM and a native ELF assembler"]
    fn private_allocator_aperture() {
        check_runtime_slot(image::ALLOCATOR_GPA, image::ALLOCATOR_BYTES, 256 << 20);
    }

    #[test]
    #[ignore = "requires KVM and the pinned paired native allocator guest"]
    fn private_native_allocator_boot() {
        native_allocator(AllocatorGuest::Ramstep);
    }

    #[test]
    #[ignore = "requires KVM and the pinned paired native park guest"]
    fn private_native_allocator_park() {
        native_allocator(AllocatorGuest::Rampark);
    }

    #[test]
    #[ignore = "requires KVM and the signed rampark metadata fixture"]
    fn private_native_allocator_park_sites() {
        native_allocator(AllocatorGuest::RamparkSites(boot::ParkFixture::Heap));
    }

    #[test]
    #[ignore = "requires KVM and the signed bounded rampark fixture"]
    fn private_native_allocator_bounded_park() {
        native_allocator(AllocatorGuest::RamparkSites(boot::ParkFixture::Bounded));
    }

    enum AllocatorGuest {
        Ramstep,
        Rampark,
        RamparkSites(boot::ParkFixture),
    }

    fn native_allocator(guest: AllocatorGuest) {
        use std::io::Write;
        use std::sync::Arc;
        use std::time::{Duration, Instant};

        use hyperlight_common::flatbuffer_wrappers::function_call::{
            FunctionCall, FunctionCallType,
        };
        use hyperlight_common::flatbuffer_wrappers::function_types::{ReturnType, ReturnValue};
        use sha2::{Digest, Sha256};

        let prefix = match guest {
            AllocatorGuest::Ramstep => "HL_NATIVE_ALLOCATOR",
            AllocatorGuest::Rampark | AllocatorGuest::RamparkSites(boot::ParkFixture::Heap) => {
                "HL_NATIVE_RAMPARK"
            }
            AllocatorGuest::RamparkSites(boot::ParkFixture::Bounded) => "HL_NATIVE_BOUNDED_RAMPARK",
        };
        let elf = std::fs::read(std::env::var(format!("{prefix}_ELF")).unwrap()).unwrap();
        let pin = std::env::var(format!("{prefix}_SHA256")).unwrap();
        assert_eq!(hex::encode(Sha256::digest(&elf)), pin);
        if let AllocatorGuest::RamparkSites(fixture) = guest {
            assert_eq!(pin, fixture.digest());
        }

        enum Event {
            Yield(u64),
            Exited(i32),
        }
        let event = Arc::new(Mutex::new(None));
        let record = |event: Arc<Mutex<Option<Result<Event>>>>| {
            move |next: Result<Event>| {
                let mut observed = event.lock();
                *observed = Some(if observed.is_some() {
                    Err(new_error!("multiple native events at one halt"))
                } else {
                    next
                });
                Ok(0i32)
            }
        };
        let on_yield = record(event.clone());
        let on_exit = record(event.clone());
        let console =
            |bytes: Vec<u8>| -> Result<i32> { Ok(std::io::sink().write(&bytes)?.try_into()?) };
        let mut vm = crate::SandboxBuilder::from_bytes(elf)
            .num_vcpus(2)
            .unwrap()
            .scratch_size(256 << 20)
            .concurrent_host_function("GetEnvVars", || Ok(String::new()))
            .concurrent_host_function("HostWrite", console)
            .concurrent_host_function("HostWriteErr", console)
            .concurrent_host_function(
                "Yield",
                move |ns: u64, flags: i32, status: i32, data: Vec<u8>| {
                    on_yield(if flags == 0 && status == 0 && data.is_empty() {
                        Ok(Event::Yield(ns))
                    } else {
                        Err(new_error!("unexpected native Yield"))
                    })
                },
            )
            .concurrent_host_function("Exited", move |code: i32| on_exit(Ok(Event::Exited(code))))
            .prepare_smp_reference(None, false)
            .unwrap();
        vm.bind_native_allocator().unwrap();
        assert!(vm.check_guest_resume().is_err());
        let deadline = Instant::now() + Duration::from_secs(10);
        vm.boot(deadline).unwrap();
        let step = FunctionCall::new(
            "step".into(),
            None,
            FunctionCallType::Guest,
            ReturnType::VecBytes,
        );
        let observed = || event.lock().take().expect("missing native event").unwrap();
        let call = |vm: &mut SmpSandbox| {
            assert_eq!(
                vm.call(&step, deadline).unwrap().into_inner().unwrap(),
                ReturnValue::VecBytes(vec![])
            );
        };
        let mut calls = 0;
        match guest {
            AllocatorGuest::Ramstep => loop {
                let delay = match observed() {
                    Event::Exited(code) => {
                        assert_eq!(code, 0);
                        break;
                    }
                    Event::Yield(ns) => Duration::from_nanos(ns),
                };
                assert!(calls < 32, "native guest exceeded Step limit");
                assert!(delay < deadline.saturating_duration_since(Instant::now()));
                std::thread::sleep(delay);
                call(&mut vm);
                calls += 1;
            },
            AllocatorGuest::Rampark | AllocatorGuest::RamparkSites(_) => {
                assert!(
                    matches!(observed(), Event::Yield(0)),
                    "expected untimed boot Yield"
                );
                vm.wait_for_park = true;
                call(&mut vm);
                calls += 1;
                assert!(
                    matches!(observed(), Event::Yield(0)),
                    "expected untimed first Step Yield"
                );
                if let AllocatorGuest::RamparkSites(fixture) = guest {
                    vm.check_rampark_sites(fixture).unwrap();
                } else {
                    vm.observe_native_park().unwrap();
                }
                vm.wait_for_park = false;
                call(&mut vm);
                calls += 1;
                assert!(
                    matches!(observed(), Event::Exited(0)),
                    "expected final Exited(0)"
                );
                if let AllocatorGuest::RamparkSites(fixture) = guest {
                    vm.check_rampark_completion(fixture).unwrap();
                }
            }
        }
        assert!(calls > 0);
        let (online, dirty) = vm.drain_native_allocator().unwrap();
        assert_eq!(online, 2);
        assert!((1..=49_152).contains(&dirty));
        eprintln!(
            "native allocator: sha256={pin} calls={calls} online={online} dirty_pages={dirty}"
        );
    }

    #[test]
    fn allocator_aperture_admission() {
        use hyperlight_common::vmem::PAGE_SIZE;
        use image::{ALLOCATOR_BYTES, ALLOCATOR_GPA, RuntimeSlot};

        use crate::mem::layout::SandboxMemoryLayout;
        let geometry = (ALLOCATOR_GPA, ALLOCATOR_BYTES);
        let mut layout = SandboxMemoryLayout::new(Default::default(), PAGE_SIZE).unwrap();
        let admit = |layout: &SandboxMemoryLayout| RuntimeSlot::checked(layout, geometry, 2, 5);
        let largest = layout
            .with_scratch_size(SandboxMemoryLayout::MAX_MEMORY_SIZE)
            .unwrap();
        assert!(admit(&largest).is_ok());
        for (segments, slots) in [
            (2, 4),
            (usize::MAX, usize::MAX),
            (u16::MAX as usize, usize::MAX),
        ] {
            assert!(RuntimeSlot::checked(&layout, geometry, segments, slots).is_err());
        }
        let end = ALLOCATOR_GPA + ALLOCATOR_BYTES as u64;
        for (base, allowed) in [
            (ALLOCATOR_GPA - PAGE_SIZE as u64, true),
            (ALLOCATOR_GPA, false),
            (end - PAGE_SIZE as u64, false),
            (end, true),
        ] {
            layout.set_code_gva(base).unwrap();
            assert_eq!(admit(&layout).is_ok(), allowed);
        }
        let overlaps_gpa =
            SandboxMemoryLayout::new(Default::default(), ALLOCATOR_GPA as usize).unwrap();
        assert!(admit(&overlaps_gpa).is_err());
    }

    fn check_runtime_slot(gpa: u64, bytes: usize, size: usize) {
        use std::time::{Duration, Instant};

        use hyperlight_common::flatbuffer_wrappers::function_types::ReturnValue;

        use crate::mem::layout::KVM_SMP_INITRD_GPA;

        let (elf, step) = smp_fixture(
            &[],
            &[
                "-DSNAPSHOT_QUEUE_ABI".into(),
                "-DTEST_CPL0_SYSCALL".into(),
                "-DFIXED_ARCHIVE_REPLAY".into(),
                "-DTEST_INITRD_GPA=0xfef00000ULL".into(),
                "-DTEST_INITRD_LEN=4097".into(),
                format!("-DTEST_RUNTIME_GPA={gpa:#x}ULL"),
                format!("-DTEST_RUNTIME_BYTES={bytes}"),
            ],
        );
        let mut cfg = crate::sandbox::SandboxConfiguration::default();
        cfg.set_num_vcpus(2).unwrap();
        cfg.set_scratch_size(size);
        let mut archive = vec![3; 4097];
        archive[4096] = 7;
        let fresh = |cfg| {
            SmpSandbox::with_privatization(
                elf.clone(),
                cfg,
                image::Privatization::HostCow,
                echo_registry(),
                Some((KVM_SMP_INITRD_GPA, archive.clone())),
                true,
            )
            .unwrap()
        };
        let mut vm = fresh(cfg);
        if gpa == image::ALLOCATOR_GPA {
            cfg.set_scratch_size(
                vm.image().layout.min_scratch() + 64 * hyperlight_common::vmem::PAGE_SIZE,
            );
            let mut small = fresh(cfg);
            assert!(matches!(
                small.bind_fixed_fixture(Some((gpa, bytes))),
                Err(crate::HyperlightError::MemoryRequestTooSmall(..))
            ));
            small.bind_fixed_reference().unwrap();
        }
        for geometry in [
            (gpa + 1, bytes),
            (KVM_SMP_INITRD_GPA, bytes),
            (gpa, 0),
            (gpa, bytes + 1),
            (u64::MAX, usize::MAX),
        ] {
            assert!(vm.bind_fixed_fixture(Some(geometry)).is_err());
            assert!(vm.image().runtime_slot.is_none());
        }
        vm.bind_fixed_fixture(Some((gpa, bytes))).unwrap();
        let tables = &vm.image().fixed_windows().unwrap()[0];
        eprintln!(
            "runtime GPA={gpa:#x} bytes={bytes} fixed table bytes={}",
            tables.end - tables.start
        );
        vm.wait_for_park = true;
        let deadline = || Instant::now() + Duration::from_secs(5);
        vm.boot(deadline()).unwrap();
        for generation in 0..3 {
            assert_eq!(
                vm.call(&step, deadline()).unwrap().into_inner().unwrap(),
                ReturnValue::UInt(if generation == 0 { 17 } else { 18 })
            );
            if generation < 2 {
                let state = vm.captured_cpus().unwrap();
                assert_eq!(state.vcpus.len(), 2);
                assert!(state.vcpus.iter().all(|cpu| matches!(
                    cpu,
                    crate::sandbox::snapshot::smp::VcpuConfig::OnlineParked {
                        root_pt_index: 0,
                        ..
                    }
                )));
                assert!(vm.rebuild_runtime_fixture(size / 2).is_err());
                assert!(vm.capture_reference(size).is_err());
                let start = Instant::now();
                let dirty = vm.rebuild_runtime_fixture(size).unwrap();
                let pages = bytes / hyperlight_common::vmem::PAGE_SIZE;
                let mut expected = vec![0; pages.div_ceil(64)];
                for page in [0, pages / 2, pages - 1] {
                    expected[page / 64] |= 1 << (page % 64);
                }
                assert_eq!(dirty, expected);
                eprintln!(
                    "runtime handoff {generation}: {bytes} bytes, {} dirty pages, {:?}",
                    dirty.iter().map(|w| w.count_ones()).sum::<u32>(),
                    start.elapsed()
                );
            }
        }
        vm.boot(deadline()).unwrap();
        assert_eq!(
            vm.call(&step, deadline()).unwrap().into_inner().unwrap(),
            ReturnValue::UInt(17)
        );
    }

    #[test]
    #[ignore = "requires Linux x86-64 KVM and a native ELF assembler"]
    fn private_fixed_archive_replay() {
        use std::time::{Duration, Instant};

        use hyperlight_common::flatbuffer_wrappers::function_types::ReturnValue;

        use crate::mem::layout::KVM_SMP_INITRD_GPA;
        use crate::sandbox::snapshot::smp_file::{self, Format};

        let (elf, step) = smp_fixture(
            &[],
            &[
                "-DSNAPSHOT_QUEUE_ABI".into(),
                "-DPRE_AP_BOUNDARY".into(),
                "-DSTART_AP_ON_RESUME".into(),
                "-DTEST_CPL0_SYSCALL".into(),
                "-DFIXED_ARCHIVE_REPLAY".into(),
                "-DTEST_INITRD_GPA=0xfef00000ULL".into(),
                "-DTEST_INITRD_LEN=4097".into(),
            ],
        );
        let mut cfg = crate::sandbox::SandboxConfiguration::default();
        cfg.set_num_vcpus(2).unwrap();
        cfg.set_scratch_size(4 << 20);
        let deadline = || Instant::now() + Duration::from_secs(5);
        let mut archive = vec![3; 4097];
        archive[4096] = 7;
        let fresh = |elf: &[u8], archive: Vec<u8>| {
            let mut vm = SmpSandbox::with_privatization(
                elf.to_vec(),
                cfg,
                image::Privatization::HostCow,
                echo_registry(),
                Some((KVM_SMP_INITRD_GPA, archive)),
                true,
            )
            .unwrap();
            vm.bind_fixed_reference().unwrap();
            vm.boot(deadline()).unwrap();
            vm
        };
        let call = |vm: &mut SmpSandbox, expected| {
            assert_eq!(
                vm.call(&step, deadline()).unwrap().into_inner().unwrap(),
                ReturnValue::UInt(expected)
            );
        };
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("capture");
        let mut source = fresh(&elf, archive.clone());
        call(&mut source, 17);
        let checkpoint = source.capture_reference(4 << 20).unwrap();
        let pin = checkpoint.save(&path).unwrap();
        call(&mut source, 18);

        let mut dest = fresh(&elf, archive.clone());
        let Format::Fixed(binding) = dest.image().format() else {
            panic!("missing binding")
        };
        let read = |format| {
            smp_file::read(
                &path,
                pin.clone(),
                dest.image().elf_sha256,
                &dest.image().layout,
                dest.image().checkpoint_bytes().len(),
                format,
            )
        };
        assert!(read(Format::V7).is_err());
        assert!(crate::sandbox::snapshot::Snapshot::load(&path, pin.clone()).is_err());
        let (config, layer) = read(Format::Fixed(binding)).unwrap();
        assert!(
            dest.capture_to_disk(&dir.path().join("public"), None, None)
                .is_err()
        );
        assert!(dest.restore_from_disk(&path, pin.clone()).is_err());
        let wrong_pin = format!("sha256:{}", "0".repeat(64)).parse().unwrap();
        assert!(dest.load_reference(&path, wrong_pin).is_err());

        // Each alternative has its own trusted pin, so digest integrity alone cannot reject it.
        use crate::sandbox::snapshot::smp_file::FixedBinding;
        let mut changed = archive.clone();
        changed[2048] ^= 1;
        let mut extended = archive.clone();
        extended.push(0);
        let mut other_elf = elf.clone();
        other_elf.push(0);
        for (name, image, bytes) in [
            ("different-archive", &elf, changed),
            ("same-padded-bytes", &elf, extended),
            ("different-elf", &other_elf, archive),
        ] {
            let other = dir.path().join(name);
            let other_pin = fresh(image, bytes)
                .capture_reference(4 << 20)
                .unwrap()
                .save(&other)
                .unwrap();
            assert!(dest.load_reference(&other, other_pin).is_err());
        }
        for (i, format) in [
            Format::Fixed(FixedBinding {
                archive_bytes: binding.archive_bytes + 1,
                ..binding
            }),
            Format::Fixed(FixedBinding {
                archive_gpa: crate::mem::layout::KVM_SMP_HIGH_INITRD_GPA,
                ..binding
            }),
            Format::Fixed(FixedBinding {
                lstar: binding.lstar + 1,
                ..binding
            }),
            Format::V7,
        ]
        .into_iter()
        .enumerate()
        {
            let other = dir.path().join(i.to_string());
            let other_pin = smp_file::write(&other, &config, &layer, format).unwrap();
            assert!(dest.load_reference(&other, other_pin).is_err());
        }
        call(&mut dest, 17);
        let saved = dest.load_reference(&path, pin).unwrap();
        dest.restore_reference(&saved).unwrap();
        call(&mut dest, 18);
    }

    fn persisted_checkpoint(sandbox: &mut SmpSandbox, size: usize) -> boot::ReferenceSnapshot {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("checkpoint");
        let pin = sandbox
            .capture_reference(size)
            .unwrap()
            .save(&path)
            .unwrap();
        sandbox.load_reference(&path, pin).unwrap()
    }

    #[test]
    #[ignore = "requires Linux x86-64 KVM and a native ELF assembler"]
    fn pinned_checkpoint_rejects_a_different_elf() {
        let flags = ["-DPRE_AP_BOUNDARY".into(), "-DSNAPSHOT_QUEUE_ABI".into()];
        let (bytes, _) = smp_fixture(&[], &flags);
        let mut source = bulk_sandbox(&bytes, image::Privatization::HostCow);
        source
            .boot(std::time::Instant::now() + std::time::Duration::from_secs(5))
            .unwrap();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("checkpoint");
        let checkpoint = source.capture_reference(4 << 20).unwrap();
        let (other, _) = smp_fixture(&[("identity.S", ".section .rodata\n.byte 42\n")], &flags);
        let mut destination = bulk_sandbox(&other, image::Privatization::HostCow);
        assert!(matches!(
            destination.restore_reference(&checkpoint),
            Err(crate::HyperlightError::InvalidSmpSnapshot { .. })
        ));
        let pin = checkpoint.save(&path).unwrap();
        assert!(matches!(
            destination.load_reference(&path, pin),
            Err(crate::HyperlightError::InvalidSmpSnapshot { .. })
        ));
    }

    fn echo_registry() -> crate::sandbox::host_funcs::FunctionRegistry {
        let mut funcs = crate::HostFunctions::empty();
        funcs
            .register_concurrent_host_function("echo", |n: u32| Ok(n + 10))
            .unwrap();
        funcs.into_inner()
    }

    #[test]
    #[ignore = "requires Linux x86-64 KVM and a native ELF assembler"]
    fn checkpoint_rejects_noncanonical_lapic() {
        let flags = [
            "-DPRE_AP_BOUNDARY".into(),
            "-DSNAPSHOT_QUEUE_ABI".into(),
            "-DNONCANONICAL_LAPIC".into(),
        ];
        let (bytes, _) = smp_fixture(&[], &flags);
        let mut sandbox = crate::SandboxBuilder::from_bytes(bytes)
            .num_vcpus(2)
            .unwrap()
            .scratch_size(4 << 20)
            .concurrent_host_function("echo", |n: u32| Ok(n + 10))
            .build_kvm_smp(std::time::Duration::from_secs(5))
            .unwrap();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("checkpoint");
        assert!(matches!(
            sandbox.capture_smp_checkpoint(&path, &Default::default()),
            Err(crate::HyperlightError::InvalidSmpSnapshot {
                reason: "noncanonical vCPU reset controls"
            })
        ));
        assert!(!path.exists());
        assert!(sandbox.status().is_ready());
        assert_eq!(sandbox.call::<u32>("step", 7u32).unwrap(), 17);
    }

    #[test]
    #[ignore = "requires Linux x86-64 KVM and a native ELF assembler"]
    fn persisted_host_functions_match_the_dispatch_registry() {
        use std::time::Duration;
        let flags = ["-DPRE_AP_BOUNDARY".into(), "-DSNAPSHOT_QUEUE_ABI".into()];
        let (bytes, _) = smp_fixture(&[], &flags);
        let timeout = Duration::from_secs(5);
        let builder = || {
            crate::SandboxBuilder::from_bytes(bytes.clone())
                .num_vcpus(2)
                .unwrap()
                .scratch_size(4 << 20)
                .concurrent_host_function("echo", |n: u32| Ok(n + 10))
        };
        let source = || builder().concurrent_host_function("sentinel", |n: u32| Ok(n));
        let mut original = source().build_kvm_smp(timeout).unwrap();
        let call = |sandbox: &mut crate::Sandbox| sandbox.call::<u32>("step", 7u32).unwrap();
        assert_eq!(call(&mut original), 17);
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("checkpoint");
        let pin = original
            .capture_smp_checkpoint(
                &path,
                &crate::sandbox::snapshot::SnapshotOptions::default().scratch_size(2 << 20),
            )
            .unwrap();
        assert!(crate::sandbox::snapshot::Snapshot::load(&path, pin.clone()).is_err());
        let other_digest = format!("sha256:{}", "a".repeat(64)).parse().unwrap();
        assert!(
            original
                .restore_smp_checkpoint(&path, other_digest)
                .is_err()
        );
        assert_eq!(call(&mut original), 18);
        let mut rebuilt = source()
            .restore_kvm_smp(&path, pin.clone(), timeout)
            .unwrap();
        assert_eq!(call(&mut rebuilt), 18);
        assert!(
            source()
                .num_vcpus(3)
                .unwrap()
                .restore_kvm_smp(&path, pin.clone(), timeout)
                .is_err()
        );
        for case in 0..3 {
            let mut dest = match case {
                0 => builder(),
                1 => builder().concurrent_host_function("sentinel", |n: u64| Ok(n)),
                _ => source().concurrent_host_function("extra", |n: u32| Ok(n)),
            }
            .build_kvm_smp(timeout)
            .unwrap();
            let result = dest.restore_smp_checkpoint(&path, pin.clone());
            match case {
                0 => assert!(
                    matches!(result, Err(crate::HyperlightError::SnapshotHostFunctionMismatch { missing, .. }) if missing == ["sentinel"])
                ),
                1 => assert!(
                    matches!(result, Err(crate::HyperlightError::SnapshotHostFunctionMismatch { signature_mismatches, .. }) if signature_mismatches.len() == 1)
                ),
                _ => result.unwrap(),
            }
            assert_eq!(call(&mut dest), if case == 2 { 18 } else { 17 });
        }
    }

    /// Image pages the host kernel has privately copied, by `/proc/self/pagemap`.
    fn private_pages(sandbox: &SmpSandbox) -> Vec<usize> {
        use std::os::unix::fs::FileExt;
        let pagemap = std::fs::File::open("/proc/self/pagemap").unwrap();
        let mut pages = Vec::new();
        for (offset, bytes) in sandbox.image_views() {
            for page in 0..bytes.len() / 4096 {
                let addr = bytes.as_ptr() as usize + page * 4096;
                let mut entry = [0; 8];
                pagemap
                    .read_exact_at(&mut entry, (addr / 4096 * 8) as u64)
                    .unwrap();
                let entry = u64::from_le_bytes(entry);
                // Present, and neither a file page nor shared anonymous memory.
                if entry & (1 << 63) != 0 && entry & (1 << 61) == 0 {
                    pages.push(offset / 4096 + page);
                }
            }
        }
        pages
    }

    fn page_tag(sandbox: &SmpSandbox, page: usize) -> u64 {
        let (offset, bytes) = sandbox
            .image_views()
            .into_iter()
            .find(|(o, b)| (o / 4096..(o + b.len()) / 4096).contains(&page))
            .unwrap();
        let at = page * 4096 - offset;
        u64::from_le_bytes(bytes[at..at + 8].try_into().unwrap())
    }

    #[test]
    #[ignore = "requires Linux x86-64 KVM and a native ELF assembler"]
    fn host_cow_reset_and_isolation() {
        use std::os::unix::fs::FileExt;
        use std::time::{Duration, Instant};

        use hyperlight_common::flatbuffer_wrappers::function_types::ReturnValue;

        const TOUCH: usize = 64;
        const READ: usize = 64;
        let (bytes, bulk, step) = bulk_fixture(TOUCH, READ);
        let deadline = || Instant::now() + Duration::from_secs(10);
        let run = |sandbox: &mut SmpSandbox| {
            let regs = sandbox.boot(deadline()).unwrap();
            assert_eq!((regs.rbx, regs.rcx), (42, 1));
            for expected in [17, 18] {
                let result = sandbox.call(&step, deadline()).unwrap();
                assert_eq!(result.into_inner().unwrap(), ReturnValue::UInt(expected));
            }
        };
        let mut eager = bulk_sandbox(&bytes, image::Privatization::Eager);
        run(&mut eager);
        run(&mut eager);
        assert!(eager.dirty_pages().is_err());

        let mut a = bulk_sandbox(&bytes, image::Privatization::HostCow);
        let in_bulk = |pages: &[usize]| -> Vec<usize> {
            pages
                .iter()
                .copied()
                .filter(|p| (bulk..bulk + BULK_PAGES).contains(p))
                .map(|p| p - bulk)
                .collect()
        };
        a.boot(deadline()).unwrap();
        let booted = a.dirty_pages().unwrap();
        assert_eq!(in_bulk(&booted), (0..TOUCH).collect::<Vec<_>>());
        assert_eq!(private_pages(&a), booted);
        for expected in [17, 18] {
            let result = a.call(&step, deadline()).unwrap();
            assert_eq!(result.into_inner().unwrap(), ReturnValue::UInt(expected));
        }
        let called = a.dirty_pages().unwrap();
        assert!(booted.iter().all(|p| called.contains(p)));
        assert_eq!(private_pages(&a), called);
        for page in 0..TOUCH + READ {
            let expected = if page < TOUCH { 0x1111 << 48 } else { BULK_TAG };
            assert_eq!(page_tag(&a, bulk + page), expected + page as u64);
        }

        let mut b = a.sibling().unwrap();
        run(&mut b);
        assert_eq!(
            in_bulk(&b.dirty_pages().unwrap()),
            (0..TOUCH).collect::<Vec<_>>()
        );
        assert_eq!(page_tag(&a, bulk), 0x1111 << 48);
        assert_eq!(private_pages(&a), called);

        // Reset discards every private page, so the guest sees baseline bytes.
        a.boot(deadline()).unwrap();
        let rebooted = a.dirty_pages().unwrap();
        println!(
            "dirty pages: boot {} ({} bulk), boot and calls {}, reboot {}",
            booted.len(),
            in_bulk(&booted).len(),
            called.len(),
            rebooted.len()
        );
        assert_eq!(rebooted, booted);
        assert_eq!(private_pages(&a), rebooted);
        for expected in [17, 18] {
            let result = a.call(&step, deadline()).unwrap();
            assert_eq!(result.into_inner().unwrap(), ReturnValue::UInt(expected));
        }

        let file = a.image().baseline().unwrap();
        let mut page = vec![0; 4096];
        for i in 0..BULK_PAGES {
            file.read_exact_at(&mut page, ((bulk + i) * 4096) as u64)
                .unwrap();
            assert_eq!(
                u64::from_le_bytes(page[..8].try_into().unwrap()),
                BULK_TAG + i as u64
            );
            assert!(page[8..].iter().all(|b| *b == 0xa5));
        }
        // SAFETY: The descriptor is live.
        let seals =
            unsafe { libc::fcntl(std::os::fd::AsRawFd::as_raw_fd(file), libc::F_GET_SEALS) };
        let required =
            libc::F_SEAL_SEAL | libc::F_SEAL_SHRINK | libc::F_SEAL_GROW | libc::F_SEAL_WRITE;
        assert!(seals >= 0);
        assert_eq!(seals & required, required);
        assert!(file.write_at(&[0], 0).is_err());
    }

    /// Matched Gate 1 eager and host CoW boots of a 30 MiB writable image.
    /// Prints reset and boot latency for untouched and fully written images.
    #[test]
    #[ignore = "benchmark: requires Linux x86-64 KVM and a native ELF assembler"]
    fn host_cow_reset_benchmark() {
        use std::time::{Duration, Instant};

        use image::Privatization::{Eager, HostCow};

        let rounds: usize = std::env::var("HL_SMP_COW_ROUNDS")
            .ok()
            .and_then(|n| n.parse().ok())
            .unwrap_or(31);
        let deadline = || Instant::now() + Duration::from_secs(30);
        let stats = |mut v: Vec<Duration>| {
            v.sort();
            let us = |d: Duration| d.as_secs_f64() * 1e6;
            format!(
                "median {:>9.1} us  p10 {:>9.1}  p90 {:>9.1}  min {:>9.1}  max {:>9.1}",
                us(v[v.len() / 2]),
                us(v[v.len() / 10]),
                us(v[v.len() * 9 / 10]),
                us(v[0]),
                us(v[v.len() - 1])
            )
        };
        for touch in [0, BULK_PAGES] {
            let (bytes, bulk, _) = bulk_fixture(touch, 0);
            let mut sandboxes = Vec::new();
            for mode in [Eager, HostCow] {
                let start = Instant::now();
                let mut sandbox = bulk_sandbox(&bytes, mode);
                let load = start.elapsed();
                let start = Instant::now();
                sandbox.boot(deadline()).unwrap();
                let cold = start.elapsed();
                println!("touch {touch:>4} {mode:?}: load {load:?}  cold boot {cold:?}");
                sandboxes.push((mode, sandbox, Vec::new(), Vec::new()));
            }
            for _ in 0..rounds {
                for (mode, sandbox, resets, boots) in &mut sandboxes {
                    let start = Instant::now();
                    sandbox.boot(deadline()).unwrap();
                    boots.push(start.elapsed());
                    resets.push(boot::RESET.get());
                    if *mode == HostCow {
                        let dirty = sandbox.dirty_pages().unwrap();
                        let written = dirty
                            .iter()
                            .filter(|p| (bulk..bulk + BULK_PAGES).contains(p))
                            .count();
                        assert_eq!(written, touch);
                    }
                }
            }
            for (mode, sandbox, resets, boots) in sandboxes {
                let dirty = if mode == HostCow {
                    format!("  private {}", private_pages(&sandbox).len())
                } else {
                    String::new()
                };
                println!("touch {touch:>4} {mode:?} warm x{rounds}{dirty}");
                println!("  reset {}", stats(resets));
                println!("  boot  {}", stats(boots));
            }
        }
    }

    #[test]
    #[ignore = "requires Linux x86-64 KVM with split irqchip"]
    fn concurrent_guest_queue_notifications() {
        use std::sync::Arc;
        use std::time::Duration;

        use crate::mem::layout::SandboxMemoryLayout;
        use crate::mem::virtq;
        for (count, cancel) in [(2, false), (8, false), (2, true)] {
            let mut cfg = crate::sandbox::SandboxConfiguration::default();
            cfg.set_num_vcpus(count as u32).unwrap();
            cfg.set_scratch_size(4 << 20);
            let layout = SandboxMemoryLayout::new(cfg, 4096).unwrap();
            let size = layout.get_scratch_size();
            let host = ExclusiveSharedMemory::new(size).unwrap().build().0;
            let code = size - 4096;
            // 16-bit guest: publish BX to DS:[DI], then OUT the zero EAX.
            host.copy_from_slice(&[0x89, 0x1d, 0x66, 0xe7, 109], code)
                .unwrap();
            let requests: Vec<_> = (0..count)
                .map(|id| virtq::tests::prepare_echo(&layout, &host, id))
                .collect();
            let (queues, h2g, window, _) =
                virtq::bind_smp_queues(&layout, &host, host.acquire_scratch_lease().unwrap())
                    .unwrap();
            let partition = Partition::new(&Kvm::new().unwrap(), count, window, 0, &cfg).unwrap();
            let epoch = partition.epoch.clone();
            let arrivals = Arc::new((std::sync::Mutex::new((0, false)), std::sync::Condvar::new()));
            let observed = arrivals.clone();
            let mut funcs = crate::HostFunctions::empty();
            funcs
                .register_concurrent_host_function("echo", move |value: u32| {
                    let (lock, cv) = &*arrivals;
                    let mut n = lock.lock().unwrap();
                    n.0 += 1;
                    cv.notify_all();
                    let (n, _) = cv
                        .wait_timeout_while(n, Duration::from_secs(5), |n| {
                            n.0 < count || (cancel && !n.1)
                        })
                        .unwrap();
                    assert_eq!(n.0, count);
                    assert!(!cancel || n.1);
                    Ok(value + 10)
                })
                .unwrap();
            let registry = funcs.into_inner();
            let mut checks = Vec::new();
            let cpus: Vec<_> = (0..count)
                .map(|id| partition.cpu(id as u8).unwrap())
                .collect();
            std::thread::scope(|scope| {
                for (id, ((mut cpu, queue), (addr, flags, check))) in
                    cpus.into_iter().zip(queues).zip(requests).enumerate()
                {
                    checks.push(check);
                    let mut sregs = cpu.fd.get_sregs().unwrap();
                    sregs.cs.base = code as u64;
                    sregs.cs.selector = 0;
                    sregs.ds.base = (addr & !15) as u64;
                    cpu.fd.set_sregs(&sregs).unwrap();
                    cpu.fd
                        .set_regs(&kvm_regs {
                            rbx: flags.into(),
                            rdi: (addr & 15) as u64,
                            rflags: 2,
                            ..Default::default()
                        })
                        .unwrap();
                    cpu.runnable().unwrap();
                    let mut worker = epoch.admit(id, queue).unwrap();
                    let registry = &registry;
                    scope.spawn(move || {
                        let result = cpu.run_notification(
                            &mut worker,
                            registry,
                            layout.get_g2h_queue_dims(),
                            Duration::from_secs(3),
                        );
                        if cancel {
                            assert!(
                                result
                                    .unwrap_err()
                                    .to_string()
                                    .contains("SMP epoch is closed")
                            );
                        } else {
                            result.unwrap();
                        }
                    });
                }
                if cancel {
                    let (lock, cv) = &*observed;
                    let (mut state, _) = cv
                        .wait_timeout_while(lock.lock().unwrap(), Duration::from_secs(5), |n| {
                            n.0 < count
                        })
                        .unwrap();
                    assert_eq!(state.0, count);
                    partition
                        .cancel(std::time::Instant::now() + Duration::from_secs(1))
                        .unwrap();
                    assert!(host.clone().zero_in_place().is_err());
                    state.1 = true;
                    cv.notify_all();
                }
            });
            drop(partition);
            drop(h2g);
            let token = epoch.drain().unwrap();
            assert!(token.guards(&host));
            for check in checks {
                check(cancel);
            }
        }
    }

    #[test]
    #[ignore = "requires Linux x86-64 KVM with split irqchip"]
    fn two_cpu_partition_smoke() {
        run_partition(2);
    }

    #[test]
    #[ignore = "requires Linux x86-64 KVM with eight vCPUs"]
    fn three_to_eight_cpu_partition_smoke() {
        for count in 3..=8 {
            run_partition(count);
        }
    }

    fn run_partition(count: usize) {
        let host = ExclusiveSharedMemory::new(page_size::get())
            .unwrap()
            .build()
            .0;
        // Real mode: increment the shared word and exit. The second increment
        // must not execute while retiring the first OUT.
        host.copy_from_slice(
            &[
                0xf0, 0xff, 0x06, 0x00, 0x03, 0xe6, 0xe9, 0xf0, 0xff, 0x06, 0x02, 0x03, 0xe6, 0xeb,
            ],
            0x100,
        )
        .unwrap();
        host.copy_from_slice(&[0xe6, 0xea, 0xf4, 0xeb, 0xfd], 0x140)
            .unwrap();
        let mut windows = host
            .partition(host.acquire_scratch_lease().unwrap(), &[0..512, 512..1024])
            .unwrap();
        let partition = Partition::new(
            &Kvm::new().unwrap(),
            count,
            windows.remove(0),
            0,
            &Default::default(),
        )
        .unwrap();
        let mut cpus = Vec::new();
        let epoch = partition.epoch.clone();
        for id in 0..count as u8 {
            let cpu = partition.cpu(id).unwrap();
            let mut sregs = cpu.fd.get_sregs().unwrap();
            sregs.cs.base = 0;
            sregs.cs.selector = 0;
            cpu.fd.set_sregs(&sregs).unwrap();
            cpu.fd
                .set_regs(&kvm_regs {
                    rip: 0x100,
                    rax: id.into(),
                    rflags: 2,
                    ..Default::default()
                })
                .unwrap();
            cpu.runnable().unwrap();
            cpus.push(cpu);
        }
        let start = std::sync::Barrier::new(count);
        let (entered, ready) = std::sync::mpsc::channel();
        let (release, callback) = std::sync::mpsc::channel();
        let mut callback = Some(callback);
        let kicks = &partition.kicks;
        std::thread::scope(|s| {
            for (id, mut cpu) in cpus.into_iter().enumerate() {
                let start = &start;
                let mut worker = epoch.admit(id, windows[0].clone()).unwrap();
                let entered = entered.clone();
                let callback = if id == 0 { callback.take() } else { None };
                let epoch = &epoch;
                s.spawn(move || {
                    start.wait();
                    cpu.cycle(&mut worker, |exit, _| {
                        assert!(matches!(exit, VcpuExit::IoOut(0xe9, data) if data == [id as u8]));
                        Ok(())
                    })
                    .unwrap();
                    cpu.retire_io(&mut worker).unwrap();
                    if id != 0 {
                        if id % 2 == 1 { epoch.wake(id).unwrap(); }
                        assert_eq!(worker.wait_parked(Some(std::time::Instant::now() + std::time::Duration::from_millis(2))).unwrap(), if id % 2 == 1 { ParkExit::Woken } else { ParkExit::Deadline });
                    }
                    let mut regs = cpu.fd.get_regs().unwrap();
                    assert_eq!(regs.rip, 0x107);
                    regs.rip = 0x140;
                    cpu.fd.set_regs(&regs).unwrap();
                    cpu.cycle(&mut worker, |exit, _| {
                        assert!(matches!(exit, VcpuExit::IoOut(0xea, data) if data == [id as u8]));
                        if let Some(callback) = callback {
                            entered.send(()).unwrap();
                            callback.recv_timeout(std::time::Duration::from_secs(10)).unwrap();
                        }
                        Ok(())
                    })
                    .unwrap();
                    if id == 1 {
                        entered.send(()).unwrap();
                        let error = cpu.cycle(&mut worker, |exit, _| Err::<(),_>(new_error!("unexpected halt exit: {exit:?}"))).unwrap_err();
                        assert!(matches!(error, crate::HyperlightError::VmmSysError(e) if e.errno() == libc::EINTR));
                    } else if id > 1 {
                        cpu.retire_io(&mut worker).unwrap();
                        entered.send(()).unwrap();
                        assert_eq!(worker.wait_parked(None).unwrap(), ParkExit::Closed);
                    }
                });
            }
            drop(entered);
            for _ in 0..count {
                ready
                    .recv_timeout(std::time::Duration::from_secs(5))
                    .unwrap();
            }
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
            while kicks.targets[1].lock().is_none() {
                assert!(std::time::Instant::now() < deadline);
                std::thread::yield_now();
            }
            boot::with_interrupt(&partition, |handle| assert!(handle.kill()));
            assert!(host.acquire_scratch_lease().is_err());
            release.send(()).unwrap();
        });
        assert_eq!(epoch.close(), 0);
        drop(partition);
        drop(windows);
        let reservation = epoch.drain().unwrap();
        assert!(reservation.guards(&host));
        assert_eq!(host.read::<u16>(0x300).unwrap(), count as u16);
        assert_eq!(host.read::<u16>(0x302).unwrap(), 0);
    }
}
