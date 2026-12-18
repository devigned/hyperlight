// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The Hyperlight Authors.

//! Multi-vCPU Linux Microsoft Hypervisor (`MSHV`) partition, signal kicks,
//! LAPIC / IPI delivery, and long-mode vCPU initialization.

mod boot;
mod image;

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

pub(crate) use boot::SmpSandbox;
pub use image::SealedMshvSmpInitrd;
use mshv_bindings::{
    DebugRegisters, LapicState, MSHV_PT_BIT_LAPIC, MSHV_SET_MEM_BIT_EXECUTABLE,
    MSHV_SET_MEM_BIT_WRITABLE, SpecialRegisters, StandardRegisters, XSave, Xcrs,
    hv_interrupt_type_HV_X64_INTERRUPT_TYPE_FIXED,
    hv_partition_property_code_HV_PARTITION_PROPERTY_SYNTHETIC_PROC_FEATURES,
    hv_partition_synthetic_processor_features, hv_register_assoc,
    hv_register_name_HV_X64_REGISTER_APIC_BASE, hv_register_name_HV_X64_REGISTER_CR8,
    hv_register_value, mshv_create_partition_v2, mshv_user_mem_region,
    msr_to_hv_reg_name as mshv_msr_to_hv_reg_name,
};
use mshv_ioctls::{InterruptRequest, Mshv, VcpuFd, VmFd};
use parking_lot::Mutex;

use crate::hypervisor::epoch::{Epoch, EpochKicker, IpiPacer, IpiPrep};
use crate::hypervisor::regs::{
    CommonRegisters, CommonSpecialRegisters, FP_CONTROL_WORD_DEFAULT, MSR_TSC_AUX, MXCSR_DEFAULT,
};
use crate::hypervisor::virtual_machine::x86_64::smp_common::{
    cpl0_syscall_msrs, init_x86_smp_lapic_page,
};
use crate::mem::shared_mem::{HostSharedMemory, ReadonlySharedMemory, SharedMemory};
use crate::{Result, new_error};

#[derive(Clone, Copy, Debug, Default)]
struct VcpuExitStats {
    pub(super) vm_exits: u64,
    pub(super) virtq_notify_exits: u64,
    pub(super) halt_exits: u64,
    pub(super) start_vcpu_exits: u64,
    pub(super) send_ipi_exits: u64,
    pub(super) park_vcpu_exits: u64,
    pub(super) kick_eintr_exits: u64,
    pub(super) signal_msis: u64,
    pub(super) coalesced_ipis: u64,
}

impl VcpuExitStats {
    fn fold_into(&self, dst: &mut crate::sandbox::snapshot::KvmSmpExitStats) {
        dst.vm_exits += self.vm_exits;
        dst.virtq_notify_exits += self.virtq_notify_exits;
        dst.halt_exits += self.halt_exits;
        dst.start_vcpu_exits += self.start_vcpu_exits;
        dst.send_ipi_exits += self.send_ipi_exits;
        dst.park_vcpu_exits += self.park_vcpu_exits;
        dst.kick_eintr_exits += self.kick_eintr_exits;
        dst.signal_msis += self.signal_msis;
        dst.coalesced_ipis += self.coalesced_ipis;
    }
}

struct MshvKicks {
    signal: libc::c_int,
    non_kill_fenced: AtomicBool,
    tombstoned: AtomicBool,
    targets: Vec<Mutex<Option<usize>>>,
}

impl MshvKicks {
    fn require_unblocked(&self) -> Result<()> {
        if self.tombstoned.load(Ordering::Acquire) {
            return Err(new_error!(
                "SMP kick channel belongs to a retired partition"
            ));
        }
        let mut mask = std::mem::MaybeUninit::uninit();
        // SAFETY: A null set queries this thread's signal mask into valid storage.
        let rc = unsafe {
            libc::pthread_sigmask(libc::SIG_SETMASK, std::ptr::null(), mask.as_mut_ptr())
        };
        if rc != 0 {
            return Err(std::io::Error::from_raw_os_error(rc).into());
        }
        // SAFETY: `pthread_sigmask` initialized `mask` and `self.signal` is valid.
        if unsafe { libc::sigismember(mask.as_ptr(), self.signal) } != 0 {
            return Err(new_error!("SMP worker blocks its MSHV interrupt signal"));
        }
        Ok(())
    }

    fn fence_non_kill(&self) {
        self.non_kill_fenced.store(true, Ordering::Release);
    }

    fn reset_for_epoch(&self) -> Result<()> {
        if self.tombstoned.load(Ordering::Acquire) {
            return Err(new_error!("retired SMP partition cannot start a new epoch"));
        }
        self.non_kill_fenced.store(false, Ordering::Release);
        Ok(())
    }

    fn send(&self, mask: u8) -> Result<()> {
        if self.tombstoned.load(Ordering::Acquire) || self.non_kill_fenced.load(Ordering::Acquire) {
            return Err(new_error!(
                "non-kill SMP kicks are fenced after AllEffectsSettled"
            ));
        }
        self.send_raw(mask)
    }

    fn send_raw(&self, mask: u8) -> Result<()> {
        for (id, slot) in self.targets.iter().enumerate() {
            if mask & (1 << id) == 0 {
                continue;
            }
            let target = slot.lock();
            if let Some(thread) = *target {
                // SAFETY: `Registered` clears the slot before the worker thread exits.
                let rc = unsafe { libc::pthread_kill(thread as libc::pthread_t, self.signal) };
                if rc != 0 {
                    return Err(new_error!(
                        "kick MSHV vCPU {id}: {}",
                        std::io::Error::from_raw_os_error(rc)
                    ));
                }
            }
        }
        Ok(())
    }
}

impl EpochKicker for MshvKicks {
    fn send_kick(&self, mask: u8) -> Result<()> {
        if self.tombstoned.load(Ordering::Acquire) {
            return Ok(());
        }
        self.send_raw(mask)
    }

    fn tombstone_kicks(&self) {
        self.tombstoned.store(true, Ordering::Release);
        self.non_kill_fenced.store(true, Ordering::Release);
    }

    #[cfg(all(test, not(loom)))]
    fn has_target(&self, id: usize) -> bool {
        self.targets
            .get(id)
            .is_some_and(|slot| slot.lock().is_some())
    }
}

struct Registered<'a>(&'a Mutex<Option<usize>>);

impl Drop for Registered<'_> {
    fn drop(&mut self) {
        *self.0.lock() = None;
    }
}

pub(super) fn mshv_smp_synthetic_features() -> u64 {
    let mut bf = mshv_bindings::hv_partition_synthetic_processor_features__bindgen_ty_1::default();
    bf.set_hypervisor_present(1);
    bf.set_hv1(1);
    bf.set_access_hypercall_regs(1);
    bf.set_tb_flush_hypercalls(1);
    bf.set_notify_long_spin_wait(1);
    let features = hv_partition_synthetic_processor_features {
        __bindgen_anon_1: bf,
    };
    // SAFETY: `features` is an 8-byte plain integer/bitfield union initialized above.
    unsafe { features.as_uint64[0] }
}

struct Partition {
    // Field order governs `Drop`: `vm` closes the partition file descriptor
    // before `image`, `initrd`, and `scratch` unmap pinned host memory.
    vm: Arc<VmFd>,
    image: Option<image::Backing>,
    initrd: Option<ReadonlySharedMemory>,
    scratch_gpa: u64,
    scratch: HostSharedMemory,
    count: usize,
    xcomp_bv: [u8; 8],
    ipi_pacers: Arc<[Mutex<IpiPacer>]>,
    kicks: Arc<MshvKicks>,
    epoch: Arc<Epoch>,
}

impl Partition {
    fn reset_ipi_pacers(&self) {
        for pacer in &*self.ipi_pacers {
            pacer.lock().reset();
        }
    }

    #[cfg(crashdump)]
    fn into_crash_backings(mut self) -> Option<(image::Backing, HostSharedMemory)> {
        let backing = self.image.take()?;
        let Self {
            vm,
            initrd,
            scratch,
            ..
        } = self;
        drop((vm, initrd));
        Some((backing, scratch))
    }

    fn send_ipi(
        vm: &VmFd,
        epoch: &Arc<Epoch>,
        count: usize,
        payload: u32,
        stats: &mut VcpuExitStats,
    ) -> Result<Option<(usize, crate::hypervisor::epoch::Worker<'static, ()>)>> {
        let target = payload & 0xffff;
        let vector = payload >> 16;
        if target >= count as u32 || !(32..=255).contains(&vector) {
            return Err(new_error!(
                "invalid physical IPI target {target} or vector {vector}"
            ));
        }
        let pre_gen = match epoch.prepare_ipi(target as usize, vector as u8)? {
            IpiPrep::Coalesced(activated) => {
                stats.coalesced_ipis += 1;
                return Ok(activated.map(|w| (target as usize, w)));
            }
            IpiPrep::Send { pre_gen } => pre_gen,
        };
        vm.request_virtual_interrupt(&InterruptRequest {
            interrupt_type: hv_interrupt_type_HV_X64_INTERRUPT_TYPE_FIXED,
            apic_id: u64::from(target),
            vector,
            level_triggered: false,
            logical_destination_mode: false,
            long_mode: false,
        })
        .map_err(|e| new_error!("MSHV request_virtual_interrupt({target}, {vector}): {e}"))?;
        stats.signal_msis += 1;
        let activated = epoch.wake_or_activate(target as usize, Some((vector as u8, pre_gen)))?;
        Ok(activated.map(|w| (target as usize, w)))
    }

    #[allow(deprecated)]
    pub(super) fn new(
        mshv: &Mshv,
        count: usize,
        scratch: HostSharedMemory,
        scratch_gpa: u64,
        config: &crate::sandbox::SandboxConfiguration,
        #[cfg(gdb)] enable_debug_intercepts: bool,
    ) -> Result<(Self, Vec<VcpuFd>)> {
        if !(2..=8).contains(&count) {
            return Err(new_error!("unsupported MSHV SMP vCPU count {count}"));
        }
        crate::signal_handlers::setup_signal_handlers(config)?;
        let signal =
            libc::SIGRTMIN() + libc::c_int::from(config.get_interrupt_vcpu_sigrtmin_offset());
        if signal > libc::SIGRTMAX() {
            return Err(new_error!("invalid MSHV SMP interrupt signal {signal}"));
        }

        let pr = mshv_create_partition_v2 {
            pt_flags: 1u64 << MSHV_PT_BIT_LAPIC,
            ..Default::default()
        };
        let vm = mshv
            .create_vm_with_args(&pr)
            .map_err(|e| new_error!("create MSHV SMP partition: {e}"))?;
        let features_u64 = mshv_smp_synthetic_features();
        vm.set_partition_property(
            hv_partition_property_code_HV_PARTITION_PROPERTY_SYNTHETIC_PROC_FEATURES,
            features_u64,
        )
        .map_err(|e| new_error!("set MSHV SMP synthetic features: {e}"))?;
        vm.initialize()
            .map_err(|e| new_error!("initialize MSHV SMP partition: {e}"))?;

        #[cfg(gdb)]
        if enable_debug_intercepts {
            use mshv_bindings::{
                HV_INTERCEPT_ACCESS_MASK_EXECUTE, hv_intercept_parameters,
                hv_intercept_type_HV_INTERCEPT_TYPE_EXCEPTION, mshv_install_intercept,
            };

            use crate::hypervisor::gdb::arch::{BP_EX_ID, DB_EX_ID};

            for vector in [DB_EX_ID, BP_EX_ID] {
                vm.install_intercept(mshv_install_intercept {
                    access_type_mask: HV_INTERCEPT_ACCESS_MASK_EXECUTE,
                    intercept_type: hv_intercept_type_HV_INTERCEPT_TYPE_EXCEPTION,
                    intercept_parameter: hv_intercept_parameters {
                        exception_vector: vector as u16,
                    },
                })
                .map_err(|e| new_error!("install MSHV SMP debug intercept ({vector}): {e}"))?;
            }
        }

        let scratch_region = mshv_user_mem_region {
            guest_pfn: scratch_gpa / hyperlight_common::vmem::PAGE_SIZE as u64,
            size: scratch.mem_size() as u64,
            userspace_addr: scratch.base_addr() as u64,
            flags: (1 << MSHV_SET_MEM_BIT_WRITABLE) | (1 << MSHV_SET_MEM_BIT_EXECUTABLE),
            ..Default::default()
        };
        vm.map_user_memory(scratch_region)
            .map_err(|e| new_error!("map MSHV SMP scratch: {e}"))?;

        let mut vcpus = Vec::with_capacity(count);
        for id in 0..count {
            let fd = vm
                .create_vcpu(id as u8)
                .map_err(|e| new_error!("create MSHV SMP vCPU {id}: {e}"))?;
            let leaf1 = fd
                .get_cpuid_values(1, 0, 1, 0)
                .map_err(|e| new_error!("query MSHV SMP CPUID.01H for vCPU {id}: {e}"))?;
            if (leaf1[1] >> 24) != id as u32 {
                return Err(new_error!(
                    "MSHV SMP CPUID.01H initial APIC ID {} != vCPU {id}",
                    leaf1[1] >> 24
                ));
            }
            vcpus.push(fd);
        }

        let xsave0 = vcpus[0]
            .get_xsave()
            .map_err(|e| new_error!("read initial MSHV XSAVE: {e}"))?;
        let mut xcomp_bv = [0u8; 8];
        xcomp_bv.copy_from_slice(&xsave0.buffer[520..528]);

        let epoch = Arc::new(Epoch::new(count, &scratch)?);
        let ipi_pacers: Vec<Mutex<IpiPacer>> = (0..count)
            .map(|_| Mutex::new(IpiPacer::default()))
            .collect();
        let kicks = Arc::new(MshvKicks {
            signal,
            non_kill_fenced: AtomicBool::new(false),
            tombstoned: AtomicBool::new(false),
            targets: (0..count).map(|_| Mutex::new(None)).collect(),
        });

        Ok((
            Self {
                vm: Arc::new(vm),
                image: None,
                initrd: None,
                scratch_gpa,
                scratch,
                count,
                xcomp_bv,
                ipi_pacers: ipi_pacers.into(),
                kicks,
                epoch,
            },
            vcpus,
        ))
    }
}

pub(super) fn boot_long_mode(
    fd: &VcpuFd,
    xcomp_bv: [u8; 8],
    id: u8,
    root: u64,
    regs: &CommonRegisters,
    gs_base: u64,
    cpl0_syscall_entry: Option<u64>,
) -> Result<()> {
    let mut sregs = CommonSpecialRegisters::standard_64bit_defaults(root);
    sregs.apic_base =
        hyperlight_common::layout::XAPIC_BASE_GPA | if id == 0 { 0x900 } else { 0x800 };
    sregs.gs.base = gs_base;
    let mshv_sregs: SpecialRegisters = (&sregs).into();
    fd.set_sregs(&mshv_sregs)
        .map_err(|e| new_error!("set MSHV SMP sregs for vCPU {id}: {e}"))?;

    fd.set_xcrs(&Xcrs { xcr0: 1 })
        .map_err(|e| new_error!("set MSHV SMP XCR0 for vCPU {id}: {e}"))?;

    let mut xsave = XSave::default();
    xsave.buffer[520..528].copy_from_slice(&xcomp_bv);
    xsave.buffer[0..2].copy_from_slice(&FP_CONTROL_WORD_DEFAULT.to_le_bytes());
    xsave.buffer[24..28].copy_from_slice(&MXCSR_DEFAULT.to_le_bytes());
    xsave.buffer[512..520].copy_from_slice(&0x3u64.to_le_bytes());
    fd.set_xsave(&xsave)
        .map_err(|e| new_error!("set MSHV SMP XSAVE for vCPU {id}: {e}"))?;

    let mut lapic: LapicState = fd
        .get_lapic()
        .map_err(|e| new_error!("read MSHV SMP LAPIC for vCPU {id}: {e}"))?;
    // SAFETY: `[c_char; 1024]` and `[u8; 1024]` have identical size and alignment.
    let lapic_bytes: &mut [u8; 1024] = unsafe { &mut *(&raw mut lapic.regs).cast::<[u8; 1024]>() };
    init_x86_smp_lapic_page(lapic_bytes, id);
    fd.set_lapic(&lapic)
        .map_err(|e| new_error!("set MSHV SMP LAPIC for vCPU {id}: {e}"))?;

    fd.set_debug_regs(&DebugRegisters::default())
        .map_err(|e| new_error!("clear MSHV SMP debug regs for vCPU {id}: {e}"))?;

    let tsc_aux_reg = mshv_msr_to_hv_reg_name(MSR_TSC_AUX)
        .map_err(|e| new_error!("map MSR_TSC_AUX to MSHV reg: {e}"))?;
    let mut msr_assocs = Vec::with_capacity(6);
    msr_assocs.push(hv_register_assoc {
        name: hv_register_name_HV_X64_REGISTER_APIC_BASE,
        value: hv_register_value {
            reg64: sregs.apic_base,
        },
        ..Default::default()
    });
    msr_assocs.push(hv_register_assoc {
        name: hv_register_name_HV_X64_REGISTER_CR8,
        value: hv_register_value { reg64: 0 },
        ..Default::default()
    });
    msr_assocs.push(hv_register_assoc {
        name: tsc_aux_reg,
        value: hv_register_value {
            reg64: u64::from(id),
        },
        ..Default::default()
    });
    if let Some(entry) = cpl0_syscall_entry {
        for (msr_idx, val) in cpl0_syscall_msrs(entry) {
            let name = mshv_msr_to_hv_reg_name(msr_idx)
                .map_err(|e| new_error!("map CPL0 MSR {msr_idx:#x}: {e}"))?;
            msr_assocs.push(hv_register_assoc {
                name,
                value: hv_register_value { reg64: val },
                ..Default::default()
            });
        }
    }
    fd.set_reg(&msr_assocs)
        .map_err(|e| new_error!("set MSHV SMP MSRs for vCPU {id}: {e}"))?;

    // Hyper-V initializes non-BSP VPs in `WaitForSipi` when `MSHV_PT_BIT_LAPIC`
    // is enabled; clear `vcpu_events` so direct 64-bit AP entry is runnable.
    fd.set_vcpu_events(&mshv_bindings::VcpuEvents::default())
        .map_err(|e| new_error!("clear MSHV SMP vcpu_events for vCPU {id}: {e}"))?;

    let mshv_regs: StandardRegisters = regs.into();
    fd.set_regs(&mshv_regs)
        .map_err(|e| new_error!("set MSHV SMP GPRs for vCPU {id}: {e}"))
}

#[cfg(all(test, not(loom)))]
mod tests {
    use std::io::Write;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Barrier};
    use std::time::Duration;
    #[cfg(gdb)]
    use std::time::Instant;

    use hyperlight_common::flatbuffer_wrappers::function_call::{FunctionCall, FunctionCallType};
    use hyperlight_common::flatbuffer_wrappers::function_types::{
        FunctionCallResult, Value, ValueType, smallvec,
    };
    use hyperlight_common::stream::{DEFAULT_WINDOW, Mux, Side};
    use hyperlight_common::transport::PendingMessage;
    use sha2::{Digest, Sha256};

    use super::{SealedMshvSmpInitrd, mshv_smp_synthetic_features};
    use crate::SandboxBuilder;
    use crate::mem::layout::{
        KVM_SMP_HIGH_INITRD_GPA, KVM_SMP_HIGH_INITRD_LIMIT, KVM_SMP_INITRD_GPA,
    };

    #[test]
    fn synthetic_features_enable_hypercall_tlb_flush_and_spin_wait_only() {
        let bits = mshv_smp_synthetic_features();
        let expected = (1u64 << 0)  // hypervisor_present
            | (1u64 << 1)           // hv1
            | (1u64 << 7)           // access_hypercall_regs
            | (1u64 << 25)          // tb_flush_hypercalls
            | (1u64 << 27); // notify_long_spin_wait
        assert_eq!(bits, expected);
        // SynIC (bit 4) and synthetic timers (bit 5) remain disabled.
        assert_eq!(bits & ((1 << 4) | (1 << 5)), 0);
    }

    fn mshv_smp_fixture(extra: &[(&str, &str)], args: &[String]) -> Vec<u8> {
        let dir = tempfile::tempdir().unwrap();
        for (name, text) in extra {
            std::fs::write(dir.path().join(name), text).unwrap();
        }
        let path = dir.path().join("boot");
        let source = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../tests/smp_guest");
        let mut buf = Vec::new();
        let write_call = |name: &str, kind: FunctionCallType, out: &str, buf: &mut Vec<u8>| {
            let mut mux = Mux::new(Side::Host, DEFAULT_WINDOW);
            let call = FunctionCall::new(
                name.into(),
                smallvec![Value::UInt(7)],
                kind,
                &[ValueType::UInt],
            );
            let pending = PendingMessage::new_call(call, 1, &mut mux).unwrap();
            let msg = pending.encode(buf).unwrap();
            std::fs::write(
                dir.path().join(out),
                msg.chunks().flatten().copied().collect::<Vec<_>>(),
            )
            .unwrap();
            drop(msg);
            pending.settle(Ok(())).unwrap();
        };
        let write_reply = |val: u32, out: &str, buf: &mut Vec<u8>| {
            let mut mux = Mux::new(Side::Host, DEFAULT_WINDOW);
            let result = FunctionCallResult::new(Ok(smallvec![Value::UInt(val)]));
            let pending = PendingMessage::new_result(result, 1, &mut mux).unwrap();
            let msg = pending.encode(buf).unwrap();
            std::fs::write(
                dir.path().join(out),
                msg.chunks().flatten().copied().collect::<Vec<_>>(),
            )
            .unwrap();
            drop(msg);
            pending.settle(Ok(())).unwrap();
        };
        write_call("echo", FunctionCallType::Host, "request.bin", &mut buf);
        write_reply(17, "reply.bin", &mut buf);
        write_call("step", FunctionCallType::Guest, "step.bin", &mut buf);
        write_call("spin", FunctionCallType::Guest, "spin.bin", &mut buf);
        write_reply(18, "reply2.bin", &mut buf);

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
            "cc failed: {}",
            String::from_utf8_lossy(&cc.stderr)
        );
        std::fs::read(path).unwrap()
    }

    #[test]
    fn sealed_initrd_digest_parity_bounds_and_file_streaming() {
        assert!(SealedMshvSmpInitrd::new(&[]).is_err());

        let unaligned_len = 3 * 4096 + 137;
        let mut raw = vec![0u8; unaligned_len];
        for (i, b) in raw.iter_mut().enumerate() {
            if !(4096..8192).contains(&i) {
                *b = ((i * 31 + 7) & 0xff) as u8;
            }
        }
        let mut expected_padded = raw.clone();
        expected_padded.resize(4 * 4096, 0);
        let expected_sha: [u8; 32] = Sha256::digest(&expected_padded).into();

        let from_mem = SealedMshvSmpInitrd::new(&raw).unwrap();
        assert_eq!(from_mem.orig_len(), unaligned_len);
        assert_eq!(from_mem.padded_len(), 4 * 4096);
        assert_eq!(from_mem.padded_sha256(), expected_sha);
        assert_eq!(from_mem.as_padded_slice(), expected_padded.as_slice());

        let mut tmp = tempfile::NamedTempFile::new().unwrap();
        tmp.write_all(&raw).unwrap();
        tmp.flush().unwrap();
        let from_file = SealedMshvSmpInitrd::from_file(tmp.path()).unwrap();
        assert_eq!(from_file.orig_len(), from_mem.orig_len());
        assert_eq!(from_file.padded_len(), from_mem.padded_len());
        assert_eq!(from_file.padded_sha256(), expected_sha);
        assert_eq!(from_file.as_padded_slice(), expected_padded.as_slice());

        let empty_tmp = tempfile::NamedTempFile::new().unwrap();
        assert!(SealedMshvSmpInitrd::from_file(empty_tmp.path()).is_err());

        let oversized_tmp = tempfile::NamedTempFile::new().unwrap();
        oversized_tmp
            .as_file()
            .set_len(KVM_SMP_HIGH_INITRD_LIMIT + 1)
            .unwrap();
        assert!(SealedMshvSmpInitrd::from_file(oversized_tmp.path()).is_err());
    }

    #[test]
    #[ignore = "requires Linux x86-64 /dev/mshv and a native ELF assembler"]
    fn mshv_smp_boot_and_ipi_across_2_4_8_vcpus() {
        let elf = mshv_smp_fixture(&[], &[]);
        for count in [2usize, 4, 8] {
            let echo_calls = Arc::new(AtomicUsize::new(0));
            let echo_ref = echo_calls.clone();

            let mut sbox = SandboxBuilder::from_bytes(elf.clone())
                .scratch_size(0x20_0000)
                .num_vcpus(count as u32)
                .unwrap()
                .concurrent_host_function("echo", move |v: u32| -> u32 {
                    echo_ref.fetch_add(1, Ordering::Relaxed);
                    v + 10
                })
                .build_mshv_smp(Duration::from_secs(5))
                .unwrap();

            assert_eq!(echo_calls.load(Ordering::Relaxed), count);
            let boot_stats = sbox.mshv_smp_exit_stats().unwrap();
            assert_eq!(boot_stats.start_vcpu_exits, (count - 1) as u64);
            assert_eq!(boot_stats.halt_exits, 1);
            assert_eq!(boot_stats.virtq_notify_exits, count as u64);
            assert!(boot_stats.signal_msis >= (count as u64 - 1));
            assert!(boot_stats.park_vcpu_exits >= 2 * (count as u64 - 1));

            let res1: u32 = sbox.call("step", 7u32).unwrap();
            assert_eq!(res1, 17);
            let res2: u32 = sbox.call("step", 7u32).unwrap();
            assert_eq!(res2, 18);
        }
    }

    #[test]
    #[ignore = "requires Linux x86-64 /dev/mshv and a native ELF assembler"]
    fn mshv_smp_cpl0_syscalls_sealed_initrd_and_kill_reuse() {
        let mut initrd_raw = vec![0u8; (16 << 20) + 513];
        initrd_raw[0] = 3;
        *initrd_raw.last_mut().unwrap() = 7;
        let sealed_high = SealedMshvSmpInitrd::new(&initrd_raw).unwrap();

        let elf = mshv_smp_fixture(
            &[],
            &[
                "-DTEST_CPL0_SYSCALL=1".into(),
                format!("-DTEST_INITRD_GPA={KVM_SMP_HIGH_INITRD_GPA}ULL"),
                format!("-DTEST_INITRD_LEN={}ULL", initrd_raw.len()),
            ],
        );

        let spin_entered = Arc::new(Barrier::new(2));
        let spin_ref = spin_entered.clone();
        let booted = Arc::new(AtomicUsize::new(0));
        let booted_ref = booted.clone();

        let mut sbox = SandboxBuilder::from_bytes(elf.clone())
            .scratch_size(0x20_0000)
            .num_vcpus(4)
            .unwrap()
            .concurrent_host_function("echo", move |v: u32| -> u32 {
                if booted_ref.load(Ordering::Acquire) == 1 {
                    spin_ref.wait();
                }
                v + 10
            })
            .build_mshv_smp_with_sealed_initrd(
                Duration::from_secs(5),
                Some((KVM_SMP_HIGH_INITRD_GPA, sealed_high)),
                true,
            )
            .unwrap();

        let step1: u32 = sbox.call("step", 7u32).unwrap();
        assert_eq!(step1, 17);

        booted.store(1, Ordering::Release);
        let handle = sbox.interrupt_handle();
        let killer = std::thread::spawn(move || {
            spin_entered.wait();
            std::thread::sleep(Duration::from_millis(10));
            assert!(handle.kill());
        });
        let err = sbox.call::<u32>("spin", 7u32).unwrap_err();
        assert!(matches!(
            err,
            crate::HyperlightError::ExecutionCanceledByHost()
        ));
        killer.join().unwrap();
        drop(sbox);

        let mut low_raw = vec![0u8; 8197];
        low_raw[0] = 3;
        *low_raw.last_mut().unwrap() = 7;
        let low_elf = mshv_smp_fixture(
            &[],
            &[
                format!("-DTEST_INITRD_GPA={KVM_SMP_INITRD_GPA}ULL"),
                format!("-DTEST_INITRD_LEN={}ULL", low_raw.len()),
            ],
        );
        let mut sbox8 = SandboxBuilder::from_bytes(low_elf)
            .scratch_size(0x20_0000)
            .num_vcpus(8)
            .unwrap()
            .concurrent_host_function("echo", |v: u32| v + 10)
            .build_mshv_smp_with_initrd(Duration::from_secs(5), KVM_SMP_INITRD_GPA, low_raw)
            .unwrap();
        let ok8: u32 = sbox8.call("step", 7u32).unwrap();
        assert_eq!(ok8, 17);
    }

    #[cfg(crashdump)]
    #[test]
    #[ignore = "requires Linux x86-64 /dev/mshv and a native ELF assembler"]
    fn mshv_smp_crashdump_2_4_vcpus_explicit_and_post_fault() {
        let elf = mshv_smp_fixture(&[], &[]);
        for count in [2usize, 4] {
            let dir = tempfile::tempdir().unwrap();
            let mut sbox = SandboxBuilder::from_bytes(elf.clone())
                .scratch_size(0x20_0000)
                .num_vcpus(count as u32)
                .unwrap()
                .guest_core_dump(true)
                .concurrent_host_function("echo", |v: u32| v + 10)
                .build_mshv_smp(Duration::from_secs(5))
                .unwrap();
            let res: u32 = sbox.call("step", 7u32).unwrap();
            assert_eq!(res, 17);
            sbox.generate_crashdump_to_dir(dir.path()).unwrap();

            let core_path = std::fs::read_dir(dir.path())
                .unwrap()
                .filter_map(|e| e.ok().map(|e| e.path()))
                .find(|p| {
                    p.file_name()
                        .and_then(|s| s.to_str())
                        .is_some_and(|n| n.starts_with("hl_core_") && n.ends_with(".elf"))
                })
                .expect("expected hl_core_*.elf");
            let bytes = std::fs::read(core_path).unwrap();
            let parsed = goblin::elf::Elf::parse(&bytes).unwrap();
            assert_eq!(parsed.header.e_type, goblin::elf::header::ET_CORE);
            assert_eq!(parsed.header.e_machine, goblin::elf::header::EM_X86_64);
            let pr_count = parsed
                .iter_note_headers(&bytes)
                .unwrap()
                .filter_map(|n| n.ok())
                .filter(|n| n.name == "CORE" && n.n_type == 1)
                .count();
            assert_eq!(pr_count, count);
        }

        let crash_dir = tempfile::tempdir().unwrap();
        let mut crash_sbox = SandboxBuilder::from_bytes(elf)
            .scratch_size(0x20_0000)
            .num_vcpus(2)
            .unwrap()
            .guest_core_dump(true)
            .concurrent_host_function("echo", |v: u32| v + 10)
            .build_mshv_smp(Duration::from_secs(5))
            .unwrap();
        assert!(crash_sbox.call::<u32>("boom", 7u32).is_err());
        crash_sbox
            .generate_crashdump_to_dir(crash_dir.path())
            .unwrap();
    }

    #[cfg(gdb)]
    #[test]
    #[ignore = "requires Linux x86-64 /dev/mshv and a native ELF assembler"]
    fn mshv_smp_gdb_rsp_2_4_vcpu_all_stop_over_tcp() {
        use std::io::{Read, Write};
        use std::net::{TcpListener, TcpStream, ToSocketAddrs};

        use crate::sandbox::config::DebugInfo;

        let elf = mshv_smp_fixture(&[], &[]);
        let parsed = goblin::elf::Elf::parse(&elf).unwrap();
        let sym = |name: &str| -> u64 {
            parsed
                .syms
                .iter()
                .find_map(|s| (parsed.strtab.get_at(s.st_name) == Some(name)).then_some(s.st_value))
                .unwrap()
        };
        let sym_start = sym("_start");
        let sym_dispatch = sym("dispatch");
        let sym_on_ipi = sym("on_ipi");

        for count in [2usize, 4] {
            let port = TcpListener::bind("localhost:0")
                .unwrap()
                .local_addr()
                .unwrap()
                .port();
            let boot_done = Arc::new(Barrier::new(2));
            let boot_done_client = boot_done.clone();

            let client = std::thread::spawn(move || {
                let addrs: Vec<_> = ("localhost", port).to_socket_addrs().unwrap().collect();
                let deadline = Instant::now() + Duration::from_secs(10);
                let mut stream = loop {
                    if let Some(s) = addrs
                        .iter()
                        .find_map(|a| TcpStream::connect_timeout(a, Duration::from_millis(50)).ok())
                    {
                        break s;
                    }
                    assert!(Instant::now() < deadline, "GDB connect timed out");
                    std::thread::sleep(Duration::from_millis(10));
                };
                stream
                    .set_read_timeout(Some(Duration::from_secs(10)))
                    .unwrap();
                stream.set_nodelay(true).unwrap();

                let recv = |st: &mut TcpStream| -> String {
                    let mut b = [0u8; 1];
                    loop {
                        st.read_exact(&mut b).unwrap();
                        if b[0] == b'$' {
                            break;
                        }
                    }
                    let mut raw = Vec::new();
                    loop {
                        st.read_exact(&mut b).unwrap();
                        if b[0] == b'#' {
                            break;
                        }
                        raw.push(b[0]);
                    }
                    let mut csum = [0u8; 2];
                    st.read_exact(&mut csum).unwrap();
                    st.write_all(b"+").unwrap();
                    st.flush().unwrap();
                    let mut out = Vec::new();
                    let mut i = 0;
                    while i < raw.len() {
                        if raw[i] == b'*' && i + 1 < raw.len() && !out.is_empty() {
                            let prev = *out.last().unwrap();
                            out.extend(std::iter::repeat_n(prev, usize::from(raw[i + 1] - 29)));
                            i += 2;
                        } else {
                            out.push(raw[i]);
                            i += 1;
                        }
                    }
                    String::from_utf8(out).unwrap()
                };
                let send = |st: &mut TcpStream, cmd: &str| -> String {
                    let sum: u8 = cmd.bytes().fold(0u8, |a, x| a.wrapping_add(x));
                    st.write_all(format!("${cmd}#{sum:02x}").as_bytes())
                        .unwrap();
                    st.flush().unwrap();
                    recv(st)
                };

                let _ = send(&mut stream, "qSupported:multiprocess-;swbreak+;hwbreak+");
                let stop0 = send(&mut stream, "?");
                assert!(stop0.starts_with("T05") || stop0.starts_with("S05"));
                assert_eq!(send(&mut stream, "qfThreadInfo"), "m01");
                assert_eq!(send(&mut stream, "Hg1"), "OK");
                let g0 = send(&mut stream, "g");
                let parse_rip = |hex: &str| -> u64 {
                    let sub = &hex[16 * 16..17 * 16];
                    let mut bytes = [0u8; 8];
                    for (i, slot) in bytes.iter_mut().enumerate() {
                        *slot = u8::from_str_radix(&sub[i * 2..i * 2 + 2], 16).unwrap();
                    }
                    u64::from_le_bytes(bytes)
                };
                assert_eq!(parse_rip(&g0), sym_start);

                assert_eq!(send(&mut stream, &format!("Z0,{sym_dispatch:x},1")), "OK");
                stream.write_all(b"$vCont;c#a8").unwrap();
                stream.flush().unwrap();
                boot_done_client.wait();

                let sw = recv(&mut stream);
                assert!(sw.contains("T05") && sw.contains("thread:01;"));
                assert_eq!(send(&mut stream, &format!("z0,{sym_dispatch:x},1")), "OK");
                assert_eq!(send(&mut stream, &format!("Z1,{sym_on_ipi:x},1")), "OK");

                let hw = send(&mut stream, "vCont;c");
                assert!(hw.contains("T05") && hw.contains("hwbreak:"));
                let ap_tid = {
                    let after = hw.split("thread:").nth(1).unwrap();
                    u32::from_str_radix(after.split(';').next().unwrap(), 16).unwrap()
                };
                assert_eq!(send(&mut stream, &format!("z1,{sym_on_ipi:x},1")), "OK");
                let step = send(&mut stream, &format!("vCont;s:{ap_tid:x}"));
                assert!(step.contains("T05") && step.contains(&format!("thread:{ap_tid:02x};")));
                assert_eq!(send(&mut stream, "Hg2"), "OK");
                assert_eq!(send(&mut stream, &format!("Z0,{sym_dispatch:x},1")), "OK");
                assert_eq!(send(&mut stream, &format!("Z1,{sym_on_ipi:x},1")), "OK");
                assert_eq!(send(&mut stream, "D"), "OK");
            });

            let mut sbox = SandboxBuilder::from_bytes(elf.clone())
                .scratch_size(0x20_0000)
                .num_vcpus(count as u32)
                .unwrap()
                .guest_debug_info(DebugInfo { port })
                .concurrent_host_function("echo", |v: u32| v + 10)
                .build_mshv_smp(Duration::from_secs(10))
                .unwrap();
            boot_done.wait();
            assert_eq!(sbox.call::<u32>("step", 7u32).unwrap(), 17);
            client.join().unwrap();
            assert_eq!(sbox.call::<u32>("step", 7u32).unwrap(), 18);
        }
    }
}

#[cfg(all(test, not(loom), gdb, crashdump))]
#[path = "../../x86_64/smp_live_qual.rs"]
mod smp_live_qual;
