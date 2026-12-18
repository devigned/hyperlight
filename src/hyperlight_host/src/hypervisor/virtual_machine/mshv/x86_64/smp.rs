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
    // Keep `tb_flush_hypercalls` disabled (0): under `/dev/mshv` Root Scheduler,
    // `HvCallFlushVirtualAddress*` blocks inside `MSHV_RUN_VP` waiting for every
    // initialized VP in the partition, which deadlocks when peer VPs are parked in
    // userspace (`ParkVcpu` / dormant `ApPool`) or inside `InExit` host calls.
    // Leaving `tb_flush_hypercalls == 0` clears `RecommendUsingHypercallForRemoteFlush`
    // (`CPUID.0x40000004:EAX` bit 2) and fails `0x0002`/`0x0003` fast with
    // `HV_STATUS_ACCESS_DENIED` while keeping `HvCallNotifyLongSpinWait` (`0x10008`) live.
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
    fn synthetic_features_enable_hypercall_and_spin_wait_without_root_sched_tlb_deadlock() {
        let bits = mshv_smp_synthetic_features();
        let expected = (1u64 << 0)  // hypervisor_present
            | (1u64 << 1)           // hv1
            | (1u64 << 7)           // access_hypercall_regs
            | (1u64 << 27); // notify_long_spin_wait
        assert_eq!(bits, expected);
        // SynIC (bit 4), synthetic timers (bit 5), and `tb_flush_hypercalls` (bit 25) remain disabled.
        assert_eq!(bits & ((1 << 4) | (1 << 5) | (1 << 25)), 0);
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

    #[test]
    #[ignore = "requires Linux x86-64 /dev/mshv and a native ELF assembler"]
    fn mshv_smp_hypercall_tlb_flush_spin_wait_and_user_scratch() {
        use std::process::Command;
        use std::sync::atomic::{AtomicBool, AtomicU32};
        use std::time::Instant;

        let dir = tempfile::tempdir().unwrap();
        let mut buf = Vec::new();
        {
            let mut mux = Mux::new(Side::Host, DEFAULT_WINDOW);
            let res = FunctionCallResult::new(Ok(smallvec![Value::UInt(0x4d53_4856)]));
            let pending = PendingMessage::new_result(res, 1, &mut mux).unwrap();
            let msg = pending.encode(&mut buf).unwrap();
            std::fs::write(
                dir.path().join("reply_mshv.bin"),
                msg.chunks().flatten().copied().collect::<Vec<_>>(),
            )
            .unwrap();
            drop(msg);
            pending.settle(Ok(())).unwrap();
        }

        let asm = r#"
.section .note.hyperlight-features,"a",@note
.balign 4
.long 11, 16, 2
.asciz "Hyperlight"
.balign 4
.quad 1
.long 8, 0

.text
.global _start, ap_entry, _hyperlight_ap_resume, dispatch, bsp_halt_init, bsp_halt_call
_start:
    lea bsp_stack_top(%rip), %rsp
    lea bsp_tables(%rip), %rdi
    call setup_tables
    call c_bsp_boot
    ud2

dispatch:
    lea bsp_tables(%rip), %rdi
    call setup_tables
    call c_bsp_call
    ud2

bsp_halt_init:
    mov %rsi, %rsp
    mov %edi, %eax
    outl %eax, $108
    ud2

bsp_halt_call:
    xor %eax, %eax
    outl %eax, $108
    ud2

ap_entry:
    mov %rdi, %r12
    lea ap_tables(%rip), %rdi
    imul $4352, %r12, %rax
    add %rax, %rdi
    call setup_tables
    mov %r12, %rdi
    call c_ap_boot
    ud2

_hyperlight_ap_resume:
    mov %cr3, %rax
    mov %rax, %cr3
    sti
    nop
    cli
    xor %eax, %eax
    outl %eax, $112
    jmp _hyperlight_ap_resume

setup_tables:
    movabs $0x00af9b000000ffff, %rax
    mov %rax, 8(%rdi)
    movabs $0x00cf93000000ffff, %rax
    mov %rax, 16(%rdi)
    lea 64(%rdi), %rax
    movw $103, 24(%rdi)
    mov %ax, 26(%rdi)
    shr $16, %rax
    mov %al, 28(%rdi)
    movb $0x89, 29(%rdi)
    mov %ah, 31(%rdi)
    shr $16, %rax
    mov %eax, 32(%rdi)
    movw $104, 166(%rdi)
    sub $16, %rsp
    movw $39, (%rsp)
    mov %rdi, 2(%rsp)
    lgdt (%rsp)
    mov $16, %eax
    mov %ax, %ds
    mov %ax, %es
    mov %ax, %ss
    mov $24, %eax
    ltr %ax
    lea 256(%rdi), %rdi
    lea on_f4(%rip), %rax
    mov %ax, 0xf40(%rdi)
    movw $8, 0xf42(%rdi)
    movb $0x8e, 0xf45(%rdi)
    shr $16, %rax
    mov %ax, 0xf46(%rdi)
    shr $16, %rax
    mov %eax, 0xf48(%rdi)

    movw $4095, (%rsp)
    mov %rdi, 2(%rsp)
    lidt (%rsp)
    add $16, %rsp
    pushq $8
    lea 1f(%rip), %rax
    push %rax
    lretq
1:
    ret

on_f4:
    lock incl bsp_f4_irqs(%rip)
    push %rax
    mov $0xfee000b0, %eax
    movl $0, (%rax)
    pop %rax
    iretq

.section .rodata
.global reply_mshv, reply_mshv_len
reply_mshv: .incbin "reply_mshv.bin"
reply_mshv_end:
.balign 4
reply_mshv_len: .long reply_mshv_end - reply_mshv

.data
.global bsp_f4_irqs
.balign 4
bsp_f4_irqs: .long 0

.bss
.balign 16
.global stacks, bsp_stack_top
stacks: .skip 8 * 4096
.skip 8192
bsp_stack_top:
.balign 64
bsp_tables: .skip 4352
ap_tables: .skip 8 * 4352
"#;

        let c_src = r#"
#include <stdint.h>

#define META_TOP_END UINT64_C(0xfffffffffffff000)
#define SCRATCH_OFFSET UINT64_C(0xffffffeffffff000)
#define RING_OFF UINT64_C(0x22000)
#define HV_X64_MSR_GUEST_OS_ID 0x40000000u
#define HV_X64_MSR_HYPERCALL   0x40000001u

extern const unsigned char reply_mshv[];
extern const uint32_t reply_mshv_len;
extern void ap_entry(void);
extern void _hyperlight_ap_resume(void);
extern void dispatch(void);
extern void bsp_halt_init(uint64_t entry, uint64_t sp) __attribute__((noreturn));
extern void bsp_halt_call(void) __attribute__((noreturn));
extern unsigned char stacks[];
extern unsigned char bsp_stack_top[];

struct desc { uint64_t addr; uint32_t len; uint16_t id, flags; };
struct hv_flush_vas {
    uint64_t address_space;
    uint64_t flags;
    uint64_t processor_mask;
};
struct hv_flush_list {
    uint64_t address_space;
    uint64_t flags;
    uint64_t processor_mask;
    uint64_t gva_list[1];
};

static volatile uint32_t ap_checked;
static volatile uint32_t release_aps;
static volatile uint64_t hc_gva_saved;
static uint64_t percpu_slots[8];

static inline void outl_port(uint16_t port, uint32_t val) {
    __asm__ volatile ("outl %0, %1" :: "a"(val), "Nd"(port) : "memory");
}
static inline void wrmsr64(uint32_t msr, uint64_t val) {
    uint32_t lo = (uint32_t)val, hi = (uint32_t)(val >> 32);
    __asm__ volatile ("wrmsr" :: "c"(msr), "a"(lo), "d"(hi) : "memory");
}
static inline uint64_t rdmsr64(uint32_t msr) {
    uint32_t lo, hi;
    __asm__ volatile ("rdmsr" : "=a"(lo), "=d"(hi) : "c"(msr));
    return ((uint64_t)hi << 32) | lo;
}
static inline void cpuid_leaf(uint32_t leaf, uint32_t *a, uint32_t *b, uint32_t *c, uint32_t *d) {
    uint32_t idx = 0;
    __asm__ volatile ("cpuid" : "=a"(*a), "=b"(*b), "=c"(*c), "=d"(*d) : "a"(leaf), "c"(idx));
}
static inline uint64_t hv_do_hypercall(uint64_t hc_gva, uint64_t ctl, uint64_t in_gpa_or_rdx, uint64_t out_gpa_or_r8) {
    uint64_t status;
    __asm__ volatile (
        "call *%[page]"
        : "=a"(status), "+c"(ctl), "+d"(in_gpa_or_rdx), "+r"(out_gpa_or_r8)
        : [page] "r"(hc_gva)
        : "r9", "r10", "r11", "cc", "memory"
    );
    return status;
}

static uint64_t meta(unsigned off) {
    return *(const uint64_t *)(META_TOP_END - off);
}
static uint64_t scratch_base_gpa(void) {
    return UINT64_C(0x1000000000) - meta(0x08);
}
static uint64_t align_up(uint64_t n, unsigned a) {
    return (n + a - 1) & -(uint64_t)a;
}
static uint64_t arena(void) { return meta(0x38) + SCRATCH_OFFSET; }
static uint64_t ring_stride(unsigned off) { return align_up(16 * meta(off) + 8, 16); }
static uint64_t start_offset(void) {
    return align_up(meta(0x70) * ring_stride(0x40) + ring_stride(0x58), 64);
}
static uintptr_t start_block(unsigned id) {
    return arena() + start_offset() + 64 * id;
}
static volatile uint64_t *ipi_ctl_ptr(unsigned id) {
    return (volatile uint64_t *)(start_block(0) + 64 * meta(0x70) + 64 * (uint64_t)id);
}

static void make_scratch_page_rx(uint64_t gpa, uint64_t gva) {
    uint64_t table;
    __asm__ volatile ("mov %%cr3, %0" : "=r"(table));
    for (unsigned shift = 39; shift > 12; shift -= 9) {
        uint64_t *entries = (uint64_t *)(table + SCRATCH_OFFSET);
        uint64_t entry = entries[(gva >> shift) & 511];
        if (!(entry & 1) || (entry & 128))
            __builtin_trap();
        /* Clear NX on intermediate table entries so leaf execution is permitted! */
        if (entry & (UINT64_C(1) << 63)) {
            entry &= ~(UINT64_C(1) << 63);
            entries[(gva >> shift) & 511] = entry;
        }
        table = entry & UINT64_C(0x000ffffffffff000);
    }
    uint64_t *ptes = (uint64_t *)(table + SCRATCH_OFFSET);
    /* Stage-1 strict W^X: Present (1), RW = 0, NX = 0! */
    ptes[(gva >> 12) & 511] = gpa | 1;
    __asm__ volatile ("invlpg (%0)" :: "r"(gva) : "memory");
}

void c_ap_boot(uint64_t id) {
    __atomic_add_fetch(&ap_checked, 1, __ATOMIC_ACQ_REL);
    while (!__atomic_load_n(&release_aps, __ATOMIC_ACQUIRE))
        __asm__ volatile ("pause" ::: "memory");
    ipi_ctl_ptr((unsigned)id)[2] = 0;
    outl_port(112, 0);
    __builtin_trap();
}

void c_bsp_boot(void) {
    unsigned n = (unsigned)meta(0x70);
    uint32_t a, b, c, d;
    cpuid_leaf(0x40000000u, &a, &b, &c, &d);
    /* "Microsoft Hv" */
    if (a < 0x40000004u || b != 0x7263694du || c != 0x666f736fu || d != 0x76482074u)
        __builtin_trap();
    cpuid_leaf(0x40000003u, &a, &b, &c, &d);
    /* AccessHypercallMsrs = EAX bit 5 */
    if ((a & (1u << 5)) == 0)
        __builtin_trap();
    cpuid_leaf(0x40000004u, &a, &b, &c, &d);
    /* RecommendUsingHypercallForRemoteFlush (EAX bit 2) MUST be 0 under MSHV Root
     * Scheduler so guests never deadlock HvCallFlushVirtualAddress* on parked VPs! */
    if ((a & (1u << 2)) != 0)
        __builtin_trap();

    /* Carve two 4 KiB scratch frames: one R+X hypercall stub page, one R+W GPA flush input page. */
    uint64_t *alloc = (uint64_t *)(META_TOP_END - 0x10);
    uint64_t hc_gpa = *alloc;
    *alloc += 4096;
    uint64_t flush_gpa = *alloc;
    *alloc += 4096;
    uint64_t hc_gva = hc_gpa + SCRATCH_OFFSET;
    make_scratch_page_rx(hc_gpa, hc_gva);

    wrmsr64(HV_X64_MSR_GUEST_OS_ID, (UINT64_C(1) << 48) | (UINT64_C(1) << 16) | 1u);
    wrmsr64(HV_X64_MSR_HYPERCALL, hc_gpa | 1u);
    if ((rdmsr64(HV_X64_MSR_HYPERCALL) & 1u) == 0)
        __builtin_trap();
    if (*(const volatile uint8_t *)hc_gva == 0)
        __builtin_trap();

    hc_gva_saved = hc_gva;

    for (unsigned id = 1; id < n; ++id) {
        volatile uint64_t *blk = (volatile uint64_t *)start_block(id);
        blk[0] = (uint64_t)(uintptr_t)ap_entry;
        blk[1] = (uint64_t)(uintptr_t)_hyperlight_ap_resume;
        blk[2] = (uint64_t)(uintptr_t)(stacks + (uintptr_t)id * 4096);
        blk[3] = (uint64_t)(uintptr_t)&percpu_slots[id];
        blk[4] = 0;
        outl_port(110, id);
    }
    while (__atomic_load_n(&ap_checked, __ATOMIC_ACQUIRE) != n - 1)
        __asm__ volatile ("pause" ::: "memory");

    /* Part A (all VPs active in MSHV_RUN_VP): GPA-backed HvCallFlushVirtualAddressSpace
     * (0x0002) + rep HvCallFlushVirtualAddressList (0x0003) return HV_STATUS_SUCCESS (0)
     * across 2, 4, and 8 vCPUs with 0 PORT_SEND_IPI exits! */
    uint64_t peer_mask = ((UINT64_C(1) << n) - 1u) & ~UINT64_C(1);
    volatile struct hv_flush_vas *vas =
        (volatile struct hv_flush_vas *)(flush_gpa + SCRATCH_OFFSET);
    vas->address_space = 0;
    vas->flags = 0x2u;
    vas->processor_mask = peer_mask;
    {
        uint64_t ctl = 0x0002u, rdx = flush_gpa, st_vas;
        register uint64_t r8_out __asm__("r8") = 0;
        __asm__ volatile (
            "call *%[page]"
            : "=a"(st_vas), "+c"(ctl), "+d"(rdx), "+r"(r8_out)
            : [page] "r"(hc_gva)
            : "r9", "r10", "r11", "cc", "memory"
        );
        if ((st_vas & 0xffffu) != 0)
            __builtin_trap();
    }
    volatile struct hv_flush_list *fl =
        (volatile struct hv_flush_list *)(flush_gpa + SCRATCH_OFFSET);
    fl->address_space = 0;
    fl->flags = 0x2u;
    fl->processor_mask = peer_mask;
    fl->gva_list[0] = hc_gva & ~UINT64_C(0xfff);
    {
        uint64_t ctl = 0x0003u | (UINT64_C(1) << 32), rdx = flush_gpa, st_list;
        register uint64_t r8_out __asm__("r8") = 0;
        __asm__ volatile (
            "call *%[page]"
            : "=a"(st_list), "+c"(ctl), "+d"(rdx), "+r"(r8_out)
            : [page] "r"(hc_gva)
            : "r9", "r10", "r11", "cc", "memory"
        );
        if ((st_list & 0xffffu) != 0)
            __builtin_trap();
    }

    /* Release APs to park in host userspace, then verify fast HvCallNotifyLongSpinWait
     * (0x10008) succeeds in L0 Hyper-V even while peer VPs are parked! */
    __atomic_store_n(&release_aps, 1, __ATOMIC_RELEASE);
    register uint64_t r8_zero __asm__("r8") = 0;
    uint64_t st_spin;
    {
        uint64_t ctl = 0x10008u, rdx = 256u;
        __asm__ volatile (
            "call *%[page]"
            : "=a"(st_spin), "+c"(ctl), "+d"(rdx), "+r"(r8_zero)
            : [page] "r"(hc_gva)
            : "r9", "r10", "r11", "cc", "memory"
        );
    }
    if ((st_spin & 0xffffu) != 0)
        __builtin_trap();

    /* Record diagnostic success marker in user scratch at RING_OFF. */
    volatile uint32_t *ring_hdr =
        (volatile uint32_t *)(scratch_base_gpa() + RING_OFF + SCRATCH_OFFSET);
    ring_hdr[0] = 0x48535247u;
    ring_hdr[1] = n;

    uint64_t ring = arena() + ring_stride(0x40);
    volatile struct desc *q = (volatile struct desc *)ring;
    uint64_t pool = arena() + align_up(start_offset() + 128 * meta(0x70), 4096) + meta(0x48) * 4096;
    unsigned cap = (unsigned)meta(0x58);
    if (cap > 8) cap = 8;
    for (unsigned i = 0; i < cap; ++i) {
        q[i].addr = pool + i * meta(0x68);
        q[i].len = meta(0x68);
        q[i].id = i;
        __atomic_store_n(&q[i].flags, 0x82, __ATOMIC_RELEASE);
    }
    *(volatile uint64_t *)align_up(ring + 16 * meta(0x58) + 8, 8) = 1;
    bsp_halt_init((uint64_t)(uintptr_t)dispatch, (uint64_t)(uintptr_t)bsp_stack_top);
}

void c_bsp_call(void) {
    unsigned n = (unsigned)meta(0x70);
    uint64_t ring = arena() + ring_stride(0x40);
    volatile struct desc *h2g = (volatile struct desc *)ring;
    uint64_t pool = arena() + align_up(start_offset() + 128 * meta(0x70), 4096);
    const volatile unsigned char *in =
        (const volatile unsigned char *)(pool + meta(0x48) * 4096);
    uint32_t cid = *(const volatile uint32_t *)(in + 4);
    uint16_t old_flags = __atomic_load_n(&h2g[0].flags, __ATOMIC_ACQUIRE);
    __atomic_store_n(&h2g[0].flags, (old_flags & 0x8000) ? 0x8080 : 0x0000, __ATOMIC_RELEASE);

    /* Repeat fast HvCallNotifyLongSpinWait during call while APs are dormant/parked,
     * and wait on UserScratchHandle + 0xf4! */
    {
        uint64_t ctl = 0x10008u, rdx = 512u, st_spin;
        register uint64_t r8_out __asm__("r8") = 0;
        __asm__ volatile (
            "call *%[page]"
            : "=a"(st_spin), "+c"(ctl), "+d"(rdx), "+r"(r8_out)
            : [page] "r"(hc_gva_saved)
            : "r9", "r10", "r11", "cc", "memory"
        );
        if ((st_spin & 0xffffu) != 0)
            __builtin_trap();
    }

    volatile uint32_t *ring_hdr =
        (volatile uint32_t *)(scratch_base_gpa() + RING_OFF + SCRATCH_OFFSET);
    ipi_ctl_ptr(0)[2] = 0;
    __asm__ volatile ("cli" ::: "memory");
    while (__atomic_load_n(&ring_hdr[2], __ATOMIC_ACQUIRE) == 0) {
        outl_port(112, 0);
        __asm__ volatile ("sti; nop; cli" ::: "memory");
    }
    __atomic_store_n(&ring_hdr[3], 0x5afe0000u + n, __ATOMIC_RELEASE);

    volatile struct desc *g2h = (volatile struct desc *)arena();
    volatile unsigned char *out = (volatile unsigned char *)pool;
    for (unsigned j = 0; j < reply_mshv_len; ++j)
        out[j] = reply_mshv[j];
    *(volatile uint32_t *)(out + 4) = cid;
    g2h->addr = pool;
    g2h->len = reply_mshv_len;
    g2h->id = 0;
    __atomic_store_n(&g2h->flags, 0x80, __ATOMIC_RELEASE);
    bsp_halt_call();
}
"#;

        std::fs::write(dir.path().join("boot.S"), asm).unwrap();
        std::fs::write(dir.path().join("guest.c"), c_src).unwrap();
        let elf_out = dir.path().join("mshv_hc.elf");
        let st = Command::new("cc")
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
            .arg(&elf_out)
            .arg("boot.S")
            .arg("guest.c")
            .output()
            .unwrap();
        assert!(
            st.status.success(),
            "cc failed: {}",
            String::from_utf8_lossy(&st.stderr)
        );
        let elf = std::fs::read(&elf_out).unwrap();

        for count in [2u32, 4, 8] {
            let mut sbox = SandboxBuilder::from_bytes(elf.clone())
                .scratch_size(4 << 20)
                .num_vcpus(count)
                .unwrap()
                .build_mshv_smp(Duration::from_secs(5))
                .unwrap();

            let boot_stats = sbox.mshv_smp_exit_stats().unwrap();
            assert_eq!(
                boot_stats.send_ipi_exits, 0,
                "MSHV hypercall TLB flush must require 0 PORT_SEND_IPI exits"
            );

            let (scratch_base, user_limit) = sbox.user_scratch_gpa_bounds();
            let user_scratch = sbox.user_scratch_handle();
            let wake = sbox.smp_wake_handle();
            assert_eq!(user_scratch.gpa_bounds(), Some((scratch_base, user_limit)));

            let (magic, seen_n) = user_scratch
                .with_user_scratch(0x22_000, 32, |mem, off| {
                    Ok((mem.read::<u32>(off)?, mem.read::<u32>(off + 4)?))
                })
                .unwrap()
                .unwrap();
            assert_eq!((magic, seen_n), (0x4853_5247, count));

            let done = Arc::new(AtomicBool::new(false));
            let done_bg = done.clone();
            let us_bg = user_scratch.clone();
            let wk_bg = wake.clone();
            let bg = std::thread::spawn(move || {
                let deadline = Instant::now() + Duration::from_secs(5);
                let mut woke = false;
                while !done_bg.load(Ordering::Acquire) && Instant::now() < deadline {
                    let _ = us_bg
                        .with_user_scratch(0x22_000, 32, |mem, off| {
                            mem.store_atomic::<AtomicU32>(off + 8, 1, Ordering::SeqCst)?;
                            Ok(())
                        })
                        .unwrap();
                    if wk_bg.signal_pv_irq(0, 0xf4).unwrap() {
                        woke = true;
                    }
                    std::thread::sleep(Duration::from_millis(2));
                }
                assert!(woke);
            });

            let ret: u32 = sbox.call("step", 7u32).unwrap();
            done.store(true, Ordering::Release);
            bg.join().unwrap();
            assert_eq!(ret, 0x4d53_4856);

            let post_stats = sbox.mshv_smp_exit_stats().unwrap();
            assert_eq!(post_stats.send_ipi_exits, 0);

            let ack = user_scratch
                .with_user_scratch(0x22_000, 32, |mem, off| {
                    Ok(mem.load_atomic::<AtomicU32>(off + 12, Ordering::Acquire)?)
                })
                .unwrap()
                .unwrap();
            assert_eq!(ack, 0x5afe_0000 + count);

            drop(sbox);
            assert_eq!(user_scratch.gpa_bounds(), None);
        }
    }
}

#[cfg(all(test, not(loom), gdb, crashdump))]
#[path = "../../x86_64/smp_live_qual.rs"]
mod smp_live_qual;
