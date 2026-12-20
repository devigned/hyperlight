// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The Hyperlight Authors.

//! Multi-vCPU Linux Microsoft Hypervisor (`MSHV`) partition, signal kicks,
//! LAPIC / IPI delivery, and long-mode vCPU initialization.

#![allow(dead_code)]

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
use crate::sandbox::snapshot::paused::{
    PausedCpuidEntry, PausedGprs, PausedMshvSegmentReg, PausedMshvSpecialRegs, PausedMshvTableReg,
    PausedMshvVcpuEvents,
};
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

    install_mshv_xcrs_coherent(fd, 1)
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

pub(super) fn regs_to_paused(regs: &StandardRegisters) -> PausedGprs {
    PausedGprs {
        rax: regs.rax,
        rbx: regs.rbx,
        rcx: regs.rcx,
        rdx: regs.rdx,
        rsi: regs.rsi,
        rdi: regs.rdi,
        rsp: regs.rsp,
        rbp: regs.rbp,
        r8: regs.r8,
        r9: regs.r9,
        r10: regs.r10,
        r11: regs.r11,
        r12: regs.r12,
        r13: regs.r13,
        r14: regs.r14,
        r15: regs.r15,
        rip: regs.rip,
        rflags: regs.rflags,
    }
}

pub(super) fn paused_to_regs(regs: &PausedGprs) -> StandardRegisters {
    StandardRegisters {
        rax: regs.rax,
        rbx: regs.rbx,
        rcx: regs.rcx,
        rdx: regs.rdx,
        rsi: regs.rsi,
        rdi: regs.rdi,
        rsp: regs.rsp,
        rbp: regs.rbp,
        r8: regs.r8,
        r9: regs.r9,
        r10: regs.r10,
        r11: regs.r11,
        r12: regs.r12,
        r13: regs.r13,
        r14: regs.r14,
        r15: regs.r15,
        rip: regs.rip,
        rflags: regs.rflags,
    }
}

fn seg_to_paused(seg: &mshv_bindings::SegmentRegister) -> PausedMshvSegmentReg {
    PausedMshvSegmentReg {
        base: seg.base,
        limit: seg.limit,
        selector: seg.selector,
        type_: seg.type_,
        present: seg.present,
        dpl: seg.dpl,
        db: seg.db,
        s: seg.s,
        l: seg.l,
        g: seg.g,
        avl: seg.avl,
        unusable: seg.unusable,
    }
}

fn paused_to_seg(seg: &PausedMshvSegmentReg) -> mshv_bindings::SegmentRegister {
    mshv_bindings::SegmentRegister {
        base: seg.base,
        limit: seg.limit,
        selector: seg.selector,
        type_: seg.type_,
        present: seg.present,
        dpl: seg.dpl,
        db: seg.db,
        s: seg.s,
        l: seg.l,
        g: seg.g,
        avl: seg.avl,
        unusable: seg.unusable,
        padding: 0,
    }
}

pub(super) fn sregs_to_paused(sregs: &SpecialRegisters) -> PausedMshvSpecialRegs {
    PausedMshvSpecialRegs {
        cs: seg_to_paused(&sregs.cs),
        ds: seg_to_paused(&sregs.ds),
        es: seg_to_paused(&sregs.es),
        fs: seg_to_paused(&sregs.fs),
        gs: seg_to_paused(&sregs.gs),
        ss: seg_to_paused(&sregs.ss),
        tr: seg_to_paused(&sregs.tr),
        ldt: seg_to_paused(&sregs.ldt),
        gdt: PausedMshvTableReg {
            base: sregs.gdt.base,
            limit: sregs.gdt.limit,
        },
        idt: PausedMshvTableReg {
            base: sregs.idt.base,
            limit: sregs.idt.limit,
        },
        cr0: sregs.cr0,
        cr2: sregs.cr2,
        cr3: sregs.cr3,
        cr4: sregs.cr4,
        cr8: sregs.cr8,
        efer: sregs.efer,
        apic_base: sregs.apic_base,
    }
}

pub(super) fn paused_to_sregs(sregs: &PausedMshvSpecialRegs) -> SpecialRegisters {
    SpecialRegisters {
        cs: paused_to_seg(&sregs.cs),
        ds: paused_to_seg(&sregs.ds),
        es: paused_to_seg(&sregs.es),
        fs: paused_to_seg(&sregs.fs),
        gs: paused_to_seg(&sregs.gs),
        ss: paused_to_seg(&sregs.ss),
        tr: paused_to_seg(&sregs.tr),
        ldt: paused_to_seg(&sregs.ldt),
        gdt: mshv_bindings::TableRegister {
            base: sregs.gdt.base,
            limit: sregs.gdt.limit,
        },
        idt: mshv_bindings::TableRegister {
            base: sregs.idt.base,
            limit: sregs.idt.limit,
        },
        cr0: sregs.cr0,
        cr2: sregs.cr2,
        cr3: sregs.cr3,
        cr4: sregs.cr4,
        cr8: sregs.cr8,
        efer: sregs.efer,
        apic_base: sregs.apic_base,
        interrupt_bitmap: [0; 4],
    }
}

pub(super) fn events_to_paused(ev: &mshv_bindings::VcpuEvents) -> PausedMshvVcpuEvents {
    PausedMshvVcpuEvents {
        pending_interruption: ev.pending_interruption,
        interrupt_state: ev.interrupt_state,
        internal_activity_state: ev.internal_activity_state,
        pending_event0: ev.pending_event0,
        pending_event1: ev.pending_event1,
    }
}

pub(super) fn paused_to_events(ev: &PausedMshvVcpuEvents) -> mshv_bindings::VcpuEvents {
    mshv_bindings::VcpuEvents {
        pending_interruption: ev.pending_interruption,
        interrupt_state: ev.interrupt_state,
        internal_activity_state: ev.internal_activity_state,
        pending_event0: ev.pending_event0,
        pending_event1: ev.pending_event1,
    }
}

pub(super) fn install_mshv_sregs_coherent(fd: &VcpuFd, sregs: &SpecialRegisters) -> Result<()> {
    use mshv_bindings::{
        hv_register_assoc, hv_register_name_HV_X64_REGISTER_APIC_BASE,
        hv_register_name_HV_X64_REGISTER_CR0, hv_register_name_HV_X64_REGISTER_CR2,
        hv_register_name_HV_X64_REGISTER_CR3, hv_register_name_HV_X64_REGISTER_CR4,
        hv_register_name_HV_X64_REGISTER_CR8, hv_register_name_HV_X64_REGISTER_EFER,
        hv_register_value,
    };

    fd.set_sregs(sregs)
        .map_err(|e| new_error!("install MSHV SREGS: {e}"))?;
    fd.set_reg(&[
        hv_register_assoc {
            name: hv_register_name_HV_X64_REGISTER_CR0,
            value: hv_register_value { reg64: sregs.cr0 },
            ..Default::default()
        },
        hv_register_assoc {
            name: hv_register_name_HV_X64_REGISTER_CR2,
            value: hv_register_value { reg64: sregs.cr2 },
            ..Default::default()
        },
        hv_register_assoc {
            name: hv_register_name_HV_X64_REGISTER_CR3,
            value: hv_register_value { reg64: sregs.cr3 },
            ..Default::default()
        },
        hv_register_assoc {
            name: hv_register_name_HV_X64_REGISTER_CR4,
            value: hv_register_value { reg64: sregs.cr4 },
            ..Default::default()
        },
        hv_register_assoc {
            name: hv_register_name_HV_X64_REGISTER_CR8,
            value: hv_register_value { reg64: sregs.cr8 },
            ..Default::default()
        },
        hv_register_assoc {
            name: hv_register_name_HV_X64_REGISTER_EFER,
            value: hv_register_value { reg64: sregs.efer },
            ..Default::default()
        },
        hv_register_assoc {
            name: hv_register_name_HV_X64_REGISTER_APIC_BASE,
            value: hv_register_value {
                reg64: sregs.apic_base,
            },
            ..Default::default()
        },
    ])
    .map_err(|e| new_error!("install MSHV architectural CR/EFER/APIC_BASE regs: {e}"))?;
    if let Some(page) = fd.get_vp_reg_page() {
        // SAFETY: Syncs cached control registers on `vp_reg_page` so `fd.get_sregs()`
        // returns installed values even if captured again before the next `MSHV_RUN_VP`.
        unsafe {
            (*page.0).cr0 = sregs.cr0;
            (*page.0).cr3 = sregs.cr3;
            (*page.0).cr4 = sregs.cr4;
            (*page.0).cr8 = sregs.cr8;
            (*page.0).efer = sregs.efer;
        }
    }
    Ok(())
}

pub(super) fn install_mshv_xcrs_coherent(fd: &VcpuFd, xcr0: u64) -> Result<()> {
    fd.set_xcrs(&Xcrs { xcr0 })
        .map_err(|e| new_error!("install MSHV XCRS: {e}"))?;
    if let Some(page) = fd.get_vp_reg_page() {
        // SAFETY: Mirrors installed `XCR0` (`XFEM`) onto `vp_reg_page` so `fd.get_xcrs()`
        // returns `xcr0` even if read back or re-captured before the next `MSHV_RUN_VP`.
        unsafe {
            (*page.0).xfem = xcr0;
        }
    }
    Ok(())
}

pub(super) fn verify_fresh_vp_reg_page_clean(fd: &VcpuFd) -> Result<()> {
    if let Some(page) = fd.get_vp_reg_page() {
        // SAFETY: `page.0` points to this VP's mapped register page.
        // Note `/dev/mshv` sets `isvalid = 1, dirty = 0` immediately on `create_vcpu`.
        let dirty = unsafe { (*page.0).dirty };
        if dirty != 0 {
            return Err(crate::HyperlightError::InvalidPausedMachine {
                reason: "fresh MSHV VP register page has unexpected dirty bits before install",
            });
        }
    }
    Ok(())
}

pub(super) fn verify_installed_vp_reg_page_coherent(fd: &VcpuFd) -> Result<()> {
    use mshv_bindings::{
        HV_X64_REGISTER_CLASS_FLAGS, HV_X64_REGISTER_CLASS_GENERAL, HV_X64_REGISTER_CLASS_IP,
        HV_X64_REGISTER_CLASS_SEGMENT,
    };

    const ALLOWED_DIRTY: u32 = (1u32 << HV_X64_REGISTER_CLASS_GENERAL)
        | (1u32 << HV_X64_REGISTER_CLASS_IP)
        | (1u32 << HV_X64_REGISTER_CLASS_FLAGS)
        | (1u32 << HV_X64_REGISTER_CLASS_SEGMENT);

    if let Some(page) = fd.get_vp_reg_page() {
        // SAFETY: `page.0` points to this VP's mapped register page.
        let (isvalid, dirty) = unsafe { ((*page.0).isvalid, (*page.0).dirty) };
        if (isvalid == 0 && dirty != 0) || (dirty & !ALLOWED_DIRTY) != 0 {
            return Err(crate::HyperlightError::InvalidPausedMachine {
                reason: "staged MSHV VP register page has incoherent isvalid or dirty bits",
            });
        }
    }
    Ok(())
}

/// Probe `HV_X64_REGISTER_TSC_ADJUST` (`0x0008_0096`), returning `Ok(None)` when the
/// Hyper-V partition does not expose `CPUID.7.0:EBX.TSC_ADJUST` (`HV_STATUS_INVALID_PARAMETER`).
pub(super) fn probe_mshv_tsc_adjust(fd: &VcpuFd) -> Result<Option<u64>> {
    use mshv_bindings::{
        HV_STATUS_INVALID_PARAMETER, hv_register_assoc, hv_register_name_HV_X64_REGISTER_TSC_ADJUST,
    };

    let mut assoc = [hv_register_assoc {
        name: hv_register_name_HV_X64_REGISTER_TSC_ADJUST,
        ..Default::default()
    }];
    match fd.get_reg(&mut assoc) {
        // SAFETY: `get_reg` populated `reg64`.
        Ok(()) => Ok(Some(unsafe { assoc[0].value.reg64 })),
        Err(mshv_ioctls::MshvError::Hypercall { status_raw, .. })
            if u32::from(status_raw) == HV_STATUS_INVALID_PARAMETER =>
        {
            Ok(None)
        }
        Err(err) => Err(new_error!("read MSHV TSC_ADJUST: {err}")),
    }
}

fn fallback_measured_host_tsc_khz() -> u32 {
    static KHZ: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *KHZ.get_or_init(|| {
        if let Ok(text) = std::fs::read_to_string("/sys/devices/system/cpu/cpu0/tsc_freq_khz")
            && let Ok(v) = text.trim().parse::<u32>()
            && v != 0
        {
            return v;
        }
        // SAFETY: `_rdtsc` reads the unprivileged x86-64 time-stamp counter.
        let c0 = unsafe { core::arch::x86_64::_rdtsc() };
        let t0 = std::time::Instant::now();
        std::thread::sleep(std::time::Duration::from_millis(10));
        // SAFETY: `_rdtsc` reads the unprivileged x86-64 time-stamp counter.
        let c1 = unsafe { core::arch::x86_64::_rdtsc() };
        let ns = t0.elapsed().as_nanos().max(1);
        ((u128::from(c1.wrapping_sub(c0)) * 1_000_000) / ns) as u32
    })
}

/// Query effective CPUID calibration leaves on `fd` and resolve `(cpuid, tsc_khz, exact_khz, has_tsc_deadline)`.
pub(super) fn query_mshv_cpuid_and_tsc_khz(
    vm: &VmFd,
    fd: &VcpuFd,
    xcr0: u64,
) -> Result<(Vec<PausedCpuidEntry>, u32, bool, bool)> {
    use mshv_bindings::hv_partition_property_code_HV_PARTITION_PROPERTY_PROCESSOR_CLOCK_FREQUENCY;

    let xfem = xcr0.max(1);
    let query = |function: u32| -> Result<PausedCpuidEntry> {
        let vals = fd
            .get_cpuid_values(function, 0, xfem, 0)
            .map_err(|e| new_error!("query MSHV CPUID {function:#x}: {e}"))?;
        Ok(PausedCpuidEntry {
            function,
            index: 0,
            flags: 0,
            eax: vals[0],
            ebx: vals[1],
            ecx: vals[2],
            edx: vals[3],
        })
    };

    let mut cpuid = Vec::with_capacity(8);
    let leaf0 = query(0)?;
    let max_basic = leaf0.eax;
    cpuid.push(leaf0);

    let mut has_tsc_deadline = false;
    if max_basic >= 1 {
        let leaf1 = query(1)?;
        has_tsc_deadline = (leaf1.ecx & (1 << 24)) != 0;
        cpuid.push(leaf1);
    }
    let mut cpuid_15_khz = None;
    if max_basic >= 0x15 {
        let leaf15 = query(0x15)?;
        if leaf15.eax != 0 && leaf15.ebx != 0 && leaf15.ecx != 0 {
            let hz = (u64::from(leaf15.ecx) * u64::from(leaf15.ebx)) / u64::from(leaf15.eax);
            if let Ok(khz) = u32::try_from(hz / 1000)
                && khz != 0
            {
                cpuid_15_khz = Some(khz);
            }
        }
        cpuid.push(leaf15);
    }
    if max_basic >= 0x16 {
        cpuid.push(query(0x16)?);
    }

    let hv0 = query(0x4000_0000)?;
    let max_hv = hv0.eax;
    cpuid.push(hv0);
    for leaf in [0x4000_0003u32, 0x4000_0004] {
        if max_hv >= leaf {
            cpuid.push(query(leaf)?);
        }
    }
    let mut hv_tsc_khz = None;
    if max_hv >= 0x4000_0010 {
        let leaf_tsc = query(0x4000_0010)?;
        if leaf_tsc.eax != 0 {
            hv_tsc_khz = Some(leaf_tsc.eax);
        }
        cpuid.push(leaf_tsc);
    }

    if let Some(khz) = hv_tsc_khz.or(cpuid_15_khz) {
        return Ok((cpuid, khz, true, has_tsc_deadline));
    }
    if let Ok(prop) = vm.get_partition_property(
        hv_partition_property_code_HV_PARTITION_PROPERTY_PROCESSOR_CLOCK_FREQUENCY,
    ) && prop != 0
    {
        let khz_u64 = if prop >= 100_000_000 {
            prop / 1000
        } else {
            prop
        };
        if let Ok(khz) = u32::try_from(khz_u64)
            && khz != 0
        {
            return Ok((cpuid, khz, true, has_tsc_deadline));
        }
    }
    Ok((
        cpuid,
        fallback_measured_host_tsc_khz(),
        false,
        has_tsc_deadline,
    ))
}
