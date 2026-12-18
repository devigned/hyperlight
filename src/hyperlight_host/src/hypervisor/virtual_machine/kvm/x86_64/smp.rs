// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The Hyperlight Authors.

//! KVM partition setup, signal kicks, and scalar-`OUT` retirement for x86-64 SMP.

use std::os::fd::AsRawFd;
use std::sync::atomic::{AtomicBool, Ordering};

use kvm_bindings::{
    KVM_CAP_DISABLE_QUIRKS2, KVM_CAP_EXCEPTION_PAYLOAD, KVM_CAP_SPLIT_IRQCHIP, KVM_CAP_SREGS2,
    KVM_CAP_SYNC_REGS, KVM_CAP_XSAVE2, KVM_MP_STATE_RUNNABLE, KVM_SYNC_X86_REGS, KVM_VCPU_TSC_CTRL,
    KVM_VCPU_TSC_OFFSET, KVM_X86_QUIRK_SLOT_ZAP_ALL, kvm_device_attr, kvm_enable_cap, kvm_mp_state,
    kvm_regs, kvm_sregs2, kvm_userspace_memory_region, kvm_xsave,
};
use kvm_ioctls::{Cap, Kvm, VcpuFd, VmFd};
use parking_lot::Mutex;
use vmm_sys_util::ioctl::{ioctl_with_mut_ptr, ioctl_with_mut_ref, ioctl_with_ptr, ioctl_with_ref};
use vmm_sys_util::{ioctl_ior_nr, ioctl_iow_nr};

use crate::hypervisor::epoch::{Epoch, EpochKicker};
use crate::mem::shared_mem::{HostSharedMemory, SharedMemory};
use crate::sandbox::snapshot::paused::{
    CAP_EXCEPTION_PAYLOAD, CAP_IMMEDIATE_EXIT, CAP_SIGNAL_MSI, CAP_SPLIT_IRQCHIP, CAP_SREGS2,
    CAP_SYNC_REGS, CAP_XSAVE2, POISON_GPRS, PausedCapabilityProfile, PausedGprs,
    SREGS2_APIC_BASE_OFF, SREGS2_BYTES_LEN, SREGS2_CR0_OFF, SREGS2_CR2_OFF, SREGS2_CR3_OFF,
    SREGS2_CR4_OFF, SREGS2_CR8_OFF, SREGS2_CS_BASE_OFF, SREGS2_CS_DPL_OFF, SREGS2_CS_L_OFF,
    SREGS2_CS_PRESENT_OFF, SREGS2_EFER_OFF, SREGS2_FS_BASE_OFF, SREGS2_GDT_OFF, SREGS2_GS_BASE_OFF,
    SREGS2_IDT_OFF, SREGS2_TR_OFF, X86_CR0_PE_PG, X86_EFER_LME_LMA, decode_scalar_out_bytes,
    verify_scalar_out_completion, verify_scalar_out_hygiene,
};
use crate::{HyperlightError, Result, new_error};

mod boot;
mod image;
pub(crate) use boot::SmpSandbox;
pub use image::SealedKvmSmpInitrd;

const KVMIO: libc::c_uint = 0xae;
ioctl_ior_nr!(KVM_GET_SREGS2_IOCTL, KVMIO, 0xcc, kvm_sregs2);
ioctl_iow_nr!(KVM_SET_SREGS2_IOCTL, KVMIO, 0xcd, kvm_sregs2);
ioctl_ior_nr!(KVM_GET_XSAVE2_IOCTL, KVMIO, 0xcf, kvm_xsave);
ioctl_iow_nr!(KVM_SET_XSAVE_IOCTL, KVMIO, 0xa5, kvm_xsave);
ioctl_iow_nr!(KVM_SET_DEVICE_ATTR_IOCTL, KVMIO, 0xe1, kvm_device_attr);
ioctl_iow_nr!(KVM_GET_DEVICE_ATTR_IOCTL, KVMIO, 0xe2, kvm_device_attr);
ioctl_iow_nr!(KVM_HAS_DEVICE_ATTR_IOCTL, KVMIO, 0xe3, kvm_device_attr);

const _: () = {
    use std::mem::offset_of;
    assert!(size_of::<kvm_sregs2>() == SREGS2_BYTES_LEN);
    assert!(size_of::<kvm_xsave>() == 4096);
    assert!(size_of::<kvm_device_attr>() == 24);
    assert!(
        offset_of!(kvm_sregs2, cs) + offset_of!(kvm_bindings::kvm_segment, base)
            == SREGS2_CS_BASE_OFF
    );
    assert!(
        offset_of!(kvm_sregs2, cs) + offset_of!(kvm_bindings::kvm_segment, present)
            == SREGS2_CS_PRESENT_OFF
    );
    assert!(
        offset_of!(kvm_sregs2, cs) + offset_of!(kvm_bindings::kvm_segment, dpl)
            == SREGS2_CS_DPL_OFF
    );
    assert!(
        offset_of!(kvm_sregs2, cs) + offset_of!(kvm_bindings::kvm_segment, l) == SREGS2_CS_L_OFF
    );
    assert!(
        offset_of!(kvm_sregs2, fs) + offset_of!(kvm_bindings::kvm_segment, base)
            == SREGS2_FS_BASE_OFF
    );
    assert!(
        offset_of!(kvm_sregs2, gs) + offset_of!(kvm_bindings::kvm_segment, base)
            == SREGS2_GS_BASE_OFF
    );
    assert!(offset_of!(kvm_sregs2, tr) == SREGS2_TR_OFF);
    assert!(offset_of!(kvm_sregs2, gdt) == SREGS2_GDT_OFF);
    assert!(offset_of!(kvm_sregs2, idt) == SREGS2_IDT_OFF);
    assert!(offset_of!(kvm_sregs2, cr0) == SREGS2_CR0_OFF);
    assert!(offset_of!(kvm_sregs2, cr2) == SREGS2_CR2_OFF);
    assert!(offset_of!(kvm_sregs2, cr3) == SREGS2_CR3_OFF);
    assert!(offset_of!(kvm_sregs2, cr4) == SREGS2_CR4_OFF);
    assert!(offset_of!(kvm_sregs2, cr8) == SREGS2_CR8_OFF);
    assert!(offset_of!(kvm_sregs2, efer) == SREGS2_EFER_OFF);
    assert!(offset_of!(kvm_sregs2, apic_base) == SREGS2_APIC_BASE_OFF);
    assert!(offset_of!(kvm_bindings::kvm_vcpu_events, exception_has_payload) == 55);
};

pub(super) fn get_sregs2(fd: &VcpuFd) -> Result<kvm_sregs2> {
    // SAFETY: `kvm_sregs2` is a plain C UAPI struct. Zeroing initializes all padding bytes.
    let mut sregs2: kvm_sregs2 = unsafe { std::mem::MaybeUninit::zeroed().assume_init() };
    // SAFETY: `fd` is a valid KVM vCPU fd and `sregs2` is a properly aligned 320-byte buffer.
    let rc = unsafe { ioctl_with_mut_ref(fd, KVM_GET_SREGS2_IOCTL(), &mut sregs2) };
    if rc < 0 {
        return Err(new_error!(
            "KVM_GET_SREGS2 failed: {}",
            std::io::Error::last_os_error()
        ));
    }
    Ok(sregs2)
}

pub(super) fn set_sregs2(fd: &VcpuFd, sregs2: &kvm_sregs2) -> Result<()> {
    // SAFETY: `fd` is a valid KVM vCPU fd and `sregs2` points to a valid 320-byte `kvm_sregs2`.
    let rc = unsafe { ioctl_with_ref(fd, KVM_SET_SREGS2_IOCTL(), sregs2) };
    if rc < 0 {
        return Err(new_error!(
            "KVM_SET_SREGS2 failed: {}",
            std::io::Error::last_os_error()
        ));
    }
    Ok(())
}

pub(super) fn get_xsave2(fd: &VcpuFd, xsave2_len: usize) -> Result<Vec<u32>> {
    if xsave2_len == 0 || !xsave2_len.is_multiple_of(4) {
        return Err(new_error!(
            "invalid KVM_CAP_XSAVE2 byte length {xsave2_len}"
        ));
    }
    let words = xsave2_len.max(size_of::<kvm_xsave>()) / 4;
    let mut buf = vec![0u32; words];
    // SAFETY: `buf` is zero-initialized, `u32`-aligned, and at least `max(4096, xsave2_len)` bytes.
    let rc = unsafe {
        ioctl_with_mut_ptr(
            fd,
            KVM_GET_XSAVE2_IOCTL(),
            buf.as_mut_ptr().cast::<kvm_xsave>(),
        )
    };
    if rc < 0 {
        return Err(new_error!(
            "KVM_GET_XSAVE2 failed: {}",
            std::io::Error::last_os_error()
        ));
    }
    Ok(buf)
}

pub(super) fn set_xsave_dynamic(fd: &VcpuFd, xsave2_len: usize, words: &[u32]) -> Result<()> {
    let expected = xsave2_len.max(size_of::<kvm_xsave>()) / 4;
    if xsave2_len == 0 || !xsave2_len.is_multiple_of(4) || words.len() != expected {
        return Err(new_error!(
            "XSAVE buffer length {} words does not match max(4096, {xsave2_len})",
            words.len()
        ));
    }
    // SAFETY: `words` is `u32`-aligned and covers `max(4096, guest_fpu.uabi_size)` bytes.
    let rc = unsafe {
        ioctl_with_ptr(
            fd,
            KVM_SET_XSAVE_IOCTL(),
            words.as_ptr().cast::<kvm_xsave>(),
        )
    };
    if rc < 0 {
        return Err(new_error!(
            "KVM_SET_XSAVE failed: {}",
            std::io::Error::last_os_error()
        ));
    }
    Ok(())
}

pub(super) fn has_vcpu_tsc_offset(fd: &VcpuFd) -> bool {
    let attr = kvm_device_attr {
        flags: 0,
        group: KVM_VCPU_TSC_CTRL,
        attr: u64::from(KVM_VCPU_TSC_OFFSET),
        addr: 0,
    };
    // SAFETY: `fd` is a valid KVM vCPU fd and `KVM_HAS_DEVICE_ATTR` does not dereference `addr`.
    unsafe { ioctl_with_ref(fd, KVM_HAS_DEVICE_ATTR_IOCTL(), &attr) == 0 }
}

pub(super) fn get_vcpu_tsc_offset(fd: &VcpuFd) -> Result<u64> {
    let mut offset = 0u64;
    let attr = kvm_device_attr {
        flags: 0,
        group: KVM_VCPU_TSC_CTRL,
        attr: u64::from(KVM_VCPU_TSC_OFFSET),
        addr: (&raw mut offset) as u64,
    };
    // SAFETY: `attr.addr` points to initialized stack `u64` storage valid for the ioctl.
    let rc = unsafe { ioctl_with_ref(fd, KVM_GET_DEVICE_ATTR_IOCTL(), &attr) };
    if rc < 0 {
        return Err(new_error!(
            "KVM_GET_DEVICE_ATTR(KVM_VCPU_TSC_OFFSET): {}",
            std::io::Error::last_os_error()
        ));
    }
    Ok(offset)
}

pub(super) fn set_vcpu_tsc_offset(fd: &VcpuFd, offset: u64) -> Result<()> {
    let val = offset;
    let attr = kvm_device_attr {
        flags: 0,
        group: KVM_VCPU_TSC_CTRL,
        attr: u64::from(KVM_VCPU_TSC_OFFSET),
        addr: (&raw const val) as u64,
    };
    // SAFETY: `attr.addr` points to initialized stack `u64` storage valid for the ioctl.
    let rc = unsafe { ioctl_with_ref(fd, KVM_SET_DEVICE_ATTR_IOCTL(), &attr) };
    if rc < 0 {
        return Err(new_error!(
            "KVM_SET_DEVICE_ATTR(KVM_VCPU_TSC_OFFSET): {}",
            std::io::Error::last_os_error()
        ));
    }
    Ok(())
}

pub(super) fn probe_intel_apicv_disabled() -> bool {
    std::fs::read_to_string("/sys/module/kvm_intel/parameters/enable_apicv")
        .is_ok_and(|s| s.trim() == "N")
}

pub(super) fn regs_to_paused(r: &kvm_regs) -> PausedGprs {
    PausedGprs {
        rax: r.rax,
        rbx: r.rbx,
        rcx: r.rcx,
        rdx: r.rdx,
        rsi: r.rsi,
        rdi: r.rdi,
        rsp: r.rsp,
        rbp: r.rbp,
        r8: r.r8,
        r9: r.r9,
        r10: r.r10,
        r11: r.r11,
        r12: r.r12,
        r13: r.r13,
        r14: r.r14,
        r15: r.r15,
        rip: r.rip,
        rflags: r.rflags,
    }
}

pub(super) fn paused_to_regs(r: &PausedGprs) -> kvm_regs {
    kvm_regs {
        rax: r.rax,
        rbx: r.rbx,
        rcx: r.rcx,
        rdx: r.rdx,
        rsi: r.rsi,
        rdi: r.rdi,
        rsp: r.rsp,
        rbp: r.rbp,
        r8: r.r8,
        r9: r.r9,
        r10: r.r10,
        r11: r.r11,
        r12: r.r12,
        r13: r.r13,
        r14: r.r14,
        r15: r.r15,
        rip: r.rip,
        rflags: r.rflags,
    }
}

#[cfg(test)]
use crate::hypervisor::epoch::IPI_BURST_CAPACITY;
pub(super) use crate::hypervisor::epoch::IpiPacer;

#[derive(Clone, Copy, Debug, Default)]
pub(super) struct VcpuExitStats {
    pub(super) vm_exits: u64,
    pub(super) virtq_notify_exits: u64,
    pub(super) halt_exits: u64,
    pub(super) start_vcpu_exits: u64,
    pub(super) send_ipi_exits: u64,
    pub(super) park_vcpu_exits: u64,
    pub(super) kick_eintr_exits: u64,
    pub(super) scalar_out_retirements: u64,
    pub(super) signal_msis: u64,
    pub(super) coalesced_ipis: u64,
}

impl VcpuExitStats {
    pub(super) fn fold_into(&self, dst: &mut crate::sandbox::snapshot::KvmSmpExitStats) {
        dst.vm_exits += self.vm_exits;
        dst.virtq_notify_exits += self.virtq_notify_exits;
        dst.halt_exits += self.halt_exits;
        dst.start_vcpu_exits += self.start_vcpu_exits;
        dst.send_ipi_exits += self.send_ipi_exits;
        dst.park_vcpu_exits += self.park_vcpu_exits;
        dst.kick_eintr_exits += self.kick_eintr_exits;
        dst.scalar_out_retirements += self.scalar_out_retirements;
        dst.signal_msis += self.signal_msis;
        dst.coalesced_ipis += self.coalesced_ipis;
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct OwedOut {
    pub(super) port: u16,
    pub(super) old_regs: kvm_regs,
    pub(super) worker_tid: usize,
    pub(super) kvm_run_addr: usize,
}

pub(super) struct ResetKvmRunControls<'a>(pub(super) &'a mut kvm_bindings::kvm_run);

impl Drop for ResetKvmRunControls<'_> {
    fn drop(&mut self) {
        self.0.immediate_exit = 0;
        self.0.request_interrupt_window = 0;
        self.0.kvm_valid_regs = 0;
        self.0.kvm_dirty_regs = 0;
    }
}

pub(super) struct Partition {
    vm: std::sync::Arc<VmFd>,
    #[cfg(test)]
    pub(super) msi_count: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    image: Option<image::Backing>,
    initrd: Option<(u64, crate::mem::shared_mem::ReadonlySharedMemory)>,
    scratch_gpa: u64,
    scratch: HostSharedMemory,
    count: usize,
    xsave2_len: usize,
    disabled_quirks2: u64,
    apicv_disabled: bool,
    vcpu_mmap_size: usize,
    ipi_pacers: std::sync::Arc<[Mutex<IpiPacer>]>,
    kicks: std::sync::Arc<Kicks>,
    epoch: std::sync::Arc<Epoch>,
}

pub(super) struct Kicks {
    signal: libc::c_int,
    non_kill_fenced: AtomicBool,
    tombstoned: AtomicBool,
    targets: Vec<Mutex<Option<usize>>>,
}

impl Kicks {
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
        // SAFETY: pthread_sigmask initialized mask and the configured signal is valid.
        if unsafe { libc::sigismember(mask.as_ptr(), self.signal) } != 0 {
            return Err(new_error!("SMP worker blocks its KVM interrupt signal"));
        }
        Ok(())
    }

    pub(super) fn fence_non_kill(&self) {
        self.non_kill_fenced.store(true, Ordering::Release);
    }

    pub(super) fn reset_for_epoch(&self) -> Result<()> {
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

impl EpochKicker for Kicks {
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

impl Partition {
    pub(super) fn capability_profile(&self) -> PausedCapabilityProfile {
        PausedCapabilityProfile {
            signal_msi_cap: CAP_SIGNAL_MSI,
            sync_regs_cap: CAP_SYNC_REGS,
            split_irqchip_cap: CAP_SPLIT_IRQCHIP,
            split_irqchip_routes: 24,
            immediate_exit_cap: CAP_IMMEDIATE_EXIT,
            exception_payload_cap: CAP_EXCEPTION_PAYLOAD,
            sregs2_cap: CAP_SREGS2,
            xsave2_cap: CAP_XSAVE2,
            xsave2_len: self.xsave2_len,
            disabled_quirks2: self.disabled_quirks2,
            apicv_disabled: self.apicv_disabled && probe_intel_apicv_disabled(),
        }
    }

    pub(super) fn reset_ipi_pacers(&self) {
        for pacer in &*self.ipi_pacers {
            pacer.lock().reset();
        }
    }

    fn send_ipi(
        vm: &VmFd,
        epoch: &std::sync::Arc<Epoch>,
        count: usize,
        payload: u32,
        stats: &mut VcpuExitStats,
        #[cfg(test)] msi_count: &std::sync::atomic::AtomicUsize,
    ) -> Result<Option<(usize, crate::hypervisor::epoch::Worker<'static, ()>)>> {
        let target = payload & 0xffff;
        let vector = payload >> 16;
        if target >= count as u32 || !(32..=255).contains(&vector) {
            return Err(new_error!(
                "invalid physical IPI target {target} or vector {vector}"
            ));
        }
        let pre_gen = match epoch.prepare_ipi(target as usize, vector as u8)? {
            crate::hypervisor::epoch::IpiPrep::Coalesced(activated) => {
                stats.coalesced_ipis += 1;
                return Ok(activated.map(|w| (target as usize, w)));
            }
            crate::hypervisor::epoch::IpiPrep::Send { pre_gen } => pre_gen,
        };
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
        stats.signal_msis += 1;
        #[cfg(test)]
        msi_count.fetch_add(1, Ordering::Relaxed);
        let activated = epoch.wake_or_activate(target as usize, Some((vector as u8, pre_gen)))?;
        Ok(activated.map(|w| (target as usize, w)))
    }

    #[allow(deprecated)]
    fn new(
        kvm: &Kvm,
        count: usize,
        scratch: HostSharedMemory,
        gpa: u64,
        config: &crate::sandbox::SandboxConfiguration,
    ) -> Result<Self> {
        Self::new_with_quirks(kvm, count, scratch, gpa, config, None)
    }

    #[allow(deprecated)]
    pub(super) fn new_with_quirks(
        kvm: &Kvm,
        count: usize,
        scratch: HostSharedMemory,
        gpa: u64,
        config: &crate::sandbox::SandboxConfiguration,
        required_quirks2: Option<u64>,
    ) -> Result<Self> {
        if kvm.get_api_version() != 12 {
            return Err(new_error!("unexpected KVM API version"));
        }
        if !(2..=8).contains(&count) || count > kvm.get_max_vcpus() {
            return Err(new_error!("unsupported KVM vCPU count {count}"));
        }
        let vcpu_mmap_size = kvm
            .get_vcpu_mmap_size()
            .map_err(|e| new_error!("query KVM vCPU mmap size: {e}"))?;
        if vcpu_mmap_size < size_of::<kvm_bindings::kvm_run>() {
            return Err(new_error!("KVM vCPU mmap size smaller than kvm_run"));
        }
        scratch.with_partition_run(|| ())?;
        let vm = kvm
            .create_vm()
            .map_err(|e| new_error!("create SMP VM: {e}"))?;
        for (cap, name) in [
            (Cap::SplitIrqchip, "SPLIT_IRQCHIP"),
            (Cap::SignalMsi, "SIGNAL_MSI"),
            (Cap::MpState, "MP_STATE"),
            (Cap::ImmediateExit, "IMMEDIATE_EXIT"),
            (Cap::Xcrs, "XCRS"),
            (Cap::Debugregs, "DEBUGREGS"),
            (Cap::GetTscKhz, "GET_TSC_KHZ"),
            (Cap::UserMemory, "USER_MEMORY"),
            (Cap::ReadonlyMem, "READONLY_MEM"),
            (Cap::X86MsrFilter, "X86_MSR_FILTER"),
        ] {
            if !kvm.check_extension(cap) {
                return Err(new_error!("missing KVM capability {name}"));
            }
        }
        if vm.check_extension_raw(KVM_CAP_EXCEPTION_PAYLOAD.into()) <= 0 {
            return Err(new_error!("missing KVM_CAP_EXCEPTION_PAYLOAD(164)"));
        }
        let sync_regs = vm.check_extension_raw(KVM_CAP_SYNC_REGS.into());
        if sync_regs <= 0 || (sync_regs as u64 & u64::from(KVM_SYNC_X86_REGS)) == 0 {
            return Err(new_error!(
                "missing signed KVM_CAP_SYNC_REGS(74) bit 0: {sync_regs}"
            ));
        }
        if vm.check_extension_raw(KVM_CAP_SREGS2.into()) <= 0 {
            return Err(new_error!("missing KVM_CAP_SREGS2(200)"));
        }
        let xsave2_raw = vm.check_extension_raw(KVM_CAP_XSAVE2.into());
        if xsave2_raw <= 0 || !(xsave2_raw as usize).is_multiple_of(4) {
            return Err(new_error!(
                "missing or misaligned KVM_CAP_XSAVE2(208): {xsave2_raw}"
            ));
        }
        let xsave2_len = xsave2_raw as usize;

        let supported_quirks = vm.check_extension_raw(KVM_CAP_DISABLE_QUIRKS2.into());
        let supported_quirks_mask = if supported_quirks > 0 {
            supported_quirks as u64
        } else {
            0
        };
        let disabled_quirks2 = match required_quirks2 {
            Some(mask) => {
                if mask & !supported_quirks_mask != 0 {
                    return Err(new_error!(
                        "destination KVM lacks source DISABLE_QUIRKS2 mask {mask:#x}"
                    ));
                }
                mask
            }
            None => supported_quirks_mask & u64::from(KVM_X86_QUIRK_SLOT_ZAP_ALL),
        };
        if disabled_quirks2 != 0 {
            vm.enable_cap(&kvm_enable_cap {
                cap: KVM_CAP_DISABLE_QUIRKS2,
                args: [disabled_quirks2, 0, 0, 0],
                ..Default::default()
            })
            .map_err(|e| new_error!("enable DISABLE_QUIRKS2: {e}"))?;
        }
        vm.enable_cap(&kvm_enable_cap {
            cap: KVM_CAP_SPLIT_IRQCHIP,
            args: [24, 0, 0, 0],
            ..Default::default()
        })
        .map_err(|e| new_error!("enable split irqchip: {e}"))?;
        vm.enable_cap(&kvm_enable_cap {
            cap: KVM_CAP_EXCEPTION_PAYLOAD,
            args: [1, 0, 0, 0],
            ..Default::default()
        })
        .map_err(|e| new_error!("enable exception payload: {e}"))?;

        if !config.get_guest_msrs().is_empty() {
            return Err(new_error!("SMP boot does not support custom guest MSRs"));
        }
        vm.set_msr_filter(
            kvm_ioctls::MsrFilterDefaultAction::DENY,
            &[
                kvm_ioctls::MsrFilterRange {
                    flags: kvm_ioctls::MsrFilterRangeFlags::READ,
                    base: crate::hypervisor::regs::MSR_TSC_AUX,
                    msr_count: 1,
                    bitmap: &[1],
                },
                kvm_ioctls::MsrFilterRange {
                    flags: kvm_ioctls::MsrFilterRangeFlags::READ
                        | kvm_ioctls::MsrFilterRangeFlags::WRITE,
                    base: crate::sandbox::snapshot::paused::MSR_KVM_STEAL_TIME,
                    msr_count: 1,
                    bitmap: &[1],
                },
            ],
        )
        .map_err(|e| new_error!("configure SMP MSR filter: {e}"))?;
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
        let apicv_disabled = probe_intel_apicv_disabled();
        let _ = vm.as_raw_fd();
        Ok(Self {
            epoch,
            vm: std::sync::Arc::new(vm),
            #[cfg(test)]
            msi_count: std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0)),
            image: None,
            initrd: None,
            scratch_gpa: gpa,
            scratch,
            count,
            xsave2_len,
            disabled_quirks2,
            apicv_disabled,
            vcpu_mmap_size,
            ipi_pacers: (0..count)
                .map(|_| Mutex::new(IpiPacer::default()))
                .collect::<Vec<_>>()
                .into(),
            kicks: std::sync::Arc::new(Kicks {
                signal: libc::SIGRTMIN() + i32::from(config.get_interrupt_vcpu_sigrtmin_offset()),
                non_kill_fenced: AtomicBool::new(false),
                tombstoned: AtomicBool::new(false),
                targets: (0..count).map(|_| Mutex::new(None)).collect(),
            }),
        })
    }

    fn create_vcpu(&self, id: u8) -> Result<VcpuFd> {
        if usize::from(id) >= self.count {
            return Err(new_error!("invalid vCPU id {id}"));
        }
        self.vm
            .create_vcpu(id.into())
            .map_err(|e| new_error!("create vCPU {id}: {e}"))
    }
}

struct Cpu<'a> {
    epoch: &'a Epoch,
    id: u8,
    fd: &'a mut VcpuFd,
    scratch: HostSharedMemory,
    _vm: &'a VmFd,
    target: &'a Mutex<Option<usize>>,
    kicks: &'a Kicks,
}

impl<'a> Cpu<'a> {
    fn from_parts(
        epoch: &'a Epoch,
        id: u8,
        fd: &'a mut VcpuFd,
        scratch: HostSharedMemory,
        vm: &'a VmFd,
        kicks: &'a Kicks,
    ) -> Self {
        Self {
            epoch,
            id,
            fd,
            scratch,
            _vm: vm,
            target: &kicks.targets[usize::from(id)],
            kicks,
        }
    }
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
        // SAFETY: `[c_char; 1024]` and `[u8; 1024]` have identical size and alignment.
        let lapic_bytes: &mut [u8; 1024] =
            unsafe { &mut *(&raw mut lapic.regs).cast::<[u8; 1024]>() };
        crate::hypervisor::virtual_machine::x86_64::smp_common::init_x86_smp_lapic_page(
            lapic_bytes,
            self.id,
        );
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
            let entries =
                crate::hypervisor::virtual_machine::x86_64::smp_common::cpl0_syscall_msrs(entry)
                    .map(|(index, data)| kvm_msr_entry {
                        index,
                        data,
                        ..Default::default()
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

    /// Retire a validated 32-bit scalar `OUT` on its owning worker thread using
    /// `immediate_exit = 1`, `KVM_SYNC_X86_REGS`, `kvm_dirty_regs = 0`, and a poison sentinel.
    pub(super) fn complete_scalar_out(
        &mut self,
        image: &image::Image,
        owed: OwedOut,
        startup: bool,
        stats: &mut VcpuExitStats,
    ) -> Result<kvm_regs> {
        // SAFETY: `pthread_self` has no preconditions and identifies this OS thread.
        let tid = unsafe { libc::pthread_self() } as usize;
        let run_addr = self.fd.get_kvm_run() as *const _ as usize;
        if tid != owed.worker_tid || run_addr != owed.kvm_run_addr {
            return Err(HyperlightError::InvalidPausedMachine {
                reason: "scalar OUT completion attempted off owning worker or kvm_run mapping",
            });
        }
        let (insn_len, expected_gpa) = image.decode_scalar_out(
            owed.old_regs.rip,
            owed.old_regs.rdx,
            owed.port,
            usize::from(self.id),
            startup,
        )?;
        let mp = self
            .fd
            .get_mp_state()
            .map_err(|e| new_error!("read MP_STATE before scalar OUT completion: {e}"))?;
        if mp.mp_state != KVM_MP_STATE_RUNNABLE {
            return Err(HyperlightError::InvalidPausedMachine {
                reason: "scalar OUT completion requires KVM_MP_STATE_RUNNABLE",
            });
        }
        let sregs2 = get_sregs2(self.fd)?;
        if (sregs2.cr0 & X86_CR0_PE_PG) != X86_CR0_PE_PG
            || (sregs2.efer & X86_EFER_LME_LMA) != X86_EFER_LME_LMA
            || sregs2.cs.base != 0
            || sregs2.cs.l != 1
            || sregs2.cs.dpl != 0
            || sregs2.cs.present != 1
        {
            return Err(HyperlightError::InvalidPausedMachine {
                reason: "scalar OUT completion requires paged 64-bit long mode with flat CPL0 CS",
            });
        }
        for delta in [0u64, insn_len - 1] {
            let gva = owed.old_regs.rip.checked_add(delta).ok_or(
                HyperlightError::InvalidPausedMachine {
                    reason: "scalar OUT RIP wraps address space",
                },
            )?;
            let gpa = expected_gpa + delta;
            let tr = self
                .fd
                .translate_gva(gva)
                .map_err(|e| new_error!("translate scalar OUT GVA {gva:#x}: {e}"))?;
            if tr.valid != 1 || tr.physical_address != gpa {
                return Err(HyperlightError::InvalidPausedMachine {
                    reason: "scalar OUT GVA does not map to sealed executable GPA",
                });
            }
        }
        let events = self
            .fd
            .get_vcpu_events()
            .map_err(|e| new_error!("read VCPU_EVENTS before scalar OUT completion: {e}"))?;
        if events.exception.pending != 0 {
            return Err(HyperlightError::InvalidPausedMachine {
                reason: "scalar OUT completion refused with pending exception",
            });
        }
        let dregs = self
            .fd
            .get_debug_regs()
            .map_err(|e| new_error!("read DEBUGREGS before scalar OUT completion: {e}"))?;
        verify_scalar_out_hygiene(owed.old_regs.rflags, owed.port, dregs.dr7)?;

        self.scratch.with_partition_run(|| {
            let (run_err, new_regs) = {
                {
                    let run = self.fd.get_kvm_run();
                    run.s.regs.regs = paused_to_regs(&POISON_GPRS);
                    run.request_interrupt_window = 0;
                    run.kvm_valid_regs = u64::from(KVM_SYNC_X86_REGS);
                    run.kvm_dirty_regs = 0;
                    run.immediate_exit = 1;
                }
                let run_err = match self.fd.run() {
                    Err(e) if e.errno() == libc::EINTR => Ok(()),
                    Err(e) => Err(new_error!("retire scalar OUT: {e}")),
                    Ok(exit) => Err(new_error!(
                        "unexpected guest exit retiring scalar OUT: {exit:?}"
                    )),
                };
                let run = self.fd.get_kvm_run();
                // SAFETY: `KVM_SYNC_X86_REGS` selects `s.regs.regs` in `kvm_run`.
                let synced = unsafe { run.s.regs.regs };
                let _reset = ResetKvmRunControls(run);
                (run_err, synced)
            };
            run_err?;
            stats.scalar_out_retirements += 1;
            verify_scalar_out_completion(
                &regs_to_paused(&owed.old_regs),
                &regs_to_paused(&new_regs),
                insn_len,
            )?;
            Ok(new_regs)
        })?
    }

    fn runnable(&self) -> Result<()> {
        self.fd
            .set_mp_state(kvm_mp_state {
                mp_state: KVM_MP_STATE_RUNNABLE,
            })
            .map_err(|e| new_error!("set runnable MP state: {e}"))
    }
}

#[cfg(test)]
#[allow(deprecated)]
mod tests {
    use super::*;

    const BULK_PAGES: usize = 7680;
    const BULK_TAG: u64 = 0x5a5a_0000_0000_0000;

    #[test]
    fn uapi_sregs2_xsave2_and_device_attr_ioctl_numbers_match_kernel() {
        assert_eq!(KVM_GET_SREGS2_IOCTL() as u32, 0x8140_aecc);
        assert_eq!(KVM_SET_SREGS2_IOCTL() as u32, 0x4140_aecd);
        assert_eq!(KVM_GET_XSAVE2_IOCTL() as u32, 0x9000_aecf);
        assert_eq!(KVM_SET_XSAVE_IOCTL() as u32, 0x5000_aea5);
        assert_eq!(KVM_SET_DEVICE_ATTR_IOCTL() as u32, 0x4018_aee1);
        assert_eq!(KVM_GET_DEVICE_ATTR_IOCTL() as u32, 0x4018_aee2);
        assert_eq!(KVM_HAS_DEVICE_ATTR_IOCTL() as u32, 0x4018_aee3);
    }

    #[test]
    fn sealed_initrd_digest_parity_bounds_and_multi_reuse() {
        use std::io::Write;

        use hyperlight_common::version_note::{
            FEATURE_SMP, GuestFeatures, HYPERLIGHT_FEATURES_NOTE_TYPE,
        };
        use sha2::{Digest, Sha256};

        use crate::mem::layout::{
            KVM_SMP_HIGH_INITRD_GPA, KVM_SMP_HIGH_INITRD_LIMIT, KVM_SMP_INITRD_GPA,
        };

        // Empty and oversized archives are rejected up front.
        assert!(SealedKvmSmpInitrd::new(&[]).is_err());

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

        let from_mem = SealedKvmSmpInitrd::new(&raw).unwrap();
        assert_eq!(from_mem.orig_len(), unaligned_len);
        assert_eq!(from_mem.padded_len(), 4 * 4096);
        assert_eq!(from_mem.padded_sha256(), expected_sha);
        assert_eq!(from_mem.as_padded_slice(), expected_padded.as_slice());

        let mut tmp = tempfile::NamedTempFile::new().unwrap();
        tmp.write_all(&raw).unwrap();
        tmp.flush().unwrap();
        let from_file = SealedKvmSmpInitrd::from_file(tmp.path()).unwrap();
        assert_eq!(from_file.orig_len(), from_mem.orig_len());
        assert_eq!(from_file.padded_len(), from_mem.padded_len());
        assert_eq!(from_file.padded_sha256(), expected_sha);
        assert_eq!(from_file.as_padded_slice(), expected_padded.as_slice());

        let empty_tmp = tempfile::NamedTempFile::new().unwrap();
        assert!(SealedKvmSmpInitrd::from_file(empty_tmp.path()).is_err());

        let oversized_tmp = tempfile::NamedTempFile::new().unwrap();
        oversized_tmp
            .as_file()
            .set_len(KVM_SMP_HIGH_INITRD_LIMIT + 1)
            .unwrap();
        assert!(SealedKvmSmpInitrd::from_file(oversized_tmp.path()).is_err());

        // Validate GPA bounds, slot-count check, cached O(1) SHA-256, and multi-reuse.
        let desc = GuestFeatures {
            features: FEATURE_SMP,
            cpu_maxcount: 4,
        }
        .to_desc();
        let elf = crate::mem::elf::tests::elf_with_features(&[(
            "Hyperlight",
            HYPERLIGHT_FEATURES_NOTE_TYPE,
            &desc,
        )]);
        let mut cfg = crate::sandbox::SandboxConfiguration::default();
        cfg.set_num_vcpus(2).unwrap();
        cfg.set_scratch_size(4 << 20);
        let img = image::Image::load(elf, cfg, image::Privatization::Eager, false).unwrap();

        assert!(
            img.attach_sealed_initrd(0xdead_0000, from_mem.clone(), 16)
                .is_err()
        );
        assert!(
            img.attach_sealed_initrd(KVM_SMP_INITRD_GPA, from_mem.clone(), 2)
                .is_err()
        );

        let attached_low = img
            .attach_sealed_initrd(KVM_SMP_INITRD_GPA, from_mem.clone(), 16)
            .unwrap();
        let attached_high = img
            .attach_sealed_initrd(KVM_SMP_HIGH_INITRD_GPA, from_file.clone(), 16)
            .unwrap();
        let attached_reuse = img
            .attach_sealed_initrd(KVM_SMP_HIGH_INITRD_GPA, from_mem.clone(), 16)
            .unwrap();
        assert_eq!(
            attached_low.gpa_and_sha256(),
            (KVM_SMP_INITRD_GPA, expected_sha)
        );
        assert_eq!(
            attached_high.gpa_and_sha256(),
            (KVM_SMP_HIGH_INITRD_GPA, expected_sha)
        );
        assert_eq!(
            attached_reuse.gpa_and_sha256(),
            (KVM_SMP_HIGH_INITRD_GPA, expected_sha)
        );

        // A 17 MiB sealed initrd fits at 0x100000000 (2 MiB-aligned for THP EPT PDEs)
        // but is rejected at 0xFEF00000 (limit 0x10BC000).
        let medium_tmp = tempfile::NamedTempFile::new().unwrap();
        medium_tmp.as_file().set_len(17 << 20).unwrap();
        let medium = SealedKvmSmpInitrd::from_file(medium_tmp.path()).unwrap();
        assert_eq!(medium.padded_len(), 17 << 20);
        assert_eq!(
            medium.base_addr() % crate::mem::shared_mem::GUEST_MEMORY_ALIGNMENT,
            0
        );
        #[cfg(all(target_os = "linux", not(miri)))]
        {
            let page = page_size::get();
            let pid = std::process::id().try_into().unwrap();
            let maps = proc_maps::get_process_maps(pid).unwrap();
            for initrd in [&from_mem, &from_file, &medium] {
                let base = initrd.base_addr();
                let len = initrd.padded_len();
                for addr in (base..base + len).step_by(page) {
                    assert!(
                        maps.iter().any(|m| {
                            (m.start()..m.start() + m.size()).contains(&addr)
                                && m.is_read()
                                && !m.is_write()
                                && !m.is_exec()
                        }),
                        "SealedKvmSmpInitrd page at {addr:#x} is not mapped PROT_READ-only"
                    );
                }
                for guard in [base - page, base + len] {
                    assert!(
                        maps.iter().any(|m| {
                            (m.start()..m.start() + m.size()).contains(&guard)
                                && !m.is_read()
                                && !m.is_write()
                                && !m.is_exec()
                        }),
                        "SealedKvmSmpInitrd guard page at {guard:#x} is not PROT_NONE"
                    );
                }
            }
            if let Ok(smaps) = std::fs::read_to_string("/proc/self/smaps") {
                let needle = format!(
                    "{:x}-{:x} ",
                    medium.base_addr(),
                    medium.base_addr() + medium.padded_len()
                );
                let mut in_vma = false;
                let mut anon_huge_kb = None;
                for line in smaps.lines() {
                    if let Some(rest) = line.strip_prefix(&needle) {
                        assert!(
                            rest.starts_with("r--p "),
                            "expected r--p in /proc/self/smaps, got {line}"
                        );
                        in_vma = true;
                    } else if in_vma {
                        if let Some(val) = line.strip_prefix("AnonHugePages:") {
                            anon_huge_kb = val
                                .split_whitespace()
                                .next()
                                .and_then(|n| n.parse::<usize>().ok());
                            break;
                        } else if line.contains('-')
                            && line.split_whitespace().nth(1).is_some_and(|p| p.len() == 4)
                        {
                            break;
                        }
                    }
                }
                println!(
                    "SealedKvmSmpInitrd 17 MiB VMA {:x}..{:x} r--p AnonHugePages={anon_huge_kb:?} kB",
                    medium.base_addr(),
                    medium.base_addr() + medium.padded_len()
                );
            }
        }
        assert!(
            img.attach_sealed_initrd(KVM_SMP_INITRD_GPA, medium.clone(), 16)
                .is_err()
        );
        assert!(
            img.attach_sealed_initrd(KVM_SMP_HIGH_INITRD_GPA, medium, 16)
                .is_ok()
        );
    }

    #[test]
    fn ipi_pacer_allows_256_zero_delay_burst_refills_and_enforces_deadline() {
        use std::time::{Duration, Instant};

        let t0 = Instant::now();
        let deadline = t0 + Duration::from_secs(1);
        let mut pacer = IpiPacer::default();

        for _ in 0..IPI_BURST_CAPACITY {
            assert_eq!(pacer.acquire(t0, deadline).unwrap(), None);
        }
        assert_eq!(
            pacer.acquire(t0, deadline).unwrap(),
            Some(t0 + Duration::from_micros(2))
        );
        assert_eq!(
            pacer.acquire(t0, deadline).unwrap(),
            Some(t0 + Duration::from_micros(4))
        );

        // Advancing 200 us refills 100 zero-delay tokens (minus the 2 paced above = 98).
        let t1 = t0 + Duration::from_micros(200);
        for _ in 0..98 {
            assert_eq!(pacer.acquire(t1, deadline).unwrap(), None);
        }
        assert_eq!(
            pacer.acquire(t1, deadline).unwrap(),
            Some(t1 + Duration::from_micros(2))
        );

        // Idle period caps refill back at IPI_BURST_CAPACITY (never unbounded).
        let t2 = t1 + Duration::from_millis(20);
        for _ in 0..IPI_BURST_CAPACITY {
            assert_eq!(pacer.acquire(t2, deadline).unwrap(), None);
        }
        let tight_deadline = t2 + Duration::from_micros(2);
        assert!(pacer.acquire(t2, tight_deadline).is_err());

        pacer.reset();
        assert_eq!(pacer.acquire(t2, tight_deadline).unwrap(), None);
    }

    #[test]
    fn image_load_rejects_noncanonical_and_xapic_et_exec_gvas() {
        use hyperlight_common::version_note::{
            FEATURE_SMP, GuestFeatures, HYPERLIGHT_FEATURES_NOTE_TYPE,
        };

        let desc = GuestFeatures {
            features: FEATURE_SMP,
            cpu_maxcount: 4,
        }
        .to_desc();
        let template = crate::mem::elf::tests::elf_with_features(&[(
            "Hyperlight",
            HYPERLIGHT_FEATURES_NOTE_TYPE,
            &desc,
        )]);
        let patch_et_exec = |vaddr: u64, memsz: u64| {
            let mut elf = template.clone();
            elf[24..32].copy_from_slice(&vaddr.to_le_bytes());
            elf[80..88].copy_from_slice(&vaddr.to_le_bytes());
            elf[88..96].copy_from_slice(&vaddr.to_le_bytes());
            elf[104..112].copy_from_slice(&memsz.to_le_bytes());
            elf
        };
        let mut cfg = crate::sandbox::SandboxConfiguration::default();
        cfg.set_num_vcpus(2).unwrap();
        cfg.set_scratch_size(4 << 20);

        assert!(
            image::Image::load(
                patch_et_exec(0x4000, 0x1000),
                cfg,
                image::Privatization::Eager,
                false,
            )
            .is_ok()
        );
        for (vaddr, memsz) in [
            (0xfee0_0000, 0x1000),
            (0xfedf_f000, 0x2000),
            (1u64 << 47, 0x1000),
            ((1u64 << 47) - 0x1000, 0x2000),
            (0xffff_8000_0000_0000, 0x1000),
        ] {
            let err = image::Image::load(
                patch_et_exec(vaddr, memsz),
                cfg,
                image::Privatization::Eager,
                false,
            )
            .err()
            .unwrap();
            assert!(
                err.to_string()
                    .contains("SMP ELF overlaps a reserved address range"),
                "unexpected error for ({vaddr:#x}, {memsz:#x}): {err}"
            );
        }
    }

    fn smp_step_call() -> hyperlight_common::flatbuffer_wrappers::function_call::FunctionCall {
        use hyperlight_common::flatbuffer_wrappers::function_call::{
            FunctionCall, FunctionCallType,
        };
        use hyperlight_common::flatbuffer_wrappers::function_types::{Value, ValueType, smallvec};

        FunctionCall::new(
            "step".into(),
            smallvec![Value::UInt(7)],
            FunctionCallType::Guest,
            &[ValueType::UInt],
        )
    }

    /// Compile the SMP test guest with extra sources and compiler arguments.
    pub(super) fn smp_fixture(
        extra: &[(&str, &str)],
        args: &[String],
    ) -> (
        Vec<u8>,
        fn() -> hyperlight_common::flatbuffer_wrappers::function_call::FunctionCall,
    ) {
        use hyperlight_common::flatbuffer_wrappers::function_call::{
            FunctionCall, FunctionCallType,
        };
        use hyperlight_common::flatbuffer_wrappers::function_types::{
            FunctionCallResult, Value, ValueType, smallvec,
        };
        use hyperlight_common::stream::{DEFAULT_WINDOW, Mux, Side};
        use hyperlight_common::transport::PendingMessage;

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
            "{}",
            String::from_utf8_lossy(&cc.stderr)
        );
        (std::fs::read(path).unwrap(), smp_step_call)
    }

    #[test]
    #[ignore = "requires Linux x86-64 KVM and a native ELF assembler"]
    fn parallel_elf_boot() {
        use std::time::{Duration, Instant};

        use hyperlight_common::flatbuffer_wrappers::function_types::Value;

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
                        .call(step(), Instant::now() + Duration::from_secs(5))
                        .unwrap();
                    assert_eq!(
                        result.into_inner().unwrap().as_slice(),
                        &[Value::UInt(expected)]
                    );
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
            Err(crate::HyperlightError::UnsupportedSmpOperation)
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
                Err(crate::HyperlightError::UnsupportedSmpOperation)
            ));
            assert!(matches!(
                sandbox.call::<u32>("step", 7u32),
                Err(crate::HyperlightError::UnrecoverableSandbox)
            ));
        }
    }

    fn echo_registry() -> crate::sandbox::host_funcs::FunctionRegistry {
        let mut funcs = crate::HostFunctions::empty();
        funcs
            .register_concurrent_host_function("echo", |n: u32| Ok(n + 10))
            .unwrap();
        funcs.into_inner()
    }

    fn bulk_fixture(
        touch: usize,
        read: usize,
    ) -> (
        Vec<u8>,
        usize,
        fn() -> hyperlight_common::flatbuffer_wrappers::function_call::FunctionCall,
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
        let (elf, _) = smp_fixture(&[], &["-DTEST_CPL0_SYSCALL".into()]);
        let mut sandbox = builder(elf)
            .build_kvm_smp_with_cpl0_syscalls(timeout, None)
            .unwrap();
        assert!(matches!(
            sandbox.snapshot(),
            Err(crate::HyperlightError::UnsupportedSmpOperation)
        ));
        assert_eq!(sandbox.call::<u32>("step", 7u32).unwrap(), 17);
    }

    #[test]
    #[ignore = "requires Linux x86-64 KVM and a native ELF assembler"]
    fn initrd_boot_retains_calls() {
        check_initrd_boot(crate::mem::layout::KVM_SMP_INITRD_GPA, 4097);
    }

    #[test]
    #[ignore = "requires Linux x86-64 KVM and a native ELF assembler"]
    fn high_initrd_boot_retains_calls() {
        check_initrd_boot(crate::mem::layout::KVM_SMP_HIGH_INITRD_GPA, 71_412_736);
    }

    fn check_initrd_boot(gpa: u64, len: usize) {
        let (elf, _) = smp_fixture(
            &[],
            &[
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
        assert!(matches!(
            sandbox.snapshot(),
            Err(crate::HyperlightError::UnsupportedSmpOperation)
        ));
        assert_eq!(sandbox.call::<u32>("step", 7u32).unwrap(), 17);
    }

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

        use hyperlight_common::flatbuffer_wrappers::function_types::Value;

        const TOUCH: usize = 64;
        const READ: usize = 64;
        let (bytes, bulk, step) = bulk_fixture(TOUCH, READ);
        let deadline = || Instant::now() + Duration::from_secs(10);
        let run = |sandbox: &mut SmpSandbox| {
            let regs = sandbox.boot(deadline()).unwrap();
            assert_eq!((regs.rbx, regs.rcx), (42, 1));
            for expected in [17, 18] {
                let result = sandbox.call(step(), deadline()).unwrap();
                assert_eq!(
                    result.into_inner().unwrap().as_slice(),
                    &[Value::UInt(expected)]
                );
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
            let result = a.call(step(), deadline()).unwrap();
            assert_eq!(
                result.into_inner().unwrap().as_slice(),
                &[Value::UInt(expected)]
            );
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

        a.boot(deadline()).unwrap();
        let rebooted = a.dirty_pages().unwrap();
        assert_eq!(rebooted, booted);
        assert_eq!(private_pages(&a), rebooted);
        for expected in [17, 18] {
            let result = a.call(step(), deadline()).unwrap();
            assert_eq!(
                result.into_inner().unwrap().as_slice(),
                &[Value::UInt(expected)]
            );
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
}
