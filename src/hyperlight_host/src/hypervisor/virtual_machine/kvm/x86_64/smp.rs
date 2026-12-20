// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The Hyperlight Authors.

//! KVM partition setup, signal kicks, and scalar-`OUT` retirement for x86-64 SMP.

#![allow(dead_code)]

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

#[allow(dead_code)]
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

#[allow(dead_code)]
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

#[allow(dead_code)]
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

#[allow(dead_code)]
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

#[allow(dead_code)]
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

#[allow(dead_code)]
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
