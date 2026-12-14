// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The Hyperlight Authors.

//! KVM partition setup, signal kicks, and scalar-`OUT` retirement for x86-64 SMP.

use std::os::fd::AsRawFd;
use std::sync::atomic::{AtomicBool, Ordering};

use hyperlight_common::outb::{OutBAction, VmAction};
use kvm_bindings::{
    KVM_CAP_DISABLE_QUIRKS2, KVM_CAP_EXCEPTION_PAYLOAD, KVM_CAP_SPLIT_IRQCHIP, KVM_CAP_SREGS2,
    KVM_CAP_SYNC_REGS, KVM_CAP_XSAVE2, KVM_MP_STATE_RUNNABLE, KVM_SYNC_X86_REGS,
    KVM_X86_QUIRK_SLOT_ZAP_ALL, kvm_enable_cap, kvm_mp_state, kvm_regs, kvm_sregs2,
    kvm_userspace_memory_region,
};
use kvm_ioctls::{Cap, Kvm, VcpuFd, VmFd};
use parking_lot::Mutex;
use vmm_sys_util::ioctl::ioctl_with_mut_ref;
use vmm_sys_util::ioctl_ior_nr;

use crate::hypervisor::epoch::{Epoch, EpochKicker};
use crate::mem::shared_mem::{HostSharedMemory, SharedMemory};
use crate::{HyperlightError, Result, new_error};

mod boot;
mod image;
pub(crate) use boot::SmpSandbox;

const KVMIO: libc::c_uint = 0xae;
ioctl_ior_nr!(KVM_GET_SREGS2_IOCTL, KVMIO, 0xcc, kvm_sregs2);

pub(super) const FORBIDDEN_PIO_PORT: u16 = 0x7e;
const X86_EFLAGS_TF: u64 = 1 << 8;
const X86_EFLAGS_RF: u64 = 1 << 16;
const PARK_FORBIDDEN_RFLAGS: u64 = 0x0006_4700;
const PARK_FORBIDDEN_DR7: u64 = 0x20ff;
const X86_CR0_PE_PG: u64 = 0x8000_0001;
const X86_EFER_LME_LMA: u64 = 0x0000_0500;

pub(super) const POISON_REGS: kvm_regs = kvm_regs {
    rax: 0xdead_ead0_0000_0001,
    rbx: 0xdead_ead0_0000_0002,
    rcx: 0xdead_ead0_0000_0003,
    rdx: 0xdead_ead0_0000_0004,
    rsi: 0xdead_ead0_0000_0005,
    rdi: 0xdead_ead0_0000_0006,
    rsp: 0xdead_ead0_0000_0007,
    rbp: 0xdead_ead0_0000_0008,
    r8: 0xdead_ead0_0000_0009,
    r9: 0xdead_ead0_0000_000a,
    r10: 0xdead_ead0_0000_000b,
    r11: 0xdead_ead0_0000_000c,
    r12: 0xdead_ead0_0000_000d,
    r13: 0xdead_ead0_0000_000e,
    r14: 0xdead_ead0_0000_000f,
    r15: 0xdead_ead0_0000_0010,
    rip: 0xdead_0000_dead_0002,
    rflags: u64::MAX,
};

fn gprs_all_equal(a: &kvm_regs, b: &kvm_regs) -> bool {
    non_rip_gprs_equal(a, b) && a.rip == b.rip && a.rflags == b.rflags
}

fn non_rip_gprs_equal(a: &kvm_regs, b: &kvm_regs) -> bool {
    [
        a.rax, a.rbx, a.rcx, a.rdx, a.rsi, a.rdi, a.rsp, a.rbp, a.r8, a.r9, a.r10, a.r11, a.r12,
        a.r13, a.r14, a.r15,
    ] == [
        b.rax, b.rbx, b.rcx, b.rdx, b.rsi, b.rdi, b.rsp, b.rbp, b.r8, b.r9, b.r10, b.r11, b.r12,
        b.r13, b.r14, b.r15,
    ]
}

pub(super) fn is_poison_regs(r: &kvm_regs) -> bool {
    gprs_all_equal(r, &POISON_REGS)
}

pub(super) fn decode_scalar_out_bytes(
    bytes: &[u8],
    rdx: u64,
    port: u16,
    cpu_id: usize,
    startup: bool,
) -> Result<u64> {
    let invalid = |reason| HyperlightError::InvalidPausedMachine { reason };
    if port == FORBIDDEN_PIO_PORT {
        return Err(invalid("forbidden PIO port 0x7e"));
    }
    let allowed = match port {
        p if p == VmAction::Halt as u16 => cpu_id == 0,
        p if p == OutBAction::VirtqNotify as u16 => cpu_id < 8,
        p if p == VmAction::StartVcpu as u16 => cpu_id == 0 && startup,
        p if p == VmAction::SendIpi as u16 => cpu_id < 8,
        p if p == VmAction::ParkVcpu as u16 => (1..8).contains(&cpu_id),
        _ => false,
    };
    if !allowed {
        return Err(invalid("disallowed scalar OUT port for vCPU or epoch role"));
    }
    match bytes {
        [0xef, ..] if (rdx & 0xffff) == u64::from(port) => Ok(1),
        [0xe7, imm, ..] if u16::from(*imm) == port => Ok(2),
        _ => Err(invalid(
            "instruction at RIP is not a native scalar 32-bit OUT",
        )),
    }
}

fn verify_scalar_out_hygiene(rflags: u64, port: u16, dr7: u64) -> Result<()> {
    if (rflags & X86_EFLAGS_TF) != 0 {
        return Err(HyperlightError::InvalidPausedMachine {
            reason: "scalar OUT completion requires RFLAGS.TF == 0",
        });
    }
    if port == VmAction::ParkVcpu as u16 {
        if (rflags & PARK_FORBIDDEN_RFLAGS) != 0 {
            return Err(HyperlightError::InvalidPausedMachine {
                reason: "ParkVcpu(112) requires IF, TF, DF, NT, VM and AC clear in RFLAGS",
            });
        }
        if (dr7 & PARK_FORBIDDEN_DR7) != 0 {
            return Err(HyperlightError::InvalidPausedMachine {
                reason: "ParkVcpu(112) requires hardware debug traps disabled in DR7",
            });
        }
    }
    Ok(())
}

fn verify_scalar_out_completion(old: &kvm_regs, new: &kvm_regs, insn_len: u64) -> Result<()> {
    let invalid = |reason| HyperlightError::InvalidPausedMachine { reason };
    if !matches!(insn_len, 1 | 2) {
        return Err(invalid("invalid scalar OUT instruction length"));
    }
    if is_poison_regs(new) {
        return Err(invalid(
            "KVM_RUN returned without syncing registers over poison sentinel",
        ));
    }
    if !non_rip_gprs_equal(old, new) {
        return Err(invalid("scalar OUT completion mutated a non-RIP GPR"));
    }
    if old.rip.checked_add(insn_len) != Some(new.rip) {
        return Err(invalid(
            "scalar OUT completion did not advance RIP by instruction length",
        ));
    }
    if new.rflags != (old.rflags & !X86_EFLAGS_RF) {
        return Err(invalid("scalar OUT completion produced unexpected RFLAGS"));
    }
    Ok(())
}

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
    vm: VmFd,
    image: Option<image::Backing>,
    initrd: Option<crate::mem::shared_mem::ReadonlySharedMemory>,
    scratch_gpa: u64,
    scratch: HostSharedMemory,
    count: usize,
    vcpu_mmap_size: usize,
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

    #[allow(deprecated)]
    fn new(
        kvm: &Kvm,
        count: usize,
        scratch: HostSharedMemory,
        gpa: u64,
        config: &crate::sandbox::SandboxConfiguration,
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

        let supported_quirks = vm.check_extension_raw(KVM_CAP_DISABLE_QUIRKS2.into());
        let supported_quirks_mask = if supported_quirks > 0 {
            supported_quirks as u64
        } else {
            0
        };
        let disabled_quirks2 = supported_quirks_mask & u64::from(KVM_X86_QUIRK_SLOT_ZAP_ALL);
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
            &[kvm_ioctls::MsrFilterRange {
                flags: kvm_ioctls::MsrFilterRangeFlags::READ,
                base: crate::hypervisor::regs::MSR_TSC_AUX,
                msr_count: 1,
                bitmap: &[1],
            }],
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
        let _ = vm.as_raw_fd();
        Ok(Self {
            epoch,
            vm,
            image: None,
            initrd: None,
            scratch_gpa: gpa,
            scratch,
            count,
            vcpu_mmap_size,
            kicks: std::sync::Arc::new(Kicks {
                signal: libc::SIGRTMIN() + i32::from(config.get_interrupt_vcpu_sigrtmin_offset()),
                non_kill_fenced: AtomicBool::new(false),
                tombstoned: AtomicBool::new(false),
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
            let star = (8 << 48) | (8 << 32);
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

    /// Retire a validated 32-bit scalar `OUT` on its owning worker thread using
    /// `immediate_exit = 1`, `KVM_SYNC_X86_REGS`, `kvm_dirty_regs = 0`, and a poison sentinel.
    pub(super) fn complete_scalar_out(
        &mut self,
        image: &image::Image,
        owed: OwedOut,
        startup: bool,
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
        let sregs2 = get_sregs2(&self.fd)?;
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
                    run.s.regs.regs = POISON_REGS;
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
            verify_scalar_out_completion(&owed.old_regs, &new_regs, insn_len)?;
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
