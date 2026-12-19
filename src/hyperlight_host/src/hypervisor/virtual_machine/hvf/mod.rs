// SPDX-License-Identifier: Apache-2.0
// Copyright 2025 The Hyperlight Authors.

//! # Bridging Hyperlight's assumptions with Hypervisor.framework
//!
//! Hypervisor.framework has some constraints that run counter to the
//! flexibility provided by the usual Hyperlight API. In particular,
//! hvf assumes that there is only <= 1 VM per process, and <= 1 VCPU
//! per thread.
//!
//! ## Supporting more than one Sandbox per process
//!
//! This is not yet implemented, but we plan to support >1 sandbox per
//! process by using nested virtualisation on platforms where it is
//! available, making each sandbox a nested guest VM. This does,
//! unfortunately, of course have some performance implications.
//!
//! ## Supporting [`core::marker::Send`] on Sandboxes
//!
//! The Hyperlight public API constraints sandboxes (and, by
//! extension, hypervisor API implementations) to implement
//! [`core::marker::Send`]. Other hypervisors have one vCPU but allow
//! the vCPU handle to be migrated across threads, although this comes
//! with severe performance impact in some cases (e.g. KVM).
//!
//! Unfortunately, this does not work on hvf, since cross-thread
//! access is prohibited (most `hv_vcpu_` functions note that "This
//! function must be called by the owning thread") rather than merely
//! unperformant.
//!
//! There are, largely, two approaches that we could use to work
//! around this. We could either:
//!
//! 1. Create a dedicated vcpu thread, and implement sandbox
//!    operations as RPCs to that thread
//! 2. Create one vcpu per thread-from-which-a-Sandbox-is-used, and
//!    reset that vcpu's state to match the correct sandbox whenever a
//!    sandbox operation is called.
//!
//! A long time ago, Hyperlight briefly unconditionally used approach
//! (1) on all hypervisors, but it had unacceptable performance impact
//! on most of them.
//!
//! Although an implementation of (1) scoped just to hvf could make
//! sense, this module presently implements (2), on the rationale that
//! it ought to be /possible/ for a host application to get decent
//! performance out of (2) (if the host application exercises some
//! discipline and uses a 1:1 mapping between sandboxes and threads;
//! although there is some unavoidable overhead due to needing to sync
//! registers on every VM exit, unfortunately), but an implementation
//! based on (1) would have to create the thread up-front (not knowing
//! if the sandbox would in fact be Sent to another thread) and so
//! would impose unavoidable overhead on all consumers.
//!
//! Applications which wish to use multiple sandboxes per thread, or
//! multiple threads per sandbox, and to have decent performance on
//! Hypervisor.framework, should consider (and benchmark!) the
//! alternative architecture of keeping the sandbox itself on a single
//! thread and pass data/make RPCs to/from that thread.

use core::cell::RefCell;
use core::ffi;
use core::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, LazyLock};
use std::time::Duration;

use hyperlight_common::outb::VmAction;
use parking_lot::{Condvar, Mutex, RwLock, RwLockReadGuard, RwLockWriteGuard};

use super::{
    CreateVmError, HvfSyncError, HypervisorError, MapMemoryError, MemorySpaceInstallError,
    RegisterError, ResetVcpuError, RunVcpuError, UnmapMemoryError, Vcpu, VirtualMachine, VmExit,
};
use crate::hypervisor::InterruptHandleImpl;
use crate::hypervisor::regs::{
    CommonDebugRegs, CommonFpu, CommonRegisters, CommonSpecialRegisters,
};
use crate::mem::memory_region::{MemoryRegion, MemoryRegionFlags, MemoryRegionType};
use crate::mem::shared_mem::{ReadonlySharedMemory, SharedMemoryError};

#[cfg(target_arch = "aarch64")]
pub(crate) mod smp;
#[cfg(target_arch = "aarch64")]
pub use smp::SealedHvfSmpInitrd;

#[allow(
    clippy::all,
    dead_code,
    non_snake_case,
    non_upper_case_globals,
    non_camel_case_types
)] // bindgen
pub(crate) mod bindings {
    include!(concat!(env!("OUT_DIR"), "/hvf_bindings.rs"));
    impl hv_return_t {
        pub(super) fn is_success(&self) -> Result<(), super::HypervisorError> {
            if self.0.0.0 == HV_SUCCESS {
                Ok(())
            } else {
                Err(super::HypervisorError::HvfError(*self))
            }
        }
        pub(super) fn unless_success<T>(
            &self,
            f: impl Fn(super::HypervisorError) -> T,
        ) -> Result<(), T> {
            self.is_success().map_err(f)
        }
    }
    impl core::fmt::Display for hv_return_t {
        fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> Result<(), core::fmt::Error> {
            write!(f, "0x{:x}", self.0.0.0)
        }
    }
    // the default base-10 signed printout is totally useless
    impl core::fmt::Debug for hv_return_t {
        fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> Result<(), core::fmt::Error> {
            write!(f, "0x{:x}", self.0.0.0)
        }
    }
}

pub(super) fn is_hypervisor_present() -> bool {
    let mut val: ffi::c_int = 0;
    let mut len: usize = core::mem::size_of::<ffi::c_int>();
    let ret = unsafe {
        libc::sysctlbyname(
            c"kern.hv_support".as_ptr(),
            &raw mut val as *mut ffi::c_void,
            &raw mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    ret == 0 && val == 1
}

/// Set `QOS_CLASS_USER_INTERACTIVE` permanently on a dedicated HVF vCPU owner thread.
pub(super) fn set_vcpu_thread_interactive_qos() {
    // SAFETY: `pthread_set_qos_class_self_np` adjusts only the calling thread's
    // macOS scheduling QoS class and accepts relative priority `0`.
    let _ = unsafe {
        libc::pthread_set_qos_class_self_np(libc::qos_class_t::QOS_CLASS_USER_INTERACTIVE, 0)
    };
}

/// Read the Apple Silicon architectural counter frequency (`CNTFRQ_EL0`) in Hz.
#[cfg(target_arch = "aarch64")]
pub(super) fn host_cntfrq_hz() -> u64 {
    let hz: u64;
    // SAFETY: `mrs _, cntfrq_el0` is unprivileged at EL0 on macOS AArch64.
    unsafe {
        core::arch::asm!("mrs {}, cntfrq_el0", out(reg) hz, options(nomem, nostack, preserves_flags));
    }
    hz
}

/// Read the macOS `mach_absolute_time()` tick counter (`CNTPCT_EL0` on Apple Silicon).
#[cfg(target_arch = "aarch64")]
pub(super) fn host_mach_absolute_time() -> u64 {
    unsafe extern "C" {
        fn mach_absolute_time() -> u64;
    }
    // SAFETY: `mach_absolute_time` is a pure Darwin kernel/commpage read with no preconditions.
    unsafe { mach_absolute_time() }
}

/// Elevate a caller thread to `QOS_CLASS_USER_INTERACTIVE` for the duration of
/// single-vCPU HVF guest execution and restore its previous QoS class on drop.
struct InteractiveQosGuard {
    restore: Option<(libc::qos_class_t, libc::c_int)>,
}

impl InteractiveQosGuard {
    fn enter() -> Self {
        let mut prev_class = libc::qos_class_t::QOS_CLASS_DEFAULT;
        let mut prev_rel: libc::c_int = 0;
        // SAFETY: `pthread_self` identifies the calling thread and both output pointers are valid.
        let got = unsafe {
            libc::pthread_get_qos_class_np(
                libc::pthread_self(),
                &raw mut prev_class,
                &raw mut prev_rel,
            )
        };
        if got == 0
            && !matches!(
                prev_class,
                libc::qos_class_t::QOS_CLASS_USER_INTERACTIVE
                    | libc::qos_class_t::QOS_CLASS_UNSPECIFIED
            )
        {
            // SAFETY: Valid QoS class and relative priority `0` on the calling thread.
            if unsafe {
                libc::pthread_set_qos_class_self_np(
                    libc::qos_class_t::QOS_CLASS_USER_INTERACTIVE,
                    0,
                )
            } == 0
            {
                return Self {
                    restore: Some((prev_class, prev_rel)),
                };
            }
        }
        Self { restore: None }
    }
}

impl Drop for InteractiveQosGuard {
    fn drop(&mut self) {
        if let Some((prev_class, prev_rel)) = self.restore {
            // SAFETY: Restores the QoS class and relative priority queried on entry.
            let _ = unsafe { libc::pthread_set_qos_class_self_np(prev_class, prev_rel) };
        }
    }
}

// Used to figure out when registers have been updated since the last
// time that the sandbox ran on this vcpu & need to be sync'd back.
#[derive(Clone, Copy, Default, Debug)]
struct EpochStamped<T> {
    value: T,
    epoch: u64,
}

#[derive(Clone, Copy, PartialEq, Debug)]
struct SandboxId(u64);

static MAX_CPUS: LazyLock<u64> = LazyLock::new(|| {
    let mut count: u32 = 0;
    if unsafe { bindings::hv_vm_get_max_vcpu_count(&mut count) }
        .is_success()
        .is_ok()
    {
        count as u64
    } else {
        // If this simple query was not successful, we may not be
        // likely to have much more success with anything
        // else. However, since signalling an error from here is
        // somewhat awkward, we instead return 1, allowing code to try
        // to create 1 but not assume anything about how many are
        // supported.
        1u64
    }
});
static CPUS_CREATED: Mutex<u64> = Mutex::new(0);
static CPUS_NOTIFIER: Condvar = Condvar::new();

#[derive(Debug)]
pub(super) struct CpuReservation {
    count: u64,
    prev_created: u64,
}

impl CpuReservation {
    fn should_keep_single(&self) -> bool {
        self.prev_created < (*MAX_CPUS).saturating_sub(1)
    }
}

impl Drop for CpuReservation {
    fn drop(&mut self) {
        if self.count != 0 {
            let mut nr = CPUS_CREATED.lock();
            *nr = nr.saturating_sub(self.count);
            drop(nr);
            CPUS_NOTIFIER.notify_all();
        }
    }
}

/// Reserve `count` HVF vCPU slots all-or-none from [`MAX_CPUS`].
pub(super) fn reserve_cpus(
    count: u64,
    timeout: Duration,
) -> Result<CpuReservation, VcpuCreateError> {
    let max = *MAX_CPUS;
    if count == 0 || count > max {
        return Err(TimeoutableError::Error(HypervisorError::HvfError(
            bindings::hv_return_t(bindings::mach_error_t(bindings::kern_return_t(
                bindings::HV_NO_RESOURCES,
            ))),
        )));
    }
    let mut nr = CPUS_CREATED.lock();
    if CPUS_NOTIFIER
        .wait_while_for(&mut nr, |nr| nr.saturating_add(count) > max, timeout)
        .timed_out()
    {
        return Err(TimeoutableError::Timeout);
    }
    let prev_created = *nr;
    *nr += count;
    Ok(CpuReservation {
        count,
        prev_created,
    })
}

pub(super) struct HvfCpu {
    pub(super) id: bindings::hv_vcpu_t,
    pub(super) exit: *mut bindings::hv_vcpu_exit_t,
    current_loaded: Option<EpochStamped<SandboxId>>,
    reservation: Option<CpuReservation>,

    // reset_vcpu() needs to destroy the current vcpu before it can
    // create the new one, but when it creates the new one and assigns
    // it to the thread-local, the HvfCpu for the old one will be
    // dropped. This lets the Drop implementation know that that has
    // happened and avoid destroying the cpu a second time.
    destroyed_in_reset_vcpu: bool,
}

#[derive(Debug)]
pub(super) enum TimeoutableError<E> {
    Error(E),
    Timeout,
}
impl<E> From<E> for TimeoutableError<E> {
    fn from(e: E) -> Self {
        TimeoutableError::Error(e)
    }
}
trait IntoTimeoutableError<T, E>: Sized {
    fn itme(self) -> Result<T, TimeoutableError<E>>;
}
impl<T, E1, E2: From<E1>> IntoTimeoutableError<T, E2> for Result<T, E1> {
    fn itme(self) -> Result<T, TimeoutableError<E2>> {
        self.map_err(|e| TimeoutableError::Error(<E2 as From<E1>>::from(e)))
    }
}

pub(super) type VcpuCreateError = TimeoutableError<HypervisorError>;

impl HvfCpu {
    /// Do just the core FFI operations to create a new vcpu, without
    /// checking or modifying [`CPUS_CREATED`]. Used when slots have
    /// already been reserved via [`reserve_cpus`] or in [`reset_vcpu`].
    pub(super) fn new_unconditional() -> Result<Self, HypervisorError> {
        use core::mem::MaybeUninit;
        let mut vcpu: MaybeUninit<bindings::hv_vcpu_t> = MaybeUninit::zeroed();
        let mut exit: *mut bindings::hv_vcpu_exit_t = core::ptr::null_mut();
        unsafe {
            let config = bindings::hv_vcpu_config_create();
            let ret = bindings::hv_vcpu_create(vcpu.as_mut_ptr(), &raw mut exit, config);
            bindings::os_release(config.0 as *mut core::ffi::c_void);
            ret
        }
        .is_success()?;
        let id = unsafe { vcpu.assume_init() };
        Ok(Self {
            id,
            exit,
            current_loaded: None,
            reservation: None,
            destroyed_in_reset_vcpu: false,
        })
    }
    /// Must be called only once per thread.
    ///
    /// Returns the cpu and a boolean indicating whether it's wise to
    /// keep this cpu around for a nontrivial amount of time.
    fn new() -> Result<(Self, bool), VcpuCreateError> {
        let reservation = reserve_cpus(1, Duration::from_millis(10))?;
        let should_keep = reservation.should_keep_single();
        let mut cpu = Self::new_unconditional()?;
        cpu.reservation = Some(reservation);
        Ok((cpu, should_keep))
    }

    fn reset_vcpu(&mut self) -> Result<(), HypervisorError> {
        let reservation = self.reservation.take();
        if !self.destroyed_in_reset_vcpu {
            unsafe { bindings::hv_vcpu_destroy(self.id) }.is_success()?;
            self.destroyed_in_reset_vcpu = true;
        }
        let mut fresh = HvfCpu::new_unconditional()?;
        fresh.reservation = reservation;
        *self = fresh;
        Ok(())
    }

    pub(super) fn hv_vcpu_get_reg(&self, reg: bindings::hv_reg_t) -> Result<u64, HypervisorError> {
        let mut value: u64 = 0;
        unsafe { bindings::hv_vcpu_get_reg(self.id, reg, &raw mut value) }.is_success()?;
        Ok(value)
    }

    pub(super) fn hv_vcpu_set_reg(
        &mut self,
        reg: bindings::hv_reg_t,
        value: u64,
    ) -> Result<(), HypervisorError> {
        unsafe { bindings::hv_vcpu_set_reg(self.id, reg, value) }.is_success()
    }

    fn hv_vcpu_get_simd_fp_reg(
        &self,
        reg: bindings::hv_simd_fp_reg_t,
    ) -> Result<u128, HypervisorError> {
        let mut value: [u8; 16] = [0; 16];
        unsafe {
            bindings::hv_vcpu_get_simd_fp_reg_rsabi(self.id, reg, value.as_mut_ptr() as *mut i8)
        }
        .is_success()?;
        Ok(u128::from_ne_bytes(value))
    }

    fn hv_vcpu_set_simd_fp_reg(
        &mut self,
        reg: bindings::hv_simd_fp_reg_t,
        value: u128,
    ) -> Result<(), HypervisorError> {
        let bytes: [u8; 16] = value.to_ne_bytes();
        unsafe {
            bindings::hv_vcpu_set_simd_fp_reg_rsabi(self.id, reg, bytes.as_ptr() as *const i8)
        }
        .is_success()
    }

    pub(super) fn hv_vcpu_get_sys_reg(
        &self,
        reg: bindings::hv_sys_reg_t,
    ) -> Result<u64, HypervisorError> {
        let mut value: u64 = 0;
        unsafe { bindings::hv_vcpu_get_sys_reg(self.id, reg, &raw mut value) }.is_success()?;
        Ok(value)
    }

    pub(super) fn hv_vcpu_set_sys_reg(
        &mut self,
        reg: bindings::hv_sys_reg_t,
        value: u64,
    ) -> Result<(), HypervisorError> {
        unsafe { bindings::hv_vcpu_set_sys_reg(self.id, reg, value) }.is_success()
    }

    pub(super) fn set_vcpu_regs(&mut self, regs: &CommonRegisters) -> Result<(), HypervisorError> {
        use bindings::{hv_reg_t, hv_sys_reg_t};
        self.hv_vcpu_set_reg(hv_reg_t::HV_REG_X0, regs.x[0])?;
        self.hv_vcpu_set_reg(hv_reg_t::HV_REG_X1, regs.x[1])?;
        self.hv_vcpu_set_reg(hv_reg_t::HV_REG_X2, regs.x[2])?;
        self.hv_vcpu_set_reg(hv_reg_t::HV_REG_X3, regs.x[3])?;
        self.hv_vcpu_set_reg(hv_reg_t::HV_REG_X4, regs.x[4])?;
        self.hv_vcpu_set_reg(hv_reg_t::HV_REG_X5, regs.x[5])?;
        self.hv_vcpu_set_reg(hv_reg_t::HV_REG_X6, regs.x[6])?;
        self.hv_vcpu_set_reg(hv_reg_t::HV_REG_X7, regs.x[7])?;
        self.hv_vcpu_set_reg(hv_reg_t::HV_REG_X8, regs.x[8])?;
        self.hv_vcpu_set_reg(hv_reg_t::HV_REG_X9, regs.x[9])?;
        self.hv_vcpu_set_reg(hv_reg_t::HV_REG_X10, regs.x[10])?;
        self.hv_vcpu_set_reg(hv_reg_t::HV_REG_X11, regs.x[11])?;
        self.hv_vcpu_set_reg(hv_reg_t::HV_REG_X12, regs.x[12])?;
        self.hv_vcpu_set_reg(hv_reg_t::HV_REG_X13, regs.x[13])?;
        self.hv_vcpu_set_reg(hv_reg_t::HV_REG_X14, regs.x[14])?;
        self.hv_vcpu_set_reg(hv_reg_t::HV_REG_X15, regs.x[15])?;
        self.hv_vcpu_set_reg(hv_reg_t::HV_REG_X16, regs.x[16])?;
        self.hv_vcpu_set_reg(hv_reg_t::HV_REG_X17, regs.x[17])?;
        self.hv_vcpu_set_reg(hv_reg_t::HV_REG_X18, regs.x[18])?;
        self.hv_vcpu_set_reg(hv_reg_t::HV_REG_X19, regs.x[19])?;
        self.hv_vcpu_set_reg(hv_reg_t::HV_REG_X20, regs.x[20])?;
        self.hv_vcpu_set_reg(hv_reg_t::HV_REG_X21, regs.x[21])?;
        self.hv_vcpu_set_reg(hv_reg_t::HV_REG_X22, regs.x[22])?;
        self.hv_vcpu_set_reg(hv_reg_t::HV_REG_X23, regs.x[23])?;
        self.hv_vcpu_set_reg(hv_reg_t::HV_REG_X24, regs.x[24])?;
        self.hv_vcpu_set_reg(hv_reg_t::HV_REG_X25, regs.x[25])?;
        self.hv_vcpu_set_reg(hv_reg_t::HV_REG_X26, regs.x[26])?;
        self.hv_vcpu_set_reg(hv_reg_t::HV_REG_X27, regs.x[27])?;
        self.hv_vcpu_set_reg(hv_reg_t::HV_REG_X28, regs.x[28])?;
        self.hv_vcpu_set_reg(hv_reg_t::HV_REG_X29, regs.x[29])?;
        self.hv_vcpu_set_reg(hv_reg_t::HV_REG_X30, regs.x[30])?;
        // set SP_EL0 or SP_EL1 depending on SPSel
        if regs.pstate & 0x1 == 0x1 {
            self.hv_vcpu_set_sys_reg(hv_sys_reg_t::HV_SYS_REG_SP_EL1, regs.sp)?;
        } else {
            self.hv_vcpu_set_sys_reg(hv_sys_reg_t::HV_SYS_REG_SP_EL0, regs.sp)?;
        }
        self.hv_vcpu_set_reg(hv_reg_t::HV_REG_PC, regs.pc)?;
        self.hv_vcpu_set_reg(hv_reg_t::HV_REG_CPSR, regs.pstate)?;
        Ok(())
    }

    pub(super) fn get_vcpu_regs(&self) -> Result<CommonRegisters, HypervisorError> {
        use bindings::{hv_reg_t, hv_sys_reg_t};
        let pstate = self.hv_vcpu_get_reg(hv_reg_t::HV_REG_CPSR)?;
        Ok(CommonRegisters {
            x: [
                self.hv_vcpu_get_reg(hv_reg_t::HV_REG_X0)?,
                self.hv_vcpu_get_reg(hv_reg_t::HV_REG_X1)?,
                self.hv_vcpu_get_reg(hv_reg_t::HV_REG_X2)?,
                self.hv_vcpu_get_reg(hv_reg_t::HV_REG_X3)?,
                self.hv_vcpu_get_reg(hv_reg_t::HV_REG_X4)?,
                self.hv_vcpu_get_reg(hv_reg_t::HV_REG_X5)?,
                self.hv_vcpu_get_reg(hv_reg_t::HV_REG_X6)?,
                self.hv_vcpu_get_reg(hv_reg_t::HV_REG_X7)?,
                self.hv_vcpu_get_reg(hv_reg_t::HV_REG_X8)?,
                self.hv_vcpu_get_reg(hv_reg_t::HV_REG_X9)?,
                self.hv_vcpu_get_reg(hv_reg_t::HV_REG_X10)?,
                self.hv_vcpu_get_reg(hv_reg_t::HV_REG_X11)?,
                self.hv_vcpu_get_reg(hv_reg_t::HV_REG_X12)?,
                self.hv_vcpu_get_reg(hv_reg_t::HV_REG_X13)?,
                self.hv_vcpu_get_reg(hv_reg_t::HV_REG_X14)?,
                self.hv_vcpu_get_reg(hv_reg_t::HV_REG_X15)?,
                self.hv_vcpu_get_reg(hv_reg_t::HV_REG_X16)?,
                self.hv_vcpu_get_reg(hv_reg_t::HV_REG_X17)?,
                self.hv_vcpu_get_reg(hv_reg_t::HV_REG_X18)?,
                self.hv_vcpu_get_reg(hv_reg_t::HV_REG_X19)?,
                self.hv_vcpu_get_reg(hv_reg_t::HV_REG_X20)?,
                self.hv_vcpu_get_reg(hv_reg_t::HV_REG_X21)?,
                self.hv_vcpu_get_reg(hv_reg_t::HV_REG_X22)?,
                self.hv_vcpu_get_reg(hv_reg_t::HV_REG_X23)?,
                self.hv_vcpu_get_reg(hv_reg_t::HV_REG_X24)?,
                self.hv_vcpu_get_reg(hv_reg_t::HV_REG_X25)?,
                self.hv_vcpu_get_reg(hv_reg_t::HV_REG_X26)?,
                self.hv_vcpu_get_reg(hv_reg_t::HV_REG_X27)?,
                self.hv_vcpu_get_reg(hv_reg_t::HV_REG_X28)?,
                self.hv_vcpu_get_reg(hv_reg_t::HV_REG_X29)?,
                self.hv_vcpu_get_reg(hv_reg_t::HV_REG_X30)?,
            ],
            sp: if pstate & 0x1 == 0x1 {
                self.hv_vcpu_get_sys_reg(hv_sys_reg_t::HV_SYS_REG_SP_EL1)?
            } else {
                self.hv_vcpu_get_sys_reg(hv_sys_reg_t::HV_SYS_REG_SP_EL0)?
            },
            pc: self.hv_vcpu_get_reg(hv_reg_t::HV_REG_PC)?,
            pstate,
        })
    }

    pub(super) fn set_vcpu_fpregs(&mut self, regs: &CommonFpu) -> Result<(), HypervisorError> {
        use bindings::{hv_reg_t, hv_simd_fp_reg_t};
        self.hv_vcpu_set_simd_fp_reg(hv_simd_fp_reg_t::HV_SIMD_FP_REG_Q0, regs.v[0])?;
        self.hv_vcpu_set_simd_fp_reg(hv_simd_fp_reg_t::HV_SIMD_FP_REG_Q1, regs.v[1])?;
        self.hv_vcpu_set_simd_fp_reg(hv_simd_fp_reg_t::HV_SIMD_FP_REG_Q2, regs.v[2])?;
        self.hv_vcpu_set_simd_fp_reg(hv_simd_fp_reg_t::HV_SIMD_FP_REG_Q3, regs.v[3])?;
        self.hv_vcpu_set_simd_fp_reg(hv_simd_fp_reg_t::HV_SIMD_FP_REG_Q4, regs.v[4])?;
        self.hv_vcpu_set_simd_fp_reg(hv_simd_fp_reg_t::HV_SIMD_FP_REG_Q5, regs.v[5])?;
        self.hv_vcpu_set_simd_fp_reg(hv_simd_fp_reg_t::HV_SIMD_FP_REG_Q6, regs.v[6])?;
        self.hv_vcpu_set_simd_fp_reg(hv_simd_fp_reg_t::HV_SIMD_FP_REG_Q7, regs.v[7])?;
        self.hv_vcpu_set_simd_fp_reg(hv_simd_fp_reg_t::HV_SIMD_FP_REG_Q8, regs.v[8])?;
        self.hv_vcpu_set_simd_fp_reg(hv_simd_fp_reg_t::HV_SIMD_FP_REG_Q9, regs.v[9])?;
        self.hv_vcpu_set_simd_fp_reg(hv_simd_fp_reg_t::HV_SIMD_FP_REG_Q10, regs.v[10])?;
        self.hv_vcpu_set_simd_fp_reg(hv_simd_fp_reg_t::HV_SIMD_FP_REG_Q11, regs.v[11])?;
        self.hv_vcpu_set_simd_fp_reg(hv_simd_fp_reg_t::HV_SIMD_FP_REG_Q12, regs.v[12])?;
        self.hv_vcpu_set_simd_fp_reg(hv_simd_fp_reg_t::HV_SIMD_FP_REG_Q13, regs.v[13])?;
        self.hv_vcpu_set_simd_fp_reg(hv_simd_fp_reg_t::HV_SIMD_FP_REG_Q14, regs.v[14])?;
        self.hv_vcpu_set_simd_fp_reg(hv_simd_fp_reg_t::HV_SIMD_FP_REG_Q15, regs.v[15])?;
        self.hv_vcpu_set_simd_fp_reg(hv_simd_fp_reg_t::HV_SIMD_FP_REG_Q16, regs.v[16])?;
        self.hv_vcpu_set_simd_fp_reg(hv_simd_fp_reg_t::HV_SIMD_FP_REG_Q17, regs.v[17])?;
        self.hv_vcpu_set_simd_fp_reg(hv_simd_fp_reg_t::HV_SIMD_FP_REG_Q18, regs.v[18])?;
        self.hv_vcpu_set_simd_fp_reg(hv_simd_fp_reg_t::HV_SIMD_FP_REG_Q19, regs.v[19])?;
        self.hv_vcpu_set_simd_fp_reg(hv_simd_fp_reg_t::HV_SIMD_FP_REG_Q20, regs.v[20])?;
        self.hv_vcpu_set_simd_fp_reg(hv_simd_fp_reg_t::HV_SIMD_FP_REG_Q21, regs.v[21])?;
        self.hv_vcpu_set_simd_fp_reg(hv_simd_fp_reg_t::HV_SIMD_FP_REG_Q22, regs.v[22])?;
        self.hv_vcpu_set_simd_fp_reg(hv_simd_fp_reg_t::HV_SIMD_FP_REG_Q23, regs.v[23])?;
        self.hv_vcpu_set_simd_fp_reg(hv_simd_fp_reg_t::HV_SIMD_FP_REG_Q24, regs.v[24])?;
        self.hv_vcpu_set_simd_fp_reg(hv_simd_fp_reg_t::HV_SIMD_FP_REG_Q25, regs.v[25])?;
        self.hv_vcpu_set_simd_fp_reg(hv_simd_fp_reg_t::HV_SIMD_FP_REG_Q26, regs.v[26])?;
        self.hv_vcpu_set_simd_fp_reg(hv_simd_fp_reg_t::HV_SIMD_FP_REG_Q27, regs.v[27])?;
        self.hv_vcpu_set_simd_fp_reg(hv_simd_fp_reg_t::HV_SIMD_FP_REG_Q28, regs.v[28])?;
        self.hv_vcpu_set_simd_fp_reg(hv_simd_fp_reg_t::HV_SIMD_FP_REG_Q29, regs.v[29])?;
        self.hv_vcpu_set_simd_fp_reg(hv_simd_fp_reg_t::HV_SIMD_FP_REG_Q30, regs.v[30])?;
        self.hv_vcpu_set_simd_fp_reg(hv_simd_fp_reg_t::HV_SIMD_FP_REG_Q31, regs.v[31])?;
        self.hv_vcpu_set_reg(hv_reg_t::HV_REG_FPSR, regs.fpsr as u64)?;
        self.hv_vcpu_set_reg(hv_reg_t::HV_REG_FPCR, regs.fpcr as u64)?;
        Ok(())
    }

    pub(super) fn get_vcpu_fpregs(&mut self) -> Result<CommonFpu, HypervisorError> {
        use bindings::{hv_reg_t, hv_simd_fp_reg_t};
        Ok(CommonFpu {
            v: [
                self.hv_vcpu_get_simd_fp_reg(hv_simd_fp_reg_t::HV_SIMD_FP_REG_Q0)?,
                self.hv_vcpu_get_simd_fp_reg(hv_simd_fp_reg_t::HV_SIMD_FP_REG_Q1)?,
                self.hv_vcpu_get_simd_fp_reg(hv_simd_fp_reg_t::HV_SIMD_FP_REG_Q2)?,
                self.hv_vcpu_get_simd_fp_reg(hv_simd_fp_reg_t::HV_SIMD_FP_REG_Q3)?,
                self.hv_vcpu_get_simd_fp_reg(hv_simd_fp_reg_t::HV_SIMD_FP_REG_Q4)?,
                self.hv_vcpu_get_simd_fp_reg(hv_simd_fp_reg_t::HV_SIMD_FP_REG_Q5)?,
                self.hv_vcpu_get_simd_fp_reg(hv_simd_fp_reg_t::HV_SIMD_FP_REG_Q6)?,
                self.hv_vcpu_get_simd_fp_reg(hv_simd_fp_reg_t::HV_SIMD_FP_REG_Q7)?,
                self.hv_vcpu_get_simd_fp_reg(hv_simd_fp_reg_t::HV_SIMD_FP_REG_Q8)?,
                self.hv_vcpu_get_simd_fp_reg(hv_simd_fp_reg_t::HV_SIMD_FP_REG_Q9)?,
                self.hv_vcpu_get_simd_fp_reg(hv_simd_fp_reg_t::HV_SIMD_FP_REG_Q10)?,
                self.hv_vcpu_get_simd_fp_reg(hv_simd_fp_reg_t::HV_SIMD_FP_REG_Q11)?,
                self.hv_vcpu_get_simd_fp_reg(hv_simd_fp_reg_t::HV_SIMD_FP_REG_Q12)?,
                self.hv_vcpu_get_simd_fp_reg(hv_simd_fp_reg_t::HV_SIMD_FP_REG_Q13)?,
                self.hv_vcpu_get_simd_fp_reg(hv_simd_fp_reg_t::HV_SIMD_FP_REG_Q14)?,
                self.hv_vcpu_get_simd_fp_reg(hv_simd_fp_reg_t::HV_SIMD_FP_REG_Q15)?,
                self.hv_vcpu_get_simd_fp_reg(hv_simd_fp_reg_t::HV_SIMD_FP_REG_Q16)?,
                self.hv_vcpu_get_simd_fp_reg(hv_simd_fp_reg_t::HV_SIMD_FP_REG_Q17)?,
                self.hv_vcpu_get_simd_fp_reg(hv_simd_fp_reg_t::HV_SIMD_FP_REG_Q18)?,
                self.hv_vcpu_get_simd_fp_reg(hv_simd_fp_reg_t::HV_SIMD_FP_REG_Q19)?,
                self.hv_vcpu_get_simd_fp_reg(hv_simd_fp_reg_t::HV_SIMD_FP_REG_Q20)?,
                self.hv_vcpu_get_simd_fp_reg(hv_simd_fp_reg_t::HV_SIMD_FP_REG_Q21)?,
                self.hv_vcpu_get_simd_fp_reg(hv_simd_fp_reg_t::HV_SIMD_FP_REG_Q22)?,
                self.hv_vcpu_get_simd_fp_reg(hv_simd_fp_reg_t::HV_SIMD_FP_REG_Q23)?,
                self.hv_vcpu_get_simd_fp_reg(hv_simd_fp_reg_t::HV_SIMD_FP_REG_Q24)?,
                self.hv_vcpu_get_simd_fp_reg(hv_simd_fp_reg_t::HV_SIMD_FP_REG_Q25)?,
                self.hv_vcpu_get_simd_fp_reg(hv_simd_fp_reg_t::HV_SIMD_FP_REG_Q26)?,
                self.hv_vcpu_get_simd_fp_reg(hv_simd_fp_reg_t::HV_SIMD_FP_REG_Q27)?,
                self.hv_vcpu_get_simd_fp_reg(hv_simd_fp_reg_t::HV_SIMD_FP_REG_Q28)?,
                self.hv_vcpu_get_simd_fp_reg(hv_simd_fp_reg_t::HV_SIMD_FP_REG_Q29)?,
                self.hv_vcpu_get_simd_fp_reg(hv_simd_fp_reg_t::HV_SIMD_FP_REG_Q30)?,
                self.hv_vcpu_get_simd_fp_reg(hv_simd_fp_reg_t::HV_SIMD_FP_REG_Q31)?,
            ],
            fpsr: self.hv_vcpu_get_reg(hv_reg_t::HV_REG_FPSR)? as u32,
            fpcr: self.hv_vcpu_get_reg(hv_reg_t::HV_REG_FPCR)? as u32,
        })
    }

    pub(super) fn set_vcpu_sregs(
        &mut self,
        regs: &CommonSpecialRegisters,
    ) -> Result<(), HypervisorError> {
        use bindings::hv_sys_reg_t;
        self.hv_vcpu_set_sys_reg(hv_sys_reg_t::HV_SYS_REG_TTBR0_EL1, regs.ttbr0_el1)?;
        self.hv_vcpu_set_sys_reg(hv_sys_reg_t::HV_SYS_REG_TCR_EL1, regs.tcr_el1)?;
        self.hv_vcpu_set_sys_reg(hv_sys_reg_t::HV_SYS_REG_MAIR_EL1, regs.mair_el1)?;
        self.hv_vcpu_set_sys_reg(hv_sys_reg_t::HV_SYS_REG_SCTLR_EL1, regs.sctlr_el1)?;
        self.hv_vcpu_set_sys_reg(hv_sys_reg_t::HV_SYS_REG_CPACR_EL1, regs.cpacr_el1)?;
        self.hv_vcpu_set_sys_reg(hv_sys_reg_t::HV_SYS_REG_VBAR_EL1, regs.vbar_el1)?;
        self.hv_vcpu_set_sys_reg(hv_sys_reg_t::HV_SYS_REG_SP_EL1, regs.sp_el1)?;
        self.hv_vcpu_set_sys_reg(hv_sys_reg_t::HV_SYS_REG_SP_EL0, regs.sp_el0)?;
        self.hv_vcpu_set_sys_reg(hv_sys_reg_t::HV_SYS_REG_TPIDR_EL0, regs.tpidr_el0)?;
        self.hv_vcpu_set_sys_reg(hv_sys_reg_t::HV_SYS_REG_TPIDR_EL1, regs.tpidr_el1)?;
        self.hv_vcpu_set_sys_reg(hv_sys_reg_t::HV_SYS_REG_TPIDRRO_EL0, regs.tpidrro_el0)?;
        self.hv_vcpu_set_sys_reg(hv_sys_reg_t::HV_SYS_REG_ELR_EL1, regs.elr_el1)?;
        self.hv_vcpu_set_sys_reg(hv_sys_reg_t::HV_SYS_REG_SPSR_EL1, regs.spsr_el1)?;
        Ok(())
    }

    pub(super) fn get_vcpu_sregs(&self) -> Result<CommonSpecialRegisters, HypervisorError> {
        use bindings::hv_sys_reg_t;
        Ok(CommonSpecialRegisters {
            ttbr0_el1: self.hv_vcpu_get_sys_reg(hv_sys_reg_t::HV_SYS_REG_TTBR0_EL1)?,
            tcr_el1: self.hv_vcpu_get_sys_reg(hv_sys_reg_t::HV_SYS_REG_TCR_EL1)?,
            mair_el1: self.hv_vcpu_get_sys_reg(hv_sys_reg_t::HV_SYS_REG_MAIR_EL1)?,
            sctlr_el1: self.hv_vcpu_get_sys_reg(hv_sys_reg_t::HV_SYS_REG_SCTLR_EL1)?,
            cpacr_el1: self.hv_vcpu_get_sys_reg(hv_sys_reg_t::HV_SYS_REG_CPACR_EL1)?,
            vbar_el1: self.hv_vcpu_get_sys_reg(hv_sys_reg_t::HV_SYS_REG_VBAR_EL1)?,
            sp_el1: self.hv_vcpu_get_sys_reg(hv_sys_reg_t::HV_SYS_REG_SP_EL1)?,
            sp_el0: self.hv_vcpu_get_sys_reg(hv_sys_reg_t::HV_SYS_REG_SP_EL0)?,
            tpidr_el0: self.hv_vcpu_get_sys_reg(hv_sys_reg_t::HV_SYS_REG_TPIDR_EL0)?,
            tpidr_el1: self.hv_vcpu_get_sys_reg(hv_sys_reg_t::HV_SYS_REG_TPIDR_EL1)?,
            tpidrro_el0: self.hv_vcpu_get_sys_reg(hv_sys_reg_t::HV_SYS_REG_TPIDRRO_EL0)?,
            elr_el1: self.hv_vcpu_get_sys_reg(hv_sys_reg_t::HV_SYS_REG_ELR_EL1)?,
            spsr_el1: self.hv_vcpu_get_sys_reg(hv_sys_reg_t::HV_SYS_REG_SPSR_EL1)?,
        })
    }

    pub(super) fn set_pending_irq(&mut self, pending: bool) -> Result<(), HypervisorError> {
        unsafe {
            bindings::hv_vcpu_set_pending_interrupt(
                self.id,
                bindings::hv_interrupt_type_t_HV_INTERRUPT_TYPE_IRQ,
                pending,
            )
        }
        .is_success()
    }

    pub(super) fn get_vtimer_offset(&self) -> Result<u64, HypervisorError> {
        let mut offset: u64 = 0;
        unsafe { bindings::hv_vcpu_get_vtimer_offset(self.id, &raw mut offset) }.is_success()?;
        Ok(offset)
    }

    pub(super) fn set_vtimer_offset(&mut self, offset: u64) -> Result<(), HypervisorError> {
        unsafe { bindings::hv_vcpu_set_vtimer_offset(self.id, offset) }.is_success()
    }

    #[cfg(target_arch = "aarch64")]
    pub(super) fn get_vtimer_mask(&self) -> Result<bool, HypervisorError> {
        let mut masked = false;
        // SAFETY: Called on this `HvfCpu`'s owning OS thread with valid `masked` storage.
        unsafe { bindings::hv_vcpu_get_vtimer_mask(self.id, &raw mut masked) }.is_success()?;
        Ok(masked)
    }

    #[cfg(target_arch = "aarch64")]
    pub(super) fn set_vtimer_mask(&mut self, masked: bool) -> Result<(), HypervisorError> {
        // SAFETY: Called on this `HvfCpu`'s owning OS thread with a live `hv_vcpu_t`.
        unsafe { bindings::hv_vcpu_set_vtimer_mask(self.id, masked) }.is_success()
    }

    #[cfg(target_arch = "aarch64")]
    pub(super) fn get_fiq_pending(&self) -> Result<bool, HypervisorError> {
        let mut pending = false;
        // SAFETY: Called on this `HvfCpu`'s owning OS thread with valid `pending` storage.
        unsafe {
            bindings::hv_vcpu_get_pending_interrupt(
                self.id,
                bindings::hv_interrupt_type_t_HV_INTERRUPT_TYPE_FIQ,
                &raw mut pending,
            )
        }
        .is_success()?;
        Ok(pending)
    }

    #[cfg(target_arch = "aarch64")]
    pub(super) fn get_serror_pending(&self) -> Result<bool, HypervisorError> {
        type GetSerrorFn =
            unsafe extern "C" fn(bindings::hv_vcpu_t, *mut bool) -> bindings::hv_return_t;
        static FN: LazyLock<Option<GetSerrorFn>> = LazyLock::new(|| {
            // SAFETY: `dlsym` queries the loaded `Hypervisor.framework` symbol table.
            let ptr = unsafe { libc::dlsym(libc::RTLD_DEFAULT, c"hv_vcpu_get_serror".as_ptr()) };
            if ptr.is_null() {
                None
            } else {
                // SAFETY: `hv_vcpu_get_serror` matches `GetSerrorFn` in `hv_vcpu.h`.
                Some(unsafe { core::mem::transmute::<*mut ffi::c_void, GetSerrorFn>(ptr) })
            }
        });
        let Some(func) = *FN else {
            return Ok(false);
        };
        let mut pending = false;
        // SAFETY: Called on this `HvfCpu`'s owning OS thread with valid `pending` storage.
        unsafe { func(self.id, &raw mut pending) }.is_success()?;
        Ok(pending)
    }

    #[cfg(target_arch = "aarch64")]
    pub(super) fn get_trap_debug(&self) -> Result<(bool, bool), HypervisorError> {
        let mut trap_ex = false;
        let mut trap_reg = false;
        // SAFETY: Called on this `HvfCpu`'s owning OS thread with valid bool out-pointers.
        unsafe { bindings::hv_vcpu_get_trap_debug_exceptions(self.id, &raw mut trap_ex) }
            .is_success()?;
        // SAFETY: Called on this `HvfCpu`'s owning OS thread with valid bool out-pointers.
        unsafe { bindings::hv_vcpu_get_trap_debug_reg_accesses(self.id, &raw mut trap_reg) }
            .is_success()?;
        Ok((trap_ex, trap_reg))
    }

    #[cfg(target_arch = "aarch64")]
    pub(super) fn invalidate_tlb_all(&mut self) -> Result<(), HypervisorError> {
        type InvalidateTlbFn =
            unsafe extern "C" fn(bindings::hv_vcpu_t, u16, u64) -> bindings::hv_return_t;
        const HV_TLBI_OP_VMALLE1IS: u16 = 0x18;
        static FN: LazyLock<Option<InvalidateTlbFn>> = LazyLock::new(|| {
            // SAFETY: `dlsym` queries the loaded `Hypervisor.framework` symbol table.
            let ptr =
                unsafe { libc::dlsym(libc::RTLD_DEFAULT, c"hv_vcpu_invalidate_tlb".as_ptr()) };
            if ptr.is_null() {
                None
            } else {
                // SAFETY: `hv_vcpu_invalidate_tlb` matches `InvalidateTlbFn` in `hv_vcpu.h`.
                Some(unsafe { core::mem::transmute::<*mut ffi::c_void, InvalidateTlbFn>(ptr) })
            }
        });
        if let Some(func) = *FN {
            // SAFETY: Called on this `HvfCpu`'s owning OS thread.
            unsafe { func(self.id, HV_TLBI_OP_VMALLE1IS, 0) }.is_success()?;
        }
        Ok(())
    }

    #[cfg(target_arch = "aarch64")]
    pub(super) fn read_id_feature_regs(&self) -> Result<[u64; 8], HypervisorError> {
        use bindings::hv_sys_reg_t;
        Ok([
            self.hv_vcpu_get_sys_reg(hv_sys_reg_t::HV_SYS_REG_MIDR_EL1)?,
            self.hv_vcpu_get_sys_reg(hv_sys_reg_t::HV_SYS_REG_ID_AA64PFR0_EL1)?,
            self.hv_vcpu_get_sys_reg(hv_sys_reg_t::HV_SYS_REG_ID_AA64PFR1_EL1)?,
            self.hv_vcpu_get_sys_reg(hv_sys_reg_t::HV_SYS_REG_ID_AA64ISAR0_EL1)?,
            self.hv_vcpu_get_sys_reg(hv_sys_reg_t::HV_SYS_REG_ID_AA64ISAR1_EL1)?,
            self.hv_vcpu_get_sys_reg(hv_sys_reg_t::HV_SYS_REG_ID_AA64MMFR0_EL1)?,
            self.hv_vcpu_get_sys_reg(hv_sys_reg_t::HV_SYS_REG_ID_AA64MMFR1_EL1)?,
            self.hv_vcpu_get_sys_reg(hv_sys_reg_t::HV_SYS_REG_ID_AA64MMFR2_EL1)?,
        ])
    }

    #[cfg(target_arch = "aarch64")]
    pub(super) fn capture_paused_vcpu_state(
        &mut self,
        id: u32,
        continuation: crate::sandbox::snapshot::paused::ContinuationTag,
        ap_percpu_base: Option<u64>,
    ) -> crate::Result<(
        crate::sandbox::snapshot::paused::PausedHvfVcpuState,
        [u64; 8],
        u64,
    )> {
        use bindings::{hv_reg_t, hv_sys_reg_t};

        use crate::sandbox::snapshot::paused::{
            PausedHvfPacKeys, PausedHvfSysRegs, PausedHvfVcpuState, SCTLR_EL1_PAC_EN_MASK,
        };

        let invalid = |reason| crate::HyperlightError::InvalidPausedMachine { reason };
        let map_hv = |e| crate::new_error!("capture HVF vCPU {id}: {e}");

        let (trap_ex, trap_reg) = self.get_trap_debug().map_err(map_hv)?;
        if trap_ex || trap_reg {
            return Err(invalid(
                "HVF vCPU has active host debug traps at stopped cut",
            ));
        }
        let fiq_pending = self.get_fiq_pending().map_err(map_hv)?;
        let serror_pending = self.get_serror_pending().map_err(map_hv)?;
        if fiq_pending || serror_pending {
            return Err(invalid("HVF vCPU has pending FIQ or SError at stopped cut"));
        }
        let vtimer_offset = self.get_vtimer_offset().map_err(map_hv)?;
        let vtimer_masked = self.get_vtimer_mask().map_err(map_hv)?;
        let id_regs = self.read_id_feature_regs().map_err(map_hv)?;

        let sctlr_el1 = self
            .hv_vcpu_get_sys_reg(hv_sys_reg_t::HV_SYS_REG_SCTLR_EL1)
            .map_err(map_hv)?;
        let sys_regs = PausedHvfSysRegs {
            ttbr0_el1: self
                .hv_vcpu_get_sys_reg(hv_sys_reg_t::HV_SYS_REG_TTBR0_EL1)
                .map_err(map_hv)?,
            ttbr1_el1: self
                .hv_vcpu_get_sys_reg(hv_sys_reg_t::HV_SYS_REG_TTBR1_EL1)
                .map_err(map_hv)?,
            tcr_el1: self
                .hv_vcpu_get_sys_reg(hv_sys_reg_t::HV_SYS_REG_TCR_EL1)
                .map_err(map_hv)?,
            mair_el1: self
                .hv_vcpu_get_sys_reg(hv_sys_reg_t::HV_SYS_REG_MAIR_EL1)
                .map_err(map_hv)?,
            amair_el1: self
                .hv_vcpu_get_sys_reg(hv_sys_reg_t::HV_SYS_REG_AMAIR_EL1)
                .map_err(map_hv)?,
            sctlr_el1,
            cpacr_el1: self
                .hv_vcpu_get_sys_reg(hv_sys_reg_t::HV_SYS_REG_CPACR_EL1)
                .map_err(map_hv)?,
            vbar_el1: self
                .hv_vcpu_get_sys_reg(hv_sys_reg_t::HV_SYS_REG_VBAR_EL1)
                .map_err(map_hv)?,
            contextidr_el1: self
                .hv_vcpu_get_sys_reg(hv_sys_reg_t::HV_SYS_REG_CONTEXTIDR_EL1)
                .map_err(map_hv)?,
            sp_el0: self
                .hv_vcpu_get_sys_reg(hv_sys_reg_t::HV_SYS_REG_SP_EL0)
                .map_err(map_hv)?,
            sp_el1: self
                .hv_vcpu_get_sys_reg(hv_sys_reg_t::HV_SYS_REG_SP_EL1)
                .map_err(map_hv)?,
            tpidr_el0: self
                .hv_vcpu_get_sys_reg(hv_sys_reg_t::HV_SYS_REG_TPIDR_EL0)
                .map_err(map_hv)?,
            tpidr_el1: self
                .hv_vcpu_get_sys_reg(hv_sys_reg_t::HV_SYS_REG_TPIDR_EL1)
                .map_err(map_hv)?,
            tpidrro_el0: self
                .hv_vcpu_get_sys_reg(hv_sys_reg_t::HV_SYS_REG_TPIDRRO_EL0)
                .map_err(map_hv)?,
            elr_el1: self
                .hv_vcpu_get_sys_reg(hv_sys_reg_t::HV_SYS_REG_ELR_EL1)
                .map_err(map_hv)?,
            spsr_el1: self
                .hv_vcpu_get_sys_reg(hv_sys_reg_t::HV_SYS_REG_SPSR_EL1)
                .map_err(map_hv)?,
            esr_el1: self
                .hv_vcpu_get_sys_reg(hv_sys_reg_t::HV_SYS_REG_ESR_EL1)
                .map_err(map_hv)?,
            far_el1: self
                .hv_vcpu_get_sys_reg(hv_sys_reg_t::HV_SYS_REG_FAR_EL1)
                .map_err(map_hv)?,
            par_el1: self
                .hv_vcpu_get_sys_reg(hv_sys_reg_t::HV_SYS_REG_PAR_EL1)
                .map_err(map_hv)?,
            afsr0_el1: self
                .hv_vcpu_get_sys_reg(hv_sys_reg_t::HV_SYS_REG_AFSR0_EL1)
                .map_err(map_hv)?,
            afsr1_el1: self
                .hv_vcpu_get_sys_reg(hv_sys_reg_t::HV_SYS_REG_AFSR1_EL1)
                .map_err(map_hv)?,
            mdscr_el1: self
                .hv_vcpu_get_sys_reg(hv_sys_reg_t::HV_SYS_REG_MDSCR_EL1)
                .map_err(map_hv)?,
            cntkctl_el1: self
                .hv_vcpu_get_sys_reg(hv_sys_reg_t::HV_SYS_REG_CNTKCTL_EL1)
                .map_err(map_hv)?,
            cntv_ctl_el0: self
                .hv_vcpu_get_sys_reg(hv_sys_reg_t::HV_SYS_REG_CNTV_CTL_EL0)
                .map_err(map_hv)?,
            cntv_cval_el0: self
                .hv_vcpu_get_sys_reg(hv_sys_reg_t::HV_SYS_REG_CNTV_CVAL_EL0)
                .map_err(map_hv)?,
        };

        let pac_keys = if (sctlr_el1 & SCTLR_EL1_PAC_EN_MASK) != 0 {
            Some(PausedHvfPacKeys {
                apia_lo: self
                    .hv_vcpu_get_sys_reg(hv_sys_reg_t::HV_SYS_REG_APIAKEYLO_EL1)
                    .map_err(map_hv)?,
                apia_hi: self
                    .hv_vcpu_get_sys_reg(hv_sys_reg_t::HV_SYS_REG_APIAKEYHI_EL1)
                    .map_err(map_hv)?,
                apib_lo: self
                    .hv_vcpu_get_sys_reg(hv_sys_reg_t::HV_SYS_REG_APIBKEYLO_EL1)
                    .map_err(map_hv)?,
                apib_hi: self
                    .hv_vcpu_get_sys_reg(hv_sys_reg_t::HV_SYS_REG_APIBKEYHI_EL1)
                    .map_err(map_hv)?,
                apda_lo: self
                    .hv_vcpu_get_sys_reg(hv_sys_reg_t::HV_SYS_REG_APDAKEYLO_EL1)
                    .map_err(map_hv)?,
                apda_hi: self
                    .hv_vcpu_get_sys_reg(hv_sys_reg_t::HV_SYS_REG_APDAKEYHI_EL1)
                    .map_err(map_hv)?,
                apdb_lo: self
                    .hv_vcpu_get_sys_reg(hv_sys_reg_t::HV_SYS_REG_APDBKEYLO_EL1)
                    .map_err(map_hv)?,
                apdb_hi: self
                    .hv_vcpu_get_sys_reg(hv_sys_reg_t::HV_SYS_REG_APDBKEYHI_EL1)
                    .map_err(map_hv)?,
                apga_lo: self
                    .hv_vcpu_get_sys_reg(hv_sys_reg_t::HV_SYS_REG_APGAKEYLO_EL1)
                    .map_err(map_hv)?,
                apga_hi: self
                    .hv_vcpu_get_sys_reg(hv_sys_reg_t::HV_SYS_REG_APGAKEYHI_EL1)
                    .map_err(map_hv)?,
            })
        } else {
            None
        };

        let regs = self.get_vcpu_regs().map_err(map_hv)?;
        let fpu = self.get_vcpu_fpregs().map_err(map_hv)?;
        let pc = self.hv_vcpu_get_reg(hv_reg_t::HV_REG_PC).map_err(map_hv)?;
        let cpsr = self
            .hv_vcpu_get_reg(hv_reg_t::HV_REG_CPSR)
            .map_err(map_hv)?;
        let simd_q = fpu.v.map(|q| [q as u64, (q >> 64) as u64]);

        Ok((
            PausedHvfVcpuState {
                id,
                online: true,
                continuation,
                ap_percpu_base,
                x: regs.x,
                pc,
                cpsr,
                simd_q,
                fpsr: fpu.fpsr,
                fpcr: fpu.fpcr,
                sys_regs,
                pac_keys,
                vtimer_masked,
                fiq_pending,
                serror_pending,
            },
            id_regs,
            vtimer_offset,
        ))
    }

    #[cfg(target_arch = "aarch64")]
    pub(super) fn install_paused_vcpu_state(
        &mut self,
        vcpu: &crate::sandbox::snapshot::paused::PausedHvfVcpuState,
        dst_vtimer_offset: u64,
        expected_ids: [u64; 8],
    ) -> crate::Result<()> {
        use bindings::{hv_reg_t, hv_sys_reg_t};

        let invalid = |reason| crate::HyperlightError::InvalidPausedMachine { reason };
        let id = vcpu.id;
        let map_hv = |e| crate::new_error!("install HVF vCPU {id}: {e}");

        let dst_ids = self.read_id_feature_regs().map_err(map_hv)?;
        if dst_ids != expected_ids {
            return Err(invalid(
                "destination HVF CPU ID/feature registers differ from paused machine",
            ));
        }

        // SAFETY: Called on this `HvfCpu`'s owning OS thread with a live `hv_vcpu_t`.
        unsafe { bindings::hv_vcpu_set_trap_debug_exceptions(self.id, false) }
            .is_success()
            .map_err(map_hv)?;
        // SAFETY: Called on this `HvfCpu`'s owning OS thread with a live `hv_vcpu_t`.
        unsafe { bindings::hv_vcpu_set_trap_debug_reg_accesses(self.id, false) }
            .is_success()
            .map_err(map_hv)?;

        // `[V7-4]`: Install `dst_vtimer_offset` strictly before `CNTV_CVAL_EL0` and `CNTV_CTL_EL0`.
        self.set_vtimer_offset(dst_vtimer_offset).map_err(map_hv)?;

        // `[V7-7]`: Install PAC keys before `SCTLR_EL1`, and banked `SP_EL0` / `SP_EL1`
        // strictly before GPRs so neither stack pointer is clobbered.
        if let Some(keys) = &vcpu.pac_keys {
            for (reg, val) in [
                (hv_sys_reg_t::HV_SYS_REG_APIAKEYLO_EL1, keys.apia_lo),
                (hv_sys_reg_t::HV_SYS_REG_APIAKEYHI_EL1, keys.apia_hi),
                (hv_sys_reg_t::HV_SYS_REG_APIBKEYLO_EL1, keys.apib_lo),
                (hv_sys_reg_t::HV_SYS_REG_APIBKEYHI_EL1, keys.apib_hi),
                (hv_sys_reg_t::HV_SYS_REG_APDAKEYLO_EL1, keys.apda_lo),
                (hv_sys_reg_t::HV_SYS_REG_APDAKEYHI_EL1, keys.apda_hi),
                (hv_sys_reg_t::HV_SYS_REG_APDBKEYLO_EL1, keys.apdb_lo),
                (hv_sys_reg_t::HV_SYS_REG_APDBKEYHI_EL1, keys.apdb_hi),
                (hv_sys_reg_t::HV_SYS_REG_APGAKEYLO_EL1, keys.apga_lo),
                (hv_sys_reg_t::HV_SYS_REG_APGAKEYHI_EL1, keys.apga_hi),
            ] {
                self.hv_vcpu_set_sys_reg(reg, val).map_err(map_hv)?;
            }
        }

        let sr = &vcpu.sys_regs;
        for (reg, val) in [
            (hv_sys_reg_t::HV_SYS_REG_TTBR0_EL1, sr.ttbr0_el1),
            (hv_sys_reg_t::HV_SYS_REG_TTBR1_EL1, sr.ttbr1_el1),
            (hv_sys_reg_t::HV_SYS_REG_TCR_EL1, sr.tcr_el1),
            (hv_sys_reg_t::HV_SYS_REG_MAIR_EL1, sr.mair_el1),
            (hv_sys_reg_t::HV_SYS_REG_AMAIR_EL1, sr.amair_el1),
            (hv_sys_reg_t::HV_SYS_REG_CPACR_EL1, sr.cpacr_el1),
            (hv_sys_reg_t::HV_SYS_REG_VBAR_EL1, sr.vbar_el1),
            (hv_sys_reg_t::HV_SYS_REG_CONTEXTIDR_EL1, sr.contextidr_el1),
            (hv_sys_reg_t::HV_SYS_REG_SP_EL0, sr.sp_el0),
            (hv_sys_reg_t::HV_SYS_REG_SP_EL1, sr.sp_el1),
            (hv_sys_reg_t::HV_SYS_REG_TPIDR_EL0, sr.tpidr_el0),
            (hv_sys_reg_t::HV_SYS_REG_TPIDR_EL1, sr.tpidr_el1),
            (hv_sys_reg_t::HV_SYS_REG_TPIDRRO_EL0, sr.tpidrro_el0),
            (hv_sys_reg_t::HV_SYS_REG_ELR_EL1, sr.elr_el1),
            (hv_sys_reg_t::HV_SYS_REG_SPSR_EL1, sr.spsr_el1),
            (hv_sys_reg_t::HV_SYS_REG_ESR_EL1, sr.esr_el1),
            (hv_sys_reg_t::HV_SYS_REG_FAR_EL1, sr.far_el1),
            (hv_sys_reg_t::HV_SYS_REG_PAR_EL1, sr.par_el1),
            (hv_sys_reg_t::HV_SYS_REG_AFSR0_EL1, sr.afsr0_el1),
            (hv_sys_reg_t::HV_SYS_REG_AFSR1_EL1, sr.afsr1_el1),
            (hv_sys_reg_t::HV_SYS_REG_MDSCR_EL1, sr.mdscr_el1),
            (hv_sys_reg_t::HV_SYS_REG_CNTKCTL_EL1, sr.cntkctl_el1),
            (hv_sys_reg_t::HV_SYS_REG_CNTV_CVAL_EL0, sr.cntv_cval_el0),
            (hv_sys_reg_t::HV_SYS_REG_CNTV_CTL_EL0, sr.cntv_ctl_el0),
            (hv_sys_reg_t::HV_SYS_REG_SCTLR_EL1, sr.sctlr_el1),
        ] {
            self.hv_vcpu_set_sys_reg(reg, val).map_err(map_hv)?;
        }

        let fpu = CommonFpu {
            v: vcpu
                .simd_q
                .map(|[lo, hi]| u128::from(lo) | (u128::from(hi) << 64)),
            fpsr: vcpu.fpsr,
            fpcr: vcpu.fpcr,
        };
        self.set_vcpu_fpregs(&fpu).map_err(map_hv)?;

        const X_REGS: [hv_reg_t; 31] = [
            hv_reg_t::HV_REG_X0,
            hv_reg_t::HV_REG_X1,
            hv_reg_t::HV_REG_X2,
            hv_reg_t::HV_REG_X3,
            hv_reg_t::HV_REG_X4,
            hv_reg_t::HV_REG_X5,
            hv_reg_t::HV_REG_X6,
            hv_reg_t::HV_REG_X7,
            hv_reg_t::HV_REG_X8,
            hv_reg_t::HV_REG_X9,
            hv_reg_t::HV_REG_X10,
            hv_reg_t::HV_REG_X11,
            hv_reg_t::HV_REG_X12,
            hv_reg_t::HV_REG_X13,
            hv_reg_t::HV_REG_X14,
            hv_reg_t::HV_REG_X15,
            hv_reg_t::HV_REG_X16,
            hv_reg_t::HV_REG_X17,
            hv_reg_t::HV_REG_X18,
            hv_reg_t::HV_REG_X19,
            hv_reg_t::HV_REG_X20,
            hv_reg_t::HV_REG_X21,
            hv_reg_t::HV_REG_X22,
            hv_reg_t::HV_REG_X23,
            hv_reg_t::HV_REG_X24,
            hv_reg_t::HV_REG_X25,
            hv_reg_t::HV_REG_X26,
            hv_reg_t::HV_REG_X27,
            hv_reg_t::HV_REG_X28,
            hv_reg_t::HV_REG_X29,
            hv_reg_t::HV_REG_X30,
        ];
        for (&reg, &val) in X_REGS.iter().zip(&vcpu.x) {
            self.hv_vcpu_set_reg(reg, val).map_err(map_hv)?;
        }
        self.hv_vcpu_set_reg(hv_reg_t::HV_REG_PC, vcpu.pc)
            .map_err(map_hv)?;
        self.hv_vcpu_set_reg(hv_reg_t::HV_REG_CPSR, vcpu.cpsr)
            .map_err(map_hv)?;
        self.set_vtimer_mask(vcpu.vtimer_masked).map_err(map_hv)?;
        self.set_pending_irq(false).map_err(map_hv)?;
        self.invalidate_tlb_all().map_err(map_hv)?;

        // Semantic readback of banked SPs, PC, CPSR, vtimer_offset, and interrupt hygiene.
        let got_sp0 = self
            .hv_vcpu_get_sys_reg(hv_sys_reg_t::HV_SYS_REG_SP_EL0)
            .map_err(map_hv)?;
        let got_sp1 = self
            .hv_vcpu_get_sys_reg(hv_sys_reg_t::HV_SYS_REG_SP_EL1)
            .map_err(map_hv)?;
        let got_tpidr1 = self
            .hv_vcpu_get_sys_reg(hv_sys_reg_t::HV_SYS_REG_TPIDR_EL1)
            .map_err(map_hv)?;
        let got_tpidrro0 = self
            .hv_vcpu_get_sys_reg(hv_sys_reg_t::HV_SYS_REG_TPIDRRO_EL0)
            .map_err(map_hv)?;
        let got_pc = self.hv_vcpu_get_reg(hv_reg_t::HV_REG_PC).map_err(map_hv)?;
        let got_cpsr = self
            .hv_vcpu_get_reg(hv_reg_t::HV_REG_CPSR)
            .map_err(map_hv)?;
        let got_voff = self.get_vtimer_offset().map_err(map_hv)?;
        if (
            got_sp0,
            got_sp1,
            got_tpidr1,
            got_tpidrro0,
            got_pc,
            got_cpsr,
            got_voff,
        ) != (
            sr.sp_el0,
            sr.sp_el1,
            sr.tpidr_el1,
            sr.tpidrro_el0,
            vcpu.pc,
            vcpu.cpsr,
            dst_vtimer_offset,
        ) || self.get_fiq_pending().map_err(map_hv)?
            || self.get_serror_pending().map_err(map_hv)?
        {
            return Err(invalid(
                "staged HVF vCPU register, banked-SP, or vtimer_offset readback mismatch",
            ));
        }
        Ok(())
    }

    fn sync_state_from(
        &mut self,
        sandbox_id: EpochStamped<SandboxId>,
        vtimer_offset: &mut Option<u64>,
        regs: &EpochStamped<CommonRegisters>,
        sregs: &EpochStamped<CommonSpecialRegisters>,
        fpregs: &EpochStamped<CommonFpu>,
    ) -> Result<u64, HvfSyncError> {
        let (regs_dirty, fpregs_dirty, sregs_dirty, switched_vcpu) = match self.current_loaded {
            None => (true, true, true, true),
            Some(s) => {
                if sandbox_id.value != s.value || sandbox_id.epoch > s.epoch {
                    self.reset_vcpu().map_err(HvfSyncError::ResetVcpu)?;
                    (true, true, true, true)
                } else {
                    (
                        regs.epoch > s.epoch,
                        fpregs.epoch > s.epoch,
                        sregs.epoch > s.epoch,
                        false,
                    )
                }
            }
        };
        match *vtimer_offset {
            Some(offset) if switched_vcpu => {
                self.set_vtimer_offset(offset)
                    .map_err(RegisterError::SetSregs)?;
            }
            None => {
                *vtimer_offset = Some(self.get_vtimer_offset().map_err(RegisterError::GetSregs)?);
            }
            Some(_) => {}
        }
        // Apply banked special registers (`SP_EL0`, `SP_EL1`) first so `set_vcpu_regs`
        // updates the active stack pointer selected by `PSTATE.SPSel` without shadowing
        // or clobbering the inactive banked stack pointer.
        if sregs_dirty {
            self.set_vcpu_sregs(&sregs.value)
                .map_err(RegisterError::SetSregs)?;
        }
        if fpregs_dirty {
            self.set_vcpu_fpregs(&fpregs.value)
                .map_err(RegisterError::SetFpu)?;
        }
        if regs_dirty {
            self.set_vcpu_regs(&regs.value)
                .map_err(RegisterError::SetRegs)?;
        }
        let sync_epoch = core::cmp::max(
            sandbox_id.epoch,
            core::cmp::max(regs.epoch, core::cmp::max(fpregs.epoch, sregs.epoch)),
        );
        self.current_loaded = Some(EpochStamped {
            value: sandbox_id.value,
            epoch: sync_epoch,
        });
        Ok(sync_epoch)
    }

    fn sync_state_from_vm(&mut self, vm: &mut HvfVm) -> Result<(), HvfSyncError> {
        let epoch =
            self.sync_state_from(vm.id, &mut vm.vtimer_offset, &vm.regs, &vm.sregs, &vm.fpu)?;
        // update epoch eagerly, since at this point the vcpu
        // epoch has been updated to the max, so if we returned early (e.g. due
        // to an error in the next call(s)) it would be possible
        // to miss updates
        vm.id.epoch = epoch;
        vm.regs.epoch = epoch;
        vm.fpu.epoch = epoch;
        vm.sregs.epoch = epoch;
        Ok(())
    }

    fn sync_state_to_vm(&mut self, vm: &mut HvfVm) -> Result<(), HvfSyncError> {
        let Some(EpochStamped {
            value: sandbox_id,
            epoch,
        }) = self.current_loaded
        else {
            // sync_state_to_vm is always used just after
            // sync_state_from_vm, so this should be impossible
            debug_assert!(false);
            return Err(HvfSyncError::SyncInvariant(
                "Missing loaded sandbox".to_string(),
            ));
        };
        if sandbox_id != vm.id.value {
            // sync_state_to_vm is always used just after
            // sync_state_from_vm, so this should be impossible
            debug_assert!(false);
            return Err(HvfSyncError::SyncInvariant(
                "Wrong loaded sandbox".to_string(),
            ));
        }
        vm.id.epoch = epoch;
        vm.regs = EpochStamped {
            value: self.get_vcpu_regs().map_err(RegisterError::GetRegs)?,
            epoch,
        };
        vm.fpu = EpochStamped {
            value: self.get_vcpu_fpregs().map_err(RegisterError::GetFpu)?,
            epoch,
        };
        vm.sregs = EpochStamped {
            value: self.get_vcpu_sregs().map_err(RegisterError::GetSregs)?,
            epoch,
        };
        Ok(())
    }

    pub(super) fn advance_pc(&mut self) -> Result<(), HypervisorError> {
        use bindings::hv_reg_t;
        let old_pc = self.hv_vcpu_get_reg(hv_reg_t::HV_REG_PC)?;
        self.hv_vcpu_set_reg(hv_reg_t::HV_REG_PC, old_pc + 4)?;
        Ok(())
    }

    #[cfg(gdb)]
    pub(super) fn apply_debug_state(
        &mut self,
        state: &HvfDebugState,
    ) -> Result<(), HypervisorError> {
        use bindings::{hv_reg_t, hv_sys_reg_t};

        unsafe { bindings::hv_vcpu_set_trap_debug_exceptions(self.id, state.enabled) }
            .is_success()?;

        let bp_regs = [
            (
                hv_sys_reg_t::HV_SYS_REG_DBGBVR0_EL1,
                hv_sys_reg_t::HV_SYS_REG_DBGBCR0_EL1,
            ),
            (
                hv_sys_reg_t::HV_SYS_REG_DBGBVR1_EL1,
                hv_sys_reg_t::HV_SYS_REG_DBGBCR1_EL1,
            ),
            (
                hv_sys_reg_t::HV_SYS_REG_DBGBVR2_EL1,
                hv_sys_reg_t::HV_SYS_REG_DBGBCR2_EL1,
            ),
            (
                hv_sys_reg_t::HV_SYS_REG_DBGBVR3_EL1,
                hv_sys_reg_t::HV_SYS_REG_DBGBCR3_EL1,
            ),
        ];
        let mut any_hw_bp = false;
        for (slot_addr, (bvr_reg, bcr_reg)) in state.hw_breakpoints.iter().zip(bp_regs) {
            if state.enabled
                && let Some(addr) = *slot_addr
            {
                any_hw_bp = true;
                self.hv_vcpu_set_sys_reg(bvr_reg, addr & !0b11)?;
                self.hv_vcpu_set_sys_reg(bcr_reg, DBGBCR_ENABLE_EL1_EL0)?;
            } else {
                self.hv_vcpu_set_sys_reg(bvr_reg, 0)?;
                self.hv_vcpu_set_sys_reg(bcr_reg, 0)?;
            }
        }

        let mut mdscr = self.hv_vcpu_get_sys_reg(hv_sys_reg_t::HV_SYS_REG_MDSCR_EL1)?;
        mdscr &= !(MDSCR_SS | MDSCR_KDE | MDSCR_MDE);
        if state.enabled {
            if any_hw_bp {
                mdscr |= MDSCR_MDE | MDSCR_KDE;
            }
            if state.single_step {
                mdscr |= MDSCR_SS | MDSCR_KDE;
            }
        }
        self.hv_vcpu_set_sys_reg(hv_sys_reg_t::HV_SYS_REG_MDSCR_EL1, mdscr)?;

        let mut cpsr = self.hv_vcpu_get_reg(hv_reg_t::HV_REG_CPSR)?;
        if state.enabled && (any_hw_bp || state.single_step) {
            cpsr &= !PSTATE_D;
        }
        if state.enabled && state.single_step {
            cpsr |= SPSR_SS;
        } else {
            cpsr &= !SPSR_SS;
        }
        self.hv_vcpu_set_reg(hv_reg_t::HV_REG_CPSR, cpsr)?;
        Ok(())
    }

    pub(super) fn run(&mut self) -> Result<VmExit, HypervisorError> {
        let ret = unsafe { bindings::hv_vcpu_run(self.id) };
        if let Some(EpochStamped { ref mut epoch, .. }) = self.current_loaded {
            *epoch += 1;
        }
        ret.is_success()?;
        let exit = unsafe { self.exit.read() };

        use bindings::hv_exit_reason_t;
        let hl_exit = match exit.reason {
            hv_exit_reason_t::HV_EXIT_REASON_CANCELED => VmExit::Cancelled(),
            hv_exit_reason_t::HV_EXIT_REASON_EXCEPTION => {
                let esr = exit.exception.syndrome.0;
                #[cfg(gdb)]
                {
                    use bindings::{hv_reg_t, hv_sys_reg_t};

                    use crate::hypervisor::gdb::VcpuStopReason;
                    let ec = esr >> 26;
                    if ec == 0b11_0000 || ec == 0b11_0001 {
                        return Ok(VmExit::Debug {
                            stop_reason: VcpuStopReason::HwBp,
                        });
                    }
                    if ec == 0b11_0010 || ec == 0b11_0011 {
                        let mdscr = self.hv_vcpu_get_sys_reg(hv_sys_reg_t::HV_SYS_REG_MDSCR_EL1)?;
                        self.hv_vcpu_set_sys_reg(
                            hv_sys_reg_t::HV_SYS_REG_MDSCR_EL1,
                            mdscr & !MDSCR_SS,
                        )?;
                        let cpsr = self.hv_vcpu_get_reg(hv_reg_t::HV_REG_CPSR)?;
                        self.hv_vcpu_set_reg(hv_reg_t::HV_REG_CPSR, cpsr & !SPSR_SS)?;
                        return Ok(VmExit::Debug {
                            stop_reason: VcpuStopReason::DoneStep,
                        });
                    }
                    if ec == 0b11_1100 && (esr & 0xffff) == 0 {
                        let mut trapped = false;
                        unsafe {
                            bindings::hv_vcpu_get_trap_debug_exceptions(self.id, &raw mut trapped)
                        }
                        .is_success()?;
                        if trapped {
                            return Ok(VmExit::Debug {
                                stop_reason: VcpuStopReason::SwBp,
                            });
                        }
                    }
                }
                // Paravirtualized IRQ EOI (`hvc #0x484d`, 'HM'): exiting to EL2 clears
                // HVF's virtual IRQ line (`HCR_EL2.VI`), and `HVC` already advanced `PC`.
                if esr == 0x5a00_484d {
                    return Ok(VmExit::Retry());
                }
                // Trapped WFI / WFE (`ESR_EL2.EC == 0b000001`): advance past the instruction
                // and return `Retry` so the owner thread can yield or re-enter with pending IRQ.
                if (esr >> 26) == 0b00_0001 {
                    self.advance_pc()?;
                    return Ok(VmExit::Retry());
                }
                let ipa = exit.exception.physical_address.0;

                use hyperlight_common::arch::exn::{
                    DataFault, DataFaultInstructionSyndrome, DataFaultKind, Exception,
                    decode_syndrome,
                };
                match decode_syndrome(esr) {
                    Exception::DataFault(DataFault {
                        is_write,
                        is_s1ptw: false,
                        kind: DataFaultKind::TranslationFault(_) | DataFaultKind::PermissionFault(_),
                        insn,
                        ..
                    }) => {
                        // For MMIO exits, always resume after the
                        // faulting instruction to match kvm behaviour
                        self.advance_pc()?;

                        if is_write {
                            let io_page_gpa =
                                const { hyperlight_common::layout::io_page().unwrap().0 };
                            if ipa >= io_page_gpa
                                && let off = (ipa - io_page_gpa) as usize
                                && off < hyperlight_common::vmem::PAGE_SIZE
                                // Hyperlight only uses load/stores
                                // that should have ISV=1, and never
                                // uses xzr/sp
                                && let Some(DataFaultInstructionSyndrome {
                                    srt
                                }) = insn
                            {
                                let port = off / core::mem::size_of::<u64>();
                                if port == VmAction::Halt as usize {
                                    VmExit::Halt()
                                } else {
                                    let data = if srt < 31 {
                                        self.hv_vcpu_get_reg(bindings::hv_reg_t(
                                            bindings::hv_reg_t::HV_REG_X0.0 + u32::from(srt),
                                        ))?
                                    } else {
                                        0
                                    };
                                    VmExit::IoOut(port as u16, data.to_ne_bytes().to_vec())
                                }
                            } else {
                                VmExit::MmioWrite(ipa)
                            }
                        } else {
                            VmExit::MmioRead(ipa)
                        }
                    }
                    _ => VmExit::Unknown(format!(
                        "Unknown HVF vcpu exit ESR_EL2: {:16x} IPA {:16x}",
                        esr, ipa,
                    )),
                }
            }
            reason => VmExit::Unknown(format!("Unknown HVF vcpu exit reason: {}", reason.0)),
        };
        Ok(hl_exit)
    }
}

impl Drop for HvfCpu {
    fn drop(&mut self) {
        if !self.destroyed_in_reset_vcpu {
            unsafe {
                bindings::hv_vcpu_destroy(self.id);
            }
        }
    }
}

std::thread_local! {
    static HVF_VCPU: RefCell<Option<HvfCpu>> = const { RefCell::new(None) };
}

#[derive(Debug)]
pub(crate) struct HvfVm {
    id: EpochStamped<SandboxId>,
    vtimer_offset: Option<u64>,
    regs: EpochStamped<CommonRegisters>,
    fpu: EpochStamped<CommonFpu>,
    sregs: EpochStamped<CommonSpecialRegisters>,
    #[cfg(gdb)]
    debug_state: HvfDebugState,
    memory_space: MemorySpace,
    interrupt_handle: Arc<dyn InterruptHandleImpl>,
}

#[cfg(gdb)]
const MDSCR_SS: u64 = 1 << 0;
#[cfg(gdb)]
const MDSCR_KDE: u64 = 1 << 13;
#[cfg(gdb)]
const MDSCR_MDE: u64 = 1 << 15;
#[cfg(gdb)]
const PSTATE_D: u64 = 1 << 9;
#[cfg(gdb)]
const SPSR_SS: u64 = 1 << 21;
#[cfg(gdb)]
const DBGBCR_ENABLE_EL1_EL0: u64 = (0b1111 << 5) | (0b11 << 1) | 1;

#[cfg(gdb)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct HvfDebugState {
    pub(super) enabled: bool,
    pub(super) single_step: bool,
    pub(super) hw_breakpoints: [Option<u64>; 4],
}

#[cfg(gdb)]
impl HvfDebugState {
    pub(super) fn add_hw_breakpoint(
        &mut self,
        addr: u64,
    ) -> Result<(), crate::hypervisor::gdb::DebugError> {
        use crate::hypervisor::gdb::arch::MAX_NO_OF_HW_BP;
        let aligned = addr & !0b11;
        if self.hw_breakpoints.contains(&Some(aligned)) {
            return Ok(());
        }
        let slot = self.hw_breakpoints.iter_mut().find(|s| s.is_none()).ok_or(
            crate::hypervisor::gdb::DebugError::TooManyHwBreakpoints(MAX_NO_OF_HW_BP),
        )?;
        *slot = Some(aligned);
        Ok(())
    }

    pub(super) fn remove_hw_breakpoint(
        &mut self,
        addr: u64,
    ) -> Result<(), crate::hypervisor::gdb::DebugError> {
        let aligned = addr & !0b11;
        let slot = self
            .hw_breakpoints
            .iter_mut()
            .find(|s| **s == Some(aligned))
            .ok_or(crate::hypervisor::gdb::DebugError::HwBreakpointNotFound(
                addr,
            ))?;
        *slot = None;
        Ok(())
    }
}

/// This lock only ever goes from false to true, so there are probably
/// more efficient state machines. OnceLock::<()>::get_or_try_init
/// would probably provide the correct semantics, but is unstable :(
static HV_VM_CREATED: Mutex<bool> = Mutex::new(false);

pub(super) fn ensure_hv_vm_created() -> Result<(), CreateVmError> {
    let mut created = HV_VM_CREATED.lock();
    if !*created {
        unsafe {
            let cfg = bindings::hv_vm_config_create();
            let ret = bindings::hv_vm_create(cfg);
            bindings::os_release(cfg.0 as *mut core::ffi::c_void);
            ret
        }
        .unless_success(CreateVmError::CreateVmFd)?;
        *created = true;
    }
    Ok(())
}

impl HvfVm {
    pub(crate) fn new(
        interrupt_handle: Arc<dyn InterruptHandleImpl>,
    ) -> Result<Self, CreateVmError> {
        static NEXT_AVAILABLE_ID: AtomicU64 = AtomicU64::new(0);
        ensure_hv_vm_created()?;
        Ok(Self {
            id: EpochStamped {
                value: SandboxId(NEXT_AVAILABLE_ID.fetch_add(1, Ordering::Relaxed)),
                epoch: 0,
            },
            vtimer_offset: None,
            regs: Default::default(),
            fpu: Default::default(),
            sregs: Default::default(),
            #[cfg(gdb)]
            debug_state: HvfDebugState::default(),
            memory_space: MemorySpace::new(),
            interrupt_handle,
        })
    }
}

impl From<MemoryRegionFlags> for bindings::hv_memory_flags_t {
    fn from(mrf: MemoryRegionFlags) -> bindings::hv_memory_flags_t {
        let mut flags: bindings::hv_memory_flags_t = 0;
        if mrf.contains(MemoryRegionFlags::READ) {
            flags |= bindings::HV_MEMORY_READ as bindings::hv_memory_flags_t;
        }
        if mrf.contains(MemoryRegionFlags::WRITE) {
            flags |= bindings::HV_MEMORY_WRITE as bindings::hv_memory_flags_t;
        }
        if mrf.contains(MemoryRegionFlags::EXECUTE) {
            flags |= bindings::HV_MEMORY_EXEC as bindings::hv_memory_flags_t;
        }
        flags
    }
}

struct TlbiRegion {
    insn_memory: ReadonlySharedMemory,
}
impl TlbiRegion {
    /// Prepare the TLB-flush instructions for execution on any vCPU.
    fn new() -> Result<Self, SharedMemoryError> {
        let mut bytes = vec![0; page_size::get()];
        bytes[0..20].copy_from_slice(&[
            0x9f, 0x3b, 0x03, 0xd5, // dsb ish
            0x1f, 0x83, 0x08, 0xd5, // tlbi vmalle1is
            0x9f, 0x3b, 0x03, 0xd5, // dsb ish
            0xdf, 0x3f, 0x03, 0xd5, // isb sy
            0x82, 0x09, 0x09, 0xd4, // hvc #0x484c ('HL'), outside Apple's HVC #0 ABI
        ]);
        Ok(Self {
            insn_memory: ReadonlySharedMemory::from_bytes(&bytes, page_size::get())?,
        })
    }
}
impl From<&TlbiRegion> for MemoryRegion {
    fn from(t: &TlbiRegion) -> MemoryRegion {
        // IPA 0..BASE_ADDRESS (0..0x4000) is the reserved NULL guard range,
        // disjoint from every guest code, initrd, scratch, and dynamic mapping.
        t.insn_memory.mapping_at(0, MemoryRegionType::Snapshot)
    }
}
struct LoadedMemorySpace {
    space_id: Option<u64>,
    mappings: Vec<Option<MemoryRegion>>,
    /// True once `tlbi vmalle1is` has broadcast Stage-1 TLB invalidation across
    /// all inner-shareable cores since the last space switch or slot unmap.
    tlb_synced: bool,
    tlbi_region: Option<TlbiRegion>,
}
impl LoadedMemorySpace {
    const fn new() -> Self {
        Self {
            space_id: None,
            mappings: Vec::new(),
            tlb_synced: false,
            tlbi_region: None,
        }
    }
    fn do_map(region: &MemoryRegion) -> Result<(), HypervisorError> {
        unsafe {
            bindings::hv_vm_map(
                region.host_region.start as *mut core::ffi::c_void,
                bindings::hv_ipa_t(region.guest_region.start as u64),
                region.guest_region.end - region.guest_region.start,
                region.flags.into(),
            )
        }
        .is_success()
    }
    fn do_unmap(region: &MemoryRegion) -> Result<(), HypervisorError> {
        unsafe {
            bindings::hv_vm_unmap(
                bindings::hv_ipa_t(region.guest_region.start as u64),
                region.guest_region.end - region.guest_region.start,
            )
        }
        .is_success()
    }
    fn update_mapping(
        &mut self,
        slot: usize,
        region: Option<MemoryRegion>,
    ) -> Result<(), HypervisorError> {
        if self.mappings.len() <= slot {
            self.mappings.resize(slot + 1, None);
        }
        if let Some(old_region) = self.mappings[slot].take() {
            self.tlb_synced = false;
            Self::do_unmap(&old_region)?;
        }
        if let Some(ref new_region) = region {
            Self::do_map(new_region)?;
        }
        self.mappings[slot] = region;
        Ok(())
    }
    fn get_tlbi_region(&mut self) -> Result<&'_ TlbiRegion, SharedMemoryError> {
        Ok(if let Some(ref rgn) = self.tlbi_region {
            rgn
        } else {
            self.tlbi_region.get_or_insert(TlbiRegion::new()?)
        })
    }
    fn tlbi_vmalle1(
        &mut self,
        cpu: &mut HvfCpu,
    ) -> Result<(), TimeoutableError<MemorySpaceInstallError>> {
        use bindings::{hv_reg_t, hv_sys_reg_t};
        let orig_pstate = cpu.hv_vcpu_get_reg(hv_reg_t::HV_REG_CPSR).itme()?;
        let orig_pc = cpu.hv_vcpu_get_reg(hv_reg_t::HV_REG_PC).itme()?;
        let orig_sctlr_el1 = cpu
            .hv_vcpu_get_sys_reg(hv_sys_reg_t::HV_SYS_REG_SCTLR_EL1)
            .itme()?;
        #[cfg(gdb)]
        let (orig_mdscr_el1, orig_trap_dbg) = {
            let mdscr = cpu
                .hv_vcpu_get_sys_reg(hv_sys_reg_t::HV_SYS_REG_MDSCR_EL1)
                .itme()?;
            let mut trap_dbg = false;
            unsafe { bindings::hv_vcpu_get_trap_debug_exceptions(cpu.id, &raw mut trap_dbg) }
                .is_success()
                .itme()?;
            if trap_dbg {
                unsafe { bindings::hv_vcpu_set_trap_debug_exceptions(cpu.id, false) }
                    .is_success()
                    .itme()?;
            }
            if mdscr != 0 {
                cpu.hv_vcpu_set_sys_reg(hv_sys_reg_t::HV_SYS_REG_MDSCR_EL1, 0)
                    .itme()?;
            }
            (mdscr, trap_dbg)
        };

        let rgn: MemoryRegion = self.get_tlbi_region().itme()?.into();
        let tlbi_pc = rgn.guest_region.start as u64;
        Self::do_map(&rgn).itme()?;

        let ret: Result<
            Result<_, TimeoutableError<MemorySpaceInstallError>>,
            TimeoutableError<MemorySpaceInstallError>,
        > = (|| {
            let run_ret = (|| {
                cpu.hv_vcpu_set_reg(hv_reg_t::HV_REG_CPSR, 0b1111 << 6 | 0b100)
                    .itme()?;
                cpu.hv_vcpu_set_reg(hv_reg_t::HV_REG_PC, tlbi_pc).itme()?;
                cpu.hv_vcpu_set_sys_reg(
                    hv_sys_reg_t::HV_SYS_REG_SCTLR_EL1,
                    crate::hypervisor::regs::SCTLR_EL1_RES1,
                )
                .itme()?;

                unsafe { bindings::hv_vcpu_run(cpu.id) }
                    .is_success()
                    .itme()?;
                let exit = unsafe { cpu.exit.read() };

                use bindings::hv_exit_reason_t;
                match exit.reason {
                    hv_exit_reason_t::HV_EXIT_REASON_EXCEPTION
                        if exit.exception.syndrome.0 == 0x5a00484c =>
                    {
                        Ok(())
                    }
                    hv_exit_reason_t::HV_EXIT_REASON_CANCELED => Err(TimeoutableError::Timeout),
                    _ => Err(TimeoutableError::Error(
                        MemorySpaceInstallError::UnexpectedExit(exit),
                    )),
                }
            })();

            let unmap_ret = Self::do_unmap(&rgn).itme();
            #[cfg(gdb)]
            {
                cpu.hv_vcpu_set_sys_reg(hv_sys_reg_t::HV_SYS_REG_MDSCR_EL1, orig_mdscr_el1)
                    .itme()?;
                if orig_trap_dbg {
                    unsafe { bindings::hv_vcpu_set_trap_debug_exceptions(cpu.id, true) }
                        .is_success()
                        .itme()?;
                }
            }
            cpu.hv_vcpu_set_reg(hv_reg_t::HV_REG_CPSR, orig_pstate)
                .itme()?;
            cpu.hv_vcpu_set_reg(hv_reg_t::HV_REG_PC, orig_pc).itme()?;
            cpu.hv_vcpu_set_sys_reg(hv_sys_reg_t::HV_SYS_REG_SCTLR_EL1, orig_sctlr_el1)
                .itme()?;
            unmap_ret?;
            Ok(run_ret)
        })();

        if ret.is_err() {
            cpu.current_loaded = None;
        }
        ret?
    }
    fn sync_space(
        &mut self,
        space: &MemorySpace,
        cpu: &mut HvfCpu,
    ) -> Result<(), TimeoutableError<MemorySpaceInstallError>> {
        if self.space_id == Some(space.id) {
            if self.tlb_synced {
                return Ok(());
            }
            self.tlbi_vmalle1(cpu)?;
            self.tlb_synced = true;
            return Ok(());
        }
        self.space_id = None;
        self.tlb_synced = false;
        for mapping in &mut self.mappings {
            if let Some(region) = mapping.take() {
                Self::do_unmap(&region).itme()?;
            }
        }
        self.mappings.clear();
        self.tlbi_vmalle1(cpu)?;
        for mapping in &space.mappings {
            if let Some(region) = mapping {
                Self::do_map(region).itme()?;
            }
            self.mappings.push(mapping.clone());
        }
        self.space_id = Some(space.id);
        self.tlb_synced = true;
        Ok(())
    }
}

/// Shared across vCPUs running the same [`MemorySpace`] (`RwLock` read lease);
/// acquired exclusively only when switching spaces, flushing an invalidated
/// vCPU's TLB, or updating mappings on the currently loaded space.
static CURRENT_LOADED_MEMORY_SPACE: RwLock<LoadedMemorySpace> =
    RwLock::new(LoadedMemorySpace::new());
#[derive(Debug)]
pub(super) struct MemorySpace {
    id: u64,
    mappings: Vec<Option<MemoryRegion>>,
}
pub(super) struct MemorySpaceInstalledGuard<'a> {
    _loaded_guard: RwLockReadGuard<'a, LoadedMemorySpace>,
}
impl MemorySpace {
    pub(super) fn new() -> Self {
        static NEXT_AVAILABLE_ID: AtomicU64 = AtomicU64::new(0);
        Self {
            id: NEXT_AVAILABLE_ID.fetch_add(1, Ordering::Relaxed),
            mappings: Vec::new(),
        }
    }

    fn update_slot_and_opportunistically_sync(
        &mut self,
        slot: usize,
        mapping: Option<MemoryRegion>,
    ) -> Result<(), HypervisorError> {
        // `&mut self` guarantees no vCPU of `self` is running. A shared read
        // check completes immediately alongside another sandbox's running vCPUs
        // while waiting out any in-progress space switch unmapping `self`.
        let is_loaded = CURRENT_LOADED_MEMORY_SPACE
            .try_read()
            .is_none_or(|g| g.space_id == Some(self.id));
        if is_loaded {
            loop {
                if let Some(mut current) = CURRENT_LOADED_MEMORY_SPACE.try_write() {
                    if current.space_id == Some(self.id)
                        && let Err(err) = current.update_mapping(slot, mapping.clone())
                    {
                        self.mappings[slot] = current.mappings[slot].clone();
                        return Err(err);
                    }
                    break;
                }
                if CURRENT_LOADED_MEMORY_SPACE
                    .try_read()
                    .is_some_and(|g| g.space_id != Some(self.id))
                {
                    break;
                }
                std::thread::yield_now();
            }
        }
        self.mappings[slot] = mapping;
        Ok(())
    }

    pub(super) fn map_memory(
        &mut self,
        region: (u32, &MemoryRegion),
    ) -> Result<(), HypervisorError> {
        let slot = region.0 as usize;
        if self.mappings.len() <= slot {
            self.mappings.resize(slot + 1, None);
        }
        self.update_slot_and_opportunistically_sync(slot, Some(region.1.clone()))
    }

    pub(super) fn unmap_memory(
        &mut self,
        region: (u32, &MemoryRegion),
    ) -> Result<(), HypervisorError> {
        let slot = region.0 as usize;
        if self.mappings.len() <= slot {
            self.mappings.resize(slot + 1, None);
        }
        self.update_slot_and_opportunistically_sync(slot, None)
    }

    pub(super) fn install_in_cpu(
        &self,
        cpu: &mut HvfCpu,
    ) -> Result<MemorySpaceInstalledGuard<'_>, TimeoutableError<MemorySpaceInstallError>> {
        // Every writer on `CURRENT_LOADED_MEMORY_SPACE` uses non-blocking `try_write()`, so
        // `WRITER_BIT` is never queued while readers hold the lock; peer vCPUs of the active
        // `MemorySpace` always join via `try_read()` without gang-vs-writer inversion.
        {
            if let Some(guard) = CURRENT_LOADED_MEMORY_SPACE.try_read()
                && guard.space_id == Some(self.id)
                && guard.tlb_synced
            {
                return Ok(MemorySpaceInstalledGuard {
                    _loaded_guard: guard,
                });
            }
        }

        let Some(mut wguard) = CURRENT_LOADED_MEMORY_SPACE.try_write() else {
            std::thread::yield_now();
            return Err(TimeoutableError::Timeout);
        };
        wguard.sync_space(self, cpu)?;
        Ok(MemorySpaceInstalledGuard {
            _loaded_guard: RwLockWriteGuard::downgrade(wguard),
        })
    }
}

impl Drop for MemorySpace {
    fn drop(&mut self) {
        // Unmap Stage-2 IPA ranges from the process-wide `hv_vm` before the caller drops
        // its host memory backings (`PrivateFileView` / `HostSharedMemory`), using only
        // non-blocking `try_read` / `try_write` so `WRITER_BIT` is never queued ahead of
        // another sandbox's active vCPU read leases.
        let is_loaded = CURRENT_LOADED_MEMORY_SPACE
            .try_read()
            .is_none_or(|g| g.space_id == Some(self.id));
        if is_loaded {
            loop {
                if let Some(mut current) = CURRENT_LOADED_MEMORY_SPACE.try_write() {
                    if current.space_id == Some(self.id) {
                        current.space_id = None;
                        current.tlb_synced = false;
                        for region in current.mappings.drain(..).flatten() {
                            let _ = LoadedMemorySpace::do_unmap(&region);
                        }
                    }
                    break;
                }
                if CURRENT_LOADED_MEMORY_SPACE
                    .try_read()
                    .is_some_and(|g| g.space_id != Some(self.id))
                {
                    break;
                }
                std::thread::yield_now();
            }
        }
    }
}

impl VirtualMachine for HvfVm {
    unsafe fn map_memory(
        &mut self,
        region: (u32, &MemoryRegion),
    ) -> std::result::Result<(), MapMemoryError> {
        self.memory_space
            .map_memory(region)
            .map_err(MapMemoryError::Hypervisor)
    }

    fn unmap_memory(
        &mut self,
        region: (u32, &MemoryRegion),
    ) -> std::result::Result<(), UnmapMemoryError> {
        self.memory_space
            .unmap_memory(region)
            .map_err(UnmapMemoryError::Hypervisor)
    }
}

impl Vcpu for HvfVm {
    fn run_vcpu(
        &mut self,
        #[cfg(feature = "trace_guest")] tc: &mut SandboxTraceContext,
    ) -> std::result::Result<VmExit, RunVcpuError> {
        macro_rules! retry_until_timeout {
            ($e:expr) => {
                loop {
                    let e = $e;
                    match e {
                        Ok(x) => break Ok(x),
                        Err(TimeoutableError::Error(e)) => break Err(e),
                        Err(TimeoutableError::Timeout) => {
                            drop(e);
                            let (_, cancel, debug) =
                                self.interrupt_handle.state().get_running_cancel_debug();
                            if cancel || debug {
                                return Ok(VmExit::Cancelled());
                            } else {
                                continue;
                            }
                        }
                    }
                }
            };
        }
        HVF_VCPU.with_borrow_mut(|thread_vcpu| {
            let (vcpu, should_keep) = match thread_vcpu {
                None => {
                    let (vcpu, should_keep) = retry_until_timeout!(HvfCpu::new())
                        .map_err(HvfSyncError::CreateVcpu)
                        .map_err(RunVcpuError::HvfSync)?;
                    (thread_vcpu.insert(vcpu), should_keep)
                }
                Some(v) => (v, true),
            };

            let ret = (|| {
                vcpu.sync_state_from_vm(self)
                    .map_err(RunVcpuError::HvfSync)?;
                // tlbi can invoke the cpu, so make sure the interrupt
                // handle is set up before it
                self.interrupt_handle.set_vcpu(Some(vcpu.id));
                let space_installed_guard =
                    retry_until_timeout!(self.memory_space.install_in_cpu(vcpu))
                        .map_err(HvfSyncError::MemorySpace)
                        .map_err(RunVcpuError::HvfSync)?;

                #[cfg(gdb)]
                vcpu.apply_debug_state(&self.debug_state)
                    .map_err(RunVcpuError::Unknown)?;

                let _qos_guard = InteractiveQosGuard::enter();
                let exit = loop {
                    match vcpu.run().map_err(RunVcpuError::Unknown) {
                        Ok(VmExit::Retry()) => continue,
                        other => break other,
                    }
                };
                drop(_qos_guard);
                #[cfg(gdb)]
                if matches!(
                    exit,
                    Ok(VmExit::Debug {
                        stop_reason: crate::hypervisor::gdb::VcpuStopReason::DoneStep
                    })
                ) {
                    self.debug_state.single_step = false;
                }
                drop(space_installed_guard);
                // Do a little dance to make sure that we call
                // sync_state_to_vm even if vcpu.run() has reported an
                // error, since vcpu.run() updated the epoch of the
                // cpu even if it did encounter an error
                let sync_err = vcpu.sync_state_to_vm(self).map_err(RunVcpuError::HvfSync);
                let exit = exit?;
                sync_err?;

                Ok(exit)
            })();

            self.interrupt_handle.set_vcpu(None);
            if !should_keep {
                *thread_vcpu = None;
            }
            ret
        })
    }

    fn regs(&self) -> std::result::Result<CommonRegisters, RegisterError> {
        Ok(self.regs.value)
    }

    fn set_regs(&mut self, regs: &CommonRegisters) -> std::result::Result<(), RegisterError> {
        self.regs.value = *regs;
        self.regs.epoch += 1;
        Ok(())
    }

    fn fpu(&self) -> std::result::Result<CommonFpu, RegisterError> {
        Ok(self.fpu.value)
    }

    fn set_fpu(&mut self, fpu: &CommonFpu) -> std::result::Result<(), RegisterError> {
        self.fpu.value = *fpu;
        self.fpu.epoch += 1;
        Ok(())
    }

    fn sregs(&self) -> std::result::Result<CommonSpecialRegisters, RegisterError> {
        Ok(self.sregs.value)
    }

    fn set_sregs(
        &mut self,
        sregs: &CommonSpecialRegisters,
    ) -> std::result::Result<(), RegisterError> {
        self.sregs.value = *sregs;
        self.sregs.epoch += 1;
        Ok(())
    }

    fn debug_regs(&self) -> std::result::Result<CommonDebugRegs, RegisterError> {
        todo!()
    }

    fn set_debug_regs(&self, _drs: &CommonDebugRegs) -> std::result::Result<(), RegisterError> {
        todo!()
    }

    #[cfg(target_arch = "aarch64")]
    fn can_reset_vcpu(&self) -> bool {
        true
    }

    #[cfg(target_arch = "aarch64")]
    fn reset_vcpu(&mut self) -> std::result::Result<(), ResetVcpuError> {
        self.id.epoch += 1;
        Ok(())
    }

    fn set_interrupt_handle(&mut self, handle: Arc<dyn InterruptHandleImpl>) {
        self.interrupt_handle = handle;
    }
}

#[cfg(gdb)]
impl crate::hypervisor::gdb::DebuggableVm for HvfVm {
    fn translate_gva(
        &self,
        gva: u64,
    ) -> std::result::Result<u64, crate::hypervisor::gdb::DebugError> {
        let root_pt = self.sregs.value.ttbr0_el1 & 0x0000_ffff_ffff_f000;
        crate::hypervisor::gdb::arch::translate_stage1_gva(root_pt, gva, |gpa, len| {
            let start = usize::try_from(gpa).ok()?;
            let end = start.checked_add(len)?;
            let rgn = self
                .memory_space
                .mappings
                .iter()
                .flatten()
                .find(|r| r.guest_region.start <= start && end <= r.guest_region.end)?;
            let off = start - rgn.guest_region.start;
            let host = rgn.host_region.start.checked_add(off)?;
            Some(host..host.checked_add(len)?)
        })
    }

    fn set_debug(
        &mut self,
        enable: bool,
    ) -> std::result::Result<(), crate::hypervisor::gdb::DebugError> {
        self.debug_state.enabled = enable;
        if !enable {
            self.debug_state.single_step = false;
        }
        Ok(())
    }

    fn set_single_step(
        &mut self,
        enable: bool,
    ) -> std::result::Result<(), crate::hypervisor::gdb::DebugError> {
        self.debug_state.single_step = enable;
        Ok(())
    }

    fn add_hw_breakpoint(
        &mut self,
        addr: u64,
    ) -> std::result::Result<(), crate::hypervisor::gdb::DebugError> {
        self.debug_state.add_hw_breakpoint(addr)
    }

    fn remove_hw_breakpoint(
        &mut self,
        addr: u64,
    ) -> std::result::Result<(), crate::hypervisor::gdb::DebugError> {
        self.debug_state.remove_hw_breakpoint(addr)
    }
}

#[cfg(test)]
#[allow(deprecated)]
mod tests {
    use std::time::Instant;

    use super::*;
    use crate::hypervisor::HvfInterruptHandle;
    use crate::sandbox::SandboxConfiguration;

    #[test]
    fn tlbi_does_not_invoke_apple_hypercalls() {
        let config = SandboxConfiguration::default();
        let interrupt_handle =
            Arc::new(HvfInterruptHandle::new(config.get_interrupt_retry_delay()));
        let _vm = HvfVm::new(interrupt_handle).unwrap();
        let deadline = Instant::now() + Duration::from_secs(60);

        let mut cpu = loop {
            match HvfCpu::new() {
                Ok((cpu, _)) => break cpu,
                Err(TimeoutableError::Timeout) => {
                    assert!(
                        Instant::now() < deadline,
                        "timed out waiting for an HVF vCPU"
                    );
                }
                Err(TimeoutableError::Error(error)) => panic!("creating HVF vCPU: {error}"),
            }
        };

        // Apple PAC_NOP and OEM UID hypercalls.
        for x0 in [0xc100_00f0, 0x8300_ff01] {
            cpu.hv_vcpu_set_reg(bindings::hv_reg_t::HV_REG_X0, x0)
                .unwrap();
            let space = MemorySpace::new();
            let mut loaded = loop {
                if let Some(guard) = CURRENT_LOADED_MEMORY_SPACE.try_write() {
                    break guard;
                }
                assert!(
                    Instant::now() < deadline,
                    "timed out acquiring HVF memory space"
                );
                std::thread::sleep(Duration::from_micros(50));
            };

            loop {
                match loaded.sync_space(&space, &mut cpu) {
                    Ok(()) => break,
                    Err(TimeoutableError::Timeout) => {
                        assert!(Instant::now() < deadline, "timed out flushing the TLB");
                    }
                    Err(TimeoutableError::Error(error)) => panic!("flushing the TLB: {error}"),
                }
            }

            assert_eq!(
                cpu.hv_vcpu_get_reg(bindings::hv_reg_t::HV_REG_X0).unwrap(),
                x0
            );
        }
    }

    #[test]
    fn banked_el1h_and_el1t_special_registers_round_trip_without_sp_shadowing() {
        let config = SandboxConfiguration::default();
        let interrupt_handle =
            Arc::new(HvfInterruptHandle::new(config.get_interrupt_retry_delay()));
        let mut vm = HvfVm::new(interrupt_handle).unwrap();
        let deadline = Instant::now() + Duration::from_secs(60);
        let mut cpu = loop {
            match HvfCpu::new() {
                Ok((cpu, _)) => break cpu,
                Err(TimeoutableError::Timeout) => {
                    assert!(Instant::now() < deadline, "timed out waiting for HVF vCPU");
                }
                Err(TimeoutableError::Error(error)) => panic!("creating HVF vCPU: {error}"),
            }
        };

        // EL1h (`SPSel == 1`): `regs.sp` targets `SP_EL1` while `sregs.sp_el0` stays distinct.
        let mut sregs = CommonSpecialRegisters::defaults(0x20000);
        sregs.sp_el0 = 0x1111_0010;
        sregs.sp_el1 = 0x2222_0020;
        sregs.tpidr_el0 = 0x3333_0030;
        sregs.tpidr_el1 = 0x4444_0040;
        sregs.tpidrro_el0 = 7;
        sregs.elr_el1 = 0x5555_0050;
        sregs.spsr_el1 = 0x3c5;
        vm.set_sregs(&sregs).unwrap();

        let regs_el1h = CommonRegisters {
            pc: 0x4000,
            sp: 0x7777_0080,
            pstate: 0x3c5, // EL1h (`SPSel == 1`)
            ..Default::default()
        };
        vm.set_regs(&regs_el1h).unwrap();
        cpu.sync_state_from_vm(&mut vm).unwrap();
        cpu.sync_state_to_vm(&mut vm).unwrap();
        assert_eq!(vm.regs().unwrap().sp, 0x7777_0080);
        let got = vm.sregs().unwrap();
        assert_eq!(got.sp_el0, 0x1111_0010);
        assert_eq!(got.sp_el1, 0x7777_0080);
        assert_eq!(got.tpidr_el0, 0x3333_0030);
        assert_eq!(got.tpidr_el1, 0x4444_0040);
        assert_eq!(got.tpidrro_el0, 7);
        assert_eq!(got.elr_el1, 0x5555_0050);

        // Force `reset_vcpu` and verify EL1t (`SPSel == 0`) keeps `SP_EL1` distinct from `regs.sp`.
        vm.reset_vcpu().unwrap();
        let regs_el1t = CommonRegisters {
            pc: 0x4004,
            sp: 0x8888_0090,
            pstate: 0x3c4, // EL1t (`SPSel == 0`)
            ..Default::default()
        };
        vm.set_regs(&regs_el1t).unwrap();
        cpu.sync_state_from_vm(&mut vm).unwrap();
        cpu.sync_state_to_vm(&mut vm).unwrap();
        assert_eq!(vm.regs().unwrap().sp, 0x8888_0090);
        let got_el1t = vm.sregs().unwrap();
        assert_eq!(got_el1t.sp_el0, 0x8888_0090);
        assert_eq!(got_el1t.sp_el1, 0x7777_0080);
        assert_eq!(got_el1t.tpidrro_el0, 7);
    }

    #[test]
    fn shared_memory_space_lease_and_all_or_none_cpu_reservation() {
        ensure_hv_vm_created().unwrap();
        assert!(matches!(
            reserve_cpus(0, Duration::from_millis(5)),
            Err(TimeoutableError::Error(_))
        ));
        assert!(matches!(
            reserve_cpus(*MAX_CPUS + 1, Duration::from_millis(5)),
            Err(TimeoutableError::Error(_))
        ));

        let deadline = Instant::now() + Duration::from_secs(60);
        let res = loop {
            match reserve_cpus(2, Duration::from_millis(20)) {
                Ok(r) => break r,
                Err(TimeoutableError::Timeout) => {
                    assert!(Instant::now() < deadline, "timed out reserving 2 HVF vCPUs");
                }
                Err(TimeoutableError::Error(e)) => panic!("reserve_cpus(2): {e}"),
            }
        };
        // With `2` slots already held by `res`, requesting `*MAX_CPUS - 1` more slots
        // (`2 + *MAX_CPUS - 1 > *MAX_CPUS`) must fail all-or-none without partial reservation.
        let before = *CPUS_CREATED.lock();
        assert!(before >= 2);
        assert!(matches!(
            reserve_cpus(*MAX_CPUS - 1, Duration::from_millis(5)),
            Err(TimeoutableError::Timeout)
        ));
        assert!(
            *CPUS_CREATED.lock() < *MAX_CPUS || before == *MAX_CPUS,
            "failed all-or-none reservation must not leak partial slots"
        );

        let mut space = MemorySpace::new();
        let mem = ReadonlySharedMemory::from_bytes(&vec![0u8; page_size::get()], page_size::get())
            .unwrap();
        let rgn = mem.mapping_at(0x4000, MemoryRegionType::Snapshot);
        space.map_memory((0, &rgn)).unwrap();
        let space = Arc::new(space);
        let barrier = std::sync::Barrier::new(2);

        std::thread::scope(|s| {
            for _ in 0..2 {
                let space = space.clone();
                let barrier = &barrier;
                s.spawn(move || {
                    let mut cpu = HvfCpu::new_unconditional().unwrap();
                    let guard = loop {
                        match space.install_in_cpu(&mut cpu) {
                            Ok(g) => break g,
                            Err(TimeoutableError::Timeout) => {
                                assert!(Instant::now() < deadline, "install_in_cpu timed out");
                            }
                            Err(TimeoutableError::Error(e)) => panic!("install_in_cpu: {e}"),
                        }
                    };
                    // Both owner threads hold `MemorySpaceInstalledGuard` simultaneously!
                    barrier.wait();
                    drop(guard);
                });
            }
        });

        // Verify `Drop for MemorySpace` unmaps active Stage-2 IPA slots in XNU's `hv_vm`
        // before backing memory (`mem`) drops, and verify `LoadedMemorySpace::update_mapping`
        // clears both `mappings[slot]` and `tlb_synced` before `do_unmap` so a rejected
        // replacement never leaves an already-unmapped slot dangling.
        let space = Arc::try_unwrap(space).expect("all worker threads exited");
        let space_id = space.id;
        let rgn2 = mem.mapping_at(0x4000 + page_size::get() as u64, MemoryRegionType::Snapshot);
        drop(space);

        {
            let mut single = MemorySpace::new();
            let single_id = single.id;
            single.map_memory((0, &rgn)).unwrap();
            let mut cpu = HvfCpu::new_unconditional().unwrap();
            let guard = loop {
                match single.install_in_cpu(&mut cpu) {
                    Ok(g) => break g,
                    Err(TimeoutableError::Timeout) => {
                        assert!(Instant::now() < deadline, "install single space timed out");
                    }
                    Err(TimeoutableError::Error(e)) => panic!("install single space: {e}"),
                }
            };
            assert_eq!(guard._loaded_guard.space_id, Some(single_id));
            drop(guard);
            drop(cpu);
            drop(single);

            loop {
                if let Some(mut current) = CURRENT_LOADED_MEMORY_SPACE.try_write() {
                    assert_ne!(current.space_id, Some(single_id));
                    assert_ne!(current.space_id, Some(space_id));
                    if current.space_id.is_none() {
                        assert!(current.mappings.is_empty());
                        assert!(!current.tlb_synced);
                        // Prove `0x4000` was unmapped in XNU's `hv_vm` by `MemorySpace::drop`,
                        // and exercise `update_mapping` failure rollback on slot 1 (`0x8000` -> `0x4000`).
                        current.update_mapping(0, Some(rgn.clone())).unwrap();
                        current.update_mapping(1, Some(rgn2.clone())).unwrap();
                        current.tlb_synced = true;
                        assert!(current.update_mapping(1, Some(rgn.clone())).is_err());
                        assert!(current.mappings[1].is_none());
                        assert!(!current.tlb_synced);
                        LoadedMemorySpace::do_map(&rgn2).unwrap();
                        LoadedMemorySpace::do_unmap(&rgn2).unwrap();
                        current.update_mapping(0, None).unwrap();
                        current.mappings.clear();
                        current.tlb_synced = false;
                    }
                    break;
                }
                assert!(
                    Instant::now() < deadline,
                    "timed out probing LoadedMemorySpace"
                );
                std::thread::yield_now();
            }
        }
        drop(mem);
        drop(res);
    }
}
