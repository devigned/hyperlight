// SPDX-License-Identifier: Apache-2.0
// Copyright 2025 The Hyperlight Authors.

/// GDB debugging support
#[cfg(gdb)]
pub(crate) mod gdb;

/// Abstracts over different hypervisor register representations
pub(crate) mod regs;

pub(crate) mod virtual_machine;

#[cfg(target_os = "windows")]
/// Hyperlight Surrogate Process
pub(crate) mod surrogate_process;
#[cfg(target_os = "windows")]
/// Hyperlight Surrogate Process
pub(crate) mod surrogate_process_manager;
/// Safe wrappers around windows types like `PSTR`
#[cfg(target_os = "windows")]
pub mod wrappers;

#[cfg(crashdump)]
pub(crate) mod crashdump;

pub(crate) mod hyperlight_vm;

#[cfg(any(test, smp_backend))]
#[cfg_attr(loom, allow(dead_code))]
pub(crate) mod epoch;

#[cfg(not(any(test, smp_backend)))]
pub(crate) mod epoch {
    use crate::mem::shared_mem::HostSharedMemory;
    use crate::{Result, new_error};

    /// Thread-safe handle for signaling a paravirtualized interrupt vector to a vCPU
    /// of an active multi-vCPU [`crate::Sandbox`] epoch from another host thread.
    #[derive(Clone, Debug)]
    pub struct SmpWakeHandle;

    const _: () = {
        fn assert_bounds<T: Clone + Send + Sync + 'static + std::fmt::Debug>() {}
        let _ = assert_bounds::<SmpWakeHandle>;
    };

    impl SmpWakeHandle {
        pub(crate) const fn inactive() -> Self {
            Self
        }

        pub(crate) fn user_scratch_gpa_bounds(&self) -> Option<(u64, usize)> {
            None
        }

        pub(crate) fn generation(&self) -> u64 {
            0
        }

        /// Signal paravirtualized interrupt `vector` (`32..=255`) to `vcpu_id` if an
        /// SMP guest execution epoch is currently active.
        ///
        /// Returns `Ok(false)` when the sandbox is single-vCPU, idle between guest
        /// calls, paused, cancelled, or finishing/settling the current epoch.
        pub fn signal_pv_irq(&self, _vcpu_id: usize, vector: u8) -> Result<bool> {
            if hyperlight_common::layout::VcpuIpiControl::pv_irq_slot(vector).is_none() {
                return Err(new_error!("invalid PV IRQ vector {vector}"));
            }
            Ok(false)
        }

        /// Run `f` against the active SMP epoch's `[0 .. arena_scratch_offset)` user
        /// scratch window while holding an epoch copy permit.
        ///
        /// Returns `Ok(None)` when no SMP backend or epoch is active.
        pub fn with_user_scratch<R>(
            &self,
            offset: usize,
            len: usize,
            _f: impl FnOnce(&HostSharedMemory, usize) -> Result<R>,
        ) -> Result<Option<R>> {
            offset
                .checked_add(len)
                .ok_or_else(|| new_error!("user scratch range {offset:#x}+{len:#x} overflows"))?;
            Ok(None)
        }
    }
}

struct SingleScratchActive {
    mem: crate::mem::shared_mem::HostSharedMemory,
    base_gpa: u64,
    limit: usize,
}

struct SingleScratchState {
    active: Option<SingleScratchActive>,
    in_flight: usize,
    in_guest: bool,
    dropped: bool,
    generation: u64,
}

/// Synchronized user-scratch slot for a single-vCPU [`crate::Sandbox`].
pub(crate) struct SingleScratchSlot {
    #[cfg(not(loom))]
    state: parking_lot::Mutex<SingleScratchState>,
    #[cfg(not(loom))]
    drained: parking_lot::Condvar,
    #[cfg(loom)]
    state: loom::sync::Mutex<SingleScratchState>,
    #[cfg(loom)]
    drained: loom::sync::Condvar,
}

impl std::fmt::Debug for SingleScratchSlot {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SingleScratchSlot").finish_non_exhaustive()
    }
}

pub(crate) struct GuestRunScratchGuard<'a>(&'a SingleScratchSlot);

impl Drop for GuestRunScratchGuard<'_> {
    fn drop(&mut self) {
        #[cfg(not(loom))]
        {
            self.0.state.lock().in_guest = false;
        }
        #[cfg(loom)]
        {
            self.0.state.lock().unwrap().in_guest = false;
        }
    }
}

struct SingleFlightGuard<'a> {
    slot: &'a SingleScratchSlot,
    mem: Option<crate::mem::shared_mem::HostSharedMemory>,
}

impl Drop for SingleFlightGuard<'_> {
    fn drop(&mut self) {
        drop(self.mem.take());
        #[cfg(not(loom))]
        {
            let mut st = self.slot.state.lock();
            st.in_flight -= 1;
            if st.in_flight == 0 {
                self.slot.drained.notify_all();
            }
        }
        #[cfg(loom)]
        {
            let mut st = self.slot.state.lock().unwrap();
            st.in_flight -= 1;
            if st.in_flight == 0 {
                self.slot.drained.notify_all();
            }
        }
    }
}

impl SingleScratchSlot {
    pub(crate) fn new() -> std::sync::Arc<Self> {
        let init = SingleScratchState {
            active: None,
            in_flight: 0,
            in_guest: false,
            dropped: false,
            generation: 0,
        };
        std::sync::Arc::new(Self {
            #[cfg(not(loom))]
            state: parking_lot::Mutex::new(init),
            #[cfg(not(loom))]
            drained: parking_lot::Condvar::new(),
            #[cfg(loom)]
            state: loom::sync::Mutex::new(init),
            #[cfg(loom)]
            drained: loom::sync::Condvar::new(),
        })
    }

    pub(crate) fn publish(
        &self,
        mem: crate::mem::shared_mem::HostSharedMemory,
        base_gpa: u64,
        limit: usize,
    ) {
        #[cfg(not(loom))]
        let mut state = self.state.lock();
        #[cfg(loom)]
        let mut state = self.state.lock().unwrap();
        if !state.dropped {
            state.active = Some(SingleScratchActive {
                mem,
                base_gpa,
                limit,
            });
        }
    }

    pub(crate) fn revoke(&self, bump_generation: bool) {
        #[cfg(not(loom))]
        {
            let mut state = self.state.lock();
            state.active = None;
            if bump_generation {
                state.generation = state.generation.wrapping_add(1);
            }
            while state.in_flight > 0 {
                self.drained.wait(&mut state);
            }
        }
        #[cfg(loom)]
        {
            let mut state = self.state.lock().unwrap();
            state.active = None;
            if bump_generation {
                state.generation = state.generation.wrapping_add(1);
            }
            while state.in_flight > 0 {
                state = self.drained.wait(state).unwrap();
            }
        }
    }

    pub(crate) fn bump_generation(&self) {
        #[cfg(not(loom))]
        let mut state = self.state.lock();
        #[cfg(loom)]
        let mut state = self.state.lock().unwrap();
        state.generation = state.generation.wrapping_add(1);
    }

    pub(crate) fn mark_dropped(&self) {
        #[cfg(not(loom))]
        {
            let mut state = self.state.lock();
            state.dropped = true;
            state.active = None;
            state.in_guest = false;
            while state.in_flight > 0 {
                self.drained.wait(&mut state);
            }
        }
        #[cfg(loom)]
        {
            let mut state = self.state.lock().unwrap();
            state.dropped = true;
            state.active = None;
            state.in_guest = false;
            while state.in_flight > 0 {
                state = self.drained.wait(state).unwrap();
            }
        }
    }

    pub(crate) fn enter_guest_run(&self) -> GuestRunScratchGuard<'_> {
        #[cfg(not(loom))]
        {
            let mut state = self.state.lock();
            state.in_guest = true;
            while state.in_flight > 0 {
                self.drained.wait(&mut state);
            }
        }
        #[cfg(loom)]
        {
            let mut state = self.state.lock().unwrap();
            state.in_guest = true;
            while state.in_flight > 0 {
                state = self.drained.wait(state).unwrap();
            }
        }
        GuestRunScratchGuard(self)
    }

    fn gpa_bounds(&self) -> Option<(u64, usize)> {
        #[cfg(not(loom))]
        let state = self.state.lock();
        #[cfg(loom)]
        let state = self.state.lock().unwrap();
        if state.dropped {
            return None;
        }
        state.active.as_ref().map(|a| (a.base_gpa, a.limit))
    }

    fn generation(&self) -> u64 {
        #[cfg(not(loom))]
        let state = self.state.lock();
        #[cfg(loom)]
        let state = self.state.lock().unwrap();
        state.generation
    }

    fn with_user_scratch<R>(
        &self,
        offset: usize,
        len: usize,
        f: impl FnOnce(&crate::mem::shared_mem::HostSharedMemory, usize) -> crate::Result<R>,
    ) -> crate::Result<Option<R>> {
        let end = offset.checked_add(len).ok_or_else(|| {
            crate::new_error!("user scratch range {offset:#x}+{len:#x} overflows")
        })?;
        let guard = {
            #[cfg(not(loom))]
            let mut state = self.state.lock();
            #[cfg(loom)]
            let mut state = self.state.lock().unwrap();
            if state.dropped || state.in_guest {
                return Ok(None);
            }
            let Some(active) = &state.active else {
                return Ok(None);
            };
            if end > active.limit {
                return Err(crate::new_error!(
                    "user scratch access {offset:#x}+{len:#x} exceeds user scratch limit {:#x}",
                    active.limit
                ));
            }
            let cloned = active.mem.clone();
            state.in_flight += 1;
            SingleFlightGuard {
                slot: self,
                mem: Some(cloned),
            }
        };
        let mem = guard
            .mem
            .as_ref()
            .ok_or_else(|| crate::new_error!("missing single-vCPU scratch window"))?;
        f(mem, offset).map(Some)
    }
}

#[derive(Clone, Debug)]
enum UserScratchBackend {
    Single(std::sync::Arc<SingleScratchSlot>),
    #[cfg_attr(not(smp_backend), allow(dead_code))]
    Smp(epoch::SmpWakeHandle),
}

/// Thread-safe handle for bounded host access to a [`crate::Sandbox`]'s
/// `[0 .. arena_scratch_offset)` user scratch region.
#[derive(Clone, Debug)]
pub struct UserScratchHandle {
    backend: UserScratchBackend,
}

const _: () = {
    fn assert_bounds<T: Clone + Send + Sync + 'static + std::fmt::Debug>() {}
    let _ = assert_bounds::<UserScratchHandle>;
};

impl UserScratchHandle {
    pub(crate) fn from_single(slot: std::sync::Arc<SingleScratchSlot>) -> Self {
        Self {
            backend: UserScratchBackend::Single(slot),
        }
    }

    #[cfg(smp_backend)]
    pub(crate) fn from_smp(wake: epoch::SmpWakeHandle) -> Self {
        Self {
            backend: UserScratchBackend::Smp(wake),
        }
    }

    #[cfg(all(test, not(loom)))]
    pub(crate) fn from_slot_for_test(wake: epoch::SmpWakeHandle) -> Self {
        Self {
            backend: UserScratchBackend::Smp(wake),
        }
    }

    /// Return `(scratch_base_gpa, arena_scratch_offset)` while the owning sandbox
    /// is live and ready, or `None` when revoked, paused, or dropped.
    pub fn gpa_bounds(&self) -> Option<(u64, usize)> {
        match &self.backend {
            UserScratchBackend::Single(slot) => slot.gpa_bounds(),
            UserScratchBackend::Smp(wake) => wake.user_scratch_gpa_bounds(),
        }
    }

    /// Return the sandbox reset/recreate/move generation counter.
    pub fn generation(&self) -> u64 {
        match &self.backend {
            UserScratchBackend::Single(slot) => slot.generation(),
            UserScratchBackend::Smp(wake) => wake.generation(),
        }
    }

    /// Run `f` against the `[0 .. arena_scratch_offset)` user scratch region.
    ///
    /// * On single-vCPU sandboxes, succeeds when the sandbox is ready and not
    ///   executing guest instructions (including inside synchronous/concurrent
    ///   host functions and between guest calls), returning `Ok(None)` while the
    ///   vCPU is in guest mode or when poisoned, restoring, or dropped.
    /// * On multi-vCPU sandboxes, delegates to [`epoch::SmpWakeHandle::with_user_scratch`]
    ///   under an active epoch copy permit, returning `Ok(None)` when idle,
    ///   finishing/settling, paused, cancelled, or dropped.
    pub fn with_user_scratch<R>(
        &self,
        offset: usize,
        len: usize,
        f: impl FnOnce(&crate::mem::shared_mem::HostSharedMemory, usize) -> crate::Result<R>,
    ) -> crate::Result<Option<R>> {
        match &self.backend {
            UserScratchBackend::Single(slot) => slot.with_user_scratch(offset, len, f),
            UserScratchBackend::Smp(wake) => wake.with_user_scratch(offset, len, f),
        }
    }
}

#[cfg(all(test, not(loom)))]
mod user_scratch_tests {
    use std::sync::atomic::{AtomicU32, Ordering};

    use super::{SingleScratchSlot, UserScratchHandle};
    use crate::mem::shared_mem::ExclusiveSharedMemory;

    #[test]
    fn single_scratch_slot_gates_guest_runs_rebinding_and_drop() {
        let page = page_size::get();
        let mem1 = ExclusiveSharedMemory::new(2 * page).unwrap().build().0;
        let slot = SingleScratchSlot::new();
        let handle = UserScratchHandle::from_single(slot.clone());

        assert_eq!(handle.gpa_bounds(), None);
        assert!(
            handle
                .with_user_scratch(0, 4, |_, _| Ok(()))
                .unwrap()
                .is_none()
        );

        slot.publish(mem1.bounded(0..page).unwrap(), 0x2000_0000, page);
        assert_eq!(handle.gpa_bounds(), Some((0x2000_0000, page)));
        assert_eq!(handle.generation(), 0);

        assert_eq!(
            handle
                .with_user_scratch(0, 8, |m, off| {
                    m.store_atomic::<AtomicU32>(off, 0x1122_3344, Ordering::Release)?;
                    assert!(m.read::<u8>(page).is_err());
                    Ok(m.load_atomic::<AtomicU32>(off, Ordering::Acquire)?)
                })
                .unwrap(),
            Some(0x1122_3344)
        );
        assert!(
            handle
                .with_user_scratch(page - 2, 4, |_, _| Ok(()))
                .is_err()
        );

        // Entering guest mode blocks external scratch reads/writes until `run_vcpu` exits.
        {
            let _guest = slot.enter_guest_run();
            assert!(
                handle
                    .with_user_scratch(0, 4, |_, _| Ok(()))
                    .unwrap()
                    .is_none()
            );
        }
        assert_eq!(
            handle
                .with_user_scratch(0, 4, |m, off| Ok(m.read::<u32>(off)?))
                .unwrap(),
            Some(0x1122_3344)
        );

        // Simulated `Snapshot::restore` with a replaced larger scratch mapping:
        // revokes `mem1` first, bumps generation, then rebinds cleanly to `mem2`.
        slot.revoke(true);
        assert_eq!(handle.generation(), 1);
        assert_eq!(handle.gpa_bounds(), None);
        assert!(
            handle
                .with_user_scratch(0, 4, |_, _| Ok(()))
                .unwrap()
                .is_none()
        );

        let mem2 = ExclusiveSharedMemory::new(4 * page).unwrap().build().0;
        mem2.write::<u32>(0, 0x5566_7788).unwrap();
        slot.publish(mem2.bounded(0..2 * page).unwrap(), 0x1000_0000, 2 * page);
        assert_eq!(handle.gpa_bounds(), Some((0x1000_0000, 2 * page)));
        assert_eq!(
            handle
                .with_user_scratch(0, 4, |m, off| Ok(m.read::<u32>(off)?))
                .unwrap(),
            Some(0x5566_7788)
        );
        assert_eq!(mem1.read::<u32>(0).unwrap(), 0x1122_3344);

        // `Drop` permanently revokes the handle and releases its `HostSharedMemory`.
        slot.mark_dropped();
        assert_eq!(handle.gpa_bounds(), None);
        assert!(
            handle
                .with_user_scratch(0, 4, |_, _| Ok(()))
                .unwrap()
                .is_none()
        );
    }
}

use std::fmt::Debug;
#[cfg(any(kvm, mshv3))]
use std::sync::atomic::{AtomicBool, AtomicU64};
#[cfg(not(loom))]
use std::sync::atomic::{AtomicU8, Ordering};
#[cfg(feature = "streams")]
use std::sync::{Arc, Mutex, PoisonError};
#[cfg(feature = "streams")]
use std::task::Waker;
#[cfg(any(kvm, mshv3, hvf))]
use std::time::Duration;

#[cfg(loom)]
use loom::sync::atomic::{AtomicU8, Ordering};

#[derive(Debug)]
pub(crate) struct InterruptHandleStateMachine {
    /// The running, cancel, and debug interrupt bits.
    flags: AtomicU8,
    /// The waker of the [`Sandbox::block_on`](crate::Sandbox::block_on) drive,
    /// which cancellation wakes.
    #[cfg(feature = "streams")]
    waker: Mutex<Option<Waker>>,
}

impl InterruptHandleStateMachine {
    const RUNNING_BIT: u8 = 1 << 1;
    const CANCEL_BIT: u8 = 1 << 0;
    #[cfg(gdb)]
    const DEBUG_INTERRUPT_BIT: u8 = 1 << 2;

    fn new() -> Self {
        Self {
            flags: AtomicU8::new(0),
            #[cfg(feature = "streams")]
            waker: Mutex::new(None),
        }
    }

    /// Set the running state
    pub(crate) fn set_running(&self) {
        // Release ordering to ensure that the tid store (which uses Release)
        // is visible to any thread that observes running=true via Acquire ordering.
        // This prevents the interrupt thread from reading a stale tid value.
        self.flags.fetch_or(Self::RUNNING_BIT, Ordering::Release);
    }

    /// Clear the running state
    pub(crate) fn clear_running(&self) {
        // Release ordering to ensure all vcpu operations are visible before clearing running
        self.flags.fetch_and(!Self::RUNNING_BIT, Ordering::Release);
    }

    /// Check if cancellation was requested
    pub(crate) fn is_cancelled(&self) -> bool {
        self.get_running_cancel_debug().1
    }

    /// Set the cancellation request flag, then wake the drive.
    fn set_cancel(&self) {
        // Release ordering ensures that any writes before kill() are visible to the vcpu thread
        // when it checks is_cancelled() with Acquire ordering
        self.flags.fetch_or(Self::CANCEL_BIT, Ordering::Release);

        #[cfg(feature = "streams")]
        {
            let mut guard = self.waker.lock().unwrap_or_else(PoisonError::into_inner);
            let waker = guard.take();

            drop(guard);

            // Wake outside the lock, since a waker can run arbitrary code.
            if let Some(waker) = waker {
                waker.wake();
            }
        }
    }

    /// Clear the cancellation request flag
    fn clear_cancel(&self) {
        // Release ordering to ensure that any operations from the previous run()
        // are visible to other threads. While this is typically called by the vcpu thread
        // at the start of run(), the VM itself can move between threads across guest calls.
        self.flags.fetch_and(!Self::CANCEL_BIT, Ordering::Release);
    }

    /// Replace the drive's waker.
    #[cfg(feature = "streams")]
    fn set_waker(&self, waker: Option<Waker>) {
        let mut guard = self.waker.lock().unwrap_or_else(PoisonError::into_inner);
        let _replaced = std::mem::replace(&mut *guard, waker);

        // Drop the replaced waker outside the lock.
        drop(guard);
    }

    /// Check if debug interrupt was requested (always returns false when gdb feature is disabled)
    pub(crate) fn is_debug_interrupted(&self) -> bool {
        #[cfg(gdb)]
        {
            self.get_running_cancel_debug().2
        }
        #[cfg(not(gdb))]
        {
            false
        }
    }

    /// Clear the debug interrupt request flag
    #[cfg(gdb)]
    fn set_debug_interrupt(&self) {
        self.flags
            .fetch_or(Self::DEBUG_INTERRUPT_BIT, Ordering::Release);
    }

    /// Clear the debug interrupt request flag
    #[cfg(gdb)]
    fn clear_debug_interrupt(&self) {
        self.flags
            .fetch_and(!Self::DEBUG_INTERRUPT_BIT, Ordering::Release);
    }

    /// Get the running, cancel and debug flags atomically.
    fn get_running_cancel_debug(&self) -> (bool, bool, bool) {
        let state = self.flags.load(Ordering::Acquire);
        let running = state & Self::RUNNING_BIT != 0;
        let cancel = state & Self::CANCEL_BIT != 0;
        #[cfg(gdb)]
        let debug = state & Self::DEBUG_INTERRUPT_BIT != 0;
        #[cfg(not(gdb))]
        let debug = false;
        (running, cancel, debug)
    }
}

/// The cancellation scope of one [`Sandbox::block_on`](crate::Sandbox::block_on) drive.
///
/// Starting it clears cancellation. Until it drops, cancellation wakes the drive.
#[cfg(feature = "streams")]
pub(crate) struct CancelScope(Arc<dyn InterruptHandle>);

#[cfg(feature = "streams")]
impl CancelScope {
    /// Clear cancellation, then register `waker` for cancellation to wake.
    pub(crate) fn start(handle: Arc<dyn InterruptHandle>, waker: &Waker) -> Self {
        let state = handle.state();

        // Clear first, so a kill between the two steps stays set for the drive to see.
        state.clear_cancel();
        state.set_waker(Some(waker.clone()));

        Self(handle)
    }

    /// Whether cancellation was requested since the drive started.
    pub(crate) fn is_requested(&self) -> bool {
        self.0.state().is_cancelled()
    }
}

#[cfg(feature = "streams")]
impl Drop for CancelScope {
    fn drop(&mut self) {
        self.0.state().set_waker(None);
    }
}

/// A trait for platform-specific interrupt handle implementation details
pub(crate) trait InterruptHandleImpl: InterruptHandle {
    /// Set the thread ID for the vcpu thread
    #[cfg(any(kvm, mshv3))]
    fn set_tid(&self);

    /// Set the currently-executing vcpu id
    #[cfg(hvf)]
    fn set_vcpu(&self, vcpu: Option<hv_vcpu_t>);

    /// Mark the handle as dropped
    fn set_dropped(&self);

    /// Points cancellation at a replacement partition.
    #[cfg(target_os = "windows")]
    fn set_partition(&self, partition: WHV_PARTITION_HANDLE);
}

pub(crate) trait InterruptHandleInternal {
    /// Local access the shared state, which does not perform any
    /// operations other than updating the state machine
    fn state(&self) -> &InterruptHandleStateMachine;
    /// Trigger the actual kill-like operation without
    /// modifying the state
    fn common_kill(&self) -> bool;
}

/// A trait for handling interrupts to a sandbox's vcpu
#[allow(private_bounds)]
pub trait InterruptHandle: Send + Sync + Debug + InterruptHandleInternal {
    /// Interrupt the corresponding sandbox from running.
    ///
    /// - If this is called while the the sandbox currently executing a guest function call, it will interrupt the sandbox and return `true`.
    /// - If this is called during `Sandbox::block_on` while the guest is not running, it ends the drive and returns `false`.
    /// - If this is called while the sandbox is not running (for example before or after calling a guest function), it will do nothing and return `false`.
    ///
    /// # Note
    /// This function will block for the duration of the time it takes for the vcpu thread to be interrupted.
    fn kill(&self) -> bool {
        self.state().set_cancel();
        self.common_kill()
    }

    /// Used by a debugger to interrupt the corresponding sandbox from running.
    ///
    /// - If this is called while the vcpu is running, then it will interrupt the vcpu and return `true`.
    /// - If this is called while the vcpu is not running, (for example during a host call), the
    ///   vcpu will not immediately be interrupted, but will prevent the vcpu from running **the next time**
    ///   it's scheduled, and returns `false`.
    ///
    /// # Note
    /// This function will block for the duration of the time it takes for the vcpu thread to be interrupted.
    #[cfg(gdb)]
    fn kill_from_debugger(&self) -> bool {
        self.state().set_debug_interrupt();
        self.common_kill()
    }

    /// Returns true if the corresponding sandbox has been dropped
    fn dropped(&self) -> bool;
}

#[cfg(any(kvm, mshv3, hvf))]
#[derive(Debug)]
pub(super) struct RetryingInterruptHandle<T: InterruptHandleImpl> {
    retry_delay: Duration,
    inner: T,
}

#[cfg(any(kvm, mshv3, hvf))]
impl<T: InterruptHandleImpl> InterruptHandleImpl for RetryingInterruptHandle<T> {
    #[cfg(any(kvm, mshv3))]
    fn set_tid(&self) {
        self.inner.set_tid();
    }

    #[cfg(hvf)]
    fn set_vcpu(&self, vcpu: Option<hv_vcpu_t>) {
        self.inner.set_vcpu(vcpu);
    }

    fn set_dropped(&self) {
        self.inner.set_dropped();
    }
}
#[cfg(any(kvm, mshv3, hvf))]
impl<T: InterruptHandleImpl> InterruptHandle for RetryingInterruptHandle<T> {
    fn dropped(&self) -> bool {
        self.inner.dropped()
    }
}
#[cfg(any(kvm, mshv3, hvf))]
impl<T: InterruptHandleImpl> InterruptHandleInternal for RetryingInterruptHandle<T> {
    fn state(&self) -> &InterruptHandleStateMachine {
        self.inner.state()
    }
    fn common_kill(&self) -> bool {
        let mut succeeded = false;
        loop {
            let (running, cancel, debug) = self.state().get_running_cancel_debug();
            // Check if we should continue sending signals
            // Exit if not running OR if neither cancel nor debug_interrupt is set
            let should_continue = running && (cancel || debug);
            if !should_continue {
                break;
            }
            tracing::info!("Trying to kill vcpu thread...");
            succeeded |= self.inner.common_kill();
            std::thread::sleep(self.retry_delay);
        }
        succeeded
    }
}

#[cfg(any(kvm, mshv3))]
#[derive(Debug)]
pub(super) struct LinuxInterruptHandleState {
    state: InterruptHandleStateMachine,

    /// Thread ID where the vcpu is running.
    ///
    /// Note: Multiple VMs may have the same `tid` (same thread runs multiple sandboxes sequentially),
    /// but at most one VM will have RUNNING_BIT set at any given time.
    tid: AtomicU64,

    /// Whether the corresponding VM has been dropped.
    dropped: AtomicBool,

    /// Offset from SIGRTMIN for the signal used to interrupt the vcpu thread.
    sig_rt_min_offset: u8,
}
#[cfg(any(kvm, mshv3))]
pub(super) type LinuxInterruptHandle = RetryingInterruptHandle<LinuxInterruptHandleState>;

#[cfg(any(kvm, mshv3))]
impl LinuxInterruptHandle {
    #[allow(deprecated)]
    fn new(config: &crate::sandbox::SandboxConfiguration) -> Self {
        RetryingInterruptHandle {
            retry_delay: config.get_interrupt_retry_delay(),
            inner: LinuxInterruptHandleState {
                state: InterruptHandleStateMachine::new(),
                tid: AtomicU64::new(unsafe { libc::pthread_self() as u64 }),
                sig_rt_min_offset: config.get_interrupt_vcpu_sigrtmin_offset(),
                dropped: AtomicBool::new(false),
            },
        }
    }
}

#[cfg(any(kvm, mshv3))]
impl InterruptHandleImpl for LinuxInterruptHandleState {
    fn set_tid(&self) {
        // Release ordering to synchronize with the Acquire load of `running` in send_signal()
        // This ensures that when send_signal() observes RUNNING_BIT=true (via Acquire),
        // it also sees the correct tid value stored here
        self.tid
            .store(unsafe { libc::pthread_self() as u64 }, Ordering::Release);
    }

    fn set_dropped(&self) {
        // Release ordering to ensure all VM cleanup operations are visible
        // to any thread that checks dropped() via Acquire
        self.dropped.store(true, Ordering::Release);
    }
}

#[cfg(any(kvm, mshv3))]
impl InterruptHandle for LinuxInterruptHandleState {
    fn dropped(&self) -> bool {
        // Acquire ordering to synchronize with the Release in set_dropped()
        // This ensures we see all VM cleanup operations that happened before drop
        self.dropped.load(Ordering::Acquire)
    }
}

#[cfg(any(kvm, mshv3))]
impl InterruptHandleInternal for LinuxInterruptHandleState {
    fn state(&self) -> &InterruptHandleStateMachine {
        &self.state
    }
    fn common_kill(&self) -> bool {
        let signal_number = libc::SIGRTMIN() + self.sig_rt_min_offset as libc::c_int;
        unsafe {
            libc::pthread_kill(self.tid.load(Ordering::Acquire) as _, signal_number);
        }
        true
    }
}

#[cfg(any(target_os = "windows", hvf))]
#[derive(Debug)]
/// An interrupt handle that captures the pattern that requests to
/// cancel need to be mutually exclusive with partition destruction
#[allow(private_bounds)]
pub(super) struct SynchronousInterruptHandle<T: SynchronousInterruptState> {
    state: InterruptHandleStateMachine,
    /// RwLock protecting the partition handle and dropped state.
    ///
    /// Fox example, on Windows, this lock prevents a race condition
    /// between `kill()` calling `WHvCancelRunVirtualProcessor` and
    /// `WhpVm::drop()` calling `WHvDeletePartition`. These two
    /// Windows Hypervisor Platform APIs must not execute
    /// concurrently---if `WHvDeletePartition` frees the partition
    /// while `WHvCancelRunVirtualProcessor` is still accessing it,
    /// the result is a use-after-free causing STATUS_ACCESS_VIOLATION
    /// or STATUS_HEAP_CORRUPTION.
    ///
    /// The synchronization works as follows:
    /// - `kill()` takes a read lock before calling `WHvCancelRunVirtualProcessor`
    /// - `set_dropped()` takes a write lock, which blocks until all in-flight `kill()` calls complete,
    ///   then sets `dropped = true`. This is called from `HyperlightVm::drop()` before `WhpVm::drop()`
    ///   runs, ensuring no `kill()` is accessing the partition when `WHvDeletePartition` is called.
    dropped_state: std::sync::RwLock<(bool, T)>,
}
#[cfg(any(target_os = "windows", hvf))]
trait SynchronousInterruptState: Debug + Send + Sync {
    ///  The inside-the-lock part of the common part of both kill()
    ///  and kill_from_debugger()
    fn actually_cancel(&self) -> bool;

    #[cfg(hvf)]
    fn set_vcpu(&mut self, vcpu: Option<hv_vcpu_t>);

    #[cfg(target_os = "windows")]
    fn set_partition(&mut self, partition: WHV_PARTITION_HANDLE);
}

#[cfg(any(target_os = "windows", hvf))]
impl<T: SynchronousInterruptState> InterruptHandleImpl for SynchronousInterruptHandle<T> {
    #[cfg(hvf)]
    fn set_vcpu(&self, vcpu: Option<hv_vcpu_t>) {
        let Ok(mut guard) = self.dropped_state.write() else {
            return;
        };
        guard.1.set_vcpu(vcpu);
    }

    fn set_dropped(&self) {
        // Take write lock to:
        // 1. Wait for any in-flight kill() calls (holding read locks) to complete
        // 2. Block new kill() calls from starting while we hold the write lock
        // 3. Set dropped=true so no future kill() calls will use the handle
        // After this returns, no WHvCancelRunVirtualProcessor calls are in progress
        // or will ever be made, so WHvDeletePartition can safely be called.
        match self.dropped_state.write() {
            Ok(mut guard) => {
                guard.0 = true;
            }
            Err(e) => {
                tracing::error!("Failed to acquire partition_state write lock: {}", e);
            }
        }
    }

    #[cfg(target_os = "windows")]
    fn set_partition(&self, partition: WHV_PARTITION_HANDLE) {
        // The write lock waits for in-flight kills on the previous partition.
        match self.dropped_state.write() {
            Ok(mut guard) => guard.1.set_partition(partition),
            Err(e) => {
                tracing::error!("Failed to acquire partition_state write lock: {}", e);
            }
        }
    }
}

#[cfg(any(target_os = "windows", hvf))]
impl<T: SynchronousInterruptState> InterruptHandle for SynchronousInterruptHandle<T> {
    fn dropped(&self) -> bool {
        // Take read lock to check dropped state consistently
        match self.dropped_state.read() {
            Ok(guard) => guard.0,
            Err(e) => {
                tracing::error!("Failed to acquire partition_state read lock: {}", e);
                true // Assume dropped if we can't acquire lock
            }
        }
    }
}
#[cfg(any(target_os = "windows", hvf))]
impl<T: SynchronousInterruptState> InterruptHandleInternal for SynchronousInterruptHandle<T> {
    fn state(&self) -> &InterruptHandleStateMachine {
        &self.state
    }
    fn common_kill(&self) -> bool {
        if !self.state.get_running_cancel_debug().0 {
            return false;
        }

        // Take read lock to prevent race with WHvDeletePartition in set_dropped().
        // Multiple kill() calls can proceed concurrently (read locks don't block each other),
        // but set_dropped() will wait for all kill() calls to complete before proceeding.
        let guard = match self.dropped_state.read() {
            Ok(guard) => guard,
            Err(e) => {
                tracing::error!("Failed to acquire partition_state read lock: {}", e);
                return false;
            }
        };

        if guard.0 {
            return false;
        }

        guard.1.actually_cancel()
    }
}

#[cfg(target_os = "windows")]
use crate::bindings::WHV_PARTITION_HANDLE;
#[cfg(target_os = "windows")]
pub(super) type WindowsInterruptHandle = SynchronousInterruptHandle<WhpPartitionHandle>;
#[cfg(target_os = "windows")]
impl WindowsInterruptHandle {
    fn new(hdl: WHV_PARTITION_HANDLE) -> Self {
        SynchronousInterruptHandle {
            state: InterruptHandleStateMachine::new(),
            dropped_state: std::sync::RwLock::new((false, WhpPartitionHandle(hdl))),
        }
    }
}
/// A WHP partition handle that can be shared with threads cancelling the vCPU.
#[cfg(target_os = "windows")]
#[derive(Debug)]
pub(super) struct WhpPartitionHandle(WHV_PARTITION_HANDLE);
// SAFETY: WHvCancelRunVirtualProcessor may be called from any thread, and the
// RwLock in SynchronousInterruptHandle orders it before WHvDeletePartition.
#[cfg(target_os = "windows")]
unsafe impl Send for WhpPartitionHandle {}
#[cfg(target_os = "windows")]
unsafe impl Sync for WhpPartitionHandle {}
#[cfg(target_os = "windows")]
impl SynchronousInterruptState for WhpPartitionHandle {
    fn actually_cancel(&self) -> bool {
        use crate::bindings::WHvCancelRunVirtualProcessor;
        unsafe { WHvCancelRunVirtualProcessor(self.0, 0, 0).is_ok() }
    }

    fn set_partition(&mut self, partition: WHV_PARTITION_HANDLE) {
        self.0 = partition;
    }
}

#[cfg(hvf)]
use crate::hypervisor::virtual_machine::hvf::bindings::hv_vcpu_t;
#[cfg(hvf)]
pub(super) type HvfInterruptHandle =
    RetryingInterruptHandle<SynchronousInterruptHandle<Option<hv_vcpu_t>>>;
#[cfg(hvf)]
impl SynchronousInterruptState for Option<hv_vcpu_t> {
    fn actually_cancel(&self) -> bool {
        use crate::hypervisor::virtual_machine::hvf::bindings::{HV_SUCCESS, hv_vcpus_exit};
        let Some(vcpu) = self else {
            return false;
        };
        unsafe {
            // bindgen automatically uses *mut, but actually this will
            // not be written to.
            hv_vcpus_exit(&raw const *vcpu as *mut hv_vcpu_t, 1).0.0.0 == HV_SUCCESS
        }
    }

    fn set_vcpu(&mut self, vcpu: Option<hv_vcpu_t>) {
        *self = vcpu;
    }
}
#[cfg(hvf)]
impl HvfInterruptHandle {
    pub(super) fn new(retry_delay: Duration) -> Self {
        RetryingInterruptHandle {
            retry_delay,
            inner: SynchronousInterruptHandle {
                state: InterruptHandleStateMachine::new(),
                dropped_state: std::sync::RwLock::new((false, None)),
            },
        }
    }
}

#[cfg(all(test, any(target_os = "windows", kvm)))]
#[allow(deprecated)]
pub(crate) mod tests {
    use hyperlight_testing::dummy_guest_as_pathbuf;

    use crate::hypervisor::hyperlight_vm::{DispatchExit, GuestDispatchContext};
    use crate::sandbox::snapshot::NextAction;
    use crate::sandbox::uninitialized::GuestBinary;
    use crate::sandbox::uninitialized_evolve::set_up_hypervisor_partition;
    use crate::sandbox::{SandboxConfiguration, UninitializedSandbox};
    use crate::{Result, is_hypervisor_present};

    #[cfg_attr(feature = "hw-interrupts", ignore)]
    #[test]
    fn test_initialise() -> Result<()> {
        if !is_hypervisor_present() {
            return Ok(());
        }

        let filename = dummy_guest_as_pathbuf();

        let config: SandboxConfiguration = Default::default();
        let sandbox =
            UninitializedSandbox::new(GuestBinary::FilePath(filename.clone()), Some(config))?;
        let (mut mem_mgr, gshm) = sandbox.mgr.build().unwrap();
        let exn_stack_top_gva = hyperlight_common::layout::SCRATCH_TOP_GVA as u64
            - hyperlight_common::layout::SCRATCH_TOP_EXN_STACK_OFFSET
            + 1;
        let mut vm = set_up_hypervisor_partition(
            gshm,
            &config,
            exn_stack_top_gva,
            page_size::get(),
            sandbox.load_info,
        )?;

        let NextAction::Initialise(entry) = vm.get_next_action() else {
            panic!("expected an uninitialized guest");
        };

        // The dummy guest halts only when it receives these values.
        let seed = 1234567890u64;
        let guest_max_log_level = Some(tracing_core::LevelFilter::ERROR);

        vm.prepare_initialization(entry, seed, guest_max_log_level)
            .unwrap();
        let exit = vm
            .run(&mut GuestDispatchContext::new(), &mut mem_mgr)
            .unwrap();
        assert_eq!(exit, DispatchExit::Halt);
        vm.finish_initialization().unwrap();

        Ok(())
    }
}
