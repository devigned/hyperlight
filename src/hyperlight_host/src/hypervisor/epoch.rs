// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The Hyperlight Authors.

//! Single-use admission gate and `AllEffectsSettled` barrier for host vCPU workers.

use std::time::{Duration, Instant};

use sync::{AtomicOrdering, AtomicU64, Condvar, Mutex};

use crate::mem::shared_mem::HostSharedMemory;
#[cfg(test)]
use crate::mem::shared_mem::{ScratchLeaseToken, ScratchReservation};
use crate::{Result, new_error};

#[cfg(not(loom))]
mod sync {
    pub(super) use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};
    use std::time::{Duration, Instant};

    #[derive(Debug)]
    pub(super) struct Mutex<T>(parking_lot::Mutex<T>);

    pub(super) type MutexGuard<'a, T> = parking_lot::MutexGuard<'a, T>;

    impl<T> Mutex<T> {
        pub(super) fn new(val: T) -> Self {
            Self(parking_lot::Mutex::new(val))
        }

        pub(super) fn lock(&self) -> MutexGuard<'_, T> {
            self.0.lock()
        }
    }

    pub(super) struct Condvar(parking_lot::Condvar);

    impl Condvar {
        pub(super) fn new() -> Self {
            Self(parking_lot::Condvar::new())
        }

        pub(super) fn notify_all(&self) {
            self.0.notify_all();
        }

        pub(super) fn wait<T>(&self, guard: &mut MutexGuard<'_, T>) {
            self.0.wait(guard);
        }

        pub(super) fn wait_while<T>(
            &self,
            guard: &mut MutexGuard<'_, T>,
            pred: impl FnMut(&mut T) -> bool,
        ) {
            self.0.wait_while(guard, pred);
        }

        pub(super) fn wait_for<T>(&self, guard: &mut MutexGuard<'_, T>, timeout: Duration) {
            let _ = self.0.wait_for(guard, timeout);
        }

        pub(super) fn wait_until_timed_out<T>(
            &self,
            guard: &mut MutexGuard<'_, T>,
            deadline: Instant,
        ) -> bool {
            self.0.wait_until(guard, deadline).timed_out()
        }
    }
}

#[cfg(loom)]
mod sync {
    use std::time::{Duration, Instant};

    pub(super) use loom::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};

    #[derive(Debug)]
    pub(super) struct Mutex<T>(loom::sync::Mutex<T>);

    pub(super) struct MutexGuard<'a, T>(Option<loom::sync::MutexGuard<'a, T>>);

    impl<T> std::ops::Deref for MutexGuard<'_, T> {
        type Target = T;
        fn deref(&self) -> &T {
            self.0.as_ref().unwrap()
        }
    }

    impl<T> std::ops::DerefMut for MutexGuard<'_, T> {
        fn deref_mut(&mut self) -> &mut T {
            self.0.as_mut().unwrap()
        }
    }

    impl<T> Drop for MutexGuard<'_, T> {
        fn drop(&mut self) {}
    }

    impl<T> Mutex<T> {
        pub(super) fn new(val: T) -> Self {
            Self(loom::sync::Mutex::new(val))
        }

        pub(super) fn lock(&self) -> MutexGuard<'_, T> {
            MutexGuard(Some(self.0.lock().unwrap()))
        }
    }

    pub(super) struct Condvar(loom::sync::Condvar);

    impl Condvar {
        pub(super) fn new() -> Self {
            Self(loom::sync::Condvar::new())
        }

        pub(super) fn notify_all(&self) {
            self.0.notify_all();
        }

        pub(super) fn wait<T>(&self, guard: &mut MutexGuard<'_, T>) {
            let inner = guard.0.take().unwrap();
            guard.0 = Some(self.0.wait(inner).unwrap());
        }

        pub(super) fn wait_while<T>(
            &self,
            guard: &mut MutexGuard<'_, T>,
            mut pred: impl FnMut(&mut T) -> bool,
        ) {
            while pred(&mut *guard) {
                self.wait(guard);
            }
        }

        pub(super) fn wait_for<T>(&self, guard: &mut MutexGuard<'_, T>, _timeout: Duration) {
            self.wait(guard);
        }

        pub(super) fn wait_until_timed_out<T>(
            &self,
            guard: &mut MutexGuard<'_, T>,
            deadline: Instant,
        ) -> bool {
            if Instant::now() >= deadline {
                return true;
            }
            self.wait(guard);
            false
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase {
    Idle,
    Admitted,
    InRun,
    InExit,
    EffectsSettled,
    Completing,
    Stopped,
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum ParkExit {
    Woken,
    Deadline,
    Closed,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct StoppedCpu {
    pub(crate) id: usize,
    pub(crate) used_completion_permit: bool,
}

struct State {
    #[cfg(test)]
    indefinitely_parked: u8,
    closed: bool,
    finishing: bool,
    killed: bool,
    aborted: bool,
    tombstoned: bool,
    all_settled: bool,
    finished_frozen: bool,
    admitted_mask: u8,
    completion_issued: u8,
    stopped_mask: u8,
    wakes: u8,
    copies: usize,
    workers: Box<[Phase]>,
}

impl State {
    fn running(&self) -> u8 {
        self.workers
            .iter()
            .enumerate()
            .fold(0, |mask, (id, phase)| {
                if *phase == Phase::InRun {
                    mask | (1 << id)
                } else {
                    mask
                }
            })
    }

    fn all_admitted_at_effects_settled(&self) -> bool {
        self.admitted_mask != 0
            && self
                .workers
                .iter()
                .enumerate()
                .filter(|&(id, _)| self.admitted_mask & (1 << id) != 0)
                .all(|(_, &phase)| phase == Phase::EffectsSettled)
    }
}

pub(crate) struct Epoch {
    #[cfg(test)]
    scratch: ScratchReservation,
    state: Mutex<State>,
    changed: Condvar,
}

impl Epoch {
    pub(crate) fn new(count: usize, scratch: &HostSharedMemory) -> Result<Self> {
        if !(2..=8).contains(&count) {
            return Err(new_error!("SMP epoch requires two through eight vCPUs"));
        }
        #[cfg(not(test))]
        let _ = scratch;
        Ok(Self {
            #[cfg(test)]
            scratch: scratch.scratch_reservation(),
            state: Mutex::new(State {
                #[cfg(test)]
                indefinitely_parked: 0,
                closed: false,
                finishing: false,
                killed: false,
                aborted: false,
                tombstoned: false,
                all_settled: false,
                finished_frozen: false,
                admitted_mask: 0,
                completion_issued: 0,
                stopped_mask: 0,
                wakes: 0,
                copies: 0,
                workers: vec![Phase::Idle; count].into_boxed_slice(),
            }),
            changed: Condvar::new(),
        })
    }

    /// The permit owns the worker's lease until the final exit handler returns.
    pub(crate) fn admit<L>(&self, id: usize, lease: L) -> Result<Worker<'_, L>> {
        let mut state = self.state.lock();
        if state.closed
            || state.tombstoned
            || state.aborted
            || state.workers.get(id) != Some(&Phase::Idle)
        {
            return Err(new_error!("vCPU {id} cannot enter this epoch"));
        }
        state.workers[id] = Phase::Admitted;
        state.admitted_mask |= 1 << id;
        Ok(Worker {
            lease,
            admission: Admission { epoch: self, id },
        })
    }

    /// Arm a per-worker abort guard that wakes all barrier waiters if dropped early.
    #[cfg_attr(not(any(test, all(kvm, target_arch = "x86_64"))), allow(dead_code))]
    pub(crate) fn arm_abort_guard(&self) -> AbortGuard<'_> {
        AbortGuard {
            epoch: self,
            armed: true,
        }
    }

    /// Mark this epoch aborted, clearing `finishing` and waking all waiters.
    #[cfg_attr(not(any(test, all(kvm, target_arch = "x86_64"))), allow(dead_code))]
    pub(crate) fn abort(&self) {
        let mut state = self.state.lock();
        if !state.finished_frozen {
            state.aborted = true;
            state.closed = true;
            state.finishing = false;
            self.changed.notify_all();
        }
    }

    /// Permanently tombstone a retired source epoch incarnation on move commit.
    #[cfg_attr(not(any(test, all(kvm, target_arch = "x86_64"))), allow(dead_code))]
    pub(crate) fn close_tombstone(&self) {
        let mut state = self.state.lock();
        state.tombstoned = true;
        state.closed = true;
        state.finishing = false;
        self.changed.notify_all();
    }

    #[cfg(test)]
    pub(crate) fn tombstoned(&self) -> bool {
        self.state.lock().tombstoned
    }

    #[cfg_attr(not(all(kvm, target_arch = "x86_64")), allow(dead_code))]
    pub(crate) fn is_closed(&self) -> bool {
        self.state.lock().closed
    }

    /// Close admission before selecting targets. Forbidden while `finishing` is
    /// still active prior to `AllEffectsSettled` unless killed or aborted.
    #[cfg(test)]
    pub(crate) fn close(&self) -> u8 {
        let mut state = self.state.lock();
        debug_assert!(
            !state.finishing || state.killed || state.aborted,
            "Epoch::close is forbidden during Finishing before AllEffectsSettled"
        );
        state.finishing = false;
        state.closed = true;
        self.changed.notify_all();
        state.running()
    }

    /// Checked close that refuses to clear `finishing` prior to `AllEffectsSettled`.
    #[cfg(test)]
    pub(crate) fn close_checked(&self) -> Result<u8> {
        let mut state = self.state.lock();
        if state.finishing && !state.killed && !state.aborted {
            return Err(new_error!(
                "cannot close or drain SMP epoch before AllEffectsSettled"
            ));
        }
        state.finishing = false;
        state.closed = true;
        self.changed.notify_all();
        Ok(state.running())
    }

    #[cfg_attr(not(any(test, all(kvm, target_arch = "x86_64"))), allow(dead_code))]
    pub(crate) fn kill_active(&self) -> bool {
        let mut state = self.state.lock();
        if state.tombstoned
            || state.killed
            || state.finished_frozen
            || (state.closed && !state.finishing && !state.all_settled)
        {
            return false;
        }
        state.closed = true;
        state.finishing = false;
        state.killed = true;
        self.changed.notify_all();
        true
    }

    #[cfg_attr(not(any(test, all(kvm, target_arch = "x86_64"))), allow(dead_code))]
    pub(crate) fn killed(&self) -> bool {
        self.state.lock().killed
    }

    #[cfg_attr(not(all(kvm, target_arch = "x86_64")), allow(dead_code))]
    pub(crate) fn aborted(&self) -> bool {
        self.state.lock().aborted
    }

    /// Remember a wake that races an AP's park. Allowed while `finishing == true`
    /// until `AllEffectsSettled` clears `finishing`.
    pub(crate) fn wake(&self, id: usize) -> Result<()> {
        let mut state = self.state.lock();
        if state.tombstoned
            || state.killed
            || state.aborted
            || (state.closed && !state.finishing)
            || id == 0
            || state.workers.get(id).is_none()
        {
            return Err(new_error!("cannot wake vCPU {id}"));
        }
        state.wakes |= 1 << id;
        self.changed.notify_all();
        Ok(())
    }

    /// Retry a nonblocking, vCPU-targeted kick until all runs exit or time expires.
    /// Exit handlers may still own leases when this returns.
    pub(crate) fn cancel_runs(
        &self,
        deadline: Instant,
        kick: impl FnMut(u8) -> Result<()>,
    ) -> Result<()> {
        self.abort_or_close_for_cancel();
        self.stop_runs(deadline, kick)
    }

    fn abort_or_close_for_cancel(&self) {
        let mut state = self.state.lock();
        if state.finishing && !state.killed {
            state.aborted = true;
        }
        state.finishing = false;
        state.closed = true;
        self.changed.notify_all();
    }

    /// Transition `Active -> Finishing` (`closed = true, finishing = true`),
    /// preventing normal re-entry while keeping `finishing == true` until
    /// `AllEffectsSettled` so admitted exit effects can settle.
    #[cfg_attr(not(any(test, all(kvm, target_arch = "x86_64"))), allow(dead_code))]
    pub(crate) fn finish_runs(
        &self,
        deadline: Instant,
        kick: impl FnMut(u8) -> Result<()>,
    ) -> Result<()> {
        {
            let mut state = self.state.lock();
            if state.killed {
                return Err(crate::HyperlightError::ExecutionCanceledByHost());
            }
            if state.tombstoned || state.aborted {
                return Err(new_error!(
                    "SMP epoch cannot finish after abort or tombstone"
                ));
            }
            if !state.closed {
                state.closed = true;
                state.finishing = true;
                self.changed.notify_all();
            }
        }
        self.stop_runs(deadline, kick)?;
        if self.killed() {
            return Err(crate::HyperlightError::ExecutionCanceledByHost());
        }
        Ok(())
    }

    fn stop_runs(&self, deadline: Instant, mut kick: impl FnMut(u8) -> Result<()>) -> Result<()> {
        let mut running = self.state.lock().running();
        while running != 0 {
            if Instant::now() >= deadline {
                return Err(new_error!(
                    "SMP cancellation timed out with running mask {running:#x}"
                ));
            }

            kick(running)?;
            let mut state = self.state.lock();
            if state.running() == running {
                self.changed.wait_for(
                    &mut state,
                    deadline
                        .saturating_duration_since(Instant::now())
                        .min(Duration::from_millis(1)),
                );
            }
            running = state.running();
        }
        Ok(())
    }

    /// Stop new entries before kicking peers. Each caller operates only on its
    /// own queue. No coordinator lock is held while copying queue bytes.
    pub(crate) fn pause_for_copy(
        &self,
        deadline: Instant,
        mut kick: impl FnMut(u8) -> Result<()>,
    ) -> Result<CopyPermit<'_>> {
        let mut state = self.state.lock();
        if state.tombstoned || state.killed || state.aborted || (state.closed && !state.finishing) {
            return Err(new_error!("SMP epoch is closed"));
        }
        state.copies += 1;
        drop(state);
        let permit = CopyPermit(self);
        loop {
            let state = self.state.lock();
            if state.tombstoned
                || state.killed
                || state.aborted
                || (state.closed && !state.finishing)
            {
                return Err(new_error!("SMP epoch closed during queue rendezvous"));
            }
            if Instant::now() >= deadline {
                return Err(new_error!("SMP queue rendezvous timed out"));
            }
            let running = state.running();
            if running == 0 {
                return Ok(permit);
            }
            drop(state);
            kick(running)?;
            let mut state = self.state.lock();
            if (!state.closed || state.finishing)
                && !state.killed
                && !state.aborted
                && !state.tombstoned
                && state.running() == running
            {
                self.changed.wait_for(
                    &mut state,
                    deadline
                        .saturating_duration_since(Instant::now())
                        .min(Duration::from_millis(1)),
                );
            }
        }
    }

    /// Return the original mapping's reservation only after every worker
    /// is idle. Forbidden while `finishing == true` prior to `AllEffectsSettled`.
    #[cfg(test)]
    pub(crate) fn drain(&self) -> Result<ScratchLeaseToken> {
        self.close_checked()?;
        self.wait_idle();
        Ok(self.scratch.acquire()?)
    }

    /// Verify `AllStopped -> Frozen`: every admitted vCPU produced a `Stopped`
    /// receipt, all workers joined, zero copies remain, and no kill/abort occurred.
    /// Returns the preserved `wakes` bitmask independently of LAPIC `IRR`.
    #[cfg_attr(not(any(test, all(kvm, target_arch = "x86_64"))), allow(dead_code))]
    pub(crate) fn verify_all_stopped(&self) -> Result<u8> {
        let mut state = self.state.lock();
        if state.killed {
            return Err(crate::HyperlightError::ExecutionCanceledByHost());
        }
        if state.tombstoned
            || state.aborted
            || !state.closed
            || state.finishing
            || !state.all_settled
            || state.copies != 0
            || state.admitted_mask == 0
            || state.stopped_mask != state.admitted_mask
            || state.workers.iter().any(|&p| p != Phase::Idle)
        {
            return Err(new_error!(
                "SMP epoch did not reach Frozen with Stopped receipts for all admitted vCPUs"
            ));
        }
        state.finished_frozen = true;
        Ok(state.wakes)
    }

    #[cfg(all(test, not(loom)))]
    pub(crate) fn wait_for_parked_aps(&self, mask: u8, until: Instant) -> Result<()> {
        let mut state = self.state.lock();
        while !state.closed && state.indefinitely_parked & mask != mask {
            if self.changed.wait_until_timed_out(&mut state, until) {
                return Err(new_error!("timed out waiting for parked APs"));
            }
        }
        if state.closed {
            return Err(crate::HyperlightError::ExecutionCanceledByHost());
        }
        Ok(())
    }

    pub(crate) fn wait_idle(&self) -> u8 {
        let mut state = self.state.lock();
        self.changed.wait_while(&mut state, |s| {
            s.copies != 0 || s.workers.iter().any(|p| *p != Phase::Idle)
        });
        state.wakes
    }

    /// Hold the idle state across reversible move preflight.
    #[cfg_attr(not(any(test, all(kvm, target_arch = "x86_64"))), allow(dead_code))]
    pub(crate) fn freeze_idle(&self) -> Result<impl Drop + '_> {
        let state = self.state.lock();
        if state.tombstoned
            || state.killed
            || state.aborted
            || state.copies != 0
            || state.workers.iter().any(|&p| p != Phase::Idle)
        {
            return Err(new_error!("move requires a healthy joined epoch"));
        }
        Ok(state)
    }
}

/// RAII worker guard that aborts barriers on early error return or panic.
pub(crate) struct AbortGuard<'a> {
    epoch: &'a Epoch,
    armed: bool,
}

impl AbortGuard<'_> {
    #[cfg_attr(not(any(test, all(kvm, target_arch = "x86_64"))), allow(dead_code))]
    pub(crate) fn disarm(mut self) {
        self.armed = false;
    }
}

impl Drop for AbortGuard<'_> {
    fn drop(&mut self) {
        if self.armed {
            self.epoch.abort();
        }
    }
}

pub(crate) struct CopyPermit<'a>(&'a Epoch);
impl Drop for CopyPermit<'_> {
    fn drop(&mut self) {
        let mut state = self.0.state.lock();
        state.copies -= 1;
        self.0.changed.notify_all();
    }
}

struct Admission<'a> {
    epoch: &'a Epoch,
    id: usize,
}

pub(crate) struct Worker<'a, L> {
    // Rust drops fields in declaration order. Release resources before publishing Idle.
    lease: L,
    admission: Admission<'a>,
}

/// Worker handle after passing the partition-wide `AllEffectsSettled` barrier.
pub(crate) struct SettledWorker<'a, L> {
    worker: Worker<'a, L>,
    used_permit: bool,
}

struct Cycle<'a>(&'a Admission<'a>);

impl Drop for Cycle<'_> {
    fn drop(&mut self) {
        let mut state = self.0.epoch.state.lock();
        if std::thread::panicking() {
            state.closed = true;
            state.finishing = false;
            state.aborted = true;
        }
        state.workers[self.0.id] = Phase::Admitted;
        self.0.epoch.changed.notify_all();
    }
}

struct Completing<'a> {
    admission: &'a Admission<'a>,
    completed: bool,
}

impl Drop for Completing<'_> {
    fn drop(&mut self) {
        let mut state = self.admission.epoch.state.lock();
        if self.completed && !std::thread::panicking() {
            state.workers[self.admission.id] = Phase::EffectsSettled;
        } else {
            state.aborted = true;
            state.closed = true;
            state.finishing = false;
            state.workers[self.admission.id] = Phase::Admitted;
        }
        self.admission.epoch.changed.notify_all();
    }
}

impl<'a, L> Worker<'a, L> {
    #[cfg_attr(not(all(kvm, target_arch = "x86_64")), allow(dead_code))]
    pub(crate) fn check_cpu(&self, epoch: &Epoch, id: usize) -> Result<()> {
        if self.admission.id != id || !std::ptr::eq(epoch, self.admission.epoch) {
            return Err(new_error!("worker does not own this vCPU"));
        }
        Ok(())
    }

    /// Wait after a park exit. Closing admission takes precedence over an unclaimed wake bit.
    pub(crate) fn wait_parked(&self, deadline: Option<Instant>) -> Result<ParkExit> {
        let Admission { epoch, id } = self.admission;
        let mut state = epoch.state.lock();
        if id == 0 || state.workers[id] != Phase::Admitted {
            return Err(new_error!("vCPU {id} cannot park"));
        }
        #[cfg(test)]
        if deadline.is_none() {
            state.indefinitely_parked |= 1 << id;
            epoch.changed.notify_all();
        }
        while !state.closed && state.wakes & (1 << id) == 0 {
            if let Some(deadline) = deadline {
                if epoch.changed.wait_until_timed_out(&mut state, deadline) {
                    break;
                }
            } else {
                epoch.changed.wait(&mut state);
            }
        }
        #[cfg(test)]
        {
            state.indefinitely_parked &= !(1 << id);
        }
        if state.closed {
            Ok(ParkExit::Closed)
        } else if state.wakes & (1 << id) != 0 {
            state.wakes &= !(1 << id);
            Ok(ParkExit::Woken)
        } else {
            Ok(ParkExit::Deadline)
        }
    }

    /// Publish InRun before entry. The backend must keep kicking a selected
    /// target until it leaves InRun, including the interval before the ioctl.
    pub(crate) fn cycle<T, R>(
        &mut self,
        enter: impl FnOnce() -> T,
        exit: impl FnOnce(T, &mut L) -> R,
    ) -> Result<R> {
        let Admission { epoch, id } = self.admission;
        let mut state = epoch.state.lock();
        epoch
            .changed
            .wait_while(&mut state, |s| !s.closed && s.copies != 0);
        if state.closed {
            return Err(crate::HyperlightError::ExecutionCanceledByHost());
        }
        if state.workers[id] != Phase::Admitted {
            return Err(new_error!("vCPU {id} is not admitted for entry"));
        }
        state.workers[id] = Phase::InRun;
        drop(state);
        let _cycle = Cycle(&self.admission);
        let result = enter();
        epoch.state.lock().workers[id] = Phase::InExit;
        epoch.changed.notify_all();
        Ok(exit(result, &mut self.lease))
    }

    /// Transition `Finishing -> EffectsSettled(cpu)` and block until the
    /// partition-wide `AllEffectsSettled` fence holds across all admitted vCPUs.
    #[cfg_attr(not(any(test, all(kvm, target_arch = "x86_64"))), allow(dead_code))]
    pub(crate) fn settle_effects(
        self,
        mut fence_non_kill: impl FnMut(),
    ) -> Result<SettledWorker<'a, L>> {
        let Admission { epoch, id } = self.admission;
        let mut state = epoch.state.lock();
        if state.killed {
            return Err(crate::HyperlightError::ExecutionCanceledByHost());
        }
        if state.tombstoned || state.aborted {
            return Err(new_error!("SMP epoch aborted before EffectsSettled"));
        }
        if !state.closed
            || (!state.finishing && !state.all_settled)
            || state.workers[id] != Phase::Admitted
        {
            return Err(new_error!("vCPU {id} cannot enter EffectsSettled"));
        }
        state.workers[id] = Phase::EffectsSettled;
        epoch.changed.notify_all();

        while !state.all_settled {
            if state.killed {
                return Err(crate::HyperlightError::ExecutionCanceledByHost());
            }
            if state.tombstoned || state.aborted || !state.finishing {
                return Err(new_error!("SMP epoch aborted during AllEffectsSettled"));
            }
            if state.copies == 0 && state.all_admitted_at_effects_settled() {
                fence_non_kill();
                state.finishing = false;
                state.all_settled = true;
                epoch.changed.notify_all();
                break;
            }
            epoch.changed.wait(&mut state);
        }
        Ok(SettledWorker {
            worker: self,
            used_permit: false,
        })
    }
}

impl<'a, L> SettledWorker<'a, L> {
    /// Consume this worker's single-use post-`AllEffectsSettled` completion permit.
    /// Holds no `Epoch` lock while `f` executes.
    #[cfg_attr(not(any(test, all(kvm, target_arch = "x86_64"))), allow(dead_code))]
    pub(crate) fn complete_once<R>(&mut self, f: impl FnOnce(&mut L) -> Result<R>) -> Result<R> {
        let Admission { epoch, id } = self.worker.admission;
        {
            let mut state = epoch.state.lock();
            if state.killed {
                return Err(crate::HyperlightError::ExecutionCanceledByHost());
            }
            if state.tombstoned
                || state.aborted
                || !state.closed
                || state.finishing
                || !state.all_settled
                || state.copies != 0
                || state.workers[id] != Phase::EffectsSettled
                || state.completion_issued & (1 << id) != 0
            {
                return Err(new_error!(
                    "vCPU {id} cannot consume a post-AllEffectsSettled completion permit"
                ));
            }
            state.completion_issued |= 1 << id;
            state.workers[id] = Phase::Completing;
        }
        let mut guard = Completing {
            admission: &self.worker.admission,
            completed: false,
        };
        let out = f(&mut self.worker.lease)?;
        guard.completed = true;
        drop(guard);
        self.used_permit = true;
        Ok(out)
    }

    /// Record `Stopped(cpu)` after optional completion retirement and release the worker lease.
    #[cfg_attr(not(any(test, all(kvm, target_arch = "x86_64"))), allow(dead_code))]
    pub(crate) fn mark_stopped(self) -> Result<StoppedCpu> {
        let Self {
            worker,
            used_permit,
        } = self;
        let Admission { epoch, id } = worker.admission;
        {
            let mut state = epoch.state.lock();
            if state.killed {
                return Err(crate::HyperlightError::ExecutionCanceledByHost());
            }
            if state.tombstoned
                || state.aborted
                || !state.closed
                || state.finishing
                || !state.all_settled
                || state.copies != 0
                || state.workers[id] != Phase::EffectsSettled
            {
                return Err(new_error!("vCPU {id} cannot transition to Stopped"));
            }
            state.workers[id] = Phase::Stopped;
            state.stopped_mask |= 1 << id;
            epoch.changed.notify_all();
        }
        drop(worker);
        Ok(StoppedCpu {
            id,
            used_completion_permit: used_permit,
        })
    }
}

impl Drop for Admission<'_> {
    fn drop(&mut self) {
        let mut state = self.epoch.state.lock();
        state.workers[self.id] = Phase::Idle;
        self.epoch.changed.notify_all();
    }
}

/// Backend vCPU kick channel bound to one SMP partition incarnation.
#[cfg_attr(not(all(kvm, target_arch = "x86_64")), allow(dead_code))]
pub(crate) trait EpochKicker: Send + Sync {
    fn send_kick(&self, mask: u8) -> Result<()>;
    fn tombstone_kicks(&self);
    #[cfg(all(test, not(loom)))]
    fn has_target(&self, _id: usize) -> bool {
        false
    }
}

#[derive(Clone)]
enum InterruptSlot {
    Idle,
    Preparing {
        op_id: u64,
    },
    Staging {
        op_id: u64,
        source_epoch: std::sync::Weak<Epoch>,
        source_kicks: std::sync::Weak<dyn EpochKicker>,
    },
    Replacing {
        op_id: u64,
    },
    DestinationBarrier {
        op_id: u64,
        dest_epoch: std::sync::Weak<Epoch>,
        dest_kicks: std::sync::Weak<dyn EpochKicker>,
    },
    Active {
        op_id: u64,
        epoch: std::sync::Weak<Epoch>,
        kicks: std::sync::Weak<dyn EpochKicker>,
    },
    Cancelled {
        op_id: u64,
    },
    Dropped,
}

impl std::fmt::Debug for InterruptSlot {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Idle => f.write_str("Idle"),
            Self::Preparing { op_id } => f.debug_struct("Preparing").field("op_id", op_id).finish(),
            Self::Staging { op_id, .. } => f.debug_struct("Staging").field("op_id", op_id).finish(),
            Self::Replacing { op_id } => f.debug_struct("Replacing").field("op_id", op_id).finish(),
            Self::DestinationBarrier { op_id, .. } => f
                .debug_struct("DestinationBarrier")
                .field("op_id", op_id)
                .finish(),
            Self::Active { op_id, .. } => f.debug_struct("Active").field("op_id", op_id).finish(),
            Self::Cancelled { op_id } => f.debug_struct("Cancelled").field("op_id", op_id).finish(),
            Self::Dropped => f.write_str("Dropped"),
        }
    }
}

/// Persistent caller-facing interrupt handle across calls and 1-to-1 live moves.
#[cfg_attr(not(all(kvm, target_arch = "x86_64")), allow(dead_code))]
#[derive(Debug)]
pub(crate) struct SmpInterrupt {
    state: crate::hypervisor::InterruptHandleStateMachine,
    next_op: AtomicU64,
    slot: Mutex<InterruptSlot>,
}

struct OperationScope<'a> {
    interrupt: &'a SmpInterrupt,
    op_id: u64,
}

impl Drop for OperationScope<'_> {
    fn drop(&mut self) {
        let mut slot = self.interrupt.slot.lock();
        if !matches!(*slot, InterruptSlot::Dropped) && slot_op_id(&slot) == Some(self.op_id) {
            *slot = InterruptSlot::Idle;
        }
    }
}

fn slot_op_id(slot: &InterruptSlot) -> Option<u64> {
    match *slot {
        InterruptSlot::Preparing { op_id }
        | InterruptSlot::Staging { op_id, .. }
        | InterruptSlot::Replacing { op_id }
        | InterruptSlot::DestinationBarrier { op_id, .. }
        | InterruptSlot::Active { op_id, .. }
        | InterruptSlot::Cancelled { op_id } => Some(op_id),
        InterruptSlot::Idle | InterruptSlot::Dropped => None,
    }
}

#[cfg_attr(not(all(kvm, target_arch = "x86_64")), allow(dead_code))]
impl SmpInterrupt {
    pub(crate) fn new() -> Self {
        Self {
            state: crate::hypervisor::InterruptHandleStateMachine::new(),
            next_op: AtomicU64::new(1),
            slot: Mutex::new(InterruptSlot::Idle),
        }
    }

    #[cfg(test)]
    pub(crate) fn is_idle(&self) -> bool {
        matches!(*self.slot.lock(), InterruptSlot::Idle)
    }

    #[cfg(all(test, not(loom)))]
    pub(crate) fn active_kicks(&self) -> Option<std::sync::Arc<dyn EpochKicker>> {
        match &*self.slot.lock() {
            InterruptSlot::Active { kicks, .. } => kicks.upgrade(),
            _ => None,
        }
    }

    pub(crate) fn mark_dropped(&self) {
        *self.slot.lock() = InterruptSlot::Dropped;
    }

    /// Execute one bounded call or boot operation (`Idle -> Preparing(op_id) -> ... -> Idle`).
    pub(crate) fn operation<T>(&self, f: impl FnOnce(u64) -> Result<T>) -> Result<T> {
        let op_id = self.next_op.fetch_add(1, AtomicOrdering::Relaxed);
        {
            let mut slot = self.slot.lock();
            if !matches!(*slot, InterruptSlot::Idle) {
                return Err(new_error!("SMP interrupt route is busy"));
            }
            *slot = InterruptSlot::Preparing { op_id };
        }
        let _scope = OperationScope {
            interrupt: self,
            op_id,
        };
        let result = f(op_id);
        let cancelled = matches!(
            *self.slot.lock(),
            InterruptSlot::Cancelled { op_id: id } if id == op_id
        );
        if cancelled {
            return Err(crate::HyperlightError::ExecutionCanceledByHost());
        }
        result
    }

    /// Execute a pause, resume, or live-move operation, invoking `quarantine_on_cancel`
    /// whenever an accepted `kill()` aborts the operation.
    pub(crate) fn move_operation<S, T>(
        &self,
        owner: &mut S,
        quarantine_on_cancel: impl FnOnce(&mut S),
        f: impl FnOnce(&mut S, u64) -> Result<T>,
    ) -> Result<T> {
        let result = self.operation(|op_id| f(owner, op_id));
        if matches!(
            result,
            Err(crate::HyperlightError::ExecutionCanceledByHost())
        ) {
            quarantine_on_cancel(owner);
        }
        result
    }

    /// Transition `Preparing(op_id) -> Staging(op_id, source_weak)`.
    pub(crate) fn begin_staging(
        &self,
        op_id: u64,
        source_epoch: std::sync::Weak<Epoch>,
        source_kicks: std::sync::Weak<dyn EpochKicker>,
    ) -> Result<()> {
        let mut slot = self.slot.lock();
        match *slot {
            InterruptSlot::Cancelled { op_id: id } if id == op_id => {
                Err(crate::HyperlightError::ExecutionCanceledByHost())
            }
            InterruptSlot::Preparing { op_id: id } if id == op_id => {
                *slot = InterruptSlot::Staging {
                    op_id,
                    source_epoch,
                    source_kicks,
                };
                Ok(())
            }
            _ => Err(new_error!("SMP move is not in Preparing state")),
        }
    }

    /// Transition `Staging(op_id) -> Replacing(op_id)` and tombstone only the
    /// retired source `(Epoch, Kicks)` incarnation.
    pub(crate) fn commit_replacing(
        &self,
        op_id: u64,
        source_epoch: Option<&Epoch>,
        source_kicks: Option<&dyn EpochKicker>,
    ) -> Result<()> {
        {
            let mut slot = self.slot.lock();
            match *slot {
                InterruptSlot::Cancelled { op_id: id } if id == op_id => {
                    return Err(crate::HyperlightError::ExecutionCanceledByHost());
                }
                InterruptSlot::Staging { op_id: id, .. }
                | InterruptSlot::Preparing { op_id: id }
                    if id == op_id =>
                {
                    *slot = InterruptSlot::Replacing { op_id };
                }
                _ => return Err(new_error!("SMP move is not in Staging state")),
            }
        }
        if let Some(epoch) = source_epoch {
            epoch.close_tombstone();
        }
        if let Some(kicks) = source_kicks {
            kicks.tombstone_kicks();
        }
        Ok(())
    }

    /// Optionally enter `DestinationBarrier(op_id)` before releasing caller input.
    pub(crate) fn enter_destination_barrier(
        &self,
        op_id: u64,
        dest_epoch: std::sync::Weak<Epoch>,
        dest_kicks: std::sync::Weak<dyn EpochKicker>,
    ) -> Result<()> {
        let mut slot = self.slot.lock();
        match *slot {
            InterruptSlot::Cancelled { op_id: id } if id == op_id => {
                Err(crate::HyperlightError::ExecutionCanceledByHost())
            }
            InterruptSlot::Replacing { op_id: id } if id == op_id => {
                *slot = InterruptSlot::DestinationBarrier {
                    op_id,
                    dest_epoch,
                    dest_kicks,
                };
                Ok(())
            }
            _ => Err(new_error!("SMP move is not in Replacing state")),
        }
    }

    /// Verify no latched `kill()` arrived across `Preparing`/`Staging`/`Replacing`/`DestinationBarrier`.
    /// Must be checked strictly before `write_bsp_call` or returning `DestinationOnly` to `Idle`.
    pub(crate) fn check_not_cancelled(&self, op_id: u64) -> Result<()> {
        let slot = self.slot.lock();
        match *slot {
            InterruptSlot::Cancelled { op_id: id } if id == op_id => {
                Err(crate::HyperlightError::ExecutionCanceledByHost())
            }
            _ if slot_op_id(&slot) == Some(op_id) => Ok(()),
            _ => Err(new_error!("SMP operation lost ownership of InterruptSlot")),
        }
    }

    /// Transition `Preparing | Replacing | DestinationBarrier -> Active(dest_epoch, dest_kicks)`.
    pub(crate) fn activate(
        &self,
        op_id: u64,
        epoch: std::sync::Weak<Epoch>,
        kicks: std::sync::Weak<dyn EpochKicker>,
    ) -> Result<()> {
        let mut slot = self.slot.lock();
        match *slot {
            InterruptSlot::Cancelled { op_id: id } if id == op_id => {
                Err(crate::HyperlightError::ExecutionCanceledByHost())
            }
            InterruptSlot::Preparing { op_id: id }
            | InterruptSlot::Replacing { op_id: id }
            | InterruptSlot::DestinationBarrier { op_id: id, .. }
                if id == op_id =>
            {
                *slot = InterruptSlot::Active {
                    op_id,
                    epoch,
                    kicks,
                };
                Ok(())
            }
            _ => Err(new_error!("SMP operation cannot enter Active")),
        }
    }
}

impl crate::hypervisor::InterruptHandleInternal for SmpInterrupt {
    fn state(&self) -> &crate::hypervisor::InterruptHandleStateMachine {
        &self.state
    }

    fn common_kill(&self) -> bool {
        let active_target = {
            let mut slot = self.slot.lock();
            match &*slot {
                InterruptSlot::Preparing { op_id } | InterruptSlot::Replacing { op_id } => {
                    let op_id = *op_id;
                    *slot = InterruptSlot::Cancelled { op_id };
                    return true;
                }
                InterruptSlot::Staging {
                    op_id,
                    source_epoch,
                    source_kicks,
                } => {
                    let op_id = *op_id;
                    let target = source_epoch
                        .upgrade()
                        .zip(source_kicks.upgrade())
                        .filter(|(epoch, _)| epoch.kill_active());
                    *slot = InterruptSlot::Cancelled { op_id };
                    target
                }
                InterruptSlot::DestinationBarrier {
                    op_id,
                    dest_epoch,
                    dest_kicks,
                } => {
                    let op_id = *op_id;
                    let target = dest_epoch
                        .upgrade()
                        .zip(dest_kicks.upgrade())
                        .filter(|(epoch, _)| epoch.kill_active());
                    *slot = InterruptSlot::Cancelled { op_id };
                    target
                }
                InterruptSlot::Active {
                    op_id,
                    epoch,
                    kicks,
                } => {
                    let (Some(epoch), Some(kicks)) = (epoch.upgrade(), kicks.upgrade()) else {
                        return false;
                    };
                    if !epoch.kill_active() {
                        return false;
                    }
                    let op_id = *op_id;
                    *slot = InterruptSlot::Cancelled { op_id };
                    Some((epoch, kicks))
                }
                InterruptSlot::Idle | InterruptSlot::Cancelled { .. } | InterruptSlot::Dropped => {
                    return false;
                }
            }
        };
        let Some((epoch, kicks)) = active_target else {
            return true;
        };
        match epoch.cancel_runs(Instant::now() + Duration::from_secs(2), |m| {
            kicks.send_kick(m)
        }) {
            Ok(()) => true,
            Err(error) => {
                tracing::error!(%error, "SMP cancellation failed");
                false
            }
        }
    }
}

impl crate::hypervisor::InterruptHandle for SmpInterrupt {
    fn dropped(&self) -> bool {
        matches!(*self.slot.lock(), InterruptSlot::Dropped)
    }
}

#[cfg(all(test, not(loom)))]
mod tests {
    use std::panic::{AssertUnwindSafe, catch_unwind};
    use std::sync::mpsc;
    use std::thread;

    use super::*;
    use crate::mem::shared_mem::ExclusiveSharedMemory;

    #[test]
    fn halt_finishes_admitted_copies_but_kill_revokes_them() {
        let host = ExclusiveSharedMemory::new(page_size::get())
            .unwrap()
            .build()
            .0;
        let epoch = Epoch::new(2, &host).unwrap();
        let mut worker = epoch.admit(1, ()).unwrap();
        let deadline = Instant::now() + Duration::from_secs(2);
        worker
            .cycle(
                || (),
                |(), _| {
                    epoch.finish_runs(deadline, |_| unreachable!()).unwrap();
                    assert!(epoch.admit(0, ()).is_err());
                    drop(epoch.pause_for_copy(deadline, |_| unreachable!()).unwrap());
                    assert!(epoch.kill_active());
                    assert!(epoch.pause_for_copy(deadline, |_| unreachable!()).is_err());
                },
            )
            .unwrap();
        assert!(
            worker
                .cycle(|| panic!("reentered after halt"), |(): (), _| ())
                .is_err()
        );
        drop(worker);
        assert!(epoch.drain().unwrap().guards(&host));
    }

    #[test]
    fn copy_rendezvous_stops_and_reopens_run_entry() {
        let host = ExclusiveSharedMemory::new(page_size::get())
            .unwrap()
            .build()
            .0;
        let epoch = Epoch::new(2, &host).unwrap();
        let mut peer = epoch.admit(1, ()).unwrap();
        let (entered, running) = mpsc::sync_channel(0);
        let (kick, kicked) = mpsc::channel();
        thread::scope(|s| {
            s.spawn(move || {
                peer.cycle(
                    || {
                        entered.send(()).unwrap();
                        kicked.recv().unwrap();
                    },
                    |(), _| (),
                )
                .unwrap();
                peer.cycle(|| (), |(), _| ()).unwrap();
            });
            running.recv().unwrap();
            let deadline = Instant::now() + Duration::from_secs(2);
            assert!(
                epoch
                    .pause_for_copy(Instant::now(), |_| unreachable!())
                    .is_err()
            );
            let hold = epoch
                .pause_for_copy(deadline, |mask| {
                    assert_eq!(mask, 2);
                    let _ = kick.send(());
                    Ok(())
                })
                .unwrap();
            assert_eq!(epoch.state.lock().running(), 0);
            let other = epoch.pause_for_copy(deadline, |_| unreachable!()).unwrap();
            drop(hold);
            assert_eq!(epoch.state.lock().copies, 1);
            drop(other);
        });
        assert!(epoch.drain().unwrap().guards(&host));
    }

    #[test]
    fn park_consumes_a_pending_wake_and_stops_on_close() {
        let host = ExclusiveSharedMemory::new(page_size::get())
            .unwrap()
            .build()
            .0;
        let epoch = Epoch::new(2, &host).unwrap();
        let ap = epoch.admit(1, ()).unwrap();
        assert!(epoch.wake(0).is_err());
        assert!(epoch.wake(2).is_err());
        epoch.wake(1).unwrap();
        assert_eq!(ap.wait_parked(None).unwrap(), ParkExit::Woken);
        assert_eq!(
            ap.wait_parked(Some(Instant::now())).unwrap(),
            ParkExit::Deadline
        );
        assert!(epoch.wait_for_parked_aps(1 << 1, Instant::now()).is_err());
        epoch.close();
        assert_eq!(ap.wait_parked(None).unwrap(), ParkExit::Closed);
        assert!(epoch.wake(1).is_err());
    }

    #[test]
    fn unwind_closes_entry_and_releases_admission() {
        struct PanickingLease;
        impl Drop for PanickingLease {
            fn drop(&mut self) {
                panic!("lease drop");
            }
        }
        let host = ExclusiveSharedMemory::new(page_size::get())
            .unwrap()
            .build()
            .0;
        let epoch = Epoch::new(2, &host).unwrap();
        let mut worker = epoch.admit(0, PanickingLease).unwrap();
        assert!(
            catch_unwind(AssertUnwindSafe(|| {
                worker.cycle(|| (), |(), _| panic!("callback")).unwrap();
            }))
            .is_err()
        );
        assert!(epoch.admit(1, ()).is_err());
        assert!(catch_unwind(AssertUnwindSafe(|| drop(worker))).is_err());
        assert!(epoch.drain().unwrap().guards(&host));
    }

    #[test]
    fn close_covers_admission_run_and_callback() {
        let host = ExclusiveSharedMemory::new(page_size::get())
            .unwrap()
            .build()
            .0;
        let epoch = Epoch::new(4, &host).unwrap();
        let mut admitted = epoch.admit(0, ()).unwrap();
        let mut running = epoch.admit(1, ()).unwrap();
        let (lease, released) = mpsc::channel::<()>();
        let mut callback = epoch.admit(2, lease).unwrap();
        assert!(epoch.admit(2, ()).is_err());
        assert!(epoch.admit(4, ()).is_err());
        let (entered, ready) = mpsc::channel();
        let (kick, kicked) = mpsc::channel();
        let (finish, permitted) = mpsc::channel();
        let (returned, drained) = mpsc::channel();
        thread::scope(|s| {
            let in_run = entered.clone();
            s.spawn(move || {
                running
                    .cycle(
                        || {
                            in_run.send(()).unwrap();
                            kicked.recv().unwrap();
                        },
                        |(), _| (),
                    )
                    .unwrap()
            });
            s.spawn(move || {
                callback
                    .cycle(
                        || (),
                        |(), _| {
                            entered.send(()).unwrap();
                            permitted.recv().unwrap();
                        },
                    )
                    .unwrap();
            });
            ready.recv().unwrap();
            ready.recv().unwrap();
            assert_eq!(epoch.close(), 1 << 1);
            assert!(
                admitted
                    .cycle(|| panic!("closed epoch entered"), |_: (), _| ())
                    .is_err()
            );
            assert!(
                epoch
                    .cancel_runs(Instant::now(), |_| panic!("expired deadline"))
                    .is_err()
            );
            assert!(epoch.admit(3, ()).is_err());
            s.spawn(|| {
                let _reservation = epoch.drain().unwrap();
                returned.send(()).unwrap();
            });
            drop(admitted);
            let mut kick = Some(kick);
            epoch
                .cancel_runs(Instant::now() + Duration::from_secs(5), |mask| {
                    assert_eq!(mask, 1 << 1);
                    if let Some(kick) = kick.take() {
                        kick.send(()).unwrap();
                    }
                    Ok(())
                })
                .unwrap();
            assert!(matches!(drained.try_recv(), Err(mpsc::TryRecvError::Empty)));
            finish.send(()).unwrap();
            drained.recv().unwrap();
            assert!(matches!(
                released.try_recv(),
                Err(mpsc::TryRecvError::Disconnected)
            ));
        });
    }

    #[test]
    fn all_effects_settled_keeps_finishing_until_peer_ipi_and_copies_complete() {
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

        let host = ExclusiveSharedMemory::new(page_size::get())
            .unwrap()
            .build()
            .0;
        let epoch = Epoch::new(2, &host).unwrap();
        let mut bsp = epoch.admit(0, ()).unwrap();
        let mut ap1 = epoch.admit(1, ()).unwrap();
        let non_kill_fenced = AtomicBool::new(false);
        let fence_calls = AtomicUsize::new(0);
        let ap_settled_effect = AtomicBool::new(false);
        let (ap_in_exit_tx, ap_in_exit_rx) = mpsc::sync_channel(0);
        let (release_ap_tx, release_ap_rx) = mpsc::sync_channel(0);

        let epoch_ref = &epoch;
        let non_kill_fenced_ref = &non_kill_fenced;
        let fence_calls_ref = &fence_calls;
        let ap_settled_effect_ref = &ap_settled_effect;
        thread::scope(|s| {
            let bsp_handle = s.spawn(move || {
                let abort = epoch_ref.arm_abort_guard();
                // BSP exits on Halt(108) while AP1 is still inside an admitted InExit callback.
                bsp.cycle(|| (), |(), _| ()).unwrap();
                ap_in_exit_rx.recv().unwrap();
                epoch_ref
                    .finish_runs(Instant::now() + Duration::from_secs(2), |_| unreachable!())
                    .unwrap();
                // Drain/close are forbidden before AllEffectsSettled while finishing == true.
                assert!(epoch_ref.close_checked().is_err());
                assert!(epoch_ref.drain().is_err());

                let mut settled = bsp
                    .settle_effects(|| {
                        non_kill_fenced_ref.store(true, Ordering::Release);
                        fence_calls_ref.fetch_add(1, Ordering::AcqRel);
                    })
                    .unwrap();
                // BSP cannot reach completion permit until AP1 finished its copy + wake!
                assert!(ap_settled_effect_ref.load(Ordering::Acquire));
                assert!(non_kill_fenced_ref.load(Ordering::Acquire));
                settled.complete_once(|_| Ok(())).unwrap();
                // Completion permit is strictly single-use.
                assert!(settled.complete_once(|_| Ok(())).is_err());
                let receipt = settled.mark_stopped().unwrap();
                assert_eq!(
                    receipt,
                    StoppedCpu {
                        id: 0,
                        used_completion_permit: true
                    }
                );
                abort.disarm();
            });

            let ap_handle = s.spawn(move || {
                let abort = epoch_ref.arm_abort_guard();
                ap1.cycle(
                    || (),
                    |(), _| {
                        ap_in_exit_tx.send(()).unwrap();
                        release_ap_rx.recv().unwrap();
                        // Admitted exit obligations (`pause_for_copy` and `epoch.wake`) must
                        // still succeed while `finishing == true` before `AllEffectsSettled`.
                        let copy = epoch_ref
                            .pause_for_copy(
                                Instant::now() + Duration::from_secs(2),
                                |_| unreachable!(),
                            )
                            .unwrap();
                        epoch_ref.wake(1).unwrap();
                        ap_settled_effect_ref.store(true, Ordering::Release);
                        drop(copy);
                    },
                )
                .unwrap();
                let settled = ap1
                    .settle_effects(|| {
                        non_kill_fenced_ref.store(true, Ordering::Release);
                        fence_calls_ref.fetch_add(1, Ordering::AcqRel);
                    })
                    .unwrap();
                let receipt = settled.mark_stopped().unwrap();
                assert_eq!(
                    receipt,
                    StoppedCpu {
                        id: 1,
                        used_completion_permit: false
                    }
                );
                abort.disarm();
            });

            // Let BSP block inside `settle_effects` while AP1 is still in `InExit`.
            thread::sleep(Duration::from_millis(5));
            assert!(!non_kill_fenced.load(Ordering::Acquire));
            release_ap_tx.send(()).unwrap();

            bsp_handle.join().unwrap();
            ap_handle.join().unwrap();
        });

        assert_eq!(fence_calls.load(Ordering::Acquire), 1);
        // Post-AllEffectsSettled wakes and copies are rejected.
        assert!(epoch.wake(1).is_err());
        assert!(
            epoch
                .pause_for_copy(Instant::now() + Duration::from_secs(1), |_| unreachable!())
                .is_err()
        );
        // Preserved `wakes` bit survives independently to `Frozen`.
        assert_eq!(epoch.verify_all_stopped().unwrap(), 1 << 1);
        // Kill after Frozen returns false, and tombstoning permanently seals the epoch.
        assert!(!epoch.kill_active());
        epoch.close_tombstone();
        assert!(epoch.tombstoned());
        assert!(epoch.freeze_idle().is_err());
    }

    #[test]
    fn abort_guard_and_kill_unblock_all_effects_settled_without_deadlock() {
        let host = ExclusiveSharedMemory::new(page_size::get())
            .unwrap()
            .build()
            .0;

        // Case 1: peer worker aborts before reaching `settle_effects`.
        let epoch = Epoch::new(2, &host).unwrap();
        let bsp = epoch.admit(0, ()).unwrap();
        let _ap = epoch.admit(1, ()).unwrap();
        epoch
            .finish_runs(Instant::now() + Duration::from_secs(1), |_| unreachable!())
            .unwrap();
        thread::scope(|s| {
            let waiter = s.spawn(|| bsp.settle_effects(|| {}));
            s.spawn(|| {
                let _abort = epoch.arm_abort_guard();
                // Early return without `disarm()` triggers `epoch.abort()`.
            });
            assert!(waiter.join().unwrap().is_err());
        });
        assert!(epoch.verify_all_stopped().is_err());

        // Case 2: `kill_active()` during `AllEffectsSettled -> Stopped` rejects `verify_all_stopped`.
        let epoch2 = Epoch::new(2, &host).unwrap();
        let bsp2 = epoch2.admit(0, ()).unwrap();
        let ap2 = epoch2.admit(1, ()).unwrap();
        epoch2
            .finish_runs(Instant::now() + Duration::from_secs(1), |_| unreachable!())
            .unwrap();
        thread::scope(|s| {
            let h0 = s.spawn(|| {
                let mut settled = bsp2.settle_effects(|| {}).unwrap();
                settled
                    .complete_once(|_| {
                        assert!(epoch2.kill_active());
                        Ok(())
                    })
                    .unwrap();
                assert!(matches!(
                    settled.mark_stopped(),
                    Err(crate::HyperlightError::ExecutionCanceledByHost())
                ));
            });
            let h1 = s.spawn(|| {
                let settled = ap2.settle_effects(|| {}).unwrap();
                let _ = settled.mark_stopped();
            });
            h0.join().unwrap();
            h1.join().unwrap();
        });
        assert!(matches!(
            epoch2.verify_all_stopped(),
            Err(crate::HyperlightError::ExecutionCanceledByHost())
        ));
    }

    #[test]
    fn persistent_interrupt_latches_kill_across_staging_replacing_and_barrier() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

        use crate::hypervisor::InterruptHandle;

        struct TestKicker {
            kicks: AtomicUsize,
            tombstoned: AtomicBool,
        }
        impl TestKicker {
            fn new() -> Arc<Self> {
                Arc::new(Self {
                    kicks: AtomicUsize::new(0),
                    tombstoned: AtomicBool::new(false),
                })
            }
        }
        impl EpochKicker for TestKicker {
            fn send_kick(&self, _mask: u8) -> Result<()> {
                self.kicks.fetch_add(1, Ordering::AcqRel);
                Ok(())
            }
            fn tombstone_kicks(&self) {
                self.tombstoned.store(true, Ordering::Release);
            }
        }

        let host = ExclusiveSharedMemory::new(page_size::get())
            .unwrap()
            .build()
            .0;
        let handle: Arc<SmpInterrupt> = Arc::new(SmpInterrupt::new());
        let caller_clone: Arc<dyn InterruptHandle> = handle.clone();

        // Phase 1: kill during `Staging` (even when source epoch is already stopped/frozen)
        // must latch cancellation and abort before `Replacing` / `write_bsp_call`.
        let src_epoch = Arc::new(Epoch::new(2, &host).unwrap());
        let src_kicks = TestKicker::new();
        let mut issued_input = false;
        let err = handle
            .operation(|op_id| {
                let dyn_kicks: Arc<dyn EpochKicker> = src_kicks.clone();
                handle.begin_staging(
                    op_id,
                    Arc::downgrade(&src_epoch),
                    Arc::downgrade(&dyn_kicks),
                )?;
                assert!(caller_clone.kill());
                assert!(!caller_clone.kill());
                handle.commit_replacing(op_id, Some(&src_epoch), Some(&*src_kicks))?;
                issued_input = true;
                Ok(())
            })
            .unwrap_err();
        assert!(matches!(
            err,
            crate::HyperlightError::ExecutionCanceledByHost()
        ));
        assert!(!issued_input);
        assert!(!src_epoch.tombstoned());
        assert!(!caller_clone.dropped());
        assert!(handle.is_idle());

        // Phase 2: kill during `Replacing` tombstones source incarnation, aborts before
        // `write_bsp_call`, and leaves the persistent caller handle reusable.
        let src_epoch = Arc::new(Epoch::new(2, &host).unwrap());
        let src_kicks = TestKicker::new();
        let dst_epoch = Arc::new(Epoch::new(2, &host).unwrap());
        let dst_kicks = TestKicker::new();
        let err = handle
            .operation(|op_id| {
                let dyn_src: Arc<dyn EpochKicker> = src_kicks.clone();
                handle.begin_staging(
                    op_id,
                    Arc::downgrade(&src_epoch),
                    Arc::downgrade(&dyn_src),
                )?;
                handle.commit_replacing(op_id, Some(&src_epoch), Some(&*src_kicks))?;
                assert!(src_epoch.tombstoned());
                assert!(src_kicks.tombstoned.load(Ordering::Acquire));

                // Kill arriving while `Slot::Replacing(op_id)` is held is never dropped!
                assert!(caller_clone.kill());
                handle.check_not_cancelled(op_id)?;
                let dyn_dst: Arc<dyn EpochKicker> = dst_kicks.clone();
                handle.activate(op_id, Arc::downgrade(&dst_epoch), Arc::downgrade(&dyn_dst))?;
                issued_input = true;
                Ok(())
            })
            .unwrap_err();
        assert!(matches!(
            err,
            crate::HyperlightError::ExecutionCanceledByHost()
        ));
        assert!(!issued_input);
        assert!(!dst_epoch.tombstoned());
        assert!(!caller_clone.dropped());

        // Phase 3: Clean `Preparing -> Staging -> Replacing -> DestinationBarrier -> Active`
        // preserves the caller's cloned `InterruptHandle` so a later destination `kill()` cancels `dst_epoch`.
        let src_epoch2 = Arc::new(Epoch::new(2, &host).unwrap());
        let src_kicks2 = TestKicker::new();
        let dst_epoch2 = Arc::new(Epoch::new(2, &host).unwrap());
        let dst_kicks2 = TestKicker::new();
        let err = handle
            .operation(|op_id| {
                let dyn_src: Arc<dyn EpochKicker> = src_kicks2.clone();
                let dyn_dst: Arc<dyn EpochKicker> = dst_kicks2.clone();
                handle.begin_staging(
                    op_id,
                    Arc::downgrade(&src_epoch2),
                    Arc::downgrade(&dyn_src),
                )?;
                handle.commit_replacing(op_id, Some(&src_epoch2), Some(&*src_kicks2))?;
                handle.enter_destination_barrier(
                    op_id,
                    Arc::downgrade(&dst_epoch2),
                    Arc::downgrade(&dyn_dst),
                )?;
                handle.check_not_cancelled(op_id)?;
                handle.activate(op_id, Arc::downgrade(&dst_epoch2), Arc::downgrade(&dyn_dst))?;
                assert!(!handle.active_kicks().unwrap().has_target(0));
                issued_input = true;
                // Now cancel the active destination call through the original caller handle!
                assert!(caller_clone.kill());
                assert!(dst_epoch2.killed());
                Ok(())
            })
            .unwrap_err();
        assert!(matches!(
            err,
            crate::HyperlightError::ExecutionCanceledByHost()
        ));
        assert!(issued_input);
        assert!(src_epoch2.tombstoned());
        assert!(!caller_clone.dropped());
        handle.mark_dropped();
        assert!(caller_clone.dropped());
    }

    #[test]
    fn move_operation_quarantines_source_on_kill_but_preserves_on_preflight_refusal() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicBool, Ordering};

        use crate::hypervisor::InterruptHandle;

        struct Kicker(AtomicBool);
        impl EpochKicker for Kicker {
            fn send_kick(&self, _mask: u8) -> Result<()> {
                Ok(())
            }
            fn tombstone_kicks(&self) {
                self.0.store(true, Ordering::Release);
            }
        }

        let host = ExclusiveSharedMemory::new(page_size::get())
            .unwrap()
            .build()
            .0;
        let handle: Arc<SmpInterrupt> = Arc::new(SmpInterrupt::new());
        let caller: Arc<dyn InterruptHandle> = handle.clone();

        struct MockOwner {
            machine: Option<(Arc<Epoch>, Arc<Kicker>)>,
        }
        let quarantine = |owner: &mut MockOwner| {
            if let Some((e, k)) = owner.machine.take() {
                e.close_tombstone();
                k.tombstone_kicks();
            }
        };

        // Non-cancellation preflight refusal leaves source `machine` ready and untombstoned.
        let src_epoch = Arc::new(Epoch::new(2, &host).unwrap());
        let src_kicks = Arc::new(Kicker(AtomicBool::new(false)));
        let mut owner = MockOwner {
            machine: Some((src_epoch.clone(), src_kicks.clone())),
        };
        let err = handle
            .move_operation(&mut owner, quarantine, |o, op_id| {
                let (e, k) = o.machine.as_ref().unwrap();
                let dyn_k: Arc<dyn EpochKicker> = k.clone();
                handle.begin_staging(op_id, Arc::downgrade(e), Arc::downgrade(&dyn_k))?;
                Err::<(), _>(new_error!("preflight eligibility refused"))
            })
            .unwrap_err();
        assert!(err.to_string().contains("preflight"));
        assert!(owner.machine.is_some());
        assert!(!src_epoch.tombstoned());
        assert!(!src_kicks.0.load(Ordering::Acquire));

        // Accepted `kill()` during `Staging` quarantines source `machine` (`None` + tombstoned).
        let err = handle
            .move_operation(&mut owner, quarantine, |o, op_id| {
                let (e, k) = o.machine.as_ref().unwrap();
                let dyn_k: Arc<dyn EpochKicker> = k.clone();
                handle.begin_staging(op_id, Arc::downgrade(e), Arc::downgrade(&dyn_k))?;
                assert!(caller.kill());
                handle.commit_replacing(op_id, Some(e), Some(&**k))?;
                Ok(())
            })
            .unwrap_err();
        assert!(matches!(
            err,
            crate::HyperlightError::ExecutionCanceledByHost()
        ));
        assert!(owner.machine.is_none());
        assert!(src_epoch.tombstoned());
        assert!(src_kicks.0.load(Ordering::Acquire));

        // Accepted `kill()` during `Preparing` also quarantines source `machine`.
        let src_epoch2 = Arc::new(Epoch::new(2, &host).unwrap());
        let src_kicks2 = Arc::new(Kicker(AtomicBool::new(false)));
        let mut owner2 = MockOwner {
            machine: Some((src_epoch2.clone(), src_kicks2.clone())),
        };
        let err = handle
            .move_operation(&mut owner2, quarantine, |o, op_id| {
                assert!(caller.kill());
                let (e, k) = o.machine.as_ref().unwrap();
                let dyn_k: Arc<dyn EpochKicker> = k.clone();
                handle.begin_staging(op_id, Arc::downgrade(e), Arc::downgrade(&dyn_k))?;
                Ok(())
            })
            .unwrap_err();
        assert!(matches!(
            err,
            crate::HyperlightError::ExecutionCanceledByHost()
        ));
        assert!(owner2.machine.is_none());
        assert!(src_epoch2.tombstoned());
        assert!(src_kicks2.0.load(Ordering::Acquire));
    }

    #[test]
    fn exhaustive_two_vcpu_epoch_transition_explorer() {
        #[derive(Clone, Copy)]
        enum Step {
            Admit(usize),
            Cycle(usize),
            StartCopy,
            EndCopy,
            WakeAp,
            ClaimParkAp,
            FinishRuns,
            SettleBoth,
            Complete(usize),
            MarkStopped(usize),
            Kill,
            CloseChecked,
        }

        const STEPS: [Step; 12] = [
            Step::Admit(0),
            Step::Admit(1),
            Step::Cycle(0),
            Step::Cycle(1),
            Step::StartCopy,
            Step::EndCopy,
            Step::WakeAp,
            Step::ClaimParkAp,
            Step::FinishRuns,
            Step::SettleBoth,
            Step::Complete(0),
            Step::MarkStopped(0),
        ];

        let host = ExclusiveSharedMemory::new(page_size::get())
            .unwrap()
            .build()
            .0;
        let deadline = Instant::now() + Duration::from_secs(2);

        // Explore all length-5 action traces over a 2-vCPU Epoch, plus terminal
        // CloseChecked / Kill / Complete(1) / MarkStopped(1) / VerifyAllStopped probes.
        fn run_trace(host: &HostSharedMemory, deadline: Instant, trace: &[Step]) {
            let epoch = Epoch::new(2, host).unwrap();
            let mut workers: [Option<Worker<'_, ()>>; 2] = [None, None];
            let mut settled: [Option<SettledWorker<'_, ()>>; 2] = [None, None];
            let mut copies: Vec<CopyPermit<'_>> = Vec::new();
            let mut expected_unclaimed_wake = false;
            let mut permit_used = [false; 2];

            let check_invariants = |epoch: &Epoch, expected_wake: bool| {
                let s = epoch.state.lock();
                if s.all_settled {
                    assert!(!s.finishing, "all_settled must clear finishing");
                    assert_eq!(s.running(), 0, "no worker may be InRun after all_settled");
                }
                if s.finishing {
                    assert!(s.closed, "finishing implies closed");
                    assert!(!s.all_settled, "finishing and all_settled are disjoint");
                }
                if !s.killed && !s.aborted && !s.tombstoned && expected_wake {
                    assert_ne!(s.wakes & (1 << 1), 0, "unclaimed AP1 wake bit lost");
                }
            };

            for &step in trace {
                match step {
                    Step::Admit(id) => {
                        if workers[id].is_none()
                            && settled[id].is_none()
                            && let Ok(w) = epoch.admit(id, ())
                        {
                            workers[id] = Some(w);
                        }
                    }
                    Step::Cycle(id) => {
                        if (copies.is_empty() || epoch.is_closed())
                            && let Some(w) = workers[id].as_mut()
                        {
                            let _ = w.cycle(|| (), |(), _| ());
                        }
                    }
                    Step::StartCopy => {
                        if let Ok(c) = epoch.pause_for_copy(deadline, |_| Ok(())) {
                            copies.push(c);
                        }
                    }
                    Step::EndCopy => {
                        copies.pop();
                    }
                    Step::WakeAp => {
                        if epoch.wake(1).is_ok() {
                            expected_unclaimed_wake = true;
                        }
                    }
                    Step::ClaimParkAp => {
                        if let Some(w) = workers[1].as_ref()
                            && let Ok(exit) = w.wait_parked(Some(Instant::now()))
                            && exit == ParkExit::Woken
                        {
                            expected_unclaimed_wake = false;
                        }
                    }
                    Step::FinishRuns => {
                        let _ = epoch.finish_runs(deadline, |_| Ok(()));
                    }
                    Step::SettleBoth => {
                        // Settle can only succeed when copies == 0 and all admitted workers participate.
                        let ready = {
                            let s = epoch.state.lock();
                            s.closed
                                && s.finishing
                                && !s.killed
                                && !s.aborted
                                && s.copies == 0
                                && ((s.admitted_mask == 1 && workers[0].is_some())
                                    || (s.admitted_mask == 2 && workers[1].is_some())
                                    || (s.admitted_mask == 3
                                        && workers[0].is_some()
                                        && workers[1].is_some()))
                        };
                        if ready {
                            match (workers[0].take(), workers[1].take()) {
                                (Some(w0), None) => {
                                    settled[0] = Some(w0.settle_effects(|| {}).unwrap());
                                }
                                (None, Some(w1)) => {
                                    settled[1] = Some(w1.settle_effects(|| {}).unwrap());
                                }
                                (Some(w0), Some(w1)) => {
                                    let (s0, s1) = thread::scope(|s| {
                                        let h0 = s.spawn(|| w0.settle_effects(|| {}).unwrap());
                                        let h1 = s.spawn(|| w1.settle_effects(|| {}).unwrap());
                                        (h0.join().unwrap(), h1.join().unwrap())
                                    });
                                    settled[0] = Some(s0);
                                    settled[1] = Some(s1);
                                }
                                (None, None) => {}
                            }
                        }
                    }
                    Step::Complete(id) => {
                        if let Some(sw) = settled[id].as_mut() {
                            let res = sw.complete_once(|_| Ok(()));
                            if permit_used[id] {
                                assert!(res.is_err(), "completion permit must be single-use");
                            } else if res.is_ok() {
                                permit_used[id] = true;
                            }
                        }
                    }
                    Step::MarkStopped(id) => {
                        if let Some(sw) = settled[id].take()
                            && let Ok(receipt) = sw.mark_stopped()
                        {
                            assert_eq!(receipt.id, id);
                            assert_eq!(receipt.used_completion_permit, permit_used[id]);
                        }
                    }
                    Step::Kill => {
                        let _ = epoch.kill_active();
                    }
                    Step::CloseChecked => {
                        let was_finishing = {
                            let s = epoch.state.lock();
                            s.finishing && !s.killed && !s.aborted
                        };
                        let res = epoch.close_checked();
                        if was_finishing {
                            assert!(res.is_err(), "close_checked must fail during Finishing");
                        }
                    }
                }
                check_invariants(&epoch, expected_unclaimed_wake);
            }

            // Probe CloseChecked, second Complete(0), MarkStopped(1), and VerifyAllStopped.
            let was_finishing = {
                let s = epoch.state.lock();
                s.finishing && !s.killed && !s.aborted
            };
            if was_finishing {
                assert!(epoch.close_checked().is_err());
            }
            if let Some(sw0) = settled[0].as_mut()
                && permit_used[0]
            {
                assert!(sw0.complete_once(|_| Ok(())).is_err());
            }
            if let Some(sw0) = settled[0].take() {
                let _ = sw0.mark_stopped();
            }
            if let Some(sw1) = settled[1].take() {
                let _ = sw1.mark_stopped();
            }
            if copies.is_empty() && workers[0].is_none() && workers[1].is_none() {
                if let Ok(wakes) = epoch.verify_all_stopped()
                    && expected_unclaimed_wake
                {
                    assert_eq!(wakes, 1 << 1);
                }
            } else {
                assert!(epoch.verify_all_stopped().is_err());
            }
        }

        // Deterministic stride over length-5 sequences + targeted critical scenarios.
        let mut idx = 0usize;
        let total = STEPS.len().pow(4);
        while idx < total {
            let mut x = idx;
            let mut seq = [Step::Admit(0); 5];
            seq[0] = Step::Admit(0);
            for slot in &mut seq[1..] {
                *slot = STEPS[x % STEPS.len()];
                x /= STEPS.len();
            }
            run_trace(&host, deadline, &seq);
            idx += 7;
        }

        // Explicit full-lifecycle traces covering wake retention, single-use completion, and kill.
        for extra in [
            &[
                Step::Admit(0),
                Step::Admit(1),
                Step::WakeAp,
                Step::FinishRuns,
                Step::CloseChecked,
                Step::SettleBoth,
                Step::Complete(0),
                Step::Complete(0),
                Step::MarkStopped(0),
            ][..],
            &[
                Step::Admit(0),
                Step::Admit(1),
                Step::StartCopy,
                Step::FinishRuns,
                Step::CloseChecked,
                Step::EndCopy,
                Step::SettleBoth,
                Step::Kill,
            ][..],
        ] {
            run_trace(&host, deadline, extra);
        }
    }
}

#[cfg(all(test, loom))]
mod loom_tests {
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    use loom::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use loom::thread;

    use super::*;
    use crate::hypervisor::InterruptHandle;
    use crate::mem::shared_mem::ExclusiveSharedMemory;

    #[test]
    fn halt_copy_and_all_effects_settled() {
        let mut builder = loom::model::Builder::new();
        builder.preemption_bound = Some(2);
        builder.check(|| {
            let host = ExclusiveSharedMemory::new(page_size::get())
                .unwrap()
                .build()
                .0;
            let epoch = Arc::new(Epoch::new(2, &host).unwrap());
            let copy_finished = Arc::new(AtomicBool::new(false));
            let fence_count = Arc::new(AtomicUsize::new(0));
            let ap_ready = Arc::new((loom::sync::Mutex::new(false), loom::sync::Condvar::new()));

            let e0 = epoch.clone();
            let cf0 = copy_finished.clone();
            let fc0 = fence_count.clone();
            let mut bsp = epoch.admit(0, ()).unwrap();

            let e1 = epoch.clone();
            let cf1 = copy_finished.clone();
            let fc1 = fence_count.clone();
            let ap_ready_tx = ap_ready.clone();

            let t_ap = thread::spawn(move || {
                let mut ap1 = e1.admit(1, ()).unwrap();
                {
                    let mut g = ap_ready_tx.0.lock().unwrap();
                    *g = true;
                    ap_ready_tx.1.notify_all();
                }
                let deadline = Instant::now() + Duration::from_secs(5);
                if ap1
                    .cycle(
                        || (),
                        |(), _| {
                            let copy = e1.pause_for_copy(deadline, |_| Ok(())).unwrap();
                            e1.wake(1).unwrap();
                            cf1.store(true, Ordering::Release);
                            drop(copy);
                        },
                    )
                    .is_err()
                {
                    cf1.store(true, Ordering::Release);
                }
                while ap1.wait_parked(None).unwrap() != ParkExit::Closed {}
                let settled = ap1
                    .settle_effects(|| {
                        fc1.fetch_add(1, Ordering::AcqRel);
                    })
                    .unwrap();
                settled.mark_stopped().unwrap();
            });

            {
                let mut g = ap_ready.0.lock().unwrap();
                while !*g {
                    g = ap_ready.1.wait(g).unwrap();
                }
            }
            let deadline = Instant::now() + Duration::from_secs(5);
            let _ = bsp.cycle(|| (), |(), _| ());
            e0.finish_runs(deadline, |_| Ok(())).unwrap();
            let mut settled = bsp
                .settle_effects(|| {
                    fc0.fetch_add(1, Ordering::AcqRel);
                })
                .unwrap();
            assert!(cf0.load(Ordering::Acquire));
            settled.complete_once(|_| Ok(())).unwrap();
            assert!(settled.complete_once(|_| Ok(())).is_err());
            settled.mark_stopped().unwrap();

            t_ap.join().unwrap();
            assert_eq!(fence_count.load(Ordering::Acquire), 1);
            let _ = epoch.verify_all_stopped().unwrap();
        });
    }

    #[test]
    fn park_wake_vs_close_conservation() {
        loom::model(|| {
            let host = ExclusiveSharedMemory::new(page_size::get())
                .unwrap()
                .build()
                .0;
            let epoch = Arc::new(Epoch::new(2, &host).unwrap());
            let ap_ready = Arc::new((loom::sync::Mutex::new(false), loom::sync::Condvar::new()));

            let e_park = epoch.clone();
            let ap_ready_tx = ap_ready.clone();
            let t_ap = thread::spawn(move || {
                let ap1 = e_park.admit(1, ()).unwrap();
                {
                    let mut g = ap_ready_tx.0.lock().unwrap();
                    *g = true;
                    ap_ready_tx.1.notify_all();
                }
                ap1.wait_parked(None).unwrap()
            });

            {
                let mut g = ap_ready.0.lock().unwrap();
                while !*g {
                    g = ap_ready.1.wait(g).unwrap();
                }
            }

            let e_wake = epoch.clone();
            let t_wake = thread::spawn(move || e_wake.wake(1).is_ok());

            let _ = epoch.close();
            let ap_exit = t_ap.join().unwrap();
            let wake_accepted = t_wake.join().unwrap();
            let preserved_wakes = epoch.wait_idle();

            if wake_accepted {
                // Conservation: an accepted wake is EITHER claimed by AP1 (`Woken`)
                // OR retained in `epoch.wakes` when `close()` won the race (`Closed`).
                match ap_exit {
                    ParkExit::Woken => assert_eq!(preserved_wakes & (1 << 1), 0),
                    ParkExit::Closed => assert_ne!(preserved_wakes & (1 << 1), 0),
                    ParkExit::Deadline => unreachable!("unbounded park cannot time out"),
                }
            } else {
                assert_eq!(ap_exit, ParkExit::Closed);
                assert_eq!(preserved_wakes & (1 << 1), 0);
            }
        });
    }

    #[test]
    fn smp_interrupt_kill_latch_across_move() {
        struct LoomKicker(AtomicBool);
        impl EpochKicker for LoomKicker {
            fn send_kick(&self, _mask: u8) -> Result<()> {
                Ok(())
            }
            fn tombstone_kicks(&self) {
                self.0.store(true, Ordering::Release);
            }
        }

        loom::model(|| {
            let host = ExclusiveSharedMemory::new(page_size::get())
                .unwrap()
                .build()
                .0;
            let handle = Arc::new(SmpInterrupt::new());
            let caller: Arc<dyn InterruptHandle> = handle.clone();

            let src_epoch = Arc::new(Epoch::new(2, &host).unwrap());
            let src_kicks = Arc::new(LoomKicker(AtomicBool::new(false)));
            let dst_epoch = Arc::new(Epoch::new(2, &host).unwrap());
            let dst_kicks = Arc::new(LoomKicker(AtomicBool::new(false)));

            let t_kill = thread::spawn(move || caller.kill());

            let quarantined = AtomicBool::new(false);
            let mut owner = ();
            let res = handle.move_operation(
                &mut owner,
                |_| quarantined.store(true, Ordering::Release),
                |_, op_id| {
                    let dyn_src: Arc<dyn EpochKicker> = src_kicks.clone();
                    let dyn_dst: Arc<dyn EpochKicker> = dst_kicks.clone();
                    handle.begin_staging(
                        op_id,
                        Arc::downgrade(&src_epoch),
                        Arc::downgrade(&dyn_src),
                    )?;
                    handle.commit_replacing(op_id, Some(&src_epoch), Some(&*src_kicks))?;
                    handle.check_not_cancelled(op_id)?;
                    handle.activate(op_id, Arc::downgrade(&dst_epoch), Arc::downgrade(&dyn_dst))?;
                    Ok(())
                },
            );

            let kill_accepted = t_kill.join().unwrap();
            if kill_accepted {
                // Any accepted `kill()` MUST either cancel the move (`ExecutionCanceledByHost`
                // + quarantine) or cancel the activated destination epoch (`dst_epoch.killed()`).
                assert!(
                    matches!(res, Err(crate::HyperlightError::ExecutionCanceledByHost()))
                        || dst_epoch.killed()
                );
                if res.is_err() {
                    assert!(quarantined.load(Ordering::Acquire));
                }
            } else {
                // `kill()` arrived either before `Preparing` (`Idle`) or after `operation` exited (`Idle`).
                assert!(res.is_ok());
            }
        });
    }
}
