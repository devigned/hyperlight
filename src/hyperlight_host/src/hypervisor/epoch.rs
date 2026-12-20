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

        #[cfg_attr(not(any(test, smp_backend)), allow(dead_code))]
        pub(super) fn notify_one(&self) {
            self.0.notify_one();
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

    #[cfg_attr(not(any(test, smp_backend)), allow(dead_code))]
    pub(super) type JoinHandle<T> = std::thread::JoinHandle<T>;

    #[cfg_attr(not(any(test, smp_backend)), allow(dead_code))]
    pub(super) fn spawn_worker(
        name: &str,
        f: impl FnOnce() + Send + 'static,
    ) -> crate::Result<JoinHandle<()>> {
        std::thread::Builder::new()
            .name(name.into())
            .spawn(f)
            .map_err(|e| crate::new_error!("spawn SMP worker {name}: {e}"))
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

        pub(super) fn notify_one(&self) {
            self.0.notify_one();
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

    pub(super) type JoinHandle<T> = loom::thread::JoinHandle<T>;

    pub(super) fn spawn_worker(
        name: &str,
        f: impl FnOnce() + Send + 'static,
    ) -> crate::Result<JoinHandle<()>> {
        let _ = name;
        Ok(loom::thread::spawn(f))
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

#[cfg_attr(not(any(test, smp_backend)), allow(dead_code))]
pub(crate) enum IpiPrep {
    Coalesced(Option<Worker<'static, ()>>),
    Send { pre_gen: Option<u64> },
}

const MAX_EPOCH_VCPUS: usize = 8;

struct State {
    #[cfg(test)]
    indefinitely_parked: u8,
    #[cfg(test)]
    paused_copies: usize,
    count: u8,
    closed: bool,
    finishing: bool,
    killed: bool,
    aborted: bool,
    tombstoned: bool,
    all_settled: bool,
    finished_frozen: bool,
    admitted_mask: u8,
    dormant_mask: u8,
    parked_mask: u8,
    completion_issued: u8,
    stopped_mask: u8,
    wakes: u8,
    copies: usize,
    debug_copies_fenced: usize,
    workers: [Phase; MAX_EPOCH_VCPUS],
    run_gen: [u64; MAX_EPOCH_VCPUS],
    latched_irr: [[u64; 4]; MAX_EPOCH_VCPUS],
}

impl State {
    fn workers(&self) -> &[Phase] {
        &self.workers[..usize::from(self.count)]
    }

    fn running(&self) -> u8 {
        self.workers()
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
                .workers()
                .iter()
                .enumerate()
                .filter(|&(id, _)| self.admitted_mask & (1 << id) != 0)
                .all(|(_, &phase)| phase == Phase::EffectsSettled)
    }
}

pub(crate) struct Epoch {
    #[cfg(test)]
    scratch: ScratchReservation,
    count: u8,
    state: Mutex<State>,
    changed: Condvar,
    parkers: [Condvar; MAX_EPOCH_VCPUS],
}

impl Epoch {
    pub(crate) fn new(count: usize, scratch: &HostSharedMemory) -> Result<Self> {
        if !(2..=MAX_EPOCH_VCPUS).contains(&count) {
            return Err(new_error!("SMP epoch requires two through eight vCPUs"));
        }
        #[cfg(not(test))]
        let _ = scratch;
        Ok(Self {
            #[cfg(test)]
            scratch: scratch.scratch_reservation(),
            count: count as u8,
            state: Mutex::new(State {
                #[cfg(test)]
                indefinitely_parked: 0,
                #[cfg(test)]
                paused_copies: 0,
                count: count as u8,
                closed: false,
                finishing: false,
                killed: false,
                aborted: false,
                tombstoned: false,
                all_settled: false,
                finished_frozen: false,
                admitted_mask: 0,
                dormant_mask: 0,
                parked_mask: 0,
                completion_issued: 0,
                stopped_mask: 0,
                wakes: 0,
                copies: 0,
                debug_copies_fenced: 0,
                workers: [Phase::Idle; MAX_EPOCH_VCPUS],
                run_gen: [0; MAX_EPOCH_VCPUS],
                latched_irr: [[0; 4]; MAX_EPOCH_VCPUS],
            }),
            changed: Condvar::new(),
            parkers: std::array::from_fn(|_| Condvar::new()),
        })
    }

    fn notify_all_parkers(&self) {
        for parker in &self.parkers[..usize::from(self.count)] {
            parker.notify_all();
        }
    }

    #[cfg_attr(not(any(test, smp_backend)), allow(dead_code))]
    pub(crate) fn is_finishing_or_settled(&self) -> bool {
        let state = self.state.lock();
        (state.finishing || state.all_settled)
            && !state.killed
            && !state.aborted
            && !state.tombstoned
    }

    /// The permit owns the worker's lease until the final exit handler returns.
    #[cfg_attr(
        not(any(test, all(smp_backend, target_arch = "x86_64"))),
        allow(dead_code)
    )]
    pub(crate) fn admit<L>(&self, id: usize, lease: L) -> Result<Worker<'_, L>> {
        let mut state = self.state.lock();
        if state.closed
            || state.tombstoned
            || state.aborted
            || (state.dormant_mask & (1 << id)) != 0
            || state.workers().get(id) != Some(&Phase::Idle)
        {
            return Err(new_error!("vCPU {id} cannot enter this epoch"));
        }
        state.workers[id] = Phase::Admitted;
        state.admitted_mask |= 1 << id;
        Ok(Worker {
            lease,
            admission: Admission {
                epoch: EpochRef::Borrowed(self),
                id,
            },
        })
    }

    /// Admit an owned `'static` worker handle backed by an `Arc<Epoch>`.
    #[cfg_attr(not(any(test, smp_backend)), allow(dead_code))]
    pub(crate) fn admit_arc<L>(
        self: &std::sync::Arc<Self>,
        id: usize,
        lease: L,
    ) -> Result<Worker<'static, L>> {
        let mut state = self.state.lock();
        if state.closed
            || state.tombstoned
            || state.aborted
            || (state.dormant_mask & (1 << id)) != 0
            || state.workers().get(id) != Some(&Phase::Idle)
        {
            return Err(new_error!("vCPU {id} cannot enter this epoch"));
        }
        state.workers[id] = Phase::Admitted;
        state.admitted_mask |= 1 << id;
        Ok(Worker {
            lease,
            admission: Admission {
                epoch: EpochRef::Shared(self.clone()),
                id,
            },
        })
    }

    /// Register an online untimed-parked AP (`wakes == 0`) as dormant at epoch start
    /// without waking its resident OS thread unless `wake_or_activate(id)` occurs.
    #[cfg_attr(not(any(test, smp_backend)), allow(dead_code))]
    pub(crate) fn register_dormant(&self, id: usize) -> Result<()> {
        let mut state = self.state.lock();
        if state.closed
            || state.tombstoned
            || state.aborted
            || id == 0
            || state.workers().get(id) != Some(&Phase::Idle)
            || (state.admitted_mask & (1 << id)) != 0
            || (state.dormant_mask & (1 << id)) != 0
            || (state.wakes & (1 << id)) != 0
        {
            return Err(new_error!("vCPU {id} cannot enter dormant park state"));
        }
        state.dormant_mask |= 1 << id;
        self.changed.notify_all();
        Ok(())
    }

    /// Prepare an edge-triggered `vector` IPI to vCPU `id` (`0..count`). Returns
    /// [`IpiPrep::Coalesced`] only when a prior `KVM_SIGNAL_MSI` for `vector` is
    /// provably still latched in kernel LAPIC `IRR` with zero intervening `KVM_RUN`
    /// entries. Otherwise records `run_gen[id]` prior to interrupt injection so
    /// [`Self::wake_or_activate`] never latches `latched_irr` across a concurrent
    /// `InRun` cycle.
    #[cfg_attr(not(any(test, smp_backend)), allow(dead_code))]
    pub(crate) fn prepare_ipi(
        self: &std::sync::Arc<Self>,
        id: usize,
        vector: u8,
    ) -> Result<IpiPrep> {
        let mut state = self.state.lock();
        if state.workers().get(id).is_none() {
            return Err(new_error!("cannot wake vCPU {id}"));
        }
        if state.tombstoned || state.killed || state.aborted || (state.closed && !state.finishing) {
            return Err(crate::HyperlightError::ExecutionCanceledByHost());
        }
        let not_running = !matches!(state.workers[id], Phase::InRun | Phase::Completing);
        let irr_latched =
            (state.latched_irr[id][usize::from(vector >> 6)] & (1u64 << (vector & 63))) != 0;
        if not_running && irr_latched {
            state.wakes |= 1 << id;
            let activated = if !state.closed && (state.dormant_mask & (1 << id)) != 0 {
                state.dormant_mask &= !(1 << id);
                state.workers[id] = Phase::Admitted;
                state.admitted_mask |= 1 << id;
                self.changed.notify_all();
                Some(Worker {
                    lease: (),
                    admission: Admission {
                        epoch: EpochRef::Shared(self.clone()),
                        id,
                    },
                })
            } else {
                None
            };
            self.parkers[id].notify_one();
            return Ok(IpiPrep::Coalesced(activated));
        }
        Ok(IpiPrep::Send {
            pre_gen: not_running.then_some(state.run_gen[id]),
        })
    }

    /// Record a wake (and optional `(vector, pre_gen)` after interrupt injection)
    /// for vCPU `id` (`0..count`), atomically promoting a dormant AP into `Admitted`
    /// if the epoch is still open. Sets `latched_irr[id][vector]` if and only if
    /// `pre_gen == Some(state.run_gen[id])` and `workers[id]` is neither `InRun` nor
    /// `Completing`.
    #[cfg_attr(not(any(test, smp_backend)), allow(dead_code))]
    pub(crate) fn wake_or_activate(
        self: &std::sync::Arc<Self>,
        id: usize,
        injected: Option<(u8, Option<u64>)>,
    ) -> Result<Option<Worker<'static, ()>>> {
        let mut state = self.state.lock();
        if state.workers().get(id).is_none() {
            return Err(new_error!("cannot wake vCPU {id}"));
        }
        if state.tombstoned || state.killed || state.aborted || (state.closed && !state.finishing) {
            return Err(crate::HyperlightError::ExecutionCanceledByHost());
        }
        if let Some((vec, Some(g))) = injected
            && state.run_gen[id] == g
            && !matches!(state.workers[id], Phase::InRun | Phase::Completing)
        {
            state.latched_irr[id][usize::from(vec >> 6)] |= 1u64 << (vec & 63);
        }
        state.wakes |= 1 << id;
        if !state.closed && (state.dormant_mask & (1 << id)) != 0 {
            state.dormant_mask &= !(1 << id);
            state.workers[id] = Phase::Admitted;
            state.admitted_mask |= 1 << id;
            self.changed.notify_all();
            self.parkers[id].notify_one();
            return Ok(Some(Worker {
                lease: (),
                admission: Admission {
                    epoch: EpochRef::Shared(self.clone()),
                    id,
                },
            }));
        }
        self.parkers[id].notify_one();
        Ok(None)
    }

    /// Unpark `id` via `state.wakes` without asserting a guest IRQ line if and only if
    /// `id` is currently parked in [`Worker::wait_parked`] (`parked_mask`) or staged
    /// dormant (`dormant_mask`). Returns `Ok(None)` without mutating `state.wakes` when
    /// `id` is active (`InRun`, `InExit`, or unparked `Admitted`).
    #[cfg_attr(not(any(test, all(hvf, target_arch = "aarch64"))), allow(dead_code))]
    pub(crate) fn try_wake_parked_only(
        self: &std::sync::Arc<Self>,
        id: usize,
    ) -> Result<Option<Option<Worker<'static, ()>>>> {
        let mut state = self.state.lock();
        if state.workers().get(id).is_none() {
            return Err(new_error!("cannot wake vCPU {id}"));
        }
        if state.tombstoned || state.killed || state.aborted || (state.closed && !state.finishing) {
            return Err(crate::HyperlightError::ExecutionCanceledByHost());
        }
        if (state.parked_mask | state.dormant_mask) & (1 << id) == 0 {
            return Ok(None);
        }
        state.wakes |= 1 << id;
        if !state.closed && (state.dormant_mask & (1 << id)) != 0 {
            state.dormant_mask &= !(1 << id);
            state.workers[id] = Phase::Admitted;
            state.admitted_mask |= 1 << id;
            self.changed.notify_all();
            self.parkers[id].notify_one();
            return Ok(Some(Some(Worker {
                lease: (),
                admission: Admission {
                    epoch: EpochRef::Shared(self.clone()),
                    id,
                },
            })));
        }
        self.parkers[id].notify_one();
        Ok(Some(None))
    }

    /// Sleep until `due` when the per-target IPI burst budget is exhausted,
    /// waking early if the epoch is killed, cancelled, aborted, or tombstoned.
    #[cfg_attr(not(any(test, smp_backend)), allow(dead_code))]
    pub(crate) fn pace_until(&self, due: Instant) -> Result<()> {
        if Instant::now() >= due {
            return Ok(());
        }
        let mut state = self.state.lock();
        while Instant::now() < due {
            if state.tombstoned
                || state.killed
                || state.aborted
                || (state.closed && !state.finishing)
            {
                return Err(crate::HyperlightError::ExecutionCanceledByHost());
            }
            if self.changed.wait_until_timed_out(&mut state, due) {
                break;
            }
        }
        Ok(())
    }

    /// Arm a per-worker abort guard that wakes all barrier waiters if dropped early.
    #[cfg_attr(not(any(test, smp_backend)), allow(dead_code))]
    pub(crate) fn arm_abort_guard(&self) -> AbortGuard<'_> {
        AbortGuard {
            epoch: self,
            armed: true,
        }
    }

    /// Mark this epoch aborted, clearing `finishing` and waking all waiters.
    #[cfg_attr(not(any(test, smp_backend)), allow(dead_code))]
    pub(crate) fn abort(&self) {
        let mut state = self.state.lock();
        if !state.finished_frozen {
            state.aborted = true;
            state.closed = true;
            state.finishing = false;
            self.changed.notify_all();
            self.notify_all_parkers();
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
        self.notify_all_parkers();
    }

    #[cfg(test)]
    pub(crate) fn tombstoned(&self) -> bool {
        self.state.lock().tombstoned
    }

    #[cfg_attr(not(smp_backend), allow(dead_code))]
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
        self.notify_all_parkers();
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
        self.notify_all_parkers();
        Ok(state.running())
    }

    #[cfg_attr(not(any(test, smp_backend)), allow(dead_code))]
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
        self.notify_all_parkers();
        true
    }

    #[cfg_attr(not(any(test, smp_backend)), allow(dead_code))]
    pub(crate) fn killed(&self) -> bool {
        self.state.lock().killed
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn aborted(&self) -> bool {
        self.state.lock().aborted
    }

    /// Remember a wake that races a vCPU's park. Allowed while `finishing == true`
    /// until `AllEffectsSettled` clears `finishing`.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn wake(&self, id: usize) -> Result<()> {
        let mut state = self.state.lock();
        if state.tombstoned
            || state.killed
            || state.aborted
            || (state.closed && !state.finishing)
            || (!state.closed && (state.dormant_mask & (1 << id)) != 0)
            || state.workers().get(id).is_none()
        {
            return Err(new_error!("cannot wake vCPU {id}"));
        }
        state.wakes |= 1 << id;
        self.parkers[id].notify_one();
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
        if !state.killed && !state.finished_frozen {
            state.aborted = true;
        }
        state.finishing = false;
        state.closed = true;
        self.changed.notify_all();
        self.notify_all_parkers();
    }

    /// Transition `Active -> Finishing` (`closed = true, finishing = true`),
    /// preventing normal re-entry while keeping `finishing == true` until
    /// `AllEffectsSettled` so admitted exit effects can settle.
    #[cfg_attr(not(any(test, smp_backend)), allow(dead_code))]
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
                state.wakes &= !1;
                self.changed.notify_all();
                self.notify_all_parkers();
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

    /// Admit a non-kicking host window copy over a disjoint `HostWindow` while
    /// `Active` or `Finishing`. Peers continue executing in `InRun`, while
    /// `AllEffectsSettled`, `verify_all_stopped`, `drain`, and `wait_idle` wait
    /// until the returned [`CopyPermit`] drops.
    #[cfg_attr(not(any(test, smp_backend)), allow(dead_code))]
    pub(crate) fn enter_window_copy(&self) -> Result<CopyPermit<'_>> {
        let mut state = self.state.lock();
        self.changed.wait_while(&mut state, |s| {
            s.debug_copies_fenced != 0
                && !s.tombstoned
                && !s.killed
                && !s.aborted
                && !(s.closed && !s.finishing)
        });
        if state.tombstoned || state.killed || state.aborted || (state.closed && !state.finishing) {
            return Err(crate::HyperlightError::ExecutionCanceledByHost());
        }
        state.copies += 1;
        Ok(CopyPermit {
            epoch: self,
            #[cfg(test)]
            paused_runs: false,
        })
    }

    /// Admit an external host-thread operation (`SmpWakeHandle`) strictly while
    /// this epoch is in `Active` (`!state.closed`). Returns `None` cleanly once
    /// `finish_runs`, `AllEffectsSettled`, cancellation, kill, or tombstoning starts.
    #[cfg_attr(not(any(test, smp_backend)), allow(dead_code))]
    pub(crate) fn enter_external_copy(&self) -> Option<CopyPermit<'_>> {
        let mut state = self.state.lock();
        if state.closed
            || state.finishing
            || state.all_settled
            || state.killed
            || state.aborted
            || state.tombstoned
            || state.debug_copies_fenced != 0
        {
            return None;
        }
        state.copies += 1;
        Some(CopyPermit {
            epoch: self,
            #[cfg(test)]
            paused_runs: false,
        })
    }

    /// Fence external/window host copies and drain in-flight `CopyPermit`s while
    /// servicing GDB all-stop commands over partition memory.
    #[cfg_attr(not(any(test, all(gdb, not(loom)))), allow(dead_code))]
    pub(crate) fn fence_copies_for_debug(&self) -> DebugCopyFence<'_> {
        let mut state = self.state.lock();
        state.debug_copies_fenced += 1;
        self.changed.wait_while(&mut state, |s| s.copies != 0);
        DebugCopyFence { epoch: self }
    }

    /// Admit an external host-thread wakeup (`SmpWakeHandle::signal_pv_irq`) strictly
    /// while this epoch is in `Active` (`!state.closed`). Returns `Ok(None)` cleanly
    /// once `finish_runs`, `AllEffectsSettled`, cancellation, kill, or tombstoning starts.
    #[cfg_attr(not(any(test, smp_backend)), allow(dead_code))]
    pub(crate) fn enter_external_wake(&self, vcpu_id: usize) -> Result<Option<CopyPermit<'_>>> {
        {
            let state = self.state.lock();
            if vcpu_id >= usize::from(state.count) {
                return Err(new_error!("invalid SMP vCPU id {vcpu_id}"));
            }
        }
        Ok(self.enter_external_copy())
    }

    /// Stop new entries before kicking peers. Each caller operates only on its
    /// own queue. No coordinator lock is held while copying queue bytes.
    #[cfg(test)]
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
        state.paused_copies += 1;
        drop(state);
        let permit = CopyPermit {
            epoch: self,
            paused_runs: true,
        };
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
    #[cfg_attr(
        not(any(test, all(smp_backend, target_arch = "x86_64"))),
        allow(dead_code)
    )]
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
            || state.workers().iter().any(|&p| p != Phase::Idle)
        {
            return Err(new_error!(
                "SMP epoch did not reach Frozen with Stopped receipts for all admitted vCPUs"
            ));
        }
        state.finished_frozen = true;
        // BSP (vCPU 0) always ends an epoch via `CompletedBspHalt` and never carries a
        // cross-epoch `RetiredParkUnclaimed` continuation.
        state.wakes &= !1;
        Ok(state.wakes)
    }

    #[cfg(all(test, not(loom)))]
    pub(crate) fn wait_for_parked_aps(&self, mask: u8, until: Instant) -> Result<()> {
        let mut state = self.state.lock();
        while !state.closed && (state.indefinitely_parked | state.dormant_mask) & mask != mask {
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
            s.copies != 0 || s.workers().iter().any(|p| *p != Phase::Idle)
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
            || state.workers().iter().any(|&p| p != Phase::Idle)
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
    #[cfg_attr(not(any(test, smp_backend)), allow(dead_code))]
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

pub(crate) struct CopyPermit<'a> {
    epoch: &'a Epoch,
    #[cfg(test)]
    paused_runs: bool,
}

impl Drop for CopyPermit<'_> {
    fn drop(&mut self) {
        let mut state = self.epoch.state.lock();
        state.copies -= 1;
        #[cfg(test)]
        if self.paused_runs {
            state.paused_copies -= 1;
            if state.paused_copies == 0 || state.copies == 0 {
                self.epoch.changed.notify_all();
            }
            return;
        }
        if state.copies == 0 {
            self.epoch.changed.notify_all();
        }
    }
}

pub(crate) struct DebugCopyFence<'a> {
    epoch: &'a Epoch,
}

impl Drop for DebugCopyFence<'_> {
    fn drop(&mut self) {
        let mut state = self.epoch.state.lock();
        state.debug_copies_fenced -= 1;
        if state.debug_copies_fenced == 0 {
            self.epoch.changed.notify_all();
        }
    }
}

enum EpochRef<'a> {
    #[cfg_attr(
        not(any(test, all(smp_backend, target_arch = "x86_64"))),
        allow(dead_code)
    )]
    Borrowed(&'a Epoch),
    #[cfg_attr(not(any(test, smp_backend)), allow(dead_code))]
    Shared(std::sync::Arc<Epoch>),
}

impl std::ops::Deref for EpochRef<'_> {
    type Target = Epoch;
    fn deref(&self) -> &Epoch {
        match self {
            Self::Borrowed(e) => e,
            Self::Shared(e) => e,
        }
    }
}

struct Admission<'a> {
    epoch: EpochRef<'a>,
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
        let panicked = std::thread::panicking();
        if panicked {
            state.closed = true;
            state.finishing = false;
            state.aborted = true;
        }
        state.workers[self.0.id] = Phase::Admitted;
        self.0.epoch.changed.notify_all();
        if panicked {
            self.0.epoch.notify_all_parkers();
        }
    }
}

struct Completing<'a> {
    admission: &'a Admission<'a>,
    completed: bool,
}

impl Drop for Completing<'_> {
    fn drop(&mut self) {
        let mut state = self.admission.epoch.state.lock();
        let aborted_here = !self.completed || std::thread::panicking();
        if !aborted_here {
            state.workers[self.admission.id] = Phase::EffectsSettled;
        } else {
            state.aborted = true;
            state.closed = true;
            state.finishing = false;
            state.workers[self.admission.id] = Phase::Admitted;
        }
        self.admission.epoch.changed.notify_all();
        if aborted_here {
            self.admission.epoch.notify_all_parkers();
        }
    }
}

impl<'a, L> Worker<'a, L> {
    /// Replace the worker's lease payload without releasing its `Epoch` admission.
    #[cfg_attr(not(any(test, smp_backend)), allow(dead_code))]
    pub(crate) fn with_lease<L2>(self, lease: L2) -> Worker<'a, L2> {
        let Self {
            lease: old_lease,
            admission,
        } = self;
        drop(old_lease);
        Worker { lease, admission }
    }

    #[cfg_attr(not(all(kvm, target_arch = "x86_64")), allow(dead_code))]
    pub(crate) fn check_cpu(&self, epoch: &Epoch, id: usize) -> Result<()> {
        if self.admission.id != id || !std::ptr::eq(epoch, &*self.admission.epoch) {
            return Err(new_error!("worker does not own this vCPU"));
        }
        Ok(())
    }

    /// Wait after a park exit. Closing admission takes precedence over an unclaimed wake bit.
    pub(crate) fn wait_parked(&self, deadline: Option<Instant>) -> Result<ParkExit> {
        let id = self.admission.id;
        let epoch: &Epoch = &self.admission.epoch;
        let mut state = epoch.state.lock();
        if state.workers().get(id) != Some(&Phase::Admitted) {
            return Err(new_error!("vCPU {id} cannot park"));
        }
        state.parked_mask |= 1 << id;
        #[cfg(test)]
        if deadline.is_none() {
            state.indefinitely_parked |= 1 << id;
            epoch.changed.notify_all();
        }
        let parker = &epoch.parkers[id];
        while !state.closed && state.wakes & (1 << id) == 0 {
            if let Some(deadline) = deadline {
                if parker.wait_until_timed_out(&mut state, deadline) {
                    break;
                }
            } else {
                parker.wait(&mut state);
            }
        }
        state.parked_mask &= !(1 << id);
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
        let id = self.admission.id;
        let epoch: &Epoch = &self.admission.epoch;
        let mut state = epoch.state.lock();
        #[cfg(test)]
        epoch
            .changed
            .wait_while(&mut state, |s| !s.closed && s.paused_copies != 0);
        if state.closed {
            return Err(crate::HyperlightError::ExecutionCanceledByHost());
        }
        if state.workers[id] != Phase::Admitted {
            return Err(new_error!("vCPU {id} is not admitted for entry"));
        }
        state.run_gen[id] = state.run_gen[id].wrapping_add(1);
        state.latched_irr[id] = [0; 4];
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
    #[cfg_attr(not(any(test, smp_backend)), allow(dead_code))]
    pub(crate) fn settle_effects(
        self,
        mut fence_non_kill: impl FnMut(),
    ) -> Result<SettledWorker<'a, L>> {
        let id = self.admission.id;
        {
            let epoch: &Epoch = &self.admission.epoch;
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
        }
        Ok(SettledWorker {
            worker: self,
            used_permit: false,
        })
    }

    /// Settle effects and issue a `Stopped` receipt for an AP worker without a
    /// completion permit, mapping external kill or abort cancellation to
    /// [`crate::HyperlightError::ExecutionCanceledByHost`].
    #[cfg_attr(
        not(any(
            test,
            all(hvf, target_arch = "aarch64"),
            all(any(mshv3, target_os = "windows"), target_arch = "x86_64")
        )),
        allow(dead_code)
    )]
    pub(crate) fn settle_and_stop_or_cancel(
        self,
        abort: AbortGuard<'_>,
        fence_non_kill: impl FnMut(),
    ) -> Result<StoppedCpu> {
        let epoch = abort.epoch;
        if !epoch.is_finishing_or_settled() {
            return Err(crate::HyperlightError::ExecutionCanceledByHost());
        }
        let settled = match self.settle_effects(fence_non_kill) {
            Ok(s) => s,
            Err(_) if !epoch.is_finishing_or_settled() => {
                return Err(crate::HyperlightError::ExecutionCanceledByHost());
            }
            Err(e) => return Err(e),
        };
        let stopped = match settled.mark_stopped() {
            Ok(s) => s,
            Err(_) if !epoch.is_finishing_or_settled() => {
                return Err(crate::HyperlightError::ExecutionCanceledByHost());
            }
            Err(e) => return Err(e),
        };
        abort.disarm();
        Ok(stopped)
    }
}

impl<'a, L> SettledWorker<'a, L> {
    /// Consume this worker's single-use post-`AllEffectsSettled` completion permit.
    /// Holds no `Epoch` lock while `f` executes.
    #[cfg_attr(not(any(test, all(kvm, target_arch = "x86_64"))), allow(dead_code))]
    pub(crate) fn complete_once<R>(&mut self, f: impl FnOnce(&mut L) -> Result<R>) -> Result<R> {
        let id = self.worker.admission.id;
        let epoch: &Epoch = &self.worker.admission.epoch;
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
            state.run_gen[id] = state.run_gen[id].wrapping_add(1);
            state.latched_irr[id] = [0; 4];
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
    #[cfg_attr(not(any(test, smp_backend)), allow(dead_code))]
    pub(crate) fn mark_stopped(self) -> Result<StoppedCpu> {
        let Self {
            worker,
            used_permit,
        } = self;
        let id = worker.admission.id;
        {
            let epoch: &Epoch = &worker.admission.epoch;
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

/// Terminal outcome produced by a resident AP worker thread for one epoch.
#[cfg_attr(not(any(test, smp_backend)), allow(dead_code))]
pub(crate) enum ApRunOutcome<T> {
    Completed(Result<T>),
    #[cfg(not(loom))]
    Panicked(Box<dyn std::any::Any + Send + 'static>),
}

struct ApJob<S, C> {
    slot: S,
    ctx: C,
    worker: Worker<'static, ()>,
}

#[cfg_attr(not(all(hvf, target_arch = "aarch64")), allow(dead_code))]
type InspectLocalFn<L> = Box<dyn FnOnce(&mut L) + Send>;

enum ApWorkerState<S, C, T, L = ()> {
    Idle,
    Dormant {
        slot: S,
        ctx: C,
    },
    Starting,
    Running(Option<ApJob<S, C>>),
    #[cfg_attr(not(all(hvf, target_arch = "aarch64")), allow(dead_code))]
    InspectLocal(Option<InspectLocalFn<L>>),
    Finished {
        slot: S,
        outcome: ApRunOutcome<T>,
    },
    Shutdown,
}

struct ApWorkerEntry<S, C, T, L = ()> {
    state: Mutex<ApWorkerState<S, C, T, L>>,
    cv: Condvar,
    thread: Mutex<Option<sync::JoinHandle<()>>>,
}

enum ApRunner<S, C, T, L> {
    #[cfg_attr(
        not(any(test, all(smp_backend, target_arch = "x86_64"))),
        allow(dead_code)
    )]
    Stateless(fn(u8, &mut S, C, Worker<'static, ()>) -> Result<T>),
    #[cfg_attr(not(all(hvf, target_arch = "aarch64")), allow(dead_code))]
    Local(fn(u8, &mut L, &mut S, C, Worker<'static, ()>) -> Result<T>),
}

struct ApPoolInner<S, C, T, L = ()> {
    entries: Box<[ApWorkerEntry<S, C, T, L>]>,
    runner: ApRunner<S, C, T, L>,
}

/// Cloneable epoch-scoped handle for activating dormant or offline APs in [`ApPool`].
#[cfg_attr(not(any(test, smp_backend)), allow(dead_code))]
pub(crate) struct ApPoolHandle<S, C, T, L = ()> {
    inner: std::sync::Arc<ApPoolInner<S, C, T, L>>,
}

impl<S, C, T, L> Clone for ApPoolHandle<S, C, T, L> {
    fn clone(&self) -> Self {
        Self {
            inner: self.inner.clone(),
        }
    }
}

/// Persistent resident OS worker pool for APs `1..count`, parked on a `Condvar`
/// between epochs and joined deterministically on `Drop`.
#[cfg_attr(not(any(test, smp_backend)), allow(dead_code))]
pub(crate) struct ApPool<S, C, T, L = ()>
where
    S: Send + 'static,
    C: Send + 'static,
    T: Send + 'static,
    L: 'static,
{
    inner: std::sync::Arc<ApPoolInner<S, C, T, L>>,
}

impl<S, C, T, L> ApPoolHandle<S, C, T, L>
where
    S: Send + 'static,
    C: Send + 'static,
    T: Send + 'static,
    L: 'static,
{
    #[allow(clippy::type_complexity)]
    fn entry(&self, id: usize) -> Result<(usize, &ApWorkerEntry<S, C, T, L>)> {
        let idx = id
            .checked_sub(1)
            .filter(|&i| i < self.inner.entries.len())
            .ok_or_else(|| new_error!("invalid AP worker id {id}"))?;
        Ok((idx, &self.inner.entries[idx]))
    }

    /// Promote a staged `Dormant` AP to `Running` after `Epoch::wake_or_activate`
    /// transitions its bit from `dormant_mask` to `admitted_mask`.
    pub(crate) fn activate_dormant(&self, id: usize, worker: Worker<'static, ()>) {
        let Some(entry) = id.checked_sub(1).and_then(|i| self.inner.entries.get(i)) else {
            return;
        };
        let mut state = entry.state.lock();
        if matches!(&*state, ApWorkerState::Dormant { .. }) {
            let ApWorkerState::Dormant { slot, ctx } =
                std::mem::replace(&mut *state, ApWorkerState::Idle)
            else {
                unreachable!()
            };
            *state = ApWorkerState::Running(Some(ApJob { slot, ctx, worker }));
            entry.cv.notify_one();
        }
    }

    fn start_offline_spawned(
        &self,
        id: usize,
        is_offline: impl FnOnce(&S) -> bool,
        init: impl FnOnce(&mut S, &C) -> Result<Worker<'static, ()>>,
    ) -> Result<()> {
        let (_, entry) = self.entry(id)?;
        let (slot, ctx) = {
            let mut state = entry.state.lock();
            match &*state {
                ApWorkerState::Dormant { slot, .. } if is_offline(slot) => {
                    let ApWorkerState::Dormant { slot, ctx } =
                        std::mem::replace(&mut *state, ApWorkerState::Starting)
                    else {
                        unreachable!()
                    };
                    (slot, ctx)
                }
                _ => return Err(new_error!("AP {id} already started")),
            }
        };

        struct RestoreOnAbort<'a, S, C, T, L> {
            entry: &'a ApWorkerEntry<S, C, T, L>,
            staged: Option<(S, C)>,
        }
        impl<S, C, T, L> Drop for RestoreOnAbort<'_, S, C, T, L> {
            fn drop(&mut self) {
                if let Some((slot, ctx)) = self.staged.take() {
                    let mut state = self.entry.state.lock();
                    if !matches!(*state, ApWorkerState::Shutdown) {
                        *state = ApWorkerState::Dormant { slot, ctx };
                    }
                    self.entry.cv.notify_all();
                }
            }
        }

        let mut guard = RestoreOnAbort {
            entry,
            staged: Some((slot, ctx)),
        };
        let worker = {
            let (slot_ref, ctx_ref) = guard
                .staged
                .as_mut()
                .ok_or_else(|| new_error!("missing staged AP slot"))?;
            init(slot_ref, ctx_ref)?
        };
        let (slot, ctx) = guard
            .staged
            .take()
            .ok_or_else(|| new_error!("missing staged AP slot"))?;
        let mut state = entry.state.lock();
        if matches!(*state, ApWorkerState::Shutdown) {
            return Err(new_error!("AP worker pool shut down"));
        }
        *state = ApWorkerState::Running(Some(ApJob { slot, ctx, worker }));
        entry.cv.notify_one();
        Ok(())
    }
}

#[cfg_attr(
    not(any(test, all(smp_backend, target_arch = "x86_64"))),
    allow(dead_code)
)]
impl<S, C, T> ApPoolHandle<S, C, T, ()>
where
    S: Send + 'static,
    C: Send + 'static,
    T: Send + 'static,
{
    pub(crate) fn ensure_spawned(&self, id: usize) -> Result<()> {
        let (idx, entry) = self.entry(id)?;
        let mut thread = entry.thread.lock();
        if thread.is_none() {
            let inner = self.inner.clone();
            let ap_id = id as u8;
            let handle = sync::spawn_worker(&format!("hl-ap-{id}"), move || {
                ap_worker_loop(inner, idx, ap_id, ());
            })?;
            *thread = Some(handle);
        }
        Ok(())
    }

    /// Initialize and start an offline AP staged in `Dormant` without holding
    /// the pool lock across `init`.
    pub(crate) fn start_offline(
        &self,
        id: usize,
        is_offline: impl FnOnce(&S) -> bool,
        init: impl FnOnce(&mut S, &C) -> Result<Worker<'static, ()>>,
    ) -> Result<()> {
        self.ensure_spawned(id)?;
        self.start_offline_spawned(id, is_offline, init)
    }
}

#[cfg_attr(
    not(any(all(test, loom), all(hvf, target_arch = "aarch64"))),
    allow(dead_code)
)]
impl<S, C, T, L> ApPoolHandle<S, C, T, L>
where
    S: Send + 'static,
    C: Send + 'static,
    T: Send + 'static,
    L: 'static,
{
    /// Initialize and start an offline AP whose resident owner thread was eagerly spawned.
    pub(crate) fn start_offline_eager(
        &self,
        id: usize,
        is_offline: impl FnOnce(&S) -> bool,
        init: impl FnOnce(&mut S, &C) -> Result<Worker<'static, ()>>,
    ) -> Result<()> {
        if self.entry(id)?.1.thread.lock().is_none() {
            return Err(new_error!("AP {id} owner thread is not spawned"));
        }
        self.start_offline_spawned(id, is_offline, init)
    }
}

#[cfg_attr(
    not(any(test, all(smp_backend, target_arch = "x86_64"))),
    allow(dead_code)
)]
impl<S, C, T> ApPool<S, C, T, ()>
where
    S: Send + 'static,
    C: Send + 'static,
    T: Send + 'static,
{
    pub(crate) fn new(
        ap_count: usize,
        runner: fn(u8, &mut S, C, Worker<'static, ()>) -> Result<T>,
    ) -> Self {
        let entries = (0..ap_count)
            .map(|_| ApWorkerEntry {
                state: Mutex::new(ApWorkerState::Idle),
                cv: Condvar::new(),
                thread: Mutex::new(None),
            })
            .collect::<Vec<_>>()
            .into_boxed_slice();
        Self {
            inner: std::sync::Arc::new(ApPoolInner {
                entries,
                runner: ApRunner::Stateless(runner),
            }),
        }
    }

    pub(crate) fn ensure_spawned(&self, id: usize) -> Result<()> {
        self.handle().ensure_spawned(id)
    }

    /// Stage and immediately wake an active AP on its resident worker thread.
    pub(crate) fn stage_running(
        &self,
        id: usize,
        slot: S,
        ctx: C,
        worker: Worker<'static, ()>,
    ) -> Result<()> {
        let handle = self.handle();
        handle.ensure_spawned(id)?;
        self.stage_running_spawned(id, slot, ctx, worker)
    }
}

#[cfg_attr(
    not(any(all(test, loom), all(hvf, target_arch = "aarch64"))),
    allow(dead_code)
)]
impl<S, C, T, L> ApPool<S, C, T, L>
where
    S: Send + 'static,
    C: Send + 'static,
    T: Send + 'static,
    L: 'static,
{
    /// Eagerly spawn all `ap_count` resident AP owner threads, initializing
    /// thread-bound state `L` on each owning thread before returning.
    pub(crate) fn new_eager_local<R: Send + 'static>(
        ap_count: usize,
        init: impl Fn(u8) -> Result<(L, R)> + Send + Sync + 'static,
        runner: fn(u8, &mut L, &mut S, C, Worker<'static, ()>) -> Result<T>,
    ) -> Result<(Self, Vec<R>)> {
        let init = std::sync::Arc::new(init);
        let entries = (0..ap_count)
            .map(|_| ApWorkerEntry {
                state: Mutex::new(ApWorkerState::Idle),
                cv: Condvar::new(),
                thread: Mutex::new(None),
            })
            .collect::<Vec<_>>()
            .into_boxed_slice();
        let pool = Self {
            inner: std::sync::Arc::new(ApPoolInner {
                entries,
                runner: ApRunner::Local(runner),
            }),
        };
        let mut out = Vec::with_capacity(ap_count);
        for idx in 0..ap_count {
            let id = idx + 1;
            let ap_id = id as u8;
            let inner = pool.inner.clone();
            let init = init.clone();
            let ready = std::sync::Arc::new((Mutex::new(None::<Result<R>>), Condvar::new()));
            let ready_worker = ready.clone();
            let handle =
                sync::spawn_worker(&format!("hl-hvf-ap-{id}"), move || match init(ap_id) {
                    Ok((local, meta)) => {
                        *ready_worker.0.lock() = Some(Ok(meta));
                        ready_worker.1.notify_all();
                        ap_worker_loop(inner, idx, ap_id, local);
                    }
                    Err(e) => {
                        *ready_worker.0.lock() = Some(Err(e));
                        ready_worker.1.notify_all();
                    }
                })?;
            *pool.inner.entries[idx].thread.lock() = Some(handle);
            let mut guard = ready.0.lock();
            ready.1.wait_while(&mut guard, |res| res.is_none());
            let meta = guard
                .take()
                .ok_or_else(|| new_error!("AP {id} owner thread exited during startup"))??;
            out.push(meta);
        }
        Ok((pool, out))
    }

    #[cfg_attr(not(all(hvf, target_arch = "aarch64")), allow(dead_code))]
    pub(crate) fn stage_running_eager(
        &self,
        id: usize,
        slot: S,
        ctx: C,
        worker: Worker<'static, ()>,
    ) -> Result<()> {
        let handle = self.handle();
        if handle.entry(id)?.1.thread.lock().is_none() {
            return Err(new_error!("AP {id} owner thread is not spawned"));
        }
        self.stage_running_spawned(id, slot, ctx, worker)
    }

    /// Execute `f` synchronously on AP `id`'s resident owner thread while the worker is `Idle`.
    #[cfg_attr(not(all(hvf, target_arch = "aarch64")), allow(dead_code))]
    pub(crate) fn with_local<R: Send + 'static>(
        &self,
        id: usize,
        f: impl FnOnce(&mut L) -> Result<R> + Send + 'static,
    ) -> Result<R> {
        let handle = self.handle();
        let (_, entry) = handle.entry(id)?;
        if entry.thread.lock().is_none() {
            return Err(new_error!("AP {id} owner thread is not spawned"));
        }
        let reply = std::sync::Arc::new((Mutex::new(None::<Result<R>>), Condvar::new()));
        let reply_worker = reply.clone();
        {
            let mut state = entry.state.lock();
            if !matches!(*state, ApWorkerState::Idle) {
                return Err(new_error!("AP {id} worker slot is not idle"));
            }
            *state = ApWorkerState::InspectLocal(Some(Box::new(move |local| {
                let res = f(local);
                *reply_worker.0.lock() = Some(res);
                reply_worker.1.notify_all();
            })));
            entry.cv.notify_one();
        }
        let mut guard = reply.0.lock();
        reply.1.wait_while(&mut guard, |res| res.is_none());
        let out = guard
            .take()
            .ok_or_else(|| new_error!("AP {id} owner thread exited during local inspection"));
        drop(guard);
        {
            let mut state = entry.state.lock();
            entry.cv.wait_while(&mut state, |s| {
                !matches!(s, ApWorkerState::Idle | ApWorkerState::Shutdown)
            });
        }
        out?
    }
}

#[cfg_attr(not(any(test, smp_backend)), allow(dead_code))]
impl<S, C, T, L> ApPool<S, C, T, L>
where
    S: Send + 'static,
    C: Send + 'static,
    T: Send + 'static,
    L: 'static,
{
    pub(crate) fn handle(&self) -> ApPoolHandle<S, C, T, L> {
        ApPoolHandle {
            inner: self.inner.clone(),
        }
    }

    /// Stage an offline or dormant-parked AP without waking its resident thread.
    pub(crate) fn stage_dormant(&self, id: usize, slot: S, ctx: C) -> Result<()> {
        let idx = id
            .checked_sub(1)
            .filter(|&i| i < self.inner.entries.len())
            .ok_or_else(|| new_error!("invalid AP worker id {id}"))?;
        let entry = &self.inner.entries[idx];
        let mut state = entry.state.lock();
        if !matches!(*state, ApWorkerState::Idle) {
            return Err(new_error!("AP {id} worker slot is not idle"));
        }
        *state = ApWorkerState::Dormant { slot, ctx };
        Ok(())
    }

    fn stage_running_spawned(
        &self,
        id: usize,
        slot: S,
        ctx: C,
        worker: Worker<'static, ()>,
    ) -> Result<()> {
        let handle = self.handle();
        let (_, entry) = handle.entry(id)?;
        let mut state = entry.state.lock();
        if !matches!(*state, ApWorkerState::Idle) {
            return Err(new_error!("AP {id} worker slot is not idle"));
        }
        *state = ApWorkerState::Running(Some(ApJob { slot, ctx, worker }));
        entry.cv.notify_one();
        Ok(())
    }

    /// Wait for every active AP worker to finish and return exclusive ownership
    /// of every staged `slot` back to the caller before `Machine::run` returns.
    pub(crate) fn reclaim_all(&self, mut out: impl FnMut(usize, S, Option<ApRunOutcome<T>>)) {
        for (idx, entry) in self.inner.entries.iter().enumerate() {
            let id = idx + 1;
            let mut state = entry.state.lock();
            loop {
                match &*state {
                    ApWorkerState::Idle | ApWorkerState::Shutdown => break,
                    ApWorkerState::Dormant { .. } => {
                        let ApWorkerState::Dormant { slot, .. } =
                            std::mem::replace(&mut *state, ApWorkerState::Idle)
                        else {
                            unreachable!()
                        };
                        drop(state);
                        out(id, slot, None);
                        break;
                    }
                    ApWorkerState::Finished { .. } => {
                        let ApWorkerState::Finished { slot, outcome } =
                            std::mem::replace(&mut *state, ApWorkerState::Idle)
                        else {
                            unreachable!()
                        };
                        drop(state);
                        out(id, slot, Some(outcome));
                        break;
                    }
                    ApWorkerState::Starting
                    | ApWorkerState::Running(_)
                    | ApWorkerState::InspectLocal(_) => {
                        entry.cv.wait(&mut state);
                    }
                }
            }
        }
    }
}

impl<S, C, T, L> Drop for ApPool<S, C, T, L>
where
    S: Send + 'static,
    C: Send + 'static,
    T: Send + 'static,
    L: 'static,
{
    fn drop(&mut self) {
        for entry in &self.inner.entries {
            *entry.state.lock() = ApWorkerState::Shutdown;
            entry.cv.notify_all();
        }
        for entry in &self.inner.entries {
            let join = entry.thread.lock().take();
            if let Some(handle) = join {
                let _ = handle.join();
            }
        }
    }
}

fn ap_worker_loop<S, C, T, L>(
    inner: std::sync::Arc<ApPoolInner<S, C, T, L>>,
    idx: usize,
    ap_id: u8,
    mut local: L,
) where
    S: Send + 'static,
    C: Send + 'static,
    T: Send + 'static,
    L: 'static,
{
    let entry = &inner.entries[idx];
    loop {
        enum NextWork<S, C, L> {
            Job(ApJob<S, C>),
            Inspect(Box<dyn FnOnce(&mut L) + Send>),
        }

        let work = {
            let mut state = entry.state.lock();
            loop {
                match &mut *state {
                    ApWorkerState::Shutdown => return,
                    ApWorkerState::Running(job_slot) if job_slot.is_some() => {
                        if let Some(job) = job_slot.take() {
                            break NextWork::Job(job);
                        }
                    }
                    ApWorkerState::InspectLocal(cb_slot) if cb_slot.is_some() => {
                        if let Some(cb) = cb_slot.take() {
                            *state = ApWorkerState::Starting;
                            break NextWork::Inspect(cb);
                        }
                    }
                    _ => entry.cv.wait(&mut state),
                }
            }
        };
        let job = match work {
            NextWork::Inspect(cb) => {
                cb(&mut local);
                let mut state = entry.state.lock();
                if !matches!(*state, ApWorkerState::Shutdown) {
                    *state = ApWorkerState::Idle;
                }
                entry.cv.notify_all();
                continue;
            }
            NextWork::Job(job) => job,
        };
        let ApJob {
            mut slot,
            ctx,
            worker,
        } = job;
        let run_once =
            |local: &mut L, slot: &mut S, ctx: C, worker: Worker<'static, ()>| match inner.runner {
                ApRunner::Stateless(f) => f(ap_id, slot, ctx, worker),
                ApRunner::Local(f) => f(ap_id, local, slot, ctx, worker),
            };
        #[cfg(not(loom))]
        let outcome = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            run_once(&mut local, &mut slot, ctx, worker)
        })) {
            Ok(res) => ApRunOutcome::Completed(res),
            Err(payload) => ApRunOutcome::Panicked(payload),
        };
        #[cfg(loom)]
        let outcome = ApRunOutcome::Completed(run_once(&mut local, &mut slot, ctx, worker));

        let mut state = entry.state.lock();
        let shutting_down = matches!(*state, ApWorkerState::Shutdown);
        if !shutting_down {
            *state = ApWorkerState::Finished { slot, outcome };
        }
        entry.cv.notify_all();
        if shutting_down {
            return;
        }
    }
}

/// Backend vCPU kick channel bound to one SMP partition incarnation.
#[cfg_attr(not(smp_backend), allow(dead_code))]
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
    #[cfg_attr(not(any(test, all(kvm, target_arch = "x86_64"))), allow(dead_code))]
    Staging {
        op_id: u64,
        source_epoch: std::sync::Weak<Epoch>,
        source_kicks: std::sync::Weak<dyn EpochKicker>,
    },
    #[cfg_attr(not(any(test, all(kvm, target_arch = "x86_64"))), allow(dead_code))]
    Replacing {
        op_id: u64,
    },
    #[cfg_attr(not(any(test, all(kvm, target_arch = "x86_64"))), allow(dead_code))]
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

/// Backend-specific active-epoch adapter for [`SmpWakeHandle`].
#[cfg_attr(not(any(test, smp_backend)), allow(dead_code))]
pub(crate) trait SmpEpochWaker: Send + Sync {
    fn epoch(&self) -> &std::sync::Arc<Epoch>;
    fn is_vcpu_online(&self, vcpu_id: usize) -> bool;
    fn deliver_external_pv_irq(&self, vcpu_id: usize, vector: u8) -> Result<()>;
    fn user_scratch(&self) -> (HostSharedMemory, usize);
}

enum SmpScratchMode {
    Revoked,
    Stopped {
        mem: HostSharedMemory,
        base_gpa: u64,
        limit: usize,
    },
    Active {
        waker: std::sync::Weak<dyn SmpEpochWaker>,
        base_gpa: u64,
        limit: usize,
    },
}

struct SmpScratchState {
    mode: SmpScratchMode,
    stopped_in_flight: usize,
    dropped: bool,
}

/// Shared active-epoch wake and user-scratch registration slot owned by [`SmpInterrupt`].
#[cfg_attr(not(any(test, smp_backend)), allow(dead_code))]
pub(crate) struct SmpWakeSlot {
    state: Mutex<SmpScratchState>,
    drained: Condvar,
    generation: AtomicU64,
}

impl std::fmt::Debug for SmpWakeSlot {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SmpWakeSlot").finish_non_exhaustive()
    }
}

/// RAII scope that clears [`SmpWakeSlot`]'s active epoch when `Machine::run` exits.
#[cfg_attr(not(any(test, smp_backend)), allow(dead_code))]
pub(crate) struct SmpWakeGuard<'a> {
    slot: &'a SmpWakeSlot,
}

impl Drop for SmpWakeGuard<'_> {
    fn drop(&mut self) {
        self.slot.clear();
    }
}

struct StoppedFlightGuard<'a> {
    slot: &'a SmpWakeSlot,
    mem: Option<HostSharedMemory>,
}

impl Drop for StoppedFlightGuard<'_> {
    fn drop(&mut self) {
        // Release our cloned `HostSharedMemory` window before decrementing `stopped_in_flight`.
        drop(self.mem.take());
        let mut st = self.slot.state.lock();
        st.stopped_in_flight -= 1;
        if st.stopped_in_flight == 0 {
            self.slot.drained.notify_all();
        }
    }
}

#[cfg_attr(not(any(test, smp_backend)), allow(dead_code))]
impl SmpWakeSlot {
    pub(crate) fn new() -> std::sync::Arc<Self> {
        std::sync::Arc::new(Self {
            state: Mutex::new(SmpScratchState {
                mode: SmpScratchMode::Revoked,
                stopped_in_flight: 0,
                dropped: false,
            }),
            drained: Condvar::new(),
            generation: AtomicU64::new(0),
        })
    }

    pub(crate) fn activate(&self, waker: std::sync::Weak<dyn SmpEpochWaker>) -> SmpWakeGuard<'_> {
        let bounds = waker.upgrade().map(|w| {
            let (mem, limit) = w.user_scratch();
            (
                hyperlight_common::layout::scratch_base_gpa(
                    crate::mem::shared_mem::SharedMemory::mem_size(&mem),
                ),
                limit,
            )
        });
        let mut st = self.state.lock();
        while st.stopped_in_flight > 0 {
            self.drained.wait(&mut st);
        }
        if !st.dropped {
            let (base_gpa, limit) = bounds.unwrap_or((0, 0));
            st.mode = SmpScratchMode::Active {
                waker,
                base_gpa,
                limit,
            };
        }
        drop(st);
        SmpWakeGuard { slot: self }
    }

    pub(crate) fn clear(&self) {
        let mut st = self.state.lock();
        if matches!(st.mode, SmpScratchMode::Active { .. }) {
            st.mode = SmpScratchMode::Revoked;
        }
    }

    pub(crate) fn set_stopped(
        &self,
        mem: HostSharedMemory,
        (base_gpa, limit): (u64, usize),
        bump_generation: bool,
    ) {
        let mut st = self.state.lock();
        if !st.dropped {
            st.mode = SmpScratchMode::Stopped {
                mem,
                base_gpa,
                limit,
            };
            if bump_generation {
                self.generation.fetch_add(1, AtomicOrdering::AcqRel);
            }
        }
    }

    pub(crate) fn revoke(&self, bump_generation: bool) {
        let mut st = self.state.lock();
        st.mode = SmpScratchMode::Revoked;
        if bump_generation {
            self.generation.fetch_add(1, AtomicOrdering::AcqRel);
        }
        while st.stopped_in_flight > 0 {
            self.drained.wait(&mut st);
        }
    }

    pub(crate) fn mark_dropped(&self) {
        let mut st = self.state.lock();
        st.dropped = true;
        st.mode = SmpScratchMode::Revoked;
        while st.stopped_in_flight > 0 {
            self.drained.wait(&mut st);
        }
    }
}

/// Thread-safe handle for signaling a paravirtualized interrupt vector to a vCPU
/// of an active multi-vCPU [`crate::Sandbox`] epoch from another host thread.
#[derive(Clone, Debug)]
pub struct SmpWakeHandle {
    slot: Option<std::sync::Arc<SmpWakeSlot>>,
}

const _: () = {
    fn assert_bounds<T: Clone + Send + Sync + 'static + std::fmt::Debug>() {}
    let _ = assert_bounds::<SmpWakeHandle>;
};

impl SmpWakeHandle {
    pub(crate) const fn inactive() -> Self {
        Self { slot: None }
    }

    #[cfg_attr(not(any(test, smp_backend)), allow(dead_code))]
    pub(crate) fn from_slot(slot: std::sync::Arc<SmpWakeSlot>) -> Self {
        Self { slot: Some(slot) }
    }

    pub(crate) fn user_scratch_gpa_bounds(&self) -> Option<(u64, usize)> {
        let slot = self.slot.as_ref()?;
        let st = slot.state.lock();
        if st.dropped {
            return None;
        }
        match &st.mode {
            SmpScratchMode::Revoked => None,
            SmpScratchMode::Stopped {
                base_gpa, limit, ..
            }
            | SmpScratchMode::Active {
                base_gpa, limit, ..
            } => Some((*base_gpa, *limit)),
        }
    }

    pub(crate) fn generation(&self) -> u64 {
        self.slot
            .as_ref()
            .map_or(0, |s| s.generation.load(AtomicOrdering::Acquire))
    }

    /// Signal paravirtualized interrupt `vector` (`32..=255`) to `vcpu_id` if an
    /// SMP guest execution epoch is currently active.
    ///
    /// Returns `Ok(false)` when the sandbox is single-vCPU, idle between guest
    /// calls, paused, cancelled, or finishing/settling the current epoch.
    pub fn signal_pv_irq(&self, vcpu_id: usize, vector: u8) -> Result<bool> {
        if hyperlight_common::layout::VcpuIpiControl::pv_irq_slot(vector).is_none() {
            return Err(new_error!("invalid PV IRQ vector {vector}"));
        }
        let Some(slot) = &self.slot else {
            return Ok(false);
        };
        let waker = {
            let st = slot.state.lock();
            match &st.mode {
                SmpScratchMode::Active { waker, .. } => waker.upgrade(),
                SmpScratchMode::Revoked | SmpScratchMode::Stopped { .. } => None,
            }
        };
        let Some(waker) = waker else {
            return Ok(false);
        };
        let epoch = waker.epoch();
        let Some(_permit) = epoch.enter_external_wake(vcpu_id)? else {
            return Ok(false);
        };
        if !waker.is_vcpu_online(vcpu_id) {
            return Err(new_error!("SMP vCPU {vcpu_id} is offline"));
        }
        match waker.deliver_external_pv_irq(vcpu_id, vector) {
            Ok(()) => Ok(true),
            Err(crate::HyperlightError::ExecutionCanceledByHost()) => Ok(false),
            Err(err) => Err(err),
        }
    }

    /// Run `f` against the `[0 .. arena_scratch_offset)` user scratch window.
    ///
    /// * During an active SMP epoch, acquires an [`Epoch`] copy permit (`copies > 0`
    ///   blocks `AllEffectsSettled -> Stopped` until `f` returns).
    /// * While the SMP machine is stopped and ready between epochs (such as post-`Halt`
    ///   host batch draining), tracks an in-flight reader so `PausedMachine`
    ///   `freeze_partition` and the next epoch transition wait for `f` to finish.
    /// * Returns `Ok(None)` when single-vCPU, finishing/settling an epoch, freezing or
    ///   paused, cancelled, or dropped.
    ///
    /// Copy between a host staging buffer and `HostSharedMemory` inside `f`, and run
    /// blocking OS syscalls outside `f`.
    pub fn with_user_scratch<R>(
        &self,
        offset: usize,
        len: usize,
        f: impl FnOnce(&HostSharedMemory, usize) -> Result<R>,
    ) -> Result<Option<R>> {
        let end = offset
            .checked_add(len)
            .ok_or_else(|| new_error!("user scratch range {offset:#x}+{len:#x} overflows"))?;
        let Some(slot) = &self.slot else {
            return Ok(None);
        };
        enum Dispatch<'a> {
            Stopped(StoppedFlightGuard<'a>),
            Active(Option<std::sync::Arc<dyn SmpEpochWaker>>),
        }
        let dispatch = {
            let mut st = slot.state.lock();
            if st.dropped {
                return Ok(None);
            }
            match &st.mode {
                SmpScratchMode::Revoked => return Ok(None),
                SmpScratchMode::Stopped { mem, limit, .. } => {
                    if end > *limit {
                        return Err(new_error!(
                            "user scratch access {offset:#x}+{len:#x} exceeds user scratch limit {limit:#x}"
                        ));
                    }
                    let cloned = mem.clone();
                    st.stopped_in_flight += 1;
                    Dispatch::Stopped(StoppedFlightGuard {
                        slot,
                        mem: Some(cloned),
                    })
                }
                SmpScratchMode::Active { waker, .. } => Dispatch::Active(waker.upgrade()),
            }
        };
        match dispatch {
            Dispatch::Stopped(guard) => {
                let mem = guard
                    .mem
                    .as_ref()
                    .ok_or_else(|| new_error!("missing stopped scratch window"))?;
                f(mem, offset).map(Some)
            }
            Dispatch::Active(Some(waker)) => {
                let Some(_permit) = waker.epoch().enter_external_copy() else {
                    return Ok(None);
                };
                let (scratch, limit) = waker.user_scratch();
                if end > limit {
                    return Err(new_error!(
                        "user scratch access {offset:#x}+{len:#x} exceeds user scratch limit {limit:#x}"
                    ));
                }
                f(&scratch, offset).map(Some)
            }
            Dispatch::Active(None) => Ok(None),
        }
    }
}

/// Persistent caller-facing interrupt handle across calls and 1-to-1 live moves.
#[cfg_attr(not(smp_backend), allow(dead_code))]
#[derive(Debug)]
pub(crate) struct SmpInterrupt {
    state: crate::hypervisor::InterruptHandleStateMachine,
    next_op: AtomicU64,
    slot: Mutex<InterruptSlot>,
    wake_slot: std::sync::Arc<SmpWakeSlot>,
    #[cfg(all(gdb, not(loom), smp_backend))]
    debug_session: Mutex<Option<std::sync::Weak<crate::hypervisor::gdb::smp::SmpDebugSession>>>,
}

struct OperationScope<'a> {
    interrupt: &'a SmpInterrupt,
    op_id: u64,
}

impl Drop for OperationScope<'_> {
    fn drop(&mut self) {
        self.interrupt.wake_slot.clear();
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

#[cfg_attr(not(smp_backend), allow(dead_code))]
impl SmpInterrupt {
    pub(crate) fn new() -> Self {
        Self {
            state: crate::hypervisor::InterruptHandleStateMachine::new(),
            next_op: AtomicU64::new(1),
            slot: Mutex::new(InterruptSlot::Idle),
            wake_slot: SmpWakeSlot::new(),
            #[cfg(all(gdb, not(loom), smp_backend))]
            debug_session: Mutex::new(None),
        }
    }

    pub(crate) fn wake_slot(&self) -> &std::sync::Arc<SmpWakeSlot> {
        &self.wake_slot
    }

    pub(crate) fn wake_handle(&self) -> SmpWakeHandle {
        SmpWakeHandle::from_slot(self.wake_slot.clone())
    }

    #[cfg(all(gdb, not(loom), smp_backend))]
    pub(crate) fn set_debug_session(
        &self,
        session: std::sync::Weak<crate::hypervisor::gdb::smp::SmpDebugSession>,
    ) {
        *self.debug_session.lock() = Some(session);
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
        self.wake_slot.mark_dropped();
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
    #[cfg_attr(not(any(test, all(kvm, target_arch = "x86_64"))), allow(dead_code))]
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
    #[cfg_attr(not(any(test, all(kvm, target_arch = "x86_64"))), allow(dead_code))]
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
    #[cfg_attr(not(any(test, all(kvm, target_arch = "x86_64"))), allow(dead_code))]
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
        self.wake_slot.clear();
        Ok(())
    }

    /// Optionally enter `DestinationBarrier(op_id)` before releasing caller input.
    #[cfg_attr(not(any(test, all(kvm, target_arch = "x86_64"))), allow(dead_code))]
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
    #[cfg_attr(not(any(test, all(kvm, target_arch = "x86_64"))), allow(dead_code))]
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
            self.wake_slot.clear();
            return true;
        };
        self.wake_slot.clear();
        #[cfg(all(gdb, not(loom), smp_backend))]
        if let Some(dbg) = self.debug_session.lock().as_ref().and_then(|w| w.upgrade()) {
            dbg.release_all_for_epoch_end();
        }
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

const IPI_REFILL_INTERVAL: Duration = Duration::from_micros(2);
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) const IPI_BURST_CAPACITY: u64 = 256;
const IPI_BURST_TOLERANCE: Duration = Duration::from_micros(2 * (IPI_BURST_CAPACITY - 1));

/// Per-target GCRA token bucket (`256`-IPI burst at `0 ns` delay, `500,000 IPIs/s` sustained).
#[cfg_attr(not(smp_backend), allow(dead_code))]
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct IpiPacer {
    tat: Option<Instant>,
}

impl IpiPacer {
    #[cfg_attr(not(smp_backend), allow(dead_code))]
    pub(crate) fn reset(&mut self) {
        self.tat = None;
    }

    #[cfg_attr(not(smp_backend), allow(dead_code))]
    pub(crate) fn acquire(&mut self, now: Instant, deadline: Instant) -> Result<Option<Instant>> {
        let base = self.tat.map_or(now, |tat| tat.max(now));
        let due = base.checked_sub(IPI_BURST_TOLERANCE).unwrap_or(now);
        if due >= deadline {
            return Err(new_error!("SMP execution timed out"));
        }
        self.tat = Some(
            base.checked_add(IPI_REFILL_INTERVAL)
                .ok_or_else(|| new_error!("SMP IPI pacer timestamp overflows"))?,
        );
        Ok((due > now).then_some(due))
    }
}

#[cfg(all(hvf, target_arch = "aarch64"))]
struct ArmedEpoch {
    seq: u64,
    deadline: Instant,
    timed_out: bool,
    epoch: std::sync::Weak<Epoch>,
    kicks: std::sync::Weak<dyn EpochKicker>,
}

#[cfg(all(hvf, target_arch = "aarch64"))]
struct WatchdogState {
    next_seq: u64,
    armed: Option<ArmedEpoch>,
    sleeping_until: Option<Instant>,
    shutdown: bool,
}

#[cfg(all(hvf, target_arch = "aarch64"))]
struct WatchdogShared {
    state: parking_lot::Mutex<WatchdogState>,
    cv: parking_lot::Condvar,
}

/// Persistent deadline watchdog thread shared across all epochs of an SMP machine.
#[cfg(all(hvf, target_arch = "aarch64"))]
pub(crate) struct DeadlineWatchdog {
    shared: std::sync::Arc<WatchdogShared>,
    thread: Option<std::thread::JoinHandle<()>>,
}

#[cfg(all(hvf, target_arch = "aarch64"))]
pub(crate) struct WatchdogArmGuard {
    shared: std::sync::Arc<WatchdogShared>,
    seq: u64,
    disarmed: bool,
}

#[cfg(all(hvf, target_arch = "aarch64"))]
impl WatchdogArmGuard {
    pub(crate) fn disarm(&mut self) -> bool {
        if self.disarmed {
            return false;
        }
        self.disarmed = true;
        let mut state = self.shared.state.lock();
        if state.armed.as_ref().is_some_and(|a| a.seq == self.seq) {
            return state.armed.take().is_some_and(|a| a.timed_out);
        }
        false
    }
}

#[cfg(all(hvf, target_arch = "aarch64"))]
impl Drop for WatchdogArmGuard {
    fn drop(&mut self) {
        let _ = self.disarm();
    }
}

#[cfg(all(hvf, target_arch = "aarch64"))]
impl DeadlineWatchdog {
    pub(crate) fn new() -> Self {
        Self {
            shared: std::sync::Arc::new(WatchdogShared {
                state: parking_lot::Mutex::new(WatchdogState {
                    next_seq: 0,
                    armed: None,
                    sleeping_until: None,
                    shutdown: false,
                }),
                cv: parking_lot::Condvar::new(),
            }),
            thread: None,
        }
    }

    pub(crate) fn arm(
        &mut self,
        deadline: Instant,
        epoch: &std::sync::Arc<Epoch>,
        kicks: std::sync::Weak<dyn EpochKicker>,
    ) -> Result<WatchdogArmGuard> {
        if self.thread.is_none() {
            let shared = self.shared.clone();
            let handle = std::thread::Builder::new()
                .name("hl-smp-wd".into())
                .spawn(move || watchdog_loop(shared))
                .map_err(|e| new_error!("spawn SMP deadline watchdog: {e}"))?;
            self.thread = Some(handle);
        }
        let seq = {
            let mut state = self.shared.state.lock();
            state.next_seq = state.next_seq.wrapping_add(1);
            let seq = state.next_seq;
            state.armed = Some(ArmedEpoch {
                seq,
                deadline,
                timed_out: false,
                epoch: std::sync::Arc::downgrade(epoch),
                kicks,
            });
            if state
                .sleeping_until
                .is_none_or(|wake_at| deadline < wake_at)
            {
                self.shared.cv.notify_one();
            }
            seq
        };
        Ok(WatchdogArmGuard {
            shared: self.shared.clone(),
            seq,
            disarmed: false,
        })
    }
}

#[cfg(all(hvf, target_arch = "aarch64"))]
impl Drop for DeadlineWatchdog {
    fn drop(&mut self) {
        {
            let mut state = self.shared.state.lock();
            state.armed = None;
            state.shutdown = true;
            self.shared.cv.notify_all();
        }
        if let Some(handle) = self.thread.take() {
            let _ = handle.join();
        }
    }
}

#[cfg(all(hvf, target_arch = "aarch64"))]
fn watchdog_loop(shared: std::sync::Arc<WatchdogShared>) {
    let mut state = shared.state.lock();
    loop {
        if state.shutdown {
            return;
        }
        match &mut state.armed {
            None => {
                state.sleeping_until = None;
                shared.cv.wait(&mut state);
            }
            Some(armed) if armed.timed_out => {
                state.sleeping_until = None;
                shared.cv.wait(&mut state);
            }
            Some(armed) => {
                let deadline = armed.deadline;
                if Instant::now() < deadline {
                    state.sleeping_until = Some(deadline);
                    let _ = shared.cv.wait_until(&mut state, deadline);
                    state.sleeping_until = None;
                    continue;
                }
                let epoch = armed.epoch.clone();
                let kicks = armed.kicks.clone();
                armed.timed_out = true;
                state.sleeping_until = None;
                drop(state);
                if let (Some(epoch), Some(kicks)) = (epoch.upgrade(), kicks.upgrade()) {
                    let _ = epoch.cancel_runs(Instant::now() + Duration::from_secs(2), |mask| {
                        kicks.send_kick(mask)
                    });
                }
                state = shared.state.lock();
            }
        }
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
        let bsp = epoch.admit(0, ()).unwrap();
        let ap = epoch.admit(1, ()).unwrap();
        assert!(epoch.wake(2).is_err());
        epoch.wake(0).unwrap();
        assert_eq!(bsp.wait_parked(None).unwrap(), ParkExit::Woken);
        assert_eq!(
            bsp.wait_parked(Some(Instant::now())).unwrap(),
            ParkExit::Deadline
        );
        epoch.wake(1).unwrap();
        assert_eq!(ap.wait_parked(None).unwrap(), ParkExit::Woken);
        assert_eq!(
            ap.wait_parked(Some(Instant::now())).unwrap(),
            ParkExit::Deadline
        );
        assert!(epoch.wait_for_parked_aps(1 << 1, Instant::now()).is_err());
        epoch.close();
        assert_eq!(bsp.wait_parked(None).unwrap(), ParkExit::Closed);
        assert_eq!(ap.wait_parked(None).unwrap(), ParkExit::Closed);
        assert!(epoch.wake(0).is_err());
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
    fn dormant_park_coalescing_and_persistent_ap_pool_lifecycle() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicUsize, Ordering};

        #[derive(Debug)]
        struct TestSlot {
            online: bool,
            runs: usize,
            woken_count: usize,
            last_tid: Option<std::thread::ThreadId>,
        }

        fn ap_runner(
            ap_id: u8,
            slot: &mut TestSlot,
            epoch: Arc<Epoch>,
            worker: Worker<'static, ()>,
        ) -> Result<ParkExit> {
            let abort = epoch.arm_abort_guard();
            assert_eq!(ap_id, 1);
            slot.runs += 1;
            let tid = std::thread::current().id();
            if let Some(prev) = slot.last_tid {
                assert_eq!(prev, tid, "AP must reuse its persistent resident OS thread");
            }
            slot.last_tid = Some(tid);
            let mut worker = worker.with_lease(&mut slot.woken_count);
            let mut saw_wake = false;
            loop {
                match worker.wait_parked(None)? {
                    ParkExit::Closed => break,
                    ParkExit::Woken => {
                        saw_wake = true;
                        let _ = worker.cycle(
                            || (),
                            |(), count| {
                                **count += 1;
                            },
                        );
                    }
                    ParkExit::Deadline => unreachable!("untimed park cannot expire"),
                }
            }
            if epoch.killed() {
                return Err(crate::HyperlightError::ExecutionCanceledByHost());
            }
            let settled = worker.settle_effects(|| {})?;
            settled.mark_stopped()?;
            abort.disarm();
            Ok(if saw_wake {
                ParkExit::Woken
            } else {
                ParkExit::Closed
            })
        }

        let host = ExclusiveSharedMemory::new(page_size::get())
            .unwrap()
            .build()
            .0;
        let deadline = Instant::now() + Duration::from_secs(2);
        let pool = ApPool::new(1, ap_runner);
        let mut slot = Some(TestSlot {
            online: false,
            runs: 0,
            woken_count: 0,
            last_tid: None,
        });

        // Epoch 1: Start offline AP 1 via `start_offline`, wake it, settle, and reclaim.
        let epoch1 = Arc::new(Epoch::new(2, &host).unwrap());
        let bsp1 = epoch1.admit(0, ()).unwrap();
        pool.stage_dormant(1, slot.take().unwrap(), epoch1.clone())
            .unwrap();
        let handle = pool.handle();
        assert!(
            handle
                .start_offline(
                    1,
                    |s| !s.online,
                    |s, ep| {
                        s.online = true;
                        ep.admit_arc(1, ())
                    },
                )
                .is_ok()
        );
        // Duplicate StartVcpu on an already-running AP is rejected cleanly.
        assert!(
            handle
                .start_offline(1, |s| !s.online, |_, ep| ep.admit_arc(1, ()))
                .is_err()
        );
        let pre1 = match epoch1.prepare_ipi(1, 0xf3).unwrap() {
            IpiPrep::Send { pre_gen } => pre_gen,
            IpiPrep::Coalesced(_) => panic!("initial IPI must not coalesce"),
        };
        assert!(
            epoch1
                .wake_or_activate(1, Some((0xf3, pre1)))
                .unwrap()
                .is_none()
        );
        // Wait until AP 1 consumes the wake, completes its cycle, and re-parks.
        while {
            let s = epoch1.state.lock();
            s.run_gen[1] < 1 || (s.indefinitely_parked & (1 << 1)) == 0
        } {
            std::thread::yield_now();
        }
        epoch1.finish_runs(deadline, |_| Ok(())).unwrap();
        bsp1.settle_effects(|| {}).unwrap().mark_stopped().unwrap();
        pool.reclaim_all(|id, reclaimed, outcome| {
            assert_eq!(id, 1);
            assert!(matches!(
                outcome,
                Some(ApRunOutcome::Completed(Ok(ParkExit::Woken)))
            ));
            slot = Some(reclaimed);
        });
        assert_eq!(epoch1.verify_all_stopped().unwrap(), 0);
        let first_tid = slot.as_ref().unwrap().last_tid.unwrap();
        assert_eq!(slot.as_ref().unwrap().runs, 1);
        assert_eq!(slot.as_ref().unwrap().woken_count, 1);

        // Epoch 2: Untimed-parked AP 1 stays dormant when BSP 0 never wakes it (0 thread runs).
        let epoch2 = Arc::new(Epoch::new(2, &host).unwrap());
        let bsp2 = epoch2.admit(0, ()).unwrap();
        epoch2.register_dormant(1).unwrap();
        assert!(epoch2.admit(1, ()).is_err());
        pool.stage_dormant(1, slot.take().unwrap(), epoch2.clone())
            .unwrap();
        // Dormant AP immediately satisfies `wait_for_parked_aps` without waking.
        epoch2.wait_for_parked_aps(1 << 1, deadline).unwrap();
        epoch2.finish_runs(deadline, |_| Ok(())).unwrap();
        bsp2.settle_effects(|| {}).unwrap().mark_stopped().unwrap();
        pool.reclaim_all(|_, reclaimed, outcome| {
            assert!(outcome.is_none(), "dormant AP must not run");
            slot = Some(reclaimed);
        });
        assert_eq!(epoch2.verify_all_stopped().unwrap(), 0);
        assert_eq!(slot.as_ref().unwrap().runs, 1);

        // Epoch 3: Dormant AP 1 woken mid-epoch coalesces duplicate vector before entry and reuses thread.
        let epoch3 = Arc::new(Epoch::new(2, &host).unwrap());
        let bsp3 = epoch3.admit(0, ()).unwrap();
        epoch3.register_dormant(1).unwrap();
        pool.stage_dormant(1, slot.take().unwrap(), epoch3.clone())
            .unwrap();
        let pre3 = match epoch3.prepare_ipi(1, 0xf3).unwrap() {
            IpiPrep::Send { pre_gen } => pre_gen,
            IpiPrep::Coalesced(_) => panic!("unlatched vector must send"),
        };
        let activated = epoch3
            .wake_or_activate(1, Some((0xf3, pre3)))
            .unwrap()
            .expect("dormant AP must activate on open-epoch wake");
        // Before AP 1 runs and consumes `wakes`, a second 0xf3 is coalesced, while 0xf1 is not.
        assert!(matches!(
            epoch3.prepare_ipi(1, 0xf3).unwrap(),
            IpiPrep::Coalesced(None)
        ));
        assert!(matches!(
            epoch3.prepare_ipi(1, 0xf1).unwrap(),
            IpiPrep::Send { pre_gen: Some(0) }
        ));
        handle.activate_dormant(1, activated);
        while {
            let s = epoch3.state.lock();
            s.run_gen[1] < 1 || (s.indefinitely_parked & (1 << 1)) == 0
        } {
            std::thread::yield_now();
        }
        assert!(matches!(
            epoch3.prepare_ipi(1, 0xf3).unwrap(),
            IpiPrep::Send { pre_gen: Some(1) }
        ));
        epoch3.finish_runs(deadline, |_| Ok(())).unwrap();
        bsp3.settle_effects(|| {}).unwrap().mark_stopped().unwrap();
        pool.reclaim_all(|_, reclaimed, outcome| {
            assert!(matches!(
                outcome,
                Some(ApRunOutcome::Completed(Ok(ParkExit::Woken)))
            ));
            slot = Some(reclaimed);
        });
        assert_eq!(epoch3.verify_all_stopped().unwrap(), 0);
        assert_eq!(slot.as_ref().unwrap().runs, 2);
        assert_eq!(slot.as_ref().unwrap().woken_count, 2);
        assert_eq!(slot.as_ref().unwrap().last_tid, Some(first_tid));

        // Epoch 4: Late wake arriving during `Finishing` keeps AP 1 dormant and retains `wakes`.
        let epoch4 = Arc::new(Epoch::new(2, &host).unwrap());
        let bsp4 = epoch4.admit(0, ()).unwrap();
        epoch4.register_dormant(1).unwrap();
        pool.stage_dormant(1, slot.take().unwrap(), epoch4.clone())
            .unwrap();
        epoch4.finish_runs(deadline, |_| Ok(())).unwrap();
        let pre4 = match epoch4.prepare_ipi(1, 0xf3).unwrap() {
            IpiPrep::Send { pre_gen } => pre_gen,
            IpiPrep::Coalesced(_) => panic!("expected Send during Finishing"),
        };
        assert!(
            epoch4
                .wake_or_activate(1, Some((0xf3, pre4)))
                .unwrap()
                .is_none()
        );
        bsp4.settle_effects(|| {}).unwrap().mark_stopped().unwrap();
        pool.reclaim_all(|_, reclaimed, outcome| {
            assert!(outcome.is_none());
            slot = Some(reclaimed);
        });
        assert_eq!(epoch4.verify_all_stopped().unwrap(), 1 << 1);
        assert_eq!(slot.as_ref().unwrap().runs, 2);

        // Epoch 5: `stage_running` + `pace_until` fast path and early wake on `kill_active` and `cancel_runs`.
        let epoch5 = Arc::new(Epoch::new(2, &host).unwrap());
        epoch5.pace_until(Instant::now()).unwrap();
        let ap_worker5 = epoch5.admit_arc(1, ()).unwrap();
        pool.ensure_spawned(1).unwrap();
        pool.stage_running(1, slot.take().unwrap(), epoch5.clone(), ap_worker5)
            .unwrap();
        let entered_pace = Arc::new(AtomicUsize::new(0));
        let ep_pace = epoch5.clone();
        let entered_pace_tx = entered_pace.clone();
        let pacer_join = std::thread::spawn(move || {
            entered_pace_tx.store(1, Ordering::Release);
            ep_pace.pace_until(Instant::now() + Duration::from_secs(5))
        });
        while entered_pace.load(Ordering::Acquire) == 0 {
            std::thread::yield_now();
        }
        assert!(epoch5.kill_active());
        assert!(matches!(
            pacer_join.join().unwrap(),
            Err(crate::HyperlightError::ExecutionCanceledByHost())
        ));
        pool.reclaim_all(|_, reclaimed, outcome| {
            assert!(matches!(
                outcome,
                Some(ApRunOutcome::Completed(Err(
                    crate::HyperlightError::ExecutionCanceledByHost()
                )))
            ));
            slot = Some(reclaimed);
        });
        assert!(slot.is_some());

        let epoch_cancel = Arc::new(Epoch::new(2, &host).unwrap());
        let entered_cancel_pace = Arc::new(AtomicUsize::new(0));
        let ep_cancel_pace = epoch_cancel.clone();
        let entered_cancel_tx = entered_cancel_pace.clone();
        let cancel_pacer_join = std::thread::spawn(move || {
            entered_cancel_tx.store(1, Ordering::Release);
            ep_cancel_pace.pace_until(Instant::now() + Duration::from_secs(5))
        });
        while entered_cancel_pace.load(Ordering::Acquire) == 0 {
            std::thread::yield_now();
        }
        epoch_cancel.cancel_runs(deadline, |_| Ok(())).unwrap();
        assert!(matches!(
            cancel_pacer_join.join().unwrap(),
            Err(crate::HyperlightError::ExecutionCanceledByHost())
        ));

        // Verify resident AP panic recovery returns the slot and preserves payload.
        let panic_pool = ApPool::new(1, |_id, s: &mut usize, _ctx: (), _w| -> Result<()> {
            *s += 1;
            if *s == 1 {
                panic!("synthetic AP callback panic");
            }
            Ok(())
        });
        let epoch6 = Arc::new(Epoch::new(2, &host).unwrap());
        let ap_worker6 = epoch6.admit_arc(1, ()).unwrap();
        panic_pool.stage_running(1, 0usize, (), ap_worker6).unwrap();
        let mut recovered = None;
        panic_pool.reclaim_all(|_, val, outcome| {
            match outcome {
                Some(ApRunOutcome::Panicked(payload)) => {
                    let msg = payload.downcast_ref::<&'static str>().copied();
                    assert_eq!(msg, Some("synthetic AP callback panic"));
                }
                _ => panic!("expected Panicked outcome"),
            }
            recovered = Some(val);
        });
        assert_eq!(recovered, Some(1));
    }

    #[test]
    fn cancel_runs_while_active_aborts_epoch_and_wakes_parked_ap_cleanly() {
        use std::sync::Arc;

        use crate::hypervisor::InterruptHandle;

        struct Kicker;
        impl EpochKicker for Kicker {
            fn send_kick(&self, _mask: u8) -> Result<()> {
                Ok(())
            }
            fn tombstone_kicks(&self) {}
        }

        let host = ExclusiveSharedMemory::new(page_size::get())
            .unwrap()
            .build()
            .0;
        let deadline = Instant::now() + Duration::from_secs(2);

        // 1. Watchdog-style `cancel_runs` while `finishing == false` and AP 1 is parked:
        //    sets `aborted = true`, `killed = false`, wakes AP 1 with `ParkExit::Closed`,
        //    and maps `settle_and_stop_or_cancel` to `ExecutionCanceledByHost`.
        let epoch = Arc::new(Epoch::new(2, &host).unwrap());
        let _bsp = epoch.admit(0, ()).unwrap();
        let pool = ApPool::new(1, |_id, slot: &mut usize, ep: Arc<Epoch>, worker| {
            let abort = ep.arm_abort_guard();
            *slot += 1;
            match worker.wait_parked(None)? {
                ParkExit::Closed => {
                    assert!(ep.aborted(), "cancel_runs from Active must set aborted");
                    assert!(!ep.killed(), "non-kill cancel_runs must leave killed false");
                    assert!(!ep.is_finishing_or_settled());
                    let _ = worker.settle_and_stop_or_cancel(abort, || {})?;
                    Ok(())
                }
                other => panic!("unexpected park exit {other:?}"),
            }
        });
        let ap1 = epoch.admit_arc(1, ()).unwrap();
        pool.stage_running(1, 0usize, epoch.clone(), ap1).unwrap();
        while epoch.state.lock().indefinitely_parked & (1 << 1) == 0 {
            std::thread::yield_now();
        }
        assert!(!epoch.is_finishing_or_settled());
        epoch.cancel_runs(deadline, |_| Ok(())).unwrap();
        assert!(epoch.aborted());
        assert!(!epoch.killed());

        let mut reclaimed = None;
        pool.reclaim_all(|id, val, outcome| {
            assert_eq!(id, 1);
            assert!(
                matches!(
                    outcome,
                    Some(ApRunOutcome::Completed(Err(
                        crate::HyperlightError::ExecutionCanceledByHost()
                    )))
                ),
                "expected ExecutionCanceledByHost outcome on watchdog cancel_runs"
            );
            reclaimed = Some(val);
        });
        assert_eq!(reclaimed, Some(1));
        assert!(epoch.verify_all_stopped().is_err());
        // Post-cancel `InExit` helpers map closed/aborted epochs to `ExecutionCanceledByHost`,
        // while invalid vCPU targets still surface target errors first.
        assert!(epoch.prepare_ipi(2, 33).is_err());
        assert!(
            !matches!(
                epoch.prepare_ipi(2, 33),
                Err(crate::HyperlightError::ExecutionCanceledByHost())
            ),
            "out-of-range target 2 must fail target validation before ExecutionCanceledByHost"
        );
        assert!(epoch.prepare_ipi(99, 33).is_err());
        assert!(matches!(
            epoch.prepare_ipi(0, 33),
            Err(crate::HyperlightError::ExecutionCanceledByHost())
        ));
        assert!(matches!(
            epoch.prepare_ipi(1, 33),
            Err(crate::HyperlightError::ExecutionCanceledByHost())
        ));
        assert!(matches!(
            epoch.wake_or_activate(0, None),
            Err(crate::HyperlightError::ExecutionCanceledByHost())
        ));
        assert!(matches!(
            epoch.wake_or_activate(1, None),
            Err(crate::HyperlightError::ExecutionCanceledByHost())
        ));
        assert!(matches!(
            epoch.enter_window_copy(),
            Err(crate::HyperlightError::ExecutionCanceledByHost())
        ));
        assert!(matches!(
            epoch.pace_until(Instant::now() + Duration::from_secs(1)),
            Err(crate::HyperlightError::ExecutionCanceledByHost())
        ));

        // 2. Caller `InterruptHandle::kill()` keeps `killed == true` and `aborted == false`.
        let epoch_kill = Arc::new(Epoch::new(2, &host).unwrap());
        let handle = Arc::new(SmpInterrupt::new());
        let caller: Arc<dyn InterruptHandle> = handle.clone();
        let kicks: Arc<dyn EpochKicker> = Arc::new(Kicker);
        let err = handle
            .operation(|op_id| {
                handle.activate(op_id, Arc::downgrade(&epoch_kill), Arc::downgrade(&kicks))?;
                assert!(caller.kill());
                Ok(())
            })
            .unwrap_err();
        assert!(matches!(
            err,
            crate::HyperlightError::ExecutionCanceledByHost()
        ));
        assert!(epoch_kill.killed());
        assert!(!epoch_kill.aborted());
        assert!(matches!(
            epoch_kill.enter_window_copy(),
            Err(crate::HyperlightError::ExecutionCanceledByHost())
        ));
        assert!(matches!(
            epoch_kill.prepare_ipi(1, 33),
            Err(crate::HyperlightError::ExecutionCanceledByHost())
        ));

        // 3. Watchdog `cancel_runs` firing after BSP `mark_stopped()` (`bsp_result = Ok(())`)
        //    but before `verify_all_stopped()` latches `finished_frozen`: `settled_wakes` is
        //    `Err`, so `timed_out && (bsp_result.is_err() || settled_wakes.is_err())` surfaces
        //    the timeout error instead of `"SMP epoch did not reach Frozen..."`.
        let epoch_late_wd = Arc::new(Epoch::new(2, &host).unwrap());
        let bsp_late = epoch_late_wd.admit(0, ()).unwrap();
        epoch_late_wd.register_dormant(1).unwrap();
        let bsp_result: Result<()> = (|| {
            let abort = epoch_late_wd.arm_abort_guard();
            epoch_late_wd.finish_runs(deadline, |_| Ok(()))?;
            let mut settled = bsp_late.settle_effects(|| {})?;
            settled.complete_once(|_| Ok(()))?;
            let _ = settled.mark_stopped()?;
            abort.disarm();
            Ok(())
        })();
        assert!(bsp_result.is_ok());
        // Watchdog fires right before `verify_all_stopped()`.
        epoch_late_wd.cancel_runs(deadline, |_| Ok(())).unwrap();
        let timed_out = true;
        let settled_wakes = epoch_late_wd.verify_all_stopped();
        assert!(settled_wakes.is_err());
        assert!(timed_out && (bsp_result.is_err() || settled_wakes.is_err()));
    }

    #[test]
    fn bsp_park_and_per_vcpu_parkers_wake_without_cross_talk() {
        use std::sync::Arc;

        let host = ExclusiveSharedMemory::new(page_size::get())
            .unwrap()
            .build()
            .0;
        let epoch = Arc::new(Epoch::new(4, &host).unwrap());
        let deadline = Instant::now() + Duration::from_secs(5);
        assert!(epoch.register_dormant(0).is_err());

        let mut bsp = epoch.admit(0, ()).unwrap();
        let ap1 = epoch.admit_arc(1, ()).unwrap();
        let ap2 = epoch.admit_arc(2, ()).unwrap();
        epoch.register_dormant(3).unwrap();

        let e_ap2 = epoch.clone();
        let ap2_thread = std::thread::spawn(move || {
            let abort = e_ap2.arm_abort_guard();
            assert_eq!(ap2.wait_parked(None).unwrap(), ParkExit::Closed);
            ap2.settle_and_stop_or_cancel(abort, || {})
        });
        epoch
            .wait_for_parked_aps(1 << 2, Instant::now() + Duration::from_secs(2))
            .unwrap();

        let e_ap1 = epoch.clone();
        let ap1_thread = std::thread::spawn(move || {
            let abort = e_ap1.arm_abort_guard();
            // Wait until BSP 0 is parked on `parkers[0]`.
            e_ap1
                .wait_for_parked_aps(1 << 0, Instant::now() + Duration::from_secs(2))
                .unwrap();
            let pre_gen = match e_ap1.prepare_ipi(0, 0xf3).unwrap() {
                IpiPrep::Send { pre_gen } => pre_gen,
                IpiPrep::Coalesced(_) => panic!("initial 0xf3 to parked BSP must send"),
            };
            assert!(pre_gen.is_some());
            assert!(
                e_ap1
                    .wake_or_activate(0, Some((0xf3, pre_gen)))
                    .unwrap()
                    .is_none()
            );
            // Duplicate `0xf3` before BSP re-enters `cycle` coalesces in `latched_irr[0]`.
            assert!(matches!(
                e_ap1.prepare_ipi(0, 0xf3).unwrap(),
                IpiPrep::Coalesced(None)
            ));
            assert_eq!(ap1.wait_parked(None).unwrap(), ParkExit::Closed);
            ap1.settle_and_stop_or_cancel(abort, || {})
        });

        let bsp_abort = epoch.arm_abort_guard();
        assert_eq!(bsp.wait_parked(None).unwrap(), ParkExit::Woken);
        // Entering `cycle` clears `latched_irr[0]`.
        bsp.cycle(|| (), |(), _| ()).unwrap();
        // A late `SendIpi(0, 0xf3)` arriving before BSP halts without re-parking
        // must not leak `wakes & 1` out of `verify_all_stopped()`.
        let pre_gen = match epoch.prepare_ipi(0, 0xf3).unwrap() {
            IpiPrep::Send { pre_gen } => pre_gen,
            IpiPrep::Coalesced(_) => panic!("post-cycle 0xf3 must send"),
        };
        assert!(
            epoch
                .wake_or_activate(0, Some((0xf3, pre_gen)))
                .unwrap()
                .is_none()
        );

        epoch
            .wait_for_parked_aps((1 << 1) | (1 << 2), Instant::now() + Duration::from_secs(2))
            .unwrap();
        epoch.finish_runs(deadline, |_| Ok(())).unwrap();
        let settled = bsp.settle_effects(|| {}).unwrap();
        settled.mark_stopped().unwrap();
        bsp_abort.disarm();

        ap1_thread.join().unwrap().unwrap();
        ap2_thread.join().unwrap().unwrap();
        let settled_wakes = epoch.verify_all_stopped().unwrap();
        assert_eq!(settled_wakes, 0);

        // `try_wake_parked_only` returns `Ok(None)` without mutating `wakes`
        // when target is active (`Admitted` outside `wait_parked`, `InRun`, or `InExit`),
        // and returns `Ok(Some(...))` only when `parked_mask` or `dormant_mask` holds `id`.
        let epoch2 = Arc::new(Epoch::new(3, &host).unwrap());
        let mut w0 = epoch2.admit(0, ()).unwrap();
        epoch2.register_dormant(2).unwrap();
        assert!(epoch2.try_wake_parked_only(0).unwrap().is_none());
        let in_exit = w0
            .cycle(|| (), |(), _| epoch2.try_wake_parked_only(0).unwrap())
            .unwrap();
        assert!(in_exit.is_none());
        assert_eq!(
            w0.wait_parked(Some(Instant::now())).unwrap(),
            ParkExit::Deadline,
            "try_wake_parked_only on active vCPU must not leave a stale wakes bit"
        );
        let promoted = epoch2.try_wake_parked_only(2).unwrap();
        assert!(matches!(promoted, Some(Some(_))));
        let w2 = promoted.unwrap().unwrap();
        assert_eq!(w2.wait_parked(None).unwrap(), ParkExit::Woken);
    }

    #[test]
    fn smp_wake_handle_validation_and_quiescence() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct MockWaker {
            epoch: Arc<Epoch>,
            scratch: parking_lot::Mutex<HostSharedMemory>,
            limit: usize,
            online: u8,
            delivered: AtomicUsize,
        }

        impl SmpEpochWaker for MockWaker {
            fn epoch(&self) -> &Arc<Epoch> {
                &self.epoch
            }

            fn is_vcpu_online(&self, vcpu_id: usize) -> bool {
                vcpu_id < 8 && (self.online & (1 << vcpu_id)) != 0
            }

            fn deliver_external_pv_irq(&self, vcpu_id: usize, vector: u8) -> Result<()> {
                self.delivered.fetch_add(1, Ordering::SeqCst);
                if let IpiPrep::Send { pre_gen } = self.epoch.prepare_ipi(vcpu_id, vector)? {
                    let _ = self
                        .epoch
                        .wake_or_activate(vcpu_id, Some((vector, pre_gen)))?;
                }
                Ok(())
            }

            fn user_scratch(&self) -> (HostSharedMemory, usize) {
                (self.scratch.lock().clone(), self.limit)
            }
        }

        // 1. Inactive handle (`Single` sandbox): rejects `< 32`, returns `Ok(false)` / `Ok(None)`.
        let inactive = SmpWakeHandle::inactive();
        assert!(inactive.signal_pv_irq(0, 31).is_err());
        assert!(!inactive.signal_pv_irq(0, 0xf4).unwrap());
        assert!(
            inactive
                .with_user_scratch(usize::MAX, 1, |_, _| Ok(()))
                .is_err()
        );
        assert!(
            inactive
                .with_user_scratch(0, 64, |_, _| Ok(1u32))
                .unwrap()
                .is_none()
        );

        // 2. SMP wake slot before activation, during active epoch, during `Finishing`, and after drop.
        let page = page_size::get();
        let host = ExclusiveSharedMemory::new(2 * page).unwrap().build().0;
        let bounded = host.bounded(0..page).unwrap();
        let interrupt = SmpInterrupt::new();
        let handle = interrupt.wake_handle();
        assert!(!handle.signal_pv_irq(0, 0xf4).unwrap());
        assert!(
            handle
                .with_user_scratch(0, 64, |_, _| Ok(1u32))
                .unwrap()
                .is_none()
        );

        let epoch = Arc::new(Epoch::new(3, &host).unwrap());
        let bsp = epoch.admit(0, ()).unwrap();
        epoch.register_dormant(1).unwrap();
        let waker = Arc::new(MockWaker {
            epoch: epoch.clone(),
            scratch: parking_lot::Mutex::new(bounded),
            limit: page,
            online: 0b011, // vCPU 0 and 1 online, vCPU 2 offline
            delivered: AtomicUsize::new(0),
        });
        let dyn_waker: Arc<dyn SmpEpochWaker> = waker.clone();
        let guard = interrupt.wake_slot().activate(Arc::downgrade(&dyn_waker));

        // Invalid vector, out-of-range vCPU, offline vCPU, and out-of-bounds scratch return `Err`.
        assert!(handle.signal_pv_irq(0, 0).is_err());
        assert!(handle.signal_pv_irq(3, 0xf4).is_err());
        assert!(handle.signal_pv_irq(2, 0xf4).is_err());
        assert!(
            handle
                .with_user_scratch(page - 4, 8, |_, _| Ok(()))
                .is_err()
        );

        // Atomic + slice user-scratch operations succeed strictly inside `[0 .. limit)`,
        // and bounded `HostSharedMemory` also rejects any direct access at `>= limit`.
        let prev = handle
            .with_user_scratch(64, 64, |mem, off| {
                mem.store_atomic::<std::sync::atomic::AtomicU32>(off, 1, Ordering::SeqCst)?;
                let old =
                    mem.swap_atomic::<std::sync::atomic::AtomicU32>(off, 0, Ordering::SeqCst)?;
                let seq = mem.fetch_add_atomic::<std::sync::atomic::AtomicU32>(
                    off + 4,
                    7,
                    Ordering::AcqRel,
                )?;
                assert_eq!(seq, 0);
                assert_eq!(
                    mem.compare_exchange_atomic::<std::sync::atomic::AtomicU32>(
                        off + 4,
                        7,
                        9,
                        Ordering::AcqRel,
                        Ordering::Acquire,
                    )?,
                    Ok(7)
                );
                mem.copy_from_slice(b"hsrg", off + 16)?;
                let mut rx = [0u8; 4];
                mem.copy_to_slice(&mut rx, off + 16)?;
                assert_eq!(&rx, b"hsrg");
                assert!(mem.read::<u8>(page).is_err());
                Ok(old)
            })
            .unwrap();
        assert_eq!(prev, Some(1));

        // Wakes parked BSP 0 cleanly during `Active`.
        assert!(handle.signal_pv_irq(0, 0xf4).unwrap());
        assert_eq!(waker.delivered.load(Ordering::SeqCst), 1);
        assert_eq!(bsp.wait_parked(None).unwrap(), ParkExit::Woken);

        // Once `finish_runs` begins (`is_finishing_or_settled() == true`), `signal_pv_irq`
        // and `with_user_scratch` return `Ok(false)` / `Ok(None)`.
        epoch
            .finish_runs(Instant::now() + Duration::from_secs(2), |_| Ok(()))
            .unwrap();
        assert!(!handle.signal_pv_irq(0, 0xf4).unwrap());
        assert!(
            handle
                .with_user_scratch(0, 64, |_, _| Ok(1u32))
                .unwrap()
                .is_none()
        );
        assert_eq!(waker.delivered.load(Ordering::SeqCst), 1);

        let settled = bsp
            .settle_effects(|| interrupt.wake_slot().clear())
            .unwrap();
        settled.mark_stopped().unwrap();
        drop(guard);
        assert_eq!(epoch.verify_all_stopped().unwrap(), 0);
        assert!(!handle.signal_pv_irq(0, 0xf4).unwrap());
        assert!(
            handle
                .with_user_scratch(0, 64, |_, _| Ok(1u32))
                .unwrap()
                .is_none()
        );

        // Once `set_stopped` publishes the stopped ready window (for post-`Halt`
        // host callbacks), `with_user_scratch` succeeds while `signal_pv_irq` stays
        // `Ok(false)`, and `revoke` / `mark_dropped` cuts off access before `freeze_partition`.
        let stopped_bounded = host.bounded(0..page).unwrap();
        interrupt
            .wake_slot()
            .set_stopped(stopped_bounded, (0x1000_0000, page), false);
        let user_handle =
            crate::hypervisor::UserScratchHandle::from_slot_for_test(interrupt.wake_handle());
        assert_eq!(user_handle.gpa_bounds(), Some((0x1000_0000, page)));
        assert!(!handle.signal_pv_irq(0, 0xf4).unwrap());
        let flushed = user_handle
            .with_user_scratch(64 + 16, 4, |mem, off| {
                let mut tx = [0u8; 4];
                mem.copy_to_slice(&mut tx, off)?;
                Ok(tx)
            })
            .unwrap();
        assert_eq!(flushed, Some(*b"hsrg"));
        assert!(
            user_handle
                .with_user_scratch(page, 1, |_, _| Ok(()))
                .is_err()
        );

        interrupt.wake_slot().revoke(true);
        assert_eq!(user_handle.generation(), 1);
        assert_eq!(user_handle.gpa_bounds(), None);
        assert!(
            user_handle
                .with_user_scratch(0, 4, |_, _| Ok(()))
                .unwrap()
                .is_none()
        );
        interrupt.mark_dropped();
        assert_eq!(user_handle.gpa_bounds(), None);
    }

    #[cfg(not(loom))]
    #[test]
    fn debug_copy_fence_drains_and_blocks_external_copies() {
        let host = ExclusiveSharedMemory::new(page_size::get())
            .unwrap()
            .build()
            .0;
        let epoch = std::sync::Arc::new(Epoch::new(2, &host).unwrap());
        let permit = epoch.enter_external_copy().unwrap();
        let (tx, rx) = std::sync::mpsc::channel();
        let e2 = epoch.clone();
        let waiter = std::thread::spawn(move || {
            let fence = e2.fence_copies_for_debug();
            tx.send(()).unwrap();
            assert!(e2.enter_external_copy().is_none());
            drop(fence);
        });
        assert!(rx.recv_timeout(Duration::from_millis(20)).is_err());
        drop(permit);
        rx.recv_timeout(Duration::from_secs(2)).unwrap();
        waiter.join().unwrap();
        assert!(epoch.enter_external_copy().is_some());
    }

    #[test]
    fn exhaustive_two_vcpu_epoch_transition_explorer() {
        #[derive(Clone, Copy)]
        enum Step {
            Admit(usize),
            RegisterDormantAp,
            Cycle(usize),
            StartCopy,
            EndCopy,
            BeginIpiAp,
            FinishIpiAp,
            WakeAp,
            ClaimParkAp,
            FinishRuns,
            CancelRuns,
            SettleBoth,
            Complete(usize),
            MarkStopped(usize),
            Kill,
            CloseChecked,
        }

        const STEPS: [Step; 16] = [
            Step::Admit(0),
            Step::Admit(1),
            Step::RegisterDormantAp,
            Step::Cycle(0),
            Step::Cycle(1),
            Step::StartCopy,
            Step::EndCopy,
            Step::BeginIpiAp,
            Step::FinishIpiAp,
            Step::WakeAp,
            Step::ClaimParkAp,
            Step::FinishRuns,
            Step::CancelRuns,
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
            let epoch = std::sync::Arc::new(Epoch::new(2, host).unwrap());
            let mut workers: [Option<Worker<'_, ()>>; 2] = [None, None];
            let mut settled: [Option<SettledWorker<'_, ()>>; 2] = [None, None];
            let mut copies: Vec<CopyPermit<'_>> = Vec::new();
            let mut expected_unclaimed_wake = false;
            let mut kernel_irr_f3 = false;
            let mut pending_ipi: Option<Option<u64>> = None;
            let mut permit_used = [false; 2];

            let check_invariants = |epoch: &Epoch, expected_wake: bool, kernel_irr_f3: bool| {
                let s = epoch.state.lock();
                if !matches!(s.workers[1], Phase::InRun | Phase::Completing)
                    && (s.latched_irr[1][usize::from(0xf3u8 >> 6)] & (1u64 << (0xf3u8 & 63))) != 0
                {
                    assert!(
                        kernel_irr_f3,
                        "latched_irr[1][0xf3] set while simulated kernel IRR[0xf3] is 0"
                    );
                }
                assert_eq!(
                    s.admitted_mask & s.dormant_mask,
                    0,
                    "admitted_mask and dormant_mask must remain disjoint"
                );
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
                    Step::RegisterDormantAp => {
                        if workers[1].is_none() && settled[1].is_none() {
                            let _ = epoch.register_dormant(1);
                        }
                    }
                    Step::Cycle(id) => {
                        if let Some(w) = workers[id].as_mut() {
                            let _ = w.cycle(
                                || {
                                    if id == 1 {
                                        kernel_irr_f3 = false;
                                    }
                                },
                                |(), _| (),
                            );
                        }
                    }
                    Step::StartCopy => {
                        if let Ok(c) = epoch.enter_window_copy() {
                            copies.push(c);
                        }
                    }
                    Step::EndCopy => {
                        copies.pop();
                    }
                    Step::BeginIpiAp => {
                        if pending_ipi.is_none() {
                            match epoch.prepare_ipi(1, 0xf3) {
                                Ok(IpiPrep::Coalesced(activated)) => {
                                    assert!(
                                        kernel_irr_f3,
                                        "prepare_ipi coalesced when kernel IRR[0xf3] == 0"
                                    );
                                    expected_unclaimed_wake = true;
                                    if let Some(w1) = activated {
                                        assert!(workers[1].is_none() && settled[1].is_none());
                                        workers[1] = Some(w1);
                                    }
                                }
                                Ok(IpiPrep::Send { pre_gen }) => {
                                    kernel_irr_f3 = true;
                                    pending_ipi = Some(pre_gen);
                                }
                                Err(_) => {}
                            }
                        }
                    }
                    Step::FinishIpiAp => {
                        if let Some(pre_gen) = pending_ipi.take()
                            && let Ok(activated) = epoch.wake_or_activate(1, Some((0xf3, pre_gen)))
                        {
                            expected_unclaimed_wake = true;
                            if let Some(w1) = activated {
                                assert!(workers[1].is_none() && settled[1].is_none());
                                workers[1] = Some(w1);
                            }
                        }
                    }
                    Step::WakeAp => match epoch.prepare_ipi(1, 0xf3) {
                        Ok(IpiPrep::Coalesced(activated)) => {
                            assert!(
                                kernel_irr_f3,
                                "prepare_ipi coalesced when kernel IRR[0xf3] == 0"
                            );
                            expected_unclaimed_wake = true;
                            if let Some(w1) = activated {
                                assert!(workers[1].is_none() && settled[1].is_none());
                                workers[1] = Some(w1);
                            }
                        }
                        Ok(IpiPrep::Send { pre_gen }) => {
                            kernel_irr_f3 = true;
                            if let Ok(activated) = epoch.wake_or_activate(1, Some((0xf3, pre_gen)))
                            {
                                expected_unclaimed_wake = true;
                                if let Some(w1) = activated {
                                    assert!(workers[1].is_none() && settled[1].is_none());
                                    workers[1] = Some(w1);
                                }
                            }
                        }
                        Err(_) => {}
                    },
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
                    Step::CancelRuns => {
                        let was_killed = epoch.killed();
                        epoch.cancel_runs(deadline, |_| Ok(())).unwrap();
                        if !was_killed {
                            assert!(epoch.aborted());
                        }
                        assert!(!epoch.is_finishing_or_settled());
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
                            let res = sw.complete_once(|_| {
                                if id == 1 {
                                    kernel_irr_f3 = false;
                                }
                                Ok(())
                            });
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
                check_invariants(&epoch, expected_unclaimed_wake, kernel_irr_f3);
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
            idx += 17;
        }

        // Explicit full-lifecycle traces covering dormant APs, split IPI TOCTOU across Cycle(1),
        // wake retention, single-use completion, and kill.
        for extra in [
            &[
                Step::Admit(0),
                Step::Admit(1),
                Step::BeginIpiAp,
                Step::Cycle(1),
                Step::FinishIpiAp,
                Step::WakeAp,
                Step::FinishRuns,
                Step::SettleBoth,
                Step::MarkStopped(0),
            ][..],
            &[
                Step::Admit(0),
                Step::RegisterDormantAp,
                Step::FinishRuns,
                Step::SettleBoth,
                Step::Complete(0),
                Step::MarkStopped(0),
            ][..],
            &[
                Step::Admit(0),
                Step::RegisterDormantAp,
                Step::FinishRuns,
                Step::WakeAp,
                Step::SettleBoth,
                Step::Complete(0),
                Step::MarkStopped(0),
            ][..],
            &[
                Step::Admit(0),
                Step::RegisterDormantAp,
                Step::WakeAp,
                Step::FinishRuns,
                Step::SettleBoth,
                Step::Complete(0),
                Step::MarkStopped(0),
            ][..],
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

    #[test]
    fn dormant_ap_vs_late_wake_and_finish_conservation() {
        #[derive(Clone, Copy, Debug)]
        struct Ap1Slot {
            runs: usize,
            claimed_wake: bool,
        }

        fn ap1_runner(
            ap_id: u8,
            slot: &mut Ap1Slot,
            (epoch, fence_count): (Arc<Epoch>, Arc<AtomicUsize>),
            worker: Worker<'static, ()>,
        ) -> Result<()> {
            let abort = epoch.arm_abort_guard();
            assert_eq!(ap_id, 1);
            slot.runs += 1;
            let worker = worker.with_lease(());
            while worker.wait_parked(None)? == ParkExit::Woken {
                slot.claimed_wake = true;
            }
            let settled = worker.settle_effects(|| {
                fence_count.fetch_add(1, Ordering::AcqRel);
            })?;
            settled.mark_stopped()?;
            abort.disarm();
            Ok(())
        }

        // First verify the un-woken dormant fast path executes zero AP thread wakeups.
        loom::model(|| {
            let host = ExclusiveSharedMemory::new(page_size::get())
                .unwrap()
                .build()
                .0;
            let pool = ApPool::new(1, ap1_runner);
            pool.ensure_spawned(1).unwrap();
            let epoch = Arc::new(Epoch::new(2, &host).unwrap());
            let fence_count = Arc::new(AtomicUsize::new(0));
            let bsp = epoch.admit(0, ()).unwrap();
            epoch.register_dormant(1).unwrap();
            pool.stage_dormant(
                1,
                Ap1Slot {
                    runs: 0,
                    claimed_wake: false,
                },
                (epoch.clone(), fence_count.clone()),
            )
            .unwrap();
            let deadline = Instant::now() + Duration::from_secs(5);
            epoch.finish_runs(deadline, |_| Ok(())).unwrap();
            let mut settled = bsp
                .settle_effects(|| {
                    fence_count.fetch_add(1, Ordering::AcqRel);
                })
                .unwrap();
            settled.complete_once(|_| Ok(())).unwrap();
            settled.mark_stopped().unwrap();

            let mut reclaimed = None;
            pool.reclaim_all(|id, slot, outcome| {
                assert_eq!(id, 1);
                assert!(outcome.is_none());
                reclaimed = Some(slot);
            });
            let slot = reclaimed.unwrap();
            assert_eq!(slot.runs, 0);
            assert!(!slot.claimed_wake);
            assert_eq!(fence_count.load(Ordering::Acquire), 1);
            assert_eq!(epoch.verify_all_stopped().unwrap(), 0);
        });

        // Exhaustively race peer AP 2 waking dormant AP 1 against BSP 0 closing via `finish_runs`.
        let mut builder = loom::model::Builder::new();
        builder.preemption_bound = Some(2);
        builder.check(|| {
            let host = ExclusiveSharedMemory::new(page_size::get())
                .unwrap()
                .build()
                .0;
            let pool = ApPool::new(1, ap1_runner);
            pool.ensure_spawned(1).unwrap();
            let pool_handle = pool.handle();

            let epoch = Arc::new(Epoch::new(3, &host).unwrap());
            let fence_count = Arc::new(AtomicUsize::new(0));
            let bsp = epoch.admit(0, ()).unwrap();
            let mut ap2 = epoch.admit_arc(2, ()).unwrap();
            epoch.register_dormant(1).unwrap();
            pool.stage_dormant(
                1,
                Ap1Slot {
                    runs: 0,
                    claimed_wake: false,
                },
                (epoch.clone(), fence_count.clone()),
            )
            .unwrap();

            let wake_accepted = Arc::new(AtomicBool::new(false));
            let e2 = epoch.clone();
            let fc2 = fence_count.clone();
            let wa2 = wake_accepted.clone();

            let t_ap2 = thread::spawn(move || {
                let abort = e2.arm_abort_guard();
                let _ = ap2.cycle(
                    || (),
                    |(), _| {
                        match e2.prepare_ipi(1, 0xf3) {
                            Ok(IpiPrep::Coalesced(activated)) => {
                                wa2.store(true, Ordering::Release);
                                if let Some(w1) = activated {
                                    pool_handle.activate_dormant(1, w1);
                                }
                            }
                            Ok(IpiPrep::Send { pre_gen }) => {
                                if let Ok(activated) =
                                    e2.wake_or_activate(1, Some((0xf3, pre_gen)))
                                {
                                    wa2.store(true, Ordering::Release);
                                    if let Some(w1) = activated {
                                        pool_handle.activate_dormant(1, w1);
                                    }
                                }
                            }
                            Err(_) => {}
                        }
                    },
                );
                while ap2.wait_parked(None).unwrap() != ParkExit::Closed {}
                ap2.settle_effects(|| {
                    fc2.fetch_add(1, Ordering::AcqRel);
                })
                .unwrap()
                .mark_stopped()
                .unwrap();
                abort.disarm();
            });

            let deadline = Instant::now() + Duration::from_secs(5);
            epoch.finish_runs(deadline, |_| Ok(())).unwrap();
            let mut s0 = bsp
                .settle_effects(|| {
                    fence_count.fetch_add(1, Ordering::AcqRel);
                })
                .unwrap();
            s0.complete_once(|_| Ok(())).unwrap();
            s0.mark_stopped().unwrap();

            t_ap2.join().unwrap();
            let mut reclaimed = None;
            pool.reclaim_all(|id, slot, outcome| {
                assert_eq!(id, 1);
                if let Some(ApRunOutcome::Completed(res)) = outcome {
                    res.unwrap();
                }
                reclaimed = Some(slot);
            });
            let slot = reclaimed.unwrap();
            assert_eq!(fence_count.load(Ordering::Acquire), 1);
            let settled_wakes = epoch.verify_all_stopped().unwrap();

            if wake_accepted.load(Ordering::Acquire) {
                let retained = (settled_wakes & (1 << 1)) != 0;
                assert_ne!(
                    slot.claimed_wake, retained,
                    "accepted wake on dormant AP must be either claimed or retained in settled_wakes"
                );
            } else {
                assert!(!slot.claimed_wake);
                assert_eq!(settled_wakes & (1 << 1), 0);
            }
        });
    }

    #[test]
    fn persistent_pool_multi_epoch_reuse_with_kill() {
        struct LoomKicker;
        impl EpochKicker for LoomKicker {
            fn send_kick(&self, _mask: u8) -> Result<()> {
                Ok(())
            }
            fn tombstone_kicks(&self) {}
        }

        #[derive(Debug)]
        struct ReusableSlot {
            worker_epochs: usize,
            host_reclaims: usize,
        }

        fn ap_epoch_runner(
            ap_id: u8,
            slot: &mut ReusableSlot,
            epoch: Arc<Epoch>,
            worker: Worker<'static, ()>,
        ) -> Result<()> {
            let abort = epoch.arm_abort_guard();
            assert_eq!(ap_id, 1);
            slot.worker_epochs += 1;
            let mut worker = worker.with_lease(());
            let _ = worker.cycle(|| (), |(), _| ());
            while worker.wait_parked(None)? != ParkExit::Closed {}
            if epoch.killed() {
                return Err(crate::HyperlightError::ExecutionCanceledByHost());
            }
            if epoch.aborted() {
                return Err(new_error!("aborted"));
            }
            let settled = worker.settle_effects(|| {})?;
            settled.mark_stopped()?;
            abort.disarm();
            Ok(())
        }

        let mut builder = loom::model::Builder::new();
        builder.preemption_bound = Some(2);
        builder.check(|| {
            let host = ExclusiveSharedMemory::new(page_size::get())
                .unwrap()
                .build()
                .0;
            let pool = ApPool::new(1, ap_epoch_runner);
            pool.ensure_spawned(1).unwrap();
            let handle = Arc::new(SmpInterrupt::new());
            let caller: Arc<dyn InterruptHandle> = handle.clone();
            let kicks: Arc<dyn EpochKicker> = Arc::new(LoomKicker);

            let t_kill = thread::spawn(move || caller.kill());
            let deadline = Instant::now() + Duration::from_secs(5);
            let mut slot = Some(ReusableSlot {
                worker_epochs: 0,
                host_reclaims: 0,
            });
            let mut staged_epochs = 0usize;

            let mut run_one_epoch =
                |slot: &mut Option<ReusableSlot>, dormant_start: bool| -> Result<()> {
                    let epoch = Arc::new(Epoch::new(2, &host).unwrap());
                    let res = handle.operation(|op_id| {
                        handle.activate(op_id, Arc::downgrade(&epoch), Arc::downgrade(&kicks))?;
                        let bsp = epoch.admit(0, ())?;
                        let bsp_abort = epoch.arm_abort_guard();
                        if dormant_start {
                            epoch.register_dormant(1)?;
                            staged_epochs += 1;
                            pool.stage_dormant(1, slot.take().unwrap(), epoch.clone())?;
                            match epoch.prepare_ipi(1, 0xf3)? {
                                IpiPrep::Coalesced(Some(w1)) => {
                                    pool.handle().activate_dormant(1, w1);
                                }
                                IpiPrep::Coalesced(None) => {}
                                IpiPrep::Send { pre_gen } => {
                                    if let Some(w1) =
                                        epoch.wake_or_activate(1, Some((0xf3, pre_gen)))?
                                    {
                                        pool.handle().activate_dormant(1, w1);
                                    }
                                }
                            }
                        } else {
                            let ap1 = epoch.admit_arc(1, ())?;
                            staged_epochs += 1;
                            pool.stage_running(1, slot.take().unwrap(), epoch.clone(), ap1)?;
                        }
                        epoch.finish_runs(deadline, |_| Ok(()))?;
                        let settled = bsp.settle_effects(|| {})?;
                        settled.mark_stopped()?;
                        bsp_abort.disarm();
                        Ok(())
                    });
                    if res.is_err() {
                        let _ = epoch.cancel_runs(deadline, |_| Ok(()));
                    }
                    pool.reclaim_all(|id, mut reclaimed, _outcome| {
                        assert_eq!(id, 1);
                        reclaimed.host_reclaims += 1;
                        *slot = Some(reclaimed);
                    });
                    let _ = epoch.wait_idle();
                    res?;
                    let _ = epoch.verify_all_stopped()?;
                    Ok(())
                };

            let r1 = run_one_epoch(&mut slot, false);
            assert!(
                slot.is_some(),
                "slot must always return to host between epochs"
            );
            slot.as_mut().unwrap().host_reclaims += 0;
            assert!(handle.is_idle());
            let r2 = run_one_epoch(&mut slot, true);
            assert!(
                slot.is_some(),
                "slot must always return to host after epoch 2"
            );
            assert!(handle.is_idle());

            let kill_accepted = t_kill.join().unwrap();
            if kill_accepted {
                assert!(
                    matches!(r1, Err(crate::HyperlightError::ExecutionCanceledByHost()))
                        || matches!(r2, Err(crate::HyperlightError::ExecutionCanceledByHost()))
                );
            } else {
                assert!(r1.is_ok() && r2.is_ok());
                assert_eq!(slot.as_ref().unwrap().worker_epochs, 2);
                assert_eq!(staged_epochs, 2);
            }
            assert_eq!(slot.as_ref().unwrap().host_reclaims, staged_epochs);
        });
    }

    #[test]
    fn ipi_coalesce_never_drops_post_run_vector_across_in_exit() {
        // 1. Exact schedule proof: `prepare_ipi(v)` -> target enters `InRun` (consumes IRR)
        //    and pauses in `InExit` -> `wake_or_activate` runs -> second `prepare_ipi(v)`
        //    while target is still in `InExit` MUST return `IpiPrep::Send`, never `Coalesced`.
        loom::model(|| {
            let host = ExclusiveSharedMemory::new(page_size::get())
                .unwrap()
                .build()
                .0;
            let epoch = Arc::new(Epoch::new(2, &host).unwrap());
            let mut ap1 = epoch.admit_arc(1, ()).unwrap();
            let kernel_irr = Arc::new(AtomicBool::new(false));
            let in_exit_gate = Arc::new((loom::sync::Mutex::new(0u8), loom::sync::Condvar::new()));

            let pre_gen = match epoch.prepare_ipi(1, 0xf2).unwrap() {
                IpiPrep::Send { pre_gen } => pre_gen,
                IpiPrep::Coalesced(_) => panic!("initial prepare_ipi must send"),
            };
            assert_eq!(pre_gen, Some(0));
            kernel_irr.store(true, Ordering::SeqCst);

            let irr_ap = kernel_irr.clone();
            let gate_ap = in_exit_gate.clone();
            let t_ap1 = thread::spawn(move || {
                ap1.cycle(
                    || {
                        // Guest enters KVM_RUN, delivers 0xf2 ISR + EOI (`IRR[0xf2] = 0`).
                        let _ = irr_ap.swap(false, Ordering::SeqCst);
                    },
                    |(), _| {
                        // AP 1 is now in `Phase::InExit` while Sender A's `wake_or_activate`
                        // and Sender B's `prepare_ipi(1, 0xf2)` execute.
                        let mut g = gate_ap.0.lock().unwrap();
                        *g = 1;
                        gate_ap.1.notify_all();
                        while *g < 2 {
                            g = gate_ap.1.wait(g).unwrap();
                        }
                    },
                )
                .unwrap();
            });

            {
                let mut g = in_exit_gate.0.lock().unwrap();
                while *g < 1 {
                    g = in_exit_gate.1.wait(g).unwrap();
                }
            }
            // Sender A finishes `wake_or_activate` AFTER AP 1 exited `InRun -> InExit`.
            epoch.wake_or_activate(1, Some((0xf2, pre_gen))).unwrap();
            // Sender B posts a new shootdown while AP 1 is still in `InExit`: MUST NOT coalesce!
            match epoch.prepare_ipi(1, 0xf2).unwrap() {
                IpiPrep::Send {
                    pre_gen: second_gen,
                } => {
                    assert_eq!(second_gen, Some(1));
                    kernel_irr.store(true, Ordering::SeqCst);
                    epoch.wake_or_activate(1, Some((0xf2, second_gen))).unwrap();
                }
                IpiPrep::Coalesced(_) => {
                    panic!("post-InRun IPI falsely coalesced while kernel IRR[0xf2] == 0")
                }
            }
            assert!(kernel_irr.load(Ordering::SeqCst));
            // A third 0xf2 before AP 1 re-enters `InRun` IS safely coalesced (`IRR[0xf2] == 1`).
            assert!(matches!(
                epoch.prepare_ipi(1, 0xf2).unwrap(),
                IpiPrep::Coalesced(None)
            ));
            assert!(kernel_irr.load(Ordering::SeqCst));

            {
                let mut g = in_exit_gate.0.lock().unwrap();
                *g = 2;
                in_exit_gate.1.notify_all();
            }
            t_ap1.join().unwrap();
        });

        // 2. Concurrent multi-thread schedule exploration: Sender A races AP 1's `cycle`
        //    (`InRun -> InExit`), then Sender B issues a fresh `0xf2` after AP 1 exits `InRun`.
        //    Across all Loom schedules, `kernel_irr` MUST be `true` after Sender B finishes.
        let mut builder = loom::model::Builder::new();
        builder.preemption_bound = Some(2);
        builder.check(|| {
            let host = ExclusiveSharedMemory::new(page_size::get())
                .unwrap()
                .build()
                .0;
            let epoch = Arc::new(Epoch::new(2, &host).unwrap());
            let mut ap1 = epoch.admit_arc(1, ()).unwrap();
            let kernel_irr = Arc::new(AtomicBool::new(false));
            let post_run = Arc::new((loom::sync::Mutex::new(0u8), loom::sync::Condvar::new()));

            let send_ipi_sim =
                |ep: &Arc<Epoch>, irr: &AtomicBool| match ep.prepare_ipi(1, 0xf2).unwrap() {
                    IpiPrep::Coalesced(_) => {}
                    IpiPrep::Send { pre_gen } => {
                        irr.store(true, Ordering::SeqCst);
                        ep.wake_or_activate(1, Some((0xf2, pre_gen))).unwrap();
                    }
                };

            let ep_a = epoch.clone();
            let irr_a = kernel_irr.clone();
            let t_sender_a = thread::spawn(move || {
                send_ipi_sim(&ep_a, &irr_a);
            });

            let irr_ap = kernel_irr.clone();
            let post_ap = post_run.clone();
            let t_ap1 = thread::spawn(move || {
                ap1.cycle(
                    || {
                        let _ = irr_ap.swap(false, Ordering::SeqCst);
                    },
                    |(), _| {
                        let mut g = post_ap.0.lock().unwrap();
                        *g = 1;
                        post_ap.1.notify_all();
                        while *g < 2 {
                            g = post_ap.1.wait(g).unwrap();
                        }
                    },
                )
                .unwrap();
            });

            {
                let mut g = post_run.0.lock().unwrap();
                while *g < 1 {
                    g = post_run.1.wait(g).unwrap();
                }
            }
            // AP 1 has left `InRun` and is in `InExit` while `t_sender_a` may still be
            // between `signal_msi` and `wake_or_activate` (or already done).
            send_ipi_sim(&epoch, &kernel_irr);
            t_sender_a.join().unwrap();

            assert!(
                kernel_irr.load(Ordering::SeqCst),
                "Sender B's post-InRun IPI must leave kernel IRR[0xf2] == 1 on every schedule"
            );

            {
                let mut g = post_run.0.lock().unwrap();
                *g = 2;
                post_run.1.notify_all();
            }
            t_ap1.join().unwrap();
        });
    }

    #[test]
    fn window_copy_runs_concurrently_and_blocks_all_effects_settled() {
        let mut builder = loom::model::Builder::new();
        builder.preemption_bound = Some(2);
        builder.check(|| {
            let host = ExclusiveSharedMemory::new(page_size::get())
                .unwrap()
                .build()
                .0;
            let epoch = Arc::new(Epoch::new(2, &host).unwrap());
            let mut bsp = epoch.admit(0, ()).unwrap();
            let mut ap1 = epoch.admit_arc(1, ()).unwrap();

            let copy_active = Arc::new(AtomicBool::new(false));
            let copy_finished = Arc::new(AtomicBool::new(false));
            let fence_count = Arc::new(AtomicUsize::new(0));
            let gate = Arc::new((loom::sync::Mutex::new(0u8), loom::sync::Condvar::new()));

            let e_ap = epoch.clone();
            let ca_ap = copy_active.clone();
            let cf_ap = copy_finished.clone();
            let fc_ap = fence_count.clone();
            let gate_ap = gate.clone();

            let t_ap = thread::spawn(move || {
                let abort = e_ap.arm_abort_guard();
                let _ = ap1.cycle(
                    || (),
                    |(), _| {
                        let permit = e_ap.enter_window_copy().unwrap();
                        ca_ap.store(true, Ordering::Release);
                        {
                            let mut g = gate_ap.0.lock().unwrap();
                            *g |= 1;
                            gate_ap.1.notify_all();
                            while (*g & 2) == 0 {
                                g = gate_ap.1.wait(g).unwrap();
                            }
                        }
                        thread::yield_now();
                        cf_ap.store(true, Ordering::Release);
                        ca_ap.store(false, Ordering::Release);
                        drop(permit);
                    },
                );
                ap1.settle_effects(|| {
                    assert!(cf_ap.load(Ordering::Acquire));
                    assert!(!ca_ap.load(Ordering::Acquire));
                    fc_ap.fetch_add(1, Ordering::AcqRel);
                })
                .unwrap()
                .mark_stopped()
                .unwrap();
                abort.disarm();
            });

            {
                let mut g = gate.0.lock().unwrap();
                while (*g & 1) == 0 {
                    g = gate.1.wait(g).unwrap();
                }
            }
            // Peer AP 1 currently holds an active `enter_window_copy` permit: BSP 0 MUST
            // still enter and complete `Phase::InRun` concurrently without blocking or kicking!
            bsp.cycle(
                || {
                    assert!(copy_active.load(Ordering::Acquire));
                },
                |(), _| {},
            )
            .unwrap();
            {
                let mut g = gate.0.lock().unwrap();
                *g |= 2;
                gate.1.notify_all();
            }

            let deadline = Instant::now() + Duration::from_secs(5);
            epoch.finish_runs(deadline, |_| Ok(())).unwrap();
            let mut s0 = bsp
                .settle_effects(|| {
                    assert!(copy_finished.load(Ordering::Acquire));
                    assert!(!copy_active.load(Ordering::Acquire));
                    fence_count.fetch_add(1, Ordering::AcqRel);
                })
                .unwrap();
            assert!(copy_finished.load(Ordering::Acquire));
            s0.complete_once(|_| Ok(())).unwrap();
            s0.mark_stopped().unwrap();

            t_ap.join().unwrap();
            assert_eq!(fence_count.load(Ordering::Acquire), 1);
            assert_eq!(epoch.verify_all_stopped().unwrap(), 0);
        });
    }

    #[test]
    fn eager_local_ap_pool_start_and_dormant_wake_interleavings() {
        struct NotSendLocal {
            id: u8,
            runs: usize,
            _not_send: std::marker::PhantomData<*mut ()>,
        }

        struct LocalSlot {
            online: bool,
            observed_local_runs: usize,
        }

        fn local_runner(
            ap_id: u8,
            local: &mut NotSendLocal,
            slot: &mut LocalSlot,
            epoch: Arc<Epoch>,
            worker: Worker<'static, ()>,
        ) -> Result<()> {
            let abort = epoch.arm_abort_guard();
            assert_eq!(local.id, ap_id);
            local.runs += 1;
            slot.observed_local_runs = local.runs;
            let mut worker = worker.with_lease(());
            let _ = worker.cycle(|| (), |(), _| ());
            while worker.wait_parked(None)? != ParkExit::Closed {}
            worker.settle_effects(|| {})?.mark_stopped()?;
            abort.disarm();
            Ok(())
        }

        let mut builder = loom::model::Builder::new();
        builder.preemption_bound = Some(2);
        builder.check(|| {
            let host = ExclusiveSharedMemory::new(page_size::get())
                .unwrap()
                .build()
                .0;
            let (pool, metas) = ApPool::new_eager_local(
                1,
                |ap_id| {
                    Ok((
                        NotSendLocal {
                            id: ap_id,
                            runs: 0,
                            _not_send: std::marker::PhantomData,
                        },
                        u64::from(ap_id) + 100,
                    ))
                },
                local_runner,
            )
            .unwrap();
            assert_eq!(metas, vec![101]);

            let deadline = Instant::now() + Duration::from_secs(5);

            // Epoch 1: stage offline AP 1 dormant, start via `start_offline_eager`, finish cleanly.
            let e1 = Arc::new(Epoch::new(2, &host).unwrap());
            let bsp1 = e1.admit(0, ()).unwrap();
            pool.stage_dormant(
                1,
                LocalSlot {
                    online: false,
                    observed_local_runs: 0,
                },
                e1.clone(),
            )
            .unwrap();
            pool.handle()
                .start_offline_eager(
                    1,
                    |s| !s.online,
                    |s, ep| {
                        s.online = true;
                        ep.admit_arc(1, ())
                    },
                )
                .unwrap();
            e1.finish_runs(deadline, |_| Ok(())).unwrap();
            bsp1.settle_effects(|| {}).unwrap().mark_stopped().unwrap();

            let mut slot = None;
            pool.reclaim_all(|id, reclaimed, outcome| {
                assert_eq!(id, 1);
                if let Some(ApRunOutcome::Completed(res)) = outcome {
                    res.unwrap();
                }
                slot = Some(reclaimed);
            });
            let s = slot.take().unwrap();
            assert!(s.online);
            assert_eq!(s.observed_local_runs, 1);
            assert_eq!(e1.verify_all_stopped().unwrap(), 0);

            // Epoch 2: stage online AP 1 dormant, wake mid-epoch, verify same `!Send` local state persists.
            let e2 = Arc::new(Epoch::new(2, &host).unwrap());
            let bsp2 = e2.admit(0, ()).unwrap();
            e2.register_dormant(1).unwrap();
            pool.stage_dormant(1, s, e2.clone()).unwrap();
            if let IpiPrep::Send { pre_gen } = e2.prepare_ipi(1, 33).unwrap()
                && let Some(w1) = e2.wake_or_activate(1, Some((33, pre_gen))).unwrap()
            {
                pool.handle().activate_dormant(1, w1);
            }
            e2.finish_runs(deadline, |_| Ok(())).unwrap();
            bsp2.settle_effects(|| {}).unwrap().mark_stopped().unwrap();

            pool.reclaim_all(|_, reclaimed, outcome| {
                if let Some(ApRunOutcome::Completed(res)) = outcome {
                    res.unwrap();
                }
                slot = Some(reclaimed);
            });
            assert_eq!(slot.unwrap().observed_local_runs, 2);
            let _ = e2.verify_all_stopped().unwrap();
        });
    }

    #[test]
    fn watchdog_cancel_vs_in_exit_and_post_stop_verify() {
        let mut builder = loom::model::Builder::new();
        builder.preemption_bound = Some(2);
        builder.check(|| {
            let host = ExclusiveSharedMemory::new(page_size::get())
                .unwrap()
                .build()
                .0;
            let epoch = Arc::new(Epoch::new(3, &host).unwrap());
            let bsp = epoch.admit(0, ()).unwrap();
            let mut ap1 = epoch.admit_arc(1, ()).unwrap();
            epoch.register_dormant(2).unwrap();
            let deadline = Instant::now() + Duration::from_secs(5);

            let e_wd = epoch.clone();
            let timed_out = Arc::new(AtomicBool::new(false));
            let to_wd = timed_out.clone();
            let t_watchdog = thread::spawn(move || {
                to_wd.store(true, Ordering::Release);
                e_wd.cancel_runs(deadline, |_| Ok(())).unwrap();
            });

            let e_ap = epoch.clone();
            let t_ap = thread::spawn(move || -> Result<StoppedCpu> {
                let abort = e_ap.arm_abort_guard();
                // Exercise `Phase::InExit` (`enter_window_copy` + `prepare_ipi` +
                // `wake_or_activate`) racing `cancel_runs` before parking and settling.
                match ap1.cycle(
                    || (),
                    |(), _| -> Result<Option<Worker<'static, ()>>> {
                        let _copy = e_ap.enter_window_copy()?;
                        match e_ap.prepare_ipi(2, 33)? {
                            IpiPrep::Coalesced(w2) => Ok(w2),
                            IpiPrep::Send { pre_gen } => {
                                e_ap.wake_or_activate(2, Some((33, pre_gen)))
                            }
                        }
                    },
                ) {
                    Ok(Ok(Some(w2))) => drop(w2),
                    Ok(Ok(None)) => {}
                    Ok(Err(e)) | Err(e) => return Err(e),
                }
                while ap1.wait_parked(None)? != ParkExit::Closed {}
                ap1.settle_and_stop_or_cancel(abort, || {})
            });

            let bsp_result = (|| -> Result<()> {
                let abort = epoch.arm_abort_guard();
                epoch.finish_runs(deadline, |_| Ok(()))?;
                let mut settled = bsp.settle_effects(|| {})?;
                settled.complete_once(|_| Ok(()))?;
                let _ = settled.mark_stopped()?;
                abort.disarm();
                Ok(())
            })();

            let ap_outcome = t_ap.join().unwrap();
            let ap_error = match ap_outcome {
                Ok(_) | Err(crate::HyperlightError::ExecutionCanceledByHost()) => None,
                Err(err) => Some(err),
            };
            t_watchdog.join().unwrap();
            let wd_fired = timed_out.load(Ordering::Acquire);
            let settled_wakes = epoch.verify_all_stopped();
            let _ = epoch.wait_idle();

            assert!(
                ap_error.is_none(),
                "AP InExit or park/settle race produced non-canceled ap_error: {ap_error:?}"
            );
            assert!(!epoch.killed());

            // Exact production 5-step post-reclaim precedence across all 4 backends:
            let final_res: Result<u8> = if epoch.killed() {
                Err(crate::HyperlightError::ExecutionCanceledByHost())
            } else if let Some(err) = ap_error {
                Err(err)
            } else if wd_fired && (bsp_result.is_err() || settled_wakes.is_err()) {
                Err(new_error!("SMP execution timed out"))
            } else {
                bsp_result.and(settled_wakes)
            };

            match final_res {
                Ok(_) => {
                    // Only possible if `verify_all_stopped` ran before watchdog (impossible here
                    // because `t_watchdog.join()` preceded `verify_all_stopped`, unless already
                    // frozen before `cancel_runs`).
                    assert!(!epoch.aborted());
                }
                Err(err) => {
                    assert!(epoch.aborted());
                    assert!(
                        err.to_string().contains("timed out"),
                        "expected clean timeout error instead of Frozen error, got {err:?}"
                    );
                }
            }
        });
    }

    #[test]
    fn bsp_park_woken_by_ap_ipi_and_settled() {
        let mut builder = loom::model::Builder::new();
        builder.preemption_bound = Some(2);
        builder.check(|| {
            let host = ExclusiveSharedMemory::new(page_size::get())
                .unwrap()
                .build()
                .0;
            let epoch = Arc::new(Epoch::new(3, &host).unwrap());
            let mut bsp = epoch.admit(0, ()).unwrap();
            let mut ap1 = epoch.admit_arc(1, ()).unwrap();
            let ap2 = epoch.admit_arc(2, ()).unwrap();
            let deadline = Instant::now() + Duration::from_secs(5);

            let e_ap2 = epoch.clone();
            let t_ap2 = thread::spawn(move || -> Result<StoppedCpu> {
                let abort = e_ap2.arm_abort_guard();
                while ap2.wait_parked(None)? != ParkExit::Closed {}
                ap2.settle_and_stop_or_cancel(abort, || {})
            });

            let e_ap1 = epoch.clone();
            let t_ap1 = thread::spawn(move || -> Result<StoppedCpu> {
                let abort = e_ap1.arm_abort_guard();
                ap1.cycle(
                    || (),
                    |(), _| -> Result<()> {
                        match e_ap1.prepare_ipi(0, 0xf3)? {
                            IpiPrep::Coalesced(_) => {}
                            IpiPrep::Send { pre_gen } => {
                                let _ = e_ap1.wake_or_activate(0, Some((0xf3, pre_gen)))?;
                            }
                        }
                        Ok(())
                    },
                )??;
                while ap1.wait_parked(None)? != ParkExit::Closed {}
                ap1.settle_and_stop_or_cancel(abort, || {})
            });

            let bsp_abort = epoch.arm_abort_guard();
            assert_eq!(bsp.wait_parked(None).unwrap(), ParkExit::Woken);
            bsp.cycle(|| (), |(), _| ()).unwrap();
            epoch.finish_runs(deadline, |_| Ok(())).unwrap();
            let settled = bsp.settle_effects(|| {}).unwrap();
            let _ = settled.mark_stopped().unwrap();
            bsp_abort.disarm();

            t_ap1.join().unwrap().unwrap();
            t_ap2.join().unwrap().unwrap();
            assert_eq!(epoch.verify_all_stopped().unwrap(), 0);
        });
    }

    #[test]
    fn smp_wake_handle_races_finish_settle_and_cancel() {
        struct LoomWaker {
            epoch: Arc<Epoch>,
            scratch: sync::Mutex<HostSharedMemory>,
            limit: usize,
            fenced: Arc<AtomicBool>,
            post_fence_deliveries: Arc<AtomicUsize>,
        }

        impl SmpEpochWaker for LoomWaker {
            fn epoch(&self) -> &Arc<Epoch> {
                &self.epoch
            }

            fn is_vcpu_online(&self, vcpu_id: usize) -> bool {
                vcpu_id < 2
            }

            fn deliver_external_pv_irq(&self, vcpu_id: usize, vector: u8) -> Result<()> {
                if self.fenced.load(Ordering::Acquire) {
                    self.post_fence_deliveries.fetch_add(1, Ordering::SeqCst);
                }
                if let IpiPrep::Send { pre_gen } = self.epoch.prepare_ipi(vcpu_id, vector)? {
                    let _ = self
                        .epoch
                        .wake_or_activate(vcpu_id, Some((vector, pre_gen)))?;
                }
                Ok(())
            }

            fn user_scratch(&self) -> (HostSharedMemory, usize) {
                (self.scratch.lock().clone(), self.limit)
            }
        }

        // 1. Race `SmpWakeHandle::with_user_scratch` + `signal_pv_irq(0, 0xf4)` against
        //    `finish_runs` + `settle_effects`: `CopyPermit` holds off `AllEffectsSettled`
        //    until both scratch access and wake delivery finish, so zero accesses or
        //    deliveries occur after `fence_non_kill` and `verify_all_stopped` returns `0`.
        let mut builder = loom::model::Builder::new();
        builder.preemption_bound = Some(2);
        builder.check(|| {
            let page = page_size::get();
            let host = ExclusiveSharedMemory::new(page).unwrap().build().0;
            let bounded = host.bounded(0..page).unwrap();
            let interrupt = Arc::new(SmpInterrupt::new());
            let handle = interrupt.wake_handle();
            let epoch = Arc::new(Epoch::new(2, &host).unwrap());
            let bsp = epoch.admit(0, ()).unwrap();
            epoch.register_dormant(1).unwrap();
            let deadline = Instant::now() + Duration::from_secs(5);

            let fenced = Arc::new(AtomicBool::new(false));
            let post_fence_deliveries = Arc::new(AtomicUsize::new(0));
            let waker: Arc<dyn SmpEpochWaker> = Arc::new(LoomWaker {
                epoch: epoch.clone(),
                scratch: sync::Mutex::new(bounded),
                limit: page,
                fenced: fenced.clone(),
                post_fence_deliveries: post_fence_deliveries.clone(),
            });
            let _wake_guard = interrupt.wake_slot().activate(Arc::downgrade(&waker));

            let fenced_r = fenced.clone();
            let post_r = post_fence_deliveries.clone();
            let t_reactor = thread::spawn(move || {
                let _ = handle
                    .with_user_scratch(0, 8, |mem, off| {
                        if fenced_r.load(Ordering::Acquire) {
                            post_r.fetch_add(1, Ordering::SeqCst);
                        }
                        mem.write::<u64>(off, 0xfeed_face)?;
                        Ok(())
                    })
                    .unwrap();
                handle.signal_pv_irq(0, 0xf4).unwrap()
            });

            let abort = epoch.arm_abort_guard();
            epoch.finish_runs(deadline, |_| Ok(())).unwrap();
            let settled = bsp
                .settle_effects(|| {
                    interrupt.wake_slot().clear();
                    fenced.store(true, Ordering::Release);
                })
                .unwrap();
            let _ = settled.mark_stopped().unwrap();
            abort.disarm();

            let _delivered = t_reactor.join().unwrap();
            assert_eq!(post_fence_deliveries.load(Ordering::Acquire), 0);
            assert_eq!(epoch.verify_all_stopped().unwrap(), 0);
        });

        // 2. Race `SmpWakeHandle::signal_pv_irq(0, 0xf4)` against `cancel_runs`:
        //    never errors with `ExecutionCanceledByHost`, and never leaks `CopyPermit`.
        let mut builder2 = loom::model::Builder::new();
        builder2.preemption_bound = Some(2);
        builder2.check(|| {
            let page = page_size::get();
            let host = ExclusiveSharedMemory::new(page).unwrap().build().0;
            let bounded = host.bounded(0..page).unwrap();
            let interrupt = Arc::new(SmpInterrupt::new());
            let handle = interrupt.wake_handle();
            let epoch = Arc::new(Epoch::new(2, &host).unwrap());
            let bsp = epoch.admit(0, ()).unwrap();
            epoch.register_dormant(1).unwrap();
            let deadline = Instant::now() + Duration::from_secs(5);

            let waker: Arc<dyn SmpEpochWaker> = Arc::new(LoomWaker {
                epoch: epoch.clone(),
                scratch: sync::Mutex::new(bounded),
                limit: page,
                fenced: Arc::new(AtomicBool::new(false)),
                post_fence_deliveries: Arc::new(AtomicUsize::new(0)),
            });
            let wake_guard = interrupt.wake_slot().activate(Arc::downgrade(&waker));

            let t_reactor = thread::spawn(move || {
                let _ = handle
                    .with_user_scratch(0, 8, |mem, off| {
                        mem.write::<u64>(off, 0xcafe_babe)?;
                        Ok(())
                    })
                    .unwrap();
                handle.signal_pv_irq(0, 0xf4).unwrap()
            });
            epoch.cancel_runs(deadline, |_| Ok(())).unwrap();
            let _ = t_reactor.join().unwrap();
            drop(wake_guard);
            drop(bsp);
            let _ = epoch.wait_idle();
        });

        // 3. Stopped-mode `with_user_scratch` racing `revoke` + `freeze_partition`:
        //    `revoke` waits for any in-flight stopped-mode scratch drain to complete so
        //    `freeze_partition` never fails with `ScratchAccessConflict`.
        let mut builder3 = loom::model::Builder::new();
        builder3.preemption_bound = Some(2);
        builder3.check(|| {
            let page = page_size::get();
            let host = ExclusiveSharedMemory::new(2 * page).unwrap().build().0;
            let token = host.acquire_scratch_lease().unwrap();
            let mut windows = host.partition(token, &[0..page, page..2 * page]).unwrap();
            let control = windows.pop().unwrap();
            let user_scratch = windows.pop().unwrap();

            let interrupt = Arc::new(SmpInterrupt::new());
            interrupt
                .wake_slot()
                .set_stopped(user_scratch, (0x1000_0000, page), false);
            let handle = interrupt.wake_handle();

            let t_drain = thread::spawn(move || {
                let _ = handle
                    .with_user_scratch(0, 8, |mem, off| {
                        mem.write::<u64>(off, 0x1234_5678)?;
                        Ok(())
                    })
                    .unwrap();
            });

            interrupt.wake_slot().revoke(true);
            let frozen = host.freeze_partition(&control).unwrap();
            t_drain.join().unwrap();
            drop(frozen);
        });
    }
}
