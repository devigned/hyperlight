// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The Hyperlight Authors.

//! Single-use admission gate for host vCPU workers.

use std::time::{Duration, Instant};

use parking_lot::{Condvar, Mutex};

use crate::mem::shared_mem::{HostSharedMemory, ScratchLeaseToken, ScratchReservation};
use crate::{Result, new_error};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Phase {
    Idle,
    Admitted,
    InRun,
    InExit,
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum ParkExit {
    Woken,
    Deadline,
    Closed,
}

struct State {
    #[cfg(all(test, kvm, target_arch = "x86_64"))]
    indefinitely_parked: u8,
    closed: bool,
    finishing: bool,
    #[cfg(all(kvm, target_arch = "x86_64"))]
    killed: bool,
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
}

pub(crate) struct Epoch {
    scratch: ScratchReservation,
    state: Mutex<State>,
    changed: Condvar,
}

impl Epoch {
    pub(crate) fn new(count: usize, scratch: &HostSharedMemory) -> Result<Self> {
        if !(2..=8).contains(&count) {
            return Err(new_error!("SMP epoch requires two through eight vCPUs"));
        }
        Ok(Self {
            scratch: scratch.scratch_reservation(),
            state: Mutex::new(State {
                #[cfg(all(test, kvm, target_arch = "x86_64"))]
                indefinitely_parked: 0,
                closed: false,
                finishing: false,
                #[cfg(all(kvm, target_arch = "x86_64"))]
                killed: false,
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
        if state.closed || state.workers.get(id) != Some(&Phase::Idle) {
            return Err(new_error!("vCPU {id} cannot enter this epoch"));
        }
        state.workers[id] = Phase::Admitted;
        Ok(Worker {
            lease,
            admission: Admission { epoch: self, id },
        })
    }

    /// Close admission before selecting targets. No callback runs under the lock.
    pub(crate) fn close(&self) -> u8 {
        let mut state = self.state.lock();
        state.finishing = false;
        state.closed = true;
        self.changed.notify_all();
        state.running()
    }

    #[cfg(all(kvm, target_arch = "x86_64"))]
    pub(crate) fn kill_active(&self) -> bool {
        let mut state = self.state.lock();
        if state.closed && !state.finishing {
            return false;
        }
        state.closed = true;
        state.finishing = false;
        state.killed = true;
        self.changed.notify_all();
        true
    }

    #[cfg(all(kvm, target_arch = "x86_64"))]
    pub(crate) fn killed(&self) -> bool {
        self.state.lock().killed
    }

    /// Remember a wake that races an AP's park.
    pub(crate) fn wake(&self, id: usize) -> Result<()> {
        let mut state = self.state.lock();
        if (state.closed && !state.finishing) || id == 0 || state.workers.get(id).is_none() {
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
        self.close();
        self.stop_runs(deadline, kick)
    }

    /// Halt prevents reentry but lets admitted exits finish their queue transactions.
    #[cfg(all(kvm, target_arch = "x86_64"))]
    pub(crate) fn finish_runs(
        &self,
        deadline: Instant,
        kick: impl FnMut(u8) -> Result<()>,
    ) -> Result<()> {
        {
            let mut state = self.state.lock();
            if !state.closed {
                state.closed = true;
                state.finishing = true;
                self.changed.notify_all();
            }
        }
        self.stop_runs(deadline, kick)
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
        if state.closed && !state.finishing {
            return Err(new_error!("SMP epoch is closed"));
        }
        state.copies += 1;
        drop(state);
        let permit = CopyPermit(self);
        loop {
            let state = self.state.lock();
            if state.closed && !state.finishing {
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
            if (!state.closed || state.finishing) && state.running() == running {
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
    /// is idle. A detached chain prevents reuse even after its worker exits.
    pub(crate) fn drain(&self) -> Result<ScratchLeaseToken> {
        self.close();
        self.wait_idle();
        Ok(self.scratch.acquire()?)
    }

    #[cfg(all(test, kvm, target_arch = "x86_64"))]
    pub(crate) fn wait_for_parked_aps(&self, mask: u8, until: Instant) -> Result<()> {
        let mut state = self.state.lock();
        while !state.closed && state.indefinitely_parked & mask != mask {
            if self.changed.wait_until(&mut state, until).timed_out() {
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

    /// Hold a normally finished epoch without revoking its existing wake or copy semantics.
    /// The caller must separately own the settled operation, receipt and backings.
    #[cfg(all(test, kvm, target_arch = "x86_64"))]
    pub(crate) fn hold_joined(&self) -> Result<impl Drop + '_> {
        let state = self
            .state
            .try_lock()
            .ok_or_else(|| new_error!("joined epoch busy"))?;
        if !state.closed
            || !state.finishing
            || state.killed
            || state.wakes != 0
            || state.copies != 0
            || state.workers.iter().any(|&p| p != Phase::Idle)
        {
            return Err(new_error!("epoch not joined after ordinary halt"));
        }
        Ok(state)
    }

    #[cfg(all(test, kvm, target_arch = "x86_64"))]
    pub(crate) fn finalize_native(&self, retired: impl FnOnce() -> bool) -> Result<()> {
        let mut s = self
            .state
            .try_lock()
            .ok_or_else(|| new_error!("native epoch busy"))?;
        if !s.closed
            || !s.finishing
            || s.killed
            || s.wakes != 0
            || s.copies != 0
            || s.workers.iter().any(|&p| p != Phase::Idle)
            || !retired()
        {
            return Err(new_error!("native epoch has not retired"));
        }
        s.finishing = false;
        Ok(())
    }

    /// Hold admission closed without consuming a joined epoch or its scratch lease.
    #[cfg(all(test, kvm, target_arch = "x86_64"))]
    pub(crate) fn freeze_native(&self) -> Result<impl Drop + '_> {
        let s = self
            .state
            .try_lock()
            .ok_or_else(|| new_error!("native epoch busy"))?;
        if !s.closed
            || s.finishing
            || s.killed
            || s.wakes != 0
            || s.copies != 0
            || s.workers.iter().any(|&p| p != Phase::Idle)
        {
            return Err(new_error!("native epoch is not closed and drained"));
        }
        Ok(s)
    }

    /// Hold the idle state across reversible checkpoint preflight.
    #[cfg(all(kvm, target_arch = "x86_64"))]
    pub(crate) fn freeze_idle(&self) -> Result<impl Drop + '_> {
        let state = self.state.lock();
        if state.copies != 0 || state.workers.iter().any(|&p| p != Phase::Idle) {
            return Err(new_error!("checkpoint requires a joined epoch"));
        }
        Ok(state)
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

struct Cycle<'a>(&'a Admission<'a>);

impl Drop for Cycle<'_> {
    fn drop(&mut self) {
        let mut state = self.0.epoch.state.lock();
        state.closed |= std::thread::panicking();
        state.workers[self.0.id] = Phase::Admitted;
        self.0.epoch.changed.notify_all();
    }
}

impl<L> Worker<'_, L> {
    #[cfg(all(kvm, target_arch = "x86_64"))]
    pub(crate) fn check_cpu(&self, epoch: &Epoch, id: usize) -> Result<()> {
        if self.admission.id != id || !std::ptr::eq(epoch, self.admission.epoch) {
            return Err(new_error!("worker does not own this vCPU"));
        }
        Ok(())
    }

    /// Wait after retiring a park exit. Closing admission takes precedence.
    pub(crate) fn wait_parked(&self, deadline: Option<Instant>) -> Result<ParkExit> {
        let Admission { epoch, id } = self.admission;
        let mut state = epoch.state.lock();
        if id == 0 || state.workers[id] != Phase::Admitted {
            return Err(new_error!("vCPU {id} cannot park"));
        }
        #[cfg(all(test, kvm, target_arch = "x86_64"))]
        if deadline.is_none() {
            state.indefinitely_parked |= 1 << id;
            epoch.changed.notify_all();
        }
        while !state.closed && state.wakes & (1 << id) == 0 {
            if let Some(deadline) = deadline {
                if epoch.changed.wait_until(&mut state, deadline).timed_out() {
                    break;
                }
            } else {
                epoch.changed.wait(&mut state);
            }
        }
        #[cfg(all(test, kvm, target_arch = "x86_64"))]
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
}

impl Drop for Admission<'_> {
    fn drop(&mut self) {
        let mut state = self.epoch.state.lock();
        state.workers[self.id] = Phase::Idle;
        self.epoch.changed.notify_all();
    }
}

#[cfg(test)]
mod tests {
    use std::panic::{AssertUnwindSafe, catch_unwind};
    use std::sync::mpsc;
    use std::thread;

    use super::*;
    use crate::mem::shared_mem::ExclusiveSharedMemory;

    #[cfg(all(kvm, target_arch = "x86_64"))]
    #[test]
    fn joined_hold_preserves_epoch_after_late_refusal() {
        let host = ExclusiveSharedMemory::new(page_size::get())
            .unwrap()
            .build()
            .0;
        let other = ExclusiveSharedMemory::new(page_size::get())
            .unwrap()
            .build()
            .0;
        let stop = Instant::now() + Duration::from_secs(1);
        let epoch = Epoch::new(2, &host).unwrap();
        assert!(epoch.hold_joined().is_err());
        let worker = epoch.admit(1, ()).unwrap();
        epoch.finish_runs(stop, |_| unreachable!()).unwrap();
        assert!(epoch.hold_joined().is_err());
        drop(worker);
        let copy = epoch.pause_for_copy(stop, |_| unreachable!()).unwrap();
        assert!(epoch.hold_joined().is_err());
        drop(copy);
        let windows = host
            .partition(
                host.acquire_scratch_lease().unwrap(),
                std::slice::from_ref(&(0..page_size::get())),
            )
            .unwrap();
        let try_hold = |owner: &HostSharedMemory| -> Result<()> {
            let _epoch = epoch.hold_joined()?;
            let _frozen = owner.freeze_partition(&windows[0])?;
            assert!(epoch.hold_joined().is_err());
            assert!(windows[0].with_partition_run(|| ()).is_err());
            Ok(())
        };
        assert!(try_hold(&other).is_err());
        try_hold(&host).unwrap();
        assert!(windows[0].with_partition_run(|| ()).is_ok());
        epoch.wake(1).unwrap();
        assert!(epoch.hold_joined().is_err());
        assert_eq!(epoch.wait_idle(), 2);
    }

    #[cfg(all(kvm, target_arch = "x86_64"))]
    #[test]
    fn native_finalization_never_clears_work_or_cancellation() {
        let host = ExclusiveSharedMemory::new(page_size::get())
            .unwrap()
            .build()
            .0;
        let stop = Instant::now() + Duration::from_secs(1);
        for cancel in [false, true] {
            let e = Epoch::new(2, &host).unwrap();
            assert!(e.finalize_native(|| true).is_err());
            let worker = e.admit(1, ()).unwrap();
            e.finish_runs(stop, |_| unreachable!()).unwrap();
            assert!(e.finalize_native(|| true).is_err());
            drop(worker);
            assert!(e.finalize_native(|| false).is_err());
            assert!(e.freeze_native().is_err());
            if cancel {
                assert!(e.kill_active());
                assert!(e.finalize_native(|| true).is_err());
                assert!(e.freeze_native().is_err());
            } else {
                e.finalize_native(|| true).unwrap();
                let frozen = e.freeze_native().unwrap();
                assert!(e.freeze_native().is_err());
                drop(frozen);
                assert!(e.freeze_native().is_ok());
            }
        }
    }

    #[cfg(all(kvm, target_arch = "x86_64"))]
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
}
