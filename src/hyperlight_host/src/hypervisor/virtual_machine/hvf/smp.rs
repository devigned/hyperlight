// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The Hyperlight Authors.

//! Multi-vCPU Apple Silicon Hypervisor.framework (`HVF`) partition, kick routing,
//! and owner-thread lifecycle management.

#![allow(dead_code)]

mod boot;
mod image;

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::time::{Duration, Instant};

pub(crate) use boot::SmpSandbox;
pub use image::SealedHvfSmpInitrd;

use super::{
    CpuReservation, MemorySpace, TimeoutableError, bindings, ensure_hv_vm_created, reserve_cpus,
};
use crate::hypervisor::epoch::{Epoch, EpochKicker, IpiPacer};
use crate::mem::shared_mem::HostSharedMemory;
use crate::{Result, new_error};

const NO_TARGET: u64 = u64::MAX;

#[derive(Clone, Copy, Debug, Default)]
pub(super) struct VcpuExitStats {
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
    pub(super) fn fold_into(&self, dst: &mut crate::sandbox::snapshot::KvmSmpExitStats) {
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

/// Batched `hv_vcpus_exit` kick table for one HVF SMP partition incarnation.
pub(super) struct HvfKicks {
    targets: [AtomicU64; 8],
    pending_kicks: AtomicU8,
    non_kill_fenced: AtomicBool,
    tombstoned: AtomicBool,
}

impl HvfKicks {
    fn new() -> Self {
        Self {
            targets: std::array::from_fn(|_| AtomicU64::new(NO_TARGET)),
            pending_kicks: AtomicU8::new(0),
            non_kill_fenced: AtomicBool::new(false),
            tombstoned: AtomicBool::new(false),
        }
    }

    pub(super) fn reset_for_epoch(&self) {
        self.pending_kicks.store(0, Ordering::Release);
        self.non_kill_fenced.store(false, Ordering::Release);
    }

    pub(super) fn consume_kick(&self, id: usize) -> bool {
        id < 8 && (self.pending_kicks.fetch_and(!(1 << id), Ordering::AcqRel) & (1 << id)) != 0
    }

    pub(super) fn fence_non_kill(&self) {
        self.non_kill_fenced.store(true, Ordering::Release);
    }

    pub(super) fn send_raw(&self, mask: u8) -> Result<()> {
        if self.tombstoned.load(Ordering::Acquire) {
            return Ok(());
        }
        let mut ids = [bindings::hv_vcpu_t(0); 8];
        let mut n = 0usize;
        let mut sent_mask = 0u8;
        for id in 0..8usize {
            if mask & (1 << id) == 0 {
                continue;
            }
            let raw = self.targets[id].load(Ordering::SeqCst);
            if raw != NO_TARGET {
                ids[n] = bindings::hv_vcpu_t(raw);
                sent_mask |= 1 << id;
                n += 1;
            }
        }
        if n != 0 {
            self.pending_kicks.fetch_or(sent_mask, Ordering::Release);
            // SAFETY: `ids[..n]` contains live `hv_vcpu_t` handles owned by this partition's
            // resident vCPU threads, which cannot exit or call `hv_vcpu_destroy` until after
            // every epoch completes and `Machine` drops.
            unsafe { bindings::hv_vcpus_exit(ids.as_mut_ptr(), n as u32) }
                .is_success()
                .map_err(|e| new_error!("hv_vcpus_exit failed: {e}"))?;
        }
        Ok(())
    }

    pub(super) fn kick_one(&self, id: usize) -> Result<()> {
        if self.tombstoned.load(Ordering::Acquire)
            || self.non_kill_fenced.load(Ordering::Acquire)
            || id >= 8
        {
            return Ok(());
        }
        let raw = self.targets[id].load(Ordering::SeqCst);
        if raw != NO_TARGET {
            self.pending_kicks.fetch_or(1 << id, Ordering::Release);
            let mut hv_id = bindings::hv_vcpu_t(raw);
            // SAFETY: `hv_id` belongs to this partition's live resident owner thread.
            unsafe { bindings::hv_vcpus_exit(&raw mut hv_id, 1) }
                .is_success()
                .map_err(|e| new_error!("hv_vcpus_exit({id}) failed: {e}"))?;
        }
        Ok(())
    }
    pub(super) fn has_active_target(&self, id: usize) -> bool {
        id < 8 && self.targets[id].load(Ordering::SeqCst) != NO_TARGET
    }
}

impl EpochKicker for HvfKicks {
    fn send_kick(&self, mask: u8) -> Result<()> {
        self.send_raw(mask)
    }

    fn tombstone_kicks(&self) {
        self.tombstoned.store(true, Ordering::Release);
    }

    #[cfg(all(test, not(loom)))]
    fn has_target(&self, id: usize) -> bool {
        self.has_active_target(id)
    }
}

pub(super) struct TargetGuard<'a> {
    kicks: &'a HvfKicks,
    id: usize,
}

impl<'a> TargetGuard<'a> {
    pub(super) fn arm(kicks: &'a HvfKicks, id: usize, hv_id: bindings::hv_vcpu_t) -> Self {
        kicks.targets[id].store(hv_id.0, Ordering::SeqCst);
        Self { kicks, id }
    }
}

impl Drop for TargetGuard<'_> {
    fn drop(&mut self) {
        self.kicks.targets[self.id].store(NO_TARGET, Ordering::SeqCst);
    }
}

pub(super) struct Partition {
    pub(super) count: usize,
    pub(super) space: Arc<MemorySpace>,
    pub(super) backing: image::Backing,
    pub(super) scratch: HostSharedMemory,
    pub(super) kicks: Arc<HvfKicks>,
    pub(super) epoch: Arc<Epoch>,
    pub(super) ipi_pacers: Arc<[parking_lot::Mutex<IpiPacer>]>,
    _cpu_reservation: CpuReservation,
}

impl Partition {
    #[cfg(crashdump)]
    pub(super) fn into_crash_backings(self) -> (image::Backing, HostSharedMemory) {
        let Self {
            space,
            backing,
            scratch,
            _cpu_reservation,
            ..
        } = self;
        drop(space);
        drop(_cpu_reservation);
        (backing, scratch)
    }

    pub(super) fn new(
        count: usize,
        space: Arc<MemorySpace>,
        backing: image::Backing,
        scratch: HostSharedMemory,
    ) -> Result<Self> {
        if !(2..=8).contains(&count) {
            return Err(new_error!("unsupported HVF SMP vCPU count {count}"));
        }
        ensure_hv_vm_created().map_err(|e| new_error!("create HVF VM: {e}"))?;
        let reservation_deadline = Instant::now() + Duration::from_secs(5);
        let reservation = loop {
            let remaining = reservation_deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return Err(new_error!(
                    "timed out reserving {count} HVF vCPUs from process limit"
                ));
            }
            match reserve_cpus(count as u64, remaining.min(Duration::from_millis(50))) {
                Ok(res) => break res,
                Err(TimeoutableError::Timeout) => continue,
                Err(TimeoutableError::Error(e)) => {
                    return Err(new_error!("reserve {count} HVF vCPUs: {e}"));
                }
            }
        };
        let ipi_pacers: Vec<parking_lot::Mutex<IpiPacer>> = (0..count)
            .map(|_| parking_lot::Mutex::new(IpiPacer::default()))
            .collect();
        let epoch = Arc::new(Epoch::new(count, &scratch)?);
        Ok(Self {
            count,
            space,
            backing,
            scratch,
            kicks: Arc::new(HvfKicks::new()),
            epoch,
            ipi_pacers: ipi_pacers.into(),
            _cpu_reservation: reservation,
        })
    }
}
