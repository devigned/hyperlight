// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The Hyperlight Authors.

//! Multi-vCPU all-stop GDB coordinator shared by Linux x86-64 KVM SMP and
//! macOS Apple Silicon AArch64 HVF SMP.
//!
//! Every hypervisor register or debug-control operation runs strictly on the
//! owning vCPU thread via [`SmpDebugVcpuOps`], keeping `!Send` `HvfCpu` handles
//! thread-local while presenting a unified `Tid(1..=initialized_vcpus)` target.

use std::collections::HashMap;
use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};

use parking_lot::{Condvar, Mutex};

use super::arch::{MAX_NO_OF_HW_BP, SW_BP, SW_BP_SIZE, translate_stage1_gva};
use super::{
    DebugCommChannel, DebugMemoryAccessError, DebugMsg, DebugResponse, ThreadResumeAction,
    VcpuStopReason, create_gdb_thread,
};
use crate::Result;
use crate::hypervisor::epoch::{Epoch, EpochKicker};
use crate::hypervisor::regs::{CommonFpu, CommonRegisters};
use crate::hypervisor::{InterruptHandle, InterruptHandleInternal, InterruptHandleStateMachine};

/// Owner-thread-local vCPU operations used at all-stop checkpoints.
pub(crate) trait SmpDebugVcpuOps {
    fn read_state(&mut self) -> Result<(CommonRegisters, CommonFpu, u64)>;
    fn write_state(&mut self, regs: &CommonRegisters, fpu: &CommonFpu) -> Result<()>;
    fn apply_debug(
        &mut self,
        enabled: bool,
        single_step: bool,
        hw_breakpoints: &[Option<u64>; MAX_NO_OF_HW_BP],
    ) -> Result<()>;
}

/// Partition memory resolver for Stage-1 GVA translation and GDB memory R/W.
pub(crate) trait SmpDebugMemOps {
    fn code_section_offset(&self) -> u64;
    fn default_root_pt(&self) -> u64;
    fn resolve_gpa(
        &self,
        gpa: u64,
        len: usize,
        allow_code_bp: bool,
    ) -> Option<(Range<usize>, bool)>;
}

#[derive(Clone, Default)]
pub(crate) struct VcpuDebugSnapshot {
    pub(crate) regs: CommonRegisters,
    pub(crate) fpu: CommonFpu,
    pub(crate) root_pt: u64,
}

struct SmpDebugInner {
    gdb_conn: Option<DebugCommChannel<DebugResponse, DebugMsg>>,
    enabled: bool,
    initial_stop_pending: bool,
    interrupt_sent: bool,
    interrupt_requested: bool,
    epoch_closing: bool,
    initialized_mask: u8,
    active_loop_mask: u8,
    parked_at_barrier_mask: u8,
    frozen_mask: u8,
    step_mask: u8,
    dirty_regs_mask: u8,
    stop_pending: Option<(u8, VcpuStopReason)>,
    leader_serviced: bool,
    hw_breakpoints: [Option<u64>; MAX_NO_OF_HW_BP],
    sw_breakpoints: HashMap<u64, [u8; SW_BP_SIZE]>,
    snapshots: [VcpuDebugSnapshot; 8],
    active_kicks: Option<std::sync::Weak<dyn EpochKicker>>,
}

/// Persistent GDB debug session attached to an SMP sandbox across `boot` and `call` epochs.
pub(crate) struct SmpDebugSession {
    count: usize,
    dropped: AtomicBool,
    enabled_fast: AtomicBool,
    dirty_regs_fast: AtomicU8,
    inner: Mutex<SmpDebugInner>,
    cv: Condvar,
}

impl std::fmt::Debug for SmpDebugSession {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SmpDebugSession")
            .field("count", &self.count)
            .field("enabled", &self.is_enabled())
            .finish()
    }
}

/// Debugger-facing [`InterruptHandle`] that requests a non-destructive `SIGINT`
/// all-stop pause instead of poisoning the SMP [`Epoch`].
struct SmpDebugInterruptHandle {
    state: InterruptHandleStateMachine,
    session: Arc<SmpDebugSession>,
}

impl std::fmt::Debug for SmpDebugInterruptHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SmpDebugInterruptHandle").finish()
    }
}

impl InterruptHandleInternal for SmpDebugInterruptHandle {
    fn state(&self) -> &InterruptHandleStateMachine {
        &self.state
    }

    fn common_kill(&self) -> bool {
        self.session.request_debugger_interrupt()
    }
}

impl InterruptHandle for SmpDebugInterruptHandle {
    fn kill(&self) -> bool {
        self.session.request_debugger_interrupt()
    }

    fn kill_from_debugger(&self) -> bool {
        self.session.request_debugger_interrupt()
    }

    fn dropped(&self) -> bool {
        self.session.dropped.load(Ordering::Acquire)
    }
}

impl SmpDebugSession {
    pub(crate) fn bind(port: u16, count: usize, default_root_pt: u64) -> Option<Arc<Self>> {
        let gdb_conn = match create_gdb_thread(port) {
            Ok(conn) => conn,
            Err(e) => {
                tracing::error!("Could not create SMP GDB connection on port {port}: {e:#}");
                return None;
            }
        };
        let snapshots = std::array::from_fn(|_| VcpuDebugSnapshot {
            regs: CommonRegisters::default(),
            fpu: CommonFpu::default(),
            root_pt: default_root_pt,
        });
        Some(Arc::new(Self {
            count,
            dropped: AtomicBool::new(false),
            enabled_fast: AtomicBool::new(true),
            dirty_regs_fast: AtomicU8::new(0),
            inner: Mutex::new(SmpDebugInner {
                gdb_conn: Some(gdb_conn),
                enabled: true,
                initial_stop_pending: true,
                interrupt_sent: false,
                interrupt_requested: false,
                epoch_closing: false,
                initialized_mask: 1,
                active_loop_mask: 0,
                parked_at_barrier_mask: 0,
                frozen_mask: 0,
                step_mask: 0,
                dirty_regs_mask: 0,
                stop_pending: None,
                leader_serviced: false,
                hw_breakpoints: [None; MAX_NO_OF_HW_BP],
                sw_breakpoints: HashMap::new(),
                snapshots,
                active_kicks: None,
            }),
            cv: Condvar::new(),
        }))
    }

    pub(crate) fn is_enabled(&self) -> bool {
        self.enabled_fast.load(Ordering::Acquire)
    }

    pub(crate) fn has_dirty_regs(&self, id: usize) -> bool {
        id < self.count && (self.dirty_regs_fast.load(Ordering::Acquire) & (1 << id)) != 0
    }

    pub(crate) fn mark_dropped(&self) {
        self.dropped.store(true, Ordering::Release);
        let mut guard = self.inner.lock();
        guard.epoch_closing = true;
        guard.frozen_mask = 0;
        guard.stop_pending = None;
        guard.gdb_conn = None;
        guard.enabled = false;
        self.enabled_fast.store(false, Ordering::Release);
        self.cv.notify_all();
    }

    pub(crate) fn reset_for_boot(&self, default_root_pt: u64) {
        let mut guard = self.inner.lock();
        guard.initialized_mask = 1;
        guard.active_loop_mask = 0;
        guard.parked_at_barrier_mask = 0;
        guard.frozen_mask = 0;
        guard.step_mask = 0;
        guard.dirty_regs_mask = 0;
        self.dirty_regs_fast.store(0, Ordering::Release);
        guard.stop_pending = None;
        guard.leader_serviced = false;
        guard.epoch_closing = false;
        guard.sw_breakpoints.clear();
        for snap in &mut guard.snapshots {
            *snap = VcpuDebugSnapshot {
                regs: CommonRegisters::default(),
                fpu: CommonFpu::default(),
                root_pt: default_root_pt,
            };
        }
    }

    pub(crate) fn begin_epoch(
        self: &Arc<Self>,
        kicks: std::sync::Weak<dyn EpochKicker>,
    ) -> Result<()> {
        let mut guard = self.inner.lock();
        guard.epoch_closing = false;
        guard.active_loop_mask = 0;
        guard.parked_at_barrier_mask = 0;
        guard.frozen_mask = 0;
        guard.stop_pending = None;
        guard.leader_serviced = false;
        guard.active_kicks = Some(kicks);

        if guard.enabled
            && !guard.interrupt_sent
            && let Some(conn) = guard.gdb_conn.as_ref()
        {
            let handle: Arc<dyn InterruptHandle> = Arc::new(SmpDebugInterruptHandle {
                state: InterruptHandleStateMachine::new(),
                session: self.clone(),
            });
            if conn.send(DebugResponse::InterruptHandle(handle)).is_err() {
                guard.enabled = false;
                guard.gdb_conn = None;
                self.enabled_fast.store(false, Ordering::Release);
            } else {
                guard.interrupt_sent = true;
            }
        }
        Ok(())
    }

    pub(crate) fn release_all_for_epoch_end(&self) {
        let mut guard = self.inner.lock();
        guard.epoch_closing = true;
        guard.frozen_mask = 0;
        guard.stop_pending = None;
        guard.active_kicks = None;
        self.cv.notify_all();
    }

    pub(crate) fn record_ap_initialized(&self, id: usize, snapshot: VcpuDebugSnapshot) {
        let mut guard = self.inner.lock();
        if id < self.count {
            guard.initialized_mask |= 1 << id;
            if (guard.dirty_regs_mask & (1 << id)) == 0 {
                guard.snapshots[id] = snapshot;
            }
        }
    }

    pub(crate) fn should_yield_to_barrier(&self, id: usize) -> bool {
        if !self.is_enabled() {
            return false;
        }
        let guard = self.inner.lock();
        guard.enabled
            && !guard.epoch_closing
            && ((id == 0 && guard.initial_stop_pending)
                || guard.stop_pending.is_some()
                || guard.interrupt_requested
                || (guard.frozen_mask & (1 << id)) != 0)
    }

    pub(crate) fn enter_run_loop(&self, id: usize) {
        let mut guard = self.inner.lock();
        guard.active_loop_mask |= 1 << id;
        guard.initialized_mask |= 1 << id;
    }

    pub(crate) fn leave_run_loop(&self, id: usize) {
        let mut guard = self.inner.lock();
        guard.active_loop_mask &= !(1 << id);
        guard.parked_at_barrier_mask &= !(1 << id);
        guard.frozen_mask &= !(1 << id);
        self.cv.notify_all();
    }

    pub(crate) fn leave_for_park(&self, id: usize, parked_snapshot: VcpuDebugSnapshot) {
        let mut guard = self.inner.lock();
        if (guard.dirty_regs_mask & (1 << id)) == 0 {
            guard.snapshots[id] = parked_snapshot;
        }
        guard.active_loop_mask &= !(1 << id);
        guard.parked_at_barrier_mask &= !(1 << id);
        guard.frozen_mask &= !(1 << id);
        self.cv.notify_all();
    }

    pub(crate) fn reenter_from_park(
        &self,
        id: usize,
        ops: &mut dyn SmpDebugVcpuOps,
        epoch: &Epoch,
        mem: &dyn SmpDebugMemOps,
        kicks: &dyn EpochKicker,
    ) -> Result<()> {
        {
            let mut guard = self.inner.lock();
            guard.active_loop_mask |= 1 << id;
            if (guard.dirty_regs_mask & (1 << id)) != 0 {
                let snap = guard.snapshots[id].clone();
                guard.dirty_regs_mask &= !(1 << id);
                self.dirty_regs_fast
                    .store(guard.dirty_regs_mask, Ordering::Release);
                drop(guard);
                ops.write_state(&snap.regs, &snap.fpu)?;
            }
        }
        self.before_vcpu_enter(id, ops, epoch, mem, kicks)
            .map(|_| ())
    }

    fn request_debugger_interrupt(&self) -> bool {
        let kicks = {
            let mut guard = self.inner.lock();
            if !guard.enabled {
                return false;
            }
            guard.interrupt_requested = true;
            guard.active_kicks.as_ref().and_then(|w| w.upgrade())
        };
        if let Some(kicks) = kicks {
            let _ = kicks.send_kick(0xff);
        }
        self.cv.notify_all();
        true
    }

    pub(crate) fn on_debug_exit(
        &self,
        id: usize,
        stop_reason: VcpuStopReason,
        kicks: &dyn EpochKicker,
    ) {
        let peer_mask = {
            let mut guard = self.inner.lock();
            if matches!(stop_reason, VcpuStopReason::DoneStep) {
                guard.step_mask &= !(1 << id);
            }
            if !guard.enabled || guard.epoch_closing {
                return;
            }
            if guard.stop_pending.is_none() {
                guard.stop_pending = Some((id as u8, stop_reason));
                guard.leader_serviced = false;
                guard.frozen_mask = 0;
                guard.active_loop_mask & !(1 << id)
            } else {
                0
            }
        };
        if peer_mask != 0 {
            let _ = kicks.send_kick(peer_mask);
        }
        self.cv.notify_all();
    }

    pub(crate) fn on_crash(
        &self,
        id: usize,
        ops: &mut dyn SmpDebugVcpuOps,
        epoch: &Epoch,
        mem: &dyn SmpDebugMemOps,
        kicks: &dyn EpochKicker,
    ) {
        if !self.is_enabled() {
            return;
        }
        self.on_debug_exit(id, VcpuStopReason::Crash, kicks);
        let _ = self.before_vcpu_enter(id, ops, epoch, mem, kicks);
    }

    pub(crate) fn before_vcpu_enter(
        &self,
        id: usize,
        ops: &mut dyn SmpDebugVcpuOps,
        epoch: &Epoch,
        mem: &dyn SmpDebugMemOps,
        kicks: &dyn EpochKicker,
    ) -> Result<Option<(bool, [Option<u64>; MAX_NO_OF_HW_BP])>> {
        if !self.is_enabled() {
            let writeback = if self.has_dirty_regs(id) {
                let mut guard = self.inner.lock();
                if (guard.dirty_regs_mask & (1 << id)) != 0 {
                    guard.dirty_regs_mask &= !(1 << id);
                    self.dirty_regs_fast
                        .store(guard.dirty_regs_mask, Ordering::Release);
                    Some(guard.snapshots[id].clone())
                } else {
                    None
                }
            } else {
                None
            };
            if let Some(snap) = writeback {
                ops.write_state(&snap.regs, &snap.fpu)?;
            }
            ops.apply_debug(false, false, &[None; MAX_NO_OF_HW_BP])?;
            return Ok(None);
        }

        let mut kick_peers = 0u8;
        let need_barrier = {
            let mut guard = self.inner.lock();
            if !guard.enabled {
                false
            } else if guard.epoch_closing || epoch.is_closed() {
                return Err(crate::HyperlightError::ExecutionCanceledByHost());
            } else {
                if id == 0 && guard.initial_stop_pending {
                    guard.initial_stop_pending = false;
                    if guard.stop_pending.is_none() {
                        guard.stop_pending = Some((0, VcpuStopReason::HwBp));
                        guard.leader_serviced = false;
                        guard.frozen_mask = 0;
                        kick_peers = guard.active_loop_mask & !(1 << id);
                    }
                } else if guard.interrupt_requested {
                    guard.interrupt_requested = false;
                    if guard.stop_pending.is_none() {
                        guard.stop_pending = Some((id as u8, VcpuStopReason::Interrupt));
                        guard.leader_serviced = false;
                        guard.frozen_mask = 0;
                        kick_peers = guard.active_loop_mask & !(1 << id);
                    }
                }
                guard.stop_pending.is_some() || (guard.frozen_mask & (1 << id)) != 0
            }
        };

        if kick_peers != 0 {
            let _ = kicks.send_kick(kick_peers);
            self.cv.notify_all();
        }

        if need_barrier {
            self.park_at_barrier(id, ops, epoch, mem)?;
        }

        let (enabled, single_step, hw_bps, writeback) = {
            let mut guard = self.inner.lock();
            if guard.epoch_closing || epoch.is_closed() {
                return Err(crate::HyperlightError::ExecutionCanceledByHost());
            }
            let wb = if (guard.dirty_regs_mask & (1 << id)) != 0 {
                guard.dirty_regs_mask &= !(1 << id);
                self.dirty_regs_fast
                    .store(guard.dirty_regs_mask, Ordering::Release);
                Some(guard.snapshots[id].clone())
            } else {
                None
            };
            (
                guard.enabled,
                (guard.step_mask & (1 << id)) != 0,
                guard.hw_breakpoints,
                wb,
            )
        };

        if let Some(snap) = writeback {
            ops.write_state(&snap.regs, &snap.fpu)?;
        }
        ops.apply_debug(enabled, single_step, &hw_bps)?;
        Ok(enabled.then_some((single_step, hw_bps)))
    }

    fn park_at_barrier(
        &self,
        id: usize,
        ops: &mut dyn SmpDebugVcpuOps,
        epoch: &Epoch,
        mem: &dyn SmpDebugMemOps,
    ) -> Result<()> {
        let (regs, fpu, root_pt) = ops.read_state()?;
        let mut guard = self.inner.lock();
        if (guard.dirty_regs_mask & (1 << id)) == 0 {
            guard.snapshots[id] = VcpuDebugSnapshot {
                regs,
                fpu,
                root_pt: if root_pt != 0 {
                    root_pt
                } else {
                    mem.default_root_pt()
                },
            };
        }
        guard.parked_at_barrier_mask |= 1 << id;
        self.cv.notify_all();

        loop {
            if !guard.enabled || guard.epoch_closing || epoch.is_closed() {
                guard.parked_at_barrier_mask &= !(1 << id);
                self.cv.notify_all();
                if guard.epoch_closing || epoch.is_closed() {
                    return Err(crate::HyperlightError::ExecutionCanceledByHost());
                }
                return Ok(());
            }

            if let Some((leader, reason)) = guard.stop_pending {
                if usize::from(leader) == id && !guard.leader_serviced {
                    let target_mask = guard.active_loop_mask;
                    if (guard.parked_at_barrier_mask & target_mask) == target_mask {
                        guard.leader_serviced = true;
                        let res = self.service_gdb_requests(&mut guard, leader, reason, epoch, mem);
                        self.cv.notify_all();
                        res?;
                        continue;
                    }
                    let timed_out = self
                        .cv
                        .wait_for(&mut guard, std::time::Duration::from_millis(1))
                        .timed_out();
                    if timed_out {
                        let missing = guard.active_loop_mask & !guard.parked_at_barrier_mask;
                        let kicks = guard.active_kicks.as_ref().and_then(|w| w.upgrade());
                        if missing != 0
                            && let Some(kicks) = kicks
                        {
                            parking_lot::MutexGuard::unlocked(&mut guard, || {
                                let _ = kicks.send_kick(missing);
                            });
                        }
                    }
                    continue;
                }
                self.cv.wait(&mut guard);
                continue;
            }

            if (guard.frozen_mask & (1 << id)) != 0 {
                // While frozen by scheduler-locking, wake if a debugger interrupt arrives.
                if guard.interrupt_requested {
                    guard.interrupt_requested = false;
                    guard.stop_pending = Some((id as u8, VcpuStopReason::Interrupt));
                    guard.leader_serviced = false;
                    guard.frozen_mask = 0;
                    continue;
                }
                self.cv.wait(&mut guard);
                continue;
            }

            guard.parked_at_barrier_mask &= !(1 << id);
            self.cv.notify_all();
            return Ok(());
        }
    }

    fn disable_and_restore_sw_bps(&self, guard: &mut SmpDebugInner, mem: &dyn SmpDebugMemOps) {
        let sw_bps: Vec<(u64, [u8; SW_BP_SIZE])> = guard.sw_breakpoints.drain().collect();
        let root_pt = Self::effective_root_pt(guard, 0, mem);
        for (gva, saved) in sw_bps {
            let _ = Self::write_gva_bytes(root_pt, gva, &saved, mem, true);
        }
        guard.hw_breakpoints = [None; MAX_NO_OF_HW_BP];
        guard.step_mask = 0;
        guard.frozen_mask = 0;
        guard.stop_pending = None;
        guard.enabled = false;
        self.enabled_fast.store(false, Ordering::Release);
    }

    fn service_gdb_requests(
        &self,
        guard: &mut parking_lot::MutexGuard<'_, SmpDebugInner>,
        stopper_id: u8,
        stop_reason: VcpuStopReason,
        epoch: &Epoch,
        mem: &dyn SmpDebugMemOps,
    ) -> Result<()> {
        let stop_tid = u32::from(stopper_id) + 1;
        let Some(conn) = guard.gdb_conn.as_ref() else {
            self.disable_and_restore_sw_bps(guard, mem);
            return Ok(());
        };
        if conn
            .send(DebugResponse::VcpuStopped(stop_tid, stop_reason))
            .is_err()
        {
            guard.gdb_conn = None;
            self.disable_and_restore_sw_bps(guard, mem);
            return Ok(());
        }

        let is_crash = matches!(stop_reason, VcpuStopReason::Crash);

        loop {
            if guard.epoch_closing || epoch.is_closed() {
                guard.stop_pending = None;
                return Err(crate::HyperlightError::ExecutionCanceledByHost());
            }
            let Some(rx) = guard.gdb_conn.as_ref().map(|c| c.rx.clone()) else {
                self.disable_and_restore_sw_bps(guard, mem);
                return Ok(());
            };
            let recv_res = parking_lot::MutexGuard::unlocked(guard, || {
                rx.recv_timeout(std::time::Duration::from_millis(10))
            });
            let req = match recv_res {
                Ok(req) => req,
                Err(crossbeam_channel::RecvTimeoutError::Timeout) => continue,
                Err(crossbeam_channel::RecvTimeoutError::Disconnected) => {
                    guard.gdb_conn = None;
                    self.disable_and_restore_sw_bps(guard, mem);
                    return Ok(());
                }
            };

            let mut deny_crash_resume = false;
            let mut synthetic_parked_stop_tid: Option<u32> = None;
            let mut finish_stop = false;

            let rsp = match req {
                DebugMsg::DisableDebug => {
                    self.disable_and_restore_sw_bps(guard, mem);
                    finish_stop = true;
                    DebugResponse::DisableDebug
                }
                DebugMsg::Resume { .. } if is_crash => {
                    deny_crash_resume = true;
                    DebugResponse::NotAllowed
                }
                DebugMsg::AddHwBreakpoint(_)
                | DebugMsg::AddSwBreakpoint(_)
                | DebugMsg::RemoveHwBreakpoint(_)
                | DebugMsg::RemoveSwBreakpoint(_)
                | DebugMsg::WriteAddr { .. }
                | DebugMsg::WriteRegisters { .. }
                    if is_crash =>
                {
                    DebugResponse::NotAllowed
                }
                DebugMsg::GetCodeSectionOffset => {
                    DebugResponse::GetCodeSectionOffset(mem.code_section_offset())
                }
                DebugMsg::ListThreads => {
                    let tids: Vec<u8> = (0..self.count)
                        .filter(|&i| (guard.initialized_mask & (1 << i)) != 0)
                        .map(|i| (i + 1) as u8)
                        .collect();
                    DebugResponse::ListThreads(tids)
                }
                DebugMsg::ReadRegisters { tid } => {
                    if let Some(idx) = Self::tid_to_index(guard, self.count, tid) {
                        let snap = &guard.snapshots[idx];
                        DebugResponse::ReadRegisters(Box::new((snap.regs, snap.fpu)))
                    } else {
                        DebugResponse::ErrorOccurred
                    }
                }
                DebugMsg::WriteRegisters { tid, regs } => {
                    if let Some(idx) = Self::tid_to_index(guard, self.count, tid) {
                        let (r, f) = *regs;
                        guard.snapshots[idx].regs = r;
                        guard.snapshots[idx].fpu = f;
                        guard.dirty_regs_mask |= 1 << idx;
                        self.dirty_regs_fast
                            .store(guard.dirty_regs_mask, Ordering::Release);
                        DebugResponse::WriteRegisters
                    } else {
                        DebugResponse::ErrorOccurred
                    }
                }
                DebugMsg::ReadAddr { tid, gva, len } => {
                    let idx = Self::tid_to_index(guard, self.count, tid).unwrap_or(0);
                    let root_pt = Self::effective_root_pt(guard, idx, mem);
                    match Self::read_gva_bytes(root_pt, gva, len, mem) {
                        Ok(bytes) => DebugResponse::ReadAddr(bytes),
                        Err(_) => DebugResponse::ErrorOccurred,
                    }
                }
                DebugMsg::WriteAddr { tid, gva, data } => {
                    let idx = Self::tid_to_index(guard, self.count, tid).unwrap_or(0);
                    let root_pt = Self::effective_root_pt(guard, idx, mem);
                    match Self::write_gva_bytes(root_pt, gva, &data, mem, false) {
                        Ok(()) => DebugResponse::WriteAddr,
                        Err(_) => DebugResponse::ErrorOccurred,
                    }
                }
                DebugMsg::AddHwBreakpoint(addr) => {
                    #[cfg(target_arch = "aarch64")]
                    let norm = addr & !0b11;
                    #[cfg(target_arch = "x86_64")]
                    let norm = addr;
                    if guard.hw_breakpoints.contains(&Some(norm)) {
                        DebugResponse::AddHwBreakpoint(true)
                    } else if let Some(slot) = guard.hw_breakpoints.iter_mut().find(|s| s.is_none())
                    {
                        *slot = Some(norm);
                        DebugResponse::AddHwBreakpoint(true)
                    } else {
                        DebugResponse::AddHwBreakpoint(false)
                    }
                }
                DebugMsg::RemoveHwBreakpoint(addr) => {
                    #[cfg(target_arch = "aarch64")]
                    let norm = addr & !0b11;
                    #[cfg(target_arch = "x86_64")]
                    let norm = addr;
                    if let Some(slot) = guard.hw_breakpoints.iter_mut().find(|s| **s == Some(norm))
                    {
                        *slot = None;
                        DebugResponse::RemoveHwBreakpoint(true)
                    } else {
                        DebugResponse::RemoveHwBreakpoint(false)
                    }
                }
                DebugMsg::AddSwBreakpoint(gva) => {
                    if guard.sw_breakpoints.contains_key(&gva) {
                        DebugResponse::AddSwBreakpoint(true)
                    } else {
                        let root_pt = Self::effective_root_pt(guard, 0, mem);
                        match Self::read_gva_bytes(root_pt, gva, SW_BP_SIZE, mem) {
                            Ok(orig) => {
                                if let Ok(saved) = orig.try_into()
                                    && Self::write_gva_bytes(root_pt, gva, &SW_BP, mem, true)
                                        .is_ok()
                                {
                                    guard.sw_breakpoints.insert(gva, saved);
                                    DebugResponse::AddSwBreakpoint(true)
                                } else {
                                    DebugResponse::AddSwBreakpoint(false)
                                }
                            }
                            Err(_) => DebugResponse::AddSwBreakpoint(false),
                        }
                    }
                }
                DebugMsg::RemoveSwBreakpoint(gva) => {
                    if let Some(saved) = guard.sw_breakpoints.remove(&gva) {
                        let root_pt = Self::effective_root_pt(guard, 0, mem);
                        let ok = Self::write_gva_bytes(root_pt, gva, &saved, mem, true).is_ok();
                        DebugResponse::RemoveSwBreakpoint(ok)
                    } else {
                        DebugResponse::RemoveSwBreakpoint(false)
                    }
                }
                DebugMsg::Resume {
                    actions,
                    scheduler_lock,
                } => {
                    let mut next_step = 0u8;
                    let mut next_frozen = 0u8;
                    let mut first_explicit_tid: Option<u32> = None;
                    for idx in 0..self.count {
                        let tid = (idx + 1) as u32;
                        let explicit = actions.iter().find(|(t, _)| *t == tid).map(|(_, a)| *a);
                        match explicit {
                            Some(ThreadResumeAction::Step) => {
                                first_explicit_tid.get_or_insert(tid);
                                if (guard.initialized_mask & (1 << idx)) != 0 {
                                    next_step |= 1 << idx;
                                }
                            }
                            Some(ThreadResumeAction::Continue) => {
                                first_explicit_tid.get_or_insert(tid);
                            }
                            None if scheduler_lock => {
                                next_frozen |= 1 << idx;
                            }
                            None => {}
                        }
                    }
                    if scheduler_lock && (guard.active_loop_mask & !next_frozen) == 0 {
                        guard.step_mask = 0;
                        guard.frozen_mask = 0;
                        synthetic_parked_stop_tid = Some(first_explicit_tid.unwrap_or(stop_tid));
                    } else {
                        guard.step_mask = next_step;
                        guard.frozen_mask = next_frozen;
                        guard.stop_pending = None;
                        finish_stop = true;
                    }
                    DebugResponse::Resume
                }
            };

            if let Some(conn) = guard.gdb_conn.as_ref() {
                let _ = conn.send(rsp);
                if deny_crash_resume {
                    let _ = conn.send(DebugResponse::VcpuStopped(stop_tid, VcpuStopReason::Crash));
                }
                if let Some(parked_tid) = synthetic_parked_stop_tid {
                    let _ = conn.send(DebugResponse::VcpuStopped(
                        parked_tid,
                        VcpuStopReason::DoneStep,
                    ));
                }
            }
            if finish_stop {
                if matches!(stop_reason, VcpuStopReason::Crash) {
                    return Ok(());
                }
                return Ok(());
            }
        }
    }

    fn tid_to_index(guard: &SmpDebugInner, count: usize, tid: u32) -> Option<usize> {
        let idx = usize::try_from(tid.checked_sub(1)?).ok()?;
        (idx < count && (guard.initialized_mask & (1 << idx)) != 0).then_some(idx)
    }

    fn effective_root_pt(guard: &SmpDebugInner, idx: usize, mem: &dyn SmpDebugMemOps) -> u64 {
        let r = guard.snapshots[idx].root_pt;
        if r != 0 {
            return r;
        }
        let r0 = guard.snapshots[0].root_pt;
        if r0 != 0 { r0 } else { mem.default_root_pt() }
    }

    fn read_gva_bytes(
        root_pt: u64,
        mut gva: u64,
        len: usize,
        mem: &dyn SmpDebugMemOps,
    ) -> std::result::Result<Vec<u8>, DebugMemoryAccessError> {
        let mut out = vec![0u8; len];
        let mut dst = &mut out[..];
        while !dst.is_empty() {
            let gpa = translate_stage1_gva(root_pt, gva, |pa, sz| {
                mem.resolve_gpa(pa, sz, false).map(|(r, _)| r)
            })
            .map_err(|_| DebugMemoryAccessError::TranslateGuestAddress(gva))?;
            let page_rem = hyperlight_common::vmem::PAGE_SIZE
                - (gpa as usize & (hyperlight_common::vmem::PAGE_SIZE - 1));
            let chunk = dst.len().min(page_rem);
            let (host, _) = mem
                .resolve_gpa(gpa, chunk, false)
                .ok_or(DebugMemoryAccessError::TranslateGuestAddress(gpa))?;
            // SAFETY: All active vCPUs are parked at the all-stop barrier while reading `host`.
            let src = unsafe { std::slice::from_raw_parts(host.start as *const u8, chunk) };
            dst[..chunk].copy_from_slice(src);
            dst = &mut dst[chunk..];
            gva = gva
                .checked_add(chunk as u64)
                .ok_or(DebugMemoryAccessError::TranslateGuestAddress(gva))?;
        }
        Ok(out)
    }

    fn write_gva_bytes(
        root_pt: u64,
        mut gva: u64,
        mut data: &[u8],
        mem: &dyn SmpDebugMemOps,
        allow_code_bp: bool,
    ) -> std::result::Result<(), DebugMemoryAccessError> {
        while !data.is_empty() {
            let gpa = translate_stage1_gva(root_pt, gva, |pa, sz| {
                mem.resolve_gpa(pa, sz, allow_code_bp).map(|(r, _)| r)
            })
            .map_err(|_| DebugMemoryAccessError::TranslateGuestAddress(gva))?;
            let page_rem = hyperlight_common::vmem::PAGE_SIZE
                - (gpa as usize & (hyperlight_common::vmem::PAGE_SIZE - 1));
            let chunk = data.len().min(page_rem);
            let (host, host_writable) = mem
                .resolve_gpa(gpa, chunk, allow_code_bp)
                .ok_or(DebugMemoryAccessError::TranslateGuestAddress(gpa))?;
            if !host_writable {
                return Err(DebugMemoryAccessError::WriteToReadOnly);
            }
            // SAFETY: All active vCPUs are parked at the all-stop barrier and `host_writable`
            // confirms `[host.start, host.start + chunk)` belongs to a private RW host mapping.
            unsafe {
                std::ptr::copy_nonoverlapping(data.as_ptr(), host.start as *mut u8, chunk);
            }
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            {
                unsafe extern "C" {
                    fn sys_icache_invalidate(start: *mut core::ffi::c_void, len: usize);
                }
                // SAFETY: `[host.start, host.start + chunk)` is a valid private host mapping.
                unsafe {
                    sys_icache_invalidate(host.start as *mut core::ffi::c_void, chunk);
                }
            }
            data = &data[chunk..];
            gva = gva
                .checked_add(chunk as u64)
                .ok_or(DebugMemoryAccessError::TranslateGuestAddress(gva))?;
        }
        Ok(())
    }
}

#[cfg(all(test, not(loom)))]
mod tests {
    use super::*;
    use crate::mem::shared_mem::ExclusiveSharedMemory;

    struct DummyOps {
        regs: CommonRegisters,
        fpu: CommonFpu,
        write_count: usize,
        last_apply: Option<(bool, bool, [Option<u64>; MAX_NO_OF_HW_BP])>,
    }

    impl SmpDebugVcpuOps for DummyOps {
        fn read_state(&mut self) -> Result<(CommonRegisters, CommonFpu, u64)> {
            Ok((self.regs, self.fpu, 0x1000))
        }

        fn write_state(&mut self, regs: &CommonRegisters, fpu: &CommonFpu) -> Result<()> {
            self.regs = *regs;
            self.fpu = *fpu;
            self.write_count += 1;
            Ok(())
        }

        fn apply_debug(
            &mut self,
            enabled: bool,
            single_step: bool,
            hw_breakpoints: &[Option<u64>; MAX_NO_OF_HW_BP],
        ) -> Result<()> {
            self.last_apply = Some((enabled, single_step, *hw_breakpoints));
            Ok(())
        }
    }

    struct DummyMem;

    impl SmpDebugMemOps for DummyMem {
        fn code_section_offset(&self) -> u64 {
            0
        }

        fn default_root_pt(&self) -> u64 {
            0x1000
        }

        fn resolve_gpa(
            &self,
            _gpa: u64,
            _len: usize,
            _allow_code_bp: bool,
        ) -> Option<(Range<usize>, bool)> {
            None
        }
    }

    struct DummyKicks;

    impl EpochKicker for DummyKicks {
        fn send_kick(&self, _mask: u8) -> Result<()> {
            Ok(())
        }

        fn tombstone_kicks(&self) {}
    }

    #[test]
    fn detach_flushes_pending_dirty_regs_and_scrubs_debug_state() {
        let port = std::net::TcpListener::bind("localhost:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        let session = SmpDebugSession::bind(port, 2, 0x1000).unwrap();
        let mut edited = CommonRegisters::default();
        #[cfg(target_arch = "x86_64")]
        {
            edited.r13 = 0xdead_beef_cafe_002a;
        }
        #[cfg(target_arch = "aarch64")]
        {
            edited.x[19] = 0xdead_beef_cafe_002a;
        }
        session.record_ap_initialized(
            1,
            VcpuDebugSnapshot {
                regs: CommonRegisters::default(),
                fpu: CommonFpu::default(),
                root_pt: 0x1000,
            },
        );
        {
            let mut guard = session.inner.lock();
            guard.snapshots[1].regs = edited;
            guard.dirty_regs_mask |= 1 << 1;
            session
                .dirty_regs_fast
                .store(guard.dirty_regs_mask, Ordering::Release);
            guard.enabled = false;
            guard.gdb_conn = None;
            session.enabled_fast.store(false, Ordering::Release);
        }
        assert!(session.has_dirty_regs(1));
        assert!(!session.has_dirty_regs(0));

        let scratch = ExclusiveSharedMemory::new(0x10_000).unwrap().build().0;
        let epoch = Epoch::new(2, &scratch).unwrap();
        let mut ops = DummyOps {
            regs: CommonRegisters::default(),
            fpu: CommonFpu::default(),
            write_count: 0,
            last_apply: None,
        };
        let res = session
            .before_vcpu_enter(1, &mut ops, &epoch, &DummyMem, &DummyKicks)
            .unwrap();
        assert!(res.is_none());
        assert!(!session.has_dirty_regs(1));
        assert_eq!(ops.write_count, 1);
        assert_eq!(ops.regs, edited);
        assert_eq!(
            ops.last_apply,
            Some((false, false, [None; MAX_NO_OF_HW_BP]))
        );
    }
}
