// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The Hyperlight Authors.

//! Multi-vCPU KVM boot and call execution loop across `Epoch` workers.

use std::sync::atomic::{AtomicU8, Ordering};
use std::time::{Duration, Instant};

use hyperlight_common::flatbuffer_wrappers::function_call::FunctionCall;
use hyperlight_common::flatbuffer_wrappers::function_types::FunctionCallResult;
use hyperlight_common::layout::{SCRATCH_TOP_EXN_STACK_OFFSET, SCRATCH_TOP_GVA, scratch_base_gpa};
use hyperlight_common::outb::VmAction;
use kvm_bindings::kvm_regs;
use kvm_ioctls::{Kvm, VcpuExit, VcpuFd};

use super::image::{Image, Initrd, Privatization, SealedKvmSmpInitrd};
use super::{Cpu, Partition};
use crate::hypervisor::InterruptHandle;
use crate::hypervisor::epoch::{
    ApPool, ApPoolHandle, ApRunOutcome, EpochKicker, ParkExit, SmpEpochWaker, SmpInterrupt,
    SmpWakeHandle, SmpWakeSlot, Worker,
};
use crate::mem::shared_mem::{ExclusiveSharedMemory, HostSharedMemory, SharedMemory};
use crate::mem::virtq::{G2hConsumer, H2gConsumer, bind_smp_queues};
#[allow(deprecated)]
use crate::sandbox::SandboxConfiguration;
use crate::sandbox::host_funcs::FunctionRegistry;
use crate::sandbox::snapshot::paused::{
    FORBIDDEN_PIO_PORT, FrozenContinuation, KvmSmpExitStats, POISON_GPRS,
};
use crate::{Result, new_error};

enum Action {
    Continue,
    Halt,
    Start(usize, [u64; 8]),
    Park(Option<Instant>),
}

struct ArmedEpoch {
    seq: u64,
    deadline: Instant,
    timed_out: bool,
    epoch: std::sync::Weak<super::Epoch>,
    kicks: std::sync::Weak<super::Kicks>,
}

struct WatchdogState {
    next_seq: u64,
    armed: Option<ArmedEpoch>,
    sleeping_until: Option<Instant>,
    shutdown: bool,
}

struct WatchdogShared {
    state: parking_lot::Mutex<WatchdogState>,
    cv: parking_lot::Condvar,
}

/// Persistent deadline watchdog thread shared across all epochs of a [`Machine`].
/// Sleeps on a `Condvar` without waking on `Step` disarm unless a shorter deadline arrives.
struct DeadlineWatchdog {
    shared: std::sync::Arc<WatchdogShared>,
    thread: Option<std::thread::JoinHandle<()>>,
}

struct WatchdogArmGuard {
    shared: std::sync::Arc<WatchdogShared>,
    seq: u64,
    disarmed: bool,
}

impl WatchdogArmGuard {
    fn disarm(&mut self) -> bool {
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

impl Drop for WatchdogArmGuard {
    fn drop(&mut self) {
        let _ = self.disarm();
    }
}

impl DeadlineWatchdog {
    fn new() -> Self {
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

    fn arm(
        &mut self,
        deadline: Instant,
        epoch: &std::sync::Arc<super::Epoch>,
        kicks: &std::sync::Arc<super::Kicks>,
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
                kicks: std::sync::Arc::downgrade(kicks),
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
                        kicks.send_raw(mask)
                    });
                }
                state = shared.state.lock();
            }
        }
    }
}

fn port_value(port: u16, bytes: &[u8]) -> Result<u32> {
    crate::hypervisor::virtual_machine::x86_64::smp_common::decode_x86_smp_port_value(port, bytes)
}

fn install_ap_resume_regs(fd: &VcpuFd, id: u8, ap: &Ap) -> Result<()> {
    let mut current = fd
        .get_regs()
        .map_err(|e| new_error!("read parked registers: {e}"))?;
    current.rip = ap.resume;
    current.rsp = ap.stack;
    current.rdi = u64::from(id);
    current.rsi = ap.argument;
    current.rflags = 2;
    fd.set_regs(&current)
        .map_err(|e| new_error!("set resume registers: {e}"))
}

struct VcpuSlot {
    fd: VcpuFd,
    scratch: HostSharedMemory,
    queue: G2hConsumer,
    g2h_bufs: crate::sandbox::dispatch::G2hBuffers,
    ap: Option<Ap>,
    stats: super::VcpuExitStats,
}

type ApWorkerPool = ApPool<VcpuSlot, std::sync::Arc<EpochContext>, FrozenContinuation>;
type ApWorkerPoolHandle = ApPoolHandle<VcpuSlot, std::sync::Arc<EpochContext>, FrozenContinuation>;

struct EpochContext {
    image: std::sync::Arc<Image>,
    epoch: std::sync::Arc<super::Epoch>,
    wake_slot: std::sync::Arc<SmpWakeSlot>,
    user_scratch: parking_lot::Mutex<HostSharedMemory>,
    kicks: std::sync::Arc<super::Kicks>,
    vm: std::sync::Arc<kvm_ioctls::VmFd>,
    ipi_pacers: std::sync::Arc<[parking_lot::Mutex<super::IpiPacer>]>,
    pool: ApWorkerPoolHandle,
    #[cfg(test)]
    msi_count: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    vcpu_mmap_size: usize,
    registry: std::sync::Arc<FunctionRegistry>,
    startup: bool,
    online: AtomicU8,
    deadline: Instant,
}

impl SmpEpochWaker for EpochContext {
    fn epoch(&self) -> &std::sync::Arc<super::Epoch> {
        &self.epoch
    }

    fn is_vcpu_online(&self, vcpu_id: usize) -> bool {
        let count = self.image.layout.get_transport_arena().num_vcpus();
        vcpu_id < count && (self.online.load(Ordering::Acquire) & (1 << vcpu_id)) != 0
    }

    fn deliver_external_pv_irq(&self, vcpu_id: usize, vector: u8) -> Result<()> {
        let count = self.image.layout.get_transport_arena().num_vcpus();
        let mut stats = super::VcpuExitStats::default();
        if let Some((target_id, ap_worker)) = Partition::send_ipi(
            &self.vm,
            &self.epoch,
            count,
            (u32::from(vector) << 16) | vcpu_id as u32,
            &mut stats,
            #[cfg(test)]
            &self.msi_count,
        )? {
            self.pool.activate_dormant(target_id, ap_worker);
        }
        Ok(())
    }

    fn user_scratch(&self) -> (HostSharedMemory, usize) {
        (
            self.user_scratch.lock().clone(),
            self.image.layout.arena_scratch_offset(),
        )
    }
}

struct CancelPeersOnFailure<'a> {
    epoch: &'a super::Epoch,
    kicks: &'a super::Kicks,
    active: bool,
}

impl Drop for CancelPeersOnFailure<'_> {
    fn drop(&mut self) {
        if self.active {
            let _ = self
                .epoch
                .cancel_runs(Instant::now() + Duration::from_secs(2), |mask| {
                    self.kicks.send_raw(mask)
                });
        }
    }
}

fn run_ap_worker(
    ap_id: u8,
    slot: &mut VcpuSlot,
    ctx: std::sync::Arc<EpochContext>,
    worker: Worker<'static, ()>,
) -> Result<FrozenContinuation> {
    let mut cancel_peers = CancelPeersOnFailure {
        epoch: &ctx.epoch,
        kicks: &ctx.kicks,
        active: true,
    };
    let result = {
        let ap = slot
            .ap
            .as_mut()
            .ok_or_else(|| new_error!("AP {ap_id} not initialized"))?;
        let mut cpu = Cpu::from_parts(
            &ctx.epoch,
            ap_id,
            &mut slot.fd,
            slot.scratch.clone(),
            &ctx.vm,
            &ctx.kicks,
        );
        let worker_with_queue = worker.with_lease((&mut slot.queue, &mut slot.g2h_bufs));
        ctx.run_ap(&mut cpu, worker_with_queue, ap, &mut slot.stats)
    };
    match &result {
        Ok(cont) => {
            if let Some(ap) = slot.ap.as_mut() {
                ap.last_continuation = Some(*cont);
            }
            cancel_peers.active = false;
        }
        Err(crate::HyperlightError::ExecutionCanceledByHost()) => {
            cancel_peers.active = false;
        }
        Err(_) => {}
    }
    result
}

impl EpochContext {
    #[allow(clippy::too_many_arguments)]
    fn step<'w, 'q>(
        &self,
        cpu: &mut Cpu<'_>,
        start_blocks: Option<&HostSharedMemory>,
        worker: &mut Worker<
            'w,
            (
                &'q mut G2hConsumer,
                &'q mut crate::sandbox::dispatch::G2hBuffers,
            ),
        >,
        stats: &mut super::VcpuExitStats,
        owed_out: &mut Option<super::OwedOut>,
        installed_without_entry: &mut bool,
    ) -> Result<Action> {
        let id = usize::from(cpu.id);
        let control = cpu.scratch.clone();
        let layout = &self.image.layout;
        let arena = layout.get_transport_arena();
        let count = arena.num_vcpus();
        let access = || self.epoch.enter_window_copy();
        let offset = |addr: Option<u64>| -> Result<usize> {
            Ok(usize::try_from(
                addr.and_then(|a| a.checked_sub(layout.get_pt_base_gpa()))
                    .ok_or_else(|| new_error!("invalid SMP control address"))?,
            )?)
        };
        worker.check_cpu(cpu.epoch, id)?;

        enum StepExit {
            Io(u16, u32, super::OwedOut),
        }

        let result = worker.cycle(
            || -> std::result::Result<StepExit, (crate::HyperlightError, bool)> {
                let outcome = cpu.scratch.with_partition_run(|| {
                    cpu.kicks.require_unblocked().map_err(|e| (e, false))?;
                    // SAFETY: The guard removes this worker's pthread ID before it exits.
                    let worker_tid = unsafe { libc::pthread_self() } as usize;
                    *cpu.target.lock() = Some(worker_tid);
                    let _registered = super::Registered(cpu.target);
                                        let kvm_run_addr = cpu.fd.get_kvm_run() as *const _ as usize;
                    {
                        let run = cpu.fd.get_kvm_run();
                        run.immediate_exit = 0;
                        run.request_interrupt_window = 0;
                        run.kvm_valid_regs = u64::from(kvm_bindings::KVM_SYNC_X86_REGS);
                        run.kvm_dirty_regs = 0;
                        run.s.regs.regs = super::paused_to_regs(&POISON_GPRS);
                    }
                    enum ParsedExit {
                        IoOut(u16, Result<u32>),
                                                Other(String),
                    }
                    let parsed = match cpu.fd.run() {
                        Err(e) => Err(e),
                        Ok(VcpuExit::IoOut(port, bytes)) => {
                            Ok(ParsedExit::IoOut(port, port_value(port, bytes)))
                        }
                                                Ok(other) => Ok(ParsedExit::Other(format!("{other:?}"))),
                    };
                    let (synced_regs, io, data_end_ok) = {
                        let run = cpu.fd.get_kvm_run();
                        // SAFETY: `KVM_SYNC_X86_REGS` selects `s.regs.regs`, and `io` is plain bytes.
                        let synced = unsafe { run.s.regs.regs };
                        let io = unsafe { run.__bindgen_anon_1.io };
                        let ok = io
                            .data_offset
                            .checked_add(4)
                            .is_some_and(|end| end <= self.vcpu_mmap_size as u64);
                        let _reset = super::ResetKvmRunControls(run);
                        (synced, io, ok)
                    };
                    let entered_guest = super::regs_to_paused(&synced_regs) != POISON_GPRS;
                    let parsed = match parsed {
                        Err(e) => {
                            return Err((
                                crate::HyperlightError::VmmSysError(e),
                                e.errno() == libc::EINTR && entered_guest,
                            ));
                        }
                        Ok(p) => p,
                    };
                    if !entered_guest {
                        return Err((new_error!("KVM_RUN exited without syncing GPRs"), false));
                    }
                    let (port, value) = match parsed {
                        ParsedExit::IoOut(port, res) => (port, res.map_err(|e| (e, true))?),
                                                ParsedExit::Other(desc) => {
                            return Err((new_error!("unexpected SMP exit: {desc}"), true));
                        }
                    };
                    if port == FORBIDDEN_PIO_PORT
                        || io.direction != kvm_bindings::KVM_EXIT_IO_OUT as u8
                        || io.size != 4
                        || io.count != 1
                        || io.port != port
                        || !data_end_ok
                    {
                        return Err((
                            new_error!("SMP port {port} violated scalar 32-bit OUT framing"),
                            true,
                        ));
                    }
                    Ok(StepExit::Io(
                        port,
                        value,
                        super::OwedOut {
                            port,
                            old_regs: synced_regs,
                            worker_tid,
                            kvm_run_addr,
                        },
                    ))
                });
                match outcome {
                    Ok(inner) => inner,
                    Err(mem_err) => Err((mem_err.into(), false)),
                }
            },
            |exit, (queue, g2h_bufs)| {
                let (port, value, next_owed) = match exit {
                    Ok(StepExit::Io(p, v, o)) => {
                        stats.vm_exits += 1;
                        (p, v, o)
                    }
                                                            Err((err, cleared_prior_out)) => {
                        if cleared_prior_out {
                            if matches!(&err, crate::HyperlightError::VmmSysError(e) if e.errno() == libc::EINTR)
                            {
                                stats.vm_exits += 1;
                                stats.kick_eintr_exits += 1;
                            }
                            *owed_out = None;
                            *installed_without_entry = false;
                        }
                        return Err(err);
                    }
                };
                *installed_without_entry = false;
                *owed_out = Some(next_owed);
                if port == VmAction::Wait as u16 && value == 0 {
                    stats.virtq_notify_exits += 1;
                    crate::sandbox::dispatch::dispatch_smp_g2h(
                        queue,
                        layout.get_g2h_queue_dims(),
                        &self.registry,
                        &mut g2h_bufs.mux,
                        &mut g2h_bufs.encode,
                        &mut g2h_bufs.rx_scratch,
                        || {
                            access().map_err(|e| match e {
                                crate::HyperlightError::ExecutionCanceledByHost() => {
                                    crate::sandbox::dispatch::GuestRequestError::CanceledByHost
                                }
                                other => {
                                    crate::sandbox::dispatch::GuestRequestError::ReadHostFunctionCall(
                                        other.to_string(),
                                    )
                                }
                            })
                        },
                    )
                    .map_err(|e| match e {
                        crate::sandbox::dispatch::GuestRequestError::CanceledByHost => {
                            crate::HyperlightError::ExecutionCanceledByHost()
                        }
                        other => new_error!("SMP G2H: {other}"),
                    })?;
                    return Ok(Action::Continue);
                }
                if port == VmAction::Halt as u16 && id == 0 && (self.startup || value == 0) {
                    stats.halt_exits += 1;
                    return Ok(Action::Halt);
                }
                if port == VmAction::StartVcpu as u16
                    && id == 0
                    && value > 0
                    && value < count as u32
                {
                    stats.start_vcpu_exits += 1;
                    let target = value as usize;
                    let _guard = access()?;
                    let sb = start_blocks
                        .ok_or_else(|| new_error!("missing BSP start-block window"))?;
                    return Ok(Action::Start(
                        target,
                        sb.read(offset(arena.start_block_addr(target))?)?,
                    ));
                }
                if port == VmAction::ParkVcpu as u16 && value == 0 {
                    stats.park_vcpu_exits += 1;
                    let _guard = access()?;
                    let ns = control.read::<u64>(
                        offset(arena.ipi_control_addr(id))?
                            + std::mem::offset_of!(
                                hyperlight_common::layout::VcpuIpiControl,
                                park_deadline_ns
                            ),
                    )?;
                    return Ok(Action::Park(if ns == 0 {
                        None
                    } else {
                        Some(
                            Instant::now()
                                .checked_add(Duration::from_nanos(ns))
                                .ok_or_else(|| new_error!("vCPU park deadline overflows"))?,
                        )
                    }));
                }
                if port == VmAction::SendIpi as u16 {
                    stats.send_ipi_exits += 1;
                    let target = value & 0xffff;
                    let online = self.online.load(Ordering::Acquire);
                    let mask = if target == 0xffff {
                        let _guard = access()?;
                        control.read::<u64>(offset(arena.ipi_control_addr(id))?)? as u8 & online
                    } else if target < count as u32 && online & (1 << target) != 0 {
                        1 << target
                    } else {
                        return Err(new_error!("IPI target {target} is offline"));
                    };
                    if !(32..=255).contains(&(value >> 16)) {
                        return Err(new_error!("invalid IPI vector"));
                    }
                    for target in 0..count {
                        if mask & (1 << target) != 0 {
                            if self.epoch.is_closed() && !self.epoch.is_finishing_or_settled() {
                                return Err(crate::HyperlightError::ExecutionCanceledByHost());
                            }
                            let due = self.ipi_pacers[target]
                                .lock()
                                .acquire(Instant::now(), self.deadline)?;
                            if let Some(due) = due {
                                self.epoch.pace_until(due)?;
                            }
                            if let Some((target_id, ap_worker)) = Partition::send_ipi(
                                &self.vm,
                                &self.epoch,
                                count,
                                (value & 0xffff_0000) | target as u32,
                                stats,
                                #[cfg(test)]
                                &self.msi_count,
                            )? {
                                self.pool.activate_dormant(target_id, ap_worker);
                            }
                        }
                    }
                    return Ok(Action::Continue);
                }
                Err(new_error!("unexpected SMP port {port} on vCPU {id}"))
            },
        )?;
        if matches!(&result, Err(crate::HyperlightError::VmmSysError(e)) if e.errno() == libc::EINTR)
        {
            return Ok(Action::Continue);
        }
        result
    }

    fn run_ap<'w, 'q>(
        &self,
        cpu: &mut Cpu<'_>,
        mut worker: Worker<
            'w,
            (
                &'q mut G2hConsumer,
                &'q mut crate::sandbox::dispatch::G2hBuffers,
            ),
        >,
        ap: &mut Ap,
        stats: &mut super::VcpuExitStats,
    ) -> Result<FrozenContinuation> {
        let abort = self.epoch.arm_abort_guard();
        let mut owed_out: Option<super::OwedOut> = None;
        let mut installed_without_entry = false;
        let mut unclaimed_park: Option<Option<Instant>> = None;
        let mut claimed_park_needs_install = false;
        let mut exit_after_reenter = false;

        if let Some(ApPark::RetiredUnclaimed { deadline }) = ap.park {
            match worker.wait_parked(deadline)? {
                ParkExit::Closed => {
                    unclaimed_park = Some(deadline);
                }
                ParkExit::Woken | ParkExit::Deadline => {
                    ap.park = None;
                    if self.epoch.is_closed() {
                        claimed_park_needs_install = true;
                    } else {
                        install_ap_resume_regs(cpu.fd, cpu.id, ap)?;
                        installed_without_entry = true;
                        let _ = &mut exit_after_reenter;
                    }
                }
            }
        }

        if unclaimed_park.is_none() && !claimed_park_needs_install && !exit_after_reenter {
            loop {
                match self.step(
                    cpu,
                    None,
                    &mut worker,
                    stats,
                    &mut owed_out,
                    &mut installed_without_entry,
                ) {
                    Err(crate::HyperlightError::ExecutionCanceledByHost()) => break,
                    Err(e) => {
                        return Err(e);
                    }
                    Ok(Action::Continue) => {
                        if self.epoch.is_closed() {
                            break;
                        }
                    }
                    Ok(Action::Park(deadline)) => match worker.wait_parked(deadline)? {
                        ParkExit::Closed => {
                            unclaimed_park = Some(deadline);
                            break;
                        }
                        ParkExit::Woken | ParkExit::Deadline => {
                            if self.epoch.is_closed() {
                                claimed_park_needs_install = true;
                                break;
                            }
                            if let Some(owed) = owed_out.take() {
                                let mut owed_slot = Some(owed);
                                match worker.cycle(
                                    || {
                                        let o = owed_slot
                                            .take()
                                            .ok_or_else(|| new_error!("missing owed AP OUT"))?;
                                        cpu.complete_scalar_out(&self.image, o, self.startup, stats)
                                    },
                                    |res, _| res,
                                ) {
                                    Ok(completed) => {
                                        completed?;
                                    }
                                    Err(crate::HyperlightError::ExecutionCanceledByHost())
                                        if owed_slot.is_some() =>
                                    {
                                        owed_out = owed_slot;
                                        claimed_park_needs_install = true;
                                        break;
                                    }
                                    Err(e) => return Err(e),
                                }
                            }
                            install_ap_resume_regs(cpu.fd, cpu.id, ap)?;
                            ap.park = None;
                            installed_without_entry = true;
                        }
                    },
                    Ok(_) => return Err(new_error!("unexpected BSP action on AP")),
                }
            }
        }

        if !self.epoch.is_finishing_or_settled() {
            return Err(crate::HyperlightError::ExecutionCanceledByHost());
        }
        let mut settled = match worker.settle_effects(|| {
            self.wake_slot.clear();
            self.kicks.fence_non_kill();
        }) {
            Ok(s) => s,
            Err(_) if !self.epoch.is_finishing_or_settled() => {
                return Err(crate::HyperlightError::ExecutionCanceledByHost());
            }
            Err(e) => return Err(e),
        };
        if let Some(owed) = owed_out.take() {
            let startup = self.startup;
            let image = &self.image;
            let mut ran_scalar_out = false;
            if let Err(e) = settled.complete_once(|_| {
                ran_scalar_out = true;
                cpu.complete_scalar_out(image, owed, startup, stats)
                    .map(drop)
            }) {
                if !ran_scalar_out && !self.epoch.is_finishing_or_settled() {
                    return Err(crate::HyperlightError::ExecutionCanceledByHost());
                }
                return Err(e);
            }
        }
        let continuation = if let Some(deadline) = unclaimed_park {
            ap.park = Some(ApPark::RetiredUnclaimed { deadline });
            FrozenContinuation::RetiredParkUnclaimed { deadline }
        } else if claimed_park_needs_install {
            install_ap_resume_regs(cpu.fd, cpu.id, ap)?;
            ap.park = None;
            FrozenContinuation::ClaimedWakeInstalled
        } else if installed_without_entry {
            FrozenContinuation::ClaimedWakeInstalled
        } else {
            ap.park = None;
            FrozenContinuation::RunningOrInterrupted
        };
        if let Err(e) = settled.mark_stopped() {
            if !self.epoch.is_finishing_or_settled() {
                return Err(crate::HyperlightError::ExecutionCanceledByHost());
            }
            return Err(e);
        }
        abort.disarm();
        Ok(continuation)
    }
}

impl Image {
    #[allow(deprecated)]
    fn prepare_with_scratch(
        &self,
        kvm: &Kvm,
        cfg: &SandboxConfiguration,
        reuse: Option<super::image::Backing>,
        initrd: Option<&Initrd>,
    ) -> Result<Machine> {
        let size = self.layout.get_scratch_size();
        let count = self.layout.get_transport_arena().num_vcpus();
        let gpa = scratch_base_gpa(size);
        let mut scratch = ExclusiveSharedMemory::new_for_gpa(size, gpa)?;
        self.initialize_scratch(&mut scratch)?;
        let host = scratch.build().0;
        let token = host.acquire_scratch_lease()?;
        let (queues, h2g, start_blocks, ipi_controls, mailbox, user_scratch) =
            bind_smp_queues(&self.layout, &host, token)?;
        let partition = Partition::new(kvm, count, start_blocks, gpa, cfg)?;
        let partition = self.attach(partition, reuse, initrd)?;
        let cpus = queues
            .into_iter()
            .zip(ipi_controls)
            .enumerate()
            .map(|(i, (queue, ipi_ctl))| {
                Ok(VcpuSlot {
                    fd: partition.create_vcpu(i as u8)?,
                    scratch: ipi_ctl,
                    queue,
                    g2h_bufs: crate::sandbox::dispatch::G2hBuffers::default(),
                    ap: None,
                    stats: super::VcpuExitStats::default(),
                })
            })
            .collect::<Result<_>>()?;
        Ok(Machine {
            watchdog: DeadlineWatchdog::new(),
            pool: ApPool::new(count - 1, run_ap_worker),
            continuations: vec![None; count],
            cpus,
            mailbox,
            user_scratch,
            partition,
            host,
            h2g,
            wakes: 0,
            next_cid: 1,
            dispatch: None,
            dormant_ap_epochs: 0,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ApPark {
    RetiredUnclaimed { deadline: Option<Instant> },
}

struct Ap {
    resume: u64,
    stack: u64,
    argument: u64,
    park: Option<ApPark>,
    last_continuation: Option<FrozenContinuation>,
}

struct Machine {
    watchdog: DeadlineWatchdog,
    pool: ApWorkerPool,
    continuations: Vec<Option<FrozenContinuation>>,
    // Close vCPU fds before releasing the VM and its memory slots.
    cpus: Vec<VcpuSlot>,
    mailbox: HostSharedMemory,
    user_scratch: HostSharedMemory,
    partition: Partition,
    host: HostSharedMemory,
    h2g: H2gConsumer,
    wakes: u8,
    next_cid: u32,
    dispatch: Option<(u64, u64)>,
    dormant_ap_epochs: u64,
}

impl Machine {
    fn fold_stats_into(&self, dst: &mut KvmSmpExitStats) {
        dst.dormant_ap_epochs += self.dormant_ap_epochs;
        for slot in &self.cpus {
            slot.stats.fold_into(dst);
        }
    }

    fn into_backing(self) -> Option<super::image::Backing> {
        let Self {
            watchdog,
            pool,
            cpus,
            partition,
            ..
        } = self;
        drop(watchdog);
        drop(pool);
        drop(cpus);
        partition.into_backing()
    }

    #[allow(clippy::too_many_arguments)]
    fn run(
        &mut self,
        (interrupt, op_id): (&SmpInterrupt, u64),
        image: &std::sync::Arc<Image>,
        kvm: &Kvm,
        registry: &std::sync::Arc<FunctionRegistry>,
        deadline: Instant,
        #[cfg(test)] wait_for_park: bool,
    ) -> Result<kvm_regs> {
        let partition = &mut self.partition;
        partition.kicks.reset_for_epoch()?;
        partition.reset_ipi_pacers();
        partition.epoch = std::sync::Arc::new(super::Epoch::new(partition.count, &self.host)?);
        let dyn_kicks: std::sync::Arc<dyn EpochKicker> = partition.kicks.clone();
        interrupt.activate(
            op_id,
            std::sync::Arc::downgrade(&partition.epoch),
            std::sync::Arc::downgrade(&dyn_kicks),
        )?;
        let epoch = partition.epoch.clone();
        let startup = self.dispatch.is_none();
        let mut online = 1u8;
        for (i, slot) in self.cpus.iter().enumerate().skip(1) {
            if slot.ap.is_some() {
                online |= 1 << i;
            }
        }
        let ctx = std::sync::Arc::new(EpochContext {
            image: image.clone(),
            epoch: epoch.clone(),
            wake_slot: interrupt.wake_slot().clone(),
            user_scratch: parking_lot::Mutex::new(self.user_scratch.clone()),
            kicks: partition.kicks.clone(),
            vm: partition.vm.clone(),
            ipi_pacers: partition.ipi_pacers.clone(),
            pool: self.pool.handle(),
            #[cfg(test)]
            msi_count: partition.msi_count.clone(),
            vcpu_mmap_size: partition.vcpu_mmap_size,
            registry: registry.clone(),
            startup,
            online: AtomicU8::new(online),
            deadline,
        });

        struct EpochRunGuard<'a> {
            cpus: &'a mut Vec<VcpuSlot>,
            pool: &'a ApWorkerPool,
            epoch: &'a super::Epoch,
            kicks: &'a super::Kicks,
            dormant_ap_epochs: &'a mut u64,
            bsp: Option<VcpuSlot>,
            unstaged: [Option<VcpuSlot>; 8],
            watchdog_arm: Option<WatchdogArmGuard>,
            clean_halt: bool,
            timed_out: bool,
            ap_error: Option<crate::HyperlightError>,
            ap_panic: Option<Box<dyn std::any::Any + Send + 'static>>,
        }

        impl EpochRunGuard<'_> {
            fn finish_reclaim(&mut self) {
                if let Some(mut arm) = self.watchdog_arm.take() {
                    self.timed_out = arm.disarm();
                }
                if !self.clean_halt {
                    let _ = self
                        .epoch
                        .cancel_runs(Instant::now() + Duration::from_secs(2), |mask| {
                            self.kicks.send_raw(mask)
                        });
                }
                if let Some(bsp) = self.bsp.take() {
                    self.cpus.push(bsp);
                } else {
                    return;
                }
                let count = self.unstaged.len();
                let mut reclaimed: [Option<VcpuSlot>; 8] = [const { None }; 8];
                self.pool.reclaim_all(|id, slot, outcome| {
                    match outcome {
                        None => {
                            if slot.ap.is_some() && self.clean_halt {
                                *self.dormant_ap_epochs += 1;
                            }
                        }
                        Some(ApRunOutcome::Completed(Ok(_))) => {}
                        Some(ApRunOutcome::Completed(Err(
                            crate::HyperlightError::ExecutionCanceledByHost(),
                        ))) => {}
                        Some(ApRunOutcome::Completed(Err(err))) => {
                            if self.ap_error.is_none() {
                                self.ap_error = Some(err);
                            }
                        }
                        #[cfg(not(loom))]
                        Some(ApRunOutcome::Panicked(payload)) => {
                            if self.ap_panic.is_none() {
                                self.ap_panic = Some(payload);
                            }
                        }
                    }
                    reclaimed[id] = Some(slot);
                });
                for (reclaimed_slot, unstaged_slot) in reclaimed
                    .iter_mut()
                    .zip(&mut self.unstaged)
                    .take(count)
                    .skip(1)
                {
                    if let Some(slot) = reclaimed_slot.take().or_else(|| unstaged_slot.take()) {
                        self.cpus.push(slot);
                    }
                }
            }
        }

        impl Drop for EpochRunGuard<'_> {
            fn drop(&mut self) {
                self.finish_reclaim();
            }
        }

        let count = partition.count;
        let mut unstaged: [Option<VcpuSlot>; 8] = [const { None }; 8];
        for (i, slot) in self.cpus.drain(..).enumerate() {
            unstaged[i] = Some(slot);
        }
        let bsp_slot = unstaged[0]
            .take()
            .ok_or_else(|| new_error!("missing BSP"))?;
        let mut guard = EpochRunGuard {
            cpus: &mut self.cpus,
            pool: &self.pool,
            epoch: &epoch,
            kicks: &partition.kicks,
            dormant_ap_epochs: &mut self.dormant_ap_epochs,
            bsp: Some(bsp_slot),
            unstaged,
            watchdog_arm: None,
            clean_halt: false,
            timed_out: false,
            ap_error: None,
            ap_panic: None,
        };

        let root = image.layout.get_pt_base_gpa();
        let bsp_result = (|| -> Result<kvm_regs> {
            for id in 1..count {
                let (is_offline, is_dormant_park) = {
                    let slot = guard.unstaged[id]
                        .as_ref()
                        .ok_or_else(|| new_error!("missing AP {id}"))?;
                    let dormant = matches!(
                        slot.ap.as_ref().and_then(|a| a.park),
                        Some(ApPark::RetiredUnclaimed { deadline: None })
                    ) && (self.wakes & (1 << id)) == 0;
                    (slot.ap.is_none(), dormant)
                };

                if is_offline {
                    let slot = guard.unstaged[id]
                        .take()
                        .ok_or_else(|| new_error!("missing AP {id}"))?;
                    guard.pool.stage_dormant(id, slot, ctx.clone())?;
                } else if is_dormant_park {
                    epoch.register_dormant(id)?;
                    let slot = guard.unstaged[id]
                        .take()
                        .ok_or_else(|| new_error!("missing AP {id}"))?;
                    guard.pool.stage_dormant(id, slot, ctx.clone())?;
                } else {
                    if (self.wakes & (1 << id)) != 0 {
                        epoch.wake_or_activate(id, None)?;
                    }
                    let ap_worker = epoch.admit_arc(id, ())?;
                    guard.pool.ensure_spawned(id)?;
                    let mut slot = guard.unstaged[id]
                        .take()
                        .ok_or_else(|| new_error!("missing AP {id}"))?;
                    if let Some(ap) = slot.ap.as_mut() {
                        ap.last_continuation = None;
                    }
                    guard.pool.stage_running(id, slot, ctx.clone(), ap_worker)?;
                }
            }

            let arm_watchdog = true;
            if arm_watchdog {
                guard.watchdog_arm = Some(self.watchdog.arm(deadline, &epoch, &partition.kicks)?);
            }
            let dyn_waker: std::sync::Arc<dyn SmpEpochWaker> = ctx.clone();
            let _wake_guard = interrupt
                .wake_slot()
                .activate(std::sync::Arc::downgrade(&dyn_waker));

            let bsp_slot = guard
                .bsp
                .as_mut()
                .ok_or_else(|| new_error!("missing BSP"))?;
            let mut bsp_cpu = Cpu::from_parts(
                &epoch,
                0,
                &mut bsp_slot.fd,
                bsp_slot.scratch.clone(),
                &partition.vm,
                &partition.kicks,
            );
            if let Some((rip, rsp)) = self.dispatch {
                bsp_cpu
                    .fd
                    .set_regs(&kvm_regs {
                        rip,
                        rsp,
                        rflags: 2,
                        ..Default::default()
                    })
                    .map_err(|e| new_error!("set BSP dispatch registers: {e}"))?;
            } else {
                let entry = (
                    image.entry,
                    SCRATCH_TOP_GVA as u64 + 1 - SCRATCH_TOP_EXN_STACK_OFFSET - 8,
                );
                bsp_cpu.boot_long_mode(
                    kvm,
                    root,
                    kvm_regs {
                        rip: entry.0,
                        rsp: entry.1,
                        rdi: rand::random(),
                        rsi: page_size::get() as u64,
                        rflags: 2,
                        ..Default::default()
                    },
                    0,
                    image.cpl0_syscall_entry,
                )?;
                let initrd_span = partition
                    .initrd
                    .as_ref()
                    .map(|(gpa, mem)| (*gpa, mem.mem_size()));
                image.pre_fault_readonly_ept(bsp_cpu.fd, initrd_span);
                let pt_gpa = image.layout.get_pt_base_gpa();
                let pt_len = image
                    .tables_len()
                    .next_multiple_of(hyperlight_common::vmem::PAGE_SIZE);
                let arena_gpa = image.layout.get_transport_arena().base_addr();
                if pt_gpa
                    .checked_add(pt_len as u64)
                    .is_some_and(|end| end <= arena_gpa)
                {
                    super::super::pre_fault_gpa_range(bsp_cpu.fd, pt_gpa, pt_len);
                }
                let scratch_end_gpa = partition.scratch_gpa + partition.scratch.mem_size() as u64;
                if let Some(top_len) = scratch_end_gpa
                    .checked_sub(arena_gpa)
                    .and_then(|n| usize::try_from(n).ok())
                {
                    super::super::pre_fault_gpa_range(bsp_cpu.fd, arena_gpa, top_len);
                }
            }

            let mut worker = epoch.admit(0, (&mut bsp_slot.queue, &mut bsp_slot.g2h_bufs))?;
            let bsp_abort = epoch.arm_abort_guard();
            let mut bsp_owed_out = None;
            let mut bsp_installed = false;
            loop {
                let action = match ctx.step(
                    &mut bsp_cpu,
                    Some(&partition.scratch),
                    &mut worker,
                    &mut bsp_slot.stats,
                    &mut bsp_owed_out,
                    &mut bsp_installed,
                ) {
                    Ok(action) => action,
                    Err(err) => {
                        return Err(err);
                    }
                };
                match action {
                    Action::Halt => {
                        #[cfg(all(test, not(loom)))]
                        if wait_for_park {
                            epoch.wait_for_parked_aps(
                                ctx.online.load(Ordering::Acquire) & !1,
                                deadline,
                            )?;
                        }
                        let owed = bsp_owed_out
                            .take()
                            .ok_or_else(|| new_error!("missing owed BSP Halt OUT"))?;
                        epoch.finish_runs(Instant::now() + Duration::from_secs(2), |mask| {
                            ctx.kicks.send(mask)
                        })?;
                        let mut settled = worker.settle_effects(|| {
                            ctx.wake_slot.clear();
                            ctx.kicks.fence_non_kill();
                        })?;
                        let regs = settled.complete_once(|_| {
                            bsp_cpu.complete_scalar_out(image, owed, startup, &mut bsp_slot.stats)
                        })?;
                        settled.mark_stopped()?;
                        bsp_abort.disarm();
                        guard.clean_halt = true;
                        break Ok(regs);
                    }
                    Action::Continue => {}
                    Action::Start(id, block) => {
                        ctx.pool.start_offline(
                            id,
                            |slot| slot.ap.is_none(),
                            |slot, ap_ctx| {
                                let (regs, gs, resume) = image.ap_registers(id as u8, block)?;
                                let mut ap_cpu = Cpu::from_parts(
                                    &ap_ctx.epoch,
                                    id as u8,
                                    &mut slot.fd,
                                    slot.scratch.clone(),
                                    &ap_ctx.vm,
                                    &ap_ctx.kicks,
                                );
                                ap_cpu.boot_long_mode(
                                    kvm,
                                    root,
                                    regs,
                                    gs,
                                    image.cpl0_syscall_entry,
                                )?;
                                let ap_worker = ap_ctx.epoch.admit_arc(id, ())?;
                                let ap_state = Ap {
                                    resume,
                                    stack: regs.rsp,
                                    argument: regs.rsi,
                                    park: None,
                                    last_continuation: None,
                                };
                                slot.ap = Some(ap_state);
                                ap_ctx.online.fetch_or(1 << id, Ordering::Release);
                                Ok(ap_worker)
                            },
                        )?;
                    }
                    Action::Park(deadline) => {
                        if let Some(owed) = bsp_owed_out.take() {
                            let mut owed_slot = Some(owed);
                            worker.cycle(
                                || {
                                    let o = owed_slot
                                        .take()
                                        .ok_or_else(|| new_error!("missing owed BSP OUT"))?;
                                    bsp_cpu.complete_scalar_out(
                                        image,
                                        o,
                                        startup,
                                        &mut bsp_slot.stats,
                                    )
                                },
                                |res, _| res,
                            )??;
                        }
                        match worker.wait_parked(deadline)? {
                            ParkExit::Closed => {
                                return Err(crate::HyperlightError::ExecutionCanceledByHost());
                            }
                            ParkExit::Woken | ParkExit::Deadline => {
                                if epoch.is_closed() {
                                    return Err(crate::HyperlightError::ExecutionCanceledByHost());
                                }
                            }
                        }
                    }
                }
            }
        })();

        drop(ctx);
        guard.finish_reclaim();
        let timed_out = guard.timed_out;
        let ap_error = guard.ap_error.take();
        let ap_panic = guard.ap_panic.take();
        drop(guard);

        if let Some(payload) = ap_panic {
            let _ = epoch.wait_idle();
            std::panic::resume_unwind(payload);
        }

        let settled_wakes = epoch.verify_all_stopped();
        if epoch.killed() {
            let _ = epoch.wait_idle();
            return Err(crate::HyperlightError::ExecutionCanceledByHost());
        }
        if let Some(err) = ap_error {
            let _ = epoch.wait_idle();
            return Err(err);
        }
        if timed_out && (bsp_result.is_err() || settled_wakes.is_err()) {
            let _ = epoch.wait_idle();
            return Err(new_error!("SMP execution timed out"));
        }
        let regs = match bsp_result {
            Ok(regs) => regs,
            Err(err) => {
                let _ = epoch.wait_idle();
                return Err(err);
            }
        };
        self.wakes = match settled_wakes {
            Ok(wakes) => wakes,
            Err(err) => {
                let _ = epoch.wait_idle();
                return Err(err);
            }
        };
        self.continuations[0] = (!startup).then_some(FrozenContinuation::CompletedBspHalt);
        for (i, slot) in self.cpus.iter().enumerate().skip(1) {
            self.continuations[i] = slot.ap.as_ref().and_then(|a| a.last_continuation);
        }
        Ok(regs)
    }
}

#[allow(deprecated)]
pub(crate) struct SmpSandbox {
    initrd: Option<Initrd>,
    registry: std::sync::Arc<FunctionRegistry>,
    #[cfg(test)]
    pub(super) wait_for_park: bool,
    retired_stats: KvmSmpExitStats,
    machine: Option<Machine>,
    kvm: Kvm,
    image: std::sync::Arc<Image>,
    cfg: SandboxConfiguration,
    interrupt: std::sync::Arc<SmpInterrupt>,
}

#[allow(deprecated)]
impl SmpSandbox {
    pub(crate) fn registry(&self) -> &std::sync::Arc<FunctionRegistry> {
        &self.registry
    }

    pub(crate) fn new(
        bytes: Vec<u8>,
        cfg: SandboxConfiguration,
        registry: FunctionRegistry,
        initrd: Option<(u64, SealedKvmSmpInitrd)>,
        cpl0_syscalls: bool,
    ) -> Result<Self> {
        let mode = Privatization::HostCow;
        Self::with_privatization(bytes, cfg, mode, registry, initrd, cpl0_syscalls)
    }

    pub(super) fn with_privatization(
        bytes: Vec<u8>,
        cfg: SandboxConfiguration,
        mode: Privatization,
        registry: FunctionRegistry,
        initrd: Option<(u64, SealedKvmSmpInitrd)>,
        cpl0_syscalls: bool,
    ) -> Result<Self> {
        let image = Image::load(bytes, cfg, mode, cpl0_syscalls)?;
        let kvm = Kvm::new().map_err(|e| new_error!("open KVM: {e}"))?;
        let initrd = initrd
            .map(|(gpa, sealed)| image.attach_sealed_initrd(gpa, sealed, kvm.get_nr_memslots()))
            .transpose()?;
        let interrupt = std::sync::Arc::new(SmpInterrupt::new());
        Ok(Self {
            initrd,
            registry: std::sync::Arc::new(registry),
            #[cfg(test)]
            wait_for_park: false,
            retired_stats: KvmSmpExitStats::default(),
            machine: None,
            image: std::sync::Arc::new(image),
            kvm,
            cfg,
            interrupt,
        })
    }

    #[cfg(test)]
    pub(super) fn sibling(&self) -> Result<Self> {
        Ok(Self {
            initrd: self.initrd.clone(),
            registry: self.registry.clone(),
            wait_for_park: self.wait_for_park,
            retired_stats: KvmSmpExitStats::default(),
            machine: None,
            image: self.image.clone(),
            kvm: Kvm::new().map_err(|e| new_error!("open KVM: {e}"))?,
            cfg: self.cfg,
            interrupt: std::sync::Arc::new(SmpInterrupt::new()),
        })
    }

    #[cfg(test)]
    pub(super) fn image(&self) -> &Image {
        &self.image
    }

    #[cfg(test)]
    pub(super) fn into_sandbox(self, timeout: Duration) -> crate::Sandbox {
        let config = self.cfg;
        crate::Sandbox::from_smp(self, config, timeout)
    }

    #[cfg(test)]
    pub(super) fn dirty_pages(&mut self) -> Result<Vec<usize>> {
        let machine = self
            .machine
            .as_mut()
            .ok_or(crate::HyperlightError::UnrecoverableSandbox)?;
        machine.partition.dirty_pages(&self.image)
    }

    #[cfg(test)]
    pub(super) fn image_views(&self) -> Vec<(usize, &[u8])> {
        let Some(backing) = self
            .machine
            .as_ref()
            .and_then(|m| m.partition.image.as_ref())
        else {
            return Vec::new();
        };
        // SAFETY: `&self` excludes `boot` and `call` for the slices' lifetime.
        unsafe { backing.views(&self.image) }
    }

    #[cfg(test)]
    pub(super) fn msi_count(&self) -> usize {
        self.machine
            .as_ref()
            .map_or(0, |m| m.partition.msi_count.load(Ordering::Relaxed))
    }

    #[cfg(all(test, not(loom)))]
    pub(super) fn cpu_in_run(&self, id: usize) -> impl Fn() -> bool + use<> {
        let interrupt = self.interrupt.clone();
        move || interrupt.active_kicks().is_some_and(|k| k.has_target(id))
    }

    pub(crate) fn interrupt_handle(&self) -> std::sync::Arc<dyn InterruptHandle> {
        self.interrupt.clone()
    }

    pub(crate) fn wake_handle(&self) -> SmpWakeHandle {
        self.interrupt.wake_handle()
    }

    pub(crate) fn user_scratch_gpa_bounds(&self) -> (u64, usize) {
        let size = self.image.layout.get_scratch_size();
        (
            scratch_base_gpa(size),
            self.image.layout.arena_scratch_offset(),
        )
    }

    pub(crate) fn with_stopped_user_scratch<R>(
        &mut self,
        offset: usize,
        len: usize,
        f: impl FnOnce(&HostSharedMemory, usize) -> Result<R>,
    ) -> Result<R> {
        let end = offset
            .checked_add(len)
            .ok_or_else(|| new_error!("user scratch range {offset:#x}+{len:#x} overflows"))?;
        let limit = self.image.layout.arena_scratch_offset();
        if end > limit {
            return Err(new_error!(
                "user scratch access {offset:#x}+{len:#x} exceeds user scratch limit {limit:#x}"
            ));
        }
        let machine = self
            .machine
            .as_ref()
            .ok_or(crate::HyperlightError::UnrecoverableSandbox)?;
        f(&machine.user_scratch, offset)
    }

    pub(crate) fn exit_stats(&self) -> KvmSmpExitStats {
        let mut out = self.retired_stats;
        if let Some(m) = &self.machine {
            m.fold_stats_into(&mut out);
        }
        out
    }

    fn take_machine(&mut self) -> Option<Machine> {
        self.interrupt.wake_slot().revoke(false);
        let m = self.machine.take()?;
        m.fold_stats_into(&mut self.retired_stats);
        Some(m)
    }

    /// Boot a fresh instance. Calls never enter this path.
    pub(crate) fn boot(&mut self, deadline: Instant) -> Result<kvm_regs> {
        let reuse = self.take_machine().and_then(Machine::into_backing);
        let mut crashed_machine = None;
        let outcome = self.interrupt.operation(|op_id| {
            let mut machine = self.image.prepare_with_scratch(
                &self.kvm,
                &self.cfg,
                reuse,
                self.initrd.as_ref(),
            )?;
            let run_res = (|| -> Result<kvm_regs> {
                let regs = machine.run(
                    (&self.interrupt, op_id),
                    &self.image,
                    &self.kvm,
                    &self.registry,
                    deadline,
                    #[cfg(test)]
                    self.wait_for_park,
                )?;
                crate::hypervisor::virtual_machine::x86_64::smp_common::validate_x86_bsp_init_halt(
                    self.image.base,
                    self.image.segments(),
                    &self.image.layout,
                    &machine.mailbox,
                    regs.rax,
                    regs.rsp,
                )?;
                machine.dispatch = Some((regs.rax, regs.rsp));
                machine.continuations[0] = Some(FrozenContinuation::CompletedBspHalt);
                Ok(regs)
            })();
            match run_res {
                Ok(regs) => Ok((machine, regs)),
                Err(err) => {
                    crashed_machine = Some(machine);
                    Err(err)
                }
            }
        });
        match outcome {
            Ok((machine, regs)) => {
                let bounds = self.user_scratch_gpa_bounds();
                self.interrupt
                    .wake_slot()
                    .set_stopped(machine.user_scratch.clone(), bounds, false);
                self.machine = Some(machine);
                Ok(regs)
            }
            Err(err) => {
                self.interrupt.wake_slot().revoke(false);
                if let Some(machine) = crashed_machine.take() {
                    machine.fold_stats_into(&mut self.retired_stats);
                }
                Err(err)
            }
        }
    }

    pub(crate) fn call(
        &mut self,
        call: FunctionCall,
        deadline: Instant,
    ) -> Result<FunctionCallResult> {
        let mut machine = self
            .machine
            .take()
            .ok_or(crate::HyperlightError::UnrecoverableSandbox)?;
        self.interrupt.wake_slot().revoke(false);
        self.retired_stats.host_calls += 1;
        let mut unchanged = false;
        let result = self.interrupt.operation(|op_id| {
            let cid = crate::mem::mgr::write_bsp_call(
                &mut machine.h2g,
                self.image.layout.get_h2g_buffer_size(),
                &mut machine.next_cid,
                call,
            )
            .inspect_err(|e| unchanged = !e.is_poison_error())?;
            machine.run(
                (&self.interrupt, op_id),
                &self.image,
                &self.kvm,
                &self.registry,
                deadline,
                #[cfg(test)]
                self.wait_for_park,
            )?;
            crate::mem::mgr::read_bsp_result(
                &mut machine.cpus[0].queue,
                self.image.layout.get_g2h_queue_dims().pool_len(),
                cid,
            )
        });
        if result.is_ok()
            || (unchanged
                && !matches!(
                    result,
                    Err(crate::HyperlightError::ExecutionCanceledByHost())
                ))
        {
            let bounds = self.user_scratch_gpa_bounds();
            self.interrupt
                .wake_slot()
                .set_stopped(machine.user_scratch.clone(), bounds, false);
            self.machine = Some(machine);
        } else {
            self.interrupt.wake_slot().revoke(false);
            machine.fold_stats_into(&mut self.retired_stats);
        }
        result
    }

    pub(crate) fn ready(&self) -> bool {
        self.machine.is_some()
    }
}

impl Drop for SmpSandbox {
    fn drop(&mut self) {
        self.interrupt.mark_dropped();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smp_ports_require_known_action_and_dword() {
        assert!(port_value(0x80, &[0; 4]).is_err());
        assert!(port_value(VmAction::ParkVcpu as u16, &[0]).is_err());
        assert_eq!(
            port_value(VmAction::StartVcpu as u16, &1u32.to_le_bytes()).unwrap(),
            1
        );
    }

    #[test]
    fn kill_during_preparation_applies_only_to_that_boot() {
        let interrupt = SmpInterrupt::new();
        assert!(matches!(
            interrupt.operation(|_| {
                assert!(interrupt.kill());
                assert!(!interrupt.kill());
                Err::<(), _>(new_error!("setup stopped"))
            }),
            Err(crate::HyperlightError::ExecutionCanceledByHost())
        ));
        assert!(!interrupt.kill());
        assert!(interrupt.operation(|_| Ok(())).is_ok());
    }
}
