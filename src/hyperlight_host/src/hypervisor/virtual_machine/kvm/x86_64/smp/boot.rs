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
#[cfg(gdb)]
use crate::hypervisor::gdb::VcpuStopReason;
#[cfg(all(gdb, not(loom)))]
use crate::hypervisor::gdb::smp::{
    SmpDebugMemOps, SmpDebugSession, SmpDebugVcpuOps, VcpuDebugSnapshot,
};
#[cfg(all(gdb, not(loom)))]
use crate::hypervisor::regs::{CommonFpu, CommonRegisters};
use crate::mem::shared_mem::{
    ExclusiveSharedMemory, FrozenScratch, HostSharedMemory, SharedMemory,
};
use crate::mem::virtq::{G2hConsumer, H2gConsumer, bind_smp_queues};
#[allow(deprecated)]
use crate::sandbox::SandboxConfiguration;
use crate::sandbox::host_funcs::FunctionRegistry;
use crate::sandbox::snapshot::paused::{
    ContinuationTag, FORBIDDEN_PIO_PORT, FrozenContinuation, KvmSmpExitStats,
    MSR_IA32_TSC_ADJUST_INDEX, MT_PAUSED_MACHINE_CONFIG_V1, MT_PAUSED_MACHINE_IMAGE_V1,
    MT_PAUSED_MACHINE_SCRATCH_V1, PAUSED_MACHINE_FORMAT_VERSION, POISON_GPRS, PausedBackendKind,
    PausedBackendState, PausedCpuidEntry, PausedDebugRegs, PausedMachine, PausedMachineConfig,
    PausedMachineInner, PausedMsrEntry, PausedVcpuEvents, PausedVcpuState, PausedXcr,
    STOPPED_MOVE_MSR_MANIFEST, StoppedMoveGuestProfile, verify_no_open_external_resources,
};
use crate::{Result, new_error};

enum Action {
    Continue,
    #[cfg(gdb)]
    Debug(VcpuStopReason),
    Halt,
    Start(usize, [u64; 8]),
    Park(Option<Instant>),
}

#[cfg(test)]
mod debug_e2e;
#[cfg(test)]
mod paused_e2e;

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
    #[cfg(all(gdb, not(loom)))]
    debug_armed: KvmDebugArmed,
}

#[cfg(all(gdb, not(loom)))]
#[derive(Clone, Copy, Default)]
struct KvmDebugArmed {
    guestdbg: bool,
    tf: bool,
}

#[cfg(all(gdb, not(loom)))]
impl KvmDebugArmed {
    fn any(self) -> bool {
        self.guestdbg || self.tf
    }
}

#[cfg(all(gdb, not(loom)))]
struct KvmDebugVcpu<'a> {
    fd: &'a VcpuFd,
    armed: &'a mut KvmDebugArmed,
}

type ApWorkerPool = ApPool<VcpuSlot, std::sync::Arc<EpochContext>, FrozenContinuation>;
type ApWorkerPoolHandle = ApPoolHandle<VcpuSlot, std::sync::Arc<EpochContext>, FrozenContinuation>;

#[cfg(all(gdb, not(loom)))]
struct KvmDebugMem {
    bases: Box<[usize]>,
    scratch_span: (usize, usize),
    initrd_span: Option<(u64, usize, usize)>,
}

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
    #[cfg(all(gdb, not(loom)))]
    debug: Option<(std::sync::Arc<SmpDebugSession>, KvmDebugMem)>,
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

#[cfg(all(gdb, not(loom)))]
impl SmpDebugMemOps for EpochContext {
    fn code_section_offset(&self) -> u64 {
        self.image.base
    }

    fn default_root_pt(&self) -> u64 {
        self.image.layout.get_pt_base_gpa()
    }

    fn resolve_gpa(
        &self,
        gpa: u64,
        len: usize,
        allow_code_bp: bool,
    ) -> Option<(std::ops::Range<usize>, bool)> {
        let (_, mem) = self.debug.as_ref()?;
        self.image.resolve_debug_range(
            &mem.bases,
            mem.scratch_span,
            mem.initrd_span,
            gpa,
            len,
            allow_code_bp,
        )
    }

    fn user_scratch(&self) -> Option<(u64, usize, HostSharedMemory)> {
        let (_, mem) = self.debug.as_ref()?;
        let us = self.user_scratch.lock().clone();
        Some((
            hyperlight_common::layout::scratch_base_gpa(mem.scratch_span.1),
            self.image.layout.arena_scratch_offset(),
            us,
        ))
    }
}

#[cfg(all(gdb, not(loom)))]
impl SmpDebugVcpuOps for KvmDebugVcpu<'_> {
    fn read_state(&mut self) -> Result<(CommonRegisters, CommonFpu, u64)> {
        let regs = self
            .fd
            .get_regs()
            .map_err(|e| new_error!("read KVM vCPU regs for GDB: {e}"))?;
        let fpu = self
            .fd
            .get_fpu()
            .map_err(|e| new_error!("read KVM vCPU FPU for GDB: {e}"))?;
        let sregs = self
            .fd
            .get_sregs()
            .map_err(|e| new_error!("read KVM vCPU sregs for GDB: {e}"))?;
        Ok((
            CommonRegisters::from(&regs),
            CommonFpu::from(&fpu),
            sregs.cr3 & 0x000f_ffff_ffff_f000,
        ))
    }

    fn write_state(&mut self, regs: &CommonRegisters, fpu: &CommonFpu) -> Result<()> {
        let kregs: kvm_regs = regs.into();
        let kfpu: kvm_bindings::kvm_fpu = fpu.into();
        self.fd
            .set_regs(&kregs)
            .map_err(|e| new_error!("write KVM vCPU regs for GDB: {e}"))?;
        self.fd
            .set_fpu(&kfpu)
            .map_err(|e| new_error!("write KVM vCPU FPU for GDB: {e}"))
    }

    fn apply_debug(
        &mut self,
        enabled: bool,
        single_step: bool,
        hw_breakpoints: &[Option<u64>; 4],
    ) -> Result<()> {
        use kvm_bindings::{
            KVM_GUESTDBG_ENABLE, KVM_GUESTDBG_SINGLESTEP, KVM_GUESTDBG_USE_HW_BP,
            KVM_GUESTDBG_USE_SW_BP, kvm_guest_debug,
        };

        if !enabled && !self.armed.any() {
            return Ok(());
        }
        let mut dbg = kvm_guest_debug::default();
        if enabled {
            dbg.control = KVM_GUESTDBG_ENABLE | KVM_GUESTDBG_USE_HW_BP | KVM_GUESTDBG_USE_SW_BP;
            if single_step {
                dbg.control |= KVM_GUESTDBG_SINGLESTEP;
            }
            for (i, slot) in hw_breakpoints.iter().enumerate() {
                if let Some(addr) = *slot {
                    dbg.arch.debugreg[i] = addr;
                    dbg.arch.debugreg[7] |= 1 << (i * 2);
                }
            }
        }
        self.fd
            .set_guest_debug(&dbg)
            .map_err(|e| new_error!("set KVM vCPU guest debug: {e}"))?;
        self.armed.guestdbg = enabled;

        let want_tf = enabled && single_step;
        if want_tf || self.armed.tf {
            let mut regs = self
                .fd
                .get_regs()
                .map_err(|e| new_error!("read KVM vCPU regs for TF: {e}"))?;
            if want_tf {
                regs.rflags |= 1 << 8;
            } else {
                regs.rflags &= !(1 << 8);
            }
            self.fd
                .set_regs(&regs)
                .map_err(|e| new_error!("write KVM vCPU regs for TF: {e}"))?;
            self.armed.tf = want_tf;
        }
        Ok(())
    }
}

#[cfg(all(gdb, not(loom)))]
struct DebugLoopGuard<'a> {
    dbg: Option<&'a SmpDebugSession>,
    id: usize,
}

#[cfg(all(gdb, not(loom)))]
impl<'a> DebugLoopGuard<'a> {
    fn enter(dbg: Option<&'a SmpDebugSession>, id: usize) -> Self {
        if let Some(d) = dbg {
            d.enter_run_loop(id);
        }
        Self { dbg, id }
    }
}

#[cfg(all(gdb, not(loom)))]
impl Drop for DebugLoopGuard<'_> {
    fn drop(&mut self) {
        if let Some(d) = self.dbg {
            d.leave_run_loop(self.id);
        }
    }
}

#[cfg(all(gdb, not(loom)))]
fn build_kvm_parked_ap_snapshot(
    fd: &VcpuFd,
    id: u8,
    ap: &Ap,
    default_root_pt: u64,
) -> VcpuDebugSnapshot {
    let mut kregs = fd.get_regs().unwrap_or_default();
    kregs.rip = ap.resume;
    kregs.rsp = ap.stack;
    kregs.rdi = u64::from(id);
    kregs.rsi = ap.argument;
    kregs.rflags = 2;
    let fpu = fd
        .get_fpu()
        .map(|f| CommonFpu::from(&f))
        .unwrap_or_default();
    let root_pt = fd
        .get_sregs()
        .map(|s| s.cr3 & 0x000f_ffff_ffff_f000)
        .unwrap_or(0);
    VcpuDebugSnapshot {
        regs: CommonRegisters::from(&kregs),
        fpu,
        root_pt: if root_pt != 0 {
            root_pt
        } else {
            default_root_pt
        },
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
        ctx.run_ap(
            &mut cpu,
            worker_with_queue,
            ap,
            &mut slot.stats,
            #[cfg(all(gdb, not(loom)))]
            &mut slot.debug_armed,
        )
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
        #[cfg(all(gdb, not(loom)))] debug_armed: &mut KvmDebugArmed,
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
        #[cfg(all(gdb, not(loom)))]
        if let Some((dbg, _)) = self.debug.as_ref()
            && (dbg.is_enabled() || debug_armed.any() || dbg.has_dirty_regs(id))
        {
            if let Some(owed) = owed_out.take() {
                cpu.complete_scalar_out(&self.image, owed, self.startup, stats)?;
            }
            let mut vcpu_dbg = KvmDebugVcpu {
                fd: cpu.fd,
                armed: debug_armed,
            };
            let _ = dbg.before_vcpu_enter(id, &mut vcpu_dbg, &self.epoch, self, &*self.kicks)?;
        }

        enum StepExit {
            Io(u16, u32, super::OwedOut),
            #[cfg(gdb)]
            Debug(u64, u32),
            #[cfg(all(gdb, not(loom)))]
            YieldToDebug,
        }

        let result = worker.cycle(
            || -> std::result::Result<StepExit, (crate::HyperlightError, bool)> {
                let outcome = cpu.scratch.with_partition_run(|| {
                    cpu.kicks.require_unblocked().map_err(|e| (e, false))?;
                    // SAFETY: The guard removes this worker's pthread ID before it exits.
                    let worker_tid = unsafe { libc::pthread_self() } as usize;
                    *cpu.target.lock() = Some(worker_tid);
                    let _registered = super::Registered(cpu.target);
                    #[cfg(all(gdb, not(loom)))]
                    if let Some((dbg, _)) = self.debug.as_ref()
                        && dbg.should_yield_to_barrier(id)
                    {
                        return Ok(StepExit::YieldToDebug);
                    }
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
                        #[cfg(gdb)]
                        Debug(u64, u32),
                        Other(String),
                    }
                    let parsed = match cpu.fd.run() {
                        Err(e) => Err(e),
                        Ok(VcpuExit::IoOut(port, bytes)) => {
                            Ok(ParsedExit::IoOut(port, port_value(port, bytes)))
                        }
                        #[cfg(gdb)]
                        Ok(VcpuExit::Debug(d)) => Ok(ParsedExit::Debug(d.dr6, d.exception)),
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
                        #[cfg(gdb)]
                        ParsedExit::Debug(dr6, exception) => {
                            return Ok(StepExit::Debug(dr6, exception));
                        }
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
                    #[cfg(all(gdb, not(loom)))]
                    Ok(StepExit::YieldToDebug) => {
                        return Ok(Action::Continue);
                    }
                    #[cfg(gdb)]
                    Ok(StepExit::Debug(dr6, exception)) => {
                        use crate::hypervisor::gdb::arch::{
                            BP_EX_ID, DB_EX_ID, DR6_BS_FLAG_MASK, DR6_HW_BP_FLAGS_MASK,
                        };
                        stats.vm_exits += 1;
                        *owed_out = None;
                        *installed_without_entry = false;
                        let reason = if exception == DB_EX_ID {
                            if dr6 & DR6_BS_FLAG_MASK != 0 {
                                VcpuStopReason::DoneStep
                            } else if dr6 & DR6_HW_BP_FLAGS_MASK != 0 {
                                VcpuStopReason::HwBp
                            } else {
                                VcpuStopReason::Unknown
                            }
                        } else if exception == BP_EX_ID {
                            VcpuStopReason::SwBp
                        } else {
                            VcpuStopReason::Unknown
                        };
                        return Ok(Action::Debug(reason));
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
        #[cfg(all(gdb, not(loom)))] debug_armed: &mut KvmDebugArmed,
    ) -> Result<FrozenContinuation> {
        #[cfg(all(gdb, not(loom)))]
        let _dbg_loop_guard = DebugLoopGuard::enter(
            self.debug.as_ref().map(|(d, _)| d.as_ref()),
            usize::from(cpu.id),
        );
        let abort = self.epoch.arm_abort_guard();
        let mut owed_out: Option<super::OwedOut> = None;
        let mut installed_without_entry = false;
        let mut unclaimed_park: Option<Option<Instant>> = None;
        let mut claimed_park_needs_install = false;
        let mut exit_after_reenter = false;

        if let Some(ApPark::RetiredUnclaimed { deadline }) = ap.park {
            #[cfg(all(gdb, not(loom)))]
            if debug_armed.any() {
                KvmDebugVcpu {
                    fd: cpu.fd,
                    armed: debug_armed,
                }
                .apply_debug(false, false, &[None; 4])?;
            }
            #[cfg(all(gdb, not(loom)))]
            if let Some((dbg, _)) = self.debug.as_ref() {
                dbg.leave_for_park(
                    usize::from(cpu.id),
                    build_kvm_parked_ap_snapshot(
                        cpu.fd,
                        cpu.id,
                        ap,
                        self.image.layout.get_pt_base_gpa(),
                    ),
                );
            }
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
                        #[cfg(all(gdb, not(loom)))]
                        if let Some((dbg, _)) = self.debug.as_ref() {
                            let mut vcpu_dbg = KvmDebugVcpu {
                                fd: cpu.fd,
                                armed: debug_armed,
                            };
                            match dbg.reenter_from_park(
                                usize::from(cpu.id),
                                &mut vcpu_dbg,
                                &self.epoch,
                                self,
                                &*self.kicks,
                            ) {
                                Ok(()) => {}
                                Err(crate::HyperlightError::ExecutionCanceledByHost()) => {
                                    exit_after_reenter = true;
                                }
                                Err(e) => return Err(e),
                            }
                        }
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
                    #[cfg(all(gdb, not(loom)))]
                    debug_armed,
                ) {
                    Err(crate::HyperlightError::ExecutionCanceledByHost()) => break,
                    Err(e) => {
                        #[cfg(all(gdb, not(loom)))]
                        if let Some((dbg, _)) = self.debug.as_ref() {
                            let mut vcpu_dbg = KvmDebugVcpu {
                                fd: cpu.fd,
                                armed: debug_armed,
                            };
                            dbg.on_crash(
                                usize::from(cpu.id),
                                &mut vcpu_dbg,
                                &self.epoch,
                                self,
                                &*self.kicks,
                            );
                        }
                        return Err(e);
                    }
                    Ok(Action::Continue) => {
                        if self.epoch.is_closed() {
                            break;
                        }
                    }
                    #[cfg(gdb)]
                    Ok(Action::Debug(reason)) => {
                        #[cfg(not(loom))]
                        if let Some((dbg, _)) = self.debug.as_ref()
                            && dbg.is_enabled()
                        {
                            dbg.on_debug_exit(usize::from(cpu.id), reason, &*self.kicks);
                            if self.epoch.is_closed() {
                                break;
                            }
                            continue;
                        }
                        return Err(new_error!("unexpected AP debug exit: {reason:?}"));
                    }
                    Ok(Action::Park(deadline)) => {
                        #[cfg(all(gdb, not(loom)))]
                        if debug_armed.any() {
                            if debug_armed.tf
                                && let Some(owed) = owed_out.take()
                            {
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
                                    }
                                    Err(e) => return Err(e),
                                }
                            }
                            if owed_out.is_none() {
                                KvmDebugVcpu {
                                    fd: cpu.fd,
                                    armed: debug_armed,
                                }
                                .apply_debug(false, false, &[None; 4])?;
                            } else if debug_armed.guestdbg {
                                cpu.fd
                                    .set_guest_debug(&kvm_bindings::kvm_guest_debug::default())
                                    .map_err(|e| {
                                        new_error!("clear KVM vCPU guest debug before park: {e}")
                                    })?;
                                debug_armed.guestdbg = false;
                            }
                        }
                        #[cfg(all(gdb, not(loom)))]
                        if let Some((dbg, _)) = self.debug.as_ref() {
                            dbg.leave_for_park(
                                usize::from(cpu.id),
                                build_kvm_parked_ap_snapshot(
                                    cpu.fd,
                                    cpu.id,
                                    ap,
                                    self.image.layout.get_pt_base_gpa(),
                                ),
                            );
                        }
                        match worker.wait_parked(deadline)? {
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
                                            cpu.complete_scalar_out(
                                                &self.image,
                                                o,
                                                self.startup,
                                                stats,
                                            )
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
                                #[cfg(all(gdb, not(loom)))]
                                if let Some((dbg, _)) = self.debug.as_ref() {
                                    let mut vcpu_dbg = KvmDebugVcpu {
                                        fd: cpu.fd,
                                        armed: debug_armed,
                                    };
                                    match dbg.reenter_from_park(
                                        usize::from(cpu.id),
                                        &mut vcpu_dbg,
                                        &self.epoch,
                                        self,
                                        &*self.kicks,
                                    ) {
                                        Ok(()) => {}
                                        Err(crate::HyperlightError::ExecutionCanceledByHost()) => {
                                            break;
                                        }
                                        Err(e) => return Err(e),
                                    }
                                }
                            }
                        }
                    }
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
                    #[cfg(all(gdb, not(loom)))]
                    debug_armed: KvmDebugArmed::default(),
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

#[cfg(crashdump)]
struct RetainedCrashDump {
    threads: Vec<crate::hypervisor::crashdump::VcpuCrashState>,
    root_pt: u64,
    backing: super::image::Backing,
    scratch: HostSharedMemory,
    initrd: Option<Initrd>,
}

#[cfg(crashdump)]
fn build_kvm_smp_crashdump_context(
    image: &Image,
    backing: &super::image::Backing,
    scratch: &HostSharedMemory,
    initrd: Option<&Initrd>,
    threads: Vec<crate::hypervisor::crashdump::VcpuCrashState>,
    root_pt: u64,
) -> Result<crate::hypervisor::crashdump::CrashDumpContext> {
    let physical_bytes = image
        .baseline_len()
        .saturating_add(scratch.mem_size())
        .saturating_add(initrd.map_or(0, Initrd::byte_len));
    let max_dumped_bytes = physical_bytes.saturating_mul(4).max(64 * 1024 * 1024);
    let regions = crate::hypervisor::crashdump::walk_stage1_regions(
        root_pt,
        max_dumped_bytes,
        |gpa, len| {
            image
                .resolve_host_range(backing, scratch, initrd, gpa, len)
                .map(|(r, _)| r)
        },
    )?;
    Ok(crate::hypervisor::crashdump::CrashDumpContext::new_threads(
        regions,
        threads,
        image.entry,
    ))
}

impl Machine {
    #[cfg(crashdump)]
    fn capture_crash_threads(
        &self,
        image: &Image,
    ) -> Result<(Vec<crate::hypervisor::crashdump::VcpuCrashState>, u64)> {
        use crate::hypervisor::crashdump::VcpuCrashState;
        use crate::hypervisor::regs::{CommonRegisters, CommonSpecialRegisters};

        let xsave2_len = self.partition.capability_profile().xsave2_len;
        let mut threads = Vec::with_capacity(self.cpus.len());
        let mut root_pt = image.layout.get_pt_base_gpa();

        for (id, slot) in self.cpus.iter().enumerate() {
            if id != 0 && slot.ap.is_none() {
                continue;
            }
            let mut kregs = slot
                .fd
                .get_regs()
                .map_err(|e| new_error!("read KVM SMP vCPU {id} regs for crashdump: {e}"))?;
            let ksregs = slot
                .fd
                .get_sregs()
                .map_err(|e| new_error!("read KVM SMP vCPU {id} sregs for crashdump: {e}"))?;
            if let Some(ap) = slot.ap.as_ref()
                && ap.park.is_some()
            {
                kregs.rip = ap.resume;
                kregs.rsp = ap.stack;
                kregs.rdi = id as u64;
                kregs.rsi = ap.argument;
                kregs.rflags = 2;
            }
            let regs = CommonRegisters::from(&kregs);
            let sregs = CommonSpecialRegisters::from(&ksregs);
            if id == 0 && (sregs.cr3 & 0x000f_ffff_ffff_f000) != 0 {
                root_pt = sregs.cr3 & 0x000f_ffff_ffff_f000;
            }
            let xsave_words = super::get_xsave2(&slot.fd, xsave2_len)?;
            let xsave = bytemuck::cast_slice::<u32, u8>(&xsave_words).to_vec();
            threads.push(VcpuCrashState::from_x86_64(id, &regs, &sregs, xsave));
        }
        Ok((threads, root_pt))
    }

    #[cfg(crashdump)]
    fn into_retained_crashdump(
        self,
        image: &Image,
        initrd: Option<Initrd>,
    ) -> Option<RetainedCrashDump> {
        let (threads, root_pt) = self.capture_crash_threads(image).ok()?;
        let Self {
            watchdog,
            pool,
            cpus,
            partition,
            host,
            h2g,
            mailbox,
            user_scratch,
            ..
        } = self;
        drop((watchdog, pool, cpus, host, h2g, mailbox, user_scratch));
        let (backing, scratch) = partition.into_crash_backings()?;
        Some(RetainedCrashDump {
            threads,
            root_pt,
            backing,
            scratch,
            initrd,
        })
    }

    fn fold_stats_into(&self, dst: &mut KvmSmpExitStats) {
        dst.dormant_ap_epochs += self.dormant_ap_epochs;
        for slot in &self.cpus {
            slot.stats.fold_into(dst);
        }
    }

    fn freeze_scratch(&self) -> Result<FrozenScratch> {
        if self
            .partition
            .kicks
            .targets
            .iter()
            .any(|target| target.lock().is_some())
        {
            return Err(new_error!("stopped cut retains a signal target"));
        }
        Ok(self.host.freeze_partition(&self.partition.scratch)?)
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
        #[cfg(all(gdb, not(loom)))] initrd: Option<&Initrd>,
        #[cfg(all(gdb, not(loom)))] debug_session: Option<&std::sync::Arc<SmpDebugSession>>,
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
        #[cfg(all(gdb, not(loom)))]
        let debug = if let Some(dbg) = debug_session {
            if startup {
                dbg.reset_for_boot(image.layout.get_pt_base_gpa());
            }
            dbg.begin_epoch(std::sync::Arc::downgrade(&dyn_kicks))?;
            if let Some(bases) = partition.image.as_ref().and_then(|b| b.debug_all_bases()) {
                if dbg.is_enabled() {
                    for (id, slot) in self.cpus.iter().enumerate().skip(1) {
                        if let Some(ap) = slot.ap.as_ref()
                            && matches!(ap.park, Some(ApPark::RetiredUnclaimed { .. }))
                        {
                            dbg.record_ap_initialized(
                                id,
                                build_kvm_parked_ap_snapshot(
                                    &slot.fd,
                                    id as u8,
                                    ap,
                                    image.layout.get_pt_base_gpa(),
                                ),
                            );
                        }
                    }
                }
                Some((
                    dbg.clone(),
                    KvmDebugMem {
                        bases,
                        scratch_span: (partition.scratch.base_addr(), partition.scratch.mem_size()),
                        initrd_span: initrd.map(Initrd::debug_span),
                    },
                ))
            } else {
                None
            }
        } else {
            None
        };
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
            #[cfg(all(gdb, not(loom)))]
            debug,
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

        #[cfg(all(gdb, not(loom)))]
        struct EpochDebugReset<'a>(Option<&'a SmpDebugSession>);
        #[cfg(all(gdb, not(loom)))]
        impl Drop for EpochDebugReset<'_> {
            fn drop(&mut self) {
                if let Some(dbg) = self.0 {
                    dbg.release_all_for_epoch_end();
                }
            }
        }
        #[cfg(all(gdb, not(loom)))]
        let _epoch_dbg_reset = EpochDebugReset(debug_session.map(|d| d.as_ref()));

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

            #[cfg(all(gdb, not(loom)))]
            let arm_watchdog = ctx.debug.as_ref().is_none_or(|(d, _)| !d.is_enabled());
            #[cfg(not(all(gdb, not(loom))))]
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
            #[cfg(all(gdb, not(loom)))]
            let _bsp_dbg_loop = DebugLoopGuard::enter(debug_session.map(|d| d.as_ref()), 0);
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
                    #[cfg(all(gdb, not(loom)))]
                    &mut bsp_slot.debug_armed,
                ) {
                    Ok(action) => action,
                    Err(err) => {
                        #[cfg(all(gdb, not(loom)))]
                        if !matches!(err, crate::HyperlightError::ExecutionCanceledByHost())
                            && let Some((dbg, _)) = ctx.debug.as_ref()
                        {
                            let mut vcpu_dbg = KvmDebugVcpu {
                                fd: bsp_cpu.fd,
                                armed: &mut bsp_slot.debug_armed,
                            };
                            dbg.on_crash(0, &mut vcpu_dbg, &ctx.epoch, &*ctx, &*ctx.kicks);
                        }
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
                        #[cfg(all(gdb, not(loom)))]
                        if let Some((dbg, _)) = ctx.debug.as_ref() {
                            dbg.release_all_for_epoch_end();
                        }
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
                    #[cfg(gdb)]
                    Action::Debug(reason) => {
                        #[cfg(not(loom))]
                        if let Some((dbg, _)) = ctx.debug.as_ref()
                            && dbg.is_enabled()
                        {
                            dbg.on_debug_exit(0, reason, &*ctx.kicks);
                            continue;
                        }
                        break Err(new_error!("unexpected BSP debug exit: {reason:?}"));
                    }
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
                                #[cfg(all(gdb, not(loom)))]
                                if let Some((dbg, _)) = ap_ctx.debug.as_ref() {
                                    dbg.record_ap_initialized(
                                        id,
                                        VcpuDebugSnapshot {
                                            regs: CommonRegisters::from(&regs),
                                            fpu: CommonFpu::default(),
                                            root_pt: image.layout.get_pt_base_gpa(),
                                        },
                                    );
                                }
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
                        #[cfg(all(gdb, not(loom)))]
                        if let Some((dbg, _)) = ctx.debug.as_ref()
                            && (dbg.is_enabled() || bsp_slot.debug_armed.any())
                        {
                            let mut vcpu_dbg = KvmDebugVcpu {
                                fd: bsp_cpu.fd,
                                armed: &mut bsp_slot.debug_armed,
                            };
                            vcpu_dbg.apply_debug(false, false, &[None; 4])?;
                            let (regs, fpu, rpt) = vcpu_dbg.read_state().unwrap_or((
                                CommonRegisters::default(),
                                CommonFpu::default(),
                                root,
                            ));
                            dbg.leave_for_park(
                                0,
                                VcpuDebugSnapshot {
                                    regs,
                                    fpu,
                                    root_pt: if rpt != 0 { rpt } else { root },
                                },
                            );
                        }
                        match worker.wait_parked(deadline)? {
                            ParkExit::Closed => {
                                return Err(crate::HyperlightError::ExecutionCanceledByHost());
                            }
                            ParkExit::Woken | ParkExit::Deadline => {
                                if epoch.is_closed() {
                                    return Err(crate::HyperlightError::ExecutionCanceledByHost());
                                }
                                #[cfg(all(gdb, not(loom)))]
                                if let Some((dbg, _)) = ctx.debug.as_ref()
                                    && dbg.is_enabled()
                                {
                                    let mut vcpu_dbg = KvmDebugVcpu {
                                        fd: bsp_cpu.fd,
                                        armed: &mut bsp_slot.debug_armed,
                                    };
                                    dbg.reenter_from_park(
                                        0,
                                        &mut vcpu_dbg,
                                        &ctx.epoch,
                                        &*ctx,
                                        &*ctx.kicks,
                                    )?;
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
    approved_stopped_move_profile: Option<StoppedMoveGuestProfile>,
    external_resources_clean: Option<std::sync::Arc<dyn Fn() -> bool + Send + Sync>>,
    #[cfg(test)]
    pub(super) wait_for_park: bool,
    #[cfg(crashdump)]
    last_crashdump: Option<RetainedCrashDump>,
    #[cfg(all(gdb, not(loom)))]
    debug_session: Option<std::sync::Arc<SmpDebugSession>>,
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

    pub(crate) fn set_approved_stopped_move_profile(
        &mut self,
        profile: Option<StoppedMoveGuestProfile>,
    ) {
        self.approved_stopped_move_profile = profile;
    }

    pub(crate) fn set_external_resources_clean_guard(
        &mut self,
        guard: Option<std::sync::Arc<dyn Fn() -> bool + Send + Sync>>,
    ) {
        self.external_resources_clean = guard;
    }

    pub(crate) fn new(
        bytes: Vec<u8>,
        cfg: SandboxConfiguration,
        registry: FunctionRegistry,
        initrd: Option<(u64, SealedKvmSmpInitrd)>,
        cpl0_syscalls: bool,
    ) -> Result<Self> {
        #[cfg(gdb)]
        let mode = if cfg.get_guest_debug_info().is_some() {
            Privatization::DebugPrivate
        } else {
            Privatization::HostCow
        };
        #[cfg(not(gdb))]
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
        #[cfg(all(gdb, not(loom)))]
        let debug_session = cfg.get_guest_debug_info().and_then(|info| {
            let count = image.layout.get_transport_arena().num_vcpus();
            let session = SmpDebugSession::bind(info.port, count, image.layout.get_pt_base_gpa())?;
            interrupt.set_debug_session(std::sync::Arc::downgrade(&session));
            Some(session)
        });
        Ok(Self {
            initrd,
            registry: std::sync::Arc::new(registry),
            approved_stopped_move_profile: None,
            external_resources_clean: None,
            #[cfg(test)]
            wait_for_park: false,
            #[cfg(crashdump)]
            last_crashdump: None,
            #[cfg(all(gdb, not(loom)))]
            debug_session,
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
            approved_stopped_move_profile: self.approved_stopped_move_profile,
            external_resources_clean: self.external_resources_clean.clone(),
            wait_for_park: self.wait_for_park,
            #[cfg(crashdump)]
            last_crashdump: None,
            #[cfg(all(gdb, not(loom)))]
            debug_session: None,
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

    #[cfg(crashdump)]
    fn emit_auto_crashdump_and_retain(&mut self, machine: Machine) {
        if !self.cfg.get_guest_core_dump() {
            return;
        }
        let Some(retained) = machine.into_retained_crashdump(&self.image, self.initrd.clone())
        else {
            tracing::error!("Failed to capture KVM SMP crashdump state");
            return;
        };
        match build_kvm_smp_crashdump_context(
            &self.image,
            &retained.backing,
            &retained.scratch,
            retained.initrd.as_ref(),
            retained.threads.clone(),
            retained.root_pt,
        ) {
            Ok(ctx) => {
                if let Err(e) =
                    crate::hypervisor::crashdump::write_crashdump_context(Some(ctx), None)
                {
                    tracing::error!("Failed to write KVM SMP crashdump: {e:?}");
                }
            }
            Err(e) => tracing::error!("Failed to build KVM SMP crashdump context: {e:?}"),
        }
        self.last_crashdump = Some(retained);
    }

    #[cfg(crashdump)]
    pub(crate) fn generate_crashdump(
        &mut self,
        override_dir: Option<std::path::PathBuf>,
    ) -> Result<()> {
        if !self.cfg.get_guest_core_dump() {
            return Ok(());
        }
        let ctx = if let Some(machine) = self.machine.as_ref() {
            let Some(backing) = machine.partition.image.as_ref() else {
                return Err(new_error!("missing KVM SMP image backing for crashdump"));
            };
            let (threads, root_pt) = machine.capture_crash_threads(&self.image)?;
            build_kvm_smp_crashdump_context(
                &self.image,
                backing,
                &machine.partition.scratch,
                self.initrd.as_ref(),
                threads,
                root_pt,
            )?
        } else if let Some(retained) = self.last_crashdump.as_ref() {
            build_kvm_smp_crashdump_context(
                &self.image,
                &retained.backing,
                &retained.scratch,
                retained.initrd.as_ref(),
                retained.threads.clone(),
                retained.root_pt,
            )?
        } else {
            return Err(crate::HyperlightError::UnrecoverableSandbox);
        };
        crate::hypervisor::crashdump::write_crashdump_context(Some(ctx), override_dir)
    }

    /// Boot a fresh instance. Calls never enter this path.
    pub(crate) fn boot(&mut self, deadline: Instant) -> Result<kvm_regs> {
        let reuse = self.take_machine().and_then(Machine::into_backing);
        #[cfg(crashdump)]
        {
            self.last_crashdump = None;
        }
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
                    #[cfg(all(gdb, not(loom)))]
                    self.initrd.as_ref(),
                    #[cfg(all(gdb, not(loom)))]
                    self.debug_session.as_ref(),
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
                    #[cfg(crashdump)]
                    if !matches!(err, crate::HyperlightError::ExecutionCanceledByHost()) {
                        self.emit_auto_crashdump_and_retain(machine);
                    }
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
        #[cfg(crashdump)]
        {
            self.last_crashdump = None;
        }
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
                #[cfg(all(gdb, not(loom)))]
                self.initrd.as_ref(),
                #[cfg(all(gdb, not(loom)))]
                self.debug_session.as_ref(),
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
            #[cfg(crashdump)]
            if !matches!(
                result,
                Err(crate::HyperlightError::ExecutionCanceledByHost())
            ) {
                self.emit_auto_crashdump_and_retain(machine);
            }
        }
        result
    }

    pub(crate) fn ready(&self) -> bool {
        self.machine.is_some()
    }

    fn restore_stopped_wake_slot_if_ready<T>(&self, res: &Result<T>) {
        if res.is_err()
            && !matches!(res, Err(crate::HyperlightError::ExecutionCanceledByHost()))
            && let Some(m) = self.machine.as_ref()
        {
            let bounds = self.user_scratch_gpa_bounds();
            self.interrupt
                .wake_slot()
                .set_stopped(m.user_scratch.clone(), bounds, false);
        }
    }

    /// Capture a linear 1-to-1 [`PausedMachine`] and revoke the source partition.
    pub(crate) fn pause_to_token(&mut self) -> Result<PausedMachine> {
        if self.machine.is_none() {
            return Err(crate::HyperlightError::UnrecoverableSandbox);
        }
        let interrupt = self.interrupt.clone();
        interrupt.wake_slot().revoke(false);
        let res = interrupt.move_operation(self, Self::quarantine_source, |this, op_id| {
            let (src_epoch, src_kicks) = {
                let m = this
                    .machine
                    .as_ref()
                    .ok_or(crate::HyperlightError::UnrecoverableSandbox)?;
                (m.partition.epoch.clone(), m.partition.kicks.clone())
            };
            let dyn_kicks: std::sync::Arc<dyn EpochKicker> = src_kicks.clone();
            interrupt.begin_staging(
                op_id,
                std::sync::Arc::downgrade(&src_epoch),
                std::sync::Arc::downgrade(&dyn_kicks),
            )?;
            let inner = this.capture_stopped_inner()?;
            let paused = PausedMachine::new(inner)?;
            interrupt.commit_replacing(op_id, Some(&src_epoch), Some(&*src_kicks))?;
            this.take_machine();
            interrupt.check_not_cancelled(op_id)?;
            Ok(paused)
        });
        self.restore_stopped_wake_slot_if_ready(&res);
        res
    }

    /// Consume a linear [`PausedMachine`] and install its destination VM under this
    /// sandbox's persistent [`InterruptHandle`], preserving `snapshot_generation`.
    pub(crate) fn resume_from_token(&mut self, paused: PausedMachine) -> Result<()> {
        if paused.backend_kind() != Some(PausedBackendKind::KvmX86_64) {
            return Err(crate::HyperlightError::InvalidPausedMachine {
                reason: "paused machine backend does not match destination KVM hypervisor",
            });
        }
        let interrupt = self.interrupt.clone();
        interrupt.wake_slot().revoke(false);
        let res = interrupt.move_operation(self, Self::quarantine_source, |this, op_id| {
            let inner = paused.consume()?;
            let prev = this
                .machine
                .as_ref()
                .map(|m| (m.partition.epoch.clone(), m.partition.kicks.clone()));
            let (src_epoch_weak, src_kicks_weak) = match &prev {
                Some((e, k)) => {
                    let dyn_k: std::sync::Arc<dyn EpochKicker> = k.clone();
                    (
                        std::sync::Arc::downgrade(e),
                        std::sync::Arc::downgrade(&dyn_k),
                    )
                }
                None => (
                    std::sync::Weak::new(),
                    std::sync::Weak::<super::Kicks>::new() as _,
                ),
            };
            interrupt.begin_staging(op_id, src_epoch_weak, src_kicks_weak)?;
            let candidate = this.stage_paused_inner(&inner)?;
            this.install_staged_machine(&interrupt, op_id, prev.as_ref(), candidate)
        });
        self.restore_stopped_wake_slot_if_ready(&res);
        res
    }

    /// Atomically move the stopped partition to an independent KVM VM instance
    /// under the persistent [`InterruptHandle`].
    pub(crate) fn live_move(&mut self) -> Result<()> {
        if self.machine.is_none() {
            return Err(crate::HyperlightError::UnrecoverableSandbox);
        }
        let interrupt = self.interrupt.clone();
        interrupt.wake_slot().revoke(false);
        let res = interrupt.move_operation(self, Self::quarantine_source, |this, op_id| {
            let prev = {
                let m = this
                    .machine
                    .as_ref()
                    .ok_or(crate::HyperlightError::UnrecoverableSandbox)?;
                (m.partition.epoch.clone(), m.partition.kicks.clone())
            };
            let dyn_src: std::sync::Arc<dyn EpochKicker> = prev.1.clone();
            interrupt.begin_staging(
                op_id,
                std::sync::Arc::downgrade(&prev.0),
                std::sync::Arc::downgrade(&dyn_src),
            )?;
            let inner = this.capture_stopped_inner()?;
            let candidate = this.stage_paused_inner(&inner)?;
            this.install_staged_machine(&interrupt, op_id, Some(&prev), candidate)
        });
        self.restore_stopped_wake_slot_if_ready(&res);
        res
    }

    fn install_staged_machine(
        &mut self,
        interrupt: &SmpInterrupt,
        op_id: u64,
        prev: Option<&(std::sync::Arc<super::Epoch>, std::sync::Arc<super::Kicks>)>,
        candidate: Machine,
    ) -> Result<()> {
        interrupt.commit_replacing(
            op_id,
            prev.map(|(e, _)| e.as_ref()),
            prev.map(|(_, k)| k.as_ref() as &dyn EpochKicker),
        )?;
        self.take_machine();
        let dst_kicks: std::sync::Arc<dyn EpochKicker> = candidate.partition.kicks.clone();
        interrupt.enter_destination_barrier(
            op_id,
            std::sync::Arc::downgrade(&candidate.partition.epoch),
            std::sync::Arc::downgrade(&dst_kicks),
        )?;
        interrupt.check_not_cancelled(op_id)?;
        let bounds = self.user_scratch_gpa_bounds();
        interrupt
            .wake_slot()
            .set_stopped(candidate.user_scratch.clone(), bounds, true);
        self.machine = Some(candidate);
        Ok(())
    }

    fn quarantine_source(&mut self) {
        if let Some(m) = self.take_machine() {
            m.partition.epoch.close_tombstone();
            m.partition.kicks.tombstone_kicks();
        }
    }

    fn capture_stopped_inner(&mut self) -> Result<PausedMachineInner> {
        use hyperlight_common::flatbuffer_wrappers::function_types::ValueType;
        use kvm_bindings::{KVM_MAX_CPUID_ENTRIES, Msrs, kvm_msr_entry};

        use crate::hypervisor::regs::MSR_TSC_DEADLINE;

        let invalid = |reason| crate::HyperlightError::InvalidPausedMachine { reason };
        #[cfg(all(gdb, not(loom)))]
        if self.debug_session.is_some() {
            return Err(invalid(
                "stopped-machine capture is unsupported on a sandbox configured for GDB debugging",
            ));
        }
        PausedMachineConfig::verify_cpl0_policy(
            self.image.cpl0_syscall_entry,
            self.image.stopped_move_capable,
            self.image.elf_sha256,
            self.approved_stopped_move_profile,
        )?;
        verify_no_open_external_resources(
            &self.registry,
            self.external_resources_clean.as_deref(),
        )?;
        let has_get_tsc_hz = self.registry.function_signature("GetTscHz")
            == Some((&[], &[ValueType::ULong] as &[ValueType]));
        let supported_msrs = self
            .kvm
            .get_msr_index_list()
            .map_err(|e| new_error!("list KVM MSRs for stopped capture: {e}"))?;
        let check_tsc_deadline = supported_msrs.as_slice().contains(&MSR_TSC_DEADLINE);

        let (profile, dispatch, wakes, next_cid, continuations, cont_tags, virtq, scratch, image) = {
            let m = self
                .machine
                .as_mut()
                .ok_or(crate::HyperlightError::UnrecoverableSandbox)?;
            let profile = m.partition.capability_profile();
            if !profile.apicv_disabled {
                return Err(crate::HyperlightError::NotSupported {
                    reason: "stopped-machine live move requires x86-64 KVM split-irqchip with enable_apicv=N",
                });
            }
            let dispatch = m
                .dispatch
                .ok_or_else(|| invalid("BSP has not initialized"))?;
            let count = self.image.layout.get_transport_arena().num_vcpus();
            if m.cpus.len() != count || m.continuations.len() != count {
                return Err(invalid("partition vCPU count mismatch"));
            }
            let mut continuations = Vec::with_capacity(count);
            let mut cont_tags = Vec::with_capacity(count);
            for (id, (slot, cont)) in m.cpus.iter().zip(&m.continuations).enumerate() {
                if !super::has_vcpu_tsc_offset(&slot.fd) {
                    return Err(crate::HyperlightError::NotSupported {
                        reason: "KVM vCPU lacks KVM_VCPU_TSC_OFFSET device attribute",
                    });
                }
                let cont = (*cont).ok_or_else(|| invalid("vCPU lacks a stopped continuation"))?;
                let tag = match (id, cont, slot.ap.as_ref()) {
                    (0, FrozenContinuation::CompletedBspHalt, None) => {
                        ContinuationTag::CompletedBspHalt {
                            dispatch_rip: dispatch.0,
                            dispatch_rsp: dispatch.1,
                        }
                    }
                    (i, FrozenContinuation::RunningOrInterrupted, Some(ap)) if i > 0 => {
                        ContinuationTag::RunningOrInterrupted {
                            resume_rip: ap.resume,
                            resume_rsp: ap.stack,
                            argument: ap.argument,
                        }
                    }
                    (i, FrozenContinuation::RetiredParkUnclaimed { deadline }, Some(ap))
                        if i > 0 =>
                    {
                        ContinuationTag::RetiredParkUnclaimed {
                            timed: deadline.is_some(),
                            resume_rip: ap.resume,
                            resume_rsp: ap.stack,
                            argument: ap.argument,
                        }
                    }
                    (i, FrozenContinuation::ClaimedWakeInstalled, Some(ap)) if i > 0 => {
                        ContinuationTag::ClaimedWakeInstalled {
                            resume_rip: ap.resume,
                            resume_rsp: ap.stack,
                            argument: ap.argument,
                        }
                    }
                    _ => return Err(invalid("offline AP or invalid per-vCPU continuation role")),
                };
                continuations.push(cont);
                cont_tags.push(tag);
            }

            let epoch = m.partition.epoch.clone();
            let _idle = epoch.freeze_idle()?;
            let virtq = crate::mem::virtq::export_smp_queues(
                &self.image.layout,
                &m.h2g,
                m.cpus.iter().map(|slot| &slot.queue),
            )?;
            let frozen = m.freeze_scratch()?;
            let scratch = frozen.with_slice(
                crate::sandbox::snapshot::paused::SparsePageBlob::from_host_aligned_slice,
            )?;
            // SAFETY: `_idle` and `frozen` exclude all workers and callbacks.
            let image = unsafe { m.partition.capture_live_image_sparse(&self.image)? };
            (
                profile,
                dispatch,
                m.wakes,
                m.next_cid,
                continuations,
                cont_tags,
                virtq,
                scratch,
                image,
            )
        };

        let read_result = (|| -> Result<Vec<PausedVcpuState>> {
            let m = self
                .machine
                .as_ref()
                .ok_or(crate::HyperlightError::UnrecoverableSandbox)?;
            let _idle = m.partition.epoch.freeze_idle()?;
            let count = m.cpus.len();

            // Step 1: `KVM_GET_MP_STATE` across CPU 0..count.
            let mut mp_states = Vec::with_capacity(count);
            for (id, slot) in m.cpus.iter().enumerate() {
                let mp = slot
                    .fd
                    .get_mp_state()
                    .map_err(|e| new_error!("capture Step 1 MP_STATE vCPU {id}: {e}"))?
                    .mp_state;
                if mp != kvm_bindings::KVM_MP_STATE_RUNNABLE {
                    return Err(invalid("source vCPU is not KVM_MP_STATE_RUNNABLE"));
                }
                mp_states.push(mp);
            }

            // Step 2: `KVM_GET_VCPU_EVENTS` across CPU 0..count.
            let mut events_vec = Vec::with_capacity(count);
            for (id, slot) in m.cpus.iter().enumerate() {
                let ev = slot
                    .fd
                    .get_vcpu_events()
                    .map_err(|e| new_error!("capture Step 2 VCPU_EVENTS vCPU {id}: {e}"))?;
                let paused_ev = PausedVcpuEvents {
                    exception_injected: ev.exception.injected,
                    exception_nr: ev.exception.nr,
                    exception_has_error_code: ev.exception.has_error_code,
                    exception_pending: ev.exception.pending,
                    exception_error_code: ev.exception.error_code,
                    exception_has_payload: ev.exception_has_payload,
                    exception_payload: ev.exception_payload,
                    interrupt_injected: ev.interrupt.injected,
                    interrupt_nr: ev.interrupt.nr,
                    interrupt_soft: ev.interrupt.soft,
                    interrupt_shadow: ev.interrupt.shadow,
                    nmi_injected: ev.nmi.injected,
                    nmi_pending: ev.nmi.pending,
                    nmi_masked: ev.nmi.masked,
                    sipi_vector: ev.sipi_vector,
                    flags: ev.flags,
                    smi_smm: ev.smi.smm,
                    smi_pending: ev.smi.pending,
                    smi_smm_inside_nmi: ev.smi.smm_inside_nmi,
                    smi_latched_init: ev.smi.latched_init,
                    triple_fault_pending: ev.triple_fault.pending,
                };
                if !matches!(cont_tags[id], ContinuationTag::RunningOrInterrupted { .. })
                    && (paused_ev.exception_pending != 0 || paused_ev.exception_injected != 0)
                {
                    return Err(invalid(
                        "CompletedBspHalt/Park continuation has pending or injected exception",
                    ));
                }
                events_vec.push(paused_ev);
            }

            // Step 3: `KVM_GET_LAPIC` across CPU 0..count, asserting `TMICT == 0 && TMCCT == 0`.
            let mut lapics = Vec::with_capacity(count);
            for (id, slot) in m.cpus.iter().enumerate() {
                let lapic = slot
                    .fd
                    .get_lapic()
                    .map_err(|e| new_error!("capture Step 3 LAPIC vCPU {id}: {e}"))?;
                if lapic.regs[0x380..0x384] != [0; 4] || lapic.regs[0x390..0x394] != [0; 4] {
                    return Err(invalid("source vCPU has nonzero LAPIC TMICT or TMCCT"));
                }
                lapics.push(lapic.regs.map(|b| b as u8).to_vec());
            }

            // Step 4: `KVM_GET_REGS` + raw `KVM_GET_SREGS2` across CPU 0..count.
            let mut regs_and_sregs2 = Vec::with_capacity(count);
            for (id, slot) in m.cpus.iter().enumerate() {
                let regs = slot
                    .fd
                    .get_regs()
                    .map_err(|e| new_error!("capture Step 4 REGS vCPU {id}: {e}"))?;
                let sregs2 = super::get_sregs2(&slot.fd)?;
                // SAFETY: `get_sregs2` zero-initializes all 320 bytes before the ioctl.
                let raw = unsafe {
                    std::slice::from_raw_parts(
                        (&raw const sregs2).cast::<u8>(),
                        size_of::<kvm_bindings::kvm_sregs2>(),
                    )
                }
                .to_vec();
                regs_and_sregs2.push((super::regs_to_paused(&regs), raw));
            }

            // Step 5: `XCRS`, `max(4096, xsave2_len)` `XSAVE2`, `DEBUGREGS`, 11-MSR manifest + `0x3B == 0`,
            // recorded `CPUID2`, and per-vCPU `KVM_GET_TSC_KHZ` + `KVM_VCPU_TSC_OFFSET`.
            let mut query_indices = Vec::with_capacity(STOPPED_MOVE_MSR_MANIFEST.len() + 2);
            query_indices.extend_from_slice(&STOPPED_MOVE_MSR_MANIFEST);
            query_indices.push(MSR_IA32_TSC_ADJUST_INDEX);
            if check_tsc_deadline {
                query_indices.push(MSR_TSC_DEADLINE);
            }

            let mut vcpus = Vec::with_capacity(count);
            for id in 0..count {
                let fd = &m.cpus[id].fd;
                let xcrs = fd
                    .get_xcrs()
                    .map_err(|e| new_error!("capture Step 5 XCRS vCPU {id}: {e}"))?;
                let nr_xcrs = usize::try_from(xcrs.nr_xcrs)?;
                if nr_xcrs > xcrs.xcrs.len() {
                    return Err(invalid("KVM returned out-of-bounds nr_xcrs"));
                }
                let xcrs_list = xcrs.xcrs[..nr_xcrs]
                    .iter()
                    .map(|x| PausedXcr {
                        xcr: x.xcr,
                        value: x.value,
                    })
                    .collect();
                let xsave_words = super::get_xsave2(fd, profile.xsave2_len)?;
                let dregs = fd
                    .get_debug_regs()
                    .map_err(|e| new_error!("capture Step 5 DEBUGREGS vCPU {id}: {e}"))?;
                let msr_req: Vec<kvm_msr_entry> = query_indices
                    .iter()
                    .map(|&index| kvm_msr_entry {
                        index,
                        ..Default::default()
                    })
                    .collect();
                let mut msrs = Msrs::from_entries(&msr_req)
                    .map_err(|e| new_error!("build Step 5 MSR request: {e}"))?;
                if fd
                    .get_msrs(&mut msrs)
                    .map_err(|e| new_error!("capture Step 5 MSRS vCPU {id}: {e}"))?
                    != query_indices.len()
                {
                    return Err(invalid("incomplete Step 5 MSR read"));
                }
                let msr_slice = msrs.as_slice();
                let tsc_adjust = msr_slice[STOPPED_MOVE_MSR_MANIFEST.len()].data;
                if tsc_adjust != 0 {
                    return Err(invalid("source MSR_IA32_TSC_ADJUST (0x3B) is nonzero"));
                }
                if check_tsc_deadline && msr_slice[STOPPED_MOVE_MSR_MANIFEST.len() + 1].data != 0 {
                    return Err(invalid("source MSR_TSC_DEADLINE is armed"));
                }
                let manifest_msrs = msr_slice[..STOPPED_MOVE_MSR_MANIFEST.len()]
                    .iter()
                    .map(|e| PausedMsrEntry {
                        index: e.index,
                        data: e.data,
                    })
                    .collect();
                let cpuid = fd
                    .get_cpuid2(KVM_MAX_CPUID_ENTRIES)
                    .map_err(|e| new_error!("capture Step 5 CPUID2 vCPU {id}: {e}"))?
                    .as_slice()
                    .iter()
                    .map(|e| PausedCpuidEntry {
                        function: e.function,
                        index: e.index,
                        flags: e.flags,
                        eax: e.eax,
                        ebx: e.ebx,
                        ecx: e.ecx,
                        edx: e.edx,
                    })
                    .collect();
                let tsc_khz = fd
                    .get_tsc_khz()
                    .map_err(|e| new_error!("capture Step 5 TSC_KHZ vCPU {id}: {e}"))?;
                let tsc_offset = super::get_vcpu_tsc_offset(fd)?;
                let (regs, ref sregs2_bytes) = regs_and_sregs2[id];
                vcpus.push(PausedVcpuState {
                    id: u32::try_from(id)?,
                    mp_state: mp_states[id],
                    continuation: cont_tags[id],
                    events: events_vec[id],
                    lapic_bytes: std::mem::take(&mut lapics[id]),
                    regs,
                    sregs2_bytes: sregs2_bytes.clone(),
                    xcrs_flags: xcrs.flags,
                    xcrs: xcrs_list,
                    xsave_words,
                    debug_regs: PausedDebugRegs {
                        db: dregs.db,
                        dr6: dregs.dr6,
                        dr7: dregs.dr7,
                        flags: dregs.flags,
                    },
                    msrs: manifest_msrs,
                    tsc_adjust,
                    cpuid,
                    tsc_khz,
                    tsc_offset,
                });
            }
            Ok(vcpus)
        })();

        let vcpus = match read_result {
            Ok(vcpus) => vcpus,
            Err(err) => {
                self.quarantine_source();
                return Err(err);
            }
        };

        let layout = &self.image.layout;
        let config = PausedMachineConfig {
            media_type: MT_PAUSED_MACHINE_CONFIG_V1.into(),
            image_media_type: MT_PAUSED_MACHINE_IMAGE_V1.into(),
            scratch_media_type: MT_PAUSED_MACHINE_SCRATCH_V1.into(),
            format_version: PAUSED_MACHINE_FORMAT_VERSION,
            guest_features: self.image.guest_features,
            elf_sha256: self.image.elf_sha256,
            image_sha256: image.sha256(),
            scratch_sha256: scratch.sha256(),
            initrd_gpa_and_sha256: self.initrd.as_ref().map(Initrd::gpa_and_sha256),
            scratch_size: layout.get_scratch_size(),
            transport: [
                layout.get_g2h_queue_size(),
                layout.get_h2g_queue_size(),
                layout.get_g2h_pool_pages(),
                layout.get_h2g_pool_pages(),
                layout.get_g2h_buffer_size(),
                layout.get_h2g_buffer_size(),
            ],
            num_vcpus: vcpus.len() as u32,
            wakes,
            next_cid,
            dispatch,
            virtq,
            backend: PausedBackendState::KvmX86_64 {
                cpl0_syscall_entry: self.image.cpl0_syscall_entry,
                has_get_tsc_hz,
                profile,
                vcpus,
            },
        };
        if let Err(err) = config.validate_with_image(
            layout,
            self.image.elf_sha256,
            self.image.stopped_move_capable,
            self.approved_stopped_move_profile,
            |va, writable, executable| self.image.contains(va, writable, executable),
        ) {
            self.quarantine_source();
            return Err(err);
        }

        Ok(PausedMachineInner {
            config,
            host_functions: self.registry.as_ref().into(),
            image,
            scratch,
            continuations,
        })
    }

    fn stage_paused_inner(&self, inner: &PausedMachineInner) -> Result<Machine> {
        use kvm_bindings::{
            CpuId, KVM_CAP_XSAVE2, KVM_MP_STATE_RUNNABLE, Msrs, kvm_cpuid_entry2, kvm_debugregs,
            kvm_lapic_state, kvm_mp_state, kvm_msr_entry, kvm_sregs2, kvm_vcpu_events, kvm_xcr,
            kvm_xcrs,
        };
        use kvm_ioctls::Cap;

        let invalid = |reason| crate::HyperlightError::InvalidPausedMachine { reason };
        if !super::probe_intel_apicv_disabled() {
            return Err(crate::HyperlightError::NotSupported {
                reason: "stopped-machine live move requires x86-64 KVM split-irqchip with enable_apicv=N",
            });
        }
        let PausedBackendState::KvmX86_64 { profile, vcpus, .. } = &inner.config.backend else {
            return Err(invalid(
                "paused machine backend does not match destination KVM hypervisor",
            ));
        };
        crate::sandbox::snapshot::validate_host_functions(&inner.host_functions, &self.registry)?;
        verify_no_open_external_resources(
            &self.registry,
            self.external_resources_clean.as_deref(),
        )?;
        inner.config.validate_with_image(
            &self.image.layout,
            self.image.elf_sha256,
            self.image.stopped_move_capable,
            self.approved_stopped_move_profile,
            |va, writable, executable| self.image.contains(va, writable, executable),
        )?;
        if self.initrd.as_ref().map(Initrd::gpa_and_sha256) != inner.config.initrd_gpa_and_sha256 {
            return Err(invalid("destination initrd differs from paused machine"));
        }

        let size = self.image.layout.get_scratch_size();
        inner.scratch.validate_with_len(size)?;
        inner.image.validate_with_len(self.image.baseline_len())?;
        let count = self.image.layout.get_transport_arena().num_vcpus();
        let gpa = scratch_base_gpa(size);
        let mut scratch = ExclusiveSharedMemory::new_for_gpa(size, gpa)?;
        inner
            .scratch
            .apply_to_fresh_zeroed(scratch.as_mut_slice())?;
        let host = scratch.build().0;
        let token = host.acquire_scratch_lease()?;
        let (mut queues, mut h2g, start_blocks, ipi_controls, mailbox, user_scratch) =
            bind_smp_queues(&self.image.layout, &host, token)?;
        crate::mem::virtq::import_smp_queues(
            &self.image.layout,
            &inner.config.virtq,
            &mut h2g,
            queues.iter_mut(),
        )?;

        // Step 1: Create destination VM with matched capabilities and DISABLE_QUIRKS2.
        let partition = Partition::new_with_quirks(
            &self.kvm,
            count,
            start_blocks,
            gpa,
            &self.cfg,
            Some(profile.disabled_quirks2),
        )?;
        if !partition.apicv_disabled || partition.xsave2_len != profile.xsave2_len {
            return Err(invalid(
                "destination VM XSAVE2 length or APICv profile mismatch",
            ));
        }

        // Step 2: Register independent same-GPA memslots, create vCPUs, install recorded CPUID2,
        // and install per-vCPU `KVM_SET_TSC_KHZ` strictly before `KVM_VCPU_TSC_OFFSET`.
        let partition = self
            .image
            .attach_paused(partition, &inner.image, self.initrd.as_ref())?;
        let mut fds = Vec::with_capacity(count);
        for (id, vcpu_cfg) in vcpus.iter().enumerate() {
            let mut fd = partition.create_vcpu(id as u8)?;
            {
                let run = fd.get_kvm_run();
                let _reset = super::ResetKvmRunControls(run);
            }
            let cpuid_entries: Vec<kvm_cpuid_entry2> = vcpu_cfg
                .cpuid
                .iter()
                .map(|e| kvm_cpuid_entry2 {
                    function: e.function,
                    index: e.index,
                    flags: e.flags,
                    eax: e.eax,
                    ebx: e.ebx,
                    ecx: e.ecx,
                    edx: e.edx,
                    ..Default::default()
                })
                .collect();
            let cpuid =
                CpuId::from_entries(&cpuid_entries).map_err(|e| new_error!("build CPUID2: {e}"))?;
            fd.set_cpuid2(&cpuid)
                .map_err(|e| new_error!("install recorded CPUID2 on vCPU {id}: {e}"))?;
            let post_cpuid_xsave2 = partition.vm.check_extension_raw(KVM_CAP_XSAVE2.into());
            if post_cpuid_xsave2 <= 0 || post_cpuid_xsave2 as usize != profile.xsave2_len {
                return Err(invalid(
                    "destination XSAVE2 size changed after KVM_SET_CPUID2",
                ));
            }
            if !super::has_vcpu_tsc_offset(&fd) {
                return Err(crate::HyperlightError::NotSupported {
                    reason: "destination KVM vCPU lacks KVM_VCPU_TSC_OFFSET",
                });
            }
            let fresh_khz = fd
                .get_tsc_khz()
                .map_err(|e| new_error!("read fresh destination TSC_KHZ: {e}"))?;
            if fresh_khz != vcpu_cfg.tsc_khz && !self.kvm.check_extension(Cap::TscControl) {
                return Err(crate::HyperlightError::NotSupported {
                    reason: "destination host TSC rate differs without hardware KVM_CAP_TSC_CONTROL",
                });
            }
            fd.set_tsc_khz(vcpu_cfg.tsc_khz)
                .map_err(|e| new_error!("set per-vCPU TSC_KHZ on vCPU {id}: {e}"))?;
            super::set_vcpu_tsc_offset(&fd, vcpu_cfg.tsc_offset)?;
            fds.push(fd);
        }

        // Step 3: Per-vCPU `SREGS2`, `XCRS`, `max(4096, xsave2_len)` `XSAVE`,
        // 11-MSR manifest (excluding `0x3B`), `DEBUGREGS`, then `REGS`.
        for (id, (fd, vcpu_cfg)) in fds.iter().zip(vcpus).enumerate() {
            // SAFETY: `kvm_sregs2` is a 320-byte plain C struct, and `validate_with_image` checked `sregs2_bytes.len() == 320`.
            let sregs2: kvm_sregs2 = unsafe {
                let mut zeroed: kvm_sregs2 = std::mem::MaybeUninit::zeroed().assume_init();
                std::ptr::copy_nonoverlapping(
                    vcpu_cfg.sregs2_bytes.as_ptr(),
                    (&raw mut zeroed).cast::<u8>(),
                    size_of::<kvm_sregs2>(),
                );
                zeroed
            };
            super::set_sregs2(fd, &sregs2)?;

            let mut xcrs = kvm_xcrs {
                nr_xcrs: u32::try_from(vcpu_cfg.xcrs.len())?,
                flags: 0,
                ..Default::default()
            };
            if vcpu_cfg.xcrs.len() > xcrs.xcrs.len() {
                return Err(invalid("too many XCR entries for KVM_SET_XCRS"));
            }
            for (dst, src) in xcrs.xcrs.iter_mut().zip(&vcpu_cfg.xcrs) {
                *dst = kvm_xcr {
                    xcr: src.xcr,
                    reserved: 0,
                    value: src.value,
                };
            }
            fd.set_xcrs(&xcrs)
                .map_err(|e| new_error!("install XCRS on vCPU {id}: {e}"))?;
            super::set_xsave_dynamic(fd, profile.xsave2_len, &vcpu_cfg.xsave_words)?;

            let msr_entries: Vec<kvm_msr_entry> = vcpu_cfg
                .msrs
                .iter()
                .map(|e| kvm_msr_entry {
                    index: e.index,
                    data: e.data,
                    ..Default::default()
                })
                .collect();
            let msrs =
                Msrs::from_entries(&msr_entries).map_err(|e| new_error!("build MSRS: {e}"))?;
            if fd
                .set_msrs(&msrs)
                .map_err(|e| new_error!("install MSRS on vCPU {id}: {e}"))?
                != STOPPED_MOVE_MSR_MANIFEST.len()
            {
                return Err(invalid("KVM_SET_MSRS wrote fewer than manifest entries"));
            }

            let dregs = kvm_debugregs {
                db: vcpu_cfg.debug_regs.db,
                dr6: vcpu_cfg.debug_regs.dr6,
                dr7: vcpu_cfg.debug_regs.dr7,
                flags: 0,
                reserved: [0; 9],
            };
            fd.set_debug_regs(&dregs)
                .map_err(|e| new_error!("install DEBUGREGS on vCPU {id}: {e}"))?;
            fd.set_regs(&super::paused_to_regs(&vcpu_cfg.regs))
                .map_err(|e| new_error!("install REGS on vCPU {id}: {e}"))?;
        }
        if let Some(vcpu0) = fds.first() {
            let initrd_span = self.initrd.as_ref().map(Initrd::gpa_and_len);
            self.image.pre_fault_readonly_ept(vcpu0, initrd_span);
            for (run_gpa, run_len) in inner.scratch.nonzero_gpa_ranges(gpa) {
                super::super::pre_fault_gpa_range(vcpu0, run_gpa, run_len);
            }
        }

        // Step 4: `KVM_SET_LAPIC` on all vCPUs after `SREGS2`, with zero `signal_msi`.
        for (id, (fd, vcpu_cfg)) in fds.iter().zip(vcpus).enumerate() {
            let mut lapic = kvm_lapic_state::default();
            for (dst, &src) in lapic.regs.iter_mut().zip(&vcpu_cfg.lapic_bytes) {
                *dst = src as i8;
            }
            fd.set_lapic(&lapic)
                .map_err(|e| new_error!("install LAPIC on vCPU {id}: {e}"))?;
        }

        // Step 5: `KVM_SET_MP_STATE(RUNNABLE)` then `KVM_SET_VCPU_EVENTS` last.
        for (id, (fd, vcpu_cfg)) in fds.iter().zip(vcpus).enumerate() {
            fd.set_mp_state(kvm_mp_state {
                mp_state: KVM_MP_STATE_RUNNABLE,
            })
            .map_err(|e| new_error!("install MP_STATE on vCPU {id}: {e}"))?;
            let ev = &vcpu_cfg.events;
            // SAFETY: Zeroing initializes union/padding bytes of `kvm_vcpu_events`.
            let mut kvm_ev: kvm_vcpu_events =
                unsafe { std::mem::MaybeUninit::zeroed().assume_init() };
            kvm_ev.exception.injected = ev.exception_injected;
            kvm_ev.exception.nr = ev.exception_nr;
            kvm_ev.exception.has_error_code = ev.exception_has_error_code;
            kvm_ev.exception.pending = ev.exception_pending;
            kvm_ev.exception.error_code = ev.exception_error_code;
            kvm_ev.exception_has_payload = ev.exception_has_payload;
            kvm_ev.exception_payload = ev.exception_payload;
            kvm_ev.interrupt.injected = ev.interrupt_injected;
            kvm_ev.interrupt.nr = ev.interrupt_nr;
            kvm_ev.interrupt.soft = ev.interrupt_soft;
            kvm_ev.interrupt.shadow = ev.interrupt_shadow;
            kvm_ev.nmi.injected = ev.nmi_injected;
            kvm_ev.nmi.pending = ev.nmi_pending;
            kvm_ev.nmi.masked = ev.nmi_masked;
            kvm_ev.sipi_vector = ev.sipi_vector;
            kvm_ev.flags = ev.flags;
            kvm_ev.smi.smm = ev.smi_smm;
            kvm_ev.smi.pending = ev.smi_pending;
            kvm_ev.smi.smm_inside_nmi = ev.smi_smm_inside_nmi;
            kvm_ev.smi.latched_init = ev.smi_latched_init;
            kvm_ev.triple_fault.pending = ev.triple_fault_pending;
            fd.set_vcpu_events(&kvm_ev)
                .map_err(|e| new_error!("install VCPU_EVENTS on vCPU {id}: {e}"))?;
        }

        // Semantic readback in 5-step getter order plus per-vCPU TSC kHz and offset.
        let mut query_indices = Vec::with_capacity(STOPPED_MOVE_MSR_MANIFEST.len() + 1);
        query_indices.extend_from_slice(&STOPPED_MOVE_MSR_MANIFEST);
        query_indices.push(MSR_IA32_TSC_ADJUST_INDEX);
        for (id, (fd, vcpu_cfg)) in fds.iter().zip(vcpus).enumerate() {
            if fd
                .get_mp_state()
                .map_err(|e| new_error!("readback MP_STATE vCPU {id}: {e}"))?
                .mp_state
                != KVM_MP_STATE_RUNNABLE
            {
                return Err(invalid("staged vCPU MP_STATE readback is not RUNNABLE"));
            }
            let ev = fd
                .get_vcpu_events()
                .map_err(|e| new_error!("readback VCPU_EVENTS vCPU {id}: {e}"))?;
            if (
                ev.exception.injected,
                ev.exception.pending,
                ev.exception.nr,
                ev.exception.has_error_code,
                ev.exception.error_code,
                ev.exception_has_payload,
                ev.exception_payload,
                ev.interrupt.injected,
                ev.interrupt.nr,
                ev.interrupt.shadow,
                ev.nmi.injected,
                ev.nmi.pending,
            ) != (
                vcpu_cfg.events.exception_injected,
                vcpu_cfg.events.exception_pending,
                vcpu_cfg.events.exception_nr,
                vcpu_cfg.events.exception_has_error_code,
                vcpu_cfg.events.exception_error_code,
                vcpu_cfg.events.exception_has_payload,
                vcpu_cfg.events.exception_payload,
                vcpu_cfg.events.interrupt_injected,
                vcpu_cfg.events.interrupt_nr,
                vcpu_cfg.events.interrupt_shadow,
                vcpu_cfg.events.nmi_injected,
                vcpu_cfg.events.nmi_pending,
            ) {
                return Err(invalid(
                    "staged vCPU VCPU_EVENTS semantic readback mismatch",
                ));
            }
            let lapic = fd
                .get_lapic()
                .map_err(|e| new_error!("readback LAPIC vCPU {id}: {e}"))?;
            if lapic.regs[0x380..0x384] != [0; 4] || lapic.regs[0x390..0x394] != [0; 4] {
                return Err(invalid("staged vCPU armed LAPIC timer on readback"));
            }
            for reg in [0x20usize, 0x80, 0xf0, 0x320]
                .into_iter()
                .chain((0..8).map(|w| 0x100 + 16 * w))
                .chain((0..8).map(|w| 0x180 + 16 * w))
                .chain((0..8).map(|w| 0x200 + 16 * w))
            {
                let got = [
                    lapic.regs[reg] as u8,
                    lapic.regs[reg + 1] as u8,
                    lapic.regs[reg + 2] as u8,
                    lapic.regs[reg + 3] as u8,
                ];
                if got != vcpu_cfg.lapic_bytes[reg..reg + 4] {
                    return Err(invalid("staged vCPU LAPIC register readback mismatch"));
                }
            }
            let regs = fd
                .get_regs()
                .map_err(|e| new_error!("readback REGS vCPU {id}: {e}"))?;
            if super::regs_to_paused(&regs) != vcpu_cfg.regs {
                return Err(invalid("staged vCPU REGS readback mismatch"));
            }
            let sregs2 = super::get_sregs2(fd)?;
            // SAFETY: `kvm_sregs2` is a 320-byte plain C struct, and `validate_with_image` checked length 320.
            let expected_sregs2: kvm_sregs2 = unsafe {
                let mut zeroed: kvm_sregs2 = std::mem::MaybeUninit::zeroed().assume_init();
                std::ptr::copy_nonoverlapping(
                    vcpu_cfg.sregs2_bytes.as_ptr(),
                    (&raw mut zeroed).cast::<u8>(),
                    size_of::<kvm_sregs2>(),
                );
                zeroed
            };
            let seg_eq = |a: &kvm_bindings::kvm_segment, b: &kvm_bindings::kvm_segment| {
                (
                    a.base, a.limit, a.selector, a.type_, a.present, a.dpl, a.db, a.s, a.l, a.g,
                    a.avl, a.unusable,
                ) == (
                    b.base, b.limit, b.selector, b.type_, b.present, b.dpl, b.db, b.s, b.l, b.g,
                    b.avl, b.unusable,
                )
            };
            if [
                sregs2.apic_base,
                sregs2.cr0,
                sregs2.cr2,
                sregs2.cr3,
                sregs2.cr4,
                sregs2.cr8,
                sregs2.efer,
                sregs2.fs.base,
                sregs2.gs.base,
            ] != [
                expected_sregs2.apic_base,
                expected_sregs2.cr0,
                expected_sregs2.cr2,
                expected_sregs2.cr3,
                expected_sregs2.cr4,
                expected_sregs2.cr8,
                expected_sregs2.efer,
                expected_sregs2.fs.base,
                expected_sregs2.gs.base,
            ] || (
                sregs2.cs.base,
                sregs2.cs.l,
                sregs2.cs.dpl,
                sregs2.cs.present,
                sregs2.gdt.base,
                sregs2.gdt.limit,
                sregs2.idt.base,
                sregs2.idt.limit,
            ) != (
                expected_sregs2.cs.base,
                expected_sregs2.cs.l,
                expected_sregs2.cs.dpl,
                expected_sregs2.cs.present,
                expected_sregs2.gdt.base,
                expected_sregs2.gdt.limit,
                expected_sregs2.idt.base,
                expected_sregs2.idt.limit,
            ) || !seg_eq(&sregs2.tr, &expected_sregs2.tr)
            {
                return Err(invalid("staged vCPU SREGS2 readback mismatch"));
            }
            let xcrs = fd
                .get_xcrs()
                .map_err(|e| new_error!("readback XCRS vCPU {id}: {e}"))?;
            for expected in &vcpu_cfg.xcrs {
                let nr = usize::try_from(xcrs.nr_xcrs)?;
                if !xcrs.xcrs[..nr.min(xcrs.xcrs.len())]
                    .iter()
                    .any(|x| x.xcr == expected.xcr && x.value == expected.value)
                {
                    return Err(invalid("staged vCPU XCRS readback mismatch"));
                }
            }
            let xsave_readback = super::get_xsave2(fd, profile.xsave2_len)?;
            if xsave_readback != vcpu_cfg.xsave_words {
                return Err(invalid("staged vCPU XSAVE2 readback mismatch"));
            }
            let dregs = fd
                .get_debug_regs()
                .map_err(|e| new_error!("readback DEBUGREGS vCPU {id}: {e}"))?;
            if (dregs.db, dregs.dr6, dregs.dr7)
                != (
                    vcpu_cfg.debug_regs.db,
                    vcpu_cfg.debug_regs.dr6,
                    vcpu_cfg.debug_regs.dr7,
                )
            {
                return Err(invalid("staged vCPU DEBUGREGS readback mismatch"));
            }
            let msr_req: Vec<kvm_msr_entry> = query_indices
                .iter()
                .map(|&index| kvm_msr_entry {
                    index,
                    ..Default::default()
                })
                .collect();
            let mut msrs =
                Msrs::from_entries(&msr_req).map_err(|e| new_error!("build readback MSRS: {e}"))?;
            if fd
                .get_msrs(&mut msrs)
                .map_err(|e| new_error!("readback MSRS vCPU {id}: {e}"))?
                != query_indices.len()
            {
                return Err(invalid("incomplete MSRS readback"));
            }
            let msr_slice = msrs.as_slice();
            if msr_slice[STOPPED_MOVE_MSR_MANIFEST.len()].data != 0
                || msr_slice[..STOPPED_MOVE_MSR_MANIFEST.len()]
                    .iter()
                    .zip(&vcpu_cfg.msrs)
                    .any(|(got, exp)| got.index != exp.index || got.data != exp.data)
            {
                return Err(invalid("staged vCPU MSRS or TSC_ADJUST readback mismatch"));
            }
            let got_khz = fd
                .get_tsc_khz()
                .map_err(|e| new_error!("readback TSC_KHZ vCPU {id}: {e}"))?;
            let got_offset = super::get_vcpu_tsc_offset(fd)?;
            if got_khz != vcpu_cfg.tsc_khz || got_offset != vcpu_cfg.tsc_offset {
                return Err(invalid(
                    "staged vCPU TSC_KHZ or TSC_OFFSET readback mismatch",
                ));
            }
        }

        let mut cpus = Vec::with_capacity(count);
        for (id, (((fd, queue), ipi_ctl), (&cont, vcpu_cfg))) in fds
            .into_iter()
            .zip(queues)
            .zip(ipi_controls)
            .zip(inner.continuations.iter().zip(vcpus))
            .enumerate()
        {
            let ap = if id == 0 {
                None
            } else {
                let (resume, stack, argument) = vcpu_cfg
                    .continuation
                    .ap_resume_tuple()
                    .ok_or_else(|| invalid("AP lacks resume tuple"))?;
                let park = match (cont, vcpu_cfg.continuation) {
                    (
                        FrozenContinuation::RetiredParkUnclaimed { deadline },
                        ContinuationTag::RetiredParkUnclaimed { .. },
                    ) => Some(ApPark::RetiredUnclaimed { deadline }),
                    (
                        FrozenContinuation::ClaimedWakeInstalled,
                        ContinuationTag::ClaimedWakeInstalled { .. },
                    )
                    | (
                        FrozenContinuation::RunningOrInterrupted,
                        ContinuationTag::RunningOrInterrupted { .. },
                    ) => None,
                    _ => return Err(invalid("inconsistent AP continuation metadata")),
                };
                Some(Ap {
                    resume,
                    stack,
                    argument,
                    park,
                    last_continuation: Some(cont),
                })
            };
            cpus.push(VcpuSlot {
                fd,
                scratch: ipi_ctl,
                queue,
                g2h_bufs: crate::sandbox::dispatch::G2hBuffers::default(),
                ap,
                stats: super::VcpuExitStats::default(),
                #[cfg(all(gdb, not(loom)))]
                debug_armed: KvmDebugArmed::default(),
            });
        }

        let pool = ApPool::new(count - 1, run_ap_worker);
        for (id, slot) in cpus.iter().enumerate().skip(1) {
            if slot.ap.is_some() {
                pool.ensure_spawned(id)?;
            }
        }

        Ok(Machine {
            watchdog: DeadlineWatchdog::new(),
            pool,
            continuations: inner.continuations.iter().copied().map(Some).collect(),
            cpus,
            mailbox,
            user_scratch,
            partition,
            host,
            h2g,
            wakes: inner.config.wakes,
            next_cid: inner.config.next_cid,
            dispatch: Some(inner.config.dispatch),
            dormant_ap_epochs: 0,
        })
    }
}

impl Drop for SmpSandbox {
    fn drop(&mut self) {
        #[cfg(all(gdb, not(loom)))]
        if let Some(dbg) = self.debug_session.as_ref() {
            dbg.mark_dropped();
        }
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
