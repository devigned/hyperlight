// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The Hyperlight Authors.

//! Multi-vCPU Apple Silicon HVF boot and call engine over dedicated per-vCPU owner threads.

use std::sync::Arc;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use hyperlight_common::flatbuffer_wrappers::function_call::FunctionCall;
use hyperlight_common::flatbuffer_wrappers::function_types::FunctionCallResult;
use hyperlight_common::layout::{
    SCRATCH_TOP_EXN_STACK_OFFSET, SCRATCH_TOP_GVA, VcpuIpiControl, scratch_base_gpa,
};
use hyperlight_common::outb::VmAction;

use super::super::{
    HvfCpu, MemorySpace, TimeoutableError, bindings, host_cntfrq_hz, host_mach_absolute_time,
};
use super::image::{ApStart, Image, Initrd, Privatization, SealedHvfSmpInitrd};
use super::{HvfKicks, Partition, TargetGuard, VcpuExitStats};
use crate::hypervisor::InterruptHandle;
use crate::hypervisor::epoch::{
    ApPool, ApPoolHandle, ApRunOutcome, DeadlineWatchdog, Epoch, EpochKicker, IpiPacer, IpiPrep,
    ParkExit, SmpEpochWaker, SmpInterrupt, SmpWakeHandle, SmpWakeSlot, WatchdogArmGuard, Worker,
};
#[cfg(gdb)]
use crate::hypervisor::gdb::VcpuStopReason;
#[cfg(all(gdb, not(loom)))]
use crate::hypervisor::gdb::smp::{
    SmpDebugMemOps, SmpDebugSession, SmpDebugVcpuOps, VcpuDebugSnapshot,
};
#[cfg(any(crashdump, all(gdb, not(loom))))]
use crate::hypervisor::regs::CommonFpu;
use crate::hypervisor::regs::{CommonRegisters, CommonSpecialRegisters};
use crate::hypervisor::virtual_machine::VmExit;
#[cfg(any(crashdump, all(gdb, not(loom))))]
use crate::mem::shared_mem::SharedMemory;
use crate::mem::shared_mem::{ExclusiveSharedMemory, FrozenScratch, HostSharedMemory};
use crate::mem::virtq::{G2hConsumer, H2gConsumer, VirtqSnapshot, bind_smp_queues};
#[allow(deprecated)]
use crate::sandbox::SandboxConfiguration;
use crate::sandbox::host_funcs::FunctionRegistry;
use crate::sandbox::snapshot::paused::{
    ContinuationTag, FrozenContinuation, HVF_CPSR_SS, HVF_MDSCR_FORBIDDEN, KvmSmpExitStats,
    MT_PAUSED_MACHINE_CONFIG_V1, MT_PAUSED_MACHINE_IMAGE_V1, MT_PAUSED_MACHINE_SCRATCH_V1,
    PAUSED_MACHINE_FORMAT_VERSION, PausedBackendKind, PausedBackendState, PausedHvfVcpuState,
    PausedMachine, PausedMachineConfig, PausedMachineInner, StoppedMoveGuestProfile,
    verify_no_open_external_resources,
};
use crate::{Result, new_error};

#[cfg(all(test, not(loom)))]
mod paused_e2e;

/// `EL1h` (`SPSel = 1`) with `D | A | I | F` masked (`0b1111 << 6 | 0b0101`).
const PSTATE_EL1H_MASKED: u64 = 0x3c5;

enum Action {
    Continue,
    #[cfg(gdb)]
    Debug(VcpuStopReason),
    Halt(CommonRegisters),
    Start(usize, [u64; 8]),
    Park(Option<Instant>),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ApContinuation {
    RunningOrInterrupted,
    Parked { deadline: Option<Instant> },
}

#[derive(Clone, Copy, Debug)]
struct ApState {
    start: ApStart,
    generation: u64,
    continuation: ApContinuation,
    last_continuation: Option<FrozenContinuation>,
}

#[cfg(crashdump)]
#[derive(Clone)]
struct CachedVcpuState {
    regs: CommonRegisters,
    sregs: CommonSpecialRegisters,
    fpu: CommonFpu,
}

struct VcpuSlot {
    ipi_controls: Box<[HostSharedMemory]>,
    queue: G2hConsumer,
    g2h_bufs: crate::sandbox::dispatch::G2hBuffers,
    ap: Option<ApState>,
    stats: VcpuExitStats,
    #[cfg(crashdump)]
    cached_state: Option<CachedVcpuState>,
}

struct ApOwnerLocal {
    cpu: HvfCpu,
    root_pt_gpa: u64,
    applied_generation: u64,
}

type ApWorkerPool = ApPool<VcpuSlot, Arc<EpochContext>, ApContinuation, ApOwnerLocal>;
type ApWorkerPoolHandle = ApPoolHandle<VcpuSlot, Arc<EpochContext>, ApContinuation, ApOwnerLocal>;

#[cfg(all(gdb, not(loom)))]
struct HvfDebugMem {
    bases: Box<[usize]>,
    scratch_span: (usize, usize),
    initrd_span: Option<(u64, usize, usize)>,
}

struct EpochContext {
    image: Arc<Image>,
    space: Arc<MemorySpace>,
    epoch: Arc<Epoch>,
    wake_slot: Arc<SmpWakeSlot>,
    user_scratch: parking_lot::Mutex<HostSharedMemory>,
    kicks: Arc<HvfKicks>,
    ipi_controls: Box<[parking_lot::Mutex<HostSharedMemory>]>,
    ipi_pacers: Arc<[parking_lot::Mutex<IpiPacer>]>,
    pool: ApWorkerPoolHandle,
    registry: Arc<FunctionRegistry>,
    startup: bool,
    online: AtomicU8,
    deadline: Instant,
    #[cfg(all(gdb, not(loom)))]
    debug: Option<(Arc<SmpDebugSession>, HvfDebugMem)>,
    #[cfg(test)]
    #[cfg_attr(loom, allow(dead_code))]
    wait_for_park: bool,
}

impl SmpEpochWaker for EpochContext {
    fn epoch(&self) -> &Arc<Epoch> {
        &self.epoch
    }

    fn is_vcpu_online(&self, vcpu_id: usize) -> bool {
        let count = self.image.layout.get_transport_arena().num_vcpus();
        vcpu_id < count && (self.online.load(Ordering::Acquire) & (1 << vcpu_id)) != 0
    }

    fn deliver_external_pv_irq(&self, vcpu_id: usize, vector: u8) -> Result<()> {
        if vector == VcpuIpiControl::WAKE_VECTOR
            && let Some(activated) = self.epoch.try_wake_parked_only(vcpu_id)?
        {
            if let Some(worker) = activated {
                self.pool.activate_dormant(vcpu_id, worker);
            }
            return Ok(());
        }
        let (word_off, bit_mask) = VcpuIpiControl::pv_irq_slot(vector)
            .ok_or_else(|| new_error!("invalid HVF PV IRQ vector {vector}"))?;
        let dest_off = ipi_ctl_scratch_offset(&self.image.layout, vcpu_id)?;
        match self.epoch.prepare_ipi(vcpu_id, vector)? {
            IpiPrep::Coalesced(activated) => {
                self.ipi_controls[vcpu_id]
                    .lock()
                    .fetch_or_atomic::<AtomicU64>(
                        dest_off + word_off,
                        bit_mask,
                        Ordering::SeqCst,
                    )?;
                if let Some(worker) = activated {
                    self.pool.activate_dormant(vcpu_id, worker);
                }
            }
            IpiPrep::Send { pre_gen } => {
                self.ipi_controls[vcpu_id]
                    .lock()
                    .fetch_or_atomic::<AtomicU64>(
                        dest_off + word_off,
                        bit_mask,
                        Ordering::SeqCst,
                    )?;
                if let Some(worker) = self
                    .epoch
                    .wake_or_activate(vcpu_id, Some((vector, pre_gen)))?
                {
                    self.pool.activate_dormant(vcpu_id, worker);
                } else {
                    self.kicks.kick_one(vcpu_id)?;
                }
            }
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

impl EpochContext {
    fn fence_all_non_kill(&self) {
        self.wake_slot.clear();
        self.kicks.fence_non_kill();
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
impl SmpDebugVcpuOps for HvfCpu {
    fn read_state(&mut self) -> Result<(CommonRegisters, CommonFpu, u64)> {
        let regs = self
            .get_vcpu_regs()
            .map_err(|e| new_error!("read HVF vCPU regs for GDB: {e}"))?;
        let fpu = self
            .get_vcpu_fpregs()
            .map_err(|e| new_error!("read HVF vCPU FPU for GDB: {e}"))?;
        let sregs = self
            .get_vcpu_sregs()
            .map_err(|e| new_error!("read HVF vCPU sregs for GDB: {e}"))?;
        Ok((regs, fpu, sregs.ttbr0_el1 & 0x0000_ffff_ffff_f000))
    }

    fn write_state(&mut self, regs: &CommonRegisters, fpu: &CommonFpu) -> Result<()> {
        self.set_vcpu_regs(regs)
            .map_err(|e| new_error!("write HVF vCPU regs for GDB: {e}"))?;
        self.set_vcpu_fpregs(fpu)
            .map_err(|e| new_error!("write HVF vCPU FPU for GDB: {e}"))
    }

    fn apply_debug(
        &mut self,
        enabled: bool,
        single_step: bool,
        hw_breakpoints: &[Option<u64>; 4],
    ) -> Result<()> {
        self.apply_debug_state(&super::super::HvfDebugState {
            enabled,
            single_step,
            hw_breakpoints: *hw_breakpoints,
        })
        .map_err(|e| new_error!("apply HVF vCPU debug state: {e}"))
    }
}

struct BspJob {
    slot: VcpuSlot,
    ctx: Arc<EpochContext>,
    worker: Worker<'static, ()>,
    start_blocks: Option<HostSharedMemory>,
    entry_regs: Option<(CommonRegisters, Option<u64>)>,
}

enum BspOwnerState {
    Idle,
    Busy,
    Running(Box<BspJob>),
    Inspect(Box<dyn FnOnce(&mut HvfCpu) + Send>),
    Finished(Box<(VcpuSlot, ApRunOutcome<CommonRegisters>)>),
    Shutdown,
}

struct BspOwnerShared {
    state: parking_lot::Mutex<BspOwnerState>,
    cv: parking_lot::Condvar,
}

/// Dedicated persistent owner thread for BSP `0`'s thread-bound [`HvfCpu`].
struct BspOwner {
    shared: Arc<BspOwnerShared>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl BspOwner {
    fn new(root_pt_gpa: u64) -> Result<(Self, bindings::hv_vcpu_t, u64)> {
        let shared = Arc::new(BspOwnerShared {
            state: parking_lot::Mutex::new(BspOwnerState::Idle),
            cv: parking_lot::Condvar::new(),
        });
        let loop_shared = shared.clone();
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        let handle = std::thread::Builder::new()
            .name("hl-hvf-bsp-0".into())
            .spawn(move || match init_owner_cpu(0, root_pt_gpa, None) {
                Ok((cpu, vtimer_offset)) => {
                    let hv_id = cpu.id;
                    if tx.send(Ok((hv_id, vtimer_offset))).is_ok() {
                        bsp_owner_loop(loop_shared, cpu);
                    }
                }
                Err(e) => {
                    let _ = tx.send(Err(e));
                }
            })
            .map_err(|e| new_error!("spawn HVF BSP owner thread: {e}"))?;
        let owner = Self {
            shared,
            thread: Some(handle),
        };
        let (hv_id, vtimer_offset) = rx
            .recv()
            .map_err(|_| new_error!("HVF BSP owner thread exited during startup"))??;
        Ok((owner, hv_id, vtimer_offset))
    }

    fn run_epoch(
        &self,
        slot: VcpuSlot,
        ctx: Arc<EpochContext>,
        worker: Worker<'static, ()>,
        start_blocks: Option<HostSharedMemory>,
        entry_regs: Option<(CommonRegisters, Option<u64>)>,
    ) -> Result<(VcpuSlot, ApRunOutcome<CommonRegisters>)> {
        {
            let mut state = self.shared.state.lock();
            if !matches!(*state, BspOwnerState::Idle) {
                return Err(new_error!("HVF BSP owner thread is not idle"));
            }
            *state = BspOwnerState::Running(Box::new(BspJob {
                slot,
                ctx,
                worker,
                start_blocks,
                entry_regs,
            }));
            self.shared.cv.notify_one();
        }
        let mut state = self.shared.state.lock();
        loop {
            match &*state {
                BspOwnerState::Finished(_) => {
                    let BspOwnerState::Finished(res) =
                        std::mem::replace(&mut *state, BspOwnerState::Idle)
                    else {
                        unreachable!()
                    };
                    return Ok(*res);
                }
                BspOwnerState::Shutdown => {
                    return Err(new_error!("HVF BSP owner thread shut down"));
                }
                _ => self.shared.cv.wait(&mut state),
            }
        }
    }

    /// Execute `f` synchronously on `"hl-hvf-bsp-0"` while `BspOwner` is stopped (`Idle`).
    fn with_cpu<R: Send + 'static>(
        &self,
        f: impl FnOnce(&mut HvfCpu) -> Result<R> + Send + 'static,
    ) -> Result<R> {
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        {
            let mut state = self.shared.state.lock();
            if !matches!(*state, BspOwnerState::Idle) {
                return Err(new_error!("HVF BSP owner thread is not idle"));
            }
            *state = BspOwnerState::Inspect(Box::new(move |cpu| {
                let _ = tx.send(f(cpu));
            }));
            self.shared.cv.notify_one();
        }
        let out = rx
            .recv()
            .map_err(|_| new_error!("HVF BSP owner thread exited during inspection"));
        {
            let mut state = self.shared.state.lock();
            self.shared.cv.wait_while(&mut state, |s| {
                !matches!(s, BspOwnerState::Idle | BspOwnerState::Shutdown)
            });
        }
        out?
    }
}

impl Drop for BspOwner {
    fn drop(&mut self) {
        {
            let mut state = self.shared.state.lock();
            *state = BspOwnerState::Shutdown;
            self.shared.cv.notify_all();
        }
        if let Some(handle) = self.thread.take() {
            let _ = handle.join();
        }
    }
}

fn init_owner_cpu(
    id: u8,
    root_pt_gpa: u64,
    shared_vtimer_offset: Option<u64>,
) -> Result<(HvfCpu, u64)> {
    super::super::set_vcpu_thread_interactive_qos();
    let mut cpu =
        HvfCpu::new_unconditional().map_err(|e| new_error!("create HVF vCPU {id}: {e}"))?;
    let vtimer_offset = match shared_vtimer_offset {
        Some(offset) => {
            cpu.set_vtimer_offset(offset)
                .map_err(|e| new_error!("set HVF vCPU {id} vtimer_offset: {e}"))?;
            offset
        }
        None => cpu
            .get_vtimer_offset()
            .map_err(|e| new_error!("read HVF vCPU {id} vtimer_offset: {e}"))?,
    };
    let mut sregs = CommonSpecialRegisters::defaults(root_pt_gpa);
    sregs.tpidrro_el0 = u64::from(id);
    cpu.set_vcpu_sregs(&sregs)
        .map_err(|e| new_error!("init HVF vCPU {id} sregs: {e}"))?;
    cpu.set_vcpu_regs(&CommonRegisters {
        pstate: PSTATE_EL1H_MASKED,
        ..Default::default()
    })
    .map_err(|e| new_error!("init HVF vCPU {id} regs: {e}"))?;
    Ok((cpu, vtimer_offset))
}

fn bsp_owner_loop(shared: Arc<BspOwnerShared>, mut cpu: HvfCpu) {
    loop {
        enum BspWork {
            Epoch(Box<BspJob>),
            Inspect(Box<dyn FnOnce(&mut HvfCpu) + Send>),
        }
        let work = {
            let mut state = shared.state.lock();
            loop {
                match &*state {
                    BspOwnerState::Shutdown => return,
                    BspOwnerState::Running(_) => {
                        let BspOwnerState::Running(job) =
                            std::mem::replace(&mut *state, BspOwnerState::Busy)
                        else {
                            unreachable!()
                        };
                        break BspWork::Epoch(job);
                    }
                    BspOwnerState::Inspect(_) => {
                        let BspOwnerState::Inspect(cb) =
                            std::mem::replace(&mut *state, BspOwnerState::Busy)
                        else {
                            unreachable!()
                        };
                        break BspWork::Inspect(cb);
                    }
                    _ => shared.cv.wait(&mut state),
                }
            }
        };
        let job = match work {
            BspWork::Inspect(cb) => {
                cb(&mut cpu);
                let mut state = shared.state.lock();
                if !matches!(*state, BspOwnerState::Shutdown) {
                    *state = BspOwnerState::Idle;
                }
                shared.cv.notify_all();
                continue;
            }
            BspWork::Epoch(job) => *job,
        };
        let BspJob {
            mut slot,
            ctx,
            worker,
            start_blocks,
            entry_regs,
        } = job;
        #[cfg(not(loom))]
        let outcome = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            if let Some((regs, sp_el0)) = entry_regs {
                if let Some(sp0) = sp_el0 {
                    cpu.hv_vcpu_set_sys_reg(bindings::hv_sys_reg_t::HV_SYS_REG_SP_EL0, sp0)
                        .map_err(|e| new_error!("set BSP SP_EL0: {e}"))?;
                }
                cpu.hv_vcpu_set_sys_reg(bindings::hv_sys_reg_t::HV_SYS_REG_SP_EL1, regs.sp)
                    .map_err(|e| new_error!("set BSP SP_EL1: {e}"))?;
                cpu.hv_vcpu_set_sys_reg(bindings::hv_sys_reg_t::HV_SYS_REG_TPIDRRO_EL0, 0)
                    .map_err(|e| new_error!("set BSP TPIDRRO_EL0: {e}"))?;
                cpu.set_vcpu_regs(&regs)
                    .map_err(|e| new_error!("set BSP regs: {e}"))?;
            }
            let worker_with_queue = worker.with_lease((&mut slot.queue, &mut slot.g2h_bufs));
            ctx.run_bsp(
                &mut cpu,
                &slot.ipi_controls,
                start_blocks.as_ref(),
                worker_with_queue,
                &mut slot.stats,
            )
        })) {
            Ok(res) => ApRunOutcome::Completed(res),
            Err(payload) => ApRunOutcome::Panicked(payload),
        };
        #[cfg(loom)]
        let outcome = ApRunOutcome::Completed((|| {
            if let Some((regs, sp_el0)) = entry_regs {
                if let Some(sp0) = sp_el0 {
                    cpu.hv_vcpu_set_sys_reg(bindings::hv_sys_reg_t::HV_SYS_REG_SP_EL0, sp0)
                        .map_err(|e| new_error!("set BSP SP_EL0: {e}"))?;
                }
                cpu.hv_vcpu_set_sys_reg(bindings::hv_sys_reg_t::HV_SYS_REG_SP_EL1, regs.sp)
                    .map_err(|e| new_error!("set BSP SP_EL1: {e}"))?;
                cpu.hv_vcpu_set_sys_reg(bindings::hv_sys_reg_t::HV_SYS_REG_TPIDRRO_EL0, 0)
                    .map_err(|e| new_error!("set BSP TPIDRRO_EL0: {e}"))?;
                cpu.set_vcpu_regs(&regs)
                    .map_err(|e| new_error!("set BSP regs: {e}"))?;
            }
            let worker_with_queue = worker.with_lease((&mut slot.queue, &mut slot.g2h_bufs));
            ctx.run_bsp(
                &mut cpu,
                &slot.ipi_controls,
                start_blocks.as_ref(),
                worker_with_queue,
                &mut slot.stats,
            )
        })());
        #[cfg(crashdump)]
        if let (Ok(regs), Ok(sregs), Ok(fpu)) = (
            cpu.get_vcpu_regs(),
            cpu.get_vcpu_sregs(),
            cpu.get_vcpu_fpregs(),
        ) {
            slot.cached_state = Some(CachedVcpuState { regs, sregs, fpu });
        }
        let mut state = shared.state.lock();
        let shutting_down = matches!(*state, BspOwnerState::Shutdown);
        if !shutting_down {
            *state = BspOwnerState::Finished(Box::new((slot, outcome)));
        }
        shared.cv.notify_all();
        if shutting_down {
            return;
        }
    }
}

struct CancelPeersOnFailure<'a> {
    epoch: &'a Epoch,
    kicks: &'a HvfKicks,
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

fn install_ap_cold_regs(cpu: &mut HvfCpu, id: u8, start: &ApStart, root_pt_gpa: u64) -> Result<()> {
    let mut sregs = CommonSpecialRegisters::defaults(root_pt_gpa);
    sregs.sp_el0 = start.stack;
    sregs.sp_el1 = start.stack;
    sregs.tpidr_el1 = start.percpu_base;
    sregs.tpidrro_el0 = u64::from(id);
    cpu.set_vcpu_sregs(&sregs)
        .map_err(|e| new_error!("set AP {id} cold sregs: {e}"))?;
    let mut regs = CommonRegisters {
        pc: start.entry,
        sp: start.stack,
        pstate: PSTATE_EL1H_MASKED,
        ..Default::default()
    };
    regs.x[0] = u64::from(id);
    regs.x[1] = start.argument;
    cpu.set_vcpu_regs(&regs)
        .map_err(|e| new_error!("set AP {id} cold regs: {e}"))
}

fn install_ap_warm_resume_regs(cpu: &mut HvfCpu, id: u8, start: &ApStart) -> Result<()> {
    cpu.hv_vcpu_set_sys_reg(bindings::hv_sys_reg_t::HV_SYS_REG_SP_EL0, start.stack)
        .map_err(|e| new_error!("set AP {id} warm SP_EL0: {e}"))?;
    cpu.hv_vcpu_set_sys_reg(bindings::hv_sys_reg_t::HV_SYS_REG_SP_EL1, start.stack)
        .map_err(|e| new_error!("set AP {id} warm SP_EL1: {e}"))?;
    cpu.hv_vcpu_set_sys_reg(
        bindings::hv_sys_reg_t::HV_SYS_REG_TPIDR_EL1,
        start.percpu_base,
    )
    .map_err(|e| new_error!("set AP {id} warm TPIDR_EL1: {e}"))?;
    cpu.hv_vcpu_set_sys_reg(
        bindings::hv_sys_reg_t::HV_SYS_REG_TPIDRRO_EL0,
        u64::from(id),
    )
    .map_err(|e| new_error!("set AP {id} warm TPIDRRO_EL0: {e}"))?;
    let mut regs = cpu
        .get_vcpu_regs()
        .map_err(|e| new_error!("read AP {id} parked regs: {e}"))?;
    regs.pc = start.resume;
    regs.sp = start.stack;
    regs.x[0] = u64::from(id);
    regs.x[1] = start.argument;
    regs.pstate = PSTATE_EL1H_MASKED;
    cpu.set_vcpu_regs(&regs)
        .map_err(|e| new_error!("set AP {id} warm regs: {e}"))
}

fn verify_hvf_park_hygiene(cpu: &HvfCpu) -> Result<()> {
    let cpsr = cpu
        .hv_vcpu_get_reg(bindings::hv_reg_t::HV_REG_CPSR)
        .map_err(|e| new_error!("read HVF CPSR for ParkVcpu hygiene: {e}"))?;
    let mdscr = cpu
        .hv_vcpu_get_sys_reg(bindings::hv_sys_reg_t::HV_SYS_REG_MDSCR_EL1)
        .map_err(|e| new_error!("read HVF MDSCR_EL1 for ParkVcpu hygiene: {e}"))?;
    if (cpsr & 0x1f) != 0x5
        || (cpsr & (1 << 7)) == 0
        || (cpsr & HVF_CPSR_SS) != 0
        || (mdscr & HVF_MDSCR_FORBIDDEN) != 0
    {
        return Err(crate::HyperlightError::InvalidPausedMachine {
            reason: "HVF ParkVcpu(112) requires EL1h with PSTATE.I masked and debug traps disabled",
        });
    }
    Ok(())
}

fn run_ap_worker(
    ap_id: u8,
    local: &mut ApOwnerLocal,
    slot: &mut VcpuSlot,
    ctx: Arc<EpochContext>,
    worker: Worker<'static, ()>,
) -> Result<ApContinuation> {
    let mut cancel_peers = CancelPeersOnFailure {
        epoch: &ctx.epoch,
        kicks: &ctx.kicks,
        active: true,
    };
    let result = (|| -> Result<(ApContinuation, FrozenContinuation)> {
        let ap = slot
            .ap
            .as_mut()
            .ok_or_else(|| new_error!("HVF AP {ap_id} not initialized"))?;
        let initial_park = if local.applied_generation != ap.generation {
            install_ap_cold_regs(&mut local.cpu, ap_id, &ap.start, local.root_pt_gpa)?;
            local.applied_generation = ap.generation;
            None
        } else if let ApContinuation::Parked { deadline } = ap.continuation {
            Some(deadline)
        } else {
            None
        };
        let worker_with_queue = worker.with_lease((&mut slot.queue, &mut slot.g2h_bufs));
        ctx.run_ap(
            ap_id,
            &mut local.cpu,
            &slot.ipi_controls,
            worker_with_queue,
            &ap.start,
            initial_park,
            ap.last_continuation,
            &mut slot.stats,
        )
    })();
    match &result {
        Ok((cont, frozen)) => {
            if let Some(ap) = slot.ap.as_mut() {
                ap.continuation = *cont;
                ap.last_continuation = Some(*frozen);
                #[cfg(crashdump)]
                if let (Ok(mut regs), Ok(mut sregs), Ok(fpu)) = (
                    local.cpu.get_vcpu_regs(),
                    local.cpu.get_vcpu_sregs(),
                    local.cpu.get_vcpu_fpregs(),
                ) {
                    if matches!(cont, ApContinuation::Parked { .. }) {
                        regs.pc = ap.start.resume;
                        regs.sp = ap.start.stack;
                        regs.x[0] = u64::from(ap_id);
                        regs.x[1] = ap.start.argument;
                        regs.pstate = PSTATE_EL1H_MASKED;
                        sregs.sp_el0 = ap.start.stack;
                        sregs.sp_el1 = ap.start.stack;
                        sregs.tpidr_el1 = ap.start.percpu_base;
                        sregs.tpidrro_el0 = u64::from(ap_id);
                    }
                    slot.cached_state = Some(CachedVcpuState { regs, sregs, fpu });
                }
            }
            cancel_peers.active = false;
        }
        Err(crate::HyperlightError::ExecutionCanceledByHost()) => {
            #[cfg(crashdump)]
            if let (Ok(regs), Ok(sregs), Ok(fpu)) = (
                local.cpu.get_vcpu_regs(),
                local.cpu.get_vcpu_sregs(),
                local.cpu.get_vcpu_fpregs(),
            ) {
                slot.cached_state = Some(CachedVcpuState { regs, sregs, fpu });
            }
            cancel_peers.active = false;
        }
        Err(_) => {
            #[cfg(crashdump)]
            if let (Ok(regs), Ok(sregs), Ok(fpu)) = (
                local.cpu.get_vcpu_regs(),
                local.cpu.get_vcpu_sregs(),
                local.cpu.get_vcpu_fpregs(),
            ) {
                slot.cached_state = Some(CachedVcpuState { regs, sregs, fpu });
            }
        }
    }
    result.map(|(cont, _)| cont)
}

fn port_value(port: u16, bytes: &[u8]) -> Result<u32> {
    if ![
        VmAction::Wait as u16,
        VmAction::StartVcpu as u16,
        VmAction::SendIpi as u16,
        VmAction::ParkVcpu as u16,
    ]
    .contains(&port)
    {
        return Err(new_error!("unknown SMP port {port}"));
    }
    if bytes.len() < 4 {
        return Err(new_error!("SMP port {port} requires at least 4 bytes"));
    }
    let mut raw = [0u8; 4];
    raw.copy_from_slice(&bytes[..4]);
    Ok(u32::from_le_bytes(raw))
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
fn build_parked_ap_snapshot(
    cpu: &mut HvfCpu,
    id: u8,
    start: &ApStart,
    default_root_pt: u64,
) -> VcpuDebugSnapshot {
    let mut regs = cpu.get_vcpu_regs().unwrap_or_default();
    regs.pc = start.resume;
    regs.sp = start.stack;
    regs.x[0] = u64::from(id);
    regs.x[1] = start.argument;
    regs.pstate = PSTATE_EL1H_MASKED;
    let fpu = cpu.get_vcpu_fpregs().unwrap_or_default();
    let root_pt = cpu
        .get_vcpu_sregs()
        .map(|s| s.ttbr0_el1 & 0x0000_ffff_ffff_f000)
        .unwrap_or(0);
    VcpuDebugSnapshot {
        regs,
        fpu,
        root_pt: if root_pt != 0 {
            root_pt
        } else {
            default_root_pt
        },
    }
}

fn ipi_ctl_scratch_offset(
    layout: &crate::mem::layout::SandboxMemoryLayout,
    id: usize,
) -> Result<usize> {
    let base = scratch_base_gpa(layout.get_scratch_size());
    let addr = layout
        .get_transport_arena()
        .ipi_control_addr(id)
        .ok_or_else(|| new_error!("missing IPI control block for vCPU {id}"))?;
    usize::try_from(addr - base).map_err(Into::into)
}

fn has_pv_irq_pending(ctl: &HostSharedMemory, ctl_offset: usize) -> Result<bool> {
    for word_off in VcpuIpiControl::PV_IRQ_WORD_OFFSETS {
        if ctl.load_atomic::<AtomicU64>(ctl_offset + word_off, Ordering::SeqCst)? != 0 {
            return Ok(true);
        }
    }
    Ok(false)
}

fn clear_wake_pv_irq_bit(ctl: &HostSharedMemory, ctl_offset: usize) -> Result<()> {
    let (word_off, bit_mask) = const {
        match VcpuIpiControl::pv_irq_slot(VcpuIpiControl::WAKE_VECTOR) {
            Some(pair) => pair,
            None => unreachable!(),
        }
    };
    let _ =
        ctl.fetch_and_atomic::<AtomicU64>(ctl_offset + word_off, !bit_mask, Ordering::SeqCst)?;
    Ok(())
}

impl EpochContext {
    #[allow(clippy::too_many_arguments)]
    fn step_one(
        &self,
        id: usize,
        cpu: &mut HvfCpu,
        ipi_controls: &[HostSharedMemory],
        start_blocks: Option<&HostSharedMemory>,
        worker: &mut Worker<'_, (&mut G2hConsumer, &mut crate::sandbox::dispatch::G2hBuffers)>,
        entered_guest: &mut bool,
        stats: &mut VcpuExitStats,
    ) -> Result<Action> {
        let layout = &self.image.layout;
        let count = layout.get_transport_arena().num_vcpus();
        let ctl_off = ipi_ctl_scratch_offset(layout, id)?;
        let self_ctl = &ipi_controls[id];

        #[cfg(all(gdb, not(loom)))]
        let armed_dbg = if let Some((dbg, _)) = self.debug.as_ref()
            && (dbg.is_enabled() || dbg.has_dirty_regs(id))
        {
            dbg.before_vcpu_enter(id, cpu, &self.epoch, self, &*self.kicks)?
                .map(
                    |(single_step, hw_breakpoints)| super::super::HvfDebugState {
                        enabled: true,
                        single_step,
                        hw_breakpoints,
                    },
                )
        } else {
            None
        };

        worker.cycle(
            || -> Result<(VmExit, Option<CommonRegisters>)> {
                self_ctl.with_partition_run(|| -> Result<(VmExit, Option<CommonRegisters>)> {
                    let _target = TargetGuard::arm(&self.kicks, id, cpu.id);
                    let space_guard = loop {
                        if self.epoch.is_closed() {
                            return Ok((VmExit::Cancelled(), None));
                        }
                        match self.space.install_in_cpu(cpu) {
                            Ok(guard) => break guard,
                            Err(TimeoutableError::Timeout) => continue,
                            Err(TimeoutableError::Error(e)) => {
                                return Err(new_error!("install HVF SMP memory space: {e}"));
                            }
                        }
                    };
                    if self.epoch.is_closed() {
                        return Ok((VmExit::Cancelled(), None));
                    }
                    #[cfg(all(gdb, not(loom)))]
                    if let Some((dbg, _)) = self.debug.as_ref()
                        && dbg.should_yield_to_barrier(id)
                    {
                        return Ok((VmExit::Retry(), None));
                    }
                    #[cfg(all(gdb, not(loom)))]
                    {
                        let state = armed_dbg.unwrap_or_default();
                        cpu.apply_debug_state(&state)
                            .map_err(|e| new_error!("apply HVF vCPU {id} debug state: {e}"))?;
                    }
                    let irq_pending = has_pv_irq_pending(self_ctl, ctl_off)?;
                    cpu.set_pending_irq(irq_pending)
                        .map_err(|e| new_error!("set HVF vCPU {id} pending IRQ: {e}"))?;
                    *entered_guest = true;
                    let exit = cpu.run().map_err(|e| new_error!("HVF vCPU {id} run: {e}"));
                    drop(space_guard);
                    let exit = exit?;
                    let halt_regs = if matches!(exit, VmExit::Halt()) && id == 0 {
                        Some(
                            cpu.get_vcpu_regs()
                                .map_err(|e| new_error!("read BSP halt regs: {e}"))?,
                        )
                    } else {
                        None
                    };
                    Ok((exit, halt_regs))
                })?
            },
            |run_res, (queue, g2h_bufs)| -> Result<Action> {
                let (exit, halt_regs) = run_res?;
                stats.vm_exits += 1;
                match exit {
                    VmExit::Retry() => Ok(Action::Continue),
                    VmExit::Cancelled() => {
                        if self.kicks.consume_kick(id) {
                            stats.kick_eintr_exits += 1;
                        }
                        if self.epoch.is_closed() {
                            return Err(crate::HyperlightError::ExecutionCanceledByHost());
                        }
                        Ok(Action::Continue)
                    }
                    VmExit::Halt() => {
                        stats.halt_exits += 1;
                        if id != 0 {
                            return Err(new_error!("HVF SMP AP {id} executed Halt"));
                        }
                        let regs = halt_regs.ok_or_else(|| new_error!("missing BSP halt regs"))?;
                        if !self.startup && (regs.x[0] as u32) != 0 {
                            return Err(new_error!(
                                "HVF SMP BSP halted with non-zero status {:#x}",
                                regs.x[0]
                            ));
                        }
                        Ok(Action::Halt(regs))
                    }
                    VmExit::IoOut(port, bytes) => {
                        let value = port_value(port, &bytes)?;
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
                                    self.epoch.enter_window_copy().map_err(|e| match e {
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
                                other => new_error!("HVF SMP G2H: {other}"),
                            })?;
                            return Ok(Action::Continue);
                        }
                        if port == VmAction::StartVcpu as u16
                            && id == 0
                            && self.startup
                            && value > 0
                            && (value as usize) < count
                        {
                            stats.start_vcpu_exits += 1;
                            let target = value as usize;
                            let start_blocks = start_blocks
                                .ok_or_else(|| new_error!("missing BSP start-block window"))?;
                            let start_off = usize::try_from(
                                layout
                                    .get_transport_arena()
                                    .start_block_addr(target)
                                    .ok_or_else(|| new_error!("missing start block {target}"))?
                                    - scratch_base_gpa(layout.get_scratch_size()),
                            )?;
                            let _guard = self.epoch.enter_window_copy()?;
                            let block: [u64; 8] = start_blocks.read(start_off)?;
                            return Ok(Action::Start(target, block));
                        }
                        if port == VmAction::SendIpi as u16 && (value >> 24) == 0 {
                            stats.send_ipi_exits += 1;
                            let target = (value & 0xffff) as usize;
                            let vec = (value >> 16) as u8;
                            let Some((word_off, bit_mask)) = VcpuIpiControl::pv_irq_slot(vec)
                            else {
                                return Err(new_error!("invalid HVF SMP IPI vector {vec}"));
                            };
                            if target == 0xffff {
                                let raw_mask = {
                                    let _guard = self.epoch.enter_window_copy()?;
                                    self_ctl.read::<u64>(ctl_off)?
                                };
                                let mask =
                                    raw_mask & u64::from(self.online.load(Ordering::Acquire));
                                for dest in (0..count).filter(|i| mask & (1 << i) != 0) {
                                    self.deliver_pv_ipi(
                                        id,
                                        dest,
                                        vec,
                                        word_off,
                                        bit_mask,
                                        &ipi_controls[dest],
                                        stats,
                                    )?;
                                }
                                return Ok(Action::Continue);
                            }
                            if target < count {
                                if self.online.load(Ordering::Acquire) & (1 << target) == 0 {
                                    return Err(new_error!("HVF IPI to offline vCPU {target}"));
                                }
                                self.deliver_pv_ipi(
                                    id,
                                    target,
                                    vec,
                                    word_off,
                                    bit_mask,
                                    &ipi_controls[target],
                                    stats,
                                )?;
                                return Ok(Action::Continue);
                            }
                        }
                        if port == VmAction::ParkVcpu as u16 && value == 0 {
                            stats.park_vcpu_exits += 1;
                            let ns = {
                                let _guard = self.epoch.enter_window_copy()?;
                                self_ctl.read::<u64>(ctl_off + 16)?
                            };
                            let wake_at = (ns != 0)
                                .then(|| Instant::now().checked_add(Duration::from_nanos(ns)))
                                .flatten();
                            return Ok(Action::Park(wake_at));
                        }
                        Err(new_error!(
                            "invalid HVF SMP port {port} value {value:#x} on vCPU {id}"
                        ))
                    }
                    VmExit::MmioRead(addr) => Err(new_error!(
                        "unexpected HVF SMP MMIO read at {addr:#x} on vCPU {id}"
                    )),
                    VmExit::MmioWrite(addr) => Err(new_error!(
                        "unexpected HVF SMP MMIO write at {addr:#x} on vCPU {id}"
                    )),
                    VmExit::Unknown(reason) => {
                        Err(new_error!("unexpected HVF SMP exit on vCPU {id}: {reason}"))
                    }
                    #[cfg(gdb)]
                    VmExit::Debug { reason } => Ok(Action::Debug(reason)),
                }
            },
        )?
    }

    #[allow(clippy::too_many_arguments)]
    fn deliver_pv_ipi(
        &self,
        caller: usize,
        dest: usize,
        vec: u8,
        word_off: usize,
        bit_mask: u64,
        dest_ctl: &HostSharedMemory,
        stats: &mut VcpuExitStats,
    ) -> Result<()> {
        if self.epoch.is_closed() && !self.epoch.is_finishing_or_settled() {
            return Err(crate::HyperlightError::ExecutionCanceledByHost());
        }
        let now = Instant::now();
        if now >= self.deadline {
            return Err(new_error!("HVF SMP guest execution timed out"));
        }
        let wait_until = self.ipi_pacers[dest]
            .lock()
            .acquire(now, self.deadline)
            .map_err(|_| new_error!("HVF SMP guest execution timed out"))?;
        if let Some(due) = wait_until {
            self.epoch.pace_until(due)?;
        }

        // When `WAKE_VECTOR` (`0xf3`) targets a vCPU currently parked in
        // `wait_parked` (`parked_mask`) or staged dormant (`dormant_mask`), unpark via
        // `state.wakes` + `parkers[dest]` without setting a sticky `vIRQ` bit in
        // `ipi_ctl[dest]` that would force an immediate EL1 IRQ + `hvc #0x484d` EOI exit.
        if vec == VcpuIpiControl::WAKE_VECTOR
            && let Some(activated) = self.epoch.try_wake_parked_only(dest)?
        {
            stats.coalesced_ipis += 1;
            if let Some(worker) = activated {
                self.pool.activate_dormant(dest, worker);
            }
            return Ok(());
        }

        let dest_off = ipi_ctl_scratch_offset(&self.image.layout, dest)?;
        match self.epoch.prepare_ipi(dest, vec)? {
            IpiPrep::Coalesced(activated) => {
                // Ensure the pending bit is visible in guest memory even when coalesced.
                let _guard = self.epoch.enter_window_copy()?;
                dest_ctl.fetch_or_atomic::<AtomicU64>(
                    dest_off + word_off,
                    bit_mask,
                    Ordering::SeqCst,
                )?;
                drop(_guard);
                stats.coalesced_ipis += 1;
                if let Some(worker) = activated {
                    self.pool.activate_dormant(dest, worker);
                }
            }
            IpiPrep::Send { pre_gen } => {
                let prev = {
                    let _guard = self.epoch.enter_window_copy()?;
                    dest_ctl.fetch_or_atomic::<AtomicU64>(
                        dest_off + word_off,
                        bit_mask,
                        Ordering::SeqCst,
                    )?
                };
                if prev & bit_mask != 0 {
                    stats.coalesced_ipis += 1;
                } else {
                    stats.signal_msis += 1;
                }
                if let Some(worker) = self.epoch.wake_or_activate(dest, Some((vec, pre_gen)))? {
                    self.pool.activate_dormant(dest, worker);
                } else if caller != dest {
                    self.kicks.kick_one(dest)?;
                }
            }
        }
        Ok(())
    }

    fn run_bsp(
        &self,
        cpu: &mut HvfCpu,
        ipi_controls: &[HostSharedMemory],
        start_blocks: Option<&HostSharedMemory>,
        mut worker: Worker<'_, (&mut G2hConsumer, &mut crate::sandbox::dispatch::G2hBuffers)>,
        stats: &mut VcpuExitStats,
    ) -> Result<CommonRegisters> {
        let abort_guard = self.epoch.arm_abort_guard();
        #[cfg(all(gdb, not(loom)))]
        let _dbg_guard = DebugLoopGuard::enter(self.debug.as_ref().map(|(d, _)| &**d), 0);
        loop {
            let mut entered_bsp = false;
            let step_res = self.step_one(
                0,
                cpu,
                ipi_controls,
                start_blocks,
                &mut worker,
                &mut entered_bsp,
                stats,
            );
            match step_res {
                Ok(Action::Continue) => {}
                #[cfg(gdb)]
                Ok(Action::Debug(reason)) =>
                {
                    #[cfg(not(loom))]
                    if let Some((dbg, _)) = self.debug.as_ref() {
                        dbg.on_debug_exit(0, reason, &*self.kicks);
                    }
                }
                Ok(Action::Halt(regs)) => {
                    #[cfg(all(test, not(loom)))]
                    if self.wait_for_park {
                        self.epoch.wait_for_parked_aps(
                            self.online.load(Ordering::Acquire) & !1,
                            self.deadline,
                        )?;
                    }
                    self.epoch.finish_runs(
                        self.deadline.max(Instant::now() + Duration::from_secs(2)),
                        |m| self.kicks.send_raw(m),
                    )?;
                    #[cfg(all(gdb, not(loom)))]
                    if let Some((dbg, _)) = self.debug.as_ref() {
                        dbg.release_all_for_epoch_end();
                    }
                    let settled = worker.settle_effects(|| self.fence_all_non_kill())?;
                    let _ = settled.mark_stopped()?;
                    abort_guard.disarm();
                    return Ok(regs);
                }
                Ok(Action::Start(target, block)) => {
                    let start = self.image.ap_start_state(target as u8, block)?;
                    #[cfg(all(gdb, not(loom)))]
                    if let Some((dbg, _)) = self.debug.as_ref() {
                        let mut regs = CommonRegisters {
                            pc: start.entry,
                            sp: start.stack,
                            pstate: PSTATE_EL1H_MASKED,
                            ..Default::default()
                        };
                        regs.x[0] = target as u64;
                        regs.x[1] = start.argument;
                        dbg.record_ap_initialized(
                            target,
                            VcpuDebugSnapshot {
                                regs,
                                fpu: CommonFpu::default(),
                                root_pt: self.image.layout.get_pt_base_gpa(),
                            },
                        );
                    }
                    self.pool.start_offline_eager(
                        target,
                        |slot| slot.ap.is_none(),
                        |slot, ctx| {
                            let ap_worker = ctx.epoch.admit_arc(target, ())?;
                            slot.ap = Some(ApState {
                                start,
                                generation: 1,
                                continuation: ApContinuation::RunningOrInterrupted,
                                last_continuation: Some(FrozenContinuation::RunningOrInterrupted),
                            });
                            ctx.online.fetch_or(1 << target, Ordering::Release);
                            Ok(ap_worker)
                        },
                    )?;
                }
                Ok(Action::Park(park_deadline)) => {
                    #[cfg(all(gdb, not(loom)))]
                    let default_pt = self.image.layout.get_pt_base_gpa();
                    #[cfg(all(gdb, not(loom)))]
                    if let Some((dbg, _)) = self.debug.as_ref()
                        && dbg.is_enabled()
                    {
                        let (regs, fpu, rpt) = cpu.read_state().unwrap_or((
                            CommonRegisters::default(),
                            CommonFpu::default(),
                            default_pt,
                        ));
                        dbg.leave_for_park(
                            0,
                            VcpuDebugSnapshot {
                                regs,
                                fpu,
                                root_pt: if rpt != 0 { rpt } else { default_pt },
                            },
                        );
                    }
                    match worker.wait_parked(park_deadline)? {
                        ParkExit::Closed => {
                            return Err(crate::HyperlightError::ExecutionCanceledByHost());
                        }
                        exit @ (ParkExit::Woken | ParkExit::Deadline) => {
                            if self.epoch.is_closed() {
                                return Err(crate::HyperlightError::ExecutionCanceledByHost());
                            }
                            if exit == ParkExit::Woken {
                                let ctl_off = ipi_ctl_scratch_offset(&self.image.layout, 0)?;
                                let _guard = self.epoch.enter_window_copy()?;
                                clear_wake_pv_irq_bit(&ipi_controls[0], ctl_off)?;
                            }
                            #[cfg(all(gdb, not(loom)))]
                            if let Some((dbg, _)) = self.debug.as_ref()
                                && dbg.is_enabled()
                            {
                                dbg.reenter_from_park(0, cpu, &self.epoch, self, &*self.kicks)?;
                            }
                        }
                    }
                }
                Err(err) => {
                    #[cfg(all(gdb, not(loom)))]
                    if !matches!(err, crate::HyperlightError::ExecutionCanceledByHost())
                        && let Some((dbg, _)) = self.debug.as_ref()
                    {
                        dbg.on_crash(0, cpu, &self.epoch, self, &*self.kicks);
                        dbg.release_all_for_epoch_end();
                    }
                    return Err(err);
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run_ap(
        &self,
        id: u8,
        cpu: &mut HvfCpu,
        ipi_controls: &[HostSharedMemory],
        mut worker: Worker<'_, (&mut G2hConsumer, &mut crate::sandbox::dispatch::G2hBuffers)>,
        start: &ApStart,
        initial_park: Option<Option<Instant>>,
        prev_frozen: Option<FrozenContinuation>,
        stats: &mut VcpuExitStats,
    ) -> Result<(ApContinuation, FrozenContinuation)> {
        let abort_guard = self.epoch.arm_abort_guard();
        let id_idx = usize::from(id);
        let mut installed_without_entry =
            matches!(prev_frozen, Some(FrozenContinuation::ClaimedWakeInstalled));
        let non_park_outcome = |without_entry: bool| {
            (
                ApContinuation::RunningOrInterrupted,
                if without_entry {
                    FrozenContinuation::ClaimedWakeInstalled
                } else {
                    FrozenContinuation::RunningOrInterrupted
                },
            )
        };
        #[cfg(all(gdb, not(loom)))]
        let default_pt = self.image.layout.get_pt_base_gpa();
        #[cfg(all(gdb, not(loom)))]
        let _dbg_guard = DebugLoopGuard::enter(self.debug.as_ref().map(|(d, _)| &**d), id_idx);
        if let Some(park_deadline) = initial_park {
            #[cfg(all(gdb, not(loom)))]
            if let Some((dbg, _)) = self.debug.as_ref() {
                dbg.leave_for_park(id_idx, build_parked_ap_snapshot(cpu, id, start, default_pt));
            }
            match worker.wait_parked(park_deadline)? {
                ParkExit::Closed => {
                    let _ = worker
                        .settle_and_stop_or_cancel(abort_guard, || self.fence_all_non_kill())?;
                    return Ok((
                        ApContinuation::Parked {
                            deadline: park_deadline,
                        },
                        FrozenContinuation::RetiredParkUnclaimed {
                            deadline: park_deadline,
                        },
                    ));
                }
                exit @ (ParkExit::Woken | ParkExit::Deadline) => {
                    install_ap_warm_resume_regs(cpu, id, start)?;
                    installed_without_entry = true;
                    if exit == ParkExit::Woken {
                        let ctl_off = ipi_ctl_scratch_offset(&self.image.layout, id_idx)?;
                        if let Ok(_guard) = self.epoch.enter_window_copy() {
                            clear_wake_pv_irq_bit(&ipi_controls[id_idx], ctl_off)?;
                        }
                    }
                    if self.epoch.is_closed() {
                        let _ = worker
                            .settle_and_stop_or_cancel(abort_guard, || self.fence_all_non_kill())?;
                        return Ok(non_park_outcome(true));
                    }
                    #[cfg(all(gdb, not(loom)))]
                    if let Some((dbg, _)) = self.debug.as_ref()
                        && let Err(err) =
                            dbg.reenter_from_park(id_idx, cpu, &self.epoch, self, &*self.kicks)
                    {
                        if matches!(err, crate::HyperlightError::ExecutionCanceledByHost()) {
                            let _ = worker.settle_and_stop_or_cancel(abort_guard, || {
                                self.fence_all_non_kill()
                            })?;
                            return Ok(non_park_outcome(true));
                        }
                        return Err(err);
                    }
                }
            }
        }
        loop {
            let mut entered_guest = false;
            let step_res = self.step_one(
                id_idx,
                cpu,
                ipi_controls,
                None,
                &mut worker,
                &mut entered_guest,
                stats,
            );
            if entered_guest {
                installed_without_entry = false;
            }
            match step_res {
                Ok(Action::Continue) => {
                    if self.epoch.is_closed() {
                        let _ = worker
                            .settle_and_stop_or_cancel(abort_guard, || self.fence_all_non_kill())?;
                        return Ok(non_park_outcome(installed_without_entry));
                    }
                }
                #[cfg(gdb)]
                Ok(Action::Debug(reason)) =>
                {
                    #[cfg(not(loom))]
                    if let Some((dbg, _)) = self.debug.as_ref() {
                        dbg.on_debug_exit(id_idx, reason, &*self.kicks);
                        if self.epoch.is_closed() {
                            let _ = worker.settle_and_stop_or_cancel(abort_guard, || {
                                self.fence_all_non_kill()
                            })?;
                            return Ok(non_park_outcome(installed_without_entry));
                        }
                    }
                }
                Ok(Action::Park(park_deadline)) => {
                    #[cfg(all(gdb, not(loom)))]
                    let gdb_enabled = self.debug.as_ref().is_some_and(|(d, _)| d.is_enabled());
                    #[cfg(not(all(gdb, not(loom))))]
                    let gdb_enabled = false;
                    if !gdb_enabled {
                        verify_hvf_park_hygiene(cpu)?;
                    }
                    #[cfg(all(gdb, not(loom)))]
                    if let Some((dbg, _)) = self.debug.as_ref() {
                        dbg.leave_for_park(
                            id_idx,
                            build_parked_ap_snapshot(cpu, id, start, default_pt),
                        );
                    }
                    match worker.wait_parked(park_deadline)? {
                        ParkExit::Closed => {
                            let _ = worker.settle_and_stop_or_cancel(abort_guard, || {
                                self.fence_all_non_kill()
                            })?;
                            return Ok((
                                ApContinuation::Parked {
                                    deadline: park_deadline,
                                },
                                FrozenContinuation::RetiredParkUnclaimed {
                                    deadline: park_deadline,
                                },
                            ));
                        }
                        exit @ (ParkExit::Woken | ParkExit::Deadline) => {
                            install_ap_warm_resume_regs(cpu, id, start)?;
                            installed_without_entry = true;
                            if exit == ParkExit::Woken {
                                let ctl_off = ipi_ctl_scratch_offset(&self.image.layout, id_idx)?;
                                if let Ok(_guard) = self.epoch.enter_window_copy() {
                                    clear_wake_pv_irq_bit(&ipi_controls[id_idx], ctl_off)?;
                                }
                            }
                            if self.epoch.is_closed() {
                                let _ = worker.settle_and_stop_or_cancel(abort_guard, || {
                                    self.fence_all_non_kill()
                                })?;
                                return Ok(non_park_outcome(true));
                            }
                            #[cfg(all(gdb, not(loom)))]
                            if let Some((dbg, _)) = self.debug.as_ref()
                                && let Err(err) = dbg.reenter_from_park(
                                    id_idx,
                                    cpu,
                                    &self.epoch,
                                    self,
                                    &*self.kicks,
                                )
                            {
                                if matches!(err, crate::HyperlightError::ExecutionCanceledByHost())
                                {
                                    let _ = worker
                                        .settle_and_stop_or_cancel(abort_guard, || {
                                            self.fence_all_non_kill()
                                        })?;
                                    return Ok(non_park_outcome(true));
                                }
                                return Err(err);
                            }
                        }
                    }
                }
                Ok(Action::Halt(_)) | Ok(Action::Start(..)) => {
                    return Err(new_error!("HVF AP {id} attempted a BSP-only action"));
                }
                Err(crate::HyperlightError::ExecutionCanceledByHost()) => {
                    let _ = worker
                        .settle_and_stop_or_cancel(abort_guard, || self.fence_all_non_kill())?;
                    return Ok(non_park_outcome(installed_without_entry));
                }
                Err(err) => {
                    #[cfg(all(gdb, not(loom)))]
                    if !matches!(err, crate::HyperlightError::ExecutionCanceledByHost())
                        && let Some((dbg, _)) = self.debug.as_ref()
                    {
                        dbg.on_crash(id_idx, cpu, &self.epoch, self, &*self.kicks);
                        dbg.release_all_for_epoch_end();
                    }
                    return Err(err);
                }
            }
        }
    }
}

pub(super) struct Machine {
    // Field declaration order governs `Drop`: stop watchdog -> stop/destroy BSP & AP
    // `HvfCpu`s on their owning threads -> release queue windows -> release `Partition`
    // (`MemorySpace`, `Backing`, `Scratch`, and `CpuReservation`).
    watchdog: DeadlineWatchdog,
    bsp_owner: BspOwner,
    ap_pool: ApWorkerPool,
    continuations: Vec<Option<FrozenContinuation>>,
    cpus: Vec<VcpuSlot>,
    h2g: H2gConsumer,
    start_blocks: HostSharedMemory,
    mailbox: HostSharedMemory,
    user_scratch: HostSharedMemory,
    dispatch: Option<(u64, u64)>,
    next_cid: u32,
    wakes: u8,
    dormant_ap_epochs: u64,
    partition: Partition,
}

impl Image {
    fn prepare_machine(&self, initrd: Option<&Initrd>) -> Result<Machine> {
        let size = self.layout.get_scratch_size();
        let count = self.layout.get_transport_arena().num_vcpus();
        let mut scratch = ExclusiveSharedMemory::new_for_gpa(size, scratch_base_gpa(size))?;
        self.initialize_scratch(&mut scratch)?;
        let host = scratch.build().0;
        VirtqSnapshot::bootstrap(&self.layout)?.write_rings(&self.layout, |src, offset| {
            Ok(host.copy_from_slice(src, offset)?)
        })?;
        let lease = host.acquire_scratch_lease()?;
        let (g2h, h2g, start_blocks, ipi_controls, mailbox, user_scratch) =
            bind_smp_queues(&self.layout, &host, lease)?;
        let ipi_shared: Box<[HostSharedMemory]> = ipi_controls.into_boxed_slice();

        let (space, backing) = self.attach(&host, initrd)?;
        let partition = Partition::new(count, space, backing, host)?;
        let root_pt_gpa = self.layout.get_pt_base_gpa();
        let (bsp_owner, bsp_hv_id, bsp_vtimer_offset) = BspOwner::new(root_pt_gpa)?;
        let (ap_pool, ap_hv_ids) = ApPool::new_eager_local(
            count - 1,
            move |ap_id| {
                let (cpu, _) = init_owner_cpu(ap_id, root_pt_gpa, Some(bsp_vtimer_offset))?;
                let hv_id = cpu.id;
                Ok((
                    ApOwnerLocal {
                        cpu,
                        root_pt_gpa,
                        applied_generation: 0,
                    },
                    hv_id,
                ))
            },
            run_ap_worker,
        )?;
        let _ = (bsp_hv_id, ap_hv_ids);

        let cpus = g2h
            .into_iter()
            .map(|queue| VcpuSlot {
                ipi_controls: ipi_shared.clone(),
                queue,
                g2h_bufs: crate::sandbox::dispatch::G2hBuffers::default(),
                ap: None,
                stats: VcpuExitStats::default(),
                #[cfg(crashdump)]
                cached_state: None,
            })
            .collect();

        Ok(Machine {
            watchdog: DeadlineWatchdog::new(),
            bsp_owner,
            ap_pool,
            continuations: vec![None; count],
            cpus,
            h2g,
            start_blocks,
            mailbox,
            user_scratch,
            dispatch: None,
            next_cid: 1,
            wakes: 0,
            dormant_ap_epochs: 0,
            partition,
        })
    }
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
fn build_hvf_smp_crashdump_context(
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
    ) -> (Vec<crate::hypervisor::crashdump::VcpuCrashState>, u64) {
        use crate::hypervisor::crashdump::VcpuCrashState;

        let mut threads = Vec::with_capacity(self.cpus.len());
        let mut root_pt = image.layout.get_pt_base_gpa();
        for (id, slot) in self.cpus.iter().enumerate() {
            if id != 0 && slot.ap.is_none() {
                continue;
            }
            if let Some(cached) = slot.cached_state.as_ref() {
                if id == 0 && (cached.sregs.ttbr0_el1 & 0x0000_ffff_ffff_f000) != 0 {
                    root_pt = cached.sregs.ttbr0_el1 & 0x0000_ffff_ffff_f000;
                }
                threads.push(VcpuCrashState::from_aarch64(id, &cached.regs, &cached.fpu));
            } else {
                threads.push(VcpuCrashState::from_aarch64(
                    id,
                    &CommonRegisters::default(),
                    &CommonFpu::default(),
                ));
            }
        }
        (threads, root_pt)
    }

    #[cfg(crashdump)]
    fn into_retained_crashdump(self, image: &Image, initrd: Option<Initrd>) -> RetainedCrashDump {
        let (threads, root_pt) = self.capture_crash_threads(image);
        let Self {
            watchdog,
            bsp_owner,
            ap_pool,
            cpus,
            h2g,
            start_blocks,
            mailbox,
            user_scratch,
            partition,
            ..
        } = self;
        drop((
            watchdog,
            bsp_owner,
            ap_pool,
            cpus,
            h2g,
            start_blocks,
            mailbox,
            user_scratch,
        ));
        let (backing, scratch) = partition.into_crash_backings();
        RetainedCrashDump {
            threads,
            root_pt,
            backing,
            scratch,
            initrd,
        }
    }

    fn fold_stats_into(&self, dst: &mut KvmSmpExitStats) {
        dst.dormant_ap_epochs += self.dormant_ap_epochs;
        for slot in &self.cpus {
            slot.stats.fold_into(dst);
        }
    }

    fn freeze_scratch(&self) -> Result<FrozenScratch> {
        if (0..self.partition.count).any(|id| self.partition.kicks.has_active_target(id)) {
            return Err(new_error!("stopped HVF cut retains an active kick target"));
        }
        Ok(self
            .partition
            .scratch
            .freeze_partition(&self.start_blocks)?)
    }

    #[allow(clippy::too_many_arguments)]
    fn run(
        &mut self,
        active_op: (&SmpInterrupt, u64),
        image: &Arc<Image>,
        initrd: Option<&Initrd>,
        registry: &Arc<FunctionRegistry>,
        deadline: Instant,
        #[cfg(all(gdb, not(loom)))] debug_session: Option<&Arc<SmpDebugSession>>,
        #[cfg(test)] wait_for_park: bool,
    ) -> Result<CommonRegisters> {
        let _ = initrd;
        let startup = self.dispatch.is_none();
        let bsp_entry = match self.dispatch {
            None => {
                let mut regs = CommonRegisters {
                    pc: image.entry,
                    sp: SCRATCH_TOP_GVA as u64 - SCRATCH_TOP_EXN_STACK_OFFSET + 1,
                    pstate: PSTATE_EL1H_MASKED,
                    ..Default::default()
                };
                regs.x[0] = rand::random();
                regs.x[1] = hyperlight_common::vmem::PAGE_SIZE as u64;
                regs.x[2] = u64::from(hyperlight_common::log_level::GuestLogFilter::Off);
                Some((regs, Some(regs.sp)))
            }
            Some((dispatch_pc, dispatch_sp)) => {
                let regs = CommonRegisters {
                    pc: dispatch_pc,
                    sp: dispatch_sp,
                    pstate: PSTATE_EL1H_MASKED,
                    ..Default::default()
                };
                Some((regs, None))
            }
        };

        let partition = &mut self.partition;
        partition.kicks.reset_for_epoch();
        if startup {
            for pacer in partition.ipi_pacers.iter() {
                pacer.lock().reset();
            }
        }
        let online_mask = self
            .cpus
            .iter()
            .enumerate()
            .fold(1u8, |m, (i, c)| m | (u8::from(c.ap.is_some()) << i));

        let mut dormant_mask = 0u8;
        for (id, slot) in self.cpus.iter().enumerate().skip(1) {
            if let Some(ap) = &slot.ap {
                let pending = has_pv_irq_pending(
                    &slot.ipi_controls[id],
                    ipi_ctl_scratch_offset(&image.layout, id)?,
                )?;
                if matches!(ap.continuation, ApContinuation::Parked { deadline: None })
                    && (self.wakes & (1 << id)) == 0
                    && !pending
                {
                    dormant_mask |= 1 << id;
                }
            }
        }

        partition.epoch = Arc::new(Epoch::new(partition.count, &partition.scratch)?);
        let epoch = partition.epoch.clone();
        let kicks_dyn: Arc<dyn EpochKicker> = partition.kicks.clone();
        active_op.0.activate(
            active_op.1,
            Arc::downgrade(&epoch),
            Arc::downgrade(&kicks_dyn),
        )?;

        #[cfg(all(gdb, not(loom)))]
        let debug_ctx = if let Some(dbg) = debug_session {
            dbg.begin_epoch(Arc::downgrade(&kicks_dyn))?;
            if let Some(bases) = partition.backing.debug_all_bases() {
                Some((
                    dbg.clone(),
                    HvfDebugMem {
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
        #[cfg(all(gdb, not(loom)))]
        let gdb_active = debug_ctx.as_ref().is_some_and(|(d, _)| d.is_enabled());

        let start_blocks_for_bsp = startup.then(|| self.start_blocks.clone());
        let ctx_ipi_controls: Box<[parking_lot::Mutex<HostSharedMemory>]> = self.cpus[0]
            .ipi_controls
            .iter()
            .cloned()
            .map(parking_lot::Mutex::new)
            .collect::<Vec<_>>()
            .into_boxed_slice();
        let ctx = Arc::new(EpochContext {
            image: image.clone(),
            space: partition.space.clone(),
            epoch: epoch.clone(),
            wake_slot: active_op.0.wake_slot().clone(),
            user_scratch: parking_lot::Mutex::new(self.user_scratch.clone()),
            kicks: partition.kicks.clone(),
            ipi_controls: ctx_ipi_controls,
            ipi_pacers: partition.ipi_pacers.clone(),
            pool: self.ap_pool.handle(),
            registry: registry.clone(),
            startup,
            online: AtomicU8::new(online_mask),
            deadline,
            #[cfg(all(gdb, not(loom)))]
            debug: debug_ctx,
            #[cfg(test)]
            wait_for_park,
        });

        struct EpochRunGuard<'a> {
            cpus: &'a mut Vec<VcpuSlot>,
            pool: &'a ApWorkerPool,
            epoch: &'a Epoch,
            kicks: &'a HvfKicks,
            #[cfg(all(gdb, not(loom)))]
            debug_session: Option<&'a Arc<SmpDebugSession>>,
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
                #[cfg(all(gdb, not(loom)))]
                if let Some(dbg) = self.debug_session {
                    dbg.release_all_for_epoch_end();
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
            .ok_or_else(|| new_error!("missing HVF BSP slot"))?;

        let mut guard = EpochRunGuard {
            cpus: &mut self.cpus,
            pool: &self.ap_pool,
            epoch: &epoch,
            kicks: &partition.kicks,
            #[cfg(all(gdb, not(loom)))]
            debug_session,
            dormant_ap_epochs: &mut self.dormant_ap_epochs,
            bsp: Some(bsp_slot),
            unstaged,
            watchdog_arm: None,
            clean_halt: false,
            timed_out: false,
            ap_error: None,
            ap_panic: None,
        };

        let bsp_owner = &self.bsp_owner;
        let watchdog = &mut self.watchdog;
        let prior_wakes = self.wakes;
        let run_result = (|| -> Result<CommonRegisters> {
            for id in 1..count {
                let is_offline = guard.unstaged[id]
                    .as_ref()
                    .ok_or_else(|| new_error!("missing HVF AP {id}"))?
                    .ap
                    .is_none();
                let is_dormant = (dormant_mask & (1 << id)) != 0;
                if is_offline || is_dormant {
                    if is_dormant {
                        epoch.register_dormant(id)?;
                    }
                    let slot = guard.unstaged[id]
                        .take()
                        .ok_or_else(|| new_error!("missing HVF AP {id}"))?;
                    guard.pool.stage_dormant(id, slot, ctx.clone())?;
                } else {
                    if (prior_wakes & (1 << id)) != 0 {
                        epoch.wake_or_activate(id, None)?;
                    }
                    let ap_worker = epoch.admit_arc(id, ())?;
                    let slot = guard.unstaged[id]
                        .take()
                        .ok_or_else(|| new_error!("missing HVF AP {id}"))?;
                    guard
                        .pool
                        .stage_running_eager(id, slot, ctx.clone(), ap_worker)?;
                }
            }

            let bsp_worker = epoch.admit_arc(0, ())?;
            #[cfg(all(gdb, not(loom)))]
            let arm_watchdog = !gdb_active;
            #[cfg(not(all(gdb, not(loom))))]
            let arm_watchdog = true;
            if arm_watchdog {
                guard.watchdog_arm =
                    Some(watchdog.arm(deadline, &epoch, Arc::downgrade(&kicks_dyn))?);
            }
            let dyn_waker: Arc<dyn SmpEpochWaker> = ctx.clone();
            let _wake_guard = active_op.0.wake_slot().activate(Arc::downgrade(&dyn_waker));

            let bsp_in = guard
                .bsp
                .take()
                .ok_or_else(|| new_error!("missing HVF BSP"))?;
            let (bsp_out, bsp_outcome) = bsp_owner.run_epoch(
                bsp_in,
                ctx.clone(),
                bsp_worker,
                start_blocks_for_bsp,
                bsp_entry,
            )?;
            guard.bsp = Some(bsp_out);
            match bsp_outcome {
                ApRunOutcome::Completed(Ok(regs)) => {
                    guard.clean_halt = true;
                    Ok(regs)
                }
                ApRunOutcome::Completed(Err(err)) => Err(err),
                #[cfg(not(loom))]
                ApRunOutcome::Panicked(payload) => {
                    guard.finish_reclaim();
                    std::panic::resume_unwind(payload);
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
        if let Some(ap_err) = ap_error {
            let _ = epoch.wait_idle();
            return Err(ap_err);
        }
        if timed_out && (run_result.is_err() || settled_wakes.is_err()) {
            let _ = epoch.wait_idle();
            return Err(new_error!("HVF SMP guest execution timed out"));
        }
        let regs = match run_result {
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

        if startup {
            let mbx_status = self
                .mailbox
                .read::<u64>(image.layout.mbx_scratch_offset())?;
            if hyperlight_common::transport::MailboxValue::try_from(mbx_status)
                != Ok(hyperlight_common::transport::MailboxValue::InitComplete)
            {
                return Err(new_error!("HVF SMP guest did not complete initialization"));
            }
            if regs.x[0] == 0
                || !regs.x[0].is_multiple_of(4)
                || regs.sp == 0
                || !regs.sp.is_multiple_of(16)
                || !image.contains(regs.x[0], false, true)
                || !image.contains(regs.sp - 1, true, false)
            {
                return Err(new_error!(
                    "invalid HVF SMP guest dispatch entry ({:#x}) or stack ({:#x})",
                    regs.x[0],
                    regs.sp
                ));
            }
            self.dispatch = Some((regs.x[0], regs.sp));
        }
        self.continuations[0] = Some(FrozenContinuation::CompletedBspHalt);
        for (i, slot) in self.cpus.iter().enumerate().skip(1) {
            self.continuations[i] = slot.ap.as_ref().and_then(|a| a.last_continuation);
        }
        Ok(regs)
    }
}

struct PreparedHvfPaused {
    space: Arc<MemorySpace>,
    backing: super::image::Backing,
    host: HostSharedMemory,
    queues: Vec<G2hConsumer>,
    h2g: H2gConsumer,
    start_blocks: HostSharedMemory,
    ipi_shared: Box<[HostSharedMemory]>,
    mailbox: HostSharedMemory,
    user_scratch: HostSharedMemory,
    expected_ids: [u64; 8],
    cntvct_at_cut: u64,
}

#[allow(deprecated)]
pub(crate) struct SmpSandbox {
    initrd: Option<Initrd>,
    registry: Arc<FunctionRegistry>,
    approved_stopped_move_profile: Option<StoppedMoveGuestProfile>,
    external_resources_clean: Option<Arc<dyn Fn() -> bool + Send + Sync>>,
    #[cfg(test)]
    pub(super) wait_for_park: bool,
    #[cfg(crashdump)]
    guest_core_dump: bool,
    #[cfg(crashdump)]
    last_crashdump: Option<RetainedCrashDump>,
    #[cfg(all(gdb, not(loom)))]
    debug_session: Option<Arc<SmpDebugSession>>,
    retired_stats: KvmSmpExitStats,
    machine: Option<Machine>,
    image: Arc<Image>,
    interrupt: Arc<SmpInterrupt>,
}

#[allow(deprecated)]
impl SmpSandbox {
    pub(crate) fn registry(&self) -> &Arc<FunctionRegistry> {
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
        guard: Option<Arc<dyn Fn() -> bool + Send + Sync>>,
    ) {
        self.external_resources_clean = guard;
    }

    fn take_machine(&mut self) -> Option<Machine> {
        self.interrupt.wake_slot().revoke(false);
        let m = self.machine.take()?;
        m.fold_stats_into(&mut self.retired_stats);
        Some(m)
    }

    fn quarantine_source(&mut self) {
        if let Some(m) = self.take_machine() {
            m.partition.epoch.close_tombstone();
            m.partition.kicks.tombstone_kicks();
        }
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

    /// Capture a linear 1-to-1 [`PausedMachine`] and drop `self.machine` (`CpuReservation(N)`)
    /// before returning so 8-core Macs (`MAX_CPUS == 8`) can cold-restore immediately.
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
            let dyn_kicks: Arc<dyn EpochKicker> = src_kicks.clone();
            interrupt.begin_staging(
                op_id,
                Arc::downgrade(&src_epoch),
                Arc::downgrade(&dyn_kicks),
            )?;
            let inner = this.capture_stopped_inner()?;
            let paused = PausedMachine::new(inner)?;
            interrupt.commit_replacing(op_id, Some(&src_epoch), Some(&*src_kicks))?;
            let _ = this.take_machine();
            interrupt.check_not_cancelled(op_id)?;
            Ok(paused)
        });
        self.restore_stopped_wake_slot_if_ready(&res);
        res
    }

    /// Consume a linear [`PausedMachine`] into this HVF SMP sandbox, running all fallible
    /// preflight checks before dropping any existing `self.machine` (`CpuReservation(N)`)
    /// and reserving replacement vCPU slots strictly after drop (`8`-core `MAX_CPUS` safe).
    pub(crate) fn resume_from_token(&mut self, paused: PausedMachine) -> Result<()> {
        if paused.backend_kind() != Some(PausedBackendKind::HvfAarch64) {
            return Err(crate::HyperlightError::InvalidPausedMachine {
                reason: "paused machine backend does not match destination HVF hypervisor",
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
                    let dyn_k: Arc<dyn EpochKicker> = k.clone();
                    (Arc::downgrade(e), Arc::downgrade(&dyn_k))
                }
                None => (
                    std::sync::Weak::new(),
                    std::sync::Weak::<HvfKicks>::new() as _,
                ),
            };
            interrupt.begin_staging(op_id, src_epoch_weak, src_kicks_weak)?;

            // Run all fallible preflight checks and memory staging before
            // dropping any existing `this.machine` so preflight refusals leave `this` intact.
            let prep = this.prepare_paused_memory(&inner)?;

            interrupt.commit_replacing(
                op_id,
                prev.as_ref().map(|(e, _)| e.as_ref()),
                prev.as_ref().map(|(_, k)| k.as_ref() as &dyn EpochKicker),
            )?;
            // Drop any existing `Machine` (`CpuReservation(N)`) before calling
            // `Partition::new` (`reserve_cpus(N)`) so 8-vCPU resume on 8-core Macs never deadlocks.
            let _ = this.take_machine();

            let candidate = this.finish_spawning_paused_machine(&inner, prep)?;
            let dst_kicks: Arc<dyn EpochKicker> = candidate.partition.kicks.clone();
            interrupt.enter_destination_barrier(
                op_id,
                Arc::downgrade(&candidate.partition.epoch),
                Arc::downgrade(&dst_kicks),
            )?;
            interrupt.check_not_cancelled(op_id)?;
            let bounds = this.user_scratch_gpa_bounds();
            interrupt
                .wake_slot()
                .set_stopped(candidate.user_scratch.clone(), bounds, true);
            this.machine = Some(candidate);
            Ok(())
        });
        self.restore_stopped_wake_slot_if_ready(&res);
        res
    }

    /// Atomically move this stopped HVF SMP sandbox onto fresh Stage-2 memory backings
    /// while reusing its resident owner threads in place without dropping `CpuReservation(N)`.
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
            let dyn_src: Arc<dyn EpochKicker> = prev.1.clone();
            interrupt.begin_staging(op_id, Arc::downgrade(&prev.0), Arc::downgrade(&dyn_src))?;
            let inner = this.capture_stopped_inner()?;
            let prep = this.prepare_paused_memory(&inner)?;

            interrupt.commit_replacing(op_id, Some(&prev.0), Some(&*prev.1))?;
            if let Err(err) = this.install_paused_in_place(&inner, prep) {
                this.quarantine_source();
                return Err(err);
            }
            let (dst_epoch_weak, dst_kicks_weak, dst_user_scratch) = {
                let m = this
                    .machine
                    .as_ref()
                    .ok_or(crate::HyperlightError::UnrecoverableSandbox)?;
                let dyn_dst: Arc<dyn EpochKicker> = m.partition.kicks.clone();
                (
                    Arc::downgrade(&m.partition.epoch),
                    Arc::downgrade(&dyn_dst),
                    m.user_scratch.clone(),
                )
            };
            interrupt.enter_destination_barrier(op_id, dst_epoch_weak, dst_kicks_weak)?;
            interrupt.check_not_cancelled(op_id)?;
            let bounds = this.user_scratch_gpa_bounds();
            interrupt
                .wake_slot()
                .set_stopped(dst_user_scratch, bounds, true);
            Ok(())
        });
        self.restore_stopped_wake_slot_if_ready(&res);
        res
    }

    fn capture_stopped_inner(&mut self) -> Result<PausedMachineInner> {
        let invalid = |reason| crate::HyperlightError::InvalidPausedMachine { reason };
        #[cfg(all(gdb, not(loom)))]
        if self.debug_session.is_some() {
            return Err(invalid(
                "stopped-machine capture is unsupported on a sandbox configured for GDB debugging",
            ));
        }
        verify_no_open_external_resources(
            &self.registry,
            self.external_resources_clean.as_deref(),
        )?;

        let (
            dispatch,
            wakes,
            next_cid,
            continuations,
            cont_tags,
            percpu_bases,
            virtq,
            scratch,
            image,
        ) = {
            let m = self
                .machine
                .as_mut()
                .ok_or(crate::HyperlightError::UnrecoverableSandbox)?;
            let dispatch = m
                .dispatch
                .ok_or_else(|| invalid("HVF BSP has not initialized"))?;
            let count = self.image.layout.get_transport_arena().num_vcpus();
            if m.cpus.len() != count || m.continuations.len() != count {
                return Err(invalid("HVF partition vCPU count mismatch"));
            }
            let mut continuations = Vec::with_capacity(count);
            let mut cont_tags = Vec::with_capacity(count);
            let mut percpu_bases = Vec::with_capacity(count);
            for (id, (slot, cont)) in m.cpus.iter().zip(&m.continuations).enumerate() {
                let cont =
                    (*cont).ok_or_else(|| invalid("HVF vCPU lacks a stopped continuation"))?;
                let (tag, percpu) = match (id, cont, slot.ap.as_ref()) {
                    (0, FrozenContinuation::CompletedBspHalt, None) => (
                        ContinuationTag::CompletedBspHalt {
                            dispatch_rip: dispatch.0,
                            dispatch_rsp: dispatch.1,
                        },
                        None,
                    ),
                    (i, FrozenContinuation::RunningOrInterrupted, Some(ap)) if i > 0 => (
                        ContinuationTag::RunningOrInterrupted {
                            resume_rip: ap.start.resume,
                            resume_rsp: ap.start.stack,
                            argument: ap.start.argument,
                        },
                        Some(ap.start.percpu_base),
                    ),
                    (i, FrozenContinuation::RetiredParkUnclaimed { deadline }, Some(ap))
                        if i > 0 =>
                    {
                        (
                            ContinuationTag::RetiredParkUnclaimed {
                                timed: deadline.is_some(),
                                resume_rip: ap.start.resume,
                                resume_rsp: ap.start.stack,
                                argument: ap.start.argument,
                            },
                            Some(ap.start.percpu_base),
                        )
                    }
                    (i, FrozenContinuation::ClaimedWakeInstalled, Some(ap)) if i > 0 => (
                        ContinuationTag::ClaimedWakeInstalled {
                            resume_rip: ap.start.resume,
                            resume_rsp: ap.start.stack,
                            argument: ap.start.argument,
                        },
                        Some(ap.start.percpu_base),
                    ),
                    _ => {
                        return Err(invalid(
                            "offline HVF AP or invalid per-vCPU continuation role",
                        ));
                    }
                };
                continuations.push(cont);
                cont_tags.push(tag);
                percpu_bases.push(percpu);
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
            let image = unsafe {
                self.image
                    .capture_live_image_sparse(&mut m.partition.backing)?
            };
            (
                dispatch,
                m.wakes,
                m.next_cid,
                continuations,
                cont_tags,
                percpu_bases,
                virtq,
                scratch,
                image,
            )
        };

        let read_result = (|| -> Result<(u64, u64, [u64; 8], Vec<PausedHvfVcpuState>)> {
            let m = self
                .machine
                .as_ref()
                .ok_or(crate::HyperlightError::UnrecoverableSandbox)?;
            let _idle = m.partition.epoch.freeze_idle()?;
            let count = m.cpus.len();
            let cntfrq_hz = host_cntfrq_hz();
            let host_cnt_at_cut = host_mach_absolute_time();

            let bsp_tag = cont_tags[0];
            let (bsp_state, bsp_ids, bsp_vtimer_offset) = m
                .bsp_owner
                .with_cpu(move |cpu| cpu.capture_paused_vcpu_state(0, bsp_tag, None))?;

            let mut vcpus = Vec::with_capacity(count);
            vcpus.push(bsp_state);
            for id in 1..count {
                let tag = cont_tags[id];
                let percpu = percpu_bases[id];
                let id_u32 = u32::try_from(id)?;
                let (ap_state, ap_ids, ap_vtimer_offset) =
                    m.ap_pool.with_local(id, move |local| {
                        local.cpu.capture_paused_vcpu_state(id_u32, tag, percpu)
                    })?;
                if ap_ids != bsp_ids || ap_vtimer_offset != bsp_vtimer_offset {
                    return Err(invalid(
                        "HVF AP ID registers or vtimer_offset differ from BSP",
                    ));
                }
                vcpus.push(ap_state);
            }

            let cntvct_at_cut = host_cnt_at_cut.wrapping_sub(bsp_vtimer_offset);
            Ok((cntfrq_hz, cntvct_at_cut, bsp_ids, vcpus))
        })();

        let (cntfrq_hz, cntvct_at_cut, id_regs, vcpus) = match read_result {
            Ok(res) => res,
            Err(err) => {
                if !matches!(
                    err,
                    crate::HyperlightError::InvalidPausedMachine { .. }
                        | crate::HyperlightError::NotSupported { .. }
                ) {
                    self.quarantine_source();
                }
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
            backend: PausedBackendState::HvfAarch64 {
                cntfrq_hz,
                cntvct_at_cut,
                midr_el1: id_regs[0],
                id_aa64pfr0_el1: id_regs[1],
                id_aa64pfr1_el1: id_regs[2],
                id_aa64isar0_el1: id_regs[3],
                id_aa64isar1_el1: id_regs[4],
                id_aa64mmfr0_el1: id_regs[5],
                id_aa64mmfr1_el1: id_regs[6],
                id_aa64mmfr2_el1: id_regs[7],
                vcpus,
            },
        };
        config.validate_with_image(
            layout,
            self.image.elf_sha256,
            self.image.stopped_move_capable,
            self.approved_stopped_move_profile,
            |va, writable, executable| self.image.contains(va, writable, executable),
        )?;

        Ok(PausedMachineInner {
            config,
            host_functions: self.registry.as_ref().into(),
            image,
            scratch,
            continuations,
        })
    }

    fn prepare_paused_memory(&self, inner: &PausedMachineInner) -> Result<PreparedHvfPaused> {
        let invalid = |reason| crate::HyperlightError::InvalidPausedMachine { reason };
        let PausedBackendState::HvfAarch64 {
            cntfrq_hz,
            cntvct_at_cut,
            midr_el1,
            id_aa64pfr0_el1,
            id_aa64pfr1_el1,
            id_aa64isar0_el1,
            id_aa64isar1_el1,
            id_aa64mmfr0_el1,
            id_aa64mmfr1_el1,
            id_aa64mmfr2_el1,
            ..
        } = &inner.config.backend
        else {
            return Err(invalid(
                "paused machine backend does not match destination HVF hypervisor",
            ));
        };
        #[cfg(all(gdb, not(loom)))]
        if self
            .debug_session
            .as_ref()
            .is_some_and(|dbg| dbg.is_enabled())
        {
            return Err(invalid(
                "stopped-machine restore is unsupported while GDB debugging is active",
            ));
        }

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
            return Err(invalid(
                "destination HVF initrd differs from paused machine",
            ));
        }
        if *cntfrq_hz != host_cntfrq_hz() {
            return Err(invalid(
                "destination HVF CNTFRQ_EL0 differs from paused machine",
            ));
        }
        let expected_ids = [
            *midr_el1,
            *id_aa64pfr0_el1,
            *id_aa64pfr1_el1,
            *id_aa64isar0_el1,
            *id_aa64isar1_el1,
            *id_aa64mmfr0_el1,
            *id_aa64mmfr1_el1,
            *id_aa64mmfr2_el1,
        ];
        // When `self.machine.is_some()`, verify CPU ID registers on the live owner thread
        // BEFORE dropping `self.machine` so ID mismatches leave the live sandbox intact.
        if let Some(m) = self.machine.as_ref() {
            let live_ids = m.bsp_owner.with_cpu(|cpu| {
                cpu.read_id_feature_regs()
                    .map_err(|e| new_error!("read HVF BSP ID registers: {e}"))
            })?;
            if live_ids != expected_ids {
                return Err(invalid(
                    "destination HVF CPU ID/feature registers differ from paused machine",
                ));
            }
        }

        let size = self.image.layout.get_scratch_size();
        inner.scratch.validate_with_len(size)?;
        inner.image.validate_with_len(self.image.baseline_len())?;
        let mut scratch = ExclusiveSharedMemory::new_for_gpa(size, scratch_base_gpa(size))?;
        inner
            .scratch
            .apply_to_fresh_zeroed(scratch.as_mut_slice())?;
        let host = scratch.build().0;
        let lease = host.acquire_scratch_lease()?;
        let (mut queues, mut h2g, start_blocks, ipi_controls, mailbox, user_scratch) =
            bind_smp_queues(&self.image.layout, &host, lease)?;
        crate::mem::virtq::import_smp_queues(
            &self.image.layout,
            &inner.config.virtq,
            &mut h2g,
            queues.iter_mut(),
        )?;
        let ipi_shared: Box<[HostSharedMemory]> = ipi_controls.into_boxed_slice();
        let (space, backing) =
            self.image
                .attach_paused(&host, &inner.image, self.initrd.as_ref())?;

        Ok(PreparedHvfPaused {
            space,
            backing,
            host,
            queues,
            h2g,
            start_blocks,
            ipi_shared,
            mailbox,
            user_scratch,
            expected_ids,
            cntvct_at_cut: *cntvct_at_cut,
        })
    }

    fn build_paused_vcpu_slots(
        &self,
        inner: &PausedMachineInner,
        queues: Vec<G2hConsumer>,
        ipi_shared: &[HostSharedMemory],
        ap_generations: &[u64],
    ) -> Result<Vec<VcpuSlot>> {
        let invalid = |reason| crate::HyperlightError::InvalidPausedMachine { reason };
        let PausedBackendState::HvfAarch64 { vcpus, .. } = &inner.config.backend else {
            return Err(invalid("expected HvfAarch64 backend"));
        };
        let mut cpus = Vec::with_capacity(vcpus.len());
        for (id, ((queue, &cont), vcpu_cfg)) in queues
            .into_iter()
            .zip(&inner.continuations)
            .zip(vcpus)
            .enumerate()
        {
            let ap = if id == 0 {
                None
            } else {
                let (resume, stack, argument) = vcpu_cfg
                    .continuation
                    .ap_resume_tuple()
                    .ok_or_else(|| invalid("HVF AP lacks resume tuple"))?;
                let percpu_base = vcpu_cfg
                    .ap_percpu_base
                    .ok_or_else(|| invalid("HVF AP lacks ap_percpu_base"))?;
                let continuation = match (cont, vcpu_cfg.continuation) {
                    (
                        FrozenContinuation::RetiredParkUnclaimed { deadline },
                        ContinuationTag::RetiredParkUnclaimed { .. },
                    ) => ApContinuation::Parked { deadline },
                    (
                        FrozenContinuation::RunningOrInterrupted,
                        ContinuationTag::RunningOrInterrupted { .. },
                    )
                    | (
                        FrozenContinuation::ClaimedWakeInstalled,
                        ContinuationTag::ClaimedWakeInstalled { .. },
                    ) => ApContinuation::RunningOrInterrupted,
                    _ => {
                        return Err(invalid(
                            "HVF FrozenContinuation does not match ContinuationTag",
                        ));
                    }
                };
                Some(ApState {
                    start: ApStart {
                        entry: resume,
                        resume,
                        stack,
                        percpu_base,
                        argument,
                    },
                    generation: ap_generations[id - 1],
                    continuation,
                    last_continuation: Some(cont),
                })
            };
            #[cfg(crashdump)]
            let cached_state = Some(CachedVcpuState {
                regs: CommonRegisters {
                    x: vcpu_cfg.x,
                    sp: if vcpu_cfg.cpsr & 1 != 0 {
                        vcpu_cfg.sys_regs.sp_el1
                    } else {
                        vcpu_cfg.sys_regs.sp_el0
                    },
                    pc: vcpu_cfg.pc,
                    pstate: vcpu_cfg.cpsr,
                },
                sregs: CommonSpecialRegisters {
                    ttbr0_el1: vcpu_cfg.sys_regs.ttbr0_el1,
                    tcr_el1: vcpu_cfg.sys_regs.tcr_el1,
                    mair_el1: vcpu_cfg.sys_regs.mair_el1,
                    sctlr_el1: vcpu_cfg.sys_regs.sctlr_el1,
                    cpacr_el1: vcpu_cfg.sys_regs.cpacr_el1,
                    vbar_el1: vcpu_cfg.sys_regs.vbar_el1,
                    sp_el1: vcpu_cfg.sys_regs.sp_el1,
                    sp_el0: vcpu_cfg.sys_regs.sp_el0,
                    tpidr_el0: vcpu_cfg.sys_regs.tpidr_el0,
                    tpidr_el1: vcpu_cfg.sys_regs.tpidr_el1,
                    tpidrro_el0: vcpu_cfg.sys_regs.tpidrro_el0,
                    elr_el1: vcpu_cfg.sys_regs.elr_el1,
                    spsr_el1: vcpu_cfg.sys_regs.spsr_el1,
                },
                fpu: CommonFpu {
                    v: vcpu_cfg
                        .simd_q
                        .map(|[lo, hi]| u128::from(lo) | (u128::from(hi) << 64)),
                    fpsr: vcpu_cfg.fpsr,
                    fpcr: vcpu_cfg.fpcr,
                },
            });
            cpus.push(VcpuSlot {
                ipi_controls: ipi_shared.to_vec().into_boxed_slice(),
                queue,
                g2h_bufs: crate::sandbox::dispatch::G2hBuffers::default(),
                ap,
                stats: VcpuExitStats::default(),
                #[cfg(crashdump)]
                cached_state,
            });
        }
        Ok(cpus)
    }

    fn finish_spawning_paused_machine(
        &self,
        inner: &PausedMachineInner,
        prep: PreparedHvfPaused,
    ) -> Result<Machine> {
        let PausedBackendState::HvfAarch64 { vcpus, .. } = &inner.config.backend else {
            return Err(crate::HyperlightError::InvalidPausedMachine {
                reason: "expected HvfAarch64 backend",
            });
        };
        let count = self.image.layout.get_transport_arena().num_vcpus();
        let partition = Partition::new(count, prep.space, prep.backing, prep.host)?;
        let root_pt_gpa = self.image.layout.get_pt_base_gpa();
        let (bsp_owner, _, _) = BspOwner::new(root_pt_gpa)?;

        // Sample `host_cnt_now = mach_absolute_time()` once and install
        // `dst_vtimer_offset` across BSP and all AP owner threads.
        let dst_vtimer_offset = host_mach_absolute_time().wrapping_sub(prep.cntvct_at_cut);
        let expected_ids = prep.expected_ids;
        let bsp_cfg = vcpus[0].clone();
        bsp_owner.with_cpu(move |cpu| {
            cpu.install_paused_vcpu_state(&bsp_cfg, dst_vtimer_offset, expected_ids)
        })?;

        let (ap_pool, _) = ApPool::new_eager_local(
            count - 1,
            move |ap_id| {
                let (cpu, _) = init_owner_cpu(ap_id, root_pt_gpa, Some(dst_vtimer_offset))?;
                Ok((
                    ApOwnerLocal {
                        cpu,
                        root_pt_gpa,
                        applied_generation: 1,
                    },
                    (),
                ))
            },
            run_ap_worker,
        )?;
        let mut ap_generations = Vec::with_capacity(count - 1);
        for (idx, vcpu_cfg) in vcpus.iter().enumerate().skip(1) {
            let ap_cfg = vcpu_cfg.clone();
            ap_pool.with_local(idx, move |local| {
                local.root_pt_gpa = ap_cfg.sys_regs.ttbr0_el1 & 0x0000_ffff_ffff_f000;
                local.applied_generation = 1;
                local
                    .cpu
                    .install_paused_vcpu_state(&ap_cfg, dst_vtimer_offset, expected_ids)
            })?;
            ap_generations.push(1);
        }

        let cpus =
            self.build_paused_vcpu_slots(inner, prep.queues, &prep.ipi_shared, &ap_generations)?;
        Ok(Machine {
            watchdog: DeadlineWatchdog::new(),
            bsp_owner,
            ap_pool,
            continuations: inner.continuations.iter().copied().map(Some).collect(),
            cpus,
            h2g: prep.h2g,
            start_blocks: prep.start_blocks,
            mailbox: prep.mailbox,
            user_scratch: prep.user_scratch,
            dispatch: Some(inner.config.dispatch),
            next_cid: inner.config.next_cid,
            wakes: inner.config.wakes,
            dormant_ap_epochs: 0,
            partition,
        })
    }

    fn install_paused_in_place(
        &mut self,
        inner: &PausedMachineInner,
        prep: PreparedHvfPaused,
    ) -> Result<()> {
        let PausedBackendState::HvfAarch64 { vcpus, .. } = &inner.config.backend else {
            return Err(crate::HyperlightError::InvalidPausedMachine {
                reason: "expected HvfAarch64 backend",
            });
        };
        let count = self.image.layout.get_transport_arena().num_vcpus();
        let dst_vtimer_offset = host_mach_absolute_time().wrapping_sub(prep.cntvct_at_cut);
        let expected_ids = prep.expected_ids;

        let ap_generations = {
            let m = self
                .machine
                .as_ref()
                .ok_or(crate::HyperlightError::UnrecoverableSandbox)?;
            let bsp_cfg = vcpus[0].clone();
            m.bsp_owner.with_cpu(move |cpu| {
                cpu.install_paused_vcpu_state(&bsp_cfg, dst_vtimer_offset, expected_ids)
            })?;

            let mut gens = Vec::with_capacity(count - 1);
            for (idx, vcpu_cfg) in vcpus.iter().enumerate().skip(1) {
                let ap_cfg = vcpu_cfg.clone();
                let next_gen = m.ap_pool.with_local(idx, move |local| {
                    local.root_pt_gpa = ap_cfg.sys_regs.ttbr0_el1 & 0x0000_ffff_ffff_f000;
                    local.applied_generation = local.applied_generation.wrapping_add(1).max(1);
                    local.cpu.install_paused_vcpu_state(
                        &ap_cfg,
                        dst_vtimer_offset,
                        expected_ids,
                    )?;
                    Ok(local.applied_generation)
                })?;
                gens.push(next_gen);
            }
            gens
        };

        let new_cpus =
            self.build_paused_vcpu_slots(inner, prep.queues, &prep.ipi_shared, &ap_generations)?;
        let new_epoch = Arc::new(Epoch::new(count, &prep.host)?);
        let new_kicks = Arc::new(HvfKicks::new());
        let new_pacers: Vec<parking_lot::Mutex<IpiPacer>> = (0..count)
            .map(|_| parking_lot::Mutex::new(IpiPacer::default()))
            .collect();

        let m = self
            .machine
            .as_mut()
            .ok_or(crate::HyperlightError::UnrecoverableSandbox)?;
        m.fold_stats_into(&mut self.retired_stats);
        let old_space = std::mem::replace(&mut m.partition.space, prep.space);
        let old_backing = std::mem::replace(&mut m.partition.backing, prep.backing);
        let old_scratch = std::mem::replace(&mut m.partition.scratch, prep.host);
        m.partition.epoch = new_epoch;
        m.partition.kicks = new_kicks;
        m.partition.ipi_pacers = new_pacers.into();
        m.cpus = new_cpus;
        m.h2g = prep.h2g;
        m.start_blocks = prep.start_blocks;
        m.mailbox = prep.mailbox;
        m.user_scratch = prep.user_scratch;
        m.dispatch = Some(inner.config.dispatch);
        m.next_cid = inner.config.next_cid;
        m.wakes = inner.config.wakes;
        m.dormant_ap_epochs = 0;
        m.continuations = inner.continuations.iter().copied().map(Some).collect();
        // Drop `old_space` strictly before `old_backing` and `old_scratch` so Stage-2
        // IPA mappings unmap from `hv_vm` before host memory unmaps.
        drop(old_space);
        drop((old_backing, old_scratch));
        Ok(())
    }

    pub(crate) fn new(
        bytes: Vec<u8>,
        cfg: SandboxConfiguration,
        registry: FunctionRegistry,
        initrd: Option<(u64, SealedHvfSmpInitrd)>,
    ) -> Result<Self> {
        #[cfg(gdb)]
        let mode = if cfg.get_guest_debug_info().is_some() {
            Privatization::DebugPrivate
        } else {
            Privatization::HostCow
        };
        #[cfg(not(gdb))]
        let mode = Privatization::HostCow;
        Self::with_privatization(bytes, cfg, mode, registry, initrd)
    }

    pub(super) fn with_privatization(
        bytes: Vec<u8>,
        cfg: SandboxConfiguration,
        mode: Privatization,
        registry: FunctionRegistry,
        initrd: Option<(u64, SealedHvfSmpInitrd)>,
    ) -> Result<Self> {
        #[cfg(crashdump)]
        let guest_core_dump = cfg.get_guest_core_dump();
        #[cfg(all(gdb, not(loom)))]
        let debug_port = cfg.get_guest_debug_info().map(|d| d.port);
        #[cfg(all(gdb, not(loom)))]
        let count = cfg.get_num_vcpus();
        let image = Image::load(bytes, cfg, mode)?;
        let initrd = initrd
            .map(|(gpa, sealed)| image.attach_sealed_initrd(gpa, sealed))
            .transpose()?;
        let interrupt = Arc::new(SmpInterrupt::new());
        #[cfg(all(gdb, not(loom)))]
        let debug_session = debug_port.and_then(|port| {
            let sess = SmpDebugSession::bind(
                port,
                usize::try_from(count).ok()?,
                image.layout.get_pt_base_gpa(),
            )?;
            interrupt.set_debug_session(Arc::downgrade(&sess));
            Some(sess)
        });
        Ok(Self {
            initrd,
            registry: Arc::new(registry),
            approved_stopped_move_profile: None,
            external_resources_clean: None,
            #[cfg(test)]
            wait_for_park: false,
            #[cfg(crashdump)]
            guest_core_dump,
            #[cfg(crashdump)]
            last_crashdump: None,
            #[cfg(all(gdb, not(loom)))]
            debug_session,
            retired_stats: KvmSmpExitStats::default(),
            machine: None,
            image: Arc::new(image),
            interrupt,
        })
    }

    pub(crate) fn interrupt_handle(&self) -> Arc<dyn InterruptHandle> {
        self.interrupt.clone()
    }

    pub(crate) fn wake_handle(&self) -> SmpWakeHandle {
        self.interrupt.wake_handle()
    }

    pub(crate) fn user_scratch_gpa_bounds(&self) -> (u64, usize) {
        let size = self.image.layout.get_scratch_size();
        (
            hyperlight_common::layout::scratch_base_gpa(size),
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

    pub(crate) fn ready(&self) -> bool {
        self.machine.is_some()
    }

    pub(crate) fn exit_stats(&self) -> KvmSmpExitStats {
        let mut out = self.retired_stats;
        if let Some(m) = self.machine.as_ref() {
            m.fold_stats_into(&mut out);
        }
        out
    }

    #[cfg(crashdump)]
    fn emit_auto_crashdump_and_retain(&mut self, machine: Machine) {
        if !self.guest_core_dump {
            return;
        }
        let retained = machine.into_retained_crashdump(&self.image, self.initrd.clone());
        match build_hvf_smp_crashdump_context(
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
                    tracing::error!("Failed to write HVF SMP crashdump: {e:?}");
                }
            }
            Err(e) => tracing::error!("Failed to build HVF SMP crashdump context: {e:?}"),
        }
        self.last_crashdump = Some(retained);
    }

    #[cfg(crashdump)]
    pub(crate) fn generate_crashdump(
        &mut self,
        override_dir: Option<std::path::PathBuf>,
    ) -> Result<()> {
        if !self.guest_core_dump {
            return Ok(());
        }
        let ctx = if let Some(machine) = self.machine.as_ref() {
            let (threads, root_pt) = machine.capture_crash_threads(&self.image);
            build_hvf_smp_crashdump_context(
                &self.image,
                &machine.partition.backing,
                &machine.partition.scratch,
                self.initrd.as_ref(),
                threads,
                root_pt,
            )?
        } else if let Some(retained) = self.last_crashdump.as_ref() {
            build_hvf_smp_crashdump_context(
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

    pub(crate) fn boot(&mut self, deadline: Instant) -> Result<CommonRegisters> {
        // Drop any prior `Machine` first so its owning threads destroy their `hv_vcpu_t`s
        // and release `CPUS_CREATED` before the replacement partition reserves slots.
        let _ = self.take_machine();
        #[cfg(crashdump)]
        {
            self.last_crashdump = None;
        }
        #[cfg(all(gdb, not(loom)))]
        if let Some(dbg) = self.debug_session.as_ref() {
            dbg.reset_for_boot(self.image.layout.get_pt_base_gpa());
        }
        let mut crashed_machine = None;
        let regs = self.interrupt.operation(|op_id| {
            self.interrupt.check_not_cancelled(op_id)?;
            let mut machine = self.image.prepare_machine(self.initrd.as_ref())?;
            match machine.run(
                (&self.interrupt, op_id),
                &self.image,
                self.initrd.as_ref(),
                &self.registry,
                deadline,
                #[cfg(all(gdb, not(loom)))]
                self.debug_session.as_ref(),
                #[cfg(test)]
                self.wait_for_park,
            ) {
                Ok(regs) => Ok((machine, regs)),
                Err(err) => {
                    crashed_machine = Some(machine);
                    Err(err)
                }
            }
        });
        match regs {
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
                #[cfg(crashdump)]
                if !matches!(err, crate::HyperlightError::ExecutionCanceledByHost())
                    && let Some(machine) = crashed_machine.take()
                {
                    self.emit_auto_crashdump_and_retain(machine);
                }
                drop(crashed_machine);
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
            self.interrupt
                .check_not_cancelled(op_id)
                .inspect_err(|_| unchanged = false)?;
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
                self.initrd.as_ref(),
                &self.registry,
                deadline,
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
                return result;
            }
        }
        result
    }

    #[cfg(all(test, not(loom)))]
    pub(super) fn sibling(&self) -> Self {
        Self {
            initrd: self.initrd.clone(),
            registry: self.registry.clone(),
            approved_stopped_move_profile: self.approved_stopped_move_profile,
            external_resources_clean: self.external_resources_clean.clone(),
            wait_for_park: self.wait_for_park,
            #[cfg(crashdump)]
            guest_core_dump: self.guest_core_dump,
            #[cfg(crashdump)]
            last_crashdump: None,
            #[cfg(all(gdb, not(loom)))]
            debug_session: None,
            retired_stats: KvmSmpExitStats::default(),
            machine: None,
            image: self.image.clone(),
            interrupt: Arc::new(SmpInterrupt::new()),
        }
    }

    #[cfg(all(test, not(loom)))]
    pub(super) fn read_backing_u64(&self, page: usize) -> u64 {
        let m = self.machine.as_ref().expect("live machine");
        self.image.read_backing_u64(&m.partition.backing, page)
    }

    #[cfg(all(test, not(loom)))]
    pub(super) fn baseline_file(&self) -> Option<&std::fs::File> {
        self.image.baseline_file()
    }

    #[cfg(all(test, not(loom)))]
    pub(super) fn cpu_in_run(&self, id: usize) -> impl Fn() -> bool + use<> {
        let kicks = self
            .machine
            .as_ref()
            .expect("live machine")
            .partition
            .kicks
            .clone();
        move || kicks.has_target(id)
    }
}

#[allow(deprecated)]
impl Drop for SmpSandbox {
    fn drop(&mut self) {
        #[cfg(all(gdb, not(loom)))]
        if let Some(dbg) = self.debug_session.as_ref() {
            dbg.mark_dropped();
        }
        self.interrupt.mark_dropped();
    }
}
