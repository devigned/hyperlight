// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The Hyperlight Authors.

//! Inline BSP + persistent `ApPool` execution engine, `SmpDeadlineWatchdog`,
//! multi-vCPU `crashdump`, and `SmpDebugSession` all-stop GDB for WHP SMP.

use std::os::raw::c_void;
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};
use std::time::{Duration, Instant};

use hyperlight_common::flatbuffer_wrappers::function_call::FunctionCall;
use hyperlight_common::flatbuffer_wrappers::function_types::FunctionCallResult;
use hyperlight_common::layout::{SCRATCH_TOP_EXN_STACK_OFFSET, SCRATCH_TOP_GVA, scratch_base_gpa};
use hyperlight_common::outb::VmAction;

use super::image::{Image, Initrd, Privatization, SealedWhpSmpInitrd};
#[cfg(any(crashdump, all(gdb, not(loom))))]
use super::whp_read_common_sregs;
use super::{
    Partition, VcpuExitStats, WhpHandle, WhpKicks, boot_long_mode, whp_read_common_regs,
    whp_set_vp_registers, whp_write_common_regs,
};
#[cfg(all(gdb, not(loom)))]
use super::{whp_get_vp_registers, whp_read_common_fpu, whp_write_common_fpu};
use crate::bindings::*;
use crate::hypervisor::InterruptHandle;
use crate::hypervisor::epoch::{
    ApPool, ApPoolHandle, ApRunOutcome, Epoch, ParkExit, SmpEpochWaker, SmpInterrupt,
    SmpWakeHandle, SmpWakeSlot, Worker,
};
#[cfg(gdb)]
use crate::hypervisor::gdb::VcpuStopReason;
#[cfg(all(gdb, not(loom)))]
use crate::hypervisor::gdb::smp::{
    SmpDebugMemOps, SmpDebugSession, SmpDebugVcpuOps, VcpuDebugSnapshot,
};
use crate::hypervisor::regs::{Align16, CommonRegisters};
#[cfg(all(gdb, not(loom)))]
use crate::hypervisor::regs::{CommonDebugRegs, CommonFpu, WHP_DEBUG_REGS_NAMES_LEN};
use crate::hypervisor::virtual_machine::x86_64::smp_common::{
    FORBIDDEN_PIO_PORT, SmpDeadlineWatchdog, SmpWatchdogArmGuard, decode_x86_smp_port_value,
};
#[cfg(any(crashdump, all(gdb, not(loom))))]
use crate::mem::shared_mem::SharedMemory;
use crate::mem::shared_mem::{ExclusiveSharedMemory, HostSharedMemory};
use crate::mem::virtq::{G2hConsumer, H2gConsumer, bind_smp_queues};
#[allow(deprecated)]
use crate::sandbox::SandboxConfiguration;
use crate::sandbox::host_funcs::FunctionRegistry;
use crate::sandbox::snapshot::KvmSmpExitStats;
use crate::{Result, new_error};

enum Action {
    Continue,
    #[cfg(gdb)]
    Debug(VcpuStopReason),
    Halt(CommonRegisters),
    Start(usize, [u64; 8]),
    Park(Option<Instant>),
}

#[derive(Clone, Copy, Debug)]
enum ApContinuation {
    RunningOrInterrupted,
    Parked { deadline: Option<Instant> },
}

#[derive(Clone, Copy, Debug)]
struct ApState {
    resume: u64,
    stack: u64,
    argument: u64,
    continuation: ApContinuation,
}

fn install_ap_resume_regs(handle: WhpHandle, id: u8, ap: &ApState) -> Result<()> {
    let pairs = [
        (
            WHvX64RegisterRip,
            Align16(WHV_REGISTER_VALUE { Reg64: ap.resume }),
        ),
        (
            WHvX64RegisterRsp,
            Align16(WHV_REGISTER_VALUE { Reg64: ap.stack }),
        ),
        (
            WHvX64RegisterRdi,
            Align16(WHV_REGISTER_VALUE {
                Reg64: u64::from(id),
            }),
        ),
        (
            WHvX64RegisterRsi,
            Align16(WHV_REGISTER_VALUE { Reg64: ap.argument }),
        ),
        (
            WHvX64RegisterRflags,
            Align16(WHV_REGISTER_VALUE { Reg64: 2 }),
        ),
    ];
    whp_set_vp_registers(handle, u32::from(id), &pairs)
}

struct VcpuSlot {
    scratch: HostSharedMemory,
    queue: G2hConsumer,
    g2h_bufs: crate::sandbox::dispatch::G2hBuffers,
    ap: Option<ApState>,
    stats: VcpuExitStats,
    #[cfg(all(gdb, not(loom)))]
    debug_armed: bool,
}

type ApWorkerPool = ApPool<VcpuSlot, Arc<EpochContext>, ApContinuation>;
type ApWorkerPoolHandle = ApPoolHandle<VcpuSlot, Arc<EpochContext>, ApContinuation>;

#[cfg(all(gdb, not(loom)))]
struct WhpDebugMem {
    bases: Box<[usize]>,
    scratch_span: (usize, usize),
    initrd_span: Option<(u64, usize, usize)>,
}

struct EpochContext {
    image: Arc<Image>,
    epoch: Arc<Epoch>,
    wake_slot: Arc<SmpWakeSlot>,
    user_scratch: parking_lot::Mutex<HostSharedMemory>,
    kicks: Arc<WhpKicks>,
    handle: WhpHandle,
    ipi_pacers: Arc<[parking_lot::Mutex<crate::hypervisor::epoch::IpiPacer>]>,
    pool: ApWorkerPoolHandle,
    registry: Arc<FunctionRegistry>,
    startup: bool,
    online: AtomicU8,
    deadline: Instant,
    #[cfg(all(gdb, not(loom)))]
    debug: Option<(Arc<SmpDebugSession>, WhpDebugMem)>,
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
        let count = self.image.layout.get_transport_arena().num_vcpus();
        let mut stats = VcpuExitStats::default();
        let activated = {
            let guard = self.kicks.partition_lock.read();
            let Some(handle) = *guard else {
                return Err(crate::HyperlightError::ExecutionCanceledByHost());
            };
            Partition::send_ipi(
                handle,
                &self.epoch,
                count,
                (u32::from(vector) << 16) | vcpu_id as u32,
                &mut stats,
            )?
        };
        if let Some((target_id, ap_worker)) = activated {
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
struct WhpDebugVcpu<'a> {
    handle: WhpHandle,
    vp: u32,
    debug_armed: &'a mut bool,
}

#[cfg(all(gdb, not(loom)))]
impl SmpDebugVcpuOps for WhpDebugVcpu<'_> {
    fn read_state(&mut self) -> Result<(CommonRegisters, CommonFpu, u64)> {
        let regs = whp_read_common_regs(self.handle, self.vp)?;
        let fpu = whp_read_common_fpu(self.handle, self.vp)?;
        let sregs = whp_read_common_sregs(self.handle, self.vp)?;
        Ok((regs, fpu, sregs.cr3 & 0x000f_ffff_ffff_f000))
    }

    fn write_state(&mut self, regs: &CommonRegisters, fpu: &CommonFpu) -> Result<()> {
        whp_write_common_regs(self.handle, self.vp, regs)?;
        whp_write_common_fpu(self.handle, self.vp, fpu)
    }

    fn apply_debug(
        &mut self,
        enabled: bool,
        single_step: bool,
        hw_breakpoints: &[Option<u64>; 4],
    ) -> Result<()> {
        let want_armed = enabled && (single_step || hw_breakpoints.iter().any(Option::is_some));
        if !want_armed && !*self.debug_armed {
            return Ok(());
        }
        let mut dregs = CommonDebugRegs::default();
        if enabled {
            for (i, slot) in hw_breakpoints.iter().enumerate() {
                if let Some(addr) = *slot {
                    *[
                        &mut dregs.dr0,
                        &mut dregs.dr1,
                        &mut dregs.dr2,
                        &mut dregs.dr3,
                    ][i] = addr;
                    dregs.dr7 |= 1 << (i * 2);
                }
            }
        }
        let dreg_pairs: [(WHV_REGISTER_NAME, Align16<WHV_REGISTER_VALUE>);
            WHP_DEBUG_REGS_NAMES_LEN] = (&dregs).into();
        whp_set_vp_registers(self.handle, self.vp, &dreg_pairs)?;

        let mut rflags_out = [Align16(WHV_REGISTER_VALUE::default())];
        whp_get_vp_registers(
            self.handle,
            self.vp,
            &[WHvX64RegisterRflags],
            &mut rflags_out,
        )?;
        // SAFETY: WHP populated `Reg64` for `WHvX64RegisterRflags`.
        let mut rflags = unsafe { rflags_out[0].0.Reg64 };
        if enabled && single_step {
            rflags |= 1 << 8;
        } else {
            rflags &= !(1 << 8);
        }
        whp_set_vp_registers(
            self.handle,
            self.vp,
            &[(
                WHvX64RegisterRflags,
                Align16(WHV_REGISTER_VALUE { Reg64: rflags }),
            )],
        )?;
        *self.debug_armed = want_armed;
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
fn build_whp_parked_ap_snapshot(
    handle: WhpHandle,
    id: u8,
    ap: &ApState,
    default_root_pt: u64,
) -> VcpuDebugSnapshot {
    let vp = u32::from(id);
    let mut regs = whp_read_common_regs(handle, vp).unwrap_or_default();
    regs.rip = ap.resume;
    regs.rsp = ap.stack;
    regs.rdi = u64::from(id);
    regs.rsi = ap.argument;
    regs.rflags = 2;
    let fpu = whp_read_common_fpu(handle, vp).unwrap_or_default();
    let root_pt = whp_read_common_sregs(handle, vp)
        .map(|s| {
            let masked = s.cr3 & 0x000f_ffff_ffff_f000;
            if masked != 0 { masked } else { default_root_pt }
        })
        .unwrap_or(default_root_pt);
    VcpuDebugSnapshot { regs, fpu, root_pt }
}

impl EpochContext {
    #[expect(non_upper_case_globals, reason = "Windows API constants use CamelCase")]
    fn step<'w, 'q>(
        &self,
        id: usize,
        control: &HostSharedMemory,
        start_blocks: Option<&HostSharedMemory>,
        worker: &mut Worker<
            'w,
            (
                &'q mut G2hConsumer,
                &'q mut crate::sandbox::dispatch::G2hBuffers,
            ),
        >,
        stats: &mut VcpuExitStats,
        #[cfg(all(gdb, not(loom)))] debug_armed: &mut bool,
    ) -> Result<Action> {
        let vp = id as u32;
        let layout = &self.image.layout;
        let arena = layout.get_transport_arena();
        let count = arena.num_vcpus();
        let base = scratch_base_gpa(layout.get_scratch_size());
        let offset = |gpa: Option<u64>| -> Result<usize> {
            usize::try_from(gpa.ok_or_else(|| new_error!("missing SMP arena slot"))? - base)
                .map_err(|_| new_error!("SMP arena offset overflows usize"))
        };

        #[cfg(all(gdb, not(loom)))]
        if let Some((dbg, _)) = self.debug.as_ref()
            && (dbg.is_enabled() || *debug_armed || dbg.has_dirty_regs(id))
        {
            let mut vcpu_dbg = WhpDebugVcpu {
                handle: self.handle,
                vp,
                debug_armed,
            };
            let _ = dbg.before_vcpu_enter(id, &mut vcpu_dbg, &self.epoch, self, &*self.kicks)?;
        }

        enum RunExit<M> {
            Msg(M),
            KickCancelled,
            KickRetry,
            Closed,
        }

        let mut cancelled = false;
        let result = worker.cycle(
            || {
                let outcome = control.with_partition_run(|| -> Result<RunExit<_>> {
                    let _active = self.kicks.arm_active(id);
                    if self.epoch.is_closed() {
                        return Ok(RunExit::Closed);
                    }
                    #[cfg(all(gdb, not(loom)))]
                    if let Some((dbg, _)) = self.debug.as_ref()
                        && dbg.should_yield_to_barrier(id)
                    {
                        return Ok(RunExit::KickCancelled);
                    }

                    let mut exit_context: WHV_RUN_VP_EXIT_CONTEXT = Default::default();
                    // SAFETY: `self.handle.0` is live for the duration of the epoch,
                    // `vp` is owned exclusively by this worker thread, and `exit_context`
                    // has `size_of::<WHV_RUN_VP_EXIT_CONTEXT>()` writable bytes.
                    unsafe {
                        WHvRunVirtualProcessor(
                            self.handle.0,
                            vp,
                            &mut exit_context as *mut _ as *mut c_void,
                            std::mem::size_of::<WHV_RUN_VP_EXIT_CONTEXT>() as u32,
                        )
                        .ok()
                        .map_err(|e| new_error!("WHvRunVirtualProcessor(vp={vp}): {e}"))?;
                    }
                    if exit_context.ExitReason == WHvRunVpExitReasonCanceled {
                        return Ok(if self.epoch.is_closed() {
                            RunExit::KickCancelled
                        } else {
                            RunExit::KickRetry
                        });
                    }
                    Ok(RunExit::Msg(exit_context))
                });
                match outcome {
                    Ok(inner) => inner,
                    Err(mem_err) => Err(mem_err.into()),
                }
            },
            |run_res, (queue, g2h_bufs)| {
                let access = || self.epoch.enter_window_copy();
                let exit_context = match run_res? {
                    RunExit::Msg(ctx) => ctx,
                    RunExit::KickCancelled => {
                        stats.kick_eintr_exits += 1;
                        cancelled = true;
                        return Ok(Action::Continue);
                    }
                    RunExit::KickRetry => {
                        stats.kick_eintr_exits += 1;
                        return Ok(Action::Continue);
                    }
                    RunExit::Closed => {
                        cancelled = true;
                        return Ok(Action::Continue);
                    }
                };
                stats.vm_exits += 1;
                match exit_context.ExitReason {
                    WHvRunVpExitReasonX64IoPortAccess => {
                        // SAFETY: `ExitReason == WHvRunVpExitReasonX64IoPortAccess`
                        // guarantees `Anonymous.IoPortAccess` is the active union arm.
                        let io = unsafe { exit_context.Anonymous.IoPortAccess };
                        // SAFETY: `AccessInfo` is a plain bitfield union.
                        let ai = unsafe { io.AccessInfo.Anonymous };
                        let is_write = ai.IsWrite() != 0;
                        let access_size = ai.AccessSize();
                        let string_op = ai.StringOp() != 0;
                        let rep_prefix = ai.RepPrefix() != 0;
                        let port = io.PortNumber;
                        if !is_write
                            || access_size != 4
                            || string_op
                            || rep_prefix
                            || port == FORBIDDEN_PIO_PORT
                        {
                            return Err(new_error!(
                                "unsupported WHP SMP I/O port {port:#x} on VP {id} \
                                 (write={is_write}, size={access_size}, str={string_op}, rep={rep_prefix})"
                            ));
                        }
                        let val_bytes = (io.Rax as u32).to_le_bytes();
                        let value = decode_x86_smp_port_value(port, &val_bytes)?;
                        let insn_len = u64::from(exit_context.VpContext._bitfield & 0xF);
                        let next_rip = exit_context.VpContext.Rip.wrapping_add(insn_len);
                        whp_set_vp_registers(
                            self.handle,
                            vp,
                            &[(
                                WHvX64RegisterRip,
                                Align16(WHV_REGISTER_VALUE { Reg64: next_rip }),
                            )],
                        )?;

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
                                other => new_error!("WHP SMP G2H: {other}"),
                            })?;
                            return Ok(Action::Continue);
                        }
                        if port == VmAction::Halt as u16 && id == 0 && (self.startup || value == 0)
                        {
                            stats.halt_exits += 1;
                            let regs = whp_read_common_regs(self.handle, 0)?;
                            return Ok(Action::Halt(regs));
                        }
                        if port == VmAction::StartVcpu as u16
                            && id == 0
                            && self.startup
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
                                        .ok_or_else(|| {
                                            new_error!("vCPU park deadline overflows")
                                        })?,
                                )
                            }));
                        }
                        if port == VmAction::SendIpi as u16 && (value >> 24) == 0 {
                            stats.send_ipi_exits += 1;
                            let target = value & 0xffff;
                            let online = self.online.load(Ordering::Acquire);
                            let mask = if target == 0xffff {
                                let _guard = access()?;
                                control.read::<u64>(offset(arena.ipi_control_addr(id))?)? as u8
                                    & online
                            } else if target < count as u32 && online & (1 << target) != 0 {
                                1 << target
                            } else {
                                return Err(new_error!("WHP IPI target {target} is offline"));
                            };
                            if !(32..=255).contains(&(value >> 16)) {
                                return Err(new_error!("invalid WHP IPI vector"));
                            }
                            for dest in 0..count {
                                if mask & (1 << dest) != 0 {
                                    if self.epoch.is_closed()
                                        && !self.epoch.is_finishing_or_settled()
                                    {
                                        return Err(
                                            crate::HyperlightError::ExecutionCanceledByHost(),
                                        );
                                    }
                                    let due = self.ipi_pacers[dest]
                                        .lock()
                                        .acquire(Instant::now(), self.deadline)
                                        .map_err(|_| new_error!("WHP SMP execution timed out"))?;
                                    if let Some(due) = due {
                                        self.epoch.pace_until(due)?;
                                    }
                                    if let Some((target_id, ap_worker)) = Partition::send_ipi(
                                        self.handle,
                                        &self.epoch,
                                        count,
                                        (value & 0xffff_0000) | dest as u32,
                                        stats,
                                    )? {
                                        self.pool.activate_dormant(target_id, ap_worker);
                                    }
                                }
                            }
                            return Ok(Action::Continue);
                        }
                        Err(new_error!(
                            "unexpected WHP SMP port {port} value {value:#x} on VP {id}"
                        ))
                    }
                    #[cfg(gdb)]
                    WHvRunVpExitReasonException => {
                        // SAFETY: `ExitReason == WHvRunVpExitReasonException`
                        // guarantees `Anonymous.VpException` is the active union arm.
                        let ex = unsafe { exit_context.Anonymous.VpException };
                        let mut dr6_out = [Align16(WHV_REGISTER_VALUE::default())];
                        whp_get_vp_registers(self.handle, vp, &[WHvX64RegisterDr6], &mut dr6_out)?;
                        // SAFETY: WHP populated `Reg64` for `WHvX64RegisterDr6`.
                        let dr6 = unsafe { dr6_out[0].0.Reg64 };
                        let exception = u32::from(ex.ExceptionType);
                        let reason = if exception == crate::hypervisor::gdb::arch::DB_EX_ID {
                            if dr6 & crate::hypervisor::gdb::arch::DR6_BS_FLAG_MASK != 0 {
                                VcpuStopReason::DoneStep
                            } else if dr6 & crate::hypervisor::gdb::arch::DR6_HW_BP_FLAGS_MASK != 0
                            {
                                VcpuStopReason::HwBp
                            } else {
                                VcpuStopReason::Unknown
                            }
                        } else if exception == crate::hypervisor::gdb::arch::BP_EX_ID {
                            VcpuStopReason::SwBp
                        } else {
                            VcpuStopReason::Unknown
                        };
                        Ok(Action::Debug(reason))
                    }
                    WHvRunVpExitReasonX64Halt => {
                        Err(new_error!("unexpected HLT instruction on WHP SMP VP {id}"))
                    }
                    WHvRunVpExitReasonMemoryAccess => {
                        // SAFETY: `ExitReason == WHvRunVpExitReasonMemoryAccess`
                        // guarantees `Anonymous.MemoryAccess` is the active union arm.
                        let gpa = unsafe { exit_context.Anonymous.MemoryAccess.Gpa };
                        Err(new_error!(
                            "unexpected WHP SMP GPA fault at {gpa:#x} on VP {id}"
                        ))
                    }
                    other => Err(new_error!(
                        "unexpected WHP SMP exit {other} at RIP={:#x} on VP {id}",
                        exit_context.VpContext.Rip
                    )),
                }
            },
        )?;
        if cancelled && self.epoch.is_closed() {
            return Err(crate::HyperlightError::ExecutionCanceledByHost());
        }
        result
    }

    fn run_ap<'q>(
        &self,
        id: u8,
        control: &HostSharedMemory,
        mut worker: Worker<
            '_,
            (
                &'q mut G2hConsumer,
                &'q mut crate::sandbox::dispatch::G2hBuffers,
            ),
        >,
        ap: &mut ApState,
        stats: &mut VcpuExitStats,
        #[cfg(all(gdb, not(loom)))] debug_armed: &mut bool,
    ) -> Result<ApContinuation> {
        let id_idx = usize::from(id);
        #[cfg(all(gdb, not(loom)))]
        let default_pt = self.image.layout.get_pt_base_gpa();
        #[cfg(all(gdb, not(loom)))]
        let _dbg_guard =
            DebugLoopGuard::enter(self.debug.as_ref().map(|(d, _)| d.as_ref()), id_idx);
        let abort = self.epoch.arm_abort_guard();

        if let ApContinuation::Parked { deadline } = ap.continuation {
            #[cfg(all(gdb, not(loom)))]
            if *debug_armed {
                WhpDebugVcpu {
                    handle: self.handle,
                    vp: u32::from(id),
                    debug_armed,
                }
                .apply_debug(false, false, &[None; 4])?;
            }
            #[cfg(all(gdb, not(loom)))]
            if let Some((dbg, _)) = self.debug.as_ref() {
                dbg.leave_for_park(
                    id_idx,
                    build_whp_parked_ap_snapshot(self.handle, id, ap, default_pt),
                );
            }
            match worker.wait_parked(deadline)? {
                ParkExit::Closed => {
                    worker.settle_and_stop_or_cancel(abort, || self.fence_all_non_kill())?;
                    return Ok(ApContinuation::Parked { deadline });
                }
                ParkExit::Woken | ParkExit::Deadline => {
                    install_ap_resume_regs(self.handle, id, ap)?;
                    ap.continuation = ApContinuation::RunningOrInterrupted;
                    if self.epoch.is_closed() {
                        worker.settle_and_stop_or_cancel(abort, || self.fence_all_non_kill())?;
                        return Ok(ApContinuation::RunningOrInterrupted);
                    }
                    #[cfg(all(gdb, not(loom)))]
                    if let Some((dbg, _)) = self.debug.as_ref() {
                        let mut vcpu_dbg = WhpDebugVcpu {
                            handle: self.handle,
                            vp: u32::from(id),
                            debug_armed,
                        };
                        if let Err(err) = dbg.reenter_from_park(
                            id_idx,
                            &mut vcpu_dbg,
                            &self.epoch,
                            self,
                            &*self.kicks,
                        ) {
                            if matches!(err, crate::HyperlightError::ExecutionCanceledByHost()) {
                                worker.settle_and_stop_or_cancel(abort, || {
                                    self.fence_all_non_kill()
                                })?;
                                return Ok(ApContinuation::RunningOrInterrupted);
                            }
                            return Err(err);
                        }
                    }
                }
            }
        }

        loop {
            match self.step(
                id_idx,
                control,
                None,
                &mut worker,
                stats,
                #[cfg(all(gdb, not(loom)))]
                debug_armed,
            ) {
                Ok(Action::Continue) => {
                    if self.epoch.is_closed() {
                        worker.settle_and_stop_or_cancel(abort, || self.fence_all_non_kill())?;
                        return Ok(ApContinuation::RunningOrInterrupted);
                    }
                }
                #[cfg(gdb)]
                Ok(Action::Debug(reason)) => {
                    #[cfg(not(loom))]
                    if let Some((dbg, _)) = self.debug.as_ref()
                        && dbg.is_enabled()
                    {
                        dbg.on_debug_exit(id_idx, reason, &*self.kicks);
                        if self.epoch.is_closed() {
                            worker
                                .settle_and_stop_or_cancel(abort, || self.fence_all_non_kill())?;
                            return Ok(ApContinuation::RunningOrInterrupted);
                        }
                        continue;
                    }
                    return Err(new_error!("unexpected WHP AP {id} debug exit: {reason:?}"));
                }
                Ok(Action::Park(deadline)) => {
                    ap.continuation = ApContinuation::Parked { deadline };
                    #[cfg(all(gdb, not(loom)))]
                    if *debug_armed {
                        WhpDebugVcpu {
                            handle: self.handle,
                            vp: u32::from(id),
                            debug_armed,
                        }
                        .apply_debug(false, false, &[None; 4])?;
                    }
                    #[cfg(all(gdb, not(loom)))]
                    if let Some((dbg, _)) = self.debug.as_ref() {
                        dbg.leave_for_park(
                            id_idx,
                            build_whp_parked_ap_snapshot(self.handle, id, ap, default_pt),
                        );
                    }
                    match worker.wait_parked(deadline)? {
                        ParkExit::Closed => {
                            worker
                                .settle_and_stop_or_cancel(abort, || self.fence_all_non_kill())?;
                            return Ok(ApContinuation::Parked { deadline });
                        }
                        ParkExit::Woken | ParkExit::Deadline => {
                            install_ap_resume_regs(self.handle, id, ap)?;
                            ap.continuation = ApContinuation::RunningOrInterrupted;
                            if self.epoch.is_closed() {
                                worker.settle_and_stop_or_cancel(abort, || {
                                    self.fence_all_non_kill()
                                })?;
                                return Ok(ApContinuation::RunningOrInterrupted);
                            }
                            #[cfg(all(gdb, not(loom)))]
                            if let Some((dbg, _)) = self.debug.as_ref() {
                                let mut vcpu_dbg = WhpDebugVcpu {
                                    handle: self.handle,
                                    vp: u32::from(id),
                                    debug_armed,
                                };
                                if let Err(err) = dbg.reenter_from_park(
                                    id_idx,
                                    &mut vcpu_dbg,
                                    &self.epoch,
                                    self,
                                    &*self.kicks,
                                ) {
                                    if matches!(
                                        err,
                                        crate::HyperlightError::ExecutionCanceledByHost()
                                    ) {
                                        worker.settle_and_stop_or_cancel(abort, || {
                                            self.fence_all_non_kill()
                                        })?;
                                        return Ok(ApContinuation::RunningOrInterrupted);
                                    }
                                    return Err(err);
                                }
                            }
                        }
                    }
                }
                Ok(Action::Halt(_)) | Ok(Action::Start(..)) => {
                    return Err(new_error!("unexpected BSP action on WHP AP {id}"));
                }
                Err(crate::HyperlightError::ExecutionCanceledByHost()) => {
                    worker.settle_and_stop_or_cancel(abort, || self.fence_all_non_kill())?;
                    return Ok(ApContinuation::RunningOrInterrupted);
                }
                Err(err) => {
                    #[cfg(all(gdb, not(loom)))]
                    if !matches!(err, crate::HyperlightError::ExecutionCanceledByHost())
                        && let Some((dbg, _)) = self.debug.as_ref()
                    {
                        let mut vcpu_dbg = WhpDebugVcpu {
                            handle: self.handle,
                            vp: u32::from(id),
                            debug_armed,
                        };
                        dbg.on_crash(id_idx, &mut vcpu_dbg, &self.epoch, self, &*self.kicks);
                        dbg.release_all_for_epoch_end();
                    }
                    return Err(err);
                }
            }
        }
    }
}

fn ap_worker_entry(
    id: u8,
    slot: &mut VcpuSlot,
    ctx: Arc<EpochContext>,
    worker: Worker<'static, ()>,
) -> Result<ApContinuation> {
    let ap = slot
        .ap
        .as_mut()
        .ok_or_else(|| new_error!("missing WHP AP {id} state"))?;
    let bound = worker.with_lease((&mut slot.queue, &mut slot.g2h_bufs));
    let cont = ctx.run_ap(
        id,
        &slot.scratch,
        bound,
        ap,
        &mut slot.stats,
        #[cfg(all(gdb, not(loom)))]
        &mut slot.debug_armed,
    )?;
    ap.continuation = cont;
    Ok(cont)
}

struct Machine {
    // Field order governs `Drop`: stop watchdog -> stop/join AP pool -> drop queue
    // windows -> drop `Partition` (which deletes `WHV_PARTITION_HANDLE` under write
    // lock BEFORE unmapping surrogate views and host memory).
    watchdog: SmpDeadlineWatchdog<WhpKicks>,
    pool: ApWorkerPool,
    cpus: Vec<VcpuSlot>,
    mailbox: HostSharedMemory,
    user_scratch: HostSharedMemory,
    host: HostSharedMemory,
    h2g: H2gConsumer,
    wakes: u8,
    next_cid: u32,
    dispatch: Option<(u64, u64)>,
    dormant_ap_epochs: u64,
    partition: Partition,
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
fn build_whp_smp_crashdump_context(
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

        let handle = self.partition.raw_handle()?;
        let mut threads = Vec::with_capacity(self.cpus.len());
        let mut root_pt = image.layout.get_pt_base_gpa();
        for (id, slot) in self.cpus.iter().enumerate() {
            if id != 0 && slot.ap.is_none() {
                continue;
            }
            let vp = id as u32;
            let mut regs = whp_read_common_regs(handle, vp)?;
            let sregs = whp_read_common_sregs(handle, vp)?;
            if let Some(ap) = slot.ap.as_ref()
                && matches!(ap.continuation, ApContinuation::Parked { .. })
            {
                regs.rip = ap.resume;
                regs.rsp = ap.stack;
                regs.rdi = id as u64;
                regs.rsi = ap.argument;
                regs.rflags = 2;
            }
            if id == 0 && (sregs.cr3 & 0x000f_ffff_ffff_f000) != 0 {
                root_pt = sregs.cr3 & 0x000f_ffff_ffff_f000;
            }
            let xsave = super::whp_read_xsave_for_crashdump(handle, vp)?;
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
            mailbox,
            user_scratch,
            host,
            h2g,
            partition,
            ..
        } = self;
        drop((watchdog, pool, cpus, mailbox, user_scratch, h2g));
        let (backing, _start_blocks) = partition.into_crash_backings()?;
        Some(RetainedCrashDump {
            threads,
            root_pt,
            backing,
            scratch: host,
            initrd,
        })
    }

    fn fold_stats_into(&self, dst: &mut KvmSmpExitStats) {
        dst.dormant_ap_epochs += self.dormant_ap_epochs;
        for cpu in &self.cpus {
            cpu.stats.fold_into(dst);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run(
        &mut self,
        op: (&SmpInterrupt, u64),
        image: &Arc<Image>,
        registry: &Arc<FunctionRegistry>,
        deadline: Instant,
        #[cfg(all(gdb, not(loom)))] initrd: Option<&Initrd>,
        #[cfg(all(gdb, not(loom)))] debug_session: Option<&Arc<SmpDebugSession>>,
    ) -> Result<CommonRegisters> {
        let startup = self.dispatch.is_none();
        let partition = &mut self.partition;
        let handle = partition.raw_handle()?;
        partition.kicks.reset_for_epoch()?;
        partition.reset_ipi_pacers();
        partition.epoch = Arc::new(Epoch::new(partition.count, &self.host)?);
        let dyn_kicks: Arc<dyn crate::hypervisor::epoch::EpochKicker> = partition.kicks.clone();
        op.0.activate(
            op.1,
            Arc::downgrade(&partition.epoch),
            Arc::downgrade(&dyn_kicks),
        )?;
        let epoch = partition.epoch.clone();

        let online = self
            .cpus
            .iter()
            .enumerate()
            .fold(1u8, |mask, (id, s)| mask | (u8::from(s.ap.is_some()) << id));

        #[cfg(all(gdb, not(loom)))]
        let debug_ctx = if let Some(dbg) = debug_session {
            if startup {
                dbg.reset_for_boot(image.layout.get_pt_base_gpa());
            }
            dbg.begin_epoch(Arc::downgrade(&dyn_kicks))?;
            if let Some(bases) = partition.image.as_ref().and_then(|b| b.debug_all_bases()) {
                if dbg.is_enabled() {
                    for (id, slot) in self.cpus.iter().enumerate().skip(1) {
                        if let Some(ap) = slot.ap.as_ref()
                            && matches!(ap.continuation, ApContinuation::Parked { .. })
                        {
                            dbg.record_ap_initialized(
                                id,
                                build_whp_parked_ap_snapshot(
                                    handle,
                                    id as u8,
                                    ap,
                                    image.layout.get_pt_base_gpa(),
                                ),
                            );
                        }
                    }
                }
                let mem = WhpDebugMem {
                    bases,
                    scratch_span: (self.host.base_addr(), self.host.mem_size()),
                    initrd_span: initrd.map(Initrd::debug_span),
                };
                Some((dbg.clone(), mem))
            } else {
                None
            }
        } else {
            None
        };

        let ctx = Arc::new(EpochContext {
            image: image.clone(),
            epoch: epoch.clone(),
            wake_slot: op.0.wake_slot().clone(),
            user_scratch: parking_lot::Mutex::new(self.user_scratch.clone()),
            kicks: partition.kicks.clone(),
            handle,
            ipi_pacers: partition.ipi_pacers.clone(),
            pool: self.pool.handle(),
            registry: registry.clone(),
            startup,
            online: AtomicU8::new(online),
            deadline,
            #[cfg(all(gdb, not(loom)))]
            debug: debug_ctx,
        });

        struct EpochRunGuard<'a> {
            cpus: &'a mut Vec<VcpuSlot>,
            pool: &'a ApWorkerPool,
            epoch: &'a Arc<Epoch>,
            kicks: &'a Arc<WhpKicks>,
            dormant_ap_epochs: &'a mut u64,
            count: usize,
            bsp: Option<VcpuSlot>,
            unstaged: [Option<VcpuSlot>; 8],
            watchdog_arm: Option<SmpWatchdogArmGuard<WhpKicks>>,
            clean_halt: bool,
            timed_out: bool,
            ap_error: Option<crate::HyperlightError>,
            ap_panic: Option<Box<dyn std::any::Any + Send + 'static>>,
        }

        impl EpochRunGuard<'_> {
            fn finish_reclaim(&mut self) {
                if let Some(mut arm) = self.watchdog_arm.take() {
                    self.timed_out |= arm.disarm();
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
                }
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
                        Some(ApRunOutcome::Completed(Err(e))) => {
                            if self.ap_error.is_none() {
                                self.ap_error = Some(e);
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
                    .take(self.count)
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
            .ok_or_else(|| new_error!("missing WHP BSP"))?;
        let mut guard = EpochRunGuard {
            cpus: &mut self.cpus,
            pool: &self.pool,
            epoch: &epoch,
            kicks: &partition.kicks,
            dormant_ap_epochs: &mut self.dormant_ap_epochs,
            count,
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
        let bsp_result = (|| -> Result<CommonRegisters> {
            for id in 1..count {
                let (is_offline, is_dormant_park) = {
                    let slot = guard.unstaged[id]
                        .as_ref()
                        .ok_or_else(|| new_error!("missing WHP AP {id}"))?;
                    let dormant = matches!(
                        slot.ap.as_ref().map(|a| a.continuation),
                        Some(ApContinuation::Parked { deadline: None })
                    ) && (self.wakes & (1 << id)) == 0;
                    (slot.ap.is_none(), dormant)
                };

                if is_offline || is_dormant_park {
                    if is_dormant_park {
                        epoch.register_dormant(id)?;
                    }
                    let slot = guard.unstaged[id]
                        .take()
                        .ok_or_else(|| new_error!("missing WHP AP {id}"))?;
                    guard.pool.stage_dormant(id, slot, ctx.clone())?;
                } else {
                    if (self.wakes & (1 << id)) != 0 {
                        epoch.wake_or_activate(id, None)?;
                    }
                    let ap_worker = epoch.admit_arc(id, ())?;
                    guard.pool.ensure_spawned(id)?;
                    let slot = guard.unstaged[id]
                        .take()
                        .ok_or_else(|| new_error!("missing WHP AP {id}"))?;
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
            let dyn_waker: Arc<dyn SmpEpochWaker> = ctx.clone();
            let _wake_guard = op.0.wake_slot().activate(Arc::downgrade(&dyn_waker));

            let bsp_slot = guard
                .bsp
                .as_mut()
                .ok_or_else(|| new_error!("missing WHP BSP"))?;
            if let Some((rip, rsp)) = self.dispatch {
                let regs = CommonRegisters {
                    rip,
                    rsp,
                    rflags: 2,
                    ..Default::default()
                };
                whp_write_common_regs(handle, 0, &regs)?;
            } else {
                let entry_rsp = SCRATCH_TOP_GVA as u64 + 1 - SCRATCH_TOP_EXN_STACK_OFFSET - 8;
                let bsp_regs = CommonRegisters {
                    rip: image.entry,
                    rsp: entry_rsp,
                    rdi: rand::random(),
                    rsi: page_size::get() as u64,
                    rflags: 2,
                    ..Default::default()
                };
                boot_long_mode(handle, 0, root, &bsp_regs, 0, image.cpl0_syscall_entry)?;
            }

            let mut worker = epoch.admit(0, (&mut bsp_slot.queue, &mut bsp_slot.g2h_bufs))?;
            #[cfg(all(gdb, not(loom)))]
            let _bsp_dbg_loop = DebugLoopGuard::enter(debug_session.map(|d| d.as_ref()), 0);
            let bsp_abort = epoch.arm_abort_guard();

            loop {
                let action = match ctx.step(
                    0,
                    &bsp_slot.scratch,
                    Some(&partition.scratch),
                    &mut worker,
                    &mut bsp_slot.stats,
                    #[cfg(all(gdb, not(loom)))]
                    &mut bsp_slot.debug_armed,
                ) {
                    Ok(action) => action,
                    Err(err) => {
                        #[cfg(all(gdb, not(loom)))]
                        if !matches!(err, crate::HyperlightError::ExecutionCanceledByHost())
                            && let Some((dbg, _)) = ctx.debug.as_ref()
                        {
                            let mut vcpu_dbg = WhpDebugVcpu {
                                handle,
                                vp: 0,
                                debug_armed: &mut bsp_slot.debug_armed,
                            };
                            dbg.on_crash(0, &mut vcpu_dbg, &ctx.epoch, &*ctx, &*ctx.kicks);
                        }
                        return Err(err);
                    }
                };
                match action {
                    Action::Halt(regs) => {
                        epoch.finish_runs(Instant::now() + Duration::from_secs(2), |mask| {
                            ctx.kicks.send(mask)
                        })?;
                        #[cfg(all(gdb, not(loom)))]
                        if let Some((dbg, _)) = ctx.debug.as_ref() {
                            dbg.release_all_for_epoch_end();
                        }
                        let settled = worker.settle_effects(|| ctx.fence_all_non_kill())?;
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
                        return Err(new_error!("unexpected WHP BSP debug exit: {reason:?}"));
                    }
                    Action::Start(id, block) => {
                        ctx.pool.start_offline(
                            id,
                            |slot| slot.ap.is_none(),
                            |slot, ap_ctx| {
                                let start = image.ap_start(id as u8, block)?;
                                let init_regs = start.initial_common_regs(id as u8);
                                boot_long_mode(
                                    ap_ctx.handle,
                                    id as u8,
                                    root,
                                    &init_regs,
                                    start.gs,
                                    image.cpl0_syscall_entry,
                                )?;
                                let ap_worker = ap_ctx.epoch.admit_arc(id, ())?;
                                let ap_state = ApState {
                                    resume: start.resume,
                                    stack: start.stack,
                                    argument: start.argument,
                                    continuation: ApContinuation::RunningOrInterrupted,
                                };
                                #[cfg(all(gdb, not(loom)))]
                                if let Some((dbg, _)) = ap_ctx.debug.as_ref() {
                                    dbg.record_ap_initialized(
                                        id,
                                        VcpuDebugSnapshot {
                                            regs: init_regs,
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
                        #[cfg(all(gdb, not(loom)))]
                        if let Some((dbg, _)) = ctx.debug.as_ref()
                            && (dbg.is_enabled() || bsp_slot.debug_armed)
                        {
                            let mut vcpu_dbg = WhpDebugVcpu {
                                handle,
                                vp: 0,
                                debug_armed: &mut bsp_slot.debug_armed,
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
                                    let mut vcpu_dbg = WhpDebugVcpu {
                                        handle,
                                        vp: 0,
                                        debug_armed: &mut bsp_slot.debug_armed,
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
            return Err(new_error!("WHP SMP execution timed out"));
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
        Ok(regs)
    }
}

impl Image {
    fn prepare_machine(
        &self,
        initrd: Option<&Initrd>,
        #[cfg(gdb)] enable_debug_intercepts: bool,
    ) -> Result<Machine> {
        let size = self.layout.get_scratch_size();
        let count = self.layout.get_transport_arena().num_vcpus();
        let gpa = scratch_base_gpa(size);
        let mut scratch = ExclusiveSharedMemory::new_for_gpa(size, gpa)?;
        self.initialize_scratch(&mut scratch)?;
        let (host, _) = scratch.build();
        let token = host.acquire_scratch_lease()?;
        let (g2h, h2g, start_blocks, ipi_controls, mailbox, user_scratch) =
            bind_smp_queues(&self.layout, &host, token)?;

        let partition = Partition::new(
            count,
            start_blocks,
            gpa,
            #[cfg(gdb)]
            enable_debug_intercepts,
        )?;
        let partition = self.attach(partition, initrd)?;

        let cpus = g2h
            .into_iter()
            .zip(ipi_controls)
            .map(|(queue, ipi_ctl)| VcpuSlot {
                scratch: ipi_ctl,
                queue,
                g2h_bufs: crate::sandbox::dispatch::G2hBuffers::default(),
                ap: None,
                stats: VcpuExitStats::default(),
                #[cfg(all(gdb, not(loom)))]
                debug_armed: false,
            })
            .collect();

        Ok(Machine {
            watchdog: SmpDeadlineWatchdog::new(),
            pool: ApPool::new(count - 1, ap_worker_entry),
            cpus,
            mailbox,
            user_scratch,
            host,
            h2g,
            wakes: 0,
            next_cid: 1,
            dispatch: None,
            dormant_ap_epochs: 0,
            partition,
        })
    }
}

pub(crate) struct SmpSandbox {
    initrd: Option<Initrd>,
    registry: Arc<FunctionRegistry>,
    #[cfg(crashdump)]
    last_crashdump: Option<RetainedCrashDump>,
    #[cfg(all(gdb, not(loom)))]
    debug_session: Option<Arc<SmpDebugSession>>,
    retired_stats: KvmSmpExitStats,
    // Drop `machine` before `image`.
    machine: Option<Machine>,
    image: Arc<Image>,
    #[allow(deprecated)]
    #[cfg_attr(not(crashdump), allow(dead_code))]
    cfg: SandboxConfiguration,
    interrupt: Arc<SmpInterrupt>,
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

impl SmpSandbox {
    #[allow(deprecated)]
    pub(crate) fn new(
        bytes: Vec<u8>,
        cfg: SandboxConfiguration,
        registry: FunctionRegistry,
        initrd: Option<(u64, SealedWhpSmpInitrd)>,
        cpl0_syscalls: bool,
    ) -> Result<Self> {
        #[cfg(gdb)]
        let mode = if cfg.get_guest_debug_info().is_some() {
            Privatization::DebugPrivate
        } else {
            Privatization::Eager
        };
        #[cfg(not(gdb))]
        let mode = Privatization::Eager;

        let image = Image::load(bytes, cfg, mode, cpl0_syscalls)?;
        let initrd = initrd
            .map(|(gpa, sealed)| image.attach_sealed_initrd(gpa, sealed))
            .transpose()?;
        let interrupt = Arc::new(SmpInterrupt::new());
        #[cfg(all(gdb, not(loom)))]
        let debug_session = cfg.get_guest_debug_info().and_then(|info| {
            let count = image.layout.get_transport_arena().num_vcpus();
            let session = SmpDebugSession::bind(info.port, count, image.layout.get_pt_base_gpa())?;
            interrupt.set_debug_session(Arc::downgrade(&session));
            Some(session)
        });

        Ok(Self {
            initrd,
            registry: Arc::new(registry),
            #[cfg(crashdump)]
            last_crashdump: None,
            #[cfg(all(gdb, not(loom)))]
            debug_session,
            retired_stats: KvmSmpExitStats::default(),
            machine: None,
            image: Arc::new(image),
            cfg,
            interrupt,
        })
    }

    pub(crate) fn registry(&self) -> &Arc<FunctionRegistry> {
        &self.registry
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

    pub(crate) fn ready(&self) -> bool {
        self.machine.is_some()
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
            tracing::error!("Failed to capture WHP SMP crashdump state");
            return;
        };
        match build_whp_smp_crashdump_context(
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
                    tracing::error!("Failed to write WHP SMP crashdump: {e:?}");
                }
            }
            Err(e) => tracing::error!("Failed to build WHP SMP crashdump context: {e:?}"),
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
                return Err(new_error!("missing WHP SMP image backing for crashdump"));
            };
            let (threads, root_pt) = machine.capture_crash_threads(&self.image)?;
            build_whp_smp_crashdump_context(
                &self.image,
                backing,
                &machine.host,
                self.initrd.as_ref(),
                threads,
                root_pt,
            )?
        } else if let Some(retained) = self.last_crashdump.as_ref() {
            build_whp_smp_crashdump_context(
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
        let _ = self.take_machine();
        #[cfg(crashdump)]
        {
            self.last_crashdump = None;
        }
        let mut crashed_machine = None;
        #[cfg(all(gdb, not(loom)))]
        let enable_debug_intercepts = self.debug_session.is_some();
        #[cfg(all(gdb, loom))]
        let enable_debug_intercepts = false;
        let outcome = self.interrupt.operation(|op_id| {
            let mut machine = self.image.prepare_machine(
                self.initrd.as_ref(),
                #[cfg(gdb)]
                enable_debug_intercepts,
            )?;
            let run_res = (|| -> Result<CommonRegisters> {
                let regs = machine.run(
                    (&self.interrupt, op_id),
                    &self.image,
                    &self.registry,
                    deadline,
                    #[cfg(all(gdb, not(loom)))]
                    self.initrd.as_ref(),
                    #[cfg(all(gdb, not(loom)))]
                    self.debug_session.as_ref(),
                )?;
                self.image
                    .validate_bsp_init(&machine.mailbox, regs.rax, regs.rsp)?;
                machine.dispatch = Some((regs.rax, regs.rsp));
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
                &self.registry,
                deadline,
                #[cfg(all(gdb, not(loom)))]
                self.initrd.as_ref(),
                #[cfg(all(gdb, not(loom)))]
                self.debug_session.as_ref(),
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
}
