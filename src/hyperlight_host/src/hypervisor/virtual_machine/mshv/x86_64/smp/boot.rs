// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The Hyperlight Authors.

//! Inline BSP + persistent `ApPool` execution engine, `SmpDeadlineWatchdog`,
//! multi-vCPU `crashdump`, and `SmpDebugSession` all-stop GDB for MSHV SMP.

#![allow(dead_code)]

use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};
use std::time::{Duration, Instant};

use hyperlight_common::flatbuffer_wrappers::function_call::FunctionCall;
use hyperlight_common::flatbuffer_wrappers::function_types::FunctionCallResult;
use hyperlight_common::layout::{SCRATCH_TOP_EXN_STACK_OFFSET, SCRATCH_TOP_GVA, scratch_base_gpa};
use hyperlight_common::outb::VmAction;
use mshv_bindings::{
    HV_STATUS_INVALID_HYPERCALL_CODE, HV_X64_REGISTER_CLASS_FLAGS, HV_X64_REGISTER_CLASS_GENERAL,
    HV_X64_REGISTER_CLASS_IP, StandardRegisters, get_gp_regs_field_ptr,
    hv_message_type_HVMSG_GPA_INTERCEPT, hv_message_type_HVMSG_HYPERCALL_INTERCEPT,
    hv_message_type_HVMSG_UNMAPPED_GPA, hv_message_type_HVMSG_X64_HALT,
    hv_message_type_HVMSG_X64_IO_PORT_INTERCEPT, hv_register_assoc,
    hv_register_name_HV_X64_REGISTER_RAX, hv_register_name_HV_X64_REGISTER_RFLAGS,
    hv_register_name_HV_X64_REGISTER_RIP, hv_register_value, set_gp_regs_field_ptr,
};
use mshv_ioctls::{Mshv, VcpuFd, VmFd};

use super::image::{Image, Initrd, Privatization, SealedMshvSmpInitrd};
use super::{MshvKicks, Partition, Registered, VcpuExitStats, boot_long_mode};
use crate::hypervisor::InterruptHandle;
use crate::hypervisor::epoch::{
    ApPool, ApPoolHandle, ApRunOutcome, Epoch, ParkExit, SmpEpochWaker, SmpInterrupt,
    SmpWakeHandle, SmpWakeSlot, Worker,
};
use crate::hypervisor::regs::CommonRegisters;
use crate::hypervisor::virtual_machine::x86_64::smp_common::{
    FORBIDDEN_PIO_PORT, SmpDeadlineWatchdog, SmpWatchdogArmGuard, decode_x86_smp_port_value,
};
use crate::mem::shared_mem::{ExclusiveSharedMemory, HostSharedMemory};
use crate::mem::virtq::{G2hConsumer, H2gConsumer, bind_smp_queues};
#[allow(deprecated)]
use crate::sandbox::SandboxConfiguration;
use crate::sandbox::host_funcs::FunctionRegistry;
use crate::sandbox::snapshot::paused::{
    FrozenContinuation, KvmSmpExitStats, X86_EFLAGS_RF, verify_scalar_out_hygiene,
};
use crate::{Result, new_error};

enum Action {
    Continue,
    Halt(StandardRegisters),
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
    last_continuation: Option<FrozenContinuation>,
}

fn install_ap_resume_regs(fd: &VcpuFd, id: u8, ap: &ApState) -> Result<()> {
    let mut regs = fd
        .get_regs()
        .map_err(|e| new_error!("read MSHV parked AP {id} regs: {e}"))?;
    regs.rip = ap.resume;
    regs.rsp = ap.stack;
    regs.rdi = u64::from(id);
    regs.rsi = ap.argument;
    regs.rflags = 2;
    fd.set_regs(&regs)
        .map_err(|e| new_error!("set MSHV resume regs on AP {id}: {e}"))
}

struct VcpuSlot {
    fd: VcpuFd,
    scratch: HostSharedMemory,
    queue: G2hConsumer,
    g2h_bufs: crate::sandbox::dispatch::G2hBuffers,
    ap: Option<ApState>,
    stats: VcpuExitStats,
}

type ApWorkerPool = ApPool<VcpuSlot, Arc<EpochContext>, ApContinuation>;
type ApWorkerPoolHandle = ApPoolHandle<VcpuSlot, Arc<EpochContext>, ApContinuation>;

struct EpochContext {
    image: Arc<Image>,
    epoch: Arc<Epoch>,
    wake_slot: Arc<SmpWakeSlot>,
    user_scratch: parking_lot::Mutex<HostSharedMemory>,
    kicks: Arc<MshvKicks>,
    vm: Arc<VmFd>,
    ipi_pacers: Arc<[parking_lot::Mutex<crate::hypervisor::epoch::IpiPacer>]>,
    pool: ApWorkerPoolHandle,
    registry: Arc<FunctionRegistry>,
    xcomp_bv: [u8; 8],
    startup: bool,
    online: AtomicU8,
    deadline: Instant,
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
        if let Some((target_id, ap_worker)) = Partition::send_ipi(
            &self.vm,
            &self.epoch,
            count,
            (u32::from(vector) << 16) | vcpu_id as u32,
            &mut stats,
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

impl EpochContext {
    fn fence_all_non_kill(&self) {
        self.wake_slot.clear();
        self.kicks.fence_non_kill();
    }
}

fn read_out_rdx_and_rflags(fd: &VcpuFd) -> Result<(u64, u64)> {
    // SAFETY: `p.0` points to this VP's kernel-mapped register page, read on its owning worker thread.
    if let Some(page) = fd
        .get_vp_reg_page()
        .filter(|p| unsafe { (*p.0).isvalid != 0 })
    {
        let vp_reg_page = page.0;
        // SAFETY: `isvalid != 0` guarantees `vp_reg_page` points to this VP's mapped
        // register page, read exclusively on the owning worker thread.
        unsafe {
            let rdx = get_gp_regs_field_ptr!(vp_reg_page, rdx);
            let rflags = (*vp_reg_page).__bindgen_anon_1.__bindgen_anon_1.rflags;
            Ok((rdx, rflags))
        }
    } else {
        let regs = fd
            .get_regs()
            .map_err(|e| new_error!("read MSHV regs for scalar OUT: {e}"))?;
        Ok((regs.rdx, regs.rflags))
    }
}

#[allow(clippy::too_many_arguments)]
fn retire_scalar_out(
    fd: &VcpuFd,
    image: &Image,
    id: usize,
    startup: bool,
    port: u16,
    rip: u64,
    instruction_length: u64,
    enforce_tf_hygiene: bool,
) -> Result<()> {
    let (rdx, rflags) = read_out_rdx_and_rflags(fd)?;
    let (decoded_len, _) = image.decode_scalar_out(rip, rdx, port, id, startup)?;
    if decoded_len != instruction_length {
        return Err(crate::HyperlightError::InvalidPausedMachine {
            reason: "MSHV scalar OUT instruction length differs from sealed .text encoding",
        });
    }
    if enforce_tf_hygiene {
        let dr7 = if port == VmAction::ParkVcpu as u16 {
            fd.get_debug_regs()
                .map_err(|e| new_error!("read MSHV DR7 for ParkVcpu hygiene: {e}"))?
                .dr7
        } else {
            0
        };
        verify_scalar_out_hygiene(rflags, port, dr7)?;
    }

    let next_rip = rip.wrapping_add(instruction_length);
    let next_rflags = rflags & !X86_EFLAGS_RF;
    if let Some(page) = fd
        .get_vp_reg_page()
        .filter(|p| unsafe { (*p.0).isvalid != 0 })
    {
        // SAFETY: `isvalid != 0` guarantees `page.0` points to this VP's mapped
        // register page, mutated exclusively on the owning worker thread.
        unsafe {
            (*page.0).__bindgen_anon_1.__bindgen_anon_1.rip = next_rip;
            let mut dirty = 1 << HV_X64_REGISTER_CLASS_IP;
            if next_rflags != rflags {
                (*page.0).__bindgen_anon_1.__bindgen_anon_1.rflags = next_rflags;
                dirty |= 1 << HV_X64_REGISTER_CLASS_FLAGS;
            }
            (*page.0).dirty |= dirty;
        }
        Ok(())
    } else if next_rflags != rflags {
        fd.set_reg(&[
            hv_register_assoc {
                name: hv_register_name_HV_X64_REGISTER_RIP,
                value: hv_register_value { reg64: next_rip },
                ..Default::default()
            },
            hv_register_assoc {
                name: hv_register_name_HV_X64_REGISTER_RFLAGS,
                value: hv_register_value { reg64: next_rflags },
                ..Default::default()
            },
        ])
        .map_err(|e| new_error!("write MSHV RIP/RFLAGS: {e}"))
    } else {
        fd.set_reg(&[hv_register_assoc {
            name: hv_register_name_HV_X64_REGISTER_RIP,
            value: hv_register_value { reg64: next_rip },
            ..Default::default()
        }])
        .map_err(|e| new_error!("write MSHV RIP: {e}"))
    }
}

fn reject_unexpected_hypercall(fd: &VcpuFd, rip: u64, instruction_length: u64) -> Result<()> {
    let next_rip = rip.wrapping_add(instruction_length);
    let status = u64::from(HV_STATUS_INVALID_HYPERCALL_CODE);
    if let Some(page) = fd
        .get_vp_reg_page()
        .filter(|p| unsafe { (*p.0).isvalid != 0 })
    {
        let vp_reg_page = page.0;
        set_gp_regs_field_ptr!(vp_reg_page, rax, status);
        // SAFETY: `isvalid != 0` guarantees `vp_reg_page` points to this VP's mapped
        // register page, mutated exclusively on the owning worker thread.
        unsafe {
            (*vp_reg_page).__bindgen_anon_1.__bindgen_anon_1.rip = next_rip;
            (*vp_reg_page).dirty |=
                (1 << HV_X64_REGISTER_CLASS_GENERAL) | (1 << HV_X64_REGISTER_CLASS_IP);
        }
        Ok(())
    } else {
        fd.set_reg(&[
            hv_register_assoc {
                name: hv_register_name_HV_X64_REGISTER_RAX,
                value: hv_register_value { reg64: status },
                ..Default::default()
            },
            hv_register_assoc {
                name: hv_register_name_HV_X64_REGISTER_RIP,
                value: hv_register_value { reg64: next_rip },
                ..Default::default()
            },
        ])
        .map_err(|e| new_error!("write MSHV hypercall status/RIP: {e}"))
    }
}

impl EpochContext {
    #[allow(clippy::too_many_arguments)]
    #[expect(
        non_upper_case_globals,
        reason = "mshv_bindings message constants use mixed case"
    )]
    fn step<'w, 'q>(
        &self,
        id: usize,
        fd: &VcpuFd,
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
        entered_guest: &mut bool,
    ) -> Result<Action> {
        self.kicks.require_unblocked()?;
        let layout = &self.image.layout;
        let arena = layout.get_transport_arena();
        let count = arena.num_vcpus();
        let base = scratch_base_gpa(layout.get_scratch_size());
        let offset = |gpa: Option<u64>| -> Result<usize> {
            usize::try_from(gpa.ok_or_else(|| new_error!("missing SMP arena slot"))? - base)
                .map_err(|_| new_error!("SMP arena offset overflows usize"))
        };

        enum RunExit<M> {
            Msg(M),
            KickCancelled,
            Closed,
        }

        let target_slot = &self.kicks.targets[id];
        let mut cancelled = false;
        let result = worker.cycle(
            || {
                let outcome = control.with_partition_run(|| -> Result<RunExit<_>> {
                    // SAFETY: `pthread_self` has no preconditions.
                    let tid = unsafe { libc::pthread_self() } as usize;
                    *target_slot.lock() = Some(tid);
                    let _registered = Registered(target_slot);
                    if self.epoch.is_closed() {
                        return Ok(RunExit::Closed);
                    }
                                        *entered_guest = true;
                    loop {
                        match fd.run() {
                            Ok(msg) => return Ok(RunExit::Msg(msg)),
                            Err(e) if e.errno() == libc::EINTR => {
                                return Ok(RunExit::KickCancelled);
                            }
                            Err(e) if e.errno() == libc::EAGAIN => {
                                if self.epoch.is_closed() {
                                    return Ok(RunExit::Closed);
                                }
                                continue;
                            }
                            Err(e) => {
                                return Err(new_error!("MSHV SMP vCPU {id} run failed: {e}"));
                            }
                        }
                    }
                });
                match outcome {
                    Ok(inner) => inner,
                    Err(mem_err) => Err(mem_err.into()),
                }
            },
            |run_res, (queue, g2h_bufs)| {
                let access = || self.epoch.enter_window_copy();
                let msg = match run_res? {
                    RunExit::Msg(msg) => msg,
                    RunExit::KickCancelled => {
                        stats.kick_eintr_exits += 1;
                        cancelled = true;
                        return Ok(Action::Continue);
                    }
                    RunExit::Closed => {
                        cancelled = true;
                        return Ok(Action::Continue);
                    }
                };
                stats.vm_exits += 1;
                match msg.header.message_type {
                    hv_message_type_HVMSG_X64_IO_PORT_INTERCEPT => {
                        let io_msg = msg
                            .to_ioport_info()
                            .map_err(|e| new_error!("decode MSHV SMP I/O intercept: {e}"))?;
                        let is_write = io_msg.header.intercept_access_type != 0;
                        // SAFETY: `access_info` is a plain integer/bitfield union populated by MSHV.
                        let (access_size, string_op, rep_prefix) = unsafe {
                            let ai = io_msg.access_info.__bindgen_anon_1;
                            (
                                ai.access_size(),
                                ai.string_op(),
                                (io_msg.access_info.as_uint8 & (1 << 4)) != 0,
                            )
                        };
                        let port = io_msg.port_number;
                        if !is_write
                            || access_size != 4
                            || string_op != 0
                            || rep_prefix
                            || port == FORBIDDEN_PIO_PORT
                        {
                            return Err(new_error!(
                                "unsupported MSHV SMP I/O port {port:#x} on vCPU {id} \
                                 (write={is_write}, size={access_size}, str={string_op}, rep={rep_prefix})"
                            ));
                        }
                        let val_bytes = (io_msg.rax as u32).to_le_bytes();
                        let value = decode_x86_smp_port_value(port, &val_bytes)?;
                        let insn_len = u64::from(io_msg.header.instruction_length());
                                                                        let enforce_tf_hygiene = true;
                        retire_scalar_out(
                            fd,
                            &self.image,
                            id,
                            self.startup,
                            port,
                            io_msg.header.rip,
                            insn_len,
                            enforce_tf_hygiene,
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
                                other => new_error!("MSHV SMP G2H: {other}"),
                            })?;
                            return Ok(Action::Continue);
                        }
                        if port == VmAction::Halt as u16 && id == 0 && (self.startup || value == 0)
                        {
                            stats.halt_exits += 1;
                            let regs = fd
                                .get_regs()
                                .map_err(|e| new_error!("read MSHV BSP halt regs: {e}"))?;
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
                                return Err(new_error!("MSHV IPI target {target} is offline"));
                            };
                            if !(32..=255).contains(&(value >> 16)) {
                                return Err(new_error!("invalid MSHV IPI vector"));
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
                                        .map_err(|_| new_error!("MSHV SMP execution timed out"))?;
                                    if let Some(due) = due {
                                        self.epoch.pace_until(due)?;
                                    }
                                    if let Some((target_id, ap_worker)) = Partition::send_ipi(
                                        &self.vm,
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
                            "unexpected MSHV SMP port {port} value {value:#x} on vCPU {id}"
                        ))
                    }
                                        hv_message_type_HVMSG_HYPERCALL_INTERCEPT => {
                        let hc_msg = msg
                            .to_hypercall_intercept_info()
                            .map_err(|e| new_error!("decode MSHV hypercall intercept: {e}"))?;
                        let insn_len = u64::from(hc_msg.header.instruction_length());
                        reject_unexpected_hypercall(fd, hc_msg.header.rip, insn_len)?;
                        Ok(Action::Continue)
                    }
                    hv_message_type_HVMSG_X64_HALT => {
                        Err(new_error!("unexpected HLT instruction on MSHV SMP vCPU {id}"))
                    }
                    hv_message_type_HVMSG_UNMAPPED_GPA | hv_message_type_HVMSG_GPA_INTERCEPT => {
                        let mem_info = msg.to_memory_info();
                        let gpa = mem_info.map(|m| m.guest_physical_address).unwrap_or(0);
                        Err(new_error!(
                            "unexpected MSHV SMP GPA fault at {gpa:#x} on vCPU {id}"
                        ))
                    }
                    other => Err(new_error!(
                        "unexpected MSHV SMP exit {other:?} on vCPU {id}"
                    )),
                }
            },
        )?;
        if cancelled && self.epoch.is_closed() {
            return Err(crate::HyperlightError::ExecutionCanceledByHost());
        }
        result
    }

    #[allow(clippy::too_many_arguments)]
    fn run_ap<'q>(
        &self,
        id: u8,
        fd: &VcpuFd,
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
    ) -> Result<ApContinuation> {
        let id_idx = usize::from(id);
        let abort = self.epoch.arm_abort_guard();
        let mut installed_without_entry = matches!(
            ap.last_continuation,
            Some(FrozenContinuation::ClaimedWakeInstalled)
        );
        let finish_non_park = |ap: &mut ApState, without_entry: bool| -> ApContinuation {
            ap.continuation = ApContinuation::RunningOrInterrupted;
            ap.last_continuation = Some(if without_entry {
                FrozenContinuation::ClaimedWakeInstalled
            } else {
                FrozenContinuation::RunningOrInterrupted
            });
            ApContinuation::RunningOrInterrupted
        };

        if let ApContinuation::Parked { deadline } = ap.continuation {
            match worker.wait_parked(deadline)? {
                ParkExit::Closed => {
                    worker.settle_and_stop_or_cancel(abort, || self.fence_all_non_kill())?;
                    ap.last_continuation =
                        Some(FrozenContinuation::RetiredParkUnclaimed { deadline });
                    return Ok(ApContinuation::Parked { deadline });
                }
                ParkExit::Woken | ParkExit::Deadline => {
                    install_ap_resume_regs(fd, id, ap)?;
                    ap.continuation = ApContinuation::RunningOrInterrupted;
                    installed_without_entry = true;
                    if self.epoch.is_closed() {
                        worker.settle_and_stop_or_cancel(abort, || self.fence_all_non_kill())?;
                        return Ok(finish_non_park(ap, true));
                    }
                }
            }
        }

        loop {
            let mut entered_guest = false;
            let step_res = self.step(
                id_idx,
                fd,
                control,
                None,
                &mut worker,
                stats,
                &mut entered_guest,
            );
            if entered_guest {
                installed_without_entry = false;
            }
            match step_res {
                Ok(Action::Continue) => {
                    if self.epoch.is_closed() {
                        worker.settle_and_stop_or_cancel(abort, || self.fence_all_non_kill())?;
                        return Ok(finish_non_park(ap, installed_without_entry));
                    }
                }
                Ok(Action::Park(deadline)) => {
                    ap.continuation = ApContinuation::Parked { deadline };
                    match worker.wait_parked(deadline)? {
                        ParkExit::Closed => {
                            worker
                                .settle_and_stop_or_cancel(abort, || self.fence_all_non_kill())?;
                            ap.last_continuation =
                                Some(FrozenContinuation::RetiredParkUnclaimed { deadline });
                            return Ok(ApContinuation::Parked { deadline });
                        }
                        ParkExit::Woken | ParkExit::Deadline => {
                            install_ap_resume_regs(fd, id, ap)?;
                            ap.continuation = ApContinuation::RunningOrInterrupted;
                            installed_without_entry = true;
                            if self.epoch.is_closed() {
                                worker.settle_and_stop_or_cancel(abort, || {
                                    self.fence_all_non_kill()
                                })?;
                                return Ok(finish_non_park(ap, true));
                            }
                        }
                    }
                }
                Ok(Action::Halt(_)) | Ok(Action::Start(..)) => {
                    return Err(new_error!("unexpected BSP action on MSHV AP {id}"));
                }
                Err(crate::HyperlightError::ExecutionCanceledByHost()) => {
                    worker.settle_and_stop_or_cancel(abort, || self.fence_all_non_kill())?;
                    return Ok(finish_non_park(ap, installed_without_entry));
                }
                Err(err) => {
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
        .ok_or_else(|| new_error!("missing AP {id} state"))?;
    let bound = worker.with_lease((&mut slot.queue, &mut slot.g2h_bufs));
    let cont = ctx.run_ap(id, &slot.fd, &slot.scratch, bound, ap, &mut slot.stats)?;
    ap.continuation = cont;
    Ok(cont)
}

struct Machine {
    // Field order governs `Drop`: stop watchdog -> stop AP pool -> close `VcpuFd`s ->
    // drop queue windows -> drop `Partition` (`VmFd` before host memory).
    watchdog: SmpDeadlineWatchdog<MshvKicks>,
    pool: ApWorkerPool,
    continuations: Vec<Option<FrozenContinuation>>,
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

impl Machine {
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
        #[cfg(test)] wait_for_park: bool,
    ) -> Result<StandardRegisters> {
        let startup = self.dispatch.is_none();
        let partition = &mut self.partition;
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

        let ctx = Arc::new(EpochContext {
            image: image.clone(),
            epoch: epoch.clone(),
            wake_slot: op.0.wake_slot().clone(),
            user_scratch: parking_lot::Mutex::new(self.user_scratch.clone()),
            kicks: partition.kicks.clone(),
            vm: partition.vm.clone(),
            ipi_pacers: partition.ipi_pacers.clone(),
            pool: self.pool.handle(),
            registry: registry.clone(),
            xcomp_bv: partition.xcomp_bv,
            startup,
            online: AtomicU8::new(online),
            deadline,
        });

        struct EpochRunGuard<'a> {
            cpus: &'a mut Vec<VcpuSlot>,
            pool: &'a ApWorkerPool,
            epoch: &'a Arc<Epoch>,
            kicks: &'a Arc<MshvKicks>,
            dormant_ap_epochs: &'a mut u64,
            count: usize,
            bsp: Option<VcpuSlot>,
            unstaged: [Option<VcpuSlot>; 8],
            watchdog_arm: Option<SmpWatchdogArmGuard<MshvKicks>>,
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
            .ok_or_else(|| new_error!("missing MSHV BSP"))?;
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

        let root = image.layout.get_pt_base_gpa();
        let bsp_result = (|| -> Result<StandardRegisters> {
            for id in 1..count {
                let (is_offline, is_dormant_park) = {
                    let slot = guard.unstaged[id]
                        .as_ref()
                        .ok_or_else(|| new_error!("missing MSHV AP {id}"))?;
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
                        .ok_or_else(|| new_error!("missing MSHV AP {id}"))?;
                    guard.pool.stage_dormant(id, slot, ctx.clone())?;
                } else {
                    if (self.wakes & (1 << id)) != 0 {
                        epoch.wake_or_activate(id, None)?;
                    }
                    let ap_worker = epoch.admit_arc(id, ())?;
                    guard.pool.ensure_spawned(id)?;
                    let slot = guard.unstaged[id]
                        .take()
                        .ok_or_else(|| new_error!("missing MSHV AP {id}"))?;
                    guard.pool.stage_running(id, slot, ctx.clone(), ap_worker)?;
                }
            }

            let arm_watchdog = true;
            if arm_watchdog {
                guard.watchdog_arm = Some(self.watchdog.arm(deadline, &epoch, &partition.kicks)?);
            }
            let dyn_waker: Arc<dyn SmpEpochWaker> = ctx.clone();
            let _wake_guard = op.0.wake_slot().activate(Arc::downgrade(&dyn_waker));

            let bsp_slot = guard
                .bsp
                .as_mut()
                .ok_or_else(|| new_error!("missing MSHV BSP"))?;
            if let Some((rip, rsp)) = self.dispatch {
                let regs = StandardRegisters {
                    rip,
                    rsp,
                    rflags: 2,
                    ..Default::default()
                };
                bsp_slot
                    .fd
                    .set_regs(&regs)
                    .map_err(|e| new_error!("set MSHV BSP dispatch regs: {e}"))?;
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
                boot_long_mode(
                    &bsp_slot.fd,
                    partition.xcomp_bv,
                    0,
                    root,
                    &bsp_regs,
                    0,
                    image.cpl0_syscall_entry,
                )?;
            }

            let mut worker = epoch.admit(0, (&mut bsp_slot.queue, &mut bsp_slot.g2h_bufs))?;
            let bsp_abort = epoch.arm_abort_guard();

            loop {
                let mut bsp_entered = false;
                let action = match ctx.step(
                    0,
                    &bsp_slot.fd,
                    &bsp_slot.scratch,
                    Some(&partition.scratch),
                    &mut worker,
                    &mut bsp_slot.stats,
                    &mut bsp_entered,
                ) {
                    Ok(action) => action,
                    Err(err) => {
                        return Err(err);
                    }
                };
                match action {
                    Action::Halt(regs) => {
                        #[cfg(all(test, not(loom)))]
                        if wait_for_park {
                            epoch.wait_for_parked_aps(
                                ctx.online.load(Ordering::Acquire) & !1,
                                deadline,
                            )?;
                        }
                        epoch.finish_runs(Instant::now() + Duration::from_secs(2), |mask| {
                            ctx.kicks.send(mask)
                        })?;
                        let settled = worker.settle_effects(|| ctx.fence_all_non_kill())?;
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
                                let start = image.ap_start(id as u8, block)?;
                                let init_regs = start.initial_common_regs(id as u8);
                                boot_long_mode(
                                    &slot.fd,
                                    ap_ctx.xcomp_bv,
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
                                    last_continuation: Some(
                                        FrozenContinuation::RunningOrInterrupted,
                                    ),
                                };
                                slot.ap = Some(ap_state);
                                ap_ctx.online.fetch_or(1 << id, Ordering::Release);
                                Ok(ap_worker)
                            },
                        )?;
                    }
                    Action::Park(deadline) => match worker.wait_parked(deadline)? {
                        ParkExit::Closed => {
                            return Err(crate::HyperlightError::ExecutionCanceledByHost());
                        }
                        ParkExit::Woken | ParkExit::Deadline => {
                            if epoch.is_closed() {
                                return Err(crate::HyperlightError::ExecutionCanceledByHost());
                            }
                        }
                    },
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
            return Err(new_error!("MSHV SMP execution timed out"));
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

impl Image {
    #[allow(deprecated)]
    fn prepare_machine(
        &self,
        mshv: &Mshv,
        cfg: &SandboxConfiguration,
        initrd: Option<&Initrd>,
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

        let (partition, fds) = Partition::new(mshv, count, start_blocks, gpa, cfg)?;
        let partition = self.attach(partition, initrd)?;

        let cpus = fds
            .into_iter()
            .zip(g2h)
            .zip(ipi_controls)
            .map(|((fd, queue), ipi_ctl)| VcpuSlot {
                fd,
                scratch: ipi_ctl,
                queue,
                g2h_bufs: crate::sandbox::dispatch::G2hBuffers::default(),
                ap: None,
                stats: VcpuExitStats::default(),
            })
            .collect();

        Ok(Machine {
            watchdog: SmpDeadlineWatchdog::new(),
            pool: ApPool::new(count - 1, ap_worker_entry),
            continuations: vec![None; count],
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
    #[cfg(test)]
    pub(super) wait_for_park: bool,
    retired_stats: KvmSmpExitStats,
    // Drop `machine` before `image` and `mshv`.
    machine: Option<Machine>,
    image: Arc<Image>,
    mshv: Mshv,
    #[allow(deprecated)]
    cfg: SandboxConfiguration,
    interrupt: Arc<SmpInterrupt>,
}

impl Drop for SmpSandbox {
    fn drop(&mut self) {
        self.interrupt.mark_dropped();
    }
}

impl SmpSandbox {
    #[allow(deprecated)]
    pub(crate) fn new(
        bytes: Vec<u8>,
        cfg: SandboxConfiguration,
        registry: FunctionRegistry,
        initrd: Option<(u64, SealedMshvSmpInitrd)>,
        cpl0_syscalls: bool,
    ) -> Result<Self> {
        let mode = Privatization::Eager;

        let image = Image::load(bytes, cfg, mode, cpl0_syscalls)?;
        let mshv = Mshv::new().map_err(|e| new_error!("open /dev/mshv: {e}"))?;
        let initrd = initrd
            .map(|(gpa, sealed)| image.attach_sealed_initrd(gpa, sealed))
            .transpose()?;
        let interrupt = Arc::new(SmpInterrupt::new());

        Ok(Self {
            initrd,
            registry: Arc::new(registry),
            #[cfg(test)]
            wait_for_park: false,
            retired_stats: KvmSmpExitStats::default(),
            machine: None,
            image: Arc::new(image),
            mshv,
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

    pub(crate) fn boot(&mut self, deadline: Instant) -> Result<StandardRegisters> {
        let _ = self.take_machine();
        let mut crashed_machine = None;
        let outcome = self.interrupt.operation(|op_id| {
            let mut machine =
                self.image
                    .prepare_machine(&self.mshv, &self.cfg, self.initrd.as_ref())?;
            let run_res = (|| -> Result<StandardRegisters> {
                let regs = machine.run(
                    (&self.interrupt, op_id),
                    &self.image,
                    &self.registry,
                    deadline,
                    #[cfg(test)]
                    self.wait_for_park,
                )?;
                self.image
                    .validate_bsp_init(&machine.mailbox, regs.rax, regs.rsp)?;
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
}
