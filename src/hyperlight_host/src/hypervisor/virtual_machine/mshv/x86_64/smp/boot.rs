// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The Hyperlight Authors.

//! Inline BSP + persistent `ApPool` execution engine, `SmpDeadlineWatchdog`,
//! multi-vCPU `crashdump`, and `SmpDebugSession` all-stop GDB for MSHV SMP.

use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};
use std::time::{Duration, Instant};

use hyperlight_common::flatbuffer_wrappers::function_call::FunctionCall;
use hyperlight_common::flatbuffer_wrappers::function_types::FunctionCallResult;
use hyperlight_common::layout::{SCRATCH_TOP_EXN_STACK_OFFSET, SCRATCH_TOP_GVA, scratch_base_gpa};
use hyperlight_common::outb::VmAction;
use mshv_bindings::{
    DebugRegisters, HV_STATUS_INVALID_HYPERCALL_CODE, HV_X64_REGISTER_CLASS_FLAGS,
    HV_X64_REGISTER_CLASS_GENERAL, HV_X64_REGISTER_CLASS_IP, LapicState, StandardRegisters, XSave,
    get_gp_regs_field_ptr, hv_message_type_HVMSG_GPA_INTERCEPT,
    hv_message_type_HVMSG_HYPERCALL_INTERCEPT, hv_message_type_HVMSG_UNMAPPED_GPA,
    hv_message_type_HVMSG_X64_HALT, hv_message_type_HVMSG_X64_IO_PORT_INTERCEPT,
    hv_partition_property_code_HV_PARTITION_PROPERTY_REFERENCE_TIME, hv_register_assoc,
    hv_register_name_HV_REGISTER_GUEST_OS_ID, hv_register_name_HV_REGISTER_REFERENCE_TSC,
    hv_register_name_HV_X64_REGISTER_HYPERCALL, hv_register_name_HV_X64_REGISTER_RAX,
    hv_register_name_HV_X64_REGISTER_RFLAGS, hv_register_name_HV_X64_REGISTER_RIP,
    hv_register_name_HV_X64_REGISTER_TSC, hv_register_name_HV_X64_REGISTER_TSC_ADJUST,
    hv_register_value, set_gp_regs_field_ptr,
};
use mshv_ioctls::{Mshv, VcpuFd, VmFd};

use super::image::{Image, Initrd, Privatization, SealedMshvSmpInitrd};
use super::{MshvKicks, Partition, Registered, VcpuExitStats, boot_long_mode};
use crate::hypervisor::InterruptHandle;
use crate::hypervisor::epoch::{
    ApPool, ApPoolHandle, ApRunOutcome, Epoch, EpochKicker, ParkExit, SmpEpochWaker, SmpInterrupt,
    SmpWakeHandle, SmpWakeSlot, Worker,
};
#[cfg(gdb)]
use crate::hypervisor::gdb::VcpuStopReason;
#[cfg(all(gdb, not(loom)))]
use crate::hypervisor::gdb::smp::{
    SmpDebugMemOps, SmpDebugSession, SmpDebugVcpuOps, VcpuDebugSnapshot,
};
#[cfg(all(gdb, not(loom)))]
use crate::hypervisor::regs::CommonFpu;
#[cfg(crashdump)]
use crate::hypervisor::regs::CommonSpecialRegisters;
use crate::hypervisor::regs::{CommonRegisters, MSR_TSC_DEADLINE};
use crate::hypervisor::virtual_machine::x86_64::smp_common::{
    FORBIDDEN_PIO_PORT, SmpDeadlineWatchdog, SmpWatchdogArmGuard, decode_x86_smp_port_value,
};
#[cfg(any(crashdump, all(gdb, not(loom))))]
use crate::mem::shared_mem::SharedMemory;
use crate::mem::shared_mem::{ExclusiveSharedMemory, FrozenScratch, HostSharedMemory};
use crate::mem::virtq::{G2hConsumer, H2gConsumer, bind_smp_queues};
#[allow(deprecated)]
use crate::sandbox::SandboxConfiguration;
use crate::sandbox::host_funcs::FunctionRegistry;
#[cfg(all(gdb, not(loom)))]
use crate::sandbox::snapshot::paused::verify_park_hygiene;
use crate::sandbox::snapshot::paused::{
    ContinuationTag, FrozenContinuation, KvmSmpExitStats, MSHV_STOPPED_MOVE_MSR_MANIFEST,
    MT_PAUSED_MACHINE_CONFIG_V1, MT_PAUSED_MACHINE_IMAGE_V1, MT_PAUSED_MACHINE_SCRATCH_V1,
    PAUSED_MACHINE_FORMAT_VERSION, PausedBackendKind, PausedBackendState, PausedDebugRegs,
    PausedMachine, PausedMachineConfig, PausedMachineInner, PausedMshvVcpuState, PausedMsrEntry,
    StoppedMoveGuestProfile, X86_EFLAGS_RF, verify_no_open_external_resources,
    verify_scalar_out_hygiene,
};
use crate::{Result, new_error};

#[cfg(all(test, not(loom)))]
mod paused_e2e;

#[cfg(gdb)]
use mshv_bindings::{FloatingPointUnit, hv_message_type_HVMSG_X64_EXCEPTION_INTERCEPT};

enum Action {
    Continue,
    #[cfg(gdb)]
    Debug(VcpuStopReason),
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
    #[cfg(all(gdb, not(loom)))]
    debug_armed: bool,
}

type ApWorkerPool = ApPool<VcpuSlot, Arc<EpochContext>, ApContinuation>;
type ApWorkerPoolHandle = ApPoolHandle<VcpuSlot, Arc<EpochContext>, ApContinuation>;

#[cfg(all(gdb, not(loom)))]
struct MshvDebugMem {
    bases: Box<[usize]>,
    scratch_span: (usize, usize),
    initrd_span: Option<(u64, usize, usize)>,
}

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
    #[cfg(all(gdb, not(loom)))]
    debug: Option<(Arc<SmpDebugSession>, MshvDebugMem)>,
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
struct MshvDebugVcpu<'a> {
    fd: &'a VcpuFd,
    debug_armed: &'a mut bool,
}

#[cfg(all(gdb, not(loom)))]
impl SmpDebugVcpuOps for MshvDebugVcpu<'_> {
    fn read_state(&mut self) -> Result<(CommonRegisters, CommonFpu, u64)> {
        let regs = self
            .fd
            .get_regs()
            .map_err(|e| new_error!("read MSHV vCPU regs for GDB: {e}"))?;
        let fpu = self
            .fd
            .get_fpu()
            .map_err(|e| new_error!("read MSHV vCPU FPU for GDB: {e}"))?;
        let sregs = self
            .fd
            .get_sregs()
            .map_err(|e| new_error!("read MSHV vCPU sregs for GDB: {e}"))?;
        Ok((
            CommonRegisters::from(&regs),
            CommonFpu::from(&fpu),
            sregs.cr3 & 0x000f_ffff_ffff_f000,
        ))
    }

    fn write_state(&mut self, regs: &CommonRegisters, fpu: &CommonFpu) -> Result<()> {
        let mregs: StandardRegisters = regs.into();
        let mfpu: FloatingPointUnit = fpu.into();
        self.fd
            .set_regs(&mregs)
            .map_err(|e| new_error!("write MSHV vCPU regs for GDB: {e}"))?;
        self.fd
            .set_fpu(&mfpu)
            .map_err(|e| new_error!("write MSHV vCPU FPU for GDB: {e}"))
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
        let mut dregs = DebugRegisters::default();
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
        self.fd
            .set_debug_regs(&dregs)
            .map_err(|e| new_error!("set MSHV vCPU debug regs for GDB: {e}"))?;
        let mut regs = self
            .fd
            .get_regs()
            .map_err(|e| new_error!("read MSHV vCPU regs for TF: {e}"))?;
        if enabled && single_step {
            regs.rflags |= 1 << 8;
        } else {
            regs.rflags &= !(1 << 8);
        }
        self.fd
            .set_regs(&regs)
            .map_err(|e| new_error!("write MSHV vCPU regs for TF: {e}"))?;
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
fn build_mshv_parked_ap_snapshot(
    fd: &VcpuFd,
    id: u8,
    ap: &ApState,
    default_root_pt: u64,
) -> VcpuDebugSnapshot {
    let mut mregs = fd.get_regs().unwrap_or_default();
    mregs.rip = ap.resume;
    mregs.rsp = ap.stack;
    mregs.rdi = u64::from(id);
    mregs.rsi = ap.argument;
    mregs.rflags = 2;
    let fpu = fd
        .get_fpu()
        .map(|f| CommonFpu::from(&f))
        .unwrap_or_default();
    let root_pt = fd
        .get_sregs()
        .map(|s| {
            let masked = s.cr3 & 0x000f_ffff_ffff_f000;
            if masked != 0 { masked } else { default_root_pt }
        })
        .unwrap_or(default_root_pt);
    VcpuDebugSnapshot {
        regs: CommonRegisters::from(&mregs),
        fpu,
        root_pt,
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
        #[cfg(all(gdb, not(loom)))] debug_armed: &mut bool,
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

        #[cfg(all(gdb, not(loom)))]
        if let Some((dbg, _)) = self.debug.as_ref()
            && (dbg.is_enabled() || *debug_armed || dbg.has_dirty_regs(id))
        {
            let mut vcpu_dbg = MshvDebugVcpu { fd, debug_armed };
            let _ = dbg.before_vcpu_enter(id, &mut vcpu_dbg, &self.epoch, self, &*self.kicks)?;
        }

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
                    #[cfg(all(gdb, not(loom)))]
                    if let Some((dbg, _)) = self.debug.as_ref()
                        && dbg.should_yield_to_barrier(id)
                    {
                        return Ok(RunExit::KickCancelled);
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
                        #[cfg(all(gdb, not(loom)))]
                        let enforce_tf_hygiene = !*debug_armed;
                        #[cfg(not(all(gdb, not(loom))))]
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
                    #[cfg(gdb)]
                    hv_message_type_HVMSG_X64_EXCEPTION_INTERCEPT => {
                        let ex_info = msg
                            .to_exception_info()
                            .map_err(|e| new_error!("decode MSHV exception intercept: {e}"))?;
                        let DebugRegisters { dr6, .. } = fd
                            .get_debug_regs()
                            .map_err(|e| new_error!("read MSHV DR6: {e}"))?;
                        let exception = u32::from(ex_info.exception_vector);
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
        #[cfg(all(gdb, not(loom)))] debug_armed: &mut bool,
    ) -> Result<ApContinuation> {
        let id_idx = usize::from(id);
        #[cfg(all(gdb, not(loom)))]
        let default_pt = self.image.layout.get_pt_base_gpa();
        #[cfg(all(gdb, not(loom)))]
        let _dbg_guard =
            DebugLoopGuard::enter(self.debug.as_ref().map(|(d, _)| d.as_ref()), id_idx);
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
            #[cfg(all(gdb, not(loom)))]
            if *debug_armed {
                MshvDebugVcpu { fd, debug_armed }.apply_debug(false, false, &[None; 4])?;
            }
            #[cfg(all(gdb, not(loom)))]
            if let Some((dbg, _)) = self.debug.as_ref() {
                dbg.leave_for_park(
                    id_idx,
                    build_mshv_parked_ap_snapshot(fd, id, ap, default_pt),
                );
            }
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
                    #[cfg(all(gdb, not(loom)))]
                    if let Some((dbg, _)) = self.debug.as_ref() {
                        let mut vcpu_dbg = MshvDebugVcpu { fd, debug_armed };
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
                                return Ok(finish_non_park(ap, true));
                            }
                            return Err(err);
                        }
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
                #[cfg(all(gdb, not(loom)))]
                debug_armed,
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
                            return Ok(finish_non_park(ap, installed_without_entry));
                        }
                        continue;
                    }
                    return Err(new_error!("unexpected MSHV AP {id} debug exit: {reason:?}"));
                }
                Ok(Action::Park(deadline)) => {
                    ap.continuation = ApContinuation::Parked { deadline };
                    #[cfg(all(gdb, not(loom)))]
                    if *debug_armed {
                        MshvDebugVcpu { fd, debug_armed }.apply_debug(false, false, &[None; 4])?;
                        let (_, rflags) = read_out_rdx_and_rflags(fd)?;
                        let dr7 = fd
                            .get_debug_regs()
                            .map_err(|e| new_error!("read MSHV DR7 after debug disarm: {e}"))?
                            .dr7;
                        verify_park_hygiene(rflags, dr7)?;
                    }
                    #[cfg(all(gdb, not(loom)))]
                    if let Some((dbg, _)) = self.debug.as_ref() {
                        dbg.leave_for_park(
                            id_idx,
                            build_mshv_parked_ap_snapshot(fd, id, ap, default_pt),
                        );
                    }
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
                            #[cfg(all(gdb, not(loom)))]
                            if let Some((dbg, _)) = self.debug.as_ref() {
                                let mut vcpu_dbg = MshvDebugVcpu { fd, debug_armed };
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
                                        return Ok(finish_non_park(ap, true));
                                    }
                                    return Err(err);
                                }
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
                    #[cfg(all(gdb, not(loom)))]
                    if !matches!(err, crate::HyperlightError::ExecutionCanceledByHost())
                        && let Some((dbg, _)) = self.debug.as_ref()
                    {
                        let mut vcpu_dbg = MshvDebugVcpu { fd, debug_armed };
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
        .ok_or_else(|| new_error!("missing AP {id} state"))?;
    let bound = worker.with_lease((&mut slot.queue, &mut slot.g2h_bufs));
    let cont = ctx.run_ap(
        id,
        &slot.fd,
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

#[cfg(crashdump)]
struct RetainedCrashDump {
    threads: Vec<crate::hypervisor::crashdump::VcpuCrashState>,
    root_pt: u64,
    backing: super::image::Backing,
    scratch: HostSharedMemory,
    initrd: Option<Initrd>,
}

#[cfg(crashdump)]
fn build_mshv_smp_crashdump_context(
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

        let mut threads = Vec::with_capacity(self.cpus.len());
        let mut root_pt = image.layout.get_pt_base_gpa();
        for (id, slot) in self.cpus.iter().enumerate() {
            if id != 0 && slot.ap.is_none() {
                continue;
            }
            let mut mregs = slot
                .fd
                .get_regs()
                .map_err(|e| new_error!("read MSHV SMP vCPU {id} regs for crashdump: {e}"))?;
            let msregs = slot
                .fd
                .get_sregs()
                .map_err(|e| new_error!("read MSHV SMP vCPU {id} sregs for crashdump: {e}"))?;
            if let Some(ap) = slot.ap.as_ref()
                && matches!(ap.continuation, ApContinuation::Parked { .. })
            {
                mregs.rip = ap.resume;
                mregs.rsp = ap.stack;
                mregs.rdi = id as u64;
                mregs.rsi = ap.argument;
                mregs.rflags = 2;
            }
            let regs = CommonRegisters::from(&mregs);
            let sregs = CommonSpecialRegisters::from(&msregs);
            if id == 0 && (sregs.cr3 & 0x000f_ffff_ffff_f000) != 0 {
                root_pt = sregs.cr3 & 0x000f_ffff_ffff_f000;
            }
            let mut xsave = slot
                .fd
                .get_xsave()
                .map_err(|e| new_error!("read MSHV SMP vCPU {id} XSAVE for crashdump: {e}"))?
                .buffer
                .to_vec();
            if let Some(hdr) = xsave.get(512..520) {
                let mut raw = [0u8; 8];
                raw.copy_from_slice(hdr);
                if u64::from_le_bytes(raw) & !0x3 == 0 {
                    xsave[520..528].fill(0);
                }
            }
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

    fn freeze_scratch(&self) -> Result<FrozenScratch> {
        if self
            .partition
            .kicks
            .targets
            .iter()
            .any(|target| target.lock().is_some())
        {
            return Err(new_error!("stopped MSHV cut retains a signal target"));
        }
        Ok(self.host.freeze_partition(&self.partition.scratch)?)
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
                                build_mshv_parked_ap_snapshot(
                                    &slot.fd,
                                    id as u8,
                                    ap,
                                    image.layout.get_pt_base_gpa(),
                                ),
                            );
                        }
                    }
                }
                let mem = MshvDebugMem {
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
            vm: partition.vm.clone(),
            ipi_pacers: partition.ipi_pacers.clone(),
            pool: self.pool.handle(),
            registry: registry.clone(),
            xcomp_bv: partition.xcomp_bv,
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
            #[cfg(all(gdb, not(loom)))]
            let _bsp_dbg_loop = DebugLoopGuard::enter(debug_session.map(|d| d.as_ref()), 0);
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
                    #[cfg(all(gdb, not(loom)))]
                    &mut bsp_slot.debug_armed,
                ) {
                    Ok(action) => action,
                    Err(err) => {
                        #[cfg(all(gdb, not(loom)))]
                        if !matches!(err, crate::HyperlightError::ExecutionCanceledByHost())
                            && let Some((dbg, _)) = ctx.debug.as_ref()
                        {
                            let mut vcpu_dbg = MshvDebugVcpu {
                                fd: &bsp_slot.fd,
                                debug_armed: &mut bsp_slot.debug_armed,
                            };
                            dbg.on_crash(0, &mut vcpu_dbg, &ctx.epoch, &*ctx, &*ctx.kicks);
                        }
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
                        return Err(new_error!("unexpected MSHV BSP debug exit: {reason:?}"));
                    }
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
                            let mut vcpu_dbg = MshvDebugVcpu {
                                fd: &bsp_slot.fd,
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
                                    let mut vcpu_dbg = MshvDebugVcpu {
                                        fd: &bsp_slot.fd,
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

        let (partition, fds) = Partition::new(
            mshv,
            count,
            start_blocks,
            gpa,
            cfg,
            #[cfg(gdb)]
            enable_debug_intercepts,
        )?;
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
                #[cfg(all(gdb, not(loom)))]
                debug_armed: false,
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
    approved_stopped_move_profile: Option<StoppedMoveGuestProfile>,
    external_resources_clean: Option<Arc<dyn Fn() -> bool + Send + Sync>>,
    #[cfg(test)]
    pub(super) wait_for_park: bool,
    #[cfg(crashdump)]
    last_crashdump: Option<RetainedCrashDump>,
    #[cfg(all(gdb, not(loom)))]
    debug_session: Option<Arc<SmpDebugSession>>,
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
        initrd: Option<(u64, SealedMshvSmpInitrd)>,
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
        let mshv = Mshv::new().map_err(|e| new_error!("open /dev/mshv: {e}"))?;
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
            image: Arc::new(image),
            mshv,
            cfg,
            interrupt,
        })
    }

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

    /// Capture a linear 1-to-1 [`PausedMachine`] from this stopped MSHV SMP partition.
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

    /// Consume a linear [`PausedMachine`] and install its destination MSHV partition.
    pub(crate) fn resume_from_token(&mut self, paused: PausedMachine) -> Result<()> {
        if paused.backend_kind() != Some(PausedBackendKind::MshvX86_64) {
            return Err(crate::HyperlightError::InvalidPausedMachine {
                reason: "paused machine backend does not match destination MSHV hypervisor",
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
                    std::sync::Weak::<MshvKicks>::new() as _,
                ),
            };
            interrupt.begin_staging(op_id, src_epoch_weak, src_kicks_weak)?;
            let candidate = this.stage_paused_inner(&inner)?;
            this.install_staged_machine(&interrupt, op_id, prev.as_ref(), candidate)
        });
        self.restore_stopped_wake_slot_if_ready(&res);
        res
    }

    /// Atomically move this stopped MSHV SMP partition to a fresh MSHV partition.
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
        prev: Option<&(Arc<Epoch>, Arc<MshvKicks>)>,
        candidate: Machine,
    ) -> Result<()> {
        interrupt.commit_replacing(
            op_id,
            prev.map(|(e, _)| e.as_ref()),
            prev.map(|(_, k)| k.as_ref() as &dyn EpochKicker),
        )?;
        let _ = self.take_machine();
        let dst_kicks: Arc<dyn EpochKicker> = candidate.partition.kicks.clone();
        interrupt.enter_destination_barrier(
            op_id,
            Arc::downgrade(&candidate.partition.epoch),
            Arc::downgrade(&dst_kicks),
        )?;
        interrupt.check_not_cancelled(op_id)?;
        let bounds = self.user_scratch_gpa_bounds();
        interrupt
            .wake_slot()
            .set_stopped(candidate.user_scratch.clone(), bounds, true);
        self.machine = Some(candidate);
        Ok(())
    }

    fn capture_stopped_inner(&mut self) -> Result<PausedMachineInner> {
        use hyperlight_common::flatbuffer_wrappers::function_types::ValueType;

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

        let (xcomp_bv, dispatch, wakes, next_cid, continuations, cont_tags, virtq, scratch, image) = {
            let m = self
                .machine
                .as_mut()
                .ok_or(crate::HyperlightError::UnrecoverableSandbox)?;
            let dispatch = m
                .dispatch
                .ok_or_else(|| invalid("MSHV BSP has not initialized"))?;
            let count = self.image.layout.get_transport_arena().num_vcpus();
            if m.cpus.len() != count || m.continuations.len() != count {
                return Err(invalid("MSHV partition vCPU count mismatch"));
            }
            let mut continuations = Vec::with_capacity(count);
            let mut cont_tags = Vec::with_capacity(count);
            for (id, (slot, cont)) in m.cpus.iter().zip(&m.continuations).enumerate() {
                let cont =
                    (*cont).ok_or_else(|| invalid("MSHV vCPU lacks a stopped continuation"))?;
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
                    _ => {
                        return Err(invalid(
                            "offline MSHV AP or invalid per-vCPU continuation role",
                        ));
                    }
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
                m.partition.xcomp_bv,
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

        let read_result = (|| -> Result<(u32, u64, u64, u64, u64, Vec<PausedMshvVcpuState>)> {
            let m = self
                .machine
                .as_ref()
                .ok_or(crate::HyperlightError::UnrecoverableSandbox)?;
            let _idle = m.partition.epoch.freeze_idle()?;
            let count = m.cpus.len();
            let partition_ref_time_100ns = m
                .partition
                .vm
                .get_partition_property(
                    hv_partition_property_code_HV_PARTITION_PROPERTY_REFERENCE_TIME,
                )
                .unwrap_or(0);

            // Sample per-VP `HV_X64_REGISTER_TSC` against one host `rdtsc` anchor.
            // SAFETY: `_rdtsc` reads the unprivileged x86-64 time-stamp counter.
            let anchor_host_tsc = unsafe { core::arch::x86_64::_rdtsc() };
            let mut guest_tscs = Vec::with_capacity(count);
            for (id, slot) in m.cpus.iter().enumerate() {
                let mut tsc_assoc = [hv_register_assoc {
                    name: hv_register_name_HV_X64_REGISTER_TSC,
                    ..Default::default()
                }];
                // SAFETY: `_rdtsc` has no preconditions.
                let t0 = unsafe { core::arch::x86_64::_rdtsc() };
                slot.fd
                    .get_reg(&mut tsc_assoc)
                    .map_err(|e| new_error!("capture MSHV TSC vCPU {id}: {e}"))?;
                // SAFETY: `_rdtsc` has no preconditions.
                let t1 = unsafe { core::arch::x86_64::_rdtsc() };
                let mid = t0.wrapping_add(t1.wrapping_sub(t0) / 2);
                // SAFETY: `get_reg` populated `reg64` for `HV_X64_REGISTER_TSC`.
                let raw_tsc = unsafe { tsc_assoc[0].value.reg64 };
                guest_tscs.push(raw_tsc.wrapping_sub(mid.wrapping_sub(anchor_host_tsc)));
            }

            // Step 1: `VcpuEvents` across VPs `0..count`.
            let mut events_vec = Vec::with_capacity(count);
            for (id, slot) in m.cpus.iter().enumerate() {
                let ev = slot
                    .fd
                    .get_vcpu_events()
                    .map_err(|e| new_error!("capture MSHV VcpuEvents vCPU {id}: {e}"))?;
                let paused_ev = super::events_to_paused(&ev);
                if paused_ev.internal_activity_state != 0 {
                    return Err(invalid(
                        "source MSHV vCPU has non-runnable internal_activity_state",
                    ));
                }
                let pending_exn = (paused_ev.pending_interruption & 1) != 0
                    && ((paused_ev.pending_interruption >> 1) & 0x7) == 3;
                let pending_ev0_exn = (paused_ev.pending_event0[0] & 1) != 0
                    && ((paused_ev.pending_event0[0] >> 1) & 0x7) == 0;
                if !matches!(cont_tags[id], ContinuationTag::RunningOrInterrupted { .. })
                    && (pending_exn || pending_ev0_exn)
                {
                    return Err(invalid(
                        "CompletedBspHalt/Park MSHV continuation has pending exception",
                    ));
                }
                events_vec.push(paused_ev);
            }

            // Step 2: 1024-byte `LapicState` across VPs `0..count`, asserting `TMICT == 0 && TMCCT == 0`.
            let mut lapics = Vec::with_capacity(count);
            for (id, slot) in m.cpus.iter().enumerate() {
                let lapic = slot
                    .fd
                    .get_lapic()
                    .map_err(|e| new_error!("capture MSHV LAPIC vCPU {id}: {e}"))?;
                if lapic.regs[0x380..0x384] != [0; 4] || lapic.regs[0x390..0x394] != [0; 4] {
                    return Err(invalid("source MSHV vCPU has nonzero LAPIC TMICT or TMCCT"));
                }
                lapics.push(lapic.regs.map(|b| b as u8).to_vec());
            }

            // Step 3: `get_regs`, `get_sregs`, and `get_xcrs` (which honor mapped `vp_reg_page`
            // dirty registers when `isvalid != 0` — never raw `get_reg` for `VP_PAGE_*`!).
            let mut regs_sregs_xcrs = Vec::with_capacity(count);
            for (id, slot) in m.cpus.iter().enumerate() {
                let regs = slot
                    .fd
                    .get_regs()
                    .map_err(|e| new_error!("capture MSHV REGS vCPU {id}: {e}"))?;
                let sregs = slot
                    .fd
                    .get_sregs()
                    .map_err(|e| new_error!("capture MSHV SREGS vCPU {id}: {e}"))?;
                let xcrs = slot
                    .fd
                    .get_xcrs()
                    .map_err(|e| new_error!("capture MSHV XCRS vCPU {id}: {e}"))?;
                regs_sregs_xcrs.push((
                    super::regs_to_paused(&regs),
                    super::sregs_to_paused(&sregs),
                    xcrs.xcr0,
                ));
            }

            let (_, tsc_khz, _, has_tsc_deadline) = super::query_mshv_cpuid_and_tsc_khz(
                &m.partition.vm,
                &m.cpus[0].fd,
                regs_sregs_xcrs[0].2,
            )?;

            let mut per_vp_msr_names = Vec::with_capacity(MSHV_STOPPED_MOVE_MSR_MANIFEST.len() + 4);
            for &msr_idx in &MSHV_STOPPED_MOVE_MSR_MANIFEST {
                let reg = super::super::msr_to_hv_register_name(msr_idx)
                    .map_err(|e| new_error!("map MSHV manifest MSR {msr_idx:#x}: {e}"))?;
                per_vp_msr_names.push(reg);
            }
            let deadline_reg = if has_tsc_deadline {
                Some(
                    super::super::msr_to_hv_register_name(MSR_TSC_DEADLINE)
                        .map_err(|e| new_error!("map MSHV MSR_TSC_DEADLINE: {e}"))?,
                )
            } else {
                None
            };
            if let Some(reg) = deadline_reg {
                per_vp_msr_names.push(reg);
            }
            let part_msr_offset = per_vp_msr_names.len();
            per_vp_msr_names.push(hv_register_name_HV_REGISTER_GUEST_OS_ID);
            per_vp_msr_names.push(hv_register_name_HV_X64_REGISTER_HYPERCALL);
            per_vp_msr_names.push(hv_register_name_HV_REGISTER_REFERENCE_TSC);

            let mut guest_os_id_msr = 0u64;
            let mut hypercall_msr = 0u64;
            let mut reference_tsc_msr = 0u64;
            let mut vcpus = Vec::with_capacity(count);
            for id in 0..count {
                let fd = &m.cpus[id].fd;
                let (regs, sregs, xcr0) = regs_sregs_xcrs[id];
                let xsave = fd
                    .get_xsave()
                    .map_err(|e| new_error!("capture MSHV XSAVE vCPU {id}: {e}"))?;
                if xsave.buffer[520..528] != xcomp_bv {
                    return Err(invalid("source MSHV XSAVE xcomp_bv differs from partition"));
                }
                let dregs = fd
                    .get_debug_regs()
                    .map_err(|e| new_error!("capture MSHV DEBUGREGS vCPU {id}: {e}"))?;

                let mut assocs: Vec<hv_register_assoc> = per_vp_msr_names
                    .iter()
                    .map(|&name| hv_register_assoc {
                        name,
                        ..Default::default()
                    })
                    .collect();
                fd.get_reg(&mut assocs)
                    .map_err(|e| new_error!("capture MSHV MSRs vCPU {id}: {e}"))?;

                let manifest_len = MSHV_STOPPED_MOVE_MSR_MANIFEST.len();
                let manifest_msrs: Vec<PausedMsrEntry> = MSHV_STOPPED_MOVE_MSR_MANIFEST
                    .into_iter()
                    .zip(&assocs[..manifest_len])
                    .map(|(index, assoc)| PausedMsrEntry {
                        index,
                        // SAFETY: `get_reg` populated `reg64` for every scalar 64-bit MSR.
                        data: unsafe { assoc.value.reg64 },
                    })
                    .collect();
                let tsc_adjust = super::probe_mshv_tsc_adjust(fd)?.unwrap_or(0);
                // SAFETY: `get_reg` populated `reg64` for each scalar 64-bit register.
                let (tsc_deadline, vp_os_id, vp_hc, vp_ref_tsc) = unsafe {
                    let ddl = if deadline_reg.is_some() {
                        assocs[manifest_len].value.reg64
                    } else {
                        0
                    };
                    let os_id = assocs[part_msr_offset].value.reg64;
                    let hc = assocs[part_msr_offset + 1].value.reg64;
                    let ref_tsc = assocs[part_msr_offset + 2].value.reg64;
                    (ddl, os_id, hc, ref_tsc)
                };
                if tsc_adjust != 0 {
                    return Err(invalid("source MSHV MSR_IA32_TSC_ADJUST (0x3B) is nonzero"));
                }
                if tsc_deadline != 0 {
                    return Err(invalid("source MSHV MSR_TSC_DEADLINE (0x6e0) is armed"));
                }
                if id == 0 {
                    guest_os_id_msr = vp_os_id;
                    hypercall_msr = vp_hc;
                    reference_tsc_msr = vp_ref_tsc;
                } else if (vp_os_id, vp_hc, vp_ref_tsc)
                    != (guest_os_id_msr, hypercall_msr, reference_tsc_msr)
                {
                    return Err(invalid(
                        "partition-wide Hyper-V synthetic MSRs differ across MSHV VPs",
                    ));
                }

                let (cpuid, _, _, _) =
                    super::query_mshv_cpuid_and_tsc_khz(&m.partition.vm, fd, xcr0)?;

                vcpus.push(PausedMshvVcpuState {
                    id: u32::try_from(id)?,
                    online: true,
                    continuation: cont_tags[id],
                    guest_tsc_at_cut: guest_tscs[id],
                    regs,
                    sregs,
                    debug_regs: PausedDebugRegs {
                        db: [dregs.dr0, dregs.dr1, dregs.dr2, dregs.dr3],
                        dr6: dregs.dr6,
                        dr7: dregs.dr7,
                        flags: 0,
                    },
                    xcrs: xcr0,
                    xsave_bytes: xsave.buffer.to_vec(),
                    lapic_bytes: std::mem::take(&mut lapics[id]),
                    events: events_vec[id],
                    msrs: manifest_msrs,
                    tsc_adjust,
                    tsc_deadline,
                    cpuid,
                });
            }

            Ok((
                tsc_khz,
                guest_os_id_msr,
                hypercall_msr,
                reference_tsc_msr,
                partition_ref_time_100ns,
                vcpus,
            ))
        })();

        let (
            tsc_khz,
            guest_os_id_msr,
            hypercall_msr,
            reference_tsc_msr,
            partition_ref_time_100ns,
            vcpus,
        ) = match read_result {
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
            backend: PausedBackendState::MshvX86_64 {
                cpl0_syscall_entry: self.image.cpl0_syscall_entry,
                has_get_tsc_hz,
                tsc_khz,
                xcomp_bv,
                guest_os_id_msr,
                hypercall_msr,
                reference_tsc_msr,
                partition_ref_time_100ns,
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

    fn stage_paused_inner(&self, inner: &PausedMachineInner) -> Result<Machine> {
        let invalid = |reason| crate::HyperlightError::InvalidPausedMachine { reason };
        let PausedBackendState::MshvX86_64 {
            tsc_khz,
            xcomp_bv,
            guest_os_id_msr,
            hypercall_msr,
            reference_tsc_msr,
            partition_ref_time_100ns,
            vcpus,
            ..
        } = &inner.config.backend
        else {
            return Err(invalid(
                "paused machine backend does not match destination MSHV hypervisor",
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
                "destination MSHV initrd differs from paused machine",
            ));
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
        let (host, _) = scratch.build();
        let token = host.acquire_scratch_lease()?;
        let (mut queues, mut h2g, start_blocks, ipi_controls, mailbox, user_scratch) =
            bind_smp_queues(&self.image.layout, &host, token)?;
        crate::mem::virtq::import_smp_queues(
            &self.image.layout,
            &inner.config.virtq,
            &mut h2g,
            queues.iter_mut(),
        )?;

        #[cfg(all(gdb, not(loom)))]
        let enable_debug_intercepts = self.debug_session.is_some();
        #[cfg(all(gdb, loom))]
        let enable_debug_intercepts = false;
        let (partition, fds) = Partition::new(
            &self.mshv,
            count,
            start_blocks,
            gpa,
            &self.cfg,
            #[cfg(gdb)]
            enable_debug_intercepts,
        )?;
        if partition.xcomp_bv != *xcomp_bv {
            return Err(invalid("destination MSHV partition xcomp_bv mismatch"));
        }
        let (_, dst_khz, dst_exact, _) =
            super::query_mshv_cpuid_and_tsc_khz(&partition.vm, &fds[0], vcpus[0].xcrs)?;
        let khz_tol = if dst_exact {
            1
        } else {
            (*tsc_khz / 200).max(1)
        };
        if dst_khz.abs_diff(*tsc_khz) > khz_tol {
            return Err(crate::HyperlightError::NotSupported {
                reason: "destination MSHV host TSC rate differs from paused machine",
            });
        }

        let partition = self
            .image
            .attach_paused(partition, &inner.image, self.initrd.as_ref())?;
        if *partition_ref_time_100ns != 0 {
            let _ = partition.vm.set_partition_property(
                hv_partition_property_code_HV_PARTITION_PROPERTY_REFERENCE_TIME,
                *partition_ref_time_100ns,
            );
        }

        // Fresh destination VcpuFds must have `dirty == 0` before install.
        for fd in &fds {
            super::verify_fresh_vp_reg_page_clean(fd)?;
        }

        // Install partition-wide Hyper-V synthetic MSRs once on VP 0
        // (`GUEST_OS_ID` strictly before `HYPERCALL`, and `REFERENCE_TSC` after memslots).
        if *guest_os_id_msr != 0 || *hypercall_msr != 0 || *reference_tsc_msr != 0 {
            let mut part_assocs = Vec::with_capacity(3);
            part_assocs.push(hv_register_assoc {
                name: hv_register_name_HV_REGISTER_GUEST_OS_ID,
                value: hv_register_value {
                    reg64: *guest_os_id_msr,
                },
                ..Default::default()
            });
            if *hypercall_msr != 0 {
                part_assocs.push(hv_register_assoc {
                    name: hv_register_name_HV_X64_REGISTER_HYPERCALL,
                    value: hv_register_value {
                        reg64: *hypercall_msr,
                    },
                    ..Default::default()
                });
            }
            if *reference_tsc_msr != 0 {
                part_assocs.push(hv_register_assoc {
                    name: hv_register_name_HV_REGISTER_REFERENCE_TSC,
                    value: hv_register_value {
                        reg64: *reference_tsc_msr,
                    },
                    ..Default::default()
                });
            }
            fds[0]
                .set_reg(&part_assocs)
                .map_err(|e| new_error!("install MSHV partition-wide synthetic MSRs: {e}"))?;
        }

        // Restore `HV_X64_REGISTER_TSC` anchored to a single host `rdtsc` sample.
        // SAFETY: `_rdtsc` has no preconditions.
        let anchor_install = unsafe { core::arch::x86_64::_rdtsc() };
        for (id, (fd, vcpu_cfg)) in fds.iter().zip(vcpus).enumerate() {
            let need_write = if id == 0 {
                true
            } else {
                let mut cur = [hv_register_assoc {
                    name: hv_register_name_HV_X64_REGISTER_TSC,
                    ..Default::default()
                }];
                fd.get_reg(&mut cur)
                    .map_err(|e| new_error!("probe MSHV TSC on VP {id}: {e}"))?;
                // SAFETY: `get_reg` populated `reg64`.
                let cur_tsc = unsafe { cur[0].value.reg64 };
                let cur_adj = super::probe_mshv_tsc_adjust(fd)?.unwrap_or(0);
                !(cur_adj == 0
                    && cur_tsc >= vcpu_cfg.guest_tsc_at_cut
                    && cur_tsc.wrapping_sub(vcpu_cfg.guest_tsc_at_cut)
                        < u64::from(*tsc_khz).saturating_mul(5_000))
            };
            if need_write {
                // SAFETY: `_rdtsc` has no preconditions.
                let now_tsc = unsafe { core::arch::x86_64::_rdtsc() };
                let target_tsc = vcpu_cfg
                    .guest_tsc_at_cut
                    .wrapping_add(now_tsc.wrapping_sub(anchor_install));
                fd.set_reg(&[hv_register_assoc {
                    name: hv_register_name_HV_X64_REGISTER_TSC,
                    value: hv_register_value { reg64: target_tsc },
                    ..Default::default()
                }])
                .map_err(|e| new_error!("install MSHV TSC on VP {id}: {e}"))?;
                // Ensure `MSR_IA32_TSC_ADJUST` stays zero if Hyper-V exposes and synthesized it.
                if super::probe_mshv_tsc_adjust(fd)?.unwrap_or(0) != 0 {
                    fd.set_reg(&[hv_register_assoc {
                        name: hv_register_name_HV_X64_REGISTER_TSC_ADJUST,
                        value: hv_register_value { reg64: 0 },
                        ..Default::default()
                    }])
                    .map_err(|e| new_error!("clear MSHV TSC_ADJUST on VP {id}: {e}"))?;
                }
            }
        }

        // Per-VP 5-step install: `set_sregs` -> `set_xcrs` strictly before `set_xsave` ->
        // 10-MSR manifest + `set_debug_regs` + `set_regs` -> `set_lapic` -> `set_vcpu_events` last.
        let manifest_reg_names: Vec<u32> = MSHV_STOPPED_MOVE_MSR_MANIFEST
            .into_iter()
            .map(|idx| {
                super::super::msr_to_hv_register_name(idx)
                    .map_err(|e| new_error!("map MSHV MSR {idx:#x}: {e}"))
            })
            .collect::<Result<_>>()?;

        for (id, (fd, vcpu_cfg)) in fds.iter().zip(vcpus).enumerate() {
            super::install_mshv_sregs_coherent(fd, &super::paused_to_sregs(&vcpu_cfg.sregs))
                .map_err(|e| new_error!("install MSHV SREGS on VP {id}: {e}"))?;
            super::install_mshv_xcrs_coherent(fd, vcpu_cfg.xcrs)
                .map_err(|e| new_error!("install MSHV XCRS on VP {id}: {e}"))?;
            let mut xsave = XSave::default();
            xsave.buffer.copy_from_slice(&vcpu_cfg.xsave_bytes);
            fd.set_xsave(&xsave)
                .map_err(|e| new_error!("install MSHV XSAVE on VP {id}: {e}"))?;

            let msr_assocs: Vec<hv_register_assoc> = manifest_reg_names
                .iter()
                .zip(&vcpu_cfg.msrs)
                .map(|(&name, entry)| hv_register_assoc {
                    name,
                    value: hv_register_value { reg64: entry.data },
                    ..Default::default()
                })
                .collect();
            fd.set_reg(&msr_assocs)
                .map_err(|e| new_error!("install MSHV MSRs on VP {id}: {e}"))?;

            let dregs = DebugRegisters {
                dr0: vcpu_cfg.debug_regs.db[0],
                dr1: vcpu_cfg.debug_regs.db[1],
                dr2: vcpu_cfg.debug_regs.db[2],
                dr3: vcpu_cfg.debug_regs.db[3],
                dr6: vcpu_cfg.debug_regs.dr6,
                dr7: vcpu_cfg.debug_regs.dr7,
            };
            fd.set_debug_regs(&dregs)
                .map_err(|e| new_error!("install MSHV DEBUGREGS on VP {id}: {e}"))?;
            fd.set_regs(&super::paused_to_regs(&vcpu_cfg.regs))
                .map_err(|e| new_error!("install MSHV REGS on VP {id}: {e}"))?;
        }

        for (id, (fd, vcpu_cfg)) in fds.iter().zip(vcpus).enumerate() {
            let mut lapic = LapicState::default();
            for (dst, &src) in lapic.regs.iter_mut().zip(&vcpu_cfg.lapic_bytes) {
                *dst = src as i8;
            }
            fd.set_lapic(&lapic)
                .map_err(|e| new_error!("install MSHV LAPIC on VP {id}: {e}"))?;
        }

        for (id, (fd, vcpu_cfg)) in fds.iter().zip(vcpus).enumerate() {
            fd.set_vcpu_events(&super::paused_to_events(&vcpu_cfg.events))
                .map_err(|e| new_error!("install MSHV VcpuEvents on VP {id}: {e}"))?;
        }

        // Assert `vp_reg_page` coherence after install and perform semantic readback across all VPs.
        for (id, (fd, vcpu_cfg)) in fds.iter().zip(vcpus).enumerate() {
            super::verify_installed_vp_reg_page_coherent(fd)?;
            let ev = fd
                .get_vcpu_events()
                .map_err(|e| new_error!("readback MSHV VcpuEvents on VP {id}: {e}"))?;
            if super::events_to_paused(&ev) != vcpu_cfg.events {
                return Err(invalid("staged MSHV VcpuEvents semantic readback mismatch"));
            }
            let lapic = fd
                .get_lapic()
                .map_err(|e| new_error!("readback MSHV LAPIC on VP {id}: {e}"))?;
            if lapic.regs[0x380..0x384] != [0; 4] || lapic.regs[0x390..0x394] != [0; 4] {
                return Err(invalid("staged MSHV VP armed LAPIC timer on readback"));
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
                    return Err(invalid("staged MSHV LAPIC register readback mismatch"));
                }
            }
            let regs = fd
                .get_regs()
                .map_err(|e| new_error!("readback MSHV REGS on VP {id}: {e}"))?;
            if super::regs_to_paused(&regs) != vcpu_cfg.regs {
                return Err(invalid("staged MSHV REGS readback mismatch"));
            }
            let xcrs = fd
                .get_xcrs()
                .map_err(|e| new_error!("readback MSHV XCRS on VP {id}: {e}"))?;
            if xcrs.xcr0 != vcpu_cfg.xcrs {
                return Err(invalid("staged MSHV XCRS readback mismatch"));
            }
            let got_adj = super::probe_mshv_tsc_adjust(fd)?.unwrap_or(0);
            let mut tsc_check = [
                hv_register_assoc {
                    name: hv_register_name_HV_X64_REGISTER_TSC,
                    ..Default::default()
                },
                hv_register_assoc {
                    name: mshv_bindings::hv_register_name_HV_X64_REGISTER_XFEM,
                    ..Default::default()
                },
                hv_register_assoc {
                    name: hv_register_name_HV_REGISTER_GUEST_OS_ID,
                    ..Default::default()
                },
                hv_register_assoc {
                    name: hv_register_name_HV_X64_REGISTER_HYPERCALL,
                    ..Default::default()
                },
                hv_register_assoc {
                    name: hv_register_name_HV_REGISTER_REFERENCE_TSC,
                    ..Default::default()
                },
            ];
            fd.get_reg(&mut tsc_check)
                .map_err(|e| new_error!("readback MSHV TSC/XFEM/synthetic MSRs on VP {id}: {e}"))?;
            // SAFETY: `get_reg` populated all 5 scalar `reg64` entries.
            let (got_tsc, got_xfem, got_os_id, got_hc, got_ref_tsc) = unsafe {
                (
                    tsc_check[0].value.reg64,
                    tsc_check[1].value.reg64,
                    tsc_check[2].value.reg64,
                    tsc_check[3].value.reg64,
                    tsc_check[4].value.reg64,
                )
            };
            if got_adj != 0
                || got_tsc < vcpu_cfg.guest_tsc_at_cut
                || got_xfem != vcpu_cfg.xcrs
                || got_os_id != *guest_os_id_msr
                || got_hc != *hypercall_msr
                || got_ref_tsc != *reference_tsc_msr
            {
                return Err(invalid(
                    "staged MSHV TSC, TSC_ADJUST, XFEM, or synthetic Hyper-V MSR readback mismatch",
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
                    .ok_or_else(|| invalid("MSHV AP lacks resume tuple"))?;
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
                            "MSHV FrozenContinuation does not match ContinuationTag",
                        ));
                    }
                };
                Some(ApState {
                    resume,
                    stack,
                    argument,
                    continuation,
                    last_continuation: Some(cont),
                })
            };
            cpus.push(VcpuSlot {
                fd,
                scratch: ipi_ctl,
                queue,
                g2h_bufs: crate::sandbox::dispatch::G2hBuffers::default(),
                ap,
                stats: VcpuExitStats::default(),
                #[cfg(all(gdb, not(loom)))]
                debug_armed: false,
            });
        }

        let pool = ApPool::new(count - 1, ap_worker_entry);
        for (id, slot) in cpus.iter().enumerate().skip(1) {
            if slot.ap.is_some() {
                pool.ensure_spawned(id)?;
            }
        }

        Ok(Machine {
            watchdog: SmpDeadlineWatchdog::new(),
            pool,
            continuations: inner.continuations.iter().copied().map(Some).collect(),
            cpus,
            mailbox,
            user_scratch,
            host,
            h2g,
            wakes: inner.config.wakes,
            next_cid: inner.config.next_cid,
            dispatch: Some(inner.config.dispatch),
            dormant_ap_epochs: 0,
            partition,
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
            tracing::error!("Failed to capture MSHV SMP crashdump state");
            return;
        };
        match build_mshv_smp_crashdump_context(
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
                    tracing::error!("Failed to write MSHV SMP crashdump: {e:?}");
                }
            }
            Err(e) => tracing::error!("Failed to build MSHV SMP crashdump context: {e:?}"),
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
                return Err(new_error!("missing MSHV SMP image backing for crashdump"));
            };
            let (threads, root_pt) = machine.capture_crash_threads(&self.image)?;
            build_mshv_smp_crashdump_context(
                &self.image,
                backing,
                &machine.host,
                self.initrd.as_ref(),
                threads,
                root_pt,
            )?
        } else if let Some(retained) = self.last_crashdump.as_ref() {
            build_mshv_smp_crashdump_context(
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

    pub(crate) fn boot(&mut self, deadline: Instant) -> Result<StandardRegisters> {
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
                &self.mshv,
                &self.cfg,
                self.initrd.as_ref(),
                #[cfg(gdb)]
                enable_debug_intercepts,
            )?;
            let run_res = (|| -> Result<StandardRegisters> {
                let regs = machine.run(
                    (&self.interrupt, op_id),
                    &self.image,
                    &self.registry,
                    deadline,
                    #[cfg(all(gdb, not(loom)))]
                    self.initrd.as_ref(),
                    #[cfg(all(gdb, not(loom)))]
                    self.debug_session.as_ref(),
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
}
