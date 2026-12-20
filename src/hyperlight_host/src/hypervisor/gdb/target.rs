// SPDX-License-Identifier: Apache-2.0
// Copyright 2025 The Hyperlight Authors.

use std::sync::Arc;

use crossbeam_channel::TryRecvError;
use gdbstub::arch::Arch;
use gdbstub::common::{Signal, Tid};
use gdbstub::target::ext::base::BaseOps;
use gdbstub::target::ext::base::multithread::{
    MultiThreadBase, MultiThreadResume, MultiThreadResumeOps, MultiThreadSchedulerLocking,
    MultiThreadSchedulerLockingOps, MultiThreadSingleStep, MultiThreadSingleStepOps,
};
use gdbstub::target::ext::breakpoints::{
    Breakpoints, BreakpointsOps, HwBreakpoint, HwBreakpointOps, SwBreakpoint, SwBreakpointOps,
};
use gdbstub::target::ext::section_offsets::{Offsets, SectionOffsets};
use gdbstub::target::{Target, TargetError, TargetResult};
#[cfg(target_arch = "aarch64")]
use gdbstub_arch::aarch64::AArch64 as GdbTargetArch;
#[cfg(target_arch = "x86_64")]
use gdbstub_arch::x86::X86_64_SSE as GdbTargetArch;

use super::{DebugCommChannel, DebugMsg, DebugResponse, GdbTargetError, ThreadResumeAction};
use crate::hypervisor::InterruptHandle;
use crate::hypervisor::regs::{CommonFpu, CommonRegisters};

/// Multi-threaded `gdbstub` target over `x86_64` and `aarch64` single-vCPU and SMP sandboxes.
pub(crate) struct HyperlightSandboxTarget {
    hyp_conn: DebugCommChannel<DebugMsg, DebugResponse>,
    interrupt_handle: Option<Arc<dyn InterruptHandle>>,
    resume_actions: Vec<(u32, ThreadResumeAction)>,
    scheduler_lock: bool,
}

impl HyperlightSandboxTarget {
    pub(crate) fn new(hyp_conn: DebugCommChannel<DebugMsg, DebugResponse>) -> Self {
        HyperlightSandboxTarget {
            hyp_conn,
            interrupt_handle: None,
            resume_actions: Vec::new(),
            scheduler_lock: false,
        }
    }

    fn send_command(&self, cmd: DebugMsg) -> Result<DebugResponse, GdbTargetError> {
        self.send(cmd)?;
        self.recv()
    }

    fn send(&self, ev: DebugMsg) -> Result<(), GdbTargetError> {
        self.hyp_conn.send(ev)
    }

    pub(crate) fn set_interrupt_handle(&mut self, handle: Arc<dyn InterruptHandle>) {
        self.interrupt_handle = Some(handle);
    }

    pub(crate) fn recv(&self) -> Result<DebugResponse, GdbTargetError> {
        self.hyp_conn.recv()
    }

    pub(crate) fn try_recv(&self) -> Result<DebugResponse, TryRecvError> {
        self.hyp_conn.try_recv()
    }

    pub(crate) fn disable_debug(&mut self) -> Result<(), GdbTargetError> {
        tracing::info!("Disable debugging and resume execution");

        match self.send_command(DebugMsg::DisableDebug)? {
            DebugResponse::DisableDebug => Ok(()),
            DebugResponse::ErrorOccurred => {
                tracing::error!("Error occurred");
                Err(GdbTargetError::UnexpectedError)
            }
            msg => {
                tracing::error!("Unexpected message received: {:?}", msg);
                Err(GdbTargetError::UnexpectedMessage)
            }
        }
    }

    pub(crate) fn interrupt_vcpu(&mut self) -> bool {
        if let Some(handle) = &self.interrupt_handle {
            handle.kill_from_debugger();
            true
        } else {
            tracing::warn!("No interrupt handle set, cannot interrupt vCPU");
            false
        }
    }

    fn set_thread_action(&mut self, tid: Tid, action: ThreadResumeAction) {
        let raw_tid = tid.get() as u32;
        if let Some((_, existing)) = self.resume_actions.iter_mut().find(|(t, _)| *t == raw_tid) {
            *existing = action;
        } else {
            self.resume_actions.push((raw_tid, action));
        }
    }
}

impl Target for HyperlightSandboxTarget {
    type Arch = GdbTargetArch;
    type Error = GdbTargetError;

    fn support_breakpoints(&mut self) -> Option<BreakpointsOps<'_, Self>> {
        Some(self)
    }

    #[inline(always)]
    fn base_ops(&mut self) -> BaseOps<'_, Self::Arch, Self::Error> {
        BaseOps::MultiThread(self)
    }

    fn support_section_offsets(
        &mut self,
    ) -> Option<gdbstub::target::ext::section_offsets::SectionOffsetsOps<'_, Self>> {
        Some(self)
    }
}

impl MultiThreadBase for HyperlightSandboxTarget {
    fn read_addrs(
        &mut self,
        gva: <Self::Arch as Arch>::Usize,
        data: &mut [u8],
        tid: Tid,
    ) -> TargetResult<usize, Self> {
        match self.send_command(DebugMsg::ReadAddr {
            tid: tid.get() as u32,
            gva,
            len: data.len(),
        })? {
            DebugResponse::ReadAddr(v) => {
                data.copy_from_slice(&v);
                Ok(v.len())
            }
            DebugResponse::ErrorOccurred => Err(TargetError::NonFatal),
            msg => {
                tracing::error!("Unexpected message received: {:?}", msg);
                Err(TargetError::Fatal(GdbTargetError::UnexpectedMessage))
            }
        }
    }

    fn write_addrs(
        &mut self,
        gva: <Self::Arch as Arch>::Usize,
        data: &[u8],
        tid: Tid,
    ) -> TargetResult<(), Self> {
        match self.send_command(DebugMsg::WriteAddr {
            tid: tid.get() as u32,
            gva,
            data: Vec::from(data),
        })? {
            DebugResponse::WriteAddr | DebugResponse::NotAllowed => Ok(()),
            DebugResponse::ErrorOccurred => Err(TargetError::NonFatal),
            msg => {
                tracing::error!("Unexpected message received: {:?}", msg);
                Err(TargetError::Fatal(GdbTargetError::UnexpectedMessage))
            }
        }
    }

    fn read_registers(
        &mut self,
        regs: &mut <Self::Arch as Arch>::Registers,
        tid: Tid,
    ) -> TargetResult<(), Self> {
        match self.send_command(DebugMsg::ReadRegisters {
            tid: tid.get() as u32,
        })? {
            DebugResponse::ReadRegisters(boxed_regs) => {
                let (read_regs, read_fpu) = boxed_regs.as_ref();
                #[cfg(target_arch = "x86_64")]
                {
                    regs.regs[0] = read_regs.rax;
                    regs.regs[1] = read_regs.rbx;
                    regs.regs[2] = read_regs.rcx;
                    regs.regs[3] = read_regs.rdx;
                    regs.regs[4] = read_regs.rsi;
                    regs.regs[5] = read_regs.rdi;
                    regs.regs[6] = read_regs.rbp;
                    regs.regs[7] = read_regs.rsp;
                    regs.regs[8] = read_regs.r8;
                    regs.regs[9] = read_regs.r9;
                    regs.regs[10] = read_regs.r10;
                    regs.regs[11] = read_regs.r11;
                    regs.regs[12] = read_regs.r12;
                    regs.regs[13] = read_regs.r13;
                    regs.regs[14] = read_regs.r14;
                    regs.regs[15] = read_regs.r15;
                    regs.rip = read_regs.rip;
                    regs.eflags = read_regs.rflags as u32;
                    regs.xmm = read_fpu.xmm.map(u128::from_le_bytes);
                    regs.mxcsr = read_fpu.mxcsr;
                }
                #[cfg(target_arch = "aarch64")]
                {
                    regs.x = read_regs.x;
                    regs.sp = read_regs.sp;
                    regs.pc = read_regs.pc;
                    regs.cpsr = read_regs.pstate as u32;
                    regs.v = read_fpu.v;
                    regs.fpcr = read_fpu.fpcr;
                    regs.fpsr = read_fpu.fpsr;
                }
                Ok(())
            }
            DebugResponse::ErrorOccurred => Err(TargetError::NonFatal),
            msg => {
                tracing::error!("Unexpected message received: {:?}", msg);
                Err(TargetError::Fatal(GdbTargetError::UnexpectedMessage))
            }
        }
    }

    fn write_registers(
        &mut self,
        regs: &<Self::Arch as Arch>::Registers,
        tid: Tid,
    ) -> TargetResult<(), Self> {
        #[cfg(target_arch = "x86_64")]
        let (common_regs, common_fpu) = {
            let common_regs = CommonRegisters {
                rax: regs.regs[0],
                rbx: regs.regs[1],
                rcx: regs.regs[2],
                rdx: regs.regs[3],
                rsi: regs.regs[4],
                rdi: regs.regs[5],
                rbp: regs.regs[6],
                rsp: regs.regs[7],
                r8: regs.regs[8],
                r9: regs.regs[9],
                r10: regs.regs[10],
                r11: regs.regs[11],
                r12: regs.regs[12],
                r13: regs.regs[13],
                r14: regs.regs[14],
                r15: regs.regs[15],
                rip: regs.rip,
                rflags: u64::from(regs.eflags),
            };
            let mut xmm = [[0u8; 16]; 16];
            for (i, &reg) in regs.xmm.iter().enumerate() {
                xmm[i] = reg.to_le_bytes();
            }
            let common_fpu = CommonFpu {
                xmm,
                mxcsr: regs.mxcsr,
                ..Default::default()
            };
            (common_regs, common_fpu)
        };

        #[cfg(target_arch = "aarch64")]
        let (common_regs, common_fpu) = (
            CommonRegisters {
                x: regs.x,
                sp: regs.sp,
                pc: regs.pc,
                pstate: u64::from(regs.cpsr),
            },
            CommonFpu {
                v: regs.v,
                fpsr: regs.fpsr,
                fpcr: regs.fpcr,
            },
        );

        match self.send_command(DebugMsg::WriteRegisters {
            tid: tid.get() as u32,
            regs: Box::new((common_regs, common_fpu)),
        })? {
            DebugResponse::WriteRegisters | DebugResponse::NotAllowed => Ok(()),
            DebugResponse::ErrorOccurred => Err(TargetError::NonFatal),
            msg => {
                tracing::error!("Unexpected message received: {:?}", msg);
                Err(TargetError::Fatal(GdbTargetError::UnexpectedMessage))
            }
        }
    }

    #[inline(always)]
    fn list_active_threads(
        &mut self,
        thread_is_active: &mut dyn FnMut(Tid),
    ) -> Result<(), Self::Error> {
        match self.send_command(DebugMsg::ListThreads)? {
            DebugResponse::ListThreads(tids) => {
                for raw in tids {
                    if let Some(tid) = Tid::new(raw as usize) {
                        thread_is_active(tid);
                    }
                }
                Ok(())
            }
            DebugResponse::ErrorOccurred => Err(GdbTargetError::UnexpectedError),
            msg => {
                tracing::error!("Unexpected message received: {:?}", msg);
                Err(GdbTargetError::UnexpectedMessage)
            }
        }
    }

    #[inline(always)]
    fn support_resume(&mut self) -> Option<MultiThreadResumeOps<'_, Self>> {
        Some(self)
    }
}

impl SectionOffsets for HyperlightSandboxTarget {
    fn get_section_offsets(&mut self) -> Result<Offsets<<Self::Arch as Arch>::Usize>, Self::Error> {
        match self.send_command(DebugMsg::GetCodeSectionOffset)? {
            DebugResponse::GetCodeSectionOffset(text) => Ok(Offsets::Segments {
                text_seg: text,
                data_seg: None,
            }),
            DebugResponse::ErrorOccurred => Err(GdbTargetError::UnexpectedError),
            msg => {
                tracing::error!("Unexpected message received: {:?}", msg);
                Err(GdbTargetError::UnexpectedMessage)
            }
        }
    }
}

impl Breakpoints for HyperlightSandboxTarget {
    fn support_hw_breakpoint(&mut self) -> Option<HwBreakpointOps<'_, Self>> {
        Some(self)
    }
    fn support_sw_breakpoint(&mut self) -> Option<SwBreakpointOps<'_, Self>> {
        Some(self)
    }
}

impl HwBreakpoint for HyperlightSandboxTarget {
    fn add_hw_breakpoint(
        &mut self,
        addr: <Self::Arch as Arch>::Usize,
        _kind: <Self::Arch as Arch>::BreakpointKind,
    ) -> TargetResult<bool, Self> {
        match self.send_command(DebugMsg::AddHwBreakpoint(addr))? {
            DebugResponse::AddHwBreakpoint(rsp) => Ok(rsp),
            DebugResponse::NotAllowed | DebugResponse::ErrorOccurred => Err(TargetError::NonFatal),
            msg => {
                tracing::error!("Unexpected message received: {:?}", msg);
                Err(TargetError::Fatal(GdbTargetError::UnexpectedMessage))
            }
        }
    }

    fn remove_hw_breakpoint(
        &mut self,
        addr: <Self::Arch as Arch>::Usize,
        _kind: <Self::Arch as Arch>::BreakpointKind,
    ) -> TargetResult<bool, Self> {
        match self.send_command(DebugMsg::RemoveHwBreakpoint(addr))? {
            DebugResponse::RemoveHwBreakpoint(rsp) => Ok(rsp),
            DebugResponse::NotAllowed | DebugResponse::ErrorOccurred => Err(TargetError::NonFatal),
            msg => {
                tracing::error!("Unexpected message received: {:?}", msg);
                Err(TargetError::Fatal(GdbTargetError::UnexpectedMessage))
            }
        }
    }
}

impl SwBreakpoint for HyperlightSandboxTarget {
    fn add_sw_breakpoint(
        &mut self,
        addr: <Self::Arch as Arch>::Usize,
        _kind: <Self::Arch as Arch>::BreakpointKind,
    ) -> TargetResult<bool, Self> {
        match self.send_command(DebugMsg::AddSwBreakpoint(addr))? {
            DebugResponse::AddSwBreakpoint(rsp) => Ok(rsp),
            DebugResponse::NotAllowed | DebugResponse::ErrorOccurred => Err(TargetError::NonFatal),
            msg => {
                tracing::error!("Unexpected message received: {:?}", msg);
                Err(TargetError::Fatal(GdbTargetError::UnexpectedMessage))
            }
        }
    }

    fn remove_sw_breakpoint(
        &mut self,
        addr: <Self::Arch as Arch>::Usize,
        _kind: <Self::Arch as Arch>::BreakpointKind,
    ) -> TargetResult<bool, Self> {
        match self.send_command(DebugMsg::RemoveSwBreakpoint(addr))? {
            DebugResponse::RemoveSwBreakpoint(rsp) => Ok(rsp),
            DebugResponse::NotAllowed | DebugResponse::ErrorOccurred => Err(TargetError::NonFatal),
            msg => {
                tracing::error!("Unexpected message received: {:?}", msg);
                Err(TargetError::Fatal(GdbTargetError::UnexpectedMessage))
            }
        }
    }
}

impl MultiThreadResume for HyperlightSandboxTarget {
    fn resume(&mut self) -> Result<(), Self::Error> {
        let actions = std::mem::take(&mut self.resume_actions);
        let scheduler_lock = std::mem::replace(&mut self.scheduler_lock, false);
        match self.send_command(DebugMsg::Resume {
            actions,
            scheduler_lock,
        })? {
            DebugResponse::Resume | DebugResponse::NotAllowed => Ok(()),
            DebugResponse::ErrorOccurred => Err(GdbTargetError::UnexpectedError),
            msg => {
                tracing::error!("Unexpected message received: {:?}", msg);
                Err(GdbTargetError::UnexpectedMessage)
            }
        }
    }

    fn clear_resume_actions(&mut self) -> Result<(), Self::Error> {
        self.resume_actions.clear();
        self.scheduler_lock = false;
        Ok(())
    }

    fn set_resume_action_continue(
        &mut self,
        tid: Tid,
        _signal: Option<Signal>,
    ) -> Result<(), Self::Error> {
        self.set_thread_action(tid, ThreadResumeAction::Continue);
        Ok(())
    }

    #[inline(always)]
    fn support_single_step(&mut self) -> Option<MultiThreadSingleStepOps<'_, Self>> {
        Some(self)
    }

    #[inline(always)]
    fn support_scheduler_locking(&mut self) -> Option<MultiThreadSchedulerLockingOps<'_, Self>> {
        Some(self)
    }
}

impl MultiThreadSingleStep for HyperlightSandboxTarget {
    fn set_resume_action_step(
        &mut self,
        tid: Tid,
        _signal: Option<Signal>,
    ) -> Result<(), Self::Error> {
        self.set_thread_action(tid, ThreadResumeAction::Step);
        Ok(())
    }
}

impl MultiThreadSchedulerLocking for HyperlightSandboxTarget {
    fn set_resume_action_scheduler_lock(&mut self) -> Result<(), Self::Error> {
        self.scheduler_lock = true;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    #[cfg(target_arch = "aarch64")]
    use gdbstub_arch::aarch64::reg::AArch64CoreRegs;

    use super::*;

    #[test]
    fn test_gdb_target() {
        let (gdb_conn, hyp_conn) = DebugCommChannel::unbounded();
        let mut target = HyperlightSandboxTarget::new(hyp_conn);
        let tid1 = Tid::new(1).unwrap();

        gdb_conn
            .send(DebugResponse::ListThreads(vec![1, 2]))
            .unwrap();
        let mut tids = Vec::new();
        target
            .list_active_threads(&mut |t| tids.push(t.get()))
            .unwrap();
        assert_eq!(tids, vec![1, 2]);

        gdb_conn
            .send(DebugResponse::ReadRegisters(Box::default()))
            .unwrap();
        let mut regs: <GdbTargetArch as Arch>::Registers = Default::default();
        assert!(target.read_registers(&mut regs, tid1).is_ok());

        gdb_conn.send(DebugResponse::WriteRegisters).unwrap();
        assert!(target.write_registers(&regs, tid1).is_ok());

        drop(gdb_conn);
        assert!(target.read_registers(&mut regs, tid1).is_err());
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn aarch64_register_conversion_round_trip() {
        let mut common_regs = CommonRegisters::default();
        for (index, value) in common_regs.x.iter_mut().enumerate() {
            *value = 0x1000 + index as u64;
        }
        common_regs.sp = 0x2000;
        common_regs.pc = 0x3000;
        common_regs.pstate = 0xa000_03c5;

        let mut common_fpu = CommonFpu::default();
        for (index, value) in common_fpu.v.iter_mut().enumerate() {
            *value = 0x4000 + index as u128;
        }
        common_fpu.fpcr = 0x5000;
        common_fpu.fpsr = 0x6000;

        let (gdb_conn, hyp_conn) = DebugCommChannel::unbounded();
        let mut target = HyperlightSandboxTarget::new(hyp_conn);
        let tid1 = Tid::new(1).unwrap();
        gdb_conn
            .send(DebugResponse::ReadRegisters(Box::new((
                common_regs,
                common_fpu,
            ))))
            .unwrap();

        let mut gdb_regs = AArch64CoreRegs::default();
        assert!(target.read_registers(&mut gdb_regs, tid1).is_ok());
        assert_eq!(gdb_regs.x, common_regs.x);
        assert_eq!(gdb_regs.sp, common_regs.sp);
        assert_eq!(gdb_regs.pc, common_regs.pc);
        assert_eq!(gdb_regs.cpsr, common_regs.pstate as u32);
        assert_eq!(gdb_regs.v, common_fpu.v);
        assert_eq!(gdb_regs.fpcr, common_fpu.fpcr);
        assert_eq!(gdb_regs.fpsr, common_fpu.fpsr);
        assert!(matches!(
            gdb_conn.recv().unwrap(),
            DebugMsg::ReadRegisters { tid: 1 }
        ));

        gdb_conn.send(DebugResponse::WriteRegisters).unwrap();
        assert!(target.write_registers(&gdb_regs, tid1).is_ok());
        let DebugMsg::WriteRegisters {
            tid: 1,
            regs: written,
        } = gdb_conn.recv().unwrap()
        else {
            panic!("unexpected request");
        };
        assert_eq!(written.0, common_regs);
        assert_eq!(written.1, common_fpu);
    }
}
