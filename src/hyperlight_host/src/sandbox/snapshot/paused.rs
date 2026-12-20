// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The Hyperlight Authors.

//! SMP vCPU continuation state, exit telemetry, and scalar-`OUT` retirement hygiene.

#![allow(dead_code)]

use std::time::Instant;

use hyperlight_common::outb::VmAction;
use serde::{Deserialize, Serialize};

use crate::{HyperlightError, Result};

/// Versioned media type for 1-to-1 stopped-machine move metadata.
/// Distinct from clone snapshot media types and rejected by `Snapshot::load`.
pub const MT_PAUSED_MACHINE_CONFIG_V1: &str =
    "application/vnd.hyperlight.paused-machine.config.v1+json";
/// Media type for digest-bound stopped-machine ELF segment bytes.
#[cfg_attr(not(any(test, all(kvm, target_arch = "x86_64"))), allow(dead_code))]
pub(crate) const MT_PAUSED_MACHINE_IMAGE_V1: &str =
    "application/vnd.hyperlight.paused-machine.image.v1";
/// Media type for digest-bound stopped-machine scratch bytes.
#[cfg_attr(not(any(test, all(kvm, target_arch = "x86_64"))), allow(dead_code))]
pub(crate) const MT_PAUSED_MACHINE_SCRATCH_V1: &str =
    "application/vnd.hyperlight.paused-machine.scratch.v1";

/// Schema version for [`PausedMachineConfig`].
pub const PAUSED_MACHINE_FORMAT_VERSION: u32 = 3;

/// Architectural `RFLAGS.TF` single-step flag forbidden across scalar `OUT` completion.
#[cfg_attr(
    not(any(
        test,
        all(kvm, target_arch = "x86_64"),
        all(mshv3, target_arch = "x86_64")
    )),
    allow(dead_code)
)]
pub(crate) const X86_EFLAGS_TF: u64 = 1 << 8;
/// Architectural `RFLAGS.RF` cleared when retiring an emulated scalar `OUT` instruction.
pub(crate) const X86_EFLAGS_RF: u64 = 1 << 16;
/// `RFLAGS` bits forbidden on `ParkVcpu(112)` retirement (`TF | IF | DF | NT | VM | AC`).
#[cfg_attr(not(any(test, all(kvm, target_arch = "x86_64"))), allow(dead_code))]
pub(crate) const PARK_FORBIDDEN_RFLAGS: u64 = 0x0006_4700;
/// `DR7` bits forbidden on `ParkVcpu(112)` retirement (`L0..L3 | G0..G3 | GD`).
#[cfg_attr(not(any(test, all(kvm, target_arch = "x86_64"))), allow(dead_code))]
pub(crate) const PARK_FORBIDDEN_DR7: u64 = 0x20ff;
/// Forbidden KVM debug/fast-PIO port excluded from scalar `OUT` completion.
#[cfg_attr(not(any(test, all(kvm, target_arch = "x86_64"))), allow(dead_code))]
pub(crate) const FORBIDDEN_PIO_PORT: u16 = 0x7e;
/// `KVM_VCPUEVENT_VALID_PAYLOAD` bit (`1 << 4`) proving `KVM_CAP_EXCEPTION_PAYLOAD` (`164`).
#[cfg_attr(not(any(test, all(kvm, target_arch = "x86_64"))), allow(dead_code))]
pub(crate) const VCPUEVENT_VALID_PAYLOAD: u32 = 16;
/// Required `CR0.PG | CR0.PE` bits for 64-bit paged guest execution.
#[cfg_attr(not(any(test, all(kvm, target_arch = "x86_64"))), allow(dead_code))]
pub(crate) const X86_CR0_PE_PG: u64 = 0x8000_0001;
/// Required `EFER.LMA | EFER.LME` bits for 64-bit long mode.
#[cfg_attr(not(any(test, all(kvm, target_arch = "x86_64"))), allow(dead_code))]
pub(crate) const X86_EFER_LME_LMA: u64 = 0x0000_0500;
/// Required `EL1h` (`SPSel = 1`) with `D | A | I | F` masked on AArch64 warm AP entry.
#[cfg_attr(not(any(test, all(kvm, target_arch = "x86_64"))), allow(dead_code))]
pub(crate) const HVF_PSTATE_EL1H_MASKED: u64 = 0x3c5;
/// Forbidden `MDSCR_EL1` debug-enable bits (`SS | KDE | MDE`) at stopped HVF cuts.
#[cfg_attr(not(any(test, all(kvm, target_arch = "x86_64"))), allow(dead_code))]
pub(crate) const HVF_MDSCR_FORBIDDEN: u64 = (1 << 0) | (1 << 13) | (1 << 15);
/// `SPSR_EL1` / `CPSR` software single-step bit (`SS`, bit `21`), forbidden at stopped HVF cuts.
#[cfg_attr(not(any(test, all(kvm, target_arch = "x86_64"))), allow(dead_code))]
pub(crate) const HVF_CPSR_SS: u64 = 1 << 21;
/// `SCTLR_EL1` pointer-authentication key-enable mask (`EnDB | EnDA | EnIB | EnIA`).
#[cfg_attr(not(any(test, all(kvm, target_arch = "x86_64"))), allow(dead_code))]
pub(crate) const SCTLR_EL1_PAC_EN_MASK: u64 = (1 << 13) | (1 << 27) | (1 << 30) | (1 << 31);

/// Target-independent `kvm_sregs2` byte size and field offsets (`const`-checked on `x86_64` KVM).
#[cfg_attr(not(any(test, all(kvm, target_arch = "x86_64"))), allow(dead_code))]
pub(crate) const SREGS2_BYTES_LEN: usize = 320;
#[cfg_attr(not(any(test, all(kvm, target_arch = "x86_64"))), allow(dead_code))]
pub(crate) const SREGS2_CS_BASE_OFF: usize = 0;
#[cfg_attr(not(any(test, all(kvm, target_arch = "x86_64"))), allow(dead_code))]
pub(crate) const SREGS2_CS_PRESENT_OFF: usize = 15;
#[cfg_attr(not(any(test, all(kvm, target_arch = "x86_64"))), allow(dead_code))]
pub(crate) const SREGS2_CS_DPL_OFF: usize = 16;
#[cfg_attr(not(any(test, all(kvm, target_arch = "x86_64"))), allow(dead_code))]
pub(crate) const SREGS2_CS_L_OFF: usize = 19;
#[cfg_attr(not(any(test, all(kvm, target_arch = "x86_64"))), allow(dead_code))]
pub(crate) const SREGS2_FS_BASE_OFF: usize = 72;
#[cfg_attr(not(any(test, all(kvm, target_arch = "x86_64"))), allow(dead_code))]
pub(crate) const SREGS2_GS_BASE_OFF: usize = 96;
#[cfg_attr(not(any(test, all(kvm, target_arch = "x86_64"))), allow(dead_code))]
pub(crate) const SREGS2_TR_OFF: usize = 144;
#[cfg_attr(not(any(test, all(kvm, target_arch = "x86_64"))), allow(dead_code))]
pub(crate) const SREGS2_GDT_OFF: usize = 192;
#[cfg_attr(not(any(test, all(kvm, target_arch = "x86_64"))), allow(dead_code))]
pub(crate) const SREGS2_IDT_OFF: usize = 208;
#[cfg_attr(not(any(test, all(kvm, target_arch = "x86_64"))), allow(dead_code))]
pub(crate) const SREGS2_CR0_OFF: usize = 224;
#[cfg_attr(not(all(kvm, target_arch = "x86_64")), allow(dead_code))]
pub(crate) const SREGS2_CR2_OFF: usize = 232;
#[cfg_attr(not(any(test, all(kvm, target_arch = "x86_64"))), allow(dead_code))]
pub(crate) const SREGS2_CR3_OFF: usize = 240;
#[cfg_attr(not(any(test, all(kvm, target_arch = "x86_64"))), allow(dead_code))]
pub(crate) const SREGS2_CR4_OFF: usize = 248;
#[cfg_attr(not(any(test, all(kvm, target_arch = "x86_64"))), allow(dead_code))]
pub(crate) const SREGS2_CR8_OFF: usize = 256;
#[cfg_attr(not(any(test, all(kvm, target_arch = "x86_64"))), allow(dead_code))]
pub(crate) const SREGS2_EFER_OFF: usize = 264;
#[cfg_attr(not(any(test, all(kvm, target_arch = "x86_64"))), allow(dead_code))]
pub(crate) const SREGS2_APIC_BASE_OFF: usize = 272;

/// UAPI capability IDs recorded in stopped-machine metadata.
#[cfg_attr(not(any(test, all(kvm, target_arch = "x86_64"))), allow(dead_code))]
pub(crate) const CAP_SYNC_REGS: u32 = 74;
#[cfg_attr(not(any(test, all(kvm, target_arch = "x86_64"))), allow(dead_code))]
pub(crate) const CAP_SIGNAL_MSI: u32 = 77;
#[cfg_attr(not(any(test, all(kvm, target_arch = "x86_64"))), allow(dead_code))]
pub(crate) const CAP_SPLIT_IRQCHIP: u32 = 121;
#[cfg_attr(not(any(test, all(kvm, target_arch = "x86_64"))), allow(dead_code))]
pub(crate) const CAP_IMMEDIATE_EXIT: u32 = 136;
#[cfg_attr(not(any(test, all(kvm, target_arch = "x86_64"))), allow(dead_code))]
pub(crate) const CAP_EXCEPTION_PAYLOAD: u32 = 164;
#[cfg_attr(not(any(test, all(kvm, target_arch = "x86_64"))), allow(dead_code))]
pub(crate) const CAP_SREGS2: u32 = 200;
#[cfg_attr(not(any(test, all(kvm, target_arch = "x86_64"))), allow(dead_code))]
pub(crate) const CAP_XSAVE2: u32 = 208;

/// KVM paravirtualized steal-time MSR (`0x4B56_4D03` in `asm/kvm_para.h`; note
/// `0x4B56_4D05` is `MSR_KVM_POLL_CONTROL`), allowed `READ | WRITE` on KVM SMP and
/// captured/validated across 1-to-1 `PausedMachine` moves.
#[cfg_attr(not(any(test, all(kvm, target_arch = "x86_64"))), allow(dead_code))]
pub(crate) const MSR_KVM_STEAL_TIME: u32 = 0x4b56_4d03;

/// Exact 11-MSR versioned KVM install manifest (`0x3B` `MSR_IA32_TSC_ADJUST` is queried and
/// asserted zero on capture, then excluded from destination `KVM_SET_MSRS`).
#[cfg_attr(not(any(test, all(kvm, target_arch = "x86_64"))), allow(dead_code))]
pub(crate) const STOPPED_MOVE_MSR_MANIFEST: [u32; 11] = [
    0xc000_0103,        // MSR_TSC_AUX
    0xc000_0081,        // MSR_STAR
    0xc000_0082,        // MSR_LSTAR
    0xc000_0084,        // MSR_SFMASK
    0xc000_0083,        // MSR_CSTAR
    0x0000_0174,        // MSR_SYSENTER_CS
    0x0000_0175,        // MSR_SYSENTER_ESP
    0x0000_0176,        // MSR_SYSENTER_EIP
    0xc000_0102,        // MSR_KERNEL_GS_BASE
    0x0000_0277,        // MSR_PAT
    MSR_KVM_STEAL_TIME, // MSR_KVM_STEAL_TIME
];

/// Exact 10-MSR versioned per-VP MSHV install manifest (`0x3B` and `0x6E0` are asserted zero,
/// and partition-wide `0x4000_0000`, `0x4000_0001`, and `0x4000_0021` are stored on the backend).
#[cfg_attr(not(any(test, all(mshv3, target_arch = "x86_64"))), allow(dead_code))]
pub(crate) const MSHV_STOPPED_MOVE_MSR_MANIFEST: [u32; 10] = [
    0xc000_0103, // MSR_TSC_AUX
    0xc000_0081, // MSR_STAR
    0xc000_0082, // MSR_LSTAR
    0xc000_0084, // MSR_SFMASK
    0xc000_0083, // MSR_CSTAR
    0x0000_0174, // MSR_SYSENTER_CS
    0x0000_0175, // MSR_SYSENTER_ESP
    0x0000_0176, // MSR_SYSENTER_EIP
    0xc000_0102, // MSR_KERNEL_GS_BASE
    0x0000_0277, // MSR_PAT
];

/// `MSR_IA32_TSC_ADJUST` (`0x3B`), asserted zero on source and readback, excluded from `SET_MSRS`.
#[cfg_attr(not(any(test, all(kvm, target_arch = "x86_64"))), allow(dead_code))]
pub(crate) const MSR_IA32_TSC_ADJUST_INDEX: u32 = 0x3b;

/// Explicit approval of a guest ELF whose warm-entry assembly and page-table
/// roots satisfy stopped-machine move invariants.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StoppedMoveGuestProfile {
    elf_sha256: [u8; 32],
}

impl StoppedMoveGuestProfile {
    /// Approve a guest binary identified by its exact SHA-256 digest for
    /// stopped-machine 1-to-1 live moves (including `CPL0` syscall guests).
    pub const fn from_elf_sha256(elf_sha256: [u8; 32]) -> Self {
        Self { elf_sha256 }
    }

    /// Expected SHA-256 digest of the approved guest ELF.
    pub const fn elf_sha256(self) -> [u8; 32] {
        self.elf_sha256
    }
}

/// Frozen host continuation owed to a stopped vCPU.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrozenContinuation {
    /// Stopped on an ordinary instruction boundary or after retiring `Wait`/`SendIpi`.
    RunningOrInterrupted,
    /// Retired `ParkVcpu(112)` after `AllEffectsSettled` with unclaimed wake bit and original deadline.
    RetiredParkUnclaimed {
        /// Original monotonic host `Instant` deadline, if timed.
        deadline: Option<Instant>,
    },
    /// Claimed wake/deadline before `Finishing` and installed `(rip, rsp, rdi, rsi, rflags = 2)` once.
    ClaimedWakeInstalled,
    /// Retired ordinary non-startup BSP `Halt(108)` after `AllEffectsSettled`.
    CompletedBspHalt,
}

/// Cumulative host call, VM exit, and IPI counters for an x86-64 KVM SMP sandbox.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KvmSmpExitStats {
    /// Host-initiated guest function calls (`Sandbox::call`) executed after boot.
    pub host_calls: u64,
    /// Guest `KVM_RUN` exits across all vCPUs (excluding scalar-`OUT` completion runs).
    pub vm_exits: u64,
    /// `VmAction::Wait` (`109`) exits across all vCPUs.
    pub virtq_notify_exits: u64,
    /// `VmAction::Halt` (`108`) exits on BSP 0.
    pub halt_exits: u64,
    /// `VmAction::StartVcpu` (`110`) exits on BSP 0.
    pub start_vcpu_exits: u64,
    /// `VmAction::SendIpi` (`111`) exits across all vCPUs.
    pub send_ipi_exits: u64,
    /// `VmAction::ParkVcpu` (`112`) exits across APs.
    pub park_vcpu_exits: u64,
    /// Signal-interrupted (`EINTR`) `KVM_RUN` exits after guest entry.
    pub kick_eintr_exits: u64,
    /// `immediate_exit = 1` scalar-`OUT` retirement `KVM_RUN`s across all vCPUs.
    pub scalar_out_retirements: u64,
    /// Physical xAPIC MSIs injected via `KVM_SIGNAL_MSI`.
    pub signal_msis: u64,
    /// Duplicate parked-AP IPIs coalesced without a redundant `KVM_SIGNAL_MSI` ioctl.
    pub coalesced_ipis: u64,
    /// Epochs where an online untimed-parked AP stayed dormant with zero thread wakeups.
    pub dormant_ap_epochs: u64,
}

impl std::ops::Sub for KvmSmpExitStats {
    type Output = Self;

    fn sub(self, rhs: Self) -> Self {
        Self {
            host_calls: self.host_calls.saturating_sub(rhs.host_calls),
            vm_exits: self.vm_exits.saturating_sub(rhs.vm_exits),
            virtq_notify_exits: self
                .virtq_notify_exits
                .saturating_sub(rhs.virtq_notify_exits),
            halt_exits: self.halt_exits.saturating_sub(rhs.halt_exits),
            start_vcpu_exits: self.start_vcpu_exits.saturating_sub(rhs.start_vcpu_exits),
            send_ipi_exits: self.send_ipi_exits.saturating_sub(rhs.send_ipi_exits),
            park_vcpu_exits: self.park_vcpu_exits.saturating_sub(rhs.park_vcpu_exits),
            kick_eintr_exits: self.kick_eintr_exits.saturating_sub(rhs.kick_eintr_exits),
            scalar_out_retirements: self
                .scalar_out_retirements
                .saturating_sub(rhs.scalar_out_retirements),
            signal_msis: self.signal_msis.saturating_sub(rhs.signal_msis),
            coalesced_ipis: self.coalesced_ipis.saturating_sub(rhs.coalesced_ipis),
            dormant_ap_epochs: self.dormant_ap_epochs.saturating_sub(rhs.dormant_ap_epochs),
        }
    }
}

/// Serializable tag for [`FrozenContinuation`] stored inside [`PausedMachineConfig`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub(crate) enum ContinuationTag {
    RunningOrInterrupted {
        resume_rip: u64,
        resume_rsp: u64,
        argument: u64,
    },
    RetiredParkUnclaimed {
        timed: bool,
        resume_rip: u64,
        resume_rsp: u64,
        argument: u64,
    },
    ClaimedWakeInstalled {
        resume_rip: u64,
        resume_rsp: u64,
        argument: u64,
    },
    CompletedBspHalt {
        dispatch_rip: u64,
        dispatch_rsp: u64,
    },
}

#[cfg_attr(not(any(test, all(kvm, target_arch = "x86_64"))), allow(dead_code))]
impl ContinuationTag {
    /// Return `(resume_rip, resume_rsp, argument)` for AP continuations, or `None` for BSP halt.
    pub(crate) const fn ap_resume_tuple(self) -> Option<(u64, u64, u64)> {
        match self {
            Self::RunningOrInterrupted {
                resume_rip,
                resume_rsp,
                argument,
            }
            | Self::RetiredParkUnclaimed {
                resume_rip,
                resume_rsp,
                argument,
                ..
            }
            | Self::ClaimedWakeInstalled {
                resume_rip,
                resume_rsp,
                argument,
            } => Some((resume_rip, resume_rsp, argument)),
            Self::CompletedBspHalt { .. } => None,
        }
    }
}

/// General-purpose register snapshot used by scalar-`OUT` completion verification and move state.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct PausedGprs {
    pub rax: u64,
    pub rbx: u64,
    pub rcx: u64,
    pub rdx: u64,
    pub rsi: u64,
    pub rdi: u64,
    pub rsp: u64,
    pub rbp: u64,
    pub r8: u64,
    pub r9: u64,
    pub r10: u64,
    pub r11: u64,
    pub r12: u64,
    pub r13: u64,
    pub r14: u64,
    pub r15: u64,
    pub rip: u64,
    pub rflags: u64,
}

/// Impossible architectural register sentinel written into `kvm_run.s.regs.regs`
/// with `kvm_dirty_regs = 0` before `KVM_RUN` (`rip` non-canonical, `rflags` reserved bits set).
#[cfg_attr(not(any(test, all(kvm, target_arch = "x86_64"))), allow(dead_code))]
pub(crate) const POISON_GPRS: PausedGprs = PausedGprs {
    rax: 0xdead_ead0_0000_0001,
    rbx: 0xdead_ead0_0000_0002,
    rcx: 0xdead_ead0_0000_0003,
    rdx: 0xdead_ead0_0000_0004,
    rsi: 0xdead_ead0_0000_0005,
    rdi: 0xdead_ead0_0000_0006,
    rsp: 0xdead_ead0_0000_0007,
    rbp: 0xdead_ead0_0000_0008,
    r8: 0xdead_ead0_0000_0009,
    r9: 0xdead_ead0_0000_000a,
    r10: 0xdead_ead0_0000_000b,
    r11: 0xdead_ead0_0000_000c,
    r12: 0xdead_ead0_0000_000d,
    r13: 0xdead_ead0_0000_000e,
    r14: 0xdead_ead0_0000_000f,
    r15: 0xdead_ead0_0000_0010,
    rip: 0xdead_0000_dead_0002,
    rflags: u64::MAX,
};

impl PausedGprs {
    #[cfg_attr(not(any(test, all(kvm, target_arch = "x86_64"))), allow(dead_code))]
    pub(crate) fn non_rip_gprs_equal(&self, other: &Self) -> bool {
        [
            self.rax, self.rbx, self.rcx, self.rdx, self.rsi, self.rdi, self.rsp, self.rbp,
            self.r8, self.r9, self.r10, self.r11, self.r12, self.r13, self.r14, self.r15,
        ] == [
            other.rax, other.rbx, other.rcx, other.rdx, other.rsi, other.rdi, other.rsp, other.rbp,
            other.r8, other.r9, other.r10, other.r11, other.r12, other.r13, other.r14, other.r15,
        ]
    }
}

/// Decode a native 64-bit scalar 32-bit `OUT` instruction (`0xEF` or `0xE7 ib`)
/// in sealed guest `.text`, enforcing per-port CPU/startup eligibility and rejecting `0x7e`.
#[cfg_attr(not(any(test, all(kvm, target_arch = "x86_64"))), allow(dead_code))]
pub(crate) fn decode_scalar_out_bytes(
    bytes: &[u8],
    rdx: u64,
    port: u16,
    cpu_id: usize,
    startup: bool,
) -> Result<u64> {
    let invalid = |reason| HyperlightError::InvalidPausedMachine { reason };
    if port == FORBIDDEN_PIO_PORT {
        return Err(invalid("forbidden PIO port 0x7e"));
    }
    let allowed = match port {
        p if p == VmAction::Halt as u16 => cpu_id == 0,
        p if p == VmAction::Wait as u16 => cpu_id < 8,
        p if p == VmAction::StartVcpu as u16 => cpu_id == 0 && startup,
        p if p == VmAction::SendIpi as u16 => cpu_id < 8,
        p if p == VmAction::ParkVcpu as u16 => cpu_id < 8,
        _ => false,
    };
    if !allowed {
        return Err(invalid("disallowed scalar OUT port for vCPU or epoch role"));
    }
    match bytes {
        [0xef, ..] if (rdx & 0xffff) == u64::from(port) => Ok(1),
        [0xe7, imm, ..] if u16::from(*imm) == port => Ok(2),
        _ => Err(invalid(
            "instruction at RIP is not a native scalar 32-bit OUT",
        )),
    }
}

/// Enforce `TF == 0` across all scalar `OUT` completions plus `ParkVcpu(112)` hygiene.
#[cfg_attr(not(any(test, all(kvm, target_arch = "x86_64"))), allow(dead_code))]
pub(crate) fn verify_scalar_out_hygiene(rflags: u64, port: u16, dr7: u64) -> Result<()> {
    if (rflags & X86_EFLAGS_TF) != 0 {
        return Err(HyperlightError::InvalidPausedMachine {
            reason: "scalar OUT completion requires RFLAGS.TF == 0",
        });
    }
    if port == VmAction::ParkVcpu as u16 {
        verify_park_hygiene(rflags, dr7)?;
    }
    Ok(())
}

/// Enforce `ParkVcpu(112)` retirement hygiene (`(rflags & 0x0006_4700) == 0`, `(dr7 & 0x20ff) == 0`).
#[cfg_attr(not(any(test, all(kvm, target_arch = "x86_64"))), allow(dead_code))]
pub(crate) fn verify_park_hygiene(rflags: u64, dr7: u64) -> Result<()> {
    if (rflags & PARK_FORBIDDEN_RFLAGS) != 0 {
        return Err(HyperlightError::InvalidPausedMachine {
            reason: "ParkVcpu(112) requires IF, TF, DF, NT, VM and AC clear in RFLAGS",
        });
    }
    if (dr7 & PARK_FORBIDDEN_DR7) != 0 {
        return Err(HyperlightError::InvalidPausedMachine {
            reason: "ParkVcpu(112) requires hardware debug traps disabled in DR7",
        });
    }
    Ok(())
}

/// Verify post-completion synced registers against `old` (`15` non-RIP GPRs equal,
/// `rip == old.rip + insn_len`, `rflags == (old.rflags & !X86_EFLAGS_RF)`).
#[cfg_attr(not(any(test, all(kvm, target_arch = "x86_64"))), allow(dead_code))]
pub(crate) fn verify_scalar_out_completion(
    old: &PausedGprs,
    new: &PausedGprs,
    insn_len: u64,
) -> Result<()> {
    let invalid = |reason| HyperlightError::InvalidPausedMachine { reason };
    if !matches!(insn_len, 1 | 2) {
        return Err(invalid("invalid scalar OUT instruction length"));
    }
    if new == &POISON_GPRS {
        return Err(invalid(
            "KVM_RUN returned without syncing registers over poison sentinel",
        ));
    }
    if !old.non_rip_gprs_equal(new) {
        return Err(invalid("scalar OUT completion mutated a non-RIP GPR"));
    }
    if old.rip.checked_add(insn_len) != Some(new.rip) {
        return Err(invalid(
            "scalar OUT completion did not advance RIP by instruction length",
        ));
    }
    if new.rflags != (old.rflags & !X86_EFLAGS_RF) {
        return Err(invalid("scalar OUT completion produced unexpected RFLAGS"));
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct PausedCapabilityProfile {
    pub signal_msi_cap: u32,
    pub sync_regs_cap: u32,
    pub split_irqchip_cap: u32,
    pub split_irqchip_routes: u32,
    pub immediate_exit_cap: u32,
    pub exception_payload_cap: u32,
    pub sregs2_cap: u32,
    pub xsave2_cap: u32,
    pub xsave2_len: usize,
    pub disabled_quirks2: u64,
    pub apicv_disabled: bool,
}

pub(crate) fn merge_slot_dirty_log(
    dirty: &mut [u64],
    first_page: usize,
    page_count: usize,
    log: &[u64],
) -> Result<()> {
    let end_page = first_page
        .checked_add(page_count)
        .ok_or_else(|| crate::new_error!("dirty slot page range overflows"))?;
    if end_page > dirty.len() * 64 || log.len() < page_count.div_ceil(64) {
        return Err(crate::new_error!("dirty slot bitmap shorter than segment"));
    }
    for (word, &bits) in log.iter().take(page_count.div_ceil(64)).enumerate() {
        let mut bits = bits;
        while bits != 0 {
            let bit = bits.trailing_zeros() as usize;
            let rel = word * 64 + bit;
            if rel < page_count {
                let page = first_page + rel;
                dirty[page / 64] |= 1u64 << (page % 64);
            }
            bits &= bits - 1;
        }
    }
    Ok(())
}

pub(crate) fn dirty_page_indices(dirty: &[u64], total_pages: usize) -> Vec<usize> {
    let mut out = Vec::new();
    for (w, &bits) in dirty.iter().enumerate() {
        let mut bits = bits;
        while bits != 0 {
            let bit = bits.trailing_zeros() as usize;
            let page = w * 64 + bit;
            if page < total_pages {
                out.push(page);
            }
            bits &= bits - 1;
        }
    }
    out
}
