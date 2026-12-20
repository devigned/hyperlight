// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The Hyperlight Authors.

//! Linear 1-to-1 stopped-machine live move (`PausedMachine`), 5-step CPU/LAPIC/TSC
//! state validation, scalar-`OUT` completion hygiene, and canonical 4 KiB sparse page runs.

use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use hyperlight_common::flatbuffer_wrappers::host_function_details::HostFunctionDetails;
use hyperlight_common::layout::XAPIC_BASE_GPA;
use hyperlight_common::outb::{OutBAction, VmAction};
use hyperlight_common::version_note::FEATURE_SMP;
use hyperlight_common::vmem::PAGE_SIZE;
use serde::{Deserialize, Serialize};
#[cfg(test)]
use sha2::{Digest, Sha256};

use crate::mem::layout::SandboxMemoryLayout;
use crate::mem::virtq::SmpVirtqState;
use crate::sandbox::host_funcs::FunctionRegistry;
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
    /// Stopped on an ordinary instruction boundary or after retiring `VirtqNotify`/`SendIpi`.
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
    /// `OutBAction::VirtqNotify` (`109`) exits across all vCPUs.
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
        p if p == OutBAction::VirtqNotify as u16 => cpu_id < 8,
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

/// Merge a harvested `KVM_GET_DIRTY_LOG` slot bitmap back into source `HostCow`
/// `Backing.dirty` so `Backing::reset()` retains pre-capture guest writes.
#[cfg_attr(not(any(test, all(kvm, target_arch = "x86_64"))), allow(dead_code))]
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

/// Pre-mark host-populated pages in destination `HostCow` `Backing.dirty`
/// (since `KVM_MEM_LOG_DIRTY_PAGES` does not track host writes onto `PrivateFileView`).
#[cfg_attr(not(any(test, all(kvm, target_arch = "x86_64"))), allow(dead_code))]
pub(crate) fn premark_slot_dirty_pages(
    dirty: &mut [u64],
    first_page: usize,
    page_count: usize,
    rel_pages: impl IntoIterator<Item = usize>,
) -> Result<()> {
    let end_page = first_page
        .checked_add(page_count)
        .ok_or_else(|| crate::new_error!("destination HostCow page range overflows"))?;
    if end_page > dirty.len() * 64 {
        return Err(crate::new_error!("destination HostCow bitmap too small"));
    }
    for rel in rel_pages {
        if rel >= page_count {
            return Err(crate::new_error!(
                "destination HostCow page index out of bounds"
            ));
        }
        let page = first_page + rel;
        dirty[page / 64] |= 1u64 << (page % 64);
    }
    Ok(())
}

mod sparse_blob {
    use hyperlight_common::vmem::PAGE_SIZE;
    use serde::{Deserialize, Serialize};
    use sha2::{Digest, Sha256};

    use crate::{HyperlightError, Result};

    /// Canonical wire magic for [`SparsePageBlob`] (`"HLSPB01\0"`).
    pub(super) const SPARSE_BLOB_MAGIC: [u8; 8] = *b"HLSPB01\0";
    /// Byte length of the canonical [`SparsePageBlob`] wire header (`magic + total_len + run_count + reserved`).
    pub(crate) const SPARSE_BLOB_HEADER_LEN: usize = 24;

    #[cfg_attr(
        not(any(
            test,
            all(kvm, target_arch = "x86_64"),
            all(mshv3, target_arch = "x86_64"),
            all(hvf, target_arch = "aarch64")
        )),
        allow(dead_code)
    )]
    pub(super) const ZERO_PAGE: [u8; PAGE_SIZE] = [0u8; PAGE_SIZE];

    /// Fast cacheline-batched zero check over `bytes` with zero `unsafe`.
    #[inline]
    pub(crate) fn is_all_zero_slice(bytes: &[u8]) -> bool {
        let (blocks, tail) = bytes.as_chunks::<64>();
        for block in blocks {
            let mut acc = 0u64;
            let (words, _) = block.as_chunks::<8>();
            for word in words {
                acc |= u64::from_ne_bytes(*word);
            }
            if acc != 0 {
                return false;
            }
        }
        let (words, rem) = tail.as_chunks::<8>();
        for word in words {
            if u64::from_ne_bytes(*word) != 0 {
                return false;
            }
        }
        rem.iter().all(|&b| b == 0)
    }

    fn compute_sparse_parts_sha256(
        total_len: usize,
        runs: &[SparsePageRun],
        nonzero_bytes: &[u8],
    ) -> [u8; 32] {
        let mut hasher = Sha256::new();
        hasher.update(SPARSE_BLOB_MAGIC);
        hasher.update((total_len as u64).to_le_bytes());
        hasher.update((runs.len() as u32).to_le_bytes());
        hasher.update(0u32.to_le_bytes());
        for run in runs {
            hasher.update(run.start_page.to_le_bytes());
            hasher.update(run.page_count.to_le_bytes());
        }
        hasher.update(nonzero_bytes);
        hasher.finalize().into()
    }

    /// Contiguous run of non-zero 4 KiB pages (plus optional final partial tail page) inside [`SparsePageBlob`].
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(deny_unknown_fields)]
    pub(crate) struct SparsePageRun {
        pub start_page: u32,
        pub page_count: u32,
    }

    /// Canonical sparse 4 KiB page-run payload for stopped-machine image and scratch memory.
    ///
    /// Adjacent non-zero pages are coalesced into strictly non-adjacent monotonic runs
    /// (`prev_end < next.start_page`), all-zero pages are elided from both `runs` and
    /// `nonzero_bytes`, and `sha256` is computed once at construction or wire decode.
    #[derive(Clone, Debug)]
    pub(crate) struct SparsePageBlob {
        total_len: usize,
        runs: Box<[SparsePageRun]>,
        nonzero_bytes: Box<[u8]>,
        sha256: [u8; 32],
        validated: bool,
    }

    impl PartialEq for SparsePageBlob {
        fn eq(&self, other: &Self) -> bool {
            self.total_len == other.total_len
                && self.sha256 == other.sha256
                && self.runs == other.runs
                && self.nonzero_bytes == other.nonzero_bytes
        }
    }

    impl Eq for SparsePageBlob {}

    /// Streaming single-pass builder for [`SparsePageBlob`].
    #[cfg_attr(
        not(any(
            test,
            all(kvm, target_arch = "x86_64"),
            all(mshv3, target_arch = "x86_64"),
            all(hvf, target_arch = "aarch64")
        )),
        allow(dead_code)
    )]
    pub(crate) struct SparsePageBuilder {
        total_len: usize,
        consumed_len: usize,
        page_idx: u32,
        partial: [u8; PAGE_SIZE],
        partial_len: usize,
        runs: Vec<SparsePageRun>,
        nonzero_bytes: Vec<u8>,
    }

    #[cfg_attr(
        not(any(
            test,
            all(kvm, target_arch = "x86_64"),
            all(mshv3, target_arch = "x86_64"),
            all(hvf, target_arch = "aarch64")
        )),
        allow(dead_code)
    )]
    impl SparsePageBuilder {
        pub(crate) fn new(total_len: usize) -> Result<Self> {
            let full = total_len / PAGE_SIZE;
            let tail = usize::from(!total_len.is_multiple_of(PAGE_SIZE));
            let total_pages =
                full.checked_add(tail)
                    .ok_or(HyperlightError::InvalidPausedMachine {
                        reason: "sparse page blob total_len overflows page count",
                    })?;
            if total_pages > u32::MAX as usize {
                return Err(HyperlightError::InvalidPausedMachine {
                    reason: "sparse page blob exceeds u32 page index limit",
                });
            }
            Ok(Self {
                total_len,
                consumed_len: 0,
                page_idx: 0,
                partial: [0u8; PAGE_SIZE],
                partial_len: 0,
                runs: Vec::new(),
                nonzero_bytes: Vec::new(),
            })
        }

        #[inline]
        fn push_page(&mut self, page: &[u8]) {
            let idx = self.page_idx;
            self.page_idx = self.page_idx.saturating_add(1);
            if is_all_zero_slice(page) {
                return;
            }
            if let Some(last) = self.runs.last_mut()
                && last.start_page + last.page_count == idx
            {
                last.page_count += 1;
            } else {
                self.runs.push(SparsePageRun {
                    start_page: idx,
                    page_count: 1,
                });
            }
            self.nonzero_bytes.extend_from_slice(page);
        }

        #[cfg_attr(
            not(any(
                all(target_os = "linux", not(any(miri, loom))),
                all(target_os = "macos", not(any(miri, loom)))
            )),
            allow(dead_code)
        )]
        fn skip_zero_pages(&mut self, page_count: usize) -> Result<()> {
            if page_count == 0 {
                return Ok(());
            }
            if self.partial_len != 0 {
                return Err(HyperlightError::InvalidPausedMachine {
                    reason: "sparse page builder cannot skip pages with a partial page buffered",
                });
            }
            let skip_bytes =
                page_count
                    .checked_mul(PAGE_SIZE)
                    .ok_or(HyperlightError::InvalidPausedMachine {
                        reason: "sparse page builder zero-page skip overflows byte length",
                    })?;
            let next_consumed = self.consumed_len.checked_add(skip_bytes).ok_or(
                HyperlightError::InvalidPausedMachine {
                    reason: "sparse page builder input overflows total_len",
                },
            )?;
            if next_consumed > self.total_len {
                return Err(HyperlightError::InvalidPausedMachine {
                    reason: "sparse page builder input exceeds total_len",
                });
            }
            let skip_u32 =
                u32::try_from(page_count).map_err(|_| HyperlightError::InvalidPausedMachine {
                    reason: "sparse page builder zero-page skip exceeds u32 page index limit",
                })?;
            self.page_idx = self.page_idx.checked_add(skip_u32).ok_or(
                HyperlightError::InvalidPausedMachine {
                    reason: "sparse page blob exceeds u32 page index limit",
                },
            )?;
            self.consumed_len = next_consumed;
            Ok(())
        }

        pub(crate) fn push_slice(&mut self, mut bytes: &[u8]) -> Result<()> {
            let next_consumed = self.consumed_len.checked_add(bytes.len()).ok_or(
                HyperlightError::InvalidPausedMachine {
                    reason: "sparse page builder input overflows total_len",
                },
            )?;
            if next_consumed > self.total_len {
                return Err(HyperlightError::InvalidPausedMachine {
                    reason: "sparse page builder input exceeds total_len",
                });
            }
            self.consumed_len = next_consumed;

            if self.partial_len != 0 {
                let need = PAGE_SIZE - self.partial_len;
                let take = need.min(bytes.len());
                self.partial[self.partial_len..self.partial_len + take]
                    .copy_from_slice(&bytes[..take]);
                self.partial_len += take;
                bytes = &bytes[take..];
                if self.partial_len == PAGE_SIZE {
                    let full = self.partial;
                    self.partial_len = 0;
                    self.push_page(&full);
                }
            }

            let (chunks, rem) = bytes.as_chunks::<PAGE_SIZE>();
            for page in chunks {
                self.push_page(page);
            }
            if !rem.is_empty() {
                self.partial[..rem.len()].copy_from_slice(rem);
                self.partial_len = rem.len();
            }
            Ok(())
        }

        pub(crate) fn finish(mut self) -> Result<SparsePageBlob> {
            if self.consumed_len != self.total_len {
                return Err(HyperlightError::InvalidPausedMachine {
                    reason: "sparse page builder finished before total_len",
                });
            }
            if self.partial_len != 0 {
                let len = self.partial_len;
                let tail = self.partial;
                self.partial_len = 0;
                self.push_page(&tail[..len]);
            }
            let runs = self.runs.into_boxed_slice();
            let nonzero_bytes = self.nonzero_bytes.into_boxed_slice();
            let sha256 = compute_sparse_parts_sha256(self.total_len, &runs, &nonzero_bytes);
            let mut blob = SparsePageBlob {
                total_len: self.total_len,
                runs,
                nonzero_bytes,
                sha256,
                validated: false,
            };
            blob.validate_structural()?;
            blob.validated = true;
            Ok(blob)
        }
    }

    /// Monotonic page cursor over a validated [`SparsePageBlob`].
    #[cfg_attr(
        not(any(
            test,
            all(kvm, target_arch = "x86_64"),
            all(mshv3, target_arch = "x86_64"),
            all(hvf, target_arch = "aarch64")
        )),
        allow(dead_code)
    )]
    pub(crate) struct SparsePageCursor<'a> {
        blob: &'a SparsePageBlob,
        total_pages: usize,
        run_idx: usize,
        run_nz_offset: usize,
        last_page: Option<usize>,
    }

    #[cfg_attr(
        not(any(
            test,
            all(kvm, target_arch = "x86_64"),
            all(mshv3, target_arch = "x86_64"),
            all(hvf, target_arch = "aarch64")
        )),
        allow(dead_code)
    )]
    impl<'a> SparsePageCursor<'a> {
        /// Return `Some(page_bytes)` if `abs_page` is non-zero, or `None` if elided (all-zero).
        /// Rejects non-monotonic `abs_page` queries.
        pub(crate) fn page_bytes(&mut self, abs_page: usize) -> Result<Option<&'a [u8]>> {
            if abs_page >= self.total_pages {
                return Err(HyperlightError::InvalidPausedMachine {
                    reason: "sparse page cursor page index out of bounds",
                });
            }
            if self.last_page.is_some_and(|prev| abs_page < prev) {
                return Err(HyperlightError::InvalidPausedMachine {
                    reason: "sparse page cursor requires non-decreasing page order",
                });
            }
            self.last_page = Some(abs_page);
            while self.run_idx < self.blob.runs.len() {
                let run = self.blob.runs[self.run_idx];
                let end_page = (run.start_page as usize) + (run.page_count as usize);
                if end_page <= abs_page {
                    self.run_nz_offset += self.blob.run_byte_range(run)?.len();
                    self.run_idx += 1;
                } else {
                    break;
                }
            }
            if self.run_idx >= self.blob.runs.len() {
                return Ok(None);
            }
            let run = self.blob.runs[self.run_idx];
            let start_page = run.start_page as usize;
            if abs_page < start_page {
                return Ok(None);
            }
            let page_in_run = abs_page - start_page;
            let nz_start = self.run_nz_offset + page_in_run * PAGE_SIZE;
            let page_len = (self.blob.total_len - abs_page * PAGE_SIZE).min(PAGE_SIZE);
            Ok(Some(
                &self.blob.nonzero_bytes[nz_start..nz_start + page_len],
            ))
        }
    }

    impl SparsePageBlob {
        /// Scan `bytes` in a single pass of 4 KiB pages, eliding all-zero pages and coalescing runs.
        #[cfg_attr(
            not(any(
                test,
                all(kvm, target_arch = "x86_64"),
                all(mshv3, target_arch = "x86_64"),
                all(hvf, target_arch = "aarch64")
            )),
            allow(dead_code)
        )]
        pub(crate) fn from_slice(bytes: &[u8]) -> Result<Self> {
            let mut builder = SparsePageBuilder::new(bytes.len())?;
            builder.push_slice(bytes)?;
            builder.finish()
        }

        /// Capture canonical sparse 4 KiB page runs from an anonymous demand-zero host mapping
        /// (`ExclusiveSharedMemory` or `FrozenScratch`), skipping uninstantiated host pages
        /// without faulting them into RSS.
        ///
        /// Falls back to [`Self::from_slice`] under Miri/Loom, on platforms without residency
        /// introspection, or whenever `bytes` is not aligned to the runtime host page size.
        #[cfg_attr(
            not(any(
                test,
                all(kvm, target_arch = "x86_64"),
                all(mshv3, target_arch = "x86_64"),
                all(hvf, target_arch = "aarch64")
            )),
            allow(dead_code)
        )]
        pub(crate) fn from_host_aligned_slice(bytes: &[u8]) -> Result<Self> {
            if bytes.is_empty() || cfg!(any(miri, loom)) {
                return Self::from_slice(bytes);
            }
            let host_page = page_size::get();
            if host_page == 0
                || !host_page.is_multiple_of(PAGE_SIZE)
                || !(bytes.as_ptr() as usize).is_multiple_of(host_page)
                || !bytes.len().is_multiple_of(host_page)
            {
                return Self::from_slice(bytes);
            }
            if let Some(res) = Self::from_host_aligned_slice_os(bytes, host_page) {
                return res;
            }
            Self::from_slice(bytes)
        }

        #[cfg(all(target_os = "linux", not(any(miri, loom))))]
        fn from_host_aligned_slice_os(bytes: &[u8], host_page: usize) -> Option<Result<Self>> {
            use std::os::unix::fs::FileExt;

            const PAGEMAP_POPULATED_MASK: u64 = (1u64 << 63) | (1u64 << 62);
            const CHUNK_ENTRIES: usize = 4096;

            let host_pages = bytes.len() / host_page;
            let guest_pages_per_host = host_page / PAGE_SIZE;
            let first_vpn = (bytes.as_ptr() as usize) / host_page;
            let base_pagemap_off = u64::try_from(first_vpn).ok()?.checked_mul(8)?;
            let total_pm_bytes = u64::try_from(host_pages).ok()?.checked_mul(8)?;
            let end_pagemap_off = base_pagemap_off.checked_add(total_pm_bytes)?;
            let _ = i64::try_from(end_pagemap_off).ok()?;

            let file = std::fs::File::open("/proc/self/pagemap").ok()?;
            let mut builder = match SparsePageBuilder::new(bytes.len()) {
                Ok(b) => b,
                Err(e) => return Some(Err(e)),
            };
            let mut raw_buf = [0u8; CHUNK_ENTRIES * 8];
            let mut done_hp = 0usize;

            while done_hp < host_pages {
                let batch = (host_pages - done_hp).min(CHUNK_ENTRIES);
                let mut dst = &mut raw_buf[..batch * 8];
                let mut off = base_pagemap_off + (done_hp as u64) * 8;
                while !dst.is_empty() {
                    match file.read_at(dst, off) {
                        Ok(0) => return None,
                        Ok(n) => {
                            dst = &mut dst[n..];
                            off += n as u64;
                        }
                        Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                        Err(_) => return None,
                    }
                }
                let (entries, _) = raw_buf[..batch * 8].as_chunks::<8>();
                let mut i = 0usize;
                while i < batch {
                    let populated = (u64::from_ne_bytes(entries[i]) & PAGEMAP_POPULATED_MASK) != 0;
                    let start = i;
                    i += 1;
                    while i < batch
                        && ((u64::from_ne_bytes(entries[i]) & PAGEMAP_POPULATED_MASK) != 0)
                            == populated
                    {
                        i += 1;
                    }
                    if populated {
                        let byte_start = (done_hp + start) * host_page;
                        let byte_end = (done_hp + i) * host_page;
                        if let Err(e) = builder.push_slice(&bytes[byte_start..byte_end]) {
                            return Some(Err(e));
                        }
                    } else if let Err(e) =
                        builder.skip_zero_pages((i - start) * guest_pages_per_host)
                    {
                        return Some(Err(e));
                    }
                }
                done_hp += batch;
            }

            Some(builder.finish())
        }

        #[cfg(all(target_os = "macos", not(any(miri, loom))))]
        fn from_host_aligned_slice_os(bytes: &[u8], host_page: usize) -> Option<Result<Self>> {
            const CHUNK_PAGES: usize = 4096;

            let host_pages = bytes.len() / host_page;
            let guest_pages_per_host = host_page / PAGE_SIZE;
            let mut builder = match SparsePageBuilder::new(bytes.len()) {
                Ok(b) => b,
                Err(e) => return Some(Err(e)),
            };
            let mut vec_buf = [0 as libc::c_char; CHUNK_PAGES];
            let mut done_hp = 0usize;

            while done_hp < host_pages {
                let batch = (host_pages - done_hp).min(CHUNK_PAGES);
                let chunk_offset = done_hp * host_page;
                let chunk_len = batch * host_page;
                // SAFETY: `bytes.as_ptr()` and `host_page` are aligned to `page_size::get()` and
                // `chunk_offset + chunk_len <= bytes.len()`, so XNU `mincore` inspects exact host
                // pages `[addr, addr + chunk_len)` and writes `batch <= vec_buf.len()` status bytes.
                let rc = unsafe {
                    libc::mincore(
                        bytes.as_ptr().add(chunk_offset).cast::<libc::c_void>(),
                        chunk_len,
                        vec_buf.as_mut_ptr(),
                    )
                };
                if rc != 0 {
                    return None;
                }
                let statuses = &vec_buf[..batch];
                let mut i = 0usize;
                while i < batch {
                    // XNU `vm_map_mincore` sets `MINCORE_ANONYMOUS` (`0x80`) on every slot of
                    // an anonymous VMA even before any `vm_object` or `vm_page_t` exists.
                    // Any instantiated page (resident `0x01`, Stage-1/Stage-2 referenced or
                    // modified `0x02..=0x10`, compressed/paged-out `MINCORE_PAGED_OUT = 0x20`,
                    // or COW-copied `0x40`) sets at least one bit in `0x7f`.
                    let populated = ((statuses[i] as u8) & 0x7f) != 0;
                    let start = i;
                    i += 1;
                    while i < batch && (((statuses[i] as u8) & 0x7f) != 0) == populated {
                        i += 1;
                    }
                    if populated {
                        let byte_start = (done_hp + start) * host_page;
                        let byte_end = (done_hp + i) * host_page;
                        if let Err(e) = builder.push_slice(&bytes[byte_start..byte_end]) {
                            return Some(Err(e));
                        }
                    } else if let Err(e) =
                        builder.skip_zero_pages((i - start) * guest_pages_per_host)
                    {
                        return Some(Err(e));
                    }
                }
                done_hp += batch;
            }

            Some(builder.finish())
        }

        #[cfg(not(any(
            all(target_os = "linux", not(any(miri, loom))),
            all(target_os = "macos", not(any(miri, loom)))
        )))]
        fn from_host_aligned_slice_os(_bytes: &[u8], _host_page: usize) -> Option<Result<Self>> {
            None
        }

        #[cfg(test)]
        pub(crate) fn from_raw_parts_unchecked(
            total_len: usize,
            runs: Vec<SparsePageRun>,
            nonzero_bytes: Vec<u8>,
        ) -> Self {
            let runs = runs.into_boxed_slice();
            let nonzero_bytes = nonzero_bytes.into_boxed_slice();
            let sha256 = compute_sparse_parts_sha256(total_len, &runs, &nonzero_bytes);
            Self {
                total_len,
                runs,
                nonzero_bytes,
                sha256,
                validated: false,
            }
        }

        /// Logical uncompressed byte length of the represented memory region.
        #[cfg_attr(
            not(any(
                test,
                all(kvm, target_arch = "x86_64"),
                all(mshv3, target_arch = "x86_64"),
                all(hvf, target_arch = "aarch64")
            )),
            allow(dead_code)
        )]
        pub(crate) fn total_len(&self) -> usize {
            self.total_len
        }

        /// Yield 4 KiB-aligned `(gpa, byte_len)` spans for each full-page non-zero
        /// run relative to 4 KiB-aligned `base_gpa`.
        #[cfg_attr(not(any(test, all(kvm, target_arch = "x86_64"))), allow(dead_code))]
        pub(crate) fn nonzero_gpa_ranges(
            &self,
            base_gpa: u64,
        ) -> impl Iterator<Item = (u64, usize)> + '_ {
            let total_len = if base_gpa.is_multiple_of(PAGE_SIZE as u64) {
                self.total_len
            } else {
                0
            };
            self.runs.iter().filter_map(move |run| {
                let byte_off = (run.start_page as usize).checked_mul(PAGE_SIZE)?;
                let max_rem = total_len.checked_sub(byte_off)?;
                let run_len = ((run.page_count as usize)
                    .checked_mul(PAGE_SIZE)?
                    .min(max_rem))
                    & !(PAGE_SIZE - 1);
                if run_len == 0 {
                    return None;
                }
                let run_gpa = base_gpa.checked_add(byte_off as u64)?;
                Some((run_gpa, run_len))
            })
        }

        #[cfg(test)]
        pub(crate) fn runs(&self) -> &[SparsePageRun] {
            &self.runs
        }

        #[cfg(test)]
        pub(crate) fn nonzero_bytes_for_test(&self) -> &[u8] {
            &self.nonzero_bytes
        }

        #[cfg(test)]
        pub(crate) fn nonzero_page_count(&self) -> usize {
            self.runs.iter().map(|r| r.page_count as usize).sum()
        }

        #[cfg(test)]
        pub(crate) fn recompute_sha256_for_test(&self) -> [u8; 32] {
            compute_sparse_parts_sha256(self.total_len, &self.runs, &self.nonzero_bytes)
        }

        /// Total byte length of the canonical wire encoding (`24 + runs.len() * 8 + nonzero_bytes.len()`).
        pub(crate) fn serialized_byte_size(&self) -> usize {
            SPARSE_BLOB_HEADER_LEN + self.runs.len() * 8 + self.nonzero_bytes.len()
        }

        fn total_pages_checked(&self) -> Result<usize> {
            let invalid = |reason| HyperlightError::InvalidPausedMachine { reason };
            let full = self.total_len / PAGE_SIZE;
            let tail = usize::from(!self.total_len.is_multiple_of(PAGE_SIZE));
            let total_pages = full
                .checked_add(tail)
                .ok_or_else(|| invalid("sparse page blob total_len overflows page count"))?;
            if total_pages > u32::MAX as usize {
                return Err(invalid("sparse page blob exceeds u32 page index limit"));
            }
            Ok(total_pages)
        }

        fn run_byte_range(&self, run: SparsePageRun) -> Result<std::ops::Range<usize>> {
            let invalid = |reason| HyperlightError::InvalidPausedMachine { reason };
            if run.page_count == 0 {
                return Err(invalid("sparse page run has zero page_count"));
            }
            let total_pages = self.total_pages_checked()?;
            let start = run.start_page as usize;
            let end_page = start
                .checked_add(run.page_count as usize)
                .ok_or_else(|| invalid("sparse page run overflows page index"))?;
            if end_page > total_pages {
                return Err(invalid("sparse page run exceeds total_len"));
            }
            let start_byte = start
                .checked_mul(PAGE_SIZE)
                .ok_or_else(|| invalid("sparse page run start byte overflows"))?;
            let end_byte = if end_page == total_pages {
                self.total_len
            } else {
                end_page
                    .checked_mul(PAGE_SIZE)
                    .ok_or_else(|| invalid("sparse page run end byte overflows"))?
            };
            Ok(start_byte..end_byte)
        }

        fn validate_structural(&self) -> Result<()> {
            let invalid = |reason| HyperlightError::InvalidPausedMachine { reason };
            let _total_pages = self.total_pages_checked()?;
            if self.runs.len() > u32::MAX as usize {
                return Err(invalid("sparse page blob run count exceeds u32 limit"));
            }
            let mut prev_end: Option<usize> = None;
            let mut expected_nz = 0usize;
            for &run in &*self.runs {
                let start = run.start_page as usize;
                if let Some(pe) = prev_end
                    && pe >= start
                {
                    return Err(invalid(
                        "sparse page runs are not strictly monotonic and coalesced",
                    ));
                }
                let byte_range = self.run_byte_range(run)?;
                let next_nz = expected_nz
                    .checked_add(byte_range.len())
                    .ok_or_else(|| invalid("sparse page blob nonzero byte length overflows"))?;
                let slice = self
                    .nonzero_bytes
                    .get(expected_nz..next_nz)
                    .ok_or_else(|| invalid("sparse page blob nonzero_bytes truncated"))?;
                for chunk in slice.chunks(PAGE_SIZE) {
                    if is_all_zero_slice(chunk) {
                        return Err(invalid(
                            "sparse page run contains non-canonical all-zero page",
                        ));
                    }
                }
                expected_nz = next_nz;
                prev_end = Some(start + run.page_count as usize);
            }
            if expected_nz != self.nonzero_bytes.len() {
                return Err(invalid("sparse page blob nonzero_bytes length mismatch"));
            }
            self.runs
                .len()
                .checked_mul(8)
                .and_then(|r| SPARSE_BLOB_HEADER_LEN.checked_add(r))
                .and_then(|h| h.checked_add(self.nonzero_bytes.len()))
                .ok_or_else(|| invalid("sparse page blob serialized size overflows"))?;
            Ok(())
        }

        /// Validate canonical run ordering, non-adjacency, bounds, byte-length sum, and non-zero chunks.
        pub(crate) fn validate(&self) -> Result<()> {
            if self.validated {
                return Ok(());
            }
            self.validate_structural()
        }

        /// Validate structural invariants and check `self.total_len == expected_len`.
        pub(crate) fn validate_with_len(&self, expected_len: usize) -> Result<()> {
            if self.total_len != expected_len {
                return Err(HyperlightError::InvalidPausedMachine {
                    reason: "sparse page blob total_len does not match destination",
                });
            }
            self.validate()
        }

        /// Return the verified canonical SHA-256 digest over `(SPARSE_BLOB_MAGIC, total_len, runs, nonzero_bytes)`,
        /// computed once at construction or wire deserialization.
        #[inline]
        pub(crate) fn sha256(&self) -> [u8; 32] {
            self.sha256
        }

        #[cfg_attr(
            not(any(
                test,
                all(kvm, target_arch = "x86_64"),
                all(mshv3, target_arch = "x86_64"),
                all(hvf, target_arch = "aarch64")
            )),
            allow(dead_code)
        )]
        pub(crate) fn cursor(&self) -> Result<SparsePageCursor<'_>> {
            self.validate()?;
            let total_pages = self.total_pages_checked()?;
            Ok(SparsePageCursor {
                blob: self,
                total_pages,
                run_idx: 0,
                run_nz_offset: 0,
                last_page: None,
            })
        }

        #[cfg_attr(
            not(any(
                test,
                all(kvm, target_arch = "x86_64"),
                all(mshv3, target_arch = "x86_64"),
                all(hvf, target_arch = "aarch64")
            )),
            allow(dead_code)
        )]
        fn apply_to_slice(&self, dst: &mut [u8], dst_is_fresh_zeroed: bool) -> Result<()> {
            self.validate_with_len(dst.len())?;
            let mut dst_cursor = 0usize;
            let mut src_cursor = 0usize;
            for &run in &*self.runs {
                let range = self.run_byte_range(run)?;
                if !dst_is_fresh_zeroed && dst_cursor < range.start {
                    dst[dst_cursor..range.start].fill(0);
                }
                let len = range.len();
                dst[range.clone()]
                    .copy_from_slice(&self.nonzero_bytes[src_cursor..src_cursor + len]);
                dst_cursor = range.end;
                src_cursor += len;
            }
            if !dst_is_fresh_zeroed && dst_cursor < dst.len() {
                dst[dst_cursor..].fill(0);
            }
            Ok(())
        }

        /// Materialize only non-zero runs onto a fresh OS-zeroed mapping (`ExclusiveSharedMemory::new`),
        /// avoiding page-faulting elided zero pages into host RSS.
        #[cfg_attr(
            not(any(
                test,
                all(kvm, target_arch = "x86_64"),
                all(mshv3, target_arch = "x86_64"),
                all(hvf, target_arch = "aarch64")
            )),
            allow(dead_code)
        )]
        pub(crate) fn apply_to_fresh_zeroed(&self, dst: &mut [u8]) -> Result<()> {
            self.apply_to_slice(dst, true)
        }

        /// Materialize onto a reused or pre-populated slice, explicitly zeroing all gaps between runs
        /// so stale pre-move bytes in now-zero pages never survive.
        #[cfg(test)]
        pub(crate) fn apply_overwriting(&self, dst: &mut [u8]) -> Result<()> {
            self.apply_to_slice(dst, false)
        }

        /// Materialize non-zero sub-ranges intersecting `src_range` onto a fresh OS-zeroed slice `dst`.
        #[cfg_attr(
            not(any(
                test,
                all(kvm, target_arch = "x86_64"),
                all(mshv3, target_arch = "x86_64"),
                all(hvf, target_arch = "aarch64")
            )),
            allow(dead_code)
        )]
        pub(crate) fn apply_range_to_fresh_zeroed(
            &self,
            src_range: std::ops::Range<usize>,
            dst: &mut [u8],
        ) -> Result<()> {
            let invalid = |reason| HyperlightError::InvalidPausedMachine { reason };
            self.validate()?;
            if src_range.start > src_range.end
                || src_range.end > self.total_len
                || dst.len() != src_range.len()
                || !src_range.start.is_multiple_of(PAGE_SIZE)
                || (src_range.end != self.total_len && !src_range.end.is_multiple_of(PAGE_SIZE))
            {
                return Err(invalid("invalid sparse sub-range bounds"));
            }
            let mut nz_off = 0usize;
            for &run in &*self.runs {
                let run_bytes = self.run_byte_range(run)?;
                let run_len = run_bytes.len();
                let ov_start = run_bytes.start.max(src_range.start);
                let ov_end = run_bytes.end.min(src_range.end);
                if ov_start < ov_end {
                    let rel_in_run = ov_start - run_bytes.start;
                    let rel_in_dst = ov_start - src_range.start;
                    let ov_len = ov_end - ov_start;
                    dst[rel_in_dst..rel_in_dst + ov_len].copy_from_slice(
                        &self.nonzero_bytes[nz_off + rel_in_run..nz_off + rel_in_run + ov_len],
                    );
                }
                nz_off += run_len;
            }
            Ok(())
        }

        #[cfg(test)]
        pub(crate) fn read_exact_at(&self, offset: usize, dst: &mut [u8]) -> Result<()> {
            let invalid = |reason| HyperlightError::InvalidPausedMachine { reason };
            self.validate()?;
            let end = offset
                .checked_add(dst.len())
                .ok_or_else(|| invalid("sparse read offset overflows"))?;
            if end > self.total_len {
                return Err(invalid("sparse read exceeds total_len"));
            }
            if dst.is_empty() {
                return Ok(());
            }
            let mut cursor = self.cursor()?;
            let mut pos = offset;
            while pos < end {
                let abs_page = pos / PAGE_SIZE;
                let in_page = pos % PAGE_SIZE;
                let page_end = ((abs_page + 1) * PAGE_SIZE).min(self.total_len);
                let take = (page_end - pos).min(end - pos);
                let out = &mut dst[pos - offset..pos - offset + take];
                match cursor.page_bytes(abs_page)? {
                    Some(live_page) => out.copy_from_slice(&live_page[in_page..in_page + take]),
                    None => out.fill(0),
                }
                pos += take;
            }
            Ok(())
        }

        #[cfg_attr(not(test), allow(dead_code))]
        pub(crate) fn to_wire_bytes(&self) -> Result<Vec<u8>> {
            self.validate()?;
            let mut out = Vec::with_capacity(self.serialized_byte_size());
            out.extend_from_slice(&SPARSE_BLOB_MAGIC);
            out.extend_from_slice(&(self.total_len as u64).to_le_bytes());
            out.extend_from_slice(&(self.runs.len() as u32).to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes());
            for run in &*self.runs {
                out.extend_from_slice(&run.start_page.to_le_bytes());
                out.extend_from_slice(&run.page_count.to_le_bytes());
            }
            out.extend_from_slice(&self.nonzero_bytes);
            Ok(out)
        }

        #[cfg_attr(not(test), allow(dead_code))]
        pub(crate) fn from_wire_bytes(wire: &[u8]) -> Result<Self> {
            let invalid = |reason| HyperlightError::InvalidPausedMachine { reason };
            let [
                m0,
                m1,
                m2,
                m3,
                m4,
                m5,
                m6,
                m7,
                l0,
                l1,
                l2,
                l3,
                l4,
                l5,
                l6,
                l7,
                r0,
                r1,
                r2,
                r3,
                z0,
                z1,
                z2,
                z3,
                ..,
            ] = *wire
            else {
                return Err(invalid("sparse page blob header truncated"));
            };
            if [m0, m1, m2, m3, m4, m5, m6, m7] != SPARSE_BLOB_MAGIC {
                return Err(invalid("sparse page blob magic mismatch"));
            }
            let total_len = usize::try_from(u64::from_le_bytes([l0, l1, l2, l3, l4, l5, l6, l7]))
                .map_err(|_| invalid("sparse page blob total_len overflows usize"))?;
            let run_count = u32::from_le_bytes([r0, r1, r2, r3]) as usize;
            let reserved = u32::from_le_bytes([z0, z1, z2, z3]);
            if reserved != 0 {
                return Err(invalid("sparse page blob nonzero reserved header field"));
            }
            let runs_bytes = run_count
                .checked_mul(8)
                .and_then(|n| SPARSE_BLOB_HEADER_LEN.checked_add(n))
                .ok_or_else(|| invalid("sparse page blob run table overflows"))?;
            if wire.len() < runs_bytes {
                return Err(invalid("sparse page blob run table truncated"));
            }
            let mut runs = Vec::with_capacity(run_count);
            let (run_chunks, _) = wire[SPARSE_BLOB_HEADER_LEN..runs_bytes].as_chunks::<8>();
            for &[s0, s1, s2, s3, c0, c1, c2, c3] in run_chunks {
                runs.push(SparsePageRun {
                    start_page: u32::from_le_bytes([s0, s1, s2, s3]),
                    page_count: u32::from_le_bytes([c0, c1, c2, c3]),
                });
            }
            let runs = runs.into_boxed_slice();
            let nonzero_bytes = wire[runs_bytes..].to_vec().into_boxed_slice();
            // Compute SHA-256 directly from the untrusted wire payload itself.
            let sha256 = compute_sparse_parts_sha256(total_len, &runs, &nonzero_bytes);
            let mut blob = Self {
                total_len,
                runs,
                nonzero_bytes,
                sha256,
                validated: false,
            };
            blob.validate_structural()?;
            blob.validated = true;
            Ok(blob)
        }
    }
}

#[cfg(any(
    test,
    all(kvm, target_arch = "x86_64"),
    all(mshv3, target_arch = "x86_64"),
    all(hvf, target_arch = "aarch64")
))]
pub(crate) use sparse_blob::SparsePageBuilder;
use sparse_blob::ZERO_PAGE;
#[cfg(test)]
pub(crate) use sparse_blob::{SPARSE_BLOB_HEADER_LEN, SparsePageRun};
pub(crate) use sparse_blob::{SparsePageBlob, is_all_zero_slice};

/// Verify that `blob` equals `baseline` across page-aligned read-only range `range`.
#[cfg_attr(not(any(test, all(kvm, target_arch = "x86_64"))), allow(dead_code))]
pub(crate) fn verify_sparse_readonly_range(
    blob: &SparsePageBlob,
    baseline: &[u8],
    range: std::ops::Range<usize>,
) -> Result<()> {
    let invalid = |reason| HyperlightError::InvalidPausedMachine { reason };
    blob.validate_with_len(baseline.len())?;
    if range.start > range.end
        || range.end > baseline.len()
        || !range.start.is_multiple_of(PAGE_SIZE)
        || (range.end != baseline.len() && !range.end.is_multiple_of(PAGE_SIZE))
    {
        return Err(invalid("invalid read-only image verification range"));
    }
    if range.is_empty() {
        return Ok(());
    }
    let mut cursor = blob.cursor()?;
    let start_page = range.start / PAGE_SIZE;
    let end_page = range.end.div_ceil(PAGE_SIZE);
    for abs_page in start_page..end_page {
        let p_start = abs_page * PAGE_SIZE;
        let p_end = (p_start + PAGE_SIZE).min(range.end);
        let base_slice = &baseline[p_start..p_end];
        match cursor.page_bytes(abs_page)? {
            Some(live_slice) if live_slice == base_slice => {}
            None if is_all_zero_slice(base_slice) => {}
            _ => {
                return Err(invalid(
                    "paused image bytes differ outside writable segments",
                ));
            }
        }
    }
    Ok(())
}

/// Populate one writable `HostCow` segment from `blob`, writing only pages whose live
/// contents differ from `baseline_seg` (including non-zero baseline pages zeroed by the guest)
/// and pre-marking every written page in `dirty` so `Backing::reset()` stays sound.
#[cfg_attr(not(any(test, all(kvm, target_arch = "x86_64"))), allow(dead_code))]
pub(crate) fn apply_sparse_to_cow_segment(
    blob: &SparsePageBlob,
    seg_start_byte: usize,
    baseline_seg: &[u8],
    dirty: &mut [u64],
    mut write_page: impl FnMut(usize, &[u8]) -> Result<()>,
) -> Result<usize> {
    let invalid = |reason| HyperlightError::InvalidPausedMachine { reason };
    blob.validate()?;
    if baseline_seg.is_empty()
        || !baseline_seg.len().is_multiple_of(PAGE_SIZE)
        || !seg_start_byte.is_multiple_of(PAGE_SIZE)
    {
        return Err(invalid("unaligned HostCow segment for sparse paused image"));
    }
    let seg_end = seg_start_byte
        .checked_add(baseline_seg.len())
        .ok_or_else(|| invalid("HostCow segment end overflows"))?;
    if seg_end > blob.total_len() {
        return Err(invalid("HostCow segment exceeds paused image length"));
    }
    let first_page = seg_start_byte / PAGE_SIZE;
    let seg_pages = baseline_seg.len() / PAGE_SIZE;
    let end_page = first_page
        .checked_add(seg_pages)
        .ok_or_else(|| invalid("HostCow page range overflows"))?;
    if end_page > dirty.len() * 64 {
        return Err(invalid("destination HostCow bitmap too small"));
    }
    let mut cursor = blob.cursor()?;
    let mut written = 0usize;
    for rel_page in 0..seg_pages {
        let off = rel_page * PAGE_SIZE;
        let base_page = &baseline_seg[off..off + PAGE_SIZE];
        let abs_page = first_page + rel_page;
        match cursor.page_bytes(abs_page)? {
            Some(live_page) => {
                if live_page != base_page {
                    write_page(off, live_page)?;
                    premark_slot_dirty_pages(dirty, first_page, seg_pages, [rel_page])?;
                    written += 1;
                }
            }
            None => {
                if !is_all_zero_slice(base_page) {
                    write_page(off, &ZERO_PAGE)?;
                    premark_slot_dirty_pages(dirty, first_page, seg_pages, [rel_page])?;
                    written += 1;
                }
            }
        }
    }
    Ok(written)
}

/// Extract sorted dirty page indices from a `HostCow` `Backing.dirty` bitmap.
#[cfg(test)]
pub(crate) fn dirty_page_indices(dirty: &[u64], max_pages: usize) -> Vec<usize> {
    let mut out = Vec::new();
    for (word_idx, &word) in dirty.iter().enumerate() {
        let mut bits = word;
        while bits != 0 {
            let bit = bits.trailing_zeros() as usize;
            let page = word_idx * 64 + bit;
            if page < max_pages {
                out.push(page);
            }
            bits &= bits - 1;
        }
    }
    out
}

/// Recorded `CPUID2` entry in stopped-machine state.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct PausedCpuidEntry {
    pub function: u32,
    pub index: u32,
    pub flags: u32,
    pub eax: u32,
    pub ebx: u32,
    pub ecx: u32,
    pub edx: u32,
}

/// Recorded `MSR` entry in stopped-machine state.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct PausedMsrEntry {
    pub index: u32,
    pub data: u64,
}

/// Recorded `kvm_vcpu_events` state with `KVM_CAP_EXCEPTION_PAYLOAD` (`164`) active.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct PausedVcpuEvents {
    pub exception_injected: u8,
    pub exception_nr: u8,
    pub exception_has_error_code: u8,
    pub exception_pending: u8,
    pub exception_error_code: u32,
    pub exception_has_payload: u8,
    pub exception_payload: u64,
    pub interrupt_injected: u8,
    pub interrupt_nr: u8,
    pub interrupt_soft: u8,
    pub interrupt_shadow: u8,
    pub nmi_injected: u8,
    pub nmi_pending: u8,
    pub nmi_masked: u8,
    pub sipi_vector: u32,
    pub flags: u32,
    pub smi_smm: u8,
    pub smi_pending: u8,
    pub smi_smm_inside_nmi: u8,
    pub smi_latched_init: u8,
    pub triple_fault_pending: u8,
}

/// Recorded `kvm_debugregs` state.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct PausedDebugRegs {
    pub db: [u64; 4],
    pub dr6: u64,
    pub dr7: u64,
    pub flags: u64,
}

/// Recorded `kvm_xcr` entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct PausedXcr {
    pub xcr: u32,
    pub value: u64,
}

/// Target hypervisor and CPU architecture of a [`PausedMachine`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PausedBackendKind {
    /// Linux x86-64 KVM split-irqchip SMP.
    KvmX86_64,
    /// Linux x86-64 Microsoft Hypervisor (`MSHV`) SMP.
    MshvX86_64,
    /// macOS Apple Silicon `Hypervisor.framework` (`HVF`) SMP.
    HvfAarch64,
}

/// Per-vCPU 5-step KVM architectural and host-continuation state.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct PausedKvmVcpuState {
    pub id: u32,
    pub mp_state: u32,
    pub continuation: ContinuationTag,
    pub events: PausedVcpuEvents,
    pub lapic_bytes: Vec<u8>,
    pub regs: PausedGprs,
    /// Raw 320-byte `kvm_sregs2` payload (`KVM_GET_SREGS2`).
    pub sregs2_bytes: Vec<u8>,
    pub xcrs_flags: u32,
    pub xcrs: Vec<PausedXcr>,
    /// `u32`-aligned `XSAVE2` words sized to `max(4096, xsave2_len) / 4`.
    pub xsave_words: Vec<u32>,
    pub debug_regs: PausedDebugRegs,
    /// Exact 11-MSR install manifest (`0x3B` excluded).
    pub msrs: Vec<PausedMsrEntry>,
    /// Captured `MSR_IA32_TSC_ADJUST` (`0x3B`), required zero.
    pub tsc_adjust: u64,
    pub cpuid: Vec<PausedCpuidEntry>,
    pub tsc_khz: u32,
    pub tsc_offset: u64,
}

#[cfg_attr(not(any(test, all(kvm, target_arch = "x86_64"))), allow(dead_code))]
pub(crate) type PausedVcpuState = PausedKvmVcpuState;

#[cfg_attr(not(any(test, all(kvm, target_arch = "x86_64"))), allow(dead_code))]
impl PausedKvmVcpuState {
    #[inline]
    pub(crate) fn sregs2_u64(&self, off: usize) -> u64 {
        let mut raw = [0u8; 8];
        if let Some(src) = self.sregs2_bytes.get(off..off + 8) {
            raw.copy_from_slice(src);
        }
        u64::from_le_bytes(raw)
    }

    #[inline]
    pub(crate) fn cs_base(&self) -> u64 {
        self.sregs2_u64(SREGS2_CS_BASE_OFF)
    }

    #[inline]
    pub(crate) fn cs_present(&self) -> u8 {
        self.sregs2_bytes[SREGS2_CS_PRESENT_OFF]
    }

    #[inline]
    pub(crate) fn cs_dpl(&self) -> u8 {
        self.sregs2_bytes[SREGS2_CS_DPL_OFF]
    }

    #[inline]
    pub(crate) fn cs_l(&self) -> u8 {
        self.sregs2_bytes[SREGS2_CS_L_OFF]
    }

    #[inline]
    pub(crate) fn cr0(&self) -> u64 {
        self.sregs2_u64(SREGS2_CR0_OFF)
    }

    #[inline]
    pub(crate) fn cr3(&self) -> u64 {
        self.sregs2_u64(SREGS2_CR3_OFF)
    }

    #[inline]
    pub(crate) fn cr8(&self) -> u64 {
        self.sregs2_u64(SREGS2_CR8_OFF)
    }

    #[inline]
    pub(crate) fn efer(&self) -> u64 {
        self.sregs2_u64(SREGS2_EFER_OFF)
    }

    #[inline]
    pub(crate) fn apic_base(&self) -> u64 {
        self.sregs2_u64(SREGS2_APIC_BASE_OFF)
    }
}

/// KVM capability and VM-profile record captured at VM creation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct PausedKvmCapabilityProfile {
    pub signal_msi_cap: u32,
    pub sync_regs_cap: u32,
    pub split_irqchip_cap: u32,
    pub split_irqchip_routes: u64,
    pub immediate_exit_cap: u32,
    pub exception_payload_cap: u32,
    pub sregs2_cap: u32,
    pub xsave2_cap: u32,
    pub xsave2_len: usize,
    pub disabled_quirks2: u64,
    pub apicv_disabled: bool,
}

#[cfg_attr(not(any(test, all(kvm, target_arch = "x86_64"))), allow(dead_code))]
pub(crate) type PausedCapabilityProfile = PausedKvmCapabilityProfile;

/// Recorded x86-64 segment descriptor for `PausedMshvSpecialRegs`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct PausedMshvSegmentReg {
    pub base: u64,
    pub limit: u32,
    pub selector: u16,
    pub type_: u8,
    pub present: u8,
    pub dpl: u8,
    pub db: u8,
    pub s: u8,
    pub l: u8,
    pub g: u8,
    pub avl: u8,
    pub unusable: u8,
}

/// Recorded x86-64 descriptor-table register (`GDTR` / `IDTR`) for `PausedMshvSpecialRegs`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct PausedMshvTableReg {
    pub base: u64,
    pub limit: u16,
}

/// Recorded MSHV special registers (`CS..SS`, `TR`, `LDTR`, `GDTR`, `IDTR`, `CR0..CR8`, `EFER`, `APIC_BASE`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct PausedMshvSpecialRegs {
    pub cs: PausedMshvSegmentReg,
    pub ds: PausedMshvSegmentReg,
    pub es: PausedMshvSegmentReg,
    pub fs: PausedMshvSegmentReg,
    pub gs: PausedMshvSegmentReg,
    pub ss: PausedMshvSegmentReg,
    pub tr: PausedMshvSegmentReg,
    pub ldt: PausedMshvSegmentReg,
    pub gdt: PausedMshvTableReg,
    pub idt: PausedMshvTableReg,
    pub cr0: u64,
    pub cr2: u64,
    pub cr3: u64,
    pub cr4: u64,
    pub cr8: u64,
    pub efer: u64,
    pub apic_base: u64,
}

/// Recorded 5-register MSHV `VcpuEvents` state (`PENDING_INTERRUPTION`, `INTERRUPT_STATE`,
/// `INTERNAL_ACTIVITY_STATE`, `PENDING_EVENT0`, `PENDING_EVENT1`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct PausedMshvVcpuEvents {
    pub pending_interruption: u64,
    pub interrupt_state: u64,
    pub internal_activity_state: u64,
    pub pending_event0: [u8; 16],
    pub pending_event1: [u8; 16],
}

/// Per-VP architectural, LAPIC, `XSave`, MSR, and TSC state for x86-64 MSHV.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct PausedMshvVcpuState {
    pub id: u32,
    pub online: bool,
    pub continuation: ContinuationTag,
    pub guest_tsc_at_cut: u64,
    pub regs: PausedGprs,
    pub sregs: PausedMshvSpecialRegs,
    pub debug_regs: PausedDebugRegs,
    pub xcrs: u64,
    pub xsave_bytes: Vec<u8>,
    pub lapic_bytes: Vec<u8>,
    pub events: PausedMshvVcpuEvents,
    pub msrs: Vec<PausedMsrEntry>,
    pub tsc_adjust: u64,
    pub tsc_deadline: u64,
    pub cpuid: Vec<PausedCpuidEntry>,
}

/// Recorded ARMv8.3 pointer-authentication key registers (`AP{IA,IB,DA,DB,GA}KEY{LO,HI}_EL1`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct PausedHvfPacKeys {
    pub apia_lo: u64,
    pub apia_hi: u64,
    pub apib_lo: u64,
    pub apib_hi: u64,
    pub apda_lo: u64,
    pub apda_hi: u64,
    pub apdb_lo: u64,
    pub apdb_hi: u64,
    pub apga_lo: u64,
    pub apga_hi: u64,
}

/// Recorded AArch64 EL1/EL0 system registers for macOS HVF.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct PausedHvfSysRegs {
    pub ttbr0_el1: u64,
    pub ttbr1_el1: u64,
    pub tcr_el1: u64,
    pub mair_el1: u64,
    pub amair_el1: u64,
    pub sctlr_el1: u64,
    pub cpacr_el1: u64,
    pub vbar_el1: u64,
    pub contextidr_el1: u64,
    pub sp_el0: u64,
    pub sp_el1: u64,
    pub tpidr_el0: u64,
    pub tpidr_el1: u64,
    pub tpidrro_el0: u64,
    pub elr_el1: u64,
    pub spsr_el1: u64,
    pub esr_el1: u64,
    pub far_el1: u64,
    pub par_el1: u64,
    pub afsr0_el1: u64,
    pub afsr1_el1: u64,
    pub mdscr_el1: u64,
    pub cntkctl_el1: u64,
    pub cntv_ctl_el0: u64,
    pub cntv_cval_el0: u64,
}

/// Per-vCPU AArch64 GPR, SIMD/FP, system-register, and continuation state for macOS HVF.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct PausedHvfVcpuState {
    pub id: u32,
    pub online: bool,
    pub continuation: ContinuationTag,
    pub ap_percpu_base: Option<u64>,
    pub x: [u64; 31],
    pub pc: u64,
    pub cpsr: u64,
    pub simd_q: [[u64; 2]; 32],
    pub fpsr: u32,
    pub fpcr: u32,
    pub sys_regs: PausedHvfSysRegs,
    pub pac_keys: Option<PausedHvfPacKeys>,
    pub vtimer_masked: bool,
    pub fiq_pending: bool,
    pub serror_pending: bool,
}

/// Hypervisor- and architecture-tagged CPU/partition state inside [`PausedMachineConfig`] v3.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub(crate) enum PausedBackendState {
    KvmX86_64 {
        cpl0_syscall_entry: Option<u64>,
        has_get_tsc_hz: bool,
        profile: PausedKvmCapabilityProfile,
        vcpus: Vec<PausedKvmVcpuState>,
    },
    MshvX86_64 {
        cpl0_syscall_entry: Option<u64>,
        has_get_tsc_hz: bool,
        tsc_khz: u32,
        xcomp_bv: [u8; 8],
        guest_os_id_msr: u64,
        hypercall_msr: u64,
        reference_tsc_msr: u64,
        partition_ref_time_100ns: u64,
        vcpus: Vec<PausedMshvVcpuState>,
    },
    HvfAarch64 {
        cntfrq_hz: u64,
        cntvct_at_cut: u64,
        midr_el1: u64,
        id_aa64pfr0_el1: u64,
        id_aa64pfr1_el1: u64,
        id_aa64isar0_el1: u64,
        id_aa64isar1_el1: u64,
        id_aa64mmfr0_el1: u64,
        id_aa64mmfr1_el1: u64,
        id_aa64mmfr2_el1: u64,
        vcpus: Vec<PausedHvfVcpuState>,
    },
}

impl PausedBackendState {
    pub(crate) const fn kind(&self) -> PausedBackendKind {
        match self {
            Self::KvmX86_64 { .. } => PausedBackendKind::KvmX86_64,
            Self::MshvX86_64 { .. } => PausedBackendKind::MshvX86_64,
            Self::HvfAarch64 { .. } => PausedBackendKind::HvfAarch64,
        }
    }

    pub(crate) fn vcpu_len(&self) -> usize {
        match self {
            Self::KvmX86_64 { vcpus, .. } => vcpus.len(),
            Self::MshvX86_64 { vcpus, .. } => vcpus.len(),
            Self::HvfAarch64 { vcpus, .. } => vcpus.len(),
        }
    }
}

/// Versioned stopped-machine configuration validated before staging.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct PausedMachineConfig {
    pub media_type: String,
    pub image_media_type: String,
    pub scratch_media_type: String,
    pub format_version: u32,
    pub guest_features: u64,
    pub elf_sha256: [u8; 32],
    pub image_sha256: [u8; 32],
    pub scratch_sha256: [u8; 32],
    pub initrd_gpa_and_sha256: Option<(u64, [u8; 32])>,
    pub scratch_size: usize,
    pub transport: [usize; 6],
    pub num_vcpus: u32,
    pub wakes: u8,
    pub next_cid: u32,
    pub dispatch: (u64, u64),
    pub virtq: SmpVirtqState,
    pub backend: PausedBackendState,
}

#[cfg_attr(not(any(test, all(kvm, target_arch = "x86_64"))), allow(dead_code))]
fn validate_x86_lapic_page(lapic_bytes: &[u8], idx: usize) -> Result<()> {
    let invalid = |reason| HyperlightError::InvalidPausedMachine { reason };
    if lapic_bytes.len() != 1024 {
        return Err(invalid("LAPIC register page must be 1024 bytes"));
    }
    let lapic_u32 = |off: usize| -> u32 {
        let mut raw = [0u8; 4];
        if let Some(src) = lapic_bytes.get(off..off + 4) {
            raw.copy_from_slice(src);
        }
        u32::from_le_bytes(raw)
    };
    let apic_id = lapic_u32(0x20);
    let spiv = lapic_u32(0xf0);
    let lvtt = lapic_u32(0x320);
    let tmict = lapic_u32(0x380);
    let tmcct = lapic_u32(0x390);
    if apic_id != (idx as u32) << 24 || spiv & 0x100 == 0 {
        return Err(invalid(
            "LAPIC ID changed or SPIV software-enable bit clear",
        ));
    }
    if tmict != 0 || tmcct != 0 || lvtt & (1 << 16) == 0 || ((lvtt >> 17) & 0x3) != 0 {
        return Err(invalid("armed or non-oneshot LAPIC timer is unsupported"));
    }
    Ok(())
}

impl PausedMachineConfig {
    #[cfg(test)]
    pub(crate) fn kvm_vcpus(&self) -> &[PausedKvmVcpuState] {
        match &self.backend {
            PausedBackendState::KvmX86_64 { vcpus, .. } => vcpus,
            _ => panic!("expected KvmX86_64 backend"),
        }
    }

    /// Validate TSC calibration proof (`CPUID.15H`, `CPUID.0x40000010`, or `GetTscHz`),
    /// checking leaf-0 / leaf-`0x4000_0000` maximums and rejecting an uncalibrated fallback.
    #[cfg_attr(not(any(test, all(kvm, target_arch = "x86_64"))), allow(dead_code))]
    pub(crate) fn verify_tsc_calibration(
        cpuid: &[PausedCpuidEntry],
        has_get_tsc_hz: bool,
        vcpu_tsc_khz: &[u32],
    ) -> Result<u32> {
        let invalid = |reason| HyperlightError::InvalidPausedMachine { reason };
        let Some(&first) = vcpu_tsc_khz.first() else {
            return Err(invalid("missing per-vCPU TSC kHz"));
        };
        if first == 0 || vcpu_tsc_khz.iter().any(|&khz| khz != first) {
            return Err(invalid("zero or mismatched per-vCPU TSC kHz"));
        }
        let max_basic = cpuid.iter().find(|e| e.function == 0).map_or(0, |e| e.eax);
        let cpuid_15h = max_basic >= 0x15
            && cpuid
                .iter()
                .any(|e| e.function == 0x15 && e.eax != 0 && e.ebx != 0 && e.ecx != 0);
        let max_hv = cpuid
            .iter()
            .find(|e| e.function == 0x4000_0000)
            .map_or(0, |e| e.eax);
        let cpuid_hv_tsc = max_hv >= 0x4000_0010
            && cpuid
                .iter()
                .any(|e| e.function == 0x4000_0010 && e.eax != 0);
        if !has_get_tsc_hz && !cpuid_15h && !cpuid_hv_tsc {
            return Err(invalid(
                "guest lacks calibrated TSC source (CPUID.15H, 0x40000010, or GetTscHz)",
            ));
        }
        Ok(first)
    }

    /// Validate `cpl0_syscall_entry` against the guest feature note and optional explicit profile.
    #[cfg_attr(not(any(test, all(kvm, target_arch = "x86_64"))), allow(dead_code))]
    pub(crate) fn verify_cpl0_policy(
        cpl0_syscall_entry: Option<u64>,
        guest_stopped_move_feature: bool,
        elf_sha256: [u8; 32],
        approved_profile: Option<StoppedMoveGuestProfile>,
    ) -> Result<()> {
        if cpl0_syscall_entry.is_some()
            && !guest_stopped_move_feature
            && approved_profile.map(StoppedMoveGuestProfile::elf_sha256) != Some(elf_sha256)
        {
            return Err(HyperlightError::InvalidPausedMachine {
                reason: "CPL0 syscall guest requires an approved stopped-machine guest profile",
            });
        }
        Ok(())
    }

    /// Validate full architectural, interrupt-controller, clock, capability, and continuation invariants.
    #[cfg(test)]
    pub(crate) fn validate(
        &self,
        expected_layout: &SandboxMemoryLayout,
        expected_elf: [u8; 32],
        guest_stopped_move_feature: bool,
        approved_profile: Option<StoppedMoveGuestProfile>,
    ) -> Result<()> {
        let va_limit = match &self.backend {
            PausedBackendState::HvfAarch64 { .. } => 1u64 << 48,
            PausedBackendState::KvmX86_64 { .. } | PausedBackendState::MshvX86_64 { .. } => {
                1u64 << 47
            }
        };
        self.validate_with_image(
            expected_layout,
            expected_elf,
            guest_stopped_move_feature,
            approved_profile,
            |va, _, _| va != 0 && va < va_limit,
        )
    }

    /// Validate full architectural invariants plus ELF segment bounds (`contains(va, writable, executable)`).
    #[cfg_attr(not(any(test, all(kvm, target_arch = "x86_64"))), allow(dead_code))]
    pub(crate) fn validate_with_image(
        &self,
        expected_layout: &SandboxMemoryLayout,
        expected_elf: [u8; 32],
        guest_stopped_move_feature: bool,
        approved_profile: Option<StoppedMoveGuestProfile>,
        contains: impl Fn(u64, bool, bool) -> bool,
    ) -> Result<()> {
        let invalid = |reason| HyperlightError::InvalidPausedMachine { reason };
        if self.media_type != MT_PAUSED_MACHINE_CONFIG_V1
            || self.image_media_type != MT_PAUSED_MACHINE_IMAGE_V1
            || self.scratch_media_type != MT_PAUSED_MACHINE_SCRATCH_V1
            || self.format_version != PAUSED_MACHINE_FORMAT_VERSION
        {
            return Err(invalid("unsupported paused-machine media type or version"));
        }

        // Check KVM APICv prerequisite early so non-APICv-off profiles report typed `NotSupported`.
        if let PausedBackendState::KvmX86_64 { profile, .. } = &self.backend
            && !profile.apicv_disabled
        {
            return Err(HyperlightError::NotSupported {
                reason: "stopped-machine live move requires x86-64 KVM split-irqchip with enable_apicv=N",
            });
        }

        let count = expected_layout.get_transport_arena().num_vcpus();
        let expected_transport = [
            expected_layout.get_g2h_queue_size(),
            expected_layout.get_h2g_queue_size(),
            expected_layout.get_g2h_pool_pages(),
            expected_layout.get_h2g_pool_pages(),
            expected_layout.get_g2h_buffer_size(),
            expected_layout.get_h2g_buffer_size(),
        ];
        if self.guest_features & FEATURE_SMP == 0
            || !(2..=8).contains(&count)
            || self.num_vcpus as usize != count
            || self.backend.vcpu_len() != count
            || self.virtq.g2h.len() != count
            || self.elf_sha256 != expected_elf
            || self.scratch_size != expected_layout.get_scratch_size()
            || !self.scratch_size.is_multiple_of(PAGE_SIZE)
            || self.transport != expected_transport
            || self.next_cid == 0
            || self.wakes & 1 != 0
            || (usize::from(self.wakes) >> count) != 0
        {
            return Err(invalid(
                "incompatible paused-machine layout, ELF, CID or wake mask",
            ));
        }

        let (va_limit, insn_align) = match &self.backend {
            PausedBackendState::HvfAarch64 { .. } => (1u64 << 48, 4u64),
            PausedBackendState::KvmX86_64 { .. } | PausedBackendState::MshvX86_64 { .. } => {
                (1u64 << 47, 1u64)
            }
        };
        if self.dispatch.0 == 0
            || self.dispatch.0 >= va_limit
            || !self.dispatch.0.is_multiple_of(insn_align)
            || !contains(self.dispatch.0, false, true)
            || self.dispatch.1 == 0
            || self.dispatch.1 >= va_limit
            || !self.dispatch.1.is_multiple_of(16)
            || self
                .dispatch
                .1
                .checked_sub(1)
                .is_none_or(|sp| !contains(sp, true, false))
        {
            return Err(invalid("invalid BSP dispatch tuple"));
        }

        let check_ap_resume = |resume_rip: u64, resume_rsp: u64, argument: u64| -> Result<()> {
            if resume_rip == 0
                || resume_rip >= va_limit
                || !resume_rip.is_multiple_of(insn_align)
                || !contains(resume_rip, false, true)
                || resume_rsp == 0
                || resume_rsp >= va_limit
                || !resume_rsp.is_multiple_of(16)
                || resume_rsp
                    .checked_sub(1)
                    .is_none_or(|sp| !contains(sp, true, false))
                || (argument != 0 && (argument >= va_limit || !contains(argument, false, false)))
            {
                return Err(invalid("invalid AP resume tuple or argument"));
            }
            Ok(())
        };

        let is_canonical_48 = |va: u64| (((va as i64) << 16 >> 16) as u64) == va;

        match &self.backend {
            PausedBackendState::KvmX86_64 {
                cpl0_syscall_entry,
                has_get_tsc_hz,
                profile,
                vcpus,
            } => {
                if profile.signal_msi_cap != CAP_SIGNAL_MSI
                    || profile.sync_regs_cap != CAP_SYNC_REGS
                    || profile.split_irqchip_cap != CAP_SPLIT_IRQCHIP
                    || profile.split_irqchip_routes != 24
                    || profile.immediate_exit_cap != CAP_IMMEDIATE_EXIT
                    || profile.exception_payload_cap != CAP_EXCEPTION_PAYLOAD
                    || profile.sregs2_cap != CAP_SREGS2
                    || profile.xsave2_cap != CAP_XSAVE2
                    || profile.xsave2_len == 0
                    || !profile.xsave2_len.is_multiple_of(4)
                {
                    return Err(invalid("incomplete or mismatched KVM capability profile"));
                }
                Self::verify_cpl0_policy(
                    *cpl0_syscall_entry,
                    guest_stopped_move_feature,
                    self.elf_sha256,
                    approved_profile,
                )?;
                let expected_xsave_words = profile.xsave2_len.max(4096) / 4;
                let mut khz_vec = Vec::with_capacity(count);
                for (idx, vcpu) in vcpus.iter().enumerate() {
                    if vcpu.id as usize != idx || vcpu.mp_state != 0 {
                        return Err(invalid("vCPU is not in KVM_MP_STATE_RUNNABLE"));
                    }
                    match (idx, vcpu.continuation) {
                        (
                            0,
                            ContinuationTag::CompletedBspHalt {
                                dispatch_rip,
                                dispatch_rsp,
                            },
                        ) if (dispatch_rip, dispatch_rsp) == self.dispatch => {}
                        (0, _) => {
                            return Err(invalid("BSP must hold CompletedBspHalt continuation"));
                        }
                        (_, ContinuationTag::RetiredParkUnclaimed { .. }) => {
                            let (rip, rsp, arg) = vcpu
                                .continuation
                                .ap_resume_tuple()
                                .ok_or_else(|| invalid("missing AP resume tuple"))?;
                            check_ap_resume(rip, rsp, arg)?;
                            verify_park_hygiene(vcpu.regs.rflags, vcpu.debug_regs.dr7)?;
                        }
                        (_, ContinuationTag::ClaimedWakeInstalled { .. }) => {
                            let (rip, rsp, arg) = vcpu
                                .continuation
                                .ap_resume_tuple()
                                .ok_or_else(|| invalid("missing AP resume tuple"))?;
                            check_ap_resume(rip, rsp, arg)?;
                            if vcpu.regs.rip != rip
                                || vcpu.regs.rsp != rsp
                                || vcpu.regs.rdi != idx as u64
                                || vcpu.regs.rsi != arg
                                || vcpu.regs.rflags != 2
                            {
                                return Err(invalid(
                                    "ClaimedWakeInstalled register tuple mismatch",
                                ));
                            }
                        }
                        (_, ContinuationTag::RunningOrInterrupted { .. }) => {
                            let (rip, rsp, arg) = vcpu
                                .continuation
                                .ap_resume_tuple()
                                .ok_or_else(|| invalid("missing AP resume tuple"))?;
                            check_ap_resume(rip, rsp, arg)?;
                        }
                        (_, ContinuationTag::CompletedBspHalt { .. }) => {
                            return Err(invalid("AP cannot hold CompletedBspHalt continuation"));
                        }
                    }

                    let ev = &vcpu.events;
                    if ev.flags & VCPUEVENT_VALID_PAYLOAD == 0
                        || ev.smi_smm != 0
                        || ev.smi_pending != 0
                        || ev.smi_smm_inside_nmi != 0
                        || ev.smi_latched_init != 0
                        || ev.triple_fault_pending != 0
                        || ev.sipi_vector != 0
                        || ev.exception_injected > 1
                        || ev.exception_pending > 1
                        || (ev.exception_injected != 0 && ev.exception_pending != 0)
                        || ev.exception_has_error_code > 1
                        || ev.exception_has_payload > 1
                        || (ev.exception_has_payload != 0 && ev.exception_pending == 0)
                        || (ev.exception_has_payload == 0 && ev.exception_payload != 0)
                    {
                        return Err(invalid("unsupported or malformed VCPU_EVENTS state"));
                    }
                    if !matches!(
                        vcpu.continuation,
                        ContinuationTag::RunningOrInterrupted { .. }
                    ) && (ev.exception_pending != 0 || ev.exception_injected != 0)
                    {
                        return Err(invalid(
                            "non-RunningOrInterrupted continuation has a pending or injected exception",
                        ));
                    }

                    validate_x86_lapic_page(&vcpu.lapic_bytes, idx)?;

                    let expected_apic_base = XAPIC_BASE_GPA | if idx == 0 { 0x900 } else { 0x800 };
                    if vcpu.sregs2_bytes.len() != SREGS2_BYTES_LEN {
                        return Err(invalid("invalid SREGS2 byte length"));
                    }
                    if vcpu.apic_base() != expected_apic_base
                        || (vcpu.cr0() & X86_CR0_PE_PG) != X86_CR0_PE_PG
                        || !vcpu.cr3().is_multiple_of(PAGE_SIZE as u64)
                        || vcpu.cr8() > 15
                        || (vcpu.efer() & X86_EFER_LME_LMA) != X86_EFER_LME_LMA
                        || vcpu.cs_base() != 0
                        || vcpu.cs_l() != 1
                        || vcpu.cs_dpl() != 0
                        || vcpu.cs_present() != 1
                        || ![
                            vcpu.sregs2_u64(SREGS2_FS_BASE_OFF),
                            vcpu.sregs2_u64(SREGS2_GS_BASE_OFF),
                            vcpu.sregs2_u64(SREGS2_TR_OFF),
                            vcpu.sregs2_u64(SREGS2_GDT_OFF),
                            vcpu.sregs2_u64(SREGS2_IDT_OFF),
                        ]
                        .into_iter()
                        .all(is_canonical_48)
                    {
                        return Err(invalid(
                            "invalid SREGS2 paging, long-mode, APIC_BASE, CR8, descriptor base or 64-bit CS state",
                        ));
                    }

                    if vcpu.xcrs_flags != 0
                        || vcpu.debug_regs.flags != 0
                        || vcpu.xsave_words.len() != expected_xsave_words
                        || vcpu.tsc_adjust != 0
                    {
                        return Err(invalid(
                            "invalid XCRS/DEBUGREGS flags, XSAVE2 size or nonzero TSC_ADJUST",
                        ));
                    }
                    if vcpu.msrs.len() != STOPPED_MOVE_MSR_MANIFEST.len()
                        || vcpu
                            .msrs
                            .iter()
                            .zip(STOPPED_MOVE_MSR_MANIFEST)
                            .any(|(entry, expected)| entry.index != expected)
                        || vcpu
                            .msrs
                            .iter()
                            .any(|e| e.index == MSR_IA32_TSC_ADJUST_INDEX)
                    {
                        return Err(invalid(
                            "MSR manifest mismatch or forbidden MSR_IA32_TSC_ADJUST present",
                        ));
                    }
                    let steal_time = vcpu
                        .msrs
                        .iter()
                        .find(|e| e.index == MSR_KVM_STEAL_TIME)
                        .map_or(0, |e| e.data);
                    if steal_time != 0 {
                        let scratch_base =
                            hyperlight_common::layout::scratch_base_gpa(self.scratch_size);
                        let scratch_user_end =
                            scratch_base + expected_layout.arena_scratch_offset() as u64;
                        let gpa = steal_time & !0x3f;
                        let Some(end_incl) = gpa.checked_add(63) else {
                            return Err(invalid("MSR_KVM_STEAL_TIME GPA overflows"));
                        };
                        let overlaps_xapic =
                            gpa < XAPIC_BASE_GPA + PAGE_SIZE as u64 && end_incl >= XAPIC_BASE_GPA;
                        let in_user_scratch = gpa >= scratch_base && end_incl < scratch_user_end;
                        let in_writable_image =
                            contains(gpa, true, false) && contains(end_incl, true, false);
                        if (steal_time & 1) == 0
                            || (steal_time & 0x3e) != 0
                            || gpa == 0
                            || gpa >= (1u64 << 47)
                            || overlaps_xapic
                            || (!in_user_scratch && !in_writable_image)
                        {
                            return Err(invalid(
                                "MSR_KVM_STEAL_TIME must be 0 or enabled at a 64B-aligned writable guest RAM GPA",
                            ));
                        }
                    }
                    khz_vec.push(vcpu.tsc_khz);
                }

                Self::verify_tsc_calibration(&vcpus[0].cpuid, *has_get_tsc_hz, &khz_vec)?;
            }

            PausedBackendState::MshvX86_64 {
                cpl0_syscall_entry,
                has_get_tsc_hz,
                tsc_khz,
                xcomp_bv,
                guest_os_id_msr,
                hypercall_msr,
                reference_tsc_msr,
                partition_ref_time_100ns: _,
                vcpus,
            } => {
                Self::verify_cpl0_policy(
                    *cpl0_syscall_entry,
                    guest_stopped_move_feature,
                    self.elf_sha256,
                    approved_profile,
                )?;
                let scratch_base = hyperlight_common::layout::scratch_base_gpa(self.scratch_size);
                let scratch_user_end = scratch_base + expected_layout.arena_scratch_offset() as u64;
                if *hypercall_msr != 0 {
                    let hc_gpa = *hypercall_msr & !0xfff;
                    if (*hypercall_msr & 1) == 0
                        || (*hypercall_msr & 0xffc) != 0
                        || *guest_os_id_msr == 0
                        || hc_gpa < scratch_base
                        || hc_gpa
                            .checked_add(PAGE_SIZE as u64)
                            .is_none_or(|end| end > scratch_user_end)
                    {
                        return Err(invalid(
                            "HV_X64_MSR_HYPERCALL must be 0 or enabled with nonzero GUEST_OS_ID inside user scratch",
                        ));
                    }
                }
                if *reference_tsc_msr != 0 {
                    let ref_gpa = *reference_tsc_msr & !0xfff;
                    let in_user_scratch = ref_gpa >= scratch_base
                        && ref_gpa
                            .checked_add(PAGE_SIZE as u64)
                            .is_some_and(|end| end <= scratch_user_end);
                    let in_writable_image = contains(ref_gpa, true, false)
                        && ref_gpa
                            .checked_add(PAGE_SIZE as u64 - 1)
                            .is_some_and(|end_incl| contains(end_incl, true, false));
                    if (*reference_tsc_msr & 1) == 0
                        || (*reference_tsc_msr & 0xffe) != 0
                        || ref_gpa == 0
                        || ref_gpa >= (1u64 << 47)
                        || (ref_gpa < XAPIC_BASE_GPA + PAGE_SIZE as u64
                            && ref_gpa + PAGE_SIZE as u64 > XAPIC_BASE_GPA)
                        || (!in_user_scratch && !in_writable_image)
                    {
                        return Err(invalid(
                            "HV_X64_MSR_REFERENCE_TSC must be 0 or enabled at a 4 KiB writable guest RAM GPA",
                        ));
                    }
                }

                for (idx, vcpu) in vcpus.iter().enumerate() {
                    if vcpu.id as usize != idx || !vcpu.online {
                        return Err(invalid("MSHV vCPU id mismatch or offline vCPU"));
                    }
                    match (idx, vcpu.continuation) {
                        (
                            0,
                            ContinuationTag::CompletedBspHalt {
                                dispatch_rip,
                                dispatch_rsp,
                            },
                        ) if (dispatch_rip, dispatch_rsp) == self.dispatch => {}
                        (0, _) => {
                            return Err(invalid("BSP must hold CompletedBspHalt continuation"));
                        }
                        (_, ContinuationTag::RetiredParkUnclaimed { .. }) => {
                            let (rip, rsp, arg) = vcpu
                                .continuation
                                .ap_resume_tuple()
                                .ok_or_else(|| invalid("missing AP resume tuple"))?;
                            check_ap_resume(rip, rsp, arg)?;
                            verify_park_hygiene(vcpu.regs.rflags, vcpu.debug_regs.dr7)?;
                        }
                        (_, ContinuationTag::ClaimedWakeInstalled { .. }) => {
                            let (rip, rsp, arg) = vcpu
                                .continuation
                                .ap_resume_tuple()
                                .ok_or_else(|| invalid("missing AP resume tuple"))?;
                            check_ap_resume(rip, rsp, arg)?;
                            if vcpu.regs.rip != rip
                                || vcpu.regs.rsp != rsp
                                || vcpu.regs.rdi != idx as u64
                                || vcpu.regs.rsi != arg
                                || vcpu.regs.rflags != 2
                            {
                                return Err(invalid(
                                    "ClaimedWakeInstalled register tuple mismatch",
                                ));
                            }
                        }
                        (_, ContinuationTag::RunningOrInterrupted { .. }) => {
                            let (rip, rsp, arg) = vcpu
                                .continuation
                                .ap_resume_tuple()
                                .ok_or_else(|| invalid("missing AP resume tuple"))?;
                            check_ap_resume(rip, rsp, arg)?;
                        }
                        (_, ContinuationTag::CompletedBspHalt { .. }) => {
                            return Err(invalid("AP cannot hold CompletedBspHalt continuation"));
                        }
                    }

                    let ev = &vcpu.events;
                    if ev.internal_activity_state != 0 {
                        return Err(invalid(
                            "MSHV vCPU has non-runnable internal_activity_state",
                        ));
                    }
                    let pending_exn = (ev.pending_interruption & 1) != 0
                        && ((ev.pending_interruption >> 1) & 0x7) == 3;
                    let pending_ev0_exn =
                        (ev.pending_event0[0] & 1) != 0 && ((ev.pending_event0[0] >> 1) & 0x7) == 0;
                    if !matches!(
                        vcpu.continuation,
                        ContinuationTag::RunningOrInterrupted { .. }
                    ) && (pending_exn || pending_ev0_exn)
                    {
                        return Err(invalid(
                            "non-RunningOrInterrupted MSHV continuation has a pending exception",
                        ));
                    }

                    validate_x86_lapic_page(&vcpu.lapic_bytes, idx)?;

                    let expected_apic_base = XAPIC_BASE_GPA | if idx == 0 { 0x900 } else { 0x800 };
                    let s = &vcpu.sregs;
                    if s.apic_base != expected_apic_base
                        || (s.cr0 & X86_CR0_PE_PG) != X86_CR0_PE_PG
                        || !s.cr3.is_multiple_of(PAGE_SIZE as u64)
                        || s.cr8 > 15
                        || (s.efer & X86_EFER_LME_LMA) != X86_EFER_LME_LMA
                        || s.cs.base != 0
                        || s.cs.l != 1
                        || s.cs.dpl != 0
                        || s.cs.present != 1
                        || s.cs.unusable != 0
                        || ![
                            s.ds.base, s.es.base, s.fs.base, s.gs.base, s.ss.base, s.tr.base,
                            s.ldt.base, s.gdt.base, s.idt.base,
                        ]
                        .into_iter()
                        .all(is_canonical_48)
                    {
                        return Err(invalid(
                            "invalid MSHV special registers, paging, long-mode, APIC_BASE or 64-bit CS state",
                        ));
                    }
                    let _ = (
                        s.cr2,
                        s.cr4,
                        s.cs.selector,
                        s.cs.type_,
                        s.cs.db,
                        s.cs.s,
                        s.cs.g,
                        s.cs.avl,
                        s.ds.limit,
                        s.es.limit,
                        s.tr.limit,
                        s.ldt.limit,
                        s.gdt.limit,
                        s.idt.limit,
                        ev.interrupt_state,
                        ev.pending_event1,
                        vcpu.guest_tsc_at_cut,
                    );

                    if (vcpu.xcrs & 1) == 0
                        || vcpu.debug_regs.flags != 0
                        || vcpu.xsave_bytes.len() != 4096
                        || vcpu.xsave_bytes[520..528] != xcomp_bv[..]
                        || vcpu.tsc_adjust != 0
                        || vcpu.tsc_deadline != 0
                    {
                        return Err(invalid(
                            "invalid MSHV XCR0, DEBUGREGS, XSAVE xcomp_bv, TSC_ADJUST or TSC_DEADLINE",
                        ));
                    }
                    if vcpu.msrs.len() != MSHV_STOPPED_MOVE_MSR_MANIFEST.len()
                        || vcpu
                            .msrs
                            .iter()
                            .zip(MSHV_STOPPED_MOVE_MSR_MANIFEST)
                            .any(|(entry, expected)| entry.index != expected)
                        || vcpu.msrs[0].data != u64::from(vcpu.id)
                    {
                        return Err(invalid(
                            "MSHV 10-MSR manifest mismatch or MSR_TSC_AUX != vCPU id",
                        ));
                    }
                }

                let khz_vec = vec![*tsc_khz; count];
                Self::verify_tsc_calibration(&vcpus[0].cpuid, *has_get_tsc_hz, &khz_vec)?;
            }

            PausedBackendState::HvfAarch64 {
                cntfrq_hz,
                cntvct_at_cut: _,
                midr_el1: _,
                id_aa64pfr0_el1: _,
                id_aa64pfr1_el1: _,
                id_aa64isar0_el1: _,
                id_aa64isar1_el1: _,
                id_aa64mmfr0_el1: _,
                id_aa64mmfr1_el1: _,
                id_aa64mmfr2_el1: _,
                vcpus,
            } => {
                if *cntfrq_hz == 0 {
                    return Err(invalid("HVF cntfrq_hz must be nonzero"));
                }
                for (idx, vcpu) in vcpus.iter().enumerate() {
                    if vcpu.id as usize != idx || !vcpu.online {
                        return Err(invalid("HVF vCPU id mismatch or offline vCPU"));
                    }
                    if vcpu.fiq_pending || vcpu.serror_pending {
                        return Err(invalid("HVF vCPU has pending FIQ or SError"));
                    }
                    if (vcpu.cpsr & (1 << 4)) != 0
                        || (vcpu.cpsr & HVF_CPSR_SS) != 0
                        || vcpu.pc == 0
                        || vcpu.pc >= va_limit
                        || !vcpu.pc.is_multiple_of(4)
                    {
                        return Err(invalid("invalid HVF AArch64 PC or CPSR state"));
                    }

                    match (idx, vcpu.continuation, vcpu.ap_percpu_base) {
                        (
                            0,
                            ContinuationTag::CompletedBspHalt {
                                dispatch_rip,
                                dispatch_rsp,
                            },
                            None,
                        ) if (dispatch_rip, dispatch_rsp) == self.dispatch => {}
                        (0, _, _) => {
                            return Err(invalid(
                                "HVF BSP must hold CompletedBspHalt without AP percpu_base",
                            ));
                        }
                        (_, ContinuationTag::RetiredParkUnclaimed { .. }, Some(percpu_base)) => {
                            let (pc, sp, arg) = vcpu
                                .continuation
                                .ap_resume_tuple()
                                .ok_or_else(|| invalid("missing AP resume tuple"))?;
                            check_ap_resume(pc, sp, arg)?;
                            if percpu_base != 0
                                && (percpu_base >= va_limit || !contains(percpu_base, true, false))
                            {
                                return Err(invalid("invalid HVF AP percpu_base"));
                            }
                            if (vcpu.cpsr & 0x1f) != 0x5 || (vcpu.cpsr & (1 << 7)) == 0 {
                                return Err(invalid(
                                    "HVF ParkVcpu(112) requires EL1h with PSTATE.I masked",
                                ));
                            }
                        }
                        (_, ContinuationTag::ClaimedWakeInstalled { .. }, Some(percpu_base)) => {
                            let (pc, sp, arg) = vcpu
                                .continuation
                                .ap_resume_tuple()
                                .ok_or_else(|| invalid("missing AP resume tuple"))?;
                            check_ap_resume(pc, sp, arg)?;
                            if percpu_base != 0
                                && (percpu_base >= va_limit || !contains(percpu_base, true, false))
                            {
                                return Err(invalid("invalid HVF AP percpu_base"));
                            }
                            if vcpu.pc != pc
                                || vcpu.x[0] != idx as u64
                                || vcpu.x[1] != arg
                                || vcpu.sys_regs.sp_el0 != sp
                                || vcpu.sys_regs.sp_el1 != sp
                                || vcpu.sys_regs.tpidr_el1 != percpu_base
                                || vcpu.sys_regs.tpidrro_el0 != idx as u64
                                || vcpu.cpsr != HVF_PSTATE_EL1H_MASKED
                            {
                                return Err(invalid(
                                    "HVF ClaimedWakeInstalled register tuple mismatch",
                                ));
                            }
                        }
                        (_, ContinuationTag::RunningOrInterrupted { .. }, Some(percpu_base)) => {
                            let (pc, sp, arg) = vcpu
                                .continuation
                                .ap_resume_tuple()
                                .ok_or_else(|| invalid("missing AP resume tuple"))?;
                            check_ap_resume(pc, sp, arg)?;
                            if percpu_base != 0
                                && (percpu_base >= va_limit || !contains(percpu_base, true, false))
                            {
                                return Err(invalid("invalid HVF AP percpu_base"));
                            }
                        }
                        _ => {
                            return Err(invalid(
                                "invalid HVF AP continuation or missing ap_percpu_base",
                            ));
                        }
                    }

                    let sr = &vcpu.sys_regs;
                    let ttbr0_pa = sr.ttbr0_el1 & 0x0000_ffff_ffff_f000;
                    if (sr.sctlr_el1 & 1) == 0
                        || (sr.mdscr_el1 & HVF_MDSCR_FORBIDDEN) != 0
                        || ttbr0_pa == 0
                        || (sr.ttbr0_el1 & 0xffe) != 0
                        || sr.vbar_el1 == 0
                        || sr.vbar_el1 >= va_limit
                        || (sr.vbar_el1 & 0x7ff) != 0
                        || ((sr.cntv_ctl_el0 & 0b11) == 0b01 && !vcpu.vtimer_masked)
                        || ((sr.sctlr_el1 & SCTLR_EL1_PAC_EN_MASK) != 0 && vcpu.pac_keys.is_none())
                    {
                        return Err(invalid(
                            "invalid HVF SCTLR_EL1, MDSCR_EL1, TTBR0_EL1, VBAR_EL1, timer or PAC key state",
                        ));
                    }
                    if let Some(keys) = &vcpu.pac_keys {
                        let _ = (
                            keys.apia_lo,
                            keys.apia_hi,
                            keys.apib_lo,
                            keys.apib_hi,
                            keys.apda_lo,
                            keys.apda_hi,
                            keys.apdb_lo,
                            keys.apdb_hi,
                            keys.apga_lo,
                            keys.apga_hi,
                        );
                    }
                    let _ = (
                        vcpu.simd_q,
                        vcpu.fpsr,
                        vcpu.fpcr,
                        sr.ttbr1_el1,
                        sr.tcr_el1,
                        sr.mair_el1,
                        sr.amair_el1,
                        sr.cpacr_el1,
                        sr.contextidr_el1,
                        sr.tpidr_el0,
                        sr.elr_el1,
                        sr.spsr_el1,
                        sr.esr_el1,
                        sr.far_el1,
                        sr.par_el1,
                        sr.afsr0_el1,
                        sr.afsr1_el1,
                        sr.cntkctl_el1,
                        sr.cntv_cval_el0,
                    );
                }
            }
        }

        Ok(())
    }
}

/// Check external `hostfs`/`hostnet` handle and timer quiescence before capture or restore.
#[cfg_attr(not(any(test, all(kvm, target_arch = "x86_64"))), allow(dead_code))]
pub(crate) fn verify_no_open_external_resources(
    registry: &FunctionRegistry,
    external_clean_guard: Option<&(dyn Fn() -> bool + Send + Sync)>,
) -> Result<()> {
    if let Some(is_clean) = external_clean_guard {
        if !is_clean() {
            return Err(HyperlightError::InvalidPausedMachine {
                reason: "open external hostfs/hostnet handles or host timers exist",
            });
        }
        return Ok(());
    }
    let details: HostFunctionDetails = registry.into();
    let has_unguarded_external = details.host_functions.iter().flatten().any(|f| {
        let lower = f.function_name.to_ascii_lowercase();
        lower.starts_with("hostfs")
            || lower.starts_with("hostsock")
            || lower.starts_with("hostnet")
            || lower.starts_with("fs_")
            || lower.starts_with("net_")
            || lower == "gethostfschunksize"
    });
    if has_unguarded_external {
        return Err(HyperlightError::InvalidPausedMachine {
            reason: "hostfs/hostnet host functions require an explicit zero-open-handles guard",
        });
    }
    Ok(())
}

/// Owned payload inside [`PausedMachine`].
#[cfg_attr(not(any(test, all(kvm, target_arch = "x86_64"))), allow(dead_code))]
pub(crate) struct PausedMachineInner {
    pub(crate) config: PausedMachineConfig,
    pub(crate) host_functions: HostFunctionDetails,
    pub(crate) image: SparsePageBlob,
    pub(crate) scratch: SparsePageBlob,
    pub(crate) continuations: Vec<FrozenContinuation>,
}

/// Linear, single-use 1-to-1 stopped-machine token.
///
/// Omits `Clone` and `Copy` and preserves `snapshot_generation` so guest CSPRNG
/// state is never forked across multiple instances.
#[must_use = "dropping a PausedMachine discards the stopped VM incarnation"]
pub struct PausedMachine {
    consumed: AtomicBool,
    inner: Option<Box<PausedMachineInner>>,
}

impl std::fmt::Debug for PausedMachine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PausedMachine")
            .field("media_type", &MT_PAUSED_MACHINE_CONFIG_V1)
            .field("consumed", &self.consumed.load(Ordering::Acquire))
            .finish()
    }
}

impl PausedMachine {
    #[cfg_attr(not(any(test, all(kvm, target_arch = "x86_64"))), allow(dead_code))]
    pub(crate) fn new(inner: PausedMachineInner) -> Result<Self> {
        let invalid = |reason| HyperlightError::InvalidPausedMachine { reason };
        if inner.image.total_len() == 0 {
            return Err(invalid("paused image cannot be empty"));
        }
        inner.image.validate()?;
        inner.scratch.validate_with_len(inner.config.scratch_size)?;
        if inner.image.sha256() != inner.config.image_sha256 {
            return Err(invalid("paused image digest mismatch"));
        }
        if inner.scratch.sha256() != inner.config.scratch_sha256 {
            return Err(invalid("paused scratch digest mismatch"));
        }
        if inner.continuations.len() != inner.config.backend.vcpu_len() {
            return Err(invalid("paused continuation count mismatch"));
        }
        Ok(Self {
            consumed: AtomicBool::new(false),
            inner: Some(Box::new(inner)),
        })
    }

    /// Versioned media type of this paused machine (`application/vnd.hyperlight.paused-machine.config.v1+json`).
    pub const fn media_type(&self) -> &'static str {
        MT_PAUSED_MACHINE_CONFIG_V1
    }

    /// Hypervisor and CPU architecture of this paused machine, or `None` if already consumed.
    pub fn backend_kind(&self) -> Option<PausedBackendKind> {
        self.inner.as_ref().map(|i| i.config.backend.kind())
    }

    /// Number of vCPUs carried in this stopped-machine cut.
    pub fn num_vcpus(&self) -> u32 {
        self.inner.as_ref().map_or(0, |i| i.config.num_vcpus)
    }

    /// Per-vCPU frozen host continuations carried in this stopped-machine cut.
    pub fn continuations(&self) -> &[FrozenContinuation] {
        self.inner
            .as_ref()
            .map_or(&[], |i| i.continuations.as_slice())
    }

    /// Preserved `epoch.wakes` bitmask carried independently of LAPIC `IRR`.
    pub fn pending_wakes_mask(&self) -> u8 {
        self.inner.as_ref().map_or(0, |i| i.config.wakes)
    }

    /// Serialized byte sizes `(metadata_json_bytes, sparse_image_bytes, sparse_scratch_bytes)` of this token.
    pub fn serialized_byte_sizes(&self) -> Result<(usize, usize, usize)> {
        let inner = self
            .inner
            .as_ref()
            .ok_or(HyperlightError::InvalidPausedMachine {
                reason: "PausedMachine payload already taken",
            })?;
        let config_len = serde_json::to_vec(&inner.config)?.len();
        let host_funcs_len = serde_json::to_vec(&inner.host_functions)?.len();
        Ok((
            config_len + host_funcs_len,
            inner.image.serialized_byte_size(),
            inner.scratch.serialized_byte_size(),
        ))
    }

    #[cfg(test)]
    pub(crate) fn inner_ref(&self) -> Option<&PausedMachineInner> {
        self.inner.as_deref()
    }

    #[cfg_attr(not(any(test, all(kvm, target_arch = "x86_64"))), allow(dead_code))]
    pub(crate) fn consume(mut self) -> Result<Box<PausedMachineInner>> {
        if self.consumed.swap(true, Ordering::AcqRel) {
            return Err(HyperlightError::InvalidPausedMachine {
                reason: "PausedMachine token was already consumed",
            });
        }
        let inner = self
            .inner
            .take()
            .ok_or(HyperlightError::InvalidPausedMachine {
                reason: "PausedMachine payload already taken",
            })?;
        if inner.image.total_len() == 0 {
            return Err(HyperlightError::InvalidPausedMachine {
                reason: "paused image cannot be empty",
            });
        }
        inner.image.validate()?;
        inner.scratch.validate_with_len(inner.config.scratch_size)?;
        if inner.image.sha256() != inner.config.image_sha256
            || inner.scratch.sha256() != inner.config.scratch_sha256
        {
            return Err(HyperlightError::InvalidPausedMachine {
                reason: "PausedMachine digest integrity check failed",
            });
        }
        Ok(inner)
    }
}

#[cfg(test)]
#[allow(deprecated)]
mod tests {
    use std::time::Duration;

    #[cfg(not(miri))]
    use proptest::prelude::*;

    use super::*;
    use crate::mem::shared_mem::ExclusiveSharedMemory;
    use crate::mem::virtq::{VirtqSnapshot, bind_smp_queues, export_smp_queues};
    use crate::sandbox::SandboxConfiguration;

    fn sample_layout_and_virtq() -> (SandboxMemoryLayout, SmpVirtqState, Vec<u8>) {
        let mut cfg = SandboxConfiguration::default();
        cfg.set_num_vcpus(2).unwrap();
        if cfg!(miri) {
            cfg.set_g2h_queue_size(4);
            cfg.set_h2g_queue_size(4);
            cfg.set_g2h_pool_pages(2);
            cfg.set_h2g_pool_pages(3);
            cfg.set_scratch_size(512 << 10);
        } else {
            cfg.set_scratch_size(4 << 20);
        }
        let layout = SandboxMemoryLayout::new(cfg, 4096).unwrap();
        let size = layout.get_scratch_size();
        let host = ExclusiveSharedMemory::new(size).unwrap().build().0;
        VirtqSnapshot::bootstrap(&layout)
            .unwrap()
            .write_rings(&layout, |src, off| Ok(host.copy_from_slice(src, off)?))
            .unwrap();
        let (g2h, h2g, _start_blocks, _ipi_ctls, _mbx, _user_scratch) =
            bind_smp_queues(&layout, &host, host.acquire_scratch_lease().unwrap()).unwrap();
        let virtq = export_smp_queues(&layout, &h2g, g2h.iter()).unwrap();
        drop((g2h, h2g, _start_blocks, _ipi_ctls, _mbx, _user_scratch));
        let mut scratch = vec![0u8; size];
        host.copy_to_slice(&mut scratch, 0).unwrap();
        (layout, virtq, scratch)
    }

    fn valid_vcpu(id: u32, continuation: ContinuationTag, xsave2_len: usize) -> PausedVcpuState {
        let mut lapic = vec![0u8; 1024];
        lapic[0x20..0x24].copy_from_slice(&(id << 24).to_le_bytes());
        lapic[0xf0..0xf4].copy_from_slice(&0x1ffu32.to_le_bytes());
        lapic[0x320..0x324].copy_from_slice(&(1u32 << 16).to_le_bytes());
        if id == 1 {
            lapic[0x270..0x274].copy_from_slice(&(1u32 << 19).to_le_bytes());
        }
        let regs = match continuation {
            ContinuationTag::ClaimedWakeInstalled {
                resume_rip,
                resume_rsp,
                argument,
            } => PausedGprs {
                rip: resume_rip,
                rsp: resume_rsp,
                rdi: u64::from(id),
                rsi: argument,
                rflags: 2,
                ..Default::default()
            },
            _ => PausedGprs {
                rip: 0x5000,
                rsp: 0x8000,
                rflags: 2,
                ..Default::default()
            },
        };
        let apic_base = XAPIC_BASE_GPA | if id == 0 { 0x900 } else { 0x800 };
        let cr0 = 0x8005_0033u64;
        let cr3 = 0x10_0000u64;
        let cr4 = 0x50668u64;
        let efer = 0xd01u64;
        let mut sregs2_bytes = vec![0u8; SREGS2_BYTES_LEN];
        sregs2_bytes[SREGS2_CS_PRESENT_OFF] = 1;
        sregs2_bytes[SREGS2_CS_DPL_OFF] = 0;
        sregs2_bytes[SREGS2_CS_L_OFF] = 1;
        sregs2_bytes[SREGS2_CR0_OFF..SREGS2_CR0_OFF + 8].copy_from_slice(&cr0.to_le_bytes());
        sregs2_bytes[SREGS2_CR3_OFF..SREGS2_CR3_OFF + 8].copy_from_slice(&cr3.to_le_bytes());
        sregs2_bytes[SREGS2_CR4_OFF..SREGS2_CR4_OFF + 8].copy_from_slice(&cr4.to_le_bytes());
        sregs2_bytes[SREGS2_EFER_OFF..SREGS2_EFER_OFF + 8].copy_from_slice(&efer.to_le_bytes());
        sregs2_bytes[SREGS2_APIC_BASE_OFF..SREGS2_APIC_BASE_OFF + 8]
            .copy_from_slice(&apic_base.to_le_bytes());

        PausedVcpuState {
            id,
            mp_state: 0,
            continuation,
            events: PausedVcpuEvents {
                exception_injected: 0,
                exception_nr: 0,
                exception_has_error_code: 0,
                exception_pending: 0,
                exception_error_code: 0,
                exception_has_payload: 0,
                exception_payload: 0,
                interrupt_injected: 0,
                interrupt_nr: 0,
                interrupt_soft: 0,
                interrupt_shadow: 0,
                nmi_injected: 0,
                nmi_pending: 0,
                nmi_masked: 0,
                sipi_vector: 0,
                flags: VCPUEVENT_VALID_PAYLOAD,
                smi_smm: 0,
                smi_pending: 0,
                smi_smm_inside_nmi: 0,
                smi_latched_init: 0,
                triple_fault_pending: 0,
            },
            lapic_bytes: lapic,
            regs,
            sregs2_bytes,
            xcrs_flags: 0,
            xcrs: vec![PausedXcr { xcr: 0, value: 7 }],
            xsave_words: vec![0u32; xsave2_len.max(4096) / 4],
            debug_regs: PausedDebugRegs {
                db: [0; 4],
                dr6: 0xffff_0ff0,
                dr7: 0x400,
                flags: 0,
            },
            msrs: STOPPED_MOVE_MSR_MANIFEST
                .into_iter()
                .map(|index| PausedMsrEntry { index, data: 0 })
                .collect(),
            tsc_adjust: 0,
            cpuid: vec![
                PausedCpuidEntry {
                    function: 0,
                    index: 0,
                    flags: 0,
                    eax: 0x16,
                    ebx: 0,
                    ecx: 0,
                    edx: 0,
                },
                PausedCpuidEntry {
                    function: 0x4000_0000,
                    index: 0,
                    flags: 0,
                    eax: 0x4000_0010,
                    ebx: 0,
                    ecx: 0,
                    edx: 0,
                },
                PausedCpuidEntry {
                    function: 0x4000_0010,
                    index: 0,
                    flags: 0,
                    eax: 2_400_000,
                    ebx: 0,
                    ecx: 0,
                    edx: 0,
                },
            ],
            tsc_khz: 2_400_000,
            tsc_offset: 0xffff_ffff_ff00_1234,
        }
    }

    #[test]
    fn scalar_out_decoding_park_hygiene_and_poison_verification() {
        assert_eq!(
            decode_scalar_out_bytes(&[0xef], 108, 108, 0, false).unwrap(),
            1
        );
        assert_eq!(
            decode_scalar_out_bytes(&[0xe7, 108], 0, 108, 0, false).unwrap(),
            2
        );
        assert_eq!(
            decode_scalar_out_bytes(&[0xe7, 109], 0, 109, 1, false).unwrap(),
            2
        );
        assert_eq!(
            decode_scalar_out_bytes(&[0xe7, 111], 0, 111, 1, false).unwrap(),
            2
        );
        assert_eq!(
            decode_scalar_out_bytes(&[0xe7, 112], 0, 112, 1, false).unwrap(),
            2
        );
        assert_eq!(
            decode_scalar_out_bytes(&[0xe7, 110], 0, 110, 0, true).unwrap(),
            2
        );

        assert!(decode_scalar_out_bytes(&[0xe7, 0x7e], 0, 0x7e, 0, false).is_err());
        assert!(decode_scalar_out_bytes(&[0xe7, 108], 0, 108, 1, false).is_err());
        assert_eq!(
            decode_scalar_out_bytes(&[0xe7, 112], 0, 112, 0, false).unwrap(),
            2
        );
        assert!(decode_scalar_out_bytes(&[0xe7, 112], 0, 112, 8, false).is_err());
        assert!(decode_scalar_out_bytes(&[0xe7, 110], 0, 110, 0, false).is_err());
        assert!(decode_scalar_out_bytes(&[0xf3, 0x6f], 109, 109, 0, false).is_err());
        assert!(decode_scalar_out_bytes(&[0xe6, 109], 0, 109, 0, false).is_err());
        assert!(decode_scalar_out_bytes(&[0xef], 109, 108, 0, false).is_err());

        verify_scalar_out_hygiene(0x202, 108, 0x401).unwrap();
        assert!(verify_scalar_out_hygiene(0x2 | X86_EFLAGS_TF, 108, 0x400).is_err());
        verify_scalar_out_hygiene(0x2, 112, 0x400).unwrap();
        assert!(verify_scalar_out_hygiene(0x202, 112, 0x400).is_err());
        verify_park_hygiene(0x2, 0x400).unwrap();
        for bad_flag in [1 << 8, 1 << 9, 1 << 10, 1 << 14, 1 << 17, 1 << 18] {
            assert!(verify_park_hygiene(0x2 | bad_flag, 0x400).is_err());
        }
        for bad_dr7 in [1, 1 << 1, 1 << 7, 1 << 13] {
            assert!(verify_park_hygiene(0x2, 0x400 | bad_dr7).is_err());
        }

        let old = PausedGprs {
            rax: 0,
            rdx: 108,
            rsp: 0x9000,
            rip: 0x4000,
            rflags: 0x2 | X86_EFLAGS_RF,
            ..Default::default()
        };
        let mut good = old;
        good.rip = 0x4002;
        good.rflags = 0x2;
        verify_scalar_out_completion(&old, &good, 2).unwrap();
        assert!(verify_scalar_out_completion(&old, &POISON_GPRS, 2).is_err());
        let mut kept_rf = good;
        kept_rf.rflags |= X86_EFLAGS_RF;
        assert!(verify_scalar_out_completion(&old, &kept_rf, 2).is_err());
        let mut changed_gpr = good;
        changed_gpr.rcx = 1;
        assert!(verify_scalar_out_completion(&old, &changed_gpr, 2).is_err());
        let mut wrong_rip = good;
        wrong_rip.rip = 0x4001;
        assert!(verify_scalar_out_completion(&old, &wrong_rip, 2).is_err());
    }

    #[test]
    fn host_cow_dirty_merge_and_destination_premark() {
        let mut src_dirty = vec![0u64; 3];
        src_dirty[0] = 1u64 << 5;
        let log = [0b1_1000u64, (1u64 << (69 - 64)) | (1u64 << (75 - 64))];
        merge_slot_dirty_log(&mut src_dirty, 60, 70, &log).unwrap();
        assert_eq!(dirty_page_indices(&src_dirty, 150), vec![5, 63, 64, 129]);

        let mut dst_dirty = vec![0u64; 3];
        premark_slot_dirty_pages(&mut dst_dirty, 60, 70, [0, 4, 69]).unwrap();
        assert_eq!(dirty_page_indices(&dst_dirty, 150), vec![60, 64, 129]);
        assert!(premark_slot_dirty_pages(&mut dst_dirty, 60, 70, [70]).is_err());
    }

    #[test]
    fn paused_machine_linearity_and_five_step_validation() {
        const _: () = {
            fn assert_send_sync<T: Send + Sync>() {}
            let _ = assert_send_sync::<PausedMachine>;
        };

        let (layout, virtq, scratch) = sample_layout_and_virtq();
        let image_bytes = vec![0xaa; 8192];
        let elf_sha256 = [0x11; 32];
        let image_blob = SparsePageBlob::from_slice(&image_bytes).unwrap();
        let scratch_blob = SparsePageBlob::from_slice(&scratch).unwrap();
        let image_sha256 = image_blob.sha256();
        let scratch_sha256 = scratch_blob.sha256();
        let xsave2_len = 8192usize;
        let deadline = Instant::now() + Duration::from_millis(250);

        let base_cfg = PausedMachineConfig {
            media_type: MT_PAUSED_MACHINE_CONFIG_V1.into(),
            image_media_type: MT_PAUSED_MACHINE_IMAGE_V1.into(),
            scratch_media_type: MT_PAUSED_MACHINE_SCRATCH_V1.into(),
            format_version: PAUSED_MACHINE_FORMAT_VERSION,
            guest_features: FEATURE_SMP,
            elf_sha256,
            image_sha256,
            scratch_sha256,
            initrd_gpa_and_sha256: None,
            scratch_size: layout.get_scratch_size(),
            transport: [
                layout.get_g2h_queue_size(),
                layout.get_h2g_queue_size(),
                layout.get_g2h_pool_pages(),
                layout.get_h2g_pool_pages(),
                layout.get_g2h_buffer_size(),
                layout.get_h2g_buffer_size(),
            ],
            num_vcpus: 2,
            wakes: 1 << 1,
            next_cid: 3,
            dispatch: (0x4200, 0x9000),
            virtq,
            backend: PausedBackendState::KvmX86_64 {
                cpl0_syscall_entry: Some(0x4100),
                has_get_tsc_hz: false,
                profile: PausedCapabilityProfile {
                    signal_msi_cap: CAP_SIGNAL_MSI,
                    sync_regs_cap: CAP_SYNC_REGS,
                    split_irqchip_cap: CAP_SPLIT_IRQCHIP,
                    split_irqchip_routes: 24,
                    immediate_exit_cap: CAP_IMMEDIATE_EXIT,
                    exception_payload_cap: CAP_EXCEPTION_PAYLOAD,
                    sregs2_cap: CAP_SREGS2,
                    xsave2_cap: CAP_XSAVE2,
                    xsave2_len,
                    disabled_quirks2: 1 << 7,
                    apicv_disabled: true,
                },
                vcpus: vec![
                    valid_vcpu(
                        0,
                        ContinuationTag::CompletedBspHalt {
                            dispatch_rip: 0x4200,
                            dispatch_rsp: 0x9000,
                        },
                        xsave2_len,
                    ),
                    valid_vcpu(
                        1,
                        ContinuationTag::RetiredParkUnclaimed {
                            timed: true,
                            resume_rip: 0x4300,
                            resume_rsp: 0xa000,
                            argument: 0x5000,
                        },
                        xsave2_len,
                    ),
                ],
            },
        };

        fn kvm_vcpus_mut(cfg: &mut PausedMachineConfig) -> &mut Vec<PausedKvmVcpuState> {
            match &mut cfg.backend {
                PausedBackendState::KvmX86_64 { vcpus, .. } => vcpus,
                _ => unreachable!(),
            }
        }

        assert!(base_cfg.validate(&layout, elf_sha256, false, None).is_err());
        let approved = Some(StoppedMoveGuestProfile::from_elf_sha256(elf_sha256));
        base_cfg
            .validate(&layout, elf_sha256, false, approved)
            .unwrap();
        base_cfg.validate(&layout, elf_sha256, true, None).unwrap();

        let mut wrong_media = base_cfg.clone();
        wrong_media.media_type = "application/vnd.hyperlight.snapshot.config.v7+json".into();
        assert!(
            wrong_media
                .validate(&layout, elf_sha256, true, None)
                .is_err()
        );

        let mut apicv_on = base_cfg.clone();
        if let PausedBackendState::KvmX86_64 { profile, .. } = &mut apicv_on.backend {
            profile.apicv_disabled = false;
        }
        assert!(matches!(
            apicv_on.validate(&layout, elf_sha256, true, None),
            Err(HyperlightError::NotSupported { .. })
        ));

        let mut armed_timer = base_cfg.clone();
        kvm_vcpus_mut(&mut armed_timer)[1].lapic_bytes[0x380] = 1;
        assert!(
            armed_timer
                .validate(&layout, elf_sha256, true, None)
                .is_err()
        );

        let mut nonzero_adjust = base_cfg.clone();
        kvm_vcpus_mut(&mut nonzero_adjust)[0].tsc_adjust = 1;
        assert!(
            nonzero_adjust
                .validate(&layout, elf_sha256, true, None)
                .is_err()
        );

        let mut uncalibrated_tsc = base_cfg.clone();
        {
            let vcpus = kvm_vcpus_mut(&mut uncalibrated_tsc);
            vcpus[0].cpuid.clear();
            vcpus[0].tsc_khz = 2_500_000;
            vcpus[1].tsc_khz = 2_500_000;
        }
        assert!(
            uncalibrated_tsc
                .validate(&layout, elf_sha256, true, None)
                .is_err()
        );
        if let PausedBackendState::KvmX86_64 { has_get_tsc_hz, .. } = &mut uncalibrated_tsc.backend
        {
            *has_get_tsc_hz = true;
        }
        uncalibrated_tsc
            .validate(&layout, elf_sha256, true, None)
            .unwrap();

        let mut pending_exn = base_cfg.clone();
        {
            let ap1 = &mut kvm_vcpus_mut(&mut pending_exn)[1];
            ap1.events.exception_pending = 1;
            ap1.events.exception_has_payload = 1;
            ap1.events.exception_payload = 0xdead_beef;
        }
        assert!(
            pending_exn
                .validate(&layout, elf_sha256, true, None)
                .is_err()
        );
        kvm_vcpus_mut(&mut pending_exn)[1].continuation = ContinuationTag::RunningOrInterrupted {
            resume_rip: 0x4300,
            resume_rsp: 0xa000,
            argument: 0x5000,
        };
        pending_exn
            .validate(&layout, elf_sha256, true, None)
            .unwrap();

        let seg_contains = |va: u64, writable: bool, executable: bool| match va {
            0x4000..0x5000 => !writable && executable,
            0x5000..0x6000 => !writable && !executable,
            0x8000..0xb000 => writable && !executable,
            _ => false,
        };
        pending_exn
            .validate_with_image(&layout, elf_sha256, true, None, seg_contains)
            .unwrap();
        let mut bad_ap_rip = pending_exn.clone();
        kvm_vcpus_mut(&mut bad_ap_rip)[1].continuation = ContinuationTag::RunningOrInterrupted {
            resume_rip: 0,
            resume_rsp: 0xa000,
            argument: 0x5000,
        };
        assert!(
            bad_ap_rip
                .validate_with_image(&layout, elf_sha256, true, None, seg_contains)
                .is_err()
        );
        let mut nx_ap_rip = pending_exn.clone();
        kvm_vcpus_mut(&mut nx_ap_rip)[1].continuation = ContinuationTag::RunningOrInterrupted {
            resume_rip: 0x8100,
            resume_rsp: 0xa000,
            argument: 0x5000,
        };
        assert!(
            nx_ap_rip
                .validate_with_image(&layout, elf_sha256, true, None, seg_contains)
                .is_err()
        );

        assert_eq!(PAUSED_MACHINE_FORMAT_VERSION, 3);
        let mut old_ver = base_cfg.clone();
        old_ver.format_version = 2;
        assert!(
            old_ver
                .validate_with_image(&layout, elf_sha256, true, None, seg_contains)
                .is_err()
        );

        let scratch_base = hyperlight_common::layout::scratch_base_gpa(layout.get_scratch_size());
        let arena_gpa = scratch_base + layout.arena_scratch_offset() as u64;
        let steal_idx = STOPPED_MOVE_MSR_MANIFEST
            .iter()
            .position(|&m| m == MSR_KVM_STEAL_TIME)
            .unwrap();

        let mut steal_scratch_ok = base_cfg.clone();
        {
            let vcpus = kvm_vcpus_mut(&mut steal_scratch_ok);
            vcpus[0].msrs[steal_idx].data = (scratch_base + 0x1000) | 1;
            vcpus[1].msrs[steal_idx].data = (scratch_base + 0x1040) | 1;
        }
        steal_scratch_ok
            .validate_with_image(&layout, elf_sha256, true, None, seg_contains)
            .unwrap();

        let mut steal_bss_ok = base_cfg.clone();
        kvm_vcpus_mut(&mut steal_bss_ok)[0].msrs[steal_idx].data = 0x8100 | 1;
        steal_bss_ok
            .validate_with_image(&layout, elf_sha256, true, None, seg_contains)
            .unwrap();

        for bad_steal in [
            scratch_base + 0x1000,       // nonzero without enable bit 0
            (scratch_base + 0x1020) | 1, // not 64-byte-aligned
            (scratch_base + 0x1002) | 1, // reserved bit in [5:1]
            arena_gpa | 1,               // overlaps TransportArena
            (arena_gpa - 32) | 1,        // straddles into TransportArena
            0x4100 | 1,                  // read-only .text
            0x5100 | 1,                  // read-only .rodata
            XAPIC_BASE_GPA | 1,          // xAPIC MMIO page
            (1u64 << 47) | 1,            // outside 47-bit guest address space
        ] {
            let mut bad_cfg = base_cfg.clone();
            kvm_vcpus_mut(&mut bad_cfg)[0].msrs[steal_idx].data = bad_steal;
            assert!(
                bad_cfg
                    .validate_with_image(&layout, elf_sha256, true, None, seg_contains)
                    .is_err(),
                "expected MSR_KVM_STEAL_TIME={bad_steal:#x} to be rejected"
            );
        }

        let mut orphan_payload = pending_exn.clone();
        kvm_vcpus_mut(&mut orphan_payload)[1]
            .events
            .exception_pending = 0;
        assert!(
            orphan_payload
                .validate(&layout, elf_sha256, true, None)
                .is_err()
        );

        let mut tampered_sregs2 = base_cfg.clone();
        kvm_vcpus_mut(&mut tampered_sregs2)[0].sregs2_bytes[SREGS2_APIC_BASE_OFF] ^= 0x10;
        assert!(
            tampered_sregs2
                .validate(&layout, elf_sha256, true, None)
                .is_err()
        );
        let mut unpaged_sregs2 = base_cfg.clone();
        let no_pg = unpaged_sregs2.kvm_vcpus()[0].cr0() & !(1 << 31);
        kvm_vcpus_mut(&mut unpaged_sregs2)[0].sregs2_bytes[SREGS2_CR0_OFF..SREGS2_CR0_OFF + 8]
            .copy_from_slice(&no_pg.to_le_bytes());
        assert!(
            unpaged_sregs2
                .validate(&layout, elf_sha256, true, None)
                .is_err()
        );

        let mut unadvertised_hv = base_cfg.clone();
        kvm_vcpus_mut(&mut unadvertised_hv)[0].cpuid[1].eax = 0x4000_0001;
        assert!(
            unadvertised_hv
                .validate(&layout, elf_sha256, true, None)
                .is_err()
        );
        let mut advertised_15h = unadvertised_hv;
        kvm_vcpus_mut(&mut advertised_15h)[0]
            .cpuid
            .push(PausedCpuidEntry {
                function: 0x15,
                index: 0,
                flags: 0,
                eax: 2,
                ebx: 200,
                ecx: 24_000_000,
                edx: 0,
            });
        kvm_vcpus_mut(&mut advertised_15h)[0].cpuid[0].eax = 0x14;
        assert!(
            advertised_15h
                .validate(&layout, elf_sha256, true, None)
                .is_err()
        );
        kvm_vcpus_mut(&mut advertised_15h)[0].cpuid[0].eax = 0x15;
        advertised_15h
            .validate(&layout, elf_sha256, true, None)
            .unwrap();

        for ext_name in [
            "HostSockCreate",
            "fs_open",
            "net_socket",
            "GetHostFsChunkSize",
        ] {
            let mut funcs = crate::HostFunctions::empty();
            funcs
                .register_concurrent_host_function(ext_name, || Ok(0i32))
                .unwrap();
            let reg = funcs.into_inner();
            assert!(
                verify_no_open_external_resources(&reg, None).is_err(),
                "expected {ext_name} to require quiescence guard"
            );
            assert!(verify_no_open_external_resources(&reg, Some(&|| false)).is_err());
            verify_no_open_external_resources(&reg, Some(&|| true)).unwrap();
        }

        let continuations = vec![
            FrozenContinuation::CompletedBspHalt,
            FrozenContinuation::RetiredParkUnclaimed {
                deadline: Some(deadline),
            },
        ];
        let paused = PausedMachine::new(PausedMachineInner {
            config: base_cfg.clone(),
            host_functions: HostFunctionDetails::default(),
            image: image_blob.clone(),
            scratch: scratch_blob.clone(),
            continuations: continuations.clone(),
        })
        .unwrap();
        assert_eq!(paused.media_type(), MT_PAUSED_MACHINE_CONFIG_V1);
        assert_eq!(paused.num_vcpus(), 2);
        assert!(paused.inner_ref().is_some());
        let (meta_sz, img_sz, scr_sz) = paused.serialized_byte_sizes().unwrap();
        assert!(meta_sz > 0 && img_sz == image_blob.serialized_byte_size());
        assert_eq!(scr_sz, scratch_blob.serialized_byte_size());
        assert!(
            scr_sz < (128 << 10),
            "sparse scratch must elide zero pages: {scr_sz}"
        );
        assert_eq!(paused.pending_wakes_mask(), 1 << 1);
        assert_eq!(paused.continuations(), continuations.as_slice());

        let inner = paused.consume().unwrap();
        assert_eq!(
            inner.continuations[1],
            FrozenContinuation::RetiredParkUnclaimed {
                deadline: Some(deadline)
            }
        );

        let mut tampered_img_bytes = image_bytes.clone();
        tampered_img_bytes[4097] ^= 0x01;
        let tampered_img = SparsePageBlob::from_slice(&tampered_img_bytes).unwrap();
        assert!(
            PausedMachine::new(PausedMachineInner {
                config: base_cfg.clone(),
                host_functions: HostFunctionDetails::default(),
                image: tampered_img,
                scratch: scratch_blob.clone(),
                continuations: continuations.clone(),
            })
            .is_err()
        );
        let relocated_scratch = SparsePageBlob::from_raw_parts_unchecked(
            scratch_blob.total_len(),
            scratch_blob
                .runs()
                .iter()
                .map(|r| SparsePageRun {
                    start_page: r.start_page + 1,
                    page_count: r.page_count,
                })
                .collect(),
            scratch_blob.nonzero_bytes_for_test().to_vec(),
        );
        assert!(
            PausedMachine::new(PausedMachineInner {
                config: base_cfg.clone(),
                host_functions: HostFunctionDetails::default(),
                image: image_blob.clone(),
                scratch: relocated_scratch,
                continuations: continuations.clone(),
            })
            .is_err()
        );
        let mut wire_img = image_blob.to_wire_bytes().unwrap();
        let last_idx = wire_img.len() - 1;
        wire_img[last_idx] ^= 0x80;
        let wire_corrupted_img = SparsePageBlob::from_wire_bytes(&wire_img).unwrap();
        assert_ne!(wire_corrupted_img.sha256(), base_cfg.image_sha256);
        assert!(
            PausedMachine::new(PausedMachineInner {
                config: base_cfg.clone(),
                host_functions: HostFunctionDetails::default(),
                image: wire_corrupted_img,
                scratch: scratch_blob.clone(),
                continuations: continuations.clone(),
            })
            .is_err()
        );
        let mut post_corrupt = PausedMachine::new(PausedMachineInner {
            config: base_cfg,
            host_functions: HostFunctionDetails::default(),
            image: image_blob,
            scratch: scratch_blob,
            continuations,
        })
        .unwrap();
        post_corrupt.inner.as_mut().unwrap().config.image_sha256[0] ^= 0x80;
        assert!(matches!(
            post_corrupt.consume(),
            Err(HyperlightError::InvalidPausedMachine { .. })
        ));
    }

    #[test]
    fn sparse_page_blob_roundtrip_malformed_rejection_gap_zeroing_and_cow() {
        let empty = SparsePageBlob::from_slice(&[]).unwrap();
        assert_eq!(empty.runs(), &[]);
        assert_eq!(empty.nonzero_page_count(), 0);
        assert_eq!(empty.serialized_byte_size(), SPARSE_BLOB_HEADER_LEN);
        let mut empty_dst = [];
        empty.apply_to_fresh_zeroed(&mut empty_dst).unwrap();
        empty.apply_overwriting(&mut empty_dst).unwrap();

        let all_zero = SparsePageBlob::from_slice(&vec![0u8; 8 * PAGE_SIZE]).unwrap();
        assert_eq!(all_zero.runs(), &[]);
        assert_eq!(all_zero.nonzero_page_count(), 0);
        assert_eq!(all_zero.serialized_byte_size(), SPARSE_BLOB_HEADER_LEN);
        let wire_zero = all_zero.to_wire_bytes().unwrap();
        assert_eq!(wire_zero.len(), SPARSE_BLOB_HEADER_LEN);
        assert_eq!(
            all_zero.sha256(),
            <[u8; 32]>::from(Sha256::digest(&wire_zero))
        );
        assert_eq!(all_zero.sha256(), all_zero.recompute_sha256_for_test());
        assert_eq!(
            SparsePageBlob::from_wire_bytes(&wire_zero).unwrap(),
            all_zero
        );

        let mut dirty_buf = vec![0xdeu8; 8 * PAGE_SIZE];
        all_zero.apply_overwriting(&mut dirty_buf).unwrap();
        assert!(dirty_buf.iter().all(|&b| b == 0));

        let mut all_nz_src = vec![0u8; 6 * PAGE_SIZE];
        for p in 0..6 {
            all_nz_src[p * PAGE_SIZE + 4095] = (p as u8) + 1;
        }
        let all_nz = SparsePageBlob::from_slice(&all_nz_src).unwrap();
        assert_eq!(
            all_nz.runs(),
            &[SparsePageRun {
                start_page: 0,
                page_count: 6,
            }]
        );
        assert_eq!(all_nz.nonzero_page_count(), 6);
        let wire_nz = all_nz.to_wire_bytes().unwrap();
        assert_eq!(wire_nz.len(), all_nz.serialized_byte_size());
        assert_eq!(all_nz.sha256(), <[u8; 32]>::from(Sha256::digest(&wire_nz)));
        assert_eq!(all_nz.sha256(), all_nz.recompute_sha256_for_test());
        assert_eq!(SparsePageBlob::from_wire_bytes(&wire_nz).unwrap(), all_nz);
        let mut fresh_nz = vec![0u8; 6 * PAGE_SIZE];
        all_nz.apply_to_fresh_zeroed(&mut fresh_nz).unwrap();
        assert_eq!(fresh_nz, all_nz_src);

        let tail_len = 311usize;
        let total_len = 8 * PAGE_SIZE + tail_len;
        let mut alt_src = vec![0u8; total_len];
        alt_src[PAGE_SIZE + 7] = 0x11;
        alt_src[2 * PAGE_SIZE + 63] = 0x22;
        alt_src[5 * PAGE_SIZE + 4095] = 0x55;
        alt_src[7 * PAGE_SIZE] = 0x77;
        alt_src[8 * PAGE_SIZE + tail_len - 1] = 0x99;

        let alt = SparsePageBlob::from_slice(&alt_src).unwrap();
        assert_eq!(
            alt.runs(),
            &[
                SparsePageRun {
                    start_page: 1,
                    page_count: 2,
                },
                SparsePageRun {
                    start_page: 5,
                    page_count: 1,
                },
                SparsePageRun {
                    start_page: 7,
                    page_count: 2,
                },
            ]
        );
        assert_eq!(alt.nonzero_page_count(), 5);
        assert_eq!(
            alt.serialized_byte_size(),
            SPARSE_BLOB_HEADER_LEN + 3 * 8 + 4 * PAGE_SIZE + tail_len
        );

        let mut streamed = SparsePageBuilder::new(total_len).unwrap();
        for chunk in alt_src.chunks(1013) {
            streamed.push_slice(chunk).unwrap();
        }
        assert_eq!(streamed.finish().unwrap(), alt);

        let mut fresh_alt = vec![0u8; total_len];
        alt.apply_to_fresh_zeroed(&mut fresh_alt).unwrap();
        assert_eq!(fresh_alt, alt_src);

        let mut window = vec![0xffu8; 9000];
        alt.read_exact_at(PAGE_SIZE - 17, &mut window).unwrap();
        assert_eq!(&window[..], &alt_src[PAGE_SIZE - 17..PAGE_SIZE - 17 + 9000]);

        let mut cursor = alt.cursor().unwrap();
        assert!(cursor.page_bytes(5).unwrap().is_some());
        assert!(cursor.page_bytes(2).is_err());

        let mut reused = vec![0xdeu8; total_len];
        alt.apply_overwriting(&mut reused).unwrap();
        assert_eq!(reused, alt_src);

        let mut zero_tail_src = alt_src.clone();
        zero_tail_src[8 * PAGE_SIZE..].fill(0);
        let zero_tail_blob = SparsePageBlob::from_slice(&zero_tail_src).unwrap();
        let mut reused_tail = vec![0xefu8; total_len];
        zero_tail_blob.apply_overwriting(&mut reused_tail).unwrap();
        assert_eq!(reused_tail, zero_tail_src);

        let page_a = {
            let mut p = vec![0u8; PAGE_SIZE];
            p[0] = 0xa1;
            p
        };
        let mut two_pages = page_a.clone();
        two_pages.extend_from_slice(&page_a);

        let malformed_cases = [
            SparsePageBlob::from_raw_parts_unchecked(
                4 * PAGE_SIZE,
                vec![SparsePageRun {
                    start_page: 0,
                    page_count: 0,
                }],
                vec![],
            ),
            SparsePageBlob::from_raw_parts_unchecked(
                6 * PAGE_SIZE,
                vec![
                    SparsePageRun {
                        start_page: 3,
                        page_count: 1,
                    },
                    SparsePageRun {
                        start_page: 1,
                        page_count: 1,
                    },
                ],
                two_pages.clone(),
            ),
            SparsePageBlob::from_raw_parts_unchecked(
                6 * PAGE_SIZE,
                vec![
                    SparsePageRun {
                        start_page: 1,
                        page_count: 2,
                    },
                    SparsePageRun {
                        start_page: 2,
                        page_count: 1,
                    },
                ],
                {
                    let mut v = two_pages.clone();
                    v.extend_from_slice(&page_a);
                    v
                },
            ),
            SparsePageBlob::from_raw_parts_unchecked(
                6 * PAGE_SIZE,
                vec![
                    SparsePageRun {
                        start_page: 1,
                        page_count: 1,
                    },
                    SparsePageRun {
                        start_page: 2,
                        page_count: 1,
                    },
                ],
                two_pages.clone(),
            ),
            SparsePageBlob::from_raw_parts_unchecked(
                4 * PAGE_SIZE,
                vec![SparsePageRun {
                    start_page: 1,
                    page_count: 1,
                }],
                vec![0u8; PAGE_SIZE],
            ),
            SparsePageBlob::from_raw_parts_unchecked(
                4 * PAGE_SIZE,
                vec![SparsePageRun {
                    start_page: 0,
                    page_count: 1,
                }],
                vec![1u8; PAGE_SIZE - 1],
            ),
            SparsePageBlob::from_raw_parts_unchecked(
                4 * PAGE_SIZE,
                vec![SparsePageRun {
                    start_page: 0,
                    page_count: 1,
                }],
                {
                    let mut v = page_a.clone();
                    v.push(9);
                    v
                },
            ),
            SparsePageBlob::from_raw_parts_unchecked(
                2 * PAGE_SIZE,
                vec![SparsePageRun {
                    start_page: 1,
                    page_count: 2,
                }],
                two_pages,
            ),
            SparsePageBlob::from_raw_parts_unchecked(
                4 * PAGE_SIZE,
                vec![SparsePageRun {
                    start_page: u32::MAX,
                    page_count: 2,
                }],
                page_a,
            ),
        ];

        for bad in &malformed_cases {
            assert!(matches!(
                bad.validate(),
                Err(HyperlightError::InvalidPausedMachine { .. })
            ));
            let mut sentinel = vec![0x5au8; bad.total_len()];
            assert!(matches!(
                bad.apply_to_fresh_zeroed(&mut sentinel),
                Err(HyperlightError::InvalidPausedMachine { .. })
            ));
            assert!(sentinel.iter().all(|&b| b == 0x5a));
            assert!(matches!(
                bad.apply_overwriting(&mut sentinel),
                Err(HyperlightError::InvalidPausedMachine { .. })
            ));
            assert!(sentinel.iter().all(|&b| b == 0x5a));
        }

        let mut wrong_len = vec![0x5au8; 4 * PAGE_SIZE];
        assert!(matches!(
            all_nz.apply_overwriting(&mut wrong_len),
            Err(HyperlightError::InvalidPausedMachine { .. })
        ));
        assert!(wrong_len.iter().all(|&b| b == 0x5a));

        let mut bad_magic = wire_nz.clone();
        bad_magic[0] ^= 0xff;
        assert!(SparsePageBlob::from_wire_bytes(&bad_magic).is_err());
        let mut bad_reserved = wire_nz.clone();
        bad_reserved[20] = 1;
        assert!(SparsePageBlob::from_wire_bytes(&bad_reserved).is_err());
        let mut huge_runs = wire_zero.clone();
        huge_runs[16..20].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(SparsePageBlob::from_wire_bytes(&huge_runs).is_err());

        let mut baseline_img = vec![0u8; 6 * PAGE_SIZE];
        baseline_img[0] = 0x7f;
        baseline_img[2 * PAGE_SIZE..3 * PAGE_SIZE].fill(0x42);
        baseline_img[3 * PAGE_SIZE..4 * PAGE_SIZE].fill(0x43);

        let mut live_img = baseline_img.clone();
        live_img[3 * PAGE_SIZE..4 * PAGE_SIZE].fill(0x00);
        live_img[5 * PAGE_SIZE] = 0x99;

        let sparse_img = SparsePageBlob::from_slice(&live_img).unwrap();
        verify_sparse_readonly_range(&sparse_img, &baseline_img, 0..2 * PAGE_SIZE).unwrap();

        let mut altered_ro = baseline_img.clone();
        altered_ro[PAGE_SIZE] = 1;
        assert!(verify_sparse_readonly_range(&sparse_img, &altered_ro, 0..2 * PAGE_SIZE).is_err());

        let mut sub_eager = vec![0u8; 4 * PAGE_SIZE];
        sparse_img
            .apply_range_to_fresh_zeroed(2 * PAGE_SIZE..6 * PAGE_SIZE, &mut sub_eager)
            .unwrap();
        assert_eq!(sub_eager, &live_img[2 * PAGE_SIZE..6 * PAGE_SIZE]);

        let mut cow_view = baseline_img[2 * PAGE_SIZE..6 * PAGE_SIZE].to_vec();
        let mut cow_dirty = vec![0u64; 1];
        let written_pages = apply_sparse_to_cow_segment(
            &sparse_img,
            2 * PAGE_SIZE,
            &baseline_img[2 * PAGE_SIZE..6 * PAGE_SIZE],
            &mut cow_dirty,
            |rel_off, src_page| {
                cow_view[rel_off..rel_off + PAGE_SIZE].copy_from_slice(src_page);
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(written_pages, 2);
        assert_eq!(cow_view, &live_img[2 * PAGE_SIZE..6 * PAGE_SIZE]);
        assert_eq!(dirty_page_indices(&cow_dirty, 6), vec![3, 5]);
    }

    #[cfg(not(miri))]
    proptest! {
        #[test]
        fn sparse_page_blob_proptest_canonical_coalescing_and_cow_equivalence(
            page_tags in prop::collection::vec((0u8..4, any::<u8>(), 0usize..PAGE_SIZE), 0..=10),
            tail_bytes in prop::collection::vec(any::<u8>(), 0..512),
            chunk_step in 1usize..9000,
        ) {
            let mut live = Vec::with_capacity(page_tags.len() * PAGE_SIZE + tail_bytes.len());
            let mut baseline = Vec::with_capacity(page_tags.len() * PAGE_SIZE);
            for &(kind, val, pos) in &page_tags {
                let mut lp = [0u8; PAGE_SIZE];
                let mut bp = [0u8; PAGE_SIZE];
                match kind {
                    0 => {} // both zero
                    1 => {
                        lp[pos] = val.max(1);
                    }
                    2 => {
                        bp[pos] = val.max(1); // baseline nonzero, live zeroed
                    }
                    _ => {
                        bp[pos] = val.max(1);
                        lp[pos] = val.max(1); // unchanged nonzero
                    }
                }
                live.extend_from_slice(&lp);
                baseline.extend_from_slice(&bp);
            }
            live.extend_from_slice(&tail_bytes);

            let blob = SparsePageBlob::from_slice(&live).unwrap();
            blob.validate().unwrap();
            for pair in blob.runs().windows(2) {
                prop_assert!(pair[0].start_page + pair[0].page_count < pair[1].start_page);
            }

            let mut builder = SparsePageBuilder::new(live.len()).unwrap();
            for chunk in live.chunks(chunk_step) {
                builder.push_slice(chunk).unwrap();
            }
            let streamed = builder.finish().unwrap();
            prop_assert_eq!(&streamed, &blob);
            prop_assert_eq!(streamed.sha256(), blob.sha256());
            prop_assert_eq!(blob.sha256(), blob.recompute_sha256_for_test());

            let wire = blob.to_wire_bytes().unwrap();
            prop_assert_eq!(&SparsePageBlob::from_wire_bytes(&wire).unwrap(), &blob);

            let mut fresh = vec![0u8; live.len()];
            blob.apply_to_fresh_zeroed(&mut fresh).unwrap();
            prop_assert_eq!(&fresh, &live);

            let mut reused = vec![0xa5u8; live.len()];
            blob.apply_overwriting(&mut reused).unwrap();
            prop_assert_eq!(&reused, &live);

            if !baseline.is_empty() && tail_bytes.is_empty() {
                let mut cow = baseline.clone();
                let mut dirty = vec![0u64; 1];
                apply_sparse_to_cow_segment(&blob, 0, &baseline, &mut dirty, |off, src| {
                    cow[off..off + PAGE_SIZE].copy_from_slice(src);
                    Ok(())
                })
                .unwrap();
                prop_assert_eq!(&cow, &live);
                let expected_dirty: Vec<usize> = (0..page_tags.len())
                    .filter(|&p| live[p * PAGE_SIZE..(p + 1) * PAGE_SIZE] != baseline[p * PAGE_SIZE..(p + 1) * PAGE_SIZE])
                    .collect();
                prop_assert_eq!(dirty_page_indices(&dirty, page_tags.len()), expected_dirty);
            }
        }
    }

    #[test]
    fn sparse_nonzero_gpa_ranges_tracks_coalesced_runs_and_omits_subpage_tail() {
        let mut raw = vec![0u8; 4 * PAGE_SIZE + 512];
        raw[PAGE_SIZE] = 1;
        raw[2 * PAGE_SIZE + 10] = 2;
        raw[3 * PAGE_SIZE + 5] = 4;
        raw[4 * PAGE_SIZE + 100] = 3;
        let blob = SparsePageBlob::from_slice(&raw).unwrap();
        let ranges: Vec<(u64, usize)> = blob.nonzero_gpa_ranges(0x1_0000_0000).collect();
        assert_eq!(
            ranges,
            vec![(0x1_0000_0000 + PAGE_SIZE as u64, 3 * PAGE_SIZE)]
        );
        assert!(blob.nonzero_gpa_ranges(0x1_0000_0001).next().is_none());
    }

    #[test]
    fn paused_v3_mshv_and_hvf_wire_roundtrip_and_invariant_validation() {
        let (layout, virtq, scratch) = sample_layout_and_virtq();
        let elf_sha256 = [0x22; 32];
        let image_blob = SparsePageBlob::from_slice(&vec![0x5a; 8192]).unwrap();
        let scratch_blob = SparsePageBlob::from_slice(&scratch).unwrap();
        let image_sha256 = image_blob.sha256();
        let scratch_sha256 = scratch_blob.sha256();
        let transport = [
            layout.get_g2h_queue_size(),
            layout.get_h2g_queue_size(),
            layout.get_g2h_pool_pages(),
            layout.get_h2g_pool_pages(),
            layout.get_g2h_buffer_size(),
            layout.get_h2g_buffer_size(),
        ];
        let scratch_base = hyperlight_common::layout::scratch_base_gpa(layout.get_scratch_size());
        let arena_gpa = scratch_base + layout.arena_scratch_offset() as u64;
        let xcomp_bv = [0x03, 0, 0, 0, 0, 0, 0, 0x80];

        let valid_mshv_vp = |id: u32, continuation: ContinuationTag| -> PausedMshvVcpuState {
            let mut lapic = vec![0u8; 1024];
            lapic[0x20..0x24].copy_from_slice(&(id << 24).to_le_bytes());
            lapic[0xf0..0xf4].copy_from_slice(&0x1ffu32.to_le_bytes());
            lapic[0x320..0x324].copy_from_slice(&(1u32 << 16).to_le_bytes());
            let mut xsave = vec![0u8; 4096];
            xsave[520..528].copy_from_slice(&xcomp_bv);
            let regs = match continuation {
                ContinuationTag::ClaimedWakeInstalled {
                    resume_rip,
                    resume_rsp,
                    argument,
                } => PausedGprs {
                    rip: resume_rip,
                    rsp: resume_rsp,
                    rdi: u64::from(id),
                    rsi: argument,
                    rflags: 2,
                    ..Default::default()
                },
                _ => PausedGprs {
                    rip: 0x4200,
                    rsp: 0x9000,
                    rflags: 2,
                    ..Default::default()
                },
            };
            PausedMshvVcpuState {
                id,
                online: true,
                continuation,
                guest_tsc_at_cut: 10_000_000 + u64::from(id),
                regs,
                sregs: PausedMshvSpecialRegs {
                    cs: PausedMshvSegmentReg {
                        selector: 0x8,
                        type_: 0xb,
                        present: 1,
                        dpl: 0,
                        s: 1,
                        l: 1,
                        g: 1,
                        limit: 0xffff_ffff,
                        ..Default::default()
                    },
                    ds: PausedMshvSegmentReg {
                        selector: 0x10,
                        present: 1,
                        limit: 0xffff_ffff,
                        ..Default::default()
                    },
                    es: PausedMshvSegmentReg {
                        selector: 0x10,
                        present: 1,
                        limit: 0xffff_ffff,
                        ..Default::default()
                    },
                    ss: PausedMshvSegmentReg {
                        selector: 0x10,
                        present: 1,
                        limit: 0xffff_ffff,
                        ..Default::default()
                    },
                    tr: PausedMshvSegmentReg {
                        selector: 0x18,
                        present: 1,
                        limit: 0x67,
                        ..Default::default()
                    },
                    gdt: PausedMshvTableReg {
                        base: 0x8000,
                        limit: 0x27,
                    },
                    idt: PausedMshvTableReg {
                        base: 0x8100,
                        limit: 0xfff,
                    },
                    cr0: X86_CR0_PE_PG,
                    cr3: 0x10_0000,
                    cr4: 0x50668,
                    cr8: 0,
                    efer: X86_EFER_LME_LMA,
                    apic_base: XAPIC_BASE_GPA | if id == 0 { 0x900 } else { 0x800 },
                    ..Default::default()
                },
                debug_regs: PausedDebugRegs {
                    db: [0; 4],
                    dr6: 0xffff_0ff0,
                    dr7: 0x400,
                    flags: 0,
                },
                xcrs: 1,
                xsave_bytes: xsave,
                lapic_bytes: lapic,
                events: PausedMshvVcpuEvents::default(),
                msrs: MSHV_STOPPED_MOVE_MSR_MANIFEST
                    .into_iter()
                    .map(|index| PausedMsrEntry {
                        index,
                        data: if index == 0xc000_0103 {
                            u64::from(id)
                        } else {
                            0
                        },
                    })
                    .collect(),
                tsc_adjust: 0,
                tsc_deadline: 0,
                cpuid: vec![
                    PausedCpuidEntry {
                        function: 0,
                        index: 0,
                        flags: 0,
                        eax: 0x16,
                        ebx: 0,
                        ecx: 0,
                        edx: 0,
                    },
                    PausedCpuidEntry {
                        function: 0x4000_0000,
                        index: 0,
                        flags: 0,
                        eax: 0x4000_0010,
                        ebx: 0,
                        ecx: 0,
                        edx: 0,
                    },
                    PausedCpuidEntry {
                        function: 0x4000_0010,
                        index: 0,
                        flags: 0,
                        eax: 2_400_000,
                        ebx: 0,
                        ecx: 0,
                        edx: 0,
                    },
                ],
            }
        };

        let seg_contains_x86 = |va: u64, writable: bool, executable: bool| match va {
            0x4000..0x5000 => !writable && executable,
            0x5000..0x6000 => !writable && !executable,
            0x8000..0xb000 => writable && !executable,
            _ => false,
        };

        let mshv_cfg = PausedMachineConfig {
            media_type: MT_PAUSED_MACHINE_CONFIG_V1.into(),
            image_media_type: MT_PAUSED_MACHINE_IMAGE_V1.into(),
            scratch_media_type: MT_PAUSED_MACHINE_SCRATCH_V1.into(),
            format_version: PAUSED_MACHINE_FORMAT_VERSION,
            guest_features: FEATURE_SMP,
            elf_sha256,
            image_sha256,
            scratch_sha256,
            initrd_gpa_and_sha256: None,
            scratch_size: layout.get_scratch_size(),
            transport,
            num_vcpus: 2,
            wakes: 0,
            next_cid: 2,
            dispatch: (0x4200, 0x9000),
            virtq: virtq.clone(),
            backend: PausedBackendState::MshvX86_64 {
                cpl0_syscall_entry: Some(0x4100),
                has_get_tsc_hz: true,
                tsc_khz: 2_400_000,
                xcomp_bv,
                guest_os_id_msr: (1u64 << 48) | 1,
                hypercall_msr: (scratch_base + 0x2000) | 1,
                reference_tsc_msr: 0,
                partition_ref_time_100ns: 1234,
                vcpus: vec![
                    valid_mshv_vp(
                        0,
                        ContinuationTag::CompletedBspHalt {
                            dispatch_rip: 0x4200,
                            dispatch_rsp: 0x9000,
                        },
                    ),
                    valid_mshv_vp(
                        1,
                        ContinuationTag::ClaimedWakeInstalled {
                            resume_rip: 0x4300,
                            resume_rsp: 0xa000,
                            argument: 0x5000,
                        },
                    ),
                ],
            },
        };
        mshv_cfg
            .validate_with_image(&layout, elf_sha256, true, None, seg_contains_x86)
            .unwrap();
        // Freestanding 64-bit `boot_long_mode` defaults (`gdt.limit = 0, idt.limit = 0, cs.selector = 0`) also validate.
        {
            let mut freestanding = mshv_cfg.clone();
            if let PausedBackendState::MshvX86_64 { vcpus, .. } = &mut freestanding.backend {
                for vp in vcpus {
                    vp.sregs.cs.selector = 0;
                    vp.sregs.ds.limit = 0;
                    vp.sregs.es.limit = 0;
                    vp.sregs.gdt = PausedMshvTableReg::default();
                    vp.sregs.idt = PausedMshvTableReg::default();
                    vp.xcrs = 0x7;
                }
            }
            freestanding
                .validate_with_image(&layout, elf_sha256, true, None, seg_contains_x86)
                .unwrap();
        }
        let mshv_json = serde_json::to_string(&mshv_cfg).unwrap();
        assert!(mshv_json.contains("\"kind\":\"mshv_x86_64\""));
        assert_eq!(
            serde_json::from_str::<PausedMachineConfig>(&mshv_json).unwrap(),
            mshv_cfg
        );
        // Reject unknown fields (`deny_unknown_fields`).
        let tampered_json = mshv_json.replacen(
            "\"kind\":\"mshv_x86_64\"",
            "\"kind\":\"mshv_x86_64\",\"extra\":1",
            1,
        );
        assert!(serde_json::from_str::<PausedMachineConfig>(&tampered_json).is_err());

        // Reject CPL0 without approval, bad `HV_X64_MSR_HYPERCALL` GPAs, mismatched `xcomp_bv`, and `MSR_TSC_AUX != id`.
        assert!(
            mshv_cfg
                .validate_with_image(&layout, elf_sha256, false, None, seg_contains_x86)
                .is_err()
        );
        for bad_hc in [
            scratch_base + 0x2000,       // missing enable bit 0
            (scratch_base + 0x2004) | 1, // reserved bit in [11:2]
            arena_gpa | 1,               // overlaps TransportArena
            0x8000 | 1,                  // outside user scratch
        ] {
            let mut bad = mshv_cfg.clone();
            if let PausedBackendState::MshvX86_64 { hypercall_msr, .. } = &mut bad.backend {
                *hypercall_msr = bad_hc;
            }
            assert!(
                bad.validate_with_image(&layout, elf_sha256, true, None, seg_contains_x86)
                    .is_err(),
                "expected hypercall_msr={bad_hc:#x} to be rejected"
            );
        }
        let mut hc_without_os_id = mshv_cfg.clone();
        if let PausedBackendState::MshvX86_64 {
            guest_os_id_msr, ..
        } = &mut hc_without_os_id.backend
        {
            *guest_os_id_msr = 0;
        }
        assert!(
            hc_without_os_id
                .validate_with_image(&layout, elf_sha256, true, None, seg_contains_x86)
                .is_err()
        );
        let mut bad_xcomp = mshv_cfg.clone();
        if let PausedBackendState::MshvX86_64 { vcpus, .. } = &mut bad_xcomp.backend {
            vcpus[1].xsave_bytes[520] ^= 0x1;
        }
        assert!(
            bad_xcomp
                .validate_with_image(&layout, elf_sha256, true, None, seg_contains_x86)
                .is_err()
        );
        let mut bad_aux = mshv_cfg.clone();
        if let PausedBackendState::MshvX86_64 { vcpus, .. } = &mut bad_aux.backend {
            vcpus[1].msrs[0].data = 0;
        }
        assert!(
            bad_aux
                .validate_with_image(&layout, elf_sha256, true, None, seg_contains_x86)
                .is_err()
        );

        // HVF AArch64 v3 validation: `< (1 << 48)` 4-byte-aligned VAs, `ap_percpu_base`,
        // `ClaimedWakeInstalled` (`0x3c5`), PAC key requirement, and debug/SError/FIQ checks.
        let high_va_base = 1u64 << 47; // Valid in AArch64 TTBR0 (< 1 << 48), invalid in x86-64!
        let seg_contains_arm = |va: u64, writable: bool, executable: bool| match va {
            v if (high_va_base + 0x4000..high_va_base + 0x6000).contains(&v) => {
                !writable && (!executable || true)
            }
            v if (high_va_base + 0x8000..high_va_base + 0xc000).contains(&v) => !executable,
            _ => false,
        };
        let valid_hvf_vcpu =
            |id: u32, continuation: ContinuationTag, percpu: Option<u64>| -> PausedHvfVcpuState {
                let mut x = [0u64; 31];
                let (pc, sp_el0, sp_el1, tpidr_el1, cpsr) = match continuation {
                    ContinuationTag::ClaimedWakeInstalled {
                        resume_rip,
                        resume_rsp,
                        argument,
                    } => {
                        x[0] = u64::from(id);
                        x[1] = argument;
                        (
                            resume_rip,
                            resume_rsp,
                            resume_rsp,
                            percpu.unwrap_or(0),
                            HVF_PSTATE_EL1H_MASKED,
                        )
                    }
                    _ => (
                        high_va_base + 0x4200,
                        high_va_base + 0x8800,
                        high_va_base + 0x9000,
                        percpu.unwrap_or(0),
                        HVF_PSTATE_EL1H_MASKED,
                    ),
                };
                PausedHvfVcpuState {
                    id,
                    online: true,
                    continuation,
                    ap_percpu_base: percpu,
                    x,
                    pc,
                    cpsr,
                    simd_q: [[0; 2]; 32],
                    fpsr: 0,
                    fpcr: 0,
                    sys_regs: PausedHvfSysRegs {
                        ttbr0_el1: 0x10_0000,
                        sctlr_el1: 0x30d0_0801,
                        cpacr_el1: 3 << 20,
                        vbar_el1: high_va_base + 0x4800,
                        sp_el0,
                        sp_el1,
                        tpidr_el1,
                        tpidrro_el0: u64::from(id),
                        cntv_ctl_el0: 0b10,
                        ..Default::default()
                    },
                    pac_keys: None,
                    vtimer_masked: true,
                    fiq_pending: false,
                    serror_pending: false,
                }
            };

        let hvf_cfg = PausedMachineConfig {
            media_type: MT_PAUSED_MACHINE_CONFIG_V1.into(),
            image_media_type: MT_PAUSED_MACHINE_IMAGE_V1.into(),
            scratch_media_type: MT_PAUSED_MACHINE_SCRATCH_V1.into(),
            format_version: PAUSED_MACHINE_FORMAT_VERSION,
            guest_features: FEATURE_SMP,
            elf_sha256,
            image_sha256,
            scratch_sha256,
            initrd_gpa_and_sha256: None,
            scratch_size: layout.get_scratch_size(),
            transport,
            num_vcpus: 2,
            wakes: 0,
            next_cid: 2,
            dispatch: (high_va_base + 0x4200, high_va_base + 0x9000),
            virtq,
            backend: PausedBackendState::HvfAarch64 {
                cntfrq_hz: 24_000_000,
                cntvct_at_cut: 98_765_432,
                midr_el1: 0x610f_0000,
                id_aa64pfr0_el1: 0x11,
                id_aa64pfr1_el1: 0,
                id_aa64isar0_el1: 0,
                id_aa64isar1_el1: 0,
                id_aa64mmfr0_el1: 0,
                id_aa64mmfr1_el1: 0,
                id_aa64mmfr2_el1: 0,
                vcpus: vec![
                    valid_hvf_vcpu(
                        0,
                        ContinuationTag::CompletedBspHalt {
                            dispatch_rip: high_va_base + 0x4200,
                            dispatch_rsp: high_va_base + 0x9000,
                        },
                        None,
                    ),
                    valid_hvf_vcpu(
                        1,
                        ContinuationTag::ClaimedWakeInstalled {
                            resume_rip: high_va_base + 0x4300,
                            resume_rsp: high_va_base + 0xa000,
                            argument: high_va_base + 0x8200,
                        },
                        Some(high_va_base + 0x8400),
                    ),
                ],
            },
        };
        hvf_cfg
            .validate_with_image(&layout, elf_sha256, true, None, seg_contains_arm)
            .unwrap();
        let hvf_json = serde_json::to_string(&hvf_cfg).unwrap();
        assert!(hvf_json.contains("\"kind\":\"hvf_aarch64\""));
        assert_eq!(
            serde_json::from_str::<PausedMachineConfig>(&hvf_json).unwrap(),
            hvf_cfg
        );

        let paused_hvf = PausedMachine::new(PausedMachineInner {
            config: hvf_cfg.clone(),
            host_functions: HostFunctionDetails::default(),
            image: image_blob,
            scratch: scratch_blob,
            continuations: vec![
                FrozenContinuation::CompletedBspHalt,
                FrozenContinuation::ClaimedWakeInstalled,
            ],
        })
        .unwrap();
        assert_eq!(
            paused_hvf.backend_kind(),
            Some(PausedBackendKind::HvfAarch64)
        );

        let mut misaligned_pc = hvf_cfg.clone();
        misaligned_pc.dispatch.0 += 2;
        assert!(
            misaligned_pc
                .validate_with_image(&layout, elf_sha256, true, None, seg_contains_arm)
                .is_err()
        );

        let mut pac_missing_keys = hvf_cfg.clone();
        if let PausedBackendState::HvfAarch64 { vcpus, .. } = &mut pac_missing_keys.backend {
            vcpus[0].sys_regs.sctlr_el1 |= 1 << 31;
        }
        assert!(
            pac_missing_keys
                .validate_with_image(&layout, elf_sha256, true, None, seg_contains_arm)
                .is_err()
        );
        if let PausedBackendState::HvfAarch64 { vcpus, .. } = &mut pac_missing_keys.backend {
            vcpus[0].pac_keys = Some(PausedHvfPacKeys {
                apia_lo: 1,
                apia_hi: 2,
                ..Default::default()
            });
        }
        pac_missing_keys
            .validate_with_image(&layout, elf_sha256, true, None, seg_contains_arm)
            .unwrap();

        let mut mdscr_dbg = hvf_cfg.clone();
        if let PausedBackendState::HvfAarch64 { vcpus, .. } = &mut mdscr_dbg.backend {
            vcpus[1].sys_regs.mdscr_el1 = 1 << 15;
        }
        assert!(
            mdscr_dbg
                .validate_with_image(&layout, elf_sha256, true, None, seg_contains_arm)
                .is_err()
        );

        let mut serror_set = hvf_cfg;
        if let PausedBackendState::HvfAarch64 { vcpus, .. } = &mut serror_set.backend {
            vcpus[0].serror_pending = true;
        }
        assert!(
            serror_set
                .validate_with_image(&layout, elf_sha256, true, None, seg_contains_arm)
                .is_err()
        );
    }

    #[cfg(not(miri))]
    #[test]
    fn sparse_page_blob_256mib_unpopulated_skip_and_boundary_equivalence() {
        const SIZE_256_MIB: usize = 256 << 20;
        let mut mem = ExclusiveSharedMemory::new(SIZE_256_MIB).unwrap();
        {
            let slice = mem.as_mut_slice();
            // First byte of page 0.
            slice[0] = 0x11;
            // Page 4: write non-zero then overwrite back to zero (populated all-zero page).
            // SAFETY: `slice` exclusively borrows the initialized 256 MiB mapping and index is in bounds.
            unsafe {
                std::ptr::write_volatile(&raw mut slice[4 * PAGE_SIZE + 2048], 0x99);
                std::ptr::write_volatile(&raw mut slice[4 * PAGE_SIZE + 2048], 0x00);
            }
            // Straddle 4096-entry chunk boundary (`4095..=4096`).
            slice[4095 * PAGE_SIZE + PAGE_SIZE - 1] = 0x33;
            slice[4096 * PAGE_SIZE] = 0x44;
            // Straddle 16,384-entry (`64 MiB` on 16 KiB hosts) boundary (`16383..=16384`).
            slice[16383 * PAGE_SIZE + 7] = 0x55;
            slice[16384 * PAGE_SIZE + 8] = 0x66;
            // High scratch page at 200 MiB (`page 51200`).
            slice[51200 * PAGE_SIZE + 0x138] = 0x77;
            // Final byte of the 256 MiB mapping (`page 65535`).
            slice[SIZE_256_MIB - 1] = 0x88;
        }

        let slice: &[u8] = mem.as_mut_slice();
        let fast = SparsePageBlob::from_host_aligned_slice(slice).unwrap();

        // Verify untouched midpoint (`128 MiB`) remained uninstantiated after `from_host_aligned_slice`.
        #[cfg(all(target_os = "macos", not(loom)))]
        {
            let host_page = page_size::get();
            let mid_off = (128usize << 20) & !(host_page - 1);
            let mut status: libc::c_char = 1;
            // SAFETY: `slice.as_ptr().add(mid_off)` is `host_page`-aligned and `status` holds 1 byte.
            let rc = unsafe {
                libc::mincore(
                    slice.as_ptr().add(mid_off).cast::<libc::c_void>(),
                    host_page,
                    &raw mut status,
                )
            };
            assert_eq!(rc, 0);
            assert_eq!(
                (status as u8) & 0x7f,
                0,
                "untouched 128 MiB host page must stay uninstantiated after from_host_aligned_slice"
            );
        }
        #[cfg(all(target_os = "linux", not(loom)))]
        if let Ok(pm) = std::fs::File::open("/proc/self/pagemap") {
            use std::os::unix::fs::FileExt;
            let host_page = page_size::get();
            let mid_addr = (slice.as_ptr() as usize) + (128usize << 20);
            let vpn = mid_addr / host_page;
            let mut raw = [0u8; 8];
            if pm.read_exact_at(&mut raw, (vpn as u64) * 8).is_ok() {
                let entry = u64::from_ne_bytes(raw);
                assert_eq!(
                    entry & ((1u64 << 63) | (1u64 << 62)),
                    0,
                    "untouched 128 MiB host page must stay unpopulated after from_host_aligned_slice"
                );
            }
        }

        // Unaligned pointer and non-host-page-multiple length safely fall back to `from_slice`.
        let unaligned_ptr_fast =
            SparsePageBlob::from_host_aligned_slice(&slice[1..8 * PAGE_SIZE + 1]).unwrap();
        let unaligned_ptr_ref = SparsePageBlob::from_slice(&slice[1..8 * PAGE_SIZE + 1]).unwrap();
        assert_eq!(unaligned_ptr_fast, unaligned_ptr_ref);
        let odd_len_fast =
            SparsePageBlob::from_host_aligned_slice(&slice[..3 * PAGE_SIZE + 19]).unwrap();
        let odd_len_ref = SparsePageBlob::from_slice(&slice[..3 * PAGE_SIZE + 19]).unwrap();
        assert_eq!(odd_len_fast, odd_len_ref);

        // Now compare full 256 MiB `from_host_aligned_slice` against `from_slice`.
        let slow = SparsePageBlob::from_slice(slice).unwrap();
        assert_eq!(fast.nonzero_page_count(), 7);
        assert_eq!(
            fast.runs(),
            &[
                SparsePageRun {
                    start_page: 0,
                    page_count: 1,
                },
                SparsePageRun {
                    start_page: 4095,
                    page_count: 2,
                },
                SparsePageRun {
                    start_page: 16383,
                    page_count: 2,
                },
                SparsePageRun {
                    start_page: 51200,
                    page_count: 1,
                },
                SparsePageRun {
                    start_page: 65535,
                    page_count: 1,
                },
            ]
        );
        assert_eq!(fast, slow);
        assert_eq!(fast.sha256(), slow.sha256());
        assert_eq!(fast.sha256(), fast.recompute_sha256_for_test());
        assert_eq!(fast.to_wire_bytes().unwrap(), slow.to_wire_bytes().unwrap());
    }

    #[cfg(not(miri))]
    proptest! {
        #[test]
        fn sparse_page_blob_proptest_host_aligned_residency_equivalence(
            host_blocks in 1usize..=20,
            ops in prop::collection::vec((0u8..4, 1u8..=255, 0usize..PAGE_SIZE), 1..=80),
        ) {
            let unit = page_size::get().max(PAGE_SIZE);
            let total_len = host_blocks * unit;
            let total_guest_pages = total_len / PAGE_SIZE;
            let mut mem = ExclusiveSharedMemory::new(total_len).unwrap();
            {
                let slice = mem.as_mut_slice();
                for (idx, &(kind, val, pos)) in ops.iter().enumerate() {
                    let page = idx % total_guest_pages;
                    let off = page * PAGE_SIZE + pos;
                    match kind {
                        0 | 1 => {} // Leave untouched (uninstantiated if whole host page untouched).
                        2 => {
                            // Touch then zero out (instantiated all-zero page).
                            // SAFETY: `slice` exclusively borrows `mem` and `off < slice.len()`.
                            unsafe {
                                std::ptr::write_volatile(&raw mut slice[off], val);
                                std::ptr::write_volatile(&raw mut slice[off], 0);
                            }
                        }
                        _ => {
                            slice[off] = val;
                        }
                    }
                }
            }
            let slice: &[u8] = mem.as_mut_slice();
            let fast = SparsePageBlob::from_host_aligned_slice(slice).unwrap();
            let slow = SparsePageBlob::from_slice(slice).unwrap();
            prop_assert_eq!(&fast, &slow);
            prop_assert_eq!(fast.runs(), slow.runs());
            prop_assert_eq!(fast.nonzero_bytes_for_test(), slow.nonzero_bytes_for_test());
            prop_assert_eq!(fast.sha256(), slow.sha256());
            prop_assert_eq!(fast.sha256(), fast.recompute_sha256_for_test());
        }
    }
}
