// SPDX-License-Identifier: Apache-2.0
// Copyright 2025 The Hyperlight Authors.

use core::convert::TryFrom;

use anyhow::{Error, anyhow};

/// Exception codes for the x86 architecture.
/// These are helpful to identify the type of exception that occurred
/// together with OutBAction::Abort.
#[repr(u8)]
#[derive(Debug, Clone, Copy)]
pub enum Exception {
    DivideByZero = 0,
    Debug = 1,
    NonMaskableInterrupt = 2,
    Breakpoint = 3,
    Overflow = 4,
    BoundRangeExceeded = 5,
    InvalidOpcode = 6,
    DeviceNotAvailable = 7,
    DoubleFault = 8,
    CoprocessorSegmentOverrun = 9,
    InvalidTSS = 10,
    SegmentNotPresent = 11,
    StackSegmentFault = 12,
    GeneralProtectionFault = 13,
    PageFault = 14,
    Reserved = 15,
    X87FloatingPointException = 16,
    AlignmentCheck = 17,
    MachineCheck = 18,
    SIMDFloatingPointException = 19,
    VirtualizationException = 20,
    SecurityException = 30,
    NoException = 0xFF,
}

impl TryFrom<u8> for Exception {
    type Error = Error;

    fn try_from(value: u8) -> Result<Self, Self::Error> {
        use Exception::*;
        let exception = match value {
            0 => DivideByZero,
            1 => Debug,
            2 => NonMaskableInterrupt,
            3 => Breakpoint,
            4 => Overflow,
            5 => BoundRangeExceeded,
            6 => InvalidOpcode,
            7 => DeviceNotAvailable,
            8 => DoubleFault,
            9 => CoprocessorSegmentOverrun,
            10 => InvalidTSS,
            11 => SegmentNotPresent,
            12 => StackSegmentFault,
            13 => GeneralProtectionFault,
            14 => PageFault,
            15 => Reserved,
            16 => X87FloatingPointException,
            17 => AlignmentCheck,
            18 => MachineCheck,
            19 => SIMDFloatingPointException,
            20 => VirtualizationException,
            30 => SecurityException,
            0xFF => NoException,
            _ => return Err(anyhow!("Unknown exception code: {:#x}", value)),
        };

        Ok(exception)
    }
}

/// Supported actions when issuing an OUTB actions by Hyperlight.
/// These are handled by the sandbox-level outb dispatcher.
/// - Abort: aborts the execution of the guest,
/// - DebugPrint: prints a message to the host
/// - TraceBatch: reports a batch of spans and events from the guest
/// - TraceMemoryAlloc: records memory allocation events
/// - TraceMemoryFree: records memory deallocation events
/// - VirtqNotify: reports newly available virtqueue work
pub enum OutBAction {
    Abort = 102,
    DebugPrint = 103,
    #[cfg(feature = "trace_guest")]
    TraceBatch = 104,
    #[cfg(feature = "mem_profile")]
    TraceMemoryAlloc = 105,
    #[cfg(feature = "mem_profile")]
    TraceMemoryFree = 106,
    VirtqNotify = 109,
}

/// IO-port actions intercepted at the hypervisor level (in `run_vcpu`)
/// before they ever reach the sandbox outb handler.  These are split
/// from [`OutBAction`] so the outb handler does not need unreachable
/// match arms for ports it can never see.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VmAction {
    /// IO port for PV timer configuration. The guest writes a 32-bit
    /// LE value representing the desired timer period in microseconds.
    /// A value of 0 disables the timer.
    PvTimerConfig = 107,
    /// IO port the guest writes to signal "I'm done" to the host.
    /// This replaces the `hlt` instruction for halt signaling so that
    /// KVM's in-kernel LAPIC (which absorbs HLT exits) does not interfere
    /// with hyperlight's halt-based guest-host protocol.
    Halt = 108,
    /// SMP only. vCPU 0 writes the 32-bit target CPU index to start an
    /// offline application processor. Port 109 is [`OutBAction::VirtqNotify`].
    /// Reserved: no backend handles it, so the sandbox rejects it as an
    /// invalid port until multi-vCPU execution exists.
    StartVcpu = 110,
    /// SMP only. The guest writes `(vector << 16) | target` to send an
    /// inter-processor interrupt; target `0xFFFF` selects the mask in the
    /// caller's control block. Reserved, as above.
    SendIpi = 111,
    /// SMP only. An application processor writes flags (0 = normal) to park
    /// until kicked or its deadline expires. Reserved, as above.
    ParkVcpu = 112,
}

impl VmAction {
    /// Whether the action exists only for guests with more than one vCPU.
    pub const fn is_smp_only(&self) -> bool {
        matches!(
            self,
            VmAction::StartVcpu | VmAction::SendIpi | VmAction::ParkVcpu
        )
    }
}

impl TryFrom<u16> for OutBAction {
    type Error = anyhow::Error;
    fn try_from(val: u16) -> anyhow::Result<Self> {
        match val {
            102 => Ok(OutBAction::Abort),
            103 => Ok(OutBAction::DebugPrint),
            #[cfg(feature = "trace_guest")]
            104 => Ok(OutBAction::TraceBatch),
            #[cfg(feature = "mem_profile")]
            105 => Ok(OutBAction::TraceMemoryAlloc),
            #[cfg(feature = "mem_profile")]
            106 => Ok(OutBAction::TraceMemoryFree),
            109 => Ok(OutBAction::VirtqNotify),
            _ => Err(anyhow::anyhow!("Invalid OutBAction value: {}", val)),
        }
    }
}

impl TryFrom<u16> for VmAction {
    type Error = anyhow::Error;
    fn try_from(val: u16) -> anyhow::Result<Self> {
        match val {
            107 => Ok(VmAction::PvTimerConfig),
            108 => Ok(VmAction::Halt),
            110 => Ok(VmAction::StartVcpu),
            111 => Ok(VmAction::SendIpi),
            112 => Ok(VmAction::ParkVcpu),
            _ => Err(anyhow::anyhow!("Invalid VmAction value: {}", val)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{OutBAction, VmAction};

    #[test]
    fn rejects_legacy_stack_actions() {
        assert!(OutBAction::try_from(99).is_err());
        assert!(OutBAction::try_from(101).is_err());
    }

    #[test]
    fn smp_vm_actions_do_not_collide() {
        for (port, action) in [
            (110, VmAction::StartVcpu),
            (111, VmAction::SendIpi),
            (112, VmAction::ParkVcpu),
        ] {
            assert_eq!(action as u16, port);
            assert!(action.is_smp_only());
            assert!(OutBAction::try_from(port).is_err());
            assert!(matches!(VmAction::try_from(port), Ok(a) if a as u16 == port));
        }
        // In-kernel PIC, PIT and speaker ports, which never exit to the host.
        for port in [0x20, 0x21, 0xA0, 0xA1, 0x40, 0x41, 0x42, 0x43, 0x61] {
            assert!(VmAction::try_from(port).is_err());
        }
        assert!(!VmAction::Halt.is_smp_only());
        assert!(!VmAction::PvTimerConfig.is_smp_only());
        assert!(VmAction::try_from(109).is_err());
        assert!(VmAction::try_from(113).is_err());
    }
}
