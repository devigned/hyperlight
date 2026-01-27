/*
Copyright 2025  The Hyperlight Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
*/

//! aarch64-specific register definitions for use with Apple Hypervisor.framework.

#[cfg(hvf)]
use applevisor::{Reg, SysReg, Vcpu};

/// General-purpose registers for aarch64.
/// Contains X0-X30, SP, PC, and PSTATE (CPSR).
#[derive(Debug, Default, Copy, Clone, PartialEq)]
pub(crate) struct Aarch64Registers {
    /// General-purpose registers X0-X30
    pub x: [u64; 31],
    /// Stack pointer (SP_EL0 or SP_ELx depending on context)
    pub sp: u64,
    /// Program counter
    pub pc: u64,
    /// Processor state (CPSR/PSTATE)
    pub pstate: u64,
}

impl Aarch64Registers {
    /// Create a new Aarch64Registers with default values.
    pub fn new() -> Self {
        Self::default()
    }

    /// Get the value of a general-purpose register by index (0-30).
    pub fn get_x(&self, index: usize) -> Option<u64> {
        self.x.get(index).copied()
    }

    /// Set the value of a general-purpose register by index (0-30).
    pub fn set_x(&mut self, index: usize, value: u64) -> bool {
        if index < 31 {
            self.x[index] = value;
            true
        } else {
            false
        }
    }
}

#[cfg(hvf)]
impl Aarch64Registers {
    /// Load registers from a vCPU.
    pub fn from_vcpu(vcpu: &Vcpu) -> crate::Result<Self> {
        let mut regs = Self::default();

        // Load X0-X30
        for i in 0..31 {
            let reg = match i {
                0 => Reg::X0,
                1 => Reg::X1,
                2 => Reg::X2,
                3 => Reg::X3,
                4 => Reg::X4,
                5 => Reg::X5,
                6 => Reg::X6,
                7 => Reg::X7,
                8 => Reg::X8,
                9 => Reg::X9,
                10 => Reg::X10,
                11 => Reg::X11,
                12 => Reg::X12,
                13 => Reg::X13,
                14 => Reg::X14,
                15 => Reg::X15,
                16 => Reg::X16,
                17 => Reg::X17,
                18 => Reg::X18,
                19 => Reg::X19,
                20 => Reg::X20,
                21 => Reg::X21,
                22 => Reg::X22,
                23 => Reg::X23,
                24 => Reg::X24,
                25 => Reg::X25,
                26 => Reg::X26,
                27 => Reg::X27,
                28 => Reg::X28,
                29 => Reg::X29,
                30 => Reg::X30,
                _ => unreachable!(),
            };
            regs.x[i] = vcpu.get_reg(reg).map_err(|e| crate::new_error!("Failed to get X{}: {:?}", i, e))?;
        }

        // Stack pointer is accessed via system register SP_EL0
        regs.sp = vcpu.get_sys_reg(SysReg::SP_EL0).map_err(|e| crate::new_error!("Failed to get SP: {:?}", e))?;
        regs.pc = vcpu.get_reg(Reg::PC).map_err(|e| crate::new_error!("Failed to get PC: {:?}", e))?;
        regs.pstate = vcpu.get_reg(Reg::CPSR).map_err(|e| crate::new_error!("Failed to get PSTATE: {:?}", e))?;

        Ok(regs)
    }

    /// Store registers to a vCPU.
    pub fn to_vcpu(&self, vcpu: &Vcpu) -> crate::Result<()> {
        // Set X0-X30
        for i in 0..31 {
            let reg = match i {
                0 => Reg::X0,
                1 => Reg::X1,
                2 => Reg::X2,
                3 => Reg::X3,
                4 => Reg::X4,
                5 => Reg::X5,
                6 => Reg::X6,
                7 => Reg::X7,
                8 => Reg::X8,
                9 => Reg::X9,
                10 => Reg::X10,
                11 => Reg::X11,
                12 => Reg::X12,
                13 => Reg::X13,
                14 => Reg::X14,
                15 => Reg::X15,
                16 => Reg::X16,
                17 => Reg::X17,
                18 => Reg::X18,
                19 => Reg::X19,
                20 => Reg::X20,
                21 => Reg::X21,
                22 => Reg::X22,
                23 => Reg::X23,
                24 => Reg::X24,
                25 => Reg::X25,
                26 => Reg::X26,
                27 => Reg::X27,
                28 => Reg::X28,
                29 => Reg::X29,
                30 => Reg::X30,
                _ => unreachable!(),
            };
            vcpu.set_reg(reg, self.x[i]).map_err(|e| crate::new_error!("Failed to set X{}: {:?}", i, e))?;
        }

        // Stack pointer is accessed via system register SP_EL0
        vcpu.set_sys_reg(SysReg::SP_EL0, self.sp).map_err(|e| crate::new_error!("Failed to set SP: {:?}", e))?;
        vcpu.set_reg(Reg::PC, self.pc).map_err(|e| crate::new_error!("Failed to set PC: {:?}", e))?;
        vcpu.set_reg(Reg::CPSR, self.pstate).map_err(|e| crate::new_error!("Failed to set PSTATE: {:?}", e))?;

        Ok(())
    }
}

/// System registers for aarch64.
/// Contains control registers needed for VM setup.
#[derive(Debug, Default, Copy, Clone, PartialEq)]
pub(crate) struct Aarch64SystemRegisters {
    /// Translation Table Base Register 0 (page table base for EL0/EL1)
    pub ttbr0_el1: u64,
    /// Translation Table Base Register 1
    pub ttbr1_el1: u64,
    /// Translation Control Register
    pub tcr_el1: u64,
    /// Memory Attribute Indirection Register
    pub mair_el1: u64,
    /// System Control Register
    pub sctlr_el1: u64,
    /// Vector Base Address Register
    pub vbar_el1: u64,
    /// Saved Program Status Register
    pub spsr_el1: u64,
    /// Exception Link Register
    pub elr_el1: u64,
    /// Exception Syndrome Register (read-only, for diagnostics)
    pub esr_el1: u64,
    /// Fault Address Register (read-only, for diagnostics)
    pub far_el1: u64,
}

impl Aarch64SystemRegisters {
    /// Create system registers with standard 64-bit defaults for Hyperlight guests.
    ///
    /// # Arguments
    /// * `page_table_addr` - Physical address of the translation table (level 0)
    /// * `vbar` - Vector base address for exception handling
    #[cfg(all(feature = "init-paging", not(hvf)))]
    pub fn standard_defaults(page_table_addr: u64, vbar: u64) -> Self {
        // MAIR_EL1: Memory Attribute Indirection Register
        // Attr0 = 0xFF: Normal memory, Inner/Outer Write-Back Non-transient
        // Attr1 = 0x00: Device-nGnRnE memory
        // Attr2 = 0x44: Normal memory, Inner/Outer Non-Cacheable
        let mair_el1: u64 = 0x00_00_00_00_44_00_FF_FF;

        // TCR_EL1: Translation Control Register
        // T0SZ = 16 (48-bit VA space)
        // IRGN0 = 0b01 (Normal, Inner Write-Back)
        // ORGN0 = 0b01 (Normal, Outer Write-Back)
        // SH0 = 0b11 (Inner Shareable)
        // TG0 = 0b00 (4KB granule)
        // IPS = 0b101 (48-bit PA, depends on CPU support)
        let tcr_el1: u64 = (16 << 0)   // T0SZ
            | (0b01 << 8)              // IRGN0
            | (0b01 << 10)             // ORGN0
            | (0b11 << 12)             // SH0
            | (0b00 << 14)             // TG0 (4KB)
            | (0b101 << 32);           // IPS (48-bit)

        // SCTLR_EL1: System Control Register
        // M = 1 (MMU enable)
        // A = 0 (Alignment check disabled)
        // C = 1 (Data cache enable)
        // I = 1 (Instruction cache enable)
        // WXN = 0 (Write permission does not imply XN)
        let sctlr_el1: u64 = (1 << 0)  // M - MMU enable
            | (1 << 2)                 // C - Data cache enable
            | (1 << 12);               // I - Instruction cache enable

        Self {
            ttbr0_el1: page_table_addr,
            ttbr1_el1: 0,
            tcr_el1,
            mair_el1,
            sctlr_el1,
            vbar_el1: vbar,
            spsr_el1: 0,
            elr_el1: 0,
            esr_el1: 0,
            far_el1: 0,
        }
    }

    /// Create system registers for bare-metal execution without MMU.
    /// This is used on HVF where stage 2 translation provides address mapping,
    /// and also when init-paging feature is disabled.
    #[cfg(any(hvf, not(feature = "init-paging")))]
    pub fn standard_defaults(_page_table_addr: u64, _vbar: u64) -> Self {
        // SCTLR_EL1: System Control Register
        // M = 0 (MMU disabled - rely on stage 2 translation)
        // A = 0 (Alignment check disabled)
        // C = 0 (Data cache disabled for now)
        // I = 0 (Instruction cache disabled for now)
        let sctlr_el1: u64 = 0;

        Self {
            ttbr0_el1: 0,
            ttbr1_el1: 0,
            tcr_el1: 0,
            mair_el1: 0,
            sctlr_el1,
            vbar_el1: 0,
            spsr_el1: 0,
            elr_el1: 0,
            esr_el1: 0,
            far_el1: 0,
        }
    }
}

#[cfg(hvf)]
impl Aarch64SystemRegisters {
    /// Load system registers from a vCPU.
    pub fn from_vcpu(vcpu: &Vcpu) -> crate::Result<Self> {
        Ok(Self {
            ttbr0_el1: vcpu.get_sys_reg(SysReg::TTBR0_EL1).map_err(|e| crate::new_error!("Failed to get TTBR0_EL1: {:?}", e))?,
            ttbr1_el1: vcpu.get_sys_reg(SysReg::TTBR1_EL1).map_err(|e| crate::new_error!("Failed to get TTBR1_EL1: {:?}", e))?,
            tcr_el1: vcpu.get_sys_reg(SysReg::TCR_EL1).map_err(|e| crate::new_error!("Failed to get TCR_EL1: {:?}", e))?,
            mair_el1: vcpu.get_sys_reg(SysReg::MAIR_EL1).map_err(|e| crate::new_error!("Failed to get MAIR_EL1: {:?}", e))?,
            sctlr_el1: vcpu.get_sys_reg(SysReg::SCTLR_EL1).map_err(|e| crate::new_error!("Failed to get SCTLR_EL1: {:?}", e))?,
            vbar_el1: vcpu.get_sys_reg(SysReg::VBAR_EL1).map_err(|e| crate::new_error!("Failed to get VBAR_EL1: {:?}", e))?,
            spsr_el1: vcpu.get_sys_reg(SysReg::SPSR_EL1).map_err(|e| crate::new_error!("Failed to get SPSR_EL1: {:?}", e))?,
            elr_el1: vcpu.get_sys_reg(SysReg::ELR_EL1).map_err(|e| crate::new_error!("Failed to get ELR_EL1: {:?}", e))?,
            esr_el1: vcpu.get_sys_reg(SysReg::ESR_EL1).map_err(|e| crate::new_error!("Failed to get ESR_EL1: {:?}", e))?,
            far_el1: vcpu.get_sys_reg(SysReg::FAR_EL1).map_err(|e| crate::new_error!("Failed to get FAR_EL1: {:?}", e))?,
        })
    }

    /// Store system registers to a vCPU.
    pub fn to_vcpu(&self, vcpu: &Vcpu) -> crate::Result<()> {
        vcpu.set_sys_reg(SysReg::TTBR0_EL1, self.ttbr0_el1).map_err(|e| crate::new_error!("Failed to set TTBR0_EL1: {:?}", e))?;
        vcpu.set_sys_reg(SysReg::TTBR1_EL1, self.ttbr1_el1).map_err(|e| crate::new_error!("Failed to set TTBR1_EL1: {:?}", e))?;
        vcpu.set_sys_reg(SysReg::TCR_EL1, self.tcr_el1).map_err(|e| crate::new_error!("Failed to set TCR_EL1: {:?}", e))?;
        vcpu.set_sys_reg(SysReg::MAIR_EL1, self.mair_el1).map_err(|e| crate::new_error!("Failed to set MAIR_EL1: {:?}", e))?;
        vcpu.set_sys_reg(SysReg::SCTLR_EL1, self.sctlr_el1).map_err(|e| crate::new_error!("Failed to set SCTLR_EL1: {:?}", e))?;
        vcpu.set_sys_reg(SysReg::VBAR_EL1, self.vbar_el1).map_err(|e| crate::new_error!("Failed to set VBAR_EL1: {:?}", e))?;
        // Note: SPSR_EL1, ELR_EL1, ESR_EL1, FAR_EL1 are typically set by hardware on exceptions
        // We only set SPSR and ELR if they're non-zero (for exception return setup)
        if self.spsr_el1 != 0 {
            vcpu.set_sys_reg(SysReg::SPSR_EL1, self.spsr_el1).map_err(|e| crate::new_error!("Failed to set SPSR_EL1: {:?}", e))?;
        }
        if self.elr_el1 != 0 {
            vcpu.set_sys_reg(SysReg::ELR_EL1, self.elr_el1).map_err(|e| crate::new_error!("Failed to set ELR_EL1: {:?}", e))?;
        }

        Ok(())
    }
}

/// SIMD/FP registers for aarch64 (V0-V31, 128-bit each).
#[derive(Debug, Copy, Clone, PartialEq)]
pub(crate) struct Aarch64FpuRegisters {
    /// Vector registers V0-V31 (128 bits each, stored as two u64s)
    pub v: [[u64; 2]; 32],
    /// Floating-point Control Register
    pub fpcr: u32,
    /// Floating-point Status Register
    pub fpsr: u32,
}

impl Default for Aarch64FpuRegisters {
    fn default() -> Self {
        Self {
            v: [[0u64; 2]; 32],
            fpcr: 0,
            fpsr: 0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_aarch64_registers_default() {
        let regs = Aarch64Registers::default();
        assert_eq!(regs.pc, 0);
        assert_eq!(regs.sp, 0);
        assert_eq!(regs.pstate, 0);
        for i in 0..31 {
            assert_eq!(regs.x[i], 0);
        }
    }

    #[test]
    fn test_aarch64_registers_get_set() {
        let mut regs = Aarch64Registers::default();

        // Test valid index
        assert!(regs.set_x(0, 42));
        assert_eq!(regs.get_x(0), Some(42));

        // Test boundary
        assert!(regs.set_x(30, 100));
        assert_eq!(regs.get_x(30), Some(100));

        // Test invalid index
        assert!(!regs.set_x(31, 999));
        assert_eq!(regs.get_x(31), None);
    }

    #[test]
    fn test_aarch64_fpu_default() {
        let fpu = Aarch64FpuRegisters::default();
        assert_eq!(fpu.fpcr, 0);
        assert_eq!(fpu.fpsr, 0);
        for v in &fpu.v {
            assert_eq!(v[0], 0);
            assert_eq!(v[1], 0);
        }
    }
}
