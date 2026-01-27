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

//! Apple Hypervisor.framework (HVF) backend for macOS on Apple Silicon.
//!
//! This module provides the hypervisor implementation for running Hyperlight
//! guests on macOS using Apple's Hypervisor.framework via the `applevisor` crate.

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::Arc;

use applevisor::{
    ExitReason, Reg, SysReg, Vcpu, VirtualMachine,
};
use applevisor_sys::{hv_error_t, hv_memory_flags_t, hv_vm_map, hv_vm_unmap};

use hyperlight_common::mmio::{
    HYPERLIGHT_MMIO_BASE, HYPERLIGHT_MMIO_DATA, HYPERLIGHT_MMIO_HALT, HYPERLIGHT_MMIO_PORT,
};

use super::regs::{Aarch64Registers, Aarch64SystemRegisters, Aarch64FpuRegisters};
use super::{
    HyperlightExit, Hypervisor, InterruptHandle, InterruptHandleImpl,
};
use crate::mem::memory_region::{MemoryRegion, MemoryRegionFlags};
use crate::{new_error, Result};

/// Exception Syndrome Register (ESR_EL1/ESR_EL2) exception class values.
mod exception_class {
    /// Unknown reason (includes UDF undefined instruction)
    pub const UNKNOWN: u32 = 0b000000;
    /// Data Abort from lower EL (EL0)
    pub const DATA_ABORT_LOWER_EL: u32 = 0b100100;
    /// Data Abort from same EL
    pub const DATA_ABORT_SAME_EL: u32 = 0b100101;
    /// HVC instruction execution
    pub const HVC: u32 = 0b010110;
    /// SMC instruction execution  
    pub const SMC: u32 = 0b010111;
    /// Breakpoint from lower EL
    pub const BREAKPOINT_LOWER_EL: u32 = 0b110000;
    /// Breakpoint from same EL
    pub const BREAKPOINT_SAME_EL: u32 = 0b110001;
    /// Software Step from lower EL
    pub const SOFTWARE_STEP_LOWER_EL: u32 = 0b110010;
    /// Software Step from same EL
    pub const SOFTWARE_STEP_SAME_EL: u32 = 0b110011;
    /// Watchpoint from lower EL
    pub const WATCHPOINT_LOWER_EL: u32 = 0b110100;
    /// Watchpoint from same EL
    pub const WATCHPOINT_SAME_EL: u32 = 0b110101;
    /// BRK instruction
    pub const BRK: u32 = 0b111100;
    /// WFI/WFE instruction trap
    pub const WFI_WFE: u32 = 0b000001;
}

use super::hvf_exclusive::{
    ExclusiveMonitor, PatchInfo,
    patch_exclusive_instructions,
};

/// HVF-based virtual machine for macOS on Apple Silicon.
pub(crate) struct HvfVm {
    /// The virtual machine instance (one per process, but we wrap it here)
    /// Using ManuallyDrop to control destruction order - VM must be destroyed last.
    _vm: std::mem::ManuallyDrop<VirtualMachine>,
    /// The virtual CPU - also ManuallyDrop to control destruction order
    vcpu: std::mem::ManuallyDrop<Vcpu>,
    /// Current MMIO state for multi-step exits
    mmio_state: MmioState,
    /// Interrupt handle for this VM
    interrupt_handle: Arc<HvfInterruptHandle>,
    /// Pending memory regions to map (accumulated before first run)
    pending_regions: Vec<MemoryRegion>,
    /// Tracks if memory has been mapped (for cleanup on drop)
    memory_mapped: bool,
    /// The single contiguous memory mapping (guest_addr, host_addr, size)
    mapped_memory: Option<(u64, usize, usize)>,
    /// Exclusive monitor state for emulating LDXR/STXR
    exclusive_monitor: ExclusiveMonitor,
    /// Patched exclusive instructions, indexed by guest PC
    exclusive_patches: std::collections::HashMap<u64, PatchInfo>,
    /// Flag to disable single-step after one instruction (workaround for HVF hang)
    single_step_after_store: bool,
}

// Safety: HvfVm is safe to send between threads because:
// 1. The applevisor types contain raw pointers to hypervisor resources
// 2. These resources are managed by the Hypervisor.framework and are thread-safe
// 3. We only use the VM from one thread at a time (enforced by &mut self)
unsafe impl Send for HvfVm {}

impl std::fmt::Debug for HvfVm {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HvfVm")
            .field("mmio_state", &self.mmio_state)
            .finish()
    }
}

impl Drop for HvfVm {
    fn drop(&mut self) {
        // Destruction order matters for HVF:
        // 1. First unmap all memory
        // 2. Then destroy vCPU 
        // 3. Then destroy VM
        
        // Unmap memory
        if let Some((guest_addr, _host_addr, size)) = self.mapped_memory.take() {
            unsafe {
                let _ = hv_vm_unmap(guest_addr, size);
            }
        }
        
        // Explicitly drop vCPU before VM
        // Safety: We're in Drop, these will only be accessed once
        unsafe {
            std::mem::ManuallyDrop::drop(&mut self.vcpu);
            std::mem::ManuallyDrop::drop(&mut self._vm);
        }
    }
}

/// State machine for handling MMIO-based exits.
/// Guest writes port first, then data.
#[derive(Debug, Default)]
struct MmioState {
    /// The port/action value from the first write
    pending_port: Option<u16>,
}

impl HvfVm {
    /// Create a new HVF-based VM.
    pub fn new() -> Result<Self> {
        // Create the virtual machine (one per process)
        let vm = VirtualMachine::new()
            .map_err(|e| new_error!("Failed to create HVF VM: {:?}", e))?;

        // Create a vCPU
        let vcpu = Vcpu::new()
            .map_err(|e| new_error!("Failed to create HVF vCPU: {:?}", e))?;

        // Enable debug features for breakpoint support
        vcpu.set_trap_debug_exceptions(true)
            .map_err(|e| new_error!("Failed to enable debug exceptions: {:?}", e))?;
        vcpu.set_trap_debug_reg_accesses(true)
            .map_err(|e| new_error!("Failed to enable debug register trapping: {:?}", e))?;
            
        // MASK the vtimer to prevent unexpected exits during debugging
        vcpu.set_vtimer_mask(true)
            .map_err(|e| new_error!("Failed to mask vtimer: {:?}", e))?;

        // Note: We do NOT map the MMIO region. When the guest accesses the MMIO
        // address (which is unmapped), it will cause a VM exit with a data abort
        // exception that we handle in run_vcpu().

        let interrupt_handle = Arc::new(HvfInterruptHandle {
            state: AtomicU8::new(0),
            dropped: AtomicBool::new(false),
        });

        Ok(Self {
            _vm: std::mem::ManuallyDrop::new(vm),
            vcpu: std::mem::ManuallyDrop::new(vcpu),
            mmio_state: MmioState::default(),
            interrupt_handle,
            pending_regions: Vec::new(),
            memory_mapped: false,
            mapped_memory: None,
            exclusive_monitor: ExclusiveMonitor::new(),
            exclusive_patches: std::collections::HashMap::new(),
            single_step_after_store: false,
        })
    }

    /// Get the interrupt handle for this VM.
    pub fn get_interrupt_handle(&self) -> Arc<HvfInterruptHandle> {
        self.interrupt_handle.clone()
    }

    /// Parse the Exception Syndrome Register to get exception class and ISS.
    fn parse_esr(esr: u64) -> (u32, u32) {
        let ec = ((esr >> 26) & 0x3F) as u32;  // Exception Class (bits 31:26)
        let iss = (esr & 0x01FFFFFF) as u32;   // Instruction Specific Syndrome (bits 24:0)
        (ec, iss)
    }

    /// Handle a data abort exception (MMIO access).
    fn handle_data_abort(&mut self, far: u64, esr: u64) -> Result<HyperlightExit> {
        let (_ec, iss) = Self::parse_esr(esr);

        // Check if this is a write (WnR bit, bit 6 of ISS)
        let is_write = (iss & (1 << 6)) != 0;


        // Check if the access is to our MMIO region (base + 4KB)
        if far >= HYPERLIGHT_MMIO_BASE && far < HYPERLIGHT_MMIO_BASE + 0x1000 {
            if is_write {
                // Get the data that was being written
                // For MMIO writes, we need to get the value from the source register
                // The SRT field (bits 20:16) indicates which register
                let srt = ((iss >> 16) & 0x1F) as usize;
                let data = if srt < 31 {
                    self.vcpu.get_reg(Self::index_to_reg(srt))
                        .map_err(|e| new_error!("Failed to get source register X{}: {:?}", srt, e))?
                } else {
                    // XZR (zero register)
                    0
                };

                // Determine which MMIO address was accessed
                if far == HYPERLIGHT_MMIO_HALT {
                    // HALT - signal successful completion
                    // Advance PC past the store instruction
                    self.advance_pc()?;
                    return Ok(HyperlightExit::Halt());
                } else if far == HYPERLIGHT_MMIO_PORT {
                    // First write: port/action
                    self.mmio_state.pending_port = Some(data as u16);
                    // Advance PC past the store instruction
                    self.advance_pc()?;
                    return Ok(HyperlightExit::Retry());
                } else if far == HYPERLIGHT_MMIO_DATA {
                    // Second write: data
                    if let Some(port) = self.mmio_state.pending_port.take() {
                        // Advance PC past the store instruction
                        self.advance_pc()?;
                        // Return the I/O out exit with port and data
                        let data_bytes = (data as u32).to_le_bytes().to_vec();
                        return Ok(HyperlightExit::IoOut(port, data_bytes));
                    } else {
                        return Err(new_error!("MMIO data write without pending port"));
                    }
                }
            }
            // MMIO read - not currently supported for our protocol
            return Ok(HyperlightExit::MmioRead(far));
        }

        // Regular (non-MMIO) memory fault
        if is_write {
            Ok(HyperlightExit::MmioWrite(far))
        } else {
            Ok(HyperlightExit::MmioRead(far))
        }
    }

    /// Handle HVC/SMC instruction exit.
    /// The guest uses HVC instructions to communicate with the host.
    /// Convention: 
    ///   - HVC #0 = halt (normal exit)
    ///   - HVC #1 = I/O operation (port in X0, data in X1)
    ///   - HVC with op in 0x01-0x20 = exclusive monitor emulation
    fn handle_hvc_exit(&mut self, imm: u64) -> Result<HyperlightExit> {
        // Check for exclusive monitor operations by looking at the operation code
        // Our encoding: [op:6][rn/rs:5][rt:5]
        // op = bits 15-10 of the immediate
        let op = (imm >> 10) & 0x3F;
        
        // Op codes 0x01-0x20 are used for exclusive monitor emulation
        // (We avoid op=0 to prevent collision with HVC #0)
        if op >= 0x01 && op <= 0x20 {
            return self.handle_exclusive_hvc(imm);
        }
        
        // Standard HVC operations (using the full immediate value)
        match imm {
            0 => {
                // HVC #0 = halt
                Ok(HyperlightExit::Halt())
            }
            1 => {
                // HVC #1 = I/O out
                // Port is in X0, data is in X1
                let port = self.vcpu.get_reg(Reg::X0)
                    .map_err(|e| new_error!("Failed to get X0: {:?}", e))?;
                let data = self.vcpu.get_reg(Reg::X1)
                    .map_err(|e| new_error!("Failed to get X1: {:?}", e))? as u32;
                Ok(HyperlightExit::IoOut(port as u16, data.to_le_bytes().to_vec()))
            }
            _ => {
                Ok(HyperlightExit::Unknown(format!("Unknown HVC #{}", imm)))
            }
        }
    }
    
    /// Handle HVC for exclusive monitor emulation.
    /// The HVC immediate encodes: [op:6][arg1:5][rt:5]
    /// - For loads: arg1 = rn (address register)
    /// - For stores: arg1 = rs (status register), rn comes from patch info
    fn handle_exclusive_hvc(&mut self, imm: u64) -> Result<HyperlightExit> {
        let pc = self.vcpu.get_reg(Reg::PC)
            .map_err(|e| new_error!("Failed to get PC for exclusive HVC: {:?}", e))?;
        
        // DEBUG: Log the PC to determine if it's before or after the HVC
        static HVC_DEBUG: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let hvc_num = HVC_DEBUG.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if hvc_num < 20 || hvc_num == 12 {
            // Read instruction at PC and PC-4
            let instr_at_pc = self.read_guest_mem(pc, 4).unwrap_or(0) as u32;
            let instr_at_pc_minus_4 = self.read_guest_mem(pc.saturating_sub(4), 4).unwrap_or(0) as u32;
            eprintln!("[HVC #{} DEBUG] PC={:#x} instr@PC={:#x} instr@(PC-4)={:#x}", 
                hvc_num, pc, instr_at_pc, instr_at_pc_minus_4);
        }
        
        // Check: HVC is 0xD4000002 for HVC #0, but for our encoded HVCs it varies
        // If PC points AT the HVC, we need to advance it
        let hvc_pc = pc - 4;  // Assuming PC is AFTER the HVC
        
        // Decode from the immediate  
        let op = (imm >> 10) & 0x3F;
        let arg1 = ((imm >> 5) & 0x1F) as u8; // rn for loads, rs for stores
        let rt = (imm & 0x1F) as u8;
        
        // Look up the patch info by the HVC PC for additional registers
        let patch = self.exclusive_patches.get(&hvc_pc);
        
        // For loads: rn comes from immediate (arg1), rs is unused
        // For stores: rs comes from immediate (arg1), rn comes from patch info
        let is_store = op >= 0x11 && op <= 0x18;
        let (rn, rs) = if is_store {
            // For stores: arg1 is rs (status register), rn from patch info
            let rn_from_patch = patch.map(|p| p.decoded.rn).unwrap_or(0);
            (rn_from_patch, arg1)
        } else {
            // For loads: arg1 is rn (address register), rs unused
            (arg1, 0)
        };
        
        // Determine operation details from the op code (matches hvc_imm module)
        // Ops shifted by 1 to avoid collision with HVC #0
        match op {
            // Loads - 0x01-0x08
            0x01 => self.emulate_load(rn, rt, 4, false),   // LDXR_W
            0x02 => self.emulate_load(rn, rt, 8, false),   // LDXR_X
            0x03 => self.emulate_load(rn, rt, 4, true),    // LDAXR_W
            0x04 => self.emulate_load(rn, rt, 8, true),    // LDAXR_X
            0x05 => self.emulate_load(rn, rt, 1, false),   // LDXRB
            0x06 => self.emulate_load(rn, rt, 2, false),   // LDXRH
            0x07 => self.emulate_load(rn, rt, 1, true),    // LDAXRB
            0x08 => self.emulate_load(rn, rt, 2, true),    // LDAXRH
            
            // Stores - 0x11-0x18
            0x11 => self.emulate_store(rn, rt, rs, 4, false),  // STXR_W
            0x12 => self.emulate_store(rn, rt, rs, 8, false),  // STXR_X
            0x13 => self.emulate_store(rn, rt, rs, 4, true),   // STLXR_W
            0x14 => self.emulate_store(rn, rt, rs, 8, true),   // STLXR_X
            0x15 => self.emulate_store(rn, rt, rs, 1, false),  // STXRB
            0x16 => self.emulate_store(rn, rt, rs, 2, false),  // STXRH
            0x17 => self.emulate_store(rn, rt, rs, 1, true),   // STLXRB
            0x18 => self.emulate_store(rn, rt, rs, 2, true),   // STLXRH
            
            // CLREX - 0x20
            0x20 => {
                self.exclusive_monitor.clear();
                // PC already points past the HVC instruction
                Ok(HyperlightExit::Retry())
            }
            
            _ => {
                Ok(HyperlightExit::Unknown(format!(
                    "Unknown exclusive HVC op=0x{:x} (imm=0x{:x})", op, imm
                )))
            }
        }
    }
    
    /// Emulate a load-exclusive operation (LDXR, LDAXR, etc.)
    fn emulate_load(&mut self, rn: u8, rt: u8, size: u32, _acquire: bool) -> Result<HyperlightExit> {
        static LOAD_COUNT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let load_num = LOAD_COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        
        let addr = self.read_guest_reg(rn)?;
        let value = self.read_guest_mem(addr, size)?;
        
        // Set the reservation
        self.exclusive_monitor.set_reservation(addr, value, size as u64);
        
        // Write value to destination register
        self.write_guest_reg(rt, value)?;
        
        if load_num >= 3 && load_num < 10 {
            // For allocator loads, also show lock byte current state and free lists
            let lock_byte = self.read_guest_mem(0x780f0, 1).unwrap_or(99);
            let x2 = self.vcpu.get_reg(Reg::X2).unwrap_or(0);
            eprintln!("[LOAD #{}] addr={:#x} value={} lock_byte={} size(x2)={}", load_num, addr, value, lock_byte, x2);
            
            // Show free lists for the 984-byte allocation
            if load_num == 5 {
                eprintln!("  Free lists before alloc #5:");
                for i in 0..17 {
                    let ptr = self.read_guest_mem(0x780f0 + 8 + i * 8, 8).unwrap_or(0);
                    if ptr != 0 {
                        eprintln!("    [{}] = {:#x}", i, ptr);
                    }
                }
            }
        } else if load_num < 3 {
            eprintln!("[LOAD #{}] addr={:#x} value={:#x}", load_num, addr, value);
        }
        
        // Don't enable single-step - try without it
        // self.single_step_after_store = true;
        
        // PC already points past the HVC instruction
        Ok(HyperlightExit::Retry())
    }
    
    /// Emulate a store-exclusive operation (STXR, STLXR, etc.)
    fn emulate_store(&mut self, rn: u8, rt: u8, rs: u8, size: u32, _release: bool) -> Result<HyperlightExit> {
        let addr = self.read_guest_reg(rn)?;
        let new_value = self.read_guest_reg(rt)?;
        
        // Track store for debugging
        static STORE_COUNT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let store_num = STORE_COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        
        if store_num == 5 {
            eprintln!("[STORE #5 PARAMS] rn={} rt={} rs={} size={}", rn, rt, rs, size);
        }
        
        // Check reservation and perform CAS
        let status = if let Some(expected) = self.exclusive_monitor.check_reservation(addr, size as u64) {
            let current = self.read_guest_mem(addr, size)?;
            if current == expected {
                // Store succeeds - write the new value
                self.write_guest_mem(addr, new_value, size)?;
                if store_num < 10 {
                    eprintln!("[STORE #{}] SUCCESS addr={:#x}", store_num, addr);
                }
                // After STORE #5, trace PC and key registers
                if store_num == 5 {
                    let pc = self.vcpu.get_reg(Reg::PC).unwrap_or(0);
                    let x0 = self.vcpu.get_reg(Reg::X0).unwrap_or(0);
                    let x2 = self.vcpu.get_reg(Reg::X2).unwrap_or(0);
                    let x8 = self.vcpu.get_reg(Reg::X8).unwrap_or(0);
                    eprintln!("  After STORE #5: PC={:#x} x0={:#x} x2={} x8={:#x}", pc, x0, x2, x8);
                }
                0u64 // Success
            } else {
                1u64 // Failure - value changed
            }
        } else {
            1u64 // No reservation - store fails
        };
        
        // Clear the reservation after store attempt
        self.exclusive_monitor.clear();
        
        // Write status to status register
        self.write_guest_reg(rs, status)?;
        
        // Don't enable single-step - try without it
        // self.single_step_after_store = true;
        
        // PC already points past the HVC instruction
        Ok(HyperlightExit::Retry())
    }
    
    /// Read a guest register by index.
    fn read_guest_reg(&self, index: u8) -> Result<u64> {
        if index == 31 {
            // SP
            self.vcpu.get_sys_reg(SysReg::SP_EL0)
                .map_err(|e| new_error!("Failed to read SP: {:?}", e))
        } else {
            let reg = Self::index_to_reg(index as usize);
            self.vcpu.get_reg(reg)
                .map_err(|e| new_error!("Failed to read X{}: {:?}", index, e))
        }
    }
    
    /// Write a guest register by index.
    fn write_guest_reg(&self, index: u8, value: u64) -> Result<()> {
        if index == 31 {
            // Writing to XZR is a no-op
            Ok(())
        } else {
            let reg = Self::index_to_reg(index as usize);
            self.vcpu.set_reg(reg, value)
                .map_err(|e| new_error!("Failed to write X{}: {:?}", index, e))
        }
    }
    
    /// Read guest memory at the given address.
    fn read_guest_mem(&self, guest_addr: u64, size: u32) -> Result<u64> {
        let (base_guest, base_host, len) = self.mapped_memory
            .ok_or_else(|| new_error!("No mapped memory for read at 0x{:x}", guest_addr))?;
        
        if guest_addr < base_guest {
            return Err(new_error!("Guest address 0x{:x} below mapped range", guest_addr));
        }
        
        let offset = (guest_addr - base_guest) as usize;
        if offset >= len {
            return Err(new_error!("Guest address 0x{:x} outside mapped range", guest_addr));
        }
        let host_ptr = (base_host + offset) as *const u8;
        
        let value = unsafe {
            match size {
                1 => std::ptr::read_volatile(host_ptr) as u64,
                2 => std::ptr::read_volatile(host_ptr as *const u16) as u64,
                4 => std::ptr::read_volatile(host_ptr as *const u32) as u64,
                8 => std::ptr::read_volatile(host_ptr as *const u64),
                _ => return Err(new_error!("Invalid size {} for memory read", size)),
            }
        };
        
        Ok(value)
    }
    
    /// Write guest memory at the given address.
    fn write_guest_mem(&self, guest_addr: u64, value: u64, size: u32) -> Result<()> {
        let (base_guest, base_host, len) = self.mapped_memory
            .ok_or_else(|| new_error!("No mapped memory for write at 0x{:x}", guest_addr))?;
        
        if guest_addr < base_guest {
            return Err(new_error!("Guest address 0x{:x} below mapped range base 0x{:x}", guest_addr, base_guest));
        }
        
        let offset = (guest_addr - base_guest) as usize;
        if offset >= len {
            return Err(new_error!("Guest address 0x{:x} outside mapped range (base=0x{:x}, len=0x{:x})", guest_addr, base_guest, len));
        }
        let host_ptr = (base_host + offset) as *mut u8;
        
        // Removed verbose WRITE_MEM logging
        
        unsafe {
            match size {
                1 => std::ptr::write_volatile(host_ptr, value as u8),
                2 => std::ptr::write_volatile(host_ptr as *mut u16, value as u16),
                4 => std::ptr::write_volatile(host_ptr as *mut u32, value as u32),
                8 => std::ptr::write_volatile(host_ptr as *mut u64, value),
                _ => return Err(new_error!("Invalid size {} for memory write", size)),
            }
            // Ensure the write is visible before VM resumes
            std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
        };
        
        Ok(())
    }

    /// Advance PC past the current instruction (4 bytes for AArch64).
    fn advance_pc(&self) -> Result<()> {
        let pc = self.vcpu.get_reg(Reg::PC)
            .map_err(|e| new_error!("Failed to get PC: {:?}", e))?;
        self.vcpu.set_reg(Reg::PC, pc + 4)
            .map_err(|e| new_error!("Failed to set PC: {:?}", e))?;
        Ok(())
    }

    /// Convert register index to applevisor Reg enum.
    fn index_to_reg(index: usize) -> Reg {
        match index {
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
            _ => Reg::X0, // Fallback, shouldn't happen
        }
    }
    
    /// Sync all vCPU registers by reading and writing them back.
    /// This is a workaround for HVF internal state synchronization issues.
    /// QEMU uses a similar pattern: read all state into env, modify env, write all back.
    fn sync_all_registers(&self) -> Result<()> {
        // Read and write back all general-purpose registers
        // This forces HVF to synchronize its internal state
        for i in 0..31 {
            let reg = Self::index_to_reg(i);
            let value = self.vcpu.get_reg(reg)
                .map_err(|e| new_error!("Failed to read X{}: {:?}", i, e))?;
            self.vcpu.set_reg(reg, value)
                .map_err(|e| new_error!("Failed to write X{}: {:?}", i, e))?;
        }
        
        // Also sync PC and CPSR
        let pc = self.vcpu.get_reg(Reg::PC)
            .map_err(|e| new_error!("Failed to read PC: {:?}", e))?;
        self.vcpu.set_reg(Reg::PC, pc)
            .map_err(|e| new_error!("Failed to write PC: {:?}", e))?;
            
        let cpsr = self.vcpu.get_reg(Reg::CPSR)
            .map_err(|e| new_error!("Failed to read CPSR: {:?}", e))?;
        self.vcpu.set_reg(Reg::CPSR, cpsr)
            .map_err(|e| new_error!("Failed to write CPSR: {:?}", e))?;
        
        // Sync FP control/status registers (QEMU does this too)
        let fpcr = self.vcpu.get_reg(Reg::FPCR)
            .map_err(|e| new_error!("Failed to read FPCR: {:?}", e))?;
        self.vcpu.set_reg(Reg::FPCR, fpcr)
            .map_err(|e| new_error!("Failed to write FPCR: {:?}", e))?;
            
        let fpsr = self.vcpu.get_reg(Reg::FPSR)
            .map_err(|e| new_error!("Failed to read FPSR: {:?}", e))?;
        self.vcpu.set_reg(Reg::FPSR, fpsr)
            .map_err(|e| new_error!("Failed to write FPSR: {:?}", e))?;
        
        // Sync key system registers that affect execution
        let sp_el0 = self.vcpu.get_sys_reg(SysReg::SP_EL0)
            .map_err(|e| new_error!("Failed to read SP_EL0: {:?}", e))?;
        self.vcpu.set_sys_reg(SysReg::SP_EL0, sp_el0)
            .map_err(|e| new_error!("Failed to write SP_EL0: {:?}", e))?;
            
        Ok(())
    }

    /// Actually map all pending memory regions as one contiguous block.
    /// This is called lazily before the first vCPU run.
    fn finalize_memory_mapping(&mut self) -> Result<()> {
        if self.memory_mapped || self.pending_regions.is_empty() {
            return Ok(());
        }

        // Debug: show pending regions
        eprintln!("DEBUG: {} pending memory regions:", self.pending_regions.len());
        for (i, r) in self.pending_regions.iter().enumerate() {
            eprintln!("  Region {}: guest {:#x}-{:#x}, host {:#x}-{:#x}", 
                i, r.guest_region.start, r.guest_region.end,
                r.host_region.start, r.host_region.end);
        }

        // Find the overall range of memory
        let guest_start = self.pending_regions.iter()
            .map(|r| r.guest_region.start)
            .min()
            .unwrap_or(0);
        let guest_end = self.pending_regions.iter()
            .map(|r| r.guest_region.end)
            .max()
            .unwrap_or(0);
        let host_start = self.pending_regions.iter()
            .map(|r| r.host_region.start)
            .min()
            .unwrap_or(0);

        let total_size = guest_end - guest_start;

        // HVF on Apple Silicon requires 16KB (0x4000) alignment
        const HVF_PAGE_SIZE: usize = 0x4000;

        // Round up total size to 16KB boundary
        let aligned_size = (total_size + HVF_PAGE_SIZE - 1) & !(HVF_PAGE_SIZE - 1);

        // Map with RWX permissions (HVF doesn't support fine-grained permissions at 4KB boundaries)
        let flags: hv_memory_flags_t = 1 | 2 | 4; // READ | WRITE | EXEC

        let ret = unsafe {
            hv_vm_map(
                host_start as *const c_void,
                guest_start as u64,
                aligned_size,
                flags,
            )
        };

        if ret != hv_error_t::HV_SUCCESS as i32 {
            return Err(new_error!(
                "Failed to map memory at guest 0x{:x}, host 0x{:x}, size 0x{:x}: error {}",
                guest_start,
                host_start,
                aligned_size,
                ret
            ));
        }

        self.mapped_memory = Some((guest_start as u64, host_start, aligned_size));
        self.memory_mapped = true;
        
        // Find executable regions to patch (before clearing pending_regions)
        let executable_regions: Vec<_> = self.pending_regions.iter()
            .filter(|r| r.flags.contains(MemoryRegionFlags::EXECUTE))
            .map(|r| (r.guest_region.clone(), r.host_region.clone()))
            .collect();
        
        self.pending_regions.clear();
        
        // Patch exclusive load/store instructions only in executable regions
        for (guest_region, host_region) in executable_regions {
            let region_size = guest_region.end - guest_region.start;
            eprintln!("Scanning executable region: guest {:#x}-{:#x} ({} bytes)", 
                guest_region.start, guest_region.end, region_size);
            self.patch_exclusive_instructions_in_memory(
                guest_region.start as u64,
                host_region.start,
                region_size,
            )?;
        }
        
        // Enable SIMD/FP at EL1 by setting CPACR_EL1.FPEN = 0b11
        // Without this, SIMD instructions cause exceptions
        let cpacr = self.vcpu.get_sys_reg(SysReg::CPACR_EL1).unwrap_or(0);
        let new_cpacr = cpacr | (0b11 << 20); // FPEN bits [21:20] = 0b11 enables FP/SIMD at EL0/EL1
        let _ = self.vcpu.set_sys_reg(SysReg::CPACR_EL1, new_cpacr);
        eprintln!("[HVF] Enabled FP/SIMD: CPACR_EL1={:#x} -> {:#x}",
            cpacr, self.vcpu.get_sys_reg(SysReg::CPACR_EL1).unwrap_or(0));
        
        // Debug: print initial SP
        let sp_el0 = self.vcpu.get_sys_reg(SysReg::SP_EL0).unwrap_or(0);
        eprintln!("[HVF] Initial SP_EL0={:#x} (aligned={})", sp_el0, sp_el0 % 16 == 0);

        Ok(())
    }
    
    /// Scan and patch exclusive load/store instructions in guest memory.
    /// This replaces LDXR/STXR/etc with HVC calls for software emulation.
    fn patch_exclusive_instructions_in_memory(
        &mut self,
        guest_base: u64,
        host_base: usize,
        size: usize,
    ) -> Result<()> {
        // Get a mutable slice of the code region
        let code_slice = unsafe {
            std::slice::from_raw_parts_mut(host_base as *mut u8, size)
        };
        
        // Patch the instructions
        let patches = patch_exclusive_instructions(code_slice, 0);
        
        // Debug: print patch summary
        eprintln!("Patched {} exclusive instructions:", patches.len());
        for patch in patches.iter() {
            let guest_pc = guest_base + patch.offset as u64;
            let op_type = if patch.decoded.size == 0 { 
                "CLREX".to_string()
            } else if patch.decoded.is_load {
                format!("LDXR{} ({}b)", if patch.decoded.is_acquire_release {"A"} else {""}, patch.decoded.size)
            } else {
                format!("STXR{} ({}b)", if patch.decoded.is_acquire_release {"L"} else {""}, patch.decoded.size)
            };
            eprintln!("  {:#x}: {} orig={:#x}", guest_pc, op_type, patch.original);
            self.exclusive_patches.insert(guest_pc, patch.clone());
        }
        
        Ok(())
    }
}

impl Hypervisor for HvfVm {
    unsafe fn map_memory(&mut self, region: (u32, &MemoryRegion)) -> Result<()> {
        let (_slot, mem_region) = region;

        // Buffer the region - we'll map all regions together when run_vcpu is called
        self.pending_regions.push(mem_region.clone());

        Ok(())
    }

    fn unmap_memory(&mut self, _region: (u32, &MemoryRegion)) -> Result<()> {
        // For HVF, we map all memory as one contiguous block, so we can't
        // unmap individual regions. This is a no-op - cleanup happens on drop.
        Ok(())
    }

    fn run_vcpu(&mut self) -> Result<HyperlightExit> {
        // Ensure memory is mapped before first run
        self.finalize_memory_mapping()?;

        // Check for cancellation before running
        if self.interrupt_handle.is_cancelled() {
            return Ok(HyperlightExit::Cancelled());
        }

        self.interrupt_handle.set_running();

        // Run vCPU - this will block until an exit condition
        static RUN_COUNT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let run_num = RUN_COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        
        if run_num < 20 || run_num % 1000 == 0 {
            let pc = self.vcpu.get_reg(Reg::PC).unwrap_or(0);
            eprintln!("[RUN #{}] PC={:#x}", run_num, pc);
        }
        
        // For all runs, track execution time to see if instructions actually execute
        let debug_exec = {
            let exec_time_before = self.vcpu.get_exec_time().unwrap_or(0);
            let pc = self.vcpu.get_reg(Reg::PC).unwrap_or(0);
            
            eprintln!("[RUN #{}] Starting at PC={:#x}, exec_time_ns={}", run_num, pc, exec_time_before);
            
            // For RUN #18 (first run after STORE #5), dump extra state
            if run_num == 18 {
                eprintln!("  [RUN #18] Extra state dump before vcpu.run():");
                let cpsr = self.vcpu.get_reg(Reg::CPSR).unwrap_or(0);
                eprintln!("    CPSR={:#x}", cpsr);
                
                // Check if there are any pending exceptions
                let esr = self.vcpu.get_sys_reg(SysReg::ESR_EL1).unwrap_or(0);
                let elr = self.vcpu.get_sys_reg(SysReg::ELR_EL1).unwrap_or(0);
                let far = self.vcpu.get_sys_reg(SysReg::FAR_EL1).unwrap_or(0);
                eprintln!("    ESR_EL1={:#x} ELR_EL1={:#x} FAR_EL1={:#x}", esr, elr, far);
                
                // Instruction at PC
                let instr = self.read_guest_mem(pc, 4).unwrap_or(0) as u32;
                eprintln!("    Instruction at PC: {:#x}", instr);
                
                // Key registers
                let w10 = self.vcpu.get_reg(Reg::X10).unwrap_or(999) as u32;
                eprintln!("    W10={}", w10);
                
                // Also dump the next few instructions
                for i in 0..5 {
                    let addr = pc + i * 4;
                    let inst = self.read_guest_mem(addr, 4).unwrap_or(0) as u32;
                    eprintln!("    {:#x}: {:#x}", addr, inst);
                }
            }
            
            // Note: Single-step workaround is now handled in emulate_store()
            // After each successful exclusive store, we enable single-step for ONE instruction,
            // then disable it in the SOFTWARE_STEP handler. This is much faster than
            // stepping every instruction.
            
            Some((std::time::Instant::now(), exec_time_before))
        };
        
        // For RUN #30+, spawn a watchdog thread
        let watchdog_handle = if run_num == 30 {
            let handle = std::thread::spawn(move || {
                for i in 1..=10 {
                    std::thread::sleep(std::time::Duration::from_secs(1));
                    eprintln!("  [WATCHDOG] {} seconds elapsed, vcpu.run() still blocking...", i);
                }
            });
            Some(handle)
        } else {
            None
        };
        
        let result = self.vcpu.run();
        
        // Drop watchdog handle (thread will continue but that's OK)
        drop(watchdog_handle);
        
        if let Some((start, exec_before)) = debug_exec {
            let elapsed = start.elapsed();
            let exec_after = self.vcpu.get_exec_time().unwrap_or(0);
            let pc = self.vcpu.get_reg(Reg::PC).unwrap_or(0);
            let instructions_executed = exec_after.saturating_sub(exec_before);
            eprintln!("[RUN #{}] Returned after {:?}, exec_time_ns_delta={}, PC={:#x}", 
                run_num, elapsed, instructions_executed, pc);
        }
        
        // Log exit info for all runs
        let exit_info = self.vcpu.get_exit_info();
        eprintln!("[RUN #{} EXIT] reason={:?}", run_num, exit_info.reason);
        
        self.interrupt_handle.clear_running();

        // Check for cancellation after running
        if self.interrupt_handle.is_cancelled() {
            return Ok(HyperlightExit::Cancelled());
        }

        match result {
            Ok(()) => {
                let exit_info = self.vcpu.get_exit_info();

                match exit_info.reason {
                    ExitReason::CANCELED => {
                        Ok(HyperlightExit::Cancelled())
                    }
                    ExitReason::EXCEPTION => {
                        // Get exception details from exit_info, NOT from EL1 system registers
                        // HVF provides syndrome and fault address in the exit info structure
                        let syndrome = exit_info.exception.syndrome;
                        let fault_addr = exit_info.exception.physical_address;
                        
                        let (ec, iss) = Self::parse_esr(syndrome);
                        
                        // Debug: log all exceptions for runs 50+
                        if run_num >= 50 && run_num < 60 || run_num >= 1010 && run_num < 1020 {
                            let pc = self.vcpu.get_reg(Reg::PC).unwrap_or(0);
                            eprintln!("  [RUN #{}] EXCEPTION: EC={:#x} ISS={:#x} syndrome={:#x} fault_addr={:#x} PC={:#x}", 
                                run_num, ec, iss, syndrome, fault_addr, pc);
                        }

                        match ec {
                            exception_class::DATA_ABORT_LOWER_EL |
                            exception_class::DATA_ABORT_SAME_EL => {
                                self.handle_data_abort(fault_addr, syndrome)
                            }
                            exception_class::WFI_WFE => {
                                // WFI/WFE trapped - this is our halt mechanism
                                Ok(HyperlightExit::Halt())
                            }
                            exception_class::BRK => {
                                // Breakpoint - for debugging
                                #[cfg(gdb)]
                                {
                                    let brk_imm = iss & 0xFFFF;
                                    Ok(HyperlightExit::Debug { 
                                        dr6: brk_imm as u64, 
                                        exception: ec 
                                    })
                                }
                                #[cfg(not(gdb))]
                                {
                                    Ok(HyperlightExit::Unknown(format!(
                                        "BRK instruction (imm={})", iss & 0xFFFF
                                    )))
                                }
                            }
                            exception_class::HVC => {
                                // HVC instruction - handle as guest exit request
                                // ISS bits 15:0 contain the immediate value from the HVC
                                let hvc_imm = iss & 0xFFFF;
                                self.handle_hvc_exit(hvc_imm as u64)
                            }
                            exception_class::UNKNOWN => {
                                // UDF (undefined instruction) - used for exclusive emulation
                                // For UDF, the immediate is in the instruction itself, not ISS
                                // Read the instruction at PC-4 to get the immediate
                                let pc = self.vcpu.get_reg(Reg::PC).unwrap_or(0);
                                let udf_pc = pc.saturating_sub(4);
                                let udf_instr = self.read_guest_mem(udf_pc, 4).unwrap_or(0) as u32;
                                let udf_imm = udf_instr & 0xFFFF;
                                
                                static UDF_COUNT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                                let udf_num = UDF_COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                if udf_num < 20 {
                                    eprintln!("[UDF #{}] PC={:#x} instr={:#x} imm={:#x}", udf_num, pc, udf_instr, udf_imm);
                                }
                                
                                self.handle_hvc_exit(udf_imm as u64)
                            }
                            exception_class::SMC => {
                                // SMC instruction - handle as guest exit request
                                let smc_imm = iss & 0xFFFF;
                                self.handle_hvc_exit(smc_imm as u64)
                            }
                            exception_class::BREAKPOINT_LOWER_EL |
                            exception_class::BREAKPOINT_SAME_EL |
                            exception_class::WATCHPOINT_LOWER_EL |
                            exception_class::WATCHPOINT_SAME_EL => {
                                #[cfg(gdb)]
                                {
                                    Ok(HyperlightExit::Debug { 
                                        dr6: fault_addr, 
                                        exception: ec 
                                    })
                                }
                                #[cfg(not(gdb))]
                                {
                                    Ok(HyperlightExit::Unknown(format!(
                                        "Debug exception (EC=0x{:x})", ec
                                    )))
                                }
                            }
                            exception_class::SOFTWARE_STEP_LOWER_EL |
                            exception_class::SOFTWARE_STEP_SAME_EL => {
                                // Single-step exception
                                static STEP_COUNT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                                let step = STEP_COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                let pc = self.vcpu.get_reg(Reg::PC).unwrap_or(0);
                                
                                // WORKAROUND: Always keep stepping enabled
                                // HVF has an issue where vcpu.run() blocks after exception handling
                                // unless single-stepping is enabled
                                let cpsr = self.vcpu.get_reg(Reg::CPSR).unwrap_or(0);
                                let new_cpsr = cpsr | (1 << 21); // Set SS bit for next step
                                let _ = self.vcpu.set_reg(Reg::CPSR, new_cpsr);
                                
                                if step < 50 || step % 100000 == 0 {
                                    let instr = self.read_guest_mem(pc, 4).unwrap_or(0) as u32;
                                    eprintln!("[STEP #{}] PC={:#x} instr={:#x}", step, pc, instr);
                                }
                                
                                // Debug: Check if we jumped to exception vector
                                if pc < 0x1000 {
                                    let cpacr = self.vcpu.get_sys_reg(SysReg::CPACR_EL1).unwrap_or(0);
                                    let esr = self.vcpu.get_sys_reg(SysReg::ESR_EL1).unwrap_or(0);
                                    let elr = self.vcpu.get_sys_reg(SysReg::ELR_EL1).unwrap_or(0);
                                    let far = self.vcpu.get_sys_reg(SysReg::FAR_EL1).unwrap_or(0);
                                    let sp = self.vcpu.get_sys_reg(SysReg::SP_EL0).unwrap_or(0);
                                    let sp1 = self.vcpu.get_sys_reg(SysReg::SP_EL1).unwrap_or(0);
                                    eprintln!("[STEP #{}] EXCEPTION DETECTED: PC={:#x}", step, pc);
                                    eprintln!("  CPACR_EL1={:#x} ESR_EL1={:#x} ELR_EL1={:#x} FAR_EL1={:#x}",
                                        cpacr, esr, elr, far);
                                    eprintln!("  SP_EL0={:#x} SP_EL1={:#x}", sp, sp1);
                                    // Parse the ESR
                                    let ec = (esr >> 26) & 0x3F;
                                    let iss = esr & 0x01FFFFFF;
                                    let dfsc = iss & 0x3F;
                                    eprintln!("  Guest exception EC={:#x} ISS={:#x} DFSC={:#x}", ec, iss, dfsc);
                                    if dfsc == 0x21 {
                                        eprintln!("  -> ALIGNMENT FAULT (DFSC=0x21)");
                                    }
                                }
                                
                                Ok(HyperlightExit::Retry())
                            }
                            _ => {
                                Ok(HyperlightExit::Unknown(format!(
                                    "Exception EC=0x{:x} ISS=0x{:x} fault_addr=0x{:x}",
                                    ec, iss, fault_addr
                                )))
                            }
                        }
                    }
                    ExitReason::VTIMER_ACTIVATED => {
                        // Virtual timer - used as a progress check during debugging
                        let pc = self.vcpu.get_reg(Reg::PC).unwrap_or(0);
                        let cpsr = self.vcpu.get_reg(Reg::CPSR).unwrap_or(0);
                        static VTIMER_COUNT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                        static LAST_PC: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                        
                        let count = VTIMER_COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        let prev_pc = LAST_PC.swap(pc, std::sync::atomic::Ordering::Relaxed);
                        
                        let instr = self.read_guest_mem(pc, 4).unwrap_or(0) as u32;
                        eprintln!("[VTIMER #{}] PC={:#x} CPSR={:#x} prev_PC={:#x}", count, pc, cpsr, prev_pc);
                        eprintln!("  Instruction at PC: {:#x}", instr);
                        
                        // Check if PC is stuck (hasn't changed since last timer)
                        if count > 0 && pc == prev_pc {
                            eprintln!("  WARNING: PC hasn't changed! Guest may be stuck.");
                            // Dump more state
                            let exec_time = self.vcpu.get_exec_time().unwrap_or(0);
                            eprintln!("  exec_time_ns={}", exec_time);
                            
                            // Check key registers
                            let x10 = self.vcpu.get_reg(Reg::X10).unwrap_or(0);
                            let x0 = self.vcpu.get_reg(Reg::X0).unwrap_or(0);
                            eprintln!("  X0={:#x} X10={}", x0, x10);
                            
                            // Check system registers for clues
                            let esr = self.vcpu.get_sys_reg(SysReg::ESR_EL1).unwrap_or(0);
                            let elr = self.vcpu.get_sys_reg(SysReg::ELR_EL1).unwrap_or(0);
                            let far = self.vcpu.get_sys_reg(SysReg::FAR_EL1).unwrap_or(0);
                            let sp_el0 = self.vcpu.get_sys_reg(SysReg::SP_EL0).unwrap_or(0);
                            let sp_el1 = self.vcpu.get_sys_reg(SysReg::SP_EL1).unwrap_or(0);
                            eprintln!("  ESR_EL1={:#x} ELR_EL1={:#x} FAR_EL1={:#x}", esr, elr, far);
                            eprintln!("  SP_EL0={:#x} SP_EL1={:#x}", sp_el0, sp_el1);
                            
                            // On stuck count 3, try enabling single-step to see what happens
                            static STUCK_COUNT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                            let stuck = STUCK_COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            
                            if stuck == 3 {
                                eprintln!("  Enabling single-step for diagnostic...");
                                let mdscr = self.vcpu.get_sys_reg(SysReg::MDSCR_EL1).unwrap_or(0);
                                eprintln!("    MDSCR_EL1 before: {:#x}", mdscr);
                                let new_mdscr = mdscr | 0x1;
                                let _ = self.vcpu.set_sys_reg(SysReg::MDSCR_EL1, new_mdscr);
                                let new_cpsr = cpsr | (1 << 21); // Set SS bit
                                let _ = self.vcpu.set_reg(Reg::CPSR, new_cpsr);
                                eprintln!("    MDSCR_EL1 after: {:#x}, CPSR: {:#x}", 
                                    self.vcpu.get_sys_reg(SysReg::MDSCR_EL1).unwrap_or(0),
                                    self.vcpu.get_reg(Reg::CPSR).unwrap_or(0));
                            }
                            
                            if stuck >= 10 {
                                return Ok(HyperlightExit::Unknown("Guest stuck - PC not advancing".to_string()));
                            }
                        }
                        
                        if count >= 50 {
                            // After 50 vtimer exits, give up
                            return Ok(HyperlightExit::Unknown("Too many vtimer exits".to_string()));
                        }
                        
                        // Disable timer to avoid re-triggering immediately
                        let _ = self.vcpu.set_sys_reg(SysReg::CNTV_CTL_EL0, 0);
                        
                        Ok(HyperlightExit::Retry())
                    }
                    ExitReason::UNKNOWN => {
                        Ok(HyperlightExit::Unknown("Unknown exit reason".to_string()))
                    }
                }
            }
            Err(e) => {
                Err(new_error!("vCPU run failed: {:?}", e))
            }
        }
    }

    // aarch64 register methods

    fn aarch64_regs(&self) -> Result<Aarch64Registers> {
        Aarch64Registers::from_vcpu(&self.vcpu)
    }

    fn set_aarch64_regs(&self, regs: &Aarch64Registers) -> Result<()> {
        regs.to_vcpu(&self.vcpu)
    }

    fn aarch64_sys_regs(&self) -> Result<Aarch64SystemRegisters> {
        Aarch64SystemRegisters::from_vcpu(&self.vcpu)
    }

    fn set_aarch64_sys_regs(&self, regs: &Aarch64SystemRegisters) -> Result<()> {
        regs.to_vcpu(&self.vcpu)
    }

    fn aarch64_fpu(&self) -> Result<Aarch64FpuRegisters> {
        // TODO: Implement SIMD/FP register access via applevisor
        // For now, return default values
        Ok(Aarch64FpuRegisters::default())
    }

    fn set_aarch64_fpu(&self, _fpu: &Aarch64FpuRegisters) -> Result<()> {
        // TODO: Implement SIMD/FP register access via applevisor
        Ok(())
    }
}

/// Interrupt handle for HVF VMs.
#[derive(Debug)]
pub struct HvfInterruptHandle {
    /// Atomic state flags (similar to Linux interrupt handle)
    state: AtomicU8,
    /// Whether the VM has been dropped
    dropped: AtomicBool,
}

impl HvfInterruptHandle {
    const RUNNING_BIT: u8 = 1 << 1;
    const CANCEL_BIT: u8 = 1 << 0;
    #[cfg(gdb)]
    const DEBUG_INTERRUPT_BIT: u8 = 1 << 2;

    /// Create a new HvfInterruptHandle.
    pub fn new() -> Self {
        Self {
            state: AtomicU8::new(0),
            dropped: AtomicBool::new(false),
        }
    }
}

impl InterruptHandleImpl for HvfInterruptHandle {
    fn set_running(&self) {
        self.state.fetch_or(Self::RUNNING_BIT, Ordering::Release);
    }

    fn is_cancelled(&self) -> bool {
        self.state.load(Ordering::Acquire) & Self::CANCEL_BIT != 0
    }

    fn clear_cancel(&self) {
        self.state.fetch_and(!Self::CANCEL_BIT, Ordering::Release);
    }

    fn clear_running(&self) {
        self.state.fetch_and(!Self::RUNNING_BIT, Ordering::Release);
    }

    fn is_debug_interrupted(&self) -> bool {
        #[cfg(gdb)]
        {
            self.state.load(Ordering::Acquire) & Self::DEBUG_INTERRUPT_BIT != 0
        }
        #[cfg(not(gdb))]
        {
            false
        }
    }

    #[cfg(gdb)]
    fn clear_debug_interrupt(&self) {
        self.state
            .fetch_and(!Self::DEBUG_INTERRUPT_BIT, Ordering::Release);
    }

    fn set_dropped(&self) {
        self.dropped.store(true, Ordering::Release);
    }
}

impl InterruptHandle for HvfInterruptHandle {
    fn kill(&self) -> bool {
        self.state.fetch_or(Self::CANCEL_BIT, Ordering::Release);

        // On macOS, we can't directly interrupt the vCPU like on Linux with signals
        // The cancellation will be checked on the next exit or before the next run
        let state = self.state.load(Ordering::Acquire);
        state & Self::RUNNING_BIT != 0
    }

    #[cfg(gdb)]
    fn kill_from_debugger(&self) -> bool {
        self.state
            .fetch_or(Self::DEBUG_INTERRUPT_BIT, Ordering::Release);
        let state = self.state.load(Ordering::Acquire);
        state & Self::RUNNING_BIT != 0
    }

    fn dropped(&self) -> bool {
        self.dropped.load(Ordering::Acquire)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_esr() {
        // Test data abort exception class
        let esr = (exception_class::DATA_ABORT_LOWER_EL as u64) << 26 | 0x123;
        let (ec, iss) = HvfVm::parse_esr(esr);
        assert_eq!(ec, exception_class::DATA_ABORT_LOWER_EL);
        assert_eq!(iss, 0x123);
    }

    #[test]
    fn test_interrupt_handle_flags() {
        let handle = HvfInterruptHandle {
            state: AtomicU8::new(0),
            dropped: AtomicBool::new(false),
        };

        assert!(!handle.is_cancelled());
        assert!(!handle.dropped());

        handle.kill();
        assert!(handle.is_cancelled());

        handle.clear_cancel();
        assert!(!handle.is_cancelled());

        handle.set_dropped();
        assert!(handle.dropped());
    }
}
