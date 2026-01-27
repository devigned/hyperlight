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

//! Exclusive monitor emulation for HVF on Apple Silicon.
//!
//! # The Problem
//!
//! Apple's Hypervisor.framework does NOT virtualize ARM's exclusive monitor mechanism.
//! ARM processors implement atomic operations using Load-Exclusive (LDXR) and
//! Store-Exclusive (STXR) instruction pairs. The hardware exclusive monitor tracks
//! whether memory was modified between the load and store. However:
//!
//! - HVF does not save/restore exclusive monitor state across VM exits
//! - Every VM exit clears the physical exclusive monitor
//! - This causes ALL STXR operations to fail (return non-zero), resulting in
//!   infinite retry loops
//!
//! This breaks all atomic operations including spin::Once, Mutex, AtomicXxx, etc.
//!
//! # Why Binary Rewriting?
//!
//! Other approaches were considered and rejected:
//!
//! - **Virtualization.framework**: Requires full OS kernel boot, incompatible with
//!   Hyperlight's bare-metal ELF guests
//! - **Disable atomics in guest**: Would require rewriting Rust stdlib and all
//!   dependencies (spin, once_cell, log, etc.)
//! - **Trap on memory access**: ARM doesn't trap on exclusive instructions
//! - **Custom LLVM backend**: Massive effort, breaks ecosystem compatibility
//!
//! # The Solution
//!
//! At guest load time:
//! 1. Scan the guest binary for LDXR/STXR/LDAXR/STLXR/CLREX instructions
//! 2. Replace each with an HVC (Hypervisor Call) instruction encoding the operation
//! 3. On HVC trap, emulate the exclusive monitor in software
//!
//! This is based on DynamoRIO's "Compare-and-Swap Simulation" strategy:
//! - On LDXR: Store (address, value) as reservation, perform regular load
//! - On STXR: Check reservation matches, compare current vs expected, CAS if matching
//!
//! Since Hyperlight guests are single-threaded, we don't need multi-vCPU coherency.
//!
//! # References
//!
//! - ARM Architecture Reference Manual: Exclusive monitors
//! - DynamoRIO: compare-and-swap simulation for ARM
//! - docs/hvf-aarch64-support.md: Full documentation

use std::sync::atomic::{AtomicU64, Ordering};

use crate::Result;

/// HVC immediate operation codes for exclusive monitor emulation.
/// These fit in 6 bits (0-63) for the HVC encoding.
/// Format: [op:6][arg1:5][rt:5] in the HVC immediate
/// - For loads: arg1 = rn (base address register)
/// - For stores: arg1 = rs (status register), rn from patch table
pub mod hvc_imm {
    // Op codes start at 0x01 to avoid collision with HVC #0 (halt)
    
    /// Loads - 0x01-0x08
    pub const LDXR_W: u64 = 0x01;
    pub const LDXR_X: u64 = 0x02;
    pub const LDAXR_W: u64 = 0x03;
    pub const LDAXR_X: u64 = 0x04;
    pub const LDXRB: u64 = 0x05;
    pub const LDXRH: u64 = 0x06;
    pub const LDAXRB: u64 = 0x07;
    pub const LDAXRH: u64 = 0x08;
    
    /// Stores - 0x11-0x18
    pub const STXR_W: u64 = 0x11;
    pub const STXR_X: u64 = 0x12;
    pub const STLXR_W: u64 = 0x13;
    pub const STLXR_X: u64 = 0x14;
    pub const STXRB: u64 = 0x15;
    pub const STXRH: u64 = 0x16;
    pub const STLXRB: u64 = 0x17;
    pub const STLXRH: u64 = 0x18;
    
    /// CLREX - 0x20
    pub const CLREX: u64 = 0x20;
}

/// Exclusive monitor state for a vCPU.
/// Tracks the current exclusive reservation.
#[derive(Debug, Default)]
pub struct ExclusiveMonitor {
    /// The reserved address (0 if no reservation)
    reserved_addr: AtomicU64,
    /// The value read during LDXR
    reserved_value: AtomicU64,
    /// The size of the reservation (1, 2, 4, or 8 bytes)
    reserved_size: AtomicU64,
}

impl ExclusiveMonitor {
    /// Create a new exclusive monitor with no reservation.
    pub fn new() -> Self {
        Self::default()
    }
    
    /// Set a reservation for an exclusive load.
    pub fn set_reservation(&self, addr: u64, value: u64, size: u64) {
        self.reserved_addr.store(addr, Ordering::SeqCst);
        self.reserved_value.store(value, Ordering::SeqCst);
        self.reserved_size.store(size, Ordering::SeqCst);
    }
    
    /// Check if a reservation exists for the given address and size.
    pub fn check_reservation(&self, addr: u64, size: u64) -> Option<u64> {
        let reserved_addr = self.reserved_addr.load(Ordering::SeqCst);
        let reserved_size = self.reserved_size.load(Ordering::SeqCst);
        
        if reserved_addr == addr && reserved_size == size {
            Some(self.reserved_value.load(Ordering::SeqCst))
        } else {
            None
        }
    }
    
    /// Clear any existing reservation.
    pub fn clear(&self) {
        self.reserved_addr.store(0, Ordering::SeqCst);
        self.reserved_value.store(0, Ordering::SeqCst);
        self.reserved_size.store(0, Ordering::SeqCst);
    }
    
    /// Get the current reservation state for debugging.
    pub fn reservation(&self) -> (u64, u64, u64) {
        (
            self.reserved_addr.load(Ordering::SeqCst),
            self.reserved_value.load(Ordering::SeqCst),
            self.reserved_size.load(Ordering::SeqCst),
        )
    }
}

/// Decoded exclusive load/store instruction.
#[derive(Debug, Clone, Copy)]
pub struct ExclusiveInstr {
    /// Whether this is a load (true) or store (false)
    pub is_load: bool,
    /// Whether this has acquire/release semantics
    pub is_acquire_release: bool,
    /// Size in bytes (1, 2, 4, or 8)
    pub size: u32,
    /// Destination/source register index (Rt)
    pub rt: u8,
    /// Base address register index (Rn)
    pub rn: u8,
    /// Status register index for stores (Rs)
    pub rs: u8,
}

/// ARM64 instruction opcodes and masks for exclusive load/store instructions.
mod encoding {
    /// Mask for the common bits in exclusive load/store
    /// Bits 29-24 must be 001000 for load/store exclusive
    pub const LDST_EXCLUSIVE_MASK: u32 = 0x3F00_0000;
    pub const LDST_EXCLUSIVE_VAL: u32 = 0x0800_0000;
    
    /// Bit positions
    pub const SIZE_SHIFT: u32 = 30;
    pub const SIZE_MASK: u32 = 0b11 << SIZE_SHIFT;
    pub const L_BIT: u32 = 1 << 22;  // 0=store, 1=load
    pub const O1_BIT: u32 = 1 << 21; // Used for ordered pair ops
    pub const RS_SHIFT: u32 = 16;
    pub const RS_MASK: u32 = 0x1F << RS_SHIFT;
    pub const O2_BIT: u32 = 1 << 23; // Pair bit
    pub const O0_BIT: u32 = 1 << 15; // Acquire/Release semantics (1=acquire for load, release for store)
    #[allow(dead_code)]
    pub const RT2_SHIFT: u32 = 10;
    #[allow(dead_code)]
    pub const RT2_MASK: u32 = 0x1F << RT2_SHIFT;
    pub const RN_SHIFT: u32 = 5;
    pub const RN_MASK: u32 = 0x1F << RN_SHIFT;
    pub const RT_MASK: u32 = 0x1F;
    
    /// CLREX instruction encoding
    pub const CLREX_MASK: u32 = 0xFFFF_F0FF;
    pub const CLREX_VAL: u32 = 0xD503_305F;
    
    /// HVC instruction encoding: 0xD4000002 | (imm16 << 5)
    pub const HVC_BASE: u32 = 0xD400_0002;
    
    /// UDF (Undefined Instruction) encoding: 0x00000000 | imm16
    /// This causes EC=0x00 (Unknown/Uncategorized) exception
    pub const UDF_BASE: u32 = 0x0000_0000;
    
    /// Encode an HVC instruction with the given immediate value.
    pub fn encode_hvc(imm16: u16) -> u32 {
        HVC_BASE | ((imm16 as u32) << 5)
    }
    
    /// Encode a UDF (undefined) instruction with the given immediate value.
    /// UDF causes EC=0x00 exception which may have different HVF behavior than HVC.
    pub fn encode_udf(imm16: u16) -> u32 {
        UDF_BASE | (imm16 as u32)
    }
}

/// Check if an instruction is a load/store exclusive instruction.
pub fn is_exclusive_instr(instr: u32) -> bool {
    // Check for load/store exclusive (bits 29-24 = 001000)
    // and ensure it's not a pair operation (o2=0)
    // Note: o0 indicates acquire/release semantics, we accept both o0=0 and o0=1
    let is_ldst_ex = (instr & encoding::LDST_EXCLUSIVE_MASK) == encoding::LDST_EXCLUSIVE_VAL;
    let is_single = (instr & encoding::O2_BIT) == 0; // Not a pair
    let is_not_ordered_pair = (instr & encoding::O1_BIT) == 0; // o1=0 for non-ordered pair
    
    is_ldst_ex && is_single && is_not_ordered_pair
}

/// Check if an instruction is CLREX.
pub fn is_clrex(instr: u32) -> bool {
    (instr & encoding::CLREX_MASK) == encoding::CLREX_VAL
}

/// Decode an exclusive load/store instruction.
pub fn decode_exclusive(instr: u32) -> Option<ExclusiveInstr> {
    if !is_exclusive_instr(instr) {
        return None;
    }
    
    let size_bits = (instr & encoding::SIZE_MASK) >> encoding::SIZE_SHIFT;
    let is_load = (instr & encoding::L_BIT) != 0;
    // o0 (bit 15) indicates acquire semantics for loads, release for stores
    let is_acquire_release = (instr & encoding::O0_BIT) != 0;
    let rs = ((instr & encoding::RS_MASK) >> encoding::RS_SHIFT) as u8;
    let rn = ((instr & encoding::RN_MASK) >> encoding::RN_SHIFT) as u8;
    let rt = (instr & encoding::RT_MASK) as u8;
    
    let size = match size_bits {
        0b00 => 1, // byte
        0b01 => 2, // halfword
        0b10 => 4, // word
        0b11 => 8, // doubleword
        _ => return None,
    };
    
    Some(ExclusiveInstr {
        is_load,
        is_acquire_release,
        size,
        rt,
        rn,
        rs,
    })
}

/// Get the HVC immediate value for a decoded exclusive instruction.
pub fn get_hvc_imm_for_exclusive(decoded: &ExclusiveInstr) -> u64 {
    match (decoded.is_load, decoded.is_acquire_release, decoded.size) {
        // Loads
        (true, false, 1) => hvc_imm::LDXRB,
        (true, false, 2) => hvc_imm::LDXRH,
        (true, false, 4) => hvc_imm::LDXR_W,
        (true, false, 8) => hvc_imm::LDXR_X,
        (true, true, 1) => hvc_imm::LDAXRB,
        (true, true, 2) => hvc_imm::LDAXRH,
        (true, true, 4) => hvc_imm::LDAXR_W,
        (true, true, 8) => hvc_imm::LDAXR_X,
        // Stores
        (false, false, 1) => hvc_imm::STXRB,
        (false, false, 2) => hvc_imm::STXRH,
        (false, false, 4) => hvc_imm::STXR_W,
        (false, false, 8) => hvc_imm::STXR_X,
        (false, true, 1) => hvc_imm::STLXRB,
        (false, true, 2) => hvc_imm::STLXRH,
        (false, true, 4) => hvc_imm::STLXR_W,
        (false, true, 8) => hvc_imm::STLXR_X,
        _ => 0, // Invalid
    }
}

/// Information about a patched instruction for restoration if needed.
#[derive(Debug, Clone)]
pub struct PatchInfo {
    /// Offset in the binary where the patch was applied
    pub offset: usize,
    /// Original instruction that was replaced
    pub original: u32,
    /// The replacement HVC instruction
    pub replacement: u32,
    /// Decoded information about the original instruction
    pub decoded: ExclusiveInstr,
}

/// Use UDF instead of HVC for exclusive instruction emulation.
/// This is an experiment to see if UDF has different HVF behavior.
/// NOTE: UDF doesn't work - it's delivered to the guest as an exception, not a VM exit.
const USE_UDF_INSTEAD_OF_HVC: bool = false;

/// Encode an instruction for exclusive emulation (HVC or UDF based on flag).
fn encode_trap_instruction(imm16: u16) -> u32 {
    if USE_UDF_INSTEAD_OF_HVC {
        encoding::encode_udf(imm16)
    } else {
        encoding::encode_hvc(imm16)
    }
}

/// Scan a code region for exclusive load/store instructions and patch them with trap calls.
/// 
/// # Arguments
/// * `code` - Mutable slice of the code region to patch
/// * `base_offset` - Base offset of this code region (for reporting)
/// 
/// # Returns
/// Vector of patch information for all patched instructions.
pub fn patch_exclusive_instructions(code: &mut [u8], base_offset: usize) -> Vec<PatchInfo> {
    let mut patches = Vec::new();
    
    // Instructions are 4 bytes, aligned
    if code.len() < 4 {
        return patches;
    }
    
    for offset in (0..code.len() - 3).step_by(4) {
        // Read instruction as little-endian u32
        let instr = u32::from_le_bytes([
            code[offset],
            code[offset + 1],
            code[offset + 2],
            code[offset + 3],
        ]);
        
        // Check for CLREX
        if is_clrex(instr) {
            let trap = encode_trap_instruction(hvc_imm::CLREX as u16);
            let trap_bytes = trap.to_le_bytes();
            code[offset..offset + 4].copy_from_slice(&trap_bytes);
            
            patches.push(PatchInfo {
                offset: base_offset + offset,
                original: instr,
                replacement: trap,
                decoded: ExclusiveInstr {
                    is_load: false,
                    is_acquire_release: false,
                    size: 0,
                    rt: 0,
                    rn: 0,
                    rs: 0,
                },
            });
            continue;
        }
        
        // Check for exclusive load/store
        if let Some(decoded) = decode_exclusive(instr) {
            let hvc_imm = get_hvc_imm_for_exclusive(&decoded);
            if hvc_imm == 0 {
                continue;
            }
            
            // The HVC encodes: operation type in immediate, original instruction info preserved
            // We need to pass Rt, Rn, Rs through registers. The convention is:
            // - HVC immediate identifies the operation type
            // - X16 = original instruction (so we can extract register indices)
            // - The HVC handler reads X16 to get Rt, Rn, Rs
            //
            // However, we can't insert additional instructions without breaking alignment.
            // Instead, we encode Rt, Rn, Rs into the HVC immediate:
            // Bits 15:11 = Rn, Bits 10:6 = Rt, Bits 5:1 = Rs (for stores), Bit 0 reserved
            //
            // Actually, simpler: encode the original instruction's register fields in X16
            // by having the guest code set X16 before each patched instruction.
            // But that's intrusive.
            //
            // Simplest solution: Use a two-instruction sequence:
            // 1. MOV X16, #(original_instr & 0xFFFF) or similar
            // 2. HVC #operation_type
            //
            // But we can only replace one instruction. So we use a different approach:
            // The HVC immediate encodes the operation, and we store the original instruction
            // in a side table that the hypervisor can look up by PC.
            //
            // Actually, the cleanest solution: encode register indices in the HVC immediate.
            // HVC immediate is 16 bits. We need:
            // - 8 bits for operation type (256 values, we only need ~20)
            // - 5 bits for Rt
            // - 5 bits for Rn (for loads) or Rs (for stores, Rn can often be inferred)
            //
            // Format: [op:8][rn:5][rt:5] for loads
            // Format: [op:8][rs:5][rt:5] for stores (we also need Rn, but we're out of bits)
            //
            // New format for stores: [op:4][rs:4][rn:4][rt:4] - loses some register flexibility
            // OR: we accept that stores need Rn from the monitor state (which has it from the load)
            //
            // Let's use: [op:8][arg1:4][arg2:4] where:
            // - For loads: arg1 = Rn (lower 4 bits), arg2 = Rt (lower 4 bits)
            // - For stores: arg1 = Rs (lower 4 bits), arg2 = Rt (lower 4 bits)
            //   (Rn comes from monitor state from the prior load)
            //
            // This limits us to registers X0-X15 for the encoded args, which might be limiting.
            // Better: use full 5-bit encoding and sacrifice some op bits.
            //
            // Final format: [op:6][rn/rs:5][rt:5]
            // - op: 6 bits = 64 operations (more than enough)
            // - rn/rs: 5 bits = X0-X30 + SP
            // - rt: 5 bits = X0-X30 + XZR
            
            let op = (hvc_imm & 0x3F) as u16; // 6 bits for operation
            let arg1 = if decoded.is_load { decoded.rn } else { decoded.rs };
            let trap_immediate = (op << 10) | ((arg1 as u16 & 0x1F) << 5) | (decoded.rt as u16 & 0x1F);
            
            // For stores, we also need Rn. Store it in the upper bits if we have room,
            // or use a separate mechanism. Actually, for single-threaded guests,
            // the Rn from the most recent load should match the store.
            // We'll verify this in the emulator.
            
            // Actually, we need Rn for stores too. Rethink the encoding:
            // Use two bytes for the trap: one via immediate, one passed via convention.
            // OR: Accept that we need more info and use a lookup table by PC.
            
            // For now, let's use the lookup table approach - store full patch info
            // and have the hypervisor look up by (PC - 4) after the trap.
            
            let trap = encode_trap_instruction(trap_immediate);
            let trap_bytes = trap.to_le_bytes();
            code[offset..offset + 4].copy_from_slice(&trap_bytes);
            
            patches.push(PatchInfo {
                offset: base_offset + offset,
                original: instr,
                replacement: trap,
                decoded,
            });
        }
    }
    
    patches
}

/// Result of handling an exclusive monitor HVC.
#[derive(Debug)]
pub enum ExclusiveHvcResult {
    /// Load completed, value should be written to Rt
    LoadComplete { rt: u8, value: u64 },
    /// Store completed, status (0=success, 1=fail) should be written to Rs
    StoreComplete { rs: u8, status: u32 },
    /// Monitor cleared
    Cleared,
}

/// Handle an HVC call for exclusive monitor emulation.
/// 
/// # Arguments
/// * `monitor` - The exclusive monitor state
/// * `hvc_imm` - The HVC immediate value (from ESR)
/// * `patch_info` - Information about the patched instruction
/// * `host_mem_base` - Base address of guest memory in host address space
/// * `read_reg` - Closure to read a guest register
/// * `read_mem` - Closure to read guest memory (returns value at address for given size)
/// 
/// # Returns
/// The result of the emulation, indicating what register to update.
pub fn handle_exclusive_hvc<F, G>(
    monitor: &ExclusiveMonitor,
    patch_info: &PatchInfo,
    read_reg: F,
    read_mem: G,
) -> Result<ExclusiveHvcResult>
where
    F: Fn(u8) -> Result<u64>,
    G: Fn(u64, u32) -> Result<u64>,
{
    let decoded = &patch_info.decoded;
    
    // Handle CLREX
    if decoded.size == 0 {
        monitor.clear();
        return Ok(ExclusiveHvcResult::Cleared);
    }
    
    if decoded.is_load {
        // LDXR/LDAXR: Read the address from Rn, load the value, set reservation
        let addr = read_reg(decoded.rn)?;
        let value = read_mem(addr, decoded.size)?;
        
        // Set the reservation
        monitor.set_reservation(addr, value, decoded.size as u64);
        
        Ok(ExclusiveHvcResult::LoadComplete {
            rt: decoded.rt,
            value,
        })
    } else {
        // STXR/STLXR: Check reservation, perform CAS if valid
        let addr = read_reg(decoded.rn)?;
        let new_value = read_reg(decoded.rt)?;
        
        // Check if we have a valid reservation for this address
        let status = if let Some(expected) = monitor.check_reservation(addr, decoded.size as u64) {
            // We have a reservation. Since we're single-threaded and there's no
            // concurrent access, the store should succeed if the value hasn't changed.
            let current = read_mem(addr, decoded.size)?;
            
            if current == expected {
                // Value unchanged, store succeeds
                // Note: The actual store will be performed by the caller
                // after this function returns, using the stored value.
                0 // Success
            } else {
                // Value changed (shouldn't happen in single-threaded, but handle it)
                1 // Failure
            }
        } else {
            // No valid reservation
            1 // Failure
        };
        
        // Clear the reservation after store attempt
        monitor.clear();
        
        Ok(ExclusiveHvcResult::StoreComplete {
            rs: decoded.rs,
            status,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    
    #[test]
    fn test_decode_ldxr_w() {
        // LDXR W0, [X1] - size=10, o2=0, L=1, o1=0, Rs=11111, o0=0, Rt2=11111, Rn=00001, Rt=00000
        // o0=0 means byte at offset 1 should have bit 7 = 0, so 0x7C not 0xFC
        let instr: u32 = 0x885F_7C20;
        assert!(is_exclusive_instr(instr));
        
        let decoded = decode_exclusive(instr).unwrap();
        assert!(decoded.is_load);
        assert!(!decoded.is_acquire_release);  // o0=0
        assert_eq!(decoded.size, 4);
        assert_eq!(decoded.rt, 0);
        assert_eq!(decoded.rn, 1);
    }
    
    #[test]
    fn test_decode_stxr_w() {
        // STXR W2, W0, [X1] = 0x8800_7C20
        // size=10, o2=0, L=0, o1=0, Rs=00010, o0=0, Rt2=11111, Rn=00001, Rt=00000
        let instr: u32 = 0x8802_7C20;
        assert!(is_exclusive_instr(instr));
        
        let decoded = decode_exclusive(instr).unwrap();
        assert!(!decoded.is_load);
        assert!(!decoded.is_acquire_release);
        assert_eq!(decoded.size, 4);
        assert_eq!(decoded.rt, 0);
        assert_eq!(decoded.rn, 1);
        assert_eq!(decoded.rs, 2);
    }
    
    #[test]
    fn test_decode_ldaxr_x() {
        // LDAXR X0, [X1] - size=11, o2=0, L=1, o1=0, Rs=11111, o0=1, Rt2=11111, Rn=00001, Rt=00000
        // o0=1 is at bit 15, so byte at offset 1 should have bit 7 = 1 (0xFC not 0x7C)
        let instr: u32 = 0xC85FFC20;
        assert!(is_exclusive_instr(instr));
        
        let decoded = decode_exclusive(instr).unwrap();
        assert!(decoded.is_load);
        assert!(decoded.is_acquire_release);  // o0=1
        assert_eq!(decoded.size, 8);
        assert_eq!(decoded.rt, 0);
        assert_eq!(decoded.rn, 1);
    }
    
    #[test]
    fn test_decode_ldaxrb_real() {
        // From the actual binary: ldaxrb w8, [x19] = 0x085ffe68
        let instr: u32 = 0x085ffe68;
        assert!(is_exclusive_instr(instr));
        
        let decoded = decode_exclusive(instr).unwrap();
        assert!(decoded.is_load);
        assert!(decoded.is_acquire_release);  // o0=1 (bit 15 is set in 0xfe)
        assert_eq!(decoded.size, 1);
        assert_eq!(decoded.rt, 8);
        assert_eq!(decoded.rn, 19);
    }
    
    #[test]
    fn test_decode_stlxr_x_real() {
        // From the actual binary: stlxr w10, x9, [x8] = 0xc80afd09
        let instr: u32 = 0xc80afd09;
        assert!(is_exclusive_instr(instr));
        
        let decoded = decode_exclusive(instr).unwrap();
        assert!(!decoded.is_load);
        assert!(decoded.is_acquire_release);  // o0=1 (bit 15 is set in 0xfd)
        assert_eq!(decoded.size, 8);
        assert_eq!(decoded.rt, 9);
        assert_eq!(decoded.rn, 8);
        assert_eq!(decoded.rs, 10);
    }
    
    #[test]
    fn test_decode_ldxrb() {
        // LDXRB W0, [X1] - size=00, o2=0, L=1, o1=0, Rs=11111, o0=0
        // o0=0 means byte at offset 1 should have bit 7 = 0, so 0x7C not 0xFC
        let instr: u32 = 0x085F_7C20;
        assert!(is_exclusive_instr(instr));
        
        let decoded = decode_exclusive(instr).unwrap();
        assert!(decoded.is_load);
        assert!(!decoded.is_acquire_release);  // o0=0
        assert_eq!(decoded.size, 1);
        assert_eq!(decoded.rt, 0);
        assert_eq!(decoded.rn, 1);
    }
    
    #[test]
    fn test_is_clrex() {
        // CLREX = 0xD503_305F
        assert!(is_clrex(0xD503_305F));
        // CLREX with different CRm (imm4) should also match
        assert!(is_clrex(0xD503_315F)); // CRm=1
        assert!(is_clrex(0xD503_3F5F)); // CRm=15
    }
    
    #[test]
    fn test_hvc_encoding() {
        let hvc = encoding::encode_hvc(0x100);
        // HVC #0x100 = 0xD400_2002
        assert_eq!(hvc, 0xD400_2002);
    }
    
    #[test]
    fn test_exclusive_monitor() {
        let monitor = ExclusiveMonitor::new();
        
        // Initially no reservation
        assert!(monitor.check_reservation(0x1000, 4).is_none());
        
        // Set a reservation
        monitor.set_reservation(0x1000, 42, 4);
        assert_eq!(monitor.check_reservation(0x1000, 4), Some(42));
        
        // Different address - no match
        assert!(monitor.check_reservation(0x2000, 4).is_none());
        
        // Different size - no match
        assert!(monitor.check_reservation(0x1000, 8).is_none());
        
        // Clear
        monitor.clear();
        assert!(monitor.check_reservation(0x1000, 4).is_none());
    }
    
    /// Test that patches the exact instruction sequence from the buddy allocator.
    /// This replicates the failing scenario where there are TWO code paths to acquire the lock:
    /// 1. Fast path: LDAXRB -> cbz -> STXRB (if lock was free)
    /// 2. Slow path: LDAXRB -> cbnz -> spin loop -> LDAXRB -> STXRB
    /// 
    /// The allocator code from the binary:
    /// 31dd4: ldaxrb w9, [x0]       ; First load-acquire exclusive
    /// 31dd8: mov    x8, x0
    /// 31ddc: cbz    w9, 0x31f10    ; If free, jump to fast path store
    /// ...
    /// 31df8: ldaxrb w10, [x8]      ; Second load-acquire (in spin loop)
    /// ...
    /// 31e00: stxrb  w10, w9, [x8]  ; Slow path store
    /// ...
    /// 31f10: mov    w9, #0x1
    /// 31f14: stxrb  w10, w9, [x8]  ; FAST PATH STORE - must also be patched!
    /// 31f18: cbnz   w10, 0x31de4
    #[test]
    fn test_patch_allocator_lock_sequence() {
        // Create a buffer with the exact instruction sequence from the allocator
        // This is the critical part that was failing - two STXRB instructions in different paths
        let mut code: Vec<u8> = Vec::new();
        
        // Offset 0x0: ldaxrb w9, [x0] = 0x085ffc09
        code.extend_from_slice(&0x085ffc09u32.to_le_bytes());
        
        // Offset 0x4: mov x8, x0 = 0xaa0003e8 (not exclusive - should NOT be patched)
        code.extend_from_slice(&0xaa0003e8u32.to_le_bytes());
        
        // Offset 0x8: cbz w9, +0x134 = 0x340009a9 (not exclusive)
        code.extend_from_slice(&0x340009a9u32.to_le_bytes());
        
        // Offset 0xC: clrex = 0xd5033f5f
        code.extend_from_slice(&0xd5033f5fu32.to_le_bytes());
        
        // Offset 0x10: mov w9, #1 = 0x52800029 (not exclusive)
        code.extend_from_slice(&0x52800029u32.to_le_bytes());
        
        // Offset 0x14: b +4 = 0x14000002 (not exclusive)
        code.extend_from_slice(&0x14000002u32.to_le_bytes());
        
        // Offset 0x18: isb = 0xd5033fdf (not exclusive)
        code.extend_from_slice(&0xd5033fdfu32.to_le_bytes());
        
        // Offset 0x1C: ldrb w10, [x8] = 0x3940010a (NOT exclusive - regular load)
        code.extend_from_slice(&0x3940010au32.to_le_bytes());
        
        // Offset 0x20: cbnz w10, -8 = 0x35ffffca (not exclusive)
        code.extend_from_slice(&0x35ffffcau32.to_le_bytes());
        
        // Offset 0x24: ldaxrb w10, [x8] = 0x085ffd0a (second load-acquire in slow path)
        code.extend_from_slice(&0x085ffd0au32.to_le_bytes());
        
        // Offset 0x28: cbnz w10, -0x48 = 0x35ffff2a (not exclusive)
        code.extend_from_slice(&0x35ffff2au32.to_le_bytes());
        
        // Offset 0x2C: stxrb w10, w9, [x8] = 0x080a7d09 (SLOW PATH STORE)
        code.extend_from_slice(&0x080a7d09u32.to_le_bytes());
        
        // Add some padding to simulate the distance to the fast path
        // (50 NOPs = 200 bytes, so fast path store will be at 0x30 + 200 = 0xF8)
        for _ in 0..50 {
            code.extend_from_slice(&0xd503201fu32.to_le_bytes()); // NOP
        }
        
        // Offset 0xF8: mov w9, #1 
        code.extend_from_slice(&0x52800029u32.to_le_bytes());
        
        // Offset 0xFC: stxrb w10, w9, [x8] = 0x080a7d09 (FAST PATH STORE - MUST BE PATCHED!)
        code.extend_from_slice(&0x080a7d09u32.to_le_bytes());
        
        // Offset 0x100: cbnz w10, ... (not exclusive)
        code.extend_from_slice(&0x35fff66au32.to_le_bytes());
        
        // Patch the code
        let patches = patch_exclusive_instructions(&mut code, 0);
        
        // Verify we got the expected patches
        // Should have:
        // - 1 LDAXRB at offset 0x0
        // - 1 CLREX at offset 0xC
        // - 1 LDAXRB at offset 0x24
        // - 1 STXRB at offset 0x2C (slow path)
        // - 1 STXRB at offset 0xFC (fast path)
        assert_eq!(patches.len(), 5, "Expected 5 patches (2 LDAXRB, 1 CLREX, 2 STXRB)");
        
        // Verify each patch
        let mut found_ldaxrb_0 = false;
        let mut found_clrex = false;
        let mut found_ldaxrb_24 = false;
        let mut found_stxrb_slow = false;
        let mut found_stxrb_fast = false;
        
        for patch in &patches {
            match patch.offset {
                0x0 => {
                    assert!(patch.decoded.is_load, "0x0 should be a load");
                    assert!(patch.decoded.is_acquire_release, "0x0 should be acquire");
                    assert_eq!(patch.decoded.size, 1, "0x0 should be byte-sized");
                    found_ldaxrb_0 = true;
                }
                0xC => {
                    assert_eq!(patch.decoded.size, 0, "0xC should be CLREX (size=0)");
                    found_clrex = true;
                }
                0x24 => {
                    assert!(patch.decoded.is_load, "0x24 should be a load");
                    assert!(patch.decoded.is_acquire_release, "0x24 should be acquire");
                    assert_eq!(patch.decoded.size, 1, "0x24 should be byte-sized");
                    found_ldaxrb_24 = true;
                }
                0x2C => {
                    assert!(!patch.decoded.is_load, "0x2C should be a store");
                    assert!(!patch.decoded.is_acquire_release, "0x2C should not be release");
                    assert_eq!(patch.decoded.size, 1, "0x2C should be byte-sized");
                    assert_eq!(patch.decoded.rs, 10, "0x2C status reg should be W10");
                    assert_eq!(patch.decoded.rt, 9, "0x2C value reg should be W9");
                    assert_eq!(patch.decoded.rn, 8, "0x2C base reg should be X8");
                    found_stxrb_slow = true;
                }
                0xFC => {
                    assert!(!patch.decoded.is_load, "0xFC should be a store (fast path)");
                    assert!(!patch.decoded.is_acquire_release, "0xFC should not be release");
                    assert_eq!(patch.decoded.size, 1, "0xFC should be byte-sized");
                    assert_eq!(patch.decoded.rs, 10, "0xFC status reg should be W10");
                    assert_eq!(patch.decoded.rt, 9, "0xFC value reg should be W9");
                    assert_eq!(patch.decoded.rn, 8, "0xFC base reg should be X8");
                    found_stxrb_fast = true;
                }
                other => panic!("Unexpected patch at offset {:#x}", other),
            }
        }
        
        assert!(found_ldaxrb_0, "Missing LDAXRB patch at 0x0");
        assert!(found_clrex, "Missing CLREX patch at 0xC");
        assert!(found_ldaxrb_24, "Missing LDAXRB patch at 0x24");
        assert!(found_stxrb_slow, "Missing STXRB patch at 0x2C (slow path)");
        assert!(found_stxrb_fast, "Missing STXRB patch at 0xFC (fast path) - THIS WAS THE SUSPECTED BUG!");
    }
    
    /// Test decoding of the exact STXRB instruction that was failing.
    /// stxrb w10, w9, [x8] = 0x080a7d09
    #[test]
    fn test_decode_stxrb_allocator() {
        let instr: u32 = 0x080a7d09;
        
        // First verify it's recognized as exclusive
        assert!(is_exclusive_instr(instr), "STXRB should be recognized as exclusive");
        
        // Then verify decoding
        let decoded = decode_exclusive(instr).expect("Should decode STXRB");
        assert!(!decoded.is_load, "STXRB should be a store");
        assert!(!decoded.is_acquire_release, "STXRB should not have release semantics");
        assert_eq!(decoded.size, 1, "STXRB should be byte-sized");
        assert_eq!(decoded.rs, 10, "Status register should be W10");
        assert_eq!(decoded.rt, 9, "Value register should be W9");
        assert_eq!(decoded.rn, 8, "Base register should be X8");
    }
    
    /// Test that STXRB with different register encodings from the real binary are all detected.
    #[test]
    fn test_decode_all_stxrb_variants() {
        // All STXRB instructions from the actual binary:
        let stxrb_instructions = [
            (0x080a7e69, 10, 9, 19),  // stxrb w10, w9, [x19]
            (0x080a7d09, 10, 9, 8),   // stxrb w10, w9, [x8]
            (0x08097c08, 9, 8, 0),    // stxrb w9, w8, [x0]
            (0x080b7d16, 11, 22, 8),  // stxrb w11, w22, [x8]
        ];
        
        for (instr, expected_rs, expected_rt, expected_rn) in stxrb_instructions {
            assert!(is_exclusive_instr(instr), "Instruction {:#x} should be exclusive", instr);
            
            let decoded = decode_exclusive(instr)
                .unwrap_or_else(|| panic!("Should decode {:#x}", instr));
            
            assert!(!decoded.is_load, "{:#x} should be a store", instr);
            assert_eq!(decoded.size, 1, "{:#x} should be byte-sized", instr);
            assert_eq!(decoded.rs, expected_rs, "{:#x} wrong Rs", instr);
            assert_eq!(decoded.rt, expected_rt, "{:#x} wrong Rt", instr);
            assert_eq!(decoded.rn, expected_rn, "{:#x} wrong Rn", instr);
        }
    }
}
