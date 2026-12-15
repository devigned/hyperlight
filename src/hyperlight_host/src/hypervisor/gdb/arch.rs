// SPDX-License-Identifier: Apache-2.0
// Copyright 2025 The Hyperlight Authors.

//! Architecture-specific constants, stop-reason classification, and Stage-1 GVA
//! translation for guest GDB debugging on `x86_64` and `aarch64`.

use std::cell::RefCell;
use std::ops::Range;

use hyperlight_common::vmem::{self, MappingKind, PAGE_SIZE};

use super::DebugError;
#[cfg(target_arch = "x86_64")]
use super::VcpuStopReason;
use crate::hypervisor::virtual_machine::RegisterError;

/// Errors that can occur when determining the vCPU stop reason
#[derive(Debug, thiserror::Error)]
pub enum VcpuStopReasonError {
    #[error("Failed to get registers: {0}")]
    GetRegs(#[from] RegisterError),
    #[error("Failed to remove hardware breakpoint: {0}")]
    RemoveHwBreakpoint(#[from] DebugError),
}

/// Maximum number of supported hardware breakpoints
pub(crate) const MAX_NO_OF_HW_BP: usize = 4;

#[cfg(target_arch = "x86_64")]
pub(crate) const DB_EX_ID: u32 = 1;
#[cfg(target_arch = "x86_64")]
pub(crate) const BP_EX_ID: u32 = 3;
#[cfg(target_arch = "x86_64")]
pub(crate) const SW_BP_SIZE: usize = 1;
#[cfg(target_arch = "x86_64")]
pub(crate) const SW_BP_OP: u8 = 0xCC;
#[cfg(target_arch = "x86_64")]
pub(crate) const SW_BP: [u8; SW_BP_SIZE] = [SW_BP_OP];
#[cfg(target_arch = "x86_64")]
pub(crate) const DR6_BS_FLAG_POS: usize = 14;
#[cfg(target_arch = "x86_64")]
pub(crate) const DR6_BS_FLAG_MASK: u64 = 1 << DR6_BS_FLAG_POS;
#[cfg(target_arch = "x86_64")]
pub(crate) const DR6_HW_BP_FLAGS_POS: usize = 0;
#[cfg(target_arch = "x86_64")]
pub(crate) const DR6_HW_BP_FLAGS_MASK: u64 = 0x0F << DR6_HW_BP_FLAGS_POS;

/// AArch64 `BRK #0` (`0xd420_0000`, little-endian).
#[cfg(target_arch = "aarch64")]
pub(crate) const SW_BP_SIZE: usize = 4;
#[cfg(target_arch = "aarch64")]
pub(crate) const SW_BP: [u8; SW_BP_SIZE] = 0xd420_0000_u32.to_le_bytes();

#[cfg(target_arch = "x86_64")]
pub(crate) fn vcpu_stop_reason(
    vm: &dyn super::DebuggableVm,
    dr6: u64,
    exception: u32,
) -> std::result::Result<VcpuStopReason, VcpuStopReasonError> {
    let crate::hypervisor::regs::CommonRegisters { rip, .. } = vm.regs()?;
    if DB_EX_ID == exception {
        if dr6 & DR6_BS_FLAG_MASK != 0 {
            return Ok(VcpuStopReason::DoneStep);
        }
        if DR6_HW_BP_FLAGS_MASK & dr6 != 0 {
            return Ok(VcpuStopReason::HwBp);
        }
    }

    if BP_EX_ID == exception {
        return Ok(VcpuStopReason::SwBp);
    }

    tracing::error!(
        "vCPU debug exit with unknown reason: rip={rip:#x} dr6={dr6:#x} exception={exception}"
    );
    Ok(VcpuStopReason::Unknown)
}

/// Translate `gva` to `gpa` by walking the guest Stage-1 page tables rooted at `root_pt`
/// using `resolve_gpa` to read 4 KiB physical page-table frames.
#[cfg_attr(
    not(any(all(kvm, target_arch = "x86_64"), all(hvf, target_arch = "aarch64"))),
    allow(dead_code)
)]
pub(crate) fn translate_stage1_gva(
    root_pt: u64,
    gva: u64,
    resolve_gpa: impl Fn(u64, usize) -> Option<Range<usize>>,
) -> std::result::Result<u64, DebugError> {
    struct PtWalk<F> {
        root: u64,
        resolve_gpa: F,
        cache: RefCell<(u64, [u8; PAGE_SIZE])>,
    }

    impl<F> core::convert::AsRef<PtWalk<F>> for PtWalk<F> {
        fn as_ref(&self) -> &Self {
            self
        }
    }

    impl<F> vmem::TableReadOps for PtWalk<F>
    where
        F: Fn(u64, usize) -> Option<Range<usize>>,
    {
        type TableAddr = u64;

        fn entry_addr(addr: u64, offset: u64) -> u64 {
            addr + offset
        }

        unsafe fn read_entry(&self, addr: u64) -> vmem::PageTableEntry {
            let page = addr & !(PAGE_SIZE as u64 - 1);
            let Ok(offset) = usize::try_from(addr - page) else {
                return 0;
            };
            let mut cache = self.cache.borrow_mut();
            if cache.0 != page {
                cache.0 = u64::MAX;
                let Some(host) = (self.resolve_gpa)(page, PAGE_SIZE) else {
                    return 0;
                };
                // SAFETY: `resolve_gpa` returns a live `PAGE_SIZE`-byte host mapping
                // while all vCPUs of the partition are stopped.
                let slice =
                    unsafe { std::slice::from_raw_parts(host.start as *const u8, PAGE_SIZE) };
                cache.1.copy_from_slice(slice);
                cache.0 = page;
            }
            let Some(bytes) = cache
                .1
                .get(offset..offset + size_of::<vmem::PageTableEntry>())
            else {
                return 0;
            };
            vmem::PageTableEntry::from_le_bytes(bytes.try_into().unwrap())
        }

        #[allow(clippy::unnecessary_cast)]
        fn to_phys(addr: u64) -> vmem::PhysAddr {
            addr as vmem::PhysAddr
        }

        #[allow(clippy::unnecessary_cast)]
        fn from_phys(addr: vmem::PhysAddr) -> u64 {
            addr as u64
        }

        fn root_table(&self) -> u64 {
            self.root
        }
    }

    #[cfg(target_arch = "x86_64")]
    {
        let top = (gva >> 47) & 0x1ffff;
        if top != 0 && top != 0x1ffff {
            return Err(DebugError::TranslateGva(gva));
        }
    }
    #[cfg(target_arch = "aarch64")]
    if (gva >> 48) != 0 {
        return Err(DebugError::TranslateGva(gva));
    }

    let page_gva = gva & !(PAGE_SIZE as u64 - 1);
    let page_off = gva - page_gva;
    let walker = PtWalk {
        root: root_pt,
        resolve_gpa,
        cache: RefCell::new((u64::MAX, [0u8; PAGE_SIZE])),
    };
    // SAFETY: Debugger queries run only while vCPUs are stopped, keeping Stage-1 tables immutable.
    let mut iter = unsafe { vmem::virt_to_phys(&walker, page_gva, PAGE_SIZE as u64) };
    let Some(mapping) = iter.next() else {
        return Err(DebugError::TranslateGva(gva));
    };
    match mapping.kind {
        MappingKind::Basic(_) | MappingKind::Cow(_) => mapping
            .phys_base
            .checked_add(page_off)
            .ok_or(DebugError::TranslateGva(gva)),
        MappingKind::Unmapped | MappingKind::Mmio(_) | MappingKind::ZeroInit(_) => {
            Err(DebugError::TranslateGva(gva))
        }
    }
}
