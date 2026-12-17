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
#[cfg_attr(not(smp_backend), allow(dead_code))]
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

#[cfg(test)]
mod tests {
    use hyperlight_common::vmem::{BasicMapping, TableOps, TableReadOps};

    use super::*;
    use crate::mem::mgr::GuestPageTableBuffer;

    fn write_raw_desc(pt_buf: &GuestPageTableBuffer, table_gpa: u64, idx: usize, entry: u64) {
        let slot = GuestPageTableBuffer::entry_addr(table_gpa, (idx * 8) as u64);
        unsafe { pt_buf.write_entry(slot, entry) };
    }

    #[test]
    fn translate_stage1_gva_resolves_nonzero_offsets_in_2m_and_1g_blocks() {
        let pt_base = 0x10_0000u64;
        let pt_buf = GuestPageTableBuffer::new(pt_base as usize);

        // Map a standard 4 KiB page at `0x001f_f000` -> `0x0fff_f000` so L0/PML4 -> L1/PDPT -> L2/PD exist.
        unsafe {
            vmem::map(
                &pt_buf,
                vmem::Mapping {
                    phys_base: 0x0fff_f000,
                    virt_base: 0x001f_f000,
                    len: PAGE_SIZE as u64,
                    kind: MappingKind::Basic(BasicMapping {
                        readable: true,
                        writable: false,
                        executable: true,
                    }),
                },
            );
        }

        let root = pt_buf.root_table();
        let l1_gpa = unsafe { pt_buf.read_entry(root) } & vmem::PTE_ADDR_MASK;
        let l2_gpa = unsafe { pt_buf.read_entry(l1_gpa) } & vmem::PTE_ADDR_MASK;

        #[cfg(target_arch = "x86_64")]
        let (good_2m, bad_2m, good_1g, bad_1g) = (
            0x2000_0000u64 | (1 << 7) | 1,             // 2 MiB PS=1 at PD[1]
            0x2000_0000u64 | (1 << 7) | (1 << 13) | 1, // Reserved bit 13 set on 2 MiB PDE
            0x8000_0000u64 | (1 << 7) | 1,             // 1 GiB PS=1 at PDPT[1]
            0x8000_0000u64 | (1 << 7) | (1 << 20) | 1, // Reserved bit 20 set on 1 GiB PDPTE
        );
        #[cfg(target_arch = "aarch64")]
        let (good_2m, bad_2m, good_1g, bad_1g) = (
            0x2000_0000u64 | (1 << 16) | (1 << 10) | 0b01, // 2 MiB Block (with nT bit 16) at L2[1]
            0x2000_0000u64 | (1 << 17) | (1 << 10) | 0b01, // Reserved bit 17 set on L2 Block
            0x8000_0000u64 | (1 << 10) | 0b01,             // 1 GiB Block at L1[1]
            0x8000_0000u64 | (1 << 25) | (1 << 10) | 0b01, // Reserved bit 25 set on L1 Block
        );

        // PD[1] / L2[1]: `[0x0020_0000, 0x0040_0000)` -> valid 2 MiB block at GPA `0x2000_0000`.
        // PD[2] / L2[2]: `[0x0040_0000, 0x0060_0000)` -> reserved-bit-corrupted 2 MiB block.
        // PDPT[1] / L1[1]: `[0x4000_0000, 0x8000_0000)` -> valid 1 GiB block at GPA `0x8000_0000`.
        // PDPT[2] / L1[2]: `[0x8000_0000, 0xc000_0000)` -> reserved-bit-corrupted 1 GiB block.
        write_raw_desc(&pt_buf, l2_gpa, 1, good_2m);
        write_raw_desc(&pt_buf, l2_gpa, 2, bad_2m);
        write_raw_desc(&pt_buf, l1_gpa, 1, good_1g);
        write_raw_desc(&pt_buf, l1_gpa, 2, bad_1g);

        let pt_bytes = pt_buf.into_bytes();
        let base_ptr = pt_bytes.as_ptr() as usize;
        let resolve = |gpa: u64, len: usize| -> Option<Range<usize>> {
            let off = gpa
                .checked_sub(pt_base)
                .and_then(|d| usize::try_from(d).ok())?;
            let end = off.checked_add(len)?;
            (end <= pt_bytes.len()).then_some(base_ptr + off..base_ptr + end)
        };

        // 4 KiB neighbor right below 2 MiB block:
        assert_eq!(
            translate_stage1_gva(root, 0x001f_fabc, resolve).unwrap(),
            0x0fff_fabc
        );
        // Non-zero page + byte offsets inside the 2 MiB block (`[0x0020_0000, 0x0040_0000)`):
        assert_eq!(
            translate_stage1_gva(root, 0x0020_0042, resolve).unwrap(),
            0x2000_0042
        );
        assert_eq!(
            translate_stage1_gva(root, 0x0021_37a9, resolve).unwrap(),
            0x2001_37a9
        );
        assert_eq!(
            translate_stage1_gva(root, 0x003f_fdef, resolve).unwrap(),
            0x201f_fdef
        );
        // Non-zero page + byte offset inside the 1 GiB block (`[0x4000_0000, 0x8000_0000)`):
        assert_eq!(
            translate_stage1_gva(root, 0x5234_5678, resolve).unwrap(),
            0x9234_5678
        );
        // Reserved-bit entries must fail translation rather than silently masking:
        assert!(matches!(
            translate_stage1_gva(root, 0x0041_2345, resolve),
            Err(DebugError::TranslateGva(0x0041_2345))
        ));
        assert!(matches!(
            translate_stage1_gva(root, 0x8123_4567, resolve),
            Err(DebugError::TranslateGva(0x8123_4567))
        ));
    }
}
