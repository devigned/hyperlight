// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The Hyperlight Authors.

use super::SmpSandbox;
use crate::{Result, new_error};

pub(in super::super) const ELF_SHA256: &str =
    "c45da28cc0046cceb8c8aa06b8d32348e67b583362fcf955d0eea82d20bbe1cc";
const LINK_BASE: usize = 0x4000;
const WRITABLE: usize = 0x131000;
const WRITABLE_BYTES: usize = 0x2c9000;
const SITES: usize = 0x265f60;
const HEAP: std::ops::Range<u64> = 0x4_0000_0000..0x4_3001_0000;

struct Fields<'a> {
    labels: &'a [u8; 48],
    counters: &'a [u8; 8],
}

fn heap_site_fits(va: u64, size: u64, align: u64) -> bool {
    va.is_multiple_of(align)
        && HEAP.contains(&va)
        && va.checked_add(size).is_some_and(|end| end <= HEAP.end)
}

#[test]
fn rampark_heap_site_bounds() {
    assert!(heap_site_fits(HEAP.end - 64, 64, 4));
    assert!(!heap_site_fits(HEAP.end - 60, 64, 4));
    assert!(!heap_site_fits(HEAP.start + 4, 272, 8));
    assert!(!heap_site_fits(HEAP.start - 4, 12, 4));
    assert!(!heap_site_fits(u64::MAX - 7, 272, 8));
}

impl SmpSandbox {
    fn rampark_fields(&self) -> Result<Fields<'_>> {
        const {
            assert!(WRITABLE <= SITES && SITES + 56 <= WRITABLE + WRITABLE_BYTES);
            assert!(SITES / 4096 == (SITES + 55) / 4096);
            assert!(HEAP.end < 1 << 47);
        }
        let image = &self.image;
        if hex::encode(image.elf_sha256) != ELF_SHA256
            || image.layout.get_guest_code_gva() != LINK_BASE
            || image.native_allocator_slot().is_none()
        {
            return Err(new_error!(
                "rampark placement requires the pinned native ELF and layout"
            ));
        }
        let views = self.image_views();
        let [(offset, bytes)] = views.as_slice() else {
            return Err(new_error!(
                "rampark requires one live private writable ELF view"
            ));
        };
        if *offset != WRITABLE - LINK_BASE || bytes.len() != WRITABLE_BYTES {
            return Err(new_error!(
                "rampark writable backing differs from the signed PT_LOAD"
            ));
        }
        let machine = self
            .machine
            .as_ref()
            .ok_or(crate::HyperlightError::UnrecoverableSandbox)?;
        for (fd, _, _) in &machine.cpus {
            let tr = fd
                .translate_gva(SITES as u64)
                .map_err(|e| new_error!("translate fixed rampark metadata page: {e}"))?;
            if tr.valid != 1
                || tr.physical_address
                    != (image.layout.get_guest_code_gpa() + SITES - LINK_BASE) as u64
            {
                return Err(new_error!(
                    "rampark metadata page differs from its registered ELF backing"
                ));
            }
        }
        let sites = SITES - WRITABLE;
        Ok(Fields {
            labels: bytes[sites..sites + 48].try_into()?,
            counters: bytes[sites + 48..sites + 56].try_into()?,
        })
    }

    pub(in super::super) fn check_rampark_sites(&self) -> Result<()> {
        self.observe_native_park()?;
        let fields = self.rampark_fields()?;
        if *fields.counters != [0; 8] {
            return Err(new_error!("rampark already completed"));
        }
        let labels = fields.labels.as_chunks::<8>().0;
        // Pinned guest ABI: struct work, sixteen u32 values, and struct uk_thread.
        let sites = [(0, 12, 4), (1, 64, 4), (4, 272, 8)]
            .map(|(i, size, align)| (i, u64::from_le_bytes(labels[i]), size, align));
        for (i, va, size, align) in sites {
            if !heap_site_fits(va, size, align) {
                return Err(new_error!("rampark va[{i}] outside its typed heap bounds"));
            }
        }
        let slot = self
            .image
            .native_allocator_slot()
            .ok_or_else(|| new_error!("missing native slot"))?;
        let machine = self
            .machine
            .as_ref()
            .ok_or(crate::HyperlightError::UnrecoverableSandbox)?;
        let [_, (ap, _, _)] = machine.cpus.as_slice() else {
            return Err(new_error!("rampark requires the original two vCPUs"));
        };
        for (i, va, _, _) in sites {
            let tr = ap
                .translate_gva(va)
                .map_err(|e| new_error!("translate rampark va[{i}]: {e}"))?;
            if tr.valid != 1
                || !(slot.gpa..slot.gpa + slot.bytes as u64).contains(&tr.physical_address)
            {
                return Err(new_error!(
                    "rampark va[{i}] lacks a valid runtime-slot translation"
                ));
            }
        }
        eprintln!(
            "rampark: AP translations for gates, values and worker thread start in runtime RAM"
        );
        Ok(())
    }

    pub(in super::super) fn check_rampark_completion(&self) -> Result<()> {
        if *self.rampark_fields()?.counters != [1, 0, 0, 0, 167, 0, 0, 0] {
            return Err(new_error!("rampark completion count or result mismatch"));
        }
        Ok(())
    }
}
