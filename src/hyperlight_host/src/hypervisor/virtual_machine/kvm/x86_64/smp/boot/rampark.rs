// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The Hyperlight Authors.

use super::SmpSandbox;
use crate::{Result, new_error};

#[derive(Clone, Copy)]
pub(in super::super) enum ParkFixture {
    Heap,
    Bounded,
}

impl ParkFixture {
    pub(in super::super) fn digest(self) -> &'static str {
        match self {
            Self::Heap => "c45da28cc0046cceb8c8aa06b8d32348e67b583362fcf955d0eea82d20bbe1cc",
            Self::Bounded => "36e8ed4a0342930bfee2e60c5eb14dfec89220a4402bd11db5037ab51fcaaf1d",
        }
    }
}
const LINK_BASE: usize = 0x4000;
const WRITABLE: usize = 0x131000;
const WRITABLE_BYTES: usize = 0x2c9000;
const SITES: usize = 0x265f60;
const AP1_SAVED_SP: usize = 0x265b90;
const HEAP: std::ops::Range<u64> = 0x4_0000_0000..0x4_3001_0000;
const ANON: std::ops::Range<u64> = 0x10_0000_0000..0x10_0020_0000;
const GUARDED: std::ops::Range<u64> = 0x10_0020_1000..0x10_003f_c000;

struct Fields<'a> {
    labels: &'a [u8; 48],
    counters: &'a [u8; 8],
    saved_sp: Option<&'a [u8; 8]>,
}

fn site_fits(window: std::ops::Range<u64>, va: u64, size: u64, align: u64) -> bool {
    va.is_multiple_of(align)
        && window.contains(&va)
        && va.checked_add(size).is_some_and(|end| end <= window.end)
}

#[test]
fn rampark_heap_site_bounds() {
    assert!(site_fits(HEAP, HEAP.end - 64, 64, 4));
    assert!(!site_fits(HEAP, HEAP.end - 60, 64, 4));
    assert!(!site_fits(HEAP, HEAP.start + 4, 272, 8));
    assert!(!site_fits(HEAP, HEAP.start - 4, 12, 4));
    assert!(!site_fits(HEAP, u64::MAX - 7, 272, 8));
}

impl SmpSandbox {
    fn rampark_fields(&self, fixture: ParkFixture) -> Result<Fields<'_>> {
        const {
            assert!(WRITABLE <= SITES && SITES + 56 <= WRITABLE + WRITABLE_BYTES);
            assert!(SITES / 4096 == (SITES + 55) / 4096);
            assert!(WRITABLE <= AP1_SAVED_SP && AP1_SAVED_SP + 8 <= SITES);
            assert!(AP1_SAVED_SP / 4096 == SITES / 4096);
            assert!(HEAP.end <= ANON.start && ANON.end <= GUARDED.start && GUARDED.end < 1 << 47);
        }
        let image = &self.image;
        if hex::encode(image.elf_sha256) != fixture.digest()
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
        let addrs: &[usize] = match fixture {
            ParkFixture::Heap => &[SITES],
            ParkFixture::Bounded => &[SITES, AP1_SAVED_SP],
        };
        for &addr in addrs {
            for (fd, _, _) in &machine.cpus {
                let tr = fd
                    .translate_gva(addr as u64)
                    .map_err(|e| new_error!("translate fixed rampark metadata page: {e}"))?;
                if tr.valid != 1
                    || tr.physical_address
                        != (image.layout.get_guest_code_gpa() + addr - LINK_BASE) as u64
                {
                    return Err(new_error!(
                        "rampark metadata page differs from its registered ELF backing"
                    ));
                }
            }
        }
        let sites = SITES - WRITABLE;
        Ok(Fields {
            labels: bytes[sites..sites + 48].try_into()?,
            counters: bytes[sites + 48..sites + 56].try_into()?,
            saved_sp: match fixture {
                ParkFixture::Bounded => {
                    Some(bytes[AP1_SAVED_SP - WRITABLE..AP1_SAVED_SP - WRITABLE + 8].try_into()?)
                }
                ParkFixture::Heap => None,
            },
        })
    }

    pub(in super::super) fn check_rampark_sites(&self, fixture: ParkFixture) -> Result<()> {
        self.observe_native_park()?;
        let fields = self.rampark_fields(fixture)?;
        if *fields.counters != [0; 8] {
            return Err(new_error!("rampark already completed"));
        }
        let labels = fields.labels.as_chunks::<8>().0;
        // Pinned guest ABI: struct work, sixteen u32 values, and struct uk_thread.
        let label = |i: usize| u64::from_le_bytes(labels[i]);
        let mut sites = vec![
            ("gates", label(0), HEAP, 12, 4),
            ("values", label(1), HEAP, 64, 4),
            ("worker", label(4), HEAP, 272, 8),
        ];
        if let Some(sp) = fields.saved_sp {
            if label(5) % 4096 != 4095 {
                return Err(new_error!("rampark auxsp-1 is not a page tail"));
            }
            sites.extend([
                ("carry", label(2), ANON, 4, 4),
                ("TLS", label(3), ANON, 4, 4),
                ("auxsp-1", label(5), GUARDED, 1, 1),
                ("idle SP", u64::from_le_bytes(*sp), GUARDED, 56, 8),
            ]);
        }
        for &(name, va, ref window, size, align) in &sites {
            if !site_fits(window.clone(), va, size, align) {
                return Err(new_error!("rampark {name} outside its typed bounds"));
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
        for (name, va, _, _, _) in sites {
            let tr = ap
                .translate_gva(va)
                .map_err(|e| new_error!("translate rampark {name}: {e}"))?;
            if tr.valid != 1
                || !(slot.gpa..slot.gpa + slot.bytes as u64).contains(&tr.physical_address)
            {
                return Err(new_error!(
                    "rampark {name} lacks a valid runtime-slot translation"
                ));
            }
            eprintln!("rampark: AP1 {name} start in runtime RAM");
        }
        Ok(())
    }

    pub(in super::super) fn check_rampark_completion(&self, fixture: ParkFixture) -> Result<()> {
        if *self.rampark_fields(fixture)?.counters != [1, 0, 0, 0, 167, 0, 0, 0] {
            return Err(new_error!("rampark completion count or result mismatch"));
        }
        Ok(())
    }
}
