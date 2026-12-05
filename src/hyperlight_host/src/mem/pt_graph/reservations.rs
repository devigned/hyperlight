// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The Hyperlight Authors.

use std::ops::Range;

use sha2::{Digest, Sha256};

use super::{PAGE, Policy, Role, Window};
use crate::mem::elf::ElfInfo;

type Check<T> = Result<T, &'static str>;
pub(crate) const CAPACITY: usize = 128;
pub(crate) const STRIDE: usize = 48;
pub(crate) const BOOT: usize = 128;
pub(crate) const POOL: usize = 64;
pub(crate) const ROLE_BYTES: usize = BOOT * 72 + POOL * 16;
const P: u64 = PAGE as u64;
const GIB: u64 = 1 << 30;
const ARENAS: [(u64, u64); 5] = [
    (16 * GIB, GIB / 4),
    (64 * GIB, 4 * GIB),
    (68 * GIB, GIB),
    (69 * GIB, GIB),
    (70 * GIB, GIB),
];

pub(super) fn in_arena(va: u64) -> bool {
    ARENAS
        .iter()
        .any(|&(start, len)| (start..start + len).contains(&va))
}

fn u32_at(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(b[off..off + 4].try_into().unwrap())
}
fn u64_at(b: &[u8], off: usize) -> u64 {
    u64::from_le_bytes(b[off..off + 8].try_into().unwrap())
}

/// Destination budgeting and scalar RVAs come from independent exact-link evidence.
pub(crate) struct Link {
    pub(crate) original: [u8; 32],
    pub(crate) envelope_rva: u64,
    pub(crate) scalar_symbols: [u64; 8],
    pub(crate) buddy: BuddyLayout,
    /// Link preflight alone supplies no evidence of either CPU's live continuation.
    pub(crate) continuations: Option<[Vec<Range<u64>>; 2]>,
}

pub(crate) struct Admitted {
    link: Link,
    boot_pin: [u8; 32],
    scalar_rvas: [u64; 8],
    first_managed: u64,
    heap_pages: u64,
}

/// Compiled sizes from the exact direct-mapped, 64-bit buddy build.
pub(crate) struct BuddyLayout {
    pub(crate) header: u64,
    pub(crate) zone_header: u64,
    pub(crate) levels: u32,
}

impl BuddyLayout {
    pub(crate) fn budget(&self) -> Check<(u64, u64)> {
        if !(1..=P).contains(&self.header)
            || !(1..=P).contains(&self.zone_header)
            || !(1..=32).contains(&self.levels)
        {
            return Err("unsupported native buddy geometry");
        }
        // The admitted 6 GiB base is aligned to the full 64 MiB data slot.
        let end = 64u64 << 20;
        let mut top = end;
        let mut meta = 0x5000 + self.header.next_multiple_of(8);
        while top - meta >= P {
            let mut zone = top & top.wrapping_neg();
            loop {
                if zone < P {
                    break;
                }
                let pages = zone / P;
                let md = (0..self.levels)
                    .fold(self.zone_header, |n, level| {
                        n + 8 * pages.div_ceil(1 << level).div_ceil(64)
                    })
                    .next_multiple_of(8);
                if zone + md <= top - meta {
                    top -= zone;
                    meta += md;
                    break;
                }
                zone /= 2;
            }
            if zone < P {
                break;
            }
        }
        let free = ((end - top) / P)
            .checked_sub(16)
            .ok_or("native heap cannot boot")?;
        let mut rows = free;
        let mut tables = 0;
        for _ in 0..4 {
            rows = rows.div_ceil(512);
            tables += rows;
        }
        let heap = 16
            + 4 * free
                .checked_sub(tables)
                .ok_or("native heap budget underflow")?;
        if !(16..=ARENAS[0].1 / P).contains(&heap) {
            return Err("native heap exceeds arena");
        }
        Ok((top, heap))
    }
}

impl Link {
    fn envelope(first_managed: u64) -> Vec<u8> {
        let mut bytes = b"HLRSVENV".to_vec();
        for word in [1u32, 184, STRIDE as u32, CAPACITY as u32, 5, 0] {
            bytes.extend(word.to_le_bytes());
        }
        for word in [0x3000, 0x5000, first_managed, 64 << 20] {
            bytes.extend(word.to_le_bytes());
        }
        for (i, (base, size)) in ARENAS.into_iter().enumerate() {
            bytes.extend((i as u32 + 1).to_le_bytes());
            bytes.extend(0u32.to_le_bytes());
            bytes.extend((base / P).to_le_bytes());
            bytes.extend((size / P).to_le_bytes());
        }
        bytes
    }

    pub(crate) fn admit(
        self,
        original: Vec<u8>,
        loaded: &[u8],
        boot_pin: [u8; 32],
        outer_pin: [u8; 32],
    ) -> Check<Admitted> {
        let (first_managed, heap_pages) = self.buddy.budget()?;
        if Sha256::digest(&original)[..] != self.original
            || self.continuations.iter().flatten().any(|set| {
                set.is_empty()
                    || set.len() > 32
                    || set
                        .iter()
                        .any(|r| r.is_empty() || !in_arena(r.start) || !in_arena(r.end - 1))
            })
        {
            return Err("incompatible native build or budget");
        }
        let elf = ElfInfo::new(original).map_err(|_| "invalid native ELF")?;
        elf.smp_segments()
            .map_err(|_| "overlapping or unsupported ELF segments")?;
        let env = Self::envelope(first_managed);
        let start = usize::try_from(self.envelope_rva).map_err(|_| "envelope RVA overflow")?;
        let end = start
            .checked_add(env.len())
            .ok_or("envelope end overflow")?;
        if start / PAGE != (end - 1) / PAGE {
            return Err("native envelope crosses its immutable page");
        }
        if elf
            .profile_file_span(self.envelope_rva, env.len() as u64, false)
            .ok()
            != Some(env.as_slice())
            || loaded.get(start..end) != Some(env.as_slice())
        {
            return Err("reservation envelope differs from host policy or loaded ELF");
        }
        let mut outer = b"HLRSVPL1".to_vec();
        outer.extend(boot_pin);
        outer.extend(self.envelope_rva.to_le_bytes());
        outer.extend((env.len() as u64).to_le_bytes());
        outer.extend(env);
        outer.extend(8u32.to_le_bytes());
        let mut scalar_rvas = [0; 8];
        for (i, &symbol) in self.scalar_symbols.iter().enumerate() {
            let rva = symbol
                .checked_sub(elf.get_base_va())
                .ok_or("scalar symbol below original ELF base")?;
            let w = width(i) as u64;
            if !rva.is_multiple_of(w)
                || !elf.profile_stack_fits(rva, w)
                || scalar_rvas[..i]
                    .iter()
                    .enumerate()
                    .any(|(j, &other)| rva < other + width(j) as u64 && other < rva + w)
            {
                return Err("invalid linked scalar extent");
            }
            scalar_rvas[i] = rva;
            outer.extend((i as u32 + 1).to_le_bytes());
            outer.extend((w as u32).to_le_bytes());
            outer.extend(rva.to_le_bytes());
        }
        if Sha256::digest(outer)[..] != outer_pin {
            return Err("reservation policy pin mismatch");
        }
        Ok(Admitted {
            link: self,
            boot_pin,
            scalar_rvas,
            first_managed,
            heap_pages,
        })
    }
}

pub(crate) fn width(i: usize) -> usize {
    if i == 0 { 8 } else { 4 }
}

#[derive(Clone, Copy)]
pub(crate) struct Evidence<'a> {
    pub(crate) tables: &'a [u8],
    pub(crate) ledger: &'a [u8],
    pub(crate) records: &'a [u8],
    pub(crate) scalars: [u64; 8],
}

impl Admitted {
    pub(crate) fn envelope_page(&self) -> u64 {
        self.link.envelope_rva & !(P - 1)
    }
    pub(crate) fn has_continuations(&self) -> bool {
        self.link.continuations.is_some()
    }
    pub(crate) fn matches(&self, elf: &[u8; 32], boot: &[u8]) -> bool {
        self.link.original == *elf && self.boot_pin == boot
    }
    pub(crate) fn scalars(&self) -> &[u64; 8] {
        &self.scalar_rvas
    }

    /// Structure reachable from the admitted root, without observing either CPU.
    pub(crate) fn check_admitted_root(&self, policy: &Policy<'_>, e: Evidence<'_>) -> Check<()> {
        self.check_extents(policy, e, &[])
    }

    fn check(&self, policy: &Policy<'_>, roots: &[u64], e: Evidence<'_>) -> Check<()> {
        policy.check_cpu_roots(roots)?;
        let continuations = self
            .link
            .continuations
            .as_ref()
            .ok_or("missing independently identified CPU continuations")?;
        self.check_extents(policy, e, continuations)
    }

    fn check_extents(
        &self,
        policy: &Policy<'_>,
        e: Evidence<'_>,
        continuations: &[Vec<Range<u64>>],
    ) -> Check<()> {
        if policy.bootstrap.end.checked_sub(policy.bootstrap.start) != Some(BOOT as u64 * P)
            || policy.pool.end.checked_sub(policy.pool.start) != Some(POOL as u64 * P)
            || policy.data.end.checked_sub(policy.data.start) != Some(64 << 20)
            || policy.cpus != 2
            || e.ledger.len() != ROLE_BYTES
            || !policy.windows.is_empty()
            || e.scalars[1] >> 16 != e.scalars[1] & 0xffff
            || e.scalars.iter().enumerate().any(|(i, &s)| i != 1 && s != 0)
        {
            return Err("incompatible frozen geometry or unsettled transaction");
        }
        let managed = policy
            .data
            .start
            .checked_add(self.first_managed)
            .ok_or("managed range wraps")?..policy.data.end;
        let (windows, mandatory) = cut_records(e.records, self.heap_pages, managed)?;
        let mut roles = Vec::with_capacity(POOL);
        for r in e.ledger[BOOT * 72..].as_chunks::<16>().0 {
            roles.push(match r[11] {
                0 if r[..12] == [0; 12] => Role::Free,
                1 => Role::Linked {
                    parent: u64_at(r, 0),
                    slot: u16::from_le_bytes([r[8], r[9]]),
                    level: r[10],
                },
                _ => return Err("invalid or retiring pool record"),
            });
        }
        let p = Policy {
            windows: &windows,
            bootstrap: policy.bootstrap.clone(),
            pool: policy.pool.clone(),
            data: policy.data.clone(),
            cpus: policy.cpus,
            template: policy.template,
        };
        let mapped = p.walk(e.tables, &roles, Some(&e.ledger[..BOOT * 72]), None)?;
        for r in mandatory.iter().chain(continuations.iter().flatten()) {
            if r.is_empty()
                || !windows
                    .iter()
                    .any(|w| r.start >= w.va.start && r.end <= w.va.end)
                || !(r.start / P..=(r.end - 1) / P).all(|vpn| mapped.contains(&(vpn * P)))
            {
                return Err("mandatory dynamic extent is not fully mapped");
            }
        }

        Ok(())
    }

    pub(crate) fn check_loaded(&self, loaded: &[u8]) -> bool {
        let start = self.link.envelope_rva as usize;
        start
            .checked_add(184)
            .and_then(|end| loaded.get(start..end))
            .is_some_and(|b| b == Link::envelope(self.first_managed))
    }
}

fn cut_records(
    bytes: &[u8],
    heap_pages: u64,
    managed: Range<u64>,
) -> Check<(Vec<Window>, Vec<Range<u64>>)> {
    if bytes.len() != STRIDE * CAPACITY {
        return Err("wrong reservation array extent");
    }
    let mut windows = Vec::new();
    let mut reservations: Vec<Range<u64>> = Vec::new();
    let mut mandatory = Vec::new();
    let mut heap = false;
    for (i, r) in bytes.as_chunks::<STRIDE>().0.iter().enumerate() {
        let generation = u64_at(r, 8);
        if u32_at(r, 0) != i as u32 {
            return Err("slot ordinal mismatch");
        }
        if r[4] == 0 && r[5..8] == [0; 3] && r[16..].iter().all(|&b| b == 0) {
            continue;
        }
        // The only class that can split must have retired completely by this cut.
        if r[4] != 2
            || !matches!(r[5], 1 | 3 | 4)
            || r[6] != r[5]
            || r[7] != 1
            || generation == 0
            || u32_at(r, 32) != i as u32
            || r[36..40] != [1, 0, 0, 0]
            || u64_at(r, 40) != generation
        {
            return Err("unsupported state, class, protection or group at native cut");
        }
        let (base, bytes) = ARENAS[usize::from(r[5]) - 1];
        let pages = u64_at(r, 24);
        let vpn = u64_at(r, 16);
        let end = vpn
            .checked_add(pages)
            .filter(|&end| end <= (base + bytes) / P)
            .ok_or("reservation exceeds arena")?;
        if vpn < base / P || pages == 0 {
            return Err("reservation outside arena");
        }
        let whole = vpn * P..end * P;
        if reservations
            .iter()
            .any(|old| whole.start < old.end && old.start < whole.end)
        {
            return Err("overlapping reservations or guards");
        }
        reservations.push(whole.clone());
        let va = if r[5] == 1 {
            if heap || whole.start != base || pages != heap_pages {
                return Err("incorrect heap reservation");
            }
            heap = true;
            mandatory.push(base..base + 2 * P);
            mandatory.push(base + 16 * P..base + 19 * P);
            whole
        } else {
            if pages != 21 {
                return Err("invalid guarded stack shape");
            }
            let body = whole.start + P..whole.end - 4 * P;
            mandatory.push(if r[5] == 4 {
                body.clone()
            } else {
                body.end - 2 * P..body.end
            });
            body
        };
        windows.push(Window {
            va,
            data: managed.clone(),
            writable: true,
        });
    }
    if !heap {
        return Err("missing named heap reservation");
    }
    Ok((windows, mandatory))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mem::elf::tests::reservation_elf;

    mod continuations;

    fn buddy() -> BuddyLayout {
        BuddyLayout {
            header: 256,
            zone_header: 128,
            levels: 20,
        }
    }

    fn pair() -> (Link, Vec<u8>, [u8; 32]) {
        let managed = buddy().budget().unwrap().0;
        let env = Link::envelope(managed);
        let image = reservation_elf(&env);
        let required = 16 * GIB..16 * GIB + 8;
        let link = Link {
            original: Sha256::digest(&image).into(),
            envelope_rva: P,
            scalar_symbols: [8192, 8200, 8204, 8208, 8212, 8216, 8220, 8224].map(|v| v + P),
            buddy: buddy(),
            continuations: Some(std::array::from_fn(|_| vec![required.clone()])),
        };
        let mut policy = b"HLRSVPL1".to_vec();
        policy.extend([7; 32]);
        policy.extend(4096u64.to_le_bytes());
        policy.extend(184u64.to_le_bytes());
        policy.extend(env);
        policy.extend(8u32.to_le_bytes());
        for (i, symbol) in link.scalar_symbols.iter().enumerate() {
            policy.extend((i as u32 + 1).to_le_bytes());
            policy.extend((if i == 0 { 8u32 } else { 4 }).to_le_bytes());
            policy.extend((symbol - P).to_le_bytes());
        }
        (link, image, Sha256::digest(policy).into())
    }

    #[test]
    fn bind_original_loaded_envelope_and_whole_scalars() {
        for mutation in 0..6 {
            let (mut link, image, mut pin) = pair();
            let mut loaded = image.clone();
            match mutation {
                1 => pin[0] ^= 1,
                2 => loaded[4096 + 183] ^= 1,
                3 => link.scalar_symbols[7] = 8192 + P,
                4 => link.scalar_symbols[0] = 12284 + P,
                5 => link.envelope_rva = 0,
                _ => {}
            }
            let original = link.original;
            let admitted = link.admit(image, &loaded, [7; 32], pin);
            assert_eq!(admitted.is_ok(), mutation == 0);
            if let Ok(a) = admitted {
                assert!(a.matches(&original, &[7; 32]));
                assert!(a.has_continuations());
                assert_eq!(a.envelope_page(), P);
                assert!(!a.matches(&original, &[0; 32]));
                assert_eq!(a.scalars()[0], 8192);
                assert!(a.check_loaded(&loaded));
                loaded[4096] ^= 1;
                assert!(!a.check_loaded(&loaded));
            }
        }
    }

    fn live(records: &mut [u8], slot: usize, class: u8, vpn: u64, pages: u64) {
        let r = &mut records[slot * STRIDE..][..STRIDE];
        r[4..8].copy_from_slice(&[2, class, class, 1]);
        r[8..16].copy_from_slice(&1u64.to_le_bytes());
        r[16..24].copy_from_slice(&vpn.to_le_bytes());
        r[24..32].copy_from_slice(&pages.to_le_bytes());
        r[32..36].copy_from_slice(&(slot as u32).to_le_bytes());
        r[36] = 1;
        r[40..48].copy_from_slice(&1u64.to_le_bytes());
    }

    #[test]
    fn frozen_heap_holes_and_required_full_extents() {
        let (link, elf, pin) = pair();
        let admitted = link.admit(elf.clone(), &elf, [7; 32], pin).unwrap();
        let root = P;
        let pool = root + BOOT as u64 * P;
        let data = 6 * GIB;
        let heap = 16 * GIB;
        let template = vec![0; PAGE];
        let policy = Policy {
            template: &template,
            windows: &[],
            cpus: 2,
            bootstrap: root..pool,
            pool: pool..pool + POOL as u64 * P,
            data: data..data + (64 << 20),
        };
        let mut records = vec![0; CAPACITY * STRIDE];
        for (i, r) in records.as_chunks_mut::<STRIDE>().0.iter_mut().enumerate() {
            r[..4].copy_from_slice(&(i as u32).to_le_bytes());
        }
        live(&mut records, 0, 1, heap / P, admitted.heap_pages);
        let mut tables = vec![0; (BOOT + POOL) * PAGE];
        let mut ledger = vec![0; ROLE_BYTES];
        ledger[64] = 4;
        let mut parent = root;
        for (n, shift) in [39, 30, 21].into_iter().enumerate() {
            let child = pool + n as u64 * P;
            let slot = (heap >> shift) & 511;
            let i = (parent - root + 8 * slot) as usize;
            tables[i..i + 8].copy_from_slice(&(child | 3).to_le_bytes());
            let r = &mut ledger[BOOT * 72 + n * 16..][..16];
            r[..8].copy_from_slice(&parent.to_le_bytes());
            r[8..10].copy_from_slice(&(slot as u16).to_le_bytes());
            r[10] = 2 - n as u8;
            r[11] = 1;
            parent = child;
        }
        let i = (parent - root) as usize;
        for page in [0, 1, 16, 17, 18] {
            let slot = i + page * 8;
            tables[slot..slot + 8].copy_from_slice(
                &((data + admitted.first_managed + page as u64 * P) | super::super::NX | 3)
                    .to_le_bytes(),
            );
        }
        for mutation in 0..13 {
            let (mut rec, mut led, mut scal, mut tab) =
                (records.clone(), ledger.clone(), [0; 8], tables.clone());
            let mut a = Admitted {
                link: pair().0,
                boot_pin: [7; 32],
                scalar_rvas: admitted.scalar_rvas,
                first_managed: admitted.first_managed,
                heap_pages: admitted.heap_pages,
            };
            match mutation {
                1 => rec[40] = 2,
                2 => rec[4] = 3,
                3 => live(&mut rec, 1, 4, 69 * GIB / P, 21),
                4 => {
                    live(&mut rec, 1, 3, 68 * GIB / P, 21);
                    live(&mut rec, 2, 3, 68 * GIB / P + 20, 21);
                }
                5 => led[0] = 1,
                6 => scal[1] = 1,
                7 => tab[i..i + 8].copy_from_slice(&(data | super::super::NX | 3).to_le_bytes()),
                8 => {
                    a.link.continuations.as_mut().unwrap()[1][0] =
                        heap + 2 * P - 1..heap + 2 * P + 1
                }
                9 => rec[5] = 5,
                10 => tab[i + 17 * 8..i + 18 * 8].fill(0),
                11 => live(&mut rec, 1, 3, 68 * GIB / P, 21),
                12 => a.link.continuations = None,
                _ => {}
            }
            let e = Evidence {
                tables: &tab,
                ledger: &led,
                records: &rec,
                scalars: scal,
            };
            assert_eq!(
                a.check_admitted_root(&policy, e).is_ok(),
                matches!(mutation, 0 | 8 | 12),
                "admitted root, mutation {mutation}"
            );
            assert_eq!(
                a.check(&policy, &[root, root], e).is_ok(),
                mutation == 0,
                "mutation {mutation}"
            );
            if mutation == 0 {
                assert!(a.check(&policy, &[root, pool], e).is_err());
            }
        }
    }
}
