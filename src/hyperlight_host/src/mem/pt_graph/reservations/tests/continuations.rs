// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The Hyperlight Authors.

//! Inert candidate only. No VM handle, guest ABI, or re-entry token.

use std::collections::BTreeSet;

use super::*;

mod park;

const ROWS: usize = 7;
const YIELD: usize = 0;
const BSP_IDLE: usize = 1;
const AP_IDLE: usize = 2;
const INIT: usize = 4;
const SIZE: usize = 16 + 32 * ROWS;

#[derive(Clone, Copy, PartialEq, Eq)]
struct Step {
    machine: u64,
    epoch: u64,
    // Host-side call number before truncation to the ordinary CID.
    call: u64,
}

struct Anchors {
    boot_stack: Range<u64>,
    init_tls: u64,
    yield_thread: u64,
    yield_tls: u64,
    yield_aux_top: u64,
    embedded_idle: u64,
    ap_saved_sp: u64,
    // Bytes below SP and bytes starting at SP, indexed by saved-site rule.
    landing: [(u64, u64); ROWS],
    mapped: Vec<Range<u64>>,
}

/// `held` models the still-held receipt for this fresh, pre-wrap generation.
/// `staged` identifies the Step whose result and Yield the driver consumed.
fn check(
    held: Option<Step>,
    staged: Step,
    table: &[u8],
    records: &[u8],
    heap_pages: u64,
    a: &Anchors,
) -> Check<()> {
    if held != Some(staged)
        || !(1..=u64::from(u32::MAX)).contains(&staged.call)
        || table.len() != SIZE
        || u64_at(table, 0) != staged.call
        || u32_at(table, 8) != 1
        || u32_at(table, 12) != 1
    {
        return Err("incomplete table or wrong Step");
    }
    // Only virtual body ranges are used here. Physical mapping checks belong to the graph.
    let (windows, _) = cut_records(records, heap_pages, 0..0)?;
    let mut stacks = [const { None }; CAPACITY];
    let mut heap = None;
    for ((slot, r), w) in records
        .as_chunks::<STRIDE>()
        .0
        .iter()
        .enumerate()
        .filter(|(_, r)| r[4] == 2)
        .zip(windows)
    {
        if r[5] == 1 {
            heap = Some(w.va);
        } else {
            stacks[slot] = Some((r[5], u64_at(r, 8), w.va));
        }
    }
    let heap = heap.ok_or("missing heap")?;
    let mut take = |slot: u8, generation, class| {
        stacks
            .get_mut(usize::from(slot))
            .and_then(Option::take)
            .filter(|(c, g, _)| (*c, *g) == (class, generation))
            .map(|(_, _, body)| body)
            .ok_or("wrong, stale or repeated stack")
    };
    let mut identities = BTreeSet::new();
    let mut tls_areas = BTreeSet::new();
    for (i, row) in table[16..].as_chunks::<32>().0.iter().enumerate() {
        let stack = if i == INIT {
            if row[28] != 255 || u64_at(row, 0) != 0 {
                return Err("init needs the named boot stack");
            }
            a.boot_stack.clone()
        } else {
            take(row[28], u64_at(row, 0), 3)?
        };
        let aux = take(row[29], u64_at(row, 8), 4)?;
        let thread = heap.start + u64::from(u32_at(row, 16));
        let tls = heap.start + u64::from(u32_at(row, 20));
        if row[30..] != [0; 2]
            || !heap.contains(&thread)
            || !heap.contains(&tls)
            || !identities.insert(thread)
            || !tls_areas.insert(tls)
            || (i == YIELD
                && (thread, tls, aux.end) != (a.yield_thread, a.yield_tls, a.yield_aux_top))
            || (i == BSP_IDLE && thread != a.embedded_idle)
            || (i == INIT && tls != a.init_tls)
        {
            return Err("invalid role identity or active anchor");
        }
        let offset = u32_at(row, 24);
        if i == YIELD {
            if offset != u32::MAX {
                return Err("dispatch has no saved SP");
            }
            continue;
        }
        let sp = stack
            .start
            .checked_add(u64::from(offset))
            .ok_or("SP wraps")?;
        let (below, suffix) = a.landing[i];
        let lo = sp.checked_sub(below).ok_or("landing wraps")?;
        let hi = sp.checked_add(suffix).ok_or("saved frame wraps")?;
        if offset == u32::MAX
            || !stack.contains(&sp)
            || suffix == 0
            || lo < stack.start
            || hi > stack.end
            || !(lo / P..=(hi - 1) / P).all(|page| {
                a.mapped
                    .iter()
                    .any(|r| r.start <= page * P && page < r.end / P)
            })
            || (i == AP_IDLE && sp != a.ap_saved_sp)
        {
            return Err("wrong saved SP or missing landing extent");
        }
    }
    if stacks.iter().any(Option::is_some) {
        return Err("unassigned live stack");
    }
    Ok(())
}

const STEP: Step = Step {
    machine: 2,
    epoch: 3,
    call: 17,
};
const HEAP_PAGES: u64 = 32;

fn row(t: &mut [u8], i: usize) -> &mut [u8] {
    &mut t[16 + 32 * i..][..32]
}

fn fixture(shift: usize) -> (Vec<u8>, Vec<u8>, Anchors) {
    let mut t = vec![0; SIZE];
    t[..8].copy_from_slice(&STEP.call.to_le_bytes());
    t[8] = 1;
    t[12] = 1;
    let mut records = vec![0; CAPACITY * STRIDE];
    for (slot, r) in records.as_chunks_mut::<STRIDE>().0.iter_mut().enumerate() {
        r[..4].copy_from_slice(&(slot as u32).to_le_bytes());
    }
    let heap = ARENAS[0].0;
    live(&mut records, 0, 1, heap / P, HEAP_PAGES);
    let boot = 7 * GIB..7 * GIB + 16 * P;
    let mut mapped = vec![boot.clone()];
    for i in 0..ROWS {
        let r = row(&mut t, i);
        for j in 0..2 {
            let slot = 1 + (shift + 9 * (2 * i + j)) % 32;
            if i == INIT && j == 0 {
                r[28] = 255;
                continue;
            }
            let low = ARENAS[2 + j].0 + i as u64 * 21 * P;
            live(&mut records, slot, (3 + j) as u8, low / P, 21);
            mapped.push(low + P..low + 17 * P);
            r[28 + j] = slot as u8;
            r[8 * j] = 1;
        }
        r[16..20].copy_from_slice(&(128 * i as u32).to_le_bytes());
        r[20..24].copy_from_slice(&(4096 + 256 * i as u32).to_le_bytes());
        r[24..28].copy_from_slice(&(if i == YIELD { u32::MAX } else { 8192 }).to_le_bytes());
    }
    (
        t,
        records,
        Anchors {
            boot_stack: boot,
            init_tls: heap + P + 256 * INIT as u64,
            yield_thread: heap,
            yield_tls: heap + P,
            yield_aux_top: ARENAS[3].0 + 17 * P,
            embedded_idle: heap + 128,
            ap_saved_sp: ARENAS[2].0 + 45 * P,
            landing: [(256, 128); ROWS],
            mapped,
        },
    )
}

#[test]
fn binds_complete_roles_to_current_step_not_fixed_slots() {
    for shift in [0, 11, 31] {
        let (mut t, r, a) = fixture(shift);
        let test = |held, bytes: &[u8]| check(held, STEP, bytes, &r, HEAP_PAGES, &a);
        test(Some(STEP), &t).unwrap();
        for held in [
            None,
            Some(Step { machine: 1, ..STEP }),
            Some(Step { epoch: 2, ..STEP }),
            Some(Step { call: 18, ..STEP }),
        ] {
            assert!(test(held, &t).is_err());
        }
        assert!(test(Some(STEP), &t[..SIZE - 32]).is_err());
        for (offset, byte) in [(0, 0), (4, 1), (8, 2), (12, 0), (12, 3), (SIZE - 1, 1)] {
            let mut b = t.clone();
            b[offset] = byte;
            assert!(test(Some(STEP), &b).is_err());
        }
        for call in [0, STEP.call + (1 << 32)] {
            let invalid = Step { call, ..STEP };
            t[..8].copy_from_slice(&call.to_le_bytes());
            assert!(check(Some(invalid), invalid, &t, &r, HEAP_PAGES, &a).is_err());
        }
    }
}

#[test]
fn reconciles_every_stack_and_only_independently_anchored_owners() {
    for mutation in 0..18 {
        let (mut t, mut r, mut a) = fixture(5);
        let slot = row(&mut t, 1)[28];
        match mutation {
            0 => row(&mut t, 3)[28] = slot,
            1 => row(&mut t, 3)[29] = slot,
            2 => row(&mut t, 3)[8] = 2,
            3 => row(&mut t, INIT)[28] = slot,
            4 => row(&mut t, INIT)[0] = 1,
            5 => row(&mut t, 6)[28] = 255,
            6 | 7 => {
                let class = 3 + mutation - 6;
                live(
                    &mut r,
                    100,
                    class,
                    ARENAS[usize::from(class) - 1].0 / P + 210,
                    21,
                );
            }
            8 => a.embedded_idle += 1,
            9 => a.ap_saved_sp += 8,
            10 => a.yield_tls += 1,
            11 => a.yield_aux_top -= P,
            12 => row(&mut t, INIT)[24..28].copy_from_slice(&(16 * P as u32).to_le_bytes()),
            13 => a.landing[3].0 = 8193,
            14 => a.landing[AP_IDLE].1 = 16 * P,
            15 => a.mapped.retain(|r| r != &a.boot_stack),
            16 => a.init_tls = a.yield_tls,
            17 => row(&mut t, 3)[0] = 2,
            _ => unreachable!(),
        }
        assert!(
            check(Some(STEP), STEP, &t, &r, HEAP_PAGES, &a).is_err(),
            "mutation {mutation}"
        );
    }
    let (mut t, r, a) = fixture(0);
    // Neither main nor reaper has an independent identity anchor in this fixture.
    let main = row(&mut t, 3).to_vec();
    let reaper = row(&mut t, 5).to_vec();
    row(&mut t, 3).copy_from_slice(&reaper);
    row(&mut t, 5).copy_from_slice(&main);
    check(Some(STEP), STEP, &t, &r, HEAP_PAGES, &a).unwrap();
}
