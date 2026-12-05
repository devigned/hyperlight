// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The Hyperlight Authors.

use super::{STEP, Step};

#[derive(Clone, Copy, PartialEq, Eq)]
struct Occurrence {
    machine: u64,
    start: u64,
    ordinal: u64,
}

#[derive(Default)]
enum Phase {
    #[default]
    Running,
    Out {
        indefinite: bool,
    },
    Retired {
        indefinite: bool,
    },
}

struct Host {
    count: Option<Occurrence>,
    phase: Phase,
}

impl Host {
    fn observe_out(&mut self, indefinite: bool) {
        self.count = self.count.and_then(|o| {
            matches!(self.phase, Phase::Running).then_some(Occurrence {
                ordinal: o.ordinal.checked_add(1)?,
                ..o
            })
        });
        self.phase = Phase::Out { indefinite };
    }

    fn retire(&mut self) {
        if let Phase::Out { indefinite } = self.phase {
            self.phase = Phase::Retired { indefinite };
        } else {
            self.count = None;
        }
    }

    // Before register setup, even when the AP never reaches its return veneer.
    fn depart(&mut self) {
        self.phase = Phase::Running;
    }
}

#[derive(Clone, Copy)]
struct ApRow {
    occurrence: Occurrence,
    saved_sp: u64,
}

// AP-owned counter advances at frame commit, before the host sees the OUT.
fn attempt(counter: &mut Option<Occurrence>, indefinite: bool, saved_sp: u64) -> Option<ApRow> {
    *counter = counter.and_then(|old| {
        Some(Occurrence {
            ordinal: old.ordinal.checked_add(1)?,
            ..old
        })
    });
    indefinite.then_some(ApRow {
        occurrence: (*counter)?,
        saved_sp,
    })
}

// Synthetic prerequisites for the fields sampled in this example. Neither comes
// from the guest table. A stamp comparison cannot construct either receipt.
struct OwnerLockedField<'a>(&'a std::sync::MutexGuard<'a, u64>);
struct ReclaimedClones {
    step: Step,
    // Independent final-reclamation observations for this fixture's two clones.
    noop: Option<u64>,
    timed: Option<u64>,
}

#[derive(Clone, Copy)]
struct Sample {
    step: Step,
    expected: Occurrence,
}

fn sample(
    step: Step,
    before: Option<Occurrence>,
    after: Option<Occurrence>,
    field: OwnerLockedField<'_>,
    lifetime: &ReclaimedClones,
) -> Option<Sample> {
    // This synthetic value is safe to inspect even if the end observation fails.
    let _value = **field.0;
    let expected = before?;
    (expected.ordinal != 0
        && expected.machine == step.machine
        && after == before
        && lifetime.step == step
        && lifetime.noop == Some(7)
        && lifetime.timed == Some(8))
    .then_some(Sample { step, expected })
}

fn matches_cut(
    host: &Host,
    joined: Option<Step>,
    wake: bool,
    bsp: Sample,
    ap: Option<ApRow>,
) -> bool {
    !wake
        && joined == Some(bsp.step)
        && (1..=u64::from(u32::MAX)).contains(&bsp.step.call)
        && matches!(host.phase, Phase::Retired { indefinite: true })
        && host.count == Some(bsp.expected)
        && ap.is_some_and(|row| row.occurrence == bsp.expected)
}

#[test]
fn parked_row_binds_to_an_occurrence_not_a_step_or_saved_sp() {
    let origin = Occurrence {
        machine: STEP.machine,
        start: 4,
        ordinal: 0,
    };
    let mut host = Host {
        count: Some(origin),
        phase: Phase::Running,
    };
    // Supplied by AP1, independently of the host observer. Attempt 1 was timed.
    let mut guest = Some(origin);
    assert!(attempt(&mut guest, false, 8192).is_none());
    let ap = attempt(&mut guest, true, 8192).unwrap();
    let field = std::sync::Mutex::new(7);
    let guard = field.lock().unwrap();
    let stage = |step, before, after, retired| {
        sample(step, before, after, OwnerLockedField(&guard), retired)
    };
    let retired = ReclaimedClones {
        step: STEP,
        noop: Some(7),
        timed: Some(8),
    };
    let stamp = Some(ap.occurrence);
    let bsp = stage(STEP, stamp, stamp, &retired).unwrap();
    let next = Step {
        call: STEP.call + 1,
        epoch: STEP.epoch + 1,
        ..STEP
    };
    assert!(stage(next, stamp, stamp, &retired).is_none());
    assert!(stage(STEP, None, None, &retired).is_none());
    assert!(stage(STEP, stamp, Some(origin), &retired).is_none());
    let incomplete = ReclaimedClones {
        timed: None,
        ..retired
    };
    assert!(stage(STEP, stamp, stamp, &incomplete).is_none());
    let cut = |host: &Host, sample| matches_cut(host, Some(STEP), false, sample, Some(ap));

    host.observe_out(false);
    host.retire();
    let timed = Occurrence {
        ordinal: 1,
        ..origin
    };
    assert!(!matches_cut(
        &host,
        Some(STEP),
        false,
        Sample {
            expected: timed,
            ..bsp
        },
        Some(ApRow {
            occurrence: timed,
            ..ap
        })
    ));
    host.depart();
    host.observe_out(true);
    assert!(!cut(&host, bsp));
    host.retire();
    assert!(cut(&host, bsp));
    assert!(!matches_cut(&host, Some(STEP), true, bsp, Some(ap)));
    assert!(!matches_cut(&host, None, false, bsp, Some(ap)));
    assert!(!matches_cut(&host, Some(STEP), false, bsp, None));
    for wrong in [
        Step { call: 8, ..STEP },
        Step { epoch: 1, ..STEP },
        Step { machine: 1, ..STEP },
    ] {
        assert!(!matches_cut(&host, Some(wrong), false, bsp, Some(ap)));
    }
    assert!(!matches_cut(
        &host,
        Some(STEP),
        false,
        bsp,
        Some(ApRow {
            occurrence: Occurrence {
                start: 5,
                ..ap.occurrence
            },
            ..ap
        })
    ));
    let renewed = ReclaimedClones {
        step: next,
        ..retired
    };
    let later = stage(next, stamp, stamp, &renewed).unwrap();
    assert!(matches_cut(&host, Some(next), false, later, Some(ap)));

    host.depart();
    assert!(!cut(&host, bsp)); // Failed register setup leaves the old AP row intact.
    host.observe_out(true);
    host.retire();
    let repark = attempt(&mut guest, true, 8192).unwrap();
    assert_eq!(repark.saved_sp, ap.saved_sp);
    assert!(!cut(&host, bsp));
    assert!(!matches_cut(&host, Some(STEP), false, bsp, Some(repark)));
    for count in [
        None,
        Some(Occurrence {
            ordinal: u64::MAX,
            ..origin
        }),
    ] {
        guest = count;
        assert!(attempt(&mut guest, true, 8192).is_none());
        host.count = count;
        host.depart();
        host.observe_out(true);
        host.retire();
        assert!(host.count.is_none());
        assert!(!cut(&host, bsp));
    }
}
