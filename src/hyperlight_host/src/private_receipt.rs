// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The Hyperlight Authors.

//! Private fresh KVM pilot. The receipt contains no handles or guest data.

/// A fresh KVM machine with a committed CPL0 boot and read-only archive.
#[derive(Clone, Copy)]
pub struct Admission {
    token: [u8; 16],
    elf: [u8; 32],
    elf_len: u64,
    archive_len: u64,
    ids: u8,
}

impl Admission {
    /// Digest of the original ELF, before loading or relocation.
    pub fn elf_sha256(&self) -> [u8; 32] {
        self.elf
    }
    /// Original ELF length in bytes.
    pub fn elf_len(&self) -> u64 {
        self.elf_len
    }
    /// Raw archive length before padding the sealed mapping.
    pub fn archive_len(&self) -> u64 {
        self.archive_len
    }
    /// Bit `i` means KVM successfully created vCPU `i` on this machine.
    pub fn vcpu_mask(&self) -> u8 {
        self.ids
    }
}

/// Returned after normal destruction of the matching sandbox and its fields.
pub struct Closed {
    begun: u64,
    joined: u64,
}

impl Closed {
    /// Includes the startup epoch.
    pub fn epochs_begun(&self) -> u64 {
        self.begun
    }
    /// Worker scopes joined with idle phases and zero active copies.
    pub fn epochs_joined(&self) -> u64 {
        self.joined
    }
}

pub(crate) struct Created {
    count: u8,
    ids: u8,
}

impl Created {
    pub(crate) fn new(count: u8) -> crate::Result<Self> {
        if !matches!(count, 2 | 4 | 8) {
            return Err(crate::new_error!(
                "private receipt supports only 2, 4 or 8 vCPUs"
            ));
        }
        Ok(Self { count, ids: 0 })
    }

    fn bit(id: u8) -> crate::Result<u8> {
        1u8.checked_shl(u32::from(id))
            .ok_or_else(|| crate::new_error!("unexpected private KVM vCPU ID"))
    }

    fn expected_mask(count: u8) -> crate::Result<u8> {
        if count == 8 {
            return Ok(u8::MAX);
        }
        1u8.checked_shl(u32::from(count))
            .map(|mask| mask - 1)
            .ok_or_else(|| crate::new_error!("unsupported private KVM vCPU count"))
    }

    pub(crate) fn record(&mut self, id: u8) -> crate::Result<()> {
        if id >= self.count {
            return Err(crate::new_error!("unexpected private KVM vCPU ID"));
        }
        let bit = Self::bit(id)?;
        if self.ids & bit != 0 {
            return Err(crate::new_error!("unexpected private KVM vCPU ID"));
        }
        self.ids |= bit;
        Ok(())
    }

    pub(crate) fn commit(
        self,
        elf: [u8; 32],
        elf_len: u64,
        mapped_len: Option<u64>,
    ) -> crate::Result<Ledger> {
        let archive_len = mapped_len
            .filter(|&n| n != 0)
            .ok_or_else(|| crate::new_error!("missing private read-only archive"))?;
        if self.ids != Self::expected_mask(self.count)? || elf_len == 0 {
            return Err(crate::new_error!("incomplete private admission"));
        }
        Ok(Ledger {
            admission: Admission {
                token: uuid::Uuid::new_v4().into_bytes(),
                elf,
                elf_len,
                archive_len,
                ids: self.ids,
            },
            begun: 0,
            joined: 0,
            failed: false,
            call_pending: false,
            calls: 0,
        })
    }
}

pub(crate) struct Ledger {
    admission: Admission,
    begun: u64,
    joined: u64,
    failed: bool,
    call_pending: bool,
    calls: u64,
}

impl Ledger {
    pub(crate) fn begin(&mut self) {
        if self.begun != self.joined || self.begun == u64::MAX {
            self.failed = true;
        }
        self.begun = self.begun.saturating_add(1);
    }

    pub(crate) fn joined_idle(&mut self) {
        if self.begun.checked_sub(self.joined) != Some(1) {
            self.failed = true;
        } else {
            self.joined += 1;
        }
    }

    // Keep an error or caught unwind sticky even when no VM entry was needed.
    pub(crate) fn start_call(&mut self) -> bool {
        self.failed |= self.call_pending;
        !std::mem::replace(&mut self.call_pending, true)
    }

    pub(crate) fn finish_call(&mut self) {
        self.failed |= !std::mem::take(&mut self.call_pending);
        self.calls = self.calls.saturating_add(1);
    }

    pub(crate) fn admission(&self) -> Option<Admission> {
        (!self.failed && self.begun == 1 && self.joined == 1).then_some(self.admission)
    }

    pub(crate) fn close(&self, boot: &Admission) -> Option<Closed> {
        (!self.failed
            && !self.call_pending
            && self.calls != 0
            && self.begun.checked_sub(1) == Some(self.calls)
            && self.begun == self.joined
            && self.admission.token == boot.token)
            .then_some(Closed {
                begun: self.begun,
                joined: self.joined,
            })
    }
}

pub(crate) fn after_drop<T>(owner: T, facts: Option<Closed>) -> Option<Closed> {
    let unwinding = std::thread::panicking();
    drop(owner);
    if unwinding { None } else { facts }
}

#[cfg(test)]
pub(crate) mod tests {
    use std::cell::Cell;
    use std::sync::mpsc::channel;
    use std::time::Duration;

    use super::*;

    pub(crate) fn inert_elf() -> Vec<u8> {
        use hyperlight_common::version_note::{
            FEATURE_SMP, GuestFeatures, HYPERLIGHT_FEATURES_NOTE_TYPE,
        };
        let desc = GuestFeatures {
            features: FEATURE_SMP,
            cpu_maxcount: 2,
        }
        .to_desc();
        crate::mem::elf::tests::elf_with_features(&[(
            "Hyperlight",
            HYPERLIGHT_FEATURES_NOTE_TYPE,
            &desc,
        )])
    }

    #[test]
    fn identity_covers_original_bytes_outside_load_segments() {
        use crate::mem::elf::ElfInfo;
        let mut bytes = inert_elf();
        for (len, expected) in [
            (
                4368,
                "07bfd7ba3374a642e76e5f4040433d3c6d2897b36f03c92101ab00e8a0416ca1",
            ),
            (
                4369,
                "d7db0e2742e9bddec6a9cf94af67207cd6347e7f5a8024d0f6a08e284d85aa36",
            ),
        ] {
            let (digest, original_len) = ElfInfo::original_identity(&bytes);
            assert_eq!(hex::encode(digest), expected);
            assert_eq!(original_len, len);
            let elf = ElfInfo::new(bytes.clone()).unwrap();
            let mut segment = vec![0u8; elf.get_va_size()];
            let base = elf.get_base_va();
            elf.load_at(base, &mut segment).unwrap();
            assert_eq!(&segment[..4], b"\x7fELF");
            bytes.push(b'x');
        }
    }

    fn topology(ids: &[u8], mapped: Option<u64>) -> crate::Result<Ledger> {
        topology_for_count(2, ids, mapped)
    }

    fn topology_for_count(count: u8, ids: &[u8], mapped: Option<u64>) -> crate::Result<Ledger> {
        let mut created = Created::new(count)?;
        for &id in ids {
            created.record(id)?;
        }
        created.commit([42; 32], 123, mapped)
    }

    fn startup() -> (Ledger, Admission) {
        let mut ledger = topology(&[0, 1], Some(19)).unwrap();
        assert!(ledger.admission().is_none());
        ledger.begin();
        assert!(ledger.admission().is_none());
        ledger.joined_idle();
        let boot = ledger.admission().unwrap();
        assert!(ledger.close(&boot).is_none());
        (ledger, boot)
    }

    #[test]
    fn incomplete_creation_does_not_admit() {
        for ids in [&[][..], &[0], &[1], &[0, 0], &[0, 2], &[0, 1, 1]] {
            assert!(topology(ids, Some(19)).is_err());
        }
        assert!(topology(&[1, 0], None).is_err());
        assert!(topology(&[1, 0], Some(0)).is_err());
        let (_, boot) = startup();
        assert_eq!(
            (
                boot.vcpu_mask(),
                boot.elf_sha256(),
                boot.elf_len(),
                boot.archive_len()
            ),
            (3, [42; 32], 123, 19)
        );
    }

    #[test]
    fn topology_accepts_complete_exact_sets_for_supported_counts() {
        for (count, ids, expected_mask) in [
            (2, &[0, 1][..], 0b0000_0011),
            (4, &[0, 1, 2, 3], 0b0000_1111),
            (8, &[0, 1, 2, 3, 4, 5, 6, 7], 0b1111_1111),
        ] {
            let mut ledger = topology_for_count(count, ids, Some(19)).unwrap();
            ledger.begin();
            ledger.joined_idle();
            assert_eq!(ledger.admission().unwrap().vcpu_mask(), expected_mask);
        }
    }

    #[test]
    fn topology_rejects_holes_duplicates_range_and_overflow() {
        assert!(topology_for_count(4, &[0, 1, 3], Some(19)).is_err());
        assert!(topology_for_count(8, &[0, 1, 2, 3, 4, 5, 6], Some(19)).is_err());
        assert!(topology_for_count(8, &[0, 1, 2, 3, 4, 5, 6, 8], Some(19)).is_err());
        assert!(topology_for_count(8, &[0, 1, 2, 3, 4, 5, 6, 6], Some(19)).is_err());
    }

    #[test]
    fn topology_rejects_unsupported_counts() {
        for count in [0, 1, 3, 5, 6, 7, 9] {
            assert!(topology_for_count(count, &[0, 1], Some(19)).is_err());
        }
    }

    #[test]
    fn close_requires_join_result_and_matching_instance() {
        let (mut ledger, boot) = startup();
        assert!(ledger.start_call());
        ledger.begin();
        let host = crate::mem::shared_mem::ExclusiveSharedMemory::new(page_size::get())
            .unwrap()
            .build()
            .0;
        let epoch = crate::hypervisor::epoch::Epoch::new(2, &host).unwrap();
        let mut worker = epoch.admit(1, ()).unwrap();
        std::thread::scope(|s| {
            let (release, wait) = channel();
            let (entered, ready) = channel();
            s.spawn(move || {
                worker
                    .cycle(
                        || (),
                        |(), _| {
                            entered.send(()).unwrap();
                            wait.recv_timeout(Duration::from_secs(5)).unwrap()
                        },
                    )
                    .unwrap();
            });
            ready.recv_timeout(Duration::from_secs(5)).unwrap();
            assert!(ledger.close(&boot).is_none());
            release.send(()).unwrap();
        });
        epoch.wait_idle();
        ledger.joined_idle();
        assert!(ledger.close(&boot).is_none());
        ledger.finish_call();
        assert!(ledger.close(&startup().1).is_none());
        let closed = ledger.close(&boot).unwrap();
        assert_eq!((closed.epochs_begun(), closed.epochs_joined()), (2, 2));
        // A later failure remains terminal even after a subsequent successful run.
        assert!(ledger.start_call());
        ledger.begin();
        ledger.joined_idle();
        assert!(!ledger.start_call());
        assert!(ledger.close(&boot).is_none());
    }

    #[test]
    fn unmatched_epoch_cannot_be_repaired_by_a_typed_result() {
        let (mut ledger, boot) = startup();
        assert!(ledger.start_call());
        ledger.begin();
        ledger.begin();
        ledger.joined_idle();
        ledger.finish_call();
        assert!(ledger.close(&boot).is_none());
    }

    #[test]
    fn unwinding_owner_cannot_publish() {
        struct DuringUnwind<'a>(&'a Cell<bool>, Option<Closed>);
        impl Drop for DuringUnwind<'_> {
            fn drop(&mut self) {
                self.0.set(after_drop((), self.1.take()).is_some());
            }
        }
        let (mut ledger, boot) = startup();
        ledger.start_call();
        ledger.begin();
        ledger.joined_idle();
        ledger.finish_call();
        let facts = ledger.close(&boot);
        assert!(facts.is_some());
        let published = Cell::new(true);
        let unwind = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _guard = DuringUnwind(&published, facts);
            panic!("synthetic unwind");
        }));
        assert!(unwind.is_err());
        assert!(!published.get());
    }

    #[test]
    fn close_publication_follows_all_field_drops() {
        struct Field<'a>(&'a Cell<u8>, u8, bool);
        impl Drop for Field<'_> {
            fn drop(&mut self) {
                assert_eq!(self.0.get(), self.1);
                self.0.set(self.1 + 1);
                assert!(!self.2, "late destruction failure");
            }
        }
        for late_failure in [false, true] {
            let (mut ledger, boot) = startup();
            ledger.start_call();
            ledger.begin();
            ledger.joined_idle();
            ledger.finish_call();
            let dropped = Cell::new(0);
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                after_drop(
                    (Field(&dropped, 0, false), Field(&dropped, 1, late_failure)),
                    ledger.close(&boot),
                )
            }));
            assert_eq!(dropped.get(), 2);
            if late_failure {
                assert!(result.is_err());
            } else {
                assert!(result.unwrap().is_some());
            }
        }
    }

    #[test]
    #[ignore = "bounded private host bookkeeping characterization"]
    fn inert_close_cost() {
        use std::hint::black_box;
        use std::time::Instant;

        for armed in [false, true, true, false] {
            let owners: Vec<_> = (0..4096)
                .map(|_| {
                    let (mut ledger, boot) = startup();
                    ledger.start_call();
                    ledger.begin();
                    ledger.joined_idle();
                    ledger.finish_call();
                    (ledger, boot)
                })
                .collect();
            let start = Instant::now();
            for owner in owners {
                if black_box(armed) {
                    let facts = owner.0.close(black_box(&owner.1));
                    assert!(black_box(after_drop(black_box(owner), facts)).is_some());
                } else {
                    let _ = black_box(owner);
                }
            }
            eprintln!("4096 inert closes armed={armed}: {:?}", start.elapsed());
        }
    }
}
