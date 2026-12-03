// SPDX-License-Identifier: Apache-2.0
// Copyright 2025 The Hyperlight Authors.

//! ELF note types for embedding hyperlight version metadata in guest binaries.
//!
//! Guest binaries built with `hyperlight-guest-bin` include a `.note.hyperlight-version`
//! ELF note section containing the crate version they were compiled against.
//! The host reads this section at load time to verify ABI compatibility.

/// The ELF note section name used to embed the hyperlight-guest-bin version in guest binaries.
pub const HYPERLIGHT_VERSION_SECTION: &str = ".note.hyperlight-version";

/// The owner name used in the ELF note header for hyperlight version metadata.
pub const HYPERLIGHT_NOTE_NAME: &str = "Hyperlight";

/// The note type value used in the ELF note header for hyperlight version metadata.
pub const HYPERLIGHT_NOTE_TYPE: u32 = 1;

/// The optional ELF note section a guest uses to declare capabilities.
///
/// Its owner name is [`HYPERLIGHT_NOTE_NAME`] and its type is
/// [`HYPERLIGHT_FEATURES_NOTE_TYPE`]. The descriptor is
/// [`FEATURES_DESC_SIZE`] little-endian bytes:
///
/// ```text
/// 0..8    u64  feature bitmask (FEATURE_SMP is bit 0)
/// 8..12   u32  cpu_maxcount: most vCPUs the guest supports
/// 12..16  u32  reserved, zero
/// ```
///
/// Guests without the note support one vCPU.
pub const HYPERLIGHT_FEATURES_SECTION: &str = ".note.hyperlight-features";

/// The ELF note type of the capability note.
pub const HYPERLIGHT_FEATURES_NOTE_TYPE: u32 = 2;

/// The guest can run on more than one vCPU.
pub const FEATURE_SMP: u64 = 1 << 0;

/// SMP re-entry discards cached queue state when the snapshot generation changes.
pub const FEATURE_SMP_SNAPSHOT_RESUME: u64 = 1 << 1;

/// Size of the capability note descriptor in bytes.
pub const FEATURES_DESC_SIZE: usize = 16;

/// Capabilities a guest declares in its capability note.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GuestFeatures {
    /// Bitmask of `FEATURE_*` bits. Unknown bits are ignored.
    pub features: u64,
    /// Most vCPUs the guest supports. Meaningful with [`FEATURE_SMP`].
    pub cpu_maxcount: u32,
}

impl GuestFeatures {
    /// Parse a note descriptor. Returns `None` if it is shorter than
    /// [`FEATURES_DESC_SIZE`]. Longer descriptors are accepted and the
    /// excess ignored.
    pub fn from_desc(desc: &[u8]) -> Option<Self> {
        let desc = desc.get(..FEATURES_DESC_SIZE)?;
        Some(Self {
            features: u64::from_le_bytes(desc[0..8].try_into().ok()?),
            cpu_maxcount: u32::from_le_bytes(desc[8..12].try_into().ok()?),
        })
    }

    /// Encode as a note descriptor.
    pub fn to_desc(&self) -> [u8; FEATURES_DESC_SIZE] {
        let mut desc = [0u8; FEATURES_DESC_SIZE];
        desc[0..8].copy_from_slice(&self.features.to_le_bytes());
        desc[8..12].copy_from_slice(&self.cpu_maxcount.to_le_bytes());
        desc
    }

    /// Most vCPUs the guest accepts, capped at
    /// [`MAX_VCPUS`](crate::layout::MAX_VCPUS). `None` if the guest does not
    /// declare [`FEATURE_SMP`] or declares a count of zero.
    pub fn smp_max_vcpus(&self) -> Option<u32> {
        if self.features & FEATURE_SMP == 0 || self.cpu_maxcount == 0 {
            return None;
        }
        Some(self.cpu_maxcount.min(crate::layout::MAX_VCPUS as u32))
    }

    /// Both SMP capability bits and a usable CPU count are required for resume.
    pub fn smp_snapshot_resume(&self) -> bool {
        self.smp_max_vcpus().is_some_and(|count| count >= 2)
            && self.features & FEATURE_SMP_SNAPSHOT_RESUME != 0
    }
}

/// Size of the ELF note header (namesz + descsz + type, each u32).
const NOTE_HEADER_SIZE: usize = 3 * size_of::<u32>();

/// Compute the padded size of the name field for a 64-bit ELF note.
///
/// The name must be padded so that the descriptor starts at an 8-byte
/// aligned offset from the start of the note entry:
/// `(NOTE_HEADER_SIZE + padded_name) % 8 == 0`.
pub const fn padded_name_size(name_len_with_nul: usize) -> usize {
    let desc_offset = NOTE_HEADER_SIZE + name_len_with_nul;
    let padding = (8 - (desc_offset % 8)) % 8;
    name_len_with_nul + padding
}

/// Compute the padded size of the descriptor field for a 64-bit ELF note.
///
/// The descriptor must be padded so that the next note entry starts at
/// an 8-byte aligned offset: `padded_desc % 8 == 0`.
pub const fn padded_desc_size(desc_len_with_nul: usize) -> usize {
    let padding = (8 - (desc_len_with_nul % 8)) % 8;
    desc_len_with_nul + padding
}

/// An ELF note structure suitable for embedding in a `#[link_section]` static.
///
/// Follows the System V gABI note format as specified in
/// <https://www.sco.com/developers/gabi/latest/ch5.pheader.html#note_section>.
///
/// `NAME_SZ` and `DESC_SZ` are the **padded** sizes of the name and descriptor
/// arrays (including null terminator and alignment padding). Use
/// [`padded_name_size`] and [`padded_desc_size`] to compute them from
/// `str.len() + 1` (the null-terminated length).
///
/// The constructor enforces these constraints with compile-time assertions.
#[repr(C, align(8))]
pub struct ElfNote<const NAME_SZ: usize, const DESC_SZ: usize> {
    namesz: u32,
    descsz: u32,
    n_type: u32,
    // NAME_SZ includes the null terminator and padding to align `desc`
    // to an 8-byte boundary. Must equal `padded_name_size(namesz)`.
    // Enforced at compile time by `new()`.
    name: [u8; NAME_SZ],
    // DESC_SZ includes the null terminator and padding so the total
    // note size is a multiple of 8. Must equal `padded_desc_size(descsz)`.
    // Enforced at compile time by `new()`.
    desc: [u8; DESC_SZ],
}

// SAFETY: ElfNote contains only plain data (`u32` and `[u8; N]`).
// Required because ElfNote is used in a `static` (for `#[link_section]`),
// and `static` values must be `Sync`.
unsafe impl<const N: usize, const D: usize> Sync for ElfNote<N, D> {}

impl<const NAME_SZ: usize, const DESC_SZ: usize> ElfNote<NAME_SZ, DESC_SZ> {
    /// Create a new ELF note from a name string, descriptor string, and type.
    ///
    /// # Panics
    ///
    /// Panics at compile time if `NAME_SZ` or `DESC_SZ` don't match
    /// `padded_name_size(name.len() + 1)` or `padded_desc_size(desc.len() + 1)`.
    pub const fn new(name: &str, desc: &str, n_type: u32) -> Self {
        // NAME_SZ and DESC_SZ must match the padded sizes.
        assert!(
            NAME_SZ == padded_name_size(name.len() + 1),
            "NAME_SZ must equal padded_name_size(name.len() + 1)"
        );
        assert!(
            DESC_SZ == padded_desc_size(desc.len() + 1),
            "DESC_SZ must equal padded_desc_size(desc.len() + 1)"
        );

        // desc must start at an 8-byte aligned offset from the note start.
        assert!(
            core::mem::offset_of!(Self, desc).is_multiple_of(8),
            "desc is not 8-byte aligned"
        );

        // Total note size must be a multiple of 8 for next-entry alignment.
        assert!(
            size_of::<Self>().is_multiple_of(8),
            "total note size is not 8-byte aligned"
        );

        Self {
            namesz: (name.len() + 1) as u32,
            descsz: (desc.len() + 1) as u32,
            n_type,
            name: pad_str_to_array(name),
            desc: pad_str_to_array(desc),
        }
    }
}

/// Copy a string into a zero-initialised byte array at compile time.
const fn pad_str_to_array<const N: usize>(s: &str) -> [u8; N] {
    let bytes = s.as_bytes();
    let mut result = [0u8; N];
    let mut i = 0;
    while i < bytes.len() {
        result[i] = bytes[i];
        i += 1;
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn features_desc_round_trips() {
        let f = GuestFeatures {
            features: FEATURE_SMP | 0x80,
            cpu_maxcount: 8,
        };
        assert_eq!(GuestFeatures::from_desc(&f.to_desc()), Some(f));
        assert_eq!(f.smp_max_vcpus(), Some(8));
    }

    #[test]
    fn features_desc_rejects_short_and_ignores_excess() {
        let f = GuestFeatures {
            features: FEATURE_SMP,
            cpu_maxcount: 2,
        };
        let desc = f.to_desc();
        for len in 0..FEATURES_DESC_SIZE {
            assert_eq!(GuestFeatures::from_desc(&desc[..len]), None);
        }
        let mut long = desc.to_vec();
        long.extend_from_slice(&[0xff; 8]);
        assert_eq!(GuestFeatures::from_desc(&long), Some(f));
    }

    #[test]
    fn smp_max_vcpus_is_bounded() {
        let mk = |features, cpu_maxcount| GuestFeatures {
            features,
            cpu_maxcount,
        };
        assert_eq!(mk(0, 8).smp_max_vcpus(), None);
        assert_eq!(mk(FEATURE_SMP, 0).smp_max_vcpus(), None);
        assert_eq!(mk(FEATURE_SMP, 1).smp_max_vcpus(), Some(1));
        assert_eq!(mk(FEATURE_SMP, u32::MAX).smp_max_vcpus(), Some(64));
        assert_eq!(mk(!FEATURE_SMP, 8).smp_max_vcpus(), None);
    }

    #[test]
    fn snapshot_resume_needs_both_bits_and_multiple_cpus() {
        let both = FEATURE_SMP | FEATURE_SMP_SNAPSHOT_RESUME;
        for (features, cpu_maxcount, expected) in [
            (FEATURE_SMP, 2, false),
            (FEATURE_SMP_SNAPSHOT_RESUME, 2, false),
            (both, 1, false),
            (both, 2, true),
        ] {
            let note = GuestFeatures {
                features,
                cpu_maxcount,
            };
            assert_eq!(note.smp_snapshot_resume(), expected);
        }
    }
}
