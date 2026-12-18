// SPDX-License-Identifier: Apache-2.0
// Copyright 2025 The Hyperlight Authors.

use core::mem::{align_of, offset_of, size_of};
use core::num::{NonZeroU16, NonZeroUsize};

#[cfg_attr(target_arch = "x86_64", path = "arch/amd64/layout.rs")]
#[cfg_attr(target_arch = "aarch64", path = "arch/aarch64/layout.rs")]
mod arch;

pub use arch::{
    SCRATCH_TOP_GPA, SCRATCH_TOP_GVA, SNAPSHOT_PT_GVA_MAX, SNAPSHOT_PT_GVA_MIN,
    VIRTQ_BUFFER_GVA_END, VIRTQ_BUFFER_GVA_START, io_page,
};
#[cfg(target_arch = "aarch64")]
pub use arch::{WHP_GICD_BASE_GPA, WHP_GICR_BASE_GPA, WHP_GITS_TRANSLATOR_BASE_GPA};

use crate::virtq;

const EXN_STACK_ALIGNMENT: usize = 16;
/// Pages reserved for the exception stack and scratch-top metadata.
pub const SCRATCH_TOP_RESERVED_PAGES: usize = 12;

/// Guest-physical address of the xAPIC MMIO page, reserved for SMP guests.
pub const XAPIC_BASE_GPA: u64 = 0xFEE0_0000;

/// Largest logical vCPU count a sandbox can request.
pub const MAX_VCPUS: usize = 64;

/// Interpret the vCPU count published in scratch-top metadata.
///
/// The slot was formerly reserved padding that hosts left zero, so zero
/// means one vCPU. Values above [`MAX_VCPUS`] are invalid.
pub const fn scratch_top_num_vcpus(raw: u64) -> Option<usize> {
    match raw {
        0 => Some(1),
        1..=MAX_VCPUS_U64 => Some(raw as usize),
        _ => None,
    }
}

const MAX_VCPUS_U64: u64 = MAX_VCPUS as u64;

// Fields are listed in ascending-address order. Public offsets are measured
// down from the top of scratch memory.
#[repr(C)]
struct ScratchTopMetadata {
    /// Host-published logical vCPU count. It also keeps the exception stack
    /// 16-byte aligned. Hosts that predate SMP, and every single-vCPU
    /// sandbox, leave it zero; read zero as one (see
    /// [`scratch_top_num_vcpus`]).
    num_vcpus: u64,
    /// Host-published capacity of each H2G buffer.
    h2g_buffer_size: u64,
    /// Number of pages reserved for the H2G pool.
    h2g_pool_pages: u64,
    /// Host-published H2G descriptor count.
    h2g_queue_size: u64,
    /// Host-published capacity of each G2H upper-tier buffer.
    g2h_buffer_size: u64,
    /// Number of pages reserved for the G2H pool.
    g2h_pool_pages: u64,
    /// Host-published G2H descriptor count.
    g2h_queue_size: u64,
    /// Host-published GPA of the fixed transport arena.
    transport_arena_gpa: u64,
    /// Pending guest log filter update.
    guest_log_level: u64,
    /// Seed request for libc's pseudorandom number generator.
    libc_rng_seed: u64,
    /// Generation of the snapshot backing the sandbox.
    snapshot_generation: u64,
    /// GPA of the snapshot page-table copy in scratch memory.
    snapshot_pt_gpa_base: u64,
    /// Next GPA available to the dynamic scratch allocator.
    allocator: u64,
    /// Size of the scratch region in bytes.
    scratch_size: u64,
}

const fn scratch_top_offset(field_offset: usize) -> u64 {
    (size_of::<ScratchTopMetadata>() - field_offset) as u64
}

pub const SCRATCH_TOP_NUM_VCPUS_OFFSET: u64 =
    scratch_top_offset(offset_of!(ScratchTopMetadata, num_vcpus));
pub const SCRATCH_TOP_G2H_QUEUE_SIZE_OFFSET: u64 =
    scratch_top_offset(offset_of!(ScratchTopMetadata, g2h_queue_size));
pub const SCRATCH_TOP_G2H_POOL_PAGES_OFFSET: u64 =
    scratch_top_offset(offset_of!(ScratchTopMetadata, g2h_pool_pages));
pub const SCRATCH_TOP_G2H_BUFFER_SIZE_OFFSET: u64 =
    scratch_top_offset(offset_of!(ScratchTopMetadata, g2h_buffer_size));
pub const SCRATCH_TOP_H2G_QUEUE_SIZE_OFFSET: u64 =
    scratch_top_offset(offset_of!(ScratchTopMetadata, h2g_queue_size));
pub const SCRATCH_TOP_H2G_POOL_PAGES_OFFSET: u64 =
    scratch_top_offset(offset_of!(ScratchTopMetadata, h2g_pool_pages));
pub const SCRATCH_TOP_H2G_BUFFER_SIZE_OFFSET: u64 =
    scratch_top_offset(offset_of!(ScratchTopMetadata, h2g_buffer_size));
pub const SCRATCH_TOP_TRANSPORT_ARENA_GPA_OFFSET: u64 =
    scratch_top_offset(offset_of!(ScratchTopMetadata, transport_arena_gpa));
pub const SCRATCH_TOP_SIZE_OFFSET: u64 =
    scratch_top_offset(offset_of!(ScratchTopMetadata, scratch_size));
pub const SCRATCH_TOP_ALLOCATOR_OFFSET: u64 =
    scratch_top_offset(offset_of!(ScratchTopMetadata, allocator));
pub const SCRATCH_TOP_SNAPSHOT_PT_GPA_BASE_OFFSET: u64 =
    scratch_top_offset(offset_of!(ScratchTopMetadata, snapshot_pt_gpa_base));
pub const SCRATCH_TOP_SNAPSHOT_GENERATION_OFFSET: u64 =
    scratch_top_offset(offset_of!(ScratchTopMetadata, snapshot_generation));
pub const SCRATCH_TOP_LIBC_RNG_SEED_OFFSET: u64 =
    scratch_top_offset(offset_of!(ScratchTopMetadata, libc_rng_seed));
pub const SCRATCH_TOP_GUEST_LOG_LEVEL_OFFSET: u64 =
    scratch_top_offset(offset_of!(ScratchTopMetadata, guest_log_level));
pub const SCRATCH_TOP_EXN_STACK_OFFSET: u64 = size_of::<ScratchTopMetadata>() as u64;

const _: () = {
    assert!(
        size_of::<ScratchTopMetadata>().is_multiple_of(EXN_STACK_ALIGNMENT),
        "pad ScratchTopMetadata at its low end to keep the exception stack 16-byte aligned"
    );
    assert!(SCRATCH_TOP_SIZE_OFFSET == 0x08);
    assert!(SCRATCH_TOP_ALLOCATOR_OFFSET == 0x10);
    assert!(SCRATCH_TOP_SNAPSHOT_PT_GPA_BASE_OFFSET == 0x18);
    assert!(SCRATCH_TOP_SNAPSHOT_GENERATION_OFFSET == 0x20);
    assert!(SCRATCH_TOP_LIBC_RNG_SEED_OFFSET == 0x28);
    assert!(SCRATCH_TOP_GUEST_LOG_LEVEL_OFFSET == 0x30);
    assert!(SCRATCH_TOP_TRANSPORT_ARENA_GPA_OFFSET == 0x38);
    assert!(SCRATCH_TOP_G2H_QUEUE_SIZE_OFFSET == 0x40);
    assert!(SCRATCH_TOP_G2H_POOL_PAGES_OFFSET == 0x48);
    assert!(SCRATCH_TOP_G2H_BUFFER_SIZE_OFFSET == 0x50);
    assert!(SCRATCH_TOP_H2G_QUEUE_SIZE_OFFSET == 0x58);
    assert!(SCRATCH_TOP_H2G_POOL_PAGES_OFFSET == 0x60);
    assert!(SCRATCH_TOP_H2G_BUFFER_SIZE_OFFSET == 0x68);
    assert!(SCRATCH_TOP_EXN_STACK_OFFSET == 0x70);
    assert!(SCRATCH_TOP_NUM_VCPUS_OFFSET == 0x70);
    assert!(SCRATCH_TOP_RESERVED_PAGES == 12);
    assert!(SCRATCH_TRANSPORT_GAP_PAGES == 1);
    assert!(size_of::<VcpuStartBlock>() == 64 && align_of::<VcpuStartBlock>() == 64);
    assert!(size_of::<VcpuIpiControl>() == 64 && align_of::<VcpuIpiControl>() == 64);

    assert!(VIRTQ_BUFFER_GVA_START < VIRTQ_BUFFER_GVA_END);
    assert!((VIRTQ_BUFFER_GVA_START as usize).is_multiple_of(crate::vmem::PAGE_SIZE));
    assert!((VIRTQ_BUFFER_GVA_END as usize).is_multiple_of(crate::vmem::PAGE_SIZE));
    assert!(VIRTQ_BUFFER_GVA_START > SNAPSHOT_PT_GVA_MAX as u64);

    assert!(VIRTQ_BUFFER_GVA_END < scratch_base_gva(16 * 1024 * 1024 * 1024));
    assert!((SCRATCH_TOP_GPA as u64) < VIRTQ_BUFFER_GVA_END - VIRTQ_BUFFER_GVA_START);
};

/// Unmapped pages between the transport arena and the reserved top pages.
/// On amd64 an exception stack overrun faults in them before it reaches the
/// arena. aarch64 exception vectors lower SP before their first store, so
/// nested faults there can step past them.
pub const SCRATCH_TRANSPORT_GAP_PAGES: usize = 1;

/// Start of the reserved pages at the top of scratch. The transport arena
/// sits [`SCRATCH_TRANSPORT_GAP_PAGES`] below it. A guest's page allocator
/// stops at the arena GPA the host publishes.
pub const fn scratch_reserved_top_gpa() -> u64 {
    (SCRATCH_TOP_GPA + 1 - SCRATCH_TOP_RESERVED_PAGES * crate::vmem::PAGE_SIZE) as u64
}

/// [`scratch_reserved_top_gpa`] in the scratch mapping.
pub const fn scratch_reserved_top_gva() -> u64 {
    SCRATCH_TOP_GVA as u64 + 1 - (SCRATCH_TOP_RESERVED_PAGES * crate::vmem::PAGE_SIZE) as u64
}

/// Exclusive end of the transport arena: the reserved top pages, less the
/// guard pages between them.
pub const fn scratch_transport_end_gpa() -> u64 {
    scratch_reserved_top_gpa() - (SCRATCH_TRANSPORT_GAP_PAGES * crate::vmem::PAGE_SIZE) as u64
}

/// [`scratch_transport_end_gpa`] in the scratch mapping.
pub const fn scratch_transport_end_gva() -> u64 {
    scratch_reserved_top_gva() - (SCRATCH_TRANSPORT_GAP_PAGES * crate::vmem::PAGE_SIZE) as u64
}

pub fn scratch_base_gpa(size: usize) -> u64 {
    (SCRATCH_TOP_GPA - size + 1) as u64
}
pub const fn scratch_base_gva(size: usize) -> u64 {
    (SCRATCH_TOP_GVA - size + 1) as u64
}

/// Compute fixed scratch overhead for a sandbox, saturating at [`usize::MAX`].
///
/// `transport_len` covers the transport arena (rings, mailbox and buffer
/// pools) and the [`SCRATCH_TRANSPORT_GAP_PAGES`] above it. Snapshot page
/// tables and runtime allocations need additional scratch.
pub fn min_scratch_size(transport_len: usize) -> usize {
    arch::min_scratch_size()
        .and_then(|fixed| fixed.checked_add(transport_len))
        .unwrap_or(usize::MAX)
}

/// Validated address independent dimensions for one transport queue.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QueueDims {
    size: NonZeroU16,
    pool_pages: NonZeroUsize,
}

impl QueueDims {
    /// Validate queue dimensions and their byte lengths.
    pub fn new(size: usize, pool_pages: usize) -> Option<Self> {
        let size = u16::try_from(size).ok()?;
        let size = NonZeroU16::new(size)?;

        if !size.get().is_power_of_two() {
            return None;
        }

        let pool_pages = NonZeroUsize::new(pool_pages)?;
        pool_pages.get().checked_mul(crate::vmem::PAGE_SIZE)?;
        Some(Self { size, pool_pages })
    }

    /// Number of descriptors in the queue.
    pub const fn size(&self) -> NonZeroU16 {
        self.size
    }

    /// Number of pages in the queue's buffer pool.
    pub const fn pool_pages(&self) -> NonZeroUsize {
        self.pool_pages
    }

    /// Ring length in bytes, including event suppressions.
    pub fn ring_len(&self) -> usize {
        virtq::Layout::query_size(usize::from(self.size.get()))
    }

    /// Pool length in bytes.
    pub fn pool_len(&self) -> usize {
        self.pool_pages.get() * crate::vmem::PAGE_SIZE
    }
}

/// Per-vCPU start parameters an application processor boots from.
///
/// vCPU 0 fills `start_blk[target]` before it starts `target`. The host
/// validates every field before use.
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VcpuStartBlock {
    /// Initial boot entry.
    pub entry_gva: u64,
    /// Fixed re-entry stub.
    pub resume_gva: u64,
    /// Top of the processor's idle and resume stack, 16-byte aligned.
    pub sp_gva: u64,
    /// Per-CPU base: `GS_BASE` on x86-64, `TPIDR_EL1` on arm64.
    pub percpu_base: u64,
    /// Guest-defined argument.
    pub arg_gva: u64,
    _pad: [u64; 3],
}

/// Per-vCPU inter-processor interrupt and park control, one cache line
/// per vCPU to avoid false sharing.
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VcpuIpiControl {
    /// Target bitmask for a multicast `SendIpi` (target `0xFFFF`).
    pub send_mask: u64,
    /// Pending paravirtualized IPI vectors `32..=95` (`bit = vector - 32`).
    pub pv_irq_pending: u64,
    /// Relative deadline in nanoseconds for `ParkVcpu`. Zero means none.
    pub park_deadline_ns: u64,
    /// Pending paravirtualized IPI vectors `96..=255` (`word = (vector - 96) / 64`, `bit = (vector - 96) % 64`).
    pub pv_irq_pending_ext: [u64; 3],
    _pad: [u64; 2],
}

const _: () = {
    assert!(core::mem::size_of::<VcpuStartBlock>() == 64);
    assert!(core::mem::align_of::<VcpuStartBlock>() == 64);
    assert!(core::mem::size_of::<VcpuIpiControl>() == 64);
    assert!(core::mem::align_of::<VcpuIpiControl>() == 64);
    assert!(core::mem::offset_of!(VcpuIpiControl, send_mask) == 0);
    assert!(core::mem::offset_of!(VcpuIpiControl, pv_irq_pending) == 8);
    assert!(core::mem::offset_of!(VcpuIpiControl, park_deadline_ns) == 16);
    assert!(core::mem::offset_of!(VcpuIpiControl, pv_irq_pending_ext) == 24);
};

impl VcpuIpiControl {
    /// Scheduler unpark / wake paravirtualized IPI vector (`0xf3`).
    pub const WAKE_VECTOR: u8 = 0xf3;
    /// Host-to-guest async completion notification vector (`0xf4`).
    pub const ASYNC_COMPLETE_VECTOR: u8 = 0xf4;

    /// Byte offsets within `VcpuIpiControl` of the four 64-bit PV IRQ pending words.
    pub const PV_IRQ_WORD_OFFSETS: [usize; 4] = [8, 24, 32, 40];

    /// Map an IPI `vector` (`32..=255`) to `(byte_offset_in_block, bit_mask)`.
    /// Returns `None` for architectural exception vectors `0..32`.
    pub const fn pv_irq_slot(vector: u8) -> Option<(usize, u64)> {
        if vector < 32 {
            return None;
        }
        let bit_index = (vector - 32) as usize;
        Some((
            Self::PV_IRQ_WORD_OFFSETS[bit_index / 64],
            1u64 << (bit_index % 64),
        ))
    }
}

/// Addresses of the rings, the initialization mailbox, and pools in one
/// fixed arena.
///
/// The G2H ring begins at the arena base. The H2G ring is descriptor aligned.
/// The mailbox is `u64` aligned. All pools are page aligned.
///
/// ```text
/// +----------+-----+----------+-----+-----+-----+----------+----------+
/// | G2H ring | pad | H2G ring | pad | mbx | pad | G2H pool | H2G pool |
/// +----------+-----+----------+-----+-----+-----+----------+----------+
/// ```
///
/// With more than one vCPU, each vCPU `i >= 1` also has its own G2H ring and
/// pool, and the arena gains per-vCPU control blocks. The single-vCPU bytes
/// above do not move:
///
/// ```text
/// ... | mbx | pad | G2H[1..N] rings | pad | start_blk[N] | ipi_ctl[N] | pad |
/// ... | G2H[0] pool | H2G[0] pool | G2H[1..N] pools |
/// ```
///
/// With one vCPU the extra regions have zero length.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TransportArena {
    /// Address of the G2H ring and base of the arena.
    g2h_ring_addr: u64,
    /// Address of the H2G ring.
    h2g_ring_addr: u64,
    /// Address of the initialization mailbox.
    mbx_addr: u64,
    /// Address of the G2H pool.
    g2h_pool_addr: u64,
    /// Address of the H2G pool.
    h2g_pool_addr: u64,
    /// Page-aligned length occupied by both rings and the mailbox.
    ring_span_len: usize,
    /// Total page-aligned arena length.
    len: usize,
    /// Logical vCPU count, `1..=MAX_VCPUS`.
    num_vcpus: usize,
    /// Address of the G2H ring of vCPU 1; meaningful when `num_vcpus > 1`.
    extra_g2h_rings_addr: u64,
    /// Distance between consecutive per-vCPU G2H rings.
    g2h_ring_stride: usize,
    /// Address of the first start block; meaningful when `num_vcpus > 1`.
    start_blk_addr: u64,
    /// Address of the first IPI control block; meaningful when `num_vcpus > 1`.
    ipi_ctl_addr: u64,
    /// Address of the G2H pool of vCPU 1; meaningful when `num_vcpus > 1`.
    extra_g2h_pools_addr: u64,
    /// Length of one G2H pool.
    g2h_pool_len: usize,
}

impl TransportArena {
    /// Derive one single-vCPU transport arena from its base address and
    /// queue dimensions.
    pub fn new(base_addr: u64, g2h: QueueDims, h2g: QueueDims) -> Option<Self> {
        Self::new_smp(base_addr, 1, g2h, h2g)
    }

    /// Derive a transport arena for `num_vcpus` vCPUs, each with its own G2H
    /// queue of dimensions `g2h`. Every vCPU shares H2G queue 0 and the
    /// mailbox. For one vCPU the result is identical to [`Self::new`].
    ///
    /// Returns `None` if `num_vcpus` is zero or exceeds [`MAX_VCPUS`], if
    /// `base_addr` is not page aligned, or if any length or address
    /// overflows.
    pub fn new_smp(
        base_addr: u64,
        num_vcpus: usize,
        g2h: QueueDims,
        h2g: QueueDims,
    ) -> Option<Self> {
        if !base_addr.is_multiple_of(crate::vmem::PAGE_SIZE as u64)
            || num_vcpus == 0
            || num_vcpus > MAX_VCPUS
        {
            return None;
        }
        let extra = num_vcpus - 1;

        let h2g_ring_offset = g2h
            .ring_len()
            .checked_next_multiple_of(virtq::Descriptor::ALIGN)?;

        let mbx_offset = h2g_ring_offset
            .checked_add(h2g.ring_len())?
            .checked_next_multiple_of(align_of::<u64>())?;

        let mbx_end = mbx_offset.checked_add(size_of::<u64>())?;

        let g2h_ring_stride = g2h
            .ring_len()
            .checked_next_multiple_of(virtq::Descriptor::ALIGN)?;
        let (extra_rings_offset, start_blk_offset, ipi_ctl_offset, rings_end) = if extra == 0 {
            (0, 0, 0, mbx_end)
        } else {
            let extra_rings_offset = mbx_end.checked_next_multiple_of(virtq::Descriptor::ALIGN)?;
            let start_blk_offset = extra_rings_offset
                .checked_add(extra.checked_mul(g2h_ring_stride)?)?
                .checked_next_multiple_of(align_of::<VcpuStartBlock>())?;
            let ipi_ctl_offset = start_blk_offset
                .checked_add(num_vcpus.checked_mul(size_of::<VcpuStartBlock>())?)?
                .checked_next_multiple_of(align_of::<VcpuIpiControl>())?;
            let rings_end =
                ipi_ctl_offset.checked_add(num_vcpus.checked_mul(size_of::<VcpuIpiControl>())?)?;
            (
                extra_rings_offset,
                start_blk_offset,
                ipi_ctl_offset,
                rings_end,
            )
        };

        let g2h_pool_offset = rings_end.checked_next_multiple_of(crate::vmem::PAGE_SIZE)?;

        let g2h_pool_len = g2h.pool_len();
        let h2g_pool_offset = g2h_pool_offset.checked_add(g2h_pool_len)?;

        let h2g_pool_len = h2g.pool_len();
        let extra_pools_offset = h2g_pool_offset.checked_add(h2g_pool_len)?;
        let len = extra_pools_offset.checked_add(extra.checked_mul(g2h_pool_len)?)?;

        let addr = |offset: usize| base_addr.checked_add(u64::try_from(offset).ok()?);
        let _end_addr = addr(len)?;

        Some(Self {
            g2h_ring_addr: base_addr,
            h2g_ring_addr: addr(h2g_ring_offset)?,
            mbx_addr: addr(mbx_offset)?,
            g2h_pool_addr: addr(g2h_pool_offset)?,
            h2g_pool_addr: addr(h2g_pool_offset)?,
            ring_span_len: g2h_pool_offset,
            len,
            num_vcpus,
            extra_g2h_rings_addr: addr(extra_rings_offset)?,
            g2h_ring_stride,
            start_blk_addr: addr(start_blk_offset)?,
            ipi_ctl_addr: addr(ipi_ctl_offset)?,
            extra_g2h_pools_addr: addr(extra_pools_offset)?,
            g2h_pool_len,
        })
    }

    /// Logical vCPU count the arena was sized for.
    pub const fn num_vcpus(&self) -> usize {
        self.num_vcpus
    }

    /// Address of the G2H ring of `vcpu`, or `None` if out of range.
    pub fn g2h_ring_addr_for(&self, vcpu: usize) -> Option<u64> {
        match vcpu {
            0 => Some(self.g2h_ring_addr),
            v if v < self.num_vcpus => self
                .extra_g2h_rings_addr
                .checked_add(((v - 1) * self.g2h_ring_stride) as u64),
            _ => None,
        }
    }

    /// Address of the G2H pool of `vcpu`, or `None` if out of range.
    pub fn g2h_pool_addr_for(&self, vcpu: usize) -> Option<u64> {
        match vcpu {
            0 => Some(self.g2h_pool_addr),
            v if v < self.num_vcpus => self
                .extra_g2h_pools_addr
                .checked_add(((v - 1) * self.g2h_pool_len) as u64),
            _ => None,
        }
    }

    /// Address of the start block of `vcpu`. `None` if out of range or the
    /// arena is single-vCPU, which has no control blocks.
    pub fn start_block_addr(&self, vcpu: usize) -> Option<u64> {
        (self.num_vcpus > 1 && vcpu < self.num_vcpus)
            .then(|| self.start_blk_addr + (vcpu * size_of::<VcpuStartBlock>()) as u64)
    }

    /// Address of the IPI control block of `vcpu`. `None` if out of range or
    /// the arena is single-vCPU.
    pub fn ipi_control_addr(&self, vcpu: usize) -> Option<u64> {
        (self.num_vcpus > 1 && vcpu < self.num_vcpus)
            .then(|| self.ipi_ctl_addr + (vcpu * size_of::<VcpuIpiControl>()) as u64)
    }

    /// Base address of the arena.
    pub const fn base_addr(&self) -> u64 {
        self.g2h_ring_addr
    }

    /// Address of the G2H ring.
    pub const fn g2h_ring_addr(&self) -> u64 {
        self.g2h_ring_addr
    }

    /// Address of the H2G ring.
    pub const fn h2g_ring_addr(&self) -> u64 {
        self.h2g_ring_addr
    }

    /// Address of the initialization mailbox.
    pub const fn mbx_addr(&self) -> u64 {
        self.mbx_addr
    }

    /// Byte offset of the initialization mailbox from the arena base.
    pub const fn mbx_offset(&self) -> usize {
        // `new` proves this difference is nonnegative and fits in `usize`.
        (self.mbx_addr - self.g2h_ring_addr) as usize
    }

    /// Address of the G2H pool.
    pub const fn g2h_pool_addr(&self) -> u64 {
        self.g2h_pool_addr
    }

    /// Address of the H2G pool.
    pub const fn h2g_pool_addr(&self) -> u64 {
        self.h2g_pool_addr
    }

    /// Page-aligned length occupied by both rings and the mailbox.
    pub const fn ring_span_len(&self) -> usize {
        self.ring_span_len
    }

    /// Total page-aligned arena length.
    pub const fn size(&self) -> usize {
        self.len
    }

    /// Exclusive end address of the arena.
    pub const fn end_addr(&self) -> u64 {
        self.g2h_ring_addr + self.len as u64
    }

    /// Convert the arena's absolute addresses into offsets from the arena base.
    pub fn to_offsets(&self) -> (usize, usize, usize, usize, usize) {
        #[allow(clippy::unwrap_used)] // `new` proves every stored offset fits in `usize`.
        let to_offset = |addr| usize::try_from(addr - self.g2h_ring_addr).unwrap();

        (
            to_offset(self.h2g_ring_addr),
            to_offset(self.mbx_addr),
            to_offset(self.g2h_pool_addr),
            to_offset(self.h2g_pool_addr),
            self.len,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vcpu_ipi_control_pv_irq_slots_cover_all_user_vectors() {
        for v in 0u8..32 {
            assert_eq!(VcpuIpiControl::pv_irq_slot(v), None);
        }
        assert_eq!(VcpuIpiControl::pv_irq_slot(32), Some((8, 1)));
        assert_eq!(VcpuIpiControl::pv_irq_slot(95), Some((8, 1u64 << 63)));
        assert_eq!(VcpuIpiControl::pv_irq_slot(96), Some((24, 1)));
        assert_eq!(VcpuIpiControl::pv_irq_slot(159), Some((24, 1u64 << 63)));
        assert_eq!(VcpuIpiControl::pv_irq_slot(160), Some((32, 1)));
        assert_eq!(VcpuIpiControl::pv_irq_slot(223), Some((32, 1u64 << 63)));
        assert_eq!(VcpuIpiControl::pv_irq_slot(224), Some((40, 1)));
        assert_eq!(VcpuIpiControl::pv_irq_slot(0xf2), Some((40, 1u64 << 18)));
        assert_eq!(VcpuIpiControl::pv_irq_slot(0xf3), Some((40, 1u64 << 19)));
        assert_eq!(VcpuIpiControl::pv_irq_slot(255), Some((40, 1u64 << 31)));
    }

    #[test]
    fn queue_dims_validate_byte_lengths() {
        let max_pages = usize::MAX / crate::vmem::PAGE_SIZE;
        let dims = QueueDims::new(32768, max_pages).unwrap();

        assert_eq!(dims.ring_len(), 0x80008);
        assert_eq!(dims.pool_len(), max_pages * crate::vmem::PAGE_SIZE);

        for (size, pages) in [
            (0, 1),
            (3, 1),
            (usize::MAX, 1),
            (64, 0),
            (64, max_pages + 1),
        ] {
            assert_eq!(QueueDims::new(size, pages), None);
        }
    }

    #[test]
    fn transport_arena_derives_aligned_regions() {
        let base = 0x1_0000;
        let g2h = QueueDims::new(64, 8).unwrap();
        let h2g = QueueDims::new(32, 4).unwrap();
        let arena = TransportArena::new(base, g2h, h2g).unwrap();

        assert_eq!(arena.g2h_ring_addr(), base);
        assert!(
            arena
                .h2g_ring_addr()
                .is_multiple_of(virtq::Descriptor::ALIGN as u64)
        );
        assert!(arena.mbx_addr().is_multiple_of(align_of::<u64>() as u64));
        assert!(
            arena
                .g2h_pool_addr()
                .is_multiple_of(crate::vmem::PAGE_SIZE as u64)
        );
        assert_eq!(
            arena.h2g_pool_addr(),
            base + 9 * crate::vmem::PAGE_SIZE as u64
        );
        assert_eq!(arena.end_addr(), base + 13 * crate::vmem::PAGE_SIZE as u64);
        assert_eq!(
            arena.to_offsets(),
            (
                0x410,
                0x618,
                crate::vmem::PAGE_SIZE,
                9 * crate::vmem::PAGE_SIZE,
                13 * crate::vmem::PAGE_SIZE,
            )
        );
        assert_eq!(arena.ring_span_len(), crate::vmem::PAGE_SIZE);
        assert_eq!(arena.size(), 13 * crate::vmem::PAGE_SIZE);
        assert_eq!(TransportArena::new(base + 1, g2h, h2g), None);

        let oversized = QueueDims::new(64, usize::MAX / crate::vmem::PAGE_SIZE).unwrap();
        assert_eq!(TransportArena::new(base, oversized, h2g), None);
        assert_eq!(
            TransportArena::new(u64::MAX - crate::vmem::PAGE_SIZE as u64 + 1, g2h, h2g,),
            None
        );
    }

    #[test]
    fn transport_arena_mailbox_offset_at_high_base() {
        // A high address must not affect the small arena-relative offset.
        let base = u64::MAX - 16 * crate::vmem::PAGE_SIZE as u64 + 1;
        let g2h = QueueDims::new(64, 8).unwrap();
        let h2g = QueueDims::new(32, 4).unwrap();
        let arena = TransportArena::new(base, g2h, h2g).unwrap();

        assert_eq!(arena.mbx_offset(), 0x618);
        assert_eq!(base + arena.mbx_offset() as u64, arena.mbx_addr());
        assert!(arena.mbx_offset() + size_of::<u64>() <= arena.ring_span_len());
    }

    #[test]
    fn transport_arena_mailbox_offset_with_largest_queues() {
        // The mailbox follows both rings and fits within the control region.
        let dims = QueueDims::new(32768, 1).unwrap();
        let arena = TransportArena::new(0, dims, dims).unwrap();

        assert_eq!(arena.mbx_offset(), 0x100018);
        assert_eq!(arena.mbx_offset() as u64, arena.mbx_addr());
        assert!(arena.mbx_offset() + size_of::<u64>() <= arena.ring_span_len());
    }

    #[test]
    fn minimum_scratch_includes_transport() {
        let fixed = arch::min_scratch_size().unwrap();

        for transport_len in [0, (1 + 8 + 4) * crate::vmem::PAGE_SIZE, 5 << 20] {
            assert_eq!(fixed + transport_len, min_scratch_size(transport_len));
        }
    }

    #[test]
    fn minimum_scratch_saturates_on_overflow() {
        assert_eq!(usize::MAX, min_scratch_size(usize::MAX));
    }

    /// The single-vCPU arena derivation as it was before SMP support.
    fn legacy_offsets(g2h: QueueDims, h2g: QueueDims) -> (usize, usize, usize, usize, usize) {
        let h2g_ring = g2h.ring_len().next_multiple_of(virtq::Descriptor::ALIGN);
        let mbx = (h2g_ring + h2g.ring_len()).next_multiple_of(align_of::<u64>());
        let g2h_pool = (mbx + size_of::<u64>()).next_multiple_of(crate::vmem::PAGE_SIZE);
        let h2g_pool = g2h_pool + g2h.pool_len();
        (h2g_ring, mbx, g2h_pool, h2g_pool, h2g_pool + h2g.pool_len())
    }

    #[test]
    fn single_vcpu_arena_is_byte_identical_to_legacy() {
        for (gs, gp, hs, hp) in [
            (1, 1, 1, 1),
            (64, 8, 32, 4),
            (256, 3, 16, 7),
            (32768, 1, 32768, 1),
        ] {
            let g2h = QueueDims::new(gs, gp).unwrap();
            let h2g = QueueDims::new(hs, hp).unwrap();
            for base in [0, 0x1_0000, u64::MAX - (1 << 30) + 1] {
                let new = TransportArena::new(base, g2h, h2g).unwrap();
                assert_eq!(Some(new), TransportArena::new_smp(base, 1, g2h, h2g));
                assert_eq!(new.to_offsets(), legacy_offsets(g2h, h2g));
                assert_eq!(new.start_block_addr(0), None);
                assert_eq!(new.ipi_control_addr(0), None);
                assert_eq!(new.g2h_ring_addr_for(1), None);
                assert_eq!(new.g2h_pool_addr_for(1), None);
                assert_eq!(new.g2h_ring_addr_for(0), Some(base));
                assert_eq!(new.g2h_pool_addr_for(0), Some(new.g2h_pool_addr()));
            }
        }
    }

    #[test]
    fn scratch_top_metadata_abi_is_unchanged() {
        assert_eq!(MAX_VCPUS, 64);
        assert_eq!(SCRATCH_TOP_NUM_VCPUS_OFFSET, 0x70);
        assert_eq!(SCRATCH_TOP_EXN_STACK_OFFSET, 0x70);
        assert_eq!(SCRATCH_TOP_RESERVED_PAGES, 12);
        assert_eq!(SCRATCH_TRANSPORT_GAP_PAGES, 1);
        assert_eq!(size_of::<ScratchTopMetadata>(), 0x70);
        assert_eq!(scratch_top_num_vcpus(0), Some(1));
        assert_eq!(scratch_top_num_vcpus(1), Some(1));
        assert_eq!(scratch_top_num_vcpus(64), Some(64));
        assert_eq!(scratch_top_num_vcpus(65), None);
        assert_eq!(scratch_top_num_vcpus(u64::MAX), None);
    }

    #[test]
    fn smp_arena_lays_out_per_vcpu_regions() {
        let base = 0x10_0000;
        let g2h = QueueDims::new(64, 8).unwrap();
        let h2g = QueueDims::new(32, 4).unwrap();
        let one = TransportArena::new(base, g2h, h2g).unwrap();

        for n in [2, 3, 8, MAX_VCPUS] {
            let a = TransportArena::new_smp(base, n, g2h, h2g).unwrap();
            assert_eq!(a.num_vcpus(), n);
            // The shared prefix does not move.
            assert_eq!(a.g2h_ring_addr(), one.g2h_ring_addr());
            assert_eq!(a.h2g_ring_addr(), one.h2g_ring_addr());
            assert_eq!(a.mbx_addr(), one.mbx_addr());

            let mut regions = vec![
                (a.g2h_ring_addr(), g2h.ring_len()),
                (a.h2g_ring_addr(), h2g.ring_len()),
            ];
            let mut pools = vec![
                (a.g2h_pool_addr(), g2h.pool_len()),
                (a.h2g_pool_addr(), h2g.pool_len()),
            ];
            for v in 1..n {
                let ring = a.g2h_ring_addr_for(v).unwrap();
                assert!(ring.is_multiple_of(virtq::Descriptor::ALIGN as u64));
                regions.push((ring, g2h.ring_len()));
                pools.push((a.g2h_pool_addr_for(v).unwrap(), g2h.pool_len()));
            }
            for v in 0..n {
                let sb = a.start_block_addr(v).unwrap();
                let ic = a.ipi_control_addr(v).unwrap();
                assert!(sb.is_multiple_of(64) && ic.is_multiple_of(64));
                regions.push((sb, size_of::<VcpuStartBlock>()));
                regions.push((ic, size_of::<VcpuIpiControl>()));
            }
            regions.push((a.mbx_addr(), size_of::<u64>()));
            for (addr, len) in &pools {
                assert!(addr.is_multiple_of(crate::vmem::PAGE_SIZE as u64));
                assert!(*addr >= base + a.ring_span_len() as u64);
                let _ = len;
            }
            for (addr, len) in &regions {
                assert!(*addr >= base && addr + *len as u64 <= base + a.ring_span_len() as u64);
            }
            // No two regions overlap, and the last pool ends at the arena end.
            let mut all = regions.clone();
            all.extend(pools.iter().copied());
            all.sort();
            for w in all.windows(2) {
                assert!(w[0].0 + w[0].1 as u64 <= w[1].0, "{w:?}");
            }
            let (last, len) = all.last().unwrap();
            assert_eq!(last + *len as u64, a.end_addr());
            assert!(a.size().is_multiple_of(crate::vmem::PAGE_SIZE));
            assert_eq!(a.end_addr(), base + a.size() as u64);
            assert_eq!(a.start_block_addr(n), None);
            assert_eq!(a.ipi_control_addr(n), None);
            assert_eq!(a.g2h_ring_addr_for(n), None);
            assert_eq!(a.g2h_pool_addr_for(n), None);
        }
    }

    #[test]
    fn smp_arena_rejects_invalid_requests() {
        let g2h = QueueDims::new(64, 8).unwrap();
        let h2g = QueueDims::new(32, 4).unwrap();
        assert_eq!(TransportArena::new_smp(0x1000, 0, g2h, h2g), None);
        assert_eq!(
            TransportArena::new_smp(0x1000, MAX_VCPUS + 1, g2h, h2g),
            None
        );
        assert_eq!(TransportArena::new_smp(0x1000, usize::MAX, g2h, h2g), None);
        assert_eq!(TransportArena::new_smp(0x1001, 2, g2h, h2g), None);
        // Per-vCPU pools multiply the size and must not wrap.
        let huge = QueueDims::new(64, usize::MAX / crate::vmem::PAGE_SIZE / 2).unwrap();
        assert_eq!(TransportArena::new_smp(0, 8, huge, h2g), None);
        // The address range must fit in u64.
        let top = u64::MAX - 16 * crate::vmem::PAGE_SIZE as u64 + 1;
        assert!(TransportArena::new_smp(top, 2, g2h, h2g).is_none());
    }

    #[test]
    fn smp_control_blocks_are_cache_line_sized() {
        assert_eq!(size_of::<VcpuStartBlock>(), 64);
        assert_eq!(size_of::<VcpuIpiControl>(), 64);
        assert_eq!(offset_of!(VcpuStartBlock, entry_gva), 0);
        assert_eq!(offset_of!(VcpuStartBlock, arg_gva), 32);
        assert_eq!(offset_of!(VcpuIpiControl, park_deadline_ns), 16);
    }

    #[test]
    fn smp_arena_quickcheck_bounds_alignment_and_disjointness() {
        fn prop(
            vcpus_raw: u8,
            g2h_pow: u8,
            g2h_pages: u16,
            h2g_pow: u8,
            h2g_pages: u16,
            base_pages: u32,
        ) -> bool {
            let g2h_size = 1usize << (usize::from(g2h_pow) % 16);
            let h2g_size = 1usize << (usize::from(h2g_pow) % 16);
            let g2h_pool = usize::from(g2h_pages).max(1);
            let h2g_pool = usize::from(h2g_pages).max(1);
            let (Some(g2h), Some(h2g)) = (
                QueueDims::new(g2h_size, g2h_pool),
                QueueDims::new(h2g_size, h2g_pool),
            ) else {
                return true;
            };
            let base = u64::from(base_pages) * (crate::vmem::PAGE_SIZE as u64);
            let vcpus = usize::from(vcpus_raw);
            let Some(arena) = TransportArena::new_smp(base, vcpus, g2h, h2g) else {
                return vcpus == 0 || vcpus > MAX_VCPUS;
            };
            if !(1..=MAX_VCPUS).contains(&vcpus) || arena.num_vcpus() != vcpus {
                return false;
            }
            if vcpus == 1 && TransportArena::new(base, g2h, h2g) != Some(arena) {
                return false;
            }
            let mut spans = alloc::vec![
                (arena.g2h_ring_addr(), g2h.ring_len()),
                (arena.h2g_ring_addr(), h2g.ring_len()),
                (arena.mbx_addr(), size_of::<u64>()),
                (arena.g2h_pool_addr(), g2h.pool_len()),
                (arena.h2g_pool_addr(), h2g.pool_len()),
            ];
            for v in 1..vcpus {
                let (Some(r), Some(p)) = (arena.g2h_ring_addr_for(v), arena.g2h_pool_addr_for(v))
                else {
                    return false;
                };
                if !r.is_multiple_of(virtq::Descriptor::ALIGN as u64)
                    || !p.is_multiple_of(crate::vmem::PAGE_SIZE as u64)
                {
                    return false;
                }
                spans.push((r, g2h.ring_len()));
                spans.push((p, g2h.pool_len()));
            }
            if vcpus > 1 {
                for v in 0..vcpus {
                    let (Some(sb), Some(ic)) =
                        (arena.start_block_addr(v), arena.ipi_control_addr(v))
                    else {
                        return false;
                    };
                    if !sb.is_multiple_of(64) || !ic.is_multiple_of(64) {
                        return false;
                    }
                    spans.push((sb, size_of::<VcpuStartBlock>()));
                    spans.push((ic, size_of::<VcpuIpiControl>()));
                }
            }
            spans.sort_unstable_by_key(|&(start, _)| start);
            let end = arena.end_addr();
            spans
                .iter()
                .all(|&(s, l)| s >= base && s.checked_add(l as u64).is_some_and(|e| e <= end))
                && spans.windows(2).all(|w| w[0].0 + w[0].1 as u64 <= w[1].0)
                && arena.size().is_multiple_of(crate::vmem::PAGE_SIZE)
        }
        quickcheck::quickcheck(prop as fn(u8, u8, u16, u8, u16, u32) -> bool);
    }
}
