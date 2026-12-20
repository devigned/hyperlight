// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The Hyperlight Authors.

//! Host virtqueue consumers, I/O, and snapshot restoration.
//!
//! Rings occupy fixed arena storage. Payload accesses are bounded copies
//! within mapped scratch. Consumers validate descriptors when they are used.
//!
//! H2G requests are written into guest-prefilled chains. G2H codec helpers copy
//! untrusted guest messages into host-owned values before use.
//! Shared wire framing lives in `hyperlight_common::transport`.
//!
//! Snapshots contain deterministic bootstrap images with empty G2H and full
//! H2G prefill. Guest entry reconstructs their producer ownership.

mod codec;
mod mem;
#[cfg(test)]
#[allow(deprecated)]
pub(crate) mod tests;

pub(crate) use codec::{MAX_RETAINED_G2H_SCRATCH, RecvMessage, try_write_response};
use hyperlight_common::layout::{QueueDims, scratch_base_gpa, scratch_base_gva};
use hyperlight_common::transport::MailboxValue;
use hyperlight_common::virtq::{
    BootstrapInfo, Layout as VirtqLayout, Notifier, QueueStats, ReplyChain, VirtqConsumer,
    h2g_pool_layout,
};
use mem::{EpochScratchLease, ImageMem, SubSliceMemOps};

use super::layout::SandboxMemoryLayout;
use super::shared_mem::{HostSharedMemory, ScratchLeaseToken, SharedMemory};
use crate::{Result, new_error};

/// Host-side G2H virtqueue consumer.
///
/// Confined to the scratch lease of vCPU 0.
pub(crate) type G2hConsumer = VirtqConsumer<SubSliceMemOps, HostNotifier>;

/// Acknowledgment or writable reply paired with a G2H message.
pub(crate) type G2hReply = ReplyChain<SubSliceMemOps>;

/// Host-side H2G virtqueue consumer.
pub(crate) type H2gConsumer = VirtqConsumer<SubSliceMemOps, HostNotifier>;

/// No-op notifier because the host completes work during the current VM exit.
#[derive(Clone, Copy)]
pub(crate) struct HostNotifier;

impl Notifier for HostNotifier {
    fn notify(&self, _stats: QueueStats) {}
}

/// Bind both host consumers at canonical cursor zero.
///
/// Rings must be uninitialized or contain a validated canonical image.
/// Their contents are not inspected here.
#[cfg(test)]
pub(crate) fn create_consumers(
    layout: &SandboxMemoryLayout,
    scratch_mem: &HostSharedMemory,
) -> Result<(G2hConsumer, H2gConsumer)> {
    create_consumers_with(layout, scratch_mem, scratch_mem.acquire_scratch_lease()?)
}

/// Bind both host consumers under a reservation the caller already holds.
pub(crate) fn create_consumers_with(
    layout: &SandboxMemoryLayout,
    scratch_mem: &HostSharedMemory,
    token: ScratchLeaseToken,
) -> Result<(G2hConsumer, H2gConsumer)> {
    single_vcpu_layout(layout)?;
    let (g2h_layout, h2g_layout) = ring_layouts(layout)?;
    let mem = lease_bsp_scratch(scratch_mem, token)?;
    let g2h = VirtqConsumer::new(g2h_layout, mem.clone(), HostNotifier);
    let h2g = VirtqConsumer::new(h2g_layout, mem, HostNotifier);

    Ok((g2h, h2g))
}

/// Lease all of scratch to the single-vCPU transport.
///
/// Guest descriptors may name any scratch address as payload, so the single
/// vCPU's window is the whole of scratch. Narrower per-vCPU windows need the
/// multi-vCPU payload rules. The lease lives as long as the accessor and its
/// clones.
fn lease_bsp_scratch(
    scratch_mem: &HostSharedMemory,
    token: ScratchLeaseToken,
) -> Result<SubSliceMemOps> {
    let base = hyperlight_common::layout::scratch_base_gva(scratch_mem.mem_size());
    let window = base..base + scratch_mem.mem_size() as u64;
    EpochScratchLease::with_token(scratch_mem, vec![window], token)?.take_window(0)
}

type SmpQueues = (
    Vec<G2hConsumer>,
    H2gConsumer,
    HostSharedMemory,
    Vec<HostSharedMemory>,
    HostSharedMemory,
    HostSharedMemory,
);

/// Bind N G2H queues, one BSP H2G queue, BSP `VcpuStartBlock[0..N]`, per-vCPU
/// `VcpuIpiControl[0..N]` windows, the initialization mailbox, and the disjoint
/// `[0 .. arena_scratch_offset)` user-scratch window.
pub(crate) fn bind_smp_queues(
    layout: &SandboxMemoryLayout,
    scratch: &HostSharedMemory,
    token: ScratchLeaseToken,
) -> Result<SmpQueues> {
    let arena = layout.get_transport_arena();
    let n = arena.num_vcpus();
    let size = scratch.mem_size();
    if !(2..=8).contains(&n) || size != layout.get_scratch_size() {
        return Err(new_error!("invalid SMP queue count or scratch size"));
    }

    let mut windows = Vec::with_capacity(2 * (n + 1) + n + 3);
    let mut rings = Vec::with_capacity(n + 1);
    let gva = |gpa: u64| {
        gpa.checked_sub(scratch_base_gpa(size))
            .and_then(|offset| scratch_base_gva(size).checked_add(offset))
            .ok_or_else(|| new_error!("queue address outside scratch"))
    };
    let mut add = |ring, pool, dims: QueueDims| -> Result<()> {
        let ring = gva(ring)?;
        let pool = gva(pool)?;
        windows.push(
            ring..ring
                .checked_add(dims.ring_len() as u64)
                .ok_or_else(|| new_error!("ring end overflow"))?,
        );
        windows.push(
            pool..pool
                .checked_add(dims.pool_len() as u64)
                .ok_or_else(|| new_error!("pool end overflow"))?,
        );
        rings.push((ring, dims));
        Ok(())
    };
    for id in 0..n {
        let ring = arena
            .g2h_ring_addr_for(id)
            .ok_or_else(|| new_error!("missing G2H ring {id}"))?;
        let pool = arena
            .g2h_pool_addr_for(id)
            .ok_or_else(|| new_error!("missing G2H pool {id}"))?;
        add(ring, pool, layout.get_g2h_queue_dims())?;
    }
    add(
        arena.h2g_ring_addr(),
        arena.h2g_pool_addr(),
        layout.get_h2g_queue_dims(),
    )?;

    let start_blocks_start = arena
        .start_block_addr(0)
        .ok_or_else(|| new_error!("missing SMP start block"))?;
    let start_blocks_end = arena
        .start_block_addr(n - 1)
        .and_then(|addr| {
            addr.checked_add(size_of::<hyperlight_common::layout::VcpuStartBlock>() as u64)
        })
        .ok_or_else(|| new_error!("missing SMP start block end"))?;
    windows.push(gva(start_blocks_start)?..gva(start_blocks_end)?);
    for id in 0..n {
        let ctl_start = arena
            .ipi_control_addr(id)
            .ok_or_else(|| new_error!("missing SMP IPI control {id}"))?;
        let ctl_end = ctl_start
            .checked_add(size_of::<hyperlight_common::layout::VcpuIpiControl>() as u64)
            .ok_or_else(|| new_error!("SMP IPI control {id} end overflow"))?;
        windows.push(gva(ctl_start)?..gva(ctl_end)?);
    }
    let mailbox = gva(arena.mbx_addr())?;
    windows.push(mailbox..mailbox + size_of::<u64>() as u64);
    let user_scratch_start = scratch_base_gva(size);
    let user_scratch_end = gva(arena.base_addr())?;
    windows.push(user_scratch_start..user_scratch_end);
    let mut windows = SubSliceMemOps::partition(scratch, token, windows)?;
    let user_scratch = windows
        .pop()
        .ok_or_else(|| new_error!("missing user scratch window"))?
        .host_window();
    let mailbox = windows
        .pop()
        .ok_or_else(|| new_error!("missing BSP mailbox window"))?
        .host_window();
    let mut ipi_controls = (0..n)
        .map(|_| {
            Ok(windows
                .pop()
                .ok_or_else(|| new_error!("missing IPI control window"))?
                .host_window())
        })
        .collect::<Result<Vec<_>>>()?;
    ipi_controls.reverse();
    let start_blocks = windows
        .pop()
        .ok_or_else(|| new_error!("missing start-block window"))?
        .host_window();
    let mut windows = windows.into_iter();
    let mut queues = Vec::with_capacity(n + 1);
    for (base, dims) in rings {
        // SAFETY: The lease covers the aligned arena ring for its full length.
        let ring = unsafe { VirtqLayout::from_base(base, dims.size()) }
            .map_err(|error| new_error!("invalid SMP ring: {error}"))?;
        queues.push(VirtqConsumer::new_split(
            ring,
            windows
                .next()
                .ok_or_else(|| new_error!("missing ring window"))?,
            windows
                .next()
                .ok_or_else(|| new_error!("missing payload window"))?,
            HostNotifier,
        ));
    }
    let h2g = queues
        .pop()
        .ok_or_else(|| new_error!("missing BSP H2G queue"))?;
    Ok((
        queues,
        h2g,
        start_blocks,
        ipi_controls,
        mailbox,
        user_scratch,
    ))
}

/// Serializable host consumer state for one stopped SMP partition (`H2G` and `G2H[0..N]`).
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct SmpVirtqState {
    pub(crate) h2g: hyperlight_common::virtq::VirtqConsumerState,
    pub(crate) g2h: Vec<hyperlight_common::virtq::VirtqConsumerState>,
}

#[cfg(any(
    test,
    all(kvm, target_arch = "x86_64"),
    all(mshv3, target_arch = "x86_64"),
    all(hvf, target_arch = "aarch64")
))]
#[cfg_attr(not(all(kvm, target_arch = "x86_64")), allow(dead_code))]
fn smp_pool_bounds(
    layout: &SandboxMemoryLayout,
    pool_gpa: u64,
    pool_len: usize,
) -> Result<(u64, u64)> {
    let size = layout.get_scratch_size();
    let start = pool_gpa
        .checked_sub(scratch_base_gpa(size))
        .and_then(|offset| scratch_base_gva(size).checked_add(offset))
        .ok_or_else(|| new_error!("queue pool address outside scratch"))?;
    let end = start
        .checked_add(pool_len as u64)
        .ok_or_else(|| new_error!("queue pool end overflow"))?;
    Ok((start, end))
}

#[cfg(any(
    test,
    all(kvm, target_arch = "x86_64"),
    all(mshv3, target_arch = "x86_64"),
    all(hvf, target_arch = "aarch64")
))]
#[cfg_attr(not(all(kvm, target_arch = "x86_64")), allow(dead_code))]
fn h2g_pool_validator(
    layout: &SandboxMemoryLayout,
) -> Result<impl Fn(u16, hyperlight_common::virtq::BufferElement) -> bool> {
    let (start, end) = smp_pool_bounds(
        layout,
        layout.get_transport_arena().h2g_pool_addr(),
        layout.get_h2g_queue_dims().pool_len(),
    )?;
    let buf_len = layout.get_h2g_buffer_size();
    Ok(move |_, elem: hyperlight_common::virtq::BufferElement| {
        elem.writable
            && usize::try_from(elem.len).ok() == Some(buf_len)
            && elem.addr >= start
            && elem
                .addr
                .checked_add(u64::from(elem.len))
                .is_some_and(|e| e <= end)
    })
}

#[cfg(any(
    test,
    all(kvm, target_arch = "x86_64"),
    all(mshv3, target_arch = "x86_64"),
    all(hvf, target_arch = "aarch64")
))]
#[cfg_attr(not(all(kvm, target_arch = "x86_64")), allow(dead_code))]
fn g2h_pool_validator(
    layout: &SandboxMemoryLayout,
    id: usize,
) -> Result<impl Fn(u16, hyperlight_common::virtq::BufferElement) -> bool> {
    let pool_gpa = layout
        .get_transport_arena()
        .g2h_pool_addr_for(id)
        .ok_or_else(|| new_error!("missing G2H pool {id}"))?;
    let (start, end) = smp_pool_bounds(layout, pool_gpa, layout.get_g2h_queue_dims().pool_len())?;
    Ok(move |_, elem: hyperlight_common::virtq::BufferElement| {
        elem.len > 0
            && elem.addr >= start
            && elem
                .addr
                .checked_add(u64::from(elem.len))
                .is_some_and(|e| e <= end)
    })
}

/// Export stopped SMP consumer state across `H2G` and `G2H[0..N]`, rejecting
/// detached chains and out-of-pool descriptor buffers.
#[cfg(any(
    test,
    all(kvm, target_arch = "x86_64"),
    all(mshv3, target_arch = "x86_64"),
    all(hvf, target_arch = "aarch64")
))]
#[cfg_attr(not(all(kvm, target_arch = "x86_64")), allow(dead_code))]
pub(crate) fn export_smp_queues<'a>(
    layout: &SandboxMemoryLayout,
    h2g: &H2gConsumer,
    g2h: impl ExactSizeIterator<Item = &'a G2hConsumer>,
) -> Result<SmpVirtqState> {
    let n = layout.get_transport_arena().num_vcpus();
    if !(2..=8).contains(&n) || g2h.len() != n {
        return Err(new_error!("invalid SMP queue count for stopped export"));
    }
    let h2g_state = h2g.export_stopped(h2g_pool_validator(layout)?)?;
    let mut g2h_states = Vec::with_capacity(n);
    for (id, consumer) in g2h.enumerate() {
        g2h_states.push(consumer.export_stopped(g2h_pool_validator(layout, id)?)?);
    }
    Ok(SmpVirtqState {
        h2g: h2g_state,
        g2h: g2h_states,
    })
}

/// Import stopped SMP consumer state onto fresh destination queues backed by
/// an equal-sized copied scratch mapping.
#[cfg(any(
    test,
    all(kvm, target_arch = "x86_64"),
    all(mshv3, target_arch = "x86_64"),
    all(hvf, target_arch = "aarch64")
))]
#[cfg_attr(not(all(kvm, target_arch = "x86_64")), allow(dead_code))]
pub(crate) fn import_smp_queues<'a>(
    layout: &SandboxMemoryLayout,
    state: &SmpVirtqState,
    h2g: &mut H2gConsumer,
    g2h: impl ExactSizeIterator<Item = &'a mut G2hConsumer>,
) -> Result<()> {
    let n = layout.get_transport_arena().num_vcpus();
    if !(2..=8).contains(&n) || state.g2h.len() != n || g2h.len() != n {
        return Err(new_error!("invalid SMP queue count for stopped import"));
    }
    h2g.import_stopped(&state.h2g, h2g_pool_validator(layout)?)?;
    for (id, (consumer, saved)) in g2h.zip(&state.g2h).enumerate() {
        consumer.import_stopped(saved, g2h_pool_validator(layout, id)?)?;
    }
    Ok(())
}

/// Bootstrap ring images cached outside ordinary snapshot pages.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct VirtqSnapshot {
    /// Guest-to-host ring bytes.
    g2h_ring: Vec<u8>,
    /// Host-to-guest ring bytes.
    h2g_ring: Vec<u8>,
}

impl VirtqSnapshot {
    /// Build bootstrap images without accessing live guest memory.
    pub(crate) fn bootstrap(layout: &SandboxMemoryLayout) -> Result<Self> {
        let count = layout.get_transport_arena().num_vcpus();
        if !(1..=8).contains(&count) {
            return Err(crate::HyperlightError::MultiVcpuUnsupported {
                requested: u32::try_from(count)?,
            });
        }
        let (g2h, h2g) = ring_layouts(layout)?;
        let h2g_dims = layout.get_h2g_queue_dims();
        let buffer_size = layout.get_h2g_buffer_size();

        let (_, _, _, pool_offset, _) = layout.get_transport_arena().to_offsets();
        let pool = h2g_pool_layout(
            g2h.desc_table_addr() + pool_offset as u64,
            h2g_dims.pool_pages().get(),
            buffer_size,
        )
        .map_err(|error| new_error!("invalid H2G bootstrap pool: {error}"))?;

        let info = BootstrapInfo::prefilled(h2g, pool)
            .map_err(|error| new_error!("invalid H2G bootstrap: {error}"))?;

        let mut g2h_ring = vec![0; layout.get_g2h_queue_dims().ring_len()];
        let mut h2g_ring = vec![0; h2g_dims.ring_len()];

        g2h.initialize(&ImageMem::new(g2h.desc_table_addr(), &mut g2h_ring))
            .map_err(|error| new_error!("G2H bootstrap initialization failed: {error}"))?;

        info.initialize(&ImageMem::new(h2g.desc_table_addr(), &mut h2g_ring))
            .map_err(|error| new_error!("H2G bootstrap initialization failed: {error}"))?;

        Ok(Self { g2h_ring, h2g_ring })
    }

    /// The empty G2H image contains no addresses and is identical for every CPU.
    pub(crate) fn write_rings(
        &self,
        layout: &SandboxMemoryLayout,
        mut write: impl FnMut(&[u8], usize) -> Result<()>,
    ) -> Result<()> {
        let arena = layout.get_transport_arena();
        let size = layout.get_scratch_size();
        for id in 0..arena.num_vcpus() {
            let ring = arena
                .g2h_ring_addr_for(id)
                .ok_or_else(|| new_error!("missing G2H ring {id}"))?;
            write(&self.g2h_ring, (ring - scratch_base_gpa(size)) as usize)?;
        }
        write(&self.h2g_ring, ring_offsets(layout).1)
    }

    /// Restore these rings using the owning snapshot's transport layout.
    #[cfg(test)]
    pub(crate) fn restore(
        &self,
        layout: &SandboxMemoryLayout,
        scratch_mem: &HostSharedMemory,
    ) -> Result<(G2hConsumer, H2gConsumer)> {
        self.restore_with(layout, scratch_mem, scratch_mem.acquire_scratch_lease()?)
    }

    /// Restore under a reservation the caller already holds.
    ///
    /// The reservation moves into the new consumers. Nothing is written if it
    /// does not guard `scratch_mem`.
    pub(crate) fn restore_with(
        &self,
        layout: &SandboxMemoryLayout,
        scratch_mem: &HostSharedMemory,
        token: ScratchLeaseToken,
    ) -> Result<(G2hConsumer, H2gConsumer)> {
        if !token.guards(scratch_mem) {
            return Err(new_error!("lease token belongs to another mapping"));
        }
        single_vcpu_layout(layout)?;
        let mbx_offset = layout.mbx_scratch_offset();
        let status = MailboxValue::InitComplete.as_bytes();

        write_published_arena_gpa(scratch_mem, layout.get_transport_arena().base_addr())?;

        self.write_rings(layout, |src, offset| {
            Ok(scratch_mem.copy_from_slice(src, offset)?)
        })?;
        scratch_mem.copy_from_slice(status, mbx_offset)?;
        create_consumers_with(layout, scratch_mem, token)
    }
}

fn ring_layouts(layout: &SandboxMemoryLayout) -> Result<(VirtqLayout, VirtqLayout)> {
    let base = hyperlight_common::layout::scratch_base_gva(layout.get_scratch_size());
    let (g2h_offset, h2g_offset) = ring_offsets(layout);
    let g2h = layout.get_g2h_queue_dims();
    let h2g = layout.get_h2g_queue_dims();

    // SAFETY: The arena reserves aligned rings of these lengths. Callers back
    // them with scratch or exact-length immutable images.
    let g2h_layout = unsafe { VirtqLayout::from_base(base + g2h_offset as u64, g2h.size()) }
        .map_err(|error| new_error!("invalid G2H ring layout: {error}"))?;

    // SAFETY: H2G has the same backing guarantees in a disjoint, aligned arena range.
    let h2g_layout = unsafe { VirtqLayout::from_base(base + h2g_offset as u64, h2g.size()) }
        .map_err(|error| new_error!("invalid H2G ring layout: {error}"))?;
    Ok((g2h_layout, h2g_layout))
}

fn single_vcpu_layout(layout: &SandboxMemoryLayout) -> Result<()> {
    if layout.get_transport_arena().num_vcpus() != 1 {
        return Err(new_error!("the legacy transport requires one vCPU"));
    }
    Ok(())
}

/// Publish the fixed transport arena GPA in scratch-top metadata.
fn write_published_arena_gpa(scratch_mem: &HostSharedMemory, arena_gpa: u64) -> Result<()> {
    let offset = hyperlight_common::layout::SCRATCH_TOP_TRANSPORT_ARENA_GPA_OFFSET as usize;
    Ok(scratch_mem.write::<u64>(scratch_mem.mem_size() - offset, arena_gpa)?)
}

fn ring_offsets(layout: &SandboxMemoryLayout) -> (usize, usize) {
    let g2h_offset = layout.arena_scratch_offset();
    let (h2g_offset, ..) = layout.get_transport_arena().to_offsets();
    (g2h_offset, g2h_offset + h2g_offset)
}
