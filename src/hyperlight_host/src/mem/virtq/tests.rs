// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The Hyperlight Authors.

use hyperlight_common::layout::SCRATCH_TOP_ALLOCATOR_OFFSET;
use hyperlight_common::virtq::{
    DescFlags, Descriptor, MemOps, RingError, RingProducer, SlotLayout, SlotPool, VirtqError,
};

use super::mem::HostMemOps;
use super::*;
use crate::mem::shared_mem::{ExclusiveSharedMemory, HostSharedMemory};
use crate::sandbox::SandboxConfiguration;

pub(crate) const SCRATCH_SIZE: usize = 0x20_000;
pub(crate) const H2G_BUFFER_SIZE: usize = 3000;

/// Stage a request except for its head publication. The guest publishes the
/// saved flags, notifies the host, and receives its own correlated response.
#[cfg(all(kvm, target_arch = "x86_64"))]
#[allow(dead_code)]
pub(crate) fn prepare_echo(
    layout: &SandboxMemoryLayout,
    host: &HostSharedMemory,
    id: usize,
) -> (usize, u16, impl FnOnce(bool) + use<>) {
    use hyperlight_common::flatbuffer_wrappers::function_call::{FunctionCall, FunctionCallType};
    use hyperlight_common::flatbuffer_wrappers::function_types::{
        FunctionCallResult, Value, ValueType, smallvec,
    };
    use hyperlight_common::stream::{DEFAULT_WINDOW, Mux, Side};
    use hyperlight_common::transport::PendingMessage;
    use hyperlight_common::virtq::BufferChainBuilder;
    let size = host.mem_size();
    let gva = |gpa| scratch_base_gva(size) + (gpa - scratch_base_gpa(size));
    let arena = layout.get_transport_arena();
    let ring = gva(arena.g2h_ring_addr_for(id).unwrap());
    let pool = gva(arena.g2h_pool_addr_for(id).unwrap());
    let mem = HostMemOps::new(host);
    // SAFETY: Layout reserves the aligned ring at this base in scratch.
    let ring = unsafe { VirtqLayout::from_base(ring, layout.get_g2h_queue_dims().size()) }.unwrap();
    let mut producer = RingProducer::new(ring, mem.clone());
    let cid = id as u32 + 1;
    let call = FunctionCall::new(
        "echo".into(),
        smallvec![Value::UInt(cid)],
        FunctionCallType::Host,
        &[ValueType::UInt],
    );
    let mut mux = Mux::new(Side::Guest, DEFAULT_WINDOW);
    let mut buf = Vec::new();
    let pending = PendingMessage::new_call(call, cid, &mut mux).unwrap();
    let msg = pending.encode(&mut buf).unwrap();
    let bytes: Vec<u8> = msg.chunks().flatten().copied().collect();
    drop(msg);
    pending.settle(Ok(())).unwrap();
    mem.write(pool, &bytes).unwrap();
    let response = pool + 512;
    let chain = BufferChainBuilder::new()
        .readable(pool, bytes.len() as u32)
        .writable(response, 512)
        .build()
        .unwrap();
    producer.submit_available(&chain).unwrap();
    let flags_addr = ring.desc_table_addr() + Descriptor::FLAGS_OFFSET as u64;
    let flags = mem.load_acquire(flags_addr).unwrap();
    mem.store_release(flags_addr, 0).unwrap();
    (
        (flags_addr - scratch_base_gva(size)) as usize,
        flags,
        move |cancelled| {
            if cancelled {
                assert!(matches!(producer.poll_used(), Err(RingError::WouldBlock)));
                let mut bytes = [1; 512];
                mem.read(response, &mut bytes).unwrap();
                assert_eq!(bytes, [0; 512]);
                return;
            }
            let used = producer.poll_used().unwrap();
            let mut bytes = vec![0; used.len as usize];
            mem.read(response, &mut bytes).unwrap();
            let mut mux = Mux::new(Side::Host, DEFAULT_WINDOW);
            let mut buf = Vec::new();
            let expected = FunctionCallResult::new(Ok(smallvec![Value::UInt(cid + 10)]));
            let pending = PendingMessage::new_result(expected, cid, &mut mux).unwrap();
            let encoded = pending.encode(&mut buf).unwrap();
            let expected_bytes: Vec<u8> = encoded.chunks().flatten().copied().collect();
            drop(encoded);
            pending.settle(Ok(())).unwrap();
            assert_eq!(bytes, expected_bytes);
        },
    )
}

/// Empty G2H and prefilled H2G rings in host-backed scratch.
pub(crate) struct TestCase {
    pub(crate) scratch: HostSharedMemory,
    pub(crate) mem: HostMemOps,
    pub(crate) g2h_pool_base: u64,
    h2g_pool_base: u64,
    pub(crate) g2h_layout: VirtqLayout,
    h2g_layout: VirtqLayout,
}

impl TestCase {
    /// Allocate canonical rings with the configured H2G receive capacity.
    pub(crate) fn new() -> Self {
        let scratch = host_scratch();
        let layout = memory_layout();
        let arena = layout.get_transport_arena();
        let (g2h_layout, h2g_layout) = ring_layouts(&layout).unwrap();
        let g2h_pool_base = scratch_gva(arena.g2h_pool_addr());
        let h2g_pool_base = scratch_gva(arena.h2g_pool_addr());
        let h2g = layout.get_h2g_queue_dims();
        let mem = HostMemOps::new(&scratch);
        let buffer_size = layout.get_h2g_buffer_size();
        let h2g_prefill_descs = usize::from(h2g.size().get()).min(h2g.pool_len() / buffer_size);
        let h2g_pool_layout =
            SlotLayout::new(h2g_pool_base, buffer_size, h2g_prefill_descs).unwrap();
        let h2g_pool = SlotPool::new(h2g_pool_layout).unwrap();

        let mut producer = RingProducer::new(h2g_layout, mem.clone());

        for _ in 0..h2g_prefill_descs {
            let allocation = h2g_pool.alloc(buffer_size).unwrap();
            producer
                .submit_one(allocation.addr, allocation.len, true)
                .unwrap();
        }

        write_published_arena_gpa(&scratch, arena.base_addr()).unwrap();

        Self {
            scratch,
            mem,
            g2h_pool_base,
            h2g_pool_base,
            g2h_layout,
            h2g_layout,
        }
    }

    pub(crate) fn h2g_consumer(&self) -> H2gConsumer {
        create_consumers(&memory_layout(), &self.scratch).unwrap().1
    }

    pub(crate) fn g2h_consumer(&self) -> G2hConsumer {
        create_consumers(&memory_layout(), &self.scratch).unwrap().0
    }

    pub(crate) fn h2g_desc(&self, index: u16) -> Descriptor {
        read_desc(&self.mem, self.h2g_layout, index)
    }

    pub(crate) fn set_h2g_desc(&self, index: u16, desc: Descriptor) {
        write_desc(&self.mem, self.h2g_layout, index, desc);
    }

    pub(crate) fn h2g_buffer(&self, index: u16, addr: u64) -> Vec<u8> {
        let desc = self.h2g_desc(index);
        let mut bytes = vec![0; desc.len as usize];
        self.mem.read(addr, &mut bytes).unwrap();
        bytes
    }
}

/// The test scratch's GVA for `gpa`.
fn scratch_gva(gpa: u64) -> u64 {
    hyperlight_common::layout::scratch_base_gva(SCRATCH_SIZE)
        + (gpa - hyperlight_common::layout::scratch_base_gpa(SCRATCH_SIZE))
}

#[test]
fn pending_h2g_reply_keeps_the_mapping_reserved() {
    let case = TestCase::new();
    let mut consumer = case.h2g_consumer();
    let (recv, reply) = consumer.poll(0).unwrap().unwrap();
    drop(consumer);
    drop(recv);
    assert!(case.scratch.acquire_scratch_lease().is_err());
    drop(reply);
    assert!(case.scratch.acquire_scratch_lease().is_ok());
}

#[test]
fn legacy_transport_rejects_smp_arena_before_restoring() {
    let legacy = memory_layout();
    let image = VirtqSnapshot::bootstrap(&legacy).unwrap();
    for n in 2..=8 {
        let mut cfg = SandboxConfiguration::default();
        cfg.set_num_vcpus(n).unwrap();
        cfg.set_scratch_size(4 << 20);
        let layout = SandboxMemoryLayout::new(cfg, 4096).unwrap();
        let scratch = ExclusiveSharedMemory::new(layout.get_scratch_size())
            .unwrap()
            .build()
            .0;
        assert_eq!(layout.get_transport_arena().num_vcpus(), n as usize);
        assert!(create_consumers(&layout, &scratch).is_err());
        assert!(image.restore(&layout, &scratch).is_err());
        assert_eq!(scratch.read::<u64>(layout.mbx_scratch_offset()).unwrap(), 0);
    }
}

pub(crate) fn memory_layout() -> SandboxMemoryLayout {
    let mut config = SandboxConfiguration::default();
    config.set_scratch_size(SCRATCH_SIZE);
    config.set_g2h_queue_size(16);
    config.set_h2g_queue_size(8);
    config.set_h2g_buffer_size(H2G_BUFFER_SIZE);
    config.set_g2h_pool_pages(3);
    config.set_h2g_pool_pages(3);

    SandboxMemoryLayout::new(config, 4096).unwrap()
}

#[test]
fn smp_bootstrap_discards_stale_rings() {
    for n in [2, 8] {
        let mut cfg = SandboxConfiguration::default();
        cfg.set_scratch_size(4 << 20);
        cfg.set_num_vcpus(n).unwrap();
        let layout = SandboxMemoryLayout::new(cfg, 4096).unwrap();
        let mut scratch = ExclusiveSharedMemory::new(layout.get_scratch_size()).unwrap();
        scratch.as_mut_slice().fill(0xa5);
        VirtqSnapshot::bootstrap(&layout)
            .unwrap()
            .write_rings(&layout, |src, offset| {
                Ok(scratch.copy_from_slice(src, offset)?)
            })
            .unwrap();
        let arena = layout.get_transport_arena();
        for id in 0..arena.num_vcpus() {
            let ring = arena.g2h_ring_addr_for(id).unwrap();
            let start = (ring - scratch_base_gpa(scratch.mem_size())) as usize;
            let len = layout.get_g2h_queue_dims().ring_len();
            assert!(
                scratch.as_slice()[start..start + len]
                    .iter()
                    .all(|&b| b == 0)
            );
        }
        let host = scratch.build().0;
        let (g2h, mut h2g, _, _) =
            bind_smp_queues(&layout, &host, host.acquire_scratch_lease().unwrap()).unwrap();
        for mut queue in g2h {
            assert!(queue.poll(0).unwrap().is_none());
        }
        let (rx, tx) = h2g.poll(0).unwrap().unwrap();
        let Ok(mut tx) = tx.into_writable() else {
            panic!("expected a prefilled H2G buffer");
        };
        tx.write_all(&[0x5a]).unwrap();
        h2g.complete(rx, tx).unwrap();
        drop(h2g);
        let pool = arena.h2g_pool_addr();
        let offset = (pool - scratch_base_gpa(host.mem_size())) as usize;
        let mut payload = vec![0; layout.get_h2g_queue_dims().pool_len()];
        host.copy_to_slice(&mut payload, offset).unwrap();
        assert_eq!(payload.iter().filter(|&&b| b == 0x5a).count(), 1);
    }
}

#[cfg(not(loom))]
#[cfg_attr(miri, ignore)]
#[test]
fn smp_queues_copy_from_their_own_pools() {
    for n in 2..=8 {
        let mut cfg = SandboxConfiguration::default();
        cfg.set_scratch_size(4 << 20);
        cfg.set_num_vcpus(n).unwrap();
        let layout = SandboxMemoryLayout::new(cfg, 4096).unwrap();
        let size = layout.get_scratch_size();
        let scratch = ExclusiveSharedMemory::new(size).unwrap().build().0;
        let arena = layout.get_transport_arena();
        let gva = |addr| scratch_base_gva(size) + (addr - scratch_base_gpa(size));
        let mem = HostMemOps::new(&scratch);
        let mut producers = Vec::new();
        for id in 0..n as usize {
            let ring = gva(arena.g2h_ring_addr_for(id).unwrap());
            let pool = gva(arena.g2h_pool_addr_for(id).unwrap());
            // SAFETY: The arena reserves the full ring in the test mapping.
            let ring = unsafe { VirtqLayout::from_base(ring, layout.get_g2h_queue_dims().size()) }
                .unwrap();
            let mut producer = RingProducer::new(ring, mem.clone());
            let expected = [id as u8; 8];
            mem.write(pool, &expected).unwrap();
            producer.submit_one(pool, 8, false).unwrap();
            producer
                .submit_one(gva(arena.h2g_pool_addr()), 8, false)
                .unwrap();
            producers.push(producer);
        }
        let (g2h, h2g, _, _) =
            bind_smp_queues(&layout, &scratch, scratch.acquire_scratch_lease().unwrap()).unwrap();
        assert_eq!(g2h.len(), n as usize);
        let epoch = crate::hypervisor::epoch::Epoch::new(n as usize, &scratch).unwrap();
        let copies = std::thread::scope(|scope| {
            let mut workers = Vec::new();
            let mut releases = Vec::new();
            let (ready, admitted) = std::sync::mpsc::channel();
            for (id, queue) in g2h.into_iter().enumerate() {
                let mut worker = epoch.admit(id, queue).unwrap();
                let ready = ready.clone();
                let (release, wait) = std::sync::mpsc::channel();
                releases.push(release);
                workers.push(scope.spawn(move || {
                    worker
                        .cycle(
                            || (),
                            |(), queue| {
                                let (mut recv, reply) = queue.poll(8).unwrap().unwrap();
                                let mut copy = [0; 8];
                                recv.read_exact(&mut copy).unwrap();
                                ready.send(()).unwrap();
                                drop(ready);
                                wait.recv().unwrap();
                                queue.complete(recv, reply).unwrap();
                                let (mut recv, _reply) = queue.poll(8).unwrap().unwrap();
                                assert!(recv.read_exact(&mut [0; 8]).is_err());
                                (copy, recv)
                            },
                        )
                        .unwrap()
                }));
            }
            drop(ready);
            for _ in 0..n {
                admitted.recv().unwrap();
            }
            drop(h2g);
            assert_eq!(epoch.close(), 0);
            assert!(scratch.acquire_scratch_lease().is_err());
            assert!(scratch.clone().zero_in_place().is_err());
            for release in releases {
                release.send(()).unwrap();
            }
            assert!(epoch.drain().is_err());
            let copies = workers
                .into_iter()
                .map(|w| w.join().unwrap().0)
                .collect::<Vec<_>>();
            let reservation = epoch.drain().unwrap();
            assert!(reservation.guards(&scratch));
            assert!(scratch.acquire_scratch_lease().is_err());
            copies
        });
        assert!(scratch.acquire_scratch_lease().is_ok());
        for (id, producer) in producers.iter_mut().enumerate() {
            producer.poll_used().unwrap();
            mem.write(gva(arena.g2h_pool_addr_for(id).unwrap()), &[0xff; 8])
                .unwrap();
            assert_eq!(copies[id], [id as u8; 8]);
        }
    }
}

fn host_scratch() -> HostSharedMemory {
    ExclusiveSharedMemory::new(SCRATCH_SIZE).unwrap().build().0
}

fn read_desc(mem: &HostMemOps, layout: VirtqLayout, index: u16) -> Descriptor {
    mem.read_val(layout.desc_table_addr() + u64::from(index) * Descriptor::SIZE as u64)
        .unwrap()
}

fn write_desc(mem: &HostMemOps, layout: VirtqLayout, index: u16, desc: Descriptor) {
    mem.write_val(
        layout.desc_table_addr() + u64::from(index) * Descriptor::SIZE as u64,
        desc,
    )
    .unwrap();
}

/// Read live rings for comparison with bootstrap images.
fn read_snapshot(
    layout: &SandboxMemoryLayout,
    scratch: &HostSharedMemory,
) -> Result<VirtqSnapshot> {
    let (g2h_offset, h2g_offset) = ring_offsets(layout);
    let mut g2h = vec![0; layout.get_g2h_queue_dims().ring_len()];
    let mut h2g = vec![0; layout.get_h2g_queue_dims().ring_len()];
    scratch.copy_to_slice(&mut g2h, g2h_offset)?;
    scratch.copy_to_slice(&mut h2g, h2g_offset)?;

    Ok(VirtqSnapshot {
        g2h_ring: g2h,
        h2g_ring: h2g,
    })
}

#[test]
fn snapshots_and_restores_rings() {
    let case = TestCase::new();
    let layout = memory_layout();
    let stale_pool = [0xa5; 16];
    case.mem.write(case.h2g_pool_base, &stale_pool).unwrap();
    let spare_offset =
        (case.h2g_pool_base - hyperlight_common::layout::scratch_base_gva(SCRATCH_SIZE)) as usize
            + layout.get_h2g_queue_dims().pool_len();
    case.scratch
        .copy_from_slice(&[0x5a; 16], spare_offset)
        .unwrap();

    let captured = VirtqSnapshot::bootstrap(&layout).unwrap();
    assert_eq!(read_snapshot(&layout, &case.scratch).unwrap(), captured);
    let restored = host_scratch();
    let allocator = layout.get_pt_base_gpa();
    let allocator_offset = restored.mem_size() - SCRATCH_TOP_ALLOCATOR_OFFSET as usize;

    let mbx_offset = layout.mbx_scratch_offset();
    let status = MailboxValue::InitPending.as_bytes();

    restored.write::<u64>(allocator_offset, allocator).unwrap();
    restored.copy_from_slice(status, mbx_offset).unwrap();

    let (mut g2h, mut h2g) = captured.restore(&layout, &restored).unwrap();
    let restored_snapshot = read_snapshot(&layout, &restored).unwrap();
    let restored_mem = HostMemOps::new(&restored);
    let mut pool_bytes = [0; 16];
    restored_mem
        .read(case.h2g_pool_base, &mut pool_bytes)
        .unwrap();

    assert_eq!(restored_snapshot, captured);
    assert_eq!(restored.read::<u64>(allocator_offset).unwrap(), allocator);
    let arena_gpa_offset = restored.mem_size()
        - hyperlight_common::layout::SCRATCH_TOP_TRANSPORT_ARENA_GPA_OFFSET as usize;
    assert_eq!(
        restored.read::<u64>(arena_gpa_offset).unwrap(),
        layout.get_transport_arena().base_addr()
    );
    assert_eq!(restored.read::<[u8; 16]>(spare_offset).unwrap(), [0; 16]);
    assert_eq!(pool_bytes, [0; 16]);

    let mbx = restored.read::<u64>(mbx_offset).unwrap();
    assert_eq!(
        MailboxValue::try_from(mbx).unwrap(),
        MailboxValue::InitComplete
    );

    assert!(g2h.poll(0).unwrap().is_none());
    let (recv, reply) = h2g.poll(0).unwrap().unwrap();
    h2g.complete(recv, reply).unwrap();

    drop((g2h, h2g));
    captured.restore(&layout, &restored).unwrap();
    assert_eq!(read_snapshot(&layout, &restored).unwrap(), captured);
}

#[test]
fn uses_scratch_payloads_outside_pools() {
    let case = TestCase::new();
    // General scratch, below the arena: the allocator's first free page.
    let addr = scratch_gva(memory_layout().get_pt_base_gpa());
    case.mem.write(addr, &[1, 2, 3]).unwrap();

    let mut g2h_desc = Descriptor::new(addr, 3, 0, DescFlags::empty());
    g2h_desc.mark_avail(true);
    write_desc(&case.mem, case.g2h_layout, 0, g2h_desc);
    let mut h2g_desc = case.h2g_desc(0);
    h2g_desc.addr = addr;
    h2g_desc.len = 3;
    case.set_h2g_desc(0, h2g_desc);

    let (mut g2h, mut h2g) = create_consumers(&memory_layout(), &case.scratch).unwrap();
    let (mut recv, reply) = g2h.poll(3).unwrap().unwrap();
    let mut bytes = [0; 3];
    recv.read_exact(&mut bytes).unwrap();
    assert_eq!(bytes, [1, 2, 3]);
    g2h.complete(recv, reply).unwrap();

    let (recv, reply) = h2g.poll(0).unwrap().unwrap();
    let Ok(mut reply) = reply.into_writable() else {
        panic!("expected a writable H2G chain");
    };
    reply.write_all(&[4, 5, 6]).unwrap();
    h2g.complete(recv, reply).unwrap();
    case.mem.read(addr, &mut bytes).unwrap();
    assert_eq!(bytes, [4, 5, 6]);
}

/// Guest-written descriptors are checked on use after restore.
#[test]
fn payload_bounds_are_checked_on_use() {
    let case = TestCase::new();
    let layout = memory_layout();
    let end = hyperlight_common::layout::scratch_base_gva(SCRATCH_SIZE) + SCRATCH_SIZE as u64;
    let captured = VirtqSnapshot::bootstrap(&layout).unwrap();
    let restored = host_scratch();
    let (mut g2h, mut h2g) = captured.restore(&layout, &restored).unwrap();
    let mem = HostMemOps::new(&restored);

    let mut h2g_desc = case.h2g_desc(0);
    h2g_desc.addr = end - 1;
    write_desc(&mem, case.h2g_layout, 0, h2g_desc);

    let mut g2h_desc = Descriptor::new(end, 1, 0, DescFlags::empty());
    g2h_desc.mark_avail(true);
    write_desc(&mem, case.g2h_layout, 0, g2h_desc);
    let (mut recv, reply) = g2h.poll(1).unwrap().unwrap();
    assert!(matches!(
        recv.read_exact(&mut [0]),
        Err(VirtqError::MemoryReadError)
    ));
    g2h.complete(recv, reply).unwrap();

    let (recv, reply) = h2g.poll(0).unwrap().unwrap();
    let Ok(mut reply) = reply.into_writable() else {
        panic!("expected a writable H2G chain");
    };
    reply.write_all(&[1]).unwrap();
    assert!(matches!(
        reply.write_all(&[2]),
        Err(VirtqError::MemoryWriteError)
    ));
    h2g.complete(recv, reply).unwrap();
}

#[test]
fn malformed_descriptors_fail_when_polled() {
    let case = TestCase::new();
    let mut desc = case.h2g_desc(0);
    desc.flags |= DescFlags::INDIRECT.bits();
    case.set_h2g_desc(0, desc);
    let (_, mut h2g) = create_consumers(&memory_layout(), &case.scratch).unwrap();
    assert!(matches!(
        h2g.poll(0),
        Err(VirtqError::RingError(RingError::BadChain))
    ));
}

/// A restore that cannot lease scratch leaves the live rings untouched.
#[test]
fn leased_restore_fails_before_writing() {
    let layout = memory_layout();
    let case = TestCase::new();
    let (_g2h, _h2g) = create_consumers(&layout, &case.scratch).unwrap();
    let (g2h_offset, _) = ring_offsets(&layout);
    let mut before = vec![0; layout.get_g2h_queue_dims().ring_len()];
    case.scratch.copy_to_slice(&mut before, g2h_offset).unwrap();

    let captured = VirtqSnapshot::bootstrap(&layout).unwrap();
    assert!(captured.restore(&layout, &case.scratch.clone()).is_err());

    let mut after = vec![0; before.len()];
    case.scratch.copy_to_slice(&mut after, g2h_offset).unwrap();
    assert_eq!(before, after);
}

/// A reservation blocks other leases before any consumer exists and is
/// released when dropped or when a restore rejects it.
#[test]
fn reservation_covers_restore_and_releases() {
    let layout = memory_layout();
    let captured = VirtqSnapshot::bootstrap(&layout).unwrap();
    let case = TestCase::new();
    let other = host_scratch();

    let token = case.scratch.acquire_scratch_lease().unwrap();
    assert!(case.scratch.clone().acquire_scratch_lease().is_err());

    // A token for another mapping is rejected before any write.
    let (g2h_offset, _) = ring_offsets(&layout);
    let mut before = vec![0; layout.get_g2h_queue_dims().ring_len()];
    other.copy_to_slice(&mut before, g2h_offset).unwrap();
    assert!(captured.restore_with(&layout, &other, token).is_err());
    let mut after = vec![0; before.len()];
    other.copy_to_slice(&mut after, g2h_offset).unwrap();
    assert_eq!(before, after);
    assert!(case.scratch.acquire_scratch_lease().is_ok());

    // A matching token moves into the consumers and holds until they drop.
    let token = other.acquire_scratch_lease().unwrap();
    let consumers = captured.restore_with(&layout, &other, token).unwrap();
    assert!(other.acquire_scratch_lease().is_err());
    drop(consumers);
    assert!(other.acquire_scratch_lease().is_ok());
}

#[test]
fn smp_queues_stopped_state_round_trip() {
    use hyperlight_common::virtq::{BufferChainBuilder, ReplyChain, SuppressionKind};

    let mut cfg = SandboxConfiguration::default();
    cfg.set_num_vcpus(2).unwrap();
    cfg.set_scratch_size(4 << 20);
    cfg.set_g2h_queue_size(4);
    cfg.set_h2g_queue_size(4);
    let layout = SandboxMemoryLayout::new(cfg, 4096).unwrap();
    let size = layout.get_scratch_size();
    let arena = layout.get_transport_arena();
    let gva = |gpa: u64| scratch_base_gva(size) + (gpa - scratch_base_gpa(size));

    let src = ExclusiveSharedMemory::new(size).unwrap().build().0;
    VirtqSnapshot::bootstrap(&layout)
        .unwrap()
        .write_rings(&layout, |bytes, offset| {
            Ok(src.copy_from_slice(bytes, offset)?)
        })
        .unwrap();

    // Advance G2H[1] and H2G off cursor zero before exporting stopped state.
    let g2h1_ring_gva = gva(arena.g2h_ring_addr_for(1).unwrap());
    let g2h1_pool_gva = gva(arena.g2h_pool_addr_for(1).unwrap());
    // SAFETY: Layout reserves the aligned G2H[1] ring in scratch.
    let g2h1_layout =
        unsafe { VirtqLayout::from_base(g2h1_ring_gva, layout.get_g2h_queue_dims().size()) }
            .unwrap();
    let src_mem = HostMemOps::new(&src);
    let mut g2h1_prod = RingProducer::new(g2h1_layout, src_mem.clone());
    let req_chain = BufferChainBuilder::new()
        .readable(g2h1_pool_gva, 16)
        .writable(g2h1_pool_gva + 64, 32)
        .build()
        .unwrap();
    g2h1_prod.submit_available(&req_chain).unwrap();

    let (mut src_g2h, mut src_h2g, src_ctrl, src_mbx) =
        bind_smp_queues(&layout, &src, src.acquire_scratch_lease().unwrap()).unwrap();
    let (recv, reply) = src_h2g.poll(0).unwrap().unwrap();
    src_h2g.complete(recv, reply).unwrap();
    let (recv, reply) = src_g2h[1].poll(64).unwrap().unwrap();
    let ReplyChain::Writable(mut wc) = reply else {
        panic!("expected writable G2H reply");
    };
    wc.write_all(b"ack1").unwrap();
    src_g2h[1].complete(recv, wc).unwrap();
    src_g2h[1]
        .set_avail_suppression(SuppressionKind::Disable)
        .unwrap();

    // Detached chain on G2H[0] must block stopped export until completed.
    drop((src_ctrl, src_mbx));
    let exported = export_smp_queues(&layout, &src_h2g, src_g2h.iter()).unwrap();
    let json = serde_json::to_vec(&exported).unwrap();
    let decoded: SmpVirtqState = serde_json::from_slice(&json).unwrap();
    assert_eq!(decoded, exported);
    drop((src_g2h, src_h2g));

    // Copy scratch bytes to an independent destination mapping and import stopped queue state.
    let mut scratch_bytes = vec![0u8; size];
    src.copy_to_slice(&mut scratch_bytes, 0).unwrap();
    let mut dst_init = ExclusiveSharedMemory::new(size).unwrap();
    dst_init.copy_from_slice(&scratch_bytes, 0).unwrap();
    let dst = dst_init.build().0;

    let (mut dst_g2h, mut dst_h2g, _dst_ctrl, _dst_mbx) =
        bind_smp_queues(&layout, &dst, dst.acquire_scratch_lease().unwrap()).unwrap();
    import_smp_queues(&layout, &decoded, &mut dst_h2g, dst_g2h.iter_mut()).unwrap();
    assert_eq!(dst_h2g.avail_cursor().head(), 1);
    assert_eq!(dst_g2h[1].avail_cursor().head(), 2);

    // Next H2G poll must continue from descriptor 1 with sequence 1.
    let (recv, reply) = dst_h2g.poll(0).unwrap().unwrap();
    assert_eq!(recv.token().seq, 1);
    dst_h2g.complete(recv, reply).unwrap();

    // Out-of-pool available descriptor in H2G (slot 2, still available) must be rejected on import.
    let mut at_two = export_smp_queues(&layout, &dst_h2g, dst_g2h.iter()).unwrap();
    assert_eq!(at_two.h2g.ring.avail_cursor.head, 2);
    drop((dst_g2h, dst_h2g, _dst_ctrl, _dst_mbx));
    let h2g_ring_gva = gva(arena.h2g_ring_addr());
    // SAFETY: Layout reserves the aligned H2G ring in scratch.
    let h2g_layout =
        unsafe { VirtqLayout::from_base(h2g_ring_gva, layout.get_h2g_queue_dims().size()) }
            .unwrap();
    let dst_mem = HostMemOps::new(&dst);
    let mut bad = read_desc(&dst_mem, h2g_layout, 2);
    assert!(bad.is_avail(true));
    bad.addr = g2h1_pool_gva; // Wrong pool (G2H[1] instead of H2G).
    write_desc(&dst_mem, h2g_layout, 2, bad);
    let (mut dst_g2h, mut dst_h2g, _c, _m) =
        bind_smp_queues(&layout, &dst, dst.acquire_scratch_lease().unwrap()).unwrap();
    assert!(import_smp_queues(&layout, &at_two, &mut dst_h2g, dst_g2h.iter_mut()).is_err());
    at_two.h2g.next_token = 99;
    let _ = at_two;
}
