// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The Hyperlight Authors.

use std::convert::Infallible;

use hyperlight_common::virtq::{DescFlags, Descriptor};

use super::{FrozenScratch, SmpSandbox};
use crate::{Result, new_error};

impl SmpSandbox {
    /// Stock KVM has no non-consuming stopped-event query. Admission needs no VM handle.
    pub(in super::super) fn admit_native_graph() -> Result<Infallible> {
        Err(new_error!(
            "stock KVM cannot inspect native graph events without side effects"
        ))
    }
}

#[test]
fn stock_graph_refuses_before_accessing_the_source() {
    let mut entered = false;
    let result = SmpSandbox::admit_native_graph().map(|_| entered = true);
    assert!(result.unwrap_err().to_string().contains("stock KVM"));
    assert!(!entered);
}

struct StepId {
    epoch: std::sync::Arc<super::super::Epoch>,
    cid: u32,
}

impl StepId {
    fn matches(&self, other: &Self) -> bool {
        self.cid == other.cid && std::sync::Arc::ptr_eq(&self.epoch, &other.epoch)
    }
}

fn idle_lane(
    scratch: &FrozenScratch,
    q: &super::G2hConsumer,
    layout: &crate::mem::layout::SandboxMemoryLayout,
    base: u64,
    id: usize,
) -> Result<()> {
    let cursor = q.avail_cursor();
    if !q.test_no_inflight()
        || q.used_cursor() != cursor
        || cursor.head() >= layout.get_g2h_queue_dims().size().get()
    {
        return Err(new_error!("native ring position busy or invalid"));
    }
    let ring = layout
        .get_transport_arena()
        .g2h_ring_addr_for(id)
        .ok_or_else(|| new_error!("missing native G2H ring"))?;
    let off = ring
        .checked_sub(base)
        .and_then(|off| {
            off.checked_add(
                u64::from(cursor.head()) * Descriptor::SIZE as u64
                    + Descriptor::FLAGS_OFFSET as u64,
            )
        })
        .ok_or_else(|| new_error!("invalid native ring offset"))?;
    let mut flags = [0; 2];
    scratch.copy_to_slice(&mut flags, off.try_into()?)?;
    if DescFlags::from_bits_retain(u16::from_le_bytes(flags)).is_avail(cursor.wrap()) {
        return Err(new_error!("native G2H lane not drained"));
    }
    Ok(())
}

#[test]
fn frozen_lane_probe_does_not_consume_or_thaw() {
    let mut cfg = super::SandboxConfiguration::default();
    cfg.set_num_vcpus(2).unwrap();
    let layout = crate::mem::layout::SandboxMemoryLayout::new(cfg, 4096).unwrap();
    let size = layout.get_scratch_size();
    let base = super::scratch_base_gpa(size);
    let mut bytes = super::ExclusiveSharedMemory::new(size).unwrap();
    let offset = (layout.get_transport_arena().g2h_ring_addr_for(1).unwrap() - base) as usize;
    bytes
        .copy_from_slice(
            &DescFlags::AVAIL.bits().to_le_bytes(),
            offset + Descriptor::FLAGS_OFFSET,
        )
        .unwrap();
    let host = bytes.build().0;
    let (queues, _, control, _) =
        super::bind_smp_queues(&layout, &host, host.acquire_scratch_lease().unwrap()).unwrap();
    let before = queues[1].avail_cursor();
    let frozen = host.freeze_partition(&control).unwrap();
    assert!(idle_lane(&frozen, &queues[0], &layout, base, 0).is_ok());
    assert!(idle_lane(&frozen, &queues[1], &layout, base, 1).is_err());
    assert!(control.with_partition_run(|| ()).is_err());
    drop(frozen);
    assert_eq!(queues[1].avail_cursor(), before);
    assert!(!queues[1].test_request_lane_idle().unwrap());
    assert!(control.with_partition_run(|| ()).is_ok());
}

#[test]
fn native_receipt_rejects_wrong_call_and_reused_cid() {
    let host = super::ExclusiveSharedMemory::new(page_size::get())
        .unwrap()
        .build()
        .0;
    let epoch = || std::sync::Arc::new(super::super::Epoch::new(2, &host).unwrap());
    let call = StepId {
        epoch: epoch(),
        cid: 1,
    };
    assert!(call.matches(&call));
    assert!(!call.matches(&StepId {
        epoch: call.epoch.clone(),
        cid: 2
    }));
    assert!(!call.matches(&StepId {
        epoch: epoch(),
        cid: 1
    }));
}
