// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The Hyperlight Authors.

use hyperlight_common::virtq::{DescFlags, Descriptor};
use kvm_bindings::{
    KVM_VCPUEVENT_VALID_NMI_PENDING, KVM_VCPUEVENT_VALID_PAYLOAD, KVM_VCPUEVENT_VALID_SHADOW,
    KVM_VCPUEVENT_VALID_SMM, KVM_VCPUEVENT_VALID_TRIPLE_FAULT, Msrs, kvm_msr_entry,
    kvm_vcpu_events,
};

use super::{FrozenScratch, Slot, SmpSandbox, pending_events, pending_lapic};
use crate::hypervisor::regs::MSR_TSC_DEADLINE;
use crate::mem::pt_graph::reservations::{Admitted, Evidence};
use crate::{Result, new_error};

fn idle_events(e: &kvm_vcpu_events) -> bool {
    let required = KVM_VCPUEVENT_VALID_NMI_PENDING
        | KVM_VCPUEVENT_VALID_PAYLOAD
        | KVM_VCPUEVENT_VALID_SHADOW
        | KVM_VCPUEVENT_VALID_SMM
        | KVM_VCPUEVENT_VALID_TRIPLE_FAULT;
    e.flags & required == required && e.exception_has_payload == 0 && !pending_events(e)
}

fn check_live_events(cpu: usize, events: &kvm_vcpu_events) -> Result<()> {
    if !idle_events(events) {
        return Err(new_error!(
            "pending or unavailable native events on CPU {cpu}, validity {:#x}",
            events.flags
        ));
    }
    // GET_VCPU_EVENTS cannot report SIPI state. The profile maps writable xAPIC.
    Err(new_error!(
        "no independent startup-event exclusion for native CPU {cpu}"
    ))
}

// There is no paired graph driver until the reservation-enabled link is pinned.
#[allow(dead_code)]
pub(in super::super) struct CompletedStep<'a> {
    vm: &'a mut SmpSandbox,
    pub(in super::super) id: StepId,
}

#[derive(Clone)]
pub(in super::super) struct StepId {
    epoch: std::sync::Arc<super::super::Epoch>,
    cid: u32,
}

impl StepId {
    pub(in super::super) fn matches(&self, other: &Self) -> bool {
        self.cid == other.cid && std::sync::Arc::ptr_eq(&self.epoch, &other.epoch)
    }
}

impl SmpSandbox {
    #[allow(dead_code)]
    pub(in super::super) fn native_graph_step(
        &mut self,
        until: std::time::Instant,
    ) -> Result<CompletedStep<'_>> {
        use hyperlight_common::flatbuffer_wrappers::function_call::{
            FunctionCall, FunctionCallType,
        };
        use hyperlight_common::flatbuffer_wrappers::function_types::{ReturnType, ReturnValue};
        let cid = self
            .machine
            .as_ref()
            .ok_or_else(|| new_error!("missing native machine"))?
            .next_cid;
        let step = FunctionCall::new(
            "step".into(),
            None,
            FunctionCallType::Guest,
            ReturnType::VecBytes,
        );
        let outcome = self.call(&step, until)?.into_inner();
        if !matches!(outcome,Ok(ReturnValue::VecBytes(v)) if v.is_empty()) {
            return Err(new_error!("native Step did not return an empty result"));
        }
        let epoch = self
            .machine
            .as_ref()
            .ok_or_else(|| new_error!("missing completed machine"))?
            .partition
            .epoch
            .clone();
        Ok(CompletedStep {
            vm: self,
            id: StepId { epoch, cid },
        })
    }

    fn check_native_graph(
        &mut self,
        receipt: &std::sync::Arc<super::super::Epoch>,
        cid: u32,
        binding: &Admitted,
    ) -> Result<()> {
        let machine = self
            .machine
            .as_mut()
            .ok_or_else(|| new_error!("missing native machine"))?;
        let plan = self
            .image
            .boot_plan
            .as_ref()
            .ok_or_else(|| new_error!("not native boot"))?;
        let graph = plan.reservation_graph(binding)?;
        let _routing = self
            .interrupt
            .slot
            .try_lock()
            .filter(|s| matches!(**s, Slot::Idle))
            .ok_or_else(|| new_error!("native routing not idle"))?;
        let epoch = machine.partition.epoch.clone();
        if !std::sync::Arc::ptr_eq(receipt, &epoch)
            || machine.next_cid != cid.wrapping_add(1).max(1)
        {
            return Err(new_error!("wrong native call receipt"));
        }
        let _closed = epoch.freeze_native()?;
        if self.initrd.is_some()
            || machine.fixed_windows.is_some()
            || machine.partition.runtime.is_some()
            || machine.wakes != 0
            || machine.dispatch != Some(plan.bsp(true))
            || machine.h2g.avail_cursor() != machine.h2g.used_cursor()
            || !machine.h2g.test_no_inflight()
            || !matches!(&machine.cpus[..], [(_,_,None),(_,_,Some(ap))] if ap.park==Some((None,true)))
        {
            return Err(new_error!("ineligible native stop"));
        }
        let suspended = machine.freeze_scratch()?;
        let backing = machine
            .partition
            .profile
            .as_mut()
            .ok_or_else(|| new_error!("missing native backing"))?;
        plan.qualify_backing(backing, &graph)?;
        let scalars = machine
            .partition
            .image
            .as_mut()
            .ok_or_else(|| new_error!("missing native image"))?
            .native_scalars(&self.image, binding)?;
        let mut roots = [0; 2];
        for (i, (fd, _, _)) in machine.cpus.iter().enumerate() {
            plan.check_mode(fd)?;
            if fd
                .get_mp_state()
                .map_err(|e| new_error!("read native MP state: {e}"))?
                .mp_state
                != kvm_bindings::KVM_MP_STATE_RUNNABLE
            {
                return Err(new_error!("native CPU is not runnable"));
            }
            let sregs = fd
                .get_sregs()
                .map_err(|e| new_error!("read native CR3: {e}"))?;
            if sregs.interrupt_bitmap != [0; 4] {
                return Err(new_error!("native external interrupt pending"));
            }
            roots[i] = sregs.cr3;
            let e = fd
                .get_vcpu_events()
                .map_err(|e| new_error!("read native events: {e}"))?;
            check_live_events(i, &e)?;
            let apic = fd
                .get_lapic()
                .map_err(|e| new_error!("read native LAPIC: {e}"))?;
            if pending_lapic(&apic)
                || apic.regs[0x390..0x394] != [0; 4]
                || (apic.regs[0x322] as u8 >> 1) & 3 == 3
            {
                return Err(new_error!("pending native LAPIC state"));
            }
            let mut msr = Msrs::from_entries(&[kvm_msr_entry {
                index: MSR_TSC_DEADLINE,
                ..Default::default()
            }])
            .map_err(|e| new_error!("build deadline read: {e}"))?;
            if fd
                .get_msrs(&mut msr)
                .map_err(|e| new_error!("read native deadline: {e}"))?
                != 1
                || msr.as_slice()[0].data != 0
            {
                return Err(new_error!("unavailable or active native deadline"));
            }
        }
        for (i, (_, q, _)) in machine.cpus.iter().enumerate() {
            idle_lane(
                &suspended,
                q,
                &self.image.layout,
                machine.partition.scratch_gpa,
                i,
            )?;
        }
        let cut = FrozenNative {
            _scratch: &suspended,
            backing,
            scalars,
        };
        let (tables, ledger, records, values) = cut.copy();
        binding
            .check(
                &graph,
                Evidence {
                    roots: &roots,
                    tables: &tables,
                    ledger: &ledger,
                    records: &records,
                    scalars: values,
                },
            )
            .map_err(|e| new_error!("native reservation graph: {e}"))
    }
}

impl CompletedStep<'_> {
    /// The driver has consumed the sole drained Yield belonging to `completed_cid`.
    #[allow(dead_code)]
    pub(in super::super) fn applied_yield(
        self,
        yielded: super::super::stepwait::AppliedYield,
        binding: &Admitted,
    ) -> Result<()> {
        {
            let _route = self
                .vm
                .interrupt
                .slot
                .try_lock()
                .filter(|s| matches!(**s, Slot::Idle))
                .ok_or_else(|| new_error!("native operation still active"))?;
            let m = self
                .vm
                .machine
                .as_ref()
                .ok_or_else(|| new_error!("missing completed machine"))?;
            self.vm
                .image
                .boot_plan
                .as_ref()
                .ok_or_else(|| new_error!("missing boot plan"))?
                .reservation_graph(binding)?;
            if !yielded.matches(&self.id)
                || !std::sync::Arc::ptr_eq(&m.partition.epoch, &self.id.epoch)
                || m.next_cid != self.id.cid.wrapping_add(1).max(1)
                || m.wakes != 0
            {
                return Err(new_error!("unmatched completed native call"));
            }
            self.id.epoch.finalize_native(|| {
                matches!(&m.cpus[..],[(_,_,None),(_,_,Some(ap))] if ap.park==Some((None,true)))
                    && m.partition
                        .kicks
                        .targets
                        .iter()
                        .all(|t| t.try_lock().is_some_and(|g| g.is_none()))
            })?;
        }
        self.vm
            .check_native_graph(&self.id.epoch, self.id.cid, binding)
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

struct FrozenNative<'a> {
    _scratch: &'a FrozenScratch,
    backing: &'a super::super::pt_boot::Backing,
    scalars: super::super::image::NativeScalars<'a>,
}

impl FrozenNative<'_> {
    fn copy(&self) -> (Vec<u8>, Vec<u8>, Vec<u8>, [u64; 8]) {
        // SAFETY: The private constructor requires the exclusive machine borrow and
        // qualified mappings. Its scratch gate blocks every run and I/O retirement.
        let (tables, ledger, records) = unsafe { self.backing.copy_native_metadata() };
        // SAFETY: The same exclusion covers these checked private ELF view extents.
        (tables, ledger, records, unsafe { self.scalars.copy() })
    }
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
    assert!(call.matches(&call.clone()));
    assert!(!call.matches(&StepId {
        epoch: call.epoch.clone(),
        cid: 2
    }));
    assert!(!call.matches(&StepId {
        epoch: epoch(),
        cid: 1
    }));
}

#[test]
fn unavailable_event_state_is_not_zero() {
    let mut e = kvm_vcpu_events::default();
    assert!(!idle_events(&e));
    e.flags = KVM_VCPUEVENT_VALID_NMI_PENDING
        | KVM_VCPUEVENT_VALID_PAYLOAD
        | KVM_VCPUEVENT_VALID_SHADOW
        | KVM_VCPUEVENT_VALID_SMM
        | KVM_VCPUEVENT_VALID_TRIPLE_FAULT;
    assert!(idle_events(&e));
    assert!(check_live_events(0, &e).is_err());
    for mask in [
        KVM_VCPUEVENT_VALID_PAYLOAD,
        KVM_VCPUEVENT_VALID_TRIPLE_FAULT,
    ] {
        assert!(!idle_events(&kvm_vcpu_events {
            flags: e.flags & !mask,
            ..e
        }));
    }
    e.triple_fault.pending = 1;
    assert!(!idle_events(&e));
}
