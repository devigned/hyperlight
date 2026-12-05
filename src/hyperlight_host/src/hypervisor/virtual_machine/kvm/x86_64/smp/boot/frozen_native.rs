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

pub(in super::super) struct StepId {
    epoch: std::sync::Arc<super::super::Epoch>,
    cid: u32,
}

pub(in super::super) struct StockGraphHost(());

// Canonical noble-updates amd64, 7.0.0-1020.21~24.04.2, snapshot 20261120T000000Z.
const REVIEWED_KERNEL_AND_CONFIG: Option<(&str, &str)> = Some((
    "b530e15eb61dde5acc8a282f36d9a3359b802742",
    "1ba7253f4ef2639b691b42ac40e38b40346d133c9bb2f7fa8d96b4b6410ca840",
));
const KVM_ID: &str = "ba93096676b62f6b4c61fa5d0473553f6092983f";
const VMX_ID: &str = "e03d2101e6fdc3e62c6f3ab49c79776f0ae75f58";

fn build_id(mut notes: &[u8]) -> Option<&[u8]> {
    fn field<'a>(notes: &mut &'a [u8], len: usize) -> Option<&'a [u8]> {
        let (field, rest) = notes.split_at_checked(len.checked_next_multiple_of(4)?)?;
        *notes = rest;
        Some(&field[..len])
    }
    let mut found = None;
    while !notes.is_empty() {
        let header = field(&mut notes, 12)?;
        let word = |off| u32::from_le_bytes(header[off..off + 4].try_into().unwrap());
        let name = field(&mut notes, word(0) as usize)?;
        let desc = field(&mut notes, word(4) as usize)?;
        if name == b"GNU\0" && word(8) == 3 && (desc.len() != 20 || found.replace(desc).is_some()) {
            return None;
        }
    }
    found
}

fn check_builds(reviewed: Option<(&str, &str)>, notes: [&[u8]; 3], config: &[u8]) -> Result<()> {
    use sha2::{Digest, Sha256};
    let (kernel, digest) =
        reviewed.ok_or_else(|| new_error!("missing verified Canonical kernel and config pins"))?;
    for (note, expected) in notes.into_iter().zip([kernel, KVM_ID, VMX_ID]) {
        if build_id(note).is_none_or(|id| hex::encode(id) != expected) {
            return Err(new_error!("unverified running kernel or KVM module"));
        }
    }
    if hex::encode(Sha256::digest(config)) != digest {
        return Err(new_error!("config differs from verified Canonical build"));
    }
    Ok(())
}

#[test]
fn missing_or_mismatched_builds_refuse_before_copy() {
    use sha2::{Digest, Sha256};
    let note = |id: &str| {
        let mut bytes = b"\x04\0\0\0\x14\0\0\0\x03\0\0\0GNU\0".to_vec();
        bytes.extend(hex::decode(id).unwrap());
        bytes
    };
    let kernel = "00112233445566778899aabbccddeeff00112233";
    let config = b"fixture config";
    let digest = hex::encode(Sha256::digest(config));
    let pins = Some((kernel, digest.as_str()));
    let (k, m, v) = (note(kernel), note(KVM_ID), note(VMX_ID));
    let notes = [k.as_slice(), m.as_slice(), v.as_slice()];
    assert!(check_builds(pins, notes, config).is_ok());
    let duplicate = [k.as_slice(), &k].concat();
    for rejected in [
        check_builds(None, notes, config),
        check_builds(pins, [&m, &m, &v], config),
        check_builds(pins, [&k, &v, &m], config),
        check_builds(pins, [&duplicate, &m, &v], config),
        check_builds(pins, [&k[..k.len() - 1], &m, &v], config),
        check_builds(pins, notes, b"other"),
    ] {
        let mut copied = false;
        assert!(rejected.map(|()| copied = true).is_err());
        assert!(!copied);
    }
}

impl StockGraphHost {
    pub(in super::super) fn qualify() -> Result<Self> {
        use std::fs::read_to_string;
        let matches = |path, value| -> Result<bool> { Ok(read_to_string(path)?.trim() == value) };
        if !matches("/proc/sys/kernel/osrelease", "7.0.0-1020-azure")?
            || !matches(
                "/proc/version_signature",
                "Ubuntu 7.0.0-1020.21~24.04.2-azure 7.0.14",
            )?
        {
            return Err(new_error!("unreviewed structural-read kernel"));
        }
        let config = read_to_string("/boot/config-7.0.0-1020-azure")?;
        let kernel = std::fs::read("/sys/kernel/notes")?;
        let kvm = std::fs::read("/sys/module/kvm/notes/.note.gnu.build-id")?;
        let vmx = std::fs::read("/sys/module/kvm_intel/notes/.note.gnu.build-id")?;
        check_builds(
            REVIEWED_KERNEL_AND_CONFIG,
            [&kernel, &kvm, &vmx],
            config.as_bytes(),
        )?;
        // Scoped workers inherit this driver's syscall policy and install no filters.
        let status = read_to_string("/proc/thread-self/status")?;
        for key in ["TracerPid:", "Seccomp:"] {
            if !status
                .lines()
                .any(|line| line.strip_prefix(key).is_some_and(|v| v.trim() == "0"))
            {
                return Err(new_error!(
                    "structural driver requires untraced, unfiltered syscalls"
                ));
            }
        }
        if std::fs::read_dir("/sys/kernel/livepatch")?.next().is_some() {
            return Err(new_error!(
                "structural driver requires an unpatched running kernel"
            ));
        }
        if !config.lines().any(|l| l == "CONFIG_KVM_ASYNC_PF=y")
            || config
                .lines()
                .any(|l| l.starts_with("CONFIG_KVM_ASYNC_PF_SYNC="))
        {
            return Err(new_error!("unreviewed async page-fault configuration"));
        }
        for (key, expected) in [
            ("enable_apicv", "N"),
            ("enable_ipiv", "N"),
            ("eptad", "N"),
            ("pml", "N"),
            ("nested", "Y"),
        ] {
            if read_to_string(format!("/sys/module/kvm_intel/parameters/{key}"))?.trim() != expected
            {
                return Err(new_error!("unreviewed Intel KVM setting: {key}"));
            }
        }
        Ok(Self(()))
    }
}

impl SmpSandbox {
    pub(in super::super) fn structural_step(
        &mut self,
        until: std::time::Instant,
    ) -> Result<StepId> {
        use hyperlight_common::flatbuffer_wrappers::function_call::{
            FunctionCall, FunctionCallType,
        };
        use hyperlight_common::flatbuffer_wrappers::function_types::{ReturnType, ReturnValue};
        let cid = self
            .machine
            .as_ref()
            .ok_or_else(|| new_error!("missing graph machine"))?
            .next_cid;
        if cid == 0 || cid == u32::MAX {
            return Err(new_error!("structural Step CID exhausted"));
        }
        let step = FunctionCall::new(
            "step".into(),
            None,
            FunctionCallType::Guest,
            ReturnType::VecBytes,
        );
        if !matches!(self.call(&step, until)?.into_inner(), Ok(ReturnValue::VecBytes(v)) if v.is_empty())
        {
            return Err(new_error!("missing empty structural Step result"));
        }
        let machine = self
            .machine
            .as_ref()
            .ok_or_else(|| new_error!("missing completed machine"))?;
        Ok(StepId {
            epoch: machine.partition.epoch.clone(),
            cid,
        })
    }

    pub(in super::super) fn check_admitted_structure(
        &mut self,
        _host: &StockGraphHost,
        applied: super::super::stepwait::DrainedStep,
        binding: &crate::mem::pt_graph::reservations::Admitted,
        until: std::time::Instant,
    ) -> Result<()> {
        use crate::mem::pt_graph::reservations::Evidence;

        // This VM now pins both loaded modules through the end of the check.
        StockGraphHost::qualify()?;
        let receipt = applied.receipt();
        let plan = self
            .image
            .boot_plan
            .as_ref()
            .ok_or_else(|| new_error!("missing graph plan"))?;
        let graph = plan.reservation_graph(binding)?;
        let _routing = self
            .interrupt
            .slot
            .try_lock()
            .filter(|s| matches!(**s, super::Slot::Idle))
            .ok_or_else(|| new_error!("graph operation not settled"))?;
        let m = self
            .machine
            .as_mut()
            .ok_or_else(|| new_error!("missing graph machine"))?;
        // At Canonical c49b8f44 the signed fixture's plain OUTs (0x4273: e7 6c,
        // 0x161ab: e7 70) use vmx.c:5655 and x86.c:9275-9307. Boot::step checks
        // size/count. The BSP retires in the same worker arm. run_ap records that
        // fact for the AP only if this worker saw the OUT before retirement.
        // kvm_main.c:4408-4500: creation/postcreate finished before that OUT.
        // The fd and run page have one worker. No competing ioctl or all-vCPU
        // mutex operation is issued by this fresh VMX constructor. The vCPU
        // mutex is uncontended and the worker PID does not change between runs.
        // x86.c:11548-11648: the previous entry completed MMU post-init and
        // ran a runnable CPU. No intervening setter, sync-reg update, or run
        // changes RIP or MP state. Queuing INIT does not accept it remotely
        // (lapic.c:3575-3620). Completion thus precedes the immediate-exit
        // EINTR. EINTR alone is not a receipt on another backend or profile.
        if !receipt.matches(&m.partition.epoch, m.next_cid)
            || self.initrd.is_some()
            || m.partition.initrd.is_some()
            || m.partition.runtime.is_some()
            || m.fixed_windows.is_some()
            || m.wakes != 0
            || m.dispatch != Some(plan.bsp(true))
            || m.h2g.avail_cursor() != m.h2g.used_cursor()
            || !m.h2g.test_no_inflight()
            || !matches!(&m.cpus[..], [(_,_,None),(_,_,Some(ap))] if ap.park == Some((None,true)) && ap.same_worker_retirement)
        {
            return Err(new_error!("ineligible joined structural Step"));
        }
        let _joined = receipt.epoch.hold_joined()?;
        let scratch = m.freeze_scratch()?;
        let tables = m
            .partition
            .profile
            .as_mut()
            .ok_or_else(|| new_error!("missing table backing"))?;
        plan.qualify_structure(tables, &graph)?;
        let fields = m
            .partition
            .image
            .as_mut()
            .ok_or_else(|| new_error!("missing image backing"))?
            .scalar_fields(&self.image, binding)?;
        for (id, (_, queue, _)) in m.cpus.iter().enumerate() {
            idle_lane(
                &scratch,
                queue,
                &self.image.layout,
                m.partition.scratch_gpa,
                id,
            )?;
        }
        if std::time::Instant::now() >= until {
            return Err(new_error!("structural qualification exceeded deadline"));
        }
        // SAFETY: This exact fresh partition owns the qualified mappings. The joined
        // epoch and frozen run windows exclude KVM entry, retirement and callbacks.
        // StockGraphHost restricts the off-run kernel writer audit to the reviewed VMX profile.
        let ((tables, ledger, records), scalars) =
            unsafe { (tables.copy_structure(), fields.copy()) };
        binding
            .check_admitted_root(
                &graph,
                Evidence {
                    tables: &tables,
                    ledger: &ledger,
                    records: &records,
                    scalars,
                },
            )
            .map_err(|e| new_error!("admitted-root graph: {e}"))
    }
}

impl StepId {
    fn matches(&self, epoch: &std::sync::Arc<super::super::Epoch>, next_cid: u32) -> bool {
        self.cid != 0
            && self.cid.checked_add(1) == Some(next_cid)
            && std::sync::Arc::ptr_eq(&self.epoch, epoch)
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
    assert!(call.matches(&call.epoch, 2));
    assert!(!call.matches(&call.epoch, 3));
    assert!(!call.matches(&epoch(), 2));
    let wrapped = StepId {
        epoch: epoch(),
        cid: u32::MAX,
    };
    assert!(!wrapped.matches(&wrapped.epoch, 1));
}
