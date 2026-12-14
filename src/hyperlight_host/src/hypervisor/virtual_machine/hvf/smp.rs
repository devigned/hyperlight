// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The Hyperlight Authors.

//! Multi-vCPU Apple Silicon Hypervisor.framework (`HVF`) partition, kick routing,
//! and owner-thread lifecycle management.

mod boot;
mod image;

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

pub(crate) use boot::SmpSandbox;
pub use image::SealedHvfSmpInitrd;

use super::{
    CpuReservation, MemorySpace, TimeoutableError, bindings, ensure_hv_vm_created, reserve_cpus,
};
use crate::hypervisor::epoch::{EpochKicker, IpiPacer};
use crate::mem::shared_mem::HostSharedMemory;
use crate::{Result, new_error};

const NO_TARGET: u64 = u64::MAX;

#[derive(Clone, Copy, Debug, Default)]
pub(super) struct VcpuExitStats {
    pub(super) vm_exits: u64,
    pub(super) virtq_notify_exits: u64,
    pub(super) halt_exits: u64,
    pub(super) start_vcpu_exits: u64,
    pub(super) send_ipi_exits: u64,
    pub(super) park_vcpu_exits: u64,
    pub(super) kick_eintr_exits: u64,
    pub(super) signal_msis: u64,
    pub(super) coalesced_ipis: u64,
}

impl VcpuExitStats {
    pub(super) fn fold_into(&self, dst: &mut crate::sandbox::snapshot::KvmSmpExitStats) {
        dst.vm_exits += self.vm_exits;
        dst.virtq_notify_exits += self.virtq_notify_exits;
        dst.halt_exits += self.halt_exits;
        dst.start_vcpu_exits += self.start_vcpu_exits;
        dst.send_ipi_exits += self.send_ipi_exits;
        dst.park_vcpu_exits += self.park_vcpu_exits;
        dst.kick_eintr_exits += self.kick_eintr_exits;
        dst.signal_msis += self.signal_msis;
        dst.coalesced_ipis += self.coalesced_ipis;
    }
}

/// Batched `hv_vcpus_exit` kick table for one HVF SMP partition incarnation.
pub(super) struct HvfKicks {
    targets: [AtomicU64; 8],
    non_kill_fenced: AtomicBool,
    tombstoned: AtomicBool,
}

impl HvfKicks {
    fn new() -> Self {
        Self {
            targets: std::array::from_fn(|_| AtomicU64::new(NO_TARGET)),
            non_kill_fenced: AtomicBool::new(false),
            tombstoned: AtomicBool::new(false),
        }
    }

    pub(super) fn reset_for_epoch(&self) {
        self.non_kill_fenced.store(false, Ordering::Release);
    }

    pub(super) fn fence_non_kill(&self) {
        self.non_kill_fenced.store(true, Ordering::Release);
    }

    pub(super) fn send_raw(&self, mask: u8) -> Result<()> {
        if self.tombstoned.load(Ordering::Acquire) {
            return Ok(());
        }
        let mut ids = [bindings::hv_vcpu_t(0); 8];
        let mut n = 0usize;
        for id in 0..8usize {
            if mask & (1 << id) == 0 {
                continue;
            }
            let raw = self.targets[id].load(Ordering::SeqCst);
            if raw != NO_TARGET {
                ids[n] = bindings::hv_vcpu_t(raw);
                n += 1;
            }
        }
        if n != 0 {
            // SAFETY: `ids[..n]` contains live `hv_vcpu_t` handles owned by this partition's
            // resident vCPU threads, which cannot exit or call `hv_vcpu_destroy` until after
            // every epoch completes and `Machine` drops.
            unsafe { bindings::hv_vcpus_exit(ids.as_mut_ptr(), n as u32) }
                .is_success()
                .map_err(|e| new_error!("hv_vcpus_exit failed: {e}"))?;
        }
        Ok(())
    }

    pub(super) fn kick_one(&self, id: usize) -> Result<()> {
        if self.tombstoned.load(Ordering::Acquire)
            || self.non_kill_fenced.load(Ordering::Acquire)
            || id >= 8
        {
            return Ok(());
        }
        let raw = self.targets[id].load(Ordering::SeqCst);
        if raw != NO_TARGET {
            let mut hv_id = bindings::hv_vcpu_t(raw);
            // SAFETY: `hv_id` belongs to this partition's live resident owner thread.
            unsafe { bindings::hv_vcpus_exit(&raw mut hv_id, 1) }
                .is_success()
                .map_err(|e| new_error!("hv_vcpus_exit({id}) failed: {e}"))?;
        }
        Ok(())
    }
}

impl EpochKicker for HvfKicks {
    fn send_kick(&self, mask: u8) -> Result<()> {
        self.send_raw(mask)
    }

    fn tombstone_kicks(&self) {
        self.tombstoned.store(true, Ordering::Release);
    }

    #[cfg(all(test, not(loom)))]
    fn has_target(&self, id: usize) -> bool {
        id < 8 && self.targets[id].load(Ordering::SeqCst) != NO_TARGET
    }
}

pub(super) struct TargetGuard<'a> {
    kicks: &'a HvfKicks,
    id: usize,
}

impl<'a> TargetGuard<'a> {
    pub(super) fn arm(kicks: &'a HvfKicks, id: usize, hv_id: bindings::hv_vcpu_t) -> Self {
        kicks.targets[id].store(hv_id.0, Ordering::SeqCst);
        Self { kicks, id }
    }
}

impl Drop for TargetGuard<'_> {
    fn drop(&mut self) {
        self.kicks.targets[self.id].store(NO_TARGET, Ordering::SeqCst);
    }
}

pub(super) struct Partition {
    pub(super) count: usize,
    pub(super) space: Arc<MemorySpace>,
    #[cfg_attr(not(all(test, not(loom))), allow(dead_code))]
    pub(super) backing: image::Backing,
    pub(super) scratch: HostSharedMemory,
    pub(super) kicks: Arc<HvfKicks>,
    pub(super) ipi_pacers: Arc<[parking_lot::Mutex<IpiPacer>]>,
    _cpu_reservation: CpuReservation,
}

impl Partition {
    pub(super) fn new(
        count: usize,
        space: Arc<MemorySpace>,
        backing: image::Backing,
        scratch: HostSharedMemory,
    ) -> Result<Self> {
        if !(2..=8).contains(&count) {
            return Err(new_error!("unsupported HVF SMP vCPU count {count}"));
        }
        ensure_hv_vm_created().map_err(|e| new_error!("create HVF VM: {e}"))?;
        let reservation_deadline = Instant::now() + Duration::from_secs(5);
        let reservation = loop {
            let remaining = reservation_deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return Err(new_error!(
                    "timed out reserving {count} HVF vCPUs from process limit"
                ));
            }
            match reserve_cpus(count as u64, remaining.min(Duration::from_millis(50))) {
                Ok(res) => break res,
                Err(TimeoutableError::Timeout) => continue,
                Err(TimeoutableError::Error(e)) => {
                    return Err(new_error!("reserve {count} HVF vCPUs: {e}"));
                }
            }
        };
        let ipi_pacers: Vec<parking_lot::Mutex<IpiPacer>> = (0..count)
            .map(|_| parking_lot::Mutex::new(IpiPacer::default()))
            .collect();
        Ok(Self {
            count,
            space,
            backing,
            scratch,
            kicks: Arc::new(HvfKicks::new()),
            ipi_pacers: ipi_pacers.into(),
            _cpu_reservation: reservation,
        })
    }
}

#[cfg(all(test, not(loom)))]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Barrier};
    use std::time::{Duration, Instant};

    use hyperlight_common::flatbuffer_wrappers::function_call::{FunctionCall, FunctionCallType};
    use hyperlight_common::flatbuffer_wrappers::function_types::{
        FunctionCallResult, Value, ValueType, smallvec,
    };
    use hyperlight_common::stream::{DEFAULT_WINDOW, Mux, Side};
    use hyperlight_common::transport::PendingMessage;
    use hyperlight_common::vmem::PAGE_SIZE;

    use super::SealedHvfSmpInitrd;
    use super::boot::SmpSandbox;
    use super::image::Privatization;
    use crate::SandboxBuilder;
    use crate::mem::layout::{KVM_SMP_HIGH_INITRD_GPA, KVM_SMP_INITRD_GPA};
    #[allow(deprecated)]
    use crate::sandbox::config::SandboxConfiguration;
    use crate::sandbox::host_funcs::FunctionRegistry;

    fn guest_call(name: &str) -> FunctionCall {
        FunctionCall::new(
            name.into(),
            smallvec![Value::UInt(7)],
            FunctionCallType::Guest,
            &[ValueType::UInt],
        )
    }

    fn hvf_smp_fixture(extra: &[(&str, &str)], cflags: &[&str], ldflags: &[&str]) -> Vec<u8> {
        let dir = tempfile::tempdir().unwrap();
        for (name, text) in extra {
            std::fs::write(dir.path().join(name), text).unwrap();
        }

        let mut buf = Vec::new();
        let write_call = |name: &str, kind: FunctionCallType, out: &str, buf: &mut Vec<u8>| {
            let mut mux = Mux::new(Side::Host, DEFAULT_WINDOW);
            let call = FunctionCall::new(
                name.into(),
                smallvec![Value::UInt(7)],
                kind,
                &[ValueType::UInt],
            );
            let pending = PendingMessage::new_call(call, 1, &mut mux).unwrap();
            let msg = pending.encode(buf).unwrap();
            std::fs::write(
                dir.path().join(out),
                msg.chunks().flatten().copied().collect::<Vec<_>>(),
            )
            .unwrap();
            drop(msg);
            pending.settle(Ok(())).unwrap();
        };
        let write_reply = |val: u32, out: &str, buf: &mut Vec<u8>| {
            let mut mux = Mux::new(Side::Host, DEFAULT_WINDOW);
            let result = FunctionCallResult::new(Ok(smallvec![Value::UInt(val)]));
            let pending = PendingMessage::new_result(result, 1, &mut mux).unwrap();
            let msg = pending.encode(buf).unwrap();
            std::fs::write(
                dir.path().join(out),
                msg.chunks().flatten().copied().collect::<Vec<_>>(),
            )
            .unwrap();
            drop(msg);
            pending.settle(Ok(())).unwrap();
        };

        write_call("echo", FunctionCallType::Host, "request.bin", &mut buf);
        write_reply(17, "reply.bin", &mut buf);
        write_call("step", FunctionCallType::Guest, "step.bin", &mut buf);
        write_call("spin", FunctionCallType::Guest, "spin.bin", &mut buf);
        write_call("idle", FunctionCallType::Guest, "idle.bin", &mut buf);
        write_call("gang", FunctionCallType::Guest, "gang.bin", &mut buf);
        write_reply(18, "reply2.bin", &mut buf);

        let source = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../tests/smp_guest");
        let base_flags = [
            "-c",
            "--target=aarch64-unknown-linux-none",
            "-march=armv8.4-a",
            "-mno-outline-atomics",
            "-O2",
            "-ffreestanding",
            "-fno-stack-protector",
            "-fno-pie",
        ];

        let mut objs = Vec::new();
        for (idx, src) in [source.join("boot_aarch64.S"), source.join("queues.c")]
            .into_iter()
            .chain(extra.iter().map(|(name, _)| dir.path().join(name)))
            .enumerate()
        {
            let obj = dir.path().join(format!("obj_{idx}.o"));
            let out = std::process::Command::new("clang")
                .current_dir(dir.path())
                .args(base_flags)
                .args(cflags)
                .arg(&src)
                .arg("-o")
                .arg(&obj)
                .output()
                .expect("clang must be installed for HVF SMP tests");
            assert!(
                out.status.success(),
                "clang failed on {}: {}",
                src.display(),
                String::from_utf8_lossy(&out.stderr)
            );
            objs.push(obj);
        }

        let elf_out = dir.path().join("boot.elf");
        let mut link = std::process::Command::new("ld.lld");
        link.current_dir(dir.path()).args([
            "--nostdlib",
            "--no-dynamic-linker",
            "-static",
            "--entry=_start",
            "--image-base=0x1000000",
            "--build-id=none",
        ]);
        if ldflags.is_empty() {
            link.args(["-z", "max-page-size=16384", "-z", "separate-code"]);
        } else {
            link.args(ldflags);
        }
        let link_out = link
            .args(&objs)
            .arg("-o")
            .arg(&elf_out)
            .output()
            .expect("ld.lld must be installed for HVF SMP tests");
        assert!(
            link_out.status.success(),
            "ld.lld failed: {}",
            String::from_utf8_lossy(&link_out.stderr)
        );
        std::fs::read(elf_out).unwrap()
    }

    #[allow(deprecated)]
    fn cfg_for_vcpus(count: usize) -> SandboxConfiguration {
        let mut cfg = SandboxConfiguration::default();
        cfg.set_scratch_size(0x20_0000);
        cfg.set_num_vcpus(count as u32).unwrap();
        cfg
    }

    fn echo_registry() -> FunctionRegistry {
        let mut reg = FunctionRegistry::default();
        let func: crate::func::HostFunction<u32, (u32,)> =
            crate::func::HostFunction::concurrent(|v: u32| v + 10);
        reg.register_host_function(
            "echo".to_string(),
            crate::sandbox::host_funcs::FunctionEntry {
                function: func.into(),
                parameter_types: &[ValueType::UInt],
                return_types: &[ValueType::UInt],
            },
        );
        reg
    }

    #[test]
    fn hvf_smp_boot_and_ipi_across_2_4_8_vcpus() {
        let elf = hvf_smp_fixture(&[], &[], &[]);
        for count in [2usize, 4, 8] {
            let echo_calls = Arc::new(AtomicUsize::new(0));
            let echo_ref = echo_calls.clone();

            let mut sbox = SandboxBuilder::from_bytes(elf.clone())
                .scratch_size(0x20_0000)
                .num_vcpus(count as u32)
                .unwrap()
                .concurrent_host_function("echo", move |v: u32| -> u32 {
                    echo_ref.fetch_add(1, Ordering::Relaxed);
                    v + 10
                })
                .prepare_hvf_smp_reference(None)
                .unwrap();
            assert!(sbox.baseline_file().is_some());

            let boot_regs = sbox.boot(Instant::now() + Duration::from_secs(5)).unwrap();
            assert_eq!(boot_regs.x[19], 40 + count as u64);
            assert_eq!(boot_regs.x[20], 2 * (count as u64 - 1));
            assert_eq!(echo_calls.load(Ordering::Relaxed), count);

            let boot_stats = sbox.exit_stats();
            assert_eq!(boot_stats.start_vcpu_exits, (count - 1) as u64);
            assert_eq!(boot_stats.halt_exits, 1);
            assert_eq!(boot_stats.virtq_notify_exits, count as u64);
            assert!(boot_stats.signal_msis >= (count as u64 - 1));
            assert!(boot_stats.park_vcpu_exits >= 2 * (count as u64 - 1));

            let res1 = sbox
                .call(guest_call("step"), Instant::now() + Duration::from_secs(5))
                .unwrap();
            assert_eq!(res1.into_inner().unwrap().as_slice(), &[Value::UInt(17)]);
            let res2 = sbox
                .call(guest_call("step"), Instant::now() + Duration::from_secs(5))
                .unwrap();
            assert_eq!(res2.into_inner().unwrap().as_slice(), &[Value::UInt(18)]);
        }
    }

    #[test]
    fn hvf_smp_dormant_ap_elision_across_calls() {
        let elf = hvf_smp_fixture(&[], &[], &[]);
        for count in [2usize, 4, 8] {
            // 1. Deterministic `wait_for_park` verification from the very first call.
            let mut det = SandboxBuilder::from_bytes(elf.clone())
                .scratch_size(0x20_0000)
                .num_vcpus(count as u32)
                .unwrap()
                .concurrent_host_function("echo", |v: u32| v + 10)
                .prepare_hvf_smp_reference(None)
                .unwrap();
            det.wait_for_park = true;
            det.boot(Instant::now() + Duration::from_secs(5)).unwrap();

            let s0 = det.exit_stats();
            assert_eq!(s0.dormant_ap_epochs, 0);

            let r1 = det
                .call(guest_call("idle"), Instant::now() + Duration::from_secs(5))
                .unwrap();
            assert_eq!(r1.into_inner().unwrap().as_slice(), &[Value::UInt(17)]);
            let s1 = det.exit_stats();
            assert_eq!(s1.dormant_ap_epochs, (count - 1) as u64);
            assert_eq!(s1.park_vcpu_exits, s0.park_vcpu_exits);
            assert_eq!(s1.signal_msis, s0.signal_msis);

            let r2 = det
                .call(guest_call("idle"), Instant::now() + Duration::from_secs(5))
                .unwrap();
            assert_eq!(r2.into_inner().unwrap().as_slice(), &[Value::UInt(18)]);
            let s2 = det.exit_stats();
            assert_eq!(s2.dormant_ap_epochs, 2 * (count - 1) as u64);
            assert_eq!(s2.park_vcpu_exits, s1.park_vcpu_exits);
            assert_eq!(s2.signal_msis, s1.signal_msis);

            // Verify a subsequent call can still wake dormant AP 1 cleanly via SendIpi.
            let r3 = det
                .call(guest_call("step"), Instant::now() + Duration::from_secs(5))
                .unwrap();
            assert_eq!(r3.into_inner().unwrap().as_slice(), &[Value::UInt(17)]);
            let s3 = det.exit_stats();
            assert_eq!(
                s3.dormant_ap_epochs,
                2 * (count - 1) as u64 + (count - 2) as u64
            );
            assert_eq!(s3.signal_msis, s2.signal_msis + 1);
            assert_eq!(s3.park_vcpu_exits, s2.park_vcpu_exits + 1);
            drop(det);

            // 2. Public `SandboxBuilder::build_hvf_smp` verification across consecutive calls.
            let hold_warmup = Arc::new(AtomicUsize::new(0));
            let hold_ref = hold_warmup.clone();
            let mut sbox = SandboxBuilder::from_bytes(elf.clone())
                .scratch_size(0x20_0000)
                .num_vcpus(count as u32)
                .unwrap()
                .concurrent_host_function("echo", move |v: u32| -> u32 {
                    if hold_ref.load(Ordering::Acquire) == 1 {
                        std::thread::sleep(Duration::from_millis(10));
                    }
                    v + 10
                })
                .build_hvf_smp(Duration::from_secs(5))
                .unwrap();

            let mut p0 = sbox.hvf_smp_exit_stats().unwrap();
            let mut expected_reply = 17u32;
            let mut settled = false;
            for _ in 0..4 {
                hold_warmup.store(1, Ordering::Release);
                let warm: u32 = sbox.call("idle", 7u32).unwrap();
                assert_eq!(warm, expected_reply);
                expected_reply = if expected_reply == 17 { 18 } else { 17 };
                let cur = sbox.hvf_smp_exit_stats().unwrap();
                let delta = cur.dormant_ap_epochs - p0.dormant_ap_epochs;
                p0 = cur;
                if delta == (count - 1) as u64 {
                    settled = true;
                    break;
                }
            }
            assert!(settled, "APs failed to settle into dormant park");
            hold_warmup.store(0, Ordering::Release);

            let p_res: u32 = sbox.call("idle", 7u32).unwrap();
            assert_eq!(p_res, expected_reply);
            let p1 = sbox.hvf_smp_exit_stats().unwrap();
            assert_eq!(
                p1.dormant_ap_epochs - p0.dormant_ap_epochs,
                (count - 1) as u64
            );
            assert_eq!(p1.park_vcpu_exits, p0.park_vcpu_exits);
            assert_eq!(p1.signal_msis, p0.signal_msis);
        }
    }

    #[test]
    fn hvf_smp_concurrent_g2h_across_all_vcpus_zero_peer_kicks() {
        let elf = hvf_smp_fixture(&[], &[], &[]);
        for count in [2usize, 4, 8] {
            let arm_barrier = Arc::new(AtomicUsize::new(0));
            let barrier = Arc::new(Barrier::new(count));
            let arm_ref = arm_barrier.clone();
            let bar_ref = barrier.clone();

            let mut sbox = SandboxBuilder::from_bytes(elf.clone())
                .scratch_size(0x20_0000)
                .num_vcpus(count as u32)
                .unwrap()
                .concurrent_host_function("echo", move |v: u32| -> u32 {
                    if arm_ref.load(Ordering::Acquire) == 1 {
                        bar_ref.wait();
                    }
                    v + 10
                })
                .prepare_hvf_smp_reference(None)
                .unwrap();
            sbox.wait_for_park = true;
            sbox.boot(Instant::now() + Duration::from_secs(5)).unwrap();

            let before = sbox.exit_stats();
            arm_barrier.store(1, Ordering::Release);
            let out = sbox
                .call(guest_call("gang"), Instant::now() + Duration::from_secs(5))
                .unwrap();
            assert_eq!(out.into_inner().unwrap().as_slice(), &[Value::UInt(17)]);
            let after = sbox.exit_stats();

            assert_eq!(
                after.virtq_notify_exits - before.virtq_notify_exits,
                count as u64
            );
            // All APs were dormant before `gang`, all `count` concurrent `G2H` calls ran
            // simultaneously across `Barrier::new(count)` on disjoint windows, and all APs
            // re-parked before `finish_runs`, yielding zero `hv_vcpus_exit` kicks!
            assert_eq!(after.kick_eintr_exits - before.kick_eintr_exits, 0);
        }
    }

    #[test]
    fn hvf_smp_host_cow_isolation_eager_fallback_and_sealed_initrd() {
        let bulk_asm = r#"
            .data
            .balign 16384
            .global cow_bulk
            cow_bulk:
                .quad 0x1111222233334444
                .skip 16384 - 8
                .quad 0x5555666677778888
                .skip 16384 - 8
            .text
            .global touch_bulk
            touch_bulk:
                adrp x9, cow_bulk
                add x9, x9, :lo12:cow_bulk
                ldr x10, [x9]
                movz x11, #0x4444
                movk x11, #0x3333, lsl #16
                movk x11, #0x2222, lsl #32
                movk x11, #0x1111, lsl #48
                cmp x10, x11
                b.ne 1f
                movz x12, #0xbeef
                movk x12, #0xdead, lsl #16
                str x12, [x9]
                ret
            1:  brk #0x77
        "#;

        let initrd_len = 20_000usize;
        let mut initrd_bytes = vec![0x5au8; initrd_len];
        initrd_bytes[0] = 3;
        initrd_bytes[initrd_len - 1] = 7;

        for (gpa, ldflags) in [
            (KVM_SMP_INITRD_GPA, &[][..]),
            (KVM_SMP_HIGH_INITRD_GPA, &["-z", "max-page-size=4096"][..]),
        ] {
            let gpa_flag = format!("-DTEST_INITRD_GPA=UINT64_C({gpa:#x})");
            let len_flag = format!("-DTEST_INITRD_LEN=UINT64_C({initrd_len})");
            let elf = hvf_smp_fixture(
                &[("bulk.S", bulk_asm)],
                &[gpa_flag.as_str(), len_flag.as_str()],
                ldflags,
            );

            let parsed_elf = goblin::elf::Elf::parse(&elf).unwrap();
            let load_base = parsed_elf
                .program_headers
                .iter()
                .filter(|p| p.p_type == goblin::elf::program_header::PT_LOAD)
                .map(|p| p.p_vaddr)
                .min()
                .unwrap();
            let cow_sym = parsed_elf
                .syms
                .iter()
                .find(|s| parsed_elf.strtab.get_at(s.st_name) == Some("cow_bulk"))
                .unwrap()
                .st_value;
            let cow_page = ((cow_sym - load_base) as usize) / PAGE_SIZE;

            let sealed = SealedHvfSmpInitrd::new(&initrd_bytes).unwrap();
            assert_eq!(sealed.orig_len(), initrd_len);
            assert!(sealed.padded_len().is_multiple_of(page_size::get()));

            let tmp = tempfile::NamedTempFile::new().unwrap();
            std::fs::write(tmp.path(), &initrd_bytes).unwrap();
            let sealed_from_file = SealedHvfSmpInitrd::from_file(tmp.path()).unwrap();
            assert_eq!(sealed.padded_sha256(), sealed_from_file.padded_sha256());

            let mut sbox_a = SmpSandbox::new(
                elf.clone(),
                cfg_for_vcpus(2),
                echo_registry(),
                Some((gpa, sealed.clone())),
            )
            .unwrap();
            assert!(sbox_a.baseline_file().is_some());
            sbox_a
                .boot(Instant::now() + Duration::from_secs(5))
                .unwrap();
            assert_eq!(sbox_a.read_backing_u64(cow_page), 0xdead_beef);
            assert_eq!(sbox_a.read_backing_u64(cow_page + 4), 0x5555_6666_7777_8888);

            // Sibling sandbox sharing the same `Image` sees clean `0x1111222233334444` template
            // in `touch_bulk` (otherwise `touch_bulk` traps with `brk #0x77`!) and verifies
            // the sealed initrd mapped at `gpa` (`0xFEF0_0000` and `0x1_0000_0000`).
            let mut sbox_b = sbox_a.sibling();
            sbox_b
                .boot(Instant::now() + Duration::from_secs(5))
                .unwrap();
            let step_res = sbox_b
                .call(guest_call("idle"), Instant::now() + Duration::from_secs(5))
                .unwrap();
            assert_eq!(
                step_res.into_inner().unwrap().as_slice(),
                &[Value::UInt(17)]
            );

            // Rebooting `sbox_a` also starts from clean template state.
            sbox_a
                .boot(Instant::now() + Duration::from_secs(5))
                .unwrap();

            // Also verify `Privatization::Eager` fallback and public `build_hvf_smp_with_sealed_initrd`.
            let mut sbox_eager = SmpSandbox::with_privatization(
                elf.clone(),
                cfg_for_vcpus(2),
                Privatization::Eager,
                echo_registry(),
                Some((gpa, sealed_from_file.clone())),
            )
            .unwrap();
            assert!(sbox_eager.baseline_file().is_none());
            sbox_eager
                .boot(Instant::now() + Duration::from_secs(5))
                .unwrap();
            assert_eq!(sbox_eager.read_backing_u64(cow_page), 0xdead_beef);

            drop((sbox_a, sbox_b, sbox_eager));

            let mut pub_sbox = SandboxBuilder::from_bytes(elf)
                .scratch_size(0x20_0000)
                .num_vcpus(2)
                .unwrap()
                .concurrent_host_function("echo", |v: u32| v + 10)
                .build_hvf_smp_with_sealed_initrd(
                    Duration::from_secs(5),
                    Some((gpa, sealed_from_file)),
                )
                .unwrap();
            let v: u32 = pub_sbox.call("idle", 7u32).unwrap();
            assert_eq!(v, 17);
        }
    }

    #[test]
    fn hvf_smp_interrupt_kill_spinning_and_callback_then_reuse_slots() {
        let elf = hvf_smp_fixture(&[], &[], &[]);

        // 1. Kill while all 4 vCPUs are actively spinning inside guest EL1 (`spin`).
        let spin_entered = Arc::new(Barrier::new(2));
        let spin_entered_ref = spin_entered.clone();
        let booted = Arc::new(AtomicUsize::new(0));
        let booted_ref = booted.clone();

        let mut sbox = SandboxBuilder::from_bytes(elf.clone())
            .scratch_size(0x20_0000)
            .num_vcpus(4)
            .unwrap()
            .concurrent_host_function("echo", move |v: u32| -> u32 {
                if booted_ref.load(Ordering::Acquire) == 1 {
                    spin_entered_ref.wait();
                }
                v + 10
            })
            .prepare_hvf_smp_reference(None)
            .unwrap();
        sbox.boot(Instant::now() + Duration::from_secs(5)).unwrap();
        booted.store(1, Ordering::Release);

        let handle = sbox.interrupt_handle();
        let in_run_probes: Vec<_> = (0..4).map(|id| sbox.cpu_in_run(id)).collect();
        let killer = std::thread::spawn(move || {
            spin_entered.wait();
            let wait_until = Instant::now() + Duration::from_secs(2);
            while Instant::now() < wait_until && !in_run_probes.iter().all(|p| p()) {
                std::thread::sleep(Duration::from_millis(2));
            }
            assert!(handle.kill());
        });

        let Err(err) = sbox.call(guest_call("spin"), Instant::now() + Duration::from_secs(10))
        else {
            panic!("expected ExecutionCanceledByHost from spin");
        };
        assert!(
            matches!(err, crate::HyperlightError::ExecutionCanceledByHost()),
            "expected ExecutionCanceledByHost, got {err:?}"
        );
        killer.join().unwrap();
        drop(sbox);

        // 2. Kill while BSP is blocked inside a host callback (`echo`), then verify clean
        // worker teardown and subsequent 8-vCPU HVF sandbox creation in the same process.
        let entered_cb = Arc::new(Barrier::new(2));
        let release_cb = Arc::new(Barrier::new(2));
        let entered_ref = entered_cb.clone();
        let release_ref = release_cb.clone();
        let trap_cb = Arc::new(AtomicUsize::new(0));
        let trap_ref = trap_cb.clone();

        let mut sbox_cb = SandboxBuilder::from_bytes(elf.clone())
            .scratch_size(0x20_0000)
            .num_vcpus(4)
            .unwrap()
            .concurrent_host_function("echo", move |v: u32| -> u32 {
                if trap_ref.load(Ordering::Acquire) == 1 {
                    entered_ref.wait();
                    release_ref.wait();
                }
                v + 10
            })
            .build_hvf_smp(Duration::from_secs(5))
            .unwrap();

        trap_cb.store(1, Ordering::Release);
        let cb_handle = sbox_cb.interrupt_handle();
        let cb_killer = std::thread::spawn(move || {
            entered_cb.wait();
            assert!(cb_handle.kill());
            release_cb.wait();
        });

        let cb_err = sbox_cb.call::<u32>("idle", 7u32).unwrap_err();
        assert!(
            matches!(cb_err, crate::HyperlightError::ExecutionCanceledByHost()),
            "expected ExecutionCanceledByHost, got {cb_err:?}"
        );
        cb_killer.join().unwrap();
        drop(sbox_cb);

        // 3. Create and run a fresh 8-vCPU HVF SMP sandbox in the same process.
        let mut sbox_after = SandboxBuilder::from_bytes(elf)
            .scratch_size(0x20_0000)
            .num_vcpus(8)
            .unwrap()
            .concurrent_host_function("echo", |v: u32| v + 10)
            .build_hvf_smp(Duration::from_secs(5))
            .unwrap();
        let ok_val: u32 = sbox_after.call("step", 7u32).unwrap();
        assert_eq!(ok_val, 17);
    }
}
