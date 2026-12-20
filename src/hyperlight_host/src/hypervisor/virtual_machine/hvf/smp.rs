// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The Hyperlight Authors.

//! Multi-vCPU Apple Silicon Hypervisor.framework (`HVF`) partition, kick routing,
//! and owner-thread lifecycle management.

mod boot;
mod image;

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::time::{Duration, Instant};

pub(crate) use boot::SmpSandbox;
pub use image::SealedHvfSmpInitrd;

use super::{
    CpuReservation, MemorySpace, TimeoutableError, bindings, ensure_hv_vm_created, reserve_cpus,
};
use crate::hypervisor::epoch::{Epoch, EpochKicker, IpiPacer};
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
    pending_kicks: AtomicU8,
    non_kill_fenced: AtomicBool,
    tombstoned: AtomicBool,
}

impl HvfKicks {
    fn new() -> Self {
        Self {
            targets: std::array::from_fn(|_| AtomicU64::new(NO_TARGET)),
            pending_kicks: AtomicU8::new(0),
            non_kill_fenced: AtomicBool::new(false),
            tombstoned: AtomicBool::new(false),
        }
    }

    pub(super) fn reset_for_epoch(&self) {
        self.pending_kicks.store(0, Ordering::Release);
        self.non_kill_fenced.store(false, Ordering::Release);
    }

    pub(super) fn consume_kick(&self, id: usize) -> bool {
        id < 8 && (self.pending_kicks.fetch_and(!(1 << id), Ordering::AcqRel) & (1 << id)) != 0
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
        let mut sent_mask = 0u8;
        for id in 0..8usize {
            if mask & (1 << id) == 0 {
                continue;
            }
            let raw = self.targets[id].load(Ordering::SeqCst);
            if raw != NO_TARGET {
                ids[n] = bindings::hv_vcpu_t(raw);
                sent_mask |= 1 << id;
                n += 1;
            }
        }
        if n != 0 {
            self.pending_kicks.fetch_or(sent_mask, Ordering::Release);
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
            self.pending_kicks.fetch_or(1 << id, Ordering::Release);
            let mut hv_id = bindings::hv_vcpu_t(raw);
            // SAFETY: `hv_id` belongs to this partition's live resident owner thread.
            unsafe { bindings::hv_vcpus_exit(&raw mut hv_id, 1) }
                .is_success()
                .map_err(|e| new_error!("hv_vcpus_exit({id}) failed: {e}"))?;
        }
        Ok(())
    }
    pub(super) fn has_active_target(&self, id: usize) -> bool {
        id < 8 && self.targets[id].load(Ordering::SeqCst) != NO_TARGET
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
        self.has_active_target(id)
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
    pub(super) backing: image::Backing,
    pub(super) scratch: HostSharedMemory,
    pub(super) kicks: Arc<HvfKicks>,
    pub(super) epoch: Arc<Epoch>,
    pub(super) ipi_pacers: Arc<[parking_lot::Mutex<IpiPacer>]>,
    _cpu_reservation: CpuReservation,
}

impl Partition {
    #[cfg(crashdump)]
    pub(super) fn into_crash_backings(self) -> (image::Backing, HostSharedMemory) {
        let Self {
            space,
            backing,
            scratch,
            _cpu_reservation,
            ..
        } = self;
        drop(space);
        drop(_cpu_reservation);
        (backing, scratch)
    }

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
        let epoch = Arc::new(Epoch::new(count, &scratch)?);
        Ok(Self {
            count,
            space,
            backing,
            scratch,
            kicks: Arc::new(HvfKicks::new()),
            epoch,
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
            // All APs were dormant before `gang`: `0xf3` unparked all `count - 1` APs via
            // `try_wake_parked_only` without asserting `vIRQ` (`0` `hvc #0x484d` EOI exits),
            // all `count` concurrent `G2H` calls ran simultaneously across `Barrier::new(count)`,
            // and all APs re-parked before `finish_runs` (`0` kicks):
            // BSP (`SendIpi` + `Wait` + `Halt` = 3) + APs (`(count - 1) * (Wait + ParkVcpu)`).
            assert_eq!(after.kick_eintr_exits - before.kick_eintr_exits, 0);
            assert_eq!(after.signal_msis - before.signal_msis, 0);
            assert_eq!(
                after.coalesced_ipis - before.coalesced_ipis,
                (count - 1) as u64
            );
            assert_eq!(after.vm_exits - before.vm_exits, 2 * count as u64 + 1);
        }
    }

    #[test]
    fn hvf_smp_bsp_park_wake_and_synchronized_vtimer_across_2_4_8_vcpus() {
        let dir = tempfile::tempdir().unwrap();
        let asm_src = r#"
            .section .note.hyperlight-features,"a",%note
            .balign 4
            .long 11, 16, 2
            .asciz "Hyperlight"
            .balign 4
            .quad 1
            .long 8, 0

            .text
            .global _start, ap_entry, ap_resume, dispatch, bsp_halt_init
            _start:
                adrp x9, bsp_stack_top
                add x9, x9, :lo12:bsp_stack_top
                mov sp, x9
                adrp x10, el1_vectors
                add x10, x10, :lo12:el1_vectors
                msr vbar_el1, x10
                isb
                bl c_bsp_boot
                brk #1

            ap_entry:
                adrp x10, el1_vectors
                add x10, x10, :lo12:el1_vectors
                msr vbar_el1, x10
                isb
                bl c_ap_boot
                brk #2

            ap_resume:
                movz x9, #0xe380
                movk x9, #0xffff, lsl #16
                movk x9, #0xffff, lsl #32
                mov w10, #0
                str w10, [x9]
                brk #3

            dispatch:
                mov x0, #0
                movz x9, #0xe360
                movk x9, #0xffff, lsl #16
                movk x9, #0xffff, lsl #32
                str w0, [x9]
                brk #4

            bsp_halt_init:
                mov sp, x1
                mov x19, x2
                mov x20, x3
                movz x9, #0xe360
                movk x9, #0xffff, lsl #16
                movk x9, #0xffff, lsl #32
                str w0, [x9]
                brk #5

            .balign 2048
            el1_vectors:
                .rept 5
                brk #0x10
                .balign 128
                .endr
                b on_irq
                .balign 128
                .rept 10
                brk #0x11
                .balign 128
                .endr

            on_irq:
                sub sp, sp, #32
                stp x0, x30, [sp]
                bl c_unexpected_irq
                ldp x0, x30, [sp]
                add sp, sp, #32
                hvc #0x484d
                eret

            .bss
            .balign 16
            .global stacks, bsp_stack_top
            stacks:
                .skip 8 * 4096
                .skip 4096
            bsp_stack_top:
        "#;

        let c_src = r#"
            #include <stdint.h>

            #define META_TOP_END UINT64_C(0x0000ffffffffe000)
            #define SCRATCH_OFFSET UINT64_C(0x0000fff000002000)
            #define IO_PAGE_BASE UINT64_C(0x0000ffffffffe000)

            extern void ap_entry(void);
            extern void ap_resume(void);
            extern void dispatch(void);
            extern void bsp_halt_init(uint64_t entry, uint64_t sp, uint64_t c, uint64_t irqs)
                __attribute__((noreturn));
            extern unsigned char stacks[];
            extern unsigned char bsp_stack_top[];

            static volatile uint64_t bsp_cnt0;
            static volatile uint32_t ap_checked;
            static volatile uint32_t unexpected_irqs;
            static uint64_t percpu_slots[8];

            static inline void io_out(unsigned port, uint32_t val) {
                uint64_t addr = IO_PAGE_BASE + (uint64_t)port * 8;
                __asm__ volatile ("str %w0, [%1]" :: "r"(val), "r"(addr) : "memory");
            }

            static uint64_t meta(unsigned offset) {
                return *(const uint64_t *)(META_TOP_END - offset);
            }

            static uint64_t align_up(uint64_t n, unsigned a) {
                return (n + a - 1) & -(uint64_t)a;
            }

            static uint64_t arena(void) {
                return meta(0x38) + SCRATCH_OFFSET;
            }

            static uint64_t ring_stride(unsigned offset) {
                return align_up(16 * meta(offset) + 8, 16);
            }

            static uint64_t start_offset(void) {
                return align_up(meta(0x70) * ring_stride(0x40) + ring_stride(0x58), 64);
            }

            static uintptr_t start_block(unsigned id) {
                return arena() + start_offset() + 64 * id;
            }

            static volatile uint64_t *ipi_ctl_ptr(unsigned id) {
                return (volatile uint64_t *)(start_block(0) + 64 * meta(0x70) + 64 * (uint64_t)id);
            }

            static inline uint64_t read_cntvct(void) {
                uint64_t v;
                __asm__ volatile ("isb\n\tmrs %0, cntvct_el0" : "=r"(v));
                return v;
            }

            void c_unexpected_irq(void) {
                __atomic_fetch_add(&unexpected_irqs, 1, __ATOMIC_ACQ_REL);
            }

            void c_ap_boot(uint64_t id) {
                uint64_t base = __atomic_load_n(&bsp_cnt0, __ATOMIC_ACQUIRE);
                uint64_t now = read_cntvct();
                if (now < base)
                    __builtin_trap();
                unsigned n = (unsigned)meta(0x70);
                if (__atomic_add_fetch(&ap_checked, 1, __ATOMIC_ACQ_REL) == n - 1) {
                    /* Wake parked BSP 0 via WAKE_VECTOR (0xf3). */
                    io_out(111, (0xf3u << 16) | 0u);
                }
                ipi_ctl_ptr((unsigned)id)[2] = 0;
                io_out(112, 0);
                __builtin_trap();
            }

            void c_bsp_boot(void) {
                unsigned n = (unsigned)meta(0x70);
                __atomic_store_n(&bsp_cnt0, read_cntvct(), __ATOMIC_RELEASE);
                ipi_ctl_ptr(0)[2] = 0;

                for (unsigned id = 1; id < n; ++id) {
                    volatile uint64_t *blk = (volatile uint64_t *)start_block(id);
                    blk[0] = (uint64_t)(uintptr_t)ap_entry;
                    blk[1] = (uint64_t)(uintptr_t)ap_resume;
                    blk[2] = (uint64_t)(uintptr_t)(stacks + (uintptr_t)id * 4096);
                    blk[3] = (uint64_t)(uintptr_t)&percpu_slots[id];
                    blk[4] = 0;
                    io_out(110, id);
                }

                /* Unmask IRQs and park BSP 0 via ParkVcpu(112); resume in place on 0xf3! */
                __asm__ volatile ("msr daifclr, #2\n\tisb" ::: "memory");
                while (__atomic_load_n(&ap_checked, __ATOMIC_ACQUIRE) != n - 1) {
                    io_out(112, 0);
                }
                __asm__ volatile ("nop\n\tmsr daifset, #2\n\tisb" ::: "memory");

                if (read_cntvct() < __atomic_load_n(&bsp_cnt0, __ATOMIC_ACQUIRE))
                    __builtin_trap();

                /* Mark mailbox InitDone (1). */
                uint64_t ring = arena() + ring_stride(0x40);
                *(volatile uint64_t *)align_up(ring + 16 * meta(0x58) + 8, 8) = 1;

                bsp_halt_init(
                    (uint64_t)(uintptr_t)dispatch,
                    (uint64_t)(uintptr_t)bsp_stack_top,
                    0x5afe0000ULL + n,
                    __atomic_load_n(&unexpected_irqs, __ATOMIC_ACQUIRE)
                );
            }
        "#;

        let asm_path = dir.path().join("boot.S");
        let c_path = dir.path().join("main.c");
        std::fs::write(&asm_path, asm_src).unwrap();
        std::fs::write(&c_path, c_src).unwrap();
        let flags = [
            "-c",
            "--target=aarch64-unknown-linux-none",
            "-march=armv8.4-a",
            "-mno-outline-atomics",
            "-O2",
            "-ffreestanding",
            "-fno-stack-protector",
            "-fno-pie",
        ];
        for (i, src) in [&asm_path, &c_path].into_iter().enumerate() {
            let st = std::process::Command::new("clang")
                .current_dir(dir.path())
                .args(flags)
                .arg(src)
                .arg("-o")
                .arg(dir.path().join(format!("o{i}.o")))
                .status()
                .unwrap();
            assert!(st.success());
        }
        let elf_path = dir.path().join("bsp_park.elf");
        let link = std::process::Command::new("ld.lld")
            .current_dir(dir.path())
            .args([
                "--nostdlib",
                "--no-dynamic-linker",
                "-static",
                "--entry=_start",
                "--image-base=0x1000000",
                "--build-id=none",
                "-z",
                "max-page-size=16384",
                "-z",
                "separate-code",
                "o0.o",
                "o1.o",
                "-o",
            ])
            .arg(&elf_path)
            .status()
            .unwrap();
        assert!(link.success());
        let elf = std::fs::read(&elf_path).unwrap();

        for count in [2usize, 4, 8] {
            let mut sbox = SandboxBuilder::from_bytes(elf.clone())
                .scratch_size(0x20_0000)
                .num_vcpus(count as u32)
                .unwrap()
                .prepare_hvf_smp_reference(None)
                .unwrap();
            sbox.wait_for_park = true;
            let regs = sbox.boot(Instant::now() + Duration::from_secs(5)).unwrap();
            assert_eq!(regs.x[19], 0x5afe_0000 + count as u64);
            assert_eq!(
                regs.x[20], 0,
                "waking parked BSP on 0xf3 must not assert sticky vIRQ"
            );
            let stats = sbox.exit_stats();
            assert_eq!(stats.start_vcpu_exits, (count - 1) as u64);
            assert_eq!(stats.send_ipi_exits, 1);
            assert_eq!(stats.halt_exits, 1);
            assert!(stats.park_vcpu_exits >= count as u64);
            assert_eq!(stats.signal_msis, 0);
            assert_eq!(stats.coalesced_ipis, 1);
            // Zero `hvc #0x484d` EOI exits: total exits equal explicit port/halt exits only.
            assert_eq!(
                stats.vm_exits,
                stats.start_vcpu_exits
                    + stats.park_vcpu_exits
                    + stats.send_ipi_exits
                    + stats.halt_exits
            );
        }

        // Verify `MultiUseSandbox::smp_wake_handle().signal_pv_irq(0, 0xf4)` end-to-end on
        // Apple Silicon HVF: inactive (`Ok(false)`) before and after `call`, and delivers
        // `ASYNC_COMPLETE_VECTOR` (`0xf4`) to wake parked BSP 0 during `call`.
        let dir2 = tempfile::tempdir().unwrap();
        let mut reply_buf = Vec::new();
        {
            let mut mux = Mux::new(Side::Host, DEFAULT_WINDOW);
            let result = FunctionCallResult::new(Ok(smallvec![Value::UInt(0xf4)]));
            let pending = PendingMessage::new_result(result, 1, &mut mux).unwrap();
            let msg = pending.encode(&mut reply_buf).unwrap();
            std::fs::write(
                dir2.path().join("reply_f4.bin"),
                msg.chunks().flatten().copied().collect::<Vec<_>>(),
            )
            .unwrap();
            drop(msg);
            pending.settle(Ok(())).unwrap();
        }
        let asm2 = r#"
            .section .note.hyperlight-features,"a",%note
            .balign 4
            .long 11, 16, 2
            .asciz "Hyperlight"
            .balign 4
            .quad 1
            .long 8, 0

            .text
            .global _start, dispatch, bsp_halt_init, bsp_halt_call
            _start:
                adrp x9, bsp_stack_top
                add x9, x9, :lo12:bsp_stack_top
                mov sp, x9
                adrp x10, el1_vectors
                add x10, x10, :lo12:el1_vectors
                msr vbar_el1, x10
                isb
                bl c_bsp_boot
                brk #1

            dispatch:
                adrp x10, el1_vectors
                add x10, x10, :lo12:el1_vectors
                msr vbar_el1, x10
                isb
                bl c_bsp_call
                brk #2

            bsp_halt_init:
                mov sp, x1
                movz x9, #0xe360
                movk x9, #0xffff, lsl #16
                movk x9, #0xffff, lsl #32
                str w0, [x9]
                brk #3

            bsp_halt_call:
                mov x0, #0
                movz x9, #0xe360
                movk x9, #0xffff, lsl #16
                movk x9, #0xffff, lsl #32
                str w0, [x9]
                brk #4

            .balign 2048
            el1_vectors:
                .rept 5
                brk #0x10
                .balign 128
                .endr
                b on_irq
                .balign 128
                .rept 10
                brk #0x11
                .balign 128
                .endr

            on_irq:
                sub sp, sp, #176
                stp x0, x1, [sp, #0]
                stp x2, x3, [sp, #16]
                stp x4, x5, [sp, #32]
                stp x6, x7, [sp, #48]
                stp x8, x9, [sp, #64]
                stp x10, x11, [sp, #80]
                stp x12, x13, [sp, #96]
                stp x14, x15, [sp, #112]
                stp x16, x17, [sp, #128]
                stp x18, x29, [sp, #144]
                str x30, [sp, #160]
                bl c_on_f4_irq
                ldr x30, [sp, #160]
                ldp x18, x29, [sp, #144]
                ldp x16, x17, [sp, #128]
                ldp x14, x15, [sp, #112]
                ldp x12, x13, [sp, #96]
                ldp x10, x11, [sp, #80]
                ldp x8, x9, [sp, #64]
                ldp x6, x7, [sp, #48]
                ldp x4, x5, [sp, #32]
                ldp x2, x3, [sp, #16]
                ldp x0, x1, [sp, #0]
                add sp, sp, #176
                hvc #0x484d
                eret

            .section .rodata
            .global reply_f4, reply_f4_len
            reply_f4: .incbin "reply_f4.bin"
            reply_f4_end:
            .balign 4
            reply_f4_len: .long reply_f4_end - reply_f4

            .bss
            .balign 16
            .global bsp_stack_top
            .skip 8192
            bsp_stack_top:
        "#;
        let c2 = r#"
            #include <stdint.h>

            #define META_TOP_END UINT64_C(0x0000ffffffffe000)
            #define SCRATCH_OFFSET UINT64_C(0x0000fff000002000)
            #define IO_PAGE_BASE UINT64_C(0x0000ffffffffe000)

            extern const unsigned char reply_f4[];
            extern const uint32_t reply_f4_len;
            extern void dispatch(void);
            extern void bsp_halt_init(uint64_t entry, uint64_t sp) __attribute__((noreturn));
            extern void bsp_halt_call(void) __attribute__((noreturn));
            extern unsigned char bsp_stack_top[];

            struct desc { uint64_t addr; uint32_t len; uint16_t id, flags; };
            static volatile uint32_t f4_seen;

            static inline void io_out(unsigned port, uint32_t val) {
                uint64_t addr = IO_PAGE_BASE + (uint64_t)port * 8;
                __asm__ volatile ("str %w0, [%1]" :: "r"(val), "r"(addr) : "memory");
            }
            static uint64_t meta(unsigned offset) {
                return *(const uint64_t *)(META_TOP_END - offset);
            }
            static uint64_t align_up(uint64_t n, unsigned a) {
                return (n + a - 1) & -(uint64_t)a;
            }
            static uint64_t arena(void) { return meta(0x38) + SCRATCH_OFFSET; }
            static uint64_t ring_stride(unsigned offset) { return align_up(16 * meta(offset) + 8, 16); }
            static uint64_t start_offset(void) {
                return align_up(meta(0x70) * ring_stride(0x40) + ring_stride(0x58), 64);
            }
            static volatile uint64_t *ipi_ctl_ptr(unsigned id) {
                return (volatile uint64_t *)(arena() + start_offset() + 64 * meta(0x70) + 64 * (uint64_t)id);
            }

            void c_on_f4_irq(void) {
                volatile uint64_t *ctl = ipi_ctl_ptr(0);
                uint64_t w3 = __atomic_exchange_n(&ctl[5], 0, __ATOMIC_ACQ_REL);
                if (w3 & (UINT64_C(1) << (0xf4 - 224)))
                    __atomic_store_n(&f4_seen, 1, __ATOMIC_RELEASE);
            }

            void c_bsp_boot(void) {
                uint64_t ring = arena() + ring_stride(0x40);
                volatile struct desc *q = (volatile struct desc *)ring;
                uint64_t pool = arena() + align_up(start_offset() + 128 * meta(0x70), 4096) + meta(0x48) * 4096;
                q[0].addr = pool;
                q[0].len = meta(0x68);
                q[0].id = 0;
                __atomic_store_n(&q[0].flags, 0x82, __ATOMIC_RELEASE);
                *(volatile uint64_t *)align_up(ring + 16 * meta(0x58) + 8, 8) = 1;
                bsp_halt_init((uint64_t)(uintptr_t)dispatch, (uint64_t)(uintptr_t)bsp_stack_top);
            }

            void c_bsp_call(void) {
                uint64_t pool = arena() + align_up(start_offset() + 128 * meta(0x70), 4096);
                const volatile unsigned char *in = (const volatile unsigned char *)(pool + meta(0x48) * 4096);
                uint32_t cid = *(const volatile uint32_t *)(in + 4);

                ipi_ctl_ptr(0)[2] = 0;
                __asm__ volatile ("msr daifclr, #2\n\tisb" ::: "memory");
                while (!__atomic_load_n(&f4_seen, __ATOMIC_ACQUIRE)) {
                    io_out(112, 0);
                }
                __asm__ volatile ("msr daifset, #2\n\tisb" ::: "memory");

                volatile struct desc *q = (volatile struct desc *)arena();
                volatile unsigned char *out = (volatile unsigned char *)pool;
                for (unsigned j = 0; j < reply_f4_len; ++j)
                    out[j] = reply_f4[j];
                *(volatile uint32_t *)(out + 4) = cid;
                q[0].addr = pool;
                q[0].len = reply_f4_len;
                q[0].id = 0;
                __atomic_store_n(&q[0].flags, 0x80, __ATOMIC_RELEASE);
                bsp_halt_call();
            }
        "#;
        let asm2_path = dir2.path().join("boot2.S");
        let c2_path = dir2.path().join("main2.c");
        std::fs::write(&asm2_path, asm2).unwrap();
        std::fs::write(&c2_path, c2).unwrap();
        for (i, src) in [&asm2_path, &c2_path].into_iter().enumerate() {
            let st = std::process::Command::new("clang")
                .current_dir(dir2.path())
                .args(flags)
                .arg(src)
                .arg("-o")
                .arg(dir2.path().join(format!("o{i}.o")))
                .status()
                .unwrap();
            assert!(st.success());
        }
        let elf2_path = dir2.path().join("wake_f4.elf");
        let link2 = std::process::Command::new("ld.lld")
            .current_dir(dir2.path())
            .args([
                "--nostdlib",
                "--no-dynamic-linker",
                "-static",
                "--entry=_start",
                "--image-base=0x1000000",
                "--build-id=none",
                "-z",
                "max-page-size=16384",
                "-z",
                "separate-code",
                "o0.o",
                "o1.o",
                "-o",
            ])
            .arg(&elf2_path)
            .status()
            .unwrap();
        assert!(link2.success());
        let elf2 = std::fs::read(&elf2_path).unwrap();

        #[allow(deprecated)]
        let mut sbox2: crate::MultiUseSandbox = SandboxBuilder::from_bytes(elf2)
            .scratch_size(0x20_0000)
            .num_vcpus(2)
            .unwrap()
            .build_hvf_smp(Duration::from_secs(5))
            .unwrap();
        let wake_handle = sbox2.smp_wake_handle();
        let scratch_handle = sbox2.user_scratch_handle();
        let (scratch_base_gpa, user_scratch_limit) = sbox2.user_scratch_gpa_bounds();
        assert!(scratch_base_gpa > 0 && user_scratch_limit >= 0x4000);
        assert_eq!(
            scratch_handle.gpa_bounds(),
            Some((scratch_base_gpa, user_scratch_limit))
        );
        let probe_off = user_scratch_limit - 64;
        sbox2
            .with_stopped_user_scratch(probe_off, 64, |mem, off| {
                mem.write::<u32>(off, 0x4853_5247)?;
                assert!(mem.read::<u8>(user_scratch_limit).is_err());
                Ok(())
            })
            .unwrap();
        assert!(
            sbox2
                .with_stopped_user_scratch(user_scratch_limit - 4, 8, |_, _| Ok(()))
                .is_err()
        );
        assert_eq!(
            scratch_handle
                .with_user_scratch(probe_off, 4, |mem, off| Ok(mem.read::<u32>(off)?))
                .unwrap(),
            Some(0x4853_5247)
        );
        assert!(!wake_handle.signal_pv_irq(0, 0xf4).unwrap());
        let wake_thread = {
            let wh = wake_handle.clone();
            let sh = scratch_handle.clone();
            std::thread::spawn(move || {
                let deadline = Instant::now() + Duration::from_secs(5);
                while Instant::now() < deadline {
                    if let Some(magic) = sh
                        .with_user_scratch(probe_off, 8, |mem, off| {
                            let m = mem.read::<u32>(off)?;
                            mem.store_atomic::<std::sync::atomic::AtomicU32>(
                                off + 4,
                                0xfeed_00f4,
                                Ordering::SeqCst,
                            )?;
                            Ok(m)
                        })
                        .unwrap()
                    {
                        assert_eq!(magic, 0x4853_5247);
                    }
                    if wh.signal_pv_irq(0, 0xf4).unwrap() {
                        return;
                    }
                    std::thread::sleep(Duration::from_millis(1));
                }
                panic!("SmpWakeHandle::signal_pv_irq never observed active SMP epoch");
            })
        };
        let got: u32 = sbox2.call("wait_async", 7u32).unwrap();
        wake_thread.join().unwrap();
        assert_eq!(got, 0xf4);
        assert!(!wake_handle.signal_pv_irq(0, 0xf4).unwrap());
        // Stopped post-`Halt` access remains available for TX drain until `Drop`.
        assert_eq!(
            scratch_handle
                .with_user_scratch(probe_off + 4, 4, |mem, off| Ok(mem.read::<u32>(off)?))
                .unwrap(),
            Some(0xfeed_00f4)
        );
        drop(sbox2);
        assert_eq!(scratch_handle.gpa_bounds(), None);
        assert!(
            scratch_handle
                .with_user_scratch(probe_off, 4, |_, _| Ok(()))
                .unwrap()
                .is_none()
        );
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

        // 3. Live `DeadlineWatchdog` timeout (`cancel_runs` while `finishing == false`
        // with AP 1 parked and spinning peers) surfaces `"timed out"` and frees all slots.
        let mut sbox_timeout = SandboxBuilder::from_bytes(elf.clone())
            .scratch_size(0x20_0000)
            .num_vcpus(4)
            .unwrap()
            .concurrent_host_function("echo", |v: u32| v + 10)
            .prepare_hvf_smp_reference(None)
            .unwrap();
        sbox_timeout
            .boot(Instant::now() + Duration::from_secs(5))
            .unwrap();
        let Err(timeout_err) = sbox_timeout.call(
            guest_call("spin"),
            Instant::now() + Duration::from_millis(25),
        ) else {
            panic!("expected timeout error from spin");
        };
        assert!(
            timeout_err.to_string().contains("timed out"),
            "expected timeout error, got {timeout_err:?}"
        );
        drop(sbox_timeout);

        // 4. Create and run a fresh 8-vCPU HVF SMP sandbox in the same process.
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

    #[cfg(any(crashdump, gdb))]
    fn elf_symbol_addr(elf_bytes: &[u8], name: &str) -> u64 {
        let parsed = goblin::elf::Elf::parse(elf_bytes).unwrap();
        parsed
            .syms
            .iter()
            .find_map(|sym| {
                (parsed.strtab.get_at(sym.st_name) == Some(name)).then_some(sym.st_value)
            })
            .unwrap_or_else(|| panic!("symbol `{name}` missing from test ELF"))
    }

    #[cfg(crashdump)]
    type ParsedCoreDump = (Vec<u8>, Vec<(u32, [u64; 34])>, Vec<Vec<u8>>, Option<u64>);

    #[cfg(crashdump)]
    fn parse_aarch64_core_in_dir(dir: &std::path::Path) -> ParsedCoreDump {
        let mut core_files: Vec<_> = std::fs::read_dir(dir)
            .unwrap()
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| {
                p.file_name()
                    .and_then(|s| s.to_str())
                    .is_some_and(|n| n.starts_with("hl_core_") && n.ends_with(".elf"))
            })
            .collect();
        assert_eq!(
            core_files.len(),
            1,
            "expected exactly 1 hl_core_*.elf in {}, got {core_files:?}",
            dir.display()
        );
        let bytes = std::fs::read(core_files.pop().unwrap()).unwrap();
        let elf = goblin::elf::Elf::parse(&bytes).unwrap();
        assert_eq!(elf.header.e_type, goblin::elf::header::ET_CORE);
        assert_eq!(elf.header.e_machine, goblin::elf::header::EM_AARCH64);

        let mut prstatus = Vec::new();
        let mut fpregs = Vec::new();
        let mut auxv_entry = None;

        for note in elf.iter_note_headers(&bytes).unwrap() {
            let note = note.unwrap();
            match (note.name, note.n_type) {
                ("CORE", 1) => {
                    assert_eq!(note.desc.len(), 392);
                    let pid = u32::from_le_bytes(note.desc[32..36].try_into().unwrap());
                    let mut regs = [0u64; 34];
                    for (i, slot) in regs.iter_mut().enumerate() {
                        let off = 112 + i * 8;
                        *slot = u64::from_le_bytes(note.desc[off..off + 8].try_into().unwrap());
                    }
                    prstatus.push((pid, regs));
                }
                ("CORE", 2) => {
                    assert_eq!(note.desc.len(), 528);
                    fpregs.push(note.desc.to_vec());
                }
                ("CORE", 6) => {
                    for chunk in note.desc.as_chunks::<16>().0 {
                        let k = u64::from_le_bytes(chunk[..8].try_into().unwrap());
                        let v = u64::from_le_bytes(chunk[8..].try_into().unwrap());
                        if k == 9 {
                            auxv_entry = Some(v);
                        }
                    }
                }
                _ => {}
            }
        }
        (bytes, prstatus, fpregs, auxv_entry)
    }

    #[cfg(crashdump)]
    fn read_core_pt_load(bytes: &[u8], vaddr: u64, len: usize) -> Option<Vec<u8>> {
        let elf = goblin::elf::Elf::parse(bytes).unwrap();
        let end = vaddr.checked_add(len as u64)?;
        let ph = elf.program_headers.iter().find(|ph| {
            ph.p_type == goblin::elf::program_header::PT_LOAD
                && ph.p_vaddr <= vaddr
                && end <= ph.p_vaddr + ph.p_filesz
        })?;
        let off = usize::try_from(ph.p_offset + (vaddr - ph.p_vaddr)).ok()?;
        Some(bytes[off..off + len].to_vec())
    }

    #[cfg(crashdump)]
    #[test]
    fn hvf_crashdump_1_2_4_vcpus_explicit_and_post_fault() {
        use std::collections::HashSet;

        // 1. 1-vCPU Apple Silicon HVF explicit crashdump.
        let dir1 = tempfile::tempdir().unwrap();
        let mut sbox1 = SandboxBuilder::from_file(hyperlight_testing::simple_guest_as_pathbuf())
            .guest_core_dump(true)
            .build()
            .unwrap();
        let echoed: String = sbox1.call("Echo", "crashdump-1vcpu".to_string()).unwrap();
        assert_eq!(echoed, "crashdump-1vcpu");
        sbox1.generate_crashdump_to_dir(dir1.path()).unwrap();
        let (core1, pr1, fp1, entry1) = parse_aarch64_core_in_dir(dir1.path());
        assert_eq!(pr1.len(), 1);
        assert_eq!(fp1.len(), 1);
        assert_eq!(pr1[0].0, 1);
        let sp1 = pr1[0].1[31];
        let pc1 = pr1[0].1[32];
        assert_ne!(sp1, 0);
        assert_ne!(pc1, 0);
        assert!(entry1.is_some_and(|e| e != 0));
        assert!(
            read_core_pt_load(&core1, sp1 - 32, 32).is_some(),
            "1-vCPU stack {sp1:#x} missing from PT_LOAD"
        );
        drop(sbox1);

        // 2. Multi-vCPU (2 and 4 vCPUs) Apple Silicon HVF explicit crashdumps.
        let elf = hvf_smp_fixture(&[], &[], &[]);
        let sym_start = elf_symbol_addr(&elf, "_start");
        let sym_ap_resume = elf_symbol_addr(&elf, "_hyperlight_ap_resume");

        for count in [2usize, 4] {
            let dir = tempfile::tempdir().unwrap();
            let mut sbox = SandboxBuilder::from_bytes(elf.clone())
                .scratch_size(0x20_0000)
                .num_vcpus(count as u32)
                .unwrap()
                .guest_core_dump(true)
                .concurrent_host_function("echo", |v: u32| v + 10)
                .build_hvf_smp(Duration::from_secs(5))
                .unwrap();
            let res: u32 = sbox.call("gang", 7u32).unwrap();
            assert_eq!(res, 17);

            sbox.generate_crashdump_to_dir(dir.path()).unwrap();
            let (core, pr, fp, entry) = parse_aarch64_core_in_dir(dir.path());
            assert_eq!(pr.len(), count);
            assert_eq!(fp.len(), count);
            assert_eq!(entry, Some(sym_start));

            let mut seen_sps = HashSet::new();
            for (idx, (pid, regs)) in pr.iter().enumerate() {
                assert_eq!(*pid, (idx + 1) as u32);
                let sp = regs[31];
                let pc = regs[32];
                assert_ne!(sp, 0);
                assert_ne!(pc, 0);
                assert!(seen_sps.insert(sp), "duplicate SP {sp:#x} across vCPUs");
                assert!(
                    read_core_pt_load(&core, sp - 64, 64).is_some(),
                    "vCPU {idx} stack {sp:#x} missing from PT_LOAD"
                );
                if idx > 0 {
                    assert_eq!(regs[0], idx as u64);
                    assert_eq!(pc, sym_ap_resume);
                }
            }
        }

        // 3. Automatic + retained post-fault (`__builtin_trap()` / `brk #1` -> `on_sync_el1h`)
        // crashdump on 2-vCPU HVF SMP.
        let sym_dispatch = elf_symbol_addr(&elf, "c_bsp_dispatch");
        let tmp_dir = std::env::temp_dir();
        let pre_existing: HashSet<_> = std::fs::read_dir(&tmp_dir)
            .unwrap()
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| {
                p.file_name()
                    .and_then(|s| s.to_str())
                    .is_some_and(|n| n.starts_with("hl_core_") && n.ends_with(".elf"))
            })
            .collect();

        let crash_dir = tempfile::tempdir().unwrap();
        let mut crash_sbox = SandboxBuilder::from_bytes(elf)
            .scratch_size(0x20_0000)
            .num_vcpus(2)
            .unwrap()
            .guest_core_dump(true)
            .concurrent_host_function("echo", |v: u32| v + 10)
            .build_hvf_smp(Duration::from_secs(5))
            .unwrap();
        assert!(crash_sbox.call::<u32>("boom", 7u32).is_err());

        // Verify automatic crashdump wrote a valid 2-thread `hl_core_*.elf` to `temp_dir()`,
        // then remove it so `$TMPDIR` stays clean.
        let auto_files: Vec<_> = std::fs::read_dir(&tmp_dir)
            .unwrap()
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| {
                p.file_name()
                    .and_then(|s| s.to_str())
                    .is_some_and(|n| n.starts_with("hl_core_") && n.ends_with(".elf"))
                    && !pre_existing.contains(p)
            })
            .collect();
        assert_eq!(auto_files.len(), 1, "expected 1 auto crashdump in temp_dir");
        let auto_bytes = std::fs::read(&auto_files[0]).unwrap();
        let _ = std::fs::remove_file(&auto_files[0]);
        let auto_elf = goblin::elf::Elf::parse(&auto_bytes).unwrap();
        assert_eq!(auto_elf.header.e_type, goblin::elf::header::ET_CORE);
        assert_eq!(auto_elf.header.e_machine, goblin::elf::header::EM_AARCH64);

        crash_sbox
            .generate_crashdump_to_dir(crash_dir.path())
            .unwrap();
        let (crash_core, crash_pr, crash_fp, crash_entry) =
            parse_aarch64_core_in_dir(crash_dir.path());
        assert_eq!(crash_pr.len(), 2);
        assert_eq!(crash_fp.len(), 2);
        assert_eq!(crash_entry, Some(sym_start));
        assert_eq!(crash_pr[0].0, 1);
        assert_eq!(crash_pr[1].0, 2);
        let fault_pc = crash_pr[0].1[32];
        let saved_elr = crash_pr[0].1[23];
        assert!(
            (sym_start..sym_dispatch + 0x1000).contains(&fault_pc),
            "expected BSP fault PC inside guest text ({sym_start:#x}..{:#x}), got {fault_pc:#x}",
            sym_dispatch + 0x1000
        );
        assert!(
            (sym_dispatch..sym_dispatch + 0x400).contains(&saved_elr),
            "expected saved ELR_EL1 (x23) inside c_bsp_dispatch ({sym_dispatch:#x}), got {saved_elr:#x}"
        );
        assert!(read_core_pt_load(&crash_core, crash_pr[0].1[31] - 32, 32).is_some());
    }

    #[cfg(gdb)]
    struct RspClient {
        stream: std::net::TcpStream,
    }

    #[cfg(gdb)]
    impl RspClient {
        fn connect(port: u16, timeout: Duration) -> Self {
            use std::net::{TcpStream, ToSocketAddrs};

            let addrs: Vec<_> = ("localhost", port).to_socket_addrs().unwrap().collect();
            let deadline = Instant::now() + timeout;
            let stream = loop {
                let mut connected = None;
                let mut last_err = None;
                for addr in &addrs {
                    match TcpStream::connect_timeout(addr, Duration::from_millis(50)) {
                        Ok(s) => {
                            connected = Some(s);
                            break;
                        }
                        Err(e) => last_err = Some(e),
                    }
                }
                if let Some(s) = connected {
                    break s;
                }
                if Instant::now() >= deadline {
                    panic!(
                        "failed to connect to GDB RSP on localhost:{port}: {:?}",
                        last_err
                    );
                }
                std::thread::sleep(Duration::from_millis(10));
            };
            stream
                .set_read_timeout(Some(Duration::from_secs(10)))
                .unwrap();
            stream
                .set_write_timeout(Some(Duration::from_secs(10)))
                .unwrap();
            stream.set_nodelay(true).unwrap();
            Self { stream }
        }

        fn send_cmd(&mut self, payload: &str) -> String {
            use std::io::Write;

            let sum: u8 = payload.bytes().fold(0u8, |acc, b| acc.wrapping_add(b));
            let frame = format!("${payload}#{sum:02x}");
            self.stream.write_all(frame.as_bytes()).unwrap();
            self.stream.flush().unwrap();
            self.recv_packet()
        }

        fn recv_packet(&mut self) -> String {
            use std::io::{Read, Write};

            let mut byte = [0u8; 1];
            loop {
                self.stream.read_exact(&mut byte).unwrap();
                match byte[0] {
                    b'+' => continue,
                    b'$' => break,
                    other => panic!("unexpected GDB RSP framing byte: {other:#x}"),
                }
            }
            let mut raw = Vec::new();
            loop {
                self.stream.read_exact(&mut byte).unwrap();
                if byte[0] == b'#' {
                    break;
                }
                raw.push(byte[0]);
            }
            let mut csum = [0u8; 2];
            self.stream.read_exact(&mut csum).unwrap();
            self.stream.write_all(b"+").unwrap();
            self.stream.flush().unwrap();

            // Expand GDB RSP run-length encoding (`<prev>*<repeat>`).
            let mut expanded = Vec::with_capacity(raw.len());
            let mut i = 0;
            while i < raw.len() {
                if raw[i] == b'*' && i + 1 < raw.len() && !expanded.is_empty() {
                    let prev = *expanded.last().unwrap();
                    let count = usize::from(raw[i + 1] - 29);
                    expanded.extend(std::iter::repeat_n(prev, count));
                    i += 2;
                } else {
                    expanded.push(raw[i]);
                    i += 1;
                }
            }
            String::from_utf8(expanded).unwrap()
        }

        fn query_threads(&mut self) -> Vec<u32> {
            let mut tids = Vec::new();
            let mut reply = self.send_cmd("qfThreadInfo");
            while let Some(rest) = reply.strip_prefix('m') {
                for tok in rest.split(',') {
                    tids.push(u32::from_str_radix(tok, 16).unwrap());
                }
                reply = self.send_cmd("qsThreadInfo");
            }
            assert_eq!(reply, "l");
            tids
        }

        /// Select thread `tid` via `Hg<tid>` and decode `(x0, x30/lr, sp, pc)` from `g`.
        fn read_aarch64_x0_lr_sp_pc(&mut self, tid: u32) -> (u64, u64, u64, u64) {
            assert_eq!(self.send_cmd(&format!("Hg{tid:x}")), "OK");
            let hex = self.send_cmd("g");
            // AArch64 `g` layout: x[0..31] (31 * 16 hex chars), sp (16), pc (16), cpsr (8), ...
            assert!(
                hex.len() >= 33 * 16,
                "unexpected AArch64 `g` packet length {}: {hex}",
                hex.len()
            );
            let parse_le64 = |reg_idx: usize| -> u64 {
                let sub = &hex[reg_idx * 16..(reg_idx + 1) * 16];
                let mut bytes = [0u8; 8];
                for (i, slot) in bytes.iter_mut().enumerate() {
                    *slot = u8::from_str_radix(&sub[i * 2..i * 2 + 2], 16).unwrap();
                }
                u64::from_le_bytes(bytes)
            };
            (
                parse_le64(0),
                parse_le64(30),
                parse_le64(31),
                parse_le64(32),
            )
        }

        fn read_aarch64_x0_sp_pc(&mut self, tid: u32) -> (u64, u64, u64) {
            let (x0, _lr, sp, pc) = self.read_aarch64_x0_lr_sp_pc(tid);
            (x0, sp, pc)
        }

        fn read_mem(&mut self, tid: u32, addr: u64, len: usize) -> Vec<u8> {
            assert_eq!(self.send_cmd(&format!("Hg{tid:x}")), "OK");
            let hex = self.send_cmd(&format!("m{addr:x},{len:x}"));
            assert!(
                !hex.starts_with('E'),
                "GDB memory read failed at {addr:#x}: {hex}"
            );
            assert_eq!(hex.len(), len * 2);
            (0..len)
                .map(|i| u8::from_str_radix(&hex[i * 2..i * 2 + 2], 16).unwrap())
                .collect()
        }
    }

    #[cfg(gdb)]
    fn alloc_debug_port() -> u16 {
        let listener = std::net::TcpListener::bind("localhost:0").unwrap();
        listener.local_addr().unwrap().port()
    }

    #[cfg(gdb)]
    #[test]
    fn hvf_gdb_rsp_1_vcpu_and_2_4_vcpu_all_stop_over_tcp() {
        use std::collections::HashSet;

        use crate::sandbox::config::DebugInfo;

        // 1. 1-vCPU Apple Silicon HVF GDB RSP over TCP (breakpoints + single-step + continue).
        {
            let port = alloc_debug_port();
            let client_handle = std::thread::spawn(move || {
                let mut rsp = RspClient::connect(port, Duration::from_secs(15));
                let _ = rsp.send_cmd("qSupported:multiprocess-;swbreak+;hwbreak+");
                let stop = rsp.send_cmd("?");
                assert!(
                    stop.starts_with("T05") || stop.starts_with("S05"),
                    "got {stop}"
                );
                assert_eq!(rsp.query_threads(), vec![1]);

                let (_x0, sp0, pc0) = rsp.read_aarch64_x0_sp_pc(1);
                assert_ne!(pc0, 0);
                assert_ne!(sp0, 0);
                assert_eq!(rsp.read_mem(1, pc0, 4).len(), 4);

                // Single-step 1 instruction (`vCont;s:1`) and verify PC advances.
                let step_stop = rsp.send_cmd("vCont;s:1");
                assert!(
                    step_stop.contains("T05") && step_stop.contains("thread:01;"),
                    "unexpected 1-vCPU step stop: {step_stop}"
                );
                let (_x0_s, _sp_s, pc1) = rsp.read_aarch64_x0_sp_pc(1);
                assert_ne!(pc1, pc0, "1-vCPU single-step did not advance PC");

                // Plant a software breakpoint (`BRK #0`) at `pc1 + 4`, continue to hit it,
                // and detach (`D`) WITHOUT removing `z0` first (`F3` regression check:
                // `DisableDebug` must restore `BRK #0` before resuming!).
                let sw_bp_addr = pc1 + 4;
                assert_eq!(rsp.send_cmd(&format!("Z0,{sw_bp_addr:x},4")), "OK");
                let sw_stop = rsp.send_cmd("vCont;c");
                assert!(
                    sw_stop.contains("T05") && sw_stop.contains("thread:01;"),
                    "unexpected 1-vCPU SW BP stop: {sw_stop}"
                );
                let (_x0_b, _sp_b, pc_bp) = rsp.read_aarch64_x0_sp_pc(1);
                assert_eq!(pc_bp, sw_bp_addr);
                assert_eq!(rsp.send_cmd("D"), "OK");
            });

            let mut sbox = SandboxBuilder::from_file(hyperlight_testing::simple_guest_as_pathbuf())
                .guest_debug_info(DebugInfo { port })
                .build()
                .unwrap();
            client_handle.join().unwrap();
            let echoed: String = sbox.call("Echo", "gdb-1vcpu".to_string()).unwrap();
            assert_eq!(echoed, "gdb-1vcpu");
        }

        // 2. Multi-vCPU (2 and 4 vCPUs) Apple Silicon HVF SMP all-stop GDB RSP over TCP.
        let elf = hvf_smp_fixture(&[], &[], &[]);
        let sym_start = elf_symbol_addr(&elf, "_start");
        let sym_dispatch = elf_symbol_addr(&elf, "c_bsp_dispatch");
        let sym_ap_resume = elf_symbol_addr(&elf, "_hyperlight_ap_resume");
        let sym_c_on_ipi = elf_symbol_addr(&elf, "c_on_ipi");

        for count in [2usize, 4] {
            let port = alloc_debug_port();
            let boot_done = Arc::new(Barrier::new(2));
            let boot_done_client = boot_done.clone();

            let client_handle = std::thread::spawn(move || {
                let mut rsp = RspClient::connect(port, Duration::from_secs(5));
                let _ = rsp.send_cmd("qSupported:multiprocess-;swbreak+;hwbreak+");
                let stop0 = rsp.send_cmd("?");
                assert!(stop0.starts_with("T05") || stop0.starts_with("S05"));

                // At initial entry before StartVcpu, only Tid(1) (BSP) is initialized.
                assert_eq!(rsp.query_threads(), vec![1]);
                let (_x0_entry, sp_entry, pc_entry) = rsp.read_aarch64_x0_sp_pc(1);
                assert_eq!(pc_entry, sym_start);
                assert_ne!(sp_entry, 0);

                // Plant a software breakpoint on `c_bsp_dispatch` (called only during `call`,
                // not during `boot`), then continue boot to completion.
                assert_eq!(rsp.send_cmd(&format!("Z0,{sym_dispatch:x},4")), "OK");

                // Send `vCont;c` asynchronously: boot finishes and the next stop arrives when
                // `sbox.call(...)` enters `c_bsp_dispatch`.
                use std::io::Write;
                let cmd = "vCont;c";
                let sum: u8 = cmd.bytes().fold(0u8, |a, b| a.wrapping_add(b));
                rsp.stream
                    .write_all(format!("${cmd}#{sum:02x}").as_bytes())
                    .unwrap();
                rsp.stream.flush().unwrap();

                // Wait for host thread to confirm `build_hvf_smp` finished and `call` started.
                boot_done_client.wait();

                // 2a. Hit software breakpoint on BSP (`tid = 1`) at `c_bsp_dispatch`.
                let sw_stop = rsp.recv_packet();
                assert!(
                    sw_stop.contains("T05") && sw_stop.contains("thread:01;"),
                    "expected SW BP stop on tid 1, got {sw_stop}"
                );
                let expected_tids: Vec<u32> = (1..=count as u32).collect();
                assert_eq!(rsp.query_threads(), expected_tids);

                // Verify distinct per-vCPU PC/SP and live stack memory reads across all `1..=N`.
                let mut sps = HashSet::new();
                for tid in 1..=count as u32 {
                    let (x0, sp, pc) = rsp.read_aarch64_x0_sp_pc(tid);
                    assert_ne!(sp, 0);
                    assert!(sps.insert(sp), "duplicate SP {sp:#x} on tid {tid}");
                    assert_eq!(rsp.read_mem(tid, sp - 32, 32).len(), 32);
                    if tid == 1 {
                        assert_eq!(pc, sym_dispatch);
                    } else {
                        assert!(
                            (sym_start..sym_dispatch + 0x1000).contains(&pc),
                            "AP tid {tid} PC {pc:#x} outside guest text"
                        );
                        if pc == sym_ap_resume {
                            assert_eq!(x0, u64::from(tid - 1));
                        }
                    }
                }
                // Verify scheduler-locked `vCont;s:2` while AP 1 is parked/dormant returns
                // an immediate trap on `tid=2` without deadlocking (`F2` regression check).
                let (_, _, ap1_pc_pre) = rsp.read_aarch64_x0_sp_pc(2);
                if ap1_pc_pre == sym_ap_resume {
                    let parked_step = rsp.send_cmd("vCont;s:2");
                    assert!(
                        parked_step.contains("T05") && parked_step.contains("thread:02;"),
                        "expected immediate stop on parked tid 2, got {parked_step}"
                    );
                }

                assert_eq!(rsp.send_cmd(&format!("z0,{sym_dispatch:x},4")), "OK");

                // 2b. Plant hardware breakpoint on `_hyperlight_ap_resume` and continue (`vCont;c`)
                // until AP 1 (`tid == 2`, woken by `step`'s IPI) hits `sym_ap_resume`, stepping
                // any peer AP (`3..=4`) that had a leftover boot wake past `sym_ap_resume`.
                assert_eq!(rsp.send_cmd(&format!("Z1,{sym_ap_resume:x},4")), "OK");
                let ap_tid = loop {
                    let hw_stop = rsp.send_cmd("vCont;c");
                    assert!(
                        hw_stop.contains("T05") && hw_stop.contains("hwbreak:"),
                        "expected HW BP hit on an AP, got {hw_stop}"
                    );
                    let tid = {
                        let after = hw_stop.split("thread:").nth(1).unwrap();
                        let hex_tid = after.split(';').next().unwrap();
                        u32::from_str_radix(hex_tid, 16).unwrap()
                    };
                    assert!((2..=count as u32).contains(&tid));
                    if tid == 2 {
                        break tid;
                    }
                    assert_eq!(rsp.send_cmd(&format!("z1,{sym_ap_resume:x},4")), "OK");
                    let _ = rsp.send_cmd(&format!("vCont;s:{tid:x}"));
                    assert_eq!(rsp.send_cmd(&format!("Z1,{sym_ap_resume:x},4")), "OK");
                };
                let (_ap_x0, _ap_sp, ap_pc0) = rsp.read_aarch64_x0_sp_pc(ap_tid);
                assert_eq!(ap_pc0, sym_ap_resume);
                let (_bsp_x0, _bsp_sp, bsp_pc_before_step) = rsp.read_aarch64_x0_sp_pc(1);

                // Remove the hardware breakpoint and run a scheduler-locked single-step
                // (`vCont;s:<ap_tid>`) — `ap_tid` advances 1 instruction while BSP (`tid=1`)
                // stays frozen at `bsp_pc_before_step`.
                assert_eq!(rsp.send_cmd(&format!("z1,{sym_ap_resume:x},4")), "OK");
                let expected_tag = format!("thread:{ap_tid:02x};");
                let step_stop = rsp.send_cmd(&format!("vCont;s:{ap_tid:x}"));
                assert!(
                    step_stop.contains("T05") && step_stop.contains(&expected_tag),
                    "expected DoneStep on tid {ap_tid}, got {step_stop}"
                );
                let (_ap_x0_after, _ap_sp_after, ap_pc1) = rsp.read_aarch64_x0_sp_pc(ap_tid);
                assert_eq!(
                    ap_pc1,
                    ap_pc0 + 4,
                    "scheduler-locked single-step on tid {ap_tid} did not advance PC by 4 bytes"
                );
                let (_bsp_x0_after, _bsp_sp_after, bsp_pc_after_step) =
                    rsp.read_aarch64_x0_sp_pc(1);
                assert_eq!(
                    bsp_pc_after_step, bsp_pc_before_step,
                    "BSP moved during scheduler-locked single-step of tid {ap_tid}"
                );

                // 2c. Also verify mixed `vCont;s:<ap_tid>;c` (step `ap_tid` while continuing peers).
                let mixed_stop = rsp.send_cmd(&format!("vCont;s:{ap_tid:x};c"));
                assert!(
                    mixed_stop.contains("T05") && mixed_stop.contains(&expected_tag),
                    "expected DoneStep on tid {ap_tid} from vCont;s:{ap_tid:x};c, got {mixed_stop}"
                );
                let (_ap_x0_m, _ap_sp_m, ap_pc2) = rsp.read_aarch64_x0_sp_pc(ap_tid);
                assert_ne!(ap_pc2, ap_pc1, "vCont;s:{ap_tid:x};c did not advance PC");

                // 2d. `F5` regression check: catch AP 1 (`tid = 2`) returning from `c_on_ipi`
                // (after `irq_count` was incremented, while AP 1 is still active inside `on_ipi`
                // before `ParkVcpu`), plant `Z0` at `sym_dispatch` for call #2, and send
                // scheduler-locked `vCont;c:1` so BSP `0` runs to `Action::Halt` while AP 1 stays
                // frozen at `park_at_barrier`!
                assert_eq!(rsp.send_cmd(&format!("Z1,{sym_c_on_ipi:x},4")), "OK");
                let ipi_lr = loop {
                    let s = rsp.send_cmd("vCont;c");
                    assert!(s.contains("T05") && s.contains("hwbreak:"), "got {s}");
                    if s.contains("thread:02;") {
                        let (_x0, lr, _sp, pc) = rsp.read_aarch64_x0_lr_sp_pc(2);
                        assert_eq!(pc, sym_c_on_ipi);
                        break lr;
                    }
                    // Step any peer AP that had a leftover boot wake past `sym_c_on_ipi`.
                    let other_tid = {
                        let after = s.split("thread:").nth(1).unwrap();
                        u32::from_str_radix(after.split(';').next().unwrap(), 16).unwrap()
                    };
                    assert_eq!(rsp.send_cmd(&format!("z1,{sym_c_on_ipi:x},4")), "OK");
                    let _ = rsp.send_cmd(&format!("vCont;s:{other_tid:x}"));
                    assert_eq!(rsp.send_cmd(&format!("Z1,{sym_c_on_ipi:x},4")), "OK");
                };
                assert_eq!(rsp.send_cmd(&format!("z1,{sym_c_on_ipi:x},4")), "OK");
                assert_eq!(rsp.send_cmd(&format!("Z1,{ipi_lr:x},4")), "OK");
                loop {
                    let s = rsp.send_cmd("vCont;c");
                    assert!(s.contains("T05") && s.contains("hwbreak:"), "got {s}");
                    if s.contains("thread:02;") {
                        break;
                    }
                    let other_tid = {
                        let after = s.split("thread:").nth(1).unwrap();
                        u32::from_str_radix(after.split(';').next().unwrap(), 16).unwrap()
                    };
                    assert_eq!(rsp.send_cmd(&format!("z1,{ipi_lr:x},4")), "OK");
                    let _ = rsp.send_cmd(&format!("vCont;s:{other_tid:x}"));
                    assert_eq!(rsp.send_cmd(&format!("Z1,{ipi_lr:x},4")), "OK");
                }
                assert_eq!(rsp.send_cmd(&format!("z1,{ipi_lr:x},4")), "OK");

                // Re-arm `Z0` at `sym_dispatch` for call #2 and send scheduler-locked `vCont;c:1`:
                // BSP `0` (`tid=1`) finishes call #1 through `Action::Halt` while AP `1` (`tid=2`)
                // remains frozen at `park_at_barrier`.
                assert_eq!(rsp.send_cmd(&format!("Z0,{sym_dispatch:x},4")), "OK");
                let cmd_c1 = "vCont;c:1";
                let sum_c1: u8 = cmd_c1.bytes().fold(0u8, |a, b| a.wrapping_add(b));
                rsp.stream
                    .write_all(format!("${cmd_c1}#{sum_c1:02x}").as_bytes())
                    .unwrap();
                rsp.stream.flush().unwrap();

                // Call #2 enters `c_bsp_dispatch` and hits `Z0`; detach (`D`) without `z0` (`F3`
                // check on SMP) so call #2 runs to completion.
                let call2_stop = rsp.recv_packet();
                assert!(
                    call2_stop.contains("T05") && call2_stop.contains("thread:01;"),
                    "expected call #2 SW BP stop on tid 1, got {call2_stop}"
                );
                assert_eq!(rsp.send_cmd("D"), "OK");
            });

            let mut sbox = SandboxBuilder::from_bytes(elf.clone())
                .scratch_size(0x20_0000)
                .num_vcpus(count as u32)
                .unwrap()
                .guest_debug_info(DebugInfo { port })
                .concurrent_host_function("echo", |v: u32| v + 10)
                .build_hvf_smp(Duration::from_secs(10))
                .unwrap();
            boot_done.wait();
            let step_res1: u32 = sbox.call("step", 7u32).unwrap();
            assert_eq!(step_res1, 17);
            let step_res2: u32 = sbox.call("step", 7u32).unwrap();
            assert_eq!(step_res2, 18);
            client_handle.join().unwrap();
            assert!(sbox.pause_smp().is_err());
            assert!(sbox.move_smp().is_err());
            let step_res3: u32 = sbox.call("step", 7u32).unwrap();
            assert!(matches!(step_res3, 17 | 18));
        }
    }
}
