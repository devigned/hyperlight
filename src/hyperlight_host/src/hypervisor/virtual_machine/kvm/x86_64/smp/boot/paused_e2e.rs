// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The Hyperlight Authors.

//! Live `/dev/kvm` integration tests for 1-to-1 `PausedMachine` moves and cold restore.

#![allow(deprecated)]

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use hyperlight_common::flatbuffer_wrappers::ExternalValueSource;
use hyperlight_common::flatbuffer_wrappers::function_call::{FunctionCall, FunctionCallType};
use hyperlight_common::flatbuffer_wrappers::function_types::{
    Bytes, FunctionCallResult, Value, ValueType, smallvec,
};
use hyperlight_common::layout::{SCRATCH_TOP_EXN_STACK_OFFSET, SCRATCH_TOP_GVA};
use hyperlight_common::stream::{DEFAULT_WINDOW, Mux, Side};
use hyperlight_common::transport::{MsgHeader, PendingMessage};
use hyperlight_common::vmem::PAGE_SIZE;
use parking_lot::Mutex;
use sha2::{Digest, Sha256};

use super::SmpSandbox;
use crate::hypervisor::virtual_machine::kvm::x86_64::smp::image::Privatization;
use crate::mem::layout::KVM_SMP_HIGH_INITRD_GPA;
use crate::sandbox::SandboxConfiguration;
use crate::sandbox::snapshot::paused::{
    ContinuationTag, FrozenContinuation, MT_PAUSED_MACHINE_CONFIG_V1, StoppedMoveGuestProfile,
};
use crate::{HostFunctions, HyperlightError, Result, Sandbox, SandboxBuilder, new_error};

const COW_BULK_PAGES: usize = 4096;
const COW_BOOT_TOUCH: usize = 32;
const COW_BULK_TAG: u64 = 0x5a5a_0000_0000_0000;

const CMD_ROUNDTRIP: u64 = 1;
const CMD_POST_F3_AND_HALT: u64 = 2;
const CMD_WAIT_F3_WITHOUT_IPI: u64 = 3;
const CMD_AP_SPIN_FOR_INTERRUPT: u64 = 4;
const CMD_RELEASE_SPIN_PARK_AND_WAKE: u64 = 5;
const CMD_READ_TSC: u64 = 6;
const CMD_INFINITE_SPIN: u64 = 7;
const CMD_BSP_ONLY_ROUNDTRIP: u64 = 8;

const UNIKRAFT_ELFLOADER_SHA256: &str =
    "687bc9ea142fb1f549216711969c002846a7e5524a3a48b1a5289977b68b4875";
const UNIKRAFT_INITRD_SHA256: &str =
    "c355a2cf5d2eeb83fa278c288090c9520843d2f28224d9260f7c9eb93b3a5330";
const UNIKRAFT_AP_RESUME_RIP: u64 = 0x17e00;
const UNIKRAFT_AP1_RESUME_RSP: u64 = 0x2061c0;

fn host_tsc_hz() -> u64 {
    static HZ: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *HZ.get_or_init(|| {
        let sample = || {
            let mut best: Option<(u64, Instant, u64)> = None;
            for _ in 0..100 {
                // SAFETY: `_rdtsc` reads the unprivileged x86-64 time-stamp counter.
                let a = unsafe { core::arch::x86_64::_rdtsc() };
                let t = Instant::now();
                // SAFETY: `_rdtsc` reads the unprivileged x86-64 time-stamp counter.
                let b = unsafe { core::arch::x86_64::_rdtsc() };
                let w = b.wrapping_sub(a);
                if best.is_none_or(|(bw, _, _)| w < bw) {
                    best = Some((w, t, a.wrapping_add(w / 2)));
                }
                if w < 10_000 {
                    break;
                }
            }
            let (_, t, c) = best.unwrap();
            (t, c)
        };
        let (t0, c0) = sample();
        std::thread::sleep(Duration::from_millis(25));
        let (t1, c1) = sample();
        let ns = t1.duration_since(t0).as_nanos();
        ((u128::from(c1.wrapping_sub(c0)) * 1_000_000_000) / ns) as u64
    })
}

struct SingleCpuAffinityGuard {
    saved: libc::cpu_set_t,
    active: bool,
}

impl SingleCpuAffinityGuard {
    fn pin_first_allowed_cpu() -> Self {
        // SAFETY: Zeroed `cpu_set_t` is valid storage for `sched_getaffinity`.
        let mut saved: libc::cpu_set_t = unsafe { std::mem::zeroed() };
        // SAFETY: Queries the calling thread's CPU affinity mask into `saved`.
        let rc = unsafe {
            libc::sched_getaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &mut saved)
        };
        if rc != 0 {
            return Self {
                saved,
                active: false,
            };
        }
        let mut chosen = None;
        for cpu in 0..libc::CPU_SETSIZE as usize {
            // SAFETY: `cpu < CPU_SETSIZE` is in bounds for `CPU_ISSET`.
            if unsafe { libc::CPU_ISSET(cpu, &saved) } {
                chosen = Some(cpu);
                break;
            }
        }
        let Some(cpu) = chosen else {
            return Self {
                saved,
                active: false,
            };
        };
        // SAFETY: Zeroed `cpu_set_t` followed by `CPU_ZERO` and `CPU_SET` for `cpu < CPU_SETSIZE`.
        let mut single: libc::cpu_set_t = unsafe { std::mem::zeroed() };
        unsafe {
            libc::CPU_ZERO(&mut single);
            libc::CPU_SET(cpu, &mut single);
        }
        // SAFETY: Applies `single` to the calling process/thread; restored in `Drop`.
        let set_rc =
            unsafe { libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &single) };
        Self {
            saved,
            active: set_rc == 0,
        }
    }
}

impl Drop for SingleCpuAffinityGuard {
    fn drop(&mut self) {
        if self.active {
            // SAFETY: Restores the affinity mask saved by `sched_getaffinity`.
            unsafe {
                let _ =
                    libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &self.saved);
            }
        }
    }
}

fn encode_wire_templates(dir: &std::path::Path) {
    let mut buf = Vec::new();
    let write_call = |name: &str, kind: FunctionCallType, out: &str, buf: &mut Vec<u8>| {
        let mut mux = Mux::new(Side::Host, DEFAULT_WINDOW);
        let call = FunctionCall::new(
            name.into(),
            smallvec![Value::VecBytes(vec![0u8; 8])],
            kind,
            &[ValueType::VecBytes],
        );
        let pending = PendingMessage::new_call(call, 1, &mut mux).unwrap();
        let msg = pending.encode(buf).unwrap();
        std::fs::write(
            dir.join(out),
            msg.chunks().flatten().copied().collect::<Vec<_>>(),
        )
        .unwrap();
        drop(msg);
        pending.settle(Ok(())).unwrap();
    };
    let write_reply = |len: usize, out: &str, buf: &mut Vec<u8>| {
        let mut mux = Mux::new(Side::Host, DEFAULT_WINDOW);
        let res = FunctionCallResult::new(Ok(smallvec![Value::VecBytes(vec![0u8; len])]));
        let pending = PendingMessage::new_result(res, 1, &mut mux).unwrap();
        let msg = pending.encode(buf).unwrap();
        std::fs::write(
            dir.join(out),
            msg.chunks().flatten().copied().collect::<Vec<_>>(),
        )
        .unwrap();
        drop(msg);
        pending.settle(Ok(())).unwrap();
    };

    write_call("echo", FunctionCallType::Host, "echo_req.bin", &mut buf);
    write_reply(8, "echo_resp.bin", &mut buf);
    write_call("step", FunctionCallType::Guest, "step_req.bin", &mut buf);
    write_reply(16, "step_resp.bin", &mut buf);
}

fn compile_paused_guest(with_cow_bulk: bool, strip_symbols: bool) -> Vec<u8> {
    let dir = tempfile::tempdir().unwrap();
    encode_wire_templates(dir.path());
    let source = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../tests/smp_guest");

    let mut cmd = std::process::Command::new("cc");
    cmd.current_dir(dir.path()).args([
        "-O2",
        "-ffreestanding",
        "-fno-pie",
        "-fno-stack-protector",
        "-mno-red-zone",
        "-nostdlib",
        "-static",
        "-no-pie",
        "-Wl,--build-id=none",
    ]);
    if strip_symbols {
        cmd.arg("-Wl,-s");
    }
    if with_cow_bulk {
        let bulk_asm = format!(
            ".data\n.balign 4096\n.global cow_bulk\ncow_bulk:\n.set i, 0\n.rept {COW_BULK_PAGES}\n\
             .quad {COW_BULK_TAG:#x} + i\n.fill 4088, 1, 0xa5\n.set i, i + 1\n.endr\n"
        );
        std::fs::write(dir.path().join("bulk.S"), bulk_asm).unwrap();
        cmd.arg(format!("-DCOW_BOOT_TOUCH={COW_BOOT_TOUCH}UL"));
        cmd.arg("-DWITH_COW_BULK");
        cmd.arg("bulk.S");
    }
    let out = dir.path().join("paused_guest.elf");
    cmd.arg("-o")
        .arg(&out)
        .arg(source.join("paused_boot.S"))
        .arg(source.join("paused_guest.c"));
    let status = cmd.output().unwrap();
    assert!(
        status.status.success(),
        "cc failed: {}",
        String::from_utf8_lossy(&status.stderr)
    );
    std::fs::read(out).unwrap()
}

fn register_paused_guest_host_funcs(echo_counter: Arc<AtomicUsize>) -> HostFunctions {
    let mut funcs = HostFunctions::empty();
    funcs
        .register_concurrent_host_function("echo", move |v: Vec<u8>| -> Result<Vec<u8>> {
            echo_counter.fetch_add(1, Ordering::SeqCst);
            let val = u64::from_le_bytes(v.as_slice().try_into()?);
            Ok((val + 0x1000).to_le_bytes().to_vec())
        })
        .unwrap();
    let tsc_hz = host_tsc_hz();
    funcs
        .register_concurrent_host_function("GetTscHz", move || Ok(tsc_hz))
        .unwrap();
    funcs
}

fn step_call_fc(op: u64, arg: u32) -> FunctionCall {
    let raw = (op & 0xffff_ffff) | (u64::from(arg) << 32);
    FunctionCall::new(
        "step".into(),
        smallvec![Value::VecBytes(raw.to_le_bytes().to_vec())],
        FunctionCallType::Guest,
        &[ValueType::VecBytes],
    )
}

fn decode_pair(bytes: &[u8]) -> (u64, u64) {
    assert_eq!(bytes.len(), 16);
    (
        u64::from_le_bytes(bytes[..8].try_into().unwrap()),
        u64::from_le_bytes(bytes[8..16].try_into().unwrap()),
    )
}

fn call_smp_pair(vm: &mut SmpSandbox, op: u64, arg: u32, timeout: Duration) -> (u64, u64) {
    let fc = step_call_fc(op, arg);
    let res = vm
        .call(fc, Instant::now() + timeout)
        .unwrap()
        .into_inner()
        .unwrap();
    let [Value::VecBytes(bytes)] = res.as_slice() else {
        panic!("expected VecBytes reply");
    };
    decode_pair(bytes)
}

fn call_sandbox_pair(sb: &mut Sandbox, op: u64, arg: u32) -> (u64, u64) {
    let raw = (op & 0xffff_ffff) | (u64::from(arg) << 32);
    let out: Vec<u8> = sb.call("step", raw.to_le_bytes().to_vec()).unwrap();
    decode_pair(&out)
}

fn lapic_irr_bit(lapic_regs: &[u8], vector: u8) -> bool {
    let word_idx = usize::from(vector) / 32;
    let bit_idx = usize::from(vector) % 32;
    let off = 0x200 + word_idx * 16;
    let word = u32::from_le_bytes(lapic_regs[off..off + 4].try_into().unwrap());
    (word & (1 << bit_idx)) != 0
}

fn lapic_isr_any(lapic_regs: &[u8]) -> bool {
    (0..8).any(|w| {
        let off = 0x100 + w * 16;
        lapic_regs[off..off + 4] != [0; 4]
    })
}

#[test]
#[ignore = "requires Linux x86-64 KVM and a native ELF assembler"]
fn paused_retired_park_unclaimed_irr_f3_and_wake_latch_cold_restore() {
    let elf = compile_paused_guest(false, false);
    let timeout = Duration::from_secs(5);
    let echoes = Arc::new(AtomicUsize::new(0));
    let make_smp = |echoes: Arc<AtomicUsize>| {
        SandboxBuilder::from_bytes(elf.clone())
            .num_vcpus(2)
            .unwrap()
            .scratch_size(4 << 20)
            .host_functions(register_paused_guest_host_funcs(echoes))
            .prepare_smp_reference(None, false)
            .unwrap()
    };

    let mut expected_f3 = 0u32;
    let paused = {
        // Pin before building and booting `source` so persistent `ApPool` worker
        // threads spawned during `boot()` inherit single-CPU affinity.
        let _pin = SingleCpuAffinityGuard::pin_first_allowed_cpu();
        let mut source = make_smp(echoes.clone());
        source.wait_for_park = true;
        source.boot(Instant::now() + timeout).unwrap();
        assert_eq!(
            call_smp_pair(&mut source, CMD_ROUNDTRIP, 0, timeout),
            (1, 1)
        );
        assert_eq!(echoes.load(Ordering::SeqCst), 2);
        assert!(source.msi_count() >= 1);

        loop {
            source.wait_for_park = false;
            let (before_f3, _) = call_smp_pair(&mut source, CMD_POST_F3_AND_HALT, 0, timeout);
            assert_eq!(before_f3, u64::from(expected_f3));
            let candidate = source.pause_to_token().unwrap();
            if candidate.continuations()
                == [
                    FrozenContinuation::CompletedBspHalt,
                    FrozenContinuation::RetiredParkUnclaimed { deadline: None },
                ]
                && candidate.pending_wakes_mask() == (1 << 1)
            {
                break candidate;
            }
            source.resume_from_token(candidate).unwrap();
            source.wait_for_park = true;
            let (seen_f3, _) =
                call_smp_pair(&mut source, CMD_WAIT_F3_WITHOUT_IPI, expected_f3, timeout);
            expected_f3 = u32::try_from(seen_f3).unwrap();
            assert!(
                expected_f3 < 8,
                "failed to observe RetiredParkUnclaimed + wakes latch"
            );
        }
    };

    assert_eq!(paused.media_type(), MT_PAUSED_MACHINE_CONFIG_V1);
    assert_eq!(paused.num_vcpus(), 2);
    assert_eq!(paused.pending_wakes_mask(), 1 << 1);
    {
        let inner = paused.inner_ref().unwrap();
        let ap1 = &inner.config.kvm_vcpus()[1];
        assert!(matches!(
            ap1.continuation,
            ContinuationTag::RetiredParkUnclaimed { timed: false, .. }
        ));
        assert!(
            lapic_irr_bit(&ap1.lapic_bytes, 0xf3),
            "AP1 LAPIC.IRR[0xf3] must be latched in captured state"
        );
        assert!(
            !lapic_isr_any(&ap1.lapic_bytes),
            "parked AP1 must have zero in-service LAPIC vectors"
        );
    }

    let dest_echoes = Arc::new(AtomicUsize::new(0));
    let mut dest = make_smp(dest_echoes.clone());
    dest.resume_from_token(paused).unwrap();
    assert_eq!(
        dest.msi_count(),
        0,
        "destination staging must emit zero KVM_SIGNAL_MSI ioctls"
    );

    dest.wait_for_park = true;
    let (post_f3, ap_resumes) =
        call_smp_pair(&mut dest, CMD_WAIT_F3_WITHOUT_IPI, expected_f3, timeout);
    assert_eq!(
        post_f3,
        u64::from(expected_f3 + 1),
        "restored IRR[0xf3] must deliver exactly once on AP1"
    );
    assert!(ap_resumes >= 1);
    assert_eq!(
        dest.msi_count(),
        0,
        "AP1 delivery of restored IRR[0xf3] + epoch.wakes must use zero destination signal_msi"
    );

    let mut dest_sb = dest.into_sandbox(timeout);
    for step in 2..=7u64 {
        assert_eq!(
            call_sandbox_pair(&mut dest_sb, CMD_ROUNDTRIP, 0),
            (step, step)
        );
    }
    assert_eq!(dest_echoes.load(Ordering::SeqCst), 12);

    // BSP-only Step with AP1 untimed-parked must leave AP1 dormant (0 AP exits, 2 BSP exits).
    let stats_before = dest_sb.kvm_smp_exit_stats().unwrap();
    assert_eq!(
        call_sandbox_pair(&mut dest_sb, CMD_BSP_ONLY_ROUNDTRIP, 0),
        (8, 7)
    );
    let delta = dest_sb.kvm_smp_exit_stats().unwrap() - stats_before;
    assert_eq!(delta.host_calls, 1);
    assert_eq!(delta.dormant_ap_epochs, 1);
    assert_eq!(delta.vm_exits, 2);
    assert_eq!(delta.virtq_notify_exits, 1);
    assert_eq!(delta.halt_exits, 1);
    assert_eq!(delta.signal_msis, 0);
    assert_eq!(delta.kick_eintr_exits, 0);

    let token = dest_sb.pause_kvm_smp().unwrap();
    assert!(dest_sb.status().is_unrecoverable());
    drop(dest_sb);

    let restored_echoes = Arc::new(AtomicUsize::new(0));
    let mut cold = SandboxBuilder::from_bytes(elf)
        .num_vcpus(2)
        .unwrap()
        .scratch_size(4 << 20)
        .host_functions(register_paused_guest_host_funcs(restored_echoes.clone()))
        .restore_paused_kvm_smp(token, timeout, None, false)
        .unwrap();
    assert_eq!(call_sandbox_pair(&mut cold, CMD_ROUNDTRIP, 0), (9, 8));
    assert_eq!(restored_echoes.load(Ordering::SeqCst), 2);
}

#[test]
#[ignore = "requires Linux x86-64 KVM and a native ELF assembler"]
fn paused_running_or_interrupted_ap_preserves_stripped_resume_tuple() {
    let stripped_elf = compile_paused_guest(false, true);
    assert!(
        goblin::elf::Elf::parse(&stripped_elf)
            .unwrap()
            .syms
            .is_empty(),
        "stripped ELF must not carry .symtab symbols"
    );

    let timeout = Duration::from_secs(5);
    let echoes = Arc::new(AtomicUsize::new(0));
    let mut sb = SandboxBuilder::from_bytes(stripped_elf)
        .num_vcpus(2)
        .unwrap()
        .scratch_size(4 << 20)
        .host_functions(register_paused_guest_host_funcs(echoes))
        .build_kvm_smp(timeout)
        .unwrap();

    let (_, in_spin) = call_sandbox_pair(&mut sb, CMD_AP_SPIN_FOR_INTERRUPT, 0);
    assert_eq!(in_spin, 1);

    let paused = sb.pause_kvm_smp().unwrap();
    assert_eq!(
        paused.continuations(),
        [
            FrozenContinuation::CompletedBspHalt,
            FrozenContinuation::RunningOrInterrupted,
        ]
    );
    {
        let inner = paused.inner_ref().unwrap();
        let (resume_rip, resume_rsp, argument) = inner.config.kvm_vcpus()[1]
            .continuation
            .ap_resume_tuple()
            .expect("expected AP resume tuple");
        assert_ne!(resume_rip, 0);
        assert_ne!(resume_rsp, 0);
        assert!(resume_rsp.is_multiple_of(16));
        assert_ne!(argument, 0);
    }

    sb.resume_paused_kvm_smp(paused).unwrap();
    sb.move_kvm_smp().unwrap();

    let (f3_after, resumes) = call_sandbox_pair(&mut sb, CMD_RELEASE_SPIN_PARK_AND_WAKE, 0);
    assert_eq!(f3_after, 1);
    assert_eq!(resumes, 1);
    assert_eq!(call_sandbox_pair(&mut sb, CMD_ROUNDTRIP, 0), (1, 1));
}

#[test]
#[ignore = "requires Linux x86-64 KVM and a native ELF assembler"]
fn paused_host_cow_dirty_retention_and_virtq_cursor_continuity() {
    let elf = compile_paused_guest(true, false);
    let parsed = goblin::elf::Elf::parse(&elf).unwrap();
    let load_base = parsed
        .program_headers
        .iter()
        .filter(|p| p.p_type == goblin::elf::program_header::PT_LOAD)
        .map(|p| p.p_vaddr & !0xfff)
        .min()
        .unwrap();
    let bulk_sym = parsed
        .syms
        .iter()
        .find(|s| parsed.strtab.get_at(s.st_name) == Some("cow_bulk"))
        .unwrap()
        .st_value;
    let bulk_page_base = ((bulk_sym - load_base) / 4096) as usize;

    let timeout = Duration::from_secs(10);
    let echoes = Arc::new(AtomicUsize::new(0));
    let mut cfg = SandboxConfiguration::default();
    cfg.set_num_vcpus(2).unwrap();
    cfg.set_scratch_size(8 << 20);

    let mut vm = SmpSandbox::with_privatization(
        elf,
        cfg,
        Privatization::HostCow,
        register_paused_guest_host_funcs(echoes.clone()).into_inner(),
        None,
        false,
    )
    .unwrap();
    vm.wait_for_park = true;
    vm.boot(Instant::now() + timeout).unwrap();

    let in_bulk = |pages: &[usize]| -> Vec<usize> {
        pages
            .iter()
            .copied()
            .filter(|p| (bulk_page_base..bulk_page_base + COW_BULK_PAGES).contains(p))
            .map(|p| p - bulk_page_base)
            .collect()
    };
    assert_eq!(
        in_bulk(&vm.dirty_pages().unwrap()),
        (0..COW_BOOT_TOUCH).collect::<Vec<_>>()
    );

    for step in 1..=35u64 {
        assert_eq!(
            call_smp_pair(&mut vm, CMD_ROUNDTRIP, 1, timeout),
            (step, step)
        );
    }
    assert_eq!(echoes.load(Ordering::SeqCst), 70);

    let paused = vm.pause_to_token().unwrap();
    {
        let vq = &paused.inner_ref().unwrap().config.virtq;
        assert_eq!(vq.h2g.ring.avail_cursor.head, 3);
        assert!(!vq.h2g.ring.avail_cursor.wrap);
        assert_eq!(vq.g2h[0].ring.avail_cursor.head, 41);
        assert!(!vq.g2h[0].ring.avail_cursor.wrap);
        assert!(vq.g2h[0].next_token > 30);
        assert_eq!(vq.g2h[1].ring.avail_cursor.head, 6);
        assert!(!vq.g2h[1].ring.avail_cursor.wrap);
        assert!(vq.g2h[1].next_token > 30);
    }

    vm.resume_from_token(paused).unwrap();
    let expected_dirty: Vec<usize> = (0..COW_BOOT_TOUCH + 35).collect();
    assert_eq!(in_bulk(&vm.dirty_pages().unwrap()), expected_dirty);

    for step in 36..=50u64 {
        assert_eq!(
            call_smp_pair(&mut vm, CMD_ROUNDTRIP, 1, timeout),
            (step, step)
        );
    }
    vm.live_move().unwrap();
    for step in 51..=65u64 {
        assert_eq!(
            call_smp_pair(&mut vm, CMD_ROUNDTRIP, 1, timeout),
            (step, step)
        );
    }
    assert_eq!(
        in_bulk(&vm.dirty_pages().unwrap()),
        (0..COW_BOOT_TOUCH + 65).collect::<Vec<_>>()
    );

    vm.boot(Instant::now() + timeout).unwrap();
    assert_eq!(
        in_bulk(&vm.dirty_pages().unwrap()),
        (0..COW_BOOT_TOUCH).collect::<Vec<_>>()
    );
    assert_eq!(call_smp_pair(&mut vm, CMD_ROUNDTRIP, 2, timeout), (1, 1));
}

#[test]
#[ignore = "requires Linux x86-64 KVM and a native ELF assembler"]
fn paused_same_host_tsc_advance_across_host_sleep() {
    let elf = compile_paused_guest(false, false);
    let timeout = Duration::from_secs(5);
    let tsc_hz = host_tsc_hz();
    let echoes = Arc::new(AtomicUsize::new(0));

    let mut source = SandboxBuilder::from_bytes(elf.clone())
        .num_vcpus(2)
        .unwrap()
        .scratch_size(4 << 20)
        .host_functions(register_paused_guest_host_funcs(echoes.clone()))
        .build_kvm_smp(timeout)
        .unwrap();

    let (t1_bsp, t1_ap) = call_sandbox_pair(&mut source, CMD_READ_TSC, 0);
    let wall_start = Instant::now();
    let paused = source.pause_kvm_smp().unwrap();
    drop(source);

    std::thread::sleep(Duration::from_millis(120));

    let mut dest = SandboxBuilder::from_bytes(elf)
        .num_vcpus(2)
        .unwrap()
        .scratch_size(4 << 20)
        .host_functions(register_paused_guest_host_funcs(echoes))
        .restore_paused_kvm_smp(paused, timeout, None, false)
        .unwrap();
    let (t2_bsp, t2_ap) = call_sandbox_pair(&mut dest, CMD_READ_TSC, 0);
    let wall_ns = wall_start.elapsed().as_nanos();

    assert!(t2_bsp > t1_bsp, "BSP TSC must advance monotonically");
    assert!(t2_ap > t1_ap, "AP1 TSC must advance monotonically");

    let bsp_ns = (u128::from(t2_bsp - t1_bsp) * 1_000_000_000) / u128::from(tsc_hz);
    let ap_ns = (u128::from(t2_ap - t1_ap) * 1_000_000_000) / u128::from(tsc_hz);
    assert!(
        bsp_ns >= 105_000_000 && ap_ns >= 105_000_000,
        "guest TSC did not advance across 120 ms host sleep: bsp_ns={bsp_ns} ap_ns={ap_ns}"
    );
    assert!(
        bsp_ns <= wall_ns + 45_000_000 && ap_ns <= wall_ns + 45_000_000,
        "guest TSC double-added elapsed pause time: wall_ns={wall_ns} bsp_ns={bsp_ns} ap_ns={ap_ns}"
    );
}

#[test]
#[ignore = "requires Linux x86-64 KVM and a native ELF assembler"]
fn paused_interrupt_handle_persists_across_move_and_quarantines_on_kill() {
    let elf = compile_paused_guest(false, false);
    let timeout = Duration::from_secs(5);

    let (entered_tx, entered_rx) = std::sync::mpsc::sync_channel(1);
    let spin_phase = Arc::new(AtomicBool::new(false));
    let spin_flag = spin_phase.clone();
    let mut funcs = HostFunctions::empty();
    funcs
        .register_concurrent_host_function("echo", move |v: Vec<u8>| -> Result<Vec<u8>> {
            if spin_flag.load(Ordering::SeqCst) {
                let _ = entered_tx.try_send(());
            }
            let val = u64::from_le_bytes(v.as_slice().try_into()?);
            Ok((val + 0x1000).to_le_bytes().to_vec())
        })
        .unwrap();
    let tsc_hz = host_tsc_hz();
    funcs
        .register_concurrent_host_function("GetTscHz", move || Ok(tsc_hz))
        .unwrap();

    let mut sb = SandboxBuilder::from_bytes(elf.clone())
        .num_vcpus(2)
        .unwrap()
        .scratch_size(4 << 20)
        .host_functions(funcs)
        .build_kvm_smp(timeout)
        .unwrap();
    let pre_move_handle = sb.interrupt_handle();
    assert_eq!(call_sandbox_pair(&mut sb, CMD_ROUNDTRIP, 0), (1, 1));
    sb.move_kvm_smp().unwrap();
    assert!(!pre_move_handle.dropped());
    assert_eq!(call_sandbox_pair(&mut sb, CMD_ROUNDTRIP, 0), (2, 2));

    spin_phase.store(true, Ordering::SeqCst);
    std::thread::scope(|scope| {
        let killer = pre_move_handle.clone();
        let join =
            scope.spawn(|| sb.call::<Vec<u8>>("step", CMD_INFINITE_SPIN.to_le_bytes().to_vec()));
        entered_rx.recv_timeout(timeout).unwrap();
        std::thread::sleep(Duration::from_millis(10));
        assert!(killer.kill());
        assert!(matches!(
            join.join().unwrap(),
            Err(HyperlightError::ExecutionCanceledByHost())
        ));
    });
    assert!(sb.status().is_unrecoverable());

    let killer_slot: Arc<std::sync::OnceLock<Arc<dyn crate::hypervisor::InterruptHandle>>> =
        Arc::new(std::sync::OnceLock::new());
    let slot_for_guard = killer_slot.clone();
    let kill_in_move = Arc::new(AtomicBool::new(false));
    let kill_flag = kill_in_move.clone();
    let mut funcs2 = register_paused_guest_host_funcs(Arc::new(AtomicUsize::new(0)));
    funcs2
        .register_concurrent_host_function("GetHostFsChunkSize", || Ok(65_536u64))
        .unwrap();

    let mut sb2 = SandboxBuilder::from_bytes(elf.clone())
        .num_vcpus(2)
        .unwrap()
        .scratch_size(4 << 20)
        .host_functions(funcs2)
        .external_resources_quiesced_guard(Arc::new(move || {
            if let Some(h) = slot_for_guard.get()
                && kill_flag.swap(false, Ordering::SeqCst)
            {
                assert!(h.kill());
                assert!(!h.kill());
            }
            true
        }))
        .build_kvm_smp(timeout)
        .unwrap();
    killer_slot.set(sb2.interrupt_handle()).unwrap();
    assert_eq!(call_sandbox_pair(&mut sb2, CMD_ROUNDTRIP, 0), (1, 1));
    kill_in_move.store(true, Ordering::SeqCst);
    assert!(matches!(
        sb2.move_kvm_smp(),
        Err(HyperlightError::ExecutionCanceledByHost())
    ));
    assert!(sb2.status().is_unrecoverable());
    assert!(matches!(
        sb2.call::<Vec<u8>>("step", CMD_ROUNDTRIP.to_le_bytes().to_vec()),
        Err(HyperlightError::UnrecoverableSandbox)
    ));

    let mut funcs3 = register_paused_guest_host_funcs(Arc::new(AtomicUsize::new(0)));
    funcs3
        .register_concurrent_host_function("GetHostFsChunkSize", || Ok(65_536u64))
        .unwrap();
    let mut sb3 = SandboxBuilder::from_bytes(elf.clone())
        .num_vcpus(2)
        .unwrap()
        .scratch_size(4 << 20)
        .host_functions(funcs3)
        .external_resources_quiesced_guard(Arc::new(|| true))
        .build_kvm_smp(timeout)
        .unwrap();
    let token3 = sb3.pause_kvm_smp().unwrap();
    drop(sb3);

    let mut funcs4 = register_paused_guest_host_funcs(Arc::new(AtomicUsize::new(0)));
    funcs4
        .register_concurrent_host_function("GetHostFsChunkSize", || Ok(65_536u64))
        .unwrap();
    let refused = SandboxBuilder::from_bytes(elf)
        .num_vcpus(2)
        .unwrap()
        .scratch_size(4 << 20)
        .host_functions(funcs4)
        .external_resources_quiesced_guard(Arc::new(|| false))
        .restore_paused_kvm_smp(token3, timeout, None, false);
    assert!(matches!(
        refused,
        Err(HyperlightError::InvalidPausedMachine { .. })
    ));
}

struct BatchSlice<'a>(&'a [u8]);

impl ExternalValueSource for BatchSlice<'_> {
    fn take_bytes(&mut self, length: usize) -> anyhow::Result<Vec<u8>> {
        anyhow::ensure!(length <= self.0.len(), "truncated batch argument");
        let (head, rest) = self.0.split_at(length);
        self.0 = rest;
        Ok(head.to_vec())
    }

    fn take_chunks(&mut self, length: usize) -> anyhow::Result<Vec<Bytes>> {
        Ok(vec![Bytes::from(self.take_bytes(length)?)])
    }

    fn finish(&mut self) -> anyhow::Result<()> {
        anyhow::ensure!(self.0.is_empty(), "trailing batch argument bytes");
        Ok(())
    }
}

#[derive(Default)]
struct UnikraftHarnessState {
    stdout: Vec<u8>,
    stderr: Vec<u8>,
    driver_ready: bool,
    call_done: Option<(i32, Vec<u8>)>,
    exited: Option<i32>,
}

struct UnikraftHarness {
    state: Arc<Mutex<UnikraftHarnessState>>,
    env_version: u64,
}

impl UnikraftHarness {
    fn new(initrd_len: u64) -> (Self, HostFunctions) {
        let state = Arc::new(Mutex::new(UnikraftHarnessState::default()));
        let mut funcs = HostFunctions::empty();

        let out_st = state.clone();
        funcs
            .register_concurrent_host_function("HostWrite", move |bytes: Vec<u8>| -> Result<i32> {
                let len = i32::try_from(bytes.len())?;
                out_st.lock().stdout.extend_from_slice(&bytes);
                Ok(len)
            })
            .unwrap();
        let print_st = state.clone();
        funcs
            .register_concurrent_host_function("HostPrint", move |msg: String| -> Result<i32> {
                let bytes = msg.into_bytes();
                let len = i32::try_from(bytes.len())?;
                print_st.lock().stdout.extend_from_slice(&bytes);
                Ok(len)
            })
            .unwrap();
        let err_st = state.clone();
        funcs
            .register_concurrent_host_function(
                "HostWriteErr",
                move |bytes: Vec<u8>| -> Result<i32> {
                    let len = i32::try_from(bytes.len())?;
                    err_st.lock().stderr.extend_from_slice(&bytes);
                    Ok(len)
                },
            )
            .unwrap();

        funcs
            .register_concurrent_host_function("GetCmdLine", || {
                Ok("unikraft-hyperlight /usr/local/bin/hl_pydriver".to_string())
            })
            .unwrap();
        funcs
            .register_concurrent_host_function("GetMounts", || Ok(String::new()))
            .unwrap();
        let budget = ((256u64 << 20) * 3) / 4;
        funcs
            .register_concurrent_host_function("GetPagingBudget", move || Ok(budget))
            .unwrap();
        funcs
            .register_concurrent_host_function("GetInitrdBase", || Ok(KVM_SMP_HIGH_INITRD_GPA))
            .unwrap();
        funcs
            .register_concurrent_host_function("GetInitrdSize", move || Ok(initrd_len))
            .unwrap();
        let exn_top = SCRATCH_TOP_GVA as u64 - SCRATCH_TOP_EXN_STACK_OFFSET + 1;
        funcs
            .register_concurrent_host_function("GetExnStackTop", move || Ok(exn_top))
            .unwrap();
        funcs
            .register_concurrent_host_function("GetWallClockNs", || -> Result<u64> {
                Ok(SystemTime::now()
                    .duration_since(UNIX_EPOCH)?
                    .as_nanos()
                    .try_into()?)
            })
            .unwrap();
        let tsc_hz = host_tsc_hz();
        funcs
            .register_concurrent_host_function("GetTscHz", move || Ok(tsc_hz))
            .unwrap();
        funcs
            .register_concurrent_host_function("GetRandomBytes", |len: u64| -> Result<Vec<u8>> {
                let n = usize::try_from(len.min(4096))?;
                let mut out = vec![0u8; n];
                for b in &mut out {
                    *b = rand::random();
                }
                Ok(out)
            })
            .unwrap();
        funcs
            .register_concurrent_host_function("GetHostFsChunkSize", || Ok(65_536u64))
            .unwrap();
        funcs
            .register_concurrent_host_function("GetEnvVars", || Ok(String::new()))
            .unwrap();
        funcs
            .register_concurrent_host_function("GetResolvConf", || Ok(String::new()))
            .unwrap();
        funcs
            .register_concurrent_host_function("GetResumeState", || -> Result<Vec<u8>> {
                let ns: u64 = SystemTime::now()
                    .duration_since(UNIX_EPOCH)?
                    .as_nanos()
                    .try_into()?;
                let mut state = Vec::with_capacity(16);
                state.extend_from_slice(&ns.to_le_bytes());
                state.extend_from_slice(&0u32.to_le_bytes());
                state.extend_from_slice(&0u32.to_le_bytes());
                Ok(state)
            })
            .unwrap();
        funcs
            .register_concurrent_host_function("ReadStdin", || Ok(Vec::<u8>::new()))
            .unwrap();
        funcs
            .register_concurrent_host_function("ConsoleIsTerminal", |_stream: i32| Ok(0i32))
            .unwrap();

        let yield_st = state.clone();
        funcs
            .register_concurrent_host_function(
                "Yield",
                move |_ns: u64, flags: i32, status: i32, bytes: Vec<u8>| -> Result<i32> {
                    if flags & 2 != 0 {
                        yield_st.lock().call_done = Some((status, bytes));
                    }
                    Ok(0)
                },
            )
            .unwrap();
        let ready_st = state.clone();
        funcs
            .register_concurrent_host_function("DriverReady", move || -> Result<i32> {
                ready_st.lock().driver_ready = true;
                Ok(0)
            })
            .unwrap();
        funcs
            .register_concurrent_host_function("CallStarted", || Ok(0i32))
            .unwrap();
        let done_st = state.clone();
        funcs
            .register_concurrent_host_function(
                "CallDone",
                move |status: i32, bytes: Vec<u8>| -> Result<i32> {
                    done_st.lock().call_done = Some((status, bytes));
                    Ok(0)
                },
            )
            .unwrap();
        funcs
            .register_concurrent_host_function("CallRejected", || -> Result<i32> {
                Err(new_error!("guest rejected call"))
            })
            .unwrap();
        let exit_st = state.clone();
        funcs
            .register_concurrent_host_function("Exited", move |status: i32| -> Result<i32> {
                exit_st.lock().exited = Some(status);
                Ok(0)
            })
            .unwrap();
        funcs
            .register_concurrent_host_function(
                "HostCall",
                |_name: String, _args: Vec<u8>| -> Result<Vec<u8>> {
                    Err(new_error!("unexpected HostCall"))
                },
            )
            .unwrap();
        funcs
            .register_concurrent_host_function("AsyncHostCallInit", |version: u64| -> Result<u64> {
                assert_eq!(version, 1);
                Ok(1)
            })
            .unwrap();
        funcs
            .register_concurrent_host_function(
                "AsyncHostCallBatch",
                |_bytes: Vec<u8>| -> Result<Vec<u8>> {
                    Err(new_error!("unexpected direct AsyncHostCallBatch"))
                },
            )
            .unwrap();

        (
            Self {
                state,
                env_version: 1,
            },
            funcs,
        )
    }

    fn process_halt_report(&self, mut report: &[u8]) -> Result<Option<Vec<u8>>> {
        if report.is_empty() {
            return Ok(None);
        }
        let take_u32 = |s: &mut &[u8]| -> Result<usize> {
            let (head, rest) = s
                .split_at_checked(4)
                .ok_or_else(|| new_error!("truncated halt report u32"))?;
            *s = rest;
            Ok(u32::from_le_bytes(head.try_into().unwrap()) as usize)
        };
        if take_u32(&mut report)? != 1 {
            return Err(new_error!("unsupported halt report version"));
        }
        let (ns_bytes, rest) = report
            .split_at_checked(8)
            .ok_or_else(|| new_error!("truncated halt report ns"))?;
        let ns = u64::from_le_bytes(ns_bytes.try_into().unwrap());
        report = rest;
        let flags = take_u32(&mut report)? as i32;
        let status = take_u32(&mut report)? as i32;
        let result_len = take_u32(&mut report)?;
        let batch_len = take_u32(&mut report)?;
        let count = take_u32(&mut report)?;
        let (result, rest) = report
            .split_at_checked(result_len)
            .ok_or_else(|| new_error!("truncated halt report result"))?;
        let (batch, ids_bytes) = rest
            .split_at_checked(batch_len)
            .ok_or_else(|| new_error!("truncated halt report batch"))?;
        if ids_bytes.len() != count * 8 {
            return Err(new_error!("mismatched halt report IDs"));
        }
        if flags & 2 != 0 {
            self.state.lock().call_done = Some((status, result.to_vec()));
        }
        if batch.is_empty() {
            if self.state.lock().call_done.is_none() {
                if ns == 0 {
                    return Err(new_error!(
                        "guest halted idle without timer, async batch, or CallDone"
                    ));
                }
                std::thread::sleep(Duration::from_nanos(ns.min(50_000_000)));
            }
            return Ok(None);
        }

        let mut b = batch;
        if take_u32(&mut b)? != 2 {
            return Err(new_error!("unsupported async batch version"));
        }
        let req_count = take_u32(&mut b)?;
        let cancel_count = take_u32(&mut b)?;
        if req_count != count {
            return Err(new_error!("async batch count mismatch"));
        }
        let mut step_async_payload = Vec::new();
        step_async_payload.extend_from_slice(&1u32.to_le_bytes());
        step_async_payload.extend_from_slice(&(req_count as u32).to_le_bytes());

        for idx in 0..req_count {
            let length = take_u32(&mut b)?;
            let control = take_u32(&mut b)?;
            let (rec, rest) = b
                .split_at_checked(length)
                .ok_or_else(|| new_error!("truncated async batch record"))?;
            b = rest;
            let mut batch_mux = Mux::new(Side::Host, DEFAULT_WINDOW);
            let call = FunctionCall::decode(
                &rec[..control],
                &mut BatchSlice(&rec[control..]),
                &mut batch_mux,
            )
            .map_err(|e| new_error!("decode batch FunctionCall: {e}"))?;
            let id = u64::from_le_bytes(ids_bytes[idx * 8..(idx + 1) * 8].try_into().unwrap());
            let params = call.parameters;
            let reply = match call.function_name.as_str() {
                "HostWrite" | "HostWriteErr" => {
                    let Some(Value::VecBytes(data)) = params.first() else {
                        return Err(new_error!("invalid batched write params"));
                    };
                    let written = i32::try_from(data.len())?;
                    if call.function_name == "HostWrite" {
                        self.state.lock().stdout.extend_from_slice(data);
                    } else {
                        self.state.lock().stderr.extend_from_slice(data);
                    }
                    let mut r = vec![0u8];
                    r.extend_from_slice(&written.to_le_bytes());
                    r
                }
                "ConsoleIsTerminal" => {
                    let mut r = vec![0u8];
                    r.extend_from_slice(&0i32.to_le_bytes());
                    r
                }
                "ReadStdin" => {
                    let mut r = vec![0u8];
                    r.extend_from_slice(&0i32.to_le_bytes());
                    r
                }
                "GetRandomBytes" => {
                    let Some(Value::ULong(len)) = params.first() else {
                        return Err(new_error!("invalid batched entropy params"));
                    };
                    let n = usize::try_from((*len).min(4096))?;
                    let mut r = vec![0u8; 1 + n];
                    for byte in &mut r[1..] {
                        *byte = rand::random();
                    }
                    r
                }
                other => return Err(new_error!("unsupported batched call {other}")),
            };
            step_async_payload.extend_from_slice(&id.to_le_bytes());
            step_async_payload.extend_from_slice(&(reply.len() as u32).to_le_bytes());
            step_async_payload.extend_from_slice(&reply);
        }
        if b.len() != cancel_count * 8 {
            return Err(new_error!("unexpected trailing async batch bytes"));
        }
        Ok(Some(step_async_payload))
    }

    fn drive_to_done(&self, sb: &mut Sandbox, initial_report: Vec<u8>) -> Result<Vec<u8>> {
        let mut next_async = self.process_halt_report(&initial_report)?;
        for _ in 0..256 {
            if let Some((status, res)) = self.state.lock().call_done.take() {
                if status != 0 {
                    let out = String::from_utf8_lossy(&self.state.lock().stdout).into_owned();
                    let err = String::from_utf8_lossy(&self.state.lock().stderr).into_owned();
                    return Err(new_error!(
                        "guest call failed status={status} stdout={out:?} stderr={err:?}"
                    ));
                }
                return Ok(res);
            }
            if let Some(code) = self.state.lock().exited {
                return Err(new_error!("guest unexpectedly exited with {code}"));
            }
            let report: Vec<u8> = if let Some(batch_reply) = next_async.take() {
                sb.call("step_async", (batch_reply,))?
            } else {
                sb.call("step", ())?
            };
            next_async = self.process_halt_report(&report)?;
        }
        Err(new_error!("exceeded step limit waiting for CallDone"))
    }

    fn exec_code(&self, sb: &mut Sandbox, code: &str) -> Result<()> {
        self.state.lock().call_done = None;
        let report: Vec<u8> = sb.call("Exec", (code.to_string(), self.env_version))?;
        let _ = self.drive_to_done(sb, report)?;
        Ok(())
    }

    fn call_fn(&self, sb: &mut Sandbox, func: &str, input: &str) -> Result<String> {
        self.state.lock().call_done = None;
        let report: Vec<u8> = sb.call(
            "Call",
            (func.to_string(), input.to_string(), self.env_version),
        )?;
        let bytes = self.drive_to_done(sb, report)?;
        Ok(String::from_utf8(bytes)?)
    }
}

fn unikraft_builder(
    elf: Vec<u8>,
    elf_sha256: [u8; 32],
    funcs: HostFunctions,
    quiesced: Arc<AtomicBool>,
) -> SandboxBuilder {
    let msg_overhead = MsgHeader::SIZE + 4096;
    let g2h_half_pages = (64 * 1024 + msg_overhead).div_ceil(PAGE_SIZE);
    let g2h_pool_pages = 2 * g2h_half_pages;
    let h2g_buffer_size = 32 * 1024;
    let h2g_pool_pages =
        SandboxBuilder::DEFAULT_HOST_TO_GUEST_QUEUE_SIZE * h2g_buffer_size / PAGE_SIZE;

    SandboxBuilder::from_bytes(elf)
        .scratch_size(256 << 20)
        .guest_to_host_pool_pages(g2h_pool_pages)
        .host_to_guest_buffer_size(h2g_buffer_size)
        .host_to_guest_pool_pages(h2g_pool_pages)
        .num_vcpus(2)
        .unwrap()
        .host_functions(funcs)
        .stopped_move_profile(StoppedMoveGuestProfile::from_elf_sha256(elf_sha256))
        .external_resources_quiesced_guard(Arc::new(move || quiesced.load(Ordering::SeqCst)))
}

#[test]
#[ignore = "requires Linux x86-64 KVM, HL_UNIKRAFT_ELFLOADER, and HL_UNIKRAFT_INITRD"]
fn unikraft_elfloader_live_move_and_cold_restore() {
    let elf_path =
        std::env::var_os("HL_UNIKRAFT_ELFLOADER").expect("HL_UNIKRAFT_ELFLOADER required");
    let initrd_path = std::env::var_os("HL_UNIKRAFT_INITRD").expect("HL_UNIKRAFT_INITRD required");
    let elf = std::fs::read(&elf_path).unwrap();
    let initrd = std::fs::read(&initrd_path).unwrap();

    let parse_hex_or_dec = |key: &str, default: u64| -> u64 {
        std::env::var(key)
            .ok()
            .map(|s| {
                let s = s.trim();
                s.strip_prefix("0x")
                    .or_else(|| s.strip_prefix("0X"))
                    .map_or_else(
                        || s.parse::<u64>().unwrap(),
                        |h| u64::from_str_radix(h, 16).unwrap(),
                    )
            })
            .unwrap_or(default)
    };
    let expected_elf_sha256 = std::env::var("HL_UNIKRAFT_ELFLOADER_SHA256")
        .unwrap_or_else(|_| UNIKRAFT_ELFLOADER_SHA256.into());
    let expected_elf_len = parse_hex_or_dec("HL_UNIKRAFT_ELFLOADER_LEN", 978_504) as usize;
    let expected_initrd_sha256 = std::env::var("HL_UNIKRAFT_INITRD_SHA256")
        .unwrap_or_else(|_| UNIKRAFT_INITRD_SHA256.into());
    let expected_initrd_len = parse_hex_or_dec("HL_UNIKRAFT_INITRD_LEN", 71_412_736) as usize;
    let expected_ap_resume_rip =
        parse_hex_or_dec("HL_UNIKRAFT_AP_RESUME_RIP", UNIKRAFT_AP_RESUME_RIP);
    let expected_ap1_resume_rsp =
        parse_hex_or_dec("HL_UNIKRAFT_AP1_RESUME_RSP", UNIKRAFT_AP1_RESUME_RSP);
    let smp_cpu1_ack_off =
        parse_hex_or_dec("HL_UNIKRAFT_SMP_CPU1_ACK_OFF", 0x1fdfc0 - 0x4000) as usize;
    let smp_gen_off = parse_hex_or_dec("HL_UNIKRAFT_SMP_GEN_OFF", 0x1fe180 - 0x4000) as usize;

    let elf_digest: [u8; 32] = Sha256::digest(&elf).into();
    let initrd_digest: [u8; 32] = Sha256::digest(&initrd).into();
    assert_eq!(hex::encode(elf_digest), expected_elf_sha256);
    assert_eq!(elf.len(), expected_elf_len);
    assert_eq!(hex::encode(initrd_digest), expected_initrd_sha256);
    assert_eq!(initrd.len(), expected_initrd_len);

    let sealed_initrd = crate::SealedKvmSmpInitrd::from_file(&initrd_path).unwrap();
    assert_eq!(sealed_initrd.orig_len(), initrd.len());
    assert_eq!(
        sealed_initrd.padded_len(),
        expected_initrd_len.next_multiple_of(hyperlight_common::vmem::PAGE_SIZE)
    );
    assert_eq!(
        sealed_initrd.padded_sha256(),
        crate::SealedKvmSmpInitrd::new(&initrd)
            .unwrap()
            .padded_sha256()
    );

    let timeout = Duration::from_secs(30);
    let quiesced = Arc::new(AtomicBool::new(true));
    let (harness, funcs) = UnikraftHarness::new(initrd.len() as u64);

    let t_boot0 = Instant::now();
    let mut sb = unikraft_builder(elf.clone(), elf_digest, funcs, quiesced.clone())
        .build_kvm_smp_with_sealed_initrd(
            timeout,
            Some((KVM_SMP_HIGH_INITRD_GPA, sealed_initrd.clone())),
            true,
        )
        .unwrap();
    let startup_dur = t_boot0.elapsed();
    assert!(
        harness.state.lock().driver_ready,
        "hl_pydriver must report DriverReady during boot"
    );

    assert!(sb.snapshot().is_err());
    assert!(sb.status().is_ready());

    quiesced.store(false, Ordering::SeqCst);
    assert!(matches!(
        sb.pause_kvm_smp(),
        Err(HyperlightError::InvalidPausedMachine { .. })
    ));
    assert!(sb.status().is_ready());
    quiesced.store(true, Ordering::SeqCst);

    let py_setup = r#"
import mmap, os, threading, time

HISTORY = []

def step_work(raw):
    tag = int(raw)
    squares = []
    lock = threading.Lock()
    def worker(k):
        m = mmap.mmap(-1, 65536)
        m[0:8] = b"hlmove01"
        time.sleep(0.002)
        assert m[0:8] == b"hlmove01"
        m.close()
        with lock:
            squares.append(k * k)
    ts = [threading.Thread(target=worker, args=(k,)) for k in range(4)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    HISTORY.append(tag)
    return {
        "sum": sum(squares),
        "affinity": sorted(os.sched_getaffinity(0)),
        "history": list(HISTORY),
        "mono_ns": time.monotonic_ns(),
    }
"#;
    harness.exec_code(&mut sb, py_setup).unwrap();

    let r1: serde_json::Value =
        serde_json::from_str(&harness.call_fn(&mut sb, "step_work", "101").unwrap()).unwrap();
    assert_eq!(r1["sum"], serde_json::json!(14));
    assert_eq!(r1["affinity"], serde_json::json!([0, 1]));
    assert_eq!(r1["history"], serde_json::json!([101]));
    let mono1 = r1["mono_ns"].as_u64().unwrap();

    let t_move0 = Instant::now();
    sb.move_kvm_smp().unwrap();
    let inplace_move_dur = t_move0.elapsed();

    let r2: serde_json::Value =
        serde_json::from_str(&harness.call_fn(&mut sb, "step_work", "202").unwrap()).unwrap();
    assert_eq!(r2["sum"], serde_json::json!(14));
    assert_eq!(r2["affinity"], serde_json::json!([0, 1]));
    assert_eq!(r2["history"], serde_json::json!([101, 202]));
    let mono2 = r2["mono_ns"].as_u64().unwrap();
    assert!(mono2 > mono1);

    let t_cap0 = Instant::now();
    let paused = sb.pause_kvm_smp().unwrap();
    let capture_dur = t_cap0.elapsed();

    assert_eq!(paused.num_vcpus(), 2);
    let (meta_bytes, img_bytes, scratch_bytes) = paused.serialized_byte_sizes().unwrap();
    let (nz_img_pages, nz_scratch_pages, ap1_cont, ack1_pre, gen_pre) = {
        let inner = paused.inner_ref().unwrap();
        let mut ack_buf = [0u8; 8];
        let mut gen_buf = [0u8; 8];
        inner
            .image
            .read_exact_at(smp_cpu1_ack_off, &mut ack_buf)
            .unwrap();
        inner
            .image
            .read_exact_at(smp_gen_off, &mut gen_buf)
            .unwrap();
        (
            inner.image.nonzero_page_count(),
            inner.scratch.nonzero_page_count(),
            inner.config.kvm_vcpus()[1].continuation,
            u64::from_le_bytes(ack_buf),
            u64::from_le_bytes(gen_buf),
        )
    };
    assert!(
        scratch_bytes < (64 << 20),
        "sparse 256 MiB scratch blob must elide zero pages: got {scratch_bytes} B"
    );
    assert!(
        gen_pre > 0 && ack1_pre > 0,
        "AP1 must have acknowledged pre-pause shootdowns"
    );
    let (resume_rip, resume_rsp, _) = ap1_cont
        .ap_resume_tuple()
        .expect("expected AP1 continuation");
    assert_eq!(
        resume_rip, expected_ap_resume_rip,
        "AP1 warm entry must point to hl_smp_ap_resume"
    );
    assert_eq!(
        resume_rsp, expected_ap1_resume_rsp,
        "AP1 stack must point to top of ap_boot_stack[1]"
    );

    drop(sb);

    let quiesced2 = Arc::new(AtomicBool::new(true));
    let (mut harness2, funcs2) = UnikraftHarness::new(initrd.len() as u64);
    harness2.env_version = harness.env_version;

    let t_rest0 = Instant::now();
    let mut cold = unikraft_builder(elf.clone(), elf_digest, funcs2, quiesced2)
        .restore_paused_kvm_smp_with_sealed_initrd(
            paused,
            timeout,
            Some((KVM_SMP_HIGH_INITRD_GPA, sealed_initrd)),
            true,
        )
        .unwrap();
    let restore_dur = t_rest0.elapsed();

    let t_post0 = Instant::now();
    let r3: serde_json::Value =
        serde_json::from_str(&harness2.call_fn(&mut cold, "step_work", "303").unwrap()).unwrap();
    let post_call_dur = t_post0.elapsed();
    assert_eq!(r3["sum"], serde_json::json!(14));
    assert_eq!(r3["affinity"], serde_json::json!([0, 1]));
    assert_eq!(r3["history"], serde_json::json!([101, 202, 303]));
    let mono3 = r3["mono_ns"].as_u64().unwrap();
    assert!(mono3 > mono2);

    let r4: serde_json::Value =
        serde_json::from_str(&harness2.call_fn(&mut cold, "step_work", "404").unwrap()).unwrap();
    assert_eq!(r4["sum"], serde_json::json!(14));
    assert_eq!(r4["affinity"], serde_json::json!([0, 1]));
    assert_eq!(r4["history"], serde_json::json!([101, 202, 303, 404]));
    let mono4 = r4["mono_ns"].as_u64().unwrap();
    assert!(mono4 > mono3);

    let paused_final = cold.pause_kvm_smp().unwrap();
    let (ack1_post, gen_post) = {
        let inner = paused_final.inner_ref().unwrap();
        let mut ack_buf = [0u8; 8];
        let mut gen_buf = [0u8; 8];
        inner
            .image
            .read_exact_at(smp_cpu1_ack_off, &mut ack_buf)
            .unwrap();
        inner
            .image
            .read_exact_at(smp_gen_off, &mut gen_buf)
            .unwrap();
        (u64::from_le_bytes(ack_buf), u64::from_le_bytes(gen_buf))
    };
    assert!(
        gen_post > gen_pre && ack1_post > ack1_pre && (gen_pre..=gen_post).contains(&ack1_post),
        "AP1 must execute hl_smp_ap_resume (0x17e00) -> ukplat_smp_poll on cold-restored VM: \
         pre=({ack1_pre}/{gen_pre}) post=({ack1_post}/{gen_post})"
    );
    drop(paused_final);

    let exit_stats = cold.kvm_smp_exit_stats().unwrap();
    eprintln!(
        "PAUSED_E2E_UNIKRAFT startup_ms={:.3} capture_ms={:.3} restore_ms={:.3} inplace_move_ms={:.3} \
         post_restore_call_ms={:.3} meta_bytes={} image_bytes={} scratch_bytes={} total_bytes={} \
         nonzero_image_pages={} nonzero_scratch_pages={} smp_ack1_pre={} smp_ack1_post={} ap1_cont={:?} \
         cold_host_calls={} cold_vm_exits={} cold_virtq_exits={} cold_ipi_exits={} cold_park_exits={} \
         cold_dormant_ap_epochs={}",
        startup_dur.as_secs_f64() * 1e3,
        capture_dur.as_secs_f64() * 1e3,
        restore_dur.as_secs_f64() * 1e3,
        inplace_move_dur.as_secs_f64() * 1e3,
        post_call_dur.as_secs_f64() * 1e3,
        meta_bytes,
        img_bytes,
        scratch_bytes,
        meta_bytes + img_bytes + scratch_bytes,
        nz_img_pages,
        nz_scratch_pages,
        ack1_pre,
        ack1_post,
        ap1_cont,
        exit_stats.host_calls,
        exit_stats.vm_exits,
        exit_stats.virtq_notify_exits,
        exit_stats.send_ipi_exits,
        exit_stats.park_vcpu_exits,
        exit_stats.dormant_ap_epochs,
    );
}

#[test]
#[ignore = "requires Linux x86-64 KVM and a native ELF assembler"]
fn paused_steal_time_sched_yield_and_user_scratch_across_move() {
    use std::process::Command;
    use std::sync::atomic::AtomicU32;

    use crate::sandbox::snapshot::paused::{MSR_KVM_STEAL_TIME, PAUSED_MACHINE_FORMAT_VERSION};

    let dir = tempfile::tempdir().unwrap();
    let mut buf = Vec::new();
    {
        let mut mux = Mux::new(Side::Host, DEFAULT_WINDOW);
        let res = FunctionCallResult::new(Ok(smallvec![Value::UInt(0x57ea_1001)]));
        let pending = PendingMessage::new_result(res, 1, &mut mux).unwrap();
        let msg = pending.encode(&mut buf).unwrap();
        std::fs::write(
            dir.path().join("reply_steal.bin"),
            msg.chunks().flatten().copied().collect::<Vec<_>>(),
        )
        .unwrap();
        drop(msg);
        pending.settle(Ok(())).unwrap();
    }

    let asm = r#"
.section .note.hyperlight-features,"a",@note
.balign 4
.long 11, 16, 2
.asciz "Hyperlight"
.balign 4
.quad 5
.long 8, 0

.text
.global _start, ap_entry, _hyperlight_ap_resume, dispatch, bsp_halt_init, bsp_halt_call
_start:
    lea bsp_stack_top(%rip), %rsp
    lea bsp_tables(%rip), %rdi
    call setup_tables
    call c_bsp_boot
    ud2

dispatch:
    lea bsp_tables(%rip), %rdi
    call setup_tables
    call c_bsp_call
    ud2

bsp_halt_init:
    mov %rsi, %rsp
    mov %edi, %eax
    outl %eax, $108
    ud2

bsp_halt_call:
    xor %eax, %eax
    outl %eax, $108
    ud2

ap_entry:
    mov %rdi, %r12
    lea ap_tables(%rip), %rdi
    imul $4352, %r12, %rax
    add %rax, %rdi
    call setup_tables
    mov %r12, %rdi
    call c_ap_boot
    ud2

_hyperlight_ap_resume:
    mov %cr3, %rax
    mov %rax, %cr3
    call c_ap_check_steal_msr
    sti
    nop
    cli
    xor %eax, %eax
    outl %eax, $112
    jmp _hyperlight_ap_resume

setup_tables:
    movabs $0x00af9b000000ffff, %rax
    mov %rax, 8(%rdi)
    movabs $0x00cf93000000ffff, %rax
    mov %rax, 16(%rdi)
    lea 64(%rdi), %rax
    movw $103, 24(%rdi)
    mov %ax, 26(%rdi)
    shr $16, %rax
    mov %al, 28(%rdi)
    movb $0x89, 29(%rdi)
    mov %ah, 31(%rdi)
    shr $16, %rax
    mov %eax, 32(%rdi)
    movw $104, 166(%rdi)
    sub $16, %rsp
    movw $39, (%rsp)
    mov %rdi, 2(%rsp)
    lgdt (%rsp)
    mov $16, %eax
    mov %ax, %ds
    mov %ax, %es
    mov %ax, %ss
    mov $24, %eax
    ltr %ax
    lea 256(%rdi), %rdi
    lea on_f1(%rip), %rax
    mov %ax, 0xf10(%rdi)
    movw $8, 0xf12(%rdi)
    movb $0x8e, 0xf15(%rdi)
    shr $16, %rax
    mov %ax, 0xf16(%rdi)
    shr $16, %rax
    mov %eax, 0xf18(%rdi)

    lea on_f4(%rip), %rax
    mov %ax, 0xf40(%rdi)
    movw $8, 0xf42(%rdi)
    movb $0x8e, 0xf45(%rdi)
    shr $16, %rax
    mov %ax, 0xf46(%rdi)
    shr $16, %rax
    mov %eax, 0xf48(%rdi)

    movw $4095, (%rsp)
    mov %rdi, 2(%rsp)
    lidt (%rsp)
    add $16, %rsp
    pushq $8
    lea 1f(%rip), %rax
    push %rax
    lretq
1:
    ret

on_f1:
    lock incl ap_wake_irqs(%rip)
    push %rax
    mov $0xfee000b0, %eax
    movl $0, (%rax)
    pop %rax
    iretq

on_f4:
    lock incl bsp_f4_irqs(%rip)
    push %rax
    mov $0xfee000b0, %eax
    movl $0, (%rax)
    pop %rax
    iretq

.section .rodata
.global reply_steal, reply_steal_len
reply_steal: .incbin "reply_steal.bin"
reply_steal_end:
.balign 4
reply_steal_len: .long reply_steal_end - reply_steal

.data
.global ap_wake_irqs, bsp_f4_irqs
.balign 4
ap_wake_irqs: .long 0
bsp_f4_irqs: .long 0

.bss
.balign 16
.global stacks, bsp_stack_top
stacks: .skip 8 * 4096
.skip 8192
bsp_stack_top:
.balign 64
bsp_tables: .skip 4352
ap_tables: .skip 8 * 4352
"#;

    let c_src = r#"
#include <stdint.h>

#define META_TOP_END UINT64_C(0xfffffffffffff000)
#define SCRATCH_OFFSET UINT64_C(0xffffffeffffff000)
#define STEAL_OFF_BSP UINT64_C(0x20000)
#define STEAL_OFF_AP1 UINT64_C(0x20040)
#define RING_OFF      UINT64_C(0x22000)
#define MSR_KVM_STEAL_TIME 0x4b564d03u
#define KVM_HC_SCHED_YIELD 11u

extern const unsigned char reply_steal[];
extern const uint32_t reply_steal_len;
extern volatile uint32_t ap_wake_irqs;
extern volatile uint32_t bsp_f4_irqs;
extern void ap_entry(void);
extern void _hyperlight_ap_resume(void);
extern void dispatch(void);
extern void bsp_halt_init(uint64_t entry, uint64_t sp) __attribute__((noreturn));
extern void bsp_halt_call(void) __attribute__((noreturn));
extern unsigned char stacks[];
extern unsigned char bsp_stack_top[];

struct desc { uint64_t addr; uint32_t len; uint16_t id, flags; };

static volatile uint32_t ap_booted;
static volatile uint32_t ap_resume_checks;
static volatile uint32_t pv_features;
static volatile uint32_t call_idx;
static volatile uint32_t h2g_slot;
static volatile uint32_t g2h_slot;
static volatile uint32_t g2h_phase = 0x80;
static uint64_t percpu_slots[8];

static inline void outl_port(uint16_t port, uint32_t val) {
    __asm__ volatile ("outl %0, %1" :: "a"(val), "Nd"(port) : "memory");
}
static inline void wrmsr64(uint32_t msr, uint64_t val) {
    uint32_t lo = (uint32_t)val, hi = (uint32_t)(val >> 32);
    __asm__ volatile ("wrmsr" :: "c"(msr), "a"(lo), "d"(hi) : "memory");
}
static inline uint64_t rdmsr64(uint32_t msr) {
    uint32_t lo, hi;
    __asm__ volatile ("rdmsr" : "=a"(lo), "=d"(hi) : "c"(msr));
    return ((uint64_t)hi << 32) | lo;
}
static inline void cpuid_leaf(uint32_t leaf, uint32_t *a, uint32_t *b, uint32_t *c, uint32_t *d) {
    uint32_t idx = 0;
    __asm__ volatile ("cpuid" : "=a"(*a), "=b"(*b), "=c"(*c), "=d"(*d) : "a"(leaf), "c"(idx));
}
static inline void kvm_sched_yield(uint64_t apic_id) {
    uint64_t nr = KVM_HC_SCHED_YIELD;
    __asm__ volatile ("vmcall" : "+a"(nr) : "b"(apic_id) : "rcx", "memory");
    if (nr != 0)
        __builtin_trap();
}

static uint64_t meta(unsigned off) {
    return *(const uint64_t *)(META_TOP_END - off);
}
static uint64_t scratch_base_gpa(void) {
    return UINT64_C(0x1000000000) - meta(0x08);
}
static uint64_t align_up(uint64_t n, unsigned a) {
    return (n + a - 1) & -(uint64_t)a;
}
static uint64_t arena(void) { return meta(0x38) + SCRATCH_OFFSET; }
static uint64_t ring_stride(unsigned off) { return align_up(16 * meta(off) + 8, 16); }
static uint64_t start_offset(void) {
    return align_up(meta(0x70) * ring_stride(0x40) + ring_stride(0x58), 64);
}
static uintptr_t start_block(unsigned id) {
    return arena() + start_offset() + 64 * id;
}
static volatile uint64_t *ipi_ctl_ptr(unsigned id) {
    return (volatile uint64_t *)(start_block(0) + 64 * meta(0x70) + 64 * (uint64_t)id);
}

void c_ap_check_steal_msr(void) {
    uint64_t expected = (scratch_base_gpa() + STEAL_OFF_AP1) | 1;
    if (rdmsr64(MSR_KVM_STEAL_TIME) != expected)
        __builtin_trap();
    __atomic_add_fetch(&ap_resume_checks, 1, __ATOMIC_ACQ_REL);
}

void c_ap_boot(uint64_t id) {
    (void)id;
    uint64_t ap_gpa = scratch_base_gpa() + STEAL_OFF_AP1;
    wrmsr64(MSR_KVM_STEAL_TIME, ap_gpa | 1);
    if (rdmsr64(MSR_KVM_STEAL_TIME) != (ap_gpa | 1))
        __builtin_trap();
    __atomic_store_n(&ap_booted, 1, __ATOMIC_RELEASE);
    ipi_ctl_ptr(1)[2] = 0;
    outl_port(112, 0);
    __builtin_trap();
}

void c_bsp_boot(void) {
    uint32_t a, b, c, d;
    cpuid_leaf(0x40000000u, &a, &b, &c, &d);
    /* "KVMKVMKVM\0\0\0" */
    if (b != 0x4b4d564bu || c != 0x564b4d56u || d != 0x0000004du)
        __builtin_trap();
    cpuid_leaf(0x40000001u, &a, &b, &c, &d);
    /* KVM_FEATURE_STEAL_TIME (bit 5) must be set; KVM_FEATURE_PV_UNHALT (bit 7) masked out! */
    if ((a & (1u << 5)) == 0 || (a & (1u << 7)) != 0)
        __builtin_trap();
    __atomic_store_n(&pv_features, a, __ATOMIC_RELEASE);

    uint64_t bsp_gpa = scratch_base_gpa() + STEAL_OFF_BSP;
    wrmsr64(MSR_KVM_STEAL_TIME, bsp_gpa | 1);
    if (rdmsr64(MSR_KVM_STEAL_TIME) != (bsp_gpa | 1))
        __builtin_trap();

    /* Initialize synthetic HostSockRing slot in user scratch. */
    volatile uint32_t *ring_hdr =
        (volatile uint32_t *)(scratch_base_gpa() + RING_OFF + SCRATCH_OFFSET);
    ring_hdr[0] = 0x48535247u; /* "HSRG" */
    ring_hdr[1] = 1u;

    volatile uint64_t *blk = (volatile uint64_t *)start_block(1);
    blk[0] = (uint64_t)(uintptr_t)ap_entry;
    blk[1] = (uint64_t)(uintptr_t)_hyperlight_ap_resume;
    blk[2] = (uint64_t)(uintptr_t)(stacks + 4096);
    blk[3] = (uint64_t)(uintptr_t)&percpu_slots[1];
    blk[4] = 0;
    outl_port(110, 1);

    while (!__atomic_load_n(&ap_booted, __ATOMIC_ACQUIRE))
        __asm__ volatile ("pause" ::: "memory");

    if (a & (1u << 13))
        kvm_sched_yield(1);

    uint64_t ring = arena() + ring_stride(0x40);
    volatile struct desc *q = (volatile struct desc *)ring;
    uint64_t pool = arena() + align_up(start_offset() + 128 * meta(0x70), 4096) + meta(0x48) * 4096;
    unsigned cap = (unsigned)meta(0x58);
    if (cap > 8) cap = 8;
    for (unsigned i = 0; i < cap; ++i) {
        q[i].addr = pool + i * meta(0x68);
        q[i].len = meta(0x68);
        q[i].id = i;
        __atomic_store_n(&q[i].flags, 0x82, __ATOMIC_RELEASE);
    }
    *(volatile uint64_t *)align_up(ring + 16 * meta(0x58) + 8, 8) = 1;
    bsp_halt_init((uint64_t)(uintptr_t)dispatch, (uint64_t)(uintptr_t)bsp_stack_top);
}

void c_bsp_call(void) {
    unsigned idx = call_idx++;
    /* Verify BSP MSR_KVM_STEAL_TIME survives across calls and PausedMachine moves! */
    uint64_t expected_bsp = (scratch_base_gpa() + STEAL_OFF_BSP) | 1;
    if (rdmsr64(MSR_KVM_STEAL_TIME) != expected_bsp)
        __builtin_trap();

    /* Wake AP 1 so AP 1 also verifies its MSR_KVM_STEAL_TIME on warm resume! */
    uint32_t prev_checks = __atomic_load_n(&ap_resume_checks, __ATOMIC_ACQUIRE);
    outl_port(111, (0xf1u << 16) | 1u);
    unsigned spins = 0;
    while (__atomic_load_n(&ap_resume_checks, __ATOMIC_ACQUIRE) == prev_checks) {
        __asm__ volatile ("pause" ::: "memory");
        if ((++spins & 63u) == 0 && (__atomic_load_n(&pv_features, __ATOMIC_RELAXED) & (1u << 13)))
            kvm_sched_yield(1);
    }

    unsigned slot = h2g_slot;
    uint64_t ring = arena() + ring_stride(0x40);
    volatile struct desc *h2g = (volatile struct desc *)ring;
    uint64_t pool = arena() + align_up(start_offset() + 128 * meta(0x70), 4096);
    const volatile unsigned char *in =
        (const volatile unsigned char *)(pool + meta(0x48) * 4096 + slot * meta(0x68));
    uint32_t cid = *(const volatile uint32_t *)(in + 4);
    uint16_t old_flags = __atomic_load_n(&h2g[slot].flags, __ATOMIC_ACQUIRE);
    __atomic_store_n(&h2g[slot].flags, (old_flags & 0x8000) ? 0x8080 : 0x0000, __ATOMIC_RELEASE);
    unsigned cap = (unsigned)meta(0x58);
    if (cap > 8) cap = 8;
    h2g_slot = (slot + 1) % cap;

    /* Wait for host background thread to write ring_hdr[2] == idx + 1 and wake BSP via 0xf4. */
    volatile uint32_t *ring_hdr =
        (volatile uint32_t *)(scratch_base_gpa() + RING_OFF + SCRATCH_OFFSET);
    ipi_ctl_ptr(0)[2] = 0;
    __asm__ volatile ("cli" ::: "memory");
    while (__atomic_load_n(&ring_hdr[2], __ATOMIC_ACQUIRE) < idx + 1) {
        outl_port(112, 0);
        __asm__ volatile ("sti; nop; cli" ::: "memory");
    }
    __atomic_store_n(&ring_hdr[3], 0xac00u + idx + 1, __ATOMIC_RELEASE);

    unsigned g_cap = (unsigned)meta(0x40);
    unsigned r_slot = g2h_slot;
    volatile struct desc *g2h = (volatile struct desc *)arena() + r_slot;
    volatile unsigned char *out = (volatile unsigned char *)pool;
    for (unsigned j = 0; j < reply_steal_len; ++j)
        out[j] = reply_steal[j];
    *(volatile uint32_t *)(out + 4) = cid;
    g2h->addr = pool;
    g2h->len = reply_steal_len;
    g2h->id = r_slot;
    __atomic_store_n(&g2h->flags, (uint16_t)g2h_phase, __ATOMIC_RELEASE);
    if (r_slot + 1 == g_cap) {
        g2h_slot = 0;
        g2h_phase ^= 0x8080;
    } else {
        g2h_slot = r_slot + 1;
    }
    bsp_halt_call();
}
"#;

    std::fs::write(dir.path().join("boot.S"), asm).unwrap();
    std::fs::write(dir.path().join("guest.c"), c_src).unwrap();
    let elf_out = dir.path().join("steal_move.elf");
    let st = Command::new("cc")
        .current_dir(dir.path())
        .args([
            "-O2",
            "-ffreestanding",
            "-fno-pie",
            "-fno-stack-protector",
            "-mno-red-zone",
            "-nostdlib",
            "-static",
            "-no-pie",
            "-Wl,--build-id=none",
            "-o",
        ])
        .arg(&elf_out)
        .arg("boot.S")
        .arg("guest.c")
        .output()
        .unwrap();
    assert!(
        st.status.success(),
        "cc failed: {}",
        String::from_utf8_lossy(&st.stderr)
    );
    let elf = std::fs::read(&elf_out).unwrap();

    let timeout = Duration::from_secs(5);
    let make_funcs = || {
        let mut f = HostFunctions::empty();
        let tsc_hz = host_tsc_hz();
        f.register_concurrent_host_function("GetTscHz", move || Ok(tsc_hz))
            .unwrap();
        f
    };

    let mut sb = SandboxBuilder::from_bytes(elf)
        .num_vcpus(2)
        .unwrap()
        .scratch_size(4 << 20)
        .host_functions(make_funcs())
        .build_kvm_smp(timeout)
        .unwrap();

    let (scratch_base, user_limit) = sb.user_scratch_gpa_bounds();
    assert!(user_limit > 0x30_000);
    let user_scratch = sb.user_scratch_handle();
    let wake = sb.smp_wake_handle();
    assert_eq!(user_scratch.gpa_bounds(), Some((scratch_base, user_limit)));

    // Stopped-epoch read of KVM steal-time structs populated by kernel `record_steal_time`:
    // `struct kvm_steal_time` (`asm/kvm_para.h`) has `u64 steal` at 0 and `u32 version` at 8.
    let (ver0, ver1, magic) = user_scratch
        .with_user_scratch(0x20_000, 0x2100, |mem, off| {
            let v0 = mem.load_atomic::<AtomicU32>(off + 8, Ordering::Acquire)?;
            let v1 = mem.load_atomic::<AtomicU32>(off + 0x40 + 8, Ordering::Acquire)?;
            let m = mem.read::<u32>(off + 0x2000)?;
            Ok((v0, v1, m))
        })
        .unwrap()
        .unwrap();
    assert!(
        ver0 >= 2 && ver0.is_multiple_of(2),
        "BSP steal_time.version={ver0}"
    );
    assert!(
        ver1 >= 2 && ver1.is_multiple_of(2),
        "AP1 steal_time.version={ver1}"
    );
    assert_eq!(magic, 0x4853_5247);

    let drive_call = |sbox: &mut Sandbox, seq: u32| {
        let done = Arc::new(AtomicBool::new(false));
        let done_bg = done.clone();
        let us_bg = user_scratch.clone();
        let wk_bg = wake.clone();
        let bg = std::thread::spawn(move || {
            let deadline = Instant::now() + Duration::from_secs(5);
            let mut woke = false;
            while !done_bg.load(Ordering::Acquire) && Instant::now() < deadline {
                let _ = us_bg
                    .with_user_scratch(0x22_000, 32, |mem, off| {
                        mem.store_atomic::<AtomicU32>(off + 8, seq, Ordering::SeqCst)?;
                        Ok(())
                    })
                    .unwrap();
                if wk_bg.signal_pv_irq(0, 0xf4).unwrap() {
                    woke = true;
                }
                std::thread::sleep(Duration::from_millis(2));
            }
            assert!(woke, "never observed active KVM SMP epoch on call {seq}");
        });
        let ret: u32 = sbox.call("step", 7u32).unwrap();
        done.store(true, Ordering::Release);
        bg.join().unwrap();
        assert_eq!(ret, 0x57ea_1001);
        let ack = user_scratch
            .with_user_scratch(0x22_000, 32, |mem, off| {
                Ok(mem.load_atomic::<AtomicU32>(off + 12, Ordering::Acquire)?)
            })
            .unwrap()
            .unwrap();
        assert_eq!(ack, 0xac00 + seq);
    };

    drive_call(&mut sb, 1);

    // Pause -> inspect PausedMachine v2 + 11-MSR manifest -> resume -> in-place live move!
    let paused = sb.pause_kvm_smp().unwrap();
    assert_eq!(user_scratch.gpa_bounds(), None);
    assert!(
        user_scratch
            .with_user_scratch(0x22_000, 16, |_, _| Ok(()))
            .unwrap()
            .is_none()
    );
    {
        let inner = paused.inner_ref().unwrap();
        assert_eq!(inner.config.format_version, PAUSED_MACHINE_FORMAT_VERSION);
        let kvm_vcpus = inner.config.kvm_vcpus();
        assert_eq!(kvm_vcpus[0].msrs.len(), 11);
        let bsp_st = kvm_vcpus[0]
            .msrs
            .iter()
            .find(|e| e.index == MSR_KVM_STEAL_TIME)
            .unwrap()
            .data;
        let ap1_st = kvm_vcpus[1]
            .msrs
            .iter()
            .find(|e| e.index == MSR_KVM_STEAL_TIME)
            .unwrap()
            .data;
        assert_eq!(bsp_st, (scratch_base + 0x20_000) | 1);
        assert_eq!(ap1_st, (scratch_base + 0x20_040) | 1);
    }

    sb.resume_paused_kvm_smp(paused).unwrap();
    assert_eq!(user_scratch.generation(), 1);
    sb.move_kvm_smp().unwrap();
    assert_eq!(user_scratch.generation(), 2);

    // Call 2 on the moved VM using the pre-move UserScratchHandle & SmpWakeHandle!
    drive_call(&mut sb, 2);

    drop(sb);
    assert_eq!(user_scratch.gpa_bounds(), None);
    assert!(
        user_scratch
            .with_user_scratch(0x22_000, 16, |_, _| Ok(()))
            .unwrap()
            .is_none()
    );
}

#[test]
#[ignore = "requires Linux x86-64 KVM and a native ELF assembler"]
fn paused_256mib_ept_high_scratch_unpopulated_skip_move_and_restore() {
    const CMD_HIGH_SCRATCH_WRITE: u64 = 9;
    const CMD_HIGH_SCRATCH_VERIFY: u64 = 10;
    const SCRATCH_256_MIB: usize = 256 << 20;

    let elf = compile_paused_guest(false, true);
    let timeout = Duration::from_secs(10);
    let echoes = Arc::new(AtomicUsize::new(0));

    let mut src = SandboxBuilder::from_bytes(elf.clone())
        .num_vcpus(2)
        .unwrap()
        .scratch_size(SCRATCH_256_MIB)
        .host_functions(register_paused_guest_host_funcs(echoes.clone()))
        .build_kvm_smp(timeout)
        .unwrap();

    assert_eq!(
        call_sandbox_pair(&mut src, CMD_HIGH_SCRATCH_WRITE, 0x77cc),
        (1, SCRATCH_256_MIB as u64)
    );

    let t_pause = Instant::now();
    let paused = src.pause_smp().unwrap();
    let pause_us = t_pause.elapsed().as_micros();
    let (_, _, sparse_scratch_bytes) = paused.serialized_byte_sizes().unwrap();
    assert!(
        sparse_scratch_bytes < (4 << 20),
        "256 MiB KVM sparse scratch should elide unpopulated pages, got {sparse_scratch_bytes} B"
    );
    drop(src);

    let t_restore = Instant::now();
    let mut dst = SandboxBuilder::from_bytes(elf)
        .num_vcpus(2)
        .unwrap()
        .scratch_size(SCRATCH_256_MIB)
        .host_functions(register_paused_guest_host_funcs(echoes))
        .restore_paused_smp(paused, timeout, None, false)
        .unwrap();
    let restore_us = t_restore.elapsed().as_micros();

    assert_eq!(
        call_sandbox_pair(&mut dst, CMD_HIGH_SCRATCH_VERIFY, 0),
        (
            0x5354_4147_4532_0001 ^ 0x77cc,
            0x5354_4147_4532_0002 ^ 0x77cc
        )
    );

    let t_move = Instant::now();
    dst.move_smp().unwrap();
    let move_us = t_move.elapsed().as_micros();
    assert_eq!(
        call_sandbox_pair(&mut dst, CMD_HIGH_SCRATCH_VERIFY, 0),
        (
            0x5354_4147_4532_0001 ^ 0x77cc,
            0x5354_4147_4532_0002 ^ 0x77cc
        )
    );

    assert_eq!(
        call_sandbox_pair(&mut dst, CMD_HIGH_SCRATCH_WRITE, (55u32 << 16) | 0x77cc),
        (1, SCRATCH_256_MIB as u64)
    );
    let t_pause56 = Instant::now();
    let paused56 = dst.pause_smp().unwrap();
    let pause56_us = t_pause56.elapsed().as_micros();
    let (_, _, scratch56_bytes) = paused56.serialized_byte_sizes().unwrap();
    let t_resume56 = Instant::now();
    dst.resume_paused_smp(paused56).unwrap();
    let resume56_us = t_resume56.elapsed().as_micros();
    let t_move56 = Instant::now();
    dst.move_smp().unwrap();
    let move56_us = t_move56.elapsed().as_micros();
    assert_eq!(
        call_sandbox_pair(&mut dst, CMD_HIGH_SCRATCH_VERIFY, 55u32 << 16),
        (
            0x5354_4147_4532_0001 ^ 0x77cc,
            0x5354_4147_4532_0002 ^ 0x77cc
        )
    );
    eprintln!(
        "KVM 256 MiB [sparse {sparse_scratch_bytes} B]: pause={pause_us} us, restore={restore_us} us, move={move_us} us | [56 MiB/{scratch56_bytes} B]: pause={pause56_us} us, resume={resume56_us} us, move={move56_us} us"
    );
}
