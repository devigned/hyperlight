// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The Hyperlight Authors.

//! Live `/dev/mshv` integration tests for 1-to-1 `PausedMachine` v3 moves and cold restore.

#![allow(deprecated)]

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use hyperlight_common::flatbuffer_wrappers::function_call::{FunctionCall, FunctionCallType};
use hyperlight_common::flatbuffer_wrappers::function_types::{
    FunctionCallResult, Value, ValueType, smallvec,
};
use hyperlight_common::stream::{DEFAULT_WINDOW, Mux, Side};
use hyperlight_common::transport::PendingMessage;

use super::SmpSandbox;
use crate::hypervisor::virtual_machine::{HypervisorType, get_available_hypervisor};
use crate::mem::layout::KVM_SMP_HIGH_INITRD_GPA;
use crate::sandbox::SandboxConfiguration;
use crate::sandbox::snapshot::paused::{
    CAP_EXCEPTION_PAYLOAD, CAP_IMMEDIATE_EXIT, CAP_SIGNAL_MSI, CAP_SPLIT_IRQCHIP, CAP_SREGS2,
    CAP_SYNC_REGS, CAP_XSAVE2, ContinuationTag, FrozenContinuation, MT_PAUSED_MACHINE_CONFIG_V1,
    MT_PAUSED_MACHINE_IMAGE_V1, MT_PAUSED_MACHINE_SCRATCH_V1, PAUSED_MACHINE_FORMAT_VERSION,
    PausedBackendKind, PausedBackendState, PausedCapabilityProfile, PausedMachine,
    PausedMachineConfig, PausedMachineInner, SparsePageBlob, StoppedMoveGuestProfile,
};
use crate::{HostFunctions, HyperlightError, Result, Sandbox, SandboxBuilder, SealedSmpInitrd};

const CMD_ROUNDTRIP: u64 = 1;
const CMD_POST_F3_AND_HALT: u64 = 2;
const CMD_WAIT_F3_WITHOUT_IPI: u64 = 3;
const CMD_AP_SPIN_FOR_INTERRUPT: u64 = 4;
const CMD_RELEASE_SPIN_PARK_AND_WAKE: u64 = 5;
const CMD_READ_TSC: u64 = 6;
const CMD_INFINITE_SPIN: u64 = 7;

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
        // SAFETY: Applies `single` to the calling thread; restored in `Drop`.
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

fn require_mshv() -> bool {
    matches!(get_available_hypervisor(), Some(HypervisorType::Mshv))
}

fn host_tsc_hz() -> u64 {
    static HZ: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *HZ.get_or_init(|| {
        // SAFETY: `_rdtsc` reads the unprivileged x86-64 time-stamp counter.
        let c0 = unsafe { core::arch::x86_64::_rdtsc() };
        let t0 = Instant::now();
        std::thread::sleep(Duration::from_millis(25));
        // SAFETY: `_rdtsc` reads the unprivileged x86-64 time-stamp counter.
        let c1 = unsafe { core::arch::x86_64::_rdtsc() };
        let ns = t0.elapsed().as_nanos().max(1);
        ((u128::from(c1.wrapping_sub(c0)) * 1_000_000_000) / ns) as u64
    })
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

fn compile_paused_guest(strip_symbols: bool) -> Vec<u8> {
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
    let out = dir.path().join("paused_mshv_guest.elf");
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

/// Prove that an edge-triggered `request_virtual_interrupt(0xf3)` sent to a
/// parked AP (without AP 1 entering `MSHV_RUN_VP` before epoch end) is captured in
/// `lapic_bytes` `IRR` / `VcpuEvents` + `wakes` and delivered on cold restore into a
/// brand-new MSHV partition with zero destination `signal_msis`.
#[test]
#[ignore = "requires Linux x86-64 /dev/mshv and a native ELF assembler"]
fn mshv_paused_retired_park_unclaimed_irr_f3_and_wake_latch_cold_restore() {
    if !require_mshv() {
        return;
    }
    let elf = compile_paused_guest(false);
    let timeout = Duration::from_secs(5);

    let make_smp = |echo_counter: Arc<AtomicUsize>| {
        let mut cfg = SandboxConfiguration::default();
        cfg.set_num_vcpus(2).unwrap();
        cfg.set_scratch_size(4 << 20);
        let funcs = register_paused_guest_host_funcs(echo_counter);
        SmpSandbox::new(elf.clone(), cfg, funcs.into_inner(), None, false).unwrap()
    };

    let mut expected_f3 = 0u32;
    let paused = {
        let echoes = Arc::new(AtomicUsize::new(0));
        let mut src = make_smp(echoes.clone());
        src.wait_for_park = true;
        src.boot(Instant::now() + timeout).unwrap();
        assert_eq!(call_smp_pair(&mut src, CMD_ROUNDTRIP, 0, timeout), (1, 1));
        assert_eq!(echoes.load(Ordering::SeqCst), 2);

        let mut captured = None;
        for attempt in 0..512 {
            let _pin = (attempt % 2 == 0).then(SingleCpuAffinityGuard::pin_first_allowed_cpu);
            src.wait_for_park = false;
            let (f3_before, _) = call_smp_pair(&mut src, CMD_POST_F3_AND_HALT, 0, timeout);
            assert_eq!(f3_before, u64::from(expected_f3));
            let candidate = src.pause_to_token().unwrap();
            assert!(!src.ready());
            if candidate.continuations()
                == [
                    FrozenContinuation::CompletedBspHalt,
                    FrozenContinuation::RetiredParkUnclaimed { deadline: None },
                ]
                && candidate.pending_wakes_mask() == (1 << 1)
            {
                captured = Some(candidate);
                break;
            }
            src.resume_from_token(candidate).unwrap();
            src.wait_for_park = true;
            let (seen_f3, _) =
                call_smp_pair(&mut src, CMD_WAIT_F3_WITHOUT_IPI, expected_f3, timeout);
            expected_f3 = u32::try_from(seen_f3).unwrap();
        }
        captured
            .expect("must capture RetiredParkUnclaimed AP1 with pending 0xf3 wake within 512 tries")
    };

    assert_eq!(paused.media_type(), MT_PAUSED_MACHINE_CONFIG_V1);
    assert_eq!(paused.backend_kind(), Some(PausedBackendKind::MshvX86_64));
    assert_eq!(paused.num_vcpus(), 2);
    assert_eq!(paused.pending_wakes_mask(), 1 << 1);
    {
        let inner = paused.inner_ref().unwrap();
        assert_eq!(inner.config.format_version, PAUSED_MACHINE_FORMAT_VERSION);
        let PausedBackendState::MshvX86_64 { vcpus, .. } = &inner.config.backend else {
            panic!("expected MshvX86_64 backend");
        };
        let ap1 = &vcpus[1];
        assert!(matches!(
            ap1.continuation,
            ContinuationTag::RetiredParkUnclaimed { timed: false, .. }
        ));
        let irr_f3 = lapic_irr_bit(&ap1.lapic_bytes, 0xf3);
        let ev_pending = (ap1.events.pending_interruption & 1) != 0;
        assert!(
            irr_f3 || ev_pending,
            "AP1 LAPIC.IRR[0xf3] or VcpuEvents.pending_interruption must be latched at cut"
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
        dest.exit_stats().signal_msis,
        0,
        "cold restore must install LAPIC/VcpuEvents without re-injecting request_virtual_interrupt"
    );

    dest.wait_for_park = true;
    let (f3_after, resumes) =
        call_smp_pair(&mut dest, CMD_WAIT_F3_WITHOUT_IPI, expected_f3, timeout);
    assert_eq!(
        f3_after,
        u64::from(expected_f3) + 1,
        "preserved 0xf3 must fire exactly once on AP1"
    );
    assert!(resumes >= 1, "AP1 must resume from RetiredParkUnclaimed");
    assert_eq!(
        dest.exit_stats().signal_msis,
        0,
        "CMD_WAIT_F3_WITHOUT_IPI sends zero new IPIs"
    );
    assert_eq!(call_smp_pair(&mut dest, CMD_ROUNDTRIP, 0, timeout), (2, 2));
    assert_eq!(dest_echoes.load(Ordering::SeqCst), 2);
}

/// Stripped `RunningOrInterrupted` continuation, `TSC` monotonic continuity across pause
/// sleep, `InterruptHandle` persistence/kill quarantine, and cross-backend mismatch
/// rejection leaving the live MSHV `Sandbox` `Ready`.
#[test]
#[ignore = "requires Linux x86-64 /dev/mshv and a native ELF assembler"]
fn mshv_paused_running_ap_tsc_continuity_interrupt_handle_and_backend_guard() {
    if !require_mshv() {
        return;
    }
    let elf = compile_paused_guest(true);
    let timeout = Duration::from_secs(5);
    let echoes = Arc::new(AtomicUsize::new(0));

    let mut sb = SandboxBuilder::from_bytes(elf.clone())
        .num_vcpus(2)
        .unwrap()
        .scratch_size(4 << 20)
        .host_functions(register_paused_guest_host_funcs(echoes.clone()))
        .build_mshv_smp(timeout)
        .unwrap();

    // `*_kvm_smp` wrappers remain KVM-only and reject MSHV cleanly without poisoning `sb`.
    assert!(matches!(
        sb.pause_kvm_smp(),
        Err(HyperlightError::NotSupported { .. })
    ));
    assert!(sb.status().is_ready());

    // Cross-backend (`KvmX86_64`) `PausedMachine` is rejected before mutating `sb`.
    {
        let inner_ref_cfg = sb.pause_smp().unwrap();
        sb.resume_paused_smp(inner_ref_cfg).unwrap();
    }
    let fake_kvm = {
        let mut cfg = SandboxConfiguration::default();
        cfg.set_num_vcpus(2).unwrap();
        let layout =
            crate::mem::layout::SandboxMemoryLayout::new(cfg, hyperlight_common::vmem::PAGE_SIZE)
                .unwrap();
        let size = layout.get_scratch_size();
        let host = crate::mem::shared_mem::ExclusiveSharedMemory::new(size)
            .unwrap()
            .build()
            .0;
        crate::mem::virtq::VirtqSnapshot::bootstrap(&layout)
            .unwrap()
            .write_rings(&layout, |src, off| Ok(host.copy_from_slice(src, off)?))
            .unwrap();
        let (g2h, h2g, _sb, _ctls, _m, _u) = crate::mem::virtq::bind_smp_queues(
            &layout,
            &host,
            host.acquire_scratch_lease().unwrap(),
        )
        .unwrap();
        let virtq = crate::mem::virtq::export_smp_queues(&layout, &h2g, g2h.iter()).unwrap();
        drop((g2h, h2g, _sb, _ctls, _m, _u));
        let scratch = SparsePageBlob::from_slice(&vec![0u8; size]).unwrap();
        let image =
            SparsePageBlob::from_slice(&vec![0u8; hyperlight_common::vmem::PAGE_SIZE]).unwrap();
        PausedMachine::new(PausedMachineInner {
            config: PausedMachineConfig {
                media_type: MT_PAUSED_MACHINE_CONFIG_V1.into(),
                image_media_type: MT_PAUSED_MACHINE_IMAGE_V1.into(),
                scratch_media_type: MT_PAUSED_MACHINE_SCRATCH_V1.into(),
                format_version: PAUSED_MACHINE_FORMAT_VERSION,
                guest_features: 1,
                elf_sha256: [0; 32],
                image_sha256: image.sha256(),
                scratch_sha256: scratch.sha256(),
                initrd_gpa_and_sha256: None,
                scratch_size: size,
                transport: [0; 6],
                num_vcpus: 0,
                wakes: 0,
                next_cid: 1,
                dispatch: (0x4000, 0x8000),
                virtq,
                backend: PausedBackendState::KvmX86_64 {
                    cpl0_syscall_entry: None,
                    has_get_tsc_hz: true,
                    profile: PausedCapabilityProfile {
                        signal_msi_cap: CAP_SIGNAL_MSI,
                        sync_regs_cap: CAP_SYNC_REGS,
                        split_irqchip_cap: CAP_SPLIT_IRQCHIP,
                        split_irqchip_routes: 24,
                        immediate_exit_cap: CAP_IMMEDIATE_EXIT,
                        exception_payload_cap: CAP_EXCEPTION_PAYLOAD,
                        sregs2_cap: CAP_SREGS2,
                        xsave2_cap: CAP_XSAVE2,
                        xsave2_len: 4096,
                        disabled_quirks2: 0,
                        apicv_disabled: true,
                    },
                    vcpus: Vec::new(),
                },
            },
            host_functions: Default::default(),
            image,
            scratch,
            continuations: Vec::new(),
        })
        .unwrap()
    };
    assert!(matches!(
        sb.resume_paused_smp(fake_kvm),
        Err(HyperlightError::InvalidPausedMachine { .. })
    ));
    assert!(sb.status().is_ready());

    // `RunningOrInterrupted` AP cut + stripped binary resume tuple + `move_smp`.
    assert_eq!(
        call_sandbox_pair(&mut sb, CMD_AP_SPIN_FOR_INTERRUPT, 0),
        (1, 1)
    );
    let paused = sb.pause_smp().unwrap();
    assert_eq!(
        paused.continuations(),
        &[
            FrozenContinuation::CompletedBspHalt,
            FrozenContinuation::RunningOrInterrupted,
        ]
    );
    sb.resume_paused_smp(paused).unwrap();
    sb.move_smp().unwrap();
    assert_eq!(
        call_sandbox_pair(&mut sb, CMD_RELEASE_SPIN_PARK_AND_WAKE, 0),
        (1, 1)
    );

    // Monotonic guest `TSC` across `pause_smp` + 50 ms host sleep + cold `restore_paused_smp`.
    let (t1_bsp, t1_ap) = call_sandbox_pair(&mut sb, CMD_READ_TSC, 0);
    let paused_tsc = sb.pause_smp().unwrap();
    drop(sb);
    std::thread::sleep(Duration::from_millis(50));

    let mut restored = SandboxBuilder::from_bytes(elf)
        .num_vcpus(2)
        .unwrap()
        .scratch_size(4 << 20)
        .host_functions(register_paused_guest_host_funcs(echoes))
        .restore_paused_smp(paused_tsc, timeout, None, false)
        .unwrap();
    let pre_move_interrupt = restored.interrupt_handle();
    let (t2_bsp, t2_ap) = call_sandbox_pair(&mut restored, CMD_READ_TSC, 0);
    assert!(
        t2_bsp > t1_bsp && t2_ap > t1_ap,
        "MSHV guest TSC must advance monotonically across cold restore: ({t1_bsp}, {t1_ap}) -> ({t2_bsp}, {t2_ap})"
    );
    restored.move_smp().unwrap();
    let (t3_bsp, t3_ap) = call_sandbox_pair(&mut restored, CMD_READ_TSC, 0);
    assert!(
        t3_bsp > t2_bsp && t3_ap > t2_ap,
        "MSHV guest TSC must advance monotonically across move_smp: ({t2_bsp}, {t2_ap}) -> ({t3_bsp}, {t3_ap})"
    );

    // Persistent `InterruptHandle` cancels destination partition after `move_smp`.
    let (entered_tx, entered_rx) = std::sync::mpsc::sync_channel(1);
    let spin_flag = Arc::new(AtomicBool::new(true));
    let spin_clone = spin_flag.clone();
    let mut kill_funcs = HostFunctions::empty();
    kill_funcs
        .register_concurrent_host_function("echo", move |v: Vec<u8>| -> Result<Vec<u8>> {
            if spin_clone.load(Ordering::SeqCst) {
                let _ = entered_tx.try_send(());
            }
            let val = u64::from_le_bytes(v.as_slice().try_into()?);
            Ok((val + 0x1000).to_le_bytes().to_vec())
        })
        .unwrap();
    let tsc_hz = host_tsc_hz();
    kill_funcs
        .register_concurrent_host_function("GetTscHz", move || Ok(tsc_hz))
        .unwrap();
    drop(pre_move_interrupt);

    let mut kill_sb = SandboxBuilder::from_bytes(compile_paused_guest(false))
        .num_vcpus(2)
        .unwrap()
        .scratch_size(4 << 20)
        .host_functions(kill_funcs)
        .build_mshv_smp(timeout)
        .unwrap();
    let handle = kill_sb.interrupt_handle();
    kill_sb.move_smp().unwrap();
    std::thread::scope(|scope| {
        let killer = handle.clone();
        let join = scope
            .spawn(|| kill_sb.call::<Vec<u8>>("step", CMD_INFINITE_SPIN.to_le_bytes().to_vec()));
        entered_rx.recv_timeout(timeout).unwrap();
        std::thread::sleep(Duration::from_millis(10));
        assert!(killer.kill());
        assert!(matches!(
            join.join().unwrap(),
            Err(HyperlightError::ExecutionCanceledByHost())
        ));
    });
    assert!(kill_sb.status().is_unrecoverable());
}

/// Configure `HV_X64_MSR_GUEST_OS_ID` (`0x4000_0000`) + `HV_X64_MSR_HYPERCALL` (`0x4000_0001`)
/// at an `R+X` user-scratch GPA, enable `XCR0 = 0x7` (`xsetbv` when AVX/XSAVE are present),
/// invoke fast `HvCallNotifyLongSpinWait` (`0x10008`), capture `PausedMachine` v3 with
/// `SealedSmpInitrd`, cold-restore into a fresh MSHV partition, run a BSP-only call followed
/// by a dormant-AP double move (`pause_smp -> resume_paused_smp -> move_smp`), and verify
/// `XCR0 = 0x7` + AVX + `HvCallNotifyLongSpinWait` across all `2, 4, 8` vCPUs.
#[test]
#[ignore = "requires Linux x86-64 /dev/mshv and a native ELF assembler"]
fn mshv_paused_hypercall_page_and_sealed_initrd_across_2_4_8_vcpus() {
    if !require_mshv() {
        return;
    }

    let dir = tempfile::tempdir().unwrap();
    let mut buf = Vec::new();
    {
        let mut mux = Mux::new(Side::Host, DEFAULT_WINDOW);
        let call = FunctionCall::new(
            "step".into(),
            smallvec![Value::VecBytes(vec![0u8; 8])],
            FunctionCallType::Guest,
            &[ValueType::VecBytes],
        );
        let pending = PendingMessage::new_call(call, 1, &mut mux).unwrap();
        let msg = pending.encode(&mut buf).unwrap();
        std::fs::write(
            dir.path().join("step.bin"),
            msg.chunks().flatten().copied().collect::<Vec<_>>(),
        )
        .unwrap();
        drop(msg);
        pending.settle(Ok(())).unwrap();
    }
    {
        let mut mux = Mux::new(Side::Host, DEFAULT_WINDOW);
        let res = FunctionCallResult::new(Ok(smallvec![Value::VecBytes(vec![0u8; 8])]));
        let pending = PendingMessage::new_result(res, 1, &mut mux).unwrap();
        let msg = pending.encode(&mut buf).unwrap();
        std::fs::write(
            dir.path().join("reply.bin"),
            msg.chunks().flatten().copied().collect::<Vec<_>>(),
        )
        .unwrap();
        drop(msg);
        pending.settle(Ok(())).unwrap();
    }

    /* feature bits = 1 (FEATURE_SMP only, without FEATURE_SMP_STOPPED_MOVE) so CPL0
     * policy requires explicit StoppedMoveGuestProfile::from_elf_sha256! */
    let asm = r#"
.section .note.hyperlight-features,"a",@note
.balign 4
.long 11, 16, 2
.asciz "Hyperlight"
.balign 4
.quad 1
.long 8, 0

.text
.global _start, dispatch, bsp_halt_init, bsp_halt_call, ap_entry, _hyperlight_ap_resume, _hyperlight_cpl0_syscall_v1
_start:
    lea bsp_stack_top(%rip), %rsp
    lea gdt_page(%rip), %rdi
    call load_gdt_idt
    call c_boot
    ud2

dispatch:
    call c_call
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
    lea gdt_page(%rip), %rdi
    call load_gdt_idt
    mov %r12, %rdi
    call c_ap_boot
    ud2

_hyperlight_ap_resume:
    call c_ap_resume
    xor %eax, %eax
    outl %eax, $112
    jmp _hyperlight_ap_resume

.type _hyperlight_cpl0_syscall_v1, @function
_hyperlight_cpl0_syscall_v1:
    sysretq
.size _hyperlight_cpl0_syscall_v1, . - _hyperlight_cpl0_syscall_v1

load_gdt_idt:
    movabs $0x00af9b000000ffff, %rax
    mov %rax, 8(%rdi)
    movabs $0x00cf93000000ffff, %rax
    mov %rax, 16(%rdi)
    sub $16, %rsp
    movw $23, (%rsp)
    mov %rdi, 2(%rsp)
    lgdt (%rsp)
    mov $16, %eax
    mov %ax, %ds
    mov %ax, %es
    mov %ax, %ss
    pushq $8
    lea 1f(%rip), %rax
    pushq %rax
    lretq
1:
    lea idt_desc(%rip), %rax
    lidt (%rax)
    add $16, %rsp
    ret

.balign 16
idt_desc:
    .word 4095
    .quad idt_table

.bss
.balign 4096
gdt_page: .skip 4096
idt_table: .skip 4096
.global ap_stacks
ap_stacks: .skip 8 * 8192
.skip 8192
bsp_stack_top:

.section .rodata
.global reply_tmpl, reply_tmpl_len
reply_tmpl: .incbin "reply.bin"
reply_tmpl_end:
.balign 4
reply_tmpl_len: .long reply_tmpl_end - reply_tmpl
"#;

    let c_src = r#"
#include <stdint.h>

#define META_TOP_END UINT64_C(0xfffffffffffff000)
#define SCRATCH_OFFSET UINT64_C(0xffffffeffffff000)
#define HV_X64_MSR_GUEST_OS_ID 0x40000000u
#define HV_X64_MSR_HYPERCALL   0x40000001u

extern char dispatch[], bsp_halt_init[], bsp_halt_call[], ap_entry[], _hyperlight_ap_resume[];
extern char ap_stacks[];
extern const unsigned char reply_tmpl[];
extern const uint32_t reply_tmpl_len;

struct desc { uint64_t addr; uint32_t len; uint16_t id, flags; };

static uint64_t meta(unsigned off) { return *(const uint64_t *)(META_TOP_END - off); }
static uint64_t align_up(uint64_t n, unsigned a) { return (n + a - 1) & ~(uint64_t)(a - 1); }
static uint64_t arena(void) { return meta(0x38) + SCRATCH_OFFSET; }
static uint64_t ring_stride(unsigned off) { return align_up(16 * meta(off) + 8, 16); }
static uint64_t start_offset(void) { return align_up(meta(0x70) * ring_stride(0x40) + ring_stride(0x58), 64); }

static inline void outl_port(uint16_t port, uint32_t val) {
    __asm__ volatile ("outl %0, %w1" :: "a"(val), "Nd"(port) : "memory");
}
static inline void wrmsr64(uint32_t msr, uint64_t val) {
    uint32_t lo = (uint32_t)val, hi = (uint32_t)(val >> 32);
    __asm__ volatile ("wrmsr" :: "c"(msr), "a"(lo), "d"(hi) : "memory");
}

static volatile uint64_t hc_gva_saved;
static volatile uint64_t expected_xcr0 = 1;
static volatile uint64_t ap_booted;
static volatile uint64_t ap_hypercall_sum;
static volatile uint32_t ap_epoch_target;
static volatile uint32_t ap_done_mask;
static uint64_t percpu_dummy[8];
static uint64_t ap_arg_slots[8];
static unsigned h2g_cons_idx, h2g_prod_idx, g2h_idx0;
static unsigned h2g_cons_wrap = 1, h2g_prod_wrap = 1, g2h_wrap0 = 1;

static uint16_t avail_bits(unsigned wrap) { return wrap ? 0x0080u : 0x8000u; }
static int is_used(uint16_t f, unsigned wrap) { return wrap ? ((f & 0x8080u) == 0x8080u) : ((f & 0x8080u) == 0u); }
static void adv(unsigned *i, unsigned *w, unsigned sz) { if (++(*i) == sz) { *i = 0; *w ^= 1u; } }

static uint64_t read_xcr0(void) {
    uint32_t lo, hi;
    __asm__ volatile ("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
    return ((uint64_t)hi << 32) | lo;
}

static void enable_xcr0_if_avx(int is_bsp) {
    uint32_t eax = 1, ebx = 0, ecx = 0, edx = 0;
    __asm__ volatile ("cpuid" : "+a"(eax), "=b"(ebx), "+c"(ecx), "=d"(edx));
    if ((ecx & ((1u << 26) | (1u << 28))) == ((1u << 26) | (1u << 28))) {
        eax = 0xd;
        ecx = 0;
        __asm__ volatile ("cpuid" : "+a"(eax), "=b"(ebx), "+c"(ecx), "=d"(edx));
        if ((eax & 0x7u) == 0x7u) {
            uint64_t cr4;
            __asm__ volatile ("mov %%cr4, %0" : "=r"(cr4));
            cr4 |= (UINT64_C(1) << 18);
            __asm__ volatile ("mov %0, %%cr4" :: "r"(cr4) : "memory");
            __asm__ volatile ("xsetbv" :: "a"(7u), "d"(0u), "c"(0u) : "memory");
            /* VEX 256-bit `vxorps %ymm0, %ymm0, %ymm0`. */
            __asm__ volatile (".byte 0xc5, 0xfc, 0x57, 0xc0" ::: "xmm0", "memory");
            if (read_xcr0() != 7u) __builtin_trap();
            if (is_bsp) {
                __atomic_store_n(&expected_xcr0, 7u, __ATOMIC_SEQ_CST);
            }
        }
    }
}

static void verify_xcr0_preserved(void) {
    uint64_t want = __atomic_load_n(&expected_xcr0, __ATOMIC_SEQ_CST);
    if (want == 7u) {
        uint64_t cr4;
        __asm__ volatile ("mov %%cr4, %0" : "=r"(cr4));
        if ((cr4 & (UINT64_C(1) << 18)) == 0) __builtin_trap();
        if (read_xcr0() != 7u) __builtin_trap();
        __asm__ volatile (".byte 0xc5, 0xfc, 0x57, 0xc0" ::: "xmm0", "memory");
    }
}

static void make_scratch_rx(uint64_t gpa, uint64_t gva) {
    uint64_t cr3;
    __asm__ volatile ("mov %%cr3, %0" : "=r"(cr3));
    uint64_t table = cr3 & UINT64_C(0x000ffffffffff000);
    for (unsigned lvl = 0; lvl < 3; lvl++) {
        unsigned shift = 39 - lvl * 9;
        uint64_t *e = (uint64_t *)(table + SCRATCH_OFFSET);
        uint64_t v = e[(gva >> shift) & 511];
        if (v & (UINT64_C(1) << 63)) {
            v &= ~(UINT64_C(1) << 63);
            e[(gva >> shift) & 511] = v;
        }
        table = v & UINT64_C(0x000ffffffffff000);
    }
    uint64_t *ptes = (uint64_t *)(table + SCRATCH_OFFSET);
    ptes[(gva >> 12) & 511] = gpa | 1u;
    __asm__ volatile ("invlpg (%0)" :: "r"(gva) : "memory");
}

static uint64_t hv_spin_wait(uint64_t spin_count) {
    uint64_t status;
    uint64_t fn = hc_gva_saved;
    register uint64_t rcx __asm__("rcx") = 0x10008u;
    register uint64_t rdx __asm__("rdx") = spin_count;
    register uint64_t r8 __asm__("r8") = 0;
    __asm__ volatile ("call *%4" : "=a"(status), "+r"(rcx), "+r"(rdx), "+r"(r8) : "r"(fn) : "r9", "r10", "r11", "cc", "memory");
    return status;
}

static void post_h2g(unsigned slot) {
    unsigned qsize = (unsigned)meta(0x58);
    uint64_t pool = arena() + align_up(start_offset() + 128 * meta(0x70), 4096) + meta(0x48) * 4096;
    volatile struct desc *h2g = (volatile struct desc *)(arena() + ring_stride(0x40));
    unsigned i = h2g_prod_idx, w = h2g_prod_wrap;
    adv(&h2g_prod_idx, &h2g_prod_wrap, qsize);
    h2g[i].addr = pool + (uint64_t)slot * meta(0x68);
    h2g[i].len = (uint32_t)meta(0x68);
    h2g[i].id = (uint16_t)slot;
    __atomic_store_n(&h2g[i].flags, avail_bits(w) | 2u, __ATOMIC_RELEASE);
}

void c_ap_boot(uint64_t id) {
    enable_xcr0_if_avx(0);
    if (hv_spin_wait(1) != 0) __builtin_trap();
    __atomic_add_fetch(&ap_booted, 1, __ATOMIC_SEQ_CST);
    uint64_t ctl = arena() + start_offset() + (meta(0x70) << 6) + (id << 6);
    *(volatile uint64_t *)(ctl + 16) = 0;
    outl_port(112, 0);
    __builtin_trap();
}

void c_ap_resume(uint64_t id, uint64_t arg) {
    if (*(volatile uint64_t *)arg != (0x7700u + id)) __builtin_trap();
    verify_xcr0_preserved();
    uint64_t aux;
    __asm__ volatile ("rdtscp" : : : "eax", "edx", "ecx");
    __asm__ volatile ("rdpid %0" : "=r"(aux));
    if (aux != id) __builtin_trap();
    if (hv_spin_wait(2) != 0) __builtin_trap();
    __atomic_add_fetch(&ap_hypercall_sum, id * 10 + 1, __ATOMIC_SEQ_CST);
    __atomic_fetch_or(&ap_done_mask, 1u << id, __ATOMIC_SEQ_CST);
    uint64_t ctl = arena() + start_offset() + (meta(0x70) << 6) + (id << 6);
    *(volatile uint64_t *)(ctl + 16) = 0;
    outl_port(112, 0);
    __builtin_trap();
}

void c_boot(void) {
    unsigned n = (unsigned)meta(0x70);
    enable_xcr0_if_avx(1);
    uint64_t *alloc = (uint64_t *)(META_TOP_END - 0x10);
    uint64_t hc_gpa = *alloc;
    *alloc += 4096;
    uint64_t hc_gva = hc_gpa + SCRATCH_OFFSET;
    make_scratch_rx(hc_gpa, hc_gva);
    hc_gva_saved = hc_gva;

    wrmsr64(HV_X64_MSR_GUEST_OS_ID, (UINT64_C(1) << 48) | 1u);
    wrmsr64(HV_X64_MSR_HYPERCALL, hc_gpa | 1u);
    if (hv_spin_wait(1) != 0) __builtin_trap();

    for (unsigned i = 0; i < 6; i++) post_h2g(i);
    *(volatile uint64_t *)align_up(arena() + ring_stride(0x40) + 16 * meta(0x58) + 8, 8) = 1;

    for (unsigned id = 1; id < n; id++) {
        ap_arg_slots[id] = 0x7700u + id;
        volatile uint64_t *sb = (volatile uint64_t *)(arena() + start_offset() + 64 * id);
        sb[0] = (uint64_t)(uintptr_t)ap_entry;
        sb[1] = (uint64_t)(uintptr_t)_hyperlight_ap_resume;
        sb[2] = (uint64_t)(uintptr_t)(ap_stacks + (id + 1) * 8192);
        sb[3] = (uint64_t)(uintptr_t)&percpu_dummy[id];
        sb[4] = (uint64_t)(uintptr_t)&ap_arg_slots[id];
        outl_port(110, id);
    }
    while (__atomic_load_n(&ap_booted, __ATOMIC_SEQ_CST) != n - 1)
        __asm__ volatile ("pause" ::: "memory");

    uint64_t sp;
    __asm__ volatile ("mov %%rsp, %0" : "=r"(sp));
    ((void (*)(uint64_t, uint64_t))bsp_halt_init)((uint64_t)(uintptr_t)dispatch, sp & ~UINT64_C(0xf));
}

void c_call(void) {
    unsigned n = (unsigned)meta(0x70);
    unsigned h2g_q = (unsigned)meta(0x58);
    volatile struct desc *h2g = (volatile struct desc *)(arena() + ring_stride(0x40));
    while (!is_used(__atomic_load_n(&h2g[h2g_cons_idx].flags, __ATOMIC_ACQUIRE), h2g_cons_wrap))
        __asm__ volatile ("pause" ::: "memory");
    uint32_t req_len = h2g[h2g_cons_idx].len;
    uint16_t slot = h2g[h2g_cons_idx].id;
    uint64_t h2g_pool = arena() + align_up(start_offset() + 128 * meta(0x70), 4096) + meta(0x48) * 4096;
    uint64_t req_addr = h2g_pool + (uint64_t)slot * meta(0x68);
    uint32_t cid = *(volatile uint32_t *)(req_addr + 4);
    uint64_t mode = *(volatile uint64_t *)(req_addr + req_len - 8);
    adv(&h2g_cons_idx, &h2g_cons_wrap, h2g_q);
    post_h2g(slot);

    /* Verify hypercall page and XCR0 WITHOUT rewriting MSRs or XSETBV! */
    verify_xcr0_preserved();
    if (hv_spin_wait(3) != 0) __builtin_trap();

    uint64_t total;
    if (mode == 1) {
        total = __atomic_load_n(&expected_xcr0, __ATOMIC_SEQ_CST);
    } else {
        __atomic_store_n(&ap_done_mask, 0, __ATOMIC_SEQ_CST);
        uint32_t want_mask = 0;
        for (unsigned id = 1; id < n; id++) {
            want_mask |= (1u << id);
            outl_port(111, (0xf3u << 16) | id);
        }
        while (__atomic_load_n(&ap_done_mask, __ATOMIC_SEQ_CST) != want_mask)
            __asm__ volatile ("pause" ::: "memory");
        total = __atomic_load_n(&ap_hypercall_sum, __ATOMIC_SEQ_CST);
    }
    unsigned g2h_q = (unsigned)meta(0x40);
    volatile struct desc *g2h = (volatile struct desc *)arena();
    uint64_t pool = arena() + align_up(start_offset() + 128 * meta(0x70), 4096);
    unsigned gi = g2h_idx0, gw = g2h_wrap0;
    adv(&g2h_idx0, &g2h_wrap0, g2h_q);
    volatile unsigned char *out = (volatile unsigned char *)pool;
    for (unsigned k = 0; k < reply_tmpl_len; k++) out[k] = reply_tmpl[k];
    *(volatile uint32_t *)(out + 4) = cid;
    *(volatile uint64_t *)(out + reply_tmpl_len - 8) = total;
    g2h[gi].addr = pool;
    g2h[gi].len = reply_tmpl_len;
    g2h[gi].id = (uint16_t)gi;
    __atomic_store_n(&g2h[gi].flags, avail_bits(gw), __ATOMIC_RELEASE);
    ((void (*)(void))bsp_halt_call)();
}
"#;

    std::fs::write(dir.path().join("boot.S"), asm).unwrap();
    std::fs::write(dir.path().join("main.c"), c_src).unwrap();
    let elf_path = dir.path().join("hc_guest.elf");
    let status = std::process::Command::new("cc")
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
        .arg(&elf_path)
        .arg("boot.S")
        .arg("main.c")
        .output()
        .unwrap();
    assert!(
        status.status.success(),
        "cc failed: {}",
        String::from_utf8_lossy(&status.stderr)
    );
    let elf = std::fs::read(&elf_path).unwrap();
    let elf_sha256: [u8; 32] = <sha2::Sha256 as sha2::Digest>::digest(&elf).into();
    let profile = StoppedMoveGuestProfile::from_elf_sha256(elf_sha256);
    let initrd_bytes = vec![0x4du8; 8192];
    let sealed_initrd = SealedSmpInitrd::for_available_hypervisor(&initrd_bytes).unwrap();
    let timeout = Duration::from_secs(5);
    let tsc_hz = host_tsc_hz();

    for count in [2u32, 4, 8] {
        let make_funcs = || {
            let mut f = HostFunctions::empty();
            f.register_concurrent_host_function("GetTscHz", move || Ok(tsc_hz))
                .unwrap();
            f
        };

        let mut src = SandboxBuilder::from_bytes(elf.clone())
            .num_vcpus(count)
            .unwrap()
            .scratch_size(4 << 20)
            .host_functions(make_funcs())
            .build_mshv_smp_with_cpl0_syscalls(
                timeout,
                Some((KVM_SMP_HIGH_INITRD_GPA, initrd_bytes.clone())),
            )
            .unwrap();

        // CPL0 syscall guest without `FEATURE_SMP_STOPPED_MOVE` must be refused until approved,
        // leaving `src` `Ready` (`verify_cpl0_policy`).
        assert!(matches!(
            src.pause_smp(),
            Err(HyperlightError::InvalidPausedMachine { .. })
        ));
        assert!(src.status().is_ready());
        src.approve_stopped_move_profile(Some(profile)).unwrap();

        let (scratch_base, scratch_limit) = src.user_scratch_gpa_bounds();
        let scratch_probe_off = scratch_limit - 4096;
        let user_scratch = src.user_scratch_handle();
        user_scratch
            .with_user_scratch(scratch_probe_off, 8, |mem, off| {
                mem.store_atomic::<AtomicU64>(
                    off,
                    0xcafe_0000 + u64::from(count),
                    Ordering::SeqCst,
                )?;
                Ok(())
            })
            .unwrap()
            .unwrap();

        let call_u64 = |sb: &mut Sandbox, mode: u64| -> u64 {
            let bytes: Vec<u8> = sb.call("step", mode.to_le_bytes().to_vec()).unwrap();
            u64::from_le_bytes(bytes.as_slice().try_into().unwrap())
        };
        let want_xcr0 = call_u64(&mut src, 1);
        let host_has_avx_xsave = {
            let c1 = core::arch::x86_64::__cpuid(1);
            let cd = core::arch::x86_64::__cpuid_count(0xd, 0);
            (c1.ecx & ((1 << 26) | (1 << 28))) == ((1 << 26) | (1 << 28)) && (cd.eax & 0x7) == 0x7
        };
        if host_has_avx_xsave {
            assert_eq!(want_xcr0, 0x7, "MSHV guest must enable AVX XCR0 = 0x7");
        }
        let expected_per_call: u64 = (1..u64::from(count)).map(|id| id * 10 + 1).sum();
        let r1 = call_u64(&mut src, 0);
        assert_eq!(r1, expected_per_call);

        let paused = src.pause_smp().unwrap();
        assert_eq!(paused.backend_kind(), Some(PausedBackendKind::MshvX86_64));
        assert_eq!(paused.num_vcpus(), count);
        {
            let inner = paused.inner_ref().unwrap();
            let PausedBackendState::MshvX86_64 {
                guest_os_id_msr,
                hypercall_msr,
                vcpus,
                ..
            } = &inner.config.backend
            else {
                panic!("expected MshvX86_64");
            };
            assert_eq!(*guest_os_id_msr, (1u64 << 48) | 1);
            assert_eq!(*hypercall_msr & 1, 1);
            let hc_gpa = *hypercall_msr & !0xfff;
            assert!(
                hc_gpa >= scratch_base && hc_gpa + 4096 <= scratch_base + scratch_limit as u64,
                "HV_X64_MSR_HYPERCALL GPA {hc_gpa:#x} must lie inside user_scratch"
            );
            assert_eq!(vcpus.len(), count as usize);
            assert!(
                vcpus.iter().all(|vp| vp.xcrs == want_xcr0),
                "all captured MSHV VPs must report XCR0 = {want_xcr0:#x}"
            );
        }

        let mut dst = SandboxBuilder::from_bytes(elf.clone())
            .num_vcpus(count)
            .unwrap()
            .scratch_size(4 << 20)
            .stopped_move_profile(profile)
            .host_functions(make_funcs())
            .restore_paused_smp_with_sealed_initrd(
                paused,
                timeout,
                Some((KVM_SMP_HIGH_INITRD_GPA, sealed_initrd.clone())),
                true,
            )
            .unwrap();

        let preserved = dst
            .user_scratch_handle()
            .with_user_scratch(scratch_probe_off, 8, |mem, off| {
                Ok(mem.load_atomic::<AtomicU64>(off, Ordering::SeqCst)?)
            })
            .unwrap()
            .unwrap();
        assert_eq!(preserved, 0xcafe_0000 + u64::from(count));

        // Run a BSP-only call so APs `1..count` remain dormant (`0` `MSHV_RUN_VP` entries),
        // then capture + resume + `move_smp()` to verify `(*vp_reg_page).xfem` never
        // downgrades dormant APs' `XCR0 = 0x7` back to `1`.
        assert_eq!(call_u64(&mut dst, 1), want_xcr0);
        let paused_dormant = dst.pause_smp().unwrap();
        {
            let inner = paused_dormant.inner_ref().unwrap();
            let PausedBackendState::MshvX86_64 { vcpus, .. } = &inner.config.backend else {
                panic!("expected MshvX86_64");
            };
            assert!(
                vcpus.iter().all(|vp| vp.xcrs == want_xcr0),
                "dormant MSHV APs must retain XCR0 = {want_xcr0:#x} across re-capture"
            );
        }
        dst.resume_paused_smp(paused_dormant).unwrap();
        dst.move_smp().unwrap();

        let r2 = call_u64(&mut dst, 0);
        assert_eq!(r2, expected_per_call * 2);

        dst.move_smp().unwrap();
        let r3 = call_u64(&mut dst, 0);
        assert_eq!(r3, expected_per_call * 3);
    }
}

#[test]
#[ignore = "requires Linux x86-64 /dev/mshv and a native ELF assembler"]
fn mshv_paused_256mib_slat_high_scratch_move_and_restore() {
    if !require_mshv() {
        return;
    }
    const CMD_HIGH_SCRATCH_WRITE: u64 = 9;
    const CMD_HIGH_SCRATCH_VERIFY: u64 = 10;
    const SCRATCH_256_MIB: usize = 256 << 20;

    let elf = compile_paused_guest(true);
    let timeout = Duration::from_secs(10);
    let echoes = Arc::new(AtomicUsize::new(0));

    let mut src = SandboxBuilder::from_bytes(elf.clone())
        .num_vcpus(2)
        .unwrap()
        .scratch_size(SCRATCH_256_MIB)
        .host_functions(register_paused_guest_host_funcs(echoes.clone()))
        .build_mshv_smp(timeout)
        .unwrap();

    assert_eq!(
        call_sandbox_pair(&mut src, CMD_HIGH_SCRATCH_WRITE, 0x55aa),
        (1, SCRATCH_256_MIB as u64)
    );

    let t_pause = Instant::now();
    let paused = src.pause_smp().unwrap();
    let pause_us = t_pause.elapsed().as_micros();
    let (_, _, sparse_scratch_bytes) = paused.serialized_byte_sizes().unwrap();
    assert!(
        sparse_scratch_bytes < (4 << 20),
        "256 MiB MSHV sparse scratch should elide zero pages, got {sparse_scratch_bytes} B"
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
            0x5354_4147_4532_0001 ^ 0x55aa,
            0x5354_4147_4532_0002 ^ 0x55aa
        )
    );

    let t_move = Instant::now();
    dst.move_smp().unwrap();
    let move_us = t_move.elapsed().as_micros();
    assert_eq!(
        call_sandbox_pair(&mut dst, CMD_HIGH_SCRATCH_VERIFY, 0),
        (
            0x5354_4147_4532_0001 ^ 0x55aa,
            0x5354_4147_4532_0002 ^ 0x55aa
        )
    );

    assert_eq!(
        call_sandbox_pair(&mut dst, CMD_HIGH_SCRATCH_WRITE, (55u32 << 16) | 0x55aa),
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
            0x5354_4147_4532_0001 ^ 0x55aa,
            0x5354_4147_4532_0002 ^ 0x55aa
        )
    );
    eprintln!(
        "MSHV 256 MiB [sparse {sparse_scratch_bytes} B]: pause={pause_us} us, restore={restore_us} us, move={move_us} us | [56 MiB/{scratch56_bytes} B]: pause={pause56_us} us, resume={resume56_us} us, move={move56_us} us"
    );
}
