// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The Hyperlight Authors.

use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime};

use hyperlight_common::flatbuffer_wrappers::function_call::{FunctionCall, FunctionCallType};
use hyperlight_common::flatbuffer_wrappers::function_types::{ReturnType, ReturnValue};
use hyperlight_common::layout::{
    SCRATCH_TOP_EXN_STACK_OFFSET, SCRATCH_TOP_GVA, scratch_reserved_top_gva,
};
use parking_lot::Mutex;

use super::SmpSandbox;
use super::image::{Image, Privatization};
use super::pt_boot::{Extent, Geometry, Inputs, Stack};
use crate::sandbox::SandboxConfiguration;
use crate::{HostFunctions, Result, new_error};

const ELF: &str = "350f8c0271f851dbf10ae52cefc200f7a33c498036486f7e7448f8403d84cbad";
const PROPOSED: &str = "1821df4f2a8b7a7db846b1a2ddbcdf4fb70ea98ae7cf2864c01f669ed22734b8";
const POOLCYCLE_ELF: &str = "96bc74948504e444d37aa23af01740c746ac0b26225a9debc517659ec0ccf05d";
const POOLCYCLE_PIN: &str = "1ee91f64fe1fe04d3b7425e151f9a1521219ea2931bcea13ab6253631bf35cab";
const RESERVATION_ELF: &str = "876a483944399d352e5277c843d93922a9c312a98a7a14a32e07276c9be8bd07";
const RESERVATION_BOOT: &str = "83adc354a7a01483063e66f769ad03ccb2cc9e9eea0512cd289cc249150b66f8";
const RESERVATION_PIN: &str = "5785b5eea10a5d335ee8be9488fa5f92ad8b8c3e4c7a2276c56ba23f4c2d17d5";

mod poolcycle;

fn check_linked_stacks(stacks: &[Stack]) -> Result<()> {
    // 576-byte gate, 256-byte bounded cold C chain, 64-byte fault headroom and alignment.
    for (i, s) in stacks.iter().enumerate() {
        let Some(headroom) = s.rsp.checked_sub(s.span.base) else {
            return Err(new_error!("profile RSP below stack"));
        };
        if headroom < if i == 0 { 911 } else { 655 } {
            return Err(new_error!("profile stack too short for linked entry"));
        }
    }
    Ok(())
}

fn inputs() -> (SandboxConfiguration, Inputs) {
    let mut cfg = SandboxConfiguration::default();
    cfg.set_num_vcpus(2).unwrap();
    cfg.set_scratch_size(16 << 20);
    let extent = |base, bytes| Extent { base, bytes };
    let top = SCRATCH_TOP_GVA as u64 + 1 - SCRATCH_TOP_EXN_STACK_OFFSET;
    let scratch = extent(scratch_reserved_top_gva(), top - scratch_reserved_top_gva());
    let stacks = vec![
        Stack {
            span: scratch,
            rsp: top - 8,
        },
        Stack {
            span: scratch,
            rsp: top,
        },
        Stack {
            span: extent(0x24a000, 0x4000),
            rsp: 0x24e000,
        },
    ];
    // The linked BSP prefix needs 911 bytes. PAL exception stacks are in the RW ELF slot.
    check_linked_stacks(&stacks).unwrap();
    (
        cfg,
        Inputs {
            elf: hex::decode(ELF).unwrap().try_into().unwrap(),
            geometry: Geometry {
                locator_rva: 0x3f7000,
                descriptor_gpa: 0x3fb000,
                data: extent(6 << 30, 64 << 20),
                bootstrap: extent(7 << 30, 512 << 10),
                pool_bytes: 2 << 20,
            },
            veneers: [
                extent(0, 0x130),
                extent(0x14a, 0x137),
                extent(0x11c4a, 0x15a),
                extent(0x11da4, 0x181),
            ],
            stacks,
            slot_cap: 7,
        },
    )
}

fn elf() -> Vec<u8> {
    std::fs::read(std::env::var_os("HL_PTBOOT_ELF").expect("HL_PTBOOT_ELF")).unwrap()
}

fn poolcycle_inputs() -> (SandboxConfiguration, Inputs) {
    let (cfg, mut i) = inputs();
    i.elf = hex::decode(POOLCYCLE_ELF).unwrap().try_into().unwrap();
    i.geometry.locator_rva = 0x3f8000;
    i.geometry.descriptor_gpa = 0x3fc000;
    i.geometry.pool_bytes = 64 * 4096;
    i.veneers[2].base = 0x11cfa;
    i.veneers[3].base = 0x11e54;
    i.stacks[2].span.base = 0x24b000;
    i.stacks[2].rsp = 0x24f000;
    check_linked_stacks(&i.stacks).unwrap();
    (cfg, i)
}

#[test]
#[ignore = "requires exact poolcycle ELF and boot policy, no VM"]
fn poolcycle_proposal_preflight() {
    let (cfg, inputs) = poolcycle_inputs();
    let pin = hex::decode(POOLCYCLE_PIN).unwrap().try_into().unwrap();
    let p = Image::load_inner(
        elf(),
        cfg,
        Privatization::Eager,
        false,
        Some((inputs, pin, 7)),
    )
    .unwrap()
    .boot_plan
    .unwrap();
    assert_eq!(p.root(), 7 << 30);
    assert!(p.accepts_ap(1, 0x15cfa, 0x15e54, 0x24f000));
    assert!(!p.accepts_ap(1, 0x15cfa, 0x15e54, 0x24e000));
}

fn reservation_inputs() -> (SandboxConfiguration, Inputs) {
    let (cfg, mut i) = inputs();
    i.elf = hex::decode(RESERVATION_ELF).unwrap().try_into().unwrap();
    i.geometry.pool_bytes = 64 * 4096;
    i.veneers[2].base = 0x1251a;
    i.veneers[3].base = 0x12674;
    check_linked_stacks(&i.stacks).unwrap();
    (cfg, i)
}

fn check_reservation_pair(bytes: &[u8]) -> crate::mem::pt_graph::reservations::Admitted {
    use crate::mem::pt_graph::reservations::{BuddyLayout, Link};

    let (cfg, i) = reservation_inputs();
    let original = i.elf;
    let boot = hex::decode(RESERVATION_BOOT).unwrap().try_into().unwrap();
    let outer = hex::decode(RESERVATION_PIN).unwrap().try_into().unwrap();
    assert_eq!(bytes.len(), 1_264_728);
    let image = Image::load_inner(
        bytes.to_vec(),
        cfg,
        Privatization::HostCow,
        false,
        Some((i, boot, 7)),
    )
    .unwrap();
    assert!(image.baseline().is_some());
    let loaded = image.checkpoint_bytes();
    for off in [0xca, 0x229, 0x125e9, 0x12753] {
        assert_eq!(loaded[off..off + 3], [0x48, 0x8d, 0x3d]);
        let disp = i32::from_le_bytes(loaded[off + 3..off + 7].try_into().unwrap());
        assert_eq!((off + 7).checked_add_signed(disp as isize), Some(0x3f7000));
    }
    let buddy = BuddyLayout {
        header: 368,
        zone_header: 192,
        levels: 19,
    };
    assert_eq!(buddy.budget().unwrap(), (0x8000, 65316));
    let admitted = Link {
        original,
        envelope_rva: 0xd9020,
        scalar_symbols: [
            0x135048, 0x237078, 0x23707c, 0x237080, 0x237090, 0x237094, 0x135064, 0x135060,
        ]
        .map(|r| r + 0x4000),
        buddy,
        continuations: None,
    }
    .admit(bytes.to_vec(), loaded, boot, outer)
    .unwrap();
    assert!(!admitted.has_continuations());
    let p = image.boot_plan.as_ref().unwrap();
    assert!(p.accepts_ap(1, 0x1651a, 0x16674, 0x24e000));
    assert_eq!(p.root(), 7 << 30);
    let graph = p.reservation_graph(&admitted).unwrap();
    // The sparse trial needs two different absent 1 GiB entries in the same bootstrap table.
    let root_entry = u64::from_le_bytes(graph.template[..8].try_into().unwrap());
    assert_ne!(root_entry & 1, 0);
    let pdpt = ((root_entry & 0x000f_ffff_ffff_f000) - p.root()) as usize;
    assert_eq!(&graph.template[pdpt + 64 * 8..pdpt + 66 * 8], &[0; 16]);
    admitted
}

#[test]
#[ignore = "requires exact signed reservation ELF, no VM"]
fn reservation_pair_preflight() {
    check_reservation_pair(&elf());
}

#[test]
fn rejects_short_linked_stacks() {
    for (i, min) in [911, 655, 655].into_iter().enumerate() {
        let (_, mut input) = inputs();
        input.stacks[i].span.base = input.stacks[i].rsp - (min - 1);
        assert!(check_linked_stacks(&input.stacks).is_err());
    }
}

#[test]
#[ignore = "requires the exact signed stepwait ELF, no VM"]
fn proposal_preflight() {
    let (cfg, inputs) = inputs();
    let pin = hex::decode(PROPOSED).unwrap().try_into().unwrap();
    let image = Image::load_inner(
        elf(),
        cfg,
        Privatization::Eager,
        false,
        Some((inputs, pin, 7)),
    )
    .unwrap();
    let p = image.boot_plan.unwrap();
    assert_eq!(p.root(), 7 << 30);
    assert!(p.accepts_ap(1, 0x15c4a, 0x15da4, 0x24e000));
    assert!(!p.accepts_ap(1, 0x15c4a, 0x15da4, 0x24a000));
}

enum Event {
    Yield(u64, usize),
    Exit(i32, usize),
}

#[derive(Default)]
struct Events {
    pending: Vec<Event>,
    stdout: Vec<u8>,
    pass_at_exit: bool,
}

impl Events {
    fn take_drained(&mut self) -> Result<()> {
        if !matches!(self.pending.as_slice(),[Event::Yield(0,len)] if *len==self.stdout.len())
            || !matches!(
                poolcycle::output(&self.stdout),
                Ok(poolcycle::Output::Drained(_))
            )
        {
            return Err(new_error!("missing sole drained native Yield"));
        }
        self.pending.clear();
        Ok(())
    }
}

#[test]
fn applied_yield_consumes_only_the_matching_nonterminal_report() {
    let mut events = Events {
        stdout: b"poolcycle: mapped=5 rollback=1 ack=1 reused=1 pruned=1\npoolcycle: drained\n"
            .to_vec(),
        ..Default::default()
    };
    assert!(events.take_drained().is_err());
    events.pending.push(Event::Exit(0, events.stdout.len()));
    assert!(events.take_drained().is_err());
    assert_eq!(events.pending.len(), 1);
    events.pending[0] = Event::Yield(0, events.stdout.len());
    events.take_drained().unwrap();
    assert!(events.take_drained().is_err());
}

pub(super) struct DrainedStep(super::boot::StepId);

impl DrainedStep {
    pub(super) fn receipt(self) -> super::boot::StepId {
        self.0
    }
}

fn run(cmd: &'static str, refusal: Option<u32>, expected_boot: &str) -> Result<()> {
    run_profile(cmd, refusal, expected_boot, None)
}

// The inner result is reported after checking the final guest event.
fn finish_cut<T>(
    source: &mut T,
    until: Instant,
    inspect: impl FnOnce(&mut T) -> Result<()>,
    step: impl FnOnce(&mut T, Instant) -> Result<()>,
) -> Result<Result<()>> {
    let in_time = || {
        (Instant::now() < until)
            .then_some(())
            .ok_or_else(|| new_error!("inspection deadline expired"))
    };
    let checked = in_time()
        .and_then(|()| inspect(source))
        .and_then(|()| in_time());
    let final_deadline = Instant::now() + Duration::from_secs(3);
    if let Err(e) = step(source, final_deadline) {
        return Err(match checked {
            Ok(()) => e,
            Err(refusal) => new_error!("inspection: {refusal}. Final Step: {e}"),
        });
    }
    Ok(checked)
}

#[test]
fn refused_or_late_inspection_attempts_one_fresh_final_step() {
    for late in [true, false] {
        let now = Instant::now();
        let mut state = (0, 0);
        let result = finish_cut(
            &mut state,
            if late {
                now
            } else {
                now + Duration::from_secs(15)
            },
            |state| {
                state.0 += 1;
                Err(new_error!("missing receipt"))
            },
            |state, deadline| {
                assert!(deadline > now);
                state.1 += 1;
                Ok(())
            },
        )
        .unwrap();
        assert!(result.is_err());
        assert_eq!(state, (usize::from(!late), 1));
    }
}

fn run_profile(
    cmd: &'static str,
    refusal: Option<u32>,
    expected_boot: &str,
    host: Option<super::boot::StockGraphHost>,
) -> Result<()> {
    let lifecycle = cmd == "poolcycle";
    let reservation = expected_boot == RESERVATION_BOOT;
    // Supplied by the verifier, not derived from the proposal or a guest echo.
    let approved =
        std::env::var("HL_PTBOOT_APPROVED_POLICY_SHA256").expect("independent launch pin required");
    assert_eq!(approved, expected_boot);
    let pin = hex::decode(approved).unwrap().try_into().unwrap();
    let events = Arc::new(Mutex::new(Events::default()));
    let mut funcs = HostFunctions::empty();
    funcs.register_concurrent_host_function("GetCmdLine", move || Ok(cmd.to_owned()))?;
    funcs.register_concurrent_host_function("GetEnvVars", || Ok(String::new()))?;
    for name in ["GetInitrdBase", "GetInitrdSize"] {
        funcs.register_concurrent_host_function(name, || Ok(0u64))?;
    }
    funcs.register_concurrent_host_function("GetWallClockNs", || -> Result<u64> {
        Ok(SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)?
            .as_nanos()
            .try_into()?)
    })?;
    let log = events.clone();
    funcs.register_concurrent_host_function("HostWrite", move |v: Vec<u8>| -> Result<i32> {
        let mut s = log.lock();
        if v.len() > (1 << 20) - s.stdout.len() {
            return Err(new_error!("stepwait stdout limit exceeded"));
        }
        s.stdout.extend_from_slice(&v);
        Ok(v.len().try_into()?)
    })?;
    funcs.register_concurrent_host_function("HostWriteErr", |v: Vec<u8>| -> Result<i32> {
        use std::io::Write;
        std::io::stderr().write_all(&v)?;
        Ok(v.len().try_into()?)
    })?;
    let yield_events = events.clone();
    funcs.register_concurrent_host_function(
        "Yield",
        move |ns: u64, flags: i32, status: i32, data: Vec<u8>| {
            if flags != 0 || status != 0 || !data.is_empty() {
                return Err(new_error!("unexpected stepwait Yield"));
            }
            let mut s = yield_events.lock();
            let len = s.stdout.len();
            s.pending.push(Event::Yield(ns, len));
            Ok(0i32)
        },
    )?;
    let exits = events.clone();
    funcs.register_concurrent_host_function("Exited", move |status: i32| {
        let mut s = exits.lock();
        s.pass_at_exit = s
            .stdout
            .split(|&b| b == b'\n')
            .filter(|line| line.strip_suffix(b"\r").unwrap_or(line) == b"smptest: PASS")
            .count()
            == 1;
        let len = s.stdout.len();
        s.pending.push(Event::Exit(status, len));
        Ok(0i32)
    })?;
    let bytes = elf();
    let mut binding = None;
    let (cfg, inputs) = if reservation {
        assert_eq!(
            std::env::var("HL_RSV_APPROVED_POLICY_SHA256")
                .expect("independent reservation pin required"),
            RESERVATION_PIN
        );
        binding = Some(check_reservation_pair(&bytes));
        reservation_inputs()
    } else if lifecycle {
        poolcycle_inputs()
    } else {
        inputs()
    };
    let mut vm = SmpSandbox::private_boot_profile(bytes, cfg, funcs.into_inner(), inputs, pin)?;
    let until = Instant::now() + Duration::from_secs(15);
    if let Some(reason) = refusal {
        vm.witness_profile_fault(until, reason)?;
        assert!(events.lock().pending.is_empty());
        return Ok(());
    }
    vm.boot(until)?;
    let step = FunctionCall::new(
        "step".into(),
        None,
        FunctionCallType::Guest,
        ReturnType::VecBytes,
    );
    let mut calls = 0;
    let mut final_step = None;
    let mut receipt = None;
    let mut inspection = None;
    let observe = |vm: &SmpSandbox, event, bytes: &[u8], calls| -> Result<_> {
        let markers = poolcycle::output(bytes).map_err(|e| new_error!("{e}"))?;
        let ap = vm
            .profile_ap_parks()
            .and_then(|(parks, timed)| Ok((parks, timed, vm.profile_ap_idle()?)));
        eprintln!(
            "poolcycle {event}: steps={calls} stdout_bytes={} markers={markers:?} AP1 (parks,timed,retired_indefinite)={ap:?}",
            bytes.len()
        );
        Ok((markers, ap))
    };
    let empty_step = |vm: &mut SmpSandbox, deadline| match vm.call(&step, deadline)?.into_inner() {
        Ok(ReturnValue::VecBytes(v)) if v.is_empty() => Ok(()),
        Ok(_) => Err(new_error!("expected empty Step result")),
        Err(e) => Err(new_error!("Step failed: {e:?}")),
    };
    loop {
        let mut pending = std::mem::take(&mut events.lock().pending);
        assert_eq!(pending.len(), 1, "expected one event at each halt");
        match pending.pop().unwrap() {
            Event::Exit(code, len) => {
                let s = events.lock();
                if lifecycle {
                    let (markers, ap) = observe(&vm, "Exited", &s.stdout[..len], calls)?;
                    ap?;
                    assert_eq!(s.stdout.len(), len, "output after Exited");
                    poolcycle::check_exit(markers, final_step, calls)
                        .map_err(|e| new_error!("{e}"))?;
                }
                assert_eq!(code, 0);
                assert!(s.pass_at_exit);
                break;
            }
            Event::Yield(ns, len) => {
                if lifecycle {
                    let s = events.lock();
                    let (output, ap) = observe(&vm, "Yield", &s.stdout[..len], calls)?;
                    assert!(final_step.is_none(), "extra Yield after drained Step");
                    assert_eq!(s.stdout.len(), len, "output after Yield");
                    if calls < 2 {
                        ap?;
                        assert_eq!((ns, output), (0, poolcycle::Output::Waiting));
                    } else if let poolcycle::Output::Drained(n) = output {
                        drop(s);
                        final_step = Some(calls + 1);
                        let eligible = || {
                            let (parks, timed, idle) = ap?;
                            if ns != 0 || parks < 2 || timed == 0 || !idle {
                                return Err(new_error!(
                                    "ineligible drained Yield: ns={ns} parks={parks} timed={timed} retired_indefinite={idle}"
                                ));
                            }
                            eprintln!(
                                "guest-reported mapped={n} rollback=1 ack=1 reused=1 pruned=1; drained after {calls} steps; AP1 parks={parks} timed={timed}"
                            );
                            Ok(())
                        };
                        if let Some(host) = &host {
                            inspection = Some(finish_cut(
                                &mut vm,
                                until,
                                |vm| {
                                    eligible()?;
                                    let step = receipt
                                        .take()
                                        .ok_or_else(|| new_error!("missing joined Step receipt"))?;
                                    vm.check_admitted_structure(
                                        host,
                                        DrainedStep(step),
                                        binding
                                            .as_ref()
                                            .ok_or_else(|| new_error!("missing structural pair"))?,
                                        until,
                                    )
                                },
                                empty_step,
                            )?);
                            calls += 1;
                            continue;
                        }
                        eligible()?;
                    } else {
                        ap?;
                        assert!(!matches!(output, poolcycle::Output::Passed(_)));
                    }
                }
                eprintln!("Yield after {calls} completed steps: {ns} ns");
                let delay = Duration::from_nanos(ns);
                assert!(delay < until.saturating_duration_since(Instant::now()));
                std::thread::sleep(delay);
                if host.is_some() && final_step.is_none() {
                    receipt = Some(vm.structural_step(until)?);
                } else {
                    empty_step(&mut vm, until)?;
                }
                calls += 1;
            }
        }
    }
    let (parks, timed) = vm.profile_ap_parks()?;
    // A second park on this AP requires a return through its pinned veneer.
    assert!(
        calls >= 2 && parks >= 2 && timed > 0,
        "steps={calls} AP1 parks={parks} timed={timed}"
    );
    eprintln!("{cmd}: steps={calls} AP1 parks={parks} timed={timed} Exited(0)");
    if host.is_some() {
        inspection.ok_or_else(|| new_error!("missing structural check"))??;
    }
    Ok(())
}

#[test]
#[ignore = "requires approved private KVM slot and independent policy pin"]
fn native_stepwait() {
    run("stepwait", None, PROPOSED).unwrap();
}

#[test]
#[ignore = "same-VM native workload only; requires approved KVM slot"]
fn native_poolcycle() {
    run("poolcycle", None, POOLCYCLE_PIN).unwrap();
}

#[test]
#[ignore = "exact reservation pair without inspection; requires approved KVM slot"]
fn native_reservation_no_inspection() {
    run("poolcycle", None, RESERVATION_BOOT).unwrap();
}

#[test]
#[ignore = "admitted-root graph only; requires separately approved exact VMX slot"]
fn native_reservation_admitted_root() {
    let host = super::boot::StockGraphHost::qualify().unwrap();
    run_profile("poolcycle", None, RESERVATION_BOOT, Some(host)).unwrap();
}

#[test]
#[ignore = "requires approved private KVM slot and independent policy pin"]
fn early_ro() {
    run("ptboot.test=early-ro", Some(0x48500003), PROPOSED).unwrap();
}

#[test]
#[ignore = "requires approved private KVM slot and independent policy pin"]
fn normal_ro() {
    run("ptboot.test=normal-ro", Some(0x48500004), PROPOSED).unwrap();
}
