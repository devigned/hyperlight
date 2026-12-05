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
    Yield(u64),
    Exit(i32),
}

#[derive(Default)]
struct Events {
    pending: Vec<Event>,
    stdout: Vec<u8>,
    pass_at_exit: bool,
}

fn run(cmd: &'static str, refusal: Option<u32>) -> Result<()> {
    // Supplied by the verifier, not derived from the proposal or a guest echo.
    let approved =
        std::env::var("HL_PTBOOT_APPROVED_POLICY_SHA256").expect("independent launch pin required");
    assert_eq!(approved, PROPOSED);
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
            yield_events.lock().pending.push(Event::Yield(ns));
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
        s.pending.push(Event::Exit(status));
        Ok(0i32)
    })?;
    let (cfg, inputs) = inputs();
    let mut vm = SmpSandbox::private_boot_profile(elf(), cfg, funcs.into_inner(), inputs, pin)?;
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
    loop {
        let mut pending = std::mem::take(&mut events.lock().pending);
        assert_eq!(pending.len(), 1, "expected one event at each halt");
        match pending.pop().unwrap() {
            Event::Exit(code) => {
                assert_eq!(code, 0);
                assert!(events.lock().pass_at_exit);
                break;
            }
            Event::Yield(ns) => {
                eprintln!("Yield after {calls} completed steps: {ns} ns");
                let delay = Duration::from_nanos(ns);
                assert!(delay < until.saturating_duration_since(Instant::now()));
                std::thread::sleep(delay);
                assert_eq!(
                    vm.call(&step, until)?
                        .into_inner()
                        .map_err(|e| new_error!("stepwait call failed: {e:?}"))?,
                    ReturnValue::VecBytes(Vec::new())
                );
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
    eprintln!("stepwait: steps={calls} AP1 parks={parks} timed={timed} Exited(0)");
    Ok(())
}

#[test]
#[ignore = "requires approved private KVM slot and independent policy pin"]
fn native_stepwait() {
    run("stepwait", None).unwrap();
}

#[test]
#[ignore = "requires approved private KVM slot and independent policy pin"]
fn early_ro() {
    run("ptboot.test=early-ro", Some(0x48500003)).unwrap();
}

#[test]
#[ignore = "requires approved private KVM slot and independent policy pin"]
fn normal_ro() {
    run("ptboot.test=normal-ro", Some(0x48500004)).unwrap();
}
