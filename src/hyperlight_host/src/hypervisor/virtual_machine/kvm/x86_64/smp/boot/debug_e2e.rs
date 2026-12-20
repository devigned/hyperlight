// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The Hyperlight Authors.

//! Live `/dev/kvm` integration tests for multi-vCPU ELF `ET_CORE` crashdumps and
//! multi-thread all-stop GDB Remote Serial Protocol debugging.

#![cfg(not(loom))]

#[cfg(any(crashdump, gdb))]
use std::collections::HashSet;
#[cfg(gdb)]
use std::sync::{Arc, Barrier};
#[cfg(any(crashdump, gdb))]
use std::time::Duration;
#[cfg(gdb)]
use std::time::Instant;

#[cfg(any(crashdump, gdb))]
use crate::SandboxBuilder;
#[cfg(any(crashdump, gdb))]
use crate::hypervisor::virtual_machine::kvm::x86_64::smp::tests::smp_fixture;

#[cfg(any(crashdump, gdb))]
fn elf_symbol_addr(elf_bytes: &[u8], name: &str) -> u64 {
    let parsed = goblin::elf::Elf::parse(elf_bytes).unwrap();
    parsed
        .syms
        .iter()
        .find_map(|sym| (parsed.strtab.get_at(sym.st_name) == Some(name)).then_some(sym.st_value))
        .unwrap_or_else(|| panic!("symbol `{name}` missing from x86-64 SMP test ELF"))
}

#[cfg(crashdump)]
type ParsedX86CoreDump = (Vec<u8>, Vec<(u32, [u64; 27])>, Vec<Vec<u8>>, Option<u64>);

#[cfg(crashdump)]
fn parse_x86_64_core_in_dir(dir: &std::path::Path) -> ParsedX86CoreDump {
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
    assert_eq!(elf.header.e_machine, goblin::elf::header::EM_X86_64);

    let mut prstatus = Vec::new();
    let mut xstates = Vec::new();
    let mut auxv_entry = None;

    for note in elf.iter_note_headers(&bytes).unwrap() {
        let note = note.unwrap();
        match (note.name, note.n_type) {
            ("CORE", 1) => {
                assert_eq!(note.desc.len(), 336);
                let pid = u32::from_le_bytes(note.desc[32..36].try_into().unwrap());
                let mut regs = [0u64; 27];
                for (i, slot) in regs.iter_mut().enumerate() {
                    let off = 112 + i * 8;
                    *slot = u64::from_le_bytes(note.desc[off..off + 8].try_into().unwrap());
                }
                prstatus.push((pid, regs));
            }
            ("LINUX", 0x202) => {
                assert!(note.desc.len() >= 576);
                xstates.push(note.desc.to_vec());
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
    (bytes, prstatus, xstates, auxv_entry)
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
#[ignore = "requires Linux x86-64 KVM and a native ELF assembler"]
fn kvm_smp_crashdump_1_2_4_vcpus_explicit_and_post_fault() {
    // 1. 1-vCPU x86-64 KVM explicit crashdump.
    let dir1 = tempfile::tempdir().unwrap();
    let mut sbox1 = SandboxBuilder::from_file(hyperlight_testing::simple_guest_as_pathbuf())
        .guest_core_dump(true)
        .build()
        .unwrap();
    let echoed: String = sbox1
        .call("Echo", "kvm-crashdump-1vcpu".to_string())
        .unwrap();
    assert_eq!(echoed, "kvm-crashdump-1vcpu");
    sbox1.generate_crashdump_to_dir(dir1.path()).unwrap();
    let (core1, pr1, xs1, entry1) = parse_x86_64_core_in_dir(dir1.path());
    assert_eq!(pr1.len(), 1);
    assert_eq!(xs1.len(), 1);
    assert_eq!(pr1[0].0, 1);
    let rip1 = pr1[0].1[16];
    let rsp1 = pr1[0].1[19];
    assert_ne!(rip1, 0);
    assert_ne!(rsp1, 0);
    assert!(entry1.is_some_and(|e| e != 0));
    assert!(
        read_core_pt_load(&core1, rsp1 - 32, 32).is_some(),
        "1-vCPU stack {rsp1:#x} missing from PT_LOAD"
    );
    drop(sbox1);

    // 2. Multi-vCPU (2 and 4 vCPUs) x86-64 KVM explicit crashdumps.
    let (elf, _) = smp_fixture(&[], &[]);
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
            .build_kvm_smp(Duration::from_secs(5))
            .unwrap();
        let res: u32 = sbox.call("step", 7u32).unwrap();
        assert_eq!(res, 17);

        sbox.generate_crashdump_to_dir(dir.path()).unwrap();
        let (core, pr, xs, entry) = parse_x86_64_core_in_dir(dir.path());
        assert_eq!(pr.len(), count);
        assert_eq!(xs.len(), count);
        assert_eq!(entry, Some(sym_start));

        let mut seen_rsps = HashSet::new();
        for (idx, (pid, regs)) in pr.iter().enumerate() {
            assert_eq!(*pid, (idx + 1) as u32);
            let rdi = regs[14];
            let rip = regs[16];
            let rsp = regs[19];
            assert_ne!(rip, 0);
            assert_ne!(rsp, 0);
            assert!(seen_rsps.insert(rsp), "duplicate RSP {rsp:#x} across vCPUs");
            assert!(
                read_core_pt_load(&core, rsp - 64, 64).is_some(),
                "vCPU {idx} stack {rsp:#x} missing from PT_LOAD"
            );
            if idx > 0 && rip == sym_ap_resume {
                assert_eq!(rdi, idx as u64);
            }
        }
    }

    // 3. Automatic + retained post-fault (`__builtin_trap()` / `ud2`) crashdump on 2-vCPU KVM SMP.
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
        .build_kvm_smp(Duration::from_secs(5))
        .unwrap();
    assert!(crash_sbox.call::<u32>("boom", 7u32).is_err());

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
    assert_eq!(auto_elf.header.e_machine, goblin::elf::header::EM_X86_64);

    crash_sbox
        .generate_crashdump_to_dir(crash_dir.path())
        .unwrap();
    let (crash_core, crash_pr, crash_xs, crash_entry) = parse_x86_64_core_in_dir(crash_dir.path());
    assert_eq!(crash_pr.len(), 2);
    assert_eq!(crash_xs.len(), 2);
    assert_eq!(crash_entry, Some(sym_start));
    assert_eq!(crash_pr[0].0, 1);
    assert_eq!(crash_pr[1].0, 2);
    assert!(read_core_pt_load(&crash_core, crash_pr[0].1[19] - 32, 32).is_some());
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
                panic!("failed to connect to GDB RSP on localhost:{port}: {last_err:?}");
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

    /// Select thread `tid` via `Hg<tid>` and decode `(rdi, rsp, rip)` from `X86_64_SSE` `g`.
    fn read_x86_64_rdi_rsp_rip(&mut self, tid: u32) -> (u64, u64, u64) {
        assert_eq!(self.send_cmd(&format!("Hg{tid:x}")), "OK");
        let hex = self.send_cmd("g");
        // X86_64CoreRegs layout: regs[0..16] (rax, rbx, rcx, rdx, rsi, rdi=5, rbp=6, rsp=7, r8..r15), rip=16.
        assert!(
            hex.len() >= 17 * 16,
            "unexpected x86-64 `g` packet length {}: {hex}",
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
        (parse_le64(5), parse_le64(7), parse_le64(16))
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
#[ignore = "requires Linux x86-64 KVM and a native ELF assembler"]
fn kvm_smp_gdb_rsp_1_vcpu_and_2_4_vcpu_all_stop_over_tcp() {
    use crate::sandbox::config::DebugInfo;

    // 1. 1-vCPU x86-64 KVM GDB RSP over TCP (single-step + active `Z0` left across `D` detach).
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

            let (_rdi, rsp0, rip0) = rsp.read_x86_64_rdi_rsp_rip(1);
            assert_ne!(rip0, 0);
            assert_ne!(rsp0, 0);
            assert_eq!(rsp.read_mem(1, rip0, 4).len(), 4);

            let step_stop = rsp.send_cmd("vCont;s:1");
            assert!(
                step_stop.contains("T05") && step_stop.contains("thread:01;"),
                "unexpected 1-vCPU step stop: {step_stop}"
            );
            let (_rdi1, _rsp1, rip1) = rsp.read_x86_64_rdi_rsp_rip(1);
            assert_ne!(rip1, rip0, "1-vCPU single-step did not advance RIP");

            // Plant `Z0` (`0xCC`) at the current `RIP` (`rip1`) and detach (`D`) without `z0`:
            // `DisableDebug` must restore the overwritten byte before resuming at `rip1`.
            assert_eq!(rsp.send_cmd(&format!("Z0,{rip1:x},1")), "OK");
            assert_eq!(rsp.send_cmd("D"), "OK");
        });

        let mut sbox = SandboxBuilder::from_file(hyperlight_testing::simple_guest_as_pathbuf())
            .guest_debug_info(DebugInfo { port })
            .build()
            .unwrap();
        client_handle.join().unwrap();
        let echoed: String = sbox.call("Echo", "gdb-kvm-1vcpu".to_string()).unwrap();
        assert_eq!(echoed, "gdb-kvm-1vcpu");
    }

    // 2. Multi-vCPU (2 and 4 vCPUs) x86-64 KVM SMP all-stop GDB RSP over TCP.
    let (elf, _) = smp_fixture(&[], &[]);
    let sym_start = elf_symbol_addr(&elf, "_start");
    let sym_dispatch = elf_symbol_addr(&elf, "dispatch");
    let sym_step_call = elf_symbol_addr(&elf, "step_call");
    let sym_ap_resume = elf_symbol_addr(&elf, "_hyperlight_ap_resume");
    let sym_on_ipi = elf_symbol_addr(&elf, "on_ipi");

    for count in [2usize, 4] {
        let port = alloc_debug_port();
        let boot_done = Arc::new(Barrier::new(2));
        let boot_done_client = boot_done.clone();

        let client_handle = std::thread::spawn(move || {
            let mut rsp = RspClient::connect(port, Duration::from_secs(10));
            let _ = rsp.send_cmd("qSupported:multiprocess-;swbreak+;hwbreak+");
            let stop0 = rsp.send_cmd("?");
            assert!(stop0.starts_with("T05") || stop0.starts_with("S05"));

            // Before `StartVcpu`, only `Tid(1)` (BSP) is initialized.
            assert_eq!(rsp.query_threads(), vec![1]);
            let (_rdi0, rsp_entry, rip_entry) = rsp.read_x86_64_rdi_rsp_rip(1);
            assert_eq!(rip_entry, sym_start);
            assert_ne!(rsp_entry, 0);

            // Plant a software breakpoint (`0xCC`) at `dispatch` (called only during `call`,
            // never during `boot`) and continue boot to completion.
            assert_eq!(rsp.send_cmd(&format!("Z0,{sym_dispatch:x},1")), "OK");

            use std::io::Write;
            let cmd = "vCont;c";
            let sum: u8 = cmd.bytes().fold(0u8, |a, b| a.wrapping_add(b));
            rsp.stream
                .write_all(format!("${cmd}#{sum:02x}").as_bytes())
                .unwrap();
            rsp.stream.flush().unwrap();

            boot_done_client.wait();

            // 2a. Hit `0xCC` software breakpoint on BSP (`tid = 1`) at `dispatch`.
            let sw_stop = rsp.recv_packet();
            assert!(
                sw_stop.contains("T05") && sw_stop.contains("thread:01;"),
                "expected SW BP stop on tid 1 at dispatch, got {sw_stop}"
            );
            let expected_tids: Vec<u32> = (1..=count as u32).collect();
            assert_eq!(rsp.query_threads(), expected_tids);

            let mut rsps = HashSet::new();
            for tid in 1..=count as u32 {
                let (rdi, sp, rip) = rsp.read_x86_64_rdi_rsp_rip(tid);
                assert_ne!(sp, 0);
                assert!(rsps.insert(sp), "duplicate RSP {sp:#x} on tid {tid}");
                assert_eq!(rsp.read_mem(tid, sp - 32, 32).len(), 32);
                if tid == 1 {
                    assert_eq!(rip, sym_dispatch);
                } else if rip == sym_ap_resume {
                    assert_eq!(rdi, u64::from(tid - 1));
                }
            }

            // `F2` regression check: if AP 1 (`tid = 2`) is parked at `_hyperlight_ap_resume`,
            // scheduler-locked `vCont;s:2` returns an immediate trap without deadlocking.
            let (_, _, ap1_rip_pre) = rsp.read_x86_64_rdi_rsp_rip(2);
            if ap1_rip_pre == sym_ap_resume {
                let parked_step = rsp.send_cmd("vCont;s:2");
                assert!(
                    parked_step.contains("T05") && parked_step.contains("thread:02;"),
                    "expected immediate stop on parked tid 2, got {parked_step}"
                );
            }

            // Remove `Z0` at `dispatch` and plant `Z1` (`DR0`) on `_hyperlight_ap_resume`, then
            // continue (`vCont;c`): `dispatch` sends `0xf1` IPI to AP 1 via `outl %eax, $111`,
            // waking AP 1 onto `_hyperlight_ap_resume`.
            assert_eq!(rsp.send_cmd(&format!("z0,{sym_dispatch:x},1")), "OK");
            assert_eq!(rsp.send_cmd(&format!("Z1,{sym_ap_resume:x},1")), "OK");

            let hw_stop = rsp.send_cmd("vCont;c");
            assert!(
                hw_stop.contains("T05") && hw_stop.contains("hwbreak:"),
                "expected HW BP hit on an AP, got {hw_stop}"
            );
            let ap_tid = {
                let after = hw_stop.split("thread:").nth(1).unwrap();
                let hex_tid = after.split(';').next().unwrap();
                u32::from_str_radix(hex_tid, 16).unwrap()
            };
            if count == 2 {
                assert_eq!(ap_tid, 2);
            } else {
                assert!((2..=count as u32).contains(&ap_tid));
            }
            let (_ap_rdi, _ap_rsp, ap_rip0) = rsp.read_x86_64_rdi_rsp_rip(ap_tid);
            assert_eq!(ap_rip0, sym_ap_resume);
            let (_bsp_rdi, _bsp_rsp, bsp_rip_before) = rsp.read_x86_64_rdi_rsp_rip(1);

            // Remove `Z1` and run scheduler-locked `vCont;s:<ap_tid>`: first instruction of
            // `_hyperlight_ap_resume` is `mov %cr3, %rax` (`0f 20 d8`, 3 bytes), while BSP stays
            // frozen at `bsp_rip_before`.
            assert_eq!(rsp.send_cmd(&format!("z1,{sym_ap_resume:x},1")), "OK");
            let expected_tag = format!("thread:{ap_tid:02x};");
            let step_stop = rsp.send_cmd(&format!("vCont;s:{ap_tid:x}"));
            assert!(
                step_stop.contains("T05") && step_stop.contains(&expected_tag),
                "expected DoneStep on tid {ap_tid}, got {step_stop}"
            );
            let (_ap_rdi1, _ap_rsp1, ap_rip1) = rsp.read_x86_64_rdi_rsp_rip(ap_tid);
            assert_eq!(
                ap_rip1,
                ap_rip0 + 3,
                "scheduler-locked single-step on tid {ap_tid} did not advance RIP past 3-byte mov %%cr3,%%rax"
            );
            let (_bsp_rdi1, _bsp_rsp1, bsp_rip_after) = rsp.read_x86_64_rdi_rsp_rip(1);
            assert_eq!(
                bsp_rip_after, bsp_rip_before,
                "BSP moved during scheduler-locked single-step of tid {ap_tid}"
            );

            // Mixed `vCont;s:<ap_tid>;c` advances `ap_tid` while peers run.
            let mixed_stop = rsp.send_cmd(&format!("vCont;s:{ap_tid:x};c"));
            assert!(mixed_stop.contains("T05"));

            // `F5` + `OwedOut` check: catch AP 1 (`tid = 2`) at `on_ipi` (`Z1`), step 4
            // instructions past `lock incl irq_count(%rip)` and LAPIC EOI (`0xfee000b0`) so AP 1
            // is active in `on_ipi` before `outl $112`, then run scheduler-locked `vCont;c:1`
            // so BSP `0` hits `Z0` at `step_call` AND continues all the way through `Action::Halt`
            // while AP 1 remains frozen at `park_at_barrier`!
            assert_eq!(rsp.send_cmd(&format!("Z1,{sym_on_ipi:x},1")), "OK");
            assert_eq!(rsp.send_cmd(&format!("Z0,{sym_step_call:x},1")), "OK");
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
                assert_eq!(rsp.send_cmd(&format!("z1,{sym_on_ipi:x},1")), "OK");
                let _ = rsp.send_cmd(&format!("vCont;s:{other_tid:x}"));
                assert_eq!(rsp.send_cmd(&format!("Z1,{sym_on_ipi:x},1")), "OK");
            }
            assert_eq!(rsp.send_cmd(&format!("z1,{sym_on_ipi:x},1")), "OK");
            for _ in 0..4 {
                let st = rsp.send_cmd("vCont;s:2");
                assert!(st.contains("T05") && st.contains("thread:02;"), "got {st}");
            }
            let (_, _, ap1_frozen_rip) = rsp.read_x86_64_rdi_rsp_rip(2);

            let bsp_sw_stop = rsp.send_cmd("vCont;c:1");
            assert!(
                bsp_sw_stop.contains("T05") && bsp_sw_stop.contains("thread:01;"),
                "expected BSP SW BP hit at step_call under vCont;c:1, got {bsp_sw_stop}"
            );
            assert_eq!(rsp.read_x86_64_rdi_rsp_rip(1).2, sym_step_call);
            assert_eq!(
                rsp.read_x86_64_rdi_rsp_rip(2).2,
                ap1_frozen_rip,
                "AP 1 moved during scheduler-locked vCont;c:1"
            );

            // Remove `Z0` at `step_call`, step 1 instruction across the restored prologue, re-arm
            // `Z0` at `dispatch` for call #2, and send `vCont;c:1` asynchronously so BSP `0` hits
            // `Action::Halt` while AP 1 is still frozen at `park_at_barrier`.
            assert_eq!(rsp.send_cmd(&format!("z0,{sym_step_call:x},1")), "OK");
            let post_prologue = rsp.send_cmd("vCont;s:1");
            assert!(post_prologue.contains("T05") && post_prologue.contains("thread:01;"));
            let (_, _, rip_after_prologue) = rsp.read_x86_64_rdi_rsp_rip(1);
            assert!(rip_after_prologue > sym_step_call);

            assert_eq!(rsp.send_cmd(&format!("Z0,{sym_dispatch:x},1")), "OK");
            let cmd_c1 = "vCont;c:1";
            let sum_c1: u8 = cmd_c1.bytes().fold(0u8, |a, b| a.wrapping_add(b));
            rsp.stream
                .write_all(format!("${cmd_c1}#{sum_c1:02x}").as_bytes())
                .unwrap();
            rsp.stream.flush().unwrap();

            // Call #2 hits `Z0` at `dispatch`; leave both `Z0` and `Z1` armed across detach (`D`)
            // so call #2 and a subsequent post-detach call #3 verify full breakpoint scrubbing.
            let call2_stop = rsp.recv_packet();
            assert!(
                call2_stop.contains("T05") && call2_stop.contains("thread:01;"),
                "expected call #2 SW BP hit on tid 1, got {call2_stop}"
            );
            assert_eq!(rsp.send_cmd(&format!("Z1,{sym_on_ipi:x},1")), "OK");
            assert_eq!(rsp.send_cmd("D"), "OK");
        });

        let mut sbox = SandboxBuilder::from_bytes(elf.clone())
            .scratch_size(0x20_0000)
            .num_vcpus(count as u32)
            .unwrap()
            .guest_debug_info(DebugInfo { port })
            .concurrent_host_function("echo", |v: u32| v + 10)
            .build_kvm_smp(Duration::from_secs(10))
            .unwrap();
        boot_done.wait();
        let step1: u32 = sbox.call("step", 7u32).unwrap();
        assert_eq!(step1, 17);
        let step2: u32 = sbox.call("step", 7u32).unwrap();
        assert_eq!(step2, 18);
        client_handle.join().unwrap();
        assert!(sbox.pause_smp().is_err());
        assert!(sbox.move_smp().is_err());
        let step3: u32 = sbox.call("step", 7u32).unwrap();
        assert_eq!(step3, 18);
    }
}
