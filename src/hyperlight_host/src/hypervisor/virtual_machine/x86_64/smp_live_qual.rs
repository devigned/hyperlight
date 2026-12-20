// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The Hyperlight Authors.

//! Live hardware qualification suite for Linux MSHV (`mshv3`) and Windows WHP
//! (`target_os = "windows"`) `x86_64` SMP (`2..=8` vCPUs), Unikraft `elfloader`
//! + `python-conformance.cpio`, Unikraft `futexping`, `crashdump`, and `gdb`.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Barrier};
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

use crate::mem::layout::KVM_SMP_HIGH_INITRD_GPA;
use crate::{HostFunctions, HyperlightError, Result, Sandbox, SandboxBuilder, new_error};

const ELFLOADER_SHA256: &str = "76e041cbc03e133ef041182e4d1c57036bb976d737b1025b2395c60a4a873ddf";
const HELLOWORLD_1VCPU_SHA256: &str =
    "affa21001b6a6e617b6169ae6c0e8488a75dfb8daae8acf6c9660253459f2be3";
const PYTHON_CONFORMANCE_SHA256: &str =
    "2e399c8770cc263d2bc2f7740d70eac0938bb715dfbaab50bf5c06b5cebdfa31";
const FUTEXPING_SHA256: &str = "144fddcf851785a905ef5e35346b6df9f681fcb62b4fcdad847c3a57f7fe9af9";

fn stage_dir() -> PathBuf {
    PathBuf::from(
        std::env::var_os("HYPERLIGHT_SMP_STAGE_DIR")
            .or_else(|| std::env::var_os("HL_STAGE_DIR"))
            .expect("set HYPERLIGHT_SMP_STAGE_DIR to staged x86-64 guest artifacts"),
    )
}

fn build_smp(builder: SandboxBuilder, timeout: Duration) -> Result<Sandbox> {
    #[cfg(target_os = "windows")]
    {
        builder.build_whp_smp(timeout)
    }
    #[cfg(not(target_os = "windows"))]
    {
        builder.build_mshv_smp(timeout)
    }
}

fn build_smp_cpl0_initrd(
    builder: SandboxBuilder,
    timeout: Duration,
    initrd_path: &std::path::Path,
) -> Result<Sandbox> {
    #[cfg(target_os = "windows")]
    {
        let sealed = crate::SealedWhpSmpInitrd::from_file(initrd_path)?;
        builder.build_whp_smp_with_sealed_initrd(
            timeout,
            Some((KVM_SMP_HIGH_INITRD_GPA, sealed)),
            true,
        )
    }
    #[cfg(not(target_os = "windows"))]
    {
        let sealed = crate::SealedMshvSmpInitrd::from_file(initrd_path)?;
        builder.build_mshv_smp_with_sealed_initrd(
            timeout,
            Some((KVM_SMP_HIGH_INITRD_GPA, sealed)),
            true,
        )
    }
}

fn build_qual_guest_elf() -> Vec<u8> {
    let dir = tempfile::tempdir().unwrap();
    let boot_s = r#"
.section .note.hyperlight-features,"a",@note
.balign 4
.long 11, 16, 2
.asciz "Hyperlight"
.balign 4
.quad 1
.long 8, 0

.text
.global _start
_start:
    lea bsp_stack_top(%rip), %rsp
    lea bsp_tables(%rip), %rdi
    call setup_tables
    cmp $4096, %esi
    jne bad_boot
    mov $1, %r12d
start_next:
    mov %r12d, %edi
    call start_ap
    inc %r12d
    cmp -0x1070, %r12
    jb start_next
    jmp all_started

start_ap:
    push %rdi
    call start_block
    mov %rax, %rsi
    lea ap_entry(%rip), %rax
    mov %rax, 0(%rsi)
    lea _hyperlight_ap_resume(%rip), %rax
    mov %rax, 8(%rsi)
    pop %rdi
    mov %rdi, %rax
    shl $12, %rax
    lea stacks(%rip), %rdx
    add %rdx, %rax
    mov %rax, 16(%rsi)
    lea counter(%rip), %rax
    mov %rax, 24(%rsi)
    mov %rax, 32(%rsi)
    mov %edi, %eax
    outl %eax, $110
    ret

all_started:
    xor %edi, %edi
    call echo
    lea -1(%r12), %eax
1:  pause
    cmp %eax, deadlines(%rip)
    jne 1b
    mov $1, %r12d
send_next:
    mov %r12d, %eax
    or $0xf10000, %eax
    outl %eax, $111
    inc %r12d
    cmp -0x1070, %r12
    jb send_next
    dec %r12d
1:  pause
    mov irq_count(%rip), %ecx
    cmp %r12d, %ecx
    jne 1b
    call init_calls
    mov $0x1100000000000000, %rax
    add %rsp, %rax
    mov %rax, -8(%rsp)
    lea dispatch(%rip), %rax
    outl %eax, $108

.global dispatch
dispatch:
    sub $16, %rsp
    mov $0x5a5a000000000000, %rax
    or %rsp, %rax
    mov %rax, (%rsp)
    call dispatch_c
    add $16, %rsp
    xor %eax, %eax
    outl %eax, $108

ap_entry:
    mov %rdi, %r12
    xor %r13d, %r13d
    rdtscp
    cmp %r12d, %ecx
    jne bad_boot
    mov $1, %eax
    cpuid
    shr $24, %ebx
    cmp %r12d, %ebx
    jne bad_boot
    lea ap_tables(%rip), %rdi
    imul $4352, %r12, %rax
    add %rax, %rdi
    call setup_tables
    mov %r12d, %edi
    call echo
    mov %r12d, %edi
    call start_block
    mov -0x1070, %rdx
    shl $6, %rdx
    movq $1000000, 16(%rax,%rdx)
    xor %eax, %eax
    outl %eax, $112

.global _hyperlight_ap_resume
_hyperlight_ap_resume:
    mov %rdi, %r12
    mov %cr3, %rax
    mov %rax, %cr3
    mov $0xa5a5000000000000, %rax
    or %r12, %rax
    mov %rax, -8(%rsp)
    mov %r12d, %edi
    call start_block
    mov -0x1070, %rdx
    shl $6, %rdx
    cmpq $0, 16(%rax,%rdx)
    je 1f
    movq $0, 16(%rax,%rdx)
    lock incl deadlines(%rip)
1:
    cmp $1, %r12d
    jne 3f
    mov %r13d, ap1_r13_witness(%rip)
3:
    sti
    nop
.global ap_after_ipi
ap_after_ipi:
    cli
    mov gang_epoch(%rip), %eax
    lea ap_gang_seen(%rip), %rcx
    cmp %eax, (%rcx,%r12,4)
    je 2f
    mov %eax, (%rcx,%r12,4)
    mov %r12d, %edi
    call echo
    lock incl gang_done(%rip)
2:
    xor %eax, %eax
    outl %eax, $112
    jmp _hyperlight_ap_resume

bad_boot:
    ud2

setup_tables:
    movabs $0x00af9b000000ffff, %rax
    mov %rax, 8(%rdi)
    lea 64(%rdi), %rax
    movw $103, 16(%rdi)
    mov %ax, 18(%rdi)
    shr $16, %rax
    mov %al, 20(%rdi)
    movb $0x89, 21(%rdi)
    mov %ah, 23(%rdi)
    shr $16, %rax
    mov %eax, 24(%rdi)
    movw $104, 166(%rdi)
    sub $16, %rsp
    movw $31, (%rsp)
    mov %rdi, 2(%rsp)
    lgdt (%rsp)
    mov $16, %eax
    ltr %ax
    lea 256(%rdi), %rdi
    lea on_ipi(%rip), %rax
    mov %ax, 0xf10(%rdi)
    movw $8, 0xf12(%rdi)
    movb $0x8e, 0xf15(%rdi)
    shr $16, %rax
    mov %ax, 0xf16(%rdi)
    shr $16, %rax
    mov %eax, 0xf18(%rdi)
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

.global on_ipi
on_ipi:
    lock incl irq_count(%rip)
    push %rax
    mov $0xfee000b0, %eax
    movl $0, (%rax)
    pop %rax
    iretq

.data
.balign 4
.global counter, irq_count, deadlines, gang_epoch, gang_done, ap_gang_seen, ap1_r13_witness
counter: .long 40
irq_count: .long 0
deadlines: .long 0
gang_epoch: .long 0
gang_done: .long 0
ap1_r13_witness: .long 0
ap_gang_seen: .zero 32

.bss
.balign 16
stacks: .skip 8 * 4096
.skip 4096
bsp_stack_top:
.balign 64
bsp_tables: .skip 4352
ap_tables: .skip 8 * 4352

.section .rodata
.global request, request_len, reply, reply59, reply_len
request: .incbin "request.bin"
request_end:
.balign 4
request_len: .long request_end - request
reply: .incbin "reply.bin"
reply_end:
.balign 4
reply_len: .long reply_end - reply
reply59: .incbin "reply59.bin"
.global idle_req, mcast_req, gang_req, step_req, cbkl_req, req_msg_len
idle_req: .incbin "idle.bin"
idle_req_end:
.balign 4
req_msg_len: .long idle_req_end - idle_req
mcast_req: .incbin "mcast.bin"
gang_req: .incbin "gang.bin"
step_req: .incbin "step.bin"
cbkl_req: .incbin "cbkl.bin"
.section .note.GNU-stack,"",@progbits
"#;

    let queues_c = r#"
#include <stdint.h>

extern const unsigned char request[], reply[], reply59[];
extern const uint32_t request_len, reply_len, req_msg_len;
extern const unsigned char idle_req[], mcast_req[], gang_req[], step_req[], cbkl_req[];
extern volatile uint32_t irq_count, gang_epoch, gang_done, ap1_r13_witness;

#define META_TOP_END UINT64_C(0xfffffffffffff000)
#define SCRATCH_OFFSET UINT64_C(0xffffffeffffff000)

struct desc {
    uint64_t addr;
    uint32_t len;
    uint16_t id, flags;
};

static uint64_t meta(unsigned offset) {
    return *(const uint64_t *)(META_TOP_END - offset);
}

static uint64_t align_up(uint64_t n, unsigned alignment) {
    return (n + alignment - 1) & -(uint64_t)alignment;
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

uintptr_t start_block(unsigned id) {
    return arena() + start_offset() + 64 * id;
}

static uintptr_t ipi_ctl(unsigned id) {
    return arena() + start_offset() + 64 * meta(0x70) + 64 * id;
}

static unsigned calls;
static unsigned h2g_slot;
static unsigned g2h_slot[8];
static int h2g_wrap = 1;
static int g2h_wrap[8] = {1, 1, 1, 1, 1, 1, 1, 1};

static inline uint16_t avail_flags(int w) {
    return w ? 0x0080 : 0x8000;
}

static inline uint16_t used_flags(int w) {
    return w ? 0x8080 : 0x0000;
}

void echo_at(unsigned id, unsigned slot) {
    uint64_t base = arena();
    uint64_t ring = id ? base + id * ring_stride(0x40) + ring_stride(0x58) : base;
    uint64_t pool = base + align_up(start_offset() + 128 * meta(0x70), 4096);
    if (id)
        pool += (id * meta(0x48) + meta(0x60)) * 4096;
    unsigned qsz = (unsigned)meta(0x40);
    unsigned idx0 = slot & (qsz - 1);
    unsigned idx1 = (slot + 1) & (qsz - 1);
    int w0 = g2h_wrap[id];
    int w1 = (idx1 == 0) ? !w0 : w0;
    volatile struct desc *q = (volatile struct desc *)ring;
    volatile unsigned char *buf = (volatile unsigned char *)pool;
    for (unsigned i = 0; i < request_len; ++i)
        buf[i] = request[i];
    *(volatile uint32_t *)(pool + 4) = (id + 1) + calls * 16;
    q[idx0].addr = pool;
    q[idx0].len = request_len;
    q[idx0].id = idx0;
    q[idx1].addr = pool + 512;
    q[idx1].len = 512;
    q[idx1].id = idx1;
    q[idx1].flags = avail_flags(w1) | 2;
    __atomic_store_n(&q[idx0].flags, avail_flags(w0) | 1, __ATOMIC_RELEASE);
    if (slot + 2 >= qsz) {
        g2h_slot[id] = (slot + 2) & (qsz - 1);
        g2h_wrap[id] = !w0;
    } else {
        g2h_slot[id] = slot + 2;
    }
    __asm__ volatile ("outl %%eax, $109" : : "a"(0) : "memory");
    if ((__atomic_load_n(&q[idx0].flags, __ATOMIC_ACQUIRE) & 0x8080) != used_flags(w0))
        __builtin_trap();
}

void echo(unsigned id) {
    echo_at(id, g2h_slot[id]);
}

void init_calls(void) {
    uint64_t ring = arena() + ring_stride(0x40);
    volatile struct desc *q = (volatile struct desc *)ring;
    uint64_t pool = arena() + align_up(start_offset() + 128 * meta(0x70), 4096);
    pool += meta(0x48) * 4096;
    unsigned cap = (unsigned)meta(0x58);
    for (unsigned i = 0; i < cap; ++i) {
        q[i].addr = pool + (i % 8) * meta(0x68);
        q[i].len = meta(0x68);
        q[i].id = i;
        __atomic_store_n(&q[i].flags, 0x82, __ATOMIC_RELEASE);
    }
    *(volatile uint64_t *)align_up(ring + 16 * meta(0x58) + 8, 8) = 1;
}

static int msg_eq(const volatile unsigned char *in, const unsigned char *pat) {
    for (unsigned j = 0; j < req_msg_len; ++j) {
        if (j >= 4 && j < 8)
            continue;
        if (in[j] != pat[j])
            return 0;
    }
    return 1;
}

void dispatch_c(void) {
    unsigned h2g_sz = (unsigned)meta(0x58);
    unsigned slot = h2g_slot;
    volatile struct desc *h2g = (volatile struct desc *)(arena() + ring_stride(0x40));
    if ((__atomic_load_n(&h2g[slot].flags, __ATOMIC_ACQUIRE) & 0x8080) != used_flags(h2g_wrap) ||
        h2g[slot].len != req_msg_len)
        __builtin_trap();
    uint64_t pool = arena() + align_up(start_offset() + 128 * meta(0x70), 4096);
    uint64_t buf_addr = pool + meta(0x48) * 4096 + (slot % 8) * meta(0x68);
    const volatile unsigned char *in = (const volatile unsigned char *)buf_addr;
    const uint32_t cid = *(const volatile uint32_t *)(in + 4);
    calls++;

    uint32_t count = (uint32_t)meta(0x70);
    if (msg_eq(in, idle_req)) {
        /* Do not wake any AP; return immediately so dormant_ap_epochs increments! */
    } else if (msg_eq(in, mcast_req)) {
        uint32_t before = __atomic_load_n(&irq_count, __ATOMIC_ACQUIRE);
        uint64_t mask = ((UINT64_C(1) << count) - 1) & ~UINT64_C(1);
        *(volatile uint64_t *)ipi_ctl(0) = mask;
        uint32_t val = (0xf1u << 16) | 0xffffu;
        __asm__ volatile ("outl %0, $111" :: "a"(val) : "memory");
        while (__atomic_load_n(&irq_count, __ATOMIC_ACQUIRE) < before + (count - 1))
            __asm__ volatile ("pause" ::: "memory");
        for (unsigned s = 0; s < 50000; ++s)
            __asm__ volatile ("pause" ::: "memory");
    } else if (msg_eq(in, gang_req)) {
        __atomic_store_n(&gang_done, 0, __ATOMIC_RELEASE);
        __atomic_add_fetch(&gang_epoch, 1, __ATOMIC_SEQ_CST);
        uint64_t mask = ((UINT64_C(1) << count) - 1) & ~UINT64_C(1);
        *(volatile uint64_t *)ipi_ctl(0) = mask;
        uint32_t val = (0xf1u << 16) | 0xffffu;
        __asm__ volatile ("outl %0, $111" :: "a"(val) : "memory");
        echo(0);
        while (__atomic_load_n(&gang_done, __ATOMIC_ACQUIRE) < count - 1)
            __asm__ volatile ("pause" ::: "memory");
        for (unsigned s = 0; s < 50000; ++s)
            __asm__ volatile ("pause" ::: "memory");
    } else if (msg_eq(in, step_req)) {
        uint32_t before = __atomic_load_n(&irq_count, __ATOMIC_ACQUIRE);
        uint32_t val = (0xf1u << 16) | 1u;
        __asm__ volatile ("outl %0, $111" :: "a"(val) : "memory");
        while (__atomic_load_n(&irq_count, __ATOMIC_ACQUIRE) < before + 1)
            __asm__ volatile ("pause" ::: "memory");
        echo(0);
    } else if (msg_eq(in, cbkl_req)) {
        echo(0);
    } else {
        __builtin_trap();
    }

    /* Repost H2G buffer for next wrap */
    h2g[slot].addr = buf_addr;
    h2g[slot].len = meta(0x68);
    h2g[slot].id = slot;
    __atomic_store_n(&h2g[slot].flags, avail_flags(!h2g_wrap) | 2, __ATOMIC_RELEASE);
    if (slot + 1 >= h2g_sz) {
        h2g_slot = 0;
        h2g_wrap = !h2g_wrap;
    } else {
        h2g_slot = slot + 1;
    }

    /* Publish G2H result */
    unsigned qsz = (unsigned)meta(0x40);
    unsigned rslot = g2h_slot[0] & (qsz - 1);
    int rw = g2h_wrap[0];
    volatile struct desc *q = (volatile struct desc *)arena();
    volatile unsigned char *out = (volatile unsigned char *)pool;
    const unsigned char *src_reply =
        (__atomic_load_n(&ap1_r13_witness, __ATOMIC_ACQUIRE) == 0x2au) ? reply59 : reply;
    for (unsigned j = 0; j < reply_len; ++j)
        out[j] = src_reply[j];
    *(volatile uint32_t *)(out + 4) = cid;
    q[rslot].addr = pool;
    q[rslot].len = reply_len;
    q[rslot].id = rslot;
    __atomic_store_n(&q[rslot].flags, avail_flags(rw), __ATOMIC_RELEASE);
    if (rslot + 1 >= qsz) {
        g2h_slot[0] = 0;
        g2h_wrap[0] = !rw;
    } else {
        g2h_slot[0] = rslot + 1;
    }
}
"#;

    std::fs::write(dir.path().join("qual_boot.S"), boot_s).unwrap();
    std::fs::write(dir.path().join("qual_queues.c"), queues_c).unwrap();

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
    write_reply(59, "reply59.bin", &mut buf);
    // All 4-char guest call names so serialized length matches `req_msg_len`!
    write_call("idle", FunctionCallType::Guest, "idle.bin", &mut buf);
    write_call("mcst", FunctionCallType::Guest, "mcast.bin", &mut buf);
    write_call("gang", FunctionCallType::Guest, "gang.bin", &mut buf);
    write_call("step", FunctionCallType::Guest, "step.bin", &mut buf);
    write_call("cbkl", FunctionCallType::Guest, "cbkl.bin", &mut buf);

    let out_elf = dir.path().join("qual.elf");
    #[cfg(target_os = "windows")]
    let mut cmd = {
        let mut c = std::process::Command::new("clang");
        c.args(["--target=x86_64-unknown-linux-gnu", "-fuse-ld=lld"]);
        c
    };
    #[cfg(not(target_os = "windows"))]
    let mut cmd = std::process::Command::new("cc");

    let output = cmd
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
        .arg(&out_elf)
        .arg("qual_boot.S")
        .arg("qual_queues.c")
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "qual ELF compile failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    std::fs::read(out_elf).unwrap()
}

#[test]
#[ignore = "live hypervisor qualification"]
fn qual_multicast_dormant_elision_concurrent_g2h_and_mid_callback_kill() {
    let elf = build_qual_guest_elf();

    for count in [2usize, 4, 8] {
        let caller_tid = std::thread::current().id();
        let gang_active = Arc::new(AtomicBool::new(false));
        let settle_bsp = Arc::new(AtomicBool::new(false));
        let gang_barrier = Arc::new(Barrier::new(count));
        let gang_ref = gang_active.clone();
        let settle_ref = settle_bsp.clone();
        let bar_ref = gang_barrier.clone();

        let mut sbox = build_smp(
            SandboxBuilder::from_bytes(elf.clone())
                .scratch_size(0x40_0000)
                .num_vcpus(count as u32)
                .unwrap()
                .concurrent_host_function("echo", move |v: u32| -> u32 {
                    let on_bsp = std::thread::current().id() == caller_tid;
                    if gang_ref.load(Ordering::Acquire) {
                        bar_ref.wait();
                        if on_bsp {
                            std::thread::sleep(Duration::from_millis(15));
                        }
                    } else if settle_ref.load(Ordering::Acquire) && on_bsp {
                        std::thread::sleep(Duration::from_millis(15));
                    }
                    v + 10
                }),
            Duration::from_secs(10),
        )
        .unwrap();

        // 1. Hold BSP 5 ms in `cbkl` (`echo(0)` with no IPI) so any post-boot AP finishes
        // retiring into `ParkVcpu(112)`, then verify exact `3*(N-1)` dormant-AP elisions.
        settle_bsp.store(true, Ordering::Release);
        assert_eq!(sbox.call::<u32>("cbkl", 7u32).unwrap(), 17);
        settle_bsp.store(false, Ordering::Release);

        let s0 = sbox.smp_exit_stats().unwrap();
        for _ in 0..3 {
            assert_eq!(sbox.call::<u32>("idle", 7u32).unwrap(), 17);
        }
        let s1 = sbox.smp_exit_stats().unwrap();
        assert_eq!(
            s1.dormant_ap_epochs - s0.dormant_ap_epochs,
            3 * (count as u64 - 1),
            "expected exact 3*(N-1) dormant_ap_epochs on {count} vCPUs"
        );

        // 2. 0xFFFF multicast xAPIC IPI waking all dormant APs 1..count.
        assert_eq!(sbox.call::<u32>("mcst", 7u32).unwrap(), 17);
        let s2 = sbox.smp_exit_stats().unwrap();
        assert!(s2.send_ipi_exits > s1.send_ipi_exits);
        assert!(s2.signal_msis >= s1.signal_msis + (count as u64 - 1));

        // 3. True concurrent G2H across all `count` vCPUs simultaneously with 0 kicks!
        gang_active.store(true, Ordering::Release);
        let kicks_before = sbox.smp_exit_stats().unwrap().kick_eintr_exits;
        assert_eq!(sbox.call::<u32>("gang", 7u32).unwrap(), 17);
        gang_active.store(false, Ordering::Release);
        let s3 = sbox.smp_exit_stats().unwrap();
        assert_eq!(
            s3.kick_eintr_exits - kicks_before,
            0,
            "concurrent G2H across {count} vCPUs must incur 0 kicks"
        );

        // 4. Subsequent idle call elides all `count - 1` parked APs immediately.
        assert_eq!(sbox.call::<u32>("idle", 7u32).unwrap(), 17);
        let s4 = sbox.smp_exit_stats().unwrap();
        assert_eq!(
            s4.dormant_ap_epochs - s3.dormant_ap_epochs,
            count as u64 - 1
        );
    }

    // 5. InterruptHandle::kill() mid-host-callback + 8-vCPU slot reuse.
    let cb_entered = Arc::new(Barrier::new(2));
    let cb_entered_ref = cb_entered.clone();
    let cb_killed = Arc::new(Barrier::new(2));
    let cb_killed_ref = cb_killed.clone();
    let trap_cb = Arc::new(AtomicBool::new(false));
    let trap_cb_ref = trap_cb.clone();
    let cb_finished = Arc::new(AtomicBool::new(false));
    let cb_finished_ref = cb_finished.clone();

    let mut sbox = build_smp(
        SandboxBuilder::from_bytes(elf.clone())
            .scratch_size(0x40_0000)
            .num_vcpus(4)
            .unwrap()
            .concurrent_host_function("echo", move |v: u32| -> u32 {
                if trap_cb_ref.load(Ordering::Acquire) {
                    cb_entered_ref.wait();
                    cb_killed_ref.wait();
                    std::thread::sleep(Duration::from_millis(15));
                    cb_finished_ref.store(true, Ordering::Release);
                }
                v + 10
            }),
        Duration::from_secs(10),
    )
    .unwrap();
    trap_cb.store(true, Ordering::Release);
    let handle = sbox.interrupt_handle();
    let killer = std::thread::spawn(move || {
        cb_entered.wait();
        assert!(handle.kill());
        cb_killed.wait();
    });
    let err = sbox.call::<u32>("cbkl", 7u32).unwrap_err();
    assert!(matches!(err, HyperlightError::ExecutionCanceledByHost()));
    assert!(
        cb_finished.load(Ordering::Acquire),
        "call() must wait for in-flight host callback before returning ExecutionCanceledByHost"
    );
    killer.join().unwrap();
    drop(sbox);

    let mut sbox8 = build_smp(
        SandboxBuilder::from_bytes(elf)
            .scratch_size(0x40_0000)
            .num_vcpus(8)
            .unwrap()
            .concurrent_host_function("echo", |v: u32| v + 10),
        Duration::from_secs(10),
    )
    .unwrap();
    assert_eq!(sbox8.call::<u32>("step", 7u32).unwrap(), 17);
}

#[cfg(crashdump)]
#[test]
#[ignore = "live hypervisor qualification"]
fn qual_crashdump_xstate_pt_load_and_gdb_batch() {
    let elf = build_qual_guest_elf();
    for count in [2usize, 4] {
        let dir = tempfile::tempdir().unwrap();
        let mut sbox = build_smp(
            SandboxBuilder::from_bytes(elf.clone())
                .scratch_size(0x40_0000)
                .num_vcpus(count as u32)
                .unwrap()
                .guest_core_dump(true)
                .concurrent_host_function("echo", |v: u32| v + 10),
            Duration::from_secs(10),
        )
        .unwrap();
        assert_eq!(sbox.call::<u32>("step", 7u32).unwrap(), 17);
        sbox.generate_crashdump_to_dir(dir.path()).unwrap();

        let core_path = std::fs::read_dir(dir.path())
            .unwrap()
            .filter_map(|e| e.ok().map(|e| e.path()))
            .find(|p| {
                p.file_name()
                    .and_then(|s| s.to_str())
                    .is_some_and(|n| n.starts_with("hl_core_") && n.ends_with(".elf"))
            })
            .unwrap();
        let bytes = std::fs::read(&core_path).unwrap();
        let parsed = goblin::elf::Elf::parse(&bytes).unwrap();
        assert_eq!(parsed.header.e_type, goblin::elf::header::ET_CORE);
        assert_eq!(parsed.header.e_machine, goblin::elf::header::EM_X86_64);

        let mut pr_threads = Vec::new();
        let mut xstate_notes = 0usize;
        let mut auxv_notes = 0usize;
        for note in parsed.iter_note_headers(&bytes).unwrap() {
            let note = note.unwrap();
            if note.name == "CORE" && note.n_type == 1 {
                let tid = u32::from_le_bytes(note.desc[32..36].try_into().unwrap());
                let rip =
                    u64::from_le_bytes(note.desc[112 + 16 * 8..112 + 17 * 8].try_into().unwrap());
                let rsp =
                    u64::from_le_bytes(note.desc[112 + 19 * 8..112 + 20 * 8].try_into().unwrap());
                pr_threads.push((tid, rip, rsp));
            } else if note.name == "LINUX" && note.n_type == 0x202 {
                xstate_notes += 1;
            } else if note.name == "CORE" && note.n_type == 6 {
                auxv_notes += 1;
            }
        }
        assert_eq!(pr_threads.len(), count);
        assert_eq!(xstate_notes, count);
        assert_eq!(auxv_notes, 1);

        // Verify distinct per-vCPU RSPs and readable PT_LOAD stack frames.
        let mut rsps = std::collections::BTreeSet::new();
        for &(tid, rip, rsp) in &pr_threads {
            assert_ne!(rip, 0, "tid {tid} RIP must be non-zero");
            assert!(rsps.insert(rsp), "tid {tid} RSP {rsp:#x} collided");
            let check_va = rsp.wrapping_sub(8);
            let ph = parsed
                .program_headers
                .iter()
                .find(|p| {
                    p.p_type == goblin::elf::program_header::PT_LOAD
                        && check_va >= p.p_vaddr
                        && check_va + 8 <= p.p_vaddr + p.p_filesz
                })
                .expect("vCPU stack must be covered by PT_LOAD");
            let file_off = (ph.p_offset + (check_va - ph.p_vaddr)) as usize;
            let _val = u64::from_le_bytes(bytes[file_off..file_off + 8].try_into().unwrap());
        }

        #[cfg(target_os = "linux")]
        {
            let elf_guest_path = dir.path().join("guest.elf");
            std::fs::write(&elf_guest_path, &elf).unwrap();
            if let Ok(gdb_out) = std::process::Command::new("gdb")
                .args([
                    "--nx",
                    "--batch",
                    "-ex",
                    "info threads",
                    "-ex",
                    "thread apply all bt",
                ])
                .arg(&elf_guest_path)
                .arg(&core_path)
                .output()
            {
                assert!(
                    gdb_out.status.success(),
                    "gdb core inspection failed: {}",
                    String::from_utf8_lossy(&gdb_out.stderr)
                );
                let stdout = String::from_utf8_lossy(&gdb_out.stdout);
                for tid in 1..=count {
                    assert!(
                        stdout.contains(&format!("LWP {tid})")),
                        "gdb info threads missing LWP {tid}: {stdout}"
                    );
                }
            }
        }
    }
}

#[cfg(gdb)]
#[test]
#[ignore = "live hypervisor qualification"]
fn qual_gdb_rsp_parked_step_and_scheduler_lock_continue_to_halt() {
    use std::io::{Read, Write};
    use std::net::{TcpListener, TcpStream, ToSocketAddrs};

    use crate::sandbox::config::DebugInfo;

    let elf = build_qual_guest_elf();
    let parsed = goblin::elf::Elf::parse(&elf).unwrap();
    let sym = |name: &str| -> u64 {
        parsed
            .syms
            .iter()
            .find_map(|s| (parsed.strtab.get_at(s.st_name) == Some(name)).then_some(s.st_value))
            .unwrap()
    };
    let sym_dispatch = sym("dispatch");
    let sym_ap_resume = sym("_hyperlight_ap_resume");
    let sym_on_ipi = sym("on_ipi");

    for count in [2usize, 4] {
        let port = TcpListener::bind("localhost:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        let boot_done = Arc::new(Barrier::new(2));
        let boot_done_client = boot_done.clone();

        let client = std::thread::spawn(move || {
            let addrs: Vec<_> = ("localhost", port).to_socket_addrs().unwrap().collect();
            let deadline = Instant::now() + Duration::from_secs(10);
            let mut stream = loop {
                if let Some(s) = addrs
                    .iter()
                    .find_map(|a| TcpStream::connect_timeout(a, Duration::from_millis(50)).ok())
                {
                    break s;
                }
                assert!(Instant::now() < deadline, "GDB connect timed out");
                std::thread::sleep(Duration::from_millis(10));
            };
            stream
                .set_read_timeout(Some(Duration::from_secs(10)))
                .unwrap();
            stream.set_nodelay(true).unwrap();

            let recv = |st: &mut TcpStream| -> String {
                let mut b = [0u8; 1];
                loop {
                    st.read_exact(&mut b).unwrap();
                    if b[0] == b'$' {
                        break;
                    }
                }
                let mut raw = Vec::new();
                loop {
                    st.read_exact(&mut b).unwrap();
                    if b[0] == b'#' {
                        break;
                    }
                    raw.push(b[0]);
                }
                let mut csum = [0u8; 2];
                st.read_exact(&mut csum).unwrap();
                st.write_all(b"+").unwrap();
                st.flush().unwrap();
                let mut out = Vec::new();
                let mut i = 0;
                while i < raw.len() {
                    if raw[i] == b'*' && i + 1 < raw.len() && !out.is_empty() {
                        let prev = *out.last().unwrap();
                        out.extend(std::iter::repeat_n(prev, usize::from(raw[i + 1] - 29)));
                        i += 2;
                    } else {
                        out.push(raw[i]);
                        i += 1;
                    }
                }
                String::from_utf8(out).unwrap()
            };
            let send = |st: &mut TcpStream, cmd: &str| -> String {
                let sum: u8 = cmd.bytes().fold(0u8, |a, x| a.wrapping_add(x));
                st.write_all(format!("${cmd}#{sum:02x}").as_bytes())
                    .unwrap();
                st.flush().unwrap();
                recv(st)
            };

            let _ = send(&mut stream, "qSupported:multiprocess-;swbreak+;hwbreak+");
            let _ = send(&mut stream, "?");
            assert_eq!(send(&mut stream, "qfThreadInfo"), "m01");

            // Hit Z0 at `dispatch` on Call #1.
            assert_eq!(send(&mut stream, &format!("Z0,{sym_dispatch:x},1")), "OK");
            stream.write_all(b"$vCont;c#a8").unwrap();
            stream.flush().unwrap();
            boot_done_client.wait();

            let sw1 = recv(&mut stream);
            assert!(sw1.contains("T05") && sw1.contains("thread:01;"));

            // Verify all `count` threads are now initialized!
            let threads = send(&mut stream, "qfThreadInfo");
            for tid in 1..=count {
                assert!(
                    threads.contains(&format!("{tid:02x}")),
                    "qfThreadInfo {threads} missing tid {tid}"
                );
            }

            // Verify scheduler-locked `vCont;s:2` on a parked AP returns an immediate T05 stop.
            let parse_rip = |hex: &str| -> u64 {
                let sub = &hex[16 * 16..17 * 16];
                let mut bytes = [0u8; 8];
                for (i, slot) in bytes.iter_mut().enumerate() {
                    *slot = u8::from_str_radix(&sub[i * 2..i * 2 + 2], 16).unwrap();
                }
                u64::from_le_bytes(bytes)
            };
            assert_eq!(send(&mut stream, "Hg2"), "OK");
            if parse_rip(&send(&mut stream, "g")) == sym_ap_resume {
                let parked_step = send(&mut stream, "vCont;s:2");
                assert!(
                    parked_step.contains("T05") && parked_step.contains("thread:02;"),
                    "unexpected parked AP step reply: {parked_step}"
                );
            }

            // Plant Z1 HW BP on `on_ipi` so AP 1 hits a real hardware breakpoint.
            assert_eq!(send(&mut stream, &format!("z0,{sym_dispatch:x},1")), "OK");
            assert_eq!(send(&mut stream, &format!("Z1,{sym_on_ipi:x},1")), "OK");
            let hw = send(&mut stream, "vCont;c");
            assert!(hw.contains("T05") && hw.contains("hwbreak:"));
            assert_eq!(send(&mut stream, &format!("z1,{sym_on_ipi:x},1")), "OK");

            // Step AP 1 (`tid=2`) once (`lock incl irq_count(%rip)`), re-arm Z1 at `on_ipi`,
            // and run `vCont;c:1` so BSP finishes Call #1 `Halt` while AP 1 stays frozen at
            // `park_at_barrier` with Z1 still configured.
            let step_ap = send(&mut stream, "vCont;s:2");
            assert!(step_ap.contains("T05") && step_ap.contains("thread:02;"));
            assert_eq!(send(&mut stream, &format!("Z1,{sym_on_ipi:x},1")), "OK");
            assert_eq!(send(&mut stream, &format!("Z0,{sym_dispatch:x},1")), "OK");
            let sw2 = send(&mut stream, "vCont;c:1");
            assert!(
                sw2.contains("T05") && sw2.contains("thread:01;"),
                "expected Z0 hit on Call #2 after vCont;c:1 Halt: {sw2}"
            );

            // Let Call #2 (`cbkl` with 5 ms settle) finish while Z1 (`on_ipi`) remains armed so
            // AP 1 enters `step` with DR0/DR7 active in hardware and parks at `ParkVcpu(112)`.
            assert_eq!(send(&mut stream, &format!("z0,{sym_dispatch:x},1")), "OK");
            let step_past_prolog = send(&mut stream, "vCont;s:1");
            assert!(step_past_prolog.contains("T05") && step_past_prolog.contains("thread:01;"));
            assert_eq!(send(&mut stream, &format!("Z0,{sym_dispatch:x},1")), "OK");
            let sw3 = send(&mut stream, "vCont;c");
            assert!(
                sw3.contains("T05") && sw3.contains("thread:01;"),
                "expected Z0 hit on Call #3 (`idle`) while AP 1 is dormant: {sw3}"
            );

            // While AP 1 (`tid=2`) is dormant/parked and BOTH `Z0` and `Z1` remain armed:
            // edit AP 1's `%r13` (register index 13) to `0x2a` via `Hg2` + `G`, then detach (`D`)
            // without clearing `Z0` or `Z1`. Call #3 (`idle`) completes without waking AP 1, and
            // Call #4 (`step`) must wake AP 1 past `on_ipi` without `#DB` and observe `%r13 == 0x2a`!
            assert_eq!(send(&mut stream, "Hg2"), "OK");
            let mut ap_regs_hex = send(&mut stream, "g");
            assert_eq!(
                parse_rip(&ap_regs_hex),
                sym_ap_resume,
                "AP 1 must be parked at _hyperlight_ap_resume"
            );
            ap_regs_hex.replace_range(13 * 16..14 * 16, "2a00000000000000");
            assert_eq!(send(&mut stream, &format!("G{ap_regs_hex}")), "OK");
            assert_eq!(send(&mut stream, "D"), "OK");
        });

        let settle_bsp = Arc::new(AtomicBool::new(false));
        let settle_ref = settle_bsp.clone();
        let mut sbox = build_smp(
            SandboxBuilder::from_bytes(elf.clone())
                .scratch_size(0x40_0000)
                .num_vcpus(count as u32)
                .unwrap()
                .guest_debug_info(DebugInfo { port })
                .concurrent_host_function("echo", move |v: u32| -> u32 {
                    if settle_ref.load(Ordering::Acquire) {
                        std::thread::sleep(Duration::from_millis(15));
                    }
                    v + 10
                }),
            Duration::from_secs(15),
        )
        .unwrap();
        boot_done.wait();
        assert_eq!(sbox.call::<u32>("step", 7u32).unwrap(), 17);
        settle_bsp.store(true, Ordering::Release);
        assert_eq!(sbox.call::<u32>("cbkl", 7u32).unwrap(), 17);
        settle_bsp.store(false, Ordering::Release);
        assert_eq!(sbox.call::<u32>("idle", 7u32).unwrap(), 17);
        client.join().unwrap();
        assert_eq!(sbox.call::<u32>("step", 7u32).unwrap(), 59);
    }
}

#[derive(Default)]
struct UnikraftState {
    stdout: Vec<u8>,
    stderr: Vec<u8>,
    driver_ready: bool,
    call_done: Option<(i32, Vec<u8>)>,
    exited: Option<i32>,
}

struct UnikraftHarness {
    state: Arc<Mutex<UnikraftState>>,
    env_version: u64,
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

fn calibrate_host_tsc_hz() -> u64 {
    let t0 = Instant::now();
    // SAFETY: `rdtsc` has no memory-safety preconditions on x86-64.
    let c0 = unsafe { core::arch::x86_64::_rdtsc() };
    std::thread::sleep(Duration::from_millis(20));
    let elapsed = t0.elapsed();
    // SAFETY: `rdtsc` has no memory-safety preconditions on x86-64.
    let c1 = unsafe { core::arch::x86_64::_rdtsc() };
    let delta = u128::from(c1.saturating_sub(c0));
    u64::try_from((delta * 1_000_000_000) / elapsed.as_nanos()).unwrap_or(2_500_000_000)
}

impl UnikraftHarness {
    fn new(initrd_base: u64, initrd_len: u64, cmdline: &'static str) -> (Self, HostFunctions) {
        let state = Arc::new(Mutex::new(UnikraftState::default()));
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
            .register_concurrent_host_function("GetCmdLine", move || Ok(cmdline.to_string()))
            .unwrap();
        funcs
            .register_concurrent_host_function("GetMounts", || Ok(String::new()))
            .unwrap();
        let budget = ((256u64 << 20) * 3) / 4;
        funcs
            .register_concurrent_host_function("GetPagingBudget", move || Ok(budget))
            .unwrap();
        funcs
            .register_concurrent_host_function("GetInitrdBase", move || Ok(initrd_base))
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
        let tsc_hz = calibrate_host_tsc_hz();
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
                let mut buf = Vec::with_capacity(16);
                buf.extend_from_slice(&ns.to_le_bytes());
                buf.extend_from_slice(&0u32.to_le_bytes());
                buf.extend_from_slice(&0u32.to_le_bytes());
                Ok(buf)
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
            if self.state.lock().call_done.is_none() && self.state.lock().exited.is_none() {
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
                "ConsoleIsTerminal" | "ReadStdin" => {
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

fn unikraft_base_builder(elf: Vec<u8>, num_vcpus: u32, funcs: HostFunctions) -> SandboxBuilder {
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
        .num_vcpus(num_vcpus)
        .unwrap()
        .host_functions(funcs)
}

#[test]
#[ignore = "live hypervisor qualification"]
fn qual_unikraft_elfloader_python_and_futexping_4vcpu() {
    let stage = stage_dir();
    let elfloader_path = stage
        .join("kernels")
        .join("smp-x86_64")
        .join("elfloader_hyperlight-x86_64");
    let initrd_path = stage.join("rootfs").join("python-conformance.cpio");
    let futexping_path = stage
        .join("fixtures")
        .join("futexping")
        .join("futexping_hyperlight-x86_64");

    let elfloader = std::fs::read(&elfloader_path).unwrap();
    let initrd = std::fs::read(&initrd_path).unwrap();
    let futexping = std::fs::read(&futexping_path).unwrap();

    assert_eq!(hex::encode(Sha256::digest(&elfloader)), ELFLOADER_SHA256);
    assert_eq!(
        hex::encode(Sha256::digest(&initrd)),
        PYTHON_CONFORMANCE_SHA256
    );
    assert_eq!(hex::encode(Sha256::digest(&futexping)), FUTEXPING_SHA256);

    // 1. Native Unikraft SMP `futexping` cross-vCPU futex ping-pong across 4 vCPUs.
    // Unpinned worker pairs can finish all 64 in-memory rounds on one fast vCPU
    // (`exited == Some(1)` with `forward=64/64/64 reverse=64/64/64`) if the host
    // preempts peer vCPUs during `pthread_create`, so allow up to 4 attempts for
    // multi-CPU worker spread while failing immediately on any futex error.
    {
        let mut spread_ok = false;
        for attempt in 1..=4 {
            let (harness, funcs) = UnikraftHarness::new(0, 0, "futexping");
            let t0 = Instant::now();
            let mut sb = build_smp(
                unikraft_base_builder(futexping.clone(), 4, funcs),
                Duration::from_secs(30),
            )
            .unwrap();
            let mut next_async: Option<Vec<u8>> = None;
            for _ in 0..256 {
                if harness.state.lock().exited.is_some() {
                    break;
                }
                let report: Vec<u8> = if let Some(batch) = next_async.take() {
                    sb.call("step_async", (batch,)).unwrap()
                } else {
                    sb.call("step", ()).unwrap()
                };
                next_async = harness.process_halt_report(&report).unwrap();
            }
            let stdout = String::from_utf8_lossy(&harness.state.lock().stdout).into_owned();
            let exited = harness.state.lock().exited;
            println!(
                "futexping (4 vCPUs, attempt {attempt}, {:?}): {}",
                t0.elapsed(),
                stdout.trim()
            );
            assert!(
                stdout.contains("error 0 forward=64/64/64 reverse=64/64/64"),
                "futexping worker error: {stdout}"
            );
            if exited == Some(0) && stdout.contains("smptest: PASS") {
                spread_ok = true;
                break;
            }
            assert_eq!(exited, Some(1), "unexpected futexping exit: {stdout}");
        }
        assert!(
            spread_ok,
            "futexping never spread across >=2 vCPUs in 4 attempts"
        );
    }

    // 2. CPL0 `elfloader_hyperlight-x86_64` + `python-conformance.cpio` across 4 vCPUs!
    {
        let (harness, funcs) = UnikraftHarness::new(
            KVM_SMP_HIGH_INITRD_GPA,
            initrd.len() as u64,
            "unikraft-hyperlight /usr/local/bin/hl_pydriver",
        );
        let t_boot = Instant::now();
        let mut sb = build_smp_cpl0_initrd(
            unikraft_base_builder(elfloader, 4, funcs),
            Duration::from_secs(30),
            &initrd_path,
        )
        .unwrap();
        let boot_dur = t_boot.elapsed();
        assert!(harness.state.lock().driver_ready);

        // Verify PausedMachine move returns typed NotSupported on MSHV and WHP!
        assert!(matches!(
            sb.pause_kvm_smp(),
            Err(HyperlightError::NotSupported { .. })
        ));
        assert!(matches!(
            sb.move_kvm_smp(),
            Err(HyperlightError::NotSupported { .. })
        ));
        assert!(sb.status().is_ready());

        let py_setup = r#"
import mmap, os, threading, time

HISTORY = []

def step_work(raw):
    tag = int(raw)
    squares = []
    lock = threading.Lock()
    def worker(k):
        m = mmap.mmap(-1, 65536)
        m[0:8] = b"hlsmp4vp"
        time.sleep(0.002)
        assert m[0:8] == b"hlsmp4vp"
        m.close()
        with lock:
            squares.append(k * k)
    ts = [threading.Thread(target=worker, args=(k,)) for k in range(8)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    HISTORY.append(tag)
    return {
        "sum": sum(squares),
        "affinity": sorted(os.sched_getaffinity(0)),
        "history": list(HISTORY),
    }
"#;
        harness.exec_code(&mut sb, py_setup).unwrap();
        let r1: serde_json::Value =
            serde_json::from_str(&harness.call_fn(&mut sb, "step_work", "101").unwrap()).unwrap();
        assert_eq!(r1["sum"], serde_json::json!(140));
        assert_eq!(r1["affinity"], serde_json::json!([0, 1, 2, 3]));
        assert_eq!(r1["history"], serde_json::json!([101]));

        let r2: serde_json::Value =
            serde_json::from_str(&harness.call_fn(&mut sb, "step_work", "202").unwrap()).unwrap();
        assert_eq!(r2["sum"], serde_json::json!(140));
        assert_eq!(r2["affinity"], serde_json::json!([0, 1, 2, 3]));
        assert_eq!(r2["history"], serde_json::json!([101, 202]));

        let stats = sb.smp_exit_stats().unwrap();
        println!("unikraft elfloader+python (4 vCPUs, boot={boot_dur:?}): stats={stats:?}");
    }
}

#[test]
#[ignore = "live hypervisor qualification"]
fn qual_1vcpu_non_regression_boot_crashdump_and_gdb() {
    use std::io::{Read, Write};
    use std::net::{TcpListener, TcpStream, ToSocketAddrs};

    use crate::sandbox::config::DebugInfo;

    let hw_path = stage_dir()
        .join("kernels")
        .join("single-vcpu")
        .join("helloworld-native_hyperlight-x86_64");
    let hw_elf = std::fs::read(&hw_path).unwrap();
    assert_eq!(
        hex::encode(Sha256::digest(&hw_elf)),
        HELLOWORLD_1VCPU_SHA256
    );

    let msg_overhead = MsgHeader::SIZE + 4096;
    let g2h_half_pages = (64 * 1024 + msg_overhead).div_ceil(PAGE_SIZE);
    let g2h_pool_pages = 2 * g2h_half_pages;
    let h2g_buffer_size = 32 * 1024;
    let h2g_pool_pages =
        SandboxBuilder::DEFAULT_HOST_TO_GUEST_QUEUE_SIZE * h2g_buffer_size / PAGE_SIZE;

    let port = {
        let l = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        l.local_addr().unwrap().port()
    };

    let client = std::thread::spawn(move || {
        let deadline = Instant::now() + Duration::from_secs(20);
        let mut stream = loop {
            let mut connected = None;
            if let Ok(addrs) = ("localhost", port).to_socket_addrs() {
                for addr in addrs {
                    if let Ok(s) = TcpStream::connect_timeout(&addr, Duration::from_millis(200)) {
                        connected = Some(s);
                        break;
                    }
                }
            }
            if let Some(s) = connected {
                break s;
            }
            assert!(Instant::now() < deadline, "1-vCPU GDB stub timeout");
            std::thread::sleep(Duration::from_millis(20));
        };
        stream
            .set_read_timeout(Some(Duration::from_secs(10)))
            .unwrap();

        let recv = |st: &mut TcpStream| -> String {
            let mut b = [0u8; 1];
            loop {
                st.read_exact(&mut b).unwrap();
                if b[0] == b'$' {
                    break;
                }
            }
            let mut raw = Vec::new();
            loop {
                st.read_exact(&mut b).unwrap();
                if b[0] == b'#' {
                    let mut csum = [0u8; 2];
                    st.read_exact(&mut csum).unwrap();
                    st.write_all(b"+").unwrap();
                    st.flush().unwrap();
                    break;
                }
                raw.push(b[0]);
            }
            let mut out = Vec::with_capacity(raw.len());
            let mut i = 0;
            while i < raw.len() {
                if raw[i] == b'*' && i + 1 < raw.len() && !out.is_empty() {
                    let prev = *out.last().unwrap();
                    let repeat = usize::from(raw[i + 1] - 29);
                    out.extend(std::iter::repeat_n(prev, repeat));
                    i += 2;
                } else {
                    out.push(raw[i]);
                    i += 1;
                }
            }
            String::from_utf8(out).unwrap()
        };
        let send = |st: &mut TcpStream, cmd: &str| -> String {
            let sum: u8 = cmd.bytes().fold(0u8, |a, x| a.wrapping_add(x));
            st.write_all(format!("${cmd}#{sum:02x}").as_bytes())
                .unwrap();
            st.flush().unwrap();
            recv(st)
        };
        let parse_u64 = |hex: &str, reg_idx: usize| -> u64 {
            let sub = &hex[reg_idx * 16..(reg_idx + 1) * 16];
            let mut bytes = [0u8; 8];
            for (i, slot) in bytes.iter_mut().enumerate() {
                *slot = u8::from_str_radix(&sub[i * 2..i * 2 + 2], 16).unwrap();
            }
            u64::from_le_bytes(bytes)
        };

        let _ = send(&mut stream, "qSupported:multiprocess-;swbreak+;hwbreak+");
        let stop = send(&mut stream, "?");
        assert!(stop.starts_with("T05") || stop.starts_with("S05"));
        assert_eq!(send(&mut stream, "qfThreadInfo"), "m01");

        let regs0 = send(&mut stream, "g");
        let rsp0 = parse_u64(&regs0, 7);
        let rip0 = parse_u64(&regs0, 16);
        assert_ne!(rip0, 0);
        assert_ne!(rsp0, 0);
        assert_eq!(send(&mut stream, &format!("m{rip0:x},4")).len(), 8);

        let step = send(&mut stream, "vCont;s:1");
        assert!(step.contains("T05"), "unexpected 1-vCPU step reply: {step}");
        let regs1 = send(&mut stream, "g");
        let rip1 = parse_u64(&regs1, 16);
        assert_ne!(rip1, rip0, "1-vCPU single-step must advance RIP");

        // Leave Z0 armed across detach (`D`) to verify 1-vCPU 0xCC restoration!
        assert_eq!(send(&mut stream, &format!("Z0,{rip1:x},1")), "OK");
        assert_eq!(send(&mut stream, "D"), "OK");
    });

    let (harness, funcs) = UnikraftHarness::new(0, 0, "helloworld");
    let mut sb = SandboxBuilder::from_bytes(hw_elf.clone())
        .scratch_size(256 << 20)
        .guest_to_host_pool_pages(g2h_pool_pages)
        .host_to_guest_buffer_size(h2g_buffer_size)
        .host_to_guest_pool_pages(h2g_pool_pages)
        .guest_debug_info(DebugInfo { port })
        .host_functions(funcs)
        .build()
        .unwrap();
    client.join().unwrap();

    // 1-vCPU ET_CORE crashdump verification (`count == 1`).
    let dump_dir = tempfile::tempdir().unwrap();
    sb.generate_crashdump_to_dir(dump_dir.path()).unwrap();
    let core_path = std::fs::read_dir(dump_dir.path())
        .unwrap()
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .find(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with("hl_core_") && n.ends_with(".elf"))
        })
        .unwrap();
    let core_bytes = std::fs::read(&core_path).unwrap();
    let core_elf = goblin::elf::Elf::parse(&core_bytes).unwrap();
    assert_eq!(core_elf.header.e_type, goblin::elf::header::ET_CORE);
    assert_eq!(core_elf.header.e_machine, goblin::elf::header::EM_X86_64);
    let mut pr_count = 0usize;
    let mut xstate_count = 0usize;
    for note in core_elf.iter_note_headers(&core_bytes).unwrap() {
        let note = note.unwrap();
        if note.name == "CORE" && note.n_type == 1 {
            pr_count += 1;
        } else if note.name == "LINUX" && note.n_type == 0x202 {
            xstate_count += 1;
        }
    }
    assert_eq!(pr_count, 1);
    assert_eq!(xstate_count, 1);

    // Verify 1-vCPU guest completed boot and printed Hello after GDB detach (`D`).
    let out1 = String::from_utf8_lossy(&harness.state.lock().stdout).into_owned();
    assert_eq!(harness.state.lock().exited, Some(0), "out1={out1}");
    assert!(out1.to_ascii_lowercase().contains("hello"), "out1={out1}");

    // Sandboxes configured for debugging refuse snapshots; verify both that guard
    // and 1-vCPU snapshot + restore + post-restore crashdump on a non-debug sandbox.
    assert!(sb.snapshot().is_err());
    let (_harness2, funcs2) = UnikraftHarness::new(0, 0, "helloworld");
    let mut sb2 = SandboxBuilder::from_bytes(hw_elf)
        .scratch_size(256 << 20)
        .guest_to_host_pool_pages(g2h_pool_pages)
        .host_to_guest_buffer_size(h2g_buffer_size)
        .host_to_guest_pool_pages(h2g_pool_pages)
        .guest_core_dump(true)
        .host_functions(funcs2)
        .build()
        .unwrap();
    let snap = sb2.snapshot().unwrap();
    sb2.restore(snap).unwrap();
    let dump_dir2 = tempfile::tempdir().unwrap();
    sb2.generate_crashdump_to_dir(dump_dir2.path()).unwrap();
}

#[cfg(target_os = "windows")]
#[test]
#[ignore = "requires HYPERLIGHT_MAX_SURROGATES=0 in isolated test process"]
fn qual_whp_smp_direct_no_surrogate_mode() {
    assert_eq!(
        std::env::var("HYPERLIGHT_MAX_SURROGATES").as_deref(),
        Ok("0"),
        "must run with HYPERLIGHT_MAX_SURROGATES=0"
    );

    // 1. 1-vCPU WHP direct no-surrogate mode (`WhpVm` + `crashdump`).
    {
        let hw_path = stage_dir()
            .join("kernels")
            .join("single-vcpu")
            .join("helloworld-native_hyperlight-x86_64");
        let hw_elf = std::fs::read(&hw_path).unwrap();
        let msg_overhead = MsgHeader::SIZE + 4096;
        let g2h_half_pages = (64 * 1024 + msg_overhead).div_ceil(PAGE_SIZE);
        let g2h_pool_pages = 2 * g2h_half_pages;
        let h2g_buffer_size = 32 * 1024;
        let h2g_pool_pages =
            SandboxBuilder::DEFAULT_HOST_TO_GUEST_QUEUE_SIZE * h2g_buffer_size / PAGE_SIZE;
        let (harness, funcs) = UnikraftHarness::new(0, 0, "helloworld");
        let mut sb1 = SandboxBuilder::from_bytes(hw_elf)
            .scratch_size(256 << 20)
            .guest_to_host_pool_pages(g2h_pool_pages)
            .host_to_guest_buffer_size(h2g_buffer_size)
            .host_to_guest_pool_pages(h2g_pool_pages)
            .host_functions(funcs)
            .build()
            .unwrap();
        let dump_dir = tempfile::tempdir().unwrap();
        sb1.generate_crashdump_to_dir(dump_dir.path()).unwrap();
        assert_eq!(harness.state.lock().exited, Some(0));
    }

    // 2. Multi-vCPU WHP SMP direct no-surrogate mode (`WhpSmpPartition` + `NoSurrogateGuard`).
    let elf = build_qual_guest_elf();
    let mut sbox = SandboxBuilder::from_bytes(elf.clone())
        .scratch_size(0x40_0000)
        .num_vcpus(4)
        .unwrap()
        .concurrent_host_function("echo", |v: u32| v + 10)
        .build_whp_smp(Duration::from_secs(10))
        .unwrap();
    assert_eq!(sbox.call::<u32>("mcst", 7u32).unwrap(), 17);
    assert_eq!(sbox.call::<u32>("step", 7u32).unwrap(), 17);

    // While `sbox` is alive under HYPERLIGHT_MAX_SURROGATES=0, a second WHP SMP
    // sandbox must be rejected by `NoSurrogateGuard`.
    assert!(
        SandboxBuilder::from_bytes(elf.clone())
            .scratch_size(0x40_0000)
            .num_vcpus(2)
            .unwrap()
            .concurrent_host_function("echo", |v: u32| v + 10)
            .build_whp_smp(Duration::from_secs(10))
            .is_err()
    );
    drop(sbox);

    // After dropping `sbox`, `NoSurrogateGuard` releases the slot for reuse.
    let mut sbox2 = SandboxBuilder::from_bytes(elf)
        .scratch_size(0x40_0000)
        .num_vcpus(2)
        .unwrap()
        .concurrent_host_function("echo", |v: u32| v + 10)
        .build_whp_smp(Duration::from_secs(10))
        .unwrap();
    assert_eq!(sbox2.call::<u32>("step", 7u32).unwrap(), 17);
}
