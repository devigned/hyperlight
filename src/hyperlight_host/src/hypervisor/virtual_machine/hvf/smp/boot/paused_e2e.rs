// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The Hyperlight Authors.

//! Live Apple Silicon HVF integration tests for 1-to-1 `PausedMachine` v3 moves and cold restore.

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
use hyperlight_common::vmem::PAGE_SIZE;

use crate::mem::layout::KVM_SMP_HIGH_INITRD_GPA;
use crate::mem::shared_mem::ExclusiveSharedMemory;
use crate::mem::virtq::{VirtqSnapshot, bind_smp_queues, export_smp_queues};
use crate::sandbox::SandboxConfiguration;
use crate::sandbox::snapshot::paused::{
    CAP_EXCEPTION_PAYLOAD, CAP_IMMEDIATE_EXIT, CAP_SIGNAL_MSI, CAP_SPLIT_IRQCHIP, CAP_SREGS2,
    CAP_SYNC_REGS, CAP_XSAVE2, ContinuationTag, FrozenContinuation, MT_PAUSED_MACHINE_CONFIG_V1,
    MT_PAUSED_MACHINE_IMAGE_V1, MT_PAUSED_MACHINE_SCRATCH_V1, PAUSED_MACHINE_FORMAT_VERSION,
    PausedBackendKind, PausedBackendState, PausedCapabilityProfile, PausedMachine,
    PausedMachineConfig, PausedMachineInner, SparsePageBlob,
};
use crate::{HostFunctions, HyperlightError, Result, Sandbox, SandboxBuilder, SealedSmpInitrd};

const CMD_ROUNDTRIP_ALL_APS: u64 = 1;
const CMD_READ_CNTVCT: u64 = 2;
const CMD_AP1_SPIN_BANKED_SP: u64 = 3;
const CMD_AP1_FINISH_SPIN_CHECK_BANKED_SP: u64 = 4;
const CMD_POST_F1_AND_HALT: u64 = 5;
const CMD_CHECK_F1_DELIVERED: u64 = 6;
const CMD_INFINITE_HOST_ECHO_SPIN: u64 = 7;

fn compile_hvf_paused_guest(strip_symbols: bool, mixed_4k_page: bool) -> Vec<u8> {
    let dir = tempfile::tempdir().unwrap();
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
            dir.path().join(out),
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
            dir.path().join(out),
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

    let boot_asm = r#"
.section .note.hyperlight-features,"a",%note
.balign 4
.long 11, 16, 2
.asciz "Hyperlight"
.balign 4
.quad 3
.long 8, 0

.text
.global _start, ap_entry, _hyperlight_ap_resume, dispatch, bsp_halt_init, bsp_halt_call
_start:
    adrp x9, bsp_stack_top
    add x9, x9, :lo12:bsp_stack_top
    mov sp, x9
    adrp x10, el1_vectors
    add x10, x10, :lo12:el1_vectors
    msr vbar_el1, x10
    mov x11, #(3 << 20)
    msr cpacr_el1, x11
    isb
    bl c_bsp_boot
    hvc #1

ap_entry:
    adrp x10, el1_vectors
    add x10, x10, :lo12:el1_vectors
    msr vbar_el1, x10
    mov x11, #(3 << 20)
    msr cpacr_el1, x11
    isb
    bl c_ap_boot
    hvc #2

_hyperlight_ap_resume:
    adrp x10, el1_vectors
    add x10, x10, :lo12:el1_vectors
    msr vbar_el1, x10
    mov x11, #(3 << 20)
    msr cpacr_el1, x11
    isb
    bl c_ap_resume
    hvc #3

dispatch:
    adrp x10, el1_vectors
    add x10, x10, :lo12:el1_vectors
    msr vbar_el1, x10
    mov x11, #(3 << 20)
    msr cpacr_el1, x11
    isb
    bl c_bsp_dispatch
    hvc #4

bsp_halt_init:
    mov sp, x1
    movz x9, #0xe360
    movk x9, #0xffff, lsl #16
    movk x9, #0xffff, lsl #32
    str w0, [x9]
    hvc #5

bsp_halt_call:
    mov x0, #0
    movz x9, #0xe360
    movk x9, #0xffff, lsl #16
    movk x9, #0xffff, lsl #32
    str w0, [x9]
    hvc #6

.balign 2048
el1_vectors:
    hvc #0x10
    .balign 128
    hvc #0x11
    .balign 128
    hvc #0x12
    .balign 128
    hvc #0x13
    .balign 128
    hvc #0x14
    .balign 128
    b on_ipi
    .balign 128
    hvc #0x16
    .balign 128
    hvc #0x17

on_ipi:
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
    mrs x0, tpidrro_el0
    bl c_on_ipi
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

.bss
.balign 4096
.global ap_stacks, bsp_stack_top, percpu_blocks, cow_page
ap_stacks:
    .skip 8 * 8192
    .skip 8192
bsp_stack_top:
.balign 4096
percpu_blocks:
    .skip 8 * 64
.balign 4096
cow_page:
    .skip 16384

.section .rodata
.balign 4
.global echo_req_tmpl, echo_req_len, echo_resp_len, step_resp_tmpl, step_resp_len, ro_magic
ro_magic:
    .quad 0x524f5f4d41474943
echo_req_tmpl: .incbin "echo_req.bin"
echo_req_end:
.balign 4
echo_req_len: .word echo_req_end - echo_req_tmpl
echo_resp_tmpl: .incbin "echo_resp.bin"
echo_resp_end:
.balign 4
echo_resp_len: .word echo_resp_end - echo_resp_tmpl
step_resp_tmpl: .incbin "step_resp.bin"
step_resp_end:
.balign 4
step_resp_len: .word step_resp_end - step_resp_tmpl
"#;

    let guest_c = r#"
#include <stdint.h>

#define META_TOP_END UINT64_C(0x0000ffffffffe000)
#define SCRATCH_OFFSET UINT64_C(0x0000fff000002000)
#define IO_BASE UINT64_C(0x0000ffffffffe000)
#define PORT_HALT       108u
#define PORT_NOTIFY     109u
#define PORT_START_VCPU 110u
#define PORT_SEND_IPI   111u
#define PORT_PARK_VCPU  112u
#define GUEST_TRAP(code) do { __asm__ volatile ("hvc #" #code); __builtin_unreachable(); } while (0)

extern char ap_entry[], _hyperlight_ap_resume[], dispatch[], bsp_halt_init[], bsp_halt_call[];
extern char ap_stacks[];
extern uint64_t percpu_blocks[];
extern uint64_t cow_page[];
extern const uint64_t ro_magic;
extern const unsigned char echo_req_tmpl[], step_resp_tmpl[];
extern const uint32_t echo_req_len, echo_resp_len, step_resp_len;

struct desc { uint64_t addr; uint32_t len; uint16_t id, flags; };

static uint64_t meta(unsigned off) { return *(const uint64_t *)(META_TOP_END - off); }
static uint64_t align_up(uint64_t n, unsigned a) { return (n + a - 1) & ~(uint64_t)(a - 1); }
static uint64_t arena(void) { return meta(0x38) + SCRATCH_OFFSET; }
static uint64_t ring_stride(unsigned off) { return align_up(16 * meta(off) + 8, 16); }
static uint64_t start_offset(void) { return align_up(meta(0x70) * ring_stride(0x40) + ring_stride(0x58), 64); }

static inline void mmio_out32(unsigned port, uint32_t val) {
    uint64_t addr = IO_BASE + (uint64_t)port * 8;
    __asm__ volatile ("dmb ishst\n\tstr %w0, [%1]\n\tdsb sy" :: "r"(val), "r"(addr) : "memory");
}

static inline uint64_t read_cntvct(void) {
    uint64_t v;
    __asm__ volatile ("isb; mrs %0, cntvct_el0" : "=r"(v));
    return v;
}

static uint16_t avail_bits(unsigned wrap) { return wrap ? 0x0080u : 0x8000u; }
static int is_used(uint16_t f, unsigned wrap) { return wrap ? ((f & 0x8080u) == 0x8080u) : ((f & 0x8080u) == 0u); }
static void adv(unsigned *i, unsigned *w, unsigned sz) { if (++(*i) == sz) { *i = 0; *w ^= 1u; } }

static unsigned h2g_cons_idx, h2g_prod_idx;
static unsigned h2g_cons_wrap = 1, h2g_prod_wrap = 1;
static unsigned g2h_idx[8];
static unsigned g2h_wrap[8] = {1, 1, 1, 1, 1, 1, 1, 1};
static uint64_t echo_seq[8];

static volatile uint64_t ap_booted;
static volatile uint32_t ap_cmd;
static volatile uint32_t ap_done_mask;
static volatile uint32_t ap1_spin_hold;
static volatile uint32_t ap1_in_spin;
static volatile uint64_t ap1_saved_sp_el1;
static volatile uint64_t ap1_banked_ok;
static volatile uint64_t ap_percpu_sum;
static volatile uint64_t ap1_cntvct;
static volatile uint64_t ap1_f1_irqs;
static uint64_t ap_arg_slots[8];

static volatile uint64_t *ipi_ctl(unsigned id) {
    return (volatile uint64_t *)(arena() + start_offset() + (meta(0x70) << 6) + ((uint64_t)id << 6));
}

void c_on_ipi(uint64_t id) {
    volatile uint64_t *ctl = ipi_ctl((unsigned)id);
    (void)__atomic_exchange_n(&ctl[1], 0, __ATOMIC_SEQ_CST);
    (void)__atomic_exchange_n(&ctl[3], 0, __ATOMIC_SEQ_CST);
    (void)__atomic_exchange_n(&ctl[4], 0, __ATOMIC_SEQ_CST);
    uint64_t w3 = __atomic_exchange_n(&ctl[5], 0, __ATOMIC_SEQ_CST);
    if (w3 & (UINT64_C(1) << (0xf1 - 224))) {
        __atomic_add_fetch(&ap1_f1_irqs, 1, __ATOMIC_SEQ_CST);
    }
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

static void run_host_echo(unsigned id) {
    unsigned qsize = (unsigned)meta(0x40);
    uint64_t base = arena();
    uint64_t ring = id ? base + id * ring_stride(0x40) + ring_stride(0x58) : base;
    uint64_t pool = base + align_up(start_offset() + 128 * meta(0x70), 4096);
    if (id) pool += (id * meta(0x48) + meta(0x60)) * 4096;

    unsigned i0 = g2h_idx[id], w0 = g2h_wrap[id];
    adv(&g2h_idx[id], &g2h_wrap[id], qsize);
    unsigned i1 = g2h_idx[id], w1 = g2h_wrap[id];
    adv(&g2h_idx[id], &g2h_wrap[id], qsize);

    volatile struct desc *q = (volatile struct desc *)ring;
    volatile unsigned char *buf = (volatile unsigned char *)pool;
    for (unsigned k = 0; k < echo_req_len; k++) buf[k] = echo_req_tmpl[k];
    uint64_t seq = ++echo_seq[id];
    *(volatile uint32_t *)(buf + 4) = (uint32_t)(seq & 0x7fffffffU) + 1U;
    uint64_t payload = ((uint64_t)id << 48) | seq;
    *(volatile uint64_t *)(buf + echo_req_len - 8) = payload;

    q[i1].addr = pool + 512;
    q[i1].len = 512;
    q[i1].id = (uint16_t)i0;
    __atomic_store_n(&q[i1].flags, avail_bits(w1) | 2u, __ATOMIC_RELEASE);

    q[i0].addr = pool;
    q[i0].len = echo_req_len;
    q[i0].id = (uint16_t)i0;
    __atomic_store_n(&q[i0].flags, avail_bits(w0) | 1u, __ATOMIC_RELEASE);
    mmio_out32(PORT_NOTIFY, 0);

    while (!is_used(__atomic_load_n(&q[i0].flags, __ATOMIC_ACQUIRE), w0))
        __asm__ volatile ("yield" ::: "memory");
    uint64_t got = *(volatile uint64_t *)(pool + 512 + echo_resp_len - 8);
    if (got != payload + 0x1000u) GUEST_TRAP(0x21);
}

static void park_self(unsigned id) {
    __asm__ volatile ("msr daifset, #2" ::: "memory");
    ipi_ctl(id)[2] = 0;
    mmio_out32(PORT_PARK_VCPU, 0);
}

void c_ap_boot(uint64_t id, uint64_t arg) {
    uint64_t tpidr1, tpidrro0;
    __asm__ volatile ("mrs %0, tpidr_el1" : "=r"(tpidr1));
    __asm__ volatile ("mrs %0, tpidrro_el0" : "=r"(tpidrro0));
    if (tpidrro0 != id || *(volatile uint64_t *)arg != (0x9000u + id)) GUEST_TRAP(0x22);
    if (*(volatile uint64_t *)tpidr1 != (UINT64_C(0x5045524350550000) | id)) GUEST_TRAP(0x23);
    __atomic_add_fetch(&ap_booted, 1, __ATOMIC_SEQ_CST);
    park_self((unsigned)id);
}

void c_ap_resume(uint64_t id, uint64_t arg) {
    for (;;) {
        if (ro_magic != UINT64_C(0x524f5f4d41474943)) GUEST_TRAP(0x24);
        uint64_t tpidr1, tpidrro0;
        __asm__ volatile ("mrs %0, tpidr_el1" : "=r"(tpidr1));
        __asm__ volatile ("mrs %0, tpidrro_el0" : "=r"(tpidrro0));
        if (tpidrro0 != id || *(volatile uint64_t *)arg != (0x9000u + id)) GUEST_TRAP(0x25);
        uint64_t magic = *(volatile uint64_t *)tpidr1;
        if (magic != (UINT64_C(0x5045524350550000) | id)) GUEST_TRAP(0x26);

        /* Unmask EL1 IRQs briefly so any pending PV IRQ (`0xf1`) is delivered cleanly. */
        __asm__ volatile ("msr daifclr, #2; isb; nop; msr daifset, #2" ::: "memory");

        uint32_t cmd = __atomic_load_n(&ap_cmd, __ATOMIC_ACQUIRE);
        if (cmd == 1) {
            run_host_echo((unsigned)id);
            __atomic_add_fetch(&ap_percpu_sum, id * 100 + 1, __ATOMIC_SEQ_CST);
            __atomic_fetch_or(&ap_done_mask, 1u << id, __ATOMIC_SEQ_CST);
        } else if (cmd == 2 && id == 1) {
            __atomic_store_n(&ap1_cntvct, read_cntvct(), __ATOMIC_SEQ_CST);
            __atomic_fetch_or(&ap_done_mask, 1u << id, __ATOMIC_SEQ_CST);
        } else if (cmd == 3 && id == 1) {
            /* Set distinct banked SP_EL0 != SP_EL1 and spin across stopped cut! */
            uint64_t sp1;
            uint64_t custom_sp0 = (uint64_t)(uintptr_t)(ap_stacks + 4096) - 0x240;
            __asm__ volatile ("mov %0, sp" : "=r"(sp1));
            __asm__ volatile ("msr sp_el0, %0; isb" :: "r"(custom_sp0));
            __atomic_store_n(&ap1_saved_sp_el1, sp1, __ATOMIC_SEQ_CST);
            __atomic_store_n(&ap1_in_spin, 1, __ATOMIC_RELEASE);
            while (__atomic_load_n(&ap1_spin_hold, __ATOMIC_ACQUIRE))
                __asm__ volatile ("yield" ::: "memory");
            uint64_t got_sp0, got_sp1, got_tp1;
            __asm__ volatile ("mrs %0, sp_el0" : "=r"(got_sp0));
            __asm__ volatile ("mov %0, sp" : "=r"(got_sp1));
            __asm__ volatile ("mrs %0, tpidr_el1" : "=r"(got_tp1));
            if (got_sp0 == custom_sp0 && got_sp1 == ap1_saved_sp_el1 && got_tp1 == tpidr1) {
                __atomic_store_n(&ap1_banked_ok, 1, __ATOMIC_SEQ_CST);
            }
            __atomic_fetch_or(&ap_done_mask, 1u << id, __ATOMIC_SEQ_CST);
        } else if (cmd == 6 && id == 1) {
            __atomic_fetch_or(&ap_done_mask, 1u << id, __ATOMIC_SEQ_CST);
        } else if (cmd == 8 && id == 1) {
            uint64_t base = META_TOP_END - meta(0x08);
            volatile uint64_t *zeroed = (volatile uint64_t *)(base + (UINT64_C(160) << 20) + 0x40);
            *zeroed = UINT64_C(0xdeadbeefcafebabe);
            *zeroed = 0;
            *(volatile uint64_t *)(base + (UINT64_C(224) << 20) + 0xf08) =
                UINT64_C(0x5354414745320002);
            __atomic_fetch_or(&ap_done_mask, 1u << id, __ATOMIC_SEQ_CST);
        } else if (cmd == 9 && id == 1) {
            uint64_t base = META_TOP_END - meta(0x08);
            if (*(const volatile uint64_t *)(base + (UINT64_C(160) << 20) + 0x40) != 0 ||
                *(const volatile uint64_t *)(base + (UINT64_C(128) << 20) + 0x80) != 0)
                GUEST_TRAP(0x28);
            __atomic_store_n(
                &ap1_cntvct,
                *(const volatile uint64_t *)(base + (UINT64_C(224) << 20) + 0xf08),
                __ATOMIC_SEQ_CST
            );
            __atomic_fetch_or(&ap_done_mask, 1u << id, __ATOMIC_SEQ_CST);
        }
        park_self((unsigned)id);
    }
}

void c_bsp_boot(void) {
    unsigned n = (unsigned)meta(0x70);
    cow_page[0] = UINT64_C(0x1122334455667788);
    for (unsigned i = 0; i < 6; i++) post_h2g(i);
    *(volatile uint64_t *)align_up(arena() + ring_stride(0x40) + 16 * meta(0x58) + 8, 8) = 1;

    for (unsigned id = 1; id < n; id++) {
        uint64_t *pcpu = &percpu_blocks[id * 8];
        pcpu[0] = UINT64_C(0x5045524350550000) | id;
        ap_arg_slots[id] = 0x9000u + id;
        volatile uint64_t *sb = (volatile uint64_t *)(arena() + start_offset() + 64 * id);
        sb[0] = (uint64_t)(uintptr_t)ap_entry;
        sb[1] = (uint64_t)(uintptr_t)_hyperlight_ap_resume;
        sb[2] = (uint64_t)(uintptr_t)(ap_stacks + (id + 1) * 8192);
        sb[3] = (uint64_t)(uintptr_t)pcpu;
        sb[4] = (uint64_t)(uintptr_t)&ap_arg_slots[id];
        mmio_out32(PORT_START_VCPU, id);
    }
    while (__atomic_load_n(&ap_booted, __ATOMIC_SEQ_CST) != n - 1)
        __asm__ volatile ("yield" ::: "memory");

    uint64_t sp;
    __asm__ volatile ("mov %0, sp" : "=r"(sp));
    ((void (*)(uint64_t, uint64_t))bsp_halt_init)((uint64_t)(uintptr_t)dispatch, sp & ~UINT64_C(0xf));
}

void c_bsp_dispatch(void) {
    unsigned n = (unsigned)meta(0x70);
    unsigned h2g_q = (unsigned)meta(0x58);
    volatile struct desc *h2g = (volatile struct desc *)(arena() + ring_stride(0x40));
    while (!is_used(__atomic_load_n(&h2g[h2g_cons_idx].flags, __ATOMIC_ACQUIRE), h2g_cons_wrap))
        __asm__ volatile ("yield" ::: "memory");
    uint32_t req_len = h2g[h2g_cons_idx].len;
    uint16_t slot = h2g[h2g_cons_idx].id;
    uint64_t h2g_pool = arena() + align_up(start_offset() + 128 * meta(0x70), 4096) + meta(0x48) * 4096;
    uint64_t req_addr = h2g_pool + (uint64_t)slot * meta(0x68);
    uint32_t cid = *(volatile uint32_t *)(req_addr + 4);
    uint64_t cmd = *(volatile uint64_t *)(req_addr + req_len - 8);
    adv(&h2g_cons_idx, &h2g_cons_wrap, h2g_q);
    post_h2g(slot);

    if (ro_magic != UINT64_C(0x524f5f4d41474943)) GUEST_TRAP(0x27);

    uint64_t out_a = 0, out_b = 0;
    if (cmd == 1) {
        cow_page[512] += 1;
        run_host_echo(0);
        __atomic_store_n(&ap_cmd, 1, __ATOMIC_RELEASE);
        __atomic_store_n(&ap_done_mask, 0, __ATOMIC_SEQ_CST);
        uint32_t want = 0;
        for (unsigned id = 1; id < n; id++) {
            want |= (1u << id);
            mmio_out32(PORT_SEND_IPI, (0xf3u << 16) | id);
        }
        while (__atomic_load_n(&ap_done_mask, __ATOMIC_SEQ_CST) != want)
            __asm__ volatile ("yield" ::: "memory");
        out_a = __atomic_load_n(&ap_percpu_sum, __ATOMIC_SEQ_CST);
        out_b = cow_page[0] ^ cow_page[512];
    } else if (cmd == 2) {
        out_a = read_cntvct();
        __atomic_store_n(&ap_cmd, 2, __ATOMIC_RELEASE);
        __atomic_store_n(&ap_done_mask, 0, __ATOMIC_SEQ_CST);
        mmio_out32(PORT_SEND_IPI, (0xf3u << 16) | 1u);
        while ((__atomic_load_n(&ap_done_mask, __ATOMIC_SEQ_CST) & 2u) == 0)
            __asm__ volatile ("yield" ::: "memory");
        out_b = __atomic_load_n(&ap1_cntvct, __ATOMIC_SEQ_CST);
    } else if (cmd == 3) {
        __atomic_store_n(&ap1_in_spin, 0, __ATOMIC_SEQ_CST);
        __atomic_store_n(&ap1_banked_ok, 0, __ATOMIC_SEQ_CST);
        __atomic_store_n(&ap1_spin_hold, 1, __ATOMIC_SEQ_CST);
        __atomic_store_n(&ap_cmd, 3, __ATOMIC_RELEASE);
        __atomic_store_n(&ap_done_mask, 0, __ATOMIC_SEQ_CST);
        mmio_out32(PORT_SEND_IPI, (0xf3u << 16) | 1u);
        while (!__atomic_load_n(&ap1_in_spin, __ATOMIC_ACQUIRE))
            __asm__ volatile ("yield" ::: "memory");
        out_a = 1;
    } else if (cmd == 4) {
        __atomic_store_n(&ap1_spin_hold, 0, __ATOMIC_RELEASE);
        while ((__atomic_load_n(&ap_done_mask, __ATOMIC_SEQ_CST) & 2u) == 0)
            __asm__ volatile ("yield" ::: "memory");
        out_a = __atomic_load_n(&ap1_banked_ok, __ATOMIC_SEQ_CST);
    } else if (cmd == 5) {
        __atomic_store_n(&ap_cmd, 6, __ATOMIC_RELEASE);
        __atomic_store_n(&ap_done_mask, 0, __ATOMIC_SEQ_CST);
        out_a = __atomic_load_n(&ap1_f1_irqs, __ATOMIC_SEQ_CST);
        mmio_out32(PORT_SEND_IPI, (0xf1u << 16) | 1u);
    } else if (cmd == 6) {
        while ((__atomic_load_n(&ap_done_mask, __ATOMIC_SEQ_CST) & 2u) == 0)
            __asm__ volatile ("yield" ::: "memory");
        out_a = __atomic_load_n(&ap1_f1_irqs, __ATOMIC_SEQ_CST);
    } else if (cmd == 7) {
        for (;;) {
            run_host_echo(0);
        }
    } else if ((cmd & 0xffffffffu) == 8u) {
        uint64_t base = META_TOP_END - meta(0x08);
        uint32_t fill_mib = (uint32_t)(cmd >> 32);
        for (uint32_t m = 0; m < fill_mib; m++) {
            uint64_t m_off = (UINT64_C(8) + m) << 20;
            for (uint64_t p = 0; p < (UINT64_C(1) << 20); p += 4096) {
                *(volatile uint64_t *)(base + m_off + p) =
                    UINT64_C(0x505954484f4e0000) | ((uint64_t)m << 12) | (p >> 12);
            }
        }
        *(volatile uint64_t *)(base + (UINT64_C(200) << 20) + 0x138) =
            UINT64_C(0x5354414745320001);
        __atomic_store_n(&ap_cmd, 8, __ATOMIC_RELEASE);
        __atomic_store_n(&ap_done_mask, 0, __ATOMIC_SEQ_CST);
        mmio_out32(PORT_SEND_IPI, (0xf3u << 16) | 1u);
        while ((__atomic_load_n(&ap_done_mask, __ATOMIC_SEQ_CST) & 2u) == 0)
            __asm__ volatile ("yield" ::: "memory");
        out_a = 1;
        out_b = meta(0x08);
    } else if ((cmd & 0xffffffffu) == 9u) {
        uint64_t base = META_TOP_END - meta(0x08);
        uint32_t fill_mib = (uint32_t)(cmd >> 32);
        for (uint32_t m = 0; m < fill_mib; m++) {
            uint64_t m_off = (UINT64_C(8) + m) << 20;
            uint64_t want0 = UINT64_C(0x505954484f4e0000) | ((uint64_t)m << 12);
            uint64_t want_last = want0 | 255u;
            if (*(const volatile uint64_t *)(base + m_off) != want0 ||
                *(const volatile uint64_t *)(base + m_off + 255u * 4096u) != want_last)
                GUEST_TRAP(0x29);
        }
        out_a = *(const volatile uint64_t *)(base + (UINT64_C(200) << 20) + 0x138);
        __atomic_store_n(&ap_cmd, 9, __ATOMIC_RELEASE);
        __atomic_store_n(&ap_done_mask, 0, __ATOMIC_SEQ_CST);
        mmio_out32(PORT_SEND_IPI, (0xf3u << 16) | 1u);
        while ((__atomic_load_n(&ap_done_mask, __ATOMIC_SEQ_CST) & 2u) == 0)
            __asm__ volatile ("yield" ::: "memory");
        out_b = __atomic_load_n(&ap1_cntvct, __ATOMIC_SEQ_CST);
    }

    unsigned g2h_q = (unsigned)meta(0x40);
    volatile struct desc *g2h = (volatile struct desc *)arena();
    uint64_t pool = arena() + align_up(start_offset() + 128 * meta(0x70), 4096) + 1024;
    unsigned gi = g2h_idx[0], gw = g2h_wrap[0];
    adv(&g2h_idx[0], &g2h_wrap[0], g2h_q);
    volatile unsigned char *out = (volatile unsigned char *)pool;
    for (unsigned k = 0; k < step_resp_len; k++) out[k] = step_resp_tmpl[k];
    *(volatile uint32_t *)(out + 4) = cid;
    *(volatile uint64_t *)(out + step_resp_len - 16) = out_a;
    *(volatile uint64_t *)(out + step_resp_len - 8) = out_b;
    g2h[gi].addr = pool;
    g2h[gi].len = step_resp_len;
    g2h[gi].id = (uint16_t)gi;
    __atomic_store_n(&g2h[gi].flags, avail_bits(gw), __ATOMIC_RELEASE);
    ((void (*)(void))bsp_halt_call)();
}
"#;

    std::fs::write(dir.path().join("boot.S"), boot_asm).unwrap();
    std::fs::write(dir.path().join("guest.c"), guest_c).unwrap();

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
    for (idx, src) in ["boot.S", "guest.c"].into_iter().enumerate() {
        let out = std::process::Command::new("clang")
            .current_dir(dir.path())
            .args(base_flags)
            .arg(src)
            .arg("-o")
            .arg(format!("obj_{idx}.o"))
            .output()
            .expect("clang must be installed for HVF paused_e2e tests");
        assert!(
            out.status.success(),
            "clang failed on {src}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    let elf_out = dir.path().join("hvf_paused.elf");
    let mut link = std::process::Command::new("ld.lld");
    link.current_dir(dir.path()).args([
        "--nostdlib",
        "--no-dynamic-linker",
        "-static",
        "--entry=_start",
        "--image-base=0x1000000",
        "--build-id=none",
    ]);
    if mixed_4k_page {
        // 4 KiB ELF segment alignment exercises mixed RO/RW/RX 4 KiB segments sharing 16 KiB Stage-2 spans!
        link.args(["-z", "max-page-size=4096", "-z", "separate-code"]);
    } else {
        link.args(["-z", "max-page-size=16384", "-z", "separate-code"]);
    }
    if strip_symbols {
        link.arg("-s");
    }
    let link_out = link
        .args(["obj_0.o", "obj_1.o", "-o"])
        .arg(&elf_out)
        .output()
        .expect("ld.lld must be installed for HVF paused_e2e tests");
    assert!(
        link_out.status.success(),
        "ld.lld failed: {}",
        String::from_utf8_lossy(&link_out.stderr)
    );
    std::fs::read(elf_out).unwrap()
}

fn make_host_funcs(echo_counter: Arc<AtomicUsize>) -> HostFunctions {
    let mut funcs = HostFunctions::empty();
    funcs
        .register_concurrent_host_function("echo", move |v: Vec<u8>| -> Result<Vec<u8>> {
            echo_counter.fetch_add(1, Ordering::SeqCst);
            let val = u64::from_le_bytes(v.as_slice().try_into()?);
            Ok((val + 0x1000).to_le_bytes().to_vec())
        })
        .unwrap();
    funcs
}

fn call_pair(sb: &mut Sandbox, cmd: u64) -> (u64, u64) {
    let out: Vec<u8> = sb.call("step", cmd.to_le_bytes().to_vec()).unwrap();
    assert_eq!(out.len(), 16);
    (
        u64::from_le_bytes(out[..8].try_into().unwrap()),
        u64::from_le_bytes(out[8..].try_into().unwrap()),
    )
}

/// Test `2, 4, 8`-vCPU `pause_smp -> restore_paused_smp` while the revoked source
/// `Sandbox` stays in scope (proving `CPUS_CREATED` slot release on 8-core Macs),
/// `live_dest.resume_paused_smp` (`MAX_CPUS` deadlock safety), `move_smp`,
/// `SealedSmpInitrd`, `UserScratchHandle`, `HostCow` + mixed `4 KiB`/`16 KiB`
/// `stage2_spans` RO verification, and parked-AP `TPIDR_EL1` (`percpu_base`) preservation.
#[test]
fn hvf_paused_2_4_8_vcpu_cold_restore_resume_move_and_max_cpus_safety() {
    let elf = compile_hvf_paused_guest(true, true);
    let initrd_bytes = vec![0xa5u8; 32 * 1024];
    let sealed = SealedSmpInitrd::for_available_hypervisor(&initrd_bytes).unwrap();
    let timeout = Duration::from_secs(5);

    for count in [2u32, 4, 8] {
        let echoes_src = Arc::new(AtomicUsize::new(0));
        let mut source = SandboxBuilder::from_bytes(elf.clone())
            .num_vcpus(count)
            .unwrap()
            .scratch_size(4 << 20)
            .host_functions(make_host_funcs(echoes_src.clone()))
            .build_hvf_smp_with_initrd(timeout, KVM_SMP_HIGH_INITRD_GPA, initrd_bytes.clone())
            .unwrap();

        // KVM-only wrapper returns `NotSupported` without poisoning `source`.
        assert!(matches!(
            source.pause_kvm_smp(),
            Err(HyperlightError::NotSupported { .. })
        ));
        assert!(source.status().is_ready());

        let user_scratch = source.user_scratch_handle();
        user_scratch
            .with_user_scratch(0x4000, 8, |mem, off| {
                mem.store_atomic::<AtomicU64>(
                    off,
                    0xfeed_beef_0000_0000 | u64::from(count),
                    Ordering::SeqCst,
                )?;
                Ok(())
            })
            .unwrap()
            .unwrap();

        let expected_per_call: u64 = (1..u64::from(count)).map(|id| id * 100 + 1).sum();
        let (sum1, cow1) = call_pair(&mut source, CMD_ROUNDTRIP_ALL_APS);
        assert_eq!(sum1, expected_per_call);
        assert_eq!(cow1, 0x1122_3344_5566_7788 ^ 1);
        assert_eq!(echoes_src.load(Ordering::SeqCst), count as usize);

        let paused = source.pause_smp().unwrap();
        assert_eq!(paused.backend_kind(), Some(PausedBackendKind::HvfAarch64));
        assert_eq!(paused.num_vcpus(), count);
        {
            let inner = paused.inner_ref().unwrap();
            assert_eq!(inner.config.format_version, PAUSED_MACHINE_FORMAT_VERSION);
            let PausedBackendState::HvfAarch64 { vcpus, .. } = &inner.config.backend else {
                panic!("expected HvfAarch64");
            };
            assert_eq!(vcpus.len(), count as usize);
            assert!(vcpus[0].ap_percpu_base.is_none());
            for ap in &vcpus[1..] {
                assert!(ap.ap_percpu_base.unwrap_or(0) != 0);
            }
        }

        // Keep `source` in scope while cold-restoring an 8-vCPU destination: proves
        // `pause_smp()` dropped `source.machine` (`CpuReservation(8)`) before returning!
        let echoes_dst = Arc::new(AtomicUsize::new(0));
        let mut dest = SandboxBuilder::from_bytes(elf.clone())
            .num_vcpus(count)
            .unwrap()
            .scratch_size(4 << 20)
            .host_functions(make_host_funcs(echoes_dst.clone()))
            .restore_paused_smp_with_sealed_initrd(
                paused,
                timeout,
                Some((KVM_SMP_HIGH_INITRD_GPA, sealed.clone())),
                false,
            )
            .unwrap();
        assert!(source.status().is_unrecoverable());
        drop(source);

        let preserved = dest
            .user_scratch_handle()
            .with_user_scratch(0x4000, 8, |mem, off| {
                Ok(mem.load_atomic::<AtomicU64>(off, Ordering::SeqCst)?)
            })
            .unwrap()
            .unwrap();
        assert_eq!(preserved, 0xfeed_beef_0000_0000 | u64::from(count));

        let (sum2, cow2) = call_pair(&mut dest, CMD_ROUNDTRIP_ALL_APS);
        assert_eq!(sum2, expected_per_call * 2);
        assert_eq!(cow2, 0x1122_3344_5566_7788 ^ 2);
        assert_eq!(echoes_dst.load(Ordering::SeqCst), count as usize);

        // In-place `move_smp()` on 8 vCPUs without dropping `CpuReservation(8)`.
        dest.move_smp().unwrap();
        let (sum3, cow3) = call_pair(&mut dest, CMD_ROUNDTRIP_ALL_APS);
        assert_eq!(sum3, expected_per_call * 3);
        assert_eq!(cow3, 0x1122_3344_5566_7788 ^ 3);

        // `resume_paused_smp` onto a live `count`-vCPU sandbox: capture `paused2`, boot a
        // fresh live `dest2`, then call `dest2.resume_paused_smp(paused2)` (proving preflight
        // runs before dropping `dest2.machine` and `dest2.machine` drops before `reserve_cpus`).
        let paused2 = dest.pause_smp().unwrap();
        drop(dest);
        let echoes_dst2 = Arc::new(AtomicUsize::new(0));
        let mut dest2 = SandboxBuilder::from_bytes(elf.clone())
            .num_vcpus(count)
            .unwrap()
            .scratch_size(4 << 20)
            .host_functions(make_host_funcs(echoes_dst2.clone()))
            .build_hvf_smp_with_initrd(timeout, KVM_SMP_HIGH_INITRD_GPA, initrd_bytes.clone())
            .unwrap();
        dest2.resume_paused_smp(paused2).unwrap();
        let (sum4, cow4) = call_pair(&mut dest2, CMD_ROUNDTRIP_ALL_APS);
        assert_eq!(sum4, expected_per_call * 4);
        assert_eq!(cow4, 0x1122_3344_5566_7788 ^ 4);
    }
}

/// `CNTVCT_EL0` monotonic continuity across pause sleep and simulated host uptime warp,
/// banked `SP_EL0 != SP_EL1` preservation across `RunningOrInterrupted` cuts, pending
/// PV-IRQ (`0xf1`) delivery across `RetiredParkUnclaimed` cold restore, preflight refusal
/// preserving live `Sandbox` state, and `InterruptHandle` kill quarantine.
#[test]
fn hvf_paused_cntvct_reanchor_banked_sp_pv_irq_and_interrupt_handle() {
    let elf = compile_hvf_paused_guest(false, true);
    let timeout = Duration::from_secs(5);
    let echoes = Arc::new(AtomicUsize::new(0));

    let guard_allow = Arc::new(AtomicBool::new(true));
    let guard_flag = guard_allow.clone();
    let mut funcs = make_host_funcs(echoes.clone());
    funcs
        .register_concurrent_host_function("fs_open", || Ok(0i32))
        .unwrap();

    let mut sb = SandboxBuilder::from_bytes(elf.clone())
        .num_vcpus(4)
        .unwrap()
        .scratch_size(4 << 20)
        .host_functions(funcs)
        .external_resources_quiesced_guard(Arc::new(move || guard_flag.load(Ordering::SeqCst)))
        .build_hvf_smp(timeout)
        .unwrap();

    // Preflight refusal (`external_resources_quiesced_guard == false`) leaves `sb` `Ready` and callable!
    guard_allow.store(false, Ordering::SeqCst);
    assert!(matches!(
        sb.pause_smp(),
        Err(HyperlightError::InvalidPausedMachine { .. })
    ));
    assert!(sb.status().is_ready());
    assert!(matches!(
        sb.move_smp(),
        Err(HyperlightError::InvalidPausedMachine { .. })
    ));
    assert!(sb.status().is_ready());
    guard_allow.store(true, Ordering::SeqCst);

    // Cross-backend (`KvmX86_64`) token rejected on `resume_paused_smp` before mutating `sb`!
    let fake_kvm = {
        let mut cfg = SandboxConfiguration::default();
        cfg.set_num_vcpus(2).unwrap();
        let layout = crate::mem::layout::SandboxMemoryLayout::new(cfg, PAGE_SIZE).unwrap();
        let size = layout.get_scratch_size();
        let host = ExclusiveSharedMemory::new(size).unwrap().build().0;
        VirtqSnapshot::bootstrap(&layout)
            .unwrap()
            .write_rings(&layout, |src, off| Ok(host.copy_from_slice(src, off)?))
            .unwrap();
        let (g2h, h2g, _sb, _ctls, _m, _u) =
            bind_smp_queues(&layout, &host, host.acquire_scratch_lease().unwrap()).unwrap();
        let virtq = export_smp_queues(&layout, &h2g, g2h.iter()).unwrap();
        drop((g2h, h2g, _sb, _ctls, _m, _u));
        let scratch = SparsePageBlob::from_slice(&vec![0u8; size]).unwrap();
        let image = SparsePageBlob::from_slice(&vec![0u8; PAGE_SIZE]).unwrap();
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

    // `CNTVCT_EL0` monotonic continuity across 50 ms pause sleep + cold restore + move.
    let (c1_bsp, c1_ap1) = call_pair(&mut sb, CMD_READ_CNTVCT);
    let paused_cnt = sb.pause_smp().unwrap();
    drop(sb);
    std::thread::sleep(Duration::from_millis(50));

    let mut funcs2 = make_host_funcs(echoes.clone());
    funcs2
        .register_concurrent_host_function("fs_open", || Ok(0i32))
        .unwrap();
    let mut sb = SandboxBuilder::from_bytes(elf.clone())
        .num_vcpus(4)
        .unwrap()
        .scratch_size(4 << 20)
        .host_functions(funcs2)
        .external_resources_quiesced_guard(Arc::new(|| true))
        .restore_paused_smp(paused_cnt, timeout, None, false)
        .unwrap();
    let (c2_bsp, c2_ap1) = call_pair(&mut sb, CMD_READ_CNTVCT);
    assert!(
        c2_bsp > c1_bsp && c2_ap1 > c1_ap1,
        "CNTVCT_EL0 must advance monotonically across cold restore: ({c1_bsp}, {c1_ap1}) -> ({c2_bsp}, {c2_ap1})"
    );
    // And `c2 - c1` must reflect virtual execution time (< 25 ms at 24 MHz), NOT the 50 ms host pause!
    let freq = crate::hypervisor::virtual_machine::hvf::host_cntfrq_hz();
    let delta_ms = ((c2_bsp - c1_bsp) * 1000) / freq;
    assert!(
        delta_ms < 40,
        "re-anchored CNTVCT_EL0 must exclude host pause duration: delta_ms={delta_ms}"
    );

    // Banked `SP_EL0 != SP_EL1` preservation across `RunningOrInterrupted` AP cut + `move_smp`.
    assert_eq!(call_pair(&mut sb, CMD_AP1_SPIN_BANKED_SP).0, 1);
    let paused_spin = sb.pause_smp().unwrap();
    assert_eq!(
        paused_spin.continuations(),
        &[
            FrozenContinuation::CompletedBspHalt,
            FrozenContinuation::RunningOrInterrupted,
            FrozenContinuation::RetiredParkUnclaimed { deadline: None },
            FrozenContinuation::RetiredParkUnclaimed { deadline: None },
        ]
    );
    {
        let inner = paused_spin.inner_ref().unwrap();
        let PausedBackendState::HvfAarch64 { vcpus, .. } = &inner.config.backend else {
            panic!("expected HvfAarch64");
        };
        assert_ne!(
            vcpus[1].sys_regs.sp_el0, vcpus[1].sys_regs.sp_el1,
            "spinning AP1 must hold distinct banked SP_EL0 and SP_EL1"
        );
        assert!(matches!(
            vcpus[1].continuation,
            ContinuationTag::RunningOrInterrupted { .. }
        ));
    }
    sb.resume_paused_smp(paused_spin).unwrap();
    sb.move_smp().unwrap();
    assert_eq!(
        call_pair(&mut sb, CMD_AP1_FINISH_SPIN_CHECK_BANKED_SP).0,
        1,
        "both SP_EL0, SP_EL1, and TPIDR_EL1 must survive restore + move_smp intact"
    );

    // Pending PV-IRQ (`0xf1`) latched in `VcpuIpiControl` + `wakes` across cold restore.
    let (f1_before, _) = call_pair(&mut sb, CMD_POST_F1_AND_HALT);
    let paused_irq = sb.pause_smp().unwrap();
    drop(sb);
    let mut funcs3 = make_host_funcs(echoes);
    funcs3
        .register_concurrent_host_function("fs_open", || Ok(0i32))
        .unwrap();
    let mut sb = SandboxBuilder::from_bytes(elf.clone())
        .num_vcpus(4)
        .unwrap()
        .scratch_size(4 << 20)
        .host_functions(funcs3)
        .external_resources_quiesced_guard(Arc::new(|| true))
        .restore_paused_smp(paused_irq, timeout, None, false)
        .unwrap();
    let (f1_after, _) = call_pair(&mut sb, CMD_CHECK_F1_DELIVERED);
    assert_eq!(
        f1_after,
        if f1_before == 0 { 1 } else { f1_before },
        "pending 0xf1 PV IRQ must be delivered exactly once across cold restore"
    );

    // Persistent `InterruptHandle` cancels destination sandbox after `move_smp`.
    let (entered_tx, entered_rx) = std::sync::mpsc::sync_channel(1);
    let mut kill_funcs = HostFunctions::empty();
    kill_funcs
        .register_concurrent_host_function("echo", move |v: Vec<u8>| -> Result<Vec<u8>> {
            let _ = entered_tx.try_send(());
            let val = u64::from_le_bytes(v.as_slice().try_into()?);
            Ok((val + 0x1000).to_le_bytes().to_vec())
        })
        .unwrap();
    let mut kill_sb = SandboxBuilder::from_bytes(elf)
        .num_vcpus(2)
        .unwrap()
        .scratch_size(4 << 20)
        .host_functions(kill_funcs)
        .build_hvf_smp(timeout)
        .unwrap();
    let handle = kill_sb.interrupt_handle();
    kill_sb.move_smp().unwrap();
    assert!(!handle.dropped());
    std::thread::scope(|scope| {
        let killer = handle.clone();
        let join = scope.spawn(|| {
            kill_sb.call::<Vec<u8>>("step", CMD_INFINITE_HOST_ECHO_SPIN.to_le_bytes().to_vec())
        });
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

/// Guest writes to high `256 MiB` scratch (`200 MiB` and `224 MiB`, plus a written-then-zeroed
/// page at `160 MiB`) purely via HVF Stage-2 (zero host Stage-1 touches) must survive
/// `mincore`-backed `pause_smp`, cold `restore_paused_smp`, and `move_smp` while eliding
/// uninstantiated scratch pages.
#[test]
fn hvf_paused_256mib_stage2_only_high_scratch_skip_move_and_restore() {
    const CMD_STAGE2_WRITE_HIGH: u64 = 8;
    const CMD_STAGE2_VERIFY_HIGH: u64 = 9;
    const SCRATCH_256_MIB: usize = 256 << 20;

    let elf = compile_hvf_paused_guest(false, true);
    let timeout = Duration::from_secs(10);
    let echoes = Arc::new(AtomicUsize::new(0));

    let mut src = SandboxBuilder::from_bytes(elf.clone())
        .num_vcpus(4)
        .unwrap()
        .scratch_size(SCRATCH_256_MIB)
        .host_functions(make_host_funcs(echoes.clone()))
        .build_hvf_smp(timeout)
        .unwrap();

    assert_eq!(
        call_pair(&mut src, CMD_STAGE2_WRITE_HIGH),
        (1, SCRATCH_256_MIB as u64)
    );

    let t_pause = Instant::now();
    let paused = src.pause_smp().unwrap();
    let pause_us = t_pause.elapsed().as_micros();
    let (_, _, sparse_scratch_bytes) = paused.serialized_byte_sizes().unwrap();
    assert!(
        sparse_scratch_bytes < (4 << 20),
        "256 MiB sparse scratch should elide unpopulated pages, got {sparse_scratch_bytes} B"
    );
    drop(src);

    let t_restore = Instant::now();
    let mut dst = SandboxBuilder::from_bytes(elf)
        .num_vcpus(4)
        .unwrap()
        .scratch_size(SCRATCH_256_MIB)
        .host_functions(make_host_funcs(echoes))
        .restore_paused_smp(paused, timeout, None, false)
        .unwrap();
    let restore_us = t_restore.elapsed().as_micros();

    assert_eq!(
        call_pair(&mut dst, CMD_STAGE2_VERIFY_HIGH),
        (0x5354_4147_4532_0001, 0x5354_4147_4532_0002),
        "HVF Stage-2-only high scratch writes must be preserved across mincore pause + cold restore"
    );

    let t_move = Instant::now();
    dst.move_smp().unwrap();
    let move_us = t_move.elapsed().as_micros();
    assert_eq!(
        call_pair(&mut dst, CMD_STAGE2_VERIFY_HIGH),
        (0x5354_4147_4532_0001, 0x5354_4147_4532_0002),
        "HVF Stage-2-only high scratch writes must survive move_smp"
    );

    // Phase 2: 56 MiB populated (`55 MiB` payload + tables/arena) + 200 MiB unpopulated (`python-boot` scale).
    assert_eq!(
        call_pair(&mut dst, (55u64 << 32) | CMD_STAGE2_WRITE_HIGH),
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
        call_pair(&mut dst, (55u64 << 32) | CMD_STAGE2_VERIFY_HIGH),
        (0x5354_4147_4532_0001, 0x5354_4147_4532_0002)
    );
    eprintln!(
        "HVF 256 MiB [sparse {sparse_scratch_bytes} B]: pause={pause_us} us, restore={restore_us} us, move={move_us} us | [56 MiB/{scratch56_bytes} B]: pause={pause56_us} us, resume={resume56_us} us, move={move56_us} us"
    );
}
