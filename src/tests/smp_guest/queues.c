/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright 2026 The Hyperlight Authors. */

#include <stdint.h>

extern const unsigned char request[], reply[];
extern const uint32_t request_len, reply_len;

struct desc {
    uint64_t addr;
    uint32_t len;
    uint16_t id, flags;
};

static uint64_t meta(unsigned offset) {
    return *(const uint64_t *)(UINT64_C(0xfffffffffffff000) - offset);
}

static uint64_t align_up(uint64_t n, unsigned alignment) {
    return (n + alignment - 1) & -(uint64_t)alignment;
}

static uint64_t arena(void) {
    return meta(0x38) + UINT64_C(0xffffffeffffff000);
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

static unsigned calls;
static unsigned h2g_slot;
static unsigned g2h_slot[8];
#ifdef SNAPSHOT_QUEUE_ABI
static uint64_t generation[8];
static uint64_t ap_ack;
void echo(unsigned id);

#ifdef START_AP_ON_RESUME
void acknowledge_ap_start(unsigned id) {
    generation[id] = meta(0x20);
    __atomic_store_n(&ap_ack, generation[id], __ATOMIC_RELEASE);
}
#endif

void refresh_queues(unsigned id) {
    uint64_t current = meta(0x20);
    if (generation[id] != current) {
        generation[id] = current;
        g2h_slot[id] = 0;
        if (!id)
            h2g_slot = 0;
        else {
            echo(id);
            if (id == 1)
                __atomic_store_n(&ap_ack, current, __ATOMIC_RELEASE);
        }
    }
}

void wait_ap_generation(void) {
    while (__atomic_load_n(&ap_ack, __ATOMIC_ACQUIRE) != meta(0x20))
        __asm__ volatile ("pause");
}
#endif
extern const unsigned char step_request[], spin_request[], reply2[];
extern const uint32_t step_len;
void echo_at(unsigned id, unsigned slot);

void init_calls(void) {
    uint64_t ring = arena() + ring_stride(0x40);
    volatile struct desc *q = (volatile struct desc *)ring;
    uint64_t pool = arena() + align_up(start_offset() + 128 * meta(0x70), 4096);
    pool += meta(0x48) * 4096;
    for (unsigned i = 0; i < 2; ++i) {
        q[i].addr = pool + i * meta(0x68);
        q[i].len = meta(0x68);
        q[i].id = i;
        __atomic_store_n(&q[i].flags, 0x82, __ATOMIC_RELEASE);
    }
    *(volatile uint64_t *)align_up(ring + 16 * meta(0x58) + 8, 8) = 1;
}

#if defined(TEST_INITRD_GPA) && !defined(FIXED_ARCHIVE_REPLAY)
/* The BSP maps only the two sampled pages, after the AP has parked. */
static void map_archive_page(uint64_t gpa) {
    const uint64_t scratch_offset = UINT64_C(0xffffffeffffff000);
    uint64_t table;
    __asm__ volatile ("mov %%cr3, %0" : "=r"(table));
    for (unsigned shift = 39; shift > 12; shift -= 9) {
        uint64_t *entries = (uint64_t *)(table + scratch_offset);
        uint64_t *entry = &entries[(gpa >> shift) & 511];
        if (!*entry) {
            uint64_t *next = (uint64_t *)(UINT64_C(0xfffffffffffff000) - 0x10);
            if (*next + 4096 > meta(0x38))
                __builtin_trap();
            uint64_t page = *next;
            *next += 4096;
            uint64_t *new_table = (uint64_t *)(page + scratch_offset);
            for (unsigned i = 0; i < 512; ++i)
                new_table[i] = 0;
            *entry = page | 3;
        }
        if (!(*entry & 1) || (*entry & 128))
            __builtin_trap();
        table = *entry & UINT64_C(0x000ffffffffff000);
    }
    uint64_t *entries = (uint64_t *)(table + scratch_offset);
    entries[(gpa >> 12) & 511] = gpa | (UINT64_C(1) << 63) | 1;
    __asm__ volatile ("invlpg (%0)" :: "r"(gpa) : "memory");
}
#endif

void step_call(void) {
#ifdef TEST_INITRD_GPA
    const uint64_t last_page = (TEST_INITRD_LEN - 1) & ~UINT64_C(4095);
#ifndef FIXED_ARCHIVE_REPLAY
    map_archive_page(TEST_INITRD_GPA);
    map_archive_page(TEST_INITRD_GPA + last_page);
#endif
    const volatile unsigned char *archive = (const volatile unsigned char *)TEST_INITRD_GPA;
    if (archive[0] != 3 || archive[TEST_INITRD_LEN - 1] != 7 ||
        archive[TEST_INITRD_LEN] || archive[last_page + 4095])
        __builtin_trap();
#ifdef FIXED_ARCHIVE_REPLAY
    for (unsigned j = 1; j < TEST_INITRD_LEN - 1; ++j)
        if (archive[j] != 3)
            __builtin_trap();
#endif
#endif
    const unsigned i = calls++;
    const unsigned slot = h2g_slot++;
    volatile struct desc *h2g = (volatile struct desc *)(arena() + ring_stride(0x40));
#ifdef TEST_RUNTIME_GPA
    if (i != generation[0] || i > 2)
        __builtin_trap();
#else
    if (i >= 2)
        __builtin_trap();
#endif
    if (!(__atomic_load_n(&h2g[slot].flags, __ATOMIC_ACQUIRE) & 0x8000) ||
        h2g[slot].len != step_len)
        __builtin_trap();
    uint64_t pool = arena() + align_up(start_offset() + 128 * meta(0x70), 4096);
#ifdef TEST_RUNTIME_GPA
    volatile uint64_t *state = (volatile uint64_t *)TEST_RUNTIME_GPA;
    volatile unsigned char *scratch_marker =
        (volatile unsigned char *)(pool + meta(0x48) * 4096 - 1);
    const unsigned last = TEST_RUNTIME_BYTES / sizeof(*state) - 1;
    if (*scratch_marker || state[0] != i || state[last] != i * UINT64_C(0x102030405))
        __builtin_trap();
#if TEST_RUNTIME_BYTES > 8192
    if (state[last / 2 + 1] != i * UINT64_C(0x100000001))
        __builtin_trap();
    state[last / 2 + 1] = (i + 1) * UINT64_C(0x100000001);
#endif
    *scratch_marker = 0xa5;
    state[0] = i + 1;
    state[last] = (i + 1) * UINT64_C(0x102030405);
#endif
    unsigned buffer = slot;
#ifdef SNAPSHOT_QUEUE_ABI
    if (generation[0])
        buffer = meta(0x60) * 4096 / meta(0x68) - 1 - slot;
#endif
    const volatile unsigned char *in = (const volatile unsigned char *)
        (pool + meta(0x48) * 4096 + buffer * meta(0x68));
    const uint32_t cid = *(const volatile uint32_t *)(in + 4);
    if (cid != i + 1)
        __builtin_trap();
    unsigned step = 1, spin = 1;
    for (unsigned j = 0; j < step_len; ++j) {
        if (j >= 4 && j < 8)
            continue;
        step &= in[j] == step_request[j];
        spin &= in[j] == spin_request[j];
    }
    if (!step && !spin)
        __builtin_trap();
    echo_at(0, g2h_slot[0]);
    g2h_slot[0] += 2;
#ifdef PREFLIGHT_NEXT
    if (spin != (i == 1))
        __builtin_trap();
#else
    if (spin)
        for (;;)
            __asm__ volatile ("pause");
#endif
    unsigned result_slot = g2h_slot[0]++;
    volatile struct desc *q = (volatile struct desc *)arena() + result_slot;
    volatile unsigned char *out = (volatile unsigned char *)pool;
    for (unsigned j = 0; j < reply_len; ++j)
        out[j] = (i ? reply2 : reply)[j];
    *(volatile uint32_t *)(out + 4) = cid;
    q->addr = pool;
    q->len = reply_len;
    q->id = result_slot;
    __atomic_store_n(&q->flags, 0x80, __ATOMIC_RELEASE);
}

void echo_at(unsigned id, unsigned slot) {
    uint64_t base = arena();
    uint64_t ring = id ? base + id * ring_stride(0x40) + ring_stride(0x58) : base;
    uint64_t pool = base + align_up(start_offset() + 128 * meta(0x70), 4096);
    if (id)
        pool += (id * meta(0x48) + meta(0x60)) * 4096;
    volatile struct desc *q = (volatile struct desc *)ring + slot;
    volatile unsigned char *buf = (volatile unsigned char *)pool;
    for (unsigned i = 0; i < request_len; ++i)
        buf[i] = request[i];
    *(volatile uint32_t *)(pool + 4) = id + 1;
    q[0].addr = pool;
    q[0].len = request_len;
    q[0].id = slot;
    q[1].addr = pool + 512;
    q[1].len = 512;
    q[1].flags = 0x82;
    __atomic_store_n(&q[0].flags, 0x81, __ATOMIC_RELEASE);
    __asm__ volatile ("outl %%eax, $109" : : "a"(0) : "memory");
    if (!(__atomic_load_n(&q[0].flags, __ATOMIC_ACQUIRE) & 0x8000) ||
        q[0].len != reply_len || *(volatile uint32_t *)(pool + 516) != id + 1)
        __builtin_trap();
    for (unsigned i = 0; i < reply_len; ++i)
        if ((i < 4 || i >= 8) && buf[512 + i] != reply[i])
            __builtin_trap();
}

void echo(unsigned id) {
    echo_at(id, g2h_slot[id]);
    g2h_slot[id] += 2;
}
