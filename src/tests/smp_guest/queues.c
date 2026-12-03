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

void echo(unsigned id) {
    uint64_t base = arena();
    uint64_t ring = id ? base + id * ring_stride(0x40) + ring_stride(0x58) : base;
    uint64_t pool = base + align_up(start_offset() + 128 * meta(0x70), 4096);
    if (id)
        pool += (id * meta(0x48) + meta(0x60)) * 4096;
    volatile struct desc *q = (volatile struct desc *)ring;
    volatile unsigned char *buf = (volatile unsigned char *)pool;
    for (unsigned i = 0; i < request_len; ++i)
        buf[i] = request[i];
    *(volatile uint32_t *)(pool + 4) = id + 1;
    q[0].addr = pool;
    q[0].len = request_len;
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
