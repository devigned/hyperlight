/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright 2026 The Hyperlight Authors. */

#include <stdint.h>

extern const unsigned char echo_req_tmpl[], echo_resp_tmpl[];
extern const uint32_t echo_req_len, echo_resp_len;
extern const unsigned char step_req_tmpl[], step_resp_tmpl[];
extern const uint32_t step_req_len, step_resp_len;
extern volatile uint32_t irq_f1, irq_f3;

#ifdef WITH_COW_BULK
extern uint64_t cow_bulk[];
#endif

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

uintptr_t guest_start_block(unsigned id) {
    return arena() + start_offset() + 64 * id;
}

void clear_ap_deadline(unsigned id) {
    uintptr_t sb = guest_start_block(id);
    uint64_t off = (meta(0x70) << 6) + 16;
    *(volatile uint64_t *)(sb + off) = 0;
}

static uint16_t avail_bits(unsigned wrap) {
    return wrap ? 0x0080u : 0x8000u;
}

static int is_used(uint16_t flags, unsigned wrap) {
    return wrap ? ((flags & 0x8080u) == 0x8080u) : ((flags & 0x8080u) == 0x0000u);
}

static unsigned h2g_cons_idx;
static unsigned h2g_cons_wrap = 1;
static unsigned h2g_prod_idx;
static unsigned h2g_prod_wrap = 1;

static unsigned g2h_idx[2];
static unsigned g2h_wrap[2] = {1, 1};

static volatile uint32_t ap_mode;
static volatile uint32_t ap_spin_hold;
static volatile uint32_t ap_in_spin;
static volatile uint32_t ap_parked_after_spin;
static volatile uint64_t ap_roundtrips;
static volatile uint64_t bsp_roundtrips;
static volatile uint64_t ap_resumes;
static volatile uint64_t ap_last_tsc;
static volatile uint64_t ap_high_arg;
static volatile uint64_t ap_high_val;
static volatile uint64_t ap_high_done;

static uint64_t scratch_base_gva(void) {
    return UINT64_C(0xfffffffffffff000) - meta(0x08);
}
static volatile uint64_t ap_tsc_reads;
static uint64_t echo_seq[2];
static uint64_t cow_touched_extra;

static void advance_ring(unsigned *idx, unsigned *wrap, unsigned size) {
    *idx += 1;
    if (*idx == size) {
        *idx = 0;
        *wrap ^= 1u;
    }
}

static uint64_t h2g_pool_base(void) {
    uint64_t pool = arena() + align_up(start_offset() + 128 * meta(0x70), 4096);
    return pool + meta(0x48) * 4096;
}

static void post_h2g_recv(unsigned buf_slot) {
    unsigned qsize = (unsigned)meta(0x58);
    volatile struct desc *h2g = (volatile struct desc *)(arena() + ring_stride(0x40));
    unsigned idx = h2g_prod_idx;
    unsigned wrap = h2g_prod_wrap;
    advance_ring(&h2g_prod_idx, &h2g_prod_wrap, qsize);
    h2g[idx].addr = h2g_pool_base() + (uint64_t)buf_slot * meta(0x68);
    h2g[idx].len = (uint32_t)meta(0x68);
    h2g[idx].id = (uint16_t)buf_slot;
    __atomic_store_n(&h2g[idx].flags, avail_bits(wrap) | 0x0002u, __ATOMIC_RELEASE);
}

void boot_init_guest(void) {
#ifdef WITH_COW_BULK
    for (unsigned long i = 0; i < COW_BOOT_TOUCH + 64UL; i++) {
        volatile uint64_t *p = cow_bulk + i * 512UL;
        if (p[0] != (UINT64_C(0x5a5a000000000000) + i) || p[511] != UINT64_C(0xa5a5a5a5a5a5a5a5))
            __builtin_trap();
        if (i < COW_BOOT_TOUCH)
            p[0] = UINT64_C(0x1111000000000000) + i;
    }
#endif
    uint64_t ring = arena() + ring_stride(0x40);
    unsigned nbufs = (unsigned)(meta(0x60) * 4096 / meta(0x68));
    unsigned qsize = (unsigned)meta(0x58);
    unsigned initial = nbufs < qsize ? nbufs : qsize;
    if (initial > 8)
        initial = 8;
    for (unsigned i = 0; i < initial; i++)
        post_h2g_recv(i);
    *(volatile uint64_t *)align_up(ring + 16 * meta(0x58) + 8, 8) = 1;
}

static void run_echo(unsigned id) {
    unsigned qsize = (unsigned)meta(0x40);
    uint64_t base = arena();
    uint64_t ring = id ? base + id * ring_stride(0x40) + ring_stride(0x58) : base;
    uint64_t pool = base + align_up(start_offset() + 128 * meta(0x70), 4096);
    if (id)
        pool += (id * meta(0x48) + meta(0x60)) * 4096;

    unsigned idx0 = g2h_idx[id];
    unsigned wrap0 = g2h_wrap[id];
    advance_ring(&g2h_idx[id], &g2h_wrap[id], qsize);
    unsigned idx1 = g2h_idx[id];
    unsigned wrap1 = g2h_wrap[id];
    advance_ring(&g2h_idx[id], &g2h_wrap[id], qsize);

    volatile struct desc *q = (volatile struct desc *)ring;
    volatile unsigned char *buf = (volatile unsigned char *)pool;
    for (unsigned i = 0; i < echo_req_len; i++)
        buf[i] = echo_req_tmpl[i];
    uint64_t seq = ++echo_seq[id];
    uint64_t tag = ((uint64_t)id) | (seq << 16);
    *(volatile uint32_t *)(buf + 4) = (uint32_t)(seq & 0x7fffffffU) + 1U;
    *(volatile uint64_t *)(buf + echo_req_len - 8) = tag;

    q[idx1].addr = pool + 512;
    q[idx1].len = 512;
    q[idx1].id = (uint16_t)idx0;
    __atomic_store_n(&q[idx1].flags, avail_bits(wrap1) | 0x0002u, __ATOMIC_RELEASE);

    q[idx0].addr = pool;
    q[idx0].len = echo_req_len;
    q[idx0].id = (uint16_t)idx0;
    __atomic_store_n(&q[idx0].flags, avail_bits(wrap0) | 0x0001u, __ATOMIC_RELEASE);

    __asm__ volatile("outl %%eax, $109" : : "a"(0) : "memory");

    uint16_t used_flags = __atomic_load_n(&q[idx0].flags, __ATOMIC_ACQUIRE);
    if (!is_used(used_flags, wrap0) || q[idx0].len != echo_resp_len)
        __builtin_trap();
    uint64_t got = *(const volatile uint64_t *)(buf + 512 + echo_resp_len - 8);
    if (got != tag + 0x1000ULL)
        __builtin_trap();
}

static uint64_t read_rdtscp(uint32_t expected_aux) {
    uint32_t lo, hi, aux;
    __asm__ volatile("rdtscp" : "=a"(lo), "=d"(hi), "=c"(aux));
    if (aux != expected_aux)
        __builtin_trap();
    return ((uint64_t)hi << 32) | lo;
}

void handle_ap_wake(void) {
    uint32_t mode = __atomic_load_n(&ap_mode, __ATOMIC_ACQUIRE);
    if (mode == 1) {
        run_echo(1);
        __atomic_fetch_add(&ap_roundtrips, 1, __ATOMIC_RELEASE);
    } else if (mode == 2) {
        __atomic_store_n(&ap_in_spin, 1, __ATOMIC_RELEASE);
        while (__atomic_load_n(&ap_spin_hold, __ATOMIC_ACQUIRE) != 0)
            __asm__ volatile("pause");
        __atomic_fetch_add(&ap_parked_after_spin, 1, __ATOMIC_RELEASE);
    } else if (mode == 3) {
        uint64_t t = read_rdtscp(1);
        __atomic_store_n(&ap_last_tsc, t, __ATOMIC_RELEASE);
        __atomic_fetch_add(&ap_tsc_reads, 1, __ATOMIC_RELEASE);
    } else if (mode == 4) {
        uint64_t base = scratch_base_gva();
        uint64_t seed = __atomic_load_n(&ap_high_arg, __ATOMIC_ACQUIRE);
        volatile uint64_t *zeroed = (volatile uint64_t *)(base + (UINT64_C(160) << 20) + 0x40);
        *zeroed = UINT64_C(0xdeadbeefcafebabe);
        *zeroed = 0;
        *(volatile uint64_t *)(base + (UINT64_C(224) << 20) + 0xf08) =
            UINT64_C(0x5354414745320002) ^ seed;
        __atomic_fetch_add(&ap_high_done, 1, __ATOMIC_RELEASE);
    } else if (mode == 5) {
        uint64_t base = scratch_base_gva();
        if (*(const volatile uint64_t *)(base + (UINT64_C(160) << 20) + 0x40) != 0 ||
            *(const volatile uint64_t *)(base + (UINT64_C(128) << 20) + 0x80) != 0)
            __builtin_trap();
        uint64_t got = *(const volatile uint64_t *)(base + (UINT64_C(224) << 20) + 0xf08);
        __atomic_store_n(&ap_high_val, got, __ATOMIC_RELEASE);
        __atomic_fetch_add(&ap_high_done, 1, __ATOMIC_RELEASE);
    } else {
        __atomic_fetch_add(&ap_resumes, 1, __ATOMIC_RELEASE);
    }
}

static void publish_bsp_reply(uint32_t cid, uint64_t r0, uint64_t r1) {
    unsigned qsize = (unsigned)meta(0x40);
    unsigned idx = g2h_idx[0];
    unsigned wrap = g2h_wrap[0];
    advance_ring(&g2h_idx[0], &g2h_wrap[0], qsize);

    uint64_t base = arena();
    uint64_t pool = base + align_up(start_offset() + 128 * meta(0x70), 4096) + 1024;
    volatile struct desc *q = (volatile struct desc *)base;
    volatile unsigned char *out = (volatile unsigned char *)pool;
    for (unsigned i = 0; i < step_resp_len; i++)
        out[i] = step_resp_tmpl[i];
    *(volatile uint32_t *)(out + 4) = cid;
    *(volatile uint64_t *)(out + step_resp_len - 16) = r0;
    *(volatile uint64_t *)(out + step_resp_len - 8) = r1;

    q[idx].addr = pool;
    q[idx].len = step_resp_len;
    q[idx].id = (uint16_t)idx;
    __atomic_store_n(&q[idx].flags, avail_bits(wrap), __ATOMIC_RELEASE);
}

void handle_bsp_step(void) {
    if (meta(0x20) != 0)
        __builtin_trap();

    unsigned h2g_size = (unsigned)meta(0x58);
    volatile struct desc *h2g = (volatile struct desc *)(arena() + ring_stride(0x40));
    unsigned cidx = h2g_cons_idx;
    unsigned cwrap = h2g_cons_wrap;
    if (!is_used(__atomic_load_n(&h2g[cidx].flags, __ATOMIC_ACQUIRE), cwrap) ||
        h2g[cidx].len != step_req_len)
        __builtin_trap();

    unsigned buf_slot = h2g[cidx].id;
    const volatile unsigned char *in =
        (const volatile unsigned char *)(h2g_pool_base() + (uint64_t)buf_slot * meta(0x68));
    uint32_t cid = *(const volatile uint32_t *)(in + 4);
    uint64_t raw = *(const volatile uint64_t *)(in + step_req_len - 8);
    advance_ring(&h2g_cons_idx, &h2g_cons_wrap, h2g_size);
    post_h2g_recv(buf_slot);

    uint32_t op = (uint32_t)(raw & 0xffffffffULL);
    uint32_t arg = (uint32_t)(raw >> 32);

    if (op == 1) {
#ifdef WITH_COW_BULK
        for (unsigned long k = 0; k < arg; k++) {
            unsigned long page = COW_BOOT_TOUCH + cow_touched_extra + k;
            cow_bulk[page * 512UL] = UINT64_C(0x2222000000000000) + page;
        }
        cow_touched_extra += arg;
        for (unsigned long p = 0; p < COW_BOOT_TOUCH + cow_touched_extra + 16UL; p++) {
            uint64_t want = (p < COW_BOOT_TOUCH)
                ? (UINT64_C(0x1111000000000000) + p)
                : (p < COW_BOOT_TOUCH + cow_touched_extra)
                    ? (UINT64_C(0x2222000000000000) + p)
                    : (UINT64_C(0x5a5a000000000000) + p);
            if (cow_bulk[p * 512UL] != want)
                __builtin_trap();
        }
#endif
        uint64_t target = __atomic_load_n(&ap_roundtrips, __ATOMIC_ACQUIRE) + 1;
        __atomic_store_n(&ap_mode, 1, __ATOMIC_RELEASE);
        __asm__ volatile("outl %%eax, $111" : : "a"(0x00f10001u) : "memory");
        while (__atomic_load_n(&ap_roundtrips, __ATOMIC_ACQUIRE) < target)
            __asm__ volatile("pause");
        run_echo(0);
        uint64_t bsp_rt = ++bsp_roundtrips;
        publish_bsp_reply(cid, bsp_rt, target);
        return;
    }

    if (op == 2) {
        __atomic_store_n(&ap_mode, 0, __ATOMIC_RELEASE);
        uint64_t before_f3 = irq_f3;
        uint64_t before_res = __atomic_load_n(&ap_resumes, __ATOMIC_ACQUIRE);
        publish_bsp_reply(cid, before_f3, before_res);
        __asm__ volatile("outl %%eax, $111" : : "a"(0x00f30001u) : "memory");
        return;
    }

    if (op == 3) {
        while (irq_f3 <= arg || __atomic_load_n(&ap_resumes, __ATOMIC_ACQUIRE) == 0)
            __asm__ volatile("pause");
        publish_bsp_reply(cid, irq_f3, __atomic_load_n(&ap_resumes, __ATOMIC_ACQUIRE));
        return;
    }

    if (op == 4) {
        __atomic_store_n(&ap_in_spin, 0, __ATOMIC_RELEASE);
        __atomic_store_n(&ap_parked_after_spin, 0, __ATOMIC_RELEASE);
        __atomic_store_n(&ap_spin_hold, 1, __ATOMIC_RELEASE);
        __atomic_store_n(&ap_mode, 2, __ATOMIC_RELEASE);
        __asm__ volatile("outl %%eax, $111" : : "a"(0x00f10001u) : "memory");
        while (__atomic_load_n(&ap_in_spin, __ATOMIC_ACQUIRE) == 0)
            __asm__ volatile("pause");
        publish_bsp_reply(cid, irq_f1, 1);
        return;
    }

    if (op == 5) {
        uint64_t prev_res = __atomic_load_n(&ap_resumes, __ATOMIC_ACQUIRE);
        uint32_t prev_f3 = irq_f3;
        __atomic_store_n(&ap_mode, 0, __ATOMIC_RELEASE);
        __atomic_store_n(&ap_spin_hold, 0, __ATOMIC_RELEASE);
        while (__atomic_load_n(&ap_parked_after_spin, __ATOMIC_ACQUIRE) == 0)
            __asm__ volatile("pause");
        for (unsigned spin = 0; spin < 2000; spin++)
            __asm__ volatile("pause");
        __asm__ volatile("outl %%eax, $111" : : "a"(0x00f30001u) : "memory");
        while (irq_f3 <= prev_f3 || __atomic_load_n(&ap_resumes, __ATOMIC_ACQUIRE) <= prev_res)
            __asm__ volatile("pause");
        publish_bsp_reply(cid, irq_f3, __atomic_load_n(&ap_resumes, __ATOMIC_ACQUIRE));
        return;
    }

    if (op == 6) {
        uint64_t target = __atomic_load_n(&ap_tsc_reads, __ATOMIC_ACQUIRE) + 1;
        __atomic_store_n(&ap_mode, 3, __ATOMIC_RELEASE);
        __asm__ volatile("outl %%eax, $111" : : "a"(0x00f10001u) : "memory");
        while (__atomic_load_n(&ap_tsc_reads, __ATOMIC_ACQUIRE) < target)
            __asm__ volatile("pause");
        uint64_t bsp_tsc = read_rdtscp(0);
        uint64_t ap_tsc = __atomic_load_n(&ap_last_tsc, __ATOMIC_ACQUIRE);
        publish_bsp_reply(cid, bsp_tsc, ap_tsc);
        return;
    }

    if (op == 7) {
        run_echo(0);
        for (;;)
            __asm__ volatile("pause");
    }

    if (op == 8) {
        run_echo(0);
        uint64_t bsp_rt = ++bsp_roundtrips;
        publish_bsp_reply(cid, bsp_rt, __atomic_load_n(&ap_roundtrips, __ATOMIC_ACQUIRE));
        return;
    }

    if (op == 9) {
        uint64_t base = scratch_base_gva();
        uint32_t seed = arg & 0xffffu;
        uint32_t fill_mib = arg >> 16;
        for (uint32_t m = 0; m < fill_mib; m++) {
            uint64_t m_off = (UINT64_C(8) + m) << 20;
            for (uint64_t p = 0; p < (UINT64_C(1) << 20); p += 4096) {
                *(volatile uint64_t *)(base + m_off + p) =
                    UINT64_C(0x505954484f4e0000) | ((uint64_t)m << 12) | (p >> 12);
            }
        }
        *(volatile uint64_t *)(base + (UINT64_C(200) << 20) + 0x138) =
            UINT64_C(0x5354414745320001) ^ seed;
        uint64_t target = __atomic_load_n(&ap_high_done, __ATOMIC_ACQUIRE) + 1;
        __atomic_store_n(&ap_high_arg, seed, __ATOMIC_RELEASE);
        __atomic_store_n(&ap_mode, 4, __ATOMIC_RELEASE);
        __asm__ volatile("outl %%eax, $111" : : "a"(0x00f10001u) : "memory");
        while (__atomic_load_n(&ap_high_done, __ATOMIC_ACQUIRE) < target)
            __asm__ volatile("pause");
        publish_bsp_reply(cid, 1, meta(0x08));
        return;
    }

    if (op == 10) {
        uint64_t base = scratch_base_gva();
        uint32_t fill_mib = arg >> 16;
        for (uint32_t m = 0; m < fill_mib; m++) {
            uint64_t m_off = (UINT64_C(8) + m) << 20;
            uint64_t want0 = UINT64_C(0x505954484f4e0000) | ((uint64_t)m << 12);
            uint64_t want_last = want0 | 255u;
            if (*(const volatile uint64_t *)(base + m_off) != want0 ||
                *(const volatile uint64_t *)(base + m_off + 255u * 4096u) != want_last)
                __builtin_trap();
        }
        uint64_t bsp_val = *(const volatile uint64_t *)(base + (UINT64_C(200) << 20) + 0x138);
        uint64_t target = __atomic_load_n(&ap_high_done, __ATOMIC_ACQUIRE) + 1;
        __atomic_store_n(&ap_mode, 5, __ATOMIC_RELEASE);
        __asm__ volatile("outl %%eax, $111" : : "a"(0x00f10001u) : "memory");
        while (__atomic_load_n(&ap_high_done, __ATOMIC_ACQUIRE) < target)
            __asm__ volatile("pause");
        publish_bsp_reply(cid, bsp_val, __atomic_load_n(&ap_high_val, __ATOMIC_ACQUIRE));
        return;
    }

    __builtin_trap();
}
