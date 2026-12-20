/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright 2026 The Hyperlight Authors. */

#include <stdint.h>

extern const unsigned char request[], reply[];
extern const uint32_t request_len, reply_len;
extern const unsigned char step_request[], spin_request[], reply2[];
extern const uint32_t step_len;

#ifdef __aarch64__
extern const unsigned char idle_request[], gang_request[];
#define META_TOP_END UINT64_C(0x0000ffffffffe000)
#define SCRATCH_OFFSET UINT64_C(0x0000fff000002000)
#define IO_PAGE_BASE UINT64_C(0x0000ffffffffe000)

static inline void io_out(unsigned port, uint32_t val) {
    uint64_t addr = IO_PAGE_BASE + (uint64_t)port * 8;
    __asm__ volatile ("str %w0, [%1]" :: "r"(val), "r"(addr) : "memory");
}

static inline void cpu_relax(void) {
    __asm__ volatile ("yield" ::: "memory");
}
#else
#define META_TOP_END UINT64_C(0xfffffffffffff000)
#define SCRATCH_OFFSET UINT64_C(0xffffffeffffff000)

static inline void cpu_relax(void) {
    __asm__ volatile ("pause" ::: "memory");
}
#endif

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

static unsigned calls;
static unsigned h2g_slot;
static unsigned g2h_slot[8];
void echo_at(unsigned id, unsigned slot);

void init_calls(void) {
    uint64_t ring = arena() + ring_stride(0x40);
    volatile struct desc *q = (volatile struct desc *)ring;
    uint64_t pool = arena() + align_up(start_offset() + 128 * meta(0x70), 4096);
    pool += meta(0x48) * 4096;
    unsigned cap = (unsigned)meta(0x58);
    unsigned pool_cap = (unsigned)(meta(0x60) * 4096 / meta(0x68));
    if (cap > pool_cap)
        cap = pool_cap;
    if (cap > 8)
        cap = 8;
    for (unsigned i = 0; i < cap; ++i) {
        q[i].addr = pool + i * meta(0x68);
        q[i].len = meta(0x68);
        q[i].id = i;
        __atomic_store_n(&q[i].flags, 0x82, __ATOMIC_RELEASE);
    }
    *(volatile uint64_t *)align_up(ring + 16 * meta(0x58) + 8, 8) = 1;
}

#ifdef TEST_INITRD_GPA
static void map_archive_page(uint64_t gpa) {
    uint64_t table;
#ifdef __aarch64__
    __asm__ volatile ("mrs %0, ttbr0_el1" : "=r"(table));
    table &= UINT64_C(0x0000fffffffff000);
#else
    __asm__ volatile ("mov %%cr3, %0" : "=r"(table));
#endif
    for (unsigned shift = 39; shift > 12; shift -= 9) {
        uint64_t *entries = (uint64_t *)(table + SCRATCH_OFFSET);
        uint64_t *entry = &entries[(gpa >> shift) & 511];
        if (!*entry) {
            uint64_t *next = (uint64_t *)(META_TOP_END - 0x10);
            if (*next + 4096 > meta(0x38))
                __builtin_trap();
            uint64_t page = *next;
            *next += 4096;
            uint64_t *new_table = (uint64_t *)(page + SCRATCH_OFFSET);
            for (unsigned i = 0; i < 512; ++i)
                new_table[i] = 0;
            *entry = page | 3;
        }
#ifdef __aarch64__
        if ((*entry & 3) != 3)
            __builtin_trap();
        table = *entry & UINT64_C(0x0000fffffffff000);
#else
        if (!(*entry & 1) || (*entry & 128))
            __builtin_trap();
        table = *entry & UINT64_C(0x000ffffffffff000);
#endif
    }
    uint64_t *entries = (uint64_t *)(table + SCRATCH_OFFSET);
#ifdef __aarch64__
    entries[(gpa >> 12) & 511] = gpa | UINT64_C(0x0060000000000fc3);
    uint64_t tlbi_op = gpa >> 12;
    __asm__ volatile (
        "dsb ishst\n\t"
        "tlbi vaae1is, %0\n\t"
        "dsb ish\n\t"
        "isb"
        :: "r"(tlbi_op) : "memory"
    );
#else
    entries[(gpa >> 12) & 511] = gpa | (UINT64_C(1) << 63) | 1;
    __asm__ volatile ("invlpg (%0)" :: "r"(gpa) : "memory");
#endif
}
#endif

void step_call(void) {
#ifdef TEST_INITRD_GPA
    const uint64_t last_page = (TEST_INITRD_LEN - 1) & ~UINT64_C(4095);
    map_archive_page(TEST_INITRD_GPA);
    map_archive_page(TEST_INITRD_GPA + last_page);
    const volatile unsigned char *archive = (const volatile unsigned char *)TEST_INITRD_GPA;
    if (archive[0] != 3 || archive[TEST_INITRD_LEN - 1] != 7 ||
        archive[TEST_INITRD_LEN] || archive[last_page + 4095])
        __builtin_trap();
#endif
    const unsigned i = calls++;
    const unsigned slot = h2g_slot++;
    volatile struct desc *h2g = (volatile struct desc *)(arena() + ring_stride(0x40));
    if (i >= 8)
        __builtin_trap();
    if (!(__atomic_load_n(&h2g[slot].flags, __ATOMIC_ACQUIRE) & 0x8000) ||
        h2g[slot].len != step_len)
        __builtin_trap();
    uint64_t pool = arena() + align_up(start_offset() + 128 * meta(0x70), 4096);
    const volatile unsigned char *in = (const volatile unsigned char *)
        (pool + meta(0x48) * 4096 + slot * meta(0x68));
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
    if (spin)
        for (;;)
            cpu_relax();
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
#ifdef __aarch64__
    io_out(109, 0);
#else
    __asm__ volatile ("outl %%eax, $109" : : "a"(0) : "memory");
#endif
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

#ifdef __aarch64__
extern void ap_entry(void);
extern void _hyperlight_ap_resume(void);
extern void dispatch(void);
extern void bsp_halt_init(uint64_t entry, uint64_t sp, uint64_t c, uint64_t irqs)
    __attribute__((noreturn));
extern void bsp_halt_call(void) __attribute__((noreturn));
extern void touch_bulk(void);
extern unsigned char stacks[];
extern unsigned char bsp_stack_top[];

uint32_t counter = 40;
static uint32_t irq_count;
static uint32_t vec33_count;
static uint32_t vec_f3_count;
static uint32_t deadlines;
static uint32_t spin_ready;
static uint32_t spin_done;
static uint32_t parked_ready;
static uint32_t ipi_seen[8];
static uint32_t fanout_target;
static uint32_t fanout_done_gen[8];
static uint32_t fanout_completed;
static uint32_t ap_spin_forever;
static uint64_t percpu_slots[8];

static inline uint64_t read_tpidrro_el0(void) {
    uint64_t v;
    __asm__ volatile ("mrs %0, tpidrro_el0" : "=r"(v));
    return v;
}

static inline uint64_t read_tpidr_el1(void) {
    uint64_t v;
    __asm__ volatile ("mrs %0, tpidr_el1" : "=r"(v));
    return v;
}

static inline void irq_enable(void) {
    __asm__ volatile ("msr daifclr, #2\n\tisb" ::: "memory");
}

static inline void irq_disable(void) {
    __asm__ volatile ("msr daifset, #2\n\tisb" ::: "memory");
}

static volatile uint64_t *ipi_ctl_ptr(unsigned id) {
    return (volatile uint64_t *)(start_block(0) + 64 * meta(0x70) + 64 * (uint64_t)id);
}

void c_on_ipi(uint64_t raw_id) {
    unsigned id = (unsigned)raw_id;
    if (id >= 8 || read_tpidrro_el0() != raw_id)
        __builtin_trap();
    volatile uint64_t *ctl = ipi_ctl_ptr(id);
    uint64_t w0 = __atomic_exchange_n(&ctl[1], 0, __ATOMIC_ACQ_REL);
    uint64_t w1 = __atomic_exchange_n(&ctl[3], 0, __ATOMIC_ACQ_REL);
    uint64_t w2 = __atomic_exchange_n(&ctl[4], 0, __ATOMIC_ACQ_REL);
    uint64_t w3 = __atomic_exchange_n(&ctl[5], 0, __ATOMIC_ACQ_REL);
    if ((w0 | w1 | w2 | w3) == 0)
        __builtin_trap();
    if (w0 & (UINT64_C(1) << (33 - 32)))
        __atomic_fetch_add(&vec33_count, 1, __ATOMIC_ACQ_REL);
    if (w3 & (UINT64_C(1) << (0xf3 - 224)))
        __atomic_fetch_add(&vec_f3_count, 1, __ATOMIC_ACQ_REL);
    __atomic_store_n(&ipi_seen[id], 1, __ATOMIC_RELEASE);
    __atomic_fetch_add(&irq_count, 1, __ATOMIC_ACQ_REL);
}

void c_ap_entry(uint64_t id, uint32_t *arg_counter) {
    if (id == 0 || id >= meta(0x70))
        __builtin_trap();
    if (read_tpidrro_el0() != id)
        __builtin_trap();
    uint64_t tp = read_tpidr_el1();
    if (tp != (uint64_t)(uintptr_t)&percpu_slots[id] ||
        *(const volatile uint64_t *)(uintptr_t)tp != (UINT64_C(0xa5000000) | id))
        __builtin_trap();

    __atomic_fetch_add(arg_counter, 1, __ATOMIC_ACQ_REL);
    echo((unsigned)id);

    __atomic_fetch_add(&spin_ready, 1, __ATOMIC_ACQ_REL);
    irq_enable();
    while (!__atomic_load_n(&ipi_seen[id], __ATOMIC_ACQUIRE))
        cpu_relax();
    irq_disable();
    __atomic_store_n(&ipi_seen[id], 0, __ATOMIC_RELEASE);
    __atomic_fetch_add(&spin_done, 1, __ATOMIC_ACQ_REL);

    volatile uint64_t *ctl = ipi_ctl_ptr((unsigned)id);
    ctl[2] = 1000000;
    io_out(112, 0);
    __builtin_trap();
}

void c_ap_resume(uint64_t id) {
    if (id == 0 || id >= meta(0x70))
        __builtin_trap();
    if (read_tpidrro_el0() != id)
        __builtin_trap();
    if (read_tpidr_el1() != (uint64_t)(uintptr_t)&percpu_slots[id])
        __builtin_trap();

    volatile uint64_t *ctl = ipi_ctl_ptr((unsigned)id);
    if (ctl[2] != 0) {
        ctl[2] = 0;
        __atomic_fetch_add(&deadlines, 1, __ATOMIC_ACQ_REL);
        irq_enable();
        while (!__atomic_load_n(&ipi_seen[id], __ATOMIC_ACQUIRE))
            __asm__ volatile ("wfi" ::: "memory");
        irq_disable();
        __atomic_store_n(&ipi_seen[id], 0, __ATOMIC_RELEASE);
        __atomic_fetch_add(&parked_ready, 1, __ATOMIC_ACQ_REL);
        io_out(112, 0);
        __builtin_trap();
    }

    __atomic_store_n(&ipi_seen[id], 0, __ATOMIC_RELEASE);
    irq_enable();
    __asm__ volatile ("nop" ::: "memory");
    irq_disable();

    uint32_t target_gen = __atomic_load_n(&fanout_target, __ATOMIC_ACQUIRE);
    if (target_gen != 0 && fanout_done_gen[id] < target_gen) {
        echo((unsigned)id);
        fanout_done_gen[id] = target_gen;
        __atomic_fetch_add(&fanout_completed, 1, __ATOMIC_ACQ_REL);
    }

    if (__atomic_load_n(&ap_spin_forever, __ATOMIC_ACQUIRE)) {
        for (;;)
            cpu_relax();
    }

    io_out(112, 0);
    __builtin_trap();
}

void c_bsp_start(uint64_t seed, uint64_t page_size, uint64_t log_filter) {
    (void)seed;
    (void)log_filter;
    if (page_size != 4096 || read_tpidrro_el0() != 0)
        __builtin_trap();

    unsigned n = (unsigned)meta(0x70);
    if (n < 2 || n > 8)
        __builtin_trap();

    for (unsigned id = 1; id < n; ++id) {
        percpu_slots[id] = UINT64_C(0xa5000000) | id;
        volatile uint64_t *blk = (volatile uint64_t *)start_block(id);
        blk[0] = (uint64_t)(uintptr_t)ap_entry;
        blk[1] = (uint64_t)(uintptr_t)_hyperlight_ap_resume;
        blk[2] = (uint64_t)(uintptr_t)(stacks + (uintptr_t)id * 4096);
        blk[3] = (uint64_t)(uintptr_t)&percpu_slots[id];
        blk[4] = (uint64_t)(uintptr_t)&counter;
        io_out(110, id);
    }

    echo(0);

    while (__atomic_load_n(&spin_ready, __ATOMIC_ACQUIRE) != n - 1)
        cpu_relax();
    for (unsigned id = 1; id < n; ++id)
        io_out(111, (33u << 16) | id);
    while (__atomic_load_n(&spin_done, __ATOMIC_ACQUIRE) != n - 1)
        cpu_relax();
    if (__atomic_load_n(&vec33_count, __ATOMIC_ACQUIRE) != n - 1)
        __builtin_trap();

    while (__atomic_load_n(&deadlines, __ATOMIC_ACQUIRE) != n - 1)
        cpu_relax();
    volatile uint64_t *bsp_ctl = ipi_ctl_ptr(0);
    bsp_ctl[0] = (UINT64_C(1) << n) - 2;
    io_out(111, (0xf3u << 16) | 0xffffu);
    while (__atomic_load_n(&parked_ready, __ATOMIC_ACQUIRE) != n - 1)
        cpu_relax();
    if (__atomic_load_n(&vec_f3_count, __ATOMIC_ACQUIRE) != n - 1)
        __builtin_trap();

    uint32_t c = __atomic_add_fetch(&counter, 1, __ATOMIC_ACQ_REL);
    touch_bulk();
    init_calls();
    uint32_t irqs = __atomic_load_n(&irq_count, __ATOMIC_ACQUIRE);
    bsp_halt_init((uint64_t)(uintptr_t)dispatch, (uint64_t)(uintptr_t)bsp_stack_top, c, irqs);
}

void c_bsp_dispatch(void) {
#ifdef TEST_INITRD_GPA
    const uint64_t last_page = (TEST_INITRD_LEN - 1) & ~UINT64_C(4095);
    map_archive_page(TEST_INITRD_GPA);
    map_archive_page(TEST_INITRD_GPA + last_page);
    const volatile unsigned char *archive = (const volatile unsigned char *)TEST_INITRD_GPA;
    if (archive[0] != 3 || archive[TEST_INITRD_LEN - 1] != 7 ||
        archive[TEST_INITRD_LEN] || archive[last_page + 4095])
        __builtin_trap();
#endif
    unsigned cap = (unsigned)meta(0x58);
    if (cap > 8)
        cap = 8;
    const unsigned i = calls++;
    const unsigned slot = h2g_slot++;
    if (i >= cap)
        __builtin_trap();

    volatile struct desc *h2g = (volatile struct desc *)(arena() + ring_stride(0x40));
    if (!(__atomic_load_n(&h2g[slot].flags, __ATOMIC_ACQUIRE) & 0x8000) ||
        h2g[slot].len != step_len)
        __builtin_trap();

    uint64_t pool = arena() + align_up(start_offset() + 128 * meta(0x70), 4096);
    const volatile unsigned char *in = (const volatile unsigned char *)
        (pool + meta(0x48) * 4096 + slot * meta(0x68));
    const uint32_t cid = *(const volatile uint32_t *)(in + 4);
    if (cid != i + 1)
        __builtin_trap();

    unsigned is_step = 1, is_spin = 1, is_idle = 1, is_gang = 1;
    for (unsigned j = 0; j < step_len; ++j) {
        if (j >= 4 && j < 8)
            continue;
        is_step &= in[j] == step_request[j];
        is_spin &= in[j] == spin_request[j];
        is_idle &= in[j] == idle_request[j];
        is_gang &= in[j] == gang_request[j];
    }
    if (!(is_step || is_spin || is_idle || is_gang))
        __builtin_trap();

    unsigned n = (unsigned)meta(0x70);
    if (is_step) {
        uint32_t target_irqs = __atomic_load_n(&irq_count, __ATOMIC_ACQUIRE) + 1;
        io_out(111, (33u << 16) | 1u);
        while (__atomic_load_n(&irq_count, __ATOMIC_ACQUIRE) != target_irqs)
            cpu_relax();
        echo(0);
    } else if (is_idle) {
        echo(0);
    } else if (is_gang) {
        __atomic_store_n(&fanout_completed, 0, __ATOMIC_RELEASE);
        __atomic_add_fetch(&fanout_target, 1, __ATOMIC_ACQ_REL);
        volatile uint64_t *bsp_ctl = ipi_ctl_ptr(0);
        bsp_ctl[0] = (UINT64_C(1) << n) - 2;
        io_out(111, (0xf3u << 16) | 0xffffu);
        echo(0);
        while (__atomic_load_n(&fanout_completed, __ATOMIC_ACQUIRE) != n - 1)
            cpu_relax();
    } else if (is_spin) {
        __atomic_store_n(&ap_spin_forever, 1, __ATOMIC_RELEASE);
        volatile uint64_t *bsp_ctl = ipi_ctl_ptr(0);
        bsp_ctl[0] = (UINT64_C(1) << n) - 2;
        io_out(111, (0xf3u << 16) | 0xffffu);
        echo(0);
        for (;;)
            cpu_relax();
    }

    unsigned result_slot = g2h_slot[0]++;
    volatile struct desc *q = (volatile struct desc *)arena() + result_slot;
    volatile unsigned char *out = (volatile unsigned char *)pool;
    const unsigned char *tmpl = (i & 1) ? reply2 : reply;
    for (unsigned j = 0; j < reply_len; ++j)
        out[j] = tmpl[j];
    *(volatile uint32_t *)(out + 4) = cid;
    q->addr = pool;
    q->len = reply_len;
    q->id = result_slot;
    __atomic_store_n(&q->flags, 0x80, __ATOMIC_RELEASE);
    bsp_halt_call();
}
#endif
