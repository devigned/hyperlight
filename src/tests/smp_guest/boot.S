/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright 2026 The Hyperlight Authors. */

.section .note.hyperlight-features,"a",@note
.balign 4
.long 11, 16, 2
.asciz "Hyperlight"
.balign 4
#ifdef SNAPSHOT_QUEUE_ABI
.quad 3
#else
.quad 1
#endif
.long 8, 0

.text
.global _start
_start:
    lea bsp_stack_top(%rip), %rsp
    lea bsp_tables(%rip), %rdi
    call setup_tables
    cmp $4096, %esi
    jne bad_boot
#ifdef PRE_AP_BOUNDARY
#ifdef CHECK_FPU_RESET
    sub $8, %rsp
    movl $0x077f, (%rsp)
    fldcw (%rsp)
    movl $0x3f80, (%rsp)
    ldmxcsr (%rsp)
    add $8, %rsp
#endif
#ifdef NONCANONICAL_LAPIC
    mov $0xfee00320, %eax
    movl $0x100f1, (%rax)
#endif
    call init_calls
    lea dispatch(%rip), %rax
    outl %eax, $108
#endif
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
    lock incl counter(%rip)
    call touch_bulk
    call init_calls
    mov counter(%rip), %ebx
    mov irq_count(%rip), %ecx
    lea dispatch(%rip), %rax
    outl %eax, $108

dispatch:
#ifdef SNAPSHOT_QUEUE_ABI
.global _hyperlight_bsp_dispatch
_hyperlight_bsp_dispatch:
#ifdef FIXED_ARCHIVE_REPLAY
    mov $71, %eax
    syscall
    cmp $71, %eax
    jne bad_boot
#endif
#ifdef CHECK_FPU_RESET
    cmpq $0, -0x1020
    je 4f
    sub $8, %rsp
    fnstcw (%rsp)
    cmpw $0x037f, (%rsp)
    jne bad_boot
    stmxcsr (%rsp)
    cmpl $0x1f80, (%rsp)
    jne bad_boot
    add $8, %rsp
4:
#endif
    xor %edi, %edi
    call refresh_queues
#endif
#ifdef START_AP_ON_RESUME
    cmpq $0, -0x1020
    je 3f
    cmpl $40, counter(%rip)
    jne 3f
    mov $1, %edi
    call start_ap
    call wait_ap_generation
3:
#endif
#ifndef PRE_AP_BOUNDARY
#ifdef HOLD_TEST_ISR
    cmpq $1, -0x1020
    jne 2f
    movl $1, hold_isr(%rip)
2:
#endif
    mov irq_count(%rip), %r12d
    inc %r12d
    mov $0xf10001, %eax
    outl %eax, $111
1:  pause
    cmp %r12d, irq_count(%rip)
    jne 1b
#ifdef SNAPSHOT_QUEUE_ABI
    call wait_ap_generation
#endif
#endif
    call step_call
    xor %eax, %eax
    outl %eax, $108

ap_entry:
#ifdef DISTINCT_AP_ROOT
    push %rdi
    push %rsi
    mov %cr3, %rsi
    mov -0x1010, %rax
    movabs $0xffffffeffffff000, %rdx
    lea (%rax,%rdx), %rdi
    add %rdx, %rsi
    mov $512, %ecx
    rep movsq
    lea (%rax,%rdx), %rsi
    mov $512, %ecx
    rep movsq
    add $4096, %rax
    addq $8192, -0x1010
    mov %rax, %cr3
    pop %rsi
    pop %rdi
#endif
    mov %rdi, %r12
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
    lock incl (%rsi)
    mov %gs:0, %ebx
#ifdef DISTINCT_AP_ROOT
    swapgs
#endif
    mov %r12d, %edi
    call echo
#ifdef START_AP_ON_RESUME
    mov %r12d, %edi
    call acknowledge_ap_start
#endif
    mov %r12d, %edi
    call start_block
    mov -0x1070, %rdx
    shl $6, %rdx
    movq $1000000, 16(%rax,%rdx)
    xor %eax, %eax
    outl %eax, $112

.global _hyperlight_ap_resume
_hyperlight_ap_resume:
    mov %cr3, %rax
    mov %rax, %cr3
#ifdef DISTINCT_AP_ROOT
    mov -0x1010, %rcx
    sub $4096, %rcx
    cmp %rcx, %rax
    jne bad_boot
    swapgs
    cmpl $0x4b475342, %gs:4
    jne bad_boot
    swapgs
#endif
#ifdef SNAPSHOT_QUEUE_ABI
    push %rdi
    sub $8, %rsp
    call refresh_queues
    add $8, %rsp
    pop %rdi
#endif
    call start_block
    mov -0x1070, %rdx
    shl $6, %rdx
    cmpq $0, 16(%rax,%rdx)
    je 1f
    movq $0, 16(%rax,%rdx)
    lock incl deadlines(%rip)
1:
    sti
    nop
    mov irq_count(%rip), %ecx
    xor %eax, %eax
    outl %eax, $112
    jmp _hyperlight_ap_resume

bad_boot:
    ud2

/* Tests may link a strong definition that writes image pages. */
.weak touch_bulk
touch_bulk:
    ret

/* RDI points to a per-CPU GDT, TSS and IDT. RSI holds the boot argument. */
setup_tables:
    movabs $0x00af9b000000ffff, %rax
    mov %rax, 8(%rdi)
#ifdef TEST_CPL0_SYSCALL
    movabs $0x00cf93000000ffff, %rax
    mov %rax, 16(%rdi)
#define TSS_SLOT 24
#else
#define TSS_SLOT 16
#endif
    lea 64(%rdi), %rax
    movw $103, TSS_SLOT(%rdi)
    mov %ax, TSS_SLOT+2(%rdi)
    shr $16, %rax
    mov %al, TSS_SLOT+4(%rdi)
    movb $0x89, TSS_SLOT+5(%rdi)
    mov %ah, TSS_SLOT+7(%rdi)
    shr $16, %rax
    mov %eax, TSS_SLOT+8(%rdi)
    movw $104, 166(%rdi)
    sub $16, %rsp
    movw $(TSS_SLOT+15), (%rsp)
    mov %rdi, 2(%rsp)
    lgdt (%rsp)
    mov $TSS_SLOT, %eax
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
#ifdef TEST_CPL0_SYSCALL
    mov %cr4, %rax
    bts $16, %rax
    mov %rax, %cr4
    rdtscp
    mov %ecx, %edi
    shl $8, %ecx
    lea syscall_slots(%rip), %rax
    add %rcx, %rax
    lea 256(%rax), %rdx
    mov %rdx, (%rax)
    mov %edi, 8(%rax)
    swapgs
    wrgsbase %rax
    swapgs
#ifdef FIXED_ARCHIVE_REPLAY
    /* FSGSBASE is needed only to initialize this CPU's kernel GS base. */
    mov %cr4, %rax
    btr $16, %rax
    mov %rax, %cr4
#endif
    mov $37, %eax
    std
    syscall
    lea 37(%rdi), %edx
    cmp %edx, %eax
    jne bad_boot
#endif
    ret

#ifdef TEST_CPL0_SYSCALL
.global _hyperlight_cpl0_syscall_v1
.type _hyperlight_cpl0_syscall_v1,@function
_hyperlight_cpl0_syscall_v1:
    mov %rsp, %r10
    swapgs
    mov %gs:0, %rsp
    pushfq
    pop %rdx
    test $0x400, %edx
    jnz bad_boot
    mov %cs, %dx
    cmp $8, %dx
    jne bad_boot
    mov %ss, %dx
    cmp $16, %dx
    jne bad_boot
    add %gs:8, %eax
    swapgs
    mov %r10, %rsp
    jmp *%rcx
.size _hyperlight_cpl0_syscall_v1, .-_hyperlight_cpl0_syscall_v1
.pushsection .bss
.balign 16
syscall_slots: .skip 8 * 256
.popsection
#endif

on_ipi:
#ifdef HOLD_TEST_ISR
    cmpl $0, hold_isr(%rip)
    je 2f
    and $-16, %rsp
    mov $1, %edi
    call echo
1:  pause
    jmp 1b
2:
#endif
    lock incl irq_count(%rip)
    push %rax
    mov $0xfee000b0, %eax
    movl $0, (%rax)
    pop %rax
    iretq

.data
.balign 4
counter: .long 40
#ifdef DISTINCT_AP_ROOT
    .long 0x4b475342
#endif
irq_count: .long 0
deadlines: .long 0
#ifdef HOLD_TEST_ISR
hold_isr: .long 0
#endif
.bss
.balign 16
stacks: .skip 7 * 4096
.skip 4096
bsp_stack_top:
#ifdef SNAPSHOT_QUEUE_ABI
.global _hyperlight_bsp_stack_top
_hyperlight_bsp_stack_top:
.irp cpu,1,2,3,4,5,6,7
.global _hyperlight_ap\cpu\()_stack_top
.set _hyperlight_ap\cpu\()_stack_top, stacks + 4096 * \cpu
.endr
#endif
.balign 64
bsp_tables: .skip 4352
ap_tables: .skip 8 * 4352
.section .rodata
.global request, request_len, reply, reply_len
request: .incbin "request.bin"
request_end:
.balign 4
request_len: .long request_end - request
reply: .incbin "reply.bin"
reply_end:
.balign 4
reply_len: .long reply_end - reply
.global step_request, step_len, spin_request, reply2
step_request: .incbin "step.bin"
step_end:
.balign 4
step_len: .long step_end - step_request
spin_request: .incbin "spin.bin"
reply2: .incbin "reply2.bin"
.section .note.GNU-stack,"",@progbits
