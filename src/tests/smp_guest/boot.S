/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright 2026 The Hyperlight Authors. */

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
    lock incl counter(%rip)
    call touch_bulk
    call init_calls
    mov counter(%rip), %ebx
    mov irq_count(%rip), %ecx
    lea dispatch(%rip), %rax
    outl %eax, $108

dispatch:
    mov irq_count(%rip), %r12d
    inc %r12d
    mov $0xf10001, %eax
    outl %eax, $111
1:  pause
    cmp %r12d, irq_count(%rip)
    jne 1b
    call step_call
    xor %eax, %eax
    outl %eax, $108

ap_entry:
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
    mov %cr3, %rax
    mov %rax, %cr3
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
    cli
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
    lock incl irq_count(%rip)
    push %rax
    mov $0xfee000b0, %eax
    movl $0, (%rax)
    pop %rax
    iretq

.data
.balign 4
counter: .long 40
irq_count: .long 0
deadlines: .long 0
.bss
.balign 16
stacks: .skip 7 * 4096
.skip 4096
bsp_stack_top:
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
