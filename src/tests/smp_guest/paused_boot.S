/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright 2026 The Hyperlight Authors. */

.section .note.hyperlight-features,"a",@note
.balign 4
.long 11, 16, 2
.asciz "Hyperlight"
.balign 4
.quad 5
.long 8, 0

.text
.global _start
_start:
    lea bsp_stack_top(%rip), %rsp
    lea bsp_tables(%rip), %rdi
    call setup_tables
    cmp $4096, %esi
    jne bad_guest

    mov $1, %edi
    call guest_start_block
    mov %rax, %rsi
    lea ap_entry(%rip), %rax
    mov %rax, 0(%rsi)
    lea _hyperlight_ap_resume(%rip), %rax
    mov %rax, 8(%rsi)
    lea ap1_stack_top(%rip), %rax
    mov %rax, 16(%rsi)
    lea ap_arg_box(%rip), %rax
    mov %rax, 24(%rsi)
    mov %rax, 32(%rsi)
    mov $1, %eax
    outl %eax, $110

1:  pause
    mov ap_booted(%rip), %eax
    cmp $1, %eax
    jne 1b

    call boot_init_guest
    lea dispatch(%rip), %rax
    outl %eax, $108

.global dispatch
dispatch:
    call handle_bsp_step
    xor %eax, %eax
    outl %eax, $108

ap_entry:
    mov %rdi, %r12
    mov %rsi, %r13
    cmp $1, %r12
    jne bad_guest
    mov (%r13), %rax
    movabs $0xdecafbadcafef00d, %rdx
    cmp %rdx, %rax
    jne bad_guest
    rdtscp
    cmp $1, %ecx
    jne bad_guest
    lea ap1_tables(%rip), %rdi
    call setup_tables
    mov $1, %edi
    call clear_ap_deadline
    lock incl ap_booted(%rip)
    xor %eax, %eax
    outl %eax, $112
    jmp _hyperlight_ap_resume

.global _hyperlight_ap_resume
_hyperlight_ap_resume:
    cli
    cmp $1, %rdi
    jne bad_guest
    mov (%rsi), %rax
    movabs $0xdecafbadcafef00d, %rdx
    cmp %rdx, %rax
    jne bad_guest
    rdtscp
    cmp $1, %ecx
    jne bad_guest
    mov %cr3, %rax
    mov %rax, %cr3
    sti
    nop
    nop
    cli
    sub $8, %rsp
    call handle_ap_wake
    mov $1, %edi
    call clear_ap_deadline
    add $8, %rsp
    xor %eax, %eax
    outl %eax, $112
    jmp _hyperlight_ap_resume

bad_guest:
    ud2

setup_tables:
    movabs $0x00af9b000000ffff, %rax
    mov %rax, 8(%rdi)
    movabs $0x00cf93000000ffff, %rax
    mov %rax, 16(%rdi)
    lea 64(%rdi), %rax
    movw $103, 24(%rdi)
    mov %ax, 26(%rdi)
    shr $16, %rax
    mov %al, 28(%rdi)
    movb $0x89, 29(%rdi)
    mov %ah, 31(%rdi)
    shr $16, %rax
    mov %eax, 32(%rdi)
    movw $104, 166(%rdi)
    sub $16, %rsp
    movw $39, (%rsp)
    mov %rdi, 2(%rsp)
    lgdt (%rsp)
    mov $24, %eax
    ltr %ax
    lea 256(%rdi), %rdi
    lea on_ipi_f1(%rip), %rax
    mov %ax, 0xf10(%rdi)
    movw $8, 0xf12(%rdi)
    movb $0x8e, 0xf15(%rdi)
    shr $16, %rax
    mov %ax, 0xf16(%rdi)
    shr $16, %rax
    mov %eax, 0xf18(%rdi)
    lea on_ipi_f3(%rip), %rax
    mov %ax, 0xf30(%rdi)
    movw $8, 0xf32(%rdi)
    movb $0x8e, 0xf35(%rdi)
    shr $16, %rax
    mov %ax, 0xf36(%rdi)
    shr $16, %rax
    mov %eax, 0xf38(%rdi)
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

on_ipi_f1:
    lock incl irq_f1(%rip)
    push %rax
    mov $0xfee000b0, %eax
    movl $0, (%rax)
    pop %rax
    iretq

on_ipi_f3:
    lock incl irq_f3(%rip)
    push %rax
    mov $0xfee000b0, %eax
    movl $0, (%rax)
    pop %rax
    iretq

.data
.balign 8
.global ap_arg_box
ap_arg_box: .quad 0xdecafbadcafef00d
.global ap_booted, irq_f1, irq_f3
ap_booted: .long 0
irq_f1: .long 0
irq_f3: .long 0

.bss
.balign 16
ap1_stack: .skip 8192
ap1_stack_top:
bsp_stack: .skip 8192
bsp_stack_top:
.balign 64
bsp_tables: .skip 4352
ap1_tables: .skip 4352

.section .rodata
.global echo_req_tmpl, echo_req_len, echo_resp_tmpl, echo_resp_len
echo_req_tmpl: .incbin "echo_req.bin"
echo_req_end:
.balign 4
echo_req_len: .long echo_req_end - echo_req_tmpl
echo_resp_tmpl: .incbin "echo_resp.bin"
echo_resp_end:
.balign 4
echo_resp_len: .long echo_resp_end - echo_resp_tmpl
.global step_req_tmpl, step_req_len, step_resp_tmpl, step_resp_len
step_req_tmpl: .incbin "step_req.bin"
step_req_end:
.balign 4
step_req_len: .long step_req_end - step_req_tmpl
step_resp_tmpl: .incbin "step_resp.bin"
step_resp_end:
.balign 4
step_resp_len: .long step_resp_end - step_resp_tmpl
.section .note.GNU-stack,"",@progbits
