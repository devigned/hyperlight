/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright 2026 The Hyperlight Authors. */

.section .note.hyperlight-features,"a",%note
.balign 4
.long 11, 16, 2
.asciz "Hyperlight"
.balign 4
.quad 1
.long 8, 0

.text
.global _start
_start:
    adrp x9, bsp_stack_top
    add x9, x9, :lo12:bsp_stack_top
    mov sp, x9
    adrp x10, el1_vectors
    add x10, x10, :lo12:el1_vectors
    msr vbar_el1, x10
    isb
    bl c_bsp_start
    hvc #1

.global ap_entry
ap_entry:
    adrp x10, el1_vectors
    add x10, x10, :lo12:el1_vectors
    msr vbar_el1, x10
    isb
    bl c_ap_entry
    hvc #2

.global _hyperlight_ap_resume
_hyperlight_ap_resume:
    adrp x10, el1_vectors
    add x10, x10, :lo12:el1_vectors
    msr vbar_el1, x10
    isb
    bl c_ap_resume
    hvc #3

.global dispatch
dispatch:
    adrp x10, el1_vectors
    add x10, x10, :lo12:el1_vectors
    msr vbar_el1, x10
    isb
    bl c_bsp_dispatch
    hvc #4

/* x0 = dispatch entry, x1 = dispatch sp, x2 = counter, x3 = irq_count */
.global bsp_halt_init
bsp_halt_init:
    mov sp, x1
    mov x19, x2
    mov x20, x3
    movz x9, #0xe360
    movk x9, #0xffff, lsl #16
    movk x9, #0xffff, lsl #32
    str w0, [x9]
    hvc #5

.global bsp_halt_call
bsp_halt_call:
    mov x0, #0
    movz x9, #0xe360
    movk x9, #0xffff, lsl #16
    movk x9, #0xffff, lsl #32
    str w0, [x9]
    hvc #6

/* Tests may link a strong definition that writes image pages. */
.weak touch_bulk
touch_bulk:
    ret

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
    b on_sync_el1h
    .balign 128
    b on_ipi
    .balign 128
    hvc #0x16
    .balign 128
    hvc #0x17
    .balign 128
    hvc #0x18
    .balign 128
    hvc #0x19
    .balign 128
    hvc #0x1a
    .balign 128
    hvc #0x1b
    .balign 128
    hvc #0x1c
    .balign 128
    hvc #0x1d
    .balign 128
    hvc #0x1e
    .balign 128
    hvc #0x1f

on_sync_el1h:
    mrs x21, esr_el1
    mrs x22, far_el1
    mrs x23, elr_el1
    hvc #0x200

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
.balign 16
.global stacks, bsp_stack_top
stacks:
    .skip 8 * 4096
    .skip 4096
bsp_stack_top:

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
.global step_request, step_len, spin_request, idle_request, gang_request, reply2
step_request: .incbin "step.bin"
step_end:
.balign 4
step_len: .long step_end - step_request
spin_request: .incbin "spin.bin"
idle_request: .incbin "idle.bin"
gang_request: .incbin "gang.bin"
reply2: .incbin "reply2.bin"
