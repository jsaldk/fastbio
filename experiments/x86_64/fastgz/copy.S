# Standalone companion. No runtime, compression or libc.
.equ BLOCK, 1048576
.bss
.balign 64
buffer: .skip BLOCK
written: .skip 8
.text
.globl _start
.type _start,@function
_start:
.Lnext:
    xor %edi, %edi
    lea buffer(%rip), %rsi
    mov $BLOCK, %edx
    lea written(%rip), %rcx
    call x64_fill_block
    test %eax, %eax
    jne .Lfailed
    mov written(%rip), %rdx
    test %rdx, %rdx
    jz .Lsuccess
    lea buffer(%rip), %rsi
.Lwrite:
    mov $1, %edi
    mov $1, %eax
    syscall
    cmp $-4, %rax
    je .Lwrite
    test %rax, %rax
    jle .Lfailed
    add %rax, %rsi
    sub %rax, %rdx
    jne .Lwrite
    jmp .Lnext
.Lsuccess:
    xor %edi, %edi
    jmp .Lexit
.Lfailed:
    mov $1, %edi
.Lexit:
    mov $60, %eax
    syscall
.size _start, .-_start
.section .note.GNU-stack,"",@progbits
