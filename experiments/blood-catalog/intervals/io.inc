# Linux x86-64, GNU as. The caller defines FACTOR and jumps to .open
# with the input pathname in rdi. Keep stdout untouched until validated.
.intel_syntax noprefix
.macro argument index, value
    .pushsection .rodata
1:  .asciz "\value"
2:  .popsection
    mov rsi, [rsp + 8 + 8*\index]
    lea rdi, [rip+1b]
    mov ecx, 2b-1b
    repe cmpsb
    jne .usage
.endm
.text
.open:
    mov eax, 2                    # open, O_RDONLY | O_NONBLOCK
    mov esi, 2048
    xor edx, edx
    syscall
    test rax, rax
    js .bad
    mov r8, rax
    sub rsp, 160
    mov edi, eax
    mov rsi, rsp
    mov eax, 5                    # fstat
    syscall
    test rax, rax
    js .bad
    mov eax, [rsp+24]
    and eax, 0xf000
    cmp eax, 0x8000
    jne .bad
    mov rbx, [rsp+48]
    test rbx, rbx
    jz .ok
    cmp rbx, 2147483647
    ja .bad
    mov eax, 9                    # mmap input private, read-only
    xor edi, edi
    mov rsi, rbx
    mov edx, 1
    mov r10d, 2
    xor r9d, r9d
    syscall
    test rax, rax
    js .bad
    mov r12, rax
    lea r13, [rax+rbx]            # one past mapped bytes
    mov edi, r8d
    mov eax, 3                    # close
    syscall
    mov eax, 9                    # anonymous staging area
    xor edi, edi
    imul rsi, rbx, FACTOR
    inc rsi
    mov edx, 3
    mov r10d, 34
    mov r8, -1
    xor r9d, r9d
    syscall
    test rax, rax
    js .bad
    mov r14, rax                  # output base
    mov r15, rax                  # output cursor
    jmp .parse

.publish:
    mov rsi, r14
    mov rdx, r15
    sub rdx, r14
    jz .ok
.write:
    mov eax, 1
    mov edi, 1
    syscall
    cmp rax, -4
    je .write
    test rax, rax
    jle .bad
    add rsi, rax
    sub rdx, rax
    jnz .write
.ok:
    xor edi, edi
    jmp .exit
.usage:
    mov edi, 2
    jmp .exit
.bad:
    mov edi, 1
.exit:
    mov eax, 60
    syscall
.section .note.GNU-stack,"",@progbits

.text
.globl _start
_start:
    cld
