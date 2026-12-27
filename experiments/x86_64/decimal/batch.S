/* Benchmark adapter. SysV: (dst, const uint64_t *src, size_t count).
 * Caller reserves count*21 bytes without overflow. No source aliasing.
 * Returns bytes written including one tab per integer. */
.intel_syntax noprefix
.text
.p2align 5
.global fb_tabbed
.type fb_tabbed,@function
fb_tabbed:
    push rbx
    push r12
    push r13
    push r14
    push r15  /* align the stack before calling fb_u64 */
    mov rbx, rdi
    mov r12, rdi
    mov r13, rsi
    lea r14, [rsi + rdx*8]
    cmp r13, r14
    je .Ldone
.p2align 4
.Lnext:
    mov rdi, r12
    mov rsi, [r13]
    add r13, 8
    cmp rsi, 10
    jb .Lsingle
    call fb_u64
    mov byte ptr [r12 + rax], 9
    lea r12, [r12 + rax + 1]
    cmp r13, r14
    jne .Lnext
    jmp .Ldone
.Lsingle:
    /* Little-endian pair: ASCII decimal digit followed by a tab. */
    lea eax, [rsi + 0x0930]
    mov word ptr [r12], ax
    add r12, 2
    cmp r13, r14
    jne .Lnext
.Ldone:
    mov rax, r12
    sub rax, rbx
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
.size fb_tabbed, .-fb_tabbed
.section .note.GNU-stack,"",@progbits
