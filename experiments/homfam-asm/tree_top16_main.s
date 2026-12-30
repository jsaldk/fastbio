# Standalone test/benchmark driver for upgma.s matching PR #101 tree.s protocol.
# Accepts optional argv[1] = thread count (default 1); reads <Q n + upper triangle from stdin,
# writes (n-1) <QQdd records to stdout. Verified byte-exact by verify_tree.py and run_tree.py!
.include "defs.inc"

.section .rodata
.balign 8
lim_10: .double 10.0

.section .bss
.balign 64
t_hdr:  .skip 8

COLD_SECTION
.global mafft_main

mafft_main:
    push rbp
    push rbx
    push r12
    push r13
    push r14
    push r15

    # Read 8-byte leaf count from stdin
    lea rsi, [rip + t_hdr]
    mov edx, 8
    call t_read_all
    mov r12, [rip + t_hdr]
    lea rax, [r12 - 2]
    cmp rax, 99998
    ja t_fail
    mov [rip + g_nseq], r12

    # Allocate strict upper triangle
    lea rbx, [r12 - 1]
    imul rbx, r12
    shl rbx, 2
    mov [rip + g_dist_bytes], rbx
    mov rdi, rbx
    call sys_mmap_anon
    mov [rip + g_dist_ptr], rax

    mov rsi, rax
    mov rdx, rbx
    call t_read_all

    # Require EOF
.Lt_eof:
    xor eax, eax
    xor edi, edi
    lea rsi, [rip + t_hdr]
    mov edx, 1
    syscall
    cmp rax, -4
    je .Lt_eof
    test rax, rax
    jnz t_fail

    # Validate finite values in [0, 10] (matching tree.s contract)
    mov r13, [rip + g_dist_ptr]
    mov rcx, rbx
    shr rcx, 3
    xorpd xmm4, xmm4
    movsd xmm5, [rip + lim_10]
    xor edx, edx
.Lt_val:
    cmp rdx, rcx
    jae .Lt_val_ok
    movsd xmm0, [r13 + rdx*8]
    ucomisd xmm0, xmm4
    jb t_fail
    ucomisd xmm0, xmm5
    ja t_fail
    inc rdx
    jmp .Lt_val
.Lt_val_ok:

    # Build biased row pointers
    lea rdi, [r12 * 8]
    call sys_mmap_anon
    mov [rip + g_row_off], rax
    mov rdx, r13
    sub rdx, 8
    xor ecx, ecx
.Lt_rows:
    mov [rax + rcx*8], rdx
    lea rsi, [r12 - 2]
    sub rsi, rcx
    lea rdx, [rdx + rsi*8]
    inc rcx
    cmp rcx, r12
    jb .Lt_rows

    call pool_init
    call upgma_build_tree
    call pool_destroy

    # Emit (n-1) <QQdd records to stdout
    lea r13, [r12 - 1]
    mov rdi, r13
    shl rdi, 5
    call sys_mmap_anon
    mov r14, rax
    mov r8, [rip + g_step_im]
    mov r9, [rip + g_step_jm]
    mov r10, [rip + g_step_len0]
    mov r11, [rip + g_step_len1]
    xor ecx, ecx
.Lt_pack:
    cmp rcx, r13
    jae .Lt_write
    mov rdx, rcx
    shl rdx, 5
    mov eax, dword ptr [r8 + rcx*4]
    mov [r14 + rdx], rax
    mov eax, dword ptr [r9 + rcx*4]
    mov [r14 + rdx + 8], rax
    mov rax, [r10 + rcx*8]
    mov [r14 + rdx + 16], rax
    mov rax, [r11 + rcx*8]
    mov [r14 + rdx + 24], rax
    inc rcx
    jmp .Lt_pack

.Lt_write:
    mov edi, 1
    mov rsi, r14
    mov rdx, r13
    shl rdx, 5
    call sys_write_all

    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret

t_read_all:
    xor eax, eax
    xor edi, edi
    syscall
    cmp rax, -4
    je t_read_all
    test rax, rax
    jle t_fail
    add rsi, rax
    sub rdx, rax
    jne t_read_all
    ret

t_fail:
    mov edi, 2
    mov eax, SYS_exit_group
    syscall
    ud2

.section .note.GNU-stack,"",@progbits
