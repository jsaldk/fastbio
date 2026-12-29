# MAFFT mixed-linkage guide tree. Linux x86-64 SSE2, no FMA or runtime.
# Registers r12 n, r13 retained index, r14 retired index, r15 output cursor.
.intel_syntax noprefix
.equ NMAX, 100000

.section .rodata
.balign 8
half:   .double 0.5
alpha:  .double 0.9
beta:   .double 0.05
limit:  .double 10.0
absent: .double 999.9

.section .bss
.balign 64
count:    .skip 8
endptr:   .skip 8
rows:     .skip 8*NMAX
nearest:  .skip 8*NMAX
distance: .skip 8*NMAX
height:   .skip 8*NMAX
next:     .skip 8*NMAX
prev:     .skip 8*NMAX
steps:    .skip 32*(NMAX-1)

.section .text
.global _start
_start:
    lea rsi, [rip + count]
    mov edx, 8
    call read_all
    mov r12, [rip + count]
    lea rax, [r12 - 2]
    cmp rax, NMAX - 2
    ja fail
    lea rbx, [r12 - 1]
    lea r15, [rip + steps]
    mov rax, rbx
    shl rax, 5
    add rax, r15
    mov [rip + endptr], rax

    imul rbx, r12
    shl rbx, 2                     # upper triangle, one writable copy
    mov eax, 9
    xor edi, edi
    mov rsi, rbx
    mov edx, 3
    mov r10d, 0x22
    mov r8, -1
    xor r9d, r9d
    syscall
    test rax, rax
    js fail
    mov rbp, rax
    mov rsi, rax
    mov rdx, rbx
    call read_all
eof:
    xor eax, eax
    xor edi, edi
    lea rsi, [rip + count]
    mov edx, 1
    syscall
    cmp rax, -4
    je eof
    test rax, rax
    jnz fail

    # Biased pointers: d(i,j) = rows[i][j] when i < j.
    sub rbp, 8
    xor ebx, ebx
    movsd xmm3, [rip + absent]
init:
    mov [rows + rbx*8], rbp
    movsd [distance + rbx*8], xmm3
    lea rax, [rbx - 1]
    mov [prev + rbx*8], rax
    lea rax, [rbx + 1]
    mov [next + rbx*8], rax
    lea rcx, [r12 - 2]
    sub rcx, rbx
    lea rbp, [rbp + rcx*8]
    inc rbx
    cmp rbx, r12
    jb init

    # Visit each distance exactly once. Earlier rows contribute the
    # backward minimum for i. A tied forward minimum has higher priority.
    xorpd xmm4, xmm4
    movsd xmm5, [rip + limit]
    xor ebx, ebx
init_row:
    mov rbp, [rows + rbx*8]
    lea rcx, [rbx + 1]
    movapd xmm0, xmm3
init_col:
    movsd xmm1, [rbp + rcx*8]
    ucomisd xmm1, xmm4
    jb fail                         # negative or unordered
    ucomisd xmm1, xmm5
    ja fail
    ucomisd xmm0, xmm1
    jbe check_back
    movapd xmm0, xmm1
    mov rdx, rcx
check_back:
    movsd xmm2, [distance + rcx*8]
    ucomisd xmm2, xmm1
    jbe advance
    movsd [distance + rcx*8], xmm1
    mov [nearest + rcx*8], rbx
advance:
    inc rcx
    cmp rcx, r12
    jb init_col
    ucomisd xmm0, [distance + rbx*8]
    ja keep_back
    movsd [distance + rbx*8], xmm0
    mov [nearest + rbx*8], rdx
keep_back:
    inc rbx
    lea rax, [rbx + 1]
    cmp rax, r12
    jb init_row

merge:
    # First strict minimum, excluding the last live representative.
    movsd xmm0, [rip + absent]
    xor ebx, ebx
choose:
    mov rax, [next + rbx*8]
    cmp rax, r12
    je chosen
    movsd xmm1, [distance + rbx*8]
    ucomisd xmm0, xmm1
    jbe choose_next
    movapd xmm0, xmm1
    mov r13, rbx
choose_next:
    mov rbx, rax
    jmp choose
chosen:
    mov r14, [nearest + r13*8]
    cmp r13, r14
    jb ordered
    xchg r13, r14
ordered:
    mulsd xmm0, [rip + half]
    movapd xmm1, xmm0
    movapd xmm2, xmm0
    subsd xmm1, [height + r13*8]
    subsd xmm2, [height + r14*8]
    movsd [height + r13*8], xmm0
    mov [r15], r13
    mov [r15 + 8], r14
    movsd [r15 + 16], xmm1
    movsd [r15 + 24], xmm2
    add r15, 32
    cmp r15, [rip + endptr]
    je write_steps

    # Remove jm from traversal immediately. Its distances remain readable.
    mov rax, [prev + r14*8]
    mov rcx, [next + r14*8]
    mov [next + rax*8], rcx
    cmp rcx, r12
    je removed
    mov [prev + rcx*8], rax
removed:
    mov rbp, [rows + r13*8]
    mov rsi, [rows + r14*8]
    movsd xmm3, [rip + absent]
    xor ebx, ebx
update:
    cmp rbx, r13
    je updated
    mov rax, [rows + rbx*8]
    lea rdx, [rbp + rbx*8]
    lea rcx, [rax + r13*8]
    cmovb rdx, rcx
    lea rcx, [rsi + rbx*8]
    lea rax, [rax + r14*8]
    cmp rbx, r14
    cmovb rcx, rax
    movsd xmm0, [rdx]
    movsd xmm1, [rcx]
    movapd xmm2, xmm0
    addsd xmm2, xmm1
    mulsd xmm2, [rip + beta]
    minsd xmm0, xmm1
    mulsd xmm0, [rip + alpha]
    addsd xmm0, xmm2
    movsd [rdx], xmm0

    ucomisd xmm3, xmm0
    jbe existing
    movapd xmm3, xmm0
    mov [nearest + r13*8], rbx
existing:
    movsd xmm1, [distance + rbx*8]
    ucomisd xmm1, xmm0
    ja improve
    cmp [nearest + rbx*8], r14
    jne revalidate
    mov [nearest + rbx*8], r13
revalidate:
    cmp [nearest + rbx*8], r13
    jne updated
    ucomisd xmm0, xmm1
    jbe updated
    # Only d(i,im) changes in row i. All other surviving values are
    # final already, so a stale cache can be repaired here immediately.
    call rescan
    jmp updated
improve:
    movsd [distance + rbx*8], xmm0
    mov [nearest + rbx*8], r13
updated:
    mov rbx, [next + rbx*8]
    cmp rbx, r12
    jb update
    movsd [distance + r13*8], xmm3
    jmp merge

rescan:
    movsd xmm6, [rip + absent]
    mov rcx, [rows + rbx*8]
    mov r8, [next + rbx*8]
forward:
    cmp r8, r12
    je earlier
    movsd xmm7, [rcx + r8*8]
    ucomisd xmm6, xmm7
    jbe fnext
    movapd xmm6, xmm7
    mov r9, r8
fnext:
    mov r8, [next + r8*8]
    jmp forward
earlier:
    xor r8d, r8d
backward:
    cmp r8, rbx
    je rescanned
    mov rax, [rows + r8*8]
    movsd xmm7, [rax + rbx*8]
    ucomisd xmm6, xmm7
    jbe bnext
    movapd xmm6, xmm7
    mov r9, r8
bnext:
    mov r8, [next + r8*8]
    jmp backward
rescanned:
    movsd [distance + rbx*8], xmm6
    mov [nearest + rbx*8], r9
    ret

write_steps:
    lea rsi, [rip + steps]
    mov rdx, r15
    sub rdx, rsi
write_more:
    mov eax, 1
    mov edi, 1
    syscall
    cmp rax, -4
    je write_more
    test rax, rax
    jle fail
    add rsi, rax
    sub rdx, rax
    jne write_more
    xor edi, edi
    jmp exit

read_all:
    xor eax, eax
    xor edi, edi
    syscall
    cmp rax, -4
    je read_all
    test rax, rax
    jle fail
    add rsi, rax
    sub rdx, rax
    jne read_all
    ret
fail:
    mov edi, 2
exit:
    mov eax, 60
    syscall
.section .note.GNU-stack,"",@progbits
