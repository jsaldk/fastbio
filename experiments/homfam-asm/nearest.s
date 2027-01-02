# Linux x86-64, GNU as. Fixed upper triangle, arbitrary active masks.
.intel_syntax noprefix
.equ NMAX, 100000
.equ K, 16

.section .rodata
maxfloat: .quad 0x7fefffffffffffff
.section .bss
.balign 64
header: .skip 16
mask:   .skip NMAX
output: .skip NMAX * 16
.ifndef UNCACHED
cache:  .skip NMAX * K * 16
.endif

.section .text
.global _start
_start:
    lea rsi, [rip + header]
    mov edx, 16
    call read_all
    mov r12, [rip + header]       # n
    lea rax, [r12 - 1]
    cmp rax, NMAX - 1
    ja fail
    mov rdx, [rip + header + 8]
    dec rdx
    cmp rdx, 999999
    ja fail

    imul rax, r12
    lea rbx, [rax * 4]            # n*(n-1)*4 bytes, all 64-bit
    test rbx, rbx
    jz single
    mov eax, 9                    # mmap, private anonymous read/write
    xor edi, edi
    mov rsi, rbx
    mov edx, 3
    mov r10d, 0x22
    mov r8, -1
    xor r9d, r9d
    syscall
    test rax, rax
    js fail
    mov r14, rax                  # sole matrix copy
    mov rsi, rax
    mov rdx, rbx
    call read_all
single:
    xor ebp, ebp
.ifndef UNCACHED
    cmp qword ptr [rip + header + 8], 1
    setne bpl                     # avoid building cache for a single mask
.endif
round:
    lea rsi, [rip + mask]
    mov rdx, r12
    call read_all
    xor r13d, r13d                # i
validate:
    cmp byte ptr [mask + r13], 1
    ja fail
    inc r13
    cmp r13, r12
    jb validate
    xor r13d, r13d
    lea rbx, [rip + output]
.ifndef UNCACHED
    lea r15, [rip + cache]
.endif
row:
    movsd xmm0, [rip + maxfloat]
    xor r11d, r11d                # (best index, best distance) starts (0, MAX)
.ifndef UNCACHED
    cmp ebp, 1
    je init_cache
.endif
    cmp byte ptr [mask + r13], 0
    je emit
.ifndef UNCACHED
    test ebp, ebp
    jz scan
    # The cache contains the first K entries of the exact stable ordering
    # across ALL neighbors, including rows initially marked inactive.
    xor ecx, ecx
probe:
    mov rax, [r15 + rcx]
    cmp byte ptr [mask + rax], 0
    je advance
    mov r11, rax
    movsd xmm0, [r15 + rcx + 8]
    jmp emit
advance:
    add ecx, 16
    cmp ecx, 16*K
    jb probe
    jmp scan                       # all K inactive, rescan without caching
init_cache:
    movapd xmm2, xmm0
    xor ecx, ecx
fill:
    mov qword ptr [r15 + rcx], 0
    movsd [r15 + rcx + 8], xmm0
    add ecx, 16
    cmp ecx, 16*K
    jb fill
.endif

    # Compare as ordered strict less. Equality retains earlier traversal.
    # An unordered comparison (NaN) must never be treated as a minimum.
.macro consider
    movsd xmm1, [r9]
.ifndef UNCACHED
    cmp ebp, 1
    jne best\@
    ucomisd xmm2, xmm1
    jbe best\@
    mov ecx, 16*(K-1)
shift\@:
    test ecx, ecx
    jz install\@
    movsd xmm3, [r15 + rcx - 8]
    ucomisd xmm3, xmm1
    jbe install\@
    movdqu xmm4, [r15 + rcx - 16]
    movdqu [r15 + rcx], xmm4
    sub ecx, 16
    jmp shift\@
install\@:
    mov [r15 + rcx], r8
    movsd [r15 + rcx + 8], xmm1
    movsd xmm2, [r15 + 16*K - 8]
best\@:
.endif
    cmp byte ptr [mask + r8], 0
    je skip\@
    ucomisd xmm0, xmm1
    jbe skip\@
    movapd xmm0, xmm1
    mov r11, r8
skip\@:
.endm

scan:
    # Contiguous forward span i+1..n. Its triangle offset is
    # i*(2*n-i-1)/2 entries, even if the span is empty.
    lea r8, [r13 + 1]
    lea r9, [r12 + r12]
    sub r9, r8
    imul r9, r13
    lea r9, [r14 + r9 * 4]
    cmp r8, r12
    jae lower
forward:
    consider
    inc r8
    add r9, 8
    cmp r8, r12
    jb forward
lower:
    test r13, r13
    jz completed
    # Earlier rows 0..i. Offset(j+1,i) - offset(j,i) = n-j-2.
    lea r9, [r14 + r13*8 - 8]
    xor r8d, r8d
backward:
    consider
    lea rax, [r12 - 2]
    sub rax, r8
    lea r9, [r9 + rax*8]
    inc r8
    cmp r8, r13
    jb backward
completed:
    cmp byte ptr [mask + r13], 0
    jne emit
    xor r11d, r11d
    movsd xmm0, [rip + maxfloat]
emit:
    mov [rbx], r11
    movsd [rbx + 8], xmm0
    add rbx, 16
.ifndef UNCACHED
    add r15, 16*K
.endif
    inc r13
    cmp r13, r12
    jb row

    lea rsi, [rip + output]
    mov rdx, rbx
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
.ifndef UNCACHED
    test ebp, ebp
    jz next
    mov ebp, 2
.endif
next:
    dec qword ptr [rip + header + 8]
    jnz round
    # Require EOF after the final mask, like the Blood reader.
check_end:
    xor eax, eax
    xor edi, edi
    lea rsi, [rip + mask]
    mov edx, 1
    syscall
    cmp rax, -4
    je check_end
    test rax, rax
    jnz fail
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
