# Linux x86-64 System V. Inputs use residue codes 0..20.
# No calls, no heap, no TLS. The caller owns all buffers.
.intel_syntax noprefix
.text

# int mmsf_diag_single_asm(const int8_t *profile, const uint8_t *target, int len)
# Profile rows have exactly 21 bytes. Never read a partial final row as a vector.
.macro MMS_ONE off, row
    movzx r8d, BYTE PTR [rsi + \off]
    movsx r8d, BYTE PTR [rdi + r8 + \row]
    add ecx, r8d
    cmovs ecx, r9d
    cmp ecx, eax
    cmovg eax, ecx
.endm

.p2align 5
.globl mmsf_diag_single_asm
.type mmsf_diag_single_asm, @function
mmsf_diag_single_asm:
    xor eax, eax
    xor ecx, ecx
    xor r9d, r9d
    test edx, edx
    jle .Lsingle_done
    cmp edx, 4
    jb .Lsingle_tail
.p2align 4
.Lsingle_four:
    MMS_ONE 0, 0
    MMS_ONE 1, 21
    MMS_ONE 2, 42
    MMS_ONE 3, 63
    add rsi, 4
    add rdi, 84
    sub edx, 4
    cmp edx, 4
    jae .Lsingle_four
    test edx, edx
    jz .Lsingle_done
.Lsingle_tail:
    MMS_ONE 0, 0
    inc rsi
    add rdi, 21
    dec edx
    jnz .Lsingle_tail
.Lsingle_done:
    ret
.size mmsf_diag_single_asm, .-mmsf_diag_single_asm

# Score a column of eight targets against one 21-byte profile row.
# Two overlapping tables [0,15] and [5,20] avoid any padding requirement.
# The best score is capped at 255 on output. Once a lane saturates at
# +32767 its maximum has already exceeded that cap, so it remains exact.
.macro MMS_COLUMN src, shift, row
    vpsrldq xmm4, \src, \shift
    vmovdqu xmm5, XMMWORD PTR [rdi + \row]
    vmovdqu xmm6, XMMWORD PTR [rdi + \row + 5]
    vpsubb xmm7, xmm4, xmm12
    vpshufb xmm5, xmm5, xmm4
    vpshufb xmm6, xmm6, xmm7
    vpcmpgtb xmm4, xmm4, xmm11
    vpblendvb xmm5, xmm5, xmm6, xmm4
    vpmovsxbw xmm5, xmm5
    vpaddsw xmm15, xmm15, xmm5
    vpmaxsw xmm15, xmm15, xmm13
    vpmaxsw xmm14, xmm14, xmm15
.endm

# void mmsf_diag_batch8_asm(const int8_t *profile, const uint8_t **targets,
#                           const int32_t *lengths, uint8_t *out)
# AVX2. Each length is nonnegative. Zero-length pointers may be null.
.p2align 5
.globl mmsf_diag_batch8_asm
.type mmsf_diag_batch8_asm, @function
mmsf_diag_batch8_asm:
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp, 32
    # Vectorize only whole blocks common to all eight lanes.
    vmovdqu xmm0, XMMWORD PTR [rdx]
    vpminud xmm0, xmm0, XMMWORD PTR [rdx + 16]
    vpshufd xmm1, xmm0, 0x4e
    vpminud xmm0, xmm0, xmm1
    vpshufd xmm1, xmm0, 0xb1
    vpminud xmm0, xmm0, xmm1
    vmovd ebx, xmm0
    vpxor xmm13, xmm13, xmm13
    vpxor xmm14, xmm14, xmm14
    vpxor xmm15, xmm15, xmm15
    xor eax, eax
    and ebx, -8
    jz .Lbatch_tail
    vpbroadcastb xmm11, BYTE PTR [rip + .Llimit]
    vpbroadcastb xmm12, BYTE PTR [rip + .Loffset]
    mov r8, [rsi]
    mov r9, [rsi + 8]
    mov r10, [rsi + 16]
    mov r11, [rsi + 24]
    mov r12, [rsi + 32]
    mov r13, [rsi + 40]
    mov r14, [rsi + 48]
    mov r15, [rsi + 56]
.p2align 5
.Lbatch_block:
    # Transpose eight 8-byte rows into four pairs of columns.
    vmovq xmm0, QWORD PTR [r8 + rax]
    vmovq xmm1, QWORD PTR [r9 + rax]
    vmovq xmm2, QWORD PTR [r10 + rax]
    vmovq xmm3, QWORD PTR [r11 + rax]
    vmovq xmm4, QWORD PTR [r12 + rax]
    vmovq xmm5, QWORD PTR [r13 + rax]
    vmovq xmm6, QWORD PTR [r14 + rax]
    vmovq xmm7, QWORD PTR [r15 + rax]
    vpunpcklbw xmm0, xmm0, xmm1
    vpunpcklbw xmm2, xmm2, xmm3
    vpunpcklbw xmm4, xmm4, xmm5
    vpunpcklbw xmm6, xmm6, xmm7
    vpunpcklwd xmm1, xmm0, xmm2
    vpunpckhwd xmm3, xmm0, xmm2
    vpunpcklwd xmm5, xmm4, xmm6
    vpunpckhwd xmm7, xmm4, xmm6
    vpunpckldq xmm0, xmm1, xmm5
    vpunpckhdq xmm1, xmm1, xmm5
    vpunpckldq xmm2, xmm3, xmm7
    vpunpckhdq xmm3, xmm3, xmm7
    MMS_COLUMN xmm0, 0,   0
    MMS_COLUMN xmm0, 8,  21
    MMS_COLUMN xmm1, 0,  42
    MMS_COLUMN xmm1, 8,  63
    MMS_COLUMN xmm2, 0,  84
    MMS_COLUMN xmm2, 8, 105
    MMS_COLUMN xmm3, 0, 126
    MMS_COLUMN xmm3, 8, 147
    add rdi, 168
    add eax, 8
    cmp eax, ebx
    jb .Lbatch_block
.Lbatch_tail:
    vmovdqu XMMWORD PTR [rsp], xmm15
    vmovdqu XMMWORD PTR [rsp + 16], xmm14
    vzeroupper
    xor ebx, ebx
    xor r15d, r15d
.Lbatch_lane:
    movzx r13d, WORD PTR [rsp + rbx*2 + 16]
    cmp r13d, 255
    jae .Lbatch_cap
    mov r10d, [rdx + rbx*4]
    cmp eax, r10d
    jae .Lbatch_write
    mov r8, [rsi + rbx*8]
    mov r9d, eax
    mov r11, rdi
    movzx r12d, WORD PTR [rsp + rbx*2]
.Lbatch_next:
    movzx r14d, BYTE PTR [r8 + r9]
    movsx r14d, BYTE PTR [r11 + r14]
    add r12d, r14d
    cmovs r12d, r15d
    cmp r12d, r13d
    cmovg r13d, r12d
    cmp r13d, 255
    jae .Lbatch_cap
    add r11, 21
    inc r9d
    cmp r9d, r10d
    jb .Lbatch_next
    jmp .Lbatch_write
.Lbatch_cap:
    mov r13d, 255
.Lbatch_write:
    mov BYTE PTR [rcx + rbx], r13b
    inc ebx
    cmp ebx, 8
    jb .Lbatch_lane
    add rsp, 32
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
.size mmsf_diag_batch8_asm, .-mmsf_diag_batch8_asm

# int mmsf_reverse_asm(const uint8_t *a, const uint8_t *b, size_t n,
#                      const int16_t *sub, size_t start_len[2])
# Scan one physical diagonal. The caller expands wrapped 16-bit offsets.
# A zero total resets the start. Ties keep the first maximum.
.p2align 5
.globl mmsf_reverse_asm
.type mmsf_reverse_asm, @function
mmsf_reverse_asm:
    push rbx
    push r12
    xor eax, eax
    xor r9d, r9d
    xor r10d, r10d
    xor r11d, r11d
    mov [r8], rax
    mov [r8 + 8], rax
    test rdx, rdx
    jz .Lreverse_done
.p2align 4
.Lreverse_cell:
    movzx ebx, BYTE PTR [rdi + r9]
    movzx r12d, BYTE PTR [rsi + r9]
    cmp ebx, 20
    ja .Lreverse_bad
    cmp r12d, 20
    ja .Lreverse_bad
    imul ebx, ebx, 21
    add ebx, r12d
    movsx ebx, WORD PTR [rcx + rbx*2]
    inc r9
    add r10d, ebx
    jle .Lreverse_reset
    cmp r10d, eax
    jle .Lreverse_next
    mov eax, r10d
    mov [r8], r11
    mov rbx, r9
    sub rbx, r11
    mov [r8 + 8], rbx
.Lreverse_next:
    cmp r9, rdx
    jb .Lreverse_cell
.Lreverse_done:
    pop r12
    pop rbx
    ret
.Lreverse_reset:
    xor r10d, r10d
    mov r11, r9
    jmp .Lreverse_next
.Lreverse_bad:
    mov eax, -1
    jmp .Lreverse_done
.size mmsf_reverse_asm, .-mmsf_reverse_asm

.section .rodata
.Llimit: .byte 15
.Loffset: .byte 5
.section .note.GNU-stack,"",@progbits
