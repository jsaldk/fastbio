# GNU as --64. SysV (profile[21*n], n, bias:u8, target[m], m, scratch[n+1]).
# Requires AVX2, AVX-512F/BW and OS support for saved ZMM state.
# No padding, code 0..20, zero for either empty dimension, -1 for bad code.
# FUSED=0 uses one row per iteration. POLL=0 disables early saturation.
.intel_syntax noprefix
.text
.ifndef FUSED
    .equ FUSED, 1
.endif
.ifndef POLL
    .equ POLL, 1
.endif

.macro ROW ptr, off
    movzx \ptr, byte ptr [rcx+\off]
    cmp \ptr, 20
    ja .Lbad
    imul \ptr, rsi
    add \ptr, rdi
.endm

# Save the maximum *before* subtracting bias. Saturating subtraction
# is monotone, so one final scalar subtraction suffices for the max.
.macro UPDATE v, best
    vpmaxub \best, \best, \v
    vpsubusb \v, \v, zmm1
.endm

.macro MERGE
    vpmaxub zmm20, zmm20, zmm21
    vpmaxub zmm22, zmm22, zmm23
    vpmaxub zmm20, zmm20, zmm22
.endm

.macro CAP mask
.if POLL
    test cl, \mask
    jnz .Lskip\@
    MERGE
    vpcmpeqb k0, zmm20, zmm25
    kortestq k0, k0
    jnz .Lvalidate
.Lskip\@:
.endif
.endm

# At the start H[i] = previous column at query position i. Shift 4
# bytes (one dword across the whole ZMM) once per four target symbols.
# Lane i then visits i-3, i-2, i-1, i. A zero-masked add handles each
# missing predecessor, suppressing the corresponding memory access.
.macro FOUR v, prev, j, count
    .if \j == \count-1
        # The last 1..3 diagonals may exit before the 4th row. The
        # top three bits of the final mask select these extra lanes.
        # They contribute to the maximum, never to the next H column.
        test eax, eax
        jz .Lno_spill\@
        valignd zmm24, zmm0, \v, 15
        kshiftrq k1, k7, 61
        kshiftrq k2, k7, 62
        kshiftrq k3, k7, 63
        vpaddusb zmm24{k1}{z}, zmm24, zmmword ptr [r10+64*\count-3]
        UPDATE zmm24, zmm20
        vpaddusb zmm24{k2}{z}, zmm24, zmmword ptr [rdx+64*\count-2]
        UPDATE zmm24, zmm21
        vpaddusb zmm24{k3}{z}, zmm24, zmmword ptr [r11+64*\count-1]
        vpmaxub zmm22, zmm22, zmm24
        LEFT_MASKS
.Lno_spill\@:
    .endif
    valignd \v, \v, \prev, 15
    .if \j == 0
        vpaddusb \v{k1}{z}, \v, zmmword ptr [r10-3]
        UPDATE \v, zmm20
        vpaddusb \v{k2}{z}, \v, zmmword ptr [rdx-2]
        UPDATE \v, zmm21
        vpaddusb \v{k3}{z}, \v, zmmword ptr [r11-1]
        UPDATE \v, zmm22
        vpaddusb \v, \v, zmmword ptr [r9]
    .elseif \j == \count-1
        vpaddusb \v{k4}{z}, \v, zmmword ptr [r10+64*\j-3]
        UPDATE \v, zmm20
        vpaddusb \v{k5}{z}, \v, zmmword ptr [rdx+64*\j-2]
        UPDATE \v, zmm21
        vpaddusb \v{k6}{z}, \v, zmmword ptr [r11+64*\j-1]
        UPDATE \v, zmm22
        vpaddusb \v{k7}{z}, \v, zmmword ptr [r9+64*\j]
    .else
        vpaddusb \v, \v, zmmword ptr [r10+64*\j-3]
        UPDATE \v, zmm20
        vpaddusb \v, \v, zmmword ptr [rdx+64*\j-2]
        UPDATE \v, zmm21
        vpaddusb \v, \v, zmmword ptr [r11+64*\j-1]
        UPDATE \v, zmm22
        vpaddusb \v, \v, zmmword ptr [r9+64*\j]
    .endif
    UPDATE \v, zmm23
.endm

# One ordinary column for short queries and final 1..3 target residues.
.macro ONE v, prev, j, count
    valignq zmm24, \v, \prev, 6
    vpalignr \v, \v, zmm24, 15
    .if \j == \count-1
        vpaddusb \v{k7}{z}, \v, zmmword ptr [r10+64*\j]
    .else
        vpaddusb \v, \v, zmmword ptr [r10+64*\j]
    .endif
    .if \j % 2 == 0
        UPDATE \v, zmm20
    .else
        UPDATE \v, zmm21
    .endif
.endm

# Walk from high to low positions to keep all predecessors live.
.macro WALK op, count
    .if \count > 15
        \op zmm17, zmm16, 15, \count
    .endif
    .if \count > 14
        \op zmm16, zmm15, 14, \count
    .endif
    .if \count > 13
        \op zmm15, zmm14, 13, \count
    .endif
    .if \count > 12
        \op zmm14, zmm13, 12, \count
    .endif
    .if \count > 11
        \op zmm13, zmm12, 11, \count
    .endif
    .if \count > 10
        \op zmm12, zmm11, 10, \count
    .endif
    .if \count > 9
        \op zmm11, zmm10, 9, \count
    .endif
    .if \count > 8
        \op zmm10, zmm9, 8, \count
    .endif
    .if \count > 7
        \op zmm9, zmm8, 7, \count
    .endif
    .if \count > 6
        \op zmm8, zmm7, 6, \count
    .endif
    .if \count > 5
        \op zmm7, zmm6, 5, \count
    .endif
    .if \count > 4
        \op zmm6, zmm5, 4, \count
    .endif
    .if \count > 3
        \op zmm5, zmm4, 3, \count
    .endif
    .if \count > 2
        \op zmm4, zmm3, 2, \count
    .endif
    .if \count > 1
        \op zmm3, zmm2, 1, \count
    .endif
    .if \count > 0
        \op zmm2, zmm0, 0, \count
    .endif
.endm

.macro LEFT_MASKS
    kmovq k1, qword ptr [rip+.Lleft3]
    kmovq k2, qword ptr [rip+.Lleft2]
    kmovq k3, qword ptr [rip+.Lleft1]
.endm

.macro WIDTH count
.p2align 5
.Lwidth\count:
    .if FUSED && (\count > 1)
        lea r10, [rcx+4]
        cmp r10, r8
        ja .Lsuffix\count
        ROW r10, 0
        ROW rdx, 1
        ROW r11, 2
        ROW r9, 3
        WALK FOUR, \count
        add rcx, 4
        CAP 28
        cmp rcx, r8
        jb .Lwidth\count
        jmp .Lreduce
    .endif
.Lsuffix\count:
    ROW r10, 0
    WALK ONE, \count
    inc rcx
    .if (FUSED == 0) || (\count == 1)
        CAP 31
    .endif
    cmp rcx, r8
    jb .Lsuffix\count
    jmp .Lreduce
.endm

.p2align 5
.globl fs_asm_score
.type fs_asm_score, @function
fs_asm_score:
    xor eax, eax
    test rsi, rsi
    jz .Lempty
    test r8, r8
    jz .Lempty
    add r8, rcx
    vpxord zmm0, zmm0, zmm0
    vpbroadcastb zmm1, edx
    vpxord zmm20, zmm20, zmm20
    vpxord zmm21, zmm21, zmm21
    vpxord zmm22, zmm22, zmm22
    vpxord zmm23, zmm23, zmm23
.if POLL
    vpternlogd zmm25, zmm25, zmm25, 255
.endif
    cmp rsi, 1024
    ja .Llong
    # k7 = low 1 + ((n-1) % 64) bits. For row j of a group the
    # right boundary is shifted by (3-j), saturating at 64 bits.
    mov r10, rcx
    mov ecx, esi
    neg ecx
    mov rax, -1
    shr rax, cl
    mov rcx, r10
    kmovq k7, rax
.if FUSED
    lea r10, [rax+rax+1]
    kmovq k6, r10
    lea r10, [r10+r10+1]
    kmovq k5, r10
    lea r10, [r10+r10+1]
    kmovq k4, r10
    shr rax, 61
    LEFT_MASKS
.endif
    vpxord zmm2, zmm2, zmm2
    cmp rsi, 64
    jbe .Lwidth1
    vpxord zmm3, zmm3, zmm3
    cmp rsi, 128
    jbe .Lwidth2
    vpxord zmm4, zmm4, zmm4
    cmp rsi, 192
    jbe .Lwidth3
    vpxord zmm5, zmm5, zmm5
    cmp rsi, 256
    jbe .Lwidth4
    vpxord zmm6, zmm6, zmm6
    cmp rsi, 320
    jbe .Lwidth5
    vpxord zmm7, zmm7, zmm7
    cmp rsi, 384
    jbe .Lwidth6
    vpxord zmm8, zmm8, zmm8
    cmp rsi, 448
    jbe .Lwidth7
    vpxord zmm9, zmm9, zmm9
    cmp rsi, 512
    jbe .Lwidth8
    vpxord zmm10, zmm10, zmm10
    cmp rsi, 576
    jbe .Lwidth9
    vpxord zmm11, zmm11, zmm11
    cmp rsi, 640
    jbe .Lwidth10
    vpxord zmm12, zmm12, zmm12
    cmp rsi, 704
    jbe .Lwidth11
    vpxord zmm13, zmm13, zmm13
    cmp rsi, 768
    jbe .Lwidth12
    vpxord zmm14, zmm14, zmm14
    cmp rsi, 832
    jbe .Lwidth13
    vpxord zmm15, zmm15, zmm15
    cmp rsi, 896
    jbe .Lwidth14
    vpxord zmm16, zmm16, zmm16
    cmp rsi, 960
    jbe .Lwidth15
    vpxord zmm17, zmm17, zmm17
    cmp rsi, 1024
    jbe .Lwidth16

.irp w, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16
    WIDTH \w
.endr

# Longer queries use exactly n+1 scratch bytes. At each row, load the
# overlapping head first and store it last. No read can see a new value.
.Llong:
    mov r10, rdi
    mov r11, rcx
    mov rdi, r9
    lea rcx, [rsi+1]
    rep stosb
    mov rdi, r10
    mov rcx, r11
.p2align 5
.Lrow:
    ROW r10, 0
    vmovdqu8 zmm2, zmmword ptr [r9]
    vpaddusb zmm2, zmm2, zmmword ptr [r10]
    UPDATE zmm2, zmm20
    lea r11, [rsi-64]
.p2align 5
.Lstripe:
    vmovdqu8 zmm3, zmmword ptr [r9+r11]
    vpaddusb zmm3, zmm3, zmmword ptr [r10+r11]
    UPDATE zmm3, zmm21
    vmovdqu8 zmmword ptr [r9+r11+1], zmm3
    sub r11, 64
    jg .Lstripe
    vmovdqu8 zmmword ptr [r9+1], zmm2
    inc rcx
    CAP 31
    cmp rcx, r8
    jb .Lrow
.Lreduce:
    MERGE
    vmovdqa64 zmm2, zmm20
    vextracti64x4 ymm3, zmm20, 1
    vpmaxub ymm2, ymm2, ymm3
    vextracti128 xmm3, ymm2, 1
    vpmaxub xmm2, xmm2, xmm3
.irp sh, 8, 4, 2, 1
    vpsrldq xmm3, xmm2, \sh
    vpmaxub xmm2, xmm2, xmm3
.endr
    vpextrb eax, xmm2, 0
    vpextrb edx, xmm1, 0
    sub eax, edx
    mov edx, 0
    cmovb eax, edx
.Lexit:
    vzeroupper
.Lempty:
    ret

.if POLL
# A saturated prefix fixes the score, but not the validity of the target.
.Lvalidate:
    mov eax, 20
    vpbroadcastb zmm24, eax
.Lblocks:
    lea r10, [rcx+64]
    cmp r10, r8
    ja .Lbytes
    vpcmpub k0, zmm24, zmmword ptr [rcx], 1
    kortestq k0, k0
    jnz .Lbad
    add rcx, 64
    jmp .Lblocks
.Lbytes:
    cmp rcx, r8
    jae .Lreduce
    cmp byte ptr [rcx], 20
    ja .Lbad
    inc rcx
    jmp .Lbytes
.endif
.Lbad:
    mov eax, -1
    jmp .Lexit
.size fs_asm_score, .-fs_asm_score

.section .rodata
.balign 8
.Lleft3: .quad -8
.Lleft2: .quad -4
.Lleft1: .quad -2
.section .note.GNU-stack,"",@progbits
