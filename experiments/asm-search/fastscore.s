# GNU as --64 --defsym KNOB=0..4, System V x86-64, AVX2.
# Same six arguments as fs_asm_score in tools/foldseek-fast/asm/ungapped.S.
# The qlen+1 work bytes are disposable scratch. No padding on any input.
.intel_syntax noprefix
.text

.ifndef KNOB
    .equ KNOB, 0
.endif
.if KNOB < 0 || KNOB > 4
    .error "KNOB must be 0..4"
.endif
.if KNOB == 2
    .equ TILES, 4
.elseif KNOB == 4
    .equ TILES, 8
.else
    .equ TILES, 10
.endif
.if KNOB == 0
    .equ FUSE, 1
.elseif KNOB < 3
    .equ FUSE, 2
.else
    .equ FUSE, 4
.endif
.equ SAT, (KNOB == 1) || (KNOB == 4)

# Poll at 16-row intervals. The absolute ceiling is 255-bias. Still
# validate every remaining target symbol before reporting the result.
.macro CHECK_CAP
    vpmaxub ymm0, ymm0, ymm15
    vpcmpeqb ymm12, ymm12, ymm12
    vpsubusb ymm12, ymm12, ymm1
    vpcmpeqb ymm12, ymm12, ymm0
    vpmovmskb eax, ymm12
    test eax, eax
    jnz .Lcap
.endm

# Registers hold H, the DP column for the previous target residue.
# H[0..31] is always in ymm2. Right-justify the remaining vectors so
# no load ever touches padding. At most one overlapping vector occurs.
# The first lane of a vector takes its predecessor from the prior one.
.macro SLIDE dst, prior, disp, best
    vperm2i128 ymm12, \prior, \dst, 0x21
    vpalignr \dst, \dst, ymm12, 15
    vpaddusb \dst, \dst, YMMWORD PTR [r10+r11+\disp]
    vpsubusb \dst, \dst, ymm1
    vpmaxub \best, \best, \dst
.endm

.macro REG count
.if \count <= TILES
    .p2align 4
.Lreg\count:
    movzx r10d, BYTE PTR [rcx]
    cmp r10d, 20
    ja .Lbad
    imul r10, rsi
    add r10, rdi
    .if \count >= 10
        SLIDE ymm11, ymm10, 256, ymm15
    .endif
    .if \count >= 9
        SLIDE ymm10, ymm9, 224, ymm0
    .endif
    .if \count >= 8
        SLIDE ymm9, ymm8, 192, ymm15
    .endif
    .if \count >= 7
        SLIDE ymm8, ymm7, 160, ymm0
    .endif
    .if \count >= 6
        SLIDE ymm7, ymm6, 128, ymm15
    .endif
    .if \count >= 5
        SLIDE ymm6, ymm5, 96, ymm0
    .endif
    .if \count >= 4
        SLIDE ymm5, ymm4, 64, ymm15
    .endif
    .if \count >= 3
        SLIDE ymm4, ymm3, 32, ymm0
    .endif
    .if \count >= 2
        # The second vector starts at x = 1 + ((qlen-1) % 32).
        # Replicate H[x-1] into the spill lane before the byte shift.
        vpermd ymm12, ymm13, ymm2
        vpshufb ymm12, ymm12, ymm14
        SLIDE ymm3, ymm12, 0, ymm15
    .endif
    vperm2i128 ymm12, ymm2, ymm2, 0x08
    vpalignr ymm2, ymm2, ymm12, 15
    vpaddusb ymm2, ymm2, YMMWORD PTR [r10]
    vpsubusb ymm2, ymm2, ymm1
    vpmaxub ymm0, ymm0, ymm2
    inc rcx
    .if SAT
        test cl, 15
        jnz .Lskip\count
        CHECK_CAP
.Lskip\count:
    .endif
    cmp rcx, r8
    jb .Lreg\count
    jmp .Lreduce
.endif
.endm

# Large queries. One tile follows 32 independent diagonals across
# FUSE target residues. The maximum includes *all* intermediate rows.
.macro DIAGONALS v, back, best
    vmovdqu \v, YMMWORD PTR [r9+r11-\back]
    vpaddusb \v, \v, YMMWORD PTR [r10+r11-\back]
    vpsubusb \v, \v, ymm1
    vpmaxub \best, \best, \v
    .if FUSE >= 2
        vpaddusb \v, \v, YMMWORD PTR [rdx+r11+1-\back]
        vpsubusb \v, \v, ymm1
        vpmaxub \best, \best, \v
    .endif
    .if FUSE == 4
        vpaddusb \v, \v, YMMWORD PTR [r12+r11+2-\back]
        vpsubusb \v, \v, ymm1
        vpmaxub \best, \best, \v
        vpaddusb \v, \v, YMMWORD PTR [r13+r11+3-\back]
        vpsubusb \v, \v, ymm1
        vpmaxub \best, \best, \v
    .endif
.endm

.macro STORE_TILE v, back, best
    DIAGONALS \v, \back, \best
    vmovdqu YMMWORD PTR [r9+r11+FUSE-\back], \v
.endm

.macro LOAD_ROW reg, off
    movzx \reg, BYTE PTR [rcx+\off]
    cmp \reg, 20
    ja .Lbad
    imul \reg, rsi
    add \reg, rdi
.endm

# A diagonal can enter or leave the valid range partway through the tile.
# The left 16 cells are exact (zero fill). At the right boundary, only
# the last FUSE-1 cells can be missed by the interior scan. These are
# exact in the shifted vector. Its other cells are lower bounds because
# the recurrence is monotone and missing predecessors are zeroed.
.macro EDGES row, shift, right
    .if \shift
        vpslldq xmm11, xmm11, 1
    .endif
    vpaddusb xmm11, xmm11, XMMWORD PTR [\row]
    vpsubusb xmm11, xmm11, xmm1
    vpmaxub ymm0, ymm0, ymm11
    .if \right
        .if \shift
            vpslldq xmm12, xmm12, 1
        .endif
        vpaddusb xmm12, xmm12, XMMWORD PTR [\row+rsi-16]
        vpsubusb xmm12, xmm12, xmm1
        vpmaxub ymm15, ymm15, ymm12
    .endif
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
    push r12
    push r13
    add r8, rcx
    vmovd xmm1, edx
    vpbroadcastb ymm1, xmm1
    vpxor ymm0, ymm0, ymm0
    vpxor ymm15, ymm15, ymm15
    cmp rsi, TILES*32
    ja .Llarge
    cmp rsi, 16
    jb .Ltiny

    vpxor ymm2, ymm2, ymm2
    vpxor ymm3, ymm3, ymm3
    cmp rsi, 32
    jb .Lsmall
    je .Lreg1
    lea r11, [rsi-1]
    and r11d, 31
    mov eax, r11d
    and eax, 3
    vmovd xmm14, eax
    vpbroadcastb ymm14, xmm14
    mov eax, r11d
    shr eax, 2
    vmovd xmm13, eax
    vpbroadcastd ymm13, xmm13
    inc r11
    cmp rsi, 64
    jbe .Lreg2
.irp seg, 3, 4, 5, 6, 7, 8, 9, 10
    .if \seg <= TILES
        .if \seg == 3
            vpxor ymm4, ymm4, ymm4
        .elseif \seg == 4
            vpxor ymm5, ymm5, ymm5
        .elseif \seg == 5
            vpxor ymm6, ymm6, ymm6
        .elseif \seg == 6
            vpxor ymm7, ymm7, ymm7
        .elseif \seg == 7
            vpxor ymm8, ymm8, ymm8
        .elseif \seg == 8
            vpxor ymm9, ymm9, ymm9
        .elseif \seg == 9
            vpxor ymm10, ymm10, ymm10
        .else
            vpxor ymm11, ymm11, ymm11
        .endif
        cmp rsi, \seg*32
        jbe .Lreg\seg
    .endif
.endr

.irp cnt, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10
    REG \cnt
.endr

.Lsmall:
    cmp rsi, 16
    je .L16
    lea r11, [rsi-16]
    lea eax, [r11-1]
    vmovd xmm13, eax
    vpbroadcastb xmm13, xmm13
.p2align 4
.L17:
    LOAD_ROW r10, 0
    vpshufb xmm12, xmm2, xmm13
    vpalignr xmm3, xmm3, xmm12, 15
    vpaddusb xmm3, xmm3, XMMWORD PTR [r10+r11]
    vpsubusb xmm3, xmm3, xmm1
    vpmaxub xmm15, xmm15, xmm3
    vpslldq xmm2, xmm2, 1
    vpaddusb xmm2, xmm2, XMMWORD PTR [r10]
    vpsubusb xmm2, xmm2, xmm1
    vpmaxub xmm0, xmm0, xmm2
    inc rcx
    cmp rcx, r8
    jb .L17
    jmp .Lreduce
.p2align 4
.L16:
    LOAD_ROW r10, 0
    vpslldq xmm2, xmm2, 1
    vpaddusb xmm2, xmm2, XMMWORD PTR [r10]
    vpsubusb xmm2, xmm2, xmm1
    vpmaxub xmm0, xmm0, xmm2
    inc rcx
    cmp rcx, r8
    jb .L16
    jmp .Lreduce

.Ltiny:
    # Each row has fewer than sixteen bytes. For the last rows, shift a
    # 16-byte load ending at the *end of the whole matrix*. Even 21x1
    # has room. Invalid lanes are zeroed before contributing to the max.
    imul r11, rsi, 21
    lea r11, [rdi+r11-16]
    vmovd xmm14, esi
    vpbroadcastb xmm14, xmm14
    vpcmpgtb xmm14, xmm14, XMMWORD PTR [rip+.Lindex]
    vpxor xmm2, xmm2, xmm2
.p2align 4
.Ltiny_row:
    LOAD_ROW r10, 0
    cmp r10, r11
    ja .Ltiny_last
    vmovdqu xmm6, XMMWORD PTR [r10]
.Ltiny_step:
    vpslldq xmm2, xmm2, 1
    vpaddusb xmm2, xmm2, xmm6
    vpsubusb xmm2, xmm2, xmm1
    vpand xmm2, xmm2, xmm14
    vpmaxub xmm0, xmm0, xmm2
    inc rcx
    cmp rcx, r8
    jb .Ltiny_row
    jmp .Lreduce
.Ltiny_last:
    sub r10, r11
    vmovd xmm5, r10d
    vpbroadcastb xmm5, xmm5
    vpaddb xmm5, xmm5, XMMWORD PTR [rip+.Lindex]
    vmovdqu xmm6, XMMWORD PTR [r11]
    vpshufb xmm6, xmm6, xmm5
    jmp .Ltiny_step

.Llarge:
    mov r10, rdi
    mov r11, rcx
    mov rdi, r9
    lea rcx, [rsi+1]
    rep stosb
    mov rdi, r10
    mov rcx, r11
    vpxor ymm7, ymm7, ymm7
    vpxor ymm8, ymm8, ymm8
    vpxor ymm9, ymm9, ymm9
    vpxor ymm10, ymm10, ymm10
.p2align 4
.Lgroup:
.if FUSE > 1
    lea r11, [rcx+FUSE]
    cmp r11, r8
    ja .Lremainder
.endif
    LOAD_ROW r10, 0
.if FUSE > 1
    LOAD_ROW rdx, 1
    vmovdqu xmm11, XMMWORD PTR [r9]
    vmovdqu xmm12, XMMWORD PTR [r9+rsi-16]
    EDGES r10, 0, 1
    .if FUSE == 4
        LOAD_ROW r12, 2
        LOAD_ROW r13, 3
        EDGES rdx, 1, 1
        EDGES r12, 1, 1
        EDGES r13, 1, 0
    .else
        EDGES rdx, 1, 0
    .endif
.endif
    # Defer the overlapping head store until all reads of the old
    # column are complete. Descending order protects the rest.
    xor r11d, r11d
    DIAGONALS ymm2, 0, ymm0
    lea r11, [rsi-31-FUSE]
    cmp r11, 96
    jle .Ltail
.p2align 5
.Lfour:
    STORE_TILE ymm3, 0, ymm7
    STORE_TILE ymm4, 32, ymm8
    STORE_TILE ymm5, 64, ymm9
    STORE_TILE ymm6, 96, ymm10
    sub r11, 128
    cmp r11, 96
    jg .Lfour
.Ltail:
    test r11, r11
    jle .Lhead
.Lone:
    STORE_TILE ymm3, 0, ymm7
    sub r11, 32
    jg .Lone
.Lhead:
    vmovdqu YMMWORD PTR [r9+FUSE], ymm2
.if FUSE > 1
    vmovdqu XMMWORD PTR [r9+1], xmm11
.endif
    add rcx, FUSE
.if SAT
    # Retain all intermediate maxima across groups. Check the cap
    # only periodically so skipping work stays cheap on low scores.
    test cl, 16-FUSE
    jnz .Lno_poll
    vpmaxub ymm8, ymm8, ymm7
    vpmaxub ymm9, ymm9, ymm10
    vpmaxub ymm0, ymm0, ymm8
    vpmaxub ymm15, ymm15, ymm9
    CHECK_CAP
.Lno_poll:
.endif
    cmp rcx, r8
    jb .Lgroup
    jmp .Lmerge

.if FUSE > 1
.Lremainder:
    # At most FUSE-1 target residues remain. One ordinary DP column
    # per residue makes the suffix exact for every possible length.
    LOAD_ROW r10, 0
    vmovdqu ymm2, YMMWORD PTR [r9]
    vpaddusb ymm2, ymm2, YMMWORD PTR [r10]
    vpsubusb ymm2, ymm2, ymm1
    vpmaxub ymm0, ymm0, ymm2
    lea r11, [rsi-32]
.Lrem_inner:
    vmovdqu ymm3, YMMWORD PTR [r9+r11]
    vpaddusb ymm3, ymm3, YMMWORD PTR [r10+r11]
    vpsubusb ymm3, ymm3, ymm1
    vpmaxub ymm15, ymm15, ymm3
    vmovdqu YMMWORD PTR [r9+r11+1], ymm3
    sub r11, 32
    jg .Lrem_inner
    vmovdqu YMMWORD PTR [r9+1], ymm2
    inc rcx
    cmp rcx, r8
    jb .Lremainder
.endif
.Lmerge:
    vpmaxub ymm8, ymm8, ymm7
    vpmaxub ymm9, ymm9, ymm10
    vpmaxub ymm0, ymm0, ymm8
    vpmaxub ymm15, ymm15, ymm9
.Lreduce:
    vpmaxub ymm0, ymm0, ymm15
    vextracti128 xmm2, ymm0, 1
    vpmaxub xmm0, xmm0, xmm2
    vpsrldq xmm2, xmm0, 8
    vpmaxub xmm0, xmm0, xmm2
    vpsrldq xmm2, xmm0, 4
    vpmaxub xmm0, xmm0, xmm2
    vpsrldq xmm2, xmm0, 2
    vpmaxub xmm0, xmm0, xmm2
    vpsrldq xmm2, xmm0, 1
    vpmaxub xmm0, xmm0, xmm2
    vpextrb eax, xmm0, 0
.Lexit:
    pop r13
    pop r12
    vzeroupper
.Lempty:
    ret

.if SAT
.Lcap:
    vpextrb edx, xmm1, 0
    mov eax, 255
    sub eax, edx
    cmp rcx, r8
    jae .Lexit
.Lvalidate:
    cmp BYTE PTR [rcx], 20
    ja .Lbad
    inc rcx
    cmp rcx, r8
    jb .Lvalidate
    jmp .Lexit
.endif
.Lbad:
    mov eax, -1
    jmp .Lexit
.size fs_asm_score, .-fs_asm_score

.section .rodata
.balign 16
.Lindex: .byte 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15
.section .note.GNU-stack,"",@progbits
