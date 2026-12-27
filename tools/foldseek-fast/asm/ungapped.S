# GNU as --64, Intel syntax, Linux x86-64 System V. No library calls.
.intel_syntax noprefix
.text

# int fs_asm_score(lin, qlen, bias, target, tlen, work)
# lin contains 21 rows of qlen biased bytes. work has qlen+1 writable bytes.
# work[0] stays zero. The descending scan reads the old work[i] before
# overwriting work[i+1]. All loads/stores stay inside the supplied slices.
# AVX2 required. Returns -1 on a bad symbol, zero for either empty input.
.macro BLOCK back, temp, best
    vmovdqu  \temp, YMMWORD PTR [r9+r11-\back]
    vpaddusb \temp, \temp, YMMWORD PTR [r10+r11-\back]
    vpsubusb \temp, \temp, ymm1
    vmovdqu  YMMWORD PTR [r9+r11+1-\back], \temp
    vpmaxub  \best, \best, \temp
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

    # r8 = target end, r9 = scratch, ymm1 = repeated bias.
    add r8, rcx
    mov r10, rdi
    mov r11, rcx
    mov rdi, r9
    lea rcx, [rsi+1]
    rep stosb
    mov rdi, r10
    mov rcx, r11
    vmovd xmm1, edx
    vpbroadcastb ymm1, xmm1
    vpxor ymm0, ymm0, ymm0
    vpxor ymm7, ymm7, ymm7
    vpxor ymm8, ymm8, ymm8
    vpxor ymm9, ymm9, ymm9
    cmp rsi, 32
    jb .Lshort

.p2align 4
.Lrow:
    movzx r10d, BYTE PTR [rcx]
    cmp r10d, 20
    ja .Lbad
    imul r10, rsi
    add r10, rdi
    # Compute the first 32 cells now, write them last. When len % 32
    # is nonzero this overlaps the leftmost block, with identical values.
    vmovdqu ymm2, YMMWORD PTR [r9]
    vpaddusb ymm2, ymm2, YMMWORD PTR [r10]
    vpsubusb ymm2, ymm2, ymm1
    lea r11, [rsi-32]
    cmp r11, 96
    jle .Ltail
.p2align 4
.Lfour:
    BLOCK 0,  ymm3, ymm0
    BLOCK 32, ymm4, ymm7
    BLOCK 64, ymm5, ymm8
    BLOCK 96, ymm6, ymm9
    sub r11, 128
    cmp r11, 96
    jg .Lfour
.Ltail:
    test r11, r11
    jle .Lhead
.Lone:
    BLOCK 0, ymm3, ymm0
    sub r11, 32
    jg .Lone
.Lhead:
    vmovdqu YMMWORD PTR [r9+1], ymm2
    vpmaxub ymm0, ymm0, ymm2
    inc rcx
    cmp rcx, r8
    jb .Lrow
    vpmaxub ymm8, ymm8, ymm9
    vpmaxub ymm0, ymm0, ymm7
    vpmaxub ymm0, ymm0, ymm8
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
    jmp .Lscore

.Lshort:
    # Broadcast one byte per cell so the short path needs no padding.
    movzx r10d, BYTE PTR [rcx]
    cmp r10d, 20
    ja .Lbad
    imul r10, rsi
    add r10, rdi
    mov r11, rsi
.Lbyte:
    vpbroadcastb xmm2, BYTE PTR [r9+r11-1]
    vpbroadcastb xmm3, BYTE PTR [r10+r11-1]
    vpaddusb xmm2, xmm2, xmm3
    vpsubusb xmm2, xmm2, xmm1
    vpextrb BYTE PTR [r9+r11], xmm2, 0
    vpmaxub xmm0, xmm0, xmm2
    dec r11
    jnz .Lbyte
    inc rcx
    cmp rcx, r8
    jb .Lshort
.Lscore:
    vpextrb eax, xmm0, 0
    vzeroupper
.Lempty:
    ret
.Lbad:
    mov eax, -1
    vzeroupper
    ret
.size fs_asm_score, .-fs_asm_score
.purgem BLOCK

# int fs_asm_diagonal(prof, qlen, target, tlen, int32_t diag)
# Mode 0 has a signed, position-major profile [qlen][21]. Its running
# score is a signed 32-bit sum with a floor at zero, no byte saturation.
.p2align 5
.globl fs_asm_diagonal
.type fs_asm_diagonal, @function
fs_asm_diagonal:
    xor eax, eax
    movsxd r8, r8d
    test r8, r8
    js .Lnegative
    cmp r8, rsi
    jae .Ldone
    sub rsi, r8
    imul r8, r8, 21
    add rdi, r8
    jmp .Lclip
.Lnegative:
    neg r8
    cmp r8, rcx
    jae .Ldone
    sub rcx, r8
    add rdx, r8
.Lclip:
    cmp rsi, rcx
    cmova rsi, rcx
    test rsi, rsi
    jz .Ldone
    xor r9d, r9d
    xor r10d, r10d
.p2align 4
.Ldiag:
    movzx r8d, BYTE PTR [rdx]
    cmp r8d, 20
    ja .Linvalid
    movsx r8d, BYTE PTR [rdi+r8]
    add r9d, r8d
    cmovs r9d, r10d
    cmp eax, r9d
    cmovl eax, r9d
    inc rdx
    add rdi, 21
    dec rsi
    jnz .Ldiag
.Ldone:
    ret
.Linvalid:
    mov eax, -1
    ret
.size fs_asm_diagonal, .-fs_asm_diagonal

.section .note.GNU-stack,"",@progbits
