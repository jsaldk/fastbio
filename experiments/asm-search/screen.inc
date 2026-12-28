# Linux x86-64 AVX2. Internal MMseqs score screen for validated AA inputs.
# No traceback decisions are made here. Retained pairs and all ambiguous
# byte scores take the normal 16/32-bit trace path.
.intel_syntax noprefix
.text

# rdi = dst[21*roundup(n,32)], rsi = profile[21*n], rdx = n >= 32.
# Lane i holds columns i*ceil(n/32)..(i+1)*ceil(n/32)-1. Trailing
# padding has zero biased scores, so cannot increase the maximum.
.globl screen_profile
.type screen_profile, @function
screen_profile:
    lea r8, [rdx+31]
    shr r8, 5
    mov r9d, 21
.Lpack_row:
    xor r10d, r10d
.Lpack_stripe:
    mov rcx, r10
    mov r11d, 32
.Lpack_byte:
    xor eax, eax
    cmp rcx, rdx
    jae .Lpack_zero
    mov al, [rsi+rcx]
.Lpack_zero:
    stosb
    add rcx, r8
    dec r11d
    jnz .Lpack_byte
    inc r10
    cmp r10, r8
    jb .Lpack_stripe
    add rsi, rdx
    dec r9d
    jnz .Lpack_row
    ret
.size screen_profile, .-screen_profile

# rdi = trace.s argument record, rsi = striped profile. Caller provides
# nonempty target codes 0..20 and private scratch for two padded byte rows.
# Return min(peak,255-bias), the latter value ALWAYS requires full trace.
# Opening >= extension > 0. Both penalties and the bias fit unsigned bytes.
.globl screen_peak
.type screen_peak, @function
screen_peak:
    mov r9, [rdi]
    add r9, 31
    and r9, -32
    mov r8, [rdi+88]
    lea r11, [r8+r9]
    mov rdx, [rdi+24]
    mov rcx, [rdi+8]
    add rcx, rdx
    vpbroadcastb ymm10, byte ptr [rdi+64]
    vpbroadcastb ymm11, byte ptr [rdi+72]
    vpbroadcastb ymm12, byte ptr [rdi+80]
.ifdef EARLY
    vpcmpeqb ymm13, ymm13, ymm13
    vpsubb ymm13, ymm13, ymm10
.endif
    vpxor ymm8, ymm8, ymm8
    vpxor ymm9, ymm9, ymm9
    xor eax, eax
.Lscreen_clear:
    vmovdqu [r8+rax], ymm9
    vmovdqu [r11+rax], ymm9
    add rax, 32
    cmp rax, r9
    jb .Lscreen_clear
.Lscreen_row:
    movzx r10d, byte ptr [rdx]
    imul r10, r9
    add r10, rsi
    vmovdqu ymm0, [r11-32]
    vperm2i128 ymm6, ymm9, ymm0, 0x21
    vpalignr ymm0, ymm0, ymm6, 15
    vpxor ymm1, ymm1, ymm1
    xor eax, eax
.p2align 5
.Lscreen_step:
    # Each lane starts with no incoming horizontal gap. D is stored
    # already advanced for the next target row.
    vpaddusb ymm2, ymm0, [r10+rax]
    vpsubusb ymm2, ymm2, ymm10
    vmovdqu ymm3, [r11+rax]
    vmovdqu ymm0, [r8+rax]
    vpmaxub ymm2, ymm2, ymm1
    vpmaxub ymm2, ymm2, ymm3
    vmovdqu [r8+rax], ymm2
    vpmaxub ymm8, ymm8, ymm2
    vpsubusb ymm4, ymm2, ymm11
    vpsubusb ymm3, ymm3, ymm12
    vpsubusb ymm1, ymm1, ymm12
    vpmaxub ymm3, ymm3, ymm4
    vpmaxub ymm1, ymm1, ymm4
    vmovdqu [r11+rax], ymm3
    add rax, 32
    cmp rax, r9
    jb .Lscreen_step
.ifdef EARLY
    # The full trace is mandatory from the first saturated score.
    vpcmpeqb ymm6, ymm8, ymm13
    vptest ymm6, ymm6
    jnz .Lscreen_reduce
.endif
    vptest ymm1, ymm1
    jz .Lscreen_next
.Lscreen_carry:
    # Shift the outgoing gap into the following lane. Extension cannot
    # raise the overall maximum, but can change H and the next row's D.
    vperm2i128 ymm6, ymm9, ymm1, 0x21
    vpalignr ymm1, ymm1, ymm6, 15
    xor eax, eax
.Lscreen_fix:
    vmovdqu ymm5, [r8+rax]
    vpmaxub ymm2, ymm1, ymm5
    vmovdqu [r8+rax], ymm2
    vpsubusb ymm4, ymm1, ymm11
    vpmaxub ymm3, ymm4, [r11+rax]
    vmovdqu [r11+rax], ymm3
    vpsubusb ymm1, ymm1, ymm12
    # Opening again inside a carried gap cannot beat extension.
    # An equal or better opening was already propagated by the first
    # pass or by a previous carry. Stop if every lane is covered.
    vpsubusb ymm5, ymm5, ymm11
    vpsubusb ymm6, ymm1, ymm5
    vptest ymm6, ymm6
    jz .Lscreen_next
    add rax, 32
    cmp rax, r9
    jb .Lscreen_fix
    jmp .Lscreen_carry
.Lscreen_next:
    inc rdx
    cmp rdx, rcx
    jb .Lscreen_row
.Lscreen_reduce:
    vextracti128 xmm0, ymm8, 1
    vpmaxub xmm8, xmm8, xmm0
    .irp delta,8,4,2,1
        vpsrldq xmm0, xmm8, \delta
        vpmaxub xmm8, xmm8, xmm0
    .endr
    vpextrb eax, xmm8, 0
    vzeroupper
    ret
.size screen_peak, .-screen_peak
.section .note.GNU-stack,"",@progbits
.text
