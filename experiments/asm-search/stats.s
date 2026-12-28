# GNU as --64. No imports. Linux x86-64 System V, FMA3 for ALP.
# See STATS.md. Results in RAX (signed bits), XMM0 (binary64 E-value),
# and the caller's NUL-terminated scientific text buffer.
.intel_syntax noprefix
.text

# Same unrounded AA statistic, without serializing an unused string.
.globl asm_screen_stats
.type asm_screen_stats, @function
asm_screen_stats:
    xor r9d, r9d
    jmp .Lstats_values
.size asm_screen_stats, .-asm_screen_stats
.globl asm_hit_stats
.type asm_hit_stats, @function
.p2align 5
asm_hit_stats:
    # edi: 0 MMseqs, 1 Foldseek dual. esi: nonnegative raw score.
    # rdx: query length, rcx: target length, r8: database size,
    # r9: 64-byte text buffer.
    test r9, r9
    jz .Lstats_error
    mov BYTE PTR [r9], 0
.Lstats_values:
    cmp edi, 1
    ja .Lstats_error
    test esi, esi
    js .Lstats_error
    test rdx, rdx
    jle .Lstats_error
    test rcx, rcx
    jle .Lstats_error
    test r8, r8
    jle .Lstats_error
    sub rsp, 40
    mov [rsp+8], edi
    mov [rsp+16], r9
    cvtsi2sd xmm8, esi
    cvtsi2sd xmm9, r8
    cvtsi2sd xmm10, rdx
    test edi, edi
    jnz .Lfold_stats

    # Gapped BLOSUM62, 11/1. MMseqs rounds by adding 0.5 then truncating.
    movsd xmm1, QWORD PTR [rip+.Llambda]
    movsd xmm0, QWORD PTR [rip+.Lminus_logk]
    vfmadd231sd xmm0, xmm1, xmm8
    divsd xmm0, QWORD PTR [rip+.Lln2]
    addsd xmm0, QWORD PTR [rip+.Lhalf]
    cvttsd2si rax, xmm0
    mov [rsp+24], rax

    # For larger scores exp(-lambda*y) rounds to zero before the area
    # multiplication. Also avoid spurious -0 from a subnormal ALP tail.
    cmp esi, 2727
    jb .Larea
    xorpd xmm0, xmm0
    jmp .Lformat_result
.Larea:
    # ALP uses the same slope, intercept and variance on both axes.
    movsd xmm11, QWORD PTR [rip+.Lb]
    vfmadd231sd xmm11, xmm8, QWORD PTR [rip+.La]
    movsd xmm12, QWORD PTR [rip+.Lbeta]
    vfmadd231sd xmm12, xmm8, QWORD PTR [rip+.Lalpha]
    maxsd xmm12, QWORD PTR [rip+.Lvariance_floor]
    sqrtsd xmm12, xmm12
    movsd xmm15, QWORD PTR [rip+.Ltau]
    vfmadd231sd xmm15, xmm8, QWORD PTR [rip+.Lsigma]
    maxsd xmm15, QWORD PTR [rip+.Lcov_floor]

    movapd xmm0, xmm9
    call .Lterm
    movapd xmm13, xmm0
    movapd xmm14, xmm1
    movapd xmm0, xmm10
    call .Lterm
    mulsd xmm14, xmm1
    mulsd xmm15, xmm14
    vfmadd231sd xmm15, xmm13, xmm0
    movsd xmm0, QWORD PTR [rip+.Lneg_lambda]
    mulsd xmm0, xmm8
    call .Lexp_double
    mulsd xmm0, QWORD PTR [rip+.Lk]
    mulsd xmm0, xmm15
    jmp .Lformat_result

.Lfold_stats:
    # FastBio alignment type 2. Keep the unrounded bits for significance.
    cvtsi2sd xmm1, rcx
    maxsd xmm10, QWORD PTR [rip+.Lten]
    maxsd xmm1, QWORD PTR [rip+.Lten]
    mulsd xmm10, xmm1
    movsd QWORD PTR [rsp], xmm10
    fldln2
    fld QWORD PTR [rsp]
    fyl2x
    fstp QWORD PTR [rsp]
    movsd xmm0, QWORD PTR [rsp]
    mulsd xmm0, QWORD PTR [rip+.Lmu_slope]
    addsd xmm0, QWORD PTR [rip+.Lmu_shift]
    maxsd xmm0, QWORD PTR [rip+.Lmu_low]
    minsd xmm0, QWORD PTR [rip+.Lmu_high]
    mulsd xmm8, QWORD PTR [rip+.Lhalf]
    subsd xmm8, xmm0
    # Round halves away from zero without adding 0.5 to a nearly-half input.
    cvttsd2si rax, xmm8
    cvtsi2sd xmm1, rax
    movapd xmm0, xmm8
    subsd xmm0, xmm1
    comisd xmm0, QWORD PTR [rip+.Lhalf]
    jb .Lneg_half
    inc rax
    jmp .Lfold_bits
.Lneg_half:
    comisd xmm0, QWORD PTR [rip+.Lnhalf]
    ja .Lfold_bits
    dec rax
.Lfold_bits:
    mov [rsp+24], rax
    mulsd xmm8, QWORD PTR [rip+.Lfold_lambda]
    addsd xmm8, QWORD PTR [rip+.Lintercept]
    xorpd xmm0, xmm0
    subsd xmm0, xmm8
    call .Lexp_double
    mulsd xmm0, xmm9
    minsd xmm0, QWORD PTR [rip+.Lmaximum]
.Lformat_result:
    movsd QWORD PTR [rsp], xmm0
    mov edi, [rsp+8]
    mov rsi, [rsp+16]
    test rsi, rsi
    jz .Lstats_done
    call .Lformat
    test eax, eax
    js .Lformat_failed
.Lstats_done:
    movsd xmm0, QWORD PTR [rsp]
    mov rax, [rsp+24]
    add rsp, 40
    ret
.Lformat_failed:
    add rsp, 40
.Lstats_error:
    movsd xmm0, QWORD PTR [rip+.Lnan]
    movabs rax, 0x8000000000000000
    ret
.size asm_hit_stats, .-asm_hit_stats

# Return the finite-size axis contribution in XMM0 and its CDF in XMM1.
# XMM11 = shift, XMM12 = sqrt(variance). XMM8..15 are preserved.
.Lterm:
    sub rsp, 40
    subsd xmm0, xmm11
    movapd xmm6, xmm0
    movapd xmm7, xmm0
    divsd xmm7, xmm12
    comisd xmm7, QWORD PTR [rip+.Lz_cut]
    jae .Lpositive_cut
    comisd xmm7, QWORD PTR [rip+.Lneg_z_cut]
    jbe .Lnegative_cut
    movapd xmm0, xmm7
    mulsd xmm0, QWORD PTR [rip+.Lnhalf]
    mulsd xmm0, xmm7
    call .Lexp_double
    mulsd xmm0, QWORD PTR [rip+.Lnormal]
    mulsd xmm0, xmm12
    movapd xmm5, xmm0

    # y = abs(z) * sqrt(1/2), rounded separately as in the original erfc call.
    movapd xmm0, xmm7
    andpd xmm0, XMMWORD PTR [rip+.Labs]
    mulsd xmm0, QWORD PTR [rip+.Lsqrt_half]
    movsd QWORD PTR [rsp], xmm0
    fld QWORD PTR [rsp]
    fmul st(0), st(0)
    fchs
    call .Lexp80
    comisd xmm0, QWORD PTR [rip+.Lsplit]
    jae .Ltail

    # Central half-erf: exp(-y*y)*y/sqrt(pi) times
    # (1 + 2y^2/3*(1 + 2y^2/5*(...))). All series terms are positive.
    fld QWORD PTR [rsp]
    fmul st(0), st(0)
    fadd st(0), st(0)
    fstp TBYTE PTR [rsp+16]
    fld1
    mov ecx, 59
.Lseries:
    mov [rsp+8], ecx
    fld TBYTE PTR [rsp+16]
    fmulp st(1), st(0)
    fidiv DWORD PTR [rsp+8]
    fld1
    faddp st(1), st(0)
    sub ecx, 2
    cmp ecx, 3
    jge .Lseries
    fmulp st(1), st(0)
    fmul QWORD PTR [rsp]
    fldpi
    fsqrt
    fdivp st(1), st(0)
    xorpd xmm1, xmm1
    comisd xmm7, xmm1
    jae .Lcentral_add
    fchs
.Lcentral_add:
    fadd QWORD PTR [rip+.Lhalf]
    jmp .Lcdf

.Ltail:
    # Half-erfc without subtractive cancellation for negative z.
    # Compute r_k = k / (2 * (y + r_{k+1})) from the tail inward.
    fldz
    mov ecx, 128
.Lfraction:
    fadd QWORD PTR [rsp]
    fadd st(0), st(0)
    mov [rsp+8], ecx
    fild DWORD PTR [rsp+8]
    fxch st(1)
    fdivp st(1), st(0)
    dec ecx
    jnz .Lfraction
    fadd QWORD PTR [rsp]
    fadd st(0), st(0)
    fldpi
    fsqrt
    fmulp st(1), st(0)
    fdivp st(1), st(0)
    xorpd xmm1, xmm1
    comisd xmm7, xmm1
    jb .Lcdf
    fchs
    fld1
    faddp st(1), st(0)
.Lcdf:
    fstp QWORD PTR [rsp]
    movsd xmm1, QWORD PTR [rsp]
    movapd xmm0, xmm5
    vfmadd231sd xmm0, xmm6, xmm1
    add rsp, 40
    ret
.Lpositive_cut:
    movapd xmm0, xmm6
    movsd xmm1, QWORD PTR [rip+.Lone]
    add rsp, 40
    ret
.Lnegative_cut:
    xorpd xmm0, xmm0
    xorpd xmm1, xmm1
    add rsp, 40
    ret

.Lexp_double:
    comisd xmm0, QWORD PTR [rip+.Lexp_cut]
    jb .Lunderflow
    sub rsp, 8
    movsd [rsp], xmm0
    fld QWORD PTR [rsp]
    call .Lexp80
    fstp QWORD PTR [rsp]
    movsd xmm0, [rsp]
    add rsp, 8
    ret
.Lunderflow:
    xorpd xmm0, xmm0
    ret

# One extended input, one extended output. Keep the scale and fractional
# parts on the x87 stack until the caller requests a binary64 rounding.
.Lexp80:
    fldl2e
    fmulp st(1), st(0)
    fld st(0)
    frndint
    fxch st(1)
    fsub st(0), st(1)
    f2xm1
    fld1
    faddp st(1), st(0)
    fscale
    fstp st(1)
    ret

# Exact conversion of a nonnegative finite binary64 to four significant
# digits. EDI = mode, RSI = output, XMM0 = E-value. Return strlen or -22.
# Form an integer times 10^scale. Using 5^12 or 2^29 per step bounds
# every intermediate below 10^18. Up to 768 decimal digits fit 86 limbs.
.globl asm_evalue_text
.type asm_evalue_text, @function
.p2align 5
asm_evalue_text:
.Lformat:
    test rsi, rsi
    jz .Lfmt_invalid
    mov BYTE PTR [rsi], 0
    cmp edi, 1
    ja .Lfmt_invalid
    movq rax, xmm0
    test rax, rax
    js .Lfmt_invalid
    mov rdx, rax
    shr rdx, 52
    cmp edx, 2047
    jae .Lfmt_invalid
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp, 384
    mov r9, rsi
    mov r10d, edi
    mov r11, rsp
    mov r15d, 1000000000
    xor r12d, r12d
    test rax, rax
    jz .Ldigits
    shl rax, 12
    shr rax, 12
    test edx, edx
    jz .Lsubnormal
    bts rax, 52
    sub edx, 1075
    jmp .Lreduce
.Lsubnormal:
    mov edx, -1074
.Lreduce:
    bsf rcx, rax
    shr rax, cl
    add edx, ecx
    mov r13d, edx
    jns .Lfirst_limbs
    mov r12d, edx
    neg r13d
.Lfirst_limbs:
    xor edx, edx
    div r15
    mov [r11], edx
    mov [r11+4], eax
    mov r14d, 1
    test eax, eax
    jz .Lchunk
    inc r14d
.Lchunk:
    test r13d, r13d
    jz .Ltop
    test r12d, r12d
    js .Lpow5
    mov ecx, 29
    cmp r13d, ecx
    cmovb ecx, r13d
    mov ebp, 1
    shl ebp, cl
    jmp .Lmultiply
.Lpow5:
    mov ecx, 12
    cmp r13d, ecx
    cmovb ecx, r13d
    lea rax, [rip+.Lfive]
    mov ebp, [rax+rcx*4]
.Lmultiply:
    sub r13d, ecx
    xor ebx, ebx
    xor edi, edi
.Llimb:
    mov eax, [r11+rbx*4]
    imul rax, rbp
    add rax, rdi
    xor edx, edx
    div r15
    mov [r11+rbx*4], edx
    mov rdi, rax
    inc ebx
    cmp ebx, r14d
    jb .Llimb
    test edi, edi
    jz .Lchunk
    mov [r11+r14*4], edi
    inc r14d
    jmp .Lchunk

.Ltop:
    # Normalize the highest two limbs (append nine zeros if only one).
    # All lower digits contribute a sticky bit for nearest-even rounding.
    xor r13d, r13d
    mov eax, [r11+r14*4-4]
    imul rax, r15
    sub r14d, 2
    js .Lscale
    mov edx, [r11+r14*4]
    add rax, rdx
    mov ecx, r14d
    test ecx, ecx
    jz .Lscale
.Lsticky:
    dec ecx
    or r13d, [r11+rcx*4]
    jnz .Lscale
    test ecx, ecx
    jnz .Lsticky
.Lscale:
    imul ecx, r14d, 9
    lea r12d, [r12+rcx+3]
    mov ebx, 10
    xor edx, edx
.Lshorten:
    or r13d, edx
    xor edx, edx
    div rbx
    inc r12d
    cmp rax, 10000
    jae .Lshorten
    cmp edx, 5
    jb .Ldigits
    ja .Lround
    test r13d, r13d
    jnz .Lround
    test al, 1
    jz .Ldigits
.Lround:
    inc eax
    cmp eax, 10000
    jb .Ldigits
    mov eax, 1000
    inc r12d
.Ldigits:
    mov ebx, 10
    mov ecx, 4
.Lmantissa:
    xor edx, edx
    div ebx
    add dl, '0'
    mov [r9+rcx], dl
    dec ecx
    cmp ecx, 1
    ja .Lmantissa
    add al, '0'
    mov [r9], al
    mov BYTE PTR [r9+1], '.'
    mov BYTE PTR [r9+5], 'E'
    mov ecx, 6
    mov eax, r12d
    test eax, eax
    jns .Lplus
    mov BYTE PTR [r9+rcx], '-'
    inc ecx
    neg eax
    jmp .Lexponent
.Lplus:
    test r10d, r10d
    jnz .Lexponent
    mov BYTE PTR [r9+rcx], '+'
    inc ecx
.Lexponent:
    cmp eax, 100
    jb .Ltens
    mov edi, 100
    xor edx, edx
    div edi
    add al, '0'
    mov [r9+rcx], al
    inc ecx
    mov eax, edx
    jmp .Ltwo
.Ltens:
    test r10d, r10d
    jz .Ltwo
    cmp eax, 10
    jb .Lunits
.Ltwo:
    xor edx, edx
    div ebx
    add al, '0'
    mov [r9+rcx], al
    inc ecx
    mov eax, edx
.Lunits:
    add al, '0'
    mov [r9+rcx], al
    mov BYTE PTR [r9+rcx+1], 0
    lea eax, [rcx+1]
    add rsp, 384
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
.Lfmt_invalid:
    mov eax, -22
    ret
.size asm_evalue_text, .-asm_evalue_text

.section .rodata
.balign 16
.Labs: .quad 0x7fffffffffffffff, 0x7fffffffffffffff
.Lnan: .quad 0x7ff8000000000000
.Llambda: .quad 0x3fd182a3e9e4ad28    # 0.2735986503709733
.Lminus_logk: .quad 0x4008e05d09dba88a    # 3.1095524568709765
.Lln2: .quad 0x3fe62e42fefa39ef    # 0.6931471805599453
.Lhalf: .quad 0x3fe0000000000000    # 0.5
.Lnhalf: .quad 0xbfe0000000000000    # -0.5
.La: .quad 0x3ff98080635eb4a2    # 1.5938724404943874
.Lb: .quad 0xc033f5b9e2e675bd    # -19.959867650284412
.Lalpha: .quad 0x403e74a2ddc8570b    # 30.455610143099914
.Lbeta: .quad 0xc083724b76113755    # -622.2868462891589
.Lvariance_floor: .quad 0x406bd4278b9df953    # 222.62982731680185
.Lsigma: .quad 0x403d9a39d3cafd67    # 29.602444874818868
.Ltau: .quad 0xc082ce7cae93341a    # -601.8108798504138
.Lcov_floor: .quad 0x406b0c9529a4e6b2    # 216.39320833403832
.Lneg_lambda: .quad 0xbfd182a3e9e4ad28    # -0.2735986503709733
.Lk: .quad 0x3fa6d88da5e4abbf    # 0.044620920658722245
.Lten: .quad 0x4024000000000000    # 10
.Lmu_slope: .quad 0x401ccccccccccccd    # 7.2
.Lmu_shift: .quad 0x4030000000000000    # 16
.Lmu_low: .quad 0x403e000000000000    # 30
.Lmu_high: .quad 0x405cc00000000000    # 115
.Lfold_lambda: .quad 0x3faae147ae147ae1    # 0.0525
.Lintercept: .quad 0x4012cccccccccccd    # 4.7
.Lmaximum: .quad 0x7e37e43c8800759c    # 1e+300
.Lz_cut: .quad 0x4043800000000000    # 39
.Lneg_z_cut: .quad 0xc043800000000000    # -39
.Lnormal: .quad 0x3fd9884533d43651    # 0.3989422804014327
.Lsqrt_half: .quad 0x3fe6a09e667f3bcd    # 0.7071067811865476
.Lsplit: .quad 0x3ff8000000000000    # 1.5
.Lone: .quad 0x3ff0000000000000    # 1
.Lexp_cut: .quad 0xc087500000000000    # -746
.Lfive: .long 1, 5, 25, 125, 625, 3125, 15625, 78125, 390625, 1953125, 9765625, 48828125, 244140625
.section .note.GNU-stack,"",@progbits
