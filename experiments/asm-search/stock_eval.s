# SPDX-License-Identifier: GPL-3.0-only
# Foldseek 11-b853a93 corrected E-value for a single type-2 hit.
# Linux x86-64 System V, GNU as, AVX2. Link stats.o for asm_evalue_text.
# RDI = query 3Di codes, RSI = length, EDX = signed (forward - reverse),
# RCX = total target residues, R8 = 64 writable bytes. Return XMM0 = E.
# Invalid input returns NaN and clears the first byte if a buffer exists.
#
# The caller supplies the pinned data file at assembly time. Its Git blob
# is 8463f6d19d9cb4ed6e11dcd69e3950129abec369 in steineggerlab/foldseek.
# The build must check the blob ID before invoking as. No runtime model I/O.

.intel_syntax noprefix
.section .rodata
.balign 64
.Lweights:
.incbin "data/evalue_nn.kerasify"
.if (.-.Lweights) != 144988
    .error "unexpected evalue_nn.kerasify size"
.endif
.balign 16
.Lscale: .double 0.03260331312698818, 0.4353169278257701
.Lcenter: .double 0.17518475184751847, -2.5569312493124934
.Lone: .double 1.0
.Lten: .double 10.0
.Llow: .double -2.5
.Lsmall: .double -7.0
.Lunder: .double -746.0
.Lpower: .double 0.32
.Lnan: .quad 0x7ff8000000000000
.Linc: .float 1.0

.text
.extern asm_evalue_text
.ifndef EVAL_FMA
    .equ EVAL_FMA, 0
.endif

# Preserve the order of the input reduction in KerasLayerDense::Apply.
# Only different output columns are evaluated in parallel.
.macro ADD_PRODUCT acc, off
.if EVAL_FMA
    vfmadd231ps \acc,ymm0,YMMWORD PTR [r11+\off]
.else
    vmulps ymm5,ymm0,YMMWORD PTR [r11+\off]
    vaddps \acc,\acc,ymm5
.endif
.endm

.macro DENSE128 src,dst,rows,matrix
    lea r10,[rip+.Lweights+\matrix]
    xor ecx,ecx
.Ltile\@:
    lea r11,[r10+rcx]
    vxorps ymm1,ymm1,ymm1
    vxorps ymm2,ymm2,ymm2
    vxorps ymm3,ymm3,ymm3
    vxorps ymm4,ymm4,ymm4
    xor eax,eax
.Linput\@:
    vbroadcastss ymm0,DWORD PTR [rsp+rax*4+\src]
    ADD_PRODUCT ymm1,0
    ADD_PRODUCT ymm2,32
    ADD_PRODUCT ymm3,64
    ADD_PRODUCT ymm4,96
    add r11,512
    inc eax
    cmp eax,\rows
    jb .Linput\@
    # Biases follow the row-major matrix. Then apply ReLU.
    vxorps ymm0,ymm0,ymm0
    vaddps ymm1,ymm1,[r11]
    vaddps ymm2,ymm2,[r11+32]
    vaddps ymm3,ymm3,[r11+64]
    vaddps ymm4,ymm4,[r11+96]
    vmaxps ymm1,ymm0,ymm1
    vmaxps ymm2,ymm0,ymm2
    vmaxps ymm3,ymm0,ymm3
    vmaxps ymm4,ymm0,ymm4
    vmovups [rsp+rcx+\dst],ymm1
    vmovups [rsp+rcx+\dst+32],ymm2
    vmovups [rsp+rcx+\dst+64],ymm3
    vmovups [rsp+rcx+\dst+96],ymm4
    add ecx,128
    cmp ecx,512
    jb .Ltile\@
.endm

.globl asm_stock_eval
.type asm_stock_eval,@function
.p2align 5
asm_stock_eval:
    sub rsp,1080
    test r8,r8
    jz .Lbad
    mov BYTE PTR [r8],0
    test rdi,rdi
    jz .Lbad
    test rsi,rsi
    jle .Lbad
    cmp rsi,0x7fffffff
    ja .Lbad
    test rcx,rcx
    jle .Lbad
    mov [rsp+1024],r8
    mov [rsp+1032],rcx
    mov [rsp+1040],edx

    call .Lfit
    ucomisd xmm0,xmm0
    jp .Lbad
    jmp .Lapply

# Internal assembly interface for a decoded and validated query.
# Fit once per profile. XMM0 holds [lambda, mu] as two doubles.
.globl asm_stock_fit
.type asm_stock_fit,@function
asm_stock_fit:
.Lfit:
    sub rsp,1032
    # 21 floating point 3Di counts in ACDEFGHIKLMNPQRSTVWYX order
    # followed by the unnormalized query length.
    vxorps ymm0,ymm0,ymm0
    vmovups [rsp],ymm0
    vmovups [rsp+32],ymm0
    vmovups [rsp+64],ymm0
    vcvtsi2ss xmm1,xmm0,rsi
    vmovss [rsp+84],xmm1
    vmovss xmm2,[rip+.Linc]
    xor eax,eax
.Lhist:
    movzx edx,BYTE PTR [rdi+rax]
    cmp edx,20
    ja .Lfit_invalid
    vaddss xmm1,xmm2,DWORD PTR [rsp+rdx*4]
    vmovss DWORD PTR [rsp+rdx*4],xmm1
    inc rax
    cmp rax,rsi
    jb .Lhist

    DENSE128 0,512,22,20
    DENSE128 512,0,128,11816
    DENSE128 0,512,128,77884

    # Linear output layer. The low two lanes are [lambda, mu].
    lea r10,[rip+.Lweights+143952]
    xor eax,eax
    vxorps xmm0,xmm0,xmm0
.Llinear:
    vmovq xmm1,QWORD PTR [r10+rax*8]
    vbroadcastss xmm2,DWORD PTR [rsp+512+rax*4]
.if EVAL_FMA
    vfmadd231ps xmm0,xmm2,xmm1
.else
    vmulps xmm1,xmm1,xmm2
    vaddps xmm0,xmm0,xmm1
.endif
    inc eax
    cmp eax,128
    jb .Llinear
    vmovq xmm1,QWORD PTR [r10+1024]
    vaddps xmm0,xmm0,xmm1
    vcvtps2pd xmm0,xmm0
    vmulpd xmm0,xmm0,[rip+.Lscale]
    vaddpd xmm0,xmm0,[rip+.Lcenter]
    vzeroupper
    add rsp,1032
    ret
.Lfit_invalid:
    vzeroupper
    movsd xmm0,[rip+.Lnan]
    add rsp,1032
    ret
.size asm_stock_fit,.-asm_stock_fit

# RDI points to a frozen coefficient pair. The remaining arguments
# (score, database residues, output buffer) match asm_stock_eval.
.globl asm_stock_apply
.type asm_stock_apply,@function
asm_stock_apply:
    sub rsp,1080
    mov [rsp+1024],r8
    mov [rsp+1032],rcx
    mov [rsp+1040],edx
    movupd xmm0,[rdi]
.Lapply:
    movhlps xmm1,xmm0
    cvtsi2sd xmm2,DWORD PTR [rsp+1040]
    subsd xmm2,xmm1
    mulsd xmm2,xmm0
    # h = lambda * (score - mu). Match the stock three branches.
    pxor xmm0,xmm0
    subsd xmm0,xmm2
    comisd xmm2,[rip+.Lten]
    ja .Llogp
    comisd xmm2,[rip+.Lsmall]
    jb .Lzero_logp
    call .Lexp
    pxor xmm1,xmm1
    subsd xmm1,xmm0
    movapd xmm0,xmm1
    call .Lexp
    comisd xmm2,[rip+.Llow]
    jb .Lnegative_tail
    movsd xmm1,[rip+.Lone]
    subsd xmm1,xmm0
    movsd [rsp+1048],xmm1
    fldln2
    fld QWORD PTR [rsp+1048]
    fyl2x
    fstp QWORD PTR [rsp+1048]
    movsd xmm0,[rsp+1048]
    jmp .Llogp
.Lnegative_tail:
    pxor xmm1,xmm1
    subsd xmm1,xmm0
    movapd xmm0,xmm1
    jmp .Llogp
.Lzero_logp:
    pxor xmm0,xmm0
.Llogp:
    # Preserve the intermediate double rounding (and underflow) in
    # pow(exp(logP + log(dbResidueCount)), 0.32).
    fldln2
    fild QWORD PTR [rsp+1032]
    fyl2x
    fstp QWORD PTR [rsp+1048]
    addsd xmm0,[rsp+1048]
    call .Lexp
    pxor xmm1,xmm1
    comisd xmm0,xmm1
    je .Lformat
    movsd [rsp+1048],xmm0
    fld QWORD PTR [rip+.Lpower]
    fld QWORD PTR [rsp+1048]
    fyl2x
    call .Lpow2
    fstp QWORD PTR [rsp+1048]
    movsd xmm0,[rsp+1048]
.Lformat:
    movsd [rsp+1048],xmm0
    xor edi,edi
    mov rsi,[rsp+1024]
    call asm_evalue_text
    test eax,eax
    js .Lbad
    movsd xmm0,[rsp+1048]
    add rsp,1080
    ret
.Lbad:
    vzeroupper
    movsd xmm0,[rip+.Lnan]
    add rsp,1080
    ret
.size asm_stock_apply,.-asm_stock_apply
.size asm_stock_eval,.-asm_stock_eval

# XMM0 = exp(XMM0). The input is at most 7 for the nested exponential
# and at most log(INT64_MAX) for the database-size adjustment.
.Lexp:
    comisd xmm0,[rip+.Lunder]
    jb .Ltiny
    sub rsp,8
    movsd [rsp],xmm0
    fld QWORD PTR [rsp]
    fldl2e
    fmulp st(1),st(0)
    call .Lpow2
    fstp QWORD PTR [rsp]
    movsd xmm0,[rsp]
    add rsp,8
    ret
.Ltiny:
    pxor xmm0,xmm0
    ret

.Lpow2:
    fld st(0)
    frndint
    fxch st(1)
    fsub st(0),st(1)
    f2xm1
    fld1
    faddp st(1),st(0)
    fscale
    fstp st(1)
    ret
.purgem ADD_PRODUCT
.purgem DENSE128
.section .note.GNU-stack,"",@progbits
