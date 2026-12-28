# AVX2 forward pass, 16 adjacent query positions per update. Keep the
# scalar traceback and one direction byte per cell. On any saturated
# score restart the entire pair with the 32-bit recurrence.
.section .rodata
.balign 32
.Lshift_tail: .byte 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
.fill 16,1,128
.balign 32
.Lsplat7: .fill 16,2,0x0f0e
.Lsteps: .word 1,2,3,4,5,6,7,8,1,2,3,4,5,6,7,8
.Lones: .fill 16,2,1
.Lfours: .fill 16,2,4
.Leights: .fill 16,2,8
.section .text
.macro LEFT dst, vec, prior
    vperm2i128 \dst,\prior,\vec,0x21
    vpalignr \dst,\vec,\dst,14
.endm
.macro MAX_SCAN step
    vpslldq ymm7,ymm4,\step
    vpsubusw ymm7,ymm7,ymm8
    vpmaxsw ymm4,ymm4,ymm7
.endm

.Lvector:
    lea r8,[r14+r12*4]
    vpbroadcastw ymm12,WORD PTR [rdi+72]
    vpbroadcastw ymm13,WORD PTR [rdi+80]
    vpbroadcastw ymm15,WORD PTR [rdi+64]
    vpxor ymm14,ymm14,ymm14
.Lvrow:
    mov rax,[rdi+24]
    movzx r10d,BYTE PTR [rax+rbp]
    cmp r10d,20
    ja .Lvector_error
    imul r10,r12
    add r10,[rdi+16]
    mov rax,[rdi+56]
    xor r11d,r11d
    test rax,rax
    jz .Lvready
    movzx r11d,BYTE PTR [rax+rbp]
    cmp r11d,20
    ja .Lvector_error
    imul r11,r12
    add r11,[rdi+48]
.Lvready:
    xor ebx,ebx
    vpxor ymm9,ymm9,ymm9
    vpxor ymm10,ymm10,ymm10
    vpxor ymm11,ymm11,ymm11
.p2align 5
.Lvblock:
    lea rax,[rbx+16]
    cmp rax,r12
    ja .Lvtail
    vpmovzxbw ymm0,XMMWORD PTR [r10+rbx]
    test r11,r11
    jz .Lvdiag
    vpmovzxbw ymm1,XMMWORD PTR [r11+rbx]
    vpaddw ymm0,ymm0,ymm1
.Lvdiag:
    vpsubw ymm0,ymm0,ymm15
    vmovdqu ymm3,[r14+rbx*2]
    LEFT ymm7,ymm3,ymm9
    vmovdqa ymm9,ymm3
    vpaddsw ymm0,ymm0,ymm7

    # Vertical D and its extension flag.
    vmovdqu ymm1,[r8+rbx*2]
    vpsubusw ymm2,ymm1,ymm13
    vpsubusw ymm3,ymm3,ymm12
    vpmaxsw ymm1,ymm3,ymm2
    vmovdqu [r8+rbx*2],ymm1
.ifdef STOCK_MM
    cmp QWORD PTR [rdi+120],REV_MODE
    jne .Lnormal_dflag
    vpcmpgtw ymm2,ymm1,ymm3
    jmp .Lhave_dflag
.Lnormal_dflag:
.endif
    vpcmpeqw ymm2,ymm2,ymm1
.Lhave_dflag:
    vpand ymm2,ymm2,[rip+.Leights]

    # Horizontal I is the prefix max of earlier non-I states after
    # subtracting gap costs. Opening again inside a gap never wins.
    vpmaxsw ymm6,ymm0,ymm1
    LEFT ymm4,ymm6,ymm10
    vpsubusw ymm4,ymm4,ymm12
    vextracti128 xmm7,ymm11,1
    vpsrldq xmm7,xmm7,14
    vpsubusw ymm7,ymm7,ymm13
    vpmaxsw ymm4,ymm4,ymm7
    vmovdqa ymm8,ymm13
    MAX_SCAN 2
    vpaddw ymm8,ymm8,ymm8
    MAX_SCAN 4
    vpaddw ymm8,ymm8,ymm8
    MAX_SCAN 8
    vperm2i128 ymm7,ymm4,ymm4,0x08
    vpshufb ymm7,ymm7,[rip+.Lsplat7]
    vpmullw ymm8,ymm13,[rip+.Lsteps]
    vpsubusw ymm7,ymm7,ymm8
    vpmaxsw ymm4,ymm4,ymm7
    vpmaxsw ymm6,ymm6,ymm4
.ifdef STOCK_MM
    cmp QWORD PTR [rdi+120],REV_MODE
    jne .Lnormal_iflag
    LEFT ymm5,ymm6,ymm10
    vpsubusw ymm5,ymm5,ymm12
    vpcmpgtw ymm5,ymm4,ymm5
    jmp .Lhave_iflag
.Lnormal_iflag:
.endif
    LEFT ymm5,ymm4,ymm11
    vpsubusw ymm5,ymm5,ymm13
    vpcmpeqw ymm5,ymm5,ymm4
.Lhave_iflag:
    vpand ymm5,ymm5,[rip+.Lfours]
    vpor ymm2,ymm2,ymm5
    vmovdqa ymm11,ymm4
    vmovdqa ymm10,ymm6
    vmovdqu [r14+rbx*2],ymm6

.ifdef STOCK_MM
    # In a reverse block a gap wins an equal diagonal. D precedes I
    # for the rightward orientation, used here for every block.
    cmp QWORD PTR [rdi+120],REV_MODE
    jne .Lnormal_diag
    vpcmpeqw ymm3,ymm6,ymm1
    vpcmpeqw ymm7,ymm6,ymm4
    vpor ymm7,ymm7,ymm3
    jmp .Lvselect
.Lnormal_diag:
.endif
    # A diagonal wins ties. For remaining cells assign I=2 or D=3.
    vpcmpgtw ymm7,ymm6,ymm0
    vpcmpeqw ymm3,ymm6,ymm1
    test r11,r11
    jnz .Lvfold
    cmp QWORD PTR [rdi+120],0
    je .Lvselect
.Lvfold:
    vpcmpeqw ymm8,ymm6,ymm4
    vpandn ymm3,ymm8,ymm3
.Lvselect:
    vpand ymm3,ymm3,ymm7
    vmovdqa ymm5,[rip+.Lones]
    vpsubw ymm5,ymm5,ymm7
    vpsubw ymm5,ymm5,ymm3
    vpor ymm2,ymm2,ymm5
    vpxor ymm8,ymm8,ymm8
    vpcmpgtw ymm8,ymm6,ymm8
    vpand ymm2,ymm2,ymm8
    vextracti128 xmm3,ymm2,1
    vpackuswb xmm2,xmm2,xmm3
    vmovdqu [r15+rbx],xmm2

    vpcmpgtw ymm7,ymm6,ymm14
    vptest ymm7,ymm7
    jnz .Lvmax
.ifdef STOCK_MM
    cmp QWORD PTR [rdi+120],REV_MODE
    jne .Lvnext
    vptest ymm14,ymm14
    jz .Lvnext
    vpcmpeqw ymm7,ymm6,ymm14
    vptest ymm7,ymm7
    jnz .Lvmax
.endif
.Lvnext:
    add rbx,16
    cmp rbx,r12
    jb .Lvblock
    add r15,r12
    inc rbp
    cmp rbp,r13
    jb .Lvrow
    vzeroupper
    jmp .Lafter_forward

.Lvmax:
    vextracti128 xmm7,ymm6,1
    vpmaxsw xmm7,xmm6,xmm7
    .irp bytes,8,4,2
        vpsrldq xmm8,xmm7,\bytes
        vpmaxsw xmm7,xmm7,xmm8
    .endr
    vpextrw eax,xmm7,0
    cmp eax,32767
    je .Lvrestart
    mov edx,[rsi]
    mov [rsi],eax
    vpbroadcastw ymm14,xmm7
    vpcmpeqw ymm8,ymm14,ymm6
    vpmovmskb eax,ymm8
.ifdef STOCK_MM
    cmp QWORD PTR [rdi+120],REV_MODE
    jne .Lfirst_peak
    # Only update equal peaks within the first winning 8x8 tile.
    cmp edx,[rsi]
    jne .Lvalid_peak
    lea rcx,[rbp+1]
    mov rdx,[rsi+32]
    inc rdx
    xor rcx,rdx
    cmp rcx,8
    jae .Lvnext
    bsf ecx,eax
    shr ecx,1
    lea rcx,[rcx+rbx+1]
    mov rdx,[rsi+16]
    inc rdx
    xor rcx,rdx
    cmp rcx,8
    jae .Lvnext
.Lvalid_peak:
    # A padded column can tie but must never become the endpoint.
    mov rcx,r12
    sub rcx,rbx
    cmp rcx,16
    jae .Llast_peak
    add ecx,ecx
    mov edx,1
    shl edx,cl
    dec edx
    and eax,edx
    jz .Lvnext
.Llast_peak:
    # Select the largest one-based query index in the first strip.
    bsf ecx,eax
    shr ecx,1
    inc ecx
    or ecx,7
    cmp ecx,16
    jae .Lselect_peak
    add ecx,ecx
    mov edx,1
    shl edx,cl
    dec edx
    and eax,edx
.Lselect_peak:
    bsr eax,eax
    jmp .Lhave_peak
.Lfirst_peak:
.endif
    bsf eax,eax
.Lhave_peak:
    shr eax,1
    add rax,rbx
    mov [rsi+16],rax
    mov [rsi+32],rbp
    jmp .Lvnext

.Lvtail:
    # Read the final 16 valid profile bytes and drop the overlapping
    # prefix. Padded zero scores only propagate earlier maxima.
    sub rax,r12
    lea rdx,[rip+.Lshift_tail]
    vmovdqu xmm2,[rdx+rax]
    vmovdqu xmm0,[r10+r12-16]
    vpshufb xmm0,xmm0,xmm2
    vpmovzxbw ymm0,xmm0
    test r11,r11
    jz .Lvdiag
    vmovdqu xmm1,[r11+r12-16]
    vpshufb xmm1,xmm1,xmm2
    vpmovzxbw ymm1,xmm1
    vpaddw ymm0,ymm0,ymm1
    jmp .Lvdiag
.Lvrestart:
    vzeroupper
    mov QWORD PTR [rsi],0
    mov QWORD PTR [rsi+16],0
    mov QWORD PTR [rsi+32],0
    mov rdi,r14
    xor eax,eax
    lea rcx,[r12+1]
    rep stosq
    mov r15,rdi
    mov rdi,[rsp+24]
    xor ebp,ebp
    jmp .Lrow
.Lvector_error:
    vzeroupper
    jmp .Lsymbol
.purgem LEFT
.purgem MAX_SCAN
