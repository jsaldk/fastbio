# SPDX-License-Identifier: GPL-3.0-only
# Linux x86-64. The fs_asm_many ABI. Keep 1..24 stripes of 64 query
# columns in registers. Larger inputs and AVX2-only hosts use longmany.s.
.intel_syntax noprefix
.ifdef PEAK8
.include "peak.inc"
.endif
.text

.macro WCELL dst, prev, off, peak
.ifdef PEAK8
    vpaddsb \dst, \prev, [r8+\off]
    vpmaxsb \peak, \peak, \dst
.else
    vpaddusb \dst, \prev, [r8+\off]
    vpsubusb \dst, \dst, zmm0
    vpmaxub \peak, \peak, \dst
.endif
.endm

.macro WBLOCK s,last
.p2align 5
.Lwide\s:
    mov rcx,[r12]
    mov rdx,[r12+8]
.ifdef PEAK8
    vmovdqa64 zmm2,zmm6
    vmovdqa64 zmm3,zmm6
    vmovdqa64 zmm4,zmm6
    vmovdqa64 zmm5,zmm6
.else
    vpxord zmm2,zmm2,zmm2
    vpxord zmm3,zmm3,zmm3
    vpxord zmm4,zmm4,zmm4
    vpxord zmm5,zmm5,zmm5
.endif
    test rdx,rdx
    jz .Lwide_reduce\s
    add rdx,rcx
    .irp v,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31
        .if \v < 8+\s
.ifdef PEAK8
            vmovdqa64 zmm\v,zmm6
.else
            vpxord zmm\v,zmm\v,zmm\v
.endif
        .endif
    .endr
.p2align 5
.Lwide_row\s:
    movzx eax,byte ptr [rcx]
    cmp eax,20
    ja .Lwide_invalid
    imul eax,eax,64*\s
    lea r8,[r15+rax]
    # Put the preceding 128-bit lane below each lane and advance
    # one byte. Lane 0 receives zero, never the last padded cell.
    valignd zmm1,\last,zmm6,12
    vpalignr zmm1,\last,zmm1,15
    .if \s > 23
        WCELL zmm31,zmm30,1472,zmm5
    .endif
    .if \s > 22
        WCELL zmm30,zmm29,1408,zmm4
    .endif
    .if \s > 21
        WCELL zmm29,zmm28,1344,zmm3
    .endif
    .if \s > 20
        WCELL zmm28,zmm27,1280,zmm2
    .endif
    .if \s > 19
        WCELL zmm27,zmm26,1216,zmm5
    .endif
    .if \s > 18
        WCELL zmm26,zmm25,1152,zmm4
    .endif
    .if \s > 17
        WCELL zmm25,zmm24,1088,zmm3
    .endif
    .if \s > 16
        WCELL zmm24,zmm23,1024,zmm2
    .endif
    .if \s > 15
        WCELL zmm23,zmm22,960,zmm5
    .endif
    .if \s > 14
        WCELL zmm22,zmm21,896,zmm4
    .endif
    .if \s > 13
        WCELL zmm21,zmm20,832,zmm3
    .endif
    .if \s > 12
        WCELL zmm20,zmm19,768,zmm2
    .endif
    .if \s > 11
        WCELL zmm19,zmm18,704,zmm5
    .endif
    .if \s > 10
        WCELL zmm18,zmm17,640,zmm4
    .endif
    .if \s > 9
        WCELL zmm17,zmm16,576,zmm3
    .endif
    .if \s > 8
        WCELL zmm16,zmm15,512,zmm2
    .endif
    .if \s > 7
        WCELL zmm15,zmm14,448,zmm5
    .endif
    .if \s > 6
        WCELL zmm14,zmm13,384,zmm4
    .endif
    .if \s > 5
        WCELL zmm13,zmm12,320,zmm3
    .endif
    .if \s > 4
        WCELL zmm12,zmm11,256,zmm2
    .endif
    .if \s > 3
        WCELL zmm11,zmm10,192,zmm5
    .endif
    .if \s > 2
        WCELL zmm10,zmm9,128,zmm4
    .endif
    .if \s > 1
        WCELL zmm9,zmm8,64,zmm3
    .endif
    WCELL zmm8,zmm1,0,zmm2
    inc rcx
    cmp rcx,rdx
    jb .Lwide_row\s
.Lwide_reduce\s:
.ifdef PEAK8
    vpmaxsb zmm2,zmm2,zmm3
    vpmaxsb zmm4,zmm4,zmm5
    vpmaxsb zmm2,zmm2,zmm4
    vpxord zmm2,zmm2,zmm6
.else
    vpmaxub zmm2,zmm2,zmm3
    vpmaxub zmm4,zmm4,zmm5
    vpmaxub zmm2,zmm2,zmm4
.endif
    vextracti64x4 ymm1,zmm2,1
    vpmaxub ymm2,ymm2,ymm1
    vextracti128 xmm1,ymm2,1
    vpmaxub xmm2,xmm2,xmm1
    .irp d,8,4,2,1
        vpsrldq xmm1,xmm2,\d
        vpmaxub xmm2,xmm2,xmm1
    .endr
.ifdef PEAK8
    PEAK_STORE xmm2,r11d,0
.else
    vpextrb byte ptr [r13],xmm2,0
.endif
    inc r13
    add r12,16
    dec r14
    jnz .Lwide\s
    jmp .Lwide_release
.endm

.globl fs_asm_wide_many
.type fs_asm_wide_many,@function
fs_asm_wide_many:
    test r8,r8
    jz .Lwide_fallback
    test rsi,rsi
    jz .Lwide_fallback
    cmp rsi,1536
    ja .Lwide_fallback
.ifdef PEAK8
    PEAK_CHECK .Lwide_fallback
.endif
    push rbx
    push rcx
    push rdx
    xor ecx,ecx
    xgetbv
    and eax,0xe6
    cmp eax,0xe6
    jne .Lwide_checked
    mov eax,7
    cpuid
    and ebx,0x40010000
    cmp ebx,0x40010000
.Lwide_checked:
    pop rdx
    pop rcx
    pop rbx
    jne .Lwide_fallback
    push rbp
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp,24
    mov r12,rcx
    mov r13,r9
    mov r14,r8
    mov [rsp],rdi
    mov [rsp+8],edx
    mov rbp,rsi
    lea rbx,[rsi+63]
    shr rbx,6
    imul rsi,rbx,21*64
    mov [rsp+16],rsi
    xor edi,edi
    mov edx,3
    mov r10d,34
    mov r8,-1
    xor r9d,r9d
    mov eax,9
    syscall
    test rax,rax
    js .Lwide_error
    mov r15,rax
    mov rdi,rax
    mov rsi,[rsp]
    mov r8d,21
.Lwide_symbol:
    xor r9d,r9d
.Lwide_stripe:
    mov rcx,r9
    xor edx,edx
.Lwide_pack:
    mov al,[rsi+rcx]
.ifdef PEAK8
    sub al,byte ptr [rsp+8]
.endif
    mov [rdi+rdx],al
    inc edx
    add rcx,rbx
    cmp rcx,rbp
    jb .Lwide_pack
    # mmap provides zero padding.
    add rdi,64
    inc r9
    cmp r9,rbx
    jb .Lwide_stripe
    add rsi,rbp
    dec r8d
    jnz .Lwide_symbol
.ifdef PEAK8
    PEAK_INIT r11d,"byte ptr [rsp+8]",zmm6
.else
    vpbroadcastb zmm0,byte ptr [rsp+8]
    vpxord zmm6,zmm6,zmm6
.endif
    .irp w,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23
        cmp ebx,\w
        je .Lwide\w
    .endr
    jmp .Lwide24
    WBLOCK 1,zmm8
    WBLOCK 2,zmm9
    WBLOCK 3,zmm10
    WBLOCK 4,zmm11
    WBLOCK 5,zmm12
    WBLOCK 6,zmm13
    WBLOCK 7,zmm14
    WBLOCK 8,zmm15
    WBLOCK 9,zmm16
    WBLOCK 10,zmm17
    WBLOCK 11,zmm18
    WBLOCK 12,zmm19
    WBLOCK 13,zmm20
    WBLOCK 14,zmm21
    WBLOCK 15,zmm22
    WBLOCK 16,zmm23
    WBLOCK 17,zmm24
    WBLOCK 18,zmm25
    WBLOCK 19,zmm26
    WBLOCK 20,zmm27
    WBLOCK 21,zmm28
    WBLOCK 22,zmm29
    WBLOCK 23,zmm30
    WBLOCK 24,zmm31

.Lwide_invalid:
    # r14 remains nonzero on invalid data.
.Lwide_release:
    mov rdi,r15
    mov rsi,[rsp+16]
    mov eax,11
    syscall
    or rax,r14
    jz .Lwide_done
.Lwide_error:
    mov eax,-1
.Lwide_done:
    vzeroupper
    add rsp,24
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret
.Lwide_fallback:
    jmp fs_asm_long_many
.size fs_asm_wide_many,.-fs_asm_wide_many
.purgem WBLOCK
.purgem WCELL
.section .note.GNU-stack,"",@progbits
.text
