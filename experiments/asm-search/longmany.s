# SPDX-License-Identifier: GPL-3.0-only
# Linux x86-64 System V, GNU as --64, AVX2. Link with many.s and a
# compatible fs_asm_score. Public arguments and result match fs_asm_many.
#
# All full blocks have 12 stripes of 32 cells. At target position i,
# the *previous* last stripe ends with H[384*(block+1),i-1]. This is
# exactly the first diagonal predecessor the next block needs at i.
# Save that vector before overwriting it. Retaining the whole register
# allows vperm2i128 with a memory operand in the next block and avoids
# extracting and broadcasting one byte every row. No carry crosses targets.
# One anonymous allocation per batch: 21*roundup(n,32) profile bytes
# plus 32*max_target_length reusable carry bytes. Private stack 96 bytes.
.intel_syntax noprefix
.ifdef PEAK8
.include "peak.inc"
.endif
.text

.macro CELL dst,prev,off,best
.ifdef PEAK8
    vpaddsb \dst,\prev,YMMWORD PTR [r8+\off]
    vpmaxsb \best,\best,\dst
.else
    vpaddusb \dst,\prev,YMMWORD PTR [r8+\off]
    vpsubusb \dst,\dst,ymm0
    vpmaxub \best,\best,\dst
.endif
.endm

# kind 0 starts the chain, 1 consumes and replaces the carries,
# 2 finishes the chain. For kind 2 only the actual stripes are active.
.macro BLOCK tag,s,last,kind
.p2align 5
.Lblock\tag:
    mov rcx,[r12]
    mov rdx,rbx
    .irp v,4,5,6,7,8,9,10,11,12,13,14,15
        .if \v < 4+\s
.ifdef PEAK8
            vmovdqa ymm\v,ymm0
.else
            vpxor ymm\v,ymm\v,ymm\v
.endif
        .endif
    .endr
.p2align 5
.Lrow\tag:
    movzx eax,BYTE PTR [rcx]
    .if \kind == 0
        cmp eax,20
        ja .Linvalid
    .endif
    imul eax,eax,32*\s
    lea r8,[rdi+rax]
    .if \kind == 0
    .ifdef PEAK8
    vperm2i128 ymm1,ymm0,\last,0x20
.else
    vperm2i128 ymm1,\last,\last,0x08
.endif
    .else
        # Low half is the saved high half. High half is current low.
        vperm2i128 ymm1,\last,YMMWORD PTR [rdx],0x03
    .endif
    .if \kind != 2
        vmovdqa YMMWORD PTR [rdx],\last
    .endif
    vpalignr ymm1,\last,ymm1,15
    .if \s >= 12
        CELL ymm15,ymm14,352,ymm3
    .endif
    .if \s >= 11
        CELL ymm14,ymm13,320,ymm2
    .endif
    .if \s >= 10
        CELL ymm13,ymm12,288,ymm3
    .endif
    .if \s >= 9
        CELL ymm12,ymm11,256,ymm2
    .endif
    .if \s >= 8
        CELL ymm11,ymm10,224,ymm3
    .endif
    .if \s >= 7
        CELL ymm10,ymm9,192,ymm2
    .endif
    .if \s >= 6
        CELL ymm9,ymm8,160,ymm3
    .endif
    .if \s >= 5
        CELL ymm8,ymm7,128,ymm2
    .endif
    .if \s >= 4
        CELL ymm7,ymm6,96,ymm3
    .endif
    .if \s >= 3
        CELL ymm6,ymm5,64,ymm2
    .endif
    .if \s >= 2
        CELL ymm5,ymm4,32,ymm3
    .endif
    CELL ymm4,ymm1,0,ymm2
    add rdx,32
    inc rcx
    cmp rcx,r9
    jb .Lrow\tag
    .if \kind == 2
        jmp .Lreduce
    .else
        add rdi,21*384
        cmp rdi,rbp
        jb .Lblockmiddle
        jmp .Lfinal
    .endif
.endm

.p2align 5
.global fs_asm_long_many
.type fs_asm_long_many,@function
fs_asm_long_many:
    cmp rsi,384
    jbe fs_asm_many
    xor eax,eax
    test r8,r8
    jz .Lret
.ifdef PEAK8
    PEAK_CHECK fs_asm_many
.endif
    push rbp
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp,48
    mov r12,rcx
    mov r13,r9
    mov r14,r8
    mov [rsp],rsi
    mov [rsp+8],edx
    mov [rsp+16],rdi
    xor edx,edx
.Llargest:
    mov rax,[rcx+8]
    cmp rax,rdx
    cmova rdx,rax
    add rcx,16
    dec r8
    jnz .Llargest
    mov rax,rdx
    shr rax,58
    jnz .Lfail
    shl rdx,5
    add rsi,31
    jc .Lfail
    and rsi,-32
    js .Lfail
    imul rsi,rsi,21
    jo .Lfail
    mov rbx,rsi
    add rsi,rdx
    jo .Lfail
    mov [rsp+24],rsi
    mov eax,9                       # mmap
    xor edi,edi
    mov edx,3
    mov r10d,34
    mov r8,-1
    xor r9d,r9d
    syscall
    cmp rax,-4095
    jae .Lfail
    mov r15,rax
    add rbx,rax

    # Transpose once for this entire descriptor batch, in block-major
    # order. Within a block, lane j of stripe k holds position S*j+k.
    mov r9,r15
    mov rsi,[rsp]
    vpxor ymm1,ymm1,ymm1
.Lpack:
    mov rbp,r9
    mov eax,384
    cmp rsi,rax
    cmovb rax,rsi
    sub rsi,rax
    mov [rsp+40],rsi
    mov rsi,rax
    lea r8,[rax+31]
    shr r8,5
    mov [rsp+32],r8
    mov rdi,[rsp+16]
    add QWORD PTR [rsp+16],384
    mov r10d,21
.Lsymbol:
    xor r11d,r11d
.Lstripe:
    vmovdqa YMMWORD PTR [r9],ymm1
    mov rax,r11
    xor ecx,ecx
.Lcopy:
    mov dl,[rdi+rax]
.ifdef PEAK8
    sub dl,byte ptr [rsp+8]
.endif
    mov [r9+rcx],dl
    inc ecx
    add rax,r8
    cmp rax,rsi
    jb .Lcopy
    add r9,32
    inc r11
    cmp r11,r8
    jb .Lstripe
    add rdi,[rsp]
    dec r10d
    jnz .Lsymbol
    mov rsi,[rsp+40]
    test rsi,rsi
    jnz .Lpack

.ifdef PEAK8
    PEAK_INIT r11d,"byte ptr [rsp+8]",ymm0
.else
    vpbroadcastb ymm0,BYTE PTR [rsp+8]
.endif
.Ltarget:
    mov rdi,r15
.ifdef PEAK8
    vmovdqa ymm2,ymm0
    vmovdqa ymm3,ymm0
.else
    vpxor ymm2,ymm2,ymm2
    vpxor ymm3,ymm3,ymm3
.endif
    mov r9,[r12+8]
    test r9,r9
    jz .Lreduce
    add r9,[r12]
    BLOCK first,12,ymm15,0
    BLOCK middle,12,ymm15,1
.Lfinal:
    mov eax,[rsp+32]
    .irp s,1,2,3,4,5,6,7,8,9,10,11
        cmp eax,\s
        je .Lblock\s
    .endr
    jmp .Lblock12
    BLOCK 1,1,ymm4,2
    BLOCK 2,2,ymm5,2
    BLOCK 3,3,ymm6,2
    BLOCK 4,4,ymm7,2
    BLOCK 5,5,ymm8,2
    BLOCK 6,6,ymm9,2
    BLOCK 7,7,ymm10,2
    BLOCK 8,8,ymm11,2
    BLOCK 9,9,ymm12,2
    BLOCK 10,10,ymm13,2
    BLOCK 11,11,ymm14,2
    BLOCK 12,12,ymm15,2

.Lreduce:
.ifdef PEAK8
    vpmaxsb ymm2,ymm2,ymm3
    vpxor ymm2,ymm2,ymm0
.else
    vpmaxub ymm2,ymm2,ymm3
.endif
    vextracti128 xmm1,ymm2,1
    vpmaxub xmm2,xmm2,xmm1
    .irp d,8,4,2,1
        vpsrldq xmm1,xmm2,\d
        vpmaxub xmm2,xmm2,xmm1
    .endr
.ifdef PEAK8
    PEAK_STORE xmm2,r11d,0
.else
    vpextrb BYTE PTR [r13],xmm2,0
.endif
    inc r13
    add r12,16
    dec r14
    jnz .Ltarget
.Linvalid:
    # r14 is nonzero only if we encountered an invalid target byte.
    mov rdi,r15
    mov rsi,[rsp+24]
    mov eax,11
    syscall
    or rax,r14
    jz .Ldone
.Lfail:
    mov eax,-1
.Ldone:
    add rsp,48
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    vzeroupper
.Lret:
    ret
.size fs_asm_long_many,.-fs_asm_long_many
.section .note.GNU-stack,"",@progbits
