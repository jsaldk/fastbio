# SPDX-License-Identifier: GPL-3.0-only
# Linux x86-64 System V, GNU as --64. AVX2, no input padding.
#
# int fs_asm_many(profile, n, bias, descriptors, count, scores)
# profile: 21 rows of n unsigned biased bytes, as in fs_asm_score.
# descriptors: consecutive { const uint8_t *ptr; uint64_t len; } pairs.
# scores: count writable bytes, disjoint from the inputs.
# Returns 0 on success, -1 on invalid residue or allocation failure.
# Discard all output on error. Empty queries ignore the target symbols.
#
# Split query positions into S=ceil(n/32) stripes. Vector k, lane i
# represents position S*i+k. Thus every diagonal predecessor except in
# stripe zero is in the SAME lane of stripe k-1. Stripe zero shifts the
# last stripe up by one byte across both halves, with zero at the head.
# Padding occurs strictly after the last query cell. A zero profile byte
# there can never increase the maximum or feed back into a real cell.
.intel_syntax noprefix
.ifdef PEAK8
.include "peak.inc"
.endif
.text

.macro CELL dst, prev, row, offset, best
.ifdef PEAK8
    vpaddsb \dst, \prev, YMMWORD PTR [\row+\offset]
    vpmaxsb \best, \best, \dst
.else
    vpaddusb \dst, \prev, YMMWORD PTR [\row+\offset]
    vpsubusb \dst, \dst, ymm0
    vpmaxub \best, \best, \dst
.endif
.endm

# Take the wrap predecessor first, then overwrite in descending order.
# Up to six stripes each fit in two independent register banks.
.macro STREAM s, row, best, v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11
    .if \s == 1
        WRAP \v0
    .elseif \s == 2
        WRAP \v1
    .elseif \s == 3
        WRAP \v2
    .elseif \s == 4
        WRAP \v3
    .elseif \s == 5
        WRAP \v4
    .elseif \s == 6
        WRAP \v5
    .elseif \s == 7
        WRAP \v6
    .elseif \s == 8
        WRAP \v7
    .elseif \s == 9
        WRAP \v8
    .elseif \s == 10
        WRAP \v9
    .elseif \s == 11
        WRAP \v10
    .else
        WRAP \v11
    .endif
    .if \s >= 12
        CELL \v11,\v10,\row,352,ymm3
    .endif
    .if \s >= 11
        CELL \v10,\v9,\row,320,\best
    .endif
    .if \s >= 10
        CELL \v9,\v8,\row,288,ymm3
    .endif
    .if \s >= 9
        CELL \v8,\v7,\row,256,\best
    .endif
    .if \s >= 8
        CELL \v7,\v6,\row,224,ymm3
    .endif
    .if \s >= 7
        CELL \v6,\v5,\row,192,\best
    .endif
    .if \s >= 6
        CELL \v5,\v4,\row,160,\best
    .endif
    .if \s >= 5
        CELL \v4,\v3,\row,128,\best
    .endif
    .if \s >= 4
        CELL \v3,\v2,\row,96,\best
    .endif
    .if \s >= 3
        CELL \v2,\v1,\row,64,\best
    .endif
    .if \s >= 2
        CELL \v1,\v0,\row,32,\best
    .endif
    CELL \v0,ymm1,\row,0,\best
.endm

.macro WRAP last
.ifdef PEAK8
    vperm2i128 ymm1,ymm0,\last,0x20
.else
    vperm2i128 ymm1,\last,\last,0x08
.endif
    vpalignr ymm1,\last,ymm1,15
.endm

.macro FIRST s
    STREAM \s,r8,ymm2,ymm4,ymm5,ymm6,ymm7,ymm8,ymm9,ymm10,ymm11,ymm12,ymm13,ymm14,ymm15
.endm
.macro SECOND s
    STREAM \s,r9,ymm3,ymm10,ymm11,ymm12,ymm13,ymm14,ymm15
.endm

.macro ROW ptr, dest, s
    movzx eax,BYTE PTR [\ptr]
    cmp eax,20
    ja .Lerror
    imul eax,eax,32*\s
    lea \dest,[rdi+rax]
    inc \ptr
.endm

.macro REDUCE best, offset
.ifdef PEAK8
    vpxor ymm\best,ymm\best,ymm0
.endif
    vextracti128 xmm1,ymm\best,1
    vpmaxub xmm\best,xmm\best,xmm1
    .irp dist,8,4,2,1
        vpsrldq xmm1,xmm\best,\dist
        vpmaxub xmm\best,xmm\best,xmm1
    .endr
.ifdef PEAK8
    PEAK_STORE xmm\best,r15d,\offset
.else
    vpextrb BYTE PTR [r13+\offset],xmm\best,0
.endif
.endm

.macro GROUP s
.p2align 5
.Lgroup\s:
    mov r10,[r12]
    mov rdx,[r12+8]
.ifdef PEAK8
    vmovdqa ymm2,ymm0
    vmovdqa ymm3,ymm0
.else
    vpxor ymm2,ymm2,ymm2
    vpxor ymm3,ymm3,ymm3
.endif
    .irp v,4,5,6,7,8,9,10,11,12,13,14,15
        .if (\v < 4+\s) || ((\s <= 6) && (\v >= 10) && (\v < 10+\s))
.ifdef PEAK8
            vmovdqa ymm\v,ymm0
.else
            vpxor ymm\v,ymm\v,ymm\v
.endif
        .endif
    .endr
    .if \s <= 6
        cmp r14,1
        je .LonlyA\s
        mov r11,[r12+16]
        mov rsi,[r12+24]
        mov rcx,rdx
        cmp rsi,rcx
        cmovb rcx,rsi
        sub rdx,rcx
        sub rsi,rcx
        test rcx,rcx
        jz .Lunequal\s
.p2align 4
.Lboth\s:
        ROW r10,r8,\s
        ROW r11,r9,\s
        FIRST \s
        SECOND \s
        dec rcx
        jnz .Lboth\s
.Lunequal\s:
        test rsi,rsi
        jz .LonlyA\s
.LonlyB\s:
        ROW r11,r9,\s
        SECOND \s
        dec rsi
        jnz .LonlyB\s
    .endif
.LonlyA\s:
    test rdx,rdx
    jz .Lstore\s
.p2align 4
.Lremaining\s:
    ROW r10,r8,\s
    FIRST \s
    dec rdx
    jnz .Lremaining\s
.Lstore\s:
    .if \s > 6
.ifdef PEAK8
        vpmaxsb ymm2,ymm2,ymm3
.else
        vpmaxub ymm2,ymm2,ymm3
.endif
    .endif
    REDUCE 2,0
    .if \s <= 6
        cmp r14,1
        je .Lsuccess
        REDUCE 3,1
        add r12,32
        add r13,2
        sub r14,2
    .else
        add r12,16
        inc r13
        dec r14
    .endif
    jnz .Lgroup\s
    jmp .Lsuccess
.endm

.p2align 5
.globl fs_asm_many
.type fs_asm_many,@function
fs_asm_many:
    xor eax,eax
    test r8,r8
    jz .Lreturn
    test rsi,rsi
    jnz .Lstart
    mov rdi,r9
    mov rcx,r8
    rep stosb
.Lreturn:
    ret

.Lstart:
    push rbp
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov rbp,rsp
    mov r12,rcx
    mov r13,r9
    mov r14,r8
    and rsp,-32
    cmp rsi,384
    ja .Llarge
.ifdef PEAK8
    PEAK_CHECK .Llarge
    movzx ebx,dl
    PEAK_INIT r15d,dl,ymm0
.else
    vmovd xmm0,edx
    vpbroadcastb ymm0,xmm0
.endif
    lea r8,[rsi+31]
    shr r8,5
    # Allocate only the active stripes (maximum 8064 bytes). Touch
    # each intervening page even with a small worker stack.
    imul rax,r8,21*32
    cmp eax,4096
    jbe .Lallocate
    mov BYTE PTR [rsp-4096],0
.Lallocate:
    sub rsp,rax
    mov r9,rsp
    mov r10d,21
    vpxor ymm1,ymm1,ymm1
.Lsymbol:
    xor r11d,r11d
.Lstripe:
    vmovdqa [r9],ymm1               # zero all padding lanes
    mov rax,r11
    xor ecx,ecx
.Lcopy:
    mov dl,[rdi+rax]
.ifdef PEAK8
    sub dl,bl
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
    add rdi,rsi
    dec r10d
    jnz .Lsymbol
    mov rdi,rsp
    .irp s,1,2,3,4,5,6,7,8,9,10,11
        cmp r8d,\s
        je .Lgroup\s
    .endr
    jmp .Lgroup12

.irp s,1,2,3,4,5,6,7,8,9,10,11,12
    GROUP \s
.endr

# Larger queries delegate to the linked score kernel. Map scratch once
# per batch so arbitrarily long inputs cannot overflow a worker stack.
.Llarge:
    mov rbx,rdi
    mov r15,rsi
    sub rsp,32
    mov [rsp],edx
    mov eax,9                       # mmap
    xor edi,edi
    inc rsi
    jz .Lerror
    mov edx,3
    mov r10d,34
    mov r8,-1
    xor r9d,r9d
    syscall
    cmp rax,-4095
    jae .Lerror
    mov [rsp+8],rax
.Ltail:
    mov rdi,rbx
    mov rsi,r15
    mov edx,[rsp]
    mov rcx,[r12]
    mov r8,[r12+8]
    mov r9,[rsp+8]
    call fs_asm_score
    test eax,eax
    js .Lunmap
    mov [r13],al
    inc r13
    add r12,16
    dec r14
    jnz .Ltail
.Lunmap:
    mov rdi,[rsp+8]
    lea rsi,[r15+1]
    mov eax,11
    syscall
    or rax,r14
    jnz .Lerror
.Lsuccess:
    xor eax,eax
    jmp .Ldone
.Lerror:
    mov eax,-1
.Ldone:
    mov rsp,rbp
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    vzeroupper
    ret
.size fs_asm_many,.-fs_asm_many
.section .note.GNU-stack,"",@progbits
