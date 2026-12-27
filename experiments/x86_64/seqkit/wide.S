.intel_syntax noprefix
# Materialize up to 32 ordered bytes, zero-padded after the key ends.
# rdi=input, rsi=length, rdx=32-byte scratch. Return the first word as u64.
.text
.global fb_wide
fb_wide:
    mov r11, rdx
    lea rsi, [rdi+rsi]
    lea rcx, [rdx+32]
    pxor xmm0, xmm0
    movdqu [rdx], xmm0
    movdqu [rdx+16], xmm0
.Lnext:
    cmp rdi, rsi
    jae .Lfinish
    movzx eax, byte ptr [rdi]
    sub eax, 48
    cmp eax, 9
    jbe .Lrun
    add eax, 48
    mov [rdx], al
    inc rdi
    inc rdx
    cmp rdx, rcx
    jb .Lnext
    jmp .Lfinish
.Lrun:
    mov r8, rdi
.Lzeros:
    cmp byte ptr [rdi], 48
    jne .Lnonzero
    inc rdi
    cmp rdi, rsi
    jb .Lzeros
.Lnonzero:
    neg r8
    add r8, rdi
    mov r9, rdi
.Lscan:
    cmp rdi, rsi
    jae .Llength
    movzx eax, byte ptr [rdi]
    sub eax, 48
    cmp eax, 9
    ja .Llength
    inc rdi
    jmp .Lscan
.Llength:
    mov r10, rdi
    sub r10, r9
    lea rax, [r10+48]
    cmp r10, 9
    jb .Llen
    mov byte ptr [rdx], 57
    inc rdx
    cmp rdx, rcx
    je .Lfinish
    lea rax, [r10-9]
    cmp rax, 255
    jae .Lsat
.Llen:
    mov [rdx], al
    inc rdx
.Lcopy:
    cmp rdx, rcx
    je .Lfinish
    cmp r9, rdi
    jae .Lpad
    mov al, [r9]
    mov [rdx], al
    inc r9
    inc rdx
    jmp .Lcopy
.Lpad:
    cmp r8, 255
    jae .Lsat
    mov [rdx], r8b
    inc rdx
    cmp rdx, rcx
    jb .Lnext
    jmp .Lfinish
.Lsat:
    mov byte ptr [rdx], 255
.Lfinish:
    mov rax, [r11]
    bswap rax
    mov [r11], rax
    .irp delta,8,16,24
    mov rcx, [r11+\delta]
    bswap rcx
    mov [r11+\delta], rcx
    .endr
    ret
.section .note.GNU-stack,"",@progbits
