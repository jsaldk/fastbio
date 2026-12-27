/* Linux x86-64 SysV. fb_field(src, n, dst, op) returns output length or
 * SIZE_MAX for a host fallback. src and dst are disjoint. Reserve 3*n bytes for op 4, n otherwise.
 * 0 trim, 1 trim_start, 2 trim_end, 3 ASCII lowercase, 4 lossy UTF-8, 5 Python str.strip on ASCII. */
.intel_syntax noprefix
.text
.global fb_field
.type fb_field,@function
fb_field:
    cmp ecx, 4
    je .Lutf8
    cmp ecx, 5
    ja .Lfallback
    xor eax, eax
    /* Reject before writing anything, including a partial prefix. */
.Lscan:
    cmp rax, rsi
    je .Ldispatch
    cmp byte ptr [rdi + rax], 128
    jae .Lfallback
    inc rax
    jmp .Lscan
.Ldispatch:
    cmp ecx, 3
    je .Llower
    movabs r8, 0x100003e00
    cmp ecx, 5
    jne .Ltrim
    movabs r8, 0x1f0003e00
.Ltrim:
    cmp ecx, 2
    je .Lright
.Lleft:
    test rsi, rsi
    je .Lcopy
    movzx eax, byte ptr [rdi]
    cmp eax, 32
    ja .Lright
    bt r8, rax
    jnc .Lright
    inc rdi
    dec rsi
    jmp .Lleft
.Lright:
    cmp ecx, 1
    je .Lcopy
.Lend:
    test rsi, rsi
    je .Lcopy
    movzx eax, byte ptr [rdi + rsi - 1]
    cmp eax, 32
    ja .Lcopy
    bt r8, rax
    jnc .Lcopy
    dec rsi
    jmp .Lend
.Lcopy:
    mov rax, rsi
    mov rcx, rsi
    mov rsi, rdi
    mov rdi, rdx
    rep movsb
    ret
.Llower:
    xor eax, eax
.Lloop:
    cmp rax, rsi
    je .Ldone
    movzx ecx, byte ptr [rdi + rax]
    lea r8d, [rcx - 65]
    cmp r8d, 25
    ja .Lstore
    add ecx, 32
.Lstore:
    mov byte ptr [rdx + rax], cl
    inc rax
    jmp .Lloop
.Lfallback:
    mov rax, -1
.Ldone:
    ret
# Emit a replacement for each maximal ill-formed prefix. A byte that
# cannot continue the current subsequence begins the next one.
.Lutf8:
    lea rsi, [rdi+rsi]
    mov r8, rdx
.Lunit:
    cmp rdi, rsi
    je .Lutfend
    movzx eax, byte ptr [rdi]
    inc rdi
    cmp eax, 128
    jae .Lwide
    mov [rdx], al
    inc rdx
    jmp .Lunit
.Lwide:
    cmp eax, 194
    jb .Lbad
    cmp eax, 244
    ja .Lbad
    cmp rdi, rsi
    je .Lbad
    mov r9, rdi
    movzx r10d, byte ptr [rdi]
    mov ecx, 1
    cmp eax, 224
    jb .Lcont
    mov ecx, 2
    jne .Lsurrogate
    cmp r10d, 160
    jb .Lbad
    jmp .Lcont
.Lsurrogate:
    cmp eax, 237
    jne .Lfour
    cmp r10d, 160
    jae .Lbad
    jmp .Lcont
.Lfour:
    cmp eax, 240
    jb .Lcont
    mov ecx, 3
    jne .Lupperbound
    cmp r10d, 144
    jb .Lbad
    jmp .Lcont
.Lupperbound:
    cmp eax, 244
    jne .Lcont
    cmp r10d, 144
    jae .Lbad
.Lcont:
    cmp rdi, rsi
    je .Lbad
    movzx r10d, byte ptr [rdi]
    sub r10d, 128
    cmp r10d, 63
    ja .Lbad
    inc rdi
    dec ecx
    jnz .Lcont
    dec r9
.Lvalid:
    mov al, [r9]
    mov [rdx], al
    inc r9
    inc rdx
    cmp r9, rdi
    jne .Lvalid
    jmp .Lunit
.Lbad:
    mov word ptr [rdx], 0xbfef
    mov byte ptr [rdx+2], 0xbd
    add rdx, 3
    jmp .Lunit
.Lutfend:
    mov rax, rdx
    sub rax, r8
    ret
.size fb_field, .-fb_field
.section .note.GNU-stack,"",@progbits
