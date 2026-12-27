.intel_syntax noprefix
# System V AMD64. No calls, no scratch storage, no unbounded vector loads.
.text
.global fb_rank, fb_compare
# uint64_t fb_rank(const uint8_t *p, size_t n)
# Encode the first eight bytes of a natural key, high byte first.
# A saturated length ends the key. Equal keys always need fb_compare.
.balign 16
fb_rank:
    add rsi, rdi
    xor eax, eax
    mov ecx, 64
.Ltoken:
    cmp rdi, rsi
    jae .Lrankret
    movzx edx, byte ptr [rdi]
    lea r8d, [rdx-48]
    cmp r8d, 9
    jbe .Lnumeric
    sub ecx, 8
    shl rdx, cl
    or rax, rdx
    inc rdi
    test ecx, ecx
    jnz .Ltoken
.Lrankret:
    ret
.Lnumeric:
    mov r8, rdi
.Lzero:
    cmp byte ptr [rdi], 48
    jne .Lsig
    inc rdi
    cmp rdi, rsi
    jb .Lzero
.Lsig:
    neg r8
    add r8, rdi                     # leading zero count
    mov r9, rdi
.Ldigits:
    cmp rdi, rsi
    jae .Lenddigits
    movzx edx, byte ptr [rdi]
    sub edx, 48
    cmp edx, 9
    ja .Lenddigits
    inc rdi
    jmp .Ldigits
.Lenddigits:
    mov r10, rdi
    sub r10, r9
    sub ecx, 8
    lea rdx, [r10+48]
    cmp r10, 9
    jb .Llen
    mov edx, 57
    shl rdx, cl
    or rax, rdx
    test ecx, ecx
    jz .Lrankret
    sub ecx, 8
    lea rdx, [r10-9]
    cmp rdx, 255
    jae .Lsat
.Llen:
    shl rdx, cl
    or rax, rdx
.Lprefix:
    test ecx, ecx
    jz .Lrankret
    sub ecx, 8
    cmp r9, rdi
    jae .Lpadding
    movzx edx, byte ptr [r9]
    inc r9
    shl rdx, cl
    or rax, rdx
    jmp .Lprefix
.Lpadding:
    cmp r8, 255
    jae .Lsat
    shl r8, cl
    or rax, r8
    test ecx, ecx
    jnz .Ltoken
    ret
.Lsat:
    mov edx, 255
    shl rdx, cl
    or rax, rdx
    ret

# int fb_compare(const uint8_t *a, size_t na, const uint8_t *b, size_t nb)
# Result sign only. Equal runs always consume identical bytes. Skip equal
# blocks, then inspect the complete numeric run touching the first difference.
.balign 16
fb_compare:
    mov r8, rsi
    cmp r8, rcx
    cmova r8, rcx
    xor eax, eax
    cmp r8, 16
    jb .Lcmp_tail
    sub r8, 16
.Lcmp_vec:
    movdqu xmm0, [rdi+rax]
    movdqu xmm1, [rdx+rax]
    pcmpeqb xmm0, xmm1
    pmovmskb r9d, xmm0
    xor r9d, 65535
    jnz .Ldiffmask
    add rax, 16
    cmp rax, r8
    jbe .Lcmp_vec
    add r8, 16
.Lcmp_tail:
    cmp rax, r8
    je .Llength
    movzx r9d, byte ptr [rdi+rax]
    cmp r9b, [rdx+rax]
    jne .Ldiff
    inc rax
    jmp .Lcmp_tail
.Llength:
    cmp rsi, rcx
    jmp .Lsign
.Ldiffmask:
    bsf r9d, r9d
    add rax, r9
.Ldiff:
    movzx r8d, byte ptr [rdi+rax]
    movzx r9d, byte ptr [rdx+rax]
    sub r8d, 48
    sub r9d, 48
    cmp r8d, 9
    seta r10b
    cmp r9d, 9
    seta r11b
    test r10b, r11b
    jnz .Lbyte
    cmp r10b, r11b
    je .Lrewind
    test rax, rax
    jz .Lbyte
    movzx eax, byte ptr [rdi+rax-1]
    sub eax, 48
    cmp eax, 9
    ja .Lbyte
    # Only one side extends the shared number. It sorts last.
    cmp r11b, r10b
    jmp .Lsign
.Lbyte:
    mov eax, r8d
    sub eax, r9d
    ret
# Both mismatching bytes are digits. For equal suffix widths the
# first difference decides the value, including any leading zero.
.Lrewind:
    mov [rsp-8], rax
    lea r10, [rax+1]
    mov r11, r10
.Laend:
    cmp r10, rsi
    jae .Lbend
    movzx eax, byte ptr [rdi+r10]
    sub eax, 48
    cmp eax, 9
    ja .Lbend
    inc r10
    jmp .Laend
.Lbend:
    cmp r11, rcx
    jae .Lwidth
    movzx esi, byte ptr [rdx+r11]
    sub esi, 48
    cmp esi, 9
    ja .Lwidth
    inc r11
    jmp .Lbend
.Lwidth:
    cmp r10, r11
    je .Lbyte
    cmovb r8d, r9d
    test r8d, r8d
    jnz .Lbywidth
    # Extra digits headed by zero can reverse width ordering only if
    # the common numeric prefix is empty or consists entirely of zeros.
    mov rax, [rsp-8]
    mov rsi, rax
.Lprevious:
    test rsi, rsi
    jz .Lmaybe
    dec rsi
    movzx ecx, byte ptr [rdi+rsi]
    sub ecx, 48
    jz .Lprevious
    cmp ecx, 9
    jbe .Lbywidth
.Lmaybe:
    mov r8, rax
    mov r9, rax
.Laz:
    cmp r8, r10
    jae .Lbz
    cmp byte ptr [rdi+r8], 48
    jne .Lbz
    inc r8
    jmp .Laz
.Lbz:
    cmp r9, r11
    jae .Lsiglen
    cmp byte ptr [rdx+r9], 48
    jne .Lsiglen
    inc r9
    jmp .Lbz
.Lsiglen:
    mov rax, r10
    sub rax, r8
    mov rsi, r11
    sub rsi, r9
    cmp rax, rsi
    jne .Lsign
.Llex:
    cmp r8, r10
    jae .Lbywidth
    movzx ecx, byte ptr [rdi+r8]
    cmp cl, [rdx+r9]
    jne .Lsign
    inc r8
    inc r9
    jmp .Llex
.Lbywidth:
    cmp r10, r11
.Lsign:
    seta al
    sbb al, 0
    movsx eax, al
    ret
.section .note.GNU-stack,"",@progbits
