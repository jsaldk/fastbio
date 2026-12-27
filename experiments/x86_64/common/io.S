.intel_syntax noprefix
# Linux x86-64. Private ABI for the single-file commands.
# r12 = file base, r13 = end, r15 = next free byte in stdout buffer.
.section .bss
.balign 64
fb_buf: .skip 1048576
.global fb_limit
fb_limit:
.balign 16
fb_stat: .skip 144
path_arg: .skip 8
.global fb_sort_mode
fb_sort_mode: .skip 1
.section .rodata
.balign 8
ignpipe: .quad 1,0,0,0
asc_open: .asciz "[ERRO] open "
asc_size: .asciz "Error: "
asc_write: .asciz "[ERRO] write error: "
asc_flush: .asciz "[ERRO] flush error: "
asc_missing: .asciz ": No such file or directory (os error 2)\n"
asc_full: .asciz "No space left on device (os error 28)\n"
asc_pipe: .asciz "Broken pipe (os error 32)\n"
.balign 16
lf: .fill 16,1,10
.text
.global fb_map, fb_line, fb_word, fb_emit, fb_flush, fb_done, fb_unsupported, fb_ioerr
# rdi is a NUL-terminated filename. Regular files must remain stable.
fb_map:
    mov [rip+path_arg], rdi
    mov eax, 13                     # rt_sigaction(SIGPIPE, SIG_IGN)
    mov edi, 13
    lea rsi, [rip+ignpipe]
    xor edx, edx
    mov r10d, 8
    syscall
    test rax, rax
    js fb_ioerr
    mov rdi, [rip+path_arg]
    lea r15, [rip + fb_buf]
    mov eax, 2
    mov esi, 0x900                 # O_NONBLOCK | O_NOCTTY
    xor edx, edx
    syscall
    test rax, rax
    js .Lopen_failed
    mov r8, rax
    mov rdi, rax
    mov eax, 5
    lea rsi, [rip + fb_stat]
    syscall
    test rax, rax
    js fb_ioerr
    mov eax, [rsi+24]
    and eax, 0xf000
    cmp eax, 0x8000
    jne fb_unsupported
    mov rsi, [rsi+48]
    test rsi, rsi
    jz fb_done
    mov eax, 9
    xor edi, edi
    mov edx, 1
    mov r10d, 2
    xor r9d, r9d
    syscall
    test rax, rax
    js fb_ioerr
    mov r12, rax
    lea r13, [rax+rsi]
    cmp rsi, 2
    jb .Lmapped
    cmp word ptr [r12], 0x8b1f
    je fb_unsupported
.Lmapped:
    ret

# rdi points to a line. Return rax at LF or EOF and rdi at next byte or EOF.
# Only load complete vectors inside the mapping.
.balign 16
fb_line:
    movdqa xmm1, [rip+lf]
    lea rcx, [r13-16]
.Lscan:
    cmp rdi, rcx
    ja .Ltail
    movdqu xmm0, [rdi]
    pcmpeqb xmm0, xmm1
    pmovmskb eax, xmm0
    test eax, eax
    jnz .Lfound
    add rdi, 16
    jmp .Lscan
.Lfound:
    bsf eax, eax
    add rdi, rax
.Lnl:
    mov rax, rdi
    inc rdi
    ret
.Ltail:
    cmp rdi, r13
    jae .Leof
    cmp byte ptr [rdi], 10
    je .Lnl
    inc rdi
    jmp .Ltail
.Leof:
    mov rax, rdi
    ret

# End of the first word of [rsi, rax) in rdx. Do not treat other bytes as spaces.
fb_word:
    mov rdx, rsi
.Lword:
    cmp rdx, rax
    jae .Lend
    movzx ecx, byte ptr [rdx]
    cmp ecx, 32
    je .Lend
    cmp ecx, 9
    je .Lend
    cmp ecx, 13
    je .Lend
    inc rdx
    jmp .Lword
.Lend:
    ret

# Append rdx bytes at rsi. Return with at least 64 bytes spare.
# Preserves r8-r10 and callee-saved registers except the output cursor r15.
fb_emit:
    lea rax, [rip+fb_limit-64]
    sub rax, r15
    jb .Lslow
    cmp rdx, rax
    ja .Lslow
    # Copy short lines with bounded loads. The tail may overlap the head.
    cmp rdx, 16
    jb .Lbulk
    cmp rdx, 64
    ja .Lbulk
    movdqu xmm0, [rsi]
    movdqu xmm1, [rsi+rdx-16]
    movdqu [r15], xmm0
    movdqu [r15+rdx-16], xmm1
    cmp rdx, 32
    jbe .Lcopied
    movdqu xmm0, [rsi+16]
    movdqu xmm1, [rsi+rdx-32]
    movdqu [r15+16], xmm0
    movdqu [r15+rdx-32], xmm1
.Lcopied:
    add r15, rdx
    ret
.Lbulk:
    mov rdi, r15
    mov rcx, rdx
    rep movsb
    mov r15, rdi
    ret
.Lslow:
    push rsi
    push rdx
    call fb_flush
    pop rdx
    pop rsi
    cmp rdx, 1048512
    jbe fb_emit
    jmp .Lwrite
fb_flush:
    lea rsi, [rip+fb_buf]
    mov rdx, r15
    mov r15, rsi
    sub rdx, rsi
    jz .Lret
.Lwrite:
    mov eax, 1
    mov edi, 1
    syscall
    cmp rax, -4
    je .Lwrite
    test rax, rax
    jle .Lwrite_failed
    add rsi, rax
    sub rdx, rax
    jnz .Lwrite
.Lret:
    ret

# Format the common missing-file and output errors like the two CLIs.
# fb_sort_mode = 1 until the last flush, 2 during that flush.
.Lopen_failed:
    cmp rax, -2
    jne fb_ioerr
    lea rsi, [rip+asc_size]
    cmp byte ptr [rip+fb_sort_mode], 0
    je .Lopen_diag
    lea rsi, [rip+asc_open]
.Lopen_diag:
    call .Ldiagnostic
    mov rsi, [rip+path_arg]
    call .Ldiagnostic
    lea rsi, [rip+asc_missing]
    jmp .Lerror_end
.Lwrite_failed:
    lea rbp, [rip+asc_full]
    cmp rax, -28
    je .Lprefix
    cmp rax, -32
    jne fb_ioerr
    lea rbp, [rip+asc_pipe]
.Lprefix:
    lea rsi, [rip+asc_size]
    cmp byte ptr [rip+fb_sort_mode], 0
    je .Lout_diag
    lea rsi, [rip+asc_write]
    cmp byte ptr [rip+fb_sort_mode], 2
    jne .Lout_diag
    lea rsi, [rip+asc_flush]
.Lout_diag:
    call .Ldiagnostic
    mov rsi, rbp
.Lerror_end:
    call .Ldiagnostic
    mov edi, 1
    jmp .Lexit
.Ldiagnostic:
    xor edx, edx
.Luntil_zero:
    cmp byte ptr [rsi+rdx], 0
    je .Lsend
    inc rdx
    jmp .Luntil_zero
.Lsend:
    mov eax, 1
    mov edi, 2
    syscall
    cmp rax, -4
    je .Lsend
    test rax, rax
    jle .Lret
    add rsi, rax
    sub rdx, rax
    jnz .Lsend
    ret
fb_done:
    cmp byte ptr [rip+fb_sort_mode], 0
    je .Lfinal
    mov byte ptr [rip+fb_sort_mode], 2
.Lfinal:
    call fb_flush
    xor edi, edi
    jmp .Lexit
fb_unsupported:
    mov edi, 64
    jmp .Lexit
fb_ioerr:
    mov edi, 74
.Lexit:
    mov eax, 60
    syscall
    ud2
.section .note.GNU-stack,"",@progbits
