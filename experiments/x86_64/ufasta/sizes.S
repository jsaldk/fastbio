.intel_syntax noprefix
# One regular input, fixed single-worker operation. Count bytes other than LF.
# usage: sizes [-H] [-i] FILE
.section .bss
flags: .skip 1
.text
.global _start
_start:
    mov rcx, [rsp]
    sub rcx, 2
    jb fb_unsupported
    lea rsi, [rsp+16]
    jmp .Largs
.Larg:
    mov rdi, [rsi]
    cmp byte ptr [rdi], '-'
    jne fb_unsupported
    mov al, [rdi+1]
    test al, al
    je fb_unsupported
    cmp byte ptr [rdi+2], 0
    jne fb_unsupported
    cmp al, 'H'
    jne .Lindex
    or byte ptr [rip+flags], 1
    jmp .Lmore
.Lindex:
    cmp al, 'i'
    jne fb_unsupported
    or byte ptr [rip+flags], 2
.Lmore:
    add rsi, 8
    dec rcx
.Largs:
    test rcx, rcx
    jnz .Larg
    mov rdi, [rsi]
    call fb_map
    mov rdi, r12
.Lseek:
    cmp rdi, r13
    jae fb_done
    cmp byte ptr [rdi], '>'
    je .Lheader
    call fb_line
    jmp .Lseek
.Lheader:
    lea rsi, [rdi+1]
    call fb_line
    mov rbp, rdi                     # first byte after the header
    test byte ptr [rip+flags], 1
    jz .Lbody
    call fb_word
    sub rdx, rsi
    call fb_emit
    mov byte ptr [r15], ' '
    inc r15
    mov rdi, rbp
.Lbody:
    xor ebx, ebx
.Llines:
    cmp rdi, r13
    jae .Lcount
    cmp byte ptr [rdi], '>'
    je .Lcount
    sub rbx, rdi
    call fb_line
    add rbx, rax
    jmp .Llines
.Lcount:
    mov r14, rdi                    # next record or EOF
    lea rax, [rip+fb_limit-64]
    cmp r15, rax
    jbe .Lnumber
    call fb_flush
.Lnumber:
    mov rdi, r15
    mov rsi, rbx
    call fb_u64
    add r15, rax
    test byte ptr [rip+flags], 2
    jz .Lterm
    mov byte ptr [r15], ' '
    lea rdi, [r15+1]
    mov rsi, rbp
    sub rsi, r12
    call fb_u64
    lea r15, [r15+rax+1]
    mov byte ptr [r15], ' '
    lea rdi, [r15+1]
    mov rsi, r14
    sub rsi, r12
    call fb_u64
    lea r15, [r15+rax+1]
.Lterm:
    mov byte ptr [r15], 10
    inc r15
    mov rdi, r14
    cmp rdi, r13
    jb .Lheader
    jmp fb_done
.section .note.GNU-stack,"",@progbits
