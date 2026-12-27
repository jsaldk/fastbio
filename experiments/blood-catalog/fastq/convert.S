# Linux x86-64, GNU as. Standalone FASTQ to unwrapped FASTA.
# Immutable regular input, a single output write loop after full validation.
.intel_syntax noprefix
.section .rodata
.balign 16
lf: .fill 16, 1, 10
kit: .asciz "fq2fa"
tk: .asciz "seq"
flag: .asciz "-A"

.text
.globl _start
_start:
    cld
    mov rsi, [rsp+16]
    cmp qword ptr [rsp], 3
    je .kit
    cmp qword ptr [rsp], 4
    jne .usage
    lea rdi, [rip+tk]
    mov ecx, 4
    repe cmpsb
    jne .usage
    mov rsi, [rsp+24]
    lea rdi, [rip+flag]
    mov ecx, 3
    repe cmpsb
    jne .usage
    mov rdi, [rsp+32]
    jmp .open
.kit:
    lea rdi, [rip+kit]
    mov ecx, 6
    repe cmpsb
    jne .usage
    mov rdi, [rsp+24]
.open:
    mov eax, 2                    # open, O_RDONLY | O_NONBLOCK
    mov esi, 2048
    xor edx, edx
    syscall
    test rax, rax
    js .bad
    mov r8, rax
    sub rsp, 160
    mov edi, eax
    mov rsi, rsp
    mov eax, 5                    # fstat
    syscall
    test rax, rax
    js .bad
    mov eax, [rsp+24]
    and eax, 0xf000
    cmp eax, 0x8000
    jne .bad
    mov rbx, [rsp+48]
    test rbx, rbx
    jz .ok
    js .bad
    mov eax, 9                    # mmap input private, read-only
    xor edi, edi
    mov rsi, rbx
    mov edx, 1
    mov r10d, 2
    xor r9d, r9d
    syscall
    test rax, rax
    js .bad
    mov r12, rax
    lea r13, [rax+rbx]            # one past mapped bytes
    mov edi, r8d
    mov eax, 3                    # close
    syscall
    mov eax, 9                    # output length never exceeds input
    xor edi, edi
    mov rsi, rbx
    mov edx, 3
    mov r10d, 34
    mov r8, -1
    xor r9d, r9d
    syscall
    test rax, rax
    js .bad
    mov r14, rax                  # output base
    mov r15, rax                  # output cursor
    movdqa xmm1, [rip+lf]
.record:
    cmp r12, r13
    jae .publish
    cmp byte ptr [r12], 64
    jne .bad
    lea rsi, [r12+1]
    call .newline
    cmp rsi, r13
    je .bad
    lea rdx, [r12+1]
    cmp rsi, rdx
    je .bad
    cmp byte ptr [rsi-1], 13
    je .bad
    inc rsi
    mov r8, rsi                   # first sequence byte
    call .newline
    cmp rsi, r8
    je .bad
    lea r9, [rsi+1]               # plus line
    cmp r9, r13
    jae .bad
    cmp byte ptr [rsi-1], 13
    je .bad
    cmp byte ptr [r9], 43
    jne .bad
    mov rbx, rsi
    sub rbx, r8                   # expected quality length
    mov rsi, r9
    call .newline
    cmp rsi, r13
    je .bad
    inc rsi
    mov r8, rsi
    call .newline
    mov rax, rsi
    sub rax, r8
    cmp rax, rbx
    jne .bad
    mov rdx, rsi
    cmp rdx, r13
    je .emit
    inc rdx
.emit:
    mov rdi, r15
    mov al, 62
    stosb
    lea rsi, [r12+1]
    mov rcx, r9
    sub rcx, rsi
    rep movsb
    mov r15, rdi
    mov r12, rdx
    jmp .record

# Return the first LF or end pointer. Never load across the input boundary.
.newline:
    mov rax, r13
    sub rax, rsi
    cmp rax, 16
    jb .tail
    movdqu xmm0, [rsi]
    pcmpeqb xmm0, xmm1
    pmovmskb eax, xmm0
    test eax, eax
    jnz .found
    add rsi, 16
    jmp .newline
.found:
    bsf eax, eax
    add rsi, rax
    ret
.tail:
    cmp rsi, r13
    je .done
    cmp byte ptr [rsi], 10
    je .done
    inc rsi
    jmp .tail
.done:
    ret

.publish:
    mov rsi, r14
    mov rdx, r15
    sub rdx, r14
.write:
    mov eax, 1
    mov edi, 1
    syscall
    cmp rax, -4
    je .write
    test rax, rax
    jle .bad
    add rsi, rax
    sub rdx, rax
    jnz .write
.ok:
    xor edi, edi
    jmp .exit
.usage:
    mov edi, 2
    jmp .exit
.bad:
    mov edi, 1
.exit:
    mov eax, 60
    syscall
.section .note.GNU-stack,"",@progbits
