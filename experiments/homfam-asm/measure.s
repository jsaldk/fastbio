# Run one command, emitting Linux wait4 ru_maxrss (u64 KiB) to fd 2.
# A fresh tiny ELF forks the measured child so its high-water mark cannot
# include the memory occupied by the fixture generator before exec.
.intel_syntax noprefix
.section .text
.global _start
_start:
    cmp qword ptr [rsp], 2
    jne fail
    mov eax, 57                  # fork
    syscall
    test rax, rax
    js fail
    jz child
    mov rdi, rax
    sub rsp, 160
    mov rsi, rsp
    xor edx, edx
    lea r10, [rsp + 16]
again:
    mov eax, 61                  # wait4(pid, status, 0, rusage)
    syscall
    cmp rax, -4
    je again
    test rax, rax
    js fail
    cmp dword ptr [rsp], 0
    jne fail
    mov eax, 1
    mov edi, 2
    lea rsi, [rsp + 16 + 32]
    mov edx, 8
    syscall
    cmp rax, 8
    jne fail
    xor edi, edi
    jmp done
child:
    mov rdi, [rsp + 16]
    lea rsi, [rsp + 16]
    lea rdx, [rsp + 32]
    mov eax, 59                  # execve(argv[1], argv+1, envp)
    syscall
fail:
    mov edi, 1
done:
    mov eax, 60
    syscall
.section .note.GNU-stack,"",@progbits
