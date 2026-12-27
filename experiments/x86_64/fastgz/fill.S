# Linux x86-64, System V ABI.
# int x64_fill_block(int fd, void *dst, size_t capacity, size_t *written)
# Return 0 on full block or EOF, negative Linux errno on failure.
# *written always reports the initialized prefix, including on failure.
.text
.globl x64_fill_block
.hidden x64_fill_block
.type x64_fill_block,@function
x64_fill_block:
    mov %rcx, %r8                  # syscall overwrites rcx and r11
    xor %r9d, %r9d                # cumulative bytes read
    test %rdx, %rdx
    jz .Lfull
.Lread:
    xor %eax, %eax                # SYS_read(fd, dst, remaining)
    syscall
    test %rax, %rax
    jz .Ldone                     # EOF
    js .Lerror
    add %rax, %rsi
    add %rax, %r9
    sub %rax, %rdx
    jne .Lread
.Lfull:
    xor %eax, %eax
.Ldone:
    mov %r9, (%r8)
    ret
.Lerror:
    cmp $-4, %rax                 # -EINTR
    je .Lread
    jmp .Ldone
.size x64_fill_block, .-x64_fill_block
.section .note.GNU-stack,"",@progbits
