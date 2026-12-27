# Linux x86-64 System V ABI. No CUDA runtime, C/C++ code or host framework.
# stdin: 768 bytes of little-endian FP16. stdout: 512 bytes of FP32.
.intel_syntax noprefix
.section .rodata
.balign 16
ptx: .incbin "tile.ptx"
     .byte 0
name: .asciz "tile"
.section .data
.balign 8
args: .quad allocation
.section .bss
.balign 16
buffer: .skip 769
.balign 8
allocation: .skip 8
context: .skip 8
module: .skip 8
kernel: .skip 8
device: .skip 4

.macro driver fn
    call \fn@PLT
    test eax, eax
    jnz .cuda_error
.endm

.text
.globl _start
_start:
    # A finite file or closed pipe is required. Reject short or extra input.
    lea rsi, [rip+buffer]
    mov edx, 769
.read:
    xor eax, eax
    xor edi, edi
    syscall
    cmp rax, -4
    je .read
    test rax, rax
    js .io_error
    jz .eof
    add rsi, rax
    sub rdx, rax
    jnz .read
    jmp .io_error
.eof:
    cmp edx, 1
    jne .io_error

    xor edi, edi
    driver cuInit
    lea rdi, [rip+device]
    xor esi, esi
    driver cuDeviceGet
    lea rdi, [rip+context]
    mov esi, [rip+device]
    driver cuDevicePrimaryCtxRetain
    mov rdi, [rip+context]
    driver cuCtxSetCurrent
    lea rdi, [rip+module]
    lea rsi, [rip+ptx]
    driver cuModuleLoadData
    lea rdi, [rip+kernel]
    mov rsi, [rip+module]
    lea rdx, [rip+name]
    driver cuModuleGetFunction
    lea rdi, [rip+allocation]
    mov esi, 1280
    driver cuMemAlloc_v2
    mov rdi, [rip+allocation]
    lea rsi, [rip+buffer]
    mov edx, 768
    driver cuMemcpyHtoD_v2

    # cuLaunchKernel(f, 1,1,1, 32,1,1, 0, NULL, args, NULL)
    sub rsp, 8                  # align to 16 before CALL
    push 0
    lea rax, [rip+args]
    push rax
    push 0
    push 0
    push 1
    mov rdi, [rip+kernel]
    mov esi, 1
    mov edx, 1
    mov ecx, 1
    mov r8d, 32
    mov r9d, 1
    driver cuLaunchKernel
    add rsp, 48
    driver cuCtxSynchronize
    lea rdi, [rip+buffer]
    mov rsi, [rip+allocation]
    add rsi, 768
    mov edx, 512
    driver cuMemcpyDtoH_v2
    mov rdi, [rip+allocation]
    driver cuMemFree_v2
    mov rdi, [rip+module]
    driver cuModuleUnload
    xor edi, edi
    driver cuCtxSetCurrent
    mov edi, [rip+device]
    driver cuDevicePrimaryCtxRelease_v2

    lea rsi, [rip+buffer]
    mov edx, 512
.write:
    mov edi, 1
    mov eax, 1
    syscall
    cmp rax, -4
    je .write
    test rax, rax
    jle .io_error
    add rsi, rax
    sub rdx, rax
    jnz .write
    xor edi, edi
    jmp .exit
.io_error:
    mov edi, 1
    jmp .exit
.cuda_error:
    mov edi, 2
.exit:
    mov eax, 231                 # exit_group, including driver threads
    syscall
.section .note.GNU-stack,"",@progbits
