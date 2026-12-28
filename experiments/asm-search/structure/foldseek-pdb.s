# SPDX-License-Identifier: GPL-3.0-only
# Linux x86-64. Assemble with GNU as, link directly with ld.
# Resolve both sibling executables via /proc/self/exe and pass only
# anonymous sealed token files to the aligner. The caller owns stdout.
.intel_syntax noprefix
.global _start
.section .rodata
self: .asciz "/proc/self/exe"
path_prefix: .ascii "/proc/self/fd/"
.equ prefix_len,.-path_prefix
name: .asciz "foldseek-tokens"
encoder: .asciz "pdb3di"
.equ nenc,.-encoder
aligner: .asciz "foldseek-align"
.equ nali,.-aligner
aa_arg: .asciz "--fd=3"
ss_arg: .asciz "--fd=4"
usage: .ascii "usage: foldseek-pdb THREADS TOP_K SCORE_FLOOR BIAS_0_OR_1 QUERY.pdb TARGET.pdb [TARGET2.pdb ...]\n"
.equ nusage,.-usage
bad: .ascii "foldseek-pdb: failed to create/seal token files or resolve sibling path\n"
.equ nbad,.-bad
bad_encoder: .ascii "foldseek-pdb: pdb3di failed; alignment was not started\n"
.equ nbad_encoder,.-bad_encoder
bad_align: .ascii "foldseek-pdb: cannot execute sibling foldseek-align\n"
.equ nbad_align,.-bad_align

.section .bss
.balign 16
path: .skip 4128
fds: .skip 16
names: .skip 128
align_args: .skip 80
status: .skip 4

.section .text
_start:
    mov r14,rsp
    mov rax,[r14]
    cmp rax,7
    jb .Lusage
    lea r13,[r14+rax*8+16]
    mov eax,89
    lea rdi,[self]
    lea rsi,[path]
    mov edx,4096
    syscall
    cmp rax,4096
    jae .Lbad
.Lslash:
    test eax,eax
    jz .Lbad
    dec eax
    cmp BYTE PTR [path+rax],'/'
    jne .Lslash
    lea r12,[path+rax+1]
    mov rdi,r12
    lea rsi,[encoder]
    mov ecx,nenc
    rep movsb

    # Q.aa, Q.ss, T.aa, T.ss. No pathname races or shared temporary files.
    xor ebx,ebx
.Lallocate:
    mov eax,319                     # memfd_create
    lea rdi,[name]
    mov esi,2                       # MFD_ALLOW_SEALING
    syscall
    cmp eax,3
    jl .Lbad
    mov [fds+rbx*4],eax
    inc ebx
    cmp ebx,4
    jb .Lallocate

    # When the CPU budget permits, run the two encoders concurrently.
    # They write disjoint memfds. Wait for both before sealing any data.
    mov rsi,[r14+16]
    xor ecx,ecx
.Lcount_cpu:
    movzx eax,byte ptr [rsi]
    test eax,eax
    jz .Lcpu_decoded
    sub eax,48
    cmp eax,9
    ja .Lusage
    imul ecx,ecx,10
    add ecx,eax
    cmp ecx,256
    ja .Lusage
    inc rsi
    jmp .Lcount_cpu
.Lcpu_decoded:
    test ecx,ecx
    jz .Lusage
    mov ebp,ecx
    xor ebx,ebx
    mov eax,57
    syscall
    test eax,eax
    js .Lbad
    jz .Lchild
    mov r15d,eax
    cmp ebp,1
    jne .Lstart_target
    mov edi,r15d
    call wait_encoder
    test eax,eax
    jnz .Lencoder_failed
    xor r15d,r15d
.Lstart_target:
    mov ebx,2
    mov eax,57
    syscall
    test eax,eax
    js .Lsecond_fork_failed
    jz .Lchild
    mov edi,eax
    call wait_encoder
    mov ebp,eax
    jmp .Ljoin_query
.Lsecond_fork_failed:
    mov ebp,1
.Ljoin_query:
    test r15d,r15d
    jz .Lcheck_encoders
    mov edi,r15d
    call wait_encoder
    or ebp,eax
.Lcheck_encoders:
    test ebp,ebp
    jnz .Lencoder_failed
    xor ebx,ebx
    mov ebp,4
.Lseal:
    mov edi,[fds+rbx*4]
    mov eax,72                      # fcntl(F_ADD_SEALS)
    mov esi,1033
    mov edx,15                      # SEAL | SHRINK | GROW | WRITE
    syscall
    test eax,eax
    jne .Lbad
    mov eax,8
    xor esi,esi
    mov edx,2
    syscall
    test rax,rax
    jle .Lencoder_failed
    mov eax,8
    xor esi,esi
    xor edx,edx
    syscall
    test rax,rax
    jne .Lbad
    mov eax,[fds+rbx*4]
    mov edi,ebx
    shl edi,5
    lea rdi,[names+rdi]
    call fd_name
    inc ebx
    dec ebp
    jnz .Lseal

    mov rdi,r12
    lea rsi,[aligner]
    mov ecx,nali
    rep movsb
    lea rdi,[path]
    lea rsi,[align_args]
    mov [rsi],rdi
    lea rax,[names+32]
    mov [rsi+8],rax
    lea rax,[names+96]
    mov [rsi+16],rax
    mov rax,[r14+16]
    mov [rsi+24],rax
    mov rax,[r14+24]
    mov [rsi+32],rax
    mov rax,[r14+32]
    mov [rsi+40],rax
    mov rax,[r14+40]
    mov [rsi+48],rax
    lea rax,[names]
    mov [rsi+56],rax
    lea rax,[names+64]
    mov [rsi+64],rax
    mov QWORD PTR [rsi+72],0
    mov rdx,r13
    mov eax,59                      # execve, preserve exit status and streams
    syscall
    lea rsi,[bad_align]
    mov edx,nbad_align
    jmp .Lerror

wait_encoder:
    mov eax,61                      # wait4, specific pid
    lea rsi,[status]
    xor edx,edx
    xor r10d,r10d
    syscall
    cmp eax,-4
    je wait_encoder
    cmp eax,edi
    jne .Lwait_error
    mov eax,[status]
    ret
.Lwait_error:
    mov eax,1
    ret

.Lchild:
    # Descriptors increase in allocation order. Replacing 3 before 4
    # cannot clobber the second source. dup2(x,x) is valid.
    mov edi,[fds+rbx*4]
    mov esi,3
    mov eax,33
    syscall
    cmp eax,3
    jne .Lchild_error
    mov edi,[fds+rbx*4+4]
    mov esi,4
    mov eax,33
    syscall
    cmp eax,4
    jne .Lchild_error

    # Reuse the private argv copy from fork, including all target pointers.
    lea rsi,[r14+32]
    test ebx,ebx
    jnz .Lprepare
    lea rsi,[r14+24]
    mov QWORD PTR [r14+56],0
.Lprepare:
    lea rdi,[path]
    mov [rsi],rdi
    lea rax,[aa_arg]
    mov [rsi+8],rax
    lea rax,[ss_arg]
    mov [rsi+16],rax
    mov rdx,r13
    mov eax,59
    syscall
.Lchild_error:
    mov edi,126
    jmp .Lexit

# eax = descriptor, rdi = 32-byte destination.
fd_name:
    lea rsi,[path_prefix]
    mov ecx,prefix_len
    rep movsb
    mov r8d,10
    xor ecx,ecx
.Lsplit:
    xor edx,edx
    div r8d
    add dl,'0'
    push rdx
    inc ecx
    test eax,eax
    jnz .Lsplit
.Lappend:
    pop rax
    stosb
    dec ecx
    jnz .Lappend
    xor eax,eax
    stosb
    ret

.Lusage:
    lea rsi,[usage]
    mov edx,nusage
    jmp .Lerror
.Lencoder_failed:
    lea rsi,[bad_encoder]
    mov edx,nbad_encoder
    jmp .Lerror
.Lbad:
    lea rsi,[bad]
    mov edx,nbad
.Lerror:
    mov edi,2
    mov eax,1
    syscall
    mov edi,2
.Lexit:
    mov eax,60
    syscall
    ud2
.section .note.GNU-stack,"",@progbits
