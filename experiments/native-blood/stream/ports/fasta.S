# Linux x86-64-v3. One plain, stable FASTA. Build with LENGTHS for
# seqkit fx2tab -n -i -l, otherwise seqtk seq -C -l 0. No libc.
# r12 = next file offset, r13 = input end, r14 = cursor, r15 = output
# cursor, rbx = record length, ebp = parser state across reads/windows.
.intel_syntax noprefix
.ifndef BLOCK
.set BLOCK, 524288
.endif
.ifdef WINDOW
.if (BLOCK % 4096) || (BLOCK < 4096)
.error "mapped blocks require whole pages"
.endif
.endif
.set OUT, 131072
.set BOL, 0
.set NEWID, 1
.set NAME, 2
.set COMMENT, 3
.set BODY, 4
.set CR, 5
.set FIRST, 6

.bss
.balign 4096
input: .skip BLOCK
.balign 64
output: .skip OUT
statbuf: .skip 144
fd: .skip 4
.section .rodata
alphabet: .byte 32, 97, 25, 10, 13
.text
.global _start
_start:
    cmp qword ptr [rsp], 2
    jne .Lbad
    mov eax, 2
    mov rdi, [rsp+16]
    mov esi, 0x900
    xor edx, edx
    syscall
    test rax, rax
    js .Lio
    mov [rip+fd], eax
    mov edi, eax
    mov eax, 5
    lea rsi, [rip+statbuf]
    syscall
    test rax, rax
    js .Lio
    mov eax, [rsi+24]
    and eax, 0xf000
    cmp eax, 0x8000
    jne .Lbad
.ifdef SEQUENTIAL
    mov eax, 221
    mov edi, [rip+fd]
    xor esi, esi
    xor edx, edx
    mov r10d, 2
    syscall
    test rax, rax
    jnz .Lio
.endif
    vpbroadcastb ymm8, byte ptr [rip+alphabet]
    vpbroadcastb ymm9, byte ptr [rip+alphabet+1]
    vpbroadcastb ymm10, byte ptr [rip+alphabet+2]
    vpbroadcastb ymm11, byte ptr [rip+alphabet+3]
    vpbroadcastb ymm12, byte ptr [rip+alphabet+4]
    xor r12d, r12d
    lea r15, [rip+output]
    mov ebp, FIRST
    xor ebx, ebx
.Lrefill:
    lea r14, [rip+input]
.ifdef WINDOW
    mov rsi, [rip+statbuf+48]
    sub rsi, r12
    jz .Leof
    js .Lio
    cmp rsi, BLOCK
    jbe .Lmap
    mov esi, BLOCK
.Lmap:
    mov eax, 9
    mov rdi, r14
    mov edx, 1
    mov r10d, 0x12
    mov r8d, [rip+fd]
    mov r9, r12
    syscall
    cmp rax, r14
    jne .Lio
    add r12, rsi
    lea r13, [r14+rsi]
.else
.Lretry:
    xor eax, eax
    mov edi, [rip+fd]
    mov rsi, r14
    mov edx, BLOCK
    syscall
    cmp rax, -4
    je .Lretry
    test rax, rax
    js .Lio
    jz .Leof
    add r12, rax
    lea r13, [r14+rax]
.endif
.Lstep:
    cmp r14, r13
    je .Lrefill
    lea rax, [rip+output+OUT-32]
    cmp r15, rax
    jbe .Ldispatch
    call .Lflush
.Ldispatch:
    movzx eax, byte ptr [r14]
    cmp ebp, BODY
    je .Lbody
    cmp ebp, COMMENT
    je .Lcomment
    cmp ebp, NAME
    je .Lname
    cmp ebp, NEWID
    je .Lid
    cmp ebp, CR
    je .Lneed_lf
    cmp al, 62
    jne .Lline
    cmp ebp, FIRST
    je .Lheader
    call .Lfinish
.Lheader:
.ifndef LENGTHS
    mov byte ptr [r15], 62
    inc r15
.endif
    xor ebx, ebx
    mov ebp, NEWID
    jmp .Lconsume
.Lline:
    cmp ebp, FIRST
    je .Lbad
    mov ebp, BODY
.Lbody:
    # Validate a whole vector as ASCII letters. Preserve input case.
    # A speculative store never advances past the first delimiter.
    lea rdx, [r14+32]
    cmp rdx, r13
    ja .Lscalar
    vmovdqu ymm0, [r14]
    vpor ymm1, ymm0, ymm8
    vpsubb ymm1, ymm1, ymm9
    vpminub ymm2, ymm1, ymm10
    vpcmpeqb ymm2, ymm2, ymm1
    vpmovmskb edx, ymm2
    not edx
    tzcnt edx, edx
    test edx, edx
    jz .Lnewline
.ifndef LENGTHS
    vmovdqu [r15], ymm0
    add r15, rdx
.endif
    add rbx, rdx
    add r14, rdx
    jmp .Lstep
.Lscalar:
    mov edx, eax
    or edx, 32
    sub edx, 97
    cmp edx, 25
    ja .Lnewline
.ifndef LENGTHS
    mov [r15], al
    inc r15
.endif
    inc rbx
    jmp .Lconsume

.Lname:
    cmp al, 32
    je .Lseparator
    cmp al, 9
    je .Lseparator
    cmp al, 13
    je .Lseparator
    cmp al, 10
    je .Lseparator
.Lid:
    cmp al, 33
    jb .Lbad
    cmp al, 126
    ja .Lbad
    mov [r15], al
    inc r15
    mov ebp, NAME
    jmp .Lconsume
.Lseparator:
.ifdef LENGTHS
    mov byte ptr [r15], 9
.else
    mov byte ptr [r15], 10
.endif
    inc r15
    mov ebp, COMMENT
.Lcomment:
    lea rdx, [r14+32]
    cmp rdx, r13
    ja .Lshort_comment
    vpcmpeqb ymm1, ymm11, [r14]
    vpcmpeqb ymm2, ymm12, [r14]
    vpor ymm1, ymm1, ymm2
    vpmovmskb edx, ymm1
    tzcnt edx, edx
    test edx, edx
    jz .Lnewline
    add r14, rdx
    jmp .Lstep
.Lshort_comment:
    cmp al, 10
    je .Lnewline
    cmp al, 13
    jne .Lconsume
.Lnewline:
    cmp al, 13
    jne .Lneed_lf
    mov ebp, CR
    jmp .Lconsume
.Lneed_lf:
    cmp al, 10
    jne .Lbad
    mov ebp, BOL
.Lconsume:
    inc r14
    jmp .Lstep

.Leof:
    cmp ebp, BODY
    je .Llast
    cmp ebp, BOL
    jne .Lbad
.Llast:
    call .Lfinish
    call .Lflush
    xor edi, edi
    jmp .Lexit
.Lfinish:
    test rbx, rbx
    jz .Lbad
    lea rax, [rip+output+OUT-21]
    cmp r15, rax
    jbe .Lemit
    call .Lflush
.Lemit:
.ifdef LENGTHS
    mov rdi, r15
    mov rsi, rbx
    call fb_u64
    add r15, rax
.endif
    mov byte ptr [r15], 10
    inc r15
    ret

.Lflush:
    lea rsi, [rip+output]
    mov rdx, r15
    mov r15, rsi
    sub rdx, rsi
    jz .Lreturn
.Lwrite:
    mov eax, 1
    mov edi, 1
    syscall
    cmp rax, -4
    je .Lwrite
    test rax, rax
    jle .Lio
    add rsi, rax
    sub rdx, rax
    jnz .Lwrite
.Lreturn:
    ret
.Lbad:
    mov edi, 64
    jmp .Lexit
.Lio:
    mov edi, 74
.Lexit:
    mov eax, 60
    syscall
    ud2
.section .note.GNU-stack,"",@progbits
