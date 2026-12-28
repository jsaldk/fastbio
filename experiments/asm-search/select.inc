# Stable counting sort inside a window, followed by a bounded two-way merge.
# A hit excluded from a window's top K cannot be in the global top K.
reduce:
    push rbp
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12, rdi
    mov r13, rdi
    imul r13, [rip+tdb+DB_N]
    add r13, [rip+scores]
    lea r14, [rip+prefix]
    mov rdi, r14
    xor eax, eax
    mov ecx, 256
    rep stosq
    xor ebx, ebx
    mov r15, -1
    cmp qword ptr [rip+self_mode], 0
    cmovne r15, r12
    add r15, [rip+query_start]
    sub r15, [rip+target_start]
    cmp qword ptr [rip+self_mode], 0
    jne .Lhas_ident
    mov r15, -1
.Lhas_ident:
    mov r8, [rip+floor_score]
    mov r9, [rip+tdb+DB_N]
.Lhist:
    movzx eax, byte ptr [r13+rbx]
    cmp rax, r8
    ja .Lkeep
    cmp rbx, r15
    jne .Lnext_count
.Lkeep:
    inc qword ptr [r14+rax*8]
.Lnext_count:
    inc rbx
    cmp rbx, r9
    jb .Lhist
    xor ebp, ebp
    mov ecx, 255
.Loffset:
    mov rax, [r14+rcx*8]
    mov [r14+rcx*8], rbp
    add rbp, rax
    dec ecx
    jns .Loffset
    cmp rbp, [rip+limit]
    cmova rbp, [rip+limit]
    test rbp, rbp
    jz .Lreduce_done
    xor ebx, ebx
    mov r10, [rip+ranking]
.Lrank:
    movzx eax, byte ptr [r13+rbx]
    cmp rax, r8
    ja .Lplace
    cmp rbx, r15
    jne .Lnext_rank
.Lplace:
    mov rcx, [r14+rax*8]
    inc qword ptr [r14+rax*8]
    cmp rcx, rbp
    jae .Lnext_rank
    # Ascending packed key (255 - score, global ordinal).
    xor eax, 255
    shl rax, 32
    add rax, [rip+target_start]
    add rax, rbx
    mov [r10+rcx*8], rax
.Lnext_rank:
    inc rbx
    cmp rbx, r9
    jb .Lrank
    lea rax, [rip+counts]
    mov r8, [rax+r12*8]
    mov r14, r12
    imul r14, [rip+limit]
    shl r14, 3
    add r14, [rip+winners]
    mov rdi, [rip+merge_buf]
    lea r9, [r8+rbp]
    cmp r9, [rip+limit]
    cmova r9, [rip+limit]
    mov [rax+r12*8], r9
    xor ecx, ecx
    xor ebx, ebx
    xor edx, edx
.Lmerge:
    cmp rbx, r8
    je .Ltake_new
    mov rax, [r14+rbx*8]
    cmp rdx, rbp
    je .Ltake_old
    cmp rax, [r10+rdx*8]
    ja .Ltake_new
.Ltake_old:
    inc rbx
    jmp .Lselected
.Ltake_new:
    mov rax, [r10+rdx*8]
    inc rdx
.Lselected:
    mov [rdi+rcx*8], rax
    inc rcx
    cmp rcx, r9
    jb .Lmerge
    mov rsi, rdi
    mov rdi, r14
    rep movsq
.Lreduce_done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret

emit:
    push rbp
    push rbx
    push r12
    push r13
    push r14
    push r15
    lea rax, [rip+counts]
    mov rbp, [rax+rdi*8]
    test rbp, rbp
    jz .Lemit_done
    mov r10, rdi
    imul r10, [rip+limit]
    shl r10, 3
    add r10, [rip+winners]
    mov r12, [rip+query_start]
    add r12, rdi
    xor ebx, ebx
    lea rdi, [rip+outbuf]
    lea r15, [rdi+65472]
.Lline:
    mov rax, r12
    call decimal
    mov al, 9
    stosb
    mov r14, [r10+rbx*8]
    mov eax, r14d
    call decimal
    mov al, 9
    stosb
    mov rax, r14
    shr rax, 32
    xor eax, 255
    call decimal
    mov eax, 0x0a3009
    mov [rdi], eax
    add rdi, 3
    cmp rdi, r15
    jb .Lnext_line
    call flush
.Lnext_line:
    inc rbx
    cmp rbx, rbp
    jb .Lline
    call flush
.Lemit_done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret

.ifdef GAPPED
.include "align.inc"
.endif
