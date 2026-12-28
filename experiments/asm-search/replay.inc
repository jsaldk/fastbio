# The FastBio MMseqs aligner chooses the start by running the same
# local recurrence on reversed prefixes through the winning endpoint.
# An equally scoring path can start later than a forward trace suggests.
# Keep the already corrected profile columns, including asymmetric edges.
replay_start:
    push rbp
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp,232
    mov r12,rdi
    mov rbp,rsi
    mov r14,[rbp+16]
    mov r15,[rbp+32]
    imul r13,r14,21
    add r13,r15
    mov rsi,r13
    call alloc
    mov rbx,rax
    mov rdi,rsp
    mov rsi,r12
    mov ecx,16
    rep movsq
    mov [rsp],r14
    mov [rsp+8],r15
    mov [rsp+16],rbx
    # Reverse traceback is discarded. Identity arrays have at least
    # the prefix lengths, and the score pass needs no CIGAR.
    mov qword ptr [rsp+104],0
    mov qword ptr [rsp+112],0
    mov r8,[r12+16]
    mov rdi,rbx
    mov edx,21
.Lreverse_row:
    lea rsi,[r8+r14]
    mov rcx,r14
.Lreverse_col:
    dec rsi
    mov al,[rsi]
    stosb
    dec rcx
    jnz .Lreverse_col
    add r8,[r12]
    dec edx
    jnz .Lreverse_row
    mov [rsp+24],rdi
    mov rsi,[r12+24]
    add rsi,r15
    mov rcx,r15
.Lreverse_t:
    dec rsi
    mov al,[rsi]
    stosb
    dec rcx
    jnz .Lreverse_t
    mov rdi,rsp
    lea rsi,[rsp+128]
    call asm_sw_trace
    test eax,eax
    jnz failure
    mov rax,[rsp+128]
    cmp rax,[rbp]
    jne failure
    sub r14,[rsp+128+16]
    sub r15,[rsp+128+32]
    lea rax,[r14+1]
    cmp rax,[rbp+8]
    jne .Lcrop
    lea rax,[r15+1]
    cmp rax,[rbp+24]
    je .Lreplayed
.Lcrop:
    # Only ambiguous starts require a forward replay on a cropped pair.
    mov rax,[rsp+128+16]
    mov [rsp],rax
    mov rax,[rsp+128+32]
    mov [rsp+8],rax
    mov rax,[r12+24]
    add rax,r15
    mov [rsp+24],rax
    add [rsp+32],r14
    add [rsp+40],r15
    mov rax,[r12+104]
    mov [rsp+104],rax
    mov rax,[r12+112]
    mov [rsp+112],rax
    mov rdi,rbx
    mov r8,[r12+16]
    add r8,r14
    mov edx,21
.Lcrop_row:
    mov rcx,[rsp]
    mov rsi,r8
    rep movsb
    add r8,[r12]
    dec edx
    jnz .Lcrop_row
    mov rdi,rsp
    mov rsi,rbp
    call asm_sw_trace
    test eax,eax
    jnz failure
    mov rax,[rsp+128]
    cmp rax,[rbp]
    jne failure
    add [rbp+8],r14
    add [rbp+16],r14
    add [rbp+24],r15
    add [rbp+32],r15
.Lreplayed:
    mov rdi,rbx
    mov rsi,r13
    call release
    add rsp,232
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret
