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
    # The reference starts with a half-width of |spanQ-spanT|+1
    # and doubles until the optimal score is reached.
    mov rax,[rsp+128+16]
    sub rax,[rsp+128+32]
    mov rdx,rax
    neg rdx
    cmovns rax,rdx
    inc rax
    mov [rsp+216],rax
    lea rax,[r14+1]
    cmp rax,[rbp+8]
    jne .Lcrop
    lea rax,[r15+1]
    cmp rax,[rbp+24]
    jne .Lcrop
    # If our full path lies in the initial band it is also the
    # tie-preferred optimum there. Only gaps change diagonal offset.
    mov rax,[rsp+216]
    inc rax
    cmp [rbp+80],rax
    jbe .Lreplayed
    mov rsi,[r12+104]
    xor r8d,r8d
.Lrun_length:
    xor edx,edx
.Lrun_digits:
    movzx eax,byte ptr [rsi]
    inc rsi
    test al,al
    jz .Lreplayed
    sub eax,48
    cmp eax,9
    ja .Lrun_op
    imul rdx,rdx,10
    add rdx,rax
    jmp .Lrun_digits
.Lrun_op:
    cmp eax,'M'-48
    je .Lrun_length
    cmp eax,'I'-48
    je .Lrun_insert
    neg rdx
.Lrun_insert:
    add r8,rdx
    mov rax,r8
    neg rax
    cmovs rax,r8
    cmp rax,[rsp+216]
    jbe .Lrun_length
.Lcrop:
    # An ambiguous start or a path leaving the reference band needs
    # a forward replay. Use the original corrected profile columns.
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
.Lretry_band:
    mov rdx,[rsp+216]
    cmp rdx,[rsp]
    jb .Luse_band
    cmp rdx,[rsp+8]
    jb .Luse_band
    xor edx,edx
    mov [rsp+216],rdx
.Luse_band:
    mov rdi,rsp
    mov rsi,rbp
    call asm_sw_trace_band
    test eax,eax
    jnz failure
    mov rax,[rsp+128]
    cmp rax,[rbp]
    je .Lscore_recovered
    jb failure
    shl qword ptr [rsp+216],1
    jz failure
    jmp .Lretry_band
.Lscore_recovered:
    cmp qword ptr [rbp+8],1
    jne failure
    cmp qword ptr [rbp+24],1
    jne failure
    mov rax,[rsp]
    cmp [rbp+16],rax
    jne failure
    mov rax,[rsp+8]
    cmp [rbp+32],rax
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
