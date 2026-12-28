# Build profiles for the reverse-query background comparison only once
# per query. In particular, do not reverse the target or reuse a clipped
# prefix from traceback. The correction window is asymmetric.
# r12 = profile entry, r13 = query row, r14 = n, rbx = query ordinal
stock_prepare:
    push rbp
    push r15
    sub rsp,8
    imul rbp,r14,44
    add rbp,[r12]
    imul r15,r14,44
    add r15,rbp
    mov rsi,[r13]
    call .Lstock_reverse
    mov rdi,rbp
    lea rsi,[r15+8]
    mov rdx,r14
    call gapped_ss_profile
    mov [r15],eax
    mov rsi,rbx
    shl rsi,4
    add rsi,[rip+qaa+DB_ROWS]
    mov rsi,[rsi]
    call .Lstock_reverse
    imul rdi,r14,22
    add rdi,rbp
    lea rsi,[r15+8]
    mov rdx,r14
    call gapped_aa_profile
    add [r15],eax
    add rsp,8
    pop r15
    pop rbp
    ret

.Lstock_reverse:
    lea rdi,[r15+8]
    mov rcx,r14
.Lstock_byte:
    mov al,[rsi+rcx-1]
    stosb
    dec rcx
    jnz .Lstock_byte
    ret

# rdi = trace args, rsi = forward row. Share the temporary DP space,
# preserve the forward CIGAR and keep the reverse trace local.
stock_compare:
    push r12
    push r13
    sub rsp,232
    mov r12,rdi
    mov r13,rsi
    mov rsi,rdi
    mov rdi,rsp
    mov ecx,16
    rep movsq
    imul rax,[rsp],44
    add [rsp+16],rax
    add [rsp+48],rax
    add rax,[rsp+16]
    mov eax,[rax]
    mov [rsp+64],rax
    mov qword ptr [rsp+104],0
    mov qword ptr [rsp+112],0
    mov rdi,rsp
    lea rsi,[rsp+128]
.if ENDPOINT
    xor edx,edx
    call asm_sw_end
.else
    call asm_sw_trace
.endif
    test eax,eax
    jnz failure
    mov rdi,[r12+136]
    mov rsi,[r12]
    mov edx,[r13]
    sub edx,[rsp+128]
    movsxd rax,edx
    mov [r13+BITS],rax
    mov rcx,[rip+db_residues]
    lea r8,[r13+EVTXT]
    call asm_stock_eval
    mov rax,[r13+BITS]
    add rsp,232
    pop r13
    pop r12
    ret

# The background correction above reverses the query alone. Traceback
# instead reverses BOTH prefixes up to the forward endpoint. Preserve
# the per-position corrections computed on the complete input query.
stock_fold_replay:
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
    imul r13,r14,43
    lea r13,[r13+r15*2]
.ifdef ARENA
    mov rbx,[r12+144]
.else
    mov rsi,r13
    call alloc
    mov rbx,rax
.endif
    mov rdi,rsp
    mov rsi,r12
    mov ecx,16
    rep movsq
    mov [rsp],r14
    mov [rsp+8],r15
    mov rdi,rbx
    .irp slot,16,48
        mov [rsp+\slot],rdi
        mov r8,[r12+\slot]
        mov edx,21
.Lfold_rows\slot:
        mov rsi,r8
        mov rcx,r14
        call .Lstock_copy_back
        add r8,[r12]
        dec edx
        jnz .Lfold_rows\slot
        mov [rsp+\slot+8],rdi
        mov rsi,[r12+\slot+8]
        mov rcx,r15
        call .Lstock_copy_back
    .endr
    mov rax,[rsp+56]
    mov [rsp+40],rax
    mov [rsp+32],rdi
    mov rsi,[r12+32]
    mov rcx,r14
    call .Lstock_copy_back
    mov dword ptr [rsp+120],0x53544b32
    mov eax,[rbp]
    mov [rsp+124],eax
    mov rdi,rsp
    lea rsi,[rsp+128]
    call asm_sw_trace
    test eax,eax
    jnz failure
    mov eax,[rsp+128]
    cmp eax,[rbp]
    jne failure
    cmp qword ptr [rsp+128+8],1
    jne failure
    cmp qword ptr [rsp+128+24],1
    jne failure
    sub r14,[rsp+128+16]
    sub r15,[rsp+128+32]
    inc r14
    inc r15
    mov [rbp+8],r14
    mov [rbp+24],r15
    lea rsi,[rsp+128+40]
    lea rdi,[rbp+40]
    mov ecx,6
    rep movsq
.ifndef ARENA
    mov rdi,rbx
    mov rsi,r13
    call release
.endif
    add rsp,232
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret

.Lstock_copy_back:
    mov al,[rsi+rcx-1]
    stosb
    dec rcx
    jnz .Lstock_copy_back
    ret
