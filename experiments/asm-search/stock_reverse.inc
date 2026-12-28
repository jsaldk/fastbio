.ifdef STOCK_FOLD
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
    # The per-query reverse scratch is dead. Freeze lambda and mu
    # before dispatch so workers share the exact same two doubles.
    mov rdi,[r13]
    mov rsi,r14
    call asm_stock_fit
    ucomisd xmm0,xmm0
    jp failure
    movupd [r15+8],xmm0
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
    imul rdi,[r12],88
    add rdi,[r12+16]
    add rdi,8
    mov edx,[r13]
    sub edx,[rsp+128]
    movsxd rax,edx
    mov [r13+BITS],rax
    mov rcx,[rip+db_residues]
    lea r8,[r13+EVTXT]
    call asm_stock_apply
    mov rax,[r13+BITS]
    add rsp,232
    pop r13
    pop r12
    ret

.endif

# The stock background correction reverses the query alone. Traceback
# instead reverses BOTH prefixes up to the forward endpoint. Preserve
# the per-position corrections computed on the complete input query.
fold_replay:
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
.ifdef STOCK_FOLD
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
.else
    # FastBio selects starts by the first reverse peak. It then traces
    # forward in an expanding band over exactly those two subsequences.
    mov qword ptr [rsp+104],0
    mov qword ptr [rsp+112],0
    mov edx,[rbp]
    mov rdi,rsp
    lea rsi,[rsp+128]
    call asm_sw_end
    test eax,eax
    jnz failure
    mov eax,[rsp+128]
    cmp eax,[rbp]
    jne failure
    mov rax,[rsp+128+16]
    mov rcx,[rsp+128+32]
    sub r14,rax
    jb failure
    sub r15,rcx
    jb failure
    mov [rsp],rax
    mov [rsp+8],rcx
    sub rax,rcx
    mov rdx,rax
    neg rdx
    cmovns rax,rdx
    mov edx,8
    cmp rax,rdx
    cmovb rax,rdx
    add rax,8
    mov [rsp+216],rax

    # The maximum excursion is bounded by max(I,D) over the whole
    # path. 2*max(I,D) = gap residues + abs(query span - target span).
    # If both endpoints agree, a path inside the first band stays best.
    mov rcx,[rbp+16]
    sub rcx,[rbp+8]
    sub rcx,[rbp+32]
    add rcx,[rbp+24]
    mov rdx,rcx
    neg rdx
    cmovns rcx,rdx
    add rcx,[rbp+80]
    add rax,rax
    cmp rcx,rax
    ja .Lfold_clip
    lea rcx,[r14+1]
    cmp [rbp+8],rcx
    jne .Lfold_clip
    lea rcx,[r15+1]
    cmp [rbp+24],rcx
    je .Lfold_done

.Lfold_clip:
    # Reuse the reverse buffer. Keep full-query composition correction.
    mov rdi,rbx
    .irp slot,16,48
        mov [rsp+\slot],rdi
        mov r8,[r12+\slot]
        add r8,r14
        mov edx,21
.Lclip_rows\slot:
        mov rsi,r8
        mov rcx,[rsp]
        rep movsb
        add r8,[r12]
        dec edx
        jnz .Lclip_rows\slot
        mov rax,[r12+\slot+8]
        add rax,r15
        mov [rsp+\slot+8],rax
    .endr
    mov rax,[r12+32]
    add rax,r14
    mov [rsp+32],rax
    mov rax,[rsp+56]
    mov [rsp+40],rax
    mov rax,[r12+104]
    mov [rsp+104],rax
    mov rax,[r12+112]
    mov [rsp+112],rax
.Lfold_band:
    mov rdi,rsp
    lea rsi,[rsp+128]
    mov rdx,[rsp+216]
    call asm_sw_trace_band
    test eax,eax
    jnz failure
    mov rax,[rsp+128]
    cmp rax,[rbp]
    je .Lfold_verify
    ja failure
    mov rax,[rsp]
    cmp rax,[rsp+8]
    cmovb rax,[rsp+8]
    mov rcx,[rsp+216]
    cmp rcx,rax
    jae failure
    add rcx,rcx
    cmp rcx,rax
    cmova rcx,rax
    mov [rsp+216],rcx
    jmp .Lfold_band

.Lfold_verify:
    # Because both endpoints were the earliest equal peaks in their
    # respective scans, a local path reaching this peak must span the
    # entire clipped window. Verify this before publishing its CIGAR.
    cmp qword ptr [rsp+128+8],1
    jne failure
    cmp qword ptr [rsp+128+24],1
    jne failure
    mov rax,[rsp+128+16]
    cmp rax,[rsp]
    jne failure
    mov rax,[rsp+128+32]
    cmp rax,[rsp+8]
    jne failure
.endif
.ifdef STOCK_FOLD
    sub r14,[rsp+128+16]
    sub r15,[rsp+128+32]
.endif
    inc r14
    inc r15
    mov [rbp+8],r14
    mov [rbp+24],r15
    lea rsi,[rsp+128+40]
    lea rdi,[rbp+40]
    mov ecx,6
    rep movsq
.Lfold_done:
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

.section .rodata
.balign 16
.Lreverse16: .byte 15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0
.text
.Lstock_copy_back:
    cmp rcx,16
    jb .Lreverse_tail
    vmovdqa xmm1,[rip+.Lreverse16]
.Lreverse_chunk:
    sub rcx,16
    vmovdqu xmm0,[rsi+rcx]
    vpshufb xmm0,xmm0,xmm1
    vmovdqu [rdi],xmm0
    add rdi,16
    cmp rcx,16
    jae .Lreverse_chunk
    test rcx,rcx
    jz .Lreverse_done
.Lreverse_tail:
    mov al,[rsi+rcx-1]
    mov [rdi],al
    inc rdi
    dec rcx
    jnz .Lreverse_tail
.Lreverse_done:
    ret
