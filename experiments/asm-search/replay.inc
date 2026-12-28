# The FastBio MMseqs aligner chooses the start by running the same
# local recurrence on reversed prefixes through the winning endpoint.
# An equally scoring path can start later than a forward trace suggests.
# Keep the already corrected profile columns, including asymmetric edges.
#
# Optional: pass --defsym STOCK_MM=1 to both search.s and trace.s.
# Stock MMseqs2 20-ae60e wide hits walk a reverse, origin-anchored
# sequence of blocks. Carry the forward score in the upper half of the
# private mode field. On a miss, replay with the ordinary banded SW.
replay_start:
    push rbp
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp,232
.ifdef STOCK_MM
    mov byte ptr [rsp+224],0
.endif
    mov r12,rdi
    mov rbp,rsi
    mov r14,[rbp+16]
    mov r15,[rbp+32]
    imul r13,r14,21
    add r13,r15
.ifdef STOCK_MM
    # Reserve one query identity byte per reverse column. The target
    # identity aliases the already reversed AA target. No extra DP map.
    add r13,r14
.endif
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
    mov [rsp+16],rbx
    # Ordinary replay discards its reverse CIGAR. The opt-in wide
    # path sets up identity arrays and CIGAR storage below.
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
.ifdef STOCK_MM
    # Stock 20-ae60e switches from byte SW to wide scoring when its
    # biased byte score saturates. Only this branch uses its reverse
    # alignment for CIGAR selection. Preserve the byte path below.
    mov rax,[rbp]
    add rax,[r12+64]
    cmp rax,255
    jb .Lreverse_call
    mov dword ptr [rsp+120],0x53544b32
    mov eax,[rbp]
    mov [rsp+124],eax
    mov rax,[rsp+24]
    mov [rsp+40],rax
    mov [rsp+32],rdi
    mov rsi,[r12+32]
    add rsi,r14
    mov rcx,r14
.Lreverse_aa:
    dec rsi
    mov al,[rsi]
    stosb
    dec rcx
    jnz .Lreverse_aa
    # Reuse the caller's CIGAR only after a wide hit is selected.
    # Its capacity and the worker scratch both cover these prefixes.
    mov rax,[r12+104]
    mov [rsp+104],rax
    mov rax,[r12+112]
    mov [rsp+112],rax
.Lreverse_call:
.endif
    mov rdi,rsp
    lea rsi,[rsp+128]
.if ENDPOINT
.ifdef STOCK_MM
    cmp dword ptr [rsp+120],0x53544b32
    je .Lpath_needed
.endif
    mov edx,[rbp]
    call asm_sw_end
    jmp .Lreverse_end
.Lpath_needed:
.endif
    call asm_sw_trace
.Lreverse_end:
.ifdef STOCK_MM
    cmp eax,-11
    jne .Lreverse_status
    cmp dword ptr [rsp+120],0x53544b32
    jne failure
    # The wide trace call cleared the shared CIGAR. Force the cropped
    # forward pass even when its endpoints will stay unchanged.
    mov byte ptr [rsp+224],1
    mov qword ptr [rsp+120],0
    mov qword ptr [rsp+104],0
    mov qword ptr [rsp+112],0
    jmp .Lreverse_call
.Lreverse_status:
.endif
    test eax,eax
    jnz failure
    mov rax,[rsp+128]
    cmp rax,[rbp]
    jne failure
    sub r14,[rsp+128+16]
    sub r15,[rsp+128+32]
.ifdef STOCK_MM
    cmp dword ptr [rsp+120],0x53544b32
    jne .Lnormal_start
    # The first maximum in the forward pass makes both ends fixed.
    # The reverse optimum must reach the first residue on both axes.
    cmp qword ptr [rsp+128+8],1
    jne failure
    cmp qword ptr [rsp+128+24],1
    jne failure
    lea rax,[r14+1]
    mov [rbp+8],rax
    lea rax,[r15+1]
    mov [rbp+24],rax
    # Copy length, nident, mismatch, gaps, CIGAR bytes and gap residues.
    # trace.s emits reverse-mode operations in original input order.
    lea rsi,[rsp+128+40]
    lea rdi,[rbp+40]
    mov ecx,6
    rep movsq
    jmp .Lreplayed
.Lnormal_start:
.endif
    # The reference starts with a half-width of |spanQ-spanT|+1
    # and doubles until the optimal score is reached.
    mov rax,[rsp+128+16]
    sub rax,[rsp+128+32]
    mov rdx,rax
    neg rdx
    cmovns rax,rdx
    inc rax
    mov [rsp+216],rax
.if ENDPOINT == 2
    # Forward score mode supplied the endpoint alone. Reconstruct the
    # full path over the selected span, even when both starts agree.
    jmp .Lcrop
.endif
.ifdef STOCK_MM
    cmp byte ptr [rsp+224],0
    jne .Lcrop
.endif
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
