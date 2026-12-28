# The FastBio MMseqs aligner chooses the start by running the same
# local recurrence on reversed prefixes through the winning endpoint.
# An equally scoring path can start later than a forward trace suggests.
# Keep the already corrected profile columns, including asymmetric edges.
#
# Optional: pass --defsym STOCK_MM=1 to both search.s and trace.s.
# Test stock MMseqs2 20-ae60e wide-hit reverse CIGAR selection. This
# uses the existing full matrix with gap-first and opening-first ties.
# The upstream X-drop search visits growing blocks. Its equal endpoints
# favor larger target/query positions only within the first winning block.
# Here the last reverse maximum wins over the entire prefix and D precedes
# I throughout. Block traversal, orientation and score fallback remain
# differences to test. No input ID or fixture-specific rules are applied.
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
.ifdef STOCK_MM
    # Reserve one query identity byte per reverse column. The target
    # identity aliases the already reversed AA target. No extra DP map.
    add r13,r14
.endif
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
    mov qword ptr [rsp+120],0x53544b32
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
    call asm_sw_trace
    test eax,eax
    jnz failure
    mov rax,[rsp+128]
    cmp rax,[rbp]
    jne failure
    sub r14,[rsp+128+16]
    sub r15,[rsp+128+32]
.ifdef STOCK_MM
    cmp qword ptr [rsp+120],0x53544b32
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
