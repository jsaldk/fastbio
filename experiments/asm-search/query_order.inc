# MMseqs easy-search creates both databases in ordinal modulo 32 order.
# Index only query offsets, never target rows. Decode the query ranges
# in logical key order with bounded reads, including a final partial row.
.section .bss
q_index: .skip 8
q_total: .skip 8
q_next: .skip 8
q_used: .skip 8
q_left: .skip 8
q_header: .skip 8
.section .text
index_queries:
    mov esi, 65536
    call alloc
    mov [rip+q_index], rax
    mov r12d, 65536
    xor r13d, r13d
    xor r14d, r14d
    mov r15d, 1
.Lix_refill:
    mov rdi, [rip+qdb+FD]
    mov rsi, [rip+qdb+BUF]
    mov edx, READ_SIZE
    xor eax, eax
    syscall
    cmp rax, -4
    je .Lix_refill
    test rax, rax
    js failure
    jz .Lix_done
    lea rbx, [rsi+rax]
.Lix_loop:
    movzx eax, byte ptr [rsi]
    cmp al, '>'
    jne .Lix_other
    test r15d, r15d
    jz failure
    lea rdx, [r13*8+8]
    cmp rdx, r12
    jb .Lix_have
    push rsi
    mov rdi, [rip+q_index]
    mov rsi, r12
    add r12, r12
    mov rdx, r12
    mov r10d, 1
    mov eax, 25
    syscall
    test rax, rax
    js failure
    mov [rip+q_index], rax
    pop rsi
.Lix_have:
    mov rax, [rip+q_index]
    mov [rax+r13*8], r14
    inc r13
    jmp .Lix_in
.Lix_other:
    mov r15d, 1
    cmp al, 13
    je .Lix_next
    cmp al, 10
    je .Lix_next
    test r13, r13
    jz failure
.Lix_in:
    xor r15d, r15d
.Lix_next:
    inc r14
    inc rsi
    cmp rsi, rbx
    jb .Lix_loop
    jmp .Lix_refill
.Lix_done:
    test r13, r13
    jz failure
    mov [rip+q_total], r13
    mov rax, [rip+q_index]
    mov [rax+r13*8], r14
    ret

.Lquery_range:
    mov rax, [rip+q_used]
    cmp rax, [rip+q_total]
    jae .Lwindow_end
    cmp rbx, [rbp+NROWS]
    jae .Lwindow_end
    cmp r14, WINDOW
    jae .Lwindow_end
    inc qword ptr [rip+q_used]
    mov rcx, [rip+q_next]
    mov rax, [rip+q_index]
    mov rsi, [rax+rcx*8]
    mov rdx, [rax+rcx*8+8]
    sub rdx, rsi
    mov [rip+q_left], rdx
    mov qword ptr [rip+q_header], 0
    add rcx, 32
    cmp rcx, [rip+q_total]
    jb .Lix_same
    and ecx, 31
    inc ecx
.Lix_same:
    mov [rip+q_next], rcx
    mov rdi, [rbp+FD]
    xor edx, edx
    mov eax, 8
    syscall
    cmp rax, rsi
    jne failure
    mov r8d, 1
    mov r12, [rbp+BUF]
    mov r13, r12
    jmp .Lnext_byte

.Lix_finish:
    cmp qword ptr [rip+q_header], 1
    jne failure
    cmp r8d, 2
    jae failure
    call .Lmeasure
    jmp .Lquery_range

# Parse the first header token like SeqDb::parse_fasta_header_id_bytes.
.section .rodata
.Lconsensus: .ascii "consensus_"
.Ldbtags:
    .byte 2, 0
    .ascii "uc"
    .byte 3, 0
    .ascii "cl|"
    .byte 3, 0
    .ascii "sp|"
    .byte 3, 0
    .ascii "tr|"
    .byte 3, 0
    .ascii "gb|"
    .byte 4, 0
    .ascii "ref|"
    .byte 4, 0
    .ascii "pdb|"
    .byte 4, 0
    .ascii "bbs|"
    .byte 4, 0
    .ascii "lcl|"
    .byte 5, 0
    .ascii "pir||"
    .byte 5, 0
    .ascii "prf||"
    .byte 4, 1
    .ascii "gnl|"
    .byte 4, 1
    .ascii "pat|"
    .byte 3, 2
    .ascii "gi|"
    .byte 0
.section .text
# Input is a private writable NUL-terminated header. Stop at the next
# bar of a recognized database ID. Return the start of the ID in RSI.
parse_tag:
    push rdi
    mov r8, rsi
    lea rdi, [rip+.Lconsensus]
    mov ecx, 10
    repe cmpsb
    cmove r8, rsi
    lea r9, [rip+.Ldbtags]
.Ltag:
    movzx ecx, byte ptr [r9]
    mov rsi, r8
    test ecx, ecx
    jz .Ltag_ok
    movzx edx, byte ptr [r9+1]
    lea rdi, [r9+2]
    lea r9, [rdi+rcx]
    repe cmpsb
    jne .Ltag
    mov r8, rsi
.Ltag_scan:
    cmp byte ptr [rsi], 0
    je .Ltag_end
    cmp byte ptr [rsi], '|'
    jne .Ltag_next
    test edx, edx
    jz .Ltag_cut
    dec edx
    lea r8, [rsi+1]
.Ltag_next:
    inc rsi
    jmp .Ltag_scan
.Ltag_end:
    test edx, edx
    jnz .Ltag_ok
.Ltag_cut:
    mov byte ptr [rsi], 0
    mov rsi, r8
.Ltag_ok:
    pop rdi
    ret
