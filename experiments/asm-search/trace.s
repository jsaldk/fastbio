# GNU as --64. Linux x86-64 System V. See TRACE.md for the two records.
# Profiles use target-major unsigned bytes and a bias subtracted per cell.
# Scratch belongs to the caller, or is anonymously mapped for this call.
.intel_syntax noprefix
.text

# Four bits of direction per cell are stored in one byte.
# 0 = restart, 1 = diagonal, 2 = query only (I), 3 = target only (D).
# Bits 2 and 3 say to stay in the I or D state on the next traceback step.
# Even if H came from the diagonal, the gap flags are needed for a traceback
# that arrives here in a gap state. Extension wins a tie with opening.
.ifdef STOCK_MM
    # Private marker only used for replay_start on wide AA hits.
    .equ REV_MODE,0x53544b32
.endif
.macro SW_ROW dual, fold, reverse=0, band=0
    xor ebx, ebx
    xor edx, edx
    xor r8d, r8d
    xor r9d, r9d
.if \band
    # Active query columns [max(0,t-w), min(q,t+w+1)). The
    # leftmost diagonal is in the preceding row. The right edge
    # advances by one into the initially cleared H and D vectors.
    mov rbx, rbp
    sub rbx, [rsp+64]
    cmovb rbx, rdx
    add r15, rbx
    mov edx, [r14+rbx*8]
    mov rax, [rsp+64]
    lea rax, [rax+rbp+1]
    cmp rax, r12
    cmova rax, r12
    mov [rsp+48], rax
.endif
.p2align 4
.Lcell\@:
    # I(q,t) = max(H(q-1,t) - open, I(q-1,t) - extend)
    xor ecx, ecx
    sub r8d, DWORD PTR [rdi+72]
    sub r9d, DWORD PTR [rdi+80]
    cmp r9d, r8d
    cmovl r9d, r8d
.if \reverse
    setg cl                         # opening wins an exact tie
.else
    setge cl
.endif
    shl ecx, 2

    # D(q,t) = max(H(q,t-1) - open, D(q,t-1) - extend)
    mov eax, DWORD PTR [r14+rbx*8+8]
    sub eax, DWORD PTR [rdi+72]
    mov r8d, DWORD PTR [r14+rbx*8+12]
    sub r8d, DWORD PTR [rdi+80]
    cmp r8d, eax
    cmovl r8d, eax
.if \reverse
    jle .Ldopen\@
.else
    jl .Ldopen\@
.endif
    or ecx, 8
.Ldopen\@:
    mov DWORD PTR [r14+rbx*8+12], r8d

    # H(q-1,t-1) + score. Sum both alphabets before removing the bias.
    movzx eax, BYTE PTR [r10+rbx]
.if \dual
    movzx r11d, BYTE PTR [r11+rbx]
    add eax, r11d
    mov r11, QWORD PTR [rsp+40]
.endif
    sub eax, DWORD PTR [rdi+64]
    add edx, eax
    jo .Lrange
    cmp r9d, r8d
.if \fold
    jl .Ldel\@
.else
    jle .Ldel\@
.endif
    cmp r9d, edx
.if \reverse
    jl .Ldiag\@                     # tied gaps beat the diagonal
.else
    jle .Ldiag\@
.endif
    mov edx, r9d
    or ecx, 2
    jmp .Lclip\@
.Ldel\@:
    cmp r8d, edx
.if \reverse
    jl .Ldiag\@                     # tied gaps beat the diagonal
.else
    jle .Ldiag\@
.endif
    mov edx, r8d
    or ecx, 3
    jmp .Lclip\@
.Ldiag\@:
    or ecx, 1
.Lclip\@:
    test edx, edx
    jg .Lpositive\@
    xor edx, edx
    xor ecx, ecx
.Lpositive\@:
    mov BYTE PTR [r15], cl
    inc r15
    # Keep the first endpoint normally and resolve wide reverse ties within a strip.
    cmp edx, DWORD PTR [rsi]
.if \reverse
    jl .Lkeep\@
    jg .Ltake\@
    test edx, edx
    jz .Lkeep\@
    # STEP=8, with one-based DP coordinates. Keep the first winning
    # tile and prefer later target/query endpoints inside it.
    lea rax,[rbx+1]
    mov rcx,[rsi+16]
    inc rcx
    xor rax,rcx
    lea rcx,[rbp+1]
    cmp rax,8
    jae .Lkeep\@
    mov rax,[rsi+32]
    inc rax
    xor rax,rcx
    cmp rax,8
    jae .Lkeep\@
.Ltake\@:
.else
    jle .Lkeep\@
.endif
    mov DWORD PTR [rsi], edx
    mov QWORD PTR [rsi+16], rbx
    mov QWORD PTR [rsi+32], rbp
.Lkeep\@:
    mov r8d, edx
    mov edx, DWORD PTR [r14+rbx*8+8]
    mov DWORD PTR [r14+rbx*8+8], r8d
    inc rbx
.if \band
    cmp rbx, [rsp+48]
    jb .Lcell\@
    sub r15, rbx
    add r15, r12
.else
    cmp rbx, r12
    jb .Lcell\@
.endif
    jmp .Lrow_done
.endm

.globl asm_sw_trace
.type asm_sw_trace, @function
.p2align 5
asm_sw_trace:
    xor edx, edx
# Private replay entry. A positive width in RDX restricts single
# alphabet MMseqs traceback to the main diagonal +/- that width.
.globl asm_sw_trace_band
.type asm_sw_trace_band, @function
asm_sw_trace_band:
    test rdi, rdi
    jz .Lbadarg
    test rsi, rsi
    jz .Lbadarg
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp, 72
    mov [rsp+64], rdx
    # Locals: size, direction base, end of op buffer, two argument pointers,
    # secondary profile row and a decimal scratch area.
    mov [rsp+24], rdi
    mov [rsp+32], rsi
    mov rdi, rsi
    xor eax, eax
    mov ecx, 11
    rep stosq
    mov rdi, [rsp+24]
    mov r12, [rdi]
    mov r13, [rdi+8]
    cmp r12, 0x7fffffff
    ja .Linvalid
    cmp r13, 0x7fffffff
    ja .Linvalid
    cmp QWORD PTR [rdi+64], 510
    ja .Linvalid
.ifdef STOCK_MM
    cmp QWORD PTR [rdi+120], REV_MODE
    jne .Lcheck_mode
    cmp QWORD PTR [rdi+48], 0
    jne .Linvalid
    jmp .Lmode_ok
.Lcheck_mode:
.endif
    cmp QWORD PTR [rdi+120], 1
    ja .Linvalid
.Lmode_ok:
    mov rax, [rdi+72]
    cmp rax, 0x3fffffff
    ja .Linvalid
    cmp rax, [rdi+80]
    jb .Linvalid
    cmp QWORD PTR [rdi+80], 0
    je .Linvalid
    mov rcx, [rsp+64]
    test rcx, rcx
    jz .Lband_ok
    cmp rcx, 0x7fffffff
    ja .Linvalid
    cmp QWORD PTR [rdi+48], 0
    jne .Linvalid
    cmp QWORD PTR [rdi+120], 0
    jne .Linvalid
    mov rax, r12
    sub rax, r13
    mov rdx, rax
    neg rdx
    cmovns rax, rdx
    cmp rcx, rax
    jb .Linvalid
.Lband_ok:
    mov r9, [rdi+104]
    test r9, r9
    jnz .Lcheck_cigar
    cmp QWORD PTR [rdi+112], 0
    jne .Linvalid
    jmp .Lcheck_lengths
.Lcheck_cigar:
    lea rax, [r12+r13]
    lea rax, [rax*2+1]
    cmp [rdi+112], rax
    jb .Lnospace
    mov BYTE PTR [r9], 0
.Lcheck_lengths:
    test r12, r12
    jz .Lzero
    test r13, r13
    jz .Lzero
    cmp QWORD PTR [rdi+16], 0
    je .Linvalid
    cmp QWORD PTR [rdi+24], 0
    je .Linvalid
    cmp QWORD PTR [rdi+32], 0
    je .Linvalid
    cmp QWORD PTR [rdi+40], 0
    je .Linvalid
    cmp QWORD PTR [rdi+48], 0
    je .Lsingle
    cmp QWORD PTR [rdi+56], 0
    je .Linvalid
    jmp .Lsize
.Lsingle:
    cmp QWORD PTR [rdi+56], 0
    jne .Linvalid
    cmp QWORD PTR [rdi+64], 255
    ja .Linvalid
.Lsize:
    # With nonnegative int32 dimensions all sizes below fit signed int64.
    mov rax, r12
    imul rax, r13
    lea rax, [rax+r12*8+8]
    add rax, r12
    add rax, r13
    mov [rsp], rax
    mov r14, [rdi+88]
    test r14, r14
    jz .Lmap
    cmp [rdi+96], rax
    jb .Lnospace
    jmp .Linit
.Lmap:
    xor edi, edi
    mov rsi, rax
    mov edx, 3
    mov r10d, 34
    mov r8, -1
    xor r9d, r9d
    mov eax, 9
    syscall
    test rax, rax
    js .Lreturn
    mov r14, rax
    mov rsi, [rsp+32]
.Linit:
    mov rdi, r14
    xor eax, eax
    lea rcx, [r12+1]
    rep stosq
    mov r15, rdi
    mov [rsp+8], r15
    mov rdi, [rsp+24]
    mov rax, [rsp]
    add rax, r14
    mov [rsp+16], rax
    xor ebp, ebp
.ifdef VECTOR_TRACE
    cmp QWORD PTR [rsp+64], 0
    jne .Lrow
    cmp r12, 32
    jb .Lrow
    cmp QWORD PTR [rdi+72], 4095
    ja .Lrow
    jmp .Lvector
    .include "trace_vector.inc"
.endif
.Lrow:
    mov rax, [rdi+24]
    movzx r10d, BYTE PTR [rax+rbp]
    cmp r10d, 20
    ja .Lsymbol
    imul r10, r12
    add r10, [rdi+16]
    mov rax, [rdi+56]
    test rax, rax
    jz .Lsingle_row
    movzx r11d, BYTE PTR [rax+rbp]
    cmp r11d, 20
    ja .Lsymbol
    imul r11, r12
    add r11, [rdi+48]
    mov [rsp+40], r11
    SW_ROW 1, 1
.Lsingle_row:
.ifdef STOCK_MM
    cmp QWORD PTR [rdi+120], REV_MODE
    jne .Lnormal_row
    SW_ROW 0, 0, 1
.Lnormal_row:
.endif
    cmp QWORD PTR [rdi+120], 0
    jne .Lfold_row
    cmp QWORD PTR [rsp+64], 0
    jne .Lband_row
    SW_ROW 0, 0
.Lband_row:
    SW_ROW 0, 0, 0, 1
.Lfold_row:
    SW_ROW 0, 1
.Lrow_done:
    inc rbp
    cmp rbp, r13
    jb .Lrow

.Lafter_forward:
    # Walk back from the highest-scoring cell. Query-only consumes a query
    # position (I), target-only consumes a target position (D).
    cmp DWORD PTR [rsi], 0
    je .Lok
    mov rbx, [rsi+16]
    mov rbp, [rsi+32]
    mov r15, rbp
    imul r15, r12
    add r15, rbx
    add r15, [rsp+8]
    inc rbx
    inc rbp
    mov [rsi+16], rbx
    mov [rsi+32], rbp
    mov r8, [rsp+16]
    mov r10, [rdi+32]
    mov r11, [rdi+40]
    xor ecx, ecx
.Ltrace:
    test rbx, rbx
    jz .Lstats
    test rbp, rbp
    jz .Lstats
    movzx eax, BYTE PTR [r15]
    test ecx, ecx
    jnz .Lgap
    mov ecx, eax
    and ecx, 3
    jz .Lstats
    cmp ecx, 1
    jne .Lgap
    dec r8
    mov BYTE PTR [r8], 'M'
    dec rbx
    dec rbp
    dec r15
    sub r15, r12
    xor ecx, ecx
    mov dl, BYTE PTR [r10+rbx]
    cmp dl, BYTE PTR [r11+rbp]
    jne .Lmis
    inc QWORD PTR [rsi+48]
    jmp .Ltrace
.Lmis:
    inc QWORD PTR [rsi+56]
    jmp .Ltrace
.Lgap:
    inc QWORD PTR [rsi+80]
    dec r8
    cmp ecx, 2
    jne .Ldelete
    mov BYTE PTR [r8], 'I'
    dec rbx
    dec r15
    test eax, 4
    jnz .Ltrace
    jmp .Lopened
.Ldelete:
    mov BYTE PTR [r8], 'D'
    dec rbp
    sub r15, r12
    test eax, 8
    jnz .Ltrace
.Lopened:
    inc QWORD PTR [rsi+64]
    xor ecx, ecx
    jmp .Ltrace
.Lstats:
    inc rbx
    inc rbp
    mov [rsi+8], rbx
    mov [rsi+24], rbp
    mov r13, [rsp+16]
    mov rax, r13
    sub rax, r8
    mov [rsi+40], rax
    mov r9, [rdi+104]
    test r9, r9
    jz .Lok

.ifdef STOCK_MM
    # Reverse-prefix hits require the operations in original input order.
    # Reverse individual operations before encoding, preserving I and D.
    cmp QWORD PTR [rdi+120], REV_MODE
    jne .Lordered
    mov rcx, r8
    lea rdx, [r13-1]
.Lreverse_ops:
    cmp rcx, rdx
    jae .Lordered
    mov al, [rcx]
    mov bl, [rdx]
    mov [rcx], bl
    mov [rdx], al
    inc rcx
    dec rdx
    jmp .Lreverse_ops
.Lordered:
.endif
    # The uncompressed operations now run forward in [r8, r13).
    # Run-length encoding uses at most two bytes per input operation.
    mov r12d, 10
.Lrun:
    mov r10, r8
    mov r11b, BYTE PTR [r8]
.Lmore:
    inc r8
    cmp r8, r13
    je .Lencode
    cmp r11b, BYTE PTR [r8]
    je .Lmore
.Lencode:
    mov rax, r8
    sub rax, r10
    lea rbx, [rsp+64]
    mov rcx, rbx
.Ldigit:
    xor edx, edx
    div r12
    add dl, '0'
    dec rbx
    mov BYTE PTR [rbx], dl
    test rax, rax
    jnz .Ldigit
.Lwrite_digits:
    mov al, BYTE PTR [rbx]
    mov BYTE PTR [r9], al
    inc rbx
    inc r9
    cmp rbx, rcx
    jb .Lwrite_digits
    mov BYTE PTR [r9], r11b
    inc r9
    cmp r8, r13
    jb .Lrun
    mov BYTE PTR [r9], 0
    sub r9, [rdi+104]
    mov [rsi+72], r9
.Lok:
    xor ebx, ebx
    jmp .Lfree
.Lrange:
    mov ebx, -75
    jmp .Lfree
.Lsymbol:
    mov ebx, -22
.Lfree:
    cmp QWORD PTR [rdi+88], 0
    jne .Lstatus
    mov rdi, r14
    mov rsi, [rsp]
    mov eax, 11
    syscall
    test eax, eax
    js .Lreturn
.Lstatus:
    mov eax, ebx
    jmp .Lreturn
.Lzero:
    xor eax, eax
    jmp .Lreturn
.Linvalid:
    mov eax, -22
    jmp .Lreturn
.Lnospace:
    mov eax, -28
.Lreturn:
    add rsp, 72
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
.Lbadarg:
    mov eax, -22
    ret
.size asm_sw_trace_band, .-asm_sw_trace_band
.size asm_sw_trace, .-asm_sw_trace
.purgem SW_ROW
.section .note.GNU-stack,"",@progbits
