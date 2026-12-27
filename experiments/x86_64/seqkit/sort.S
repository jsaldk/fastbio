.intel_syntax noprefix
# Usage: natural-sort FILE
# Fixed operation: sort -N -j 1, default ID, one-line text records, width 60.
# Rows contain (header pointer, u32 header length, u32 ID length,
# payload pointer, u64 payload length, 32-byte key). Working entries are (rank,row pointer).
# BSS reserves virtual space. Only populated rows and indices are touched.
.equ capacity, 1048576
.bss
.balign 64
rows:   .skip capacity*64
order:  .skip capacity*16
temp:   .skip capacity*16
skip:   .skip 8
start_order: .skip 8
end_order: .skip 8
scratch: .skip 8
.balign 64
buckets: .skip 2048

.text
.global _start
_start:
    mov byte ptr [rip+fb_sort_mode], 1
    cmp qword ptr [rsp], 2
    jne fb_unsupported
    mov rdi, [rsp+16]
    call fb_map
    mov rdi, r12
    lea r14, [rip+rows]
.Lparse:
    cmp rdi, r13
    jae .Lparsed
    cmp byte ptr [rdi], '>'
    jne fb_unsupported
    lea rax, [rip+order]
    cmp r14, rax
    jae fb_unsupported
    mov [r14], rdi
    lea rsi, [rdi+1]
    call fb_line
    cmp rax, rsi
    je .Lid
    cmp byte ptr [rax-1], 13
    jne .Lid
    dec rax
.Lid:
    mov rcx, rax
    sub rcx, [r14]
    mov [r14+8], ecx
    shr rcx, 32
    jnz fb_unsupported
    call fb_word
    sub rdx, rsi
    mov [r14+12], edx
    mov [r14+16], rdi
    xor eax, eax
    cmp rdi, r13
    jae .Lsave
    cmp byte ptr [rdi], '>'
    je .Lsave
    call fb_line
    sub rax, [r14+16]
    jz .Lsave
    mov rsi, [r14+16]
    cmp byte ptr [rsi+rax-1], 13
    jne .Lsave
    dec rax
.Lsave:
    mov rcx, rax
    shr rcx, 32
    jnz fb_unsupported
    mov [r14+24], rax
    add r14, 64
    jmp .Lparse

.Lparsed:
    # Shrink the common prefix, rolling back a partial numeric token.
    lea rbx, [rip+rows]
    mov rsi, [rbx]
    inc rsi
    mov ebp, [rbx+12]
    lea rdi, [rbx+64]
.Lshared:
    cmp rdi, r14
    jae .Lboundary
    cmp ebp, [rdi+12]
    cmova ebp, [rdi+12]
    test ebp, ebp
    jz .Lranks
    mov rdx, [rdi]
    xor eax, eax
.Lcommon:
    movzx ecx, byte ptr [rsi+rax]
    cmp cl, byte ptr [rdx+rax+1]
    jne .Lshorten
    inc eax
    cmp eax, ebp
    jb .Lcommon
.Lshorten:
    mov ebp, eax
    add rdi, 64
    jmp .Lshared
.Lboundary:
    test ebp, ebp
    jz .Lranks
    movzx eax, byte ptr [rsi+rbp-1]
    sub eax, 48
    cmp eax, 9
    ja .Lranks
    dec ebp
    jmp .Lboundary
.Lranks:
    mov [rip+skip], rbp
    lea r12, [rip+order]
    mov r13, r12
.Lcache:
    mov rdi, [rbx]
    lea rdi, [rdi+rbp+1]
    mov esi, [rbx+12]
    sub rsi, rbp
    lea rdx, [rbx+32]
    call fb_wide
    mov [r13], rax
    mov [r13+8], rbx
    add r13, 16
    add rbx, 64
    cmp rbx, r14
    jb .Lcache
    mov r14, r13
    # A monotone run of strictly increasing ranks needs no merging.
    lea r8, [r12+16]
.Lordered:
    cmp r8, r14
    jae .Lprint
    mov rax, [r8-16]
    cmp rax, [r8]
    jae .Lsort
    add r8, 16
    jmp .Lordered
.Lsort:
    push r15
    lea r13, [rip+temp]
    # Stable radix passes over the eight bytes of the coarse rank.
    # A pass with only one occupied bucket needs no scatter.
    xor ebp, ebp
    lea rbx, [rip+buckets]
.Lradix:
    mov rdi, rbx
    mov ecx, 256
    xor eax, eax
    rep stosq
    mov rsi, r12
.Lcount:
    movzx eax, byte ptr [rsi+rbp]
    add qword ptr [rbx+rax*8], 16
    add rsi, 16
    cmp rsi, r14
    jb .Lcount
    mov rdx, r14
    sub rdx, r12
    cmp [rbx+rax*8], rdx
    je .Ladvance
    mov rdx, r13
    xor ecx, ecx
.Lprefixsum:
    mov rax, [rbx+rcx*8]
    mov [rbx+rcx*8], rdx
    add rdx, rax
    inc ecx
    cmp ecx, 256
    jb .Lprefixsum
    mov rsi, r12
.Lscatter:
    movzx eax, byte ptr [rsi+rbp]
    movdqa xmm0, [rsi]
    mov rdi, [rbx+rax*8]
    add qword ptr [rbx+rax*8], 16
    movdqa [rdi], xmm0
    add rsi, 16
    cmp rsi, r14
    jb .Lscatter
    mov r14, rdx
    xchg r12, r13
.Ladvance:
    inc ebp
    cmp ebp, 8
    jb .Lradix
    mov [rip+start_order], r12
    mov [rip+end_order], r14
    mov [rip+scratch], r13
.Lgroup:
    lea r8, [r12+16]
    cmp r8, r14
    jae .Lrestore
    mov rax, [r12]
    cmp rax, [r8]
    je .Ltie
    mov r12, r8
    jmp .Lgroup
.Ltie:
    add r8, 16
    cmp r8, r14
    jae .Lresort
    cmp [r8], rax
    je .Ltie
.Lresort:
    # Each tied range is independently merge-sorted by its remaining
    # key bytes, then by exact decimal-aware comparison if still tied.
    mov r14, r8
    mov r13, [rip+scratch]
    push r12
    push r14
    mov ebp, 16
.Lpass:
    mov r8, r12                     # input cursor, left run
    mov r10, r13                    # output
.Lpair:
    lea rbx, [r8+rbp]               # left limit
    cmp rbx, r14
    jae .Lunpaired
    mov r9, rbx                     # right cursor
    lea r15, [rbx+rbp]              # right limit
    cmp r15, r14
    cmova r15, r14
.balign 16
.Lmerge:
    mov rax, [r8]
    cmp rax, [r9]
    jb .Lleft
    ja .Lright
    # Resolve rank collisions with the full comparator. Choose left on equality.
    mov rax, [r8+8]
    mov r11, [r9+8]
    .irp delta,40,48,56
    mov rdx, [rax+\delta]
    cmp rdx, [r11+\delta]
    jb .Lleft
    ja .Lright
    .endr
    mov rdi, [rax]
    mov esi, [rax+12]
    mov rdx, [r11]
    mov ecx, [r11+12]
    mov rax, [rip+skip]
    lea rdi, [rdi+rax+1]
    lea rdx, [rdx+rax+1]
    sub rsi, rax
    sub rcx, rax
    push r8
    push r9
    push r10
    call fb_compare
    pop r10
    pop r9
    pop r8
    test eax, eax
    jg .Lright
.Lleft:
    movdqa xmm0, [r8]
    add r8, 16
    movdqa [r10], xmm0
    add r10, 16
    cmp r8, rbx
    jb .Lmerge
    mov rsi, r9
    mov rcx, r15
    jmp .Lrest
.Lright:
    movdqa xmm0, [r9]
    add r9, 16
    movdqa [r10], xmm0
    add r10, 16
    cmp r9, r15
    jb .Lmerge
    mov rsi, r8
    mov rcx, rbx
    jmp .Lrest
.Lunpaired:
    mov r15, r14
    mov rsi, r8
    mov rcx, r14
.Lrest:
    sub rcx, rsi
    shr rcx, 3
    mov rdi, r10
    rep movsq
    mov r10, rdi
    mov r8, r15
    cmp r8, r14
    jb .Lpair
    mov r14, r10
    xchg r12, r13
    add rbp, rbp
    lea rax, [r12+rbp]
    cmp rax, r14
    jb .Lpass
    pop rdx
    pop rdi
    cmp r12, rdi
    je .Lresume
    mov rcx, rdx
    sub rcx, rdi
    shr rcx, 3
    mov rsi, r12
    rep movsq
.Lresume:
    mov r12, rdx
    mov r14, [rip+end_order]
    jmp .Lgroup
.Lrestore:
    mov r12, [rip+start_order]
    pop r15
.Lprint:
    mov rbx, [r12+8]
    mov rsi, [rbx]
    mov edx, [rbx+8]
    call fb_emit
    mov byte ptr [r15], 10
    inc r15
    mov r8, [rbx+16]
    mov r9, [rbx+24]
.Lwrap:
    mov rsi, r8
    mov edx, 60
    cmp r9, rdx
    cmovb rdx, r9
    add r8, rdx
    sub r9, rdx
    call fb_emit
    mov byte ptr [r15], 10
    inc r15
    test r9, r9
    jnz .Lwrap
    add r12, 16
    cmp r12, r14
    jb .Lprint
    jmp fb_done
.section .note.GNU-stack,"",@progbits
