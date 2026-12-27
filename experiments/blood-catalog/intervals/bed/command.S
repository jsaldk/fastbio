.equ FACTOR, 1
.include "io.inc"
    cmp qword ptr [rsp], 4
    jne .usage
    argument 1, merge
    argument 2, -i
    mov rdi, [rsp+32]
    jmp .open

.parse:
    # rbx = active chromosome, ebp = maximum end
    # [rsp] = previous start, [rsp+8/+16] = end digits and length
    xor ebx, ebx
.row:
    mov r8, r12
.chrom:
    cmp r12, r13
    jae .bad
    movzx edx, byte ptr [r12]
    inc r12
    cmp edx, 9
    je .start
    sub edx, 33
    cmp edx, 93
    jbe .chrom
    jmp .bad
.start:
    lea rax, [r8+1]
    cmp r12, rax
    je .bad
    call .decimal
    mov r10d, eax
    cmp r12, r13
    je .bad
    cmp byte ptr [r12], 9
    jne .bad
    inc r12
    mov r11, r12
    call .decimal
    mov r9d, eax
    cmp r10d, r9d
    jae .bad
    cmp r12, r13
    je .order
    cmp byte ptr [r12], 10
    jne .bad
.order:
    test rbx, rbx
    jz .begin
    mov rdi, r8
    mov rsi, rbx
    # TAB sorts before every accepted character, including for prefixes.
.compare:
    mov dl, [rdi]
    cmp dl, [rsi]
    jb .bad
    ja .split
    inc rdi
    inc rsi
    cmp dl, 9
    jne .compare
    cmp r10d, [rsp]
    jb .bad
    cmp r10d, ebp
    ja .split
    cmp r9d, ebp
    jbe .advance
    jmp .extend
.split:
    call .flush
.begin:
    mov rbx, r8
    mov rdi, r15
    mov rsi, r8
    mov rcx, r11
    sub rcx, r8
    rep movsb                     # chromosome, TAB, start, TAB
    mov r15, rdi
.extend:
    mov ebp, r9d
    mov [rsp+8], r11
    mov rax, r12
    sub rax, r11
    mov [rsp+16], rax
.advance:
    mov [rsp], r10d
    cmp r12, r13
    je .done
    inc r12
    cmp r12, r13
    jb .row
.done:
    call .flush
    jmp .publish

.flush:
    # CALL added one return address to the stack.
    mov rdi, r15
    mov rsi, [rsp+16]
    mov rcx, [rsp+24]
    rep movsb
    mov byte ptr [rdi], 10
    lea r15, [rdi+1]
    ret

.decimal:
    # Leave the delimiter for the caller. A zero must stand alone.
    cmp r12, r13
    jae .bad
    movzx eax, byte ptr [r12]
    sub eax, 48
    cmp eax, 9
    ja .bad
    inc r12
    test eax, eax
    jz .parsed
.digit:
    cmp r12, r13
    je .parsed
    movzx edx, byte ptr [r12]
    sub edx, 48
    cmp edx, 9
    ja .parsed
    imul rax, rax, 10
    add rax, rdx
    cmp rax, 2147483647
    ja .bad
    inc r12
    jmp .digit
.parsed:
    ret
