.equ FACTOR, 12
.include "io.inc"
    cmp qword ptr [rsp], 11
    jne .usage
    argument 1, --program
    argument 2, convert2blastmask
    argument 3, -masking_algorithm
    argument 4, dust
    argument 5, -masking_options
    argument 6, default
    argument 7, -outfmt
    argument 8, interval
    argument 9, -in
    mov rdi, [rsp+88]
    jmp .open

.parse:
    # Each maximal lowercase run needs <=24 output bytes. Runs are
    # separated by >=1 byte and each record also has a header, so
    # 12 times input length is a safe upper bound on virtual space.
.record:
    cmp byte ptr [r12], 62
    jne .bad
    inc r12
    cmp r12, r13
    je .bad
    cmp byte ptr [r12], 10
    je .bad
.header:
    mov al, [r12]
    inc r12
    cmp r12, r13
    je .bad
    cmp al, 10
    jne .header
    xor ebx, ebx                  # record position ignoring LF
    mov ebp, -1                   # first lowercase offset or -1
.scan:
    cmp r12, r13
    je .end
    movzx eax, byte ptr [r12]
    cmp al, 62
    je .boundary
    inc r12
    cmp al, 10
    je .scan
    mov edx, eax
    or edx, 32
    sub edx, 97
    cmp edx, 25
    ja .bad
    test al, 32
    jz .upper
    cmp ebp, -1
    cmove ebp, ebx
    inc ebx
    jmp .scan
.upper:
    cmp ebp, -1
    je .advance
    call .emit
.advance:
    inc ebx
    jmp .scan
.boundary:
    cmp byte ptr [r12-1], 10
    jne .bad
.end:
    test ebx, ebx
    jz .bad
    cmp ebp, -1
    je .next
    call .emit
.next:
    cmp r12, r13
    jb .record
    jmp .publish

.emit:
    mov eax, ebp
    call .digits
    mov word ptr [r15], 0x2d20
    mov byte ptr [r15+2], 32
    add r15, 3
    lea eax, [rbx-1]
    call .digits
    mov byte ptr [r15], 10
    inc r15
    mov ebp, -1
    ret

.digits:
    # Render one nonnegative coordinate in the reserved stack scratch.
    lea rsi, [rsp+64]
    mov ecx, 10
.loop:
    xor edx, edx
    div ecx
    add dl, 48
    dec rsi
    mov [rsi], dl
    test eax, eax
    jnz .loop
    lea rcx, [rsp+64]
    sub rcx, rsi
    mov rdi, r15
    rep movsb
    mov r15, rdi
    ret
