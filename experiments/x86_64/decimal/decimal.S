/* Unsigned base-10 conversion. Linux x86-64 SysV, no libc.
 * size_t fb_u64(unsigned char *dst, uint64_t value);
 * Writes precisely the returned number of bytes, no terminator.
 * The caller reserves 20 writable bytes. No callee-saved registers touched.
 */
.intel_syntax noprefix
.section .rodata
.p2align 6
.Lpairs:
    .ascii "0001020304050607080910111213141516171819"
    .ascii "2021222324252627282930313233343536373839"
    .ascii "4041424344454647484950515253545556575859"
    .ascii "6061626364656667686970717273747576777879"
    .ascii "8081828384858687888990919293949596979899"
.p2align 3
.Lthreshold:
    .quad 10,100,1000,10000,100000,1000000,10000000,100000000
    .quad 1000000000,10000000000,100000000000,1000000000000
    .quad 10000000000000,100000000000000,1000000000000000
    .quad 10000000000000000,100000000000000000,1000000000000000000
    .quad 10000000000000000000

.text
.p2align 5
.global fb_u64
.type fb_u64,@function
fb_u64:
    cmp rsi, 10
    jae .Lp
    add sil, 48
    mov byte ptr [rdi], sil
    mov eax, 1
    ret
.Lp:
    lea r11, [rip + .Lpairs]
    cmp rsi, 100
    jae .Lwide
    movzx eax, word ptr [r11 + rsi*2]
    mov word ptr [rdi], ax
    mov eax, 2
    ret
.Lwide:
    /* Decimal length = lower estimate + one comparison with the next power. */
    bsr rax, rsi
    imul eax, eax, 1233
    shr eax, 12
    lea rdx, [rip + .Lthreshold]
    cmp rsi, [rdx + rax*8]
    sbb eax, -2
    mov r9d, eax
    lea r8, [rdi + rax]
    movabs r10, 0x346dc5d63886594b
    cmp rsi, 10000
    jb .Lhead
.p2align 4
.Lblock:
    /* q = floor(x / 10000), computed with ceil(2^75 / 10000). */
    mov rax, rsi
    mul r10
    shr rdx, 11
    imul ecx, edx, 10000
    sub esi, ecx
    /* For remainders below 10000, floor(x / 100) = (x*5243) >> 19. */
    imul eax, esi, 5243
    shr eax, 19
    imul ecx, eax, 100
    sub esi, ecx
    movzx eax, word ptr [r11 + rax*2]
    movzx ecx, word ptr [r11 + rsi*2]
    mov word ptr [r8 - 4], ax
    mov word ptr [r8 - 2], cx
    sub r8, 4
    mov rsi, rdx
    cmp rdx, 10000
    jae .Lblock
.Lhead:
    cmp esi, 100
    jb .Llast
    imul edx, esi, 5243
    shr edx, 19
    imul eax, edx, 100
    sub esi, eax
    movzx eax, word ptr [r11 + rsi*2]
    mov word ptr [r8 - 2], ax
    mov esi, edx
.Llast:
    cmp esi, 10
    jb .Lodd
    movzx eax, word ptr [r11 + rsi*2]
    mov word ptr [rdi], ax
    mov eax, r9d
    ret
.Lodd:
    add sil, 48
    mov byte ptr [rdi], sil
    mov eax, r9d
    ret
.size fb_u64, .-fb_u64
.section .note.GNU-stack,"",@progbits
