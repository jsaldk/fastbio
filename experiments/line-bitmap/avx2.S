# int lf_bitmap(const uint8_t *input, size_t n, uint8_t *output)
# System V AMD64. Caller checks AVX2. One output bit per input byte.
.text
.globl lf_bitmap
.type lf_bitmap,@function
.p2align 5
lf_bitmap:
    mov $10, %eax
    vmovd %eax, %xmm0
    vpbroadcastb %xmm0, %ymm0
    cmp $128, %rsi
    jb .Lwords
.p2align 5
.Lbulk:
    vpcmpeqb     (%rdi), %ymm0, %ymm1
    vpcmpeqb   32(%rdi), %ymm0, %ymm2
    vpcmpeqb   64(%rdi), %ymm0, %ymm3
    vpcmpeqb   96(%rdi), %ymm0, %ymm4
    vpmovmskb %ymm1, %eax
    vpmovmskb %ymm2, %ecx
    vpmovmskb %ymm3, %r8d
    vpmovmskb %ymm4, %r9d
    mov %eax,   (%rdx)
    mov %ecx,  4(%rdx)
    mov %r8d,  8(%rdx)
    mov %r9d, 12(%rdx)
    add $128, %rdi
    add $16, %rdx
    sub $128, %rsi
    cmp $128, %rsi
    jae .Lbulk
.Lwords:
    cmp $32, %rsi
    jb .Ltail
    vpcmpeqb (%rdi), %ymm0, %ymm1
    vpmovmskb %ymm1, %eax
    mov %eax, (%rdx)
    add $32, %rdi
    add $4, %rdx
    sub $32, %rsi
    jmp .Lwords

# Between zero and 31 bytes remain. No vector load or rounded-up store.
.Ltail:
    test %rsi, %rsi
    jz .Ldone
    xor %eax, %eax
    xor %ecx, %ecx
.Lscan:
    cmpb $10, (%rdi,%rcx)
    jne .Lnext
    bts %ecx, %eax
.Lnext:
    inc %ecx
    cmp %ecx, %esi
    jne .Lscan
.Lemit:
    mov %al, (%rdx)
    shr $8, %eax
    inc %rdx
    sub $8, %ecx
    ja .Lemit
.Ldone:
    vzeroupper
    xor %eax, %eax
    ret
.size lf_bitmap,.-lf_bitmap
.section .note.GNU-stack,"",@progbits
