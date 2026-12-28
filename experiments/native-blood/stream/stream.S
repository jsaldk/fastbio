# Linux x86-64-v3, one stable regular file. Link with #63 decimal/decimal.S.
# Usage: stream-asm [-H] -i FILE. Default read(2), optional fixed mmap window.
# WINDOW requires a stable regular file and Linux x86-64 4 KiB pages.
.intel_syntax noprefix
.ifndef BLOCK
.set BLOCK, 262144
.endif
.ifndef OUT
.set OUT, 131072
.endif
.if (OUT < 8256)
.error "output must hold an 8 KiB fragment and suffix"
.endif
.ifdef TALLY
.ifndef LONG128
.error "TALLY needs LONG128"
.endif
.endif
.set PIECE, 8192
.section .bss
.ifdef WINDOW
.if (BLOCK < 4096) || (BLOCK % 4096) || (BLOCK > 524288)
.error "WINDOW requires a page multiple between 4096 and 524288"
.endif
# MAP_FIXED replaces only this page-aligned reservation. One further private
# page keeps the sentinel and the last unaligned vector inside the allocation.
.balign 4096
input: .skip BLOCK+4096
.else
.balign 64
input: .skip BLOCK+128              # room for sentinel and final vector
.endif
.balign 64
output: .skip OUT
limit:
scratch: .skip PIECE
statbuf: .skip 144
word_at: .skip 8
fd: .skip 4
headers: .skip 1
.ifdef CARRY
.balign 64
saved_word: .skip 64
saved_at: .skip 8
.endif

.section .rodata
.balign 8
ignore: .quad 1,0,0,0
lf: .byte 10, 32, 9, 13, 62
.balign 64
pairs: .ascii "00010203040506070809101112131415161718192021222324252627282930313233343536373839404142434445464748495051525354555657585960616263646566676869707172737475767778798081828384858687888990919293949596979899"
.text
.global _start
_start:
    cmp qword ptr [rsp], 3
    je .Lindex
    cmp qword ptr [rsp], 4
    jne .Lusage
    mov rax, [rsp+16]
    cmp word ptr [rax], 0x482d
    jne .Lusage
    cmp byte ptr [rax+2], 0
    jne .Lusage
    mov byte ptr [rip+headers], 1
    add rsp, 8
.Lindex:
    mov rax, [rsp+16]
    cmp word ptr [rax], 0x692d
    jne .Lusage
    cmp byte ptr [rax+2], 0
    jne .Lusage
    mov eax, 13                     # rt_sigaction(SIGPIPE, SIG_IGN)
    mov edi, 13
    lea rsi, [rip+ignore]
    xor edx, edx
    mov r10d, 8
    syscall
    test rax, rax
    js .Lerror
    mov eax, 2                      # open, no blocking on FIFOs
    mov rdi, [rsp+24]
    mov esi, 0x900
    xor edx, edx
    syscall
    test rax, rax
    js .Lerror
    mov [rip+fd], eax
    mov edi, eax
    mov eax, 5                      # fstat
    lea rsi, [rip+statbuf]
    syscall
    test rax, rax
    js .Lerror
    mov eax, [rsi+24]
    and eax, 0xf000
    cmp eax, 0x8000
    jne .Lusage
.ifdef SEQUENTIAL
    # fadvise64(fd, 0, 0, POSIX_FADV_SEQUENTIAL) on this open handle only.
    mov eax, 221
    mov edi, [rip+fd]
    xor esi, esi
    xor edx, edx
    mov r10d, 2
    syscall
    test rax, rax
    jnz .Lerror
.endif
    lea r15, [rip+output]
    vpbroadcastb ymm7, byte ptr [rip+lf]
    vpbroadcastb ymm8, byte ptr [rip+lf+1]
    vpbroadcastb ymm9, byte ptr [rip+lf+2]
    vpbroadcastb ymm10, byte ptr [rip+lf+3]
    vpbroadcastb ymm6, byte ptr [rip+lf+4]
    xor r12d, r12d
    xor r13d, r13d
    call .Lread
    jz .Ldone
    cmp word ptr [r14], 0x8b1f
    je .Lusage
    jmp .Lseek

# r14 is the cursor, r13 the exclusive end, r12 + cursor the file offset.
# A sentinel LF is outside the block. The caller treats equality with r13
# as a continuation, never as a line break.
.macro newline
.Lscan\@:
    vpcmpeqb ymm0, ymm7, [r14]
    vpmovmskb eax, ymm0
    test eax, eax
    jnz .Lfound\@
    add r14, 32
    jmp .Lscan\@
.Lfound\@:
    tzcnt eax, eax
    add r14, rax
.endm

.Lskip:
    newline
    cmp r14, r13
    je .Lmore_skip
    inc r14
    cmp r14, r13
    je .Lmore_seek
.Lseek:
    cmp byte ptr [r14], '>'
    jne .Lskip

# Retain the first-word offset until the entire record has been counted.
.Lheader:
    inc r14
    lea rax, [r12+r14]
    mov [rip+word_at], rax
.Lheader_cont:
    newline
    cmp r14, r13
    je .Lmore_header
    inc r14
.Lbody:
    lea rbx, [r12+r14]              # absolute start
    xor ebp, ebp                     # body bytes excluding LF
.Lbol:
    cmp r14, r13
    je .Lmore_bol
    cmp byte ptr [r14], '>'
    je .Lrow
.Lbody_cont:
    # Count LF in 64-byte spans and stop only on LF followed by '>'.
    # The synthetic LF+marker at the end forces a stop even for long lines.
    sub rbp, r14
.ifdef LONG128
    # Look at 128 body bytes and one byte of lookahead within the window.
    # A span without LF cannot close the record. For wrapped bodies, count
    # four LF masks together unless a possible next header needs resolving.
    # Keep rbp biased by -cursor until the original .Lhit path unbiases it.
.ifdef TALLY
.Lreset_count:
    # Each byte lane sees at most four LF hits per 128 bytes.
    vpxor ymm15, ymm15, ymm15
    mov r8d, 63
.endif
.p2align 5
.Lbulk:
    lea rax, [r14+128]
    cmp rax, r13
.ifdef TALLY
    jae .Ldrain
.else
    jae .Lspan
.endif
    vpcmpeqb ymm0, ymm7, [r14]
    vpcmpeqb ymm1, ymm7, [r14+32]
    vpcmpeqb ymm2, ymm7, [r14+64]
    vpcmpeqb ymm3, ymm7, [r14+96]
    vpor ymm4, ymm0, ymm1
    vpor ymm5, ymm2, ymm3
    vpor ymm4, ymm4, ymm5
    vpmovmskb eax, ymm4
    test eax, eax
    jz .Ladvance128
    vpcmpeqb ymm11, ymm6, [r14+1]
    vpcmpeqb ymm12, ymm6, [r14+33]
    vpcmpeqb ymm13, ymm6, [r14+65]
    vpcmpeqb ymm14, ymm6, [r14+97]
    vpor ymm11, ymm11, ymm12
    vpor ymm13, ymm13, ymm14
    vpor ymm11, ymm11, ymm13
    # Equal lane numbers in different vectors may give false positives.
    # Recheck both halves in order on the original 64-byte path.
    vptest ymm11, ymm4
.ifdef TALLY
    jnz .Ldrain
    # A true compare contributes -1 modulo 256. At most 252 per lane
    # before widening, even for an all-newline body.
    vpaddb ymm0, ymm0, ymm1
    vpaddb ymm2, ymm2, ymm3
    vpaddb ymm0, ymm0, ymm2
    vpsubb ymm15, ymm15, ymm0
    dec r8d
    jnz .Ladvance128
    add r14, 128
    call .Lreduce
    jmp .Lreset_count
.Ldrain:
    cmp r8d, 63
    je .Lspan
    call .Lreduce
    jmp .Lspan
.Lreduce:
    vpxor ymm4, ymm4, ymm4
    vpsadbw ymm15, ymm15, ymm4
    vextracti128 xmm4, ymm15, 1
    vpaddq xmm4, xmm4, xmm15
    vpsrldq xmm5, xmm4, 8
    vpaddq xmm4, xmm4, xmm5
    vmovq rax, xmm4
    sub rbp, rax
    ret
.else
    jnz .Lspan
    vpmovmskb eax, ymm0
    vpmovmskb edx, ymm1
    vpmovmskb ecx, ymm2
    vpmovmskb edi, ymm3
    popcnt eax, eax
    popcnt edx, edx
    popcnt ecx, ecx
    popcnt edi, edi
    add eax, edx
    add ecx, edi
    add eax, ecx
    sub rbp, rax
.endif
.Ladvance128:
    add r14, 128
    jmp .Lbulk
.endif
.p2align 5
.Lspan:
    vpcmpeqb ymm0, ymm7, [r14]
    vpcmpeqb ymm1, ymm7, [r14+32]
    vpor ymm2, ymm0, ymm1
    vpmovmskb eax, ymm2
    test eax, eax
    jnz .Lbreaks
.Lnext:
    add r14, 64
.ifdef LONG128
.ifdef TALLY
    jmp .Lreset_count
.else
    jmp .Lbulk
.endif
.else
    jmp .Lspan
.endif
.Lbreaks:
    vpcmpeqb ymm2, ymm6, [r14+1]
    vpcmpeqb ymm3, ymm6, [r14+33]
    vpmovmskb eax, ymm0
    vpmovmskb edx, ymm1
    vpmovmskb ecx, ymm2
    vpmovmskb edi, ymm3
    shl rdx, 32
    shl rdi, 32
    or rax, rdx
    or rcx, rdi
    and rcx, rax
    jnz .Lhit
    popcnt rax, rax
    sub rbp, rax
    jmp .Lnext
.Lhit:
    tzcnt rcx, rcx
    bzhi rax, rax, rcx               # only LFs before the terminator
    popcnt rax, rax
    sub rbp, rax
    add r14, rcx
    add rbp, r14
    cmp r14, r13
    je .Lsplit
    inc r14
    jmp .Lrow
.Lsplit:
    cmp byte ptr [r14-1], 10
    je .Lmore_bol
    jmp .Lmore_body

.Lmore_skip:
    call .Lread
    jnz .Lskip
    jmp .Ldone
.Lmore_seek:
    call .Lread
    jnz .Lseek
    jmp .Ldone
.Lmore_header:
    call .Lread
    jnz .Lheader_cont
    lea rbx, [r12+r14]              # missing LF at EOF
    xor ebp, ebp
    jmp .Lrow
.Lmore_bol:
    call .Lread
    jnz .Lbol
    jmp .Lrow
.Lmore_body:
    call .Lread
    jnz .Lbody_cont

.Lrow:
    lea rax, [rip+limit-64]
    cmp r15, rax
    jbe .Lspace
    call .Lflush
.Lspace:
    cmp byte ptr [rip+headers], 0
    je .Lnumbers
    mov r10, [rip+word_at]
    lea rax, [rip+input]
    add rax, r12
    cmp r10, rax
    jb .Lold
    mov rsi, r10
    sub rsi, r12
    mov rdx, rbx
    sub rdx, r10
    # A short word is in the current block. A 32-byte copy can
    # include padding. Only the exact word length advances the cursor.
    vmovdqu ymm0, [rsi]
    vpcmpeqb ymm1, ymm0, ymm7
    vpcmpeqb ymm2, ymm0, ymm8
    vpcmpeqb ymm3, ymm0, ymm9
    vpcmpeqb ymm4, ymm0, ymm10
    vpor ymm1, ymm1, ymm2
    vpor ymm3, ymm3, ymm4
    vpor ymm1, ymm1, ymm3
    vpmovmskb eax, ymm1
    test eax, eax
    jz .Lword_slow
    tzcnt eax, eax
    lea rcx, [rip+limit-96]
    cmp r15, rcx
    ja .Lword_slow
    vmovdqu [r15], ymm0
    add r15, rax
    jmp .Lsep
.Lword_slow:
    call .Lword
    jmp .Lsep
.Lold:
.ifdef CARRY
    # Use only a complete cached prefix belonging to this exact record.
    cmp r10, [rip+saved_at]
    jne .Lrefill
    lea rsi, [rip+saved_word]
    mov edx, 64
    add r10, rdx
    call .Lword
    test r9d, r9d
    jnz .Lsep
.Lrefill:
.endif
    # Missing header bytes are revisited only for cross-block records.
    # pread64 leaves the sequential cursor intact. r10 survives flush.
    mov rdx, rbx
    sub rdx, r10
    jz .Lsep
    cmp rdx, PIECE
    jbe .Lpread
    mov edx, PIECE
.Lpread:
    mov eax, 17
    mov edi, [rip+fd]
    lea rsi, [rip+scratch]
    syscall
    cmp rax, -4
    je .Lpread
    test rax, rax
    jle .Lerror
    mov rdx, rax
    add r10, rax
    call .Lword
    test r9d, r9d
.ifdef CARRY
    jz .Lrefill
.else
    jz .Lold
.endif
.Lsep:
    mov byte ptr [r15], ' '
    inc r15
.Lnumbers:
    # Inline the common one/two-digit case. Reuse #63 for wider values.
    cmp rbp, 100
    jae .Lwide_count
    cmp ebp, 10
    jb .Lsingle
    lea rax, [rip+pairs]
    movzx eax, word ptr [rax+rbp*2]
    mov [r15], ax
    add r15, 2
    jmp .Lstart
.Lsingle:
    add ebp, 48
    mov [r15], bpl
    inc r15
    jmp .Lstart
.Lwide_count:
    mov rdi, r15
    mov rsi, rbp
    call fb_u64
    add r15, rax
.Lstart:
    mov byte ptr [r15], ' '
    inc r15
    mov rdi, r15
    mov rsi, rbx
    call fb_u64
    mov byte ptr [r15+rax], ' '
    lea r15, [r15+rax+1]
    mov rdi, r15
    lea rsi, [r12+r14]
    call fb_u64
    mov byte ptr [r15+rax], 10
    lea r15, [r15+rax+1]
    cmp r14, r13
    jb .Lheader
.Ldone:
    call .Lflush
    xor edi, edi
    jmp .Lexit

# Return ZF on EOF, with the offset of the exhausted block still valid.
.Lread:
.ifdef CARRY
    # Before replacing this block, save 64 real bytes starting at the
    # current word, if available. A shorter suffix uses the old pread path.
    # Absolute offsets keep the prefix valid through multiple refills.
    test r13, r13
    jz .Lreplace
    cmp byte ptr [rip+headers], 0
    je .Lreplace
    mov rax, [rip+word_at]
    mov rcx, rax
    sub rcx, r12
    lea rdx, [rip+input]
    cmp rcx, rdx
    jb .Lreplace
    cmp rcx, r13                   # reject wrapped offsets before adding 64
    jae .Lreplace
    lea rdx, [rcx+64]
    cmp rdx, r13
    ja .Lreplace
    vmovdqu ymm0, [rcx]
    vmovdqu ymm1, [rcx+32]
    vmovdqa [rip+saved_word], ymm0
    vmovdqa [rip+saved_word+32], ymm1
    mov [rip+saved_at], rax
.Lreplace:
.endif
    add r12, r13
    lea r14, [rip+input]
    sub r12, r14
.ifdef WINDOW
    # r9 is a multiple of BLOCK before every nonempty mapping. Only the
    # final block can be short. Its sentinel is private (copy on write).
    lea r9, [r12+r14]
    mov rsi, [rip+statbuf+48]
    sub rsi, r9
    js .Lerror
    jz .Lmapped
    cmp rsi, BLOCK
    jbe .Lmap
    mov esi, BLOCK
.Lmap:
    mov rdi, r14
    mov eax, 9
    mov edx, 3                      # PROT_READ | PROT_WRITE
    mov r10d, 0x12                  # MAP_PRIVATE | MAP_FIXED
    mov r8d, [rip+fd]
    syscall
    cmp rax, r14
    jne .Lerror
.Lmapped:
    lea r13, [r14+rsi]
    mov word ptr [r13], 0x3e0a
    test rsi, rsi
    ret
.else
.Lretry:
    xor eax, eax
    mov edi, [rip+fd]
    mov rsi, r14
    mov edx, BLOCK
    syscall
    cmp rax, -4
    je .Lretry
    test rax, rax
    js .Lerror
    lea r13, [r14+rax]
    mov word ptr [r13], 0x3e0a
    ret
.endif

# Emit a word fragment of up to rdx bytes. Return r9d=1 at a delimiter.
.Lword:
    xor ecx, ecx
    xor r9d, r9d
.Lwc:
    cmp rcx, rdx
    jae .Lcopy
    movzx eax, byte ptr [rsi+rcx]
    cmp al, 32
    je .Lstop
    cmp al, 9
    je .Lstop
    cmp al, 13
    je .Lstop
    cmp al, 10
    je .Lstop
    inc rcx
    jmp .Lwc
.Lstop:
    inc r9d
.Lcopy:
    lea rax, [rip+limit-64]
    sub rax, r15
    cmp rcx, rax
    jbe .Lappend
    push rsi
    push rcx
    call .Lflush
    pop rcx
    pop rsi
    cmp rcx, OUT-64
    jbe .Lappend
    mov rdx, rcx
    jmp .Lwrite
.Lappend:
    mov rdi, r15
    rep movsb
    mov r15, rdi
    ret
.Lflush:
    lea rsi, [rip+output]
    mov rdx, r15
    mov r15, rsi
    sub rdx, rsi
    jz .Lret
.Lwrite:
    mov eax, 1
    mov edi, 1
    syscall
    cmp rax, -4
    je .Lwrite
    test rax, rax
    jle .Lerror
    add rsi, rax
    sub rdx, rax
    jnz .Lwrite
.Lret:
    ret
.Lusage:
    mov edi, 64
    jmp .Lexit
.Lerror:
    mov edi, 74
.Lexit:
    mov eax, 60
    syscall
    ud2
.section .note.GNU-stack,"",@progbits
