# GNU as, Linux x86-64, no runtime. One stable regular gzip file to stdout.
# r12 = first unread or partially read input byte, ebp = its bit index.
# r13 = input end, r14 = output cursor, r15 = current member's output base.
.intel_syntax noprefix
.equ MAXIN,  134217728
.equ MAXOUT, 268435456
.equ TBYTES, 131072
.section .rodata
code_order: .byte 16,17,18,0,8,7,9,6,10,5,11,4,12,3,13,2,14,1,15
length_base: .word 3,4,5,6,7,8,9,10,11,13,15,17,19,23,27,31,35,43,51,59,67,83,99,115,131,163,195,227,258
length_bits: .byte 0,0,0,0,0,0,0,0,1,1,1,1,2,2,2,2,3,3,3,3,4,4,4,4,5,5,5,5,0
dist_base: .word 1,2,3,4,5,7,9,13,17,25,33,49,65,97,129,193,257,385,513,769,1025,1537,2049,3073,4097,6145,8193,12289,16385,24577
dist_bits: .byte 0,0,0,0,1,1,2,2,3,3,4,4,5,5,6,6,7,7,8,8,9,9,10,10,11,11,12,12,13,13
.bss
.balign 64
statbuf: .skip 144
member_in: .skip 8
final_bit: .skip 4
block_count: .skip 4
nlit: .skip 4
ndist: .skip 4
ncode: .skip 4
lit_ptr: .skip 8
dist_ptr: .skip 8
lengths: .skip 320
code_lengths: .skip 32
.balign 64
counts: .skip 64
codes: .skip 64
crc_table: .skip 8192
.skip 64
fixed_lit: .skip TBYTES
.skip 64
fixed_dist: .skip TBYTES
.skip 64
dyn_lit: .skip TBYTES
.skip 64
dyn_dist: .skip TBYTES
.skip 64
dyn_codes: .skip TBYTES
output: .skip MAXOUT
out_limit:

.text
.globl _start
_start:
    cmp qword ptr [rsp], 2
    jne unsupported
    mov rdi, [rsp+16]
    mov esi, 0x900                 # O_NONBLOCK | O_NOCTTY
    xor edx, edx
    mov eax, 2
    syscall
    test rax, rax
    js ioerr
    mov r8, rax
    mov rdi, rax
    lea rsi, [rip+statbuf]
    mov eax, 5
    syscall
    test rax, rax
    js ioerr
    mov eax, [rsi+24]
    and eax, 0xf000
    cmp eax, 0x8000
    jne unsupported
    mov rsi, [rsi+48]
    cmp rsi, MAXIN
    ja unsupported
    cmp rsi, 18
    jb malformed
    xor edi, edi
    mov edx, 1
    mov r10d, 2
    xor r9d, r9d
    mov eax, 9
    syscall
    test rax, rax
    js ioerr
    mov r12, rax
    lea r13, [rax+rsi]
    lea r14, [rip+output]
    call init_crc
    call init_fixed

member:
    mov r15, r14
    mov [rip+member_in], r12
    lea rax, [r12+18]
    cmp rax, r13
    ja malformed
    cmp word ptr [r12], 0x8b1f
    jne malformed
    cmp byte ptr [r12+2], 8
    jne malformed
    movzx eax, byte ptr [r12+3]
    test eax, 0xe0
    jnz malformed
    add r12, 10
    test eax, 4
    jz .Lname
    movzx edx, word ptr [r12]
    lea r12, [r12+rdx+2]
    cmp r12, r13
    ja malformed
.Lname:
    test eax, 8
    jz .Lcomment
    call skip_cstr
.Lcomment:
    test eax, 16
    jz .Lhcrc
    call skip_cstr
.Lhcrc:
    test eax, 2
    jz .Lstart
    lea rdx, [r12+2]
    cmp rdx, r13
    ja malformed
    mov rsi, [rip+member_in]
    mov rdi, r12
    call checksum
    cmp ax, [r12]
    jne malformed
    add r12, 2
.Lstart:
    xor ebp, ebp
block:
    inc dword ptr [rip+block_count]
    cmp dword ptr [rip+block_count], 8192
    ja unsupported
    mov ecx, 3
    call bits
    mov edx, eax
    and edx, 1
    mov [rip+final_bit], edx
    shr eax, 1
    jz stored
    cmp eax, 1
    je fixed
    cmp eax, 2
    jne malformed
    call dynamic
    lea rax, [rip+dyn_lit]
    lea rdx, [rip+dyn_dist]
    jmp compressed
fixed:
    lea rax, [rip+fixed_lit]
    lea rdx, [rip+fixed_dist]
compressed:
    mov [rip+lit_ptr], rax
    mov [rip+dist_ptr], rdx
.Lsymbol:
    mov rdi, [rip+lit_ptr]
    call symbol
    cmp eax, 256
    je block_done
    ja .Lmatch
    cmp r14, offset out_limit
    jae unsupported
    mov [r14], al
    inc r14
    jmp .Lsymbol
.Lmatch:
    sub eax, 257
    cmp eax, 28
    ja malformed
    movzx r8d, word ptr [length_base+rax*2]
    movzx ecx, byte ptr [length_bits+rax]
    call bits
    add r8d, eax
    mov rdi, [rip+dist_ptr]
    call symbol
    cmp eax, 29
    ja malformed
    movzx r9d, word ptr [dist_base+rax*2]
    movzx ecx, byte ptr [dist_bits+rax]
    call bits
    add r9d, eax
    mov rsi, r14
    sub rsi, r9
    cmp rsi, r15
    jb malformed
    mov rdi, r14
    add r14, r8
    cmp r14, offset out_limit
    ja unsupported
    mov ecx, r8d
    rep movsb                     # forward copies deliberately allow overlap
    jmp .Lsymbol
stored:
    call align_input
    lea rax, [r12+4]
    cmp rax, r13
    ja malformed
    movzx ecx, word ptr [r12]
    movzx edx, word ptr [r12+2]
    xor edx, ecx
    cmp edx, 65535
    jne malformed
    mov rsi, rax
    lea r12, [rax+rcx]
    cmp r12, r13
    ja malformed
    mov rdi, r14
    add r14, rcx
    cmp r14, offset out_limit
    ja unsupported
    rep movsb
block_done:
    cmp dword ptr [rip+final_bit], 0
    je block
    call align_input
    lea rax, [r12+8]
    cmp rax, r13
    ja malformed
    mov rax, r14
    sub rax, r15
    cmp eax, [r12+4]
    jne malformed
    mov rsi, r15
    mov rdi, r14
    call checksum
    cmp eax, [r12]
    jne malformed
    add r12, 8
    cmp r12, r13
    jb member
    lea rsi, [rip+output]
    mov rdx, r14
    sub rdx, rsi
    jz success
.Lwrite:
    mov eax, 1
    mov edi, 1
    syscall
    cmp rax, -4
    je .Lwrite
    test rax, rax
    jle ioerr
    add rsi, rax
    sub rdx, rax
    jnz .Lwrite
success:
    xor edi, edi
    jmp finish
malformed:
    mov edi, 1
    jmp finish
unsupported:
    mov edi, 64
    jmp finish
ioerr:
    mov edi, 74
finish:
    mov eax, 60
    syscall
    ud2

skip_cstr:
    cmp r12, r13
    jae malformed
    inc r12
    cmp byte ptr [r12-1], 0
    jne skip_cstr
    ret
align_input:
    neg ebp
    adc r12, 0
    xor ebp, ebp
    ret

# Read up to 16 low bits. Four-byte lookahead is within the mapping;
# every valid compressed stream includes at least 8 trailer bytes.
bits:
    lea rax, [r12+4]
    cmp rax, r13
    ja malformed
    mov edx, ecx
    mov ecx, ebp
    mov eax, [r12]
    shr eax, cl
    mov ecx, edx
    mov edx, 1
    shl edx, cl
    dec edx
    and eax, edx
    jmp advance
symbol:
    lea rax, [r12+4]
    cmp rax, r13
    ja malformed
    mov ecx, ebp
    mov eax, [r12]
    shr eax, cl
    and eax, [rdi-4]            # mask for this tree
    mov eax, [rdi+rax*4]
    test eax, eax
    jz malformed
    mov ecx, eax
    shr ecx, 16
    movzx eax, ax
advance:
    add ebp, ecx
    mov edx, ebp
    shr edx, 3
    and ebp, 7
    add r12, rdx
    ret

init_crc:
    xor ecx, ecx
.Lcrc_entry:
    mov eax, ecx
    mov edx, 8
.Lcrc_bit:
    shr eax, 1
    jnc .Lcrc_next
    xor eax, 0xedb88320
.Lcrc_next:
    dec edx
    jnz .Lcrc_bit
    mov [crc_table+rcx*4], eax
    inc ecx
    cmp ecx, 256
    jb .Lcrc_entry
    # Compute seven additional slicing tables from the base polynomial.
    xor ecx, ecx
.Lslice:
    mov eax, [crc_table+rcx*4]
    movzx edx, al
    shr eax, 8
    xor eax, [crc_table+rdx*4]
    mov [crc_table+1024+rcx*4], eax
    inc ecx
    cmp ecx, 1792
    jb .Lslice
    ret
checksum:
    mov eax, -1
    lea r11, [rdi-8]
    cmp rsi, r11
    ja .Lcrc
.balign 16
.Leight:
    xor eax, [rsi]
    mov edx, [rsi+4]
    movzx ecx, al
    mov r8d, [crc_table+7168+rcx*4]
    movzx ecx, ah
    mov r9d, [crc_table+6144+rcx*4]
    shr eax, 16
    movzx ecx, dl
    mov r10d, [crc_table+3072+rcx*4]
    movzx ecx, dh
    xor r8d, [crc_table+2048+rcx*4]
    shr edx, 16
    movzx ecx, al
    xor r9d, [crc_table+5120+rcx*4]
    shr eax, 8
    xor r10d, [crc_table+4096+rax*4]
    movzx ecx, dl
    xor r8d, [crc_table+1024+rcx*4]
    shr edx, 8
    mov eax, [crc_table+rdx*4]
    xor r9d, r10d
    xor eax, r8d
    xor eax, r9d
    add rsi, 8
    cmp rsi, r11
    jbe .Leight
.Lcrc:
    cmp rsi, rdi
    jae .Lcrc_done
    movzx edx, byte ptr [rsi]
    xor dl, al
    shr eax, 8
    xor eax, [crc_table+rdx*4]
    inc rsi
    jmp .Lcrc
.Lcrc_done:
    not eax
    ret

# Construct canonical codes from at most 320 lengths. Reverse code bits for
# little-endian lookahead and replicate across unused high bits of the index.
# rdi table, rsi lengths, ecx count, edx kind (0 codes, 1 literal, 2 distance).
build_table:
    mov r8, rdi
    mov r9, rsi
    mov r10d, ecx
    mov r11d, edx
    xor eax, eax
    # A complete tree rewrites every visible entry. The only possible
    # incomplete trees use zero or one bit, so clear those two entries.
    mov [rdi], rax
    xor edx, edx
    lea rdi, [rip+counts]
    mov ecx, 8
    rep stosq
    xor ebx, ebx
.Lcount:
    movzx eax, byte ptr [r9+rbx]
    cmp eax, 15
    ja malformed
    test eax, eax
    jz .Lskip_zero
    cmp eax, edx
    cmova edx, eax
    inc dword ptr [counts+rax*4]
.Lskip_zero:
    inc ebx
    cmp ebx, r10d
    jb .Lcount
    mov ecx, edx
    mov eax, 1
    shl eax, cl
    dec eax
    mov [r8-4], eax
    mov ecx, 1
    mov edx, 1
    xor eax, eax
.Lprepare:
    add edx, edx
    sub edx, [counts+rcx*4]
    js malformed
    add eax, [counts+rcx*4-4]
    add eax, eax
    mov [codes+rcx*4], eax
    inc ecx
    cmp ecx, 16
    jb .Lprepare
    test edx, edx
    jz .Lpopulate
    test r11d, r11d
    jz malformed                 # code-length alphabet must be complete
    cmp edx, 16384
    jne .Lempty_tree
    cmp dword ptr [rip+counts+4], 1
    je .Lpopulate                # one symbol of length one
.Lempty_tree:
    cmp r11d, 2
    jne malformed
    cmp edx, 32768
    jne malformed
    ret                          # empty distance tree fails on any match
.Lpopulate:
    xor ebx, ebx
.Lentry:
    movzx ecx, byte ptr [r9+rbx]
    test ecx, ecx
    jz .Lnext_entry
    mov edx, [codes+rcx*4]
    inc dword ptr [codes+rcx*4]
    mov edi, ecx
    shl edi, 16
    or edi, ebx
    mov esi, 1
    shl esi, cl
    xor eax, eax
.Lreverse:
    shr edx, 1
    adc eax, eax
    dec ecx
    jnz .Lreverse
.Lfill:
    mov [r8+rax*4], edi
    add eax, esi
    cmp eax, [r8-4]
    jbe .Lfill
.Lnext_entry:
    inc ebx
    cmp ebx, r10d
    jb .Lentry
    ret

init_fixed:
    lea rdi, [rip+lengths]
    mov ecx, 144
    mov al, 8
    rep stosb
    mov ecx, 112
    mov al, 9
    rep stosb
    mov ecx, 24
    mov al, 7
    rep stosb
    mov ecx, 8
    mov al, 8
    rep stosb
    mov ecx, 32
    mov al, 5
    rep stosb
    lea rsi, [rip+lengths]
    lea rdi, [rip+fixed_lit]
    mov ecx, 288
    mov edx, 1
    call build_table
    lea rsi, [rip+lengths+288]
    lea rdi, [rip+fixed_dist]
    mov ecx, 32
    mov edx, 2
    jmp build_table

dynamic:
    mov ecx, 5
    call bits
    add eax, 257
    cmp eax, 286
    ja malformed
    mov [rip+nlit], eax
    mov ecx, 5
    call bits
    inc eax
    cmp eax, 30
    ja malformed
    mov [rip+ndist], eax
    mov ecx, 4
    call bits
    add eax, 4
    mov [rip+ncode], eax
    lea rdi, [rip+code_lengths]
    xor eax, eax
    mov ecx, 4
    rep stosq
    xor ebx, ebx
.Lread_codes:
    mov ecx, 3
    call bits
    movzx edx, byte ptr [code_order+rbx]
    mov [code_lengths+rdx], al
    inc ebx
    cmp ebx, [rip+ncode]
    jb .Lread_codes
    lea rdi, [rip+dyn_codes]
    lea rsi, [rip+code_lengths]
    mov ecx, 19
    xor edx, edx
    call build_table
    xor r8d, r8d
    mov r10d, [rip+nlit]
    add r10d, [rip+ndist]
.Lread_lengths:
    lea rdi, [rip+dyn_codes]
    call symbol
    cmp eax, 16
    jb .Lone
    je .Lprevious
    xor r9d, r9d
    cmp eax, 17
    je .Lshort_zeros
    mov ecx, 7
    call bits
    add eax, 11
    jmp .Lrepeat
.Lshort_zeros:
    mov ecx, 3
    call bits
    add eax, 3
    jmp .Lrepeat
.Lprevious:
    test r8d, r8d
    jz malformed
    movzx r9d, byte ptr [lengths+r8-1]
    mov ecx, 2
    call bits
    add eax, 3
.Lrepeat:
    lea rdi, [lengths+r8]
    add r8d, eax
    cmp r8d, r10d
    ja malformed
    mov ecx, eax
    mov eax, r9d
    rep stosb
    jmp .Lmore_lengths
.Lone:
    mov [lengths+r8], al
    inc r8d
.Lmore_lengths:
    cmp r8d, r10d
    jb .Lread_lengths
    cmp byte ptr [rip+lengths+256], 0
    je malformed
    lea rdi, [rip+dyn_lit]
    lea rsi, [rip+lengths]
    mov ecx, [rip+nlit]
    mov edx, 1
    call build_table
    lea rdi, [rip+dyn_dist]
    mov esi, [rip+nlit]
    add rsi, offset lengths
    mov ecx, [rip+ndist]
    mov edx, 2
    jmp build_table
.section .note.GNU-stack,"",@progbits
