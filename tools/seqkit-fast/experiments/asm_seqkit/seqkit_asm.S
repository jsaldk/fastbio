# Pure handwritten x86-64 (AVX2 + BMI + POPCNT) standalone binary for:
#   seqkit_asm stats  [-j N] INPUT.fa
#   seqkit_asm fx2tab [-j N] INPUT.fa
#
# No libc, no C/Rust wrappers, raw Linux syscalls only (open/fstat/read/write/exit).
# Plain regular Unix-LF FASTA only; gzip streams (0x1f 0x8b) and non-FASTA exit non-zero
# cleanly (missing arm for .gz, never silently wrapped).
# Output is byte-identical to `seqkit stats INPUT.fa` and `seqkit fx2tab INPUT.fa`.
.intel_syntax noprefix

.set IN_CAP,  524288
.set OUT_CAP, 524288

.bss
.balign 4096
in_buf:    .skip IN_CAP
.balign 4096
out_buf:   .skip OUT_CAP + 64
.balign 64
statbuf:   .skip 144
guess_buf: .skip 10016
num_buf:   .skip 32
sum_buf:   .skip 32
min_buf:   .skip 32
avg_buf:   .skip 32
max_buf:   .skip 32
tmp_dig:   .skip 32
fd_val:    .skip 4
path_ptr:  .skip 8
path_len:  .skip 8
type_ptr:  .skip 8
type_len:  .skip 8
fmt_ptr:   .skip 8
fmt_len:   .skip 8
guess_cnt: .skip 8

.section .rodata
s_stats:   .ascii "stats\0"
s_fx2tab:  .ascii "fx2tab\0"
s_file:    .ascii "file"
s_format:  .ascii "format"
s_type:    .ascii "type"
s_num:     .ascii "num_seqs"
s_sum:     .ascii "sum_len"
s_min:     .ascii "min_len"
s_avg:     .ascii "avg_len"
s_max:     .ascii "max_len"
s_fasta:   .ascii "FASTA"
s_dna:     .ascii "DNA"
s_rna:     .ascii "RNA"
s_prot:    .ascii "Protein"
s_unlim:   .ascii "Unlimit"
s_empty:   .ascii ""
b_nl:      .byte 10
b_gt:      .byte 62
b_cr:      .byte 13

.text
.global _start

_start:
    # argv layout on Linux x86-64: [rsp]=argc, [rsp+8]=argv[0], [rsp+16]=argv[1], ...
    mov rbx, [rsp]
    cmp rbx, 3
    jb .Lbad_args
    mov r12, [rsp + 16]         # subcommand ("stats" or "fx2tab")
    # Support `<bin> <cmd> <file>` (argc==3) or `<bin> <cmd> -j <N> <file>` (argc==5)
    cmp rbx, 3
    je .Larg3
    cmp rbx, 5
    jne .Lbad_args
    mov rax, [rsp + 24]
    cmp byte ptr [rax], '-'
    jne .Lbad_args
    cmp byte ptr [rax + 1], 'j'
    jne .Lbad_args
    cmp byte ptr [rax + 2], 0
    jne .Lbad_args
    mov r13, [rsp + 40]         # file path
    jmp .Lcheck_cmd
.Larg3:
    mov r13, [rsp + 24]         # file path

.Lcheck_cmd:
    mov [rip + path_ptr], r13
    # Compute strlen(path)
    mov rdi, r13
    xor ecx, ecx
.Lplen:
    cmp byte ptr [rdi + rcx], 0
    je .Lplen_done
    inc rcx
    jmp .Lplen
.Lplen_done:
    mov [rip + path_len], rcx

    # Check if subcommand == "stats"
    lea rdi, [rip + s_stats]
    mov rsi, r12
    call .Lstreq
    test eax, eax
    jnz .Lmode_stats

    # Check if subcommand == "fx2tab"
    lea rdi, [rip + s_fx2tab]
    mov rsi, r12
    call .Lstreq
    test eax, eax
    jnz .Lmode_fx2tab
    jmp .Lbad_args

.Lstreq:
    xor ecx, ecx
.Lstreq_loop:
    mov al, [rdi + rcx]
    mov dl, [rsi + rcx]
    cmp al, dl
    jne .Lstreq_ne
    test al, al
    jz .Lstreq_eq
    inc rcx
    jmp .Lstreq_loop
.Lstreq_eq:
    mov eax, 1
    ret
.Lstreq_ne:
    xor eax, eax
    ret

.Lopen_file:
    # open(path, O_RDONLY, 0)
    mov eax, 2
    mov rdi, [rip + path_ptr]
    xor esi, esi
    xor edx, edx
    syscall
    test rax, rax
    js .Lio_err
    mov [rip + fd_val], eax
    # fstat(fd, statbuf) -> must be regular file
    mov edi, eax
    mov eax, 5
    lea rsi, [rip + statbuf]
    syscall
    test rax, rax
    js .Lio_err
    mov eax, [rip + statbuf + 24]
    and eax, 0xf000
    cmp eax, 0x8000
    jne .Lbad_args
    # fadvise64(fd, 0, 0, POSIX_FADV_SEQUENTIAL=2)
    mov eax, 221
    mov edi, [rip + fd_val]
    xor esi, esi
    xor edx, edx
    mov r10d, 2
    syscall
    ret

# ==============================================================================
# MODE 1: seqkit stats (AVX2 32B/iter newline + BOL '>' scanner, POPCNT+TZCNT)
# Registers:
#   r8  = num_seqs
#   r9  = sum_len
#   r10 = min_len
#   r11 = max_len
#   r12 = cur_len
#   r13d = in_header (0 or 1)
#   r14d = prev_is_nl (0 or 1)
#   r15d = have_record (0 or 1)
#   rbp  = guess_len_collected (0..10000, or 10001 once first record ends)
# ==============================================================================
.Lmode_stats:
    call .Lopen_file
    vpbroadcastb ymm14, byte ptr [rip + b_nl]
    vpbroadcastb ymm15, byte ptr [rip + b_gt]
    vpbroadcastb ymm13, byte ptr [rip + b_cr]

    xor r8d, r8d
    xor r9d, r9d
    mov r10, -1
    xor r11d, r11d
    xor r12d, r12d
    xor r13d, r13d
    mov r14d, 1
    xor r15d, r15d
    xor ebp, ebp
    mov qword ptr [rip + guess_cnt], 0

.Lstats_read:
    xor eax, eax
    mov edi, [rip + fd_val]
    lea rsi, [rip + in_buf]
    mov edx, IN_CAP
    push r11                    # syscall clobbers rcx and r11 (r11 holds max_len!)
    syscall
    pop r11
    cmp rax, -4
    je .Lstats_read
    test rax, rax
    js .Lio_err
    jz .Lstats_eof

    lea rbx, [rip + in_buf]
    lea rcx, [rbx + rax]        # end ptr

    # First block checks: reject gzip magic and skip leading whitespace to first '>'
    test r15d, r15d
    jnz .Lstats_scan_block
    cmp rax, 2
    jb .Lstats_lead_ws
    cmp byte ptr [rbx], 0x1f
    jne .Lstats_lead_ws
    cmp byte ptr [rbx + 1], 0x8b
    je .Lbad_args               # gzip unsupported in pure ASM arm

.Lstats_lead_ws:
    cmp rbx, rcx
    je .Lstats_read
    movzx edx, byte ptr [rbx]
    cmp dl, 10
    je .Lstats_ws_inc
    cmp dl, 13
    je .Lstats_ws_inc
    cmp dl, 32
    je .Lstats_ws_inc
    cmp dl, 9
    je .Lstats_ws_inc
    cmp dl, '>'
    jne .Lbad_args
    mov r15d, 1
    mov r13d, 1                 # in_header = 1
    xor r14d, r14d              # prev_is_nl = 0
    inc rbx
    jmp .Lstats_scan_block
.Lstats_ws_inc:
    inc rbx
    jmp .Lstats_lead_ws

.Lstats_scan_block:
    # Fast AVX2 loop: 32 bytes per iteration
.Lstats_vec:
    lea rax, [rbx + 32]
    cmp rax, rcx
    ja .Lstats_scalar
    vmovdqu ymm0, [rbx]
    vpcmpeqb ymm3, ymm0, ymm13
    vpmovmskb eax, ymm3
    test eax, eax
    jnz .Lstats_scalar_32       # CR present in this 32B block -> exact scalar handling

    vpcmpeqb ymm1, ymm0, ymm14  # '\n'
    vpcmpeqb ymm2, ymm0, ymm15  # '>'
    vpmovmskb edi, ymm1         # edi = nl_mask
    vpmovmskb esi, ymm2         # esi = gt_mask
    mov eax, edi
    shl eax, 1
    or eax, r14d                # eax = bol_mask
    and eax, esi                # eax = hdr_mask
    mov edx, edi
    shr edx, 31                 # edx = next_prev_is_nl

    # If still collecting first-record bytes for seq_type guess (<=10000B), handle first record scalar
    cmp rbp, 10000
    jbe .Lstats_scalar_32

    test r13d, r13d
    jnz .Lstats_vec_in_hdr
    test eax, eax
    jnz .Lstats_vec_mixed
    # Pure sequence body 32 bytes: cur_len += 32 - popcnt(nl_mask)
    popcnt esi, edi
    mov eax, 32
    sub eax, esi
    add r12, rax
    mov r14d, edx
    add rbx, 32
    jmp .Lstats_vec

.Lstats_vec_in_hdr:
    test edi, edi
    jnz .Lstats_vec_mixed
    xor r14d, r14d
    add rbx, 32
    jmp .Lstats_vec

.Lstats_vec_mixed:
    # Bit-level transition loop over this 32B vector:
    # edi = nl_mask, eax = hdr_mask, edx = next_prev_is_nl
    push rcx
    push rdx
    xor ecx, ecx                # bit = 0..32
.Lstats_bit_loop:
    cmp ecx, 32
    jae .Lstats_bit_done
    test r13d, r13d
    jnz .Lstats_bit_hdr
    # in sequence: check rem_hdr = hdr_mask >> bit
    mov esi, eax
    shr esi, cl
    test esi, esi
    jz .Lstats_bit_seq_rest
    tzcnt esi, esi              # adv = ctz(rem_hdr)
    test esi, esi
    jz .Lstats_bit_close_rec
    # count non-nl bytes in [bit .. bit+adv)
    push rax
    push rdx
    mov edx, edi
    shr edx, cl
    mov eax, 1
    push rcx
    mov ecx, esi
    shl eax, cl
    pop rcx
    dec eax
    and edx, eax
    popcnt edx, edx
    mov eax, esi
    sub eax, edx
    add r12, rax
    pop rdx
    pop rax
.Lstats_bit_close_rec:
    inc r8
    add r9, r12
    cmp r12, r10
    cmovb r10, r12
    cmp r12, r11
    cmova r11, r12
    xor r12d, r12d
    mov r13d, 1
    add ecx, esi
    inc ecx
    jmp .Lstats_bit_loop

.Lstats_bit_seq_rest:
    mov esi, edi
    shr esi, cl
    popcnt esi, esi
    mov edx, 32
    sub edx, ecx
    sub edx, esi
    add r12, rdx
    jmp .Lstats_bit_done

.Lstats_bit_hdr:
    mov esi, edi
    shr esi, cl
    test esi, esi
    jz .Lstats_bit_done
    tzcnt esi, esi
    add ecx, esi
    inc ecx
    xor r13d, r13d
    jmp .Lstats_bit_loop

.Lstats_bit_done:
    pop rdx
    pop rcx
    mov r14d, edx
    add rbx, 32
    jmp .Lstats_vec

.Lstats_scalar_32:
    # Process up to 32 bytes scalar (used only for first <=10KB guess or CR lines)
    lea rdx, [rbx + 32]
    cmp rdx, rcx
    jbe .Lstats_sc_loop
    mov rdx, rcx
    jmp .Lstats_sc_loop

.Lstats_scalar:
    mov rdx, rcx
.Lstats_sc_loop:
    cmp rbx, rdx
    jae .Lstats_sc_done
    movzx eax, byte ptr [rbx]
    inc rbx
    test r13d, r13d
    jnz .Lstats_sc_hdr
    test r14d, r14d
    jz .Lstats_sc_not_gt
    cmp al, '>'
    jne .Lstats_sc_not_gt
    # Close record
    inc r8
    add r9, r12
    cmp r12, r10
    cmovb r10, r12
    cmp r12, r11
    cmova r11, r12
    xor r12d, r12d
    mov r13d, 1
    xor r14d, r14d
    cmp rbp, 10001
    je .Lstats_sc_loop
    mov [rip + guess_cnt], rbp
    mov rbp, 10001              # stop collecting first-record guess bytes
    jmp .Lstats_sc_loop
.Lstats_sc_not_gt:
    cmp al, 10
    je .Lstats_sc_nl
    cmp al, 13
    je .Lstats_sc_cr
    inc r12
    xor r14d, r14d
    cmp rbp, 10000
    jae .Lstats_sc_loop
    lea rsi, [rip + guess_buf]
    mov [rsi + rbp], al
    inc rbp
    mov [rip + guess_cnt], rbp
    jmp .Lstats_sc_loop
.Lstats_sc_nl:
    mov r14d, 1
    jmp .Lstats_sc_loop
.Lstats_sc_cr:
    xor r14d, r14d
    jmp .Lstats_sc_loop
.Lstats_sc_hdr:
    cmp al, 10
    jne .Lstats_sc_loop
    xor r13d, r13d
    mov r14d, 1
    jmp .Lstats_sc_loop

.Lstats_sc_done:
    cmp rbx, rcx
    jb .Lstats_vec
    jmp .Lstats_read

.Lstats_eof:
    vzeroupper
    test r15d, r15d
    jz .Lstats_empty
    inc r8
    add r9, r12
    cmp r12, r10
    cmovb r10, r12
    cmp r12, r11
    cmova r11, r12
    jmp .Lstats_format
.Lstats_empty:
    xor r10d, r10d

.Lstats_format:
    # Classify seq_type from guess_buf[0 .. guess_cnt] (r12/r13/r14/rcx/rsi/rdi/rax; preserve r8,r9,r10,r11!)
    test r8, r8
    jz .Ltype_empty
    mov rbp, [rip + guess_cnt]
    cmp rbp, 10000
    jbe .Lguess_len_ok
    mov rbp, 10000
.Lguess_len_ok:
    mov r12d, 1                 # is_dna
    mov r13d, 1                 # is_rna
    mov r14d, 1                 # is_prot
    xor ecx, ecx
    lea rsi, [rip + guess_buf]
.Lguess_loop:
    cmp rcx, rbp
    jae .Lguess_done
    movzx eax, byte ptr [rsi + rcx]
    inc rcx
    cmp al, 'a'
    jb .Lg_up
    cmp al, 'z'
    ja .Lg_up
    sub al, 32
.Lg_up:
    cmp al, '-'
    je .Lguess_loop
    cmp al, '.'
    je .Lguess_loop
    cmp al, ' '
    je .Lguess_loop
    cmp al, 9
    je .Lguess_loop
    # Check prot: 'A'..'Z' or '*'
    cmp al, '*'
    je .Lg_not_na
    cmp al, 'A'
    jb .Lg_none
    cmp al, 'Z'
    ja .Lg_none
    # Check DNA/RNA bitmask over 'A'..'Z' (0..25)
    # DNA letters: A(0) B(1) C(2) D(3) G(6) H(7) K(10) M(12) N(13) R(17) S(18) T(19) V(21) W(22) Y(24)
    # RNA letters: same with U(20) instead of T(19)
    sub al, 'A'
    movzx edx, al
    mov edi, 1
    push rcx
    mov ecx, edx
    shl edi, cl
    pop rcx
    # DNA mask = (1<<0)|(1<<1)|(1<<2)|(1<<3)|(1<<6)|(1<<7)|(1<<10)|(1<<12)|(1<<13)|(1<<17)|(1<<18)|(1<<19)|(1<<21)|(1<<22)|(1<<24)
    #          = 0x016E34CF
    test edi, 0x016E34CF
    jnz .Lg_chk_rna
    xor r12d, r12d
.Lg_chk_rna:
    # RNA mask = 0x017634CF
    test edi, 0x017634CF
    jnz .Lguess_loop
    xor r13d, r13d
    jmp .Lguess_loop
.Lg_not_na:
    xor r12d, r12d
    xor r13d, r13d
    jmp .Lguess_loop
.Lg_none:
    xor r12d, r12d
    xor r13d, r13d
    xor r14d, r14d
    jmp .Lguess_done

.Lguess_done:
    lea rax, [rip + s_fasta]
    mov [rip + fmt_ptr], rax
    mov qword ptr [rip + fmt_len], 5
    test r12d, r12d
    jnz .Ltype_dna
    test r13d, r13d
    jnz .Ltype_rna
    test r14d, r14d
    jnz .Ltype_prot
    lea rax, [rip + s_unlim]
    mov [rip + type_ptr], rax
    mov qword ptr [rip + type_len], 7
    jmp .Lfmt_nums
.Ltype_dna:
    lea rax, [rip + s_dna]
    mov [rip + type_ptr], rax
    mov qword ptr [rip + type_len], 3
    jmp .Lfmt_nums
.Ltype_rna:
    lea rax, [rip + s_rna]
    mov [rip + type_ptr], rax
    mov qword ptr [rip + type_len], 3
    jmp .Lfmt_nums
.Ltype_prot:
    lea rax, [rip + s_prot]
    mov [rip + type_ptr], rax
    mov qword ptr [rip + type_len], 7
    jmp .Lfmt_nums
.Ltype_empty:
    lea rax, [rip + s_empty]
    mov [rip + fmt_ptr], rax
    mov qword ptr [rip + fmt_len], 0
    mov [rip + type_ptr], rax
    mov qword ptr [rip + type_len], 0

.Lfmt_nums:
    # Format num_seqs (r8), sum_len (r9), min_len (r10), max_len (r11) with commas
    mov rdi, r8
    lea rsi, [rip + num_buf]
    call .Lfmt_commas
    mov r12, rax                # len(num_buf)

    mov rdi, r9
    lea rsi, [rip + sum_buf]
    call .Lfmt_commas
    mov r13, rax                # len(sum_buf)

    mov rdi, r10
    lea rsi, [rip + min_buf]
    call .Lfmt_commas
    mov r14, rax                # len(min_buf)

    mov rdi, r11
    lea rsi, [rip + max_buf]
    call .Lfmt_commas
    mov r15, rax                # len(max_buf)

    # Format avg_len = round_half_even(sum_len * 10 / num_seqs) into avg_buf
    mov rdi, r9
    mov rsi, r8
    lea rdx, [rip + avg_buf]
    call .Lfmt_avg
    mov rbp, rax                # len(avg_buf)

    # Compute column widths and render exact 2-space-padded table into out_buf
    # Stack stores widths w0..w7: [rsp+0]=w0, ..., [rsp+56]=w7
    sub rsp, 64
    mov rax, [rip + path_len]
    cmp rax, 4
    jge .Lw0
    mov eax, 4
.Lw0:
    mov [rsp + 0], rax

    mov rax, [rip + fmt_len]
    cmp rax, 6
    jge .Lw1
    mov eax, 6
.Lw1:
    mov [rsp + 8], rax

    mov rax, [rip + type_len]
    cmp rax, 4
    jge .Lw2
    mov eax, 4
.Lw2:
    mov [rsp + 16], rax

    mov rax, r12
    cmp rax, 8
    jge .Lw3
    mov eax, 8
.Lw3:
    mov [rsp + 24], rax

    mov rax, r13
    cmp rax, 7
    jge .Lw4
    mov eax, 7
.Lw4:
    mov [rsp + 32], rax

    mov rax, r14
    cmp rax, 7
    jge .Lw5
    mov eax, 7
.Lw5:
    mov [rsp + 40], rax

    mov rax, rbp
    cmp rax, 7
    jge .Lw6
    mov eax, 7
.Lw6:
    mov [rsp + 48], rax

    mov rax, r15
    cmp rax, 7
    jge .Lw7
    mov eax, 7
.Lw7:
    mov [rsp + 56], rax

    lea rbx, [rip + out_buf]

    # Row 0: header
    lea rsi, [rip + s_file]
    mov rdx, 4
    mov rcx, [rsp + 0]
    call .Lemit_left
    call .Lemit_2sp
    lea rsi, [rip + s_format]
    mov rdx, 6
    mov rcx, [rsp + 8]
    call .Lemit_left
    call .Lemit_2sp
    lea rsi, [rip + s_type]
    mov rdx, 4
    mov rcx, [rsp + 16]
    call .Lemit_left
    call .Lemit_2sp
    lea rsi, [rip + s_num]
    mov rdx, 8
    mov rcx, [rsp + 24]
    call .Lemit_right
    call .Lemit_2sp
    lea rsi, [rip + s_sum]
    mov rdx, 7
    mov rcx, [rsp + 32]
    call .Lemit_right
    call .Lemit_2sp
    lea rsi, [rip + s_min]
    mov rdx, 7
    mov rcx, [rsp + 40]
    call .Lemit_right
    call .Lemit_2sp
    lea rsi, [rip + s_avg]
    mov rdx, 7
    mov rcx, [rsp + 48]
    call .Lemit_right
    call .Lemit_2sp
    lea rsi, [rip + s_max]
    mov rdx, 7
    mov rcx, [rsp + 56]
    call .Lemit_right
    mov byte ptr [rbx], 10
    inc rbx

    # Row 1: values
    mov rsi, [rip + path_ptr]
    mov rdx, [rip + path_len]
    mov rcx, [rsp + 0]
    call .Lemit_left
    call .Lemit_2sp
    mov rsi, [rip + fmt_ptr]
    mov rdx, [rip + fmt_len]
    mov rcx, [rsp + 8]
    call .Lemit_left
    call .Lemit_2sp
    mov rsi, [rip + type_ptr]
    mov rdx, [rip + type_len]
    mov rcx, [rsp + 16]
    call .Lemit_left
    call .Lemit_2sp
    lea rsi, [rip + num_buf]
    mov rdx, r12
    mov rcx, [rsp + 24]
    call .Lemit_right
    call .Lemit_2sp
    lea rsi, [rip + sum_buf]
    mov rdx, r13
    mov rcx, [rsp + 32]
    call .Lemit_right
    call .Lemit_2sp
    lea rsi, [rip + min_buf]
    mov rdx, r14
    mov rcx, [rsp + 40]
    call .Lemit_right
    call .Lemit_2sp
    lea rsi, [rip + avg_buf]
    mov rdx, rbp
    mov rcx, [rsp + 48]
    call .Lemit_right
    call .Lemit_2sp
    lea rsi, [rip + max_buf]
    mov rdx, r15
    mov rcx, [rsp + 56]
    call .Lemit_right
    mov byte ptr [rbx], 10
    inc rbx

    add rsp, 64
    call .Lflush_out
    xor edi, edi
    jmp .Lexit

.Lemit_2sp:
    mov word ptr [rbx], 0x2020
    add rbx, 2
    ret

# Left-align: rsi=src, rdx=len, rcx=width, rbx=out cursor
.Lemit_left:
    push rcx
    mov rdi, rbx
    mov rcx, rdx
    rep movsb
    mov rbx, rdi
    pop rcx
    sub rcx, rdx
    jbe .Lel_done
    mov al, ' '
    mov rdi, rbx
    rep stosb
    mov rbx, rdi
.Lel_done:
    ret

# Right-align: rsi=src, rdx=len, rcx=width, rbx=out cursor
.Lemit_right:
    sub rcx, rdx
    jbe .Ler_copy
    mov al, ' '
    mov rdi, rbx
    rep stosb
    mov rbx, rdi
.Ler_copy:
    mov rdi, rbx
    mov rcx, rdx
    rep movsb
    mov rbx, rdi
    ret

# Format u64 in rdi with commas into rsi; returns byte len in rax.
.Lfmt_commas:
    push rbx
    push r12
    lea rbx, [rip + tmp_dig]
    xor ecx, ecx
    mov rax, rdi
    test rax, rax
    jnz .Lfc_div
    mov byte ptr [rsi], '0'
    mov eax, 1
    pop r12
    pop rbx
    ret
.Lfc_div:
    mov r12d, 10
.Lfc_loop:
    xor edx, edx
    div r12
    add dl, '0'
    mov [rbx + rcx], dl
    inc rcx
    test rax, rax
    jnz .Lfc_loop
    # Emit in reverse with comma when remaining digits > 0 and rem % 3 == 0
    xor eax, eax                # out index
    mov rdx, rcx                # total digits
.Lfc_rev:
    dec rcx
    mov r12b, [rbx + rcx]
    mov [rsi + rax], r12b
    inc rax
    test rcx, rcx
    jz .Lfc_done
    # check if rcx % 3 == 0
    push rax
    push rdx
    mov rax, rcx
    xor edx, edx
    mov r12d, 3
    div r12
    test edx, edx
    pop rdx
    pop rax
    jnz .Lfc_rev
    mov byte ptr [rsi + rax], ','
    inc rax
    jmp .Lfc_rev
.Lfc_done:
    pop r12
    pop rbx
    ret

# Format avg_len = round_half_even(rdi * 10 / rsi) into rdx; returns len in rax.
.Lfmt_avg:
    push rbx
    push r12
    push r13
    mov rbx, rdx                # dst
    test rsi, rsi
    jnz .Lfa_calc
    mov byte ptr [rbx], '0'
    mov eax, 1
    pop r13
    pop r12
    pop rbx
    ret
.Lfa_calc:
    # 128-bit mul: rdi * 10 -> rdx:rax, div rsi -> rax=q, rdx=rem
    mov rax, rdi
    mov r12d, 10
    mul r12                     # rdx:rax = sum_len * 10
    div rsi                     # rax = q, rdx = rem
    shl rdx, 1                  # 2 * rem
    cmp rdx, rsi
    ja .Lfa_inc
    jb .Lfa_noinc
    test eax, 1
    jz .Lfa_noinc
.Lfa_inc:
    inc rax
.Lfa_noinc:
    xor edx, edx
    mov r12d, 10
    div r12                     # rax = int_part, rdx = frac (0..9)
    mov r13, rdx                # save frac
    mov rdi, rax
    mov rsi, rbx
    call .Lfmt_commas
    test r13, r13
    jz .Lfa_done
    mov byte ptr [rbx + rax], '.'
    inc rax
    add r13b, '0'
    mov byte ptr [rbx + rax], r13b
    inc rax
.Lfa_done:
    pop r13
    pop r12
    pop rbx
    ret

# ==============================================================================
# MODE 2: seqkit fx2tab (AVX2 speculative 32B copy + '\n' mask TZCNT)
# Registers:
#   rbx = out cursor (in out_buf)
#   r12 = in cursor
#   r13 = in end
#   r14d = in_header (0 or 1)
#   r15d = prev_is_nl (0 or 1)
#   ebp  = have_record (0 or 1)
# ==============================================================================
.Lmode_fx2tab:
    call .Lopen_file
    vpbroadcastb ymm14, byte ptr [rip + b_nl]
    vpbroadcastb ymm13, byte ptr [rip + b_cr]
    lea rbx, [rip + out_buf]
    xor r14d, r14d
    mov r15d, 1
    xor ebp, ebp

.Lfx_read:
    xor eax, eax
    mov edi, [rip + fd_val]
    lea rsi, [rip + in_buf]
    mov edx, IN_CAP
    syscall
    cmp rax, -4
    je .Lfx_read
    test rax, rax
    js .Lio_err
    jz .Lfx_eof

    lea r12, [rip + in_buf]
    lea r13, [r12 + rax]

    test ebp, ebp
    jnz .Lfx_loop
    cmp rax, 2
    jb .Lfx_lead_ws
    cmp byte ptr [r12], 0x1f
    jne .Lfx_lead_ws
    cmp byte ptr [r12 + 1], 0x8b
    je .Lbad_args               # gzip unsupported in pure ASM arm

.Lfx_lead_ws:
    cmp r12, r13
    je .Lfx_read
    movzx edx, byte ptr [r12]
    cmp dl, 10
    je .Lfx_ws_inc
    cmp dl, 13
    je .Lfx_ws_inc
    cmp dl, 32
    je .Lfx_ws_inc
    cmp dl, 9
    je .Lfx_ws_inc
    cmp dl, '>'
    jne .Lbad_args
    mov ebp, 1
    mov r14d, 1
    xor r15d, r15d
    inc r12
    jmp .Lfx_loop
.Lfx_ws_inc:
    inc r12
    jmp .Lfx_lead_ws

.Lfx_loop:
    lea rax, [rip + out_buf + OUT_CAP - 64]
    cmp rbx, rax
    jbe .Lfx_vec_check
    call .Lflush_out

.Lfx_vec_check:
    lea rax, [r12 + 32]
    cmp rax, r13
    ja .Lfx_scalar

    test r14d, r14d
    jnz .Lfx_vec_hdr

    # In sequence: check BOL '>'
    test r15d, r15d
    jz .Lfx_vec_seq
    cmp byte ptr [r12], '>'
    jne .Lfx_vec_seq
    mov word ptr [rbx], 0x0a09  # '\t' then '\n'
    add rbx, 2
    mov r14d, 1
    xor r15d, r15d
    inc r12
    jmp .Lfx_loop

.Lfx_vec_seq:
    vmovdqu ymm0, [r12]
    vpcmpeqb ymm1, ymm0, ymm14
    vpcmpeqb ymm2, ymm0, ymm13
    vpmovmskb edx, ymm2
    test edx, edx
    jnz .Lfx_scalar_one
    vmovdqu [rbx], ymm0
    vpmovmskb eax, ymm1
    test eax, eax
    jz .Lfx_vec_seq_full
    tzcnt eax, eax
    add rbx, rax
    lea r12, [r12 + rax + 1]
    mov r15d, 1
    jmp .Lfx_loop
.Lfx_vec_seq_full:
    add rbx, 32
    add r12, 32
    xor r15d, r15d
    jmp .Lfx_loop

.Lfx_vec_hdr:
    vmovdqu ymm0, [r12]
    vpcmpeqb ymm1, ymm0, ymm14
    vpcmpeqb ymm2, ymm0, ymm13
    vpmovmskb edx, ymm2
    test edx, edx
    jnz .Lfx_scalar_one
    vmovdqu [rbx], ymm0
    vpmovmskb eax, ymm1
    test eax, eax
    jz .Lfx_vec_hdr_full
    tzcnt eax, eax
    add rbx, rax
    mov byte ptr [rbx], 9       # '\t'
    inc rbx
    lea r12, [r12 + rax + 1]
    xor r14d, r14d
    mov r15d, 1
    jmp .Lfx_loop
.Lfx_vec_hdr_full:
    add rbx, 32
    add r12, 32
    jmp .Lfx_loop

.Lfx_scalar_one:
    movzx eax, byte ptr [r12]
    inc r12
    cmp al, 13
    je .Lfx_loop
    test r14d, r14d
    jnz .Lfx_sc1_hdr
    test r15d, r15d
    jz .Lfx_sc1_seq
    cmp al, '>'
    jne .Lfx_sc1_seq
    mov word ptr [rbx], 0x0a09
    add rbx, 2
    mov r14d, 1
    xor r15d, r15d
    jmp .Lfx_loop
.Lfx_sc1_seq:
    cmp al, 10
    je .Lfx_sc1_nl
    mov [rbx], al
    inc rbx
    xor r15d, r15d
    jmp .Lfx_loop
.Lfx_sc1_nl:
    mov r15d, 1
    jmp .Lfx_loop
.Lfx_sc1_hdr:
    cmp al, 10
    je .Lfx_sc1_hdr_nl
    mov [rbx], al
    inc rbx
    jmp .Lfx_loop
.Lfx_sc1_hdr_nl:
    mov byte ptr [rbx], 9
    inc rbx
    xor r14d, r14d
    mov r15d, 1
    jmp .Lfx_loop

.Lfx_scalar:
    cmp r12, r13
    jae .Lfx_read
    lea rax, [rip + out_buf + OUT_CAP - 64]
    cmp rbx, rax
    jbe .Lfx_sc_tail
    call .Lflush_out
.Lfx_sc_tail:
    movzx eax, byte ptr [r12]
    inc r12
    cmp al, 13
    je .Lfx_scalar
    test r14d, r14d
    jnz .Lfx_sct_hdr
    test r15d, r15d
    jz .Lfx_sct_seq
    cmp al, '>'
    jne .Lfx_sct_seq
    mov word ptr [rbx], 0x0a09
    add rbx, 2
    mov r14d, 1
    xor r15d, r15d
    jmp .Lfx_scalar
.Lfx_sct_seq:
    cmp al, 10
    je .Lfx_sct_nl
    mov [rbx], al
    inc rbx
    xor r15d, r15d
    jmp .Lfx_scalar
.Lfx_sct_nl:
    mov r15d, 1
    jmp .Lfx_scalar
.Lfx_sct_hdr:
    cmp al, 10
    je .Lfx_sct_hdr_nl
    mov [rbx], al
    inc rbx
    jmp .Lfx_scalar
.Lfx_sct_hdr_nl:
    mov byte ptr [rbx], 9
    inc rbx
    xor r14d, r14d
    mov r15d, 1
    jmp .Lfx_scalar

.Lfx_eof:
    vzeroupper
    test ebp, ebp
    jz .Lfx_done
    lea rax, [rip + out_buf + OUT_CAP - 8]
    cmp rbx, rax
    jbe .Lfx_tail_emit
    call .Lflush_out
.Lfx_tail_emit:
    test r14d, r14d
    jz .Lfx_tail_sep
    mov byte ptr [rbx], 9
    inc rbx
.Lfx_tail_sep:
    mov word ptr [rbx], 0x0a09
    add rbx, 2
.Lfx_done:
    call .Lflush_out
    xor edi, edi
    jmp .Lexit

.Lflush_out:
    lea rsi, [rip + out_buf]
    mov rdx, rbx
    mov rbx, rsi
    sub rdx, rsi
    jz .Lfl_ret
.Lfl_wr:
    mov eax, 1
    mov edi, 1
    syscall
    cmp rax, -4
    je .Lfl_wr
    test rax, rax
    jle .Lio_err
    add rsi, rax
    sub rdx, rax
    jnz .Lfl_wr
.Lfl_ret:
    ret

.Lbad_args:
    mov edi, 64
    jmp .Lexit
.Lio_err:
    mov edi, 74
.Lexit:
    mov eax, 60
    syscall
    ud2

.section .note.GNU-stack,"",@progbits
