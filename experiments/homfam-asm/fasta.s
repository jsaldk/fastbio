# Pure x86-64 ASM FASTA reader (zero-copy mmap headers + normalized raw sequences,
# DNA/protein auto-detection matching MAFFT getnumlen) and 60-col f2cl FASTA writer.
.include "defs.inc"

.section .rodata
.balign 8
det_thresh_75: .quad 0x3fe8000000000000   # 0.75

.section .bss
.balign 64
fasta_outbuf: .skip 1048576     # 1 MiB stdout buffer

COLD_SECTION
.global fasta_read_input, fasta_write_msa

# ---- fasta_read_input() ----
# Reads g_input_path (or stdin if 0), populates:
#   g_nseq, g_hdr_ptr, g_hdr_len, g_raw_buf, g_raw_buf_sz, g_raw_off, g_raw_len,
#   g_nlen, g_max_raw_len, g_min_raw_len, g_is_dna, and active scoring globals.
fasta_read_input:
    push rbp
    push rbx
    push r12
    push r13
    push r14
    push r15

    mov rdi, [rip + g_input_path]
    test rdi, rdi
    jz .Lfr_stdin
    call sys_open_ro
    mov r12, rax                # fd
    mov rdi, r12
    call sys_fstat_size
    mov r13, rax                # file_size
    test r13, r13
    jz die_err
    mov rdi, r12
    mov rsi, r13
    call sys_mmap_file
    mov [rip + g_input_buf], rax
    mov [rip + g_input_len], r13
    mov qword ptr [rip + g_input_is_mmap], 1
    mov rdi, r12
    call sys_close
    jmp .Lfr_pass1

.Lfr_stdin:
    xor edi, edi
    call sys_read_all_fd
    test rdx, rdx
    jz die_err
    mov [rip + g_input_buf], rax
    mov [rip + g_input_len], rdx
    mov qword ptr [rip + g_input_is_mmap], 0

.Lfr_pass1:
    # Pass 1: count sequences N (lines starting with '>') and detect ATGCUN fraction
    mov r12, [rip + g_input_buf]
    mov r13, [rip + g_input_len]
    xor ebx, ebx                # pos = 0
    xor r14d, r14d              # nseq = 0
    xor r15d, r15d              # atgc_cnt = 0
    xor ebp, ebp                # alpha_cnt = 0
    xor r8d, r8d                # in_seq = 0
    mov r9d, 1                  # at_line_start = 1
    lea r10, [rip + char_detect_tbl]

.Lp1_loop:
    cmp rbx, r13
    jae .Lp1_done
    movzx eax, byte ptr [r12 + rbx]
    cmp al, 10                  # '\n'
    je .Lp1_eol
    cmp al, 13                  # '\r'
    je .Lp1_eol
    test r9d, r9d
    jz .Lp1_midline
    # At line start
    xor r9d, r9d
    cmp al, '>'
    jne .Lp1_chk_body
    # Header line: count sequence and skip to EOL
    inc r14
    mov r8d, 1
.Lp1_skip_hdr:
    inc rbx
    cmp rbx, r13
    jae .Lp1_done
    movzx eax, byte ptr [r12 + rbx]
    cmp al, 10
    je .Lp1_eol
    cmp al, 13
    je .Lp1_eol
    jmp .Lp1_skip_hdr

.Lp1_chk_body:
    test r8d, r8d
    jz .Lp1_skip_line
.Lp1_midline:
    test r8d, r8d
    jz .Lp1_adv
    # Count ATGCUN vs alphabetic up to 1,000,000
    cmp ebp, 1000000
    jae .Lp1_adv
    movzx ecx, byte ptr [r10 + rax]
    test ecx, ecx
    jz .Lp1_adv
    inc ebp
    cmp ecx, 2
    jne .Lp1_adv
    inc r15
    jmp .Lp1_adv

.Lp1_skip_line:
    inc rbx
    cmp rbx, r13
    jae .Lp1_done
    movzx eax, byte ptr [r12 + rbx]
    cmp al, 10
    je .Lp1_eol
    cmp al, 13
    je .Lp1_eol
    jmp .Lp1_skip_line

.Lp1_eol:
    mov r9d, 1
.Lp1_adv:
    inc rbx
    jmp .Lp1_loop

.Lp1_done:
    test r14, r14
    jz die_err
    mov [rip + g_nseq], r14

    # Determine DNA vs Protein
    mov rax, [rip + g_force_type]
    cmp rax, 1
    je .Lset_prot
    cmp rax, 2
    je .Lset_dna
    test ebp, ebp
    jz .Lset_prot
    cvtsi2sd xmm0, r15
    cvtsi2sd xmm1, rbp
    divsd xmm0, xmm1
    ucomisd xmm0, [rip + det_thresh_75]
    ja .Lset_dna
.Lset_prot:
    mov qword ptr [rip + g_is_dna], 0
    lea rax, [rip + prot_amino_map]
    mov [rip + g_amino_map], rax
    lea rax, [rip + blosum62_i32]
    mov [rip + g_mat_i32], rax
    lea rax, [rip + blosum62_f64]
    mov [rip + g_mat_f64], rax
    lea rax, [rip + blosum62_f64]
    mov [rip + g_fft_f64], rax
    mov dword ptr [rip + g_penalty_i32], -917
    mov rax, [rip + c_prot_pen_f64]
    mov [rip + g_penalty_f64], rax
    mov rax, [rip + c_prot_hpen_f64]
    mov [rip + g_half_penalty_f64], rax
    mov qword ptr [rip + g_fft_winsize], 20
    mov rax, [rip + c_prot_fft_thr]
    mov [rip + g_fft_thresh_f64], rax
    jmp .Lfr_alloc

.Lset_dna:
    mov qword ptr [rip + g_is_dna], 1
    lea rax, [rip + dna_amino_map]
    mov [rip + g_amino_map], rax
    lea rax, [rip + dna_mat_i32]
    mov [rip + g_mat_i32], rax
    lea rax, [rip + dna_mat_f64]
    mov [rip + g_mat_f64], rax
    lea rax, [rip + dna_fft_f64]
    mov [rip + g_fft_f64], rax
    mov dword ptr [rip + g_penalty_i32], -2753
    mov rax, [rip + c_dna_pen_f64]
    mov [rip + g_penalty_f64], rax
    mov rax, [rip + c_dna_hpen_f64]
    mov [rip + g_half_penalty_f64], rax
    mov qword ptr [rip + g_fft_winsize], 100
    mov rax, [rip + c_dna_fft_thr]
    mov [rip + g_fft_thresh_f64], rax

.Lfr_alloc:
    # Allocate per-sequence metadata arrays
    lea rdi, [r14 * 8]
    call sys_mmap_anon
    mov [rip + g_hdr_ptr], rax

    lea rdi, [r14 * 4]
    call sys_mmap_anon
    mov [rip + g_hdr_len], rax

    lea rdi, [r14 * 8]
    call sys_mmap_anon
    mov [rip + g_raw_off], rax

    lea rdi, [r14 * 4]
    call sys_mmap_anon
    mov [rip + g_raw_len], rax

    lea rdi, [r14 * 4]
    call sys_mmap_anon
    mov [rip + g_nlen], rax

    # Raw sequence buffer: input_len + nseq (for NUL/padding safety)
    lea rdi, [r13 + r14 + 64]
    mov [rip + g_raw_buf_sz], rdi
    call sys_mmap_anon
    mov [rip + g_raw_buf], rax

    # Pass 2: parse headers and normalize sequences into g_raw_buf
    # Choose normalization LUT (protein=upper, dna=lower; '*' -> '-'; keep alpha/'.'/'-')
    cmp qword ptr [rip + g_is_dna], 0
    jne .Lp2_dna_lut
    lea r10, [rip + char_norm_prot]
    jmp .Lp2_start
.Lp2_dna_lut:
    lea r10, [rip + char_norm_dna]
.Lp2_start:
    mov r12, [rip + g_input_buf]
    mov r13, [rip + g_input_len]
    mov r14, [rip + g_raw_buf]
    xor ebx, ebx                # input pos
    xor r15d, r15d              # raw_buf write offset
    mov rbp, -1                 # cur_seq_idx = -1
    mov r9d, 1                  # at_line_start = 1
    xor r8d, r8d                # cur_orig_len = 0 (includes '-')
    xor r11d, r11d              # cur_raw_len = 0 (excludes '-')

.Lp2_loop:
    cmp rbx, r13
    jae .Lp2_finish_last
    movzx eax, byte ptr [r12 + rbx]
    cmp al, 10
    je .Lp2_eol
    cmp al, 13
    je .Lp2_eol
    test r9d, r9d
    jz .Lp2_body
    xor r9d, r9d
    cmp al, '>'
    jne .Lp2_body

    # Finish previous sequence if any
    cmp rbp, 0
    jl .Lp2_new_hdr
    mov rdx, [rip + g_raw_len]
    mov dword ptr [rdx + rbp*4], r11d
    mov rdx, [rip + g_nlen]
    mov dword ptr [rdx + rbp*4], r8d

.Lp2_new_hdr:
    inc rbp
    inc rbx                     # skip '>'
    lea rax, [r12 + rbx]
    mov rdx, [rip + g_hdr_ptr]
    mov [rdx + rbp*8], rax
    mov rcx, rbx
.Lp2_hdr_scan:
    cmp rbx, r13
    jae .Lp2_hdr_end
    movzx eax, byte ptr [r12 + rbx]
    cmp al, 10
    je .Lp2_hdr_end
    cmp al, 13
    je .Lp2_hdr_end
    inc rbx
    jmp .Lp2_hdr_scan
.Lp2_hdr_end:
    mov rax, rbx
    sub rax, rcx
    cmp rax, MAX_HDR_LEN
    jbe .Lp2_hdr_cap
    mov eax, MAX_HDR_LEN
.Lp2_hdr_cap:
    mov rdx, [rip + g_hdr_len]
    mov dword ptr [rdx + rbp*4], eax
    mov rdx, [rip + g_raw_off]
    mov [rdx + rbp*8], r15
    xor r8d, r8d
    xor r11d, r11d
    mov r9d, 1
    cmp rbx, r13
    jae .Lp2_finish_last
    inc rbx                     # consume \n or \r
    jmp .Lp2_loop

.Lp2_body:
    cmp rbp, 0
    jl .Lp2_adv
    movzx ecx, byte ptr [r10 + rax]
    test ecx, ecx
    jz .Lp2_adv
    inc r8d                     # orig_len counts '-' (including converted '*')
    cmp cl, '-'
    je .Lp2_adv                 # gappick0 strips '-' from working sequence
    mov byte ptr [r14 + r15], cl
    inc r15
    inc r11d
    jmp .Lp2_adv

.Lp2_eol:
    mov r9d, 1
.Lp2_adv:
    inc rbx
    jmp .Lp2_loop

.Lp2_finish_last:
    cmp rbp, 0
    jl .Lp2_stats
    mov rdx, [rip + g_raw_len]
    mov dword ptr [rdx + rbp*4], r11d
    mov rdx, [rip + g_nlen]
    mov dword ptr [rdx + rbp*4], r8d

.Lp2_stats:
    # Compute min and max raw_len
    mov rcx, [rip + g_nseq]
    mov rdx, [rip + g_raw_len]
    mov r8, 0x7fffffff          # min
    xor r9d, r9d                # max
    xor eax, eax
.Lp2_st_loop:
    mov esi, dword ptr [rdx + rax*4]
    cmp rsi, r8
    cmovb r8, rsi
    cmp rsi, r9
    cmova r9, rsi
    inc rax
    cmp rax, rcx
    jb .Lp2_st_loop
    mov [rip + g_min_raw_len], r8
    mov [rip + g_max_raw_len], r9

    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret

# =========================================================================
# fasta_write_msa() : writes 60-col wrapped FASTA (f2cl exact) to stdout
# =========================================================================
HOT_SECTION
fasta_write_msa:
    push rbp
    push rbx
    push r12
    push r13
    push r14
    push r15

    mov r12, [rip + g_nseq]
    mov r13, [rip + g_msa_width]
    mov r14, [rip + g_msa_stride]
    lea r15, [rip + fasta_outbuf]
    xor ebx, ebx                # outbuf used
    xor ebp, ebp                # seq index i = 0

.Lfw_seq:
    cmp rbp, r12
    jae .Lfw_flush_final

    # Ensure space for '>' + header (<=254) + '\n'
    cmp rbx, 1048000
    jb .Lfw_hdr
    mov edi, 1
    mov rsi, r15
    mov rdx, rbx
    call sys_write_all
    xor ebx, ebx

.Lfw_hdr:
    mov byte ptr [r15 + rbx], '>'
    inc rbx
    mov rax, [rip + g_hdr_ptr]
    mov rsi, [rax + rbp*8]
    mov rax, [rip + g_hdr_len]
    mov ecx, dword ptr [rax + rbp*4]
    lea rdi, [r15 + rbx]
    add rbx, rcx
    rep movsb
    mov byte ptr [r15 + rbx], 10
    inc rbx

    # Write sequence in 60-byte chunks
    mov rax, rbp
    imul rax, r14
    add rax, [rip + g_msa_buf]
    mov r8, rax                 # row ptr
    xor r9d, r9d                # col offset

    test r13, r13
    jnz .Lfw_chunk
    # Empty sequence: write single '\n'
    mov byte ptr [r15 + rbx], 10
    inc rbx
    jmp .Lfw_next_seq

.Lfw_chunk:
    cmp r9, r13
    jae .Lfw_next_seq
    cmp rbx, 1048400
    jb .Lfw_copy60
    push r8
    push r9
    mov edi, 1
    mov rsi, r15
    mov rdx, rbx
    call sys_write_all
    pop r9
    pop r8
    xor ebx, ebx

.Lfw_copy60:
    mov rcx, r13
    sub rcx, r9
    cmp rcx, FASTA_WRAP
    jbe .Lfw_tail
    # Fast 60-byte AVX2 copy (32 + 32 overlapping, safe because outbuf has >=176 bytes headroom)
    vmovdqu ymm0, [r8 + r9]
    vmovdqu ymm1, [r8 + r9 + 28]
    vmovdqu [r15 + rbx], ymm0
    vmovdqu [r15 + rbx + 28], ymm1
    add rbx, 60
    mov byte ptr [r15 + rbx], 10
    inc rbx
    add r9, 60
    jmp .Lfw_chunk

.Lfw_tail:
    lea rsi, [r8 + r9]
    lea rdi, [r15 + rbx]
    add rbx, rcx
    add r9, rcx
    rep movsb
    mov byte ptr [r15 + rbx], 10
    inc rbx
    jmp .Lfw_chunk

.Lfw_next_seq:
    inc rbp
    jmp .Lfw_seq

.Lfw_flush_final:
    vzeroupper
    test rbx, rbx
    jz .Lfw_done
    mov edi, 1
    mov rsi, r15
    mov rdx, rbx
    call sys_write_all
.Lfw_done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret

.section .note.GNU-stack,"",@progbits
