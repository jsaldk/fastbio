# Pure x86-64 ASM Stage 1: Exact 6-mer distance matrix (protein 6-group & DNA 4-group).
# Element-bitmask (<=512 bits, POPCNT) + CSR inverted index + exact precomputed lenfac
# + AVX2 4-wide exact unfused f64 conversion (ZERO FMA contraction).
.include "defs.inc"

.section .bss
.balign 64
km_tsize:       .skip 8
km_ntotal_elem: .skip 8
km_nwords:      .skip 8     # bitmask u64 words per seq (0..8)
km_ss:          .skip 8     # u32[N]
km_bitmasks:    .skip 8     # u64[N * 8]
km_inv_seq:     .skip 8     # u32[total_inv]
km_inv_sz:      .skip 8
km_rare_off:    .skip 8     # u64[N + 1]
km_rare_spans:  .skip 8     # {u32 start, u32 end}[total_rare]
km_rare_sz:     .skip 8
km_lenfac_tbl:  .skip 8     # f64[span * span] or 0 if span > 1024
km_lenfac_span: .skip 8
km_lenfac_sz:   .skip 8
km_acc_pool:    .skip 8     # u16[T * acc_stride]
km_acc_stride:  .skip 8     # u16 elements per thread (64-byte aligned)
km_acc_sz:      .skip 8
km_ovf_off:     .skip 8     # u64[N + 1] (only if km_has_ovf != 0)
km_ovf_codes:   .skip 8     # u32[total_ovf] (low16=code, hi16=extra_cnt)
km_ovf_sz:      .skip 8
km_has_ovf:     .skip 8
km_lenfacb:     .skip 8
km_lenfacc:     .skip 8
.balign 64
km_next_i:      .skip 64

COLD_SECTION
.global kmer_compute_distances

# =========================================================================
# kmer_compute_distances()
# Allocates g_dist_ptr (strict upper triangle) and g_row_off (biased row ptrs),
# computes exact stock MAFFT 7.526 6-mer distances across g_nthreads.
# =========================================================================
kmer_compute_distances:
    push rbp
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp, 64

    mov r12, [rip + g_nseq]     # N
    cmp r12, 1
    jbe .Lkm_ret

    # Allocate strict upper triangle: N * (N - 1) * 4 bytes
    lea rax, [r12 - 1]
    imul rax, r12
    shl rax, 2
    mov [rip + g_dist_bytes], rax
    mov rdi, rax
    call sys_mmap_anon
    mov [rip + g_dist_ptr], rax

    # Allocate biased row pointers: rows[i] such that d(i,j) = rows[i][j] for i < j
    lea rdi, [r12 * 8]
    call sys_mmap_anon
    mov [rip + g_row_off], rax
    mov rdx, [rip + g_dist_ptr]
    sub rdx, 8
    xor ecx, ecx
.Lkm_init_rows:
    mov [rax + rcx*8], rdx
    lea rsi, [r12 - 2]
    sub rsi, rcx
    lea rdx, [rdx + rsi*8]
    inc rcx
    cmp rcx, r12
    jb .Lkm_init_rows

    # Configure protein vs DNA constants
    cmp qword ptr [rip + g_is_dna], 0
    jne .Lkm_cfg_dna
    mov qword ptr [rip + km_tsize], KMER_TSIZE_P
    mov qword ptr [rip + km_ntotal_elem], KMER_TSIZE_P * 4
    mov rax, [rip + c_lenfacb_p]
    mov [rip + km_lenfacb], rax
    mov rax, [rip + c_lenfacc_p]
    mov [rip + km_lenfacc], rax
    lea r13, [rip + prot_amino_grp]
    mov qword ptr [rsp + 0], 6          # alphabet_size A
    mov qword ptr [rsp + 8], 7776       # TOP_POW = 6^5
    jmp .Lkm_alloc_tmp
.Lkm_cfg_dna:
    mov qword ptr [rip + km_tsize], KMER_TSIZE_D
    mov qword ptr [rip + km_ntotal_elem], KMER_TSIZE_D * 4
    mov rax, [rip + c_lenfacb_d]
    mov [rip + km_lenfacb], rax
    mov rax, [rip + c_lenfacc_d]
    mov [rip + km_lenfacc], rax
    lea r13, [rip + dna_amino_grp]
    mov qword ptr [rsp + 0], 4          # alphabet_size A
    mov qword ptr [rsp + 8], 1024       # TOP_POW = 4^5

.Lkm_alloc_tmp:
    # km_ss[N] (u32)
    lea rdi, [r12 * 4]
    call sys_mmap_anon
    mov [rip + km_ss], rax

    # Temporary buffers for encoding:
    # [rsp+16] = km_elems (u32[raw_buf_sz + 16])
    # [rsp+24] = km_seq_off (u64[N+1])
    # [rsp+32] = elem_df (u32[4*TSIZE])
    # [rsp+40] = tmp_cnt (u16[TSIZE]) + grp_buf (u8[max_raw_len + 64])
    # [rsp+48] = grp_buf_ptr
    mov rdi, [rip + g_raw_buf_sz]
    add rdi, 64
    shl rdi, 2
    mov [rsp + 56], rdi                 # km_elems_bytes
    call sys_mmap_anon
    mov [rsp + 16], rax                 # km_elems

    lea rdi, [r12 * 8 + 8]
    call sys_mmap_anon
    mov [rsp + 24], rax                 # km_seq_off

    mov rdi, [rip + km_ntotal_elem]
    shl rdi, 2
    call sys_mmap_anon
    mov [rsp + 32], rax                 # elem_df

    mov rdi, [rip + km_tsize]
    shl rdi, 1
    call sys_mmap_anon
    mov [rsp + 40], rax                 # tmp_cnt (u16[TSIZE])

    mov rdi, [rip + g_max_raw_len]
    add rdi, 64
    call sys_mmap_anon
    mov [rsp + 48], rax                 # grp_buf

    mov qword ptr [rip + km_has_ovf], 0

    # ---- Pass 1: Encode 6-mers -> elements e = (occ-1)*TSIZE + code, count elem_df ----
    xor ebx, ebx                        # seq i = 0
    xor r14d, r14d                      # write index into km_elems
    mov r15, [rsp + 16]                 # km_elems base
    mov rbp, [rsp + 40]                 # tmp_cnt base
    mov r8, [rip + g_raw_buf]
    mov r9, [rip + g_raw_off]
    mov r10, [rip + g_raw_len]

.Lenc_seq:
    mov rax, [rsp + 24]
    mov [rax + rbx*8], r14              # km_seq_off[i] = cur_idx
    cmp rbx, r12
    jae .Lenc_done

    mov rsi, [r9 + rbx*8]
    add rsi, r8                         # seq ptr
    mov ecx, dword ptr [r10 + rbx*4]    # raw_len
    cmp ecx, 6
    jb .Lenc_short

    # Filter sequence to valid group bytes in grp_buf
    mov rdi, [rsp + 48]                 # grp_buf
    xor edx, edx                        # g_cnt = 0
    xor r11d, r11d                      # p = 0
.Lenc_flt:
    movzx eax, byte ptr [rsi + r11]
    movzx eax, byte ptr [r13 + rax]
    cmp eax, 0xff
    je .Lenc_flt_next
    mov byte ptr [rdi + rdx], al
    inc rdx
.Lenc_flt_next:
    inc r11
    cmp r11, rcx
    jb .Lenc_flt

    cmp rdx, 6
    jb .Lenc_short

    # Compute first 6-mer code
    mov r11, [rsp + 0]                  # A (6 or 4)
    xor eax, eax                        # code = 0
    xor ecx, ecx
.Lenc_first6:
    imul rax, r11
    movzx esi, byte ptr [rdi + rcx]
    add rax, rsi
    inc ecx
    cmp ecx, 6
    jb .Lenc_first6

    # Record ss[i] = g_cnt - 5
    lea rcx, [rdx - 5]
    mov rsi, [rip + km_ss]
    mov dword ptr [rsi + rbx*4], ecx

    # Emit first 6-mer + slide window for k = 6..g_cnt-1
    mov r11, r14                        # seq start in km_elems (for tmp_cnt reset)
    mov ecx, 5                          # current end index in grp_buf
    jmp .Lenc_emit_code

.Lenc_slide:
    inc rcx
    cmp rcx, rdx
    jae .Lenc_reset_cnt
    # code = (code - grp[rcx - 6] * TOP_POW) * A + grp[rcx]
    movzx esi, byte ptr [rdi + rcx - 6]
    imul rsi, [rsp + 8]                 # * TOP_POW
    sub rax, rsi
    imul rax, [rsp + 0]                 # * A
    movzx esi, byte ptr [rdi + rcx]
    add rax, rsi

.Lenc_emit_code:
    movzx esi, word ptr [rbp + rax*2]   # prev count (0-based -> occ = esi + 1)
    inc word ptr [rbp + rax*2]
    cmp esi, 4
    jae .Lenc_ovf
    # e = esi * TSIZE + code
    imul rsi, [rip + km_tsize]
    add rsi, rax
    mov dword ptr [r15 + r14*4], esi
    inc r14
    mov r8, [rsp + 32]                  # elem_df
    inc dword ptr [r8 + rsi*4]
    mov r8, [rip + g_raw_buf]
    jmp .Lenc_slide

.Lenc_ovf:
    mov qword ptr [rip + km_has_ovf], 1
    mov esi, eax
    or esi, 0x80000000
    mov dword ptr [r15 + r14*4], esi
    inc r14
    jmp .Lenc_slide

.Lenc_reset_cnt:
    # Reset tmp_cnt for every emitted element of seq i
    mov rcx, r11
    mov rdi, [rip + km_tsize]
.Lenc_rst_loop:
    cmp rcx, r14
    jae .Lenc_next_seq
    mov eax, dword ptr [r15 + rcx*4]
    test eax, 0x80000000
    jnz .Lenc_rst_ovf
    # code = e % TSIZE (fast subtract loop <= 3 times)
.Lenc_mod:
    cmp rax, rdi
    jb .Lenc_rst_zero
    sub rax, rdi
    jmp .Lenc_mod
.Lenc_rst_ovf:
    and eax, 0x7fffffff
.Lenc_rst_zero:
    mov word ptr [rbp + rax*2], 0
    inc rcx
    jmp .Lenc_rst_loop

.Lenc_short:
    mov rsi, [rip + km_ss]
    mov dword ptr [rsi + rbx*4], 0
.Lenc_next_seq:
    inc rbx
    jmp .Lenc_seq

.Lenc_done:
    # Free tmp_cnt and grp_buf
    mov rdi, [rsp + 40]
    mov rsi, [rip + km_tsize]
    shl rsi, 1
    call sys_munmap
    mov rdi, [rsp + 48]
    mov rsi, [rip + g_max_raw_len]
    add rsi, 64
    call sys_munmap

    # ---- Pass 2: Select <= 512 frequent elements for bitmask ----
    # Allocate elem_bit[4*TSIZE] (i16, init -1) -> store in [rsp+40]
    mov rdi, [rip + km_ntotal_elem]
    shl rdi, 1
    call sys_mmap_anon
    mov [rsp + 40], rax                 # elem_bit (i16)
    mov rdi, rax
    mov rcx, [rip + km_ntotal_elem]
    shr rcx, 2                          # 4 i16s = 8 bytes
    mov rax, -1
    rep stosq

    # Bucket-threshold selection: thr = N/2, N/4, N/8, N/16, N/32, N/64 (stop at 512 bits or thr < 32)
    mov r8, [rsp + 32]                  # elem_df
    mov r9, [rsp + 40]                  # elem_bit
    mov r10, [rip + km_ntotal_elem]
    xor ebx, ebx                        # nbits = 0
    mov r11, r12
    shr r11, 1                          # thr = N / 2
    mov r15d, 6                         # up to 6 halving rounds
.Lsel_round:
    cmp r11, 32
    jb .Lsel_done
    xor ecx, ecx
.Lsel_scan:
    cmp rcx, r10
    jae .Lsel_next_round
    cmp word ptr [r9 + rcx*2], -1
    jne .Lsel_skip
    mov eax, dword ptr [r8 + rcx*4]
    cmp rax, r11
    jb .Lsel_skip
    mov word ptr [r9 + rcx*2], bx
    inc ebx
    cmp ebx, 512
    jae .Lsel_done
.Lsel_skip:
    inc rcx
    jmp .Lsel_scan
.Lsel_next_round:
    shr r11, 1
    dec r15d
    jnz .Lsel_round
.Lsel_done:
    # nwords = (nbits + 63) / 64
    lea rax, [rbx + 63]
    shr rax, 6
    mov [rip + km_nwords], rax

    # Allocate bitmasks[N * 8] u64 (64 bytes per seq)
    mov rdi, r12
    shl rdi, 6
    call sys_mmap_anon
    mov [rip + km_bitmasks], rax

    # ---- Pass 3: Prefix sum CSR inverted index for rare elements (elem_bit == -1 && df >= 2) ----
    # Allocate inv_off[4*TSIZE + 1] (u64) in [rsp+48], inv_cur[4*TSIZE] (u64) in r13
    mov rdi, [rip + km_ntotal_elem]
    inc rdi
    shl rdi, 3
    call sys_mmap_anon
    mov [rsp + 48], rax                 # inv_off
    mov rdi, [rip + km_ntotal_elem]
    shl rdi, 3
    call sys_mmap_anon
    mov r13, rax                        # inv_cur

    mov r10, [rip + km_ntotal_elem]
    mov r8, [rsp + 32]                  # elem_df
    mov r9, [rsp + 40]                  # elem_bit
    mov rdx, [rsp + 48]                 # inv_off
    xor ecx, ecx
    xor ebx, ebx                        # running total_inv
.Lcsr_ps:
    mov [rdx + rcx*8], rbx
    cmp rcx, r10
    jae .Lcsr_ps_done
    mov [r13 + rcx*8], rbx
    cmp word ptr [r9 + rcx*2], -1
    jne .Lcsr_ps_next
    mov eax, dword ptr [r8 + rcx*4]
    cmp eax, 2
    jb .Lcsr_ps_next
    add rbx, rax
.Lcsr_ps_next:
    inc rcx
    jmp .Lcsr_ps
.Lcsr_ps_done:
    # Allocate inv_seq[total_inv] (u32), rare_off[N+1] (u64), rare_spans[total_inv] (u64)
    lea rdi, [rbx * 4 + 64]
    mov [rip + km_inv_sz], rdi
    call sys_mmap_anon
    mov [rip + km_inv_seq], rax

    lea rdi, [r12 * 8 + 8]
    call sys_mmap_anon
    mov [rip + km_rare_off], rax

    lea rdi, [rbx * 8 + 64]
    mov [rip + km_rare_sz], rdi
    call sys_mmap_anon
    mov [rip + km_rare_spans], rax

    # If overflow exists, allocate ovf_off[N+1] & ovf_codes[total_elems]
    cmp qword ptr [rip + km_has_ovf], 0
    je .Lcsr_fill_start
    lea rdi, [r12 * 8 + 8]
    call sys_mmap_anon
    mov [rip + km_ovf_off], rax
    mov rdi, [rsp + 56]                 # max bytes = km_elems_bytes
    mov [rip + km_ovf_sz], rdi
    call sys_mmap_anon
    mov [rip + km_ovf_codes], rax

.Lcsr_fill_start:
    # Fill bitmasks, inv_seq, rare_spans (and ovf_codes if any) in one pass over i = 0..N-1
    mov r14, [rip + km_bitmasks]
    mov r15, [rsp + 16]                 # km_elems
    xor ebx, ebx                        # seq i = 0
    xor ebp, ebp                        # rare_write_idx
    xor r11d, r11d                      # ovf_write_idx

.Lfill_seq:
    mov rax, [rip + km_rare_off]
    mov [rax + rbx*8], rbp
    cmp qword ptr [rip + km_has_ovf], 0
    je .Lfill_chk_end
    mov rax, [rip + km_ovf_off]
    mov [rax + rbx*8], r11
.Lfill_chk_end:
    cmp rbx, r12
    jae .Lfill_done

    mov rax, [rsp + 24]                 # km_seq_off
    mov rcx, [rax + rbx*8]
    mov rdx, [rax + rbx*8 + 8]
    mov r8, [rsp + 32]                  # elem_df
    mov r9, [rsp + 40]                  # elem_bit

.Lfill_elem:
    cmp rcx, rdx
    jae .Lfill_next_seq
    mov eax, dword ptr [r15 + rcx*4]
    test eax, 0x80000000
    jnz .Lfill_ovf
    movsx esi, word ptr [r9 + rax*2]
    test esi, esi
    js .Lfill_rare
    # Set bit esi in bitmasks[i] (r14 + i*64)
    mov rdi, rbx
    shl rdi, 6
    bts [r14 + rdi], rsi
    jmp .Lfill_enext

.Lfill_rare:
    cmp dword ptr [r8 + rax*4], 2
    jb .Lfill_enext
    mov rsi, [r13 + rax*8]              # pos = inv_cur[e]
    lea rdi, [rsi + 1]
    mov [r13 + rax*8], rdi
    mov r10, [rip + km_inv_seq]
    mov dword ptr [r10 + rsi*4], ebx    # inv_seq[pos] = i
    mov r10, [rsp + 48]                 # inv_off
    mov r10, [r10 + rax*8 + 8]          # end = inv_off[e+1]
    cmp rdi, r10
    jae .Lfill_enext                    # no j > i in this posting list
    # Store {u32 start = rdi, u32 end = r10} into km_rare_spans[rbp]
    shl r10, 32
    or rdi, r10
    mov r10, [rip + km_rare_spans]
    mov [r10 + rbp*8], rdi
    inc rbp
    jmp .Lfill_enext

.Lfill_ovf:
    and eax, 0x7fffffff
    mov r10, [rip + km_ovf_codes]
    mov dword ptr [r10 + r11*4], eax
    inc r11
.Lfill_enext:
    inc rcx
    jmp .Lfill_elem

.Lfill_next_seq:
    inc rbx
    jmp .Lfill_seq

.Lfill_done:
    # Free temporary encoding/CSR-build buffers immediately
    mov r10, [rip + km_ntotal_elem]
    mov rdi, [rsp + 16]
    mov rsi, [rsp + 56]
    call sys_munmap
    mov rdi, [rsp + 24]
    lea rsi, [r12 * 8 + 8]
    call sys_munmap
    mov rdi, [rsp + 32]
    lea rsi, [r10 * 4]
    call sys_munmap
    mov rdi, [rsp + 40]
    lea rsi, [r10 * 2]
    call sys_munmap
    mov rdi, [rsp + 48]
    lea rsi, [r10 * 8 + 8]
    call sys_munmap
    mov rdi, r13
    lea rsi, [r10 * 8]
    call sys_munmap

    # ---- Pass 4: Precompute exact lenfac table if max_len - min_len < 1024 ----
    mov rax, [rip + g_max_raw_len]
    sub rax, [rip + g_min_raw_len]
    inc rax                             # span
    cmp rax, 1024
    ja .Llf_skip
    mov [rip + km_lenfac_span], rax
    mov rbx, rax
    imul rax, rbx
    shl rax, 3
    mov [rip + km_lenfac_sz], rax
    mov rdi, rax
    call sys_mmap_anon
    mov [rip + km_lenfac_tbl], rax
    mov r14, rax                        # tbl ptr
    mov r13, [rip + g_min_raw_len]      # min_len
    xor ecx, ecx                        # a = 0..span-1
.Llf_a:
    cmp rcx, rbx
    jae .Llf_done
    lea r8, [rcx + r13]                 # l1
    xor edx, edx                        # b = 0..span-1
.Llf_b:
    cmp rdx, rbx
    jae .Llf_a_next
    lea r9, [rdx + r13]                 # l2
    # longer = max(l1, l2), shorter = min(l1, l2)
    mov r10, r8
    mov r11, r9
    cmp r8, r9
    cmovb r10, r9                       # longer
    cmovb r11, r8                       # shorter
    test r10, r10
    jnz .Llf_calc
    movsd xmm0, [rip + c_one]
    jmp .Llf_store
.Llf_calc:
    # Exact unfused MAFFT formula:
    # lenfac = 1.0 / (((shorter / longer) * 0.1 + lenfacb / (longer + lenfacc)) + 0.01)
    cvtsi2sd xmm0, r11                  # shorter
    cvtsi2sd xmm1, r10                  # longer
    divsd xmm0, xmm1
    mulsd xmm0, [rip + c_lenfacd]
    movapd xmm2, xmm1
    addsd xmm2, [rip + km_lenfacc]
    movsd xmm3, [rip + km_lenfacb]
    divsd xmm3, xmm2
    addsd xmm0, xmm3
    addsd xmm0, [rip + c_lenfaca]
    movsd xmm1, [rip + c_one]
    divsd xmm1, xmm0
    movapd xmm0, xmm1
.Llf_store:
    mov rax, rcx
    imul rax, rbx
    add rax, rdx
    movsd [r14 + rax*8], xmm0
    inc rdx
    jmp .Llf_b
.Llf_a_next:
    inc rcx
    jmp .Llf_a
.Llf_skip:
    mov qword ptr [rip + km_lenfac_tbl], 0
    mov qword ptr [rip + km_lenfac_sz], 0
.Llf_done:

    # ---- Pass 5: Allocate per-thread u16 acc[N] pool and launch parallel pair kernel ----
    lea rax, [r12 + 31]
    and rax, -32                        # u16 elements (64-byte aligned stride)
    mov [rip + km_acc_stride], rax
    mov rdi, rax
    shl rdi, 1                          # bytes per thread
    imul rdi, [rip + g_nthreads]
    mov [rip + km_acc_sz], rdi
    call sys_mmap_anon
    mov [rip + km_acc_pool], rax

    mov qword ptr [rip + km_next_i], 0
    lea rdi, [rip + kmer_worker]
    xor esi, esi
    mov rdx, [rip + g_nthreads]
    call pool_run

    # ---- Free all temporary kmer structures ----
    mov rdi, [rip + km_acc_pool]
    mov rsi, [rip + km_acc_sz]
    call sys_munmap
    mov rdi, [rip + km_lenfac_tbl]
    mov rsi, [rip + km_lenfac_sz]
    call sys_munmap
    mov rdi, [rip + km_ss]
    lea rsi, [r12 * 4]
    call sys_munmap
    mov rdi, [rip + km_bitmasks]
    mov rsi, r12
    shl rsi, 6
    call sys_munmap
    mov rdi, [rip + km_inv_seq]
    mov rsi, [rip + km_inv_sz]
    call sys_munmap
    mov rdi, [rip + km_rare_off]
    lea rsi, [r12 * 8 + 8]
    call sys_munmap
    mov rdi, [rip + km_rare_spans]
    mov rsi, [rip + km_rare_sz]
    call sys_munmap
    cmp qword ptr [rip + km_has_ovf], 0
    je .Lkm_ret
    mov rdi, [rip + km_ovf_off]
    lea rsi, [r12 * 8 + 8]
    call sys_munmap
    mov rdi, [rip + km_ovf_codes]
    mov rsi, [rip + km_ovf_sz]
    call sys_munmap

.Lkm_ret:
    add rsp, 64
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret

# =========================================================================
# kmer_worker(rdi=tid, rsi=ctx) : parallel row-chunk 6-mer distance kernel
# =========================================================================
HOT_SECTION
kmer_worker:
    push rbp
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp, 128

    # acc ptr for this thread
    mov rax, [rip + km_acc_stride]
    imul rax, rdi
    shl rax, 1
    add rax, [rip + km_acc_pool]
    mov [rsp + 0], rax                  # acc (u16[N])

    mov r12, [rip + g_nseq]             # N
    mov rax, [rip + km_nwords]
    mov [rsp + 8], rax                  # nwords (0..8)
    mov rax, [rip + km_inv_seq]
    mov [rsp + 16], rax                 # inv_seq
    mov rax, [rip + km_bitmasks]
    mov [rsp + 24], rax                 # bitmasks
    mov rax, [rip + km_ss]
    mov [rsp + 32], rax                 # ss
    mov rax, [rip + g_raw_len]
    mov [rsp + 40], rax                 # raw_len

.Lkw_claim:
    mov rax, 16
    lock xadd qword ptr [rip + km_next_i], rax
    lea rdx, [r12 - 1]
    cmp rax, rdx
    jae .Lkw_done
    mov r13, rax                        # i
    lea r14, [rax + 16]
    cmp r14, rdx
    cmova r14, rdx                      # i_end = min(i+16, N-1)
    mov [rsp + 48], r14

.Lkw_row:
    cmp r13, [rsp + 48]
    jae .Lkw_claim

    # 1. Zero acc[i+1 .. N-1]
    mov rdi, [rsp + 0]
    lea rcx, [r13 + 1]
    lea rdi, [rdi + rcx*2]
    mov rdx, r12
    sub rdx, rcx                        # count u16s
    shl rdx, 1                          # bytes
    vpxor ymm0, ymm0, ymm0
.Lkw_z32:
    cmp rdx, 32
    jb .Lkw_z1
    vmovdqu [rdi], ymm0
    add rdi, 32
    sub rdx, 32
    jmp .Lkw_z32
.Lkw_z1:
    test rdx, rdx
    jz .Lkw_scatter
    mov byte ptr [rdi], 0
    inc rdi
    dec rdx
    jmp .Lkw_z1

.Lkw_scatter:
    # 2. Scatter rare elements into acc[j] (j > i)
    mov rbx, [rsp + 0]                  # acc
    mov r8, [rip + km_rare_off]
    mov r9, [r8 + r13*8]                # span_idx
    mov r10, [r8 + r13*8 + 8]           # span_end
    mov r11, [rip + km_rare_spans]
    mov r15, [rsp + 16]                 # inv_seq
    LOOP_ALIGN
.Lkw_sp_loop:
    cmp r9, r10
    jae .Lkw_ovf_chk
    mov rax, [r11 + r9*8]
    mov ecx, eax                        # start
    shr rax, 32                         # end
    LOOP_ALIGN
.Lkw_inv_loop:
    mov edx, dword ptr [r15 + rcx*4]
    inc word ptr [rbx + rdx*2]
    inc rcx
    cmp rcx, rax
    jb .Lkw_inv_loop
    inc r9
    jmp .Lkw_sp_loop

.Lkw_ovf_chk:
    # Exact overflow handling for sequences with 6-mer multiplicity >= 5
    cmp qword ptr [rip + km_has_ovf], 0
    je .Lkw_pairs
    mov r8, [rip + km_ovf_off]
    mov r9, [r8 + r13*8]
    mov r10, [r8 + r13*8 + 8]
    cmp r9, r10
    jae .Lkw_pairs
    # Sequence i has overflow codes [r9..r10): compare against every j > i with overflow
    mov r11, [rip + km_ovf_codes]
    lea r15, [r13 + 1]
.Lkw_ovf_j:
    cmp r15, r12
    jae .Lkw_pairs
    mov rcx, [r8 + r15*8]
    mov rdx, [r8 + r15*8 + 8]
    cmp rcx, rdx
    jae .Lkw_ovf_jnext
    # Count exact multiset intersection of ovf_codes[r9..r10) and ovf_codes[rcx..rdx)
    # (Tiny rare path: copy j's matched flags or walk matched pairs — typically < 20 items)
    # For exactness: mark matched positions in j using a small stack bitmask or scan per code
    push r9
    push r10
    mov rax, r9
.Lkw_ovf_i_code:
    cmp rax, r10
    jae .Lkw_ovf_jdone
    mov edi, dword ptr [r11 + rax*4]
    # Count how many times edi occurs in i before rax (k_i)
    mov rsi, r9
    xor ebp, ebp
.Lkw_ovf_ki:
    cmp rsi, rax
    jae .Lkw_ovf_ki_done
    cmp dword ptr [r11 + rsi*4], edi
    jne .Lkw_ovf_ki_n
    inc ebp
.Lkw_ovf_ki_n:
    inc rsi
    jmp .Lkw_ovf_ki
.Lkw_ovf_ki_done:
    # Check if j has > ebp occurrences of edi
    mov rsi, rcx
    xor r14d, r14d
.Lkw_ovf_kj:
    cmp rsi, rdx
    jae .Lkw_ovf_i_next
    cmp dword ptr [r11 + rsi*4], edi
    jne .Lkw_ovf_kj_n
    inc r14d
    cmp r14d, ebp
    ja .Lkw_ovf_hit
.Lkw_ovf_kj_n:
    inc rsi
    jmp .Lkw_ovf_kj
.Lkw_ovf_hit:
    inc word ptr [rbx + r15*2]
.Lkw_ovf_i_next:
    inc rax
    jmp .Lkw_ovf_i_code
.Lkw_ovf_jdone:
    pop r10
    pop r9
.Lkw_ovf_jnext:
    inc r15
    jmp .Lkw_ovf_j

.Lkw_pairs:
    # 3. Combine bitmask AND+POPCNT + acc[j] -> exact f64 distances into row_i[j]
    mov rax, [rip + g_row_off]
    mov r14, [rax + r13*8]              # biased row_i ptr: row_i[j] at [r14 + j*8]
    mov r8, [rsp + 32]                  # ss
    mov r9d, dword ptr [r8 + r13*4]     # ss_i
    mov [rsp + 56], r9                  # save ss_i
    mov r10, [rsp + 40]                 # raw_len
    mov eax, dword ptr [r10 + r13*4]    # len_i
    mov [rsp + 64], rax                 # save len_i

    # Precompute lenfac row pointer if table available
    mov rdx, [rip + km_lenfac_tbl]
    test rdx, rdx
    jz .Lkw_no_lftbl
    sub rax, [rip + g_min_raw_len]
    imul rax, [rip + km_lenfac_span]
    lea rdx, [rdx + rax*8]
.Lkw_no_lftbl:
    mov [rsp + 72], rdx                 # lf_row_i (or 0)

    # Bitmask pointer for row i
    mov rax, r13
    shl rax, 6
    add rax, [rsp + 24]
    mov [rsp + 80], rax                 # bm_i ptr

    lea r15, [r13 + 1]                  # j = i + 1
    mov rbx, [rsp + 0]                  # acc

    # Load AVX2 constants
    vmovapd ymm13, [rip + v_zero]
    vmovapd ymm14, [rip + v_one]
    vmovapd ymm15, [rip + v_two]

    # Fast 4-wide AVX2 loop while j + 4 <= N AND lf_row_i != 0
    cmp qword ptr [rsp + 72], 0
    je .Lkw_scalar_j
    LOOP_ALIGN
.Lkw_vec4:
    lea rax, [r15 + 4]
    cmp rax, r12
    ja .Lkw_scalar_j

    # Compute 4 common counts in [rsp+96..111] (i32[4]) and 4 bunbos in [rsp+112..127] (i32[4])
    mov rcx, [rsp + 8]                  # nwords
    mov rsi, [rsp + 80]                 # bm_i
    mov rdi, r15
    shl rdi, 6
    add rdi, [rsp + 24]                 # bm_j0

    # Lane k = 0..3: popcnt bitmask + acc[j+k]
    xor r8d, r8d                        # lane k = 0
.Lkw_lane:
    lea rax, [r15 + r8]
    movzx r9d, word ptr [rbx + rax*2]
    test rcx, rcx
    jz .Lkw_lane_store
    mov rdx, r8
    shl rdx, 6
    add rdx, rdi                        # bm_{j+k}
    xor r10d, r10d                      # word w = 0
.Lkw_pop_w:
    mov rax, [rsi + r10*8]
    and rax, [rdx + r10*8]
    popcnt rax, rax
    add r9, rax
    inc r10
    cmp r10, rcx
    jb .Lkw_pop_w
.Lkw_lane_store:
    mov dword ptr [rsp + 96 + r8*4], r9d
    # bunbo = min(ss_i, ss[j+k])
    lea rdx, [r15 + r8]
    mov rax, [rsp + 32]                 # ss
    mov eax, dword ptr [rax + rdx*4]
    mov edx, dword ptr [rsp + 56]       # ss_i
    cmp eax, edx
    cmova eax, edx
    mov dword ptr [rsp + 112 + r8*4], eax
    inc r8
    cmp r8, 4
    jb .Lkw_lane

    # Gather 4 lenfac doubles into ymm2
    mov r8, [rsp + 40]                  # raw_len
    mov r9, [rsp + 72]                  # lf_row_i
    mov r10, [rip + g_min_raw_len]
    mov eax, dword ptr [r8 + r15*4]
    sub rax, r10
    vmovsd xmm2, [r9 + rax*8]
    mov eax, dword ptr [r8 + r15*4 + 4]
    sub rax, r10
    vmovhpd xmm2, xmm2, [r9 + rax*8]
    mov eax, dword ptr [r8 + r15*4 + 8]
    sub rax, r10
    vmovsd xmm3, [r9 + rax*8]
    mov eax, dword ptr [r8 + r15*4 + 12]
    sub rax, r10
    vmovhpd xmm3, xmm3, [r9 + rax*8]
    vinsertf128 ymm2, ymm2, xmm3, 1

    # Exact unfused AVX2 conversion: (1.0 - common / bunbo) * lenfac * 2.0
    vcvtdq2pd ymm0, [rsp + 96]          # common (4 x f64)
    vcvtdq2pd ymm1, [rsp + 112]         # bunbo  (4 x f64)
    vdivpd ymm0, ymm0, ymm1
    vsubpd ymm0, ymm14, ymm0
    vmulpd ymm0, ymm0, ymm2
    vmulpd ymm0, ymm0, ymm15
    # If bunbo == 0.0 -> 2.0
    vcmppd ymm3, ymm1, ymm13, 0         # EQ_OQ
    vblendvpd ymm0, ymm0, ymm15, ymm3
    vmovupd [r14 + r15*8], ymm0

    add r15, 4
    jmp .Lkw_vec4

.Lkw_scalar_j:
    vzeroupper
.Lkw_sc_loop:
    cmp r15, r12
    jae .Lkw_row_next
    movzx r9d, word ptr [rbx + r15*2]   # acc[j]
    mov rcx, [rsp + 8]                  # nwords
    test rcx, rcx
    jz .Lkw_sc_conv
    mov rsi, [rsp + 80]                 # bm_i
    mov rdi, r15
    shl rdi, 6
    add rdi, [rsp + 24]                 # bm_j
    xor r10d, r10d
.Lkw_sc_pop:
    mov rax, [rsi + r10*8]
    and rax, [rdi + r10*8]
    popcnt rax, rax
    add r9, rax
    inc r10
    cmp r10, rcx
    jb .Lkw_sc_pop
.Lkw_sc_conv:
    # bunbo = min(ss_i, ss[j])
    mov rax, [rsp + 32]
    mov eax, dword ptr [rax + r15*4]
    mov edx, dword ptr [rsp + 56]
    cmp eax, edx
    cmova eax, edx
    test eax, eax
    jnz .Lkw_sc_nz
    movsd xmm0, [rip + c_two]
    jmp .Lkw_sc_store
.Lkw_sc_nz:
    cvtsi2sd xmm0, r9                   # common
    cvtsi2sd xmm1, rax                  # bunbo
    # lenfac
    mov r8, [rsp + 40]
    mov ecx, dword ptr [r8 + r15*4]     # len_j
    mov rdx, [rsp + 72]
    test rdx, rdx
    jz .Lkw_sc_lf_calc
    sub rcx, [rip + g_min_raw_len]
    movsd xmm2, [rdx + rcx*8]
    jmp .Lkw_sc_math
.Lkw_sc_lf_calc:
    mov rax, [rsp + 64]                 # len_i
    mov r10, rax
    mov r11, rcx
    cmp rax, rcx
    cmovb r10, rcx                      # longer
    cmovb r11, rax                      # shorter
    cvtsi2sd xmm3, r11
    cvtsi2sd xmm4, r10
    divsd xmm3, xmm4
    mulsd xmm3, [rip + c_lenfacd]
    movapd xmm5, xmm4
    addsd xmm5, [rip + km_lenfacc]
    movsd xmm2, [rip + km_lenfacb]
    divsd xmm2, xmm5
    addsd xmm3, xmm2
    addsd xmm3, [rip + c_lenfaca]
    movsd xmm2, [rip + c_one]
    divsd xmm2, xmm3
.Lkw_sc_math:
    divsd xmm0, xmm1
    movsd xmm3, [rip + c_one]
    subsd xmm3, xmm0
    mulsd xmm3, xmm2
    mulsd xmm3, [rip + c_two]
    movapd xmm0, xmm3
.Lkw_sc_store:
    movsd [r14 + r15*8], xmm0
    inc r15
    jmp .Lkw_sc_loop

.Lkw_row_next:
    inc r13
    jmp .Lkw_row

.Lkw_done:
    vzeroupper
    add rsp, 128
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret

.section .note.GNU-stack,"",@progbits
