# Pure x86-64 ASM Profile Math & AVX2 4-Wide Prefix-Scan DP Kernels:
#   - prof_init_in_buf / prof_alloc_cached / prof_free_cached
#   - prof_build_from_seqs (exact cpmx_calc_new + gapcountf + st_*GapCount)
#   - prof_blend_exact (exact createcpmxresult/gapfreq/og/fg)
#   - dp_profile_align (exact A__align with AVX2 5-YMM match_calc + 4-wide Hillis-Steele prefix scan)
#   - dp_pairwise_align11 (exact G__align11 with AVX2 4-wide Hillis-Steele prefix scan)
# ZERO FMA contraction; exact '>' vs '>=' ties; 100% bit-identical to MAFFT 7.526.
.include "defs.inc"

# DpArgs layout (passed in rdi to dp_profile_align)
.equ DP_PROF1,    0
.equ DP_PROF2,    8
.equ DP_THR,      16
.equ DP_OUT_OPS,  24
.equ DP_FLAGS,    32    # bit0 = head_gap, bit1 = tail_gap
.equ DP_HEAD1,    40    # f64 boundary.head1
.equ DP_HEAD2,    48    # f64 boundary.head2
.equ DP_TAIL1,    56    # f64 boundary.tail1
.equ DP_TAIL2,    64    # f64 boundary.tail2

HOT_SECTION
.global prof_bytes_needed, prof_init_in_buf, prof_alloc_cached, prof_free_cached
.global prof_alloc_cached_thr, prof_free_cached_thr
.global prof_build_from_seqs, prof_blend_exact
.global dp_profile_align, dp_pairwise_align11
.global thr_ensure_ijp, thr_ensure_vec, thr_ensure_aux

# ---- thr_ensure_ijp(rdi=thr, rsi=bytes) -> rax=ptr ----
thr_ensure_ijp:
    cmp rsi, [rdi + THR_IJP_CAP]
    jbe .Ltei_ok
    push rdi
    push rsi
    mov rsi, [rdi + THR_IJP_CAP]
    mov rdi, [rdi + THR_IJP_PTR]
    call sys_munmap
    pop rsi
    # Grow with 25% headroom, min 64 KiB
    mov rax, rsi
    shr rax, 2
    add rsi, rax
    cmp rsi, 65536
    jae .Ltei_al
    mov esi, 65536
.Ltei_al:
    add rsi, 4095
    and rsi, -4096
    push rsi
    mov rdi, rsi
    call sys_mmap_anon
    pop rsi
    pop rdi
    mov [rdi + THR_IJP_PTR], rax
    mov [rdi + THR_IJP_CAP], rsi
    ret
.Ltei_ok:
    mov rax, [rdi + THR_IJP_PTR]
    ret

# ---- thr_ensure_vec(rdi=thr, rsi=bytes) -> rax=ptr ----
thr_ensure_vec:
    cmp rsi, [rdi + THR_VEC_CAP]
    jbe .Ltev_ok
    push rdi
    push rsi
    mov rsi, [rdi + THR_VEC_CAP]
    mov rdi, [rdi + THR_VEC_PTR]
    call sys_munmap
    pop rsi
    mov rax, rsi
    shr rax, 2
    add rsi, rax
    cmp rsi, 65536
    jae .Ltev_al
    mov esi, 65536
.Ltev_al:
    add rsi, 4095
    and rsi, -4096
    push rsi
    mov rdi, rsi
    call sys_mmap_anon
    pop rsi
    pop rdi
    mov [rdi + THR_VEC_PTR], rax
    mov [rdi + THR_VEC_CAP], rsi
    ret
.Ltev_ok:
    mov rax, [rdi + THR_VEC_PTR]
    ret

# ---- thr_ensure_aux(rdi=thr, rsi=bytes) -> rax=ptr ----
thr_ensure_aux:
    cmp rsi, [rdi + THR_AUX_CAP]
    jbe .Ltea_ok
    push rdi
    push rsi
    mov rsi, [rdi + THR_AUX_CAP]
    mov rdi, [rdi + THR_AUX_PTR]
    call sys_munmap
    pop rsi
    mov rax, rsi
    shr rax, 2
    add rsi, rax
    cmp rsi, 65536
    jae .Ltea_al
    mov esi, 65536
.Ltea_al:
    add rsi, 4095
    and rsi, -4096
    push rsi
    mov rdi, rsi
    call sys_mmap_anon
    pop rsi
    pop rdi
    mov [rdi + THR_AUX_PTR], rax
    mov [rdi + THR_AUX_CAP], rsi
    ret
.Ltea_ok:
    mov rax, [rdi + THR_AUX_PTR]
    ret

# ---- prof_bytes_needed(rdi=L) -> rax=bytes (64-byte aligned) ----
prof_bytes_needed:
    # Header (64) + freqs (L*256) + 4 arrays of ((L+8)*8) padded to 64
    mov rax, rdi
    shl rax, 8                  # L * 256
    lea rcx, [rdi + 8]
    and rcx, -8                 # multiple of 8 f64s (64 bytes)
    shl rcx, 5                  # * 4 * 8 = * 32
    lea rax, [rax + rcx + 128]
    ret

# ---- prof_init_in_buf(rdi=buf, rsi=L, rdx=alloc_sz) -> rax=buf ----
# Zeroes freqs/gap/nongap/og/fg and sets Profile header pointers.
prof_init_in_buf:
    push rbx
    mov [rdi + PROF_LEN], rsi
    mov [rdi + PROF_ALLOC_SZ], rdx
    lea rax, [rdi + PROF_SIZE]
    mov [rdi + PROF_FREQS], rax
    mov rcx, rsi
    shl rcx, 8                  # freqs bytes = L * 256
    add rax, rcx
    lea r8, [rsi + 8]
    and r8, -8
    shl r8, 3                   # per-array stride (64-byte aligned)
    mov [rdi + PROF_GAP], rax
    add rax, r8
    mov [rdi + PROF_NONGAP], rax
    add rax, r8
    mov [rdi + PROF_OG], rax
    add rax, r8
    mov [rdi + PROF_FG], rax
    add rax, r8
    # Zero [rdi+PROF_SIZE .. rax) with AVX2
    lea rbx, [rdi + PROF_SIZE]
    sub rax, rbx
    vpxor ymm0, ymm0, ymm0
.Lpib_z:
    cmp rax, 64
    jb .Lpib_done
    vmovdqu [rbx], ymm0
    vmovdqu [rbx + 32], ymm0
    add rbx, 64
    sub rax, 64
    jmp .Lpib_z
.Lpib_done:
    vzeroupper
    mov rax, rdi
    pop rbx
    ret

# ---- prof_alloc_cached(rdi=L) -> rax=prof ----
prof_alloc_cached:
    push rbx
    push r12
    mov r12, rdi
    call prof_bytes_needed
    add rax, 4095
    and rax, -4096
    mov rbx, rax
    mov rdi, rax
    call sys_mmap_anon
    mov rdi, rax
    mov rsi, r12
    mov rdx, rbx
    call prof_init_in_buf
    pop r12
    pop rbx
    ret

# ---- prof_free_cached(rdi=prof) ----
prof_free_cached:
    test rdi, rdi
    jz .Lpfc_ret
    mov rsi, [rdi + PROF_ALLOC_SZ]
    test rsi, rsi
    jz .Lpfc_ret
    call sys_munmap
.Lpfc_ret:
    ret

# ---- prof_alloc_cached_thr(rdi=L, rsi=thr) -> rax=prof ----
# Reuses a per-thread pooled profile mmap when available (zero mmap/munmap syscalls!).
prof_alloc_cached_thr:
    push rbx
    push r12
    push r13
    mov r12, rdi                        # L
    mov r13, rsi                        # thr
    call prof_bytes_needed
    add rax, 4095
    and rax, -4096
    mov rbx, rax                        # need_bytes

    # Scan thr->THR_PROF_SLOTS[0..cnt-1] for smallest fit in [need, 4*need]
    mov rcx, [r13 + THR_PROF_CNT]
    test rcx, rcx
    jz .Lpact_mmap
    lea r8, [r13 + THR_PROF_SLOTS]
    lea r9, [rbx * 4]                   # max_acceptable = 4 * need
    mov r10, -1                         # best_idx
    mov r11, -1                         # best_sz (unsigned max)
    xor edx, edx
.Lpact_scan:
    mov rax, [r8 + rdx*8]
    mov rsi, [rax + PROF_ALLOC_SZ]
    cmp rsi, rbx
    jb .Lpact_sn
    cmp rsi, r9
    ja .Lpact_sn
    cmp rsi, r11
    jae .Lpact_sn
    mov r11, rsi
    mov r10, rdx
.Lpact_sn:
    inc rdx
    cmp rdx, rcx
    jb .Lpact_scan

    test r10, r10
    js .Lpact_mmap
    # Pop slot r10 (swap with last)
    mov rdi, [r8 + r10*8]               # prof buf
    dec rcx
    mov [r13 + THR_PROF_CNT], rcx
    mov rax, [r8 + rcx*8]
    mov [r8 + r10*8], rax
    mov rsi, r12                        # L
    mov rdx, r11                        # preserve original PROF_ALLOC_SZ!
    call prof_init_in_buf
    pop r13
    pop r12
    pop rbx
    ret

.Lpact_mmap:
    # Over-allocate by 25% so child->parent profile reuse almost always fits!
    mov rax, rbx
    shr rax, 2
    add rbx, rax
    add rbx, 4095
    and rbx, -4096
    mov rdi, rbx
    call sys_mmap_anon
    mov rdi, rax
    mov rsi, r12
    mov rdx, rbx
    call prof_init_in_buf
    pop r13
    pop r12
    pop rbx
    ret

# ---- prof_free_cached_thr(rdi=prof, rsi=thr) ----
prof_free_cached_thr:
    test rdi, rdi
    jz .Lpfct_ret
    mov rdx, [rdi + PROF_ALLOC_SZ]
    test rdx, rdx
    jz .Lpfct_ret
    mov rcx, [rsi + THR_PROF_CNT]
    cmp rcx, THR_PROF_MAX
    jae .Lpfct_unmap
    lea rax, [rsi + THR_PROF_SLOTS]
    mov [rax + rcx*8], rdi
    inc rcx
    mov [rsi + THR_PROF_CNT], rcx
    ret
.Lpfct_unmap:
    mov rsi, rdx
    call sys_munmap
.Lpfct_ret:
    ret

# =========================================================================
# prof_build_from_seqs(rdi=prof, rsi=seq_ptrs, rdx=weights, rcx=nseq, r8=L)
# Exact member-order accumulation matching cpmx_calc_new + gapcountf + st_*GapCount.
# =========================================================================
prof_build_from_seqs:
    push rbp
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp, 48

    mov [rsp + 0], rdi          # prof
    mov [rsp + 8], rsi          # seq_ptrs
    mov [rsp + 16], rdx         # weights
    mov [rsp + 24], rcx         # nseq
    mov [rsp + 32], r8          # L
    test r8, r8
    jz .Lpbs_ret

    mov r9, [rdi + PROF_FREQS]
    mov r10, [rdi + PROF_GAP]
    mov r11, [rdi + PROF_OG]
    mov r12, [rdi + PROF_FG]
    mov r13, [rip + g_amino_map]

    xor ebx, ebx                # s = 0
.Lpbs_seq:
    cmp rbx, [rsp + 24]
    jae .Lpbs_nongap
    mov rax, [rsp + 8]
    mov r14, [rax + rbx*8]      # seq = seq_ptrs[s]
    mov rax, [rsp + 16]
    movsd xmm0, [rax + rbx*8]   # w = weights[s]
    xor ebp, ebp                # gc_prev = 0
    xor r15d, r15d              # pos = 0
    mov rcx, [rsp + 32]         # L
    LOOP_ALIGN
.Lpbs_col:
    movzx eax, byte ptr [r14 + r15]
    cmp al, '-'
    je .Lpbs_is_gap
    cmp al, '.'
    je .Lpbs_is_gap
    # Non-gap
    test ebp, ebp
    jz .Lpbs_freq
    # Transition gap -> non-gap: closing at pos - 1
    movsd xmm1, [r12 + r15*8 - 8]
    addsd xmm1, xmm0
    movsd [r12 + r15*8 - 8], xmm1
    xor ebp, ebp
    jmp .Lpbs_freq

.Lpbs_is_gap:
    movsd xmm1, [r10 + r15*8]
    addsd xmm1, xmm0
    movsd [r10 + r15*8], xmm1
    test ebp, ebp
    jnz .Lpbs_freq
    # Transition non-gap -> gap: opening at pos
    movsd xmm1, [r11 + r15*8]
    addsd xmm1, xmm0
    movsd [r11 + r15*8], xmm1
    mov ebp, 1

.Lpbs_freq:
    movzx edx, byte ptr [r13 + rax]
    cmp edx, NALPHA
    jae .Lpbs_next_col
    mov rdi, r15
    shl rdi, 5
    add rdi, rdx
    movsd xmm1, [r9 + rdi*8]
    addsd xmm1, xmm0
    movsd [r9 + rdi*8], xmm1

.Lpbs_next_col:
    inc r15
    cmp r15, rcx
    jb .Lpbs_col

    # End of sequence: if gc_prev != 0, closing at L - 1
    test ebp, ebp
    jz .Lpbs_next_seq
    movsd xmm1, [r12 + rcx*8 - 8]
    addsd xmm1, xmm0
    movsd [r12 + rcx*8 - 8], xmm1

.Lpbs_next_seq:
    inc rbx
    jmp .Lpbs_seq

.Lpbs_nongap:
    mov rdi, [rsp + 0]
    mov r8, [rsp + 32]          # L
    mov r10, [rdi + PROF_GAP]
    mov r11, [rdi + PROF_NONGAP]
    movsd xmm2, [rip + c_one]
    xor ecx, ecx
.Lpbs_ng_loop:
    movapd xmm0, xmm2
    subsd xmm0, [r10 + rcx*8]
    movsd [r11 + rcx*8], xmm0
    inc rcx
    cmp rcx, r8
    jb .Lpbs_ng_loop
    movsd [r11 + r8*8], xmm2    # nongap[L] = 1.0

.Lpbs_ret:
    add rsp, 48
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret

# =========================================================================
# prof_blend_exact(rdi=dst, rsi=prof1, rdx=prof2, rcx=ops, r8=alen, xmm0=eff1, xmm1=eff2)
# Exact port of createcpmxresult, creategapfreqresult, createogresult, createfgresult.
# =========================================================================
prof_blend_exact:
    push rbp
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp, 64

    mov [rsp + 0], rdi          # dst
    mov [rsp + 8], rsi          # prof1
    mov [rsp + 16], rdx         # prof2
    mov [rsp + 24], rcx         # ops
    mov [rsp + 32], r8          # alen
    movsd [rsp + 40], xmm0      # eff1
    movsd [rsp + 48], xmm1      # eff2

    test r8, r8
    jz .Lpbe_ret

    # 1. Blend freqs: side 1 (gap = OP_INSERT) then side 2 (gap = OP_DELETE)
    vbroadcastsd ymm8, [rsp + 40]
    mov r9, [rdi + PROF_FREQS]
    mov r10, [rsi + PROF_FREQS]
    mov r11, [rsi + PROF_LEN]
    xor ebx, ebx                # j = 0
    xor ebp, ebp                # p = 0
    LOOP_ALIGN
.Lpbe_f1:
    cmp rbx, r8
    jae .Lpbe_f2_init
    cmp byte ptr [rcx + rbx], OP_INSERT
    je .Lpbe_f1_next
    cmp rbp, r11
    jae .Lpbe_f1_incp
    mov rax, rbx
    shl rax, 8
    lea r12, [r9 + rax]         # dst.freqs[j]
    mov rax, rbp
    shl rax, 8
    lea r13, [r10 + rax]        # prof1.freqs[p]
    # 28 doubles = 7 AVX2 vectors (lanes 26..27 are 0.0)
    vmovupd ymm0, [r13]
    vmulpd  ymm0, ymm0, ymm8
    vaddpd  ymm0, ymm0, [r12]
    vmovupd [r12], ymm0
    vmovupd ymm1, [r13 + 32]
    vmulpd  ymm1, ymm1, ymm8
    vaddpd  ymm1, ymm1, [r12 + 32]
    vmovupd [r12 + 32], ymm1
    vmovupd ymm2, [r13 + 64]
    vmulpd  ymm2, ymm2, ymm8
    vaddpd  ymm2, ymm2, [r12 + 64]
    vmovupd [r12 + 64], ymm2
    vmovupd ymm3, [r13 + 96]
    vmulpd  ymm3, ymm3, ymm8
    vaddpd  ymm3, ymm3, [r12 + 96]
    vmovupd [r12 + 96], ymm3
    vmovupd ymm4, [r13 + 128]
    vmulpd  ymm4, ymm4, ymm8
    vaddpd  ymm4, ymm4, [r12 + 128]
    vmovupd [r12 + 128], ymm4
    vmovupd ymm5, [r13 + 160]
    vmulpd  ymm5, ymm5, ymm8
    vaddpd  ymm5, ymm5, [r12 + 160]
    vmovupd [r12 + 160], ymm5
    vmovupd ymm6, [r13 + 192]
    vmulpd  ymm6, ymm6, ymm8
    vaddpd  ymm6, ymm6, [r12 + 192]
    vmovupd [r12 + 192], ymm6
.Lpbe_f1_incp:
    inc rbp
.Lpbe_f1_next:
    inc rbx
    jmp .Lpbe_f1

.Lpbe_f2_init:
    vbroadcastsd ymm8, [rsp + 48]
    mov r10, [rdx + PROF_FREQS]
    mov r11, [rdx + PROF_LEN]
    xor ebx, ebx
    xor ebp, ebp
    LOOP_ALIGN
.Lpbe_f2:
    cmp rbx, r8
    jae .Lpbe_ng
    cmp byte ptr [rcx + rbx], OP_DELETE
    je .Lpbe_f2_next
    cmp rbp, r11
    jae .Lpbe_f2_incp
    mov rax, rbx
    shl rax, 8
    lea r12, [r9 + rax]
    mov rax, rbp
    shl rax, 8
    lea r13, [r10 + rax]
    vmovupd ymm0, [r13]
    vmulpd  ymm0, ymm0, ymm8
    vaddpd  ymm0, ymm0, [r12]
    vmovupd [r12], ymm0
    vmovupd ymm1, [r13 + 32]
    vmulpd  ymm1, ymm1, ymm8
    vaddpd  ymm1, ymm1, [r12 + 32]
    vmovupd [r12 + 32], ymm1
    vmovupd ymm2, [r13 + 64]
    vmulpd  ymm2, ymm2, ymm8
    vaddpd  ymm2, ymm2, [r12 + 64]
    vmovupd [r12 + 64], ymm2
    vmovupd ymm3, [r13 + 96]
    vmulpd  ymm3, ymm3, ymm8
    vaddpd  ymm3, ymm3, [r12 + 96]
    vmovupd [r12 + 96], ymm3
    vmovupd ymm4, [r13 + 128]
    vmulpd  ymm4, ymm4, ymm8
    vaddpd  ymm4, ymm4, [r12 + 128]
    vmovupd [r12 + 128], ymm4
    vmovupd ymm5, [r13 + 160]
    vmulpd  ymm5, ymm5, ymm8
    vaddpd  ymm5, ymm5, [r12 + 160]
    vmovupd [r12 + 160], ymm5
    vmovupd ymm6, [r13 + 192]
    vmulpd  ymm6, ymm6, ymm8
    vaddpd  ymm6, ymm6, [r12 + 192]
    vmovupd [r12 + 192], ymm6
.Lpbe_f2_incp:
    inc rbp
.Lpbe_f2_next:
    inc rbx
    jmp .Lpbe_f2

.Lpbe_ng:
    vzeroupper
    # 2. Blend nongap_freq
    mov r9, [rdi + PROF_NONGAP]
    mov r10, [rsi + PROF_NONGAP]
    mov r11, [rsi + PROF_LEN]
    movsd xmm8, [rsp + 40]
    xor ebx, ebx
    xor ebp, ebp
.Lpbe_ng1:
    cmp rbx, r8
    jae .Lpbe_ng2_init
    cmp byte ptr [rcx + rbx], OP_INSERT
    je .Lpbe_ng1_n
    cmp rbp, r11
    jae .Lpbe_ng1_ip
    movsd xmm0, [r10 + rbp*8]
    mulsd xmm0, xmm8
    addsd xmm0, [r9 + rbx*8]
    movsd [r9 + rbx*8], xmm0
.Lpbe_ng1_ip:
    inc rbp
.Lpbe_ng1_n:
    inc rbx
    jmp .Lpbe_ng1

.Lpbe_ng2_init:
    mov r10, [rdx + PROF_NONGAP]
    mov r11, [rdx + PROF_LEN]
    movsd xmm8, [rsp + 48]
    xor ebx, ebx
    xor ebp, ebp
.Lpbe_ng2:
    cmp rbx, r8
    jae .Lpbe_ng_fin
    cmp byte ptr [rcx + rbx], OP_DELETE
    je .Lpbe_ng2_n
    cmp rbp, r11
    jae .Lpbe_ng2_ip
    movsd xmm0, [r10 + rbp*8]
    mulsd xmm0, xmm8
    addsd xmm0, [r9 + rbx*8]
    movsd [r9 + rbx*8], xmm0
.Lpbe_ng2_ip:
    inc rbp
.Lpbe_ng2_n:
    inc rbx
    jmp .Lpbe_ng2

.Lpbe_ng_fin:
    movsd xmm2, [rip + c_one]
    movsd [r9 + r8*8], xmm2
    # Fill dst.gap[j] = max(0.0, 1.0 - nongap[j])
    mov r10, [rdi + PROF_GAP]
    xorpd xmm3, xmm3
    xor ebx, ebx
.Lpbe_gap_fill:
    movapd xmm0, xmm2
    subsd xmm0, [r9 + rbx*8]
    maxsd xmm0, xmm3
    movsd [r10 + rbx*8], xmm0
    inc rbx
    cmp rbx, r8
    jb .Lpbe_gap_fill

    # 3. Blend OG: side 1 (OP_INSERT, eff1) then side 2 (OP_DELETE, eff2)
    mov rdi, [rsp + 0]
    mov rdi, [rdi + PROF_OG]
    mov rsi, [rsp + 8]
    mov rdx, [rsp + 24]
    mov rcx, [rsp + 32]
    mov r8d, OP_INSERT
    movsd xmm0, [rsp + 40]
    call blend_og_side

    mov rdi, [rsp + 0]
    mov rdi, [rdi + PROF_OG]
    mov rsi, [rsp + 16]
    mov rdx, [rsp + 24]
    mov rcx, [rsp + 32]
    mov r8d, OP_DELETE
    movsd xmm0, [rsp + 48]
    call blend_og_side

    # 4. Blend FG: side 1 (OP_INSERT, eff1) then side 2 (OP_DELETE, eff2)
    mov rdi, [rsp + 0]
    mov rdi, [rdi + PROF_FG]
    mov rsi, [rsp + 8]
    mov rdx, [rsp + 24]
    mov rcx, [rsp + 32]
    mov r8d, OP_INSERT
    movsd xmm0, [rsp + 40]
    call blend_fg_side

    mov rdi, [rsp + 0]
    mov rdi, [rdi + PROF_FG]
    mov rsi, [rsp + 16]
    mov rdx, [rsp + 24]
    mov rcx, [rsp + 32]
    mov r8d, OP_DELETE
    movsd xmm0, [rsp + 48]
    call blend_fg_side

.Lpbe_ret:
    add rsp, 64
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret

# blend_og_side(rdi=res, rsi=src_prof, rdx=ops, rcx=alen, r8d=gap_op, xmm0=eff)
blend_og_side:
    push rbx
    mov r9, [rsi + PROF_OG]
    mov r10, [rsi + PROF_NONGAP]
    mov r11, [rsi + PROF_LEN]
    xor eax, eax                # j = 0
    xor esi, esi                # p = 0
.Lbog_loop:
    cmp rax, rcx
    jae .Lbog_ret
    cmp byte ptr [rdx + rax], r8b
    jne .Lbog_content
    test rax, rax
    jnz .Lbog_g_nz
    movsd xmm1, [rdi]
    addsd xmm1, xmm0
    movsd [rdi], xmm1
    jmp .Lbog_next
.Lbog_g_nz:
    cmp byte ptr [rdx + rax - 1], r8b
    je .Lbog_next
    test rsi, rsi
    jz .Lbog_next
    lea rbx, [rsi - 1]
    movsd xmm1, [rip + c_one]
    cmp rbx, r11
    jae .Lbog_g_mul
    movsd xmm1, [r10 + rbx*8]
.Lbog_g_mul:
    mulsd xmm1, xmm0
    addsd xmm1, [rdi + rax*8]
    movsd [rdi + rax*8], xmm1
    jmp .Lbog_next
.Lbog_content:
    test rax, rax
    jz .Lbog_c_add
    cmp byte ptr [rdx + rax - 1], r8b
    je .Lbog_c_incp
.Lbog_c_add:
    cmp rsi, r11
    jae .Lbog_c_incp
    movsd xmm1, [r9 + rsi*8]
    mulsd xmm1, xmm0
    addsd xmm1, [rdi + rax*8]
    movsd [rdi + rax*8], xmm1
.Lbog_c_incp:
    inc rsi
.Lbog_next:
    inc rax
    jmp .Lbog_loop
.Lbog_ret:
    pop rbx
    ret

# blend_fg_side(rdi=res, rsi=src_prof, rdx=ops, rcx=alen, r8d=gap_op, xmm0=eff)
blend_fg_side:
    push rbx
    mov r9, [rsi + PROF_FG]
    mov r10, [rsi + PROF_NONGAP]
    mov r11, [rsi + PROF_LEN]
    xor eax, eax                # j = 0
    xor esi, esi                # p = 0
.Lbfg_loop:
    cmp rax, rcx
    jae .Lbfg_ret
    lea rbx, [rax + 1]
    cmp byte ptr [rdx + rax], r8b
    jne .Lbfg_content
    cmp rbx, rcx
    jne .Lbfg_g_mid
    movsd xmm1, [rdi + rax*8]
    addsd xmm1, xmm0
    movsd [rdi + rax*8], xmm1
    jmp .Lbfg_next
.Lbfg_g_mid:
    cmp byte ptr [rdx + rbx], r8b
    je .Lbfg_next
    movsd xmm1, [rip + c_one]
    cmp rsi, r11
    jae .Lbfg_g_mul
    movsd xmm1, [r10 + rsi*8]
.Lbfg_g_mul:
    mulsd xmm1, xmm0
    addsd xmm1, [rdi + rax*8]
    movsd [rdi + rax*8], xmm1
    jmp .Lbfg_next
.Lbfg_content:
    cmp rbx, rcx
    jae .Lbfg_c_add
    cmp byte ptr [rdx + rbx], r8b
    je .Lbfg_c_incp
.Lbfg_c_add:
    cmp rsi, r11
    jae .Lbfg_c_incp
    movsd xmm1, [r9 + rsi*8]
    mulsd xmm1, xmm0
    addsd xmm1, [rdi + rax*8]
    movsd [rdi + rax*8], xmm1
.Lbfg_c_incp:
    inc rsi
.Lbfg_next:
    inc rax
    jmp .Lbfg_loop
.Lbfg_ret:
    pop rbx
    ret

# =========================================================================
# dp_profile_align(rdi=DpArgs*) -> rax=op_len
# Exact port of MAFFT A__align (Salignmm.c) with AVX2 4-wide prefix scan!
# =========================================================================
dp_profile_align:
    push rbp
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp, 576                # local scratch + aligned YMM broadcast slots

    # Stack frame layout (all YMM slots 32-byte aligned since rsp%16==8 on entry + 6 pushes = 8 -> sub 576 -> check alignment! Wait: 6 pushes = 48 bytes -> rsp%16 == 8! Use rbp aligned to 32!)
    mov rbp, rsp
    and rsp, -32
    sub rsp, 512                # rsp is guaranteed 32-byte aligned!
    # [rbp+0] = args ptr
    mov [rbp + 0], rdi

    mov r12, [rdi + DP_PROF1]
    mov r13, [rdi + DP_PROF2]
    mov r14, [r12 + PROF_LEN]   # n
    mov r15, [r13 + PROF_LEN]   # m

    # Handle degenerate n == 0 or m == 0
    test r14, r14
    jnz .Ldpa_chk_m
    mov rdi, [rdi + DP_OUT_OPS]
    mov rcx, r15
    mov al, OP_INSERT
    rep stosb
    mov rax, r15
    jmp .Ldpa_epilogue
.Ldpa_chk_m:
    test r15, r15
    jnz .Ldpa_alloc
    mov rdi, [rdi + DP_OUT_OPS]
    mov rcx, r14
    mov al, OP_DELETE
    rep stosb
    mov rax, r14
    jmp .Ldpa_epilogue

.Ldpa_alloc:
    # Ensure ijp buffer >= (n+1)*(m+1)*4 bytes
    lea rax, [r14 + 1]
    lea rcx, [r15 + 1]
    mov [rbp + 8], rcx          # stride = m + 1
    imul rax, rcx
    shl rax, 2
    mov rbx, [rdi + DP_THR]
    mov rdi, rbx
    mov rsi, rax
    call thr_ensure_ijp
    mov [rbp + 16], rax         # ijp_ptr

    # Compute sizes for 1D DP vectors inside THR_VEC_PTR (all 32-byte aligned!):
    # n_pad = (n + 8) & -4; m_pad = (m + 8) & -4
    lea r8, [r14 + 8]
    and r8, -4                  # n_pad (elements of 8 bytes)
    lea r9, [r15 + 8]
    and r9, -4                  # m_pad (elements of 8 bytes)
    # 4 * n_pad*8 + 7 * m_pad*8 + (n+2)*4 + n*26*16 + (m+2)*4 + m*26*16 + 256
    mov rax, r8
    shl rax, 5                  # 4 * n_pad * 8
    mov rcx, r9
    imul rcx, 56                # 7 * m_pad * 8
    add rax, rcx
    lea rdx, [r14 + r15 + 8]
    imul rdx, 424               # ~(26*16 + 8) per pos
    add rax, rdx
    add rax, 512
    mov rdi, rbx
    mov rsi, rax
    call thr_ensure_vec

    # Carve pointers out of rax (32-byte aligned):
    add rax, 31
    and rax, -32
    lea rcx, [r14 + 8]
    and rcx, -4
    shl rcx, 3                  # n_pad_bytes
    lea rdx, [r15 + 8]
    and rdx, -4
    shl rdx, 3                  # m_pad_bytes

    mov [rbp + 24], rax         # ogcp1
    add rax, rcx
    mov [rbp + 32], rax         # fgcp1
    add rax, rcx
    mov [rbp + 40], rax         # initvert
    add rax, rcx
    mov [rbp + 48], rax         # lastvert
    add rax, rcx
    mov [rbp + 56], rax         # ogcp2
    add rax, rdx
    mov [rbp + 64], rax         # fgcp2
    add rax, rdx
    mov [rbp + 72], rax         # ngf2
    add rax, rdx
    mov [rbp + 80], rax         # curw
    add rax, rdx
    mov [rbp + 88], rax         # prevw
    add rax, rdx
    mov [rbp + 96], rax         # mj
    add rax, rdx
    mov [rbp + 104], rax        # mpj (i64[m_pad])
    add rax, rdx
    mov [rbp + 112], rax        # cpmx1_off (u32[n+1])
    lea rcx, [r14 * 4 + 32]
    and rcx, -32
    add rax, rcx
    mov [rbp + 120], rax        # cpmx1_ent ({u64 idx, f64 val}[n*26])
    mov rcx, r14
    imul rcx, 26 * 16
    add rcx, 31
    and rcx, -32
    add rax, rcx
    mov [rbp + 128], rax        # cpmx2_blk_off (u32[nb+1])
    lea rcx, [r15 + 3]
    shr rcx, 2                  # nb = (m + 3) / 4
    mov [rbp + 168], rcx        # nb
    lea rdx, [rcx * 4 + 32]
    and rdx, -32
    add rax, rdx
    mov [rbp + 136], rax        # cpmx2_blk_k (u8[nb*26])
    imul rdx, rcx, 26
    add rdx, 31
    and rdx, -32
    add rax, rdx
    mov [rbp + 176], rax        # cpmx2_blk_f (f64[nb*26*4], 32-byte aligned!)

    # ---- 1. Compute ogcp1, fgcp1, ogcp2, fgcp2, ngf2 ----
    # ogcp[k] = 0.5 * (1.0 - prof.og[k]) * penalty * prof.nongap[k]
    movsd xmm4, [rip + c_one]
    movsd xmm5, [rip + c_half]
    movsd xmm6, [rip + g_penalty_f64]
    xorpd xmm7, xmm7

    mov r8, [r12 + PROF_OG]
    mov r9, [r12 + PROF_FG]
    mov r10, [r12 + PROF_NONGAP]
    mov rdi, [rbp + 24]         # ogcp1
    mov rsi, [rbp + 32]         # fgcp1
    xor ecx, ecx
.Ldpa_g1:
    movsd xmm2, [r10 + rcx*8]   # nongap1[k]
    movapd xmm0, xmm4
    subsd xmm0, [r8 + rcx*8]
    mulsd xmm0, xmm5
    mulsd xmm0, xmm6
    mulsd xmm0, xmm2
    movsd [rdi + rcx*8], xmm0
    movapd xmm1, xmm4
    subsd xmm1, [r9 + rcx*8]
    mulsd xmm1, xmm5
    mulsd xmm1, xmm6
    mulsd xmm1, xmm2
    movsd [rsi + rcx*8], xmm1
    inc rcx
    cmp rcx, r14
    jb .Ldpa_g1
    movsd [rdi + r14*8], xmm7
    movsd [rsi + r14*8], xmm7

    mov r8, [r13 + PROF_OG]
    mov r9, [r13 + PROF_FG]
    mov r10, [r13 + PROF_NONGAP]
    mov rdi, [rbp + 56]         # ogcp2
    mov rsi, [rbp + 64]         # fgcp2
    mov r11, [rbp + 72]         # ngf2
    xor ecx, ecx
.Ldpa_g2:
    movsd xmm2, [r10 + rcx*8]
    movsd [r11 + rcx*8], xmm2
    movapd xmm0, xmm4
    subsd xmm0, [r8 + rcx*8]
    mulsd xmm0, xmm5
    mulsd xmm0, xmm6
    mulsd xmm0, xmm2
    movsd [rdi + rcx*8], xmm0
    movapd xmm1, xmm4
    subsd xmm1, [r9 + rcx*8]
    mulsd xmm1, xmm5
    mulsd xmm1, xmm6
    mulsd xmm1, xmm2
    movsd [rsi + rcx*8], xmm1
    inc rcx
    cmp rcx, r15
    jb .Ldpa_g2
    # Pad ogcp2/fgcp2/ngf2 at index m..m+3 for safe 4-wide AVX2 loads
    mov rax, [rbp + 0]
    movsd xmm3, [rax + DP_TAIL2]
    movsd [rdi + r15*8], xmm7
    movsd [rdi + r15*8 + 8], xmm7
    movsd [rdi + r15*8 + 16], xmm7
    movsd [rsi + r15*8], xmm7
    movsd [rsi + r15*8 + 8], xmm7
    movsd [rsi + r15*8 + 16], xmm7
    movsd [r11 + r15*8], xmm3   # ngf2[m] = boundary.tail2!
    movsd [r11 + r15*8 + 8], xmm7
    movsd [r11 + r15*8 + 16], xmm7

    # ---- 2. Build sparse cpmx1 and cpmx2 ----
    mov rdi, [r12 + PROF_FREQS]
    mov rsi, r14
    mov rdx, [rbp + 112]
    mov rcx, [rbp + 120]
    call dp_build_sparse

    mov rdi, [r13 + PROF_FREQS]
    mov rsi, r15
    mov rdx, [rbp + 128]        # blk_off
    mov rcx, [rbp + 136]        # blk_k
    mov r8, [rbp + 176]         # blk_f (32B aligned)
    call dp_build_sparse4

    # ---- 3. Compute initverticalw[0..n] ----
    # bcarr[l] = sum_{j=0..25} matrix[j][l] * prof2.freqs[0][j] (stored at [rsp+256..479])
    mov rdi, [r13 + PROF_FREQS] # prof2.freqs[0]
    lea rsi, [rsp + 256]        # scarr[0..27]
    call dp_compute_scarr

    mov r8, [rbp + 40]          # initvert
    mov r9, [rbp + 112]         # cpmx1_off
    mov r10, [rbp + 120]        # cpmx1_ent
    lea r11, [rsp + 256]        # bcarr
    xor ecx, ecx                # i = 0..n-1
.Ldpa_iv:
    mov eax, dword ptr [r9 + rcx*4]
    mov edx, dword ptr [r9 + rcx*4 + 4]
    xorpd xmm0, xmm0
.Ldpa_iv_d:
    cmp rax, rdx
    jae .Ldpa_iv_s
    mov rsi, rax
    shl rsi, 4
    mov rdi, [r10 + rsi]        # k
    movsd xmm1, [r11 + rdi*8]   # bcarr[k]
    mulsd xmm1, [r10 + rsi + 8] # * v
    addsd xmm0, xmm1
    inc rax
    jmp .Ldpa_iv_d
.Ldpa_iv_s:
    movsd [r8 + rcx*8], xmm0
    inc rcx
    cmp rcx, r14
    jb .Ldpa_iv
    xorpd xmm0, xmm0
    movsd [r8 + r14*8], xmm0

    # head_gap on initverticalw[1..n]
    mov rax, [rbp + 0]
    test qword ptr [rax + DP_FLAGS], 1
    jz .Ldpa_row0
    mov r9, [rbp + 24]          # ogcp1
    mov r10, [rbp + 32]         # fgcp1
    movsd xmm2, [r9]            # ogcp1[0]
    movsd xmm3, [rax + DP_HEAD2]
    mulsd xmm2, xmm3            # ogcp1[0] * hgf2
    mov rdx, [rbp + 72]         # ngf2
    movsd xmm4, [rdx]           # gf2_0
    mov ecx, 1
.Ldpa_iv_hg:
    movsd xmm0, [r10 + rcx*8 - 8] # fgcp1[i-1]
    mulsd xmm0, xmm4            # * gf2_0
    addsd xmm0, xmm2            # + ogcp1[0]*hgf2
    addsd xmm0, [r8 + rcx*8]
    movsd [r8 + rcx*8], xmm0
    inc rcx
    cmp rcx, r14
    jbe .Ldpa_iv_hg

.Ldpa_row0:
    # ---- 4. Compute currentw[0..m] (row 0) via 4-wide AVX2 SOA match_calc ----
    mov rdi, [r12 + PROF_FREQS] # prof1.freqs[0]
    lea rsi, [rsp + 256]
    call dp_compute_scarr

    mov r8, [rbp + 80]          # curw
    mov r9, [rbp + 128]         # blk_off
    mov r10, [rbp + 136]        # blk_k
    mov r11, [rbp + 176]        # blk_f
    lea rdi, [rsp + 256]        # scarr
    mov rsi, [rbp + 168]        # nb
    xor ecx, ecx                # b = 0..nb-1
    LOOP_ALIGN
.Ldpa_r0:
    mov eax, dword ptr [r9 + rcx*4]
    mov edx, dword ptr [r9 + rcx*4 + 4]
    vpxor ymm0, ymm0, ymm0
.Ldpa_r0_d:
    cmp rax, rdx
    jae .Ldpa_r0_s
    movzx ebx, byte ptr [r10 + rax]
    vbroadcastsd ymm1, [rdi + rbx*8]
    mov rbx, rax
    shl rbx, 5
    vmulpd ymm1, ymm1, [r11 + rbx]
    vaddpd ymm0, ymm0, ymm1
    inc rax
    jmp .Ldpa_r0_d
.Ldpa_r0_s:
    mov rbx, rcx
    shl rbx, 5
    vmovupd [r8 + rbx], ymm0
    inc rcx
    cmp rcx, rsi
    jb .Ldpa_r0
    vzeroupper
    xorpd xmm0, xmm0
    movsd [r8 + r15*8], xmm0

    # head_gap on currentw[1..m]
    mov rax, [rbp + 0]
    test qword ptr [rax + DP_FLAGS], 1
    jz .Ldpa_init_mj
    mov r9, [rbp + 56]          # ogcp2
    mov r10, [rbp + 64]         # fgcp2
    movsd xmm2, [r9]            # ogcp2[0]
    movsd xmm3, [rax + DP_HEAD1]
    mulsd xmm2, xmm3            # ogcp2[0] * hgf1
    mov rdx, [r12 + PROF_NONGAP]
    movsd xmm4, [rdx]           # gf1_0
    mov ecx, 1
.Ldpa_r0_hg:
    movsd xmm0, [r10 + rcx*8 - 8] # fgcp2[j-1]
    mulsd xmm0, xmm4            # * gf1_0
    addsd xmm0, xmm2            # + ogcp2[0]*hgf1
    addsd xmm0, [r8 + rcx*8]
    movsd [r8 + rcx*8], xmm0
    inc rcx
    cmp rcx, r15
    jbe .Ldpa_r0_hg

.Ldpa_init_mj:
    # mj[j] = ogcp1[1] * ngf2[j-1] + curw[j-1], mpj[j] = 0 for j = 1..m
    mov r9, [rbp + 24]          # ogcp1
    movsd xmm2, [r9 + 8]        # ogcp1[1]
    mov r10, [rbp + 72]         # ngf2
    mov r11, [rbp + 96]         # mj
    mov rdi, [rbp + 104]        # mpj
    mov ecx, 1
.Ldpa_mj_i:
    movsd xmm0, [r10 + rcx*8 - 8]
    mulsd xmm0, xmm2
    addsd xmm0, [r8 + rcx*8 - 8]
    movsd [r11 + rcx*8], xmm0
    mov qword ptr [rdi + rcx*8], 0
    inc rcx
    cmp rcx, r15
    jbe .Ldpa_mj_i

    # Init ijp boundaries: ijp[i][0] = i + 1, ijp[0][j] = -(j + 1)
    mov r9, [rbp + 16]          # ijp
    mov r10, [rbp + 8]          # stride = m + 1
    xor ecx, ecx
    xor edx, edx
.Ldpa_ijp_c0:
    lea eax, [ecx + 1]
    mov dword ptr [r9 + rdx*4], eax
    add rdx, r10
    inc rcx
    cmp rcx, r14
    jbe .Ldpa_ijp_c0
    xor ecx, ecx
.Ldpa_ijp_r0:
    lea eax, [ecx + 1]
    neg eax
    mov dword ptr [r9 + rcx*4], eax
    inc rcx
    cmp rcx, r15
    jbe .Ldpa_ijp_r0

    # lastvert[0] = curw[m - 1]
    mov rax, [rbp + 48]         # lastvert
    movsd xmm0, [r8 + r15*8 - 8]
    movsd [rax], xmm0

    # lasti = tail_gap ? n + 1 : n
    mov rax, [rbp + 0]
    mov rcx, r14
    test qword ptr [rax + DP_FLAGS], 2
    jz .Ldpa_no_tg
    inc rcx
.Ldpa_no_tg:
    mov [rbp + 144], rcx        # lasti

    # ---- 5. Main Outer Row Loop i = 1 .. lasti - 1 ----
    mov qword ptr [rbp + 152], 1        # i = 1
.Ldpa_row_loop:
    mov rbx, [rbp + 152]
    cmp rbx, [rbp + 144]
    jae .Ldpa_after_dp

    # Swap curw and prevw
    mov r8, [rbp + 80]          # old curw -> new prevw
    mov r9, [rbp + 88]          # old prevw -> new curw
    mov [rbp + 88], r8
    mov [rbp + 80], r9

    # prevw[0] = initvert[i - 1]
    mov rax, [rbp + 40]
    movsd xmm0, [rax + rbx*8 - 8]
    movsd [r8], xmm0

    # Batch match_calc into curw[0..m-1]
    cmp rbx, r14
    jae .Ldpa_zero_curw
    mov rdi, rbx
    shl rdi, 8
    add rdi, [r12 + PROF_FREQS]
    lea rsi, [rsp + 256]
    call dp_compute_scarr

    mov r9, [rbp + 80]          # curw
    mov r10, [rbp + 128]        # blk_off
    mov r11, [rbp + 136]        # blk_k
    mov r8, [rbp + 176]         # blk_f
    lea rdi, [rsp + 256]        # scarr
    mov rsi, [rbp + 168]        # nb
    xor ecx, ecx                # b = 0..nb-1
    LOOP_ALIGN
.Ldpa_mc_col:
    mov eax, dword ptr [r10 + rcx*4]
    mov edx, dword ptr [r10 + rcx*4 + 4]
    vpxor ymm0, ymm0, ymm0
.Ldpa_mc_dot:
    cmp rax, rdx
    jae .Ldpa_mc_st
    movzx r13d, byte ptr [r11 + rax]
    vbroadcastsd ymm1, [rdi + r13*8]
    mov r13, rax
    shl r13, 5
    vmulpd ymm1, ymm1, [r8 + r13]
    vaddpd ymm0, ymm0, ymm1
    inc rax
    jmp .Ldpa_mc_dot
.Ldpa_mc_st:
    mov r13, rcx
    shl r13, 5
    vmovupd [r9 + r13], ymm0
    inc rcx
    cmp rcx, rsi
    jb .Ldpa_mc_col
    mov r13, [rbp + 0]
    mov r13, [r13 + DP_PROF2]   # restore r13 = prof2
    vzeroupper
    jmp .Ldpa_curw_ends

.Ldpa_zero_curw:
    xorpd xmm0, xmm0
    xor ecx, ecx
.Ldpa_zc_l:
    movsd [r9 + rcx*8], xmm0
    inc rcx
    cmp rcx, r15
    jb .Ldpa_zc_l

.Ldpa_curw_ends:
    xorpd xmm0, xmm0
    movsd [r9 + r15*8], xmm0            # curw[m] = 0.0
    mov rax, [rbp + 40]
    movsd xmm0, [rax + rbx*8]
    movsd [r9], xmm0                    # curw[0] = initvert[i]

    # Hoist row-invariant scalars into 32-byte aligned YMM broadcasts on [rsp+0..191]
    mov rax, [r12 + PROF_NONGAP]
    vbroadcastsd ymm0, [rax + rbx*8 - 8]        # gf1_im1
    vmovapd [rsp + 0], ymm0
    cmp rbx, r14
    jb .Ldpa_gf1_in
    mov rdx, [rbp + 0]
    vbroadcastsd ymm0, [rdx + DP_TAIL1]
    jmp .Ldpa_gf1_st
.Ldpa_gf1_in:
    vbroadcastsd ymm0, [rax + rbx*8]            # gf1_i
.Ldpa_gf1_st:
    vmovapd [rsp + 32], ymm0
    mov rax, [rbp + 32]
    vbroadcastsd ymm0, [rax + rbx*8 - 8]        # fgcp1_im1
    vmovapd [rsp + 64], ymm0
    mov rax, [rbp + 24]
    vbroadcastsd ymm0, [rax + rbx*8]            # ogcp1_i
    vmovapd [rsp + 96], ymm0

    # Broadcast i and i-1 as 4 x i64
    vmovq xmm0, rbx
    vpbroadcastq ymm0, xmm0
    vmovdqa [rsp + 128], ymm0                   # v_i
    lea rax, [rbx - 1]
    vmovq xmm0, rax
    vpbroadcastq ymm0, xmm0
    vmovdqa [rsp + 160], ymm0                   # v_im1

    # Initial horizontal carry: mi = ogcp2[1] * gf1_im1 + prevw[0], mpi = 0
    mov r8, [rbp + 88]                          # prevw
    mov r10, [rbp + 56]                         # ogcp2
    vmovsd xmm14, [r10 + 8]
    vmulsd xmm14, xmm14, [rsp + 0]
    vaddsd xmm14, xmm14, [r8]
    vpxor xmm15, xmm15, xmm15                   # mpi = 0

    # Compute ijp_row pointer: ijp + i * stride * 4
    mov rax, rbx
    imul rax, [rbp + 8]
    shl rax, 2
    add rax, [rbp + 16]
    mov [rbp + 160], rax                        # ijp_row

    # Load array pointers into registers for tight inner loop
    mov r8, [rbp + 88]                          # prevw
    mov r9, [rbp + 80]                          # curw
    mov r10, [rbp + 56]                         # ogcp2
    mov r11, [rbp + 64]                         # fgcp2
    mov rdi, [rbp + 72]                         # ngf2
    mov rsi, [rbp + 96]                         # mj
    mov rdx, [rbp + 104]                        # mpj

    mov ecx, 1                                  # j = 1
    # Prepare j_vec = [1, 2, 3, 4], jm1_vec = [0, 1, 2, 3]
    vmovdqa ymm12, [rip + v_idx_0123]
    vmovq xmm0, rcx
    vpbroadcastq ymm0, xmm0
    vpaddq ymm13, ymm12, ymm0

    # ---- AVX2 4-Wide Hillis-Steele Prefix-Scan Inner Loop ----
    LOOP_ALIGN
.Ldpa_vec4:
    lea rax, [rcx + 3]
    cmp rax, r15
    ja .Ldpa_tail_j

    vmovupd ymm11, [r8 + rcx*8 - 8]             # prev = prevw[j-1..j+2]
    vmovupd ymm1, [r10 + rcx*8]                 # ogcp2[j..j+3]
    vmulpd  ymm1, ymm1, [rsp + 0]               # * gf1_im1
    vaddpd  ymm1, ymm1, ymm11                   # g_mi = [g0, g1, g2, g3]
    vaddpd  ymm1, ymm1, [rip + v_zero]          # +0.0 canonicalization

    # Form V = [carry_mi, g0, g1, g2], I = [carry_mpi, j-1, j, j+1]
    vpermq    ymm2, ymm1, 0x90
    vblendpd  ymm2, ymm2, ymm14, 0x01
    vpermq    ymm3, ymm12, 0x90
    vblendpd  ymm3, ymm3, ymm15, 0x01

    # Hillis-Steele Step 1 (shift left by 1 lane, lane 0 = -inf)
    vpermq    ymm4, ymm2, 0x90
    vblendpd  ymm4, ymm4, [rip + v_neg_inf], 0x01
    vpermq    ymm5, ymm3, 0x90
    vcmppd    ymm6, ymm2, ymm4, 13              # _CMP_GE_OQ: V >= V_left
    vblendvpd ymm2, ymm4, ymm2, ymm6
    vblendvpd ymm3, ymm5, ymm3, ymm6

    # Hillis-Steele Step 2 (shift left by 2 lanes, lanes 0..1 = -inf)
    vperm2f128 ymm4, ymm2, ymm2, 0x08
    vblendpd   ymm4, ymm4, [rip + v_neg_inf], 0x03
    vperm2f128 ymm5, ymm3, ymm3, 0x08
    vcmppd     ymm6, ymm2, ymm4, 13             # _CMP_GE_OQ
    vblendvpd  ymm2, ymm4, ymm2, ymm6           # mi_in[0..3]
    vblendvpd  ymm3, ymm5, ymm3, ymm6           # mpi_in[0..3]

    # Next carry: max_later((mi_in[3], mpi_in[3]), (g3, j+2))
    vpermq    ymm4, ymm2, 0xff
    vpermq    ymm5, ymm1, 0xff
    vpermq    ymm6, ymm3, 0xff
    vpermq    ymm7, ymm12, 0xff
    vcmpsd    xmm8, xmm5, xmm4, 13
    vblendvpd xmm14, xmm4, xmm5, xmm8
    vblendvpd xmm15, xmm6, xmm7, xmm8

    # Start cell scoring: wm = prev (ymm0), trace = 0 (ymm10)
    vmovapd ymm0, ymm11
    vpxor   ymm10, ymm10, ymm10

    # Horizontal gap: g_h = fgcp2[j-1..j+2] * gf1_i + mi_in
    vmovupd   ymm4, [r11 + rcx*8 - 8]
    vmulpd    ymm4, ymm4, [rsp + 32]
    vaddpd    ymm4, ymm4, ymm2
    vcmppd    ymm5, ymm4, ymm0, 14              # _CMP_GT_OQ (strict >)
    vblendvpd ymm0, ymm0, ymm4, ymm5
    vpsubq    ymm6, ymm3, ymm13                 # -(j - mpi_in) = mpi_in - j
    vblendvpd ymm10, ymm10, ymm6, ymm5

    # Vertical gap: g_v = fgcp1_im1 * ngf2[j..j+3] + mj[j..j+3]
    vmovupd   ymm4, [rdi + rcx*8]
    vmulpd    ymm4, ymm4, [rsp + 64]
    vmovupd   ymm7, [rsi + rcx*8]               # mj[j..j+3]
    vaddpd    ymm4, ymm4, ymm7
    vcmppd    ymm5, ymm4, ymm0, 14              # _CMP_GT_OQ (strict >)
    vblendvpd ymm0, ymm0, ymm4, ymm5
    vmovdqu   ymm8, [rdx + rcx*8]               # mpj[j..j+3]
    vmovdqa   ymm6, [rsp + 128]                 # v_i
    vpsubq    ymm6, ymm6, ymm8                  # i - mpj[j]
    vblendvpd ymm10, ymm10, ymm6, ymm5

    # Update mj[j..j+3] and mpj[j..j+3]
    vmovupd   ymm4, [rdi + rcx*8 - 8]           # ngf2[j-1..j+2]
    vmulpd    ymm4, ymm4, [rsp + 96]            # * ogcp1_i
    vaddpd    ymm4, ymm4, ymm11                 # + prev
    vcmppd    ymm5, ymm4, ymm7, 13              # _CMP_GE_OQ (>=)
    vblendvpd ymm7, ymm7, ymm4, ymm5
    vmovupd   [rsi + rcx*8], ymm7
    vblendvpd ymm8, ymm8, [rsp + 160], ymm5     # v_im1
    vmovdqu   [rdx + rcx*8], ymm8

    # currentw[j..j+3] += wm
    vaddpd  ymm0, ymm0, [r9 + rcx*8]
    vmovupd [r9 + rcx*8], ymm0

    # Pack 4 i64 trace codes -> 4 i32 in ijp_row[j..j+3]
    vpshufd      ymm10, ymm10, 0x08
    vextracti128 xmm6, ymm10, 1
    vpunpcklqdq  xmm10, xmm10, xmm6
    mov rax, [rbp + 160]
    vmovdqu [rax + rcx*4], xmm10

    add rcx, 4
    vpaddq ymm12, ymm12, [rip + v_idx_4444]
    vpaddq ymm13, ymm13, [rip + v_idx_4444]
    jmp .Ldpa_vec4

    # ---- Scalar cleanup for tail 0..3 columns ----
.Ldpa_tail_j:
    vmovq rax, xmm15                            # mpi in rax? move to r11? Wait: keep xmm14/xmm15!
    vzeroupper
    # Wait: vzeroupper preserves low 128 bits of xmm0..15!
    movq [rsp + 192], xmm15                     # mpi_s
    movsd [rsp + 200], xmm14                    # mi_s
    mov rbx, [rbp + 152]                        # i
.Ldpa_sc_j:
    cmp rcx, r15
    ja .Ldpa_row_end
    movsd xmm0, [r8 + rcx*8 - 8]                # prev = wm
    xor eax, eax                                # trace = 0

    # Horizontal gap
    movsd xmm1, [r11 + rcx*8 - 8]               # fgcp2[j-1]
    mulsd xmm1, [rsp + 32]                      # * gf1_i
    addsd xmm1, [rsp + 200]                     # + mi
    ucomisd xmm1, xmm0
    jbe .Ldpa_sc_mi
    movapd xmm0, xmm1
    mov rax, [rsp + 192]
    sub rax, rcx                                # -(j - mpi)
.Ldpa_sc_mi:
    movsd xmm2, [r10 + rcx*8]                   # ogcp2[j]
    mulsd xmm2, [rsp + 0]                       # * gf1_im1
    addsd xmm2, [r8 + rcx*8 - 8]                # + prev
    ucomisd xmm2, [rsp + 200]
    jb .Ldpa_sc_v
    movsd [rsp + 200], xmm2
    lea r14, [rcx - 1]
    mov [rsp + 192], r14
    mov r14, [r12 + PROF_LEN]                   # restore r14 = n!
.Ldpa_sc_v:
    # Vertical gap
    movsd xmm3, [rdi + rcx*8]                   # ngf2[j]
    mulsd xmm3, [rsp + 64]                      # * fgcp1_im1
    movsd xmm4, [rsi + rcx*8]                   # mj[j]
    addsd xmm3, xmm4
    ucomisd xmm3, xmm0
    jbe .Ldpa_sc_mj
    movapd xmm0, xmm3
    mov rax, rbx
    sub rax, [rdx + rcx*8]                      # i - mpj[j]
.Ldpa_sc_mj:
    movsd xmm5, [rdi + rcx*8 - 8]               # ngf2[j-1]
    mulsd xmm5, [rsp + 96]                      # * ogcp1_i
    addsd xmm5, [r8 + rcx*8 - 8]                # + prev
    ucomisd xmm5, xmm4
    jb .Ldpa_sc_st
    movsd [rsi + rcx*8], xmm5
    lea r14, [rbx - 1]
    mov [rdx + rcx*8], r14
    mov r14, [r12 + PROF_LEN]
.Ldpa_sc_st:
    addsd xmm0, [r9 + rcx*8]
    movsd [r9 + rcx*8], xmm0
    mov r14, [rbp + 160]                        # ijp_row
    mov dword ptr [r14 + rcx*4], eax
    mov r14, [r12 + PROF_LEN]
    inc rcx
    jmp .Ldpa_sc_j

.Ldpa_row_end:
    # lastvert[i] = curw[m - 1]
    mov rbx, [rbp + 152]
    mov rax, [rbp + 48]
    movsd xmm0, [r9 + r15*8 - 8]
    movsd [rax + rbx*8], xmm0
    inc rbx
    mov [rbp + 152], rbx
    jmp .Ldpa_row_loop

.Ldpa_after_dp:
    # ---- 6. Tail gap (!tail_gap) exact Atracking reverse scan ----
    mov rax, [rbp + 0]
    test qword ptr [rax + DP_FLAGS], 2
    jnz .Ldpa_traceback

    mov r8, [rbp + 80]                          # curw (row n-1)
    mov r9, [rbp + 48]                          # lastvert
    mov r10, [rbp + 16]                         # ijp
    mov rax, r14
    imul rax, [rbp + 8]
    add rax, r15
    lea r11, [r10 + rax*4]                      # &ijp[n][m]
    movsd xmm1, [r8 + r15*8 - 8]                # corner = curw[m - 1]
    movapd xmm0, xmm1
    subsd xmm0, [rip + c_one]                   # wm = corner - 1.0
    mov dword ptr [r11], 0

    # Reverse scan j = m - 2 down to 0
    lea rcx, [r15 - 2]
.Ldpa_tg_j:
    test rcx, rcx
    js .Ldpa_tg_i_init
    movsd xmm2, [r8 + rcx*8]
    ucomisd xmm2, xmm0
    jbe .Ldpa_tg_jn
    movapd xmm0, xmm2
    mov rax, rcx
    sub rax, r15                                # -(m - j)
    mov dword ptr [r11], eax
.Ldpa_tg_jn:
    dec rcx
    jmp .Ldpa_tg_j

.Ldpa_tg_i_init:
    lea rcx, [r14 - 2]
.Ldpa_tg_i:
    test rcx, rcx
    js .Ldpa_tg_corner
    movsd xmm2, [r9 + rcx*8]
    ucomisd xmm2, xmm0
    jbe .Ldpa_tg_in
    movapd xmm0, xmm2
    mov rax, r14
    sub rax, rcx                                # +(n - i)
    mov dword ptr [r11], eax
.Ldpa_tg_in:
    dec rcx
    jmp .Ldpa_tg_i

.Ldpa_tg_corner:
    ucomisd xmm1, xmm0
    jbe .Ldpa_traceback
    mov dword ptr [r11], 0

    # ---- 7. Exact Atracking Traceback ----
.Ldpa_traceback:
    mov rax, [rbp + 0]
    mov rdi, [rax + DP_OUT_OPS]                 # out_ops
    mov r8, [rbp + 16]                          # ijp
    mov r9, [rbp + 8]                           # stride = m + 1
    mov r10, r14                                # iin = n
    mov r11, r15                                # jin = m
    lea rbx, [r14 + r15]                        # klim = n + m
    xor ecx, ecx                                # k = 0 (also output length)

.Ldpa_tb_loop:
    cmp rcx, rbx
    ja .Ldpa_tb_rev
    mov rax, r10
    imul rax, r9
    add rax, r11
    movsxd rdx, dword ptr [r8 + rax*4]          # v = ijp[iin][jin]
    test rdx, rdx
    js .Ldpa_tb_neg
    jg .Ldpa_tb_pos
    # v == 0: diagonal
    lea rsi, [r10 - 1]                          # ifi
    lea r12, [r11 - 1]                          # jfi
    jmp .Ldpa_tb_emit
.Ldpa_tb_neg:
    lea rsi, [r10 - 1]                          # ifi = iin - 1
    lea r12, [r11 + rdx]                        # jfi = jin + v
    jmp .Ldpa_tb_emit
.Ldpa_tb_pos:
    mov rsi, r10
    sub rsi, rdx                                # ifi = iin - v
    lea r12, [r11 - 1]                          # jfi = jin - 1

.Ldpa_tb_emit:
    # Skipped rows: l = iin - ifi; while l > 1 -> OP_DELETE
    mov rax, r10
    sub rax, rsi
.Ldpa_tb_del:
    cmp rax, 1
    jle .Ldpa_tb_ins_init
    mov byte ptr [rdi + rcx], OP_DELETE
    inc rcx
    dec rax
    jmp .Ldpa_tb_del
.Ldpa_tb_ins_init:
    mov rax, r11
    sub rax, r12
.Ldpa_tb_ins:
    cmp rax, 1
    jle .Ldpa_tb_diag
    mov byte ptr [rdi + rcx], OP_INSERT
    inc rcx
    dec rax
    jmp .Ldpa_tb_ins
.Ldpa_tb_diag:
    test r10, r10
    jle .Ldpa_tb_rev
    test r11, r11
    jle .Ldpa_tb_rev
    mov byte ptr [rdi + rcx], OP_MATCH
    inc rcx
    mov r10, rsi
    mov r11, r12
    jmp .Ldpa_tb_loop

.Ldpa_tb_rev:
    # Reverse out_ops[0..rcx-1] in place
    mov rax, rcx                                # return op_len
    cmp rcx, 1
    jbe .Ldpa_epilogue
    xor edx, edx
    lea rsi, [rcx - 1]
.Ldpa_rev_l:
    cmp rdx, rsi
    jae .Ldpa_epilogue
    mov r8b, byte ptr [rdi + rdx]
    mov r9b, byte ptr [rdi + rsi]
    mov byte ptr [rdi + rdx], r9b
    mov byte ptr [rdi + rsi], r8b
    inc rdx
    dec rsi
    jmp .Ldpa_rev_l

.Ldpa_epilogue:
    mov rsp, rbp
    add rsp, 576
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret

# =========================================================================
# Helper: dp_build_sparse(rdi=freqs, rsi=len, rdx=off_out, rcx=ent_out)
# Builds flat sparse (idx, val) pairs in ascending alphabet order 0..25.
# =========================================================================
dp_build_sparse:
    xor r8d, r8d                # col j = 0
    xor r9d, r9d                # ent_cnt = 0
    xorpd xmm1, xmm1
.Ldbs_col:
    mov dword ptr [rdx + r8*4], r9d
    cmp r8, rsi
    jae .Ldbs_ret
    mov r10, r8
    shl r10, 8
    add r10, rdi                # &freqs[j][0]
    xor r11d, r11d              # k = 0..25
.Ldbs_k:
    movsd xmm0, [r10 + r11*8]
    ucomisd xmm0, xmm1
    jp .Ldbs_keep
    je .Ldbs_kn
.Ldbs_keep:
    mov rax, r9
    shl rax, 4
    mov [rcx + rax], r11
    movsd [rcx + rax + 8], xmm0
    inc r9
.Ldbs_kn:
    inc r11
    cmp r11, NALPHA
    jb .Ldbs_k
    inc r8
    jmp .Ldbs_col
.Ldbs_ret:
    ret

# ---- dp_build_sparse4(rdi=freqs, rsi=L, rdx=blk_off, rcx=blk_k, r8=blk_f) ----
# Packs prof2.freqs into 4-column AVX2 SOA blocks keeping exact ascending k=0..25 order.
dp_build_sparse4:
    push rbx
    push r12
    push r13
    push r14
    push r15
    lea r9, [rsi + 3]
    shr r9, 2                   # nb = (L + 3) / 4
    xor r10d, r10d              # total_idx = 0
    xor r11d, r11d              # b = 0
.Ldbs4_blk:
    cmp r11, r9
    jae .Ldbs4_done
    mov dword ptr [rdx + r11*4], r10d
    mov r12, r11
    shl r12, 2                  # j0 = 4*b
    xor r13d, r13d              # k = 0..25
.Ldbs4_k:
    xorpd xmm0, xmm0
    xorpd xmm1, xmm1
    xorpd xmm2, xmm2
    xorpd xmm3, xmm3
    mov rax, r12
    shl rax, 8
    add rax, rdi
    cmp r12, rsi
    jae .Ldbs4_c1
    movsd xmm0, [rax + r13*8]
.Ldbs4_c1:
    lea r14, [r12 + 1]
    cmp r14, rsi
    jae .Ldbs4_c2
    movsd xmm1, [rax + 256 + r13*8]
.Ldbs4_c2:
    lea r14, [r12 + 2]
    cmp r14, rsi
    jae .Ldbs4_c3
    movsd xmm2, [rax + 512 + r13*8]
.Ldbs4_c3:
    lea r14, [r12 + 3]
    cmp r14, rsi
    jae .Ldbs4_chk
    movsd xmm3, [rax + 768 + r13*8]
.Ldbs4_chk:
    vunpcklpd xmm0, xmm0, xmm1
    vunpcklpd xmm2, xmm2, xmm3
    vinsertf128 ymm0, ymm0, xmm2, 1
    vpxor ymm4, ymm4, ymm4
    vcmppd ymm5, ymm0, ymm4, 4  # _CMP_NEQ_UQ
    vmovmskpd eax, ymm5
    test eax, eax
    jz .Ldbs4_kn
    mov byte ptr [rcx + r10], r13b
    mov r15, r10
    shl r15, 5
    vmovapd [r8 + r15], ymm0
    inc r10
.Ldbs4_kn:
    inc r13
    cmp r13, NALPHA
    jb .Ldbs4_k
    inc r11
    jmp .Ldbs4_blk
.Ldbs4_done:
    mov dword ptr [rdx + r9*4], r10d
    vzeroupper
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

# =========================================================================
# Helper: dp_compute_scarr(rdi=freq_col[32], rsi=scarr_out[28])
# AVX2 7-YMM register accumulation of scarr[l] = sum_{a=0..25} matrix[a][l]*freq[a]
# (ZERO FMA; skips freq[a] == 0.0 which is an exact no-op on +0.0 accumulator).
# =========================================================================
dp_compute_scarr:
    mov r8, [rip + g_mat_f64]
    vpxor ymm0, ymm0, ymm0
    vpxor ymm1, ymm1, ymm1
    vpxor ymm2, ymm2, ymm2
    vpxor ymm3, ymm3, ymm3
    vpxor ymm4, ymm4, ymm4
    vpxor ymm5, ymm5, ymm5
    vpxor ymm6, ymm6, ymm6
    vpxor xmm8, xmm8, xmm8
    xor ecx, ecx                # a = 0..25
.Ldcs_a:
    vmovsd xmm7, [rdi + rcx*8]
    vucomisd xmm7, xmm8
    jp .Ldcs_nz
    je .Ldcs_next
.Ldcs_nz:
    vbroadcastsd ymm7, xmm7
    mov rax, rcx
    shl rax, 8                  # row stride = 32 * 8 = 256 bytes!
    add rax, r8
    vmulpd ymm9, ymm7, [rax]
    vaddpd ymm0, ymm0, ymm9
    vmulpd ymm9, ymm7, [rax + 32]
    vaddpd ymm1, ymm1, ymm9
    vmulpd ymm9, ymm7, [rax + 64]
    vaddpd ymm2, ymm2, ymm9
    vmulpd ymm9, ymm7, [rax + 96]
    vaddpd ymm3, ymm3, ymm9
    vmulpd ymm9, ymm7, [rax + 128]
    vaddpd ymm4, ymm4, ymm9
    vmulpd ymm9, ymm7, [rax + 160]
    vaddpd ymm5, ymm5, ymm9
    vmulpd ymm9, ymm7, [rax + 192]
    vaddpd ymm6, ymm6, ymm9
.Ldcs_next:
    inc rcx
    cmp rcx, NALPHA
    jb .Ldcs_a
    vmovupd [rsi], ymm0
    vmovupd [rsi + 32], ymm1
    vmovupd [rsi + 64], ymm2
    vmovupd [rsi + 96], ymm3
    vmovupd [rsi + 128], ymm4
    vmovupd [rsi + 160], ymm5
    vmovupd [rsi + 192], ymm6
    vzeroupper
    ret

# =========================================================================
# dp_pairwise_align11(rdi=seq1, rsi=n, rdx=seq2, rcx=m, r8=thr, r9=out_ops, [rsp+8]=flags)
# Exact port of MAFFT G__align11 (Galign11.c) with AVX2 4-wide prefix scan!
# =========================================================================
dp_pairwise_align11:
    push rbp
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov rax, [rsp + 56]         # 7th arg (flags) before frame adjust: 6*8 + 8 = 56
    sub rsp, 384
    mov rbp, rsp
    and rsp, -32
    sub rsp, 256

    mov [rbp + 0], rdi          # seq1
    mov [rbp + 8], rsi          # n
    mov [rbp + 16], rdx         # seq2
    mov [rbp + 24], rcx         # m
    mov [rbp + 32], r8          # thr
    mov [rbp + 40], r9          # out_ops
    mov [rbp + 48], rax         # flags (bit0=head_gap, bit1=tail_gap)

    mov r14, rsi                # n
    mov r15, rcx                # m
    test r14, r14
    jnz .Ldg_chk_m
    mov rdi, r9
    mov rcx, r15
    mov al, OP_INSERT
    rep stosb
    mov rax, r15
    jmp .Ldg_epilogue
.Ldg_chk_m:
    test r15, r15
    jnz .Ldg_alloc
    mov rdi, r9
    mov rcx, r14
    mov al, OP_DELETE
    rep stosb
    mov rax, r14
    jmp .Ldg_epilogue

.Ldg_alloc:
    lea rax, [r14 + 1]
    lea rcx, [r15 + 1]
    mov [rbp + 56], rcx         # stride = m + 1
    imul rax, rcx
    shl rax, 2
    mov rdi, r8
    mov rsi, rax
    call thr_ensure_ijp
    mov [rbp + 64], rax         # ijp

    # 1D vectors in THR_VEC_PTR:
    # initvert[n+4], lastvert[n+4], curw[m+8], prevw[m+8], mj[m+8], mpj[m+8], seq2_idx[m+8]
    lea r8, [r14 + 8]
    and r8, -4
    lea r9, [r15 + 8]
    and r9, -4
    mov rax, r8
    shl rax, 4                  # 2 * n_pad * 8
    mov rcx, r9
    imul rcx, 40                # 5 * m_pad * 8
    add rax, rcx
    add rax, 256
    mov rdi, [rbp + 32]
    mov rsi, rax
    call thr_ensure_vec
    add rax, 31
    and rax, -32
    lea rcx, [r14 + 8]
    and rcx, -4
    shl rcx, 3
    lea rdx, [r15 + 8]
    and rdx, -4
    shl rdx, 3

    mov [rbp + 72], rax         # initvert
    add rax, rcx
    mov [rbp + 80], rax         # lastvert
    add rax, rcx
    mov [rbp + 88], rax         # curw
    add rax, rdx
    mov [rbp + 96], rax         # prevw
    add rax, rdx
    mov [rbp + 104], rax        # mj
    add rax, rdx
    mov [rbp + 112], rax        # mpj
    add rax, rdx
    mov [rbp + 120], rax        # seq2_idx (u8[m])

    # Pre-map seq2 bytes to alphabet indices (0..25, else 26 where matrix row/col is 0.0!)
    mov r8, [rbp + 16]          # seq2
    mov r9, [rbp + 120]         # seq2_idx
    mov r10, [rip + g_amino_map]
    xor ecx, ecx
.Ldg_map2:
    movzx eax, byte ptr [r8 + rcx]
    movzx eax, byte ptr [r10 + rax]
    cmp eax, NALPHA
    jb .Ldg_m2ok
    mov eax, NALPHA             # index 26 is always 0.0 in 32x32 matrix!
.Ldg_m2ok:
    mov byte ptr [r9 + rcx], al
    inc rcx
    cmp rcx, r15
    jb .Ldg_map2

    # initvert[i] = mat[seq1[i]][seq2[0]]
    mov r11, [rip + g_mat_f64]
    movzx r12d, byte ptr [r9]   # seq2_idx[0]
    mov r8, [rbp + 0]           # seq1
    mov rdi, [rbp + 72]         # initvert
    xor ecx, ecx
.Ldg_iv:
    movzx eax, byte ptr [r8 + rcx]
    movzx eax, byte ptr [r10 + rax]
    cmp eax, NALPHA
    jb .Ldg_iv_ok
    mov eax, NALPHA
.Ldg_iv_ok:
    shl rax, 5
    add rax, r12
    movsd xmm0, [r11 + rax*8]
    movsd [rdi + rcx*8], xmm0
    inc rcx
    cmp rcx, r14
    jb .Ldg_iv
    xorpd xmm0, xmm0
    movsd [rdi + r14*8], xmm0

    # curw[j] = mat[seq1[0]][seq2[j]]
    movzx eax, byte ptr [r8]
    movzx eax, byte ptr [r10 + rax]
    cmp eax, NALPHA
    jb .Ldg_r0_ok
    mov eax, NALPHA
.Ldg_r0_ok:
    shl rax, 8
    lea r12, [r11 + rax]        # mat_row[seq1[0]]
    mov rsi, [rbp + 88]         # curw
    xor ecx, ecx
.Ldg_r0:
    movzx eax, byte ptr [r9 + rcx]
    movsd xmm0, [r12 + rax*8]
    movsd [rsi + rcx*8], xmm0
    inc rcx
    cmp rcx, r15
    jb .Ldg_r0
    xorpd xmm0, xmm0
    movsd [rsi + r15*8], xmm0

    # head_gap: flat penalty added to initvert[1..n] and curw[1..m]
    test qword ptr [rbp + 48], 1
    jz .Ldg_mj
    movsd xmm1, [rip + g_penalty_f64]
    mov ecx, 1
.Ldg_hg1:
    movsd xmm0, [rdi + rcx*8]
    addsd xmm0, xmm1
    movsd [rdi + rcx*8], xmm0
    inc rcx
    cmp rcx, r14
    jbe .Ldg_hg1
    mov ecx, 1
.Ldg_hg2:
    movsd xmm0, [rsi + rcx*8]
    addsd xmm0, xmm1
    movsd [rsi + rcx*8], xmm0
    inc rcx
    cmp rcx, r15
    jbe .Ldg_hg2

.Ldg_mj:
    # mj[j] = curw[j-1], mpj[j] = 0 for j = 1..m
    mov r8, [rbp + 104]         # mj
    mov r9, [rbp + 112]         # mpj
    mov ecx, 1
.Ldg_mj_l:
    movsd xmm0, [rsi + rcx*8 - 8]
    movsd [r8 + rcx*8], xmm0
    mov qword ptr [r9 + rcx*8], 0
    inc rcx
    cmp rcx, r15
    jbe .Ldg_mj_l

    # Init ijp boundaries
    mov r8, [rbp + 64]
    mov r9, [rbp + 56]          # stride
    xor ecx, ecx
    xor edx, edx
.Ldg_ic0:
    lea eax, [ecx + 1]
    mov dword ptr [r8 + rdx*4], eax
    add rdx, r9
    inc rcx
    cmp rcx, r14
    jbe .Ldg_ic0
    xor ecx, ecx
.Ldg_ir0:
    lea eax, [ecx + 1]
    neg eax
    mov dword ptr [r8 + rcx*4], eax
    inc rcx
    cmp rcx, r15
    jbe .Ldg_ir0

    # lastvert[0] = curw[m - 1]
    mov rax, [rbp + 80]
    movsd xmm0, [rsi + r15*8 - 8]
    movsd [rax], xmm0

    # lasti = tail_gap ? n + 1 : n
    mov rcx, r14
    test qword ptr [rbp + 48], 2
    jz .Ldg_notg
    inc rcx
.Ldg_notg:
    mov [rbp + 128], rcx        # lasti
    vbroadcastsd ymm0, [rip + g_penalty_f64]
    vmovapd [rsp + 0], ymm0     # v_pen

    mov qword ptr [rbp + 136], 1        # i = 1
.Ldg_row:
    mov rbx, [rbp + 136]
    cmp rbx, [rbp + 128]
    jae .Ldg_after

    # Swap curw and prevw
    mov r8, [rbp + 88]          # new prevw
    mov r9, [rbp + 96]          # new curw
    mov [rbp + 96], r8
    mov [rbp + 88], r9
    mov rax, [rbp + 72]
    movsd xmm0, [rax + rbx*8 - 8]
    movsd [r8], xmm0

    # Fill curw[0..m-1] = mat[seq1[i]][seq2[j]]
    cmp rbx, r14
    jae .Ldg_zcur
    mov r10, [rbp + 0]
    movzx eax, byte ptr [r10 + rbx]
    mov r11, [rip + g_amino_map]
    movzx eax, byte ptr [r11 + rax]
    cmp eax, NALPHA
    jb .Ldg_mok
    mov eax, NALPHA
.Ldg_mok:
    shl rax, 8
    add rax, [rip + g_mat_f64]  # mat_row
    mov r10, [rbp + 120]        # seq2_idx
    xor ecx, ecx
.Ldg_fill_c:
    movzx edx, byte ptr [r10 + rcx]
    movsd xmm0, [rax + rdx*8]
    movsd [r9 + rcx*8], xmm0
    inc rcx
    cmp rcx, r15
    jb .Ldg_fill_c
    jmp .Ldg_cends
.Ldg_zcur:
    xorpd xmm0, xmm0
    xor ecx, ecx
.Ldg_zcl:
    movsd [r9 + rcx*8], xmm0
    inc rcx
    cmp rcx, r15
    jb .Ldg_zcl
.Ldg_cends:
    xorpd xmm0, xmm0
    movsd [r9 + r15*8], xmm0
    mov rax, [rbp + 72]
    movsd xmm0, [rax + rbx*8]
    movsd [r9], xmm0

    # Broadcast i, i-1
    vmovq xmm0, rbx
    vpbroadcastq ymm0, xmm0
    vmovdqa [rsp + 32], ymm0    # v_i
    lea rax, [rbx - 1]
    vmovq xmm0, rax
    vpbroadcastq ymm0, xmm0
    vmovdqa [rsp + 64], ymm0    # v_im1

    # ijp_row
    mov rax, rbx
    imul rax, [rbp + 56]
    shl rax, 2
    add rax, [rbp + 64]
    mov [rbp + 144], rax

    # mi = prevw[0], mpi = 0
    vmovsd xmm14, [r8]
    vpxor xmm15, xmm15, xmm15
    mov rsi, [rbp + 104]        # mj
    mov rdx, [rbp + 112]        # mpj
    mov ecx, 1
    vmovdqa ymm12, [rip + v_idx_0123]
    vmovq xmm0, rcx
    vpbroadcastq ymm0, xmm0
    vpaddq ymm13, ymm12, ymm0

    # AVX2 4-wide prefix-scan G__align11 inner loop
    LOOP_ALIGN
.Ldg_v4:
    lea rax, [rcx + 3]
    cmp rax, r15
    ja .Ldg_tail

    vmovupd ymm11, [r8 + rcx*8 - 8]             # prev = g_mi
    vaddpd  ymm1, ymm11, [rip + v_zero]

    # Prefix scan for mi_in / mpi_in
    vpermq    ymm2, ymm1, 0x90
    vblendpd  ymm2, ymm2, ymm14, 0x01
    vpermq    ymm3, ymm12, 0x90
    vblendpd  ymm3, ymm3, ymm15, 0x01

    vpermq    ymm4, ymm2, 0x90
    vblendpd  ymm4, ymm4, [rip + v_neg_inf], 0x01
    vpermq    ymm5, ymm3, 0x90
    vcmppd    ymm6, ymm2, ymm4, 13
    vblendvpd ymm2, ymm4, ymm2, ymm6
    vblendvpd ymm3, ymm5, ymm3, ymm6

    vperm2f128 ymm4, ymm2, ymm2, 0x08
    vblendpd   ymm4, ymm4, [rip + v_neg_inf], 0x03
    vperm2f128 ymm5, ymm3, ymm3, 0x08
    vcmppd     ymm6, ymm2, ymm4, 13
    vblendvpd  ymm2, ymm4, ymm2, ymm6
    vblendvpd  ymm3, ymm5, ymm3, ymm6

    # Next carry
    vpermq    ymm4, ymm2, 0xff
    vpermq    ymm5, ymm1, 0xff
    vpermq    ymm6, ymm3, 0xff
    vpermq    ymm7, ymm12, 0xff
    vcmpsd    xmm8, xmm5, xmm4, 13
    vblendvpd xmm14, xmm4, xmm5, xmm8
    vblendvpd xmm15, xmm6, xmm7, xmm8

    vmovapd ymm0, ymm11                         # wm = prev
    vpxor   ymm10, ymm10, ymm10                 # trace = 0

    # Horizontal gap: mi_in + penalty
    vaddpd    ymm4, ymm2, [rsp + 0]
    vcmppd    ymm5, ymm4, ymm0, 14
    vblendvpd ymm0, ymm0, ymm4, ymm5
    vpsubq    ymm6, ymm3, ymm13
    vblendvpd ymm10, ymm10, ymm6, ymm5

    # Vertical gap: mj[j] + penalty
    vmovupd   ymm7, [rsi + rcx*8]
    vaddpd    ymm4, ymm7, [rsp + 0]
    vcmppd    ymm5, ymm4, ymm0, 14
    vblendvpd ymm0, ymm0, ymm4, ymm5
    vmovdqu   ymm8, [rdx + rcx*8]
    vmovdqa   ymm6, [rsp + 32]
    vpsubq    ymm6, ymm6, ymm8
    vblendvpd ymm10, ymm10, ymm6, ymm5

    # Update mj, mpj: if prev >= mj[j]
    vcmppd    ymm5, ymm11, ymm7, 13
    vblendvpd ymm7, ymm7, ymm11, ymm5
    vmovupd   [rsi + rcx*8], ymm7
    vblendvpd ymm8, ymm8, [rsp + 64], ymm5
    vmovdqu   [rdx + rcx*8], ymm8

    vaddpd  ymm0, ymm0, [r9 + rcx*8]
    vmovupd [r9 + rcx*8], ymm0

    vpshufd      ymm10, ymm10, 0x08
    vextracti128 xmm6, ymm10, 1
    vpunpcklqdq  xmm10, xmm10, xmm6
    mov rax, [rbp + 144]
    vmovdqu [rax + rcx*4], xmm10

    add rcx, 4
    vpaddq ymm12, ymm12, [rip + v_idx_4444]
    vpaddq ymm13, ymm13, [rip + v_idx_4444]
    jmp .Ldg_v4

.Ldg_tail:
    vzeroupper
    movq [rsp + 96], xmm15      # mpi
    movsd [rsp + 104], xmm14    # mi
    movsd xmm6, [rip + g_penalty_f64]
.Ldg_sc:
    cmp rcx, r15
    ja .Ldg_rend
    movsd xmm0, [r8 + rcx*8 - 8]        # prev = wm
    movapd xmm5, xmm0
    xor eax, eax
    movsd xmm1, [rsp + 104]
    addsd xmm1, xmm6
    ucomisd xmm1, xmm0
    jbe .Ldg_sc_mi
    movapd xmm0, xmm1
    mov rax, [rsp + 96]
    sub rax, rcx
.Ldg_sc_mi:
    ucomisd xmm5, [rsp + 104]
    jb .Ldg_sc_v
    movsd [rsp + 104], xmm5
    lea rdi, [rcx - 1]
    mov [rsp + 96], rdi
.Ldg_sc_v:
    movsd xmm2, [rsi + rcx*8]
    movapd xmm3, xmm2
    addsd xmm3, xmm6
    ucomisd xmm3, xmm0
    jbe .Ldg_sc_mj
    movapd xmm0, xmm3
    mov rax, rbx
    sub rax, [rdx + rcx*8]
.Ldg_sc_mj:
    ucomisd xmm5, xmm2
    jb .Ldg_sc_st
    movsd [rsi + rcx*8], xmm5
    lea rdi, [rbx - 1]
    mov [rdx + rcx*8], rdi
.Ldg_sc_st:
    addsd xmm0, [r9 + rcx*8]
    movsd [r9 + rcx*8], xmm0
    mov rdi, [rbp + 144]
    mov dword ptr [rdi + rcx*4], eax
    inc rcx
    jmp .Ldg_sc

.Ldg_rend:
    mov rax, [rbp + 80]
    movsd xmm0, [r9 + r15*8 - 8]
    movsd [rax + rbx*8], xmm0
    inc rbx
    mov [rbp + 136], rbx
    jmp .Ldg_row

.Ldg_after:
    # !tail_gap exact Atracking reverse scan (Galign11.c:138-167)
    test qword ptr [rbp + 48], 2
    jnz .Ldg_tb

    mov r8, [rbp + 88]                  # curw (row n-1)
    mov r9, [rbp + 80]                  # lastvert
    mov r10, [rbp + 64]                 # ijp
    mov rax, r14
    imul rax, [rbp + 56]
    add rax, r15
    lea r11, [r10 + rax*4]              # &ijp[n][m]
    movsd xmm1, [r8 + r15*8 - 8]        # corner
    movapd xmm0, xmm1
    subsd xmm0, [rip + c_one]           # wm = corner - 1.0
    mov dword ptr [r11], 0

    lea rcx, [r15 - 2]
.Ldg_tgj:
    test rcx, rcx
    js .Ldg_tgi_init
    movsd xmm2, [r8 + rcx*8]
    ucomisd xmm2, xmm0
    jbe .Ldg_tgjn
    movapd xmm0, xmm2
    mov rax, rcx
    sub rax, r15
    mov dword ptr [r11], eax
.Ldg_tgjn:
    dec rcx
    jmp .Ldg_tgj

.Ldg_tgi_init:
    lea rcx, [r14 - 2]
.Ldg_tgi:
    test rcx, rcx
    js .Ldg_tgc
    movsd xmm2, [r9 + rcx*8]
    ucomisd xmm2, xmm0
    jbe .Ldg_tgin
    movapd xmm0, xmm2
    mov rax, r14
    sub rax, rcx
    mov dword ptr [r11], eax
.Ldg_tgin:
    dec rcx
    jmp .Ldg_tgi

.Ldg_tgc:
    ucomisd xmm1, xmm0
    jbe .Ldg_tb
    mov dword ptr [r11], 0

.Ldg_tb:
    mov rdi, [rbp + 40]                 # out_ops
    mov r8, [rbp + 64]                  # ijp
    mov r9, [rbp + 56]                  # stride
    mov r10, r14                        # iin
    mov r11, r15                        # jin
    lea rbx, [r14 + r15]
    xor ecx, ecx
.Ldg_tbl:
    cmp rcx, rbx
    ja .Ldg_tbrev
    mov rax, r10
    imul rax, r9
    add rax, r11
    movsxd rdx, dword ptr [r8 + rax*4]
    test rdx, rdx
    js .Ldg_tbn
    jg .Ldg_tbp
    lea rsi, [r10 - 1]
    lea r12, [r11 - 1]
    jmp .Ldg_tbe
.Ldg_tbn:
    lea rsi, [r10 - 1]
    lea r12, [r11 + rdx]
    jmp .Ldg_tbe
.Ldg_tbp:
    mov rsi, r10
    sub rsi, rdx
    lea r12, [r11 - 1]
.Ldg_tbe:
    mov rax, r10
    sub rax, rsi
.Ldg_tbd:
    cmp rax, 1
    jle .Ldg_tbi_init
    mov byte ptr [rdi + rcx], OP_DELETE
    inc rcx
    dec rax
    jmp .Ldg_tbd
.Ldg_tbi_init:
    mov rax, r11
    sub rax, r12
.Ldg_tbi:
    cmp rax, 1
    jle .Ldg_tbm
    mov byte ptr [rdi + rcx], OP_INSERT
    inc rcx
    dec rax
    jmp .Ldg_tbi
.Ldg_tbm:
    test r10, r10
    jle .Ldg_tbrev
    test r11, r11
    jle .Ldg_tbrev
    mov byte ptr [rdi + rcx], OP_MATCH
    inc rcx
    mov r10, rsi
    mov r11, r12
    jmp .Ldg_tbl

.Ldg_tbrev:
    mov rax, rcx
    cmp rcx, 1
    jbe .Ldg_epilogue
    xor edx, edx
    lea rsi, [rcx - 1]
.Ldg_revl:
    cmp rdx, rsi
    jae .Ldg_epilogue
    mov r8b, byte ptr [rdi + rdx]
    mov r9b, byte ptr [rdi + rsi]
    mov byte ptr [rdi + rdx], r9b
    mov byte ptr [rdi + rsi], r8b
    inc rdx
    dec rsi
    jmp .Ldg_revl

.Ldg_epilogue:
    mov rsp, rbp
    add rsp, 384
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret

.section .note.GNU-stack,"",@progbits
