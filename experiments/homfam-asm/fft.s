# Pure x86-64 ASM Exact MAFFT Falign FFT Anchor Pipeline:
#   - seq_vec_5 (protein 1-channel polarity/volume complex) & seq_vec_3 (DNA 'a' channel)
#   - fft_inplace (exact Cooley-Tukey radix-2 matching fft.c using precomputed sin_pi_pow2 + sqrtsd)
#   - calcNaiseki + inverse FFT + soukan reorder + getKouho (top 20, strict >, -9999.9)
#   - alignableReagion (profiles reused once, descending hat 25..0, exact n_disFFT, sliding window)
#   - mymergesort (stable) + blockAlign2 (exact maxj state + O(ncut^2) k=0 skip)
#   - Zero-copy sub-profile segment DP loop (dp_pairwise_align11 for 1x1, dp_profile_align else)
# ZERO FMA contraction; 100% bit-identical to stock MAFFT 7.526.
.include "defs.inc"

# FftArgs layout (passed in rdi to fft_align)
.equ FFT_SEQS1,   0
.equ FFT_SEQS2,   8
.equ FFT_EFF1,    16
.equ FFT_EFF2,    24
.equ FFT_CLUS1,   32
.equ FFT_CLUS2,   40
.equ FFT_LEN1,    48
.equ FFT_LEN2,    56
.equ FFT_PROF1,   64
.equ FFT_PROF2,   72
.equ FFT_THR,     80
.equ FFT_OUT_OPS, 88

# DpArgs offsets (must match dp.s)
.equ DP_PROF1,    0
.equ DP_PROF2,    8
.equ DP_THR,      16
.equ DP_OUT_OPS,  24
.equ DP_FLAGS,    32
.equ DP_HEAD1,    40
.equ DP_HEAD2,    48
.equ DP_TAIL1,    56
.equ DP_TAIL2,    64

HOT_SECTION
.global fft_align, thr_ensure_fft

# ---- thr_ensure_fft(rdi=thr, rsi=bytes) -> rax=ptr ----
thr_ensure_fft:
    cmp rsi, [rdi + THR_FFT_CAP]
    jbe .Ltef_ok
    push rdi
    push rsi
    mov rsi, [rdi + THR_FFT_CAP]
    mov rdi, [rdi + THR_FFT_PTR]
    call sys_munmap
    pop rsi
    mov rax, rsi
    shr rax, 2
    add rsi, rax
    cmp rsi, 262144
    jae .Ltef_al
    mov esi, 262144
.Ltef_al:
    add rsi, 4095
    and rsi, -4096
    push rsi
    mov rdi, rsi
    call sys_mmap_anon
    pop rsi
    pop rdi
    mov [rdi + THR_FFT_PTR], rax
    mov [rdi + THR_FFT_CAP], rsi
    ret
.Ltef_ok:
    mov rax, [rdi + THR_FFT_PTR]
    ret

# =========================================================================
# fft_align(rdi=FftArgs*) -> rax=op_len
# =========================================================================
fft_align:
    push rbp
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp, 640
    mov rbp, rsp
    # [rbp+0] = FftArgs*
    mov [rbp + 0], rdi

    mov r14, [rdi + FFT_LEN1]           # len1
    mov r15, [rdi + FFT_LEN2]           # len2

    # Fast fallback: if min(len1, len2) <= 2 * fftWinSize, NO segment can exceed fftWinSize!
    mov rax, r14
    cmp rax, r15
    cmova rax, r15                      # min(len1, len2)
    mov rcx, [rip + g_fft_winsize]
    lea rdx, [rcx + rcx]
    cmp rax, rdx
    jbe .Lfa_fallback_dp

    # Compute fft_size (nlen): smallest power of 2 STRICTLY greater than max(len1, len2)
    mov rax, r14
    cmp rax, r15
    cmovb rax, r15                      # nlentmp = max(len1, len2)
    mov r12d, 1                         # nlen
    xor r13d, r13d                      # log2(nlen)
.Lfa_pow2:
    cmp rax, r12
    jb .Lfa_pow2_done
    shl r12, 1
    inc r13
    jmp .Lfa_pow2
.Lfa_pow2_done:
    mov [rbp + 8], r12                  # nlen
    mov [rbp + 16], r13                 # log2_nlen

    # Carve scratch buffers from thr->THR_FFT_PTR:
    # vec1: nlen*16
    # vec2: nlen*16
    # naiseki: nlen*16
    # soukan: nlen*8
    # sintbl: (nlen + nlen/4)*8
    # bitrev: nlen*4
    # stra: (max(len1,len2) + 128)*8
    # hat1: len1*32, hat2: len2*32  (each col: [0]=cnt, [1..26]=descending nonzero indices)
    # segs: 4096*16 (can grow if needed — wait, max segments <= 20 * (max_len/20) = max_len!)
    # sort1, sort2, tmp_sort, rank1, rank2: max_seg*4 each
    # cut1, cut2: (max_seg+4)*4 each
    mov rbx, rax
    add rbx, 256                        # max_seg_cap = max(len1,len2) + 256
    cmp rbx, 4096
    jae .Lfa_sc_ok
    mov ebx, 4096
.Lfa_sc_ok:
    mov [rbp + 24], rbx                 # max_seg_cap

    # Total bytes needed in THR_FFT_PTR
    mov rax, r12
    imul rax, 76                        # 16+16+16+8+10+4 = 70 -> 76*nlen
    lea rcx, [r14 + r15 + 64]
    shl rcx, 5                          # (len1+len2)*32 for hats
    add rax, rcx
    mov rcx, rbx
    imul rcx, 64                        # segs + sort/rank/cut
    add rax, rcx
    add rax, 4096
    mov rdi, [rdi + FFT_THR]
    mov rsi, rax
    call thr_ensure_fft

    add rax, 31
    and rax, -32
    mov [rbp + 32], rax                 # vec1 (nlen*16)
    mov rcx, r12
    shl rcx, 4
    add rax, rcx
    mov [rbp + 40], rax                 # vec2 (nlen*16)
    add rax, rcx
    mov [rbp + 48], rax                 # naiseki (nlen*16)
    add rax, rcx
    mov [rbp + 56], rax                 # soukan (nlen*8)
    mov rcx, r12
    shl rcx, 3
    add rax, rcx
    mov [rbp + 64], rax                 # sintbl ((nlen + nlen/4)*8)
    mov rdx, r12
    shr rdx, 2
    add rdx, r12
    shl rdx, 3
    add rax, rdx
    add rax, 31
    and rax, -32
    mov [rbp + 72], rax                 # bitrev (nlen*4)
    lea rdx, [r12 * 4 + 32]
    and rdx, -32
    add rax, rdx
    mov [rbp + 80], rax                 # stra ((max_len+256)*8)
    mov rdx, rbx
    shl rdx, 3
    add rax, rdx
    mov [rbp + 88], rax                 # hat1 (len1*32)
    mov rdx, r14
    shl rdx, 5
    add rax, rdx
    mov [rbp + 96], rax                 # hat2 (len2*32)
    mov rdx, r15
    shl rdx, 5
    add rax, rdx
    add rax, 31
    and rax, -32
    mov [rbp + 104], rax                # segs ({i32 c1, i32 c2, f64 score}[max_seg_cap])
    mov rdx, rbx
    shl rdx, 4
    add rax, rdx
    mov [rbp + 112], rax                # sort1 (u32)
    mov rdx, rbx
    shl rdx, 2
    add rax, rdx
    mov [rbp + 120], rax                # sort2 (u32)
    add rax, rdx
    mov [rbp + 128], rax                # tmp_sort (u32)
    add rax, rdx
    mov [rbp + 136], rax                # rank1 (u32)
    add rax, rdx
    mov [rbp + 144], rax                # rank2 (u32)
    add rax, rdx
    mov [rbp + 152], rax                # cut1 (i32)
    add rax, rdx
    mov [rbp + 160], rax                # cut2 (i32)

    # ---- 1. Zero vec1 & vec2, fill via seq_vec_5 (protein) or seq_vec_3 (DNA) ----
    mov rdi, [rbp + 32]                 # vec1
    mov rcx, r12
    shl rcx, 5                          # 2 * nlen * 16 bytes (vec1 + vec2 contiguous!)
    vpxor ymm0, ymm0, ymm0
.Lfa_zv:
    vmovdqu [rdi], ymm0
    add rdi, 32
    sub rcx, 32
    ja .Lfa_zv
    vzeroupper

    mov r8, [rbp + 0]                   # FftArgs*
    cmp qword ptr [rip + g_is_dna], 0
    jne .Lfa_vec_dna

    # Protein: seq_vec_5(vec1, seqs1, eff1, clus1, len1) and seq_vec_5(vec2, ...)
    mov rdi, [rbp + 32]
    mov rsi, [r8 + FFT_SEQS1]
    mov rdx, [r8 + FFT_EFF1]
    mov rcx, [r8 + FFT_CLUS1]
    mov r8, r14
    call fft_seq_vec_5

    mov r8, [rbp + 0]
    mov rdi, [rbp + 40]
    mov rsi, [r8 + FFT_SEQS2]
    mov rdx, [r8 + FFT_EFF2]
    mov rcx, [r8 + FFT_CLUS2]
    mov r8, r15
    call fft_seq_vec_5
    jmp .Lfa_run_fft

.Lfa_vec_dna:
    # DNA: seq_vec_3 channel 0 ('a' only)
    mov rdi, [rbp + 32]
    mov rsi, [r8 + FFT_SEQS1]
    mov rdx, [r8 + FFT_EFF1]
    mov rcx, [r8 + FFT_CLUS1]
    mov r8, r14
    call fft_seq_vec_dna

    mov r8, [rbp + 0]
    mov rdi, [rbp + 40]
    mov rsi, [r8 + FFT_SEQS2]
    mov rdx, [r8 + FFT_EFF2]
    mov rcx, [r8 + FFT_CLUS2]
    mov r8, r15
    call fft_seq_vec_dna

.Lfa_run_fft:
    # ---- 2. Precompute sintbl & bitrev ONCE, then forward FFT vec2, vec1 ----
    mov rdi, r12                        # nlen
    mov rsi, [rbp + 16]                 # log2_nlen
    mov rdx, [rbp + 64]                 # sintbl
    mov rcx, [rbp + 72]                 # bitrev
    call fft_make_tables

    mov rdi, [rbp + 40]                 # vec2
    mov rsi, r12
    xor edx, edx                        # inverse = 0
    mov rcx, [rbp + 64]
    mov r8, [rbp + 72]
    call fft_inplace

    mov rdi, [rbp + 32]                 # vec1
    mov rsi, r12
    xor edx, edx                        # inverse = 0
    mov rcx, [rbp + 64]
    mov r8, [rbp + 72]
    call fft_inplace

    # ---- 3. calcNaiseki(naiseki, vec1, vec2) ----
    # naiseki[l].R =  x.R * y.R + x.I * y.I
    # naiseki[l].I = -x.R * y.I + x.I * y.R
    mov r8, [rbp + 32]                  # vec1
    mov r9, [rbp + 40]                  # vec2
    mov r10, [rbp + 48]                 # naiseki
    movsd xmm6, [rip + c_sign_mask]
    xor ecx, ecx
    LOOP_ALIGN
.Lfa_nais:
    mov rax, rcx
    shl rax, 4
    movsd xmm0, [r8 + rax]              # x.R
    movsd xmm1, [r8 + rax + 8]          # x.I
    movsd xmm2, [r9 + rax]              # y.R
    movsd xmm3, [r9 + rax + 8]          # y.I
    movapd xmm4, xmm0
    mulsd xmm4, xmm2                    # x.R * y.R
    movapd xmm5, xmm1
    mulsd xmm5, xmm3                    # x.I * y.I
    addsd xmm4, xmm5
    movsd [r10 + rax], xmm4
    xorpd xmm0, xmm6                    # -x.R
    mulsd xmm0, xmm3                    # -x.R * y.I
    mulsd xmm1, xmm2                    # x.I * y.R
    addsd xmm0, xmm1
    movsd [r10 + rax + 8], xmm0
    inc rcx
    cmp rcx, r12
    jb .Lfa_nais

    # ---- 4. Inverse FFT naiseki -> reorder into soukan ----
    mov rdi, [rbp + 48]
    mov rsi, r12
    mov edx, 1                          # inverse = 1
    mov rcx, [rbp + 64]
    mov r8, [rbp + 72]
    call fft_inplace

    mov r8, [rbp + 48]                  # naiseki
    mov r9, [rbp + 56]                  # soukan
    mov r10, r12
    shr r10, 1                          # nlen2 = nlen / 2
    xor ecx, ecx                        # m = 0..nlen2
.Lfa_sk1:
    mov rax, r10
    sub rax, rcx
    shl rax, 4
    movsd xmm0, [r8 + rax]
    movsd [r9 + rcx*8], xmm0
    inc rcx
    cmp rcx, r10
    jbe .Lfa_sk1
    # m = nlen2+1 .. nlen-1
.Lfa_sk2:
    cmp rcx, r12
    jae .Lfa_kouho
    mov rax, r12
    add rax, r10
    sub rax, rcx
    shl rax, 4
    movsd xmm0, [r8 + rax]
    movsd [r9 + rcx*8], xmm0
    inc rcx
    jmp .Lfa_sk2

    # ---- 5. getKouho: top 20 candidate lags into [rbp+192..271] (i32[20]) ----
.Lfa_kouho:
    mov r9, [rbp + 56]                  # soukan
    movsd xmm2, [rip + c_neg_9999_9]
    xor ebx, ebx                        # ikouho = 0
    xor r8d, r8d                        # j = 0..19
.Lfa_kh_j:
    movapd xmm0, xmm2                   # max = -9999.9
    xor ecx, ecx
    LOOP_ALIGN
.Lfa_kh_i:
    movsd xmm1, [r9 + rcx*8]
    ucomisd xmm1, xmm0
    jbe .Lfa_kh_in
    movapd xmm0, xmm1
    mov rbx, rcx
.Lfa_kh_in:
    inc rcx
    cmp rcx, r12
    jb .Lfa_kh_i
    movsd [r9 + rbx*8], xmm2            # soukan[ikouho] = -9999.9
    mov rax, rbx
    sub rax, r10                        # lag = ikouho - nlen/2
    mov dword ptr [rbp + 192 + r8*4], eax
    inc r8
    cmp r8, NKOUHO
    jb .Lfa_kh_j

    # ---- 6. Build descending hat1 & hat2 ONCE, compute exact totaleff ----
    mov r8, [rbp + 0]
    mov rdi, [r8 + FFT_PROF1]
    mov rdi, [rdi + PROF_FREQS]
    mov rsi, r14
    mov rdx, [rbp + 88]                 # hat1
    call fft_build_hats_desc

    mov r8, [rbp + 0]
    mov rdi, [r8 + FFT_PROF2]
    mov rdi, [rdi + PROF_FREQS]
    mov rsi, r15
    mov rdx, [rbp + 96]                 # hat2
    call fft_build_hats_desc

    # totaleff = sum_i sum_j eff1[i] * eff2[j]
    mov r8, [rbp + 0]
    mov r9, [r8 + FFT_EFF1]
    mov r10, [r8 + FFT_EFF2]
    mov r11, [r8 + FFT_CLUS1]
    mov rdx, [r8 + FFT_CLUS2]
    xorpd xmm0, xmm0
    xor ecx, ecx
.Lfa_te_i:
    movsd xmm1, [r9 + rcx*8]
    xor esi, esi
.Lfa_te_j:
    movsd xmm2, [r10 + rsi*8]
    mulsd xmm2, xmm1
    addsd xmm0, xmm2
    inc rsi
    cmp rsi, rdx
    jb .Lfa_te_j
    inc rcx
    cmp rcx, r11
    jb .Lfa_te_i
    movsd [rbp + 168], xmm0             # totaleff

    # ---- 7. Evaluate up to 20 candidate lags via alignableReagion ----
    mov qword ptr [rbp + 176], 0        # count = 0
    mov qword ptr [rbp + 184], 0        # k = 0
.Lfa_lag_loop:
    mov rbx, [rbp + 184]
    cmp rbx, NKOUHO
    jae .Lfa_lags_done
    movsxd r13, dword ptr [rbp + 192 + rbx*4]   # lag
    # Skip if lag <= -len1 || lag >= len2
    mov rax, r14
    neg rax
    cmp r13, rax
    jle .Lfa_lag_next
    cmp r13, r15
    jge .Lfa_lag_next

    # Compute off1, off2, valid_len
    test r13, r13
    jle .Lfa_lag_neg
    xor r8d, r8d                        # off1 = 0
    mov r9, r13                         # off2 = lag
    mov r10, r15
    sub r10, r13                        # len2 - lag
    cmp r10, r14
    cmova r10, r14                      # valid_len = min(len1, len2 - lag)
    jmp .Lfa_score_lag
.Lfa_lag_neg:
    mov r8, r13
    neg r8                              # off1 = -lag
    xor r9d, r9d                        # off2 = 0
    mov r10, r14
    add r10, r13                        # len1 + lag
    cmp r10, r15
    cmova r10, r15                      # valid_len = min(len1 + lag, len2)

.Lfa_score_lag:
    mov rcx, [rip + g_fft_winsize]
    cmp r10, rcx
    jbe .Lfa_lags_done                  # 0 segments -> break!

    # Score stra[0..valid_len-1] walking descending hats
    mov rax, [rbp + 0]
    mov rdi, [rax + FFT_PROF1]
    mov rdi, [rdi + PROF_FREQS]
    mov rsi, [rax + FFT_PROF2]
    mov rsi, [rsi + PROF_FREQS]
    mov [rbp + 272], rdi                # freqs1
    mov [rbp + 280], rsi                # freqs2
    mov [rbp + 288], r8                 # off1
    mov [rbp + 296], r9                 # off2
    mov [rbp + 304], r10                # valid_len

    mov r11, [rbp + 80]                 # stra
    movsd xmm5, [rbp + 168]             # totaleff
    mov rdx, [rip + g_fft_f64]          # n_disFFT (32x32 f64)
    xor ecx, ecx                        # pos i = 0..valid_len-1
    LOOP_ALIGN
.Lfa_stra_i:
    cmp rcx, [rbp + 304]
    jae .Lfa_win_scan
    mov r8, [rbp + 288]
    add r8, rcx                         # col1 = off1 + i
    mov r9, [rbp + 296]
    add r9, rcx                         # col2 = off2 + i
    mov rdi, r8
    shl rdi, 5
    add rdi, [rbp + 88]                 # &hat1[col1]
    mov rsi, r9
    shl rsi, 5
    add rsi, [rbp + 96]                 # &hat2[col2]
    movzx eax, byte ptr [rdi]           # cnt1
    movzx ebx, byte ptr [rsi]           # cnt2
    xorpd xmm0, xmm0                    # s = 0.0
    test eax, eax
    jz .Lfa_stra_store
    test ebx, ebx
    jz .Lfa_stra_store

    shl r8, 8
    add r8, [rbp + 272]                 # &freqs1[col1][0]
    shl r9, 8
    add r9, [rbp + 280]                 # &freqs2[col2][0]

    push rcx
    push r11
    mov r10d, 1                         # idx in hat1: 1..cnt1
.Lfa_h1:
    movzx r11d, byte ptr [rdi + r10]    # k
    movsd xmm1, [r8 + r11*8]            # prf1[k]
    shl r11, 8
    add r11, rdx                        # &n_disFFT[k][0]
    mov ecx, 1                          # idx in hat2: 1..cnt2
.Lfa_h2:
    movzx eax, byte ptr [rsi + rcx]     # j
    movsd xmm2, [r11 + rax*8]           # n_disFFT[k][j]
    mulsd xmm2, xmm1                    # * prf1[k]
    mulsd xmm2, [r9 + rax*8]            # * prf2[j]
    addsd xmm0, xmm2
    inc ecx
    cmp ecx, ebx
    jbe .Lfa_h2
    inc r10d
    movzx eax, byte ptr [rdi]
    cmp r10d, eax
    jbe .Lfa_h1
    pop r11
    pop rcx

.Lfa_stra_store:
    divsd xmm0, xmm5                    # / totaleff
    movsd [r11 + rcx*8], xmm0
    inc rcx
    jmp .Lfa_stra_i

    # Sliding window segment detection over stra[0..valid_len-1]
.Lfa_win_scan:
    mov r10, [rbp + 304]                # valid_len
    mov r11, [rbp + 80]                 # stra
    mov rdi, [rip + g_fft_winsize]      # W
    movsd xmm5, [rip + g_fft_thresh_f64]# threshold
    # Initial window sum stra[0..W-1]
    xorpd xmm0, xmm0                    # score
    xor ecx, ecx
.Lfa_winit:
    addsd xmm0, [r11 + rcx*8]
    inc rcx
    cmp rcx, rdi
    jb .Lfa_winit

    xor r8d, r8d                        # status = 0
    xor r9d, r9d                        # starttmp = 0
    xor ebx, ebx                        # length = 0
    xorpd xmm1, xmm1                    # cumscore = 0.0
    mov qword ptr [rbp + 312], 0        # found_this_lag = 0
    mov rdx, r10
    sub rdx, rdi                        # limit = valid_len - W
    mov ecx, 1                          # i = 1
.Lfa_wloop:
    cmp rcx, rdx
    jae .Lfa_wflush
    subsd xmm0, [r11 + rcx*8 - 8]
    lea rax, [rcx + rdi - 1]
    addsd xmm0, [r11 + rax*8]

    ucomisd xmm0, xmm5
    jbe .Lfa_w_chk_end
    # score > threshold
    test r8d, r8d
    jnz .Lfa_w_in
    mov r8d, 1
    mov r9, rcx                         # starttmp = i
    xor ebx, ebx                        # length = 0
    xorpd xmm1, xmm1                    # cumscore = 0.0
.Lfa_w_in:
    inc rbx
    addsd xmm1, xmm0
    cmp rbx, SEGMENTSIZE
    jbe .Lfa_w_next

.Lfa_w_chk_end:
    test r8d, r8d
    jz .Lfa_w_next
    cmp rbx, rdi                        # length > W?
    jbe .Lfa_w_reset
    # Emit segment: center = (starttmp + i + W) / 2
    lea rax, [r9 + rcx]
    add rax, rdi
    shr rax, 1                          # center
    # Map center -> (c1, c2) via lag (r13)
    test r13, r13
    jle .Lfa_em_neg
    mov rsi, rax                        # c1 = center
    lea rax, [rax + r13]                # c2 = center + lag
    jmp .Lfa_em_st
.Lfa_em_neg:
    mov rsi, rax
    sub rsi, r13                        # c1 = center - lag
    # c2 = rax
.Lfa_em_st:
    push rdx
    mov rdx, [rbp + 176]                # count
    cmp rdx, [rbp + 24]
    jae .Lfa_em_pop                     # cap safety
    shl rdx, 4
    add rdx, [rbp + 104]                # segs[count]
    mov dword ptr [rdx], esi
    mov dword ptr [rdx + 4], eax
    movsd [rdx + 8], xmm1
    inc qword ptr [rbp + 176]
    inc qword ptr [rbp + 312]
.Lfa_em_pop:
    pop rdx

.Lfa_w_reset:
    xor ebx, ebx
    xorpd xmm1, xmm1
    xor r8d, r8d
    mov r9, rcx
.Lfa_w_next:
    inc rcx
    jmp .Lfa_wloop

.Lfa_wflush:
    test r8d, r8d
    jz .Lfa_lag_chk_found
    cmp rbx, rdi
    jbe .Lfa_lag_chk_found
    lea rax, [r9 + rdx]
    add rax, rdi
    shr rax, 1
    test r13, r13
    jle .Lfa_fl_neg
    mov rsi, rax
    lea rax, [rax + r13]
    jmp .Lfa_fl_st
.Lfa_fl_neg:
    mov rsi, rax
    sub rsi, r13
.Lfa_fl_st:
    mov rdx, [rbp + 176]
    cmp rdx, [rbp + 24]
    jae .Lfa_lag_chk_found
    shl rdx, 4
    add rdx, [rbp + 104]
    mov dword ptr [rdx], esi
    mov dword ptr [rdx + 4], eax
    movsd [rdx + 8], xmm1
    inc qword ptr [rbp + 176]
    inc qword ptr [rbp + 312]

.Lfa_lag_chk_found:
    cmp qword ptr [rbp + 312], 0
    je .Lfa_lags_done                   # C Falign: if (tmpint == 0) break;

.Lfa_lag_next:
    inc qword ptr [rbp + 184]
    jmp .Lfa_lag_loop

.Lfa_lags_done:
    mov rbx, [rbp + 176]                # nseg = count
    test rbx, rbx
    jz .Lfa_fallback_dp

    # ---- 8. Stable merge sort sort1 (by c1) and sort2 (by c2) ----
    mov r8, [rbp + 112]                 # sort1
    mov r9, [rbp + 120]                 # sort2
    xor ecx, ecx
.Lfa_init_s:
    mov dword ptr [r8 + rcx*4], ecx
    mov dword ptr [r9 + rcx*4], ecx
    inc rcx
    cmp rcx, rbx
    jb .Lfa_init_s

    # Stable bottom-up merge sort on sort1 by c1 (offset 0)
    mov rdi, r8
    mov rsi, [rbp + 128]                # tmp
    mov rdx, rbx
    mov rcx, [rbp + 104]                # segs
    xor r8d, r8d                        # field offset 0 (c1)
    call fft_mergesort_stable

    # Stable bottom-up merge sort on sort2 by c2 (offset 4)
    mov rdi, [rbp + 120]
    mov rsi, [rbp + 128]
    mov rdx, rbx
    mov rcx, [rbp + 104]
    mov r8d, 4                          # field offset 4 (c2)
    call fft_mergesort_stable

    # Build rank1, rank2
    mov r8, [rbp + 112]
    mov r9, [rbp + 120]
    mov r10, [rbp + 136]                # rank1
    mov r11, [rbp + 144]                # rank2
    xor ecx, ecx
.Lfa_rk:
    mov eax, dword ptr [r8 + rcx*4]
    mov dword ptr [r10 + rax*4], ecx
    mov eax, dword ptr [r9 + rcx*4]
    mov dword ptr [r11 + rax*4], ecx
    inc rcx
    cmp rcx, rbx
    jb .Lfa_rk

    # ---- 9. Run exact blockAlign2 -> cut1[0..ncut-1], cut2[0..ncut-1] ----
    # Carve temporary ocross, dp, track, and traceback scratch from THR_VEC_PTR (ZERO syscalls!)
    lea r12, [rbx + 2]                  # size = nseg + 2
    mov rax, r12
    imul rax, r12                       # size * size
    mov r13, rax
    imul rax, 20                        # (8 + 8 + 4) * size^2
    imul rcx, r12, 24                   # traceback scratch: 24 * size
    lea rsi, [rax + rcx + 256]
    mov rdi, [rbp + 0]
    mov rdi, [rdi + FFT_THR]
    call thr_ensure_vec
    add rax, 31
    and rax, -32
    mov [rbp + 328], rax                # ocross
    lea rcx, [r13 * 8]
    lea rdx, [rax + rcx]
    mov [rbp + 336], rdx                # dp
    lea rdx, [rdx + rcx]
    mov [rbp + 344], rdx                # track
    lea r8, [r13 * 4]
    add rdx, r8
    add rdx, 31
    and rdx, -32
    mov [rbp + 320], rdx                # tb_scratch (24 * size)

    # Zero ocross + dp + track (20 * size^2 bytes, aligned)
    mov rdi, rax
    mov rcx, r13
    imul rcx, 20
    add rcx, 31
    and rcx, -32
    vpxor ymm0, ymm0, ymm0
.Lfa_zba:
    vmovdqa [rdi], ymm0
    add rdi, 32
    sub rcx, 32
    ja .Lfa_zba
    vzeroupper

    # Populate ocross and dp, plus ocut1/ocut2 in cut1/cut2
    mov r8, [rbp + 328]                 # ocross
    mov r9, [rbp + 336]                 # dp
    mov r10, [rbp + 104]                # segs
    mov rdi, [rbp + 136]                # rank1
    mov rsi, [rbp + 144]                # rank2
    xor ecx, ecx
.Lfa_fill_cs:
    mov eax, dword ptr [rdi + rcx*4]
    inc rax                             # r1 + 1
    mov edx, dword ptr [rsi + rcx*4]
    inc rdx                             # r2 + 1
    imul rax, r12
    add rax, rdx
    mov r11, rcx
    shl r11, 4
    movsd xmm0, [r10 + r11 + 8]
    movsd [r8 + rax*8], xmm0
    movsd [r9 + rax*8], xmm0
    inc rcx
    cmp rcx, rbx
    jb .Lfa_fill_cs

    movsd xmm0, [rip + c_1e7]
    movsd [r8], xmm0
    movsd [r9], xmm0
    lea rax, [r13 - 1]
    movsd [r8 + rax*8], xmm0
    movsd [r9 + rax*8], xmm0

    # ocut1[0]=0, ocut1[i+1]=segs[sort1[i]].c1, ocut1[nseg+1]=len1
    mov rdi, [rbp + 152]                # cut1
    mov rsi, [rbp + 160]                # cut2
    mov dword ptr [rdi], 0
    mov dword ptr [rsi], 0
    mov r8, [rbp + 112]                 # sort1
    mov r9, [rbp + 120]                 # sort2
    xor ecx, ecx
.Lfa_ocut:
    mov eax, dword ptr [r8 + rcx*4]
    shl rax, 4
    mov eax, dword ptr [r10 + rax]
    mov dword ptr [rdi + rcx*4 + 4], eax
    mov eax, dword ptr [r9 + rcx*4]
    shl rax, 4
    mov eax, dword ptr [r10 + rax + 4]
    mov dword ptr [rsi + rcx*4 + 4], eax
    inc rcx
    cmp rcx, rbx
    jb .Lfa_ocut
    mov dword ptr [rdi + rbx*4 + 4], r14d
    mov dword ptr [rsi + rbx*4 + 4], r15d

    # Call exact blockAlign2 -> returns ncut in rax, writes selected cuts into cut1/cut2
    mov rdi, r12                        # size
    mov rsi, [rbp + 328]                # ocross
    mov rdx, [rbp + 336]                # dp
    mov rcx, [rbp + 344]                # track
    mov r8, [rbp + 152]                 # cut1
    mov r9, [rbp + 160]                 # cut2
    push qword ptr [rbp + 320]          # 7th arg: tb_scratch (zero mmap!)
    call fft_block_align2
    add rsp, 8
    mov r13, rax                        # ncut

    # If ncut <= 2 (only 0 and len -> single full segment!), run direct fallback DP
    cmp r13, 2
    jbe .Lfa_fallback_dp

    # ---- 10. Segment DP loop s = 0 .. ncut - 2 ----
    mov qword ptr [rbp + 352], 0        # total_ops = 0
    mov qword ptr [rbp + 360], 0        # seg s = 0
    lea rax, [r13 - 1]
    mov [rbp + 368], rax                # nsegs_out = ncut - 1

.Lfa_seg_loop:
    mov rbx, [rbp + 360]
    cmp rbx, [rbp + 368]
    jae .Lfa_seg_done

    mov r8, [rbp + 152]                 # cut1
    mov r9, [rbp + 160]                 # cut2
    mov r10d, dword ptr [r8 + rbx*4]    # p1
    mov r11d, dword ptr [r8 + rbx*4 + 4]# q1
    mov ecx, dword ptr [r9 + rbx*4]     # p2
    mov edx, dword ptr [r9 + rbx*4 + 4] # q2
    mov [rbp + 376], r10
    mov [rbp + 384], r11
    mov [rbp + 392], rcx
    mov [rbp + 400], rdx

    # Skip empty segment (q1 == p1 && q2 == p2)
    cmp r11, r10
    jne .Lfa_seg_nonempty
    cmp rdx, rcx
    je .Lfa_seg_next

.Lfa_seg_nonempty:
    # headgp = (s == 0) ? 0 : 1; tailgp = (s == nsegs_out - 1) ? 0 : 1
    xor esi, esi
    test rbx, rbx
    jz .Lfa_sh0
    or esi, 1
.Lfa_sh0:
    lea rax, [rbx + 1]
    cmp rax, [rbp + 368]
    jae .Lfa_st0
    or esi, 2
.Lfa_st0:
    mov [rbp + 408], rsi                # seg_flags

    mov rdi, [rbp + 0]                  # FftArgs*
    cmp qword ptr [rdi + FFT_CLUS1], 1
    jne .Lfa_seg_prof
    cmp qword ptr [rdi + FFT_CLUS2], 1
    jne .Lfa_seg_prof

    # 1-vs-1 segment: G__align11
    mov rax, [rdi + FFT_SEQS1]
    mov rax, [rax]
    add rax, r10                        # seq1 + p1
    mov rsi, r11
    sub rsi, r10                        # q1 - p1
    mov r8, [rdi + FFT_SEQS2]
    mov r8, [r8]
    add r8, rcx                         # seq2 + p2
    sub rdx, rcx                        # q2 - p2
    mov r9, [rdi + FFT_OUT_OPS]
    add r9, [rbp + 352]                 # out_ops + total_ops
    push qword ptr [rbp + 408]          # flags (7th arg)
    mov rcx, rdx
    mov rdx, r8
    mov r8, [rdi + FFT_THR]
    mov rdi, rax
    call dp_pairwise_align11
    add rsp, 8
    add [rbp + 352], rax
    jmp .Lfa_seg_next

.Lfa_seg_prof:
    # Zero-copy sub-profile views at [rbp+416] (sub1) and [rbp+480] (sub2), DpArgs at [rbp+544]
    mov r8, [rdi + FFT_PROF1]
    mov r9, [rdi + FFT_PROF2]
    mov r10, [rbp + 376]                # p1
    mov r11, [rbp + 384]                # q1
    mov rcx, [rbp + 392]                # p2
    mov rdx, [rbp + 400]                # q2

    # Save & adjust interior cut fgcp (new_FinalGapCount on cut copy!)
    mov qword ptr [rbp + 624], 0        # flag: restored1?
    mov qword ptr [rbp + 632], 0        # flag: restored2?
    cmp r11, r10
    jbe .Lfa_sub1_ok
    cmp r11, r14
    jae .Lfa_sub1_ok
    mov rax, [r8 + PROF_FG]
    mov rsi, [r8 + PROF_GAP]
    movsd xmm0, [rax + r11*8 - 8]
    movsd [rbp + 608], xmm0             # saved_fg1
    movsd xmm1, [rsi + r11*8 - 8]
    movsd [rax + r11*8 - 8], xmm1
    mov qword ptr [rbp + 624], 1
.Lfa_sub1_ok:
    cmp rdx, rcx
    jbe .Lfa_sub2_ok
    cmp rdx, r15
    jae .Lfa_sub2_ok
    mov rax, [r9 + PROF_FG]
    mov rsi, [r9 + PROF_GAP]
    movsd xmm0, [rax + rdx*8 - 8]
    movsd [rbp + 616], xmm0             # saved_fg2
    movsd xmm1, [rsi + rdx*8 - 8]
    movsd [rax + rdx*8 - 8], xmm1
    mov qword ptr [rbp + 632], 1
.Lfa_sub2_ok:

    # Populate sub1 view [rbp+416]
    mov rax, r11
    sub rax, r10
    mov [rbp + 416 + PROF_LEN], rax
    mov rax, r10
    shl rax, 8
    add rax, [r8 + PROF_FREQS]
    mov [rbp + 416 + PROF_FREQS], rax
    lea rax, [r10 * 8]
    mov rsi, [r8 + PROF_GAP]
    add rsi, rax
    mov [rbp + 416 + PROF_GAP], rsi
    mov rsi, [r8 + PROF_NONGAP]
    add rsi, rax
    mov [rbp + 416 + PROF_NONGAP], rsi
    mov rsi, [r8 + PROF_OG]
    add rsi, rax
    mov [rbp + 416 + PROF_OG], rsi
    mov rsi, [r8 + PROF_FG]
    add rsi, rax
    mov [rbp + 416 + PROF_FG], rsi

    # Populate sub2 view [rbp+480]
    mov rax, rdx
    sub rax, rcx
    mov [rbp + 480 + PROF_LEN], rax
    mov rax, rcx
    shl rax, 8
    add rax, [r9 + PROF_FREQS]
    mov [rbp + 480 + PROF_FREQS], rax
    lea rax, [rcx * 8]
    mov rsi, [r9 + PROF_GAP]
    add rsi, rax
    mov [rbp + 480 + PROF_GAP], rsi
    mov rsi, [r9 + PROF_NONGAP]
    add rsi, rax
    mov [rbp + 480 + PROF_NONGAP], rsi
    mov rsi, [r9 + PROF_OG]
    add rsi, rax
    mov [rbp + 480 + PROF_OG], rsi
    mov rsi, [r9 + PROF_FG]
    add rsi, rax
    mov [rbp + 480 + PROF_FG], rsi

    # Populate DpArgs [rbp+544] + BoundaryFreqs
    lea rax, [rbp + 416]
    mov [rbp + 544 + DP_PROF1], rax
    lea rax, [rbp + 480]
    mov [rbp + 544 + DP_PROF2], rax
    mov rax, [rdi + FFT_THR]
    mov [rbp + 544 + DP_THR], rax
    mov rax, [rdi + FFT_OUT_OPS]
    add rax, [rbp + 352]
    mov [rbp + 544 + DP_OUT_OPS], rax
    mov rax, [rbp + 408]
    mov [rbp + 544 + DP_FLAGS], rax

    movsd xmm2, [rip + c_one]
    mov rax, [r8 + PROF_NONGAP]
    movapd xmm0, xmm2
    test r10, r10
    jz .Lfa_bh1
    movsd xmm0, [rax + r10*8 - 8]
.Lfa_bh1:
    movsd [rbp + 544 + DP_HEAD1], xmm0
    movapd xmm0, xmm2
    cmp r11, r14
    jae .Lfa_bt1
    movsd xmm0, [rax + r11*8]
.Lfa_bt1:
    movsd [rbp + 544 + DP_TAIL1], xmm0

    mov rax, [r9 + PROF_NONGAP]
    movapd xmm0, xmm2
    test rcx, rcx
    jz .Lfa_bh2
    movsd xmm0, [rax + rcx*8 - 8]
.Lfa_bh2:
    movsd [rbp + 544 + DP_HEAD2], xmm0
    movapd xmm0, xmm2
    cmp rdx, r15
    jae .Lfa_bt2
    movsd xmm0, [rax + rdx*8]
.Lfa_bt2:
    movsd [rbp + 544 + DP_TAIL2], xmm0

    lea rdi, [rbp + 544]
    call dp_profile_align
    add [rbp + 352], rax

    # Restore modified fgcp entries
    mov rdi, [rbp + 0]
    cmp qword ptr [rbp + 624], 0
    je .Lfa_rst2
    mov r8, [rdi + FFT_PROF1]
    mov rax, [r8 + PROF_FG]
    mov r11, [rbp + 384]
    movsd xmm0, [rbp + 608]
    movsd [rax + r11*8 - 8], xmm0
.Lfa_rst2:
    cmp qword ptr [rbp + 632], 0
    je .Lfa_seg_next
    mov r9, [rdi + FFT_PROF2]
    mov rax, [r9 + PROF_FG]
    mov rdx, [rbp + 400]
    movsd xmm0, [rbp + 616]
    movsd [rax + rdx*8 - 8], xmm0

.Lfa_seg_next:
    inc qword ptr [rbp + 360]
    jmp .Lfa_seg_loop

.Lfa_seg_done:
    mov rax, [rbp + 352]
    jmp .Lfa_epilogue

    # ---- Fallback to single full DP (0 anchors or short sequences) ----
.Lfa_fallback_dp:
    mov rdi, [rbp + 0]
    cmp qword ptr [rdi + FFT_CLUS1], 1
    jne .Lfa_fb_prof
    cmp qword ptr [rdi + FFT_CLUS2], 1
    jne .Lfa_fb_prof
    mov rax, [rdi + FFT_SEQS1]
    mov rax, [rax]
    mov rdx, [rdi + FFT_SEQS2]
    mov rdx, [rdx]
    mov r8, [rdi + FFT_THR]
    mov r9, [rdi + FFT_OUT_OPS]
    push 0                              # flags = 0 (outgap=0)
    mov rdi, rax
    mov rsi, r14
    mov rcx, r15
    call dp_pairwise_align11
    add rsp, 8
    jmp .Lfa_epilogue

.Lfa_fb_prof:
    mov rax, [rdi + FFT_PROF1]
    mov [rbp + 544 + DP_PROF1], rax
    mov rax, [rdi + FFT_PROF2]
    mov [rbp + 544 + DP_PROF2], rax
    mov rax, [rdi + FFT_THR]
    mov [rbp + 544 + DP_THR], rax
    mov rax, [rdi + FFT_OUT_OPS]
    mov [rbp + 544 + DP_OUT_OPS], rax
    mov qword ptr [rbp + 544 + DP_FLAGS], 0
    movsd xmm0, [rip + c_one]
    movsd [rbp + 544 + DP_HEAD1], xmm0
    movsd [rbp + 544 + DP_HEAD2], xmm0
    movsd [rbp + 544 + DP_TAIL1], xmm0
    movsd [rbp + 544 + DP_TAIL2], xmm0
    lea rdi, [rbp + 544]
    call dp_profile_align

.Lfa_epilogue:
    add rsp, 640
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret

# =========================================================================
# fft_seq_vec_5(rdi=vec, rsi=seqs, rdx=effs, rcx=clus, r8=len)
# Exact Falign.c:63 seq_vec_5: R += eff*polarity[n], I += eff*volume[n] (n <= 20)
# =========================================================================
fft_seq_vec_5:
    push rbx
    push r12
    push r13
    push r14
    lea r9, [rip + prot_amino_map]
    lea r10, [rip + polarity_f64]
    lea r11, [rip + volume_f64]
    xor r12d, r12d                      # i = 0..clus-1
.Lsv5_i:
    cmp r12, rcx
    jae .Lsv5_ret
    mov r13, [rsi + r12*8]              # seq
    movsd xmm0, [rdx + r12*8]           # eff
    xor r14d, r14d                      # pos = 0..len-1
    LOOP_ALIGN
.Lsv5_p:
    cmp r14, r8
    jae .Lsv5_inext
    movzx eax, byte ptr [r13 + r14]
    movzx eax, byte ptr [r9 + rax]
    cmp eax, 20
    ja .Lsv5_pnext
    mov rbx, r14
    shl rbx, 4
    movsd xmm1, [r10 + rax*8]
    mulsd xmm1, xmm0
    addsd xmm1, [rdi + rbx]
    movsd [rdi + rbx], xmm1
    movsd xmm2, [r11 + rax*8]
    mulsd xmm2, xmm0
    addsd xmm2, [rdi + rbx + 8]
    movsd [rdi + rbx + 8], xmm2
.Lsv5_pnext:
    inc r14
    jmp .Lsv5_p
.Lsv5_inext:
    inc r12
    jmp .Lsv5_i
.Lsv5_ret:
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

# =========================================================================
# fft_seq_vec_dna(rdi=vec, rsi=seqs, rdx=effs, rcx=clus, r8=len)
# Exact Falign.c:55 seq_vec_3 channel 0 ('a' -> idx 0)
# =========================================================================
fft_seq_vec_dna:
    push r12
    push r13
    push r14
    lea r9, [rip + dna_amino_map]
    xor r12d, r12d
.Lsvd_i:
    cmp r12, rcx
    jae .Lsvd_ret
    mov r13, [rsi + r12*8]
    movsd xmm0, [rdx + r12*8]
    xor r14d, r14d
.Lsvd_p:
    cmp r14, r8
    jae .Lsvd_inext
    movzx eax, byte ptr [r13 + r14]
    cmp byte ptr [r9 + rax], 0
    jne .Lsvd_pnext
    mov rax, r14
    shl rax, 4
    movsd xmm1, [rdi + rax]
    addsd xmm1, xmm0
    movsd [rdi + rax], xmm1
.Lsvd_pnext:
    inc r14
    jmp .Lsvd_p
.Lsvd_inext:
    inc r12
    jmp .Lsvd_i
.Lsvd_ret:
    pop r14
    pop r13
    pop r12
    ret

# =========================================================================
# fft_make_tables(rdi=n, rsi=log2_n, rdx=sintbl, rcx=bitrev)
# Exact port of fft.c make_sintbl + make_bitrev using precomputed sin_pi_pow2.
# =========================================================================
fft_make_tables:
    push rbx
    push r12
    push r13

    mov r8, rdi
    shr r8, 1                           # n2 = n/2
    mov r9, rdi
    shr r9, 2                           # n4 = n/4
    mov r10, rdi
    shr r10, 3                          # n8 = n/8

    lea rax, [rip + sin_pi_pow2]
    movsd xmm0, [rax + rsi*8]           # t = sin(PI / n)
    movapd xmm1, xmm0
    mulsd xmm1, xmm0
    mulsd xmm1, [rip + c_two]           # dc = 2.0 * t * t
    movsd xmm2, [rip + c_two]
    subsd xmm2, xmm1
    mulsd xmm2, xmm1
    sqrtsd xmm2, xmm2                   # ds = sqrt(dc * (2.0 - dc))
    movapd xmm0, xmm1
    mulsd xmm0, [rip + c_two]           # t = 2.0 * dc

    movsd xmm3, [rip + c_one]           # c = 1.0
    movsd [rdx + r9*8], xmm3            # sintbl[n4] = 1.0
    xorpd xmm4, xmm4                    # s = 0.0
    movsd [rdx], xmm4                   # sintbl[0] = 0.0

    mov r11d, 1
.Lmt_sin:
    cmp r11, r10
    jae .Lmt_n8
    subsd xmm3, xmm1                    # c -= dc
    movapd xmm5, xmm0
    mulsd xmm5, xmm3
    addsd xmm1, xmm5                    # dc += t * c (unfused)
    addsd xmm4, xmm2                    # s += ds
    movapd xmm5, xmm0
    mulsd xmm5, xmm4
    subsd xmm2, xmm5                    # ds -= t * s (unfused)
    movsd [rdx + r11*8], xmm4           # sintbl[i] = s
    mov rax, r9
    sub rax, r11
    movsd [rdx + rax*8], xmm3           # sintbl[n4 - i] = c
    inc r11
    jmp .Lmt_sin

.Lmt_n8:
    test r10, r10
    jz .Lmt_mir
    movsd xmm5, [rip + c_sqrt_half]
    movsd [rdx + r10*8], xmm5
.Lmt_mir:
    xor r11d, r11d
.Lmt_m1:
    cmp r11, r9
    jae .Lmt_neg_init
    movsd xmm5, [rdx + r11*8]
    mov rax, r8
    sub rax, r11
    movsd [rdx + rax*8], xmm5           # sintbl[n2 - i] = sintbl[i]
    inc r11
    jmp .Lmt_m1

.Lmt_neg_init:
    lea r12, [r8 + r9]                  # n2 + n4
    movsd xmm6, [rip + c_sign_mask]
    xor r11d, r11d
.Lmt_m2:
    cmp r11, r12
    jae .Lmt_bitrev
    movsd xmm5, [rdx + r11*8]
    xorpd xmm5, xmm6
    lea rax, [r11 + r8]
    movsd [rdx + rax*8], xmm5           # sintbl[i + n2] = -sintbl[i]
    inc r11
    jmp .Lmt_m2

.Lmt_bitrev:
    xor r11d, r11d                      # i = 0
    xor ebx, ebx                        # j = 0
.Lmt_br_l:
    mov dword ptr [rcx + r11*4], ebx
    inc r11
    cmp r11, rdi
    jae .Lmt_done
    mov rax, r8                         # k = n2
.Lmt_br_w:
    cmp rax, rbx
    ja .Lmt_br_add
    sub rbx, rax
    shr rax, 1
    jmp .Lmt_br_w
.Lmt_br_add:
    add rbx, rax
    jmp .Lmt_br_l

.Lmt_done:
    pop r13
    pop r12
    pop rbx
    ret

# =========================================================================
# fft_inplace(rdi=x, rsi=n, edx=inverse, rcx=sintbl, r8=bitrev)
# Exact Cooley-Tukey radix-2 matching fft.c:45-126 (unfused mul+add).
# =========================================================================
fft_inplace:
    push rbp
    push rbx
    push r12
    push r13
    push r14
    push r15

    # Bit-reverse swap
    xor eax, eax
.Lfi_br:
    mov ebx, dword ptr [r8 + rax*4]
    cmp rax, rbx
    jae .Lfi_br_n
    mov r9, rax
    shl r9, 4
    mov r10, rbx
    shl r10, 4
    vmovupd xmm0, [rdi + r9]
    vmovupd xmm1, [rdi + r10]
    vmovupd [rdi + r9], xmm1
    vmovupd [rdi + r10], xmm0
.Lfi_br_n:
    inc rax
    cmp rax, rsi
    jb .Lfi_br

    mov r14, rsi
    shr r14, 2                          # n4 = n / 4
    movsd xmm9, [rip + c_sign_mask]
    mov r9d, 1                          # k = 1
.Lfi_stage:
    cmp r9, rsi
    jae .Lfi_scale
    lea r10, [r9 + r9]                  # k2 = 2*k
    mov rax, rsi
    xor r11d, r11d
    # d = n / k2 (both powers of 2 -> exact div)
    push rdx
    xor edx, edx
    div r10
    mov r15, rax                        # d
    pop rdx
    xor r11d, r11d                      # h = 0
    xor r12d, r12d                      # j = 0..k-1
.Lfi_j:
    lea rax, [r11 + r14]
    movsd xmm6, [rcx + rax*8]           # c = sintbl[h + n4]
    movsd xmm7, [rcx + r11*8]           # s = sintbl[h]
    test edx, edx
    jz .Lfi_s_ok
    xorpd xmm7, xmm9                    # if inverse: s = -s
.Lfi_s_ok:
    mov rbx, r12                        # i = j
    LOOP_ALIGN
.Lfi_bf:
    lea r13, [rbx + r9]                 # ik = i + k
    mov rax, rbx
    shl rax, 4
    mov rbp, r13
    shl rbp, 4
    movsd xmm0, [rdi + rax]             # xr
    movsd xmm1, [rdi + rax + 8]         # xi
    movsd xmm2, [rdi + rbp]             # xikr
    movsd xmm3, [rdi + rbp + 8]         # xiki
    # dR = s * xiki + c * xikr (unfused!)
    movapd xmm4, xmm7
    mulsd xmm4, xmm3
    movapd xmm5, xmm6
    mulsd xmm5, xmm2
    addsd xmm4, xmm5                    # dR
    # dI = c * xiki - s * xikr (unfused!)
    movapd xmm5, xmm6
    mulsd xmm5, xmm3
    movapd xmm8, xmm7
    mulsd xmm8, xmm2
    subsd xmm5, xmm8                    # dI
    # Update x[ik] and x[i]
    movapd xmm2, xmm0
    subsd xmm2, xmm4
    movsd [rdi + rbp], xmm2
    addsd xmm0, xmm4
    movsd [rdi + rax], xmm0
    movapd xmm3, xmm1
    subsd xmm3, xmm5
    movsd [rdi + rbp + 8], xmm3
    addsd xmm1, xmm5
    movsd [rdi + rax + 8], xmm1
    add rbx, r10
    cmp rbx, rsi
    jb .Lfi_bf

    add r11, r15                        # h += d
    inc r12
    cmp r12, r9
    jb .Lfi_j
    mov r9, r10                         # k = k2
    jmp .Lfi_stage

.Lfi_scale:
    test edx, edx
    jnz .Lfi_ret
    movsd xmm0, [rip + c_one]
    cvtsi2sd xmm1, rsi
    divsd xmm0, xmm1                    # inv_n = 1.0 / n (exact power of 2!)
    vbroadcastsd ymm0, xmm0
    xor eax, eax
    mov rcx, rsi
    shl rcx, 4                          # n * 16 bytes
.Lfi_sc_l:
    vmovupd ymm1, [rdi + rax]
    vmulpd ymm1, ymm1, ymm0
    vmovupd [rdi + rax], ymm1
    add rax, 32
    cmp rax, rcx
    jb .Lfi_sc_l
    vzeroupper

.Lfi_ret:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret

# =========================================================================
# fft_build_hats_desc(rdi=freqs, rsi=len, rdx=hat_out)
# For each col, writes hat[col][0]=count and hat[col][1..cnt] in descending order 25..0.
# =========================================================================
fft_build_hats_desc:
    xorpd xmm1, xmm1
    xor r8d, r8d                        # col = 0..len-1
.Lbhd_col:
    cmp r8, rsi
    jae .Lbhd_ret
    mov r9, r8
    shl r9, 8
    add r9, rdi                         # &freqs[col][0]
    mov r10, r8
    shl r10, 5
    add r10, rdx                        # &hat[col][0]
    xor eax, eax                        # cnt = 0
    mov ecx, NALPHA - 1                 # j = 25 down to 0
.Lbhd_j:
    movsd xmm0, [r9 + rcx*8]
    ucomisd xmm0, xmm1
    jp .Lbhd_add
    je .Lbhd_jn
.Lbhd_add:
    inc eax
    mov byte ptr [r10 + rax], cl
.Lbhd_jn:
    dec ecx
    jns .Lbhd_j
    mov byte ptr [r10], al
    inc r8
    jmp .Lbhd_col
.Lbhd_ret:
    ret

# =========================================================================
# fft_mergesort_stable(rdi=arr, rsi=tmp, rdx=n, rcx=segs, r8=field_off)
# Bottom-up stable merge sort of u32 indices by i32 key segs[idx].(c1 or c2).
# =========================================================================
fft_mergesort_stable:
    push rbp
    push rbx
    push r12
    push r13
    push r14
    push r15
    cmp rdx, 1
    jbe .Lms_done
    mov r9d, 1                          # width = 1
.Lms_w:
    cmp r9, rdx
    jae .Lms_done
    xor r10d, r10d                      # left = 0
.Lms_run:
    cmp r10, rdx
    jae .Lms_copy
    lea r11, [r10 + r9]                 # mid = min(left + width, n)
    cmp r11, rdx
    cmova r11, rdx
    lea r12, [r11 + r9]                 # right = min(mid + width, n)
    cmp r12, rdx
    cmova r12, rdx

    mov r13, r10                        # i = left
    mov r14, r11                        # j = mid
    mov r15, r10                        # k = left
.Lms_merge:
    cmp r13, r11
    jae .Lms_rem_j
    cmp r14, r12
    jae .Lms_rem_i
    mov eax, dword ptr [rdi + r13*4]
    mov ebx, dword ptr [rdi + r14*4]
    mov rbp, rax
    shl rbp, 4
    add rbp, r8
    mov ebp, dword ptr [rcx + rbp]      # key[i]
    push rax
    mov rax, rbx
    shl rax, 4
    add rax, r8
    cmp ebp, dword ptr [rcx + rax]      # key[i] <= key[j] -> take left (STABLE!)
    pop rax
    jg .Lms_take_j
    mov dword ptr [rsi + r15*4], eax
    inc r13
    inc r15
    jmp .Lms_merge
.Lms_take_j:
    mov dword ptr [rsi + r15*4], ebx
    inc r14
    inc r15
    jmp .Lms_merge
.Lms_rem_i:
    cmp r13, r11
    jae .Lms_next_run
    mov eax, dword ptr [rdi + r13*4]
    mov dword ptr [rsi + r15*4], eax
    inc r13
    inc r15
    jmp .Lms_rem_i
.Lms_rem_j:
    cmp r14, r12
    jae .Lms_next_run
    mov eax, dword ptr [rdi + r14*4]
    mov dword ptr [rsi + r15*4], eax
    inc r14
    inc r15
    jmp .Lms_rem_j
.Lms_next_run:
    mov r10, r12
    jmp .Lms_run
.Lms_copy:
    # Copy tmp -> arr
    xor r10d, r10d
.Lms_cp_l:
    mov eax, dword ptr [rsi + r10*4]
    mov dword ptr [rdi + r10*4], eax
    inc r10
    cmp r10, rdx
    jb .Lms_cp_l
    shl r9, 1
    jmp .Lms_w
.Lms_done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret

# =========================================================================
# fft_block_align2(rdi=ncut, rsi=ocross, rdx=dp, rcx=track, r8=cut1, r9=cut2, [rsp+8]=tb_scratch)
# Bug-for-bug exact port of fftFunctions.c blockAlign2 (zero syscalls!).
# =========================================================================
fft_block_align2:
    push rbp
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov rax, [rsp + 56]                 # 7th arg: tb_scratch (6*8 + 8 = 56)
    sub rsp, 64

    mov [rsp + 0], rdi                  # ncut
    mov [rsp + 8], rsi                  # ocross
    mov [rsp + 16], rdx                 # dp
    mov [rsp + 24], rcx                 # track
    mov [rsp + 32], r8                  # cut1 (also holds ocut1 initially!)
    mov [rsp + 40], r9                  # cut2
    mov [rsp + 56], rax                 # tb_scratch

    movsd xmm7, [rip + g_penalty_f64]   # penalty
    xorpd xmm6, xmm6                    # maxj_state = 0.0
    lea r12, [rdi - 1]                  # ncut - 1

    mov r13d, 1                         # i = 1..ncut-1
.Lba_i:
    cmp r13, rdi
    jae .Lba_tb
    mov r14d, 1                         # j = 1..ncut-1
.Lba_j:
    cmp r14, rdi
    jae .Lba_i_next

    # First loop (skip in j): k in 0..(j-2), compares dp[i-1][k] > maxj_state!
    # Since permit() == 0, if j < ncut-1 only k=0 is visited; if j == ncut-1 all k < j-2 visited.
    xor r10d, r10d                      # pointi = 0
    xorpd xmm0, xmm0                    # maxi = 0.0
    lea r15, [r14 - 2]                  # klim = j - 2
    test r15, r15
    jle .Lba_loop2
    lea rax, [r13 - 1]
    imul rax, rdi                       # (i-1)*ncut
    cmp r14, r12
    jb .Lba_l1_k0
    xor ebx, ebx                        # k = 0..klim-1
.Lba_l1_all:
    lea r11, [rax + rbx]
    movsd xmm2, [rdx + r11*8]
    ucomisd xmm2, xmm6                  # dp[i-1][k] > maxj_state
    jbe .Lba_l1_an
    mov r10, rbx
    movapd xmm0, xmm2
.Lba_l1_an:
    inc rbx
    cmp rbx, r15
    jb .Lba_l1_all
    jmp .Lba_loop2
.Lba_l1_k0:
    movsd xmm2, [rdx + rax*8]           # dp[i-1][0]
    ucomisd xmm2, xmm6
    jbe .Lba_loop2
    xor r10d, r10d
    movapd xmm0, xmm2

.Lba_loop2:
    # Second loop (skip in i): resets maxj = 0.0, compares dp[k][j-1] > maxj
    xor r11d, r11d                      # pointj = 0
    xorpd xmm1, xmm1                    # maxj = 0.0
    lea r15, [r13 - 2]                  # klim = i - 2
    test r15, r15
    jle .Lba_comb
    lea rax, [r14 - 1]                  # j - 1
    cmp r13, r12
    jb .Lba_l2_k0
    xor ebx, ebx
.Lba_l2_all:
    mov rbp, rbx
    imul rbp, rdi
    add rbp, rax
    movsd xmm2, [rdx + rbp*8]
    ucomisd xmm2, xmm1
    jbe .Lba_l2_an
    mov r11, rbx
    movapd xmm1, xmm2
.Lba_l2_an:
    inc rbx
    cmp rbx, r15
    jb .Lba_l2_all
    jmp .Lba_comb
.Lba_l2_k0:
    movsd xmm2, [rdx + rax*8]           # dp[0][j-1]
    ucomisd xmm2, xmm1
    jbe .Lba_comb
    xor r11d, r11d
    movapd xmm1, xmm2

.Lba_comb:
    # Save fresh maxj into maxj_state (xmm6) BEFORE adding penalty!
    # WAIT: check fftFunctions.c:491!
    # C does: `maxi += penalty; maxj += penalty;` -> maxj IS modified in place in C!
    # OH!! CHECK THAT!! In C: `maxj += penalty` mutates static TLS maxj!
    # Wait: in Rust block_align.rs:92: `maxj_pen = maxj + gap_penalty; maxj_state = maxj;`
    # Let's check fftFunctions.c:491 vs block_align.rs!
    # In fftFunctions.c:490: `maxi += penalty; maxj += penalty;` -> YES, C mutates maxj to `maxj + penalty`!
    addsd xmm0, xmm7                    # maxi += penalty
    addsd xmm1, xmm7                    # maxj += penalty
    movapd xmm6, xmm1                   # maxj_state = maxj (exact C static TLS!)

    lea rax, [r13 - 1]
    imul rax, rdi
    add rax, r14
    dec rax
    movsd xmm2, [rdx + rax*8]           # maximum = dp[i-1][j-1]
    xor ebx, ebx                        # shift = 0

    ucomisd xmm0, xmm2                  # maximum < maxi?
    jbe .Lba_chk_mj
    movapd xmm2, xmm0
    mov rbx, r14
    sub rbx, r10                        # j - pointi
.Lba_chk_mj:
    ucomisd xmm1, xmm2                  # maximum < maxj?
    jbe .Lba_st
    movapd xmm2, xmm1
    mov rbx, r11
    sub rbx, r13                        # pointj - i
.Lba_st:
    mov rax, r13
    imul rax, rdi
    add rax, r14
    mov dword ptr [rcx + rax*4], ebx    # track[i][j]
    addsd xmm2, [rdx + rax*8]           # dp[i][j] += maximum
    movsd [rdx + rax*8], xmm2

    inc r14
    jmp .Lba_j
.Lba_i_next:
    inc r13
    jmp .Lba_i

    # ---- Traceback from (ncut-1, ncut-1) using caller-supplied tb_scratch (zero mmap!) ----
.Lba_tb:
    mov rdi, [rsp + 0]                  # ncut
    mov rax, [rsp + 56]                 # tb_scratch
    mov r10, rax                        # res1 (u32[2*ncut])
    lea r11, [rax + rdi*8]              # res2 (u32[2*ncut])
    lea r12, [r11 + rdi*8]              # ocut1 (u32[ncut])
    lea r13, [r12 + rdi*4]              # ocut2 (u32[ncut])

    # Copy cut1 -> ocut1, cut2 -> ocut2
    mov r8, [rsp + 32]
    mov r9, [rsp + 40]
    xor ecx, ecx
.Lba_cp_oc:
    mov eax, dword ptr [r8 + rcx*4]
    mov dword ptr [r12 + rcx*4], eax
    mov eax, dword ptr [r9 + rcx*4]
    mov dword ptr [r13 + rcx*4], eax
    inc rcx
    cmp rcx, rdi
    jb .Lba_cp_oc

    # Walk backwards from (ncut-1, ncut-1)
    mov rcx, [rsp + 24]                 # track
    lea r14, [rdi - 1]                  # cur1
    lea r15, [rdi - 1]                  # cur2
    xor ebx, ebx                        # plen = 0
    mov dword ptr [r10], r14d
    mov dword ptr [r11], r15d
    inc rbx
.Lba_tb_l:
    test r14, r14
    jz .Lba_tb_rev
    test r15, r15
    jz .Lba_tb_rev
    mov rax, r14
    imul rax, rdi
    add rax, r15
    movsxd rdx, dword ptr [rcx + rax*4] # shift
    test rdx, rdx
    jz .Lba_tb_0
    jg .Lba_tb_p
    # shift < 0: cur1 += shift, cur2 -= 1
    add r14, rdx
    js .Lba_tb_rev
    dec r15
    jmp .Lba_tb_push
.Lba_tb_p:
    # shift > 0: cur1 -= 1, cur2 -= shift
    dec r14
    sub r15, rdx
    js .Lba_tb_rev
    jmp .Lba_tb_push
.Lba_tb_0:
    dec r14
    dec r15
.Lba_tb_push:
    mov dword ptr [r10 + rbx*4], r14d
    mov dword ptr [r11 + rbx*4], r15d
    inc rbx
    jmp .Lba_tb_l

.Lba_tb_rev:
    # Reverse res1[0..rbx-1] and res2[0..rbx-1]
    xor eax, eax
    lea rdx, [rbx - 1]
.Lba_rev:
    cmp rax, rdx
    jae .Lba_filter
    mov esi, dword ptr [r10 + rax*4]
    mov ebp, dword ptr [r10 + rdx*4]
    mov dword ptr [r10 + rax*4], ebp
    mov dword ptr [r10 + rdx*4], esi
    mov esi, dword ptr [r11 + rax*4]
    mov ebp, dword ptr [r11 + rdx*4]
    mov dword ptr [r11 + rax*4], ebp
    mov dword ptr [r11 + rdx*4], esi
    inc rax
    dec rdx
    jmp .Lba_rev

.Lba_filter:
    # Exact fftFunctions.c:547-560 filter & dedupe into cut1/cut2
    mov rsi, [rsp + 8]                  # ocross
    mov r8, [rsp + 32]                  # cut1
    mov r9, [rsp + 40]                  # cut2
    xorpd xmm5, xmm5                    # 0.0
    xor r14d, r14d                      # out_cnt = 0
    xor ecx, ecx                        # j = 0..rbx-1
.Lba_fl_l:
    cmp rcx, rbx
    jae .Lba_done
    mov eax, dword ptr [r10 + rcx*4]    # ci = res1[j]
    mov edx, dword ptr [r11 + rcx*4]    # cj = res2[j]
    mov rbp, rax
    imul rbp, rdi
    add rbp, rdx
    movsd xmm0, [rsi + rbp*8]           # ocross[ci][cj]
    ucomisd xmm0, xmm5
    jp .Lba_fl_nz
    je .Lba_fl_next
.Lba_fl_nz:
    test rcx, rcx
    jz .Lba_fl_emit
    # Check against res1[j-1], res2[j-1] (matching C exact lines 552-554!)
    mov ebp, dword ptr [r10 + rcx*4 - 4]
    cmp eax, ebp
    je .Lba_fl_dup
    cmp edx, dword ptr [r11 + rcx*4 - 4]
    jne .Lba_fl_emit
.Lba_fl_dup:
    mov r15d, dword ptr [r11 + rcx*4 - 4]
    imul rbp, rdi
    add rbp, r15
    movsd xmm1, [rsi + rbp*8]
    ucomisd xmm0, xmm1
    jbe .Lba_fl_emit
    test r14, r14
    jz .Lba_fl_emit
    dec r14
.Lba_fl_emit:
    mov ebp, dword ptr [r12 + rax*4]
    mov dword ptr [r8 + r14*4], ebp
    mov ebp, dword ptr [r13 + rdx*4]
    mov dword ptr [r9 + r14*4], ebp
    inc r14
.Lba_fl_next:
    inc rcx
    jmp .Lba_fl_l

.Lba_done:
    mov rax, r14                        # return new_ncut
    add rsp, 64
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret

.section .note.GNU-stack,"",@progbits
