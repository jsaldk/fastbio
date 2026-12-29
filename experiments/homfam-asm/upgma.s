# Pure x86-64 ASM Stages 2 & 5: Exact mixed-linkage UPGMA guide tree
# (MAFFT fixed_musclesupg_double_realloc_nobk_halfmtx + counteff_simple_double).
# Extends PR #101 (nearest.s + tree.s) with:
#   - Biased upper-triangle row pointers (d(i,j) = rows[i][j] for i < j)
#   - Parallel cache-friendly two-sweep initialization
#   - Dynamic exact top-16 candidate certificates with lexicographic bound
#   - Parallel merge update + deterministic strict-< reduction
#   - O(N) binary guide tree + O(N*depth) exact sequence_weights()
# ZERO FMA contraction; 100% bit-identical to stock MAFFT 7.526 and tree.s.
.include "defs.inc"

.equ CAND_BOUND_D,  0
.equ CAND_BOUND_ID, 8
.equ CAND_LEN,      12
.equ CAND_IDS,      16
.equ CAND_SIZE,     128

.section .bss
.balign 64
ug_cand:        .skip 8     # Cand[N] (128 bytes each)
ug_init_topd:   .skip 8     # f64[N * 16] (temp during init only)
ug_mindis:      .skip 8     # f64[N]
ug_nearest:     .skip 8     # u32[N]
ug_height:      .skip 8     # f64[N]
ug_active:      .skip 8     # u8[N]
ug_prev:        .skip 8     # u32[N]
ug_next:        .skip 8     # u32[N]
ug_act_arr:     .skip 8     # u32[N]
ug_hist:        .skip 8     # i32[N]
ug_sz:          .skip 8     # u32[N]
ug_stale_all:   .skip 8     # u32[N]
ug_act_len:     .skip 8
ug_n_act:       .skip 8
ug_cur_im:      .skip 8
ug_cur_jm:      .skip 8
ug_cur_nthr:    .skip 8
ug_total_stale: .skip 8
.balign 64
ug_next_chunk:  .skip 64
# Per-thread update reduction outputs (cache-line isolated: 64 bytes per thread)
# [0]=best_im_d (f64), [8]=best_im_idx (u32), [12]=stale_cnt (u32), [16]=stale_off (u64)
.balign 64
ug_thr_out:     .skip 64 * MAX_THREADS

COLD_SECTION
.global upgma_build_tree, upgma_free_tree

# ---- upgma_free_tree() : frees previous guide tree arrays if allocated ----
upgma_free_tree:
    push rbx
    mov rbx, [rip + g_nseq]
    cmp rbx, 2
    jb .Luft_ret
    lea rsi, [rbx - 1]
    shl rsi, 2
    mov rdi, [rip + g_step_im]
    call sys_munmap
    mov rdi, [rip + g_step_jm]
    lea rsi, [rbx - 1]
    shl rsi, 2
    call sys_munmap
    mov rdi, [rip + g_step_c0]
    lea rsi, [rbx - 1]
    shl rsi, 2
    call sys_munmap
    mov rdi, [rip + g_step_c1]
    lea rsi, [rbx - 1]
    shl rsi, 2
    call sys_munmap
    mov rdi, [rip + g_step_sz0]
    lea rsi, [rbx - 1]
    shl rsi, 2
    call sys_munmap
    mov rdi, [rip + g_step_sz1]
    lea rsi, [rbx - 1]
    shl rsi, 2
    call sys_munmap
    mov rdi, [rip + g_step_len0]
    lea rsi, [rbx - 1]
    shl rsi, 3
    call sys_munmap
    mov rdi, [rip + g_step_len1]
    lea rsi, [rbx - 1]
    shl rsi, 3
    call sys_munmap
    mov rdi, [rip + g_parent]
    lea rsi, [rbx + rbx - 1]
    shl rsi, 2
    call sys_munmap
    mov rdi, [rip + g_branch_len]
    lea rsi, [rbx + rbx - 1]
    shl rsi, 3
    call sys_munmap
    mov rdi, [rip + g_weights]
    lea rsi, [rbx * 8]
    call sys_munmap
    mov qword ptr [rip + g_step_im], 0
    mov qword ptr [rip + g_weights], 0
.Luft_ret:
    pop rbx
    ret

# =========================================================================
# upgma_build_tree()
# Consumes g_dist_ptr / g_row_off (mutating distances in place), builds
# exact guide tree (g_step_*, g_parent, g_branch_len) and g_weights.
# =========================================================================
upgma_build_tree:
    push rbp
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp, 32

    mov r12, [rip + g_nseq]     # N
    cmp r12, 1
    jbe .Lug_one

    # Allocate tree outputs (sized for N - 1 steps, 2*N - 1 nodes)
    lea r13, [r12 - 1]          # N - 1
    lea rdi, [r13 * 4]
    call sys_mmap_anon
    mov [rip + g_step_im], rax
    lea rdi, [r13 * 4]
    call sys_mmap_anon
    mov [rip + g_step_jm], rax
    lea rdi, [r13 * 4]
    call sys_mmap_anon
    mov [rip + g_step_c0], rax
    lea rdi, [r13 * 4]
    call sys_mmap_anon
    mov [rip + g_step_c1], rax
    lea rdi, [r13 * 4]
    call sys_mmap_anon
    mov [rip + g_step_sz0], rax
    lea rdi, [r13 * 4]
    call sys_mmap_anon
    mov [rip + g_step_sz1], rax
    lea rdi, [r13 * 8]
    call sys_mmap_anon
    mov [rip + g_step_len0], rax
    lea rdi, [r13 * 8]
    call sys_mmap_anon
    mov [rip + g_step_len1], rax

    lea r14, [r12 + r12 - 1]    # 2N - 1
    lea rdi, [r14 * 4]
    call sys_mmap_anon
    mov [rip + g_parent], rax
    lea rdi, [r14 * 8]
    call sys_mmap_anon
    mov [rip + g_branch_len], rax

    lea rdi, [r12 * 8]
    call sys_mmap_anon
    mov [rip + g_weights], rax

    # Special fast path for N == 2
    cmp r12, 2
    jne .Lug_general
    mov rax, [rip + g_row_off]
    mov rax, [rax]              # rows[0]
    movsd xmm0, [rax + 8]       # d(0, 1)
    mulsd xmm0, [rip + c_half]
    mov rdx, [rip + g_step_im]
    mov dword ptr [rdx], 0
    mov rdx, [rip + g_step_jm]
    mov dword ptr [rdx], 1
    mov rdx, [rip + g_step_c0]
    mov dword ptr [rdx], -1
    mov rdx, [rip + g_step_c1]
    mov dword ptr [rdx], -1
    mov rdx, [rip + g_step_sz0]
    mov dword ptr [rdx], 1
    mov rdx, [rip + g_step_sz1]
    mov dword ptr [rdx], 1
    mov rdx, [rip + g_step_len0]
    movsd [rdx], xmm0
    mov rdx, [rip + g_step_len1]
    movsd [rdx], xmm0
    mov rdx, [rip + g_parent]
    mov dword ptr [rdx], 2
    mov dword ptr [rdx + 4], 2
    mov dword ptr [rdx + 8], -1
    mov rdx, [rip + g_branch_len]
    movsd [rdx], xmm0
    movsd [rdx + 8], xmm0
    call upgma_compute_weights
    jmp .Lug_ret

.Lug_one:
    mov edi, 8
    call sys_mmap_anon
    mov [rip + g_weights], rax
    movsd xmm0, [rip + c_one]
    movsd [rax], xmm0
    jmp .Lug_ret

.Lug_general:
    # Allocate UPGMA working buffers
    mov rdi, r12
    shl rdi, 7                  # N * 128
    call sys_mmap_anon
    mov [rip + ug_cand], rax

    mov rdi, r12
    shl rdi, 7                  # N * 128 (temp init_topd)
    call sys_mmap_anon
    mov [rip + ug_init_topd], rax

    lea rdi, [r12 * 8]
    call sys_mmap_anon
    mov [rip + ug_mindis], rax

    lea rdi, [r12 * 4]
    call sys_mmap_anon
    mov [rip + ug_nearest], rax

    lea rdi, [r12 * 8]
    call sys_mmap_anon
    mov [rip + ug_height], rax

    mov rdi, r12
    call sys_mmap_anon
    mov [rip + ug_active], rax

    lea rdi, [r12 * 4]
    call sys_mmap_anon
    mov [rip + ug_prev], rax

    lea rdi, [r12 * 4]
    call sys_mmap_anon
    mov [rip + ug_next], rax

    lea rdi, [r12 * 4]
    call sys_mmap_anon
    mov [rip + ug_act_arr], rax

    lea rdi, [r12 * 4]
    call sys_mmap_anon
    mov [rip + ug_hist], rax

    lea rdi, [r12 * 4]
    call sys_mmap_anon
    mov [rip + ug_sz], rax

    lea rdi, [r12 * 4]
    call sys_mmap_anon
    mov [rip + ug_stale_all], rax

    # Initialize active[], prev[], next[], act_arr[], hist[], sz[]
    mov r8, [rip + ug_active]
    mov r9, [rip + ug_prev]
    mov r10, [rip + ug_next]
    mov r11, [rip + ug_act_arr]
    mov r14, [rip + ug_hist]
    mov r15, [rip + ug_sz]
    xor ecx, ecx
.Lug_init_meta:
    mov byte ptr [r8 + rcx], 1
    lea eax, [ecx - 1]
    mov dword ptr [r9 + rcx*4], eax
    lea eax, [ecx + 1]
    mov dword ptr [r10 + rcx*4], eax
    mov dword ptr [r11 + rcx*4], ecx
    mov dword ptr [r14 + rcx*4], -1
    mov dword ptr [r15 + rcx*4], 1
    inc rcx
    cmp rcx, r12
    jb .Lug_init_meta

    mov [rip + ug_act_len], r12
    mov [rip + ug_n_act], r12
    lea rax, [r12 - 1]
    mov [rsp + 0], rax          # last_active = N - 1
    mov qword ptr [rsp + 8], 0  # dead_since_compact = 0

    # ---- Parallel Two-Sweep Cache-Friendly Top-16 Initialization ----
    mov qword ptr [rip + ug_next_chunk], 0
    lea rdi, [rip + ug_init_fwd_worker]
    xor esi, esi
    mov rdx, [rip + g_nthreads]
    call pool_run

    mov qword ptr [rip + ug_next_chunk], 0
    lea rdi, [rip + ug_init_bwd_worker]
    xor esi, esi
    mov rdx, [rip + g_nthreads]
    call pool_run

    # Free temp init_topd immediately
    mov rdi, [rip + ug_init_topd]
    mov rsi, r12
    shl rsi, 7
    call sys_munmap
    mov qword ptr [rip + ug_init_topd], 0

    # ---- Main N-1 Merge Loop ----
    xor ebp, ebp                # step k = 0
.Lug_merge:
    # 1. Find active i != last_active with minimum mindisfrom[i] (strict <, ascending)
    mov r8, [rip + ug_act_arr]
    mov r9, [rip + ug_active]
    mov r10, [rip + ug_mindis]
    mov r11, [rip + ug_act_len]
    mov rdi, [rsp + 0]          # last_active
    movsd xmm0, [rip + c_max_f64]
    xor r13d, r13d              # im = 0
    xor ecx, ecx
    LOOP_ALIGN
.Lug_choose:
    cmp rcx, r11
    jae .Lug_chosen
    mov eax, dword ptr [r8 + rcx*4]
    cmp byte ptr [r9 + rax], 0
    je .Lug_ch_next
    cmp rax, rdi
    je .Lug_ch_next
    movsd xmm1, [r10 + rax*8]
    ucomisd xmm0, xmm1
    jbe .Lug_ch_next
    movapd xmm0, xmm1
    mov r13, rax
.Lug_ch_next:
    inc rcx
    jmp .Lug_choose

.Lug_chosen:
    mov rax, [rip + ug_nearest]
    mov r14d, dword ptr [rax + r13*4]   # jm = nearest[im]
    # Ensure im < jm
    cmp r13, r14
    jb .Lug_ordered
    xchg r13, r14
.Lug_ordered:
    # Branch lengths
    mulsd xmm0, [rip + c_half]          # node_height = minscore * 0.5
    mov rax, [rip + ug_height]
    movapd xmm1, xmm0
    movapd xmm2, xmm0
    subsd xmm1, [rax + r13*8]           # left_len
    subsd xmm2, [rax + r14*8]           # right_len
    movsd [rax + r13*8], xmm0           # height[im] = node_height

    # Record step k
    mov rax, [rip + g_step_im]
    mov dword ptr [rax + rbp*4], r13d
    mov rax, [rip + g_step_jm]
    mov dword ptr [rax + rbp*4], r14d
    mov rax, [rip + g_step_len0]
    movsd [rax + rbp*8], xmm1
    mov rax, [rip + g_step_len1]
    movsd [rax + rbp*8], xmm2

    mov r8, [rip + ug_hist]
    mov r9, [rip + ug_sz]
    movsxd rcx, dword ptr [r8 + r13*4]  # c0
    movsxd rdx, dword ptr [r8 + r14*4]  # c1
    mov rax, [rip + g_step_c0]
    mov dword ptr [rax + rbp*4], ecx
    mov rax, [rip + g_step_c1]
    mov dword ptr [rax + rbp*4], edx
    mov esi, dword ptr [r9 + r13*4]     # sz0
    mov edi, dword ptr [r9 + r14*4]     # sz1
    mov rax, [rip + g_step_sz0]
    mov dword ptr [rax + rbp*4], esi
    mov rax, [rip + g_step_sz1]
    mov dword ptr [rax + rbp*4], edi
    add esi, edi
    mov dword ptr [r9 + r13*4], esi     # sz[im] += sz[jm]
    mov dword ptr [r8 + r13*4], ebp     # hist[im] = k

    # Binary tree parent links (leaves 0..N-1, internals N..2N-2)
    lea r10, [r12 + rbp]                # parent_node = N + k
    mov r11, [rip + g_parent]
    mov r15, [rip + g_branch_len]
    # left child node id
    mov rax, r13
    test rcx, rcx
    js .Lug_l_leaf
    lea rax, [r12 + rcx]
.Lug_l_leaf:
    mov dword ptr [r11 + rax*4], r10d
    movsd [r15 + rax*8], xmm1
    # right child node id
    mov rax, r14
    test rdx, rdx
    js .Lug_r_leaf
    lea rax, [r12 + rdx]
.Lug_r_leaf:
    mov dword ptr [r11 + rax*4], r10d
    movsd [r15 + rax*8], xmm2

    # Done after step N-2?
    lea rax, [r12 - 2]
    cmp rbp, rax
    jae .Lug_tree_done

    # Remove jm from active set & linked list BEFORE update/revalidation
    mov rax, [rip + ug_active]
    mov byte ptr [rax + r14], 0
    mov r8, [rip + ug_prev]
    mov r9, [rip + ug_next]
    mov ecx, dword ptr [r8 + r14*4]     # prev[jm]
    mov edx, dword ptr [r9 + r14*4]     # next[jm]
    cmp ecx, -1
    je .Lug_no_prev
    mov dword ptr [r9 + rcx*4], edx
.Lug_no_prev:
    cmp rdx, r12
    jae .Lug_no_next
    mov dword ptr [r8 + rdx*4], ecx
.Lug_no_next:
    cmp r14, [rsp + 0]                  # jm == last_active?
    jne .Lug_keep_last
    mov [rsp + 0], rcx
.Lug_keep_last:
    dec qword ptr [rip + ug_n_act]
    inc qword ptr [rsp + 8]

    # Lazy compaction of act_arr when dead >= n_act / 4 and n_act >= 64
    mov rax, [rip + ug_n_act]
    cmp rax, 64
    jb .Lug_no_compact
    shr rax, 2
    cmp [rsp + 8], rax
    jb .Lug_no_compact
    mov r8, [rip + ug_act_arr]
    mov r9, [rip + ug_active]
    mov r10, [rip + ug_act_len]
    xor ecx, ecx
    xor edx, edx
.Lug_comp_loop:
    cmp rcx, r10
    jae .Lug_comp_done
    mov eax, dword ptr [r8 + rcx*4]
    cmp byte ptr [r9 + rax], 0
    je .Lug_comp_skip
    mov dword ptr [r8 + rdx*4], eax
    inc rdx
.Lug_comp_skip:
    inc rcx
    jmp .Lug_comp_loop
.Lug_comp_done:
    mov [rip + ug_act_len], rdx
    mov qword ptr [rsp + 8], 0
.Lug_no_compact:

    # Invalidate cand[im]
    mov rax, r13
    shl rax, 7
    add rax, [rip + ug_cand]
    mov dword ptr [rax + CAND_LEN], 0

    mov [rip + ug_cur_im], r13
    mov [rip + ug_cur_jm], r14

    # Choose thread count for update: 1 if n_act < 1024 else min(g_nthreads, isqrt(n_act / 64))
    mov rax, [rip + g_nthreads]
    cmp rax, 1
    jbe .Lug_upd_serial
    mov rcx, [rip + ug_n_act]
    cmp rcx, 1024
    jb .Lug_upd_serial
    # Integer approx sqrt(n_act / 64):
    shr rcx, 6
    cvtsi2sd xmm0, rcx
    sqrtsd xmm0, xmm0
    cvttsd2si rcx, xmm0
    cmp rcx, 2
    jb .Lug_upd_serial
    cmp rcx, rax
    cmova rcx, rax
    mov [rip + ug_cur_nthr], rcx

    # Parallel update pass
    lea rdi, [rip + ug_update_worker]
    xor esi, esi
    mov rdx, rcx
    call pool_run

    # Combine best_im across threads 0..nthr-1 in ascending index order (strict <)
    mov rcx, [rip + ug_cur_nthr]
    lea r8, [rip + ug_thr_out]
    movsd xmm0, [rip + c_absent_999_9]
    xor r9d, r9d                        # best_im_idx
    xor edx, edx                        # tid = 0
    xor r10d, r10d                      # total_stale = 0
    mov r11, [rip + ug_stale_all]
.Lug_comb:
    cmp rdx, rcx
    jae .Lug_comb_done
    mov rax, rdx
    shl rax, 6
    movsd xmm1, [r8 + rax]
    ucomisd xmm0, xmm1
    jbe .Lug_comb_stale
    movapd xmm0, xmm1
    mov r9d, dword ptr [r8 + rax + 8]
.Lug_comb_stale:
    # Compact thread's stale slice from ug_stale_all[off .. off+cnt) down to r10
    mov esi, dword ptr [r8 + rax + 12]  # cnt
    test esi, esi
    jz .Lug_comb_next
    mov rdi, [r8 + rax + 16]            # off
    cmp rdi, r10
    je .Lug_comb_adv
    xor ebx, ebx
.Lug_comb_cp:
    mov eax, dword ptr [r11 + rdi*4]
    mov dword ptr [r11 + r10*4], eax
    inc rdi
    inc r10
    inc ebx
    cmp ebx, esi
    jb .Lug_comb_cp
    jmp .Lug_comb_next
.Lug_comb_adv:
    add r10, rsi
.Lug_comb_next:
    inc rdx
    jmp .Lug_comb
.Lug_comb_done:
    mov rax, [rip + ug_mindis]
    movsd [rax + r13*8], xmm0
    mov rax, [rip + ug_nearest]
    mov dword ptr [rax + r13*4], r9d
    mov [rip + ug_total_stale], r10
    jmp .Lug_reval

.Lug_upd_serial:
    mov qword ptr [rip + ug_cur_nthr], 1
    xor edi, edi
    xor esi, esi
    call ug_update_worker
    lea r8, [rip + ug_thr_out]
    movsd xmm0, [r8]
    mov r9d, dword ptr [r8 + 8]
    mov eax, dword ptr [r8 + 12]
    mov [rip + ug_total_stale], rax
    mov rax, [rip + ug_mindis]
    movsd [rax + r13*8], xmm0
    mov rax, [rip + ug_nearest]
    mov dword ptr [rax + r13*4], r9d

.Lug_reval:
    mov rax, [rip + ug_total_stale]
    test rax, rax
    jz .Lug_next_step
    cmp rax, 8
    jb .Lug_reval_serial
    mov rcx, [rip + g_nthreads]
    cmp rcx, 1
    jbe .Lug_reval_serial
    mov qword ptr [rip + ug_next_chunk], 0
    lea rdi, [rip + ug_reval_worker]
    xor esi, esi
    cmp rcx, rax
    cmova rcx, rax
    mov rdx, rcx
    call pool_run
    jmp .Lug_next_step

.Lug_reval_serial:
    mov r14, [rip + ug_stale_all]
    mov r15, [rip + ug_total_stale]
    xor ebx, ebx
.Lug_rv_s_loop:
    cmp rbx, r15
    jae .Lug_next_step
    mov edi, dword ptr [r14 + rbx*4]
    call ug_rescan_one
    inc rbx
    jmp .Lug_rv_s_loop

.Lug_next_step:
    inc rbp
    jmp .Lug_merge

.Lug_tree_done:
    # Mark root parent = -1
    mov rax, [rip + g_parent]
    lea rcx, [r12 + r12 - 2]
    mov dword ptr [rax + rcx*4], -1

    # Free UPGMA working buffers
    mov rdi, [rip + ug_cand]
    mov rsi, r12
    shl rsi, 7
    call sys_munmap
    mov rdi, [rip + ug_mindis]
    lea rsi, [r12 * 8]
    call sys_munmap
    mov rdi, [rip + ug_nearest]
    lea rsi, [r12 * 4]
    call sys_munmap
    mov rdi, [rip + ug_height]
    lea rsi, [r12 * 8]
    call sys_munmap
    mov rdi, [rip + ug_active]
    mov rsi, r12
    call sys_munmap
    mov rdi, [rip + ug_prev]
    lea rsi, [r12 * 4]
    call sys_munmap
    mov rdi, [rip + ug_next]
    lea rsi, [r12 * 4]
    call sys_munmap
    mov rdi, [rip + ug_act_arr]
    lea rsi, [r12 * 4]
    call sys_munmap
    mov rdi, [rip + ug_hist]
    lea rsi, [r12 * 4]
    call sys_munmap
    mov rdi, [rip + ug_sz]
    lea rsi, [r12 * 4]
    call sys_munmap
    mov rdi, [rip + ug_stale_all]
    lea rsi, [r12 * 4]
    call sys_munmap

    # Compute exact sequence weights from binary tree
    call upgma_compute_weights

.Lug_ret:
    add rsp, 32
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret

# =========================================================================
# ug_init_fwd_worker(rdi=tid) : Sweep 1 (row-major sequential forward top-16)
# =========================================================================
HOT_SECTION
ug_init_fwd_worker:
    push rbp
    push rbx
    push r12
    push r13
    push r14
    push r15

    mov r12, [rip + g_nseq]
    mov r13, [rip + g_row_off]
    mov r14, [rip + ug_cand]
    mov r15, [rip + ug_init_topd]
    movsd xmm5, [rip + c_max_f64]

.Lif_claim:
    mov rax, 32
    lock xadd qword ptr [rip + ug_next_chunk], rax
    cmp rax, r12
    jae .Lif_done
    mov rbx, rax                        # i
    lea rbp, [rax + 32]
    cmp rbp, r12
    cmova rbp, r12                      # i_end

.Lif_row:
    cmp rbx, rbp
    jae .Lif_claim
    mov rsi, rbx
    shl rsi, 7
    lea rdi, [r14 + rsi]                # cand[i]
    lea rsi, [r15 + rsi]                # topd[i]

    # Init cand[i] & topd[i]
    movsd [rdi + CAND_BOUND_D], xmm5
    mov dword ptr [rdi + CAND_BOUND_ID], 0
    mov dword ptr [rdi + CAND_LEN], 0
    xor ecx, ecx
.Lif_fill:
    movsd [rsi + rcx*8], xmm5
    mov dword ptr [rdi + CAND_IDS + rcx*4], 0
    inc ecx
    cmp ecx, UPGMA_K
    jb .Lif_fill

    lea r8, [rbx + 1]                   # j = i + 1
    cmp r8, r12
    jae .Lif_next_row
    mov r9, [r13 + rbx*8]               # rows[i]
    movapd xmm2, xmm5                   # bound_d
    xor r10d, r10d                      # bound_id
    xor r11d, r11d                      # len
    LOOP_ALIGN
.Lif_col:
    movsd xmm1, [r9 + r8*8]
    ucomisd xmm2, xmm1
    jbe .Lif_col_next
    # d < bound_d
    ucomisd xmm1, [rsi + (UPGMA_K - 1)*8]
    jae .Lif_set_bound
    # Shift into top-16
    movsd xmm2, [rsi + (UPGMA_K - 1)*8]
    mov r10d, dword ptr [rdi + CAND_IDS + (UPGMA_K - 1)*4]
    mov ecx, UPGMA_K - 1
.Lif_shift:
    test ecx, ecx
    jz .Lif_ins
    movsd xmm3, [rsi + rcx*8 - 8]
    ucomisd xmm3, xmm1
    jbe .Lif_ins
    movsd [rsi + rcx*8], xmm3
    mov eax, dword ptr [rdi + CAND_IDS + rcx*4 - 4]
    mov dword ptr [rdi + CAND_IDS + rcx*4], eax
    dec ecx
    jmp .Lif_shift
.Lif_ins:
    movsd [rsi + rcx*8], xmm1
    mov dword ptr [rdi + CAND_IDS + rcx*4], r8d
    inc r11d
    cmp r11d, UPGMA_K
    jbe .Lif_col_next
    mov r11d, UPGMA_K
    jmp .Lif_col_next
.Lif_set_bound:
    movapd xmm2, xmm1
    mov r10d, r8d
.Lif_col_next:
    inc r8
    cmp r8, r12
    jb .Lif_col

    movsd [rdi + CAND_BOUND_D], xmm2
    mov dword ptr [rdi + CAND_BOUND_ID], r10d
    mov dword ptr [rdi + CAND_LEN], r11d

.Lif_next_row:
    inc rbx
    jmp .Lif_row

.Lif_done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret

# =========================================================================
# ug_init_bwd_worker(rdi=tid) : Sweep 2 (column-tiled sequential backward top-16)
# =========================================================================
ug_init_bwd_worker:
    push rbp
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp, 16

    mov r12, [rip + g_nseq]
    mov r13, [rip + g_row_off]
    mov r14, [rip + ug_cand]
    mov r15, [rip + ug_init_topd]

.Lib_claim:
    mov rax, 128
    lock xadd qword ptr [rip + ug_next_chunk], rax
    cmp rax, r12
    jae .Lib_done
    mov [rsp + 0], rax                  # c0
    lea rbp, [rax + 128]
    cmp rbp, r12
    cmova rbp, r12                      # c1 = min(c0 + 128, N)
    mov [rsp + 8], rbp

    # Walk rows r = 0 .. c1 - 2 sequentially across columns max(c0, r+1) .. c1-1
    xor ebx, ebx                        # r = 0
    lea r8, [rbp - 1]                   # r_limit = c1 - 1
.Lib_row:
    cmp rbx, r8
    jae .Lib_finalize_tile
    mov r9, [r13 + rbx*8]               # rows[r]
    lea r10, [rbx + 1]
    mov rax, [rsp + 0]                  # c0
    cmp r10, rax
    cmovb r10, rax                      # c = max(c0, r+1)
    LOOP_ALIGN
.Lib_col:
    cmp r10, rbp
    jae .Lib_next_row
    movsd xmm1, [r9 + r10*8]            # d(r, c)
    mov r11, r10
    shl r11, 7
    lea rdi, [r14 + r11]                # cand[c]
    ucomisd xmm1, [rdi + CAND_BOUND_D]
    jae .Lib_col_next
    # d < cand[c].bound_d (ordered strict less; jp handled? wait: ucomisd sets CF=1,PF=1 on NaN!)
    jp .Lib_col_next
    lea rsi, [r15 + r11]                # topd[c]
    ucomisd xmm1, [rsi + (UPGMA_K - 1)*8]
    jae .Lib_set_bound
    # Shift into top-16
    movsd xmm2, [rsi + (UPGMA_K - 1)*8]
    mov eax, dword ptr [rdi + CAND_IDS + (UPGMA_K - 1)*4]
    movsd [rdi + CAND_BOUND_D], xmm2
    mov dword ptr [rdi + CAND_BOUND_ID], eax
    mov ecx, UPGMA_K - 1
.Lib_shift:
    test ecx, ecx
    jz .Lib_ins
    movsd xmm3, [rsi + rcx*8 - 8]
    ucomisd xmm3, xmm1
    jbe .Lib_ins
    movsd [rsi + rcx*8], xmm3
    mov eax, dword ptr [rdi + CAND_IDS + rcx*4 - 4]
    mov dword ptr [rdi + CAND_IDS + rcx*4], eax
    dec ecx
    jmp .Lib_shift
.Lib_ins:
    movsd [rsi + rcx*8], xmm1
    mov dword ptr [rdi + CAND_IDS + rcx*4], ebx
    mov eax, dword ptr [rdi + CAND_LEN]
    inc eax
    cmp eax, UPGMA_K
    jbe .Lib_save_len
    mov eax, UPGMA_K
.Lib_save_len:
    mov dword ptr [rdi + CAND_LEN], eax
    jmp .Lib_col_next
.Lib_set_bound:
    movsd [rdi + CAND_BOUND_D], xmm1
    mov dword ptr [rdi + CAND_BOUND_ID], ebx
.Lib_col_next:
    inc r10
    jmp .Lib_col
.Lib_next_row:
    inc rbx
    jmp .Lib_row

.Lib_finalize_tile:
    mov r10, [rsp + 0]                  # c0
    mov r8, [rip + ug_mindis]
    mov r9, [rip + ug_nearest]
.Lib_fin_c:
    cmp r10, rbp
    jae .Lib_claim
    mov r11, r10
    shl r11, 7
    movsd xmm0, [r15 + r11]             # topd[c][0]
    mov eax, dword ptr [r14 + r11 + CAND_IDS]
    movsd [r8 + r10*8], xmm0
    mov dword ptr [r9 + r10*4], eax
    inc r10
    jmp .Lib_fin_c

.Lib_done:
    add rsp, 16
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret

# =========================================================================
# ug_update_worker(rdi=tid) : parallel distance update + top-16 maintenance
# =========================================================================
ug_update_worker:
    push rbp
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp, 64

    mov [rsp + 0], rdi                  # tid
    mov rax, [rip + ug_act_len]
    mov rcx, [rip + ug_cur_nthr]
    # Slice: start = (tid * act_len) / nthr, end = ((tid + 1) * act_len) / nthr
    mov rdx, rdi
    imul rdx, rax
    mov rax, rdx
    xor edx, edx
    div rcx
    mov rbx, rax                        # p = start
    mov [rsp + 8], rax                  # save start (also stale_off in ug_stale_all!)
    mov rax, [rsp + 0]
    inc rax
    imul rax, [rip + ug_act_len]
    xor edx, edx
    div rcx
    mov [rsp + 16], rax                 # p_end

    mov r12, [rip + g_nseq]
    mov r13, [rip + ug_cur_im]
    mov r14, [rip + ug_cur_jm]
    mov r15, [rip + g_row_off]

    mov rax, [r15 + r13*8]
    mov [rsp + 24], rax                 # rows[im]
    mov rax, [r15 + r14*8]
    mov [rsp + 32], rax                 # rows[jm]

    movsd xmm8, [rip + c_sueff1]        # 0.9
    movsd xmm9, [rip + c_sueff05]       # 0.05
    movsd xmm10, [rip + c_absent_999_9] # best_im_d
    xor ebp, ebp                        # best_im_idx = 0
    mov qword ptr [rsp + 40], 0         # local stale_cnt = 0

    mov r8, [rip + ug_act_arr]
    mov r9, [rip + ug_active]
    mov r10, [rip + ug_mindis]
    mov r11, [rip + ug_nearest]

    LOOP_ALIGN
.Luw_loop:
    cmp rbx, [rsp + 16]
    jae .Luw_done
    mov eax, dword ptr [r8 + rbx*4]     # i = act_arr[p]
    cmp byte ptr [r9 + rax], 0
    je .Luw_next
    cmp rax, r13                        # i == im?
    je .Luw_next

    # Software prefetch 8 active entries ahead (only for valid i < im / i < jm triangle accesses!)
    lea rcx, [rbx + 8]
    cmp rcx, [rsp + 16]
    jae .Luw_nopf
    mov ecx, dword ptr [r8 + rcx*4]
    cmp rcx, r13
    jae .Luw_pf2
    mov rdx, [r15 + rcx*8]
    prefetcht0 [rdx + r13*8]
    prefetcht0 [rdx + r14*8]
    jmp .Luw_nopf
.Luw_pf2:
    cmp rcx, r14
    jae .Luw_nopf
    mov rdx, [r15 + rcx*8]
    prefetcht0 [rdx + r14*8]
.Luw_nopf:
    # Load d1 = d(i, im) and d2 = d(i, jm)
    mov rdx, [r15 + rax*8]              # rows[i]
    mov rcx, [rsp + 24]                 # rows[im]
    lea rsi, [rcx + rax*8]              # &rows[im][i] (if im < i)
    lea rdi, [rdx + r13*8]              # &rows[i][im] (if i < im)
    cmp rax, r13
    cmovb rsi, rdi                      # rsi = &d(i, im)
    mov rcx, [rsp + 32]                 # rows[jm]
    lea rdi, [rcx + rax*8]              # &rows[jm][i] (if jm < i)
    lea rdx, [rdx + r14*8]              # &rows[i][jm] (if i < jm)
    cmp rax, r14
    cmovb rdi, rdx                      # rdi = &d(i, jm)

    movsd xmm0, [rsi]                   # d1
    movsd xmm1, [rdi]                   # d2
    movapd xmm2, xmm0
    addsd xmm2, xmm1
    mulsd xmm2, xmm9                    # (d1 + d2) * 0.05
    minsd xmm0, xmm1
    mulsd xmm0, xmm8                    # min(d1, d2) * 0.9
    addsd xmm0, xmm2                    # new_d (EXACT unfused order!)
    movsd [rsi], xmm0

    # Update best_im
    ucomisd xmm10, xmm0
    jbe .Luw_cand
    movapd xmm10, xmm0
    mov ebp, eax

.Luw_cand:
    # Dynamic top-16 certificate update: cand[i].changed(i, im, jm, new_d)
    mov rdx, rax
    shl rdx, 7
    add rdx, [rip + ug_cand]
    mov ecx, dword ptr [rdx + CAND_LEN]
    test ecx, ecx
    jz .Luw_mindis
    # Check if (new_d, im) precedes (bound_d, bound_id) at pos = i (rax)
    movsd xmm3, [rdx + CAND_BOUND_D]
    ucomisd xmm3, xmm0
    ja .Luw_c_prec                      # bound_d > new_d -> precedes!
    jb .Luw_mindis
    jp .Luw_mindis
    # Tie: check new_d < MAX_F64 and rank(im, i) < rank(bound_id, i)
    ucomisd xmm0, [rip + c_max_f64]
    jae .Luw_mindis
    mov esi, dword ptr [rdx + CAND_BOUND_ID]
    mov rdi, r13
    lea r8, [r13 + r12]
    cmp r13, rax
    cmovb rdi, r8
    lea r8, [rsi + r12]
    cmp rsi, rax
    cmovb rsi, r8
    mov r8, [rip + ug_act_arr]          # restore r8!
    cmp rdi, rsi
    jae .Luw_mindis

.Luw_c_prec:
    # Check if im is already listed in cand[i].ids[0..len-1]
    xor esi, esi
.Luw_c_find:
    cmp dword ptr [rdx + CAND_IDS + rsi*4], r13d
    je .Luw_mindis
    inc esi
    cmp esi, ecx
    jb .Luw_c_find
    # Not listed: append if len < 16
    cmp ecx, UPGMA_K
    jae .Luw_c_full
    mov dword ptr [rdx + CAND_IDS + rcx*4], r13d
    inc ecx
    mov dword ptr [rdx + CAND_LEN], ecx
    jmp .Luw_mindis
.Luw_c_full:
    # Find dead slot (!active[id], which includes jm!)
    xor esi, esi
.Luw_c_dead:
    mov edi, dword ptr [rdx + CAND_IDS + rsi*4]
    cmp byte ptr [r9 + rdi], 0
    je .Luw_c_reuse
    inc esi
    cmp esi, UPGMA_K
    jb .Luw_c_dead
    # No free slot: tighten bound to (new_d, im)
    movsd [rdx + CAND_BOUND_D], xmm0
    mov dword ptr [rdx + CAND_BOUND_ID], r13d
    jmp .Luw_mindis
.Luw_c_reuse:
    mov dword ptr [rdx + CAND_IDS + rsi*4], r13d

.Luw_mindis:
    # Update mindisfrom[i], nearest[i], detect stale
    movsd xmm1, [r10 + rax*8]
    ucomisd xmm1, xmm0
    ja .Luw_improve
    cmp dword ptr [r11 + rax*4], r14d
    jne .Luw_chk_stale
    mov dword ptr [r11 + rax*4], r13d
.Luw_chk_stale:
    cmp dword ptr [r11 + rax*4], r13d
    jne .Luw_next
    ucomisd xmm0, xmm1
    jbe .Luw_next
    # Record stale index i in ug_stale_all[start + stale_cnt]
    mov rcx, [rsp + 40]
    mov rdx, [rsp + 8]
    add rdx, rcx
    mov rsi, [rip + ug_stale_all]
    mov dword ptr [rsi + rdx*4], eax
    inc rcx
    mov [rsp + 40], rcx
    jmp .Luw_next

.Luw_improve:
    movsd [r10 + rax*8], xmm0
    mov dword ptr [r11 + rax*4], r13d

.Luw_next:
    inc rbx
    jmp .Luw_loop

.Luw_done:
    mov rax, [rsp + 0]                  # tid
    shl rax, 6
    lea rdx, [rip + ug_thr_out]
    movsd [rdx + rax], xmm10            # best_im_d
    mov dword ptr [rdx + rax + 8], ebp  # best_im_idx
    mov rcx, [rsp + 40]
    mov dword ptr [rdx + rax + 12], ecx # stale_cnt
    mov rcx, [rsp + 8]
    mov [rdx + rax + 16], rcx           # stale_off

    add rsp, 64
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret

# =========================================================================
# ug_reval_worker(rdi=tid) : parallel revalidation of stale nodes
# =========================================================================
ug_reval_worker:
    push rbx
    push r12
    push r13
    mov r12, [rip + ug_stale_all]
    mov r13, [rip + ug_total_stale]
.Lrw_claim:
    mov rax, 1
    lock xadd qword ptr [rip + ug_next_chunk], rax
    cmp rax, r13
    jae .Lrw_done
    mov edi, dword ptr [r12 + rax*4]
    call ug_rescan_one
    jmp .Lrw_claim
.Lrw_done:
    pop r13
    pop r12
    pop rbx
    ret

# =========================================================================
# ug_rescan_one(edi=pos) : certified top-16 check -> full exact rescan fallback
# =========================================================================
ug_rescan_one:
    push rbp
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp, 160                        # [rsp..rsp+127] = local top_d[16]

    mov r13d, edi                       # pos (u64 zero-extended)
    mov r12, [rip + g_nseq]
    mov r14, [rip + g_row_off]
    mov r15, [rip + ug_active]
    mov rbx, r13
    shl rbx, 7
    add rbx, [rip + ug_cand]            # cand[pos]
    mov rbp, [r14 + r13*8]              # rows[pos]

    # 1. Try certified fast path over cand[pos].ids[0..len-1]
    mov ecx, dword ptr [rbx + CAND_LEN]
    test ecx, ecx
    jz .Lro_full
    movsd xmm0, [rip + c_max_f64]       # best_d
    xor r8d, r8d                        # best_id
    xor esi, esi                        # k = 0
.Lro_cert:
    mov eax, dword ptr [rbx + CAND_IDS + rsi*4]
    cmp byte ptr [r15 + rax], 0
    je .Lro_cnext
    # d = get_half(pos, id)
    mov rdx, [r14 + rax*8]
    lea rdi, [rbp + rax*8]              # rows[pos][id] if pos < id
    lea rdx, [rdx + r13*8]              # rows[id][pos] if id < pos
    cmp r13, rax
    cmova rdi, rdx
    movsd xmm1, [rdi]
    # Check if (xmm1, eax) precedes (xmm0, r8d) at pos = r13
    ucomisd xmm0, xmm1
    ja .Lro_cwin
    jb .Lro_cnext
    jp .Lro_cnext
    ucomisd xmm1, [rip + c_max_f64]
    jae .Lro_cnext
    mov r9, rax
    lea r10, [rax + r12]
    cmp rax, r13
    cmovb r9, r10
    mov r10, r8
    lea r11, [r8 + r12]
    cmp r8, r13
    cmovb r10, r11
    cmp r9, r10
    jae .Lro_cnext
.Lro_cwin:
    movapd xmm0, xmm1
    mov r8d, eax
.Lro_cnext:
    inc esi
    cmp esi, ecx
    jb .Lro_cert

    # Is (best_d, best_id) strictly before (bound_d, bound_id)?
    movsd xmm2, [rbx + CAND_BOUND_D]
    ucomisd xmm2, xmm0
    ja .Lro_hit
    jb .Lro_full
    jp .Lro_full
    ucomisd xmm0, [rip + c_max_f64]
    jae .Lro_full
    mov eax, dword ptr [rbx + CAND_BOUND_ID]
    mov r9, r8
    lea r10, [r8 + r12]
    cmp r8, r13
    cmovb r9, r10
    mov r10, rax
    lea r11, [rax + r12]
    cmp rax, r13
    cmovb r10, r11
    cmp r9, r10
    jae .Lro_full

.Lro_hit:
    mov rax, [rip + ug_mindis]
    movsd [rax + r13*8], xmm0
    mov rax, [rip + ug_nearest]
    mov dword ptr [rax + r13*4], r8d
    jmp .Lro_ret

    # 2. Full exact rescan: forward (j > pos) then backward (j < pos), rebuilding top-16 + bound
.Lro_full:
    movsd xmm5, [rip + c_max_f64]
    xor ecx, ecx
.Lro_init_top:
    movsd [rsp + rcx*8], xmm5
    mov dword ptr [rbx + CAND_IDS + rcx*4], 0
    inc ecx
    cmp ecx, UPGMA_K
    jb .Lro_init_top

    movapd xmm2, xmm5                   # bound_d
    xor r10d, r10d                      # bound_id
    xor r11d, r11d                      # len = 0

    # Forward: walk linked list from next[pos] to N-1 (strictly active, j > pos!)
    mov rsi, [rip + ug_next]
    mov r8d, dword ptr [rsi + r13*4]    # j = next[pos]
    LOOP_ALIGN
.Lro_fwd:
    cmp r8, r12
    jae .Lro_bwd_start
    movsd xmm1, [rbp + r8*8]
    ucomisd xmm2, xmm1
    jbe .Lro_fwd_next
    ucomisd xmm1, [rsp + (UPGMA_K - 1)*8]
    jae .Lro_fwd_bnd
    movsd xmm2, [rsp + (UPGMA_K - 1)*8]
    mov r10d, dword ptr [rbx + CAND_IDS + (UPGMA_K - 1)*4]
    mov ecx, UPGMA_K - 1
.Lro_fsh:
    test ecx, ecx
    jz .Lro_fins
    movsd xmm3, [rsp + rcx*8 - 8]
    ucomisd xmm3, xmm1
    jbe .Lro_fins
    movsd [rsp + rcx*8], xmm3
    mov eax, dword ptr [rbx + CAND_IDS + rcx*4 - 4]
    mov dword ptr [rbx + CAND_IDS + rcx*4], eax
    dec ecx
    jmp .Lro_fsh
.Lro_fins:
    movsd [rsp + rcx*8], xmm1
    mov dword ptr [rbx + CAND_IDS + rcx*4], r8d
    inc r11d
    cmp r11d, UPGMA_K
    jbe .Lro_fwd_next
    mov r11d, UPGMA_K
    jmp .Lro_fwd_next
.Lro_fwd_bnd:
    movapd xmm2, xmm1
    mov r10d, r8d
.Lro_fwd_next:
    mov r8d, dword ptr [rsi + r8*4]
    jmp .Lro_fwd

.Lro_bwd_start:
    # Backward: walk linked list from head (0) up to pos (strictly active, j < pos!)
    # Note: 0 is ALWAYS alive because im < jm always retains the smaller index!
    xor r8d, r8d                        # j = 0
    LOOP_ALIGN
.Lro_bwd:
    cmp r8, r13
    jae .Lro_save
    mov rax, [r14 + r8*8]               # rows[j]
    movsd xmm1, [rax + r13*8]           # d(j, pos)
    ucomisd xmm2, xmm1
    jbe .Lro_bwd_next
    ucomisd xmm1, [rsp + (UPGMA_K - 1)*8]
    jae .Lro_bwd_bnd
    movsd xmm2, [rsp + (UPGMA_K - 1)*8]
    mov r10d, dword ptr [rbx + CAND_IDS + (UPGMA_K - 1)*4]
    mov ecx, UPGMA_K - 1
.Lro_bsh:
    test ecx, ecx
    jz .Lro_bins
    movsd xmm3, [rsp + rcx*8 - 8]
    ucomisd xmm3, xmm1
    jbe .Lro_bins
    movsd [rsp + rcx*8], xmm3
    mov eax, dword ptr [rbx + CAND_IDS + rcx*4 - 4]
    mov dword ptr [rbx + CAND_IDS + rcx*4], eax
    dec ecx
    jmp .Lro_bsh
.Lro_bins:
    movsd [rsp + rcx*8], xmm1
    mov dword ptr [rbx + CAND_IDS + rcx*4], r8d
    inc r11d
    cmp r11d, UPGMA_K
    jbe .Lro_bwd_next
    mov r11d, UPGMA_K
    jmp .Lro_bwd_next
.Lro_bwd_bnd:
    movapd xmm2, xmm1
    mov r10d, r8d
.Lro_bwd_next:
    mov r8d, dword ptr [rsi + r8*4]
    jmp .Lro_bwd

.Lro_save:
    movsd [rbx + CAND_BOUND_D], xmm2
    mov dword ptr [rbx + CAND_BOUND_ID], r10d
    mov dword ptr [rbx + CAND_LEN], r11d
    movsd xmm0, [rsp]                   # top_d[0]
    mov eax, dword ptr [rbx + CAND_IDS]
    mov rdx, [rip + ug_mindis]
    movsd [rdx + r13*8], xmm0
    mov rdx, [rip + ug_nearest]
    mov dword ptr [rdx + r13*4], eax

.Lro_ret:
    add rsp, 160
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret

# =========================================================================
# upgma_compute_weights() : exact O(N*depth) counteff_simple_double
# =========================================================================
COLD_SECTION
upgma_compute_weights:
    push rbx
    push r12
    push r13
    push r14
    push r15

    mov r12, [rip + g_nseq]
    mov r13, [rip + g_parent]
    mov r14, [rip + g_branch_len]
    mov r15, [rip + g_weights]
    movsd xmm4, [rip + c_half]
    movsd xmm5, [rip + c_geta]
    xorpd xmm6, xmm6                    # total = 0.0

    xor ebx, ebx                        # leaf s = 0..N-1
.Lcw_leaf:
    cmp rbx, r12
    jae .Lcw_norm
    xorpd xmm0, xmm0                    # rootnode = 0.0
    movsd xmm1, [rip + c_one]           # eff = 1.0
    mov rcx, rbx
.Lcw_up:
    movsxd rdx, dword ptr [r13 + rcx*4] # parent[cur]
    test rdx, rdx
    js .Lcw_leaf_done
    movsd xmm2, [r14 + rcx*8]           # branch_len[cur]
    mulsd xmm2, xmm1                    # EXACT unfused mul + add!
    addsd xmm0, xmm2
    mulsd xmm1, xmm4                    # eff *= 0.5
    mov rcx, rdx
    jmp .Lcw_up
.Lcw_leaf_done:
    addsd xmm0, xmm5                    # += GETA (0.001)
    movsd [r15 + rbx*8], xmm0
    addsd xmm6, xmm0                    # total += rootnode[s]
    inc rbx
    jmp .Lcw_leaf

.Lcw_norm:
    xor ebx, ebx
.Lcw_div:
    cmp rbx, r12
    jae .Lcw_ret
    movsd xmm0, [r15 + rbx*8]
    divsd xmm0, xmm6
    movsd [r15 + rbx*8], xmm0
    inc rbx
    jmp .Lcw_div

.Lcw_ret:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

.section .note.GNU-stack,"",@progbits
