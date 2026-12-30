# Pure x86-64 ASM Stages 2 & 5: Exact mixed-linkage UPGMA guide tree v2
# (MAFFT fixed_musclesupg_double_realloc_nobk_halfmtx + counteff_simple_double).
# Extends PR #101 (nearest.s + tree.s) with:
#   - Biased upper-triangle row pointers (d(i,j) = rows[i][j] for i < j)
#   - Lock-free single-word persistent-pool phase barrier (zero futex in merge loop)
#   - Equal-area two-sweep L1-tiled AVX2 4-wide top-16+bound initialization
#   - Split SoA top-16 certificates (8B hot thv[N], cold thr[N]/lcnt[N]/lst[16*N])
#     with tighten-bound on full-alive overflow (zero list invalidations)
#   - 3-region branchless parallel update (i<im / im<i<jm / i>jm) building im's
#     top-16 certificate and folding next-im reduction (eliminates serial O(N) choose)
#   - Parallel column-chunked rescan with software prefetch for shortlist misses
#   - O(N) binary guide tree + O(N*depth) exact sequence_weights()
# ZERO FMA contraction; 100% bit-identical to stock MAFFT 7.526 and tree.s.
.include "defs.inc"

.equ UG_K,          16
.equ UG_KP1,        17
.equ UG_PARMIN,     2048
.equ UG_PD,         12
.equ UG_CHUNKMIN,   256
.equ UG_TILE_W,     2048
.equ UG_MAX_CHUNKS, 2 * MAX_THREADS + 2
.equ UG_MAX_BANDS,  4 * MAX_THREADS + 4

# Packed ug_sync_next word kinds
.equ UG_KIND_BAND,   0
.equ UG_KIND_ROWS,   1
.equ UG_KIND_UPDATE, 2
.equ UG_KIND_RESCAN, 3
.equ UG_KIND_QUIT,   4

# Per-chunk Update output struct (256 bytes = 4 cache lines, zero false sharing)
.equ UOUT_CV,       0       # f64: best new dist to im
.equ UOUT_MV,       8       # f64: best final mindis[i] for next im
.equ UOUT_CJ,       16      # u32: best node for im
.equ UOUT_MI,       20      # u32: best node for next im
.equ UOUT_CCNT,     24      # u32: stale candidate count in chunk
.equ UOUT_TKN,      28      # u32: count 0..17 in tk
.equ UOUT_TKV,      32      # f64[17] (136 bytes: 32..167)
.equ UOUT_TKR,      168     # u32[17] (68 bytes: 168..235)
.equ UOUT_SIZE,     256

# Per-(row, chunk) Rescan output struct (256 bytes = 4 cache lines)
.equ RSLOT_P1V,     0       # f64: min dist for j > pos
.equ RSLOT_P2V,     8       # f64: min dist for j < pos
.equ RSLOT_P1J,     16      # u32: argmin for j > pos
.equ RSLOT_P2J,     20      # u32: argmin for j < pos
.equ RSLOT_FTKN,    24      # u32: count 0..17 in ftk
.equ RSLOT_FTKV,    32      # f64[17] (136 bytes: 32..167)
.equ RSLOT_FTKR,    168     # u32[17] (68 bytes: 168..235)
.equ RSLOT_SIZE,    256

.section .rodata
.balign 8
c_ug_syncf:     .double 50.0
lbl_ug_init:    .asciz "ug_init"
lbl_ug_upd:     .asciz "ug_upd"
lbl_ug_res:     .asciz "ug_rescan"

.section .bss
.balign 64
# Core working arrays
ug_mindis:      .skip 8     # f64[N]
ug_nearest:     .skip 8     # u32[N]
ug_height:      .skip 8     # f64[N]
ug_active:      .skip 8     # u8[N]
ug_act_arr:     .skip 8     # u32[N]
ug_hist:        .skip 8     # i32[N]
ug_sz:          .skip 8     # u32[N]

# Split SoA top-16 shortlist arrays
ug_thv:         .skip 8     # f64[N] (HOT in update: 8B/node)
ug_thr:         .skip 8     # u32[N] (cold)
ug_lcnt:        .skip 8     # i8[N]  (cold)
ug_lst:         .skip 8     # u32[N * 16] (64B/node, cold)

# Revalidation & rescan arrays
ug_cand_buf:    .skip 8     # u32[N] (per-chunk stale outputs)
ug_candlist:    .skip 8     # u32[N] (compacted stale list)
ug_full:        .skip 8     # u32[N] (shortlist-missed nodes)
ug_fullpos:     .skip 8     # u32[N] (positions of full[] in act_arr[])
ug_res_buf:     .skip 8     # ResSlot[fcap] (256B each, growable)
ug_res_cap:     .skip 8     # capacity in ResSlot units

# Init temporary buffers (freed right after init)
ug_colv:        .skip 8     # f64[N]
ug_colj:        .skip 8     # u32[N]
ug_cthv:        .skip 8     # f64[N]
ug_ctn:         .skip 8     # u8[N]
ug_ctw:         .skip 8     # u8[N]
ug_ctop_v:      .skip 8     # f64[N * 17]
ug_ctop_r:      .skip 8     # u32[N * 17]

# Scalar coordinator state (written between phases only)
ug_act_len:     .skip 8
ug_n_act:       .skip 8
ug_ndead:       .skip 8
ug_lastq:       .skip 8
ug_last:        .skip 8
ug_cur_im:      .skip 8
ug_cur_jm:      .skip 8
ug_chunksize:   .skip 8
ug_nchunks:     .skip 8
ug_nfull:       .skip 8
ug_nband:       .skip 8
ug_parallel:    .skip 8
ug_epoch:       .skip 8
ug_step_k:      .skip 8
ug_minscore:    .skip 8
ug_next_im:     .skip 8
ug_prof_init:   .skip 8
ug_prof_upd:    .skip 8
ug_prof_res:    .skip 8

# Equal-area init band/row boundaries
.balign 64
ug_bandlo:      .skip 4 * UG_MAX_BANDS
ug_rowlo:       .skip 4 * UG_MAX_BANDS

# Cache-line-isolated lock-free phase sync words
.balign 64
ug_sync_next:   .skip 64
.balign 64
ug_sync_done:   .skip 64
.balign 64
ug_sync_npart:  .skip 64

# Per-chunk update outputs (130 * 256 = 33,280 bytes, zero false sharing)
.balign 64
ug_upd_out:     .skip UOUT_SIZE * UG_MAX_CHUNKS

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
    sub rsp, 24                         # 6 pushes (48) + 24 + ret(8) = 80 (16B aligned)

    mov r12, [rip + g_nseq]             # N
    cmp r12, 1
    jbe .Lug_one

    # Allocate tree outputs (N - 1 steps, 2*N - 1 nodes)
    lea r13, [r12 - 1]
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

    lea r14, [r12 + r12 - 1]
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
    mov rax, [rax]
    movsd xmm0, [rax + 8]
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
    mov [rip + ug_act_arr], rax
    lea rdi, [r12 * 4]
    call sys_mmap_anon
    mov [rip + ug_hist], rax
    lea rdi, [r12 * 4]
    call sys_mmap_anon
    mov [rip + ug_sz], rax

    # Split SoA shortlist arrays
    lea rdi, [r12 * 8]
    call sys_mmap_anon
    mov [rip + ug_thv], rax
    lea rdi, [r12 * 4]
    call sys_mmap_anon
    mov [rip + ug_thr], rax
    mov rdi, r12
    call sys_mmap_anon
    mov [rip + ug_lcnt], rax
    mov rdi, r12
    shl rdi, 6                          # N * 64 (16 * u32)
    call sys_mmap_anon
    mov [rip + ug_lst], rax

    # Revalidation buffers
    lea rdi, [r12 * 4]
    call sys_mmap_anon
    mov [rip + ug_cand_buf], rax
    lea rdi, [r12 * 4]
    call sys_mmap_anon
    mov [rip + ug_candlist], rax
    lea rdi, [r12 * 4]
    call sys_mmap_anon
    mov [rip + ug_full], rax
    lea rdi, [r12 * 4]
    call sys_mmap_anon
    mov [rip + ug_fullpos], rax
    mov qword ptr [rip + ug_res_buf], 0
    mov qword ptr [rip + ug_res_cap], 0

    # Init temp buffers (freed right after init)
    lea rdi, [r12 * 8]
    call sys_mmap_anon
    mov [rip + ug_colv], rax
    lea rdi, [r12 * 4]
    call sys_mmap_anon
    mov [rip + ug_colj], rax
    lea rdi, [r12 * 8]
    call sys_mmap_anon
    mov [rip + ug_cthv], rax
    mov rdi, r12
    call sys_mmap_anon
    mov [rip + ug_ctn], rax
    mov rdi, r12
    call sys_mmap_anon
    mov [rip + ug_ctw], rax
    imul rdi, r12, 136                  # N * 17 * 8
    call sys_mmap_anon
    mov [rip + ug_ctop_v], rax
    imul rdi, r12, 68                   # N * 17 * 4
    call sys_mmap_anon
    mov [rip + ug_ctop_r], rax

    # Initialize active[], act_arr[], hist[], sz[], lcnt[]
    mov r8, [rip + ug_active]
    mov r9, [rip + ug_act_arr]
    mov r10, [rip + ug_hist]
    mov r11, [rip + ug_sz]
    mov r14, [rip + ug_lcnt]
    xor ecx, ecx
.Lug_init_meta:
    mov byte ptr [r8 + rcx], 1
    mov dword ptr [r9 + rcx*4], ecx
    mov dword ptr [r10 + rcx*4], -1
    mov dword ptr [r11 + rcx*4], 1
    mov byte ptr [r14 + rcx], -1
    inc rcx
    cmp rcx, r12
    jb .Lug_init_meta

    mov [rip + ug_act_len], r12
    mov [rip + ug_n_act], r12
    mov qword ptr [rip + ug_ndead], 0
    lea rax, [r12 - 1]
    mov [rip + ug_lastq], rax
    mov [rip + ug_last], rax
    mov qword ptr [rip + ug_step_k], 0
    mov qword ptr [rip + ug_epoch], 0
    mov qword ptr [rip + ug_prof_init], 0
    mov qword ptr [rip + ug_prof_upd], 0
    mov qword ptr [rip + ug_prof_res], 0

    # Decide initial parallel mode: g_nthreads > 1 && N >= UG_PARMIN
    xor eax, eax
    mov rcx, [rip + g_nthreads]
    cmp rcx, 1
    jbe .Lug_set_par
    cmp r12, UG_PARMIN
    jb .Lug_set_par
    mov eax, 1
.Lug_set_par:
    mov [rip + ug_parallel], rax

    # Compute equal-area init bands: nband = par ? min(4*nth, N/4) : 1
    mov ebx, 1
    test rax, rax
    jz .Lug_nb_ok
    lea rbx, [rcx * 4]
    mov rax, r12
    shr rax, 2
    cmp rbx, rax
    cmova rbx, rax
    cmp rbx, 1
    jae .Lug_nb_ok
    mov ebx, 1
.Lug_nb_ok:
    mov [rip + ug_nband], rbx

    # bandlo[b] = floor(N * sqrt(b / nband))
    # rowlo[b]  = floor(N * (1.0 - sqrt(1.0 - b / nband)))
    lea r8, [rip + ug_bandlo]
    lea r9, [rip + ug_rowlo]
    cvtsi2sd xmm4, r12                  # (double)N
    cvtsi2sd xmm5, rbx                  # (double)nband
    movsd xmm6, [rip + c_one]
    xor ecx, ecx
.Lug_band_b:
    cmp rcx, rbx
    ja .Lug_band_fix
    cvtsi2sd xmm0, rcx
    divsd xmm0, xmm5                    # frac = b / nband
    movapd xmm1, xmm0
    sqrtsd xmm1, xmm1
    mulsd xmm1, xmm4
    cvttsd2si eax, xmm1
    mov dword ptr [r8 + rcx*4], eax
    movapd xmm2, xmm6
    subsd xmm2, xmm0                    # 1.0 - frac
    xorpd xmm3, xmm3
    maxsd xmm2, xmm3
    sqrtsd xmm2, xmm2
    movapd xmm3, xmm6
    subsd xmm3, xmm2
    mulsd xmm3, xmm4
    cvttsd2si eax, xmm3
    mov dword ptr [r9 + rcx*4], eax
    inc rcx
    jmp .Lug_band_b
.Lug_band_fix:
    mov dword ptr [r8], 0
    mov dword ptr [r9], 0
    mov dword ptr [r8 + rbx*4], r12d
    mov dword ptr [r9 + rbx*4], r12d

    # Run init + parallel portion of merge loop inside one persistent pool_run
    cmp qword ptr [rip + ug_parallel], 0
    je .Lug_run_serial_all

    mov qword ptr [rip + ug_sync_next], 0   # epoch=0, kind=BAND, nch=0, idx=0
    mov qword ptr [rip + ug_sync_done], 0
    mov rax, [rip + g_nthreads]
    mov [rip + ug_sync_npart], rax
    lea rdi, [rip + ug_pool_entry]
    xor esi, esi
    mov rdx, rax
    call pool_run

    # Parallel workers have cleanly returned; finish remaining nalive < UG_PARMIN serially
    mov qword ptr [rip + ug_parallel], 0
    lea rax, [r12 - 1]
    cmp [rip + ug_step_k], rax
    jae .Lug_tree_done
    call ug_merge_loop
    jmp .Lug_tree_done

.Lug_run_serial_all:
    call ug_run_init
    call ug_merge_loop

.Lug_tree_done:
    # Emit optional UPGMA sub-phase timings when --profile is active
    cmp qword ptr [rip + g_profile], 0
    je .Lug_skip_prof
    lea rdi, [rip + lbl_ug_init]
    mov rsi, [rip + ug_prof_init]
    call sys_prof_emit
    lea rdi, [rip + lbl_ug_upd]
    mov rsi, [rip + ug_prof_upd]
    call sys_prof_emit
    lea rdi, [rip + lbl_ug_res]
    mov rsi, [rip + ug_prof_res]
    call sys_prof_emit
.Lug_skip_prof:

    # Mark root parent = -1
    mov rax, [rip + g_parent]
    lea rcx, [r12 + r12 - 2]
    mov dword ptr [rax + rcx*4], -1

    # Free working buffers
    mov rdi, [rip + ug_res_buf]
    mov rsi, [rip + ug_res_cap]
    shl rsi, 8
    call sys_munmap
    mov qword ptr [rip + ug_res_buf], 0
    mov qword ptr [rip + ug_res_cap], 0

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
    mov rdi, [rip + ug_act_arr]
    lea rsi, [r12 * 4]
    call sys_munmap
    mov rdi, [rip + ug_hist]
    lea rsi, [r12 * 4]
    call sys_munmap
    mov rdi, [rip + ug_sz]
    lea rsi, [r12 * 4]
    call sys_munmap
    mov rdi, [rip + ug_thv]
    lea rsi, [r12 * 8]
    call sys_munmap
    mov rdi, [rip + ug_thr]
    lea rsi, [r12 * 4]
    call sys_munmap
    mov rdi, [rip + ug_lcnt]
    mov rsi, r12
    call sys_munmap
    mov rdi, [rip + ug_lst]
    mov rsi, r12
    shl rsi, 6
    call sys_munmap
    mov rdi, [rip + ug_cand_buf]
    lea rsi, [r12 * 4]
    call sys_munmap
    mov rdi, [rip + ug_candlist]
    lea rsi, [r12 * 4]
    call sys_munmap
    mov rdi, [rip + ug_full]
    lea rsi, [r12 * 4]
    call sys_munmap
    mov rdi, [rip + ug_fullpos]
    lea rsi, [r12 * 4]
    call sys_munmap

    call upgma_compute_weights

.Lug_ret:
    add rsp, 24
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret

# =========================================================================
# Lock-Free Persistent Pool Entry & Phase Barrier (HOT_SECTION)
# =========================================================================
HOT_SECTION

# ug_pool_entry(rdi=tid)
ug_pool_entry:
    test rdi, rdi
    jnz ug_worker_loop
    # tid == 0: coordinator runs init + parallel merge steps, then signals QUIT
    push rbx
    call ug_run_init
    call ug_merge_loop
    mov rax, [rip + ug_epoch]
    inc rax
    mov [rip + ug_epoch], rax
    and eax, 0xfffff
    shl rax, 44
    mov rcx, UG_KIND_QUIT
    shl rcx, 40
    or rax, rcx
    mov [rip + ug_sync_next], rax
    pop rbx
    ret

# ug_worker_loop(rdi=tid)
ug_worker_loop:
    push rbx
    push r12
    push r13
    mov r12, rdi                        # tid (1..nth-1)
    xor r13d, r13d                      # spins = 0
    LOOP_ALIGN
.Lwl_poll:
    mov rax, [rip + ug_sync_next]
    mov rcx, rax
    shr rcx, 40
    and ecx, 0xf
    cmp ecx, UG_KIND_QUIT
    je .Lwl_done
    mov edx, eax
    and edx, 0xfffff                    # idx
    mov rsi, rax
    shr rsi, 20
    and esi, 0xfffff                    # nch
    cmp edx, esi
    jae .Lwl_idle
    cmp r12, [rip + ug_sync_npart]
    jae .Lwl_idle
    call ug_claim
    xor r13d, r13d
    jmp .Lwl_poll
.Lwl_idle:
    inc r13d
    cmp r13d, 20000
    jae .Lwl_yield
    pause
    jmp .Lwl_poll
.Lwl_yield:
    mov eax, SYS_sched_yield
    syscall
    jmp .Lwl_poll
.Lwl_done:
    pop r13
    pop r12
    pop rbx
    ret

# ug_claim() : atomically claims and runs chunks until phase exhausted
ug_claim:
    push rbx
    xor ebx, ebx                        # ran = 0
.Lcl_loop:
    mov rax, 1
    lock xadd qword ptr [rip + ug_sync_next], rax
    mov rcx, rax
    shr rcx, 40
    and ecx, 0xf                        # kind
    cmp ecx, UG_KIND_QUIT
    je .Lcl_done
    mov edx, eax
    and edx, 0xfffff                    # c = idx
    mov rsi, rax
    shr rsi, 20
    and esi, 0xfffff                    # nch
    cmp edx, esi
    jae .Lcl_done
    mov edi, edx                        # arg0 = chunk index c
    cmp ecx, UG_KIND_UPDATE
    je .Lcl_upd
    cmp ecx, UG_KIND_RESCAN
    je .Lcl_res
    cmp ecx, UG_KIND_BAND
    je .Lcl_band
    call ug_init_rows
    inc rbx
    jmp .Lcl_loop
.Lcl_band:
    call ug_init_band
    inc rbx
    jmp .Lcl_loop
.Lcl_upd:
    call ug_update_chunk
    inc rbx
    jmp .Lcl_loop
.Lcl_res:
    call ug_rescan_chunk
    inc rbx
    jmp .Lcl_loop
.Lcl_done:
    test rbx, rbx
    jz .Lcl_ret
    lock xadd qword ptr [rip + ug_sync_done], rbx
.Lcl_ret:
    pop rbx
    ret

# ug_phase(edi=kind, esi=nch, edx=par)
ug_phase:
    push rbx
    push r12
    push r13
    mov r12d, edi                       # kind
    mov r13d, esi                       # nch
    test edx, edx
    jz .Lph_serial
    cmp esi, 1
    jbe .Lph_serial
    cmp qword ptr [rip + ug_parallel], 0
    je .Lph_serial

    mov rax, [rip + ug_epoch]
    inc rax
    mov [rip + ug_epoch], rax
    and eax, 0xfffff
    shl rax, 44
    mov rcx, r12
    shl rcx, 40
    or rax, rcx
    mov rcx, r13
    shl rcx, 20
    or rax, rcx
    mov qword ptr [rip + ug_sync_done], 0
    mov [rip + ug_sync_next], rax       # release publish (TSO)

    call ug_claim

    xor ebx, ebx                        # spins = 0
.Lph_wait:
    cmp qword ptr [rip + ug_sync_done], r13
    jae .Lph_ret
    inc ebx
    cmp ebx, 20000
    jae .Lph_yield
    pause
    jmp .Lph_wait
.Lph_yield:
    mov eax, SYS_sched_yield
    syscall
    jmp .Lph_wait

.Lph_serial:
    xor ebx, ebx
.Lph_sloop:
    cmp rbx, r13
    jae .Lph_ret
    mov edi, ebx
    cmp r12d, UG_KIND_UPDATE
    je .Lph_supd
    cmp r12d, UG_KIND_RESCAN
    je .Lph_sres
    cmp r12d, UG_KIND_BAND
    je .Lph_sband
    call ug_init_rows
    inc rbx
    jmp .Lph_sloop
.Lph_sband:
    call ug_init_band
    inc rbx
    jmp .Lph_sloop
.Lph_supd:
    call ug_update_chunk
    inc rbx
    jmp .Lph_sloop
.Lph_sres:
    call ug_rescan_chunk
    inc rbx
    jmp .Lph_sloop
.Lph_ret:
    pop r13
    pop r12
    pop rbx
    ret

# ug_set_chunks(rdi=nitems, esi=par) -> updates ug_chunksize, ug_nchunks, ug_sync_npart
ug_set_chunks:
    test esi, esi
    jz .Lsc_ser
    cmp qword ptr [rip + ug_parallel], 0
    je .Lsc_ser
    mov r8, [rip + g_nthreads]
    cmp r8, 1
    jbe .Lsc_ser
    # p = clamp(floor(sqrt(nitems / 50.0)), 2, g_nthreads)
    cvtsi2sd xmm0, rdi
    divsd xmm0, [rip + c_ug_syncf]
    sqrtsd xmm0, xmm0
    cvttsd2si rcx, xmm0
    cmp rcx, 2
    jae .Lsc_p_hi
    mov ecx, 2
.Lsc_p_hi:
    cmp rcx, r8
    cmova rcx, r8
    mov [rip + ug_sync_npart], rcx
    # nch = clamp(min(2 * p, ceil(nitems / UG_CHUNKMIN)), 1, UG_MAX_CHUNKS)
    lea r9, [rcx * 2]
    lea rax, [rdi + UG_CHUNKMIN - 1]
    shr rax, 8                          # / 256
    cmp r9, rax
    cmova r9, rax
    cmp r9, 1
    jae .Lsc_nch_ok
    mov r9d, 1
.Lsc_nch_ok:
    # chunksize = ceil(nitems / nch), aligned to 64 when >= 64
    lea rax, [rdi + r9 - 1]
    xor edx, edx
    div r9
    cmp rax, 64
    jb .Lsc_csz_ok
    add rax, 63
    and rax, -64
.Lsc_csz_ok:
    test rax, rax
    jnz .Lsc_csz_nz
    mov eax, 1
.Lsc_csz_nz:
    mov [rip + ug_chunksize], rax
    mov rcx, rax
    lea rax, [rdi + rcx - 1]
    xor edx, edx
    div rcx
    test rax, rax
    jnz .Lsc_fin
    mov eax, 1
.Lsc_fin:
    mov [rip + ug_nchunks], rax
    ret
.Lsc_ser:
    test rdi, rdi
    jnz .Lsc_snz
    mov edi, 1
.Lsc_snz:
    mov [rip + ug_chunksize], rdi
    mov qword ptr [rip + ug_nchunks], 1
    ret

# =========================================================================
# ug_run_init() : two-sweep AVX2 init + free temp buffers + first im scan
# =========================================================================
COLD_SECTION
ug_run_init:
    push rbx
    push r12
    push r13
    mov r12, [rip + g_nseq]
    xor r13d, r13d
    cmp qword ptr [rip + g_profile], 0
    je .Lri_no_t0
    call sys_mono_ns
    mov r13, rax
.Lri_no_t0:
    mov rax, [rip + g_nthreads]
    mov [rip + ug_sync_npart], rax
    mov edi, UG_KIND_BAND
    mov esi, dword ptr [rip + ug_nband]
    mov edx, dword ptr [rip + ug_parallel]
    call ug_phase

    mov edi, UG_KIND_ROWS
    mov esi, dword ptr [rip + ug_nband]
    mov edx, dword ptr [rip + ug_parallel]
    call ug_phase

    # Free temporary init buffers immediately
    mov rdi, [rip + ug_colv]
    lea rsi, [r12 * 8]
    call sys_munmap
    mov rdi, [rip + ug_colj]
    lea rsi, [r12 * 4]
    call sys_munmap
    mov rdi, [rip + ug_cthv]
    lea rsi, [r12 * 8]
    call sys_munmap
    mov rdi, [rip + ug_ctn]
    mov rsi, r12
    call sys_munmap
    mov rdi, [rip + ug_ctw]
    mov rsi, r12
    call sys_munmap
    mov rdi, [rip + ug_ctop_v]
    imul rsi, r12, 136
    call sys_munmap
    mov rdi, [rip + ug_ctop_r]
    imul rsi, r12, 68
    call sys_munmap
    mov qword ptr [rip + ug_colv], 0

    # Initial minimum across act[0 .. lastq - 1]
    mov r8, [rip + ug_mindis]
    mov r9, [rip + ug_lastq]
    movsd xmm0, [rip + c_max_f64]
    xor ebx, ebx
    xor ecx, ecx
.Lri_min:
    cmp rcx, r9
    jae .Lri_min_done
    movsd xmm1, [r8 + rcx*8]
    ucomisd xmm0, xmm1
    jbe .Lri_min_next
    movapd xmm0, xmm1
    mov rbx, rcx
.Lri_min_next:
    inc rcx
    jmp .Lri_min
.Lri_min_done:
    movsd [rip + ug_minscore], xmm0
    mov [rip + ug_next_im], rbx

    cmp qword ptr [rip + g_profile], 0
    je .Lri_ret
    call sys_mono_ns
    sub rax, r13
    add [rip + ug_prof_init], rax
.Lri_ret:
    pop r13
    pop r12
    pop rbx
    ret

# =========================================================================
# ug_merge_loop() : main coordinator merge loop
# Runs while step_k < N - 1. If ug_parallel != 0 and ug_n_act < UG_PARMIN,
# returns early so parallel workers exit cleanly before serial tail.
# =========================================================================
HOT_SECTION
ug_merge_loop:
    push rbp
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp, 248                        # [rsp..135] tkall_v[17], [136..203] tkall_r[17],
                                        # [208] ncand, [216] t_stamp, [224] bv, [232] bi

    mov r12, [rip + g_nseq]             # N
    mov rbp, [rip + ug_step_k]          # step k

.Lml_step:
    lea rax, [r12 - 1]
    cmp rbp, rax
    jae .Lml_exit

    # Stop parallel region cleanly once nalive < UG_PARMIN
    cmp qword ptr [rip + ug_parallel], 0
    je .Lml_no_stop
    cmp qword ptr [rip + ug_n_act], UG_PARMIN
    jb .Lml_exit
.Lml_no_stop:

    mov r13, [rip + ug_next_im]         # im
    movsd xmm0, [rip + ug_minscore]     # minscore
    mov rax, [rip + ug_nearest]
    mov r14d, dword ptr [rax + r13*4]   # jm = nearest[im]

    # Ensure im < jm
    cmp r13, r14
    jb .Lml_ordered
    xchg r13, r14
.Lml_ordered:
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
    mov dword ptr [r9 + r13*4], esi
    mov dword ptr [r8 + r13*4], ebp

    # Binary tree parent links
    lea r10, [r12 + rbp]                # parent_node = N + k
    mov r11, [rip + g_parent]
    mov r15, [rip + g_branch_len]
    mov rax, r13
    test rcx, rcx
    js .Lml_l_leaf
    lea rax, [r12 + rcx]
.Lml_l_leaf:
    mov dword ptr [r11 + rax*4], r10d
    movsd [r15 + rax*8], xmm1
    mov rax, r14
    test rdx, rdx
    js .Lml_r_leaf
    lea rax, [r12 + rdx]
.Lml_r_leaf:
    mov dword ptr [r11 + rax*4], r10d
    movsd [r15 + rax*8], xmm2

    inc rbp
    lea rax, [r12 - 1]
    cmp rbp, rax
    jae .Lml_exit

    # Unlink jm BEFORE update (simplifies update & list_add dead checks)
    mov r8, [rip + ug_active]
    mov byte ptr [r8 + r14], 0
    dec qword ptr [rip + ug_n_act]
    inc qword ptr [rip + ug_ndead]

    # Advance lastq back over any dead tail entries
    mov r9, [rip + ug_act_arr]
    mov rcx, [rip + ug_lastq]
.Lml_lastq:
    mov eax, dword ptr [r9 + rcx*4]
    cmp byte ptr [r8 + rax], 0
    jne .Lml_lastq_ok
    dec rcx
    jmp .Lml_lastq
.Lml_lastq_ok:
    mov [rip + ug_lastq], rcx
    mov [rip + ug_last], rax

    # Lazy compaction when ndead > act_len / 8 + 64
    mov r10, [rip + ug_act_len]
    mov rax, r10
    shr rax, 3
    add rax, 64
    cmp [rip + ug_ndead], rax
    jbe .Lml_no_compact
    xor ecx, ecx
    xor edx, edx
.Lml_comp:
    cmp rcx, r10
    jae .Lml_comp_done
    mov eax, dword ptr [r9 + rcx*4]
    cmp byte ptr [r8 + rax], 0
    je .Lml_comp_skip
    mov dword ptr [r9 + rdx*4], eax
    inc rdx
.Lml_comp_skip:
    inc rcx
    jmp .Lml_comp
.Lml_comp_done:
    mov [rip + ug_act_len], rdx
    mov qword ptr [rip + ug_ndead], 0
    lea rax, [rdx - 1]
    mov [rip + ug_lastq], rax
    mov eax, dword ptr [r9 + rax*4]
    mov [rip + ug_last], rax
.Lml_no_compact:

    # ---- Phase 1: Parallel Update + im Top-16 + Next-im Partial Min ----
    mov [rip + ug_cur_im], r13
    mov [rip + ug_cur_jm], r14

    cmp qword ptr [rip + g_profile], 0
    je .Lml_upd_go
    call sys_mono_ns
    mov [rsp + 216], rax
.Lml_upd_go:
    mov rdi, [rip + ug_act_len]
    mov esi, dword ptr [rip + ug_parallel]
    call ug_set_chunks

    mov edi, UG_KIND_UPDATE
    mov esi, dword ptr [rip + ug_nchunks]
    mov edx, dword ptr [rip + ug_parallel]
    call ug_phase

    # Combine chunks 0..nchunks-1 in ascending index order
    mov rbx, [rip + ug_nchunks]
    mov r8, [rip + ug_chunksize]
    lea r9, [rip + ug_upd_out]
    mov r10, [rip + ug_cand_buf]
    mov r11, [rip + ug_candlist]

    movsd xmm6, [rip + c_absent_999_9]  # best_im_d
    xor r14d, r14d                      # best_im_j
    movsd xmm7, [rip + c_max_f64]       # bv (next im dist)
    mov r15d, 0xffffffff                # bi (next im node)
    xor ecx, ecx                        # c = 0
    xor eax, eax                        # ncand = 0
    xor edi, edi                        # a = c * chunksize
.Lml_comb:
    cmp rcx, rbx
    jae .Lml_comb_done
    mov rdx, rcx
    shl rdx, 8                          # c * 256
    lea rsi, [r9 + rdx]                 # &ug_upd_out[c]

    # cv < best_im_d
    movsd xmm0, [rsi + UOUT_CV]
    ucomisd xmm6, xmm0
    jbe .Lml_c_mv
    movapd xmm6, xmm0
    mov r14d, dword ptr [rsi + UOUT_CJ]
.Lml_c_mv:
    # mv < bv
    movsd xmm0, [rsi + UOUT_MV]
    ucomisd xmm7, xmm0
    jbe .Lml_c_cand
    movapd xmm7, xmm0
    mov r15d, dword ptr [rsi + UOUT_MI]
.Lml_c_cand:
    mov edx, dword ptr [rsi + UOUT_CCNT]
    test edx, edx
    jz .Lml_c_next
    push rcx
    lea rsi, [r10 + rdi*4]
    lea rcx, [r11 + rax*4]
    add rax, rdx
.Lml_c_cp:
    mov r8d, dword ptr [rsi]
    mov dword ptr [rcx], r8d
    add rsi, 4
    add rcx, 4
    dec edx
    jnz .Lml_c_cp
    mov r8, [rip + ug_chunksize]
    pop rcx
.Lml_c_next:
    add rdi, r8
    inc rcx
    jmp .Lml_comb

.Lml_comb_done:
    mov [rsp + 208], rax                # save ncand
    movsd [rsp + 224], xmm7             # save bv
    mov dword ptr [rsp + 232], r15d     # save bi

    mov rax, [rip + ug_mindis]
    movsd [rax + r13*8], xmm6
    mov rax, [rip + ug_nearest]
    mov dword ptr [rax + r13*4], r14d

    # Merge im's new top-17 from ug_upd_out[0..nchunks-1] and set im's shortlist
    lea rdi, [rsp + 0]                  # tkall_v
    lea rsi, [rsp + 136]                # tkall_r
    lea rdx, [rip + ug_upd_out]         # base struct ptr
    mov ecx, ebx                        # nchunks
    mov r8d, UOUT_TKN                   # offset of count
    call ug_mergetk_structs             # -> eax = nn
    mov rdi, r13                        # node im
    lea rsi, [rsp + 0]
    lea rdx, [rsp + 136]
    mov ecx, eax
    call ug_setlist

    cmp qword ptr [rip + g_profile], 0
    je .Lml_reval
    call sys_mono_ns
    sub rax, [rsp + 216]
    add [rip + ug_prof_upd], rax

    # ---- Phase 2a: Fast certified shortlist scan over candlist[0..ncand) ----
.Lml_reval:
    mov r14, [rsp + 208]                # ncand
    test r14, r14
    jz .Lml_pick_next

    cmp qword ptr [rip + g_profile], 0
    je .Lml_rv_go
    call sys_mono_ns
    mov [rsp + 216], rax
.Lml_rv_go:
    xor ebx, ebx                        # x = 0
    xor r15d, r15d                      # nfull = 0
.Lml_lscan:
    cmp rbx, r14
    jae .Lml_lscan_done
    mov rax, [rip + ug_candlist]
    mov edi, dword ptr [rax + rbx*4]    # node i
    push rdi
    call ug_list_scan                   # eax=1 hit (xmm0=m, edx=j), 0 miss
    pop rdi
    test eax, eax
    jz .Lml_lmiss
    mov rcx, [rip + ug_mindis]
    movsd [rcx + rdi*8], xmm0
    mov rcx, [rip + ug_nearest]
    mov dword ptr [rcx + rdi*4], edx
    inc rbx
    jmp .Lml_lscan
.Lml_lmiss:
    mov rcx, [rip + ug_full]
    mov dword ptr [rcx + r15*4], edi
    # Binary search edi in ug_act_arr[0..ug_act_len)
    call ug_findpos                     # -> eax = pos in act_arr
    mov rcx, [rip + ug_fullpos]
    mov dword ptr [rcx + r15*4], eax
    inc r15
    inc rbx
    jmp .Lml_lscan

.Lml_lscan_done:
    mov [rip + ug_nfull], r15
    test r15, r15
    jz .Lml_res_prof

    # ---- Phase 2b: Parallel column-chunked full rescan for full[0..nfull) ----
    xor esi, esi                        # par_rescan = 0
    cmp qword ptr [rip + ug_parallel], 0
    je .Lml_r_chunks
    mov rax, r15
    imul rax, [rip + ug_act_len]
    cmp rax, 4 * UG_PARMIN
    jb .Lml_r_chunks
    mov esi, 1
.Lml_r_chunks:
    push rsi                            # save par_rescan
    mov rdi, [rip + ug_act_len]
    call ug_set_chunks

    # Ensure ug_res_buf has >= nfull * nchunks ResSlots (256B each)
    mov rax, r15
    imul rax, [rip + ug_nchunks]
    cmp rax, [rip + ug_res_cap]
    jbe .Lml_r_cap_ok
    push rax
    mov rdi, [rip + ug_res_buf]
    mov rsi, [rip + ug_res_cap]
    shl rsi, 8
    call sys_munmap
    pop rax
    shl rax, 1                          # 2x growth
    cmp rax, 64
    jae .Lml_r_alloc
    mov eax, 64
.Lml_r_alloc:
    mov [rip + ug_res_cap], rax
    mov rdi, rax
    shl rdi, 8
    call sys_mmap_anon
    mov [rip + ug_res_buf], rax
.Lml_r_cap_ok:
    pop rdx                             # par_rescan
    mov edi, UG_KIND_RESCAN
    mov esi, dword ptr [rip + ug_nchunks]
    call ug_phase

    # Merge rescan chunks for each x = 0 .. nfull - 1
    xor ebx, ebx                        # x = 0
.Lml_rmerge:
    cmp rbx, r15
    jae .Lml_res_prof
    mov rax, [rip + ug_full]
    mov edi, dword ptr [rax + rbx*4]    # pos
    mov r8, [rip + ug_nchunks]
    mov rax, rbx
    imul rax, r8
    shl rax, 8
    add rax, [rip + ug_res_buf]         # base = &ug_res_buf[x * nchunks]

    movsd xmm0, [rip + c_max_f64]       # m
    xor edx, edx                        # best_j
    # Forward p1v[0..nchunks-1] first
    xor ecx, ecx
    mov rsi, rax
.Lml_rm_p1:
    cmp rcx, r8
    jae .Lml_rm_p2_init
    movsd xmm1, [rsi + RSLOT_P1V]
    ucomisd xmm0, xmm1
    jbe .Lml_rm_p1n
    movapd xmm0, xmm1
    mov edx, dword ptr [rsi + RSLOT_P1J]
.Lml_rm_p1n:
    add rsi, RSLOT_SIZE
    inc rcx
    jmp .Lml_rm_p1
.Lml_rm_p2_init:
    # Backward p2v[0..nchunks-1] second
    xor ecx, ecx
    mov rsi, rax
.Lml_rm_p2:
    cmp rcx, r8
    jae .Lml_rm_store
    movsd xmm1, [rsi + RSLOT_P2V]
    ucomisd xmm0, xmm1
    jbe .Lml_rm_p2n
    movapd xmm0, xmm1
    mov edx, dword ptr [rsi + RSLOT_P2J]
.Lml_rm_p2n:
    add rsi, RSLOT_SIZE
    inc rcx
    jmp .Lml_rm_p2
.Lml_rm_store:
    mov rcx, [rip + ug_mindis]
    movsd [rcx + rdi*8], xmm0
    mov rcx, [rip + ug_nearest]
    mov dword ptr [rcx + rdi*4], edx

    # Merge top-17 across chunks and rebuild shortlist for pos
    push rdi
    mov rdx, rax                        # base struct ptr
    mov ecx, r8d                        # nchunks
    mov r8d, RSLOT_FTKN
    lea rdi, [rsp + 8]                  # tkall_v (+8 for push rdi)
    lea rsi, [rsp + 144]                # tkall_r (+8 for push rdi)
    call ug_mergetk_structs             # -> eax = nn
    pop rdi                             # pos
    lea rsi, [rsp + 0]
    lea rdx, [rsp + 136]
    mov ecx, eax
    call ug_setlist

    inc rbx
    jmp .Lml_rmerge

.Lml_res_prof:
    cmp qword ptr [rip + g_profile], 0
    je .Lml_pick_next
    call sys_mono_ns
    sub rax, [rsp + 216]
    add [rip + ug_prof_res], rax

    # ---- Finish next-im selection: fold im and candlist[0..ncand) into (bv, bi) ----
.Lml_pick_next:
    movsd xmm7, [rsp + 224]             # bv
    mov r15d, dword ptr [rsp + 232]     # bi
    mov r8, [rip + ug_last]
    mov r9, [rip + ug_mindis]

    # Fold im if im != last
    cmp r13, r8
    je .Lml_fold_cand
    movsd xmm0, [r9 + r13*8]
    ucomisd xmm7, xmm0
    ja .Lml_im_wins
    jb .Lml_fold_cand
    cmp r15d, 0xffffffff
    je .Lml_im_wins
    cmp r13d, r15d
    jae .Lml_fold_cand
.Lml_im_wins:
    movapd xmm7, xmm0
    mov r15d, r13d

.Lml_fold_cand:
    mov r14, [rsp + 208]                # ncand
    mov r10, [rip + ug_candlist]
    xor ecx, ecx
.Lml_fc_loop:
    cmp rcx, r14
    jae .Lml_fc_done
    mov eax, dword ptr [r10 + rcx*4]
    cmp rax, r8
    je .Lml_fc_next
    movsd xmm0, [r9 + rax*8]
    ucomisd xmm7, xmm0
    ja .Lml_fc_win
    jb .Lml_fc_next
    cmp r15d, 0xffffffff
    je .Lml_fc_win
    cmp eax, r15d
    jae .Lml_fc_next
.Lml_fc_win:
    movapd xmm7, xmm0
    mov r15d, eax
.Lml_fc_next:
    inc rcx
    jmp .Lml_fc_loop

.Lml_fc_done:
    movsd [rip + ug_minscore], xmm7
    mov [rip + ug_next_im], r15
    jmp .Lml_step

.Lml_exit:
    mov [rip + ug_step_k], rbp
    add rsp, 248
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret

# =========================================================================
# Top-17 & Shortlist Helpers (HOT_SECTION)
# =========================================================================

# ug_findpos(edi=target) -> eax = index in ug_act_arr[0..ug_act_len)
ug_findpos:
    mov r8, [rip + ug_act_arr]
    xor ecx, ecx                        # lo = 0
    mov edx, dword ptr [rip + ug_act_len]
    dec edx                             # hi = act_len - 1
.Lfp_loop:
    lea eax, [ecx + edx]
    shr eax, 1
    mov r9d, dword ptr [r8 + rax*4]
    cmp r9d, edi
    je .Lfp_ret
    jb .Lfp_lo
    lea edx, [eax - 1]
    jmp .Lfp_loop
.Lfp_lo:
    lea ecx, [eax + 1]
    jmp .Lfp_loop
.Lfp_ret:
    ret

# ug_topk_add_gen(rdi=v_ptr, rsi=r_ptr, edx=tkn, ecx=tkw, xmm0=v, r8d=r)
# -> returns edx=new_tkn, ecx=new_tkw. Preserves rdi, rsi, r8..r15, xmm6..xmm15.
ug_topk_add_gen:
    vmovsd xmm4, [rip + c_max_f64]
    vucomisd xmm4, xmm0
    jbe .Ltg_ret                        # !(v < MAX_F64)
    cmp edx, UG_KP1
    jae .Ltg_full
    vmovsd [rdi + rdx*8], xmm0
    mov dword ptr [rsi + rdx*4], r8d
    inc edx
    cmp edx, UG_KP1
    jb .Ltg_ret
    jmp .Ltg_find_w
.Ltg_full:
    # Check U9_LESS(v, r, v[tkw], r[tkw])
    vmovsd xmm4, [rdi + rcx*8]
    vucomisd xmm4, xmm0
    ja .Ltg_rep
    jb .Ltg_ret
    cmp r8d, dword ptr [rsi + rcx*4]
    jae .Ltg_ret
.Ltg_rep:
    vmovsd [rdi + rcx*8], xmm0
    mov dword ptr [rsi + rcx*4], r8d
.Ltg_find_w:
    push r9
    xor ecx, ecx                        # w = 0
    vmovsd xmm4, [rdi]                  # wv
    mov r9d, dword ptr [rsi]            # wr
    mov eax, 1
.Ltg_scan:
    vmovsd xmm5, [rdi + rax*8]
    vucomisd xmm5, xmm4                 # v[k] vs wv
    ja .Ltg_worse
    jb .Ltg_snext
    cmp dword ptr [rsi + rax*4], r9d
    jbe .Ltg_snext
.Ltg_worse:
    mov ecx, eax
    vmovsd xmm4, xmm4, xmm5
    mov r9d, dword ptr [rsi + rax*4]
.Ltg_snext:
    inc eax
    cmp eax, UG_KP1
    jb .Ltg_scan
    pop r9
.Ltg_ret:
    ret

# ug_mergetk_structs(rdi=out_v, rsi=out_r, rdx=base_ptr, ecx=nch, r8d=cnt_off) -> eax=nn
# Each struct has stride 256, count at +cnt_off, v[17] at +32, r[17] at +168.
ug_mergetk_structs:
    push rbp
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12, rdx                        # cur struct ptr
    mov r13d, ecx                       # nch
    mov r14d, r8d                       # cnt_off
    xor edx, edx                        # nn = 0
    xor ecx, ecx                        # w = 0
    xor r15d, r15d                      # c = 0
.Lmt_ch:
    cmp r15d, r13d
    jae .Lmt_done
    mov ebp, dword ptr [r12 + r14]      # cnt
    xor ebx, ebx                        # k = 0
.Lmt_k:
    cmp ebx, ebp
    jae .Lmt_ch_next
    movsd xmm0, [r12 + 32 + rbx*8]
    mov r8d, dword ptr [r12 + 168 + rbx*4]
    call ug_topk_add_gen
    inc ebx
    jmp .Lmt_k
.Lmt_ch_next:
    add r12, 256
    inc r15d
    jmp .Lmt_ch
.Lmt_done:
    mov eax, edx
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret

# ug_setlist(rdi=node_i, rsi=e_v, rdx=e_r, ecx=n)
ug_setlist:
    mov r8, rdi
    shl r8, 6
    add r8, [rip + ug_lst]              # dst = ug_lst + i * 64
    cmp ecx, UG_K
    ja .Lsl_full
    xor eax, eax
.Lsl_cp_s:
    cmp eax, ecx
    jae .Lsl_s_meta
    mov r9d, dword ptr [rdx + rax*4]
    mov dword ptr [r8 + rax*4], r9d
    inc eax
    jmp .Lsl_cp_s
.Lsl_s_meta:
    mov r9, [rip + ug_lcnt]
    mov byte ptr [r9 + rdi], cl
    mov r9, [rip + ug_thv]
    vmovsd xmm0, [rip + c_max_f64]
    vmovsd [r9 + rdi*8], xmm0
    mov r9, [rip + ug_thr]
    mov dword ptr [r9 + rdi*4], 0xffffffff
    ret
.Lsl_full:
    # n == 17: find worst w in 0..16 -> bound, copy other 16 to dst
    xor r9d, r9d                        # w = 0
    vmovsd xmm0, [rsi]                  # wv
    mov r10d, dword ptr [rdx]           # wr
    mov eax, 1
.Lsl_fw:
    vmovsd xmm1, [rsi + rax*8]
    vucomisd xmm1, xmm0
    ja .Lsl_w
    jb .Lsl_fn
    cmp dword ptr [rdx + rax*4], r10d
    jbe .Lsl_fn
.Lsl_w:
    mov r9d, eax
    vmovsd xmm0, xmm0, xmm1
    mov r10d, dword ptr [rdx + rax*4]
.Lsl_fn:
    inc eax
    cmp eax, ecx
    jb .Lsl_fw

    mov rax, [rip + ug_thv]
    vmovsd [rax + rdi*8], xmm0
    mov rax, [rip + ug_thr]
    mov dword ptr [rax + rdi*4], r10d
    xor eax, eax                        # k = 0
    xor r11d, r11d                      # dst_idx = 0
.Lsl_cp_f:
    cmp eax, r9d
    je .Lsl_cp_skip
    mov r10d, dword ptr [rdx + rax*4]
    mov dword ptr [r8 + r11*4], r10d
    inc r11d
.Lsl_cp_skip:
    inc eax
    cmp eax, ecx
    jb .Lsl_cp_f
    mov rax, [rip + ug_lcnt]
    mov byte ptr [rax + rdi], UG_K
    ret

# ug_list_scan(edi=pos) -> eax=1 hit (xmm0=m, edx=best_node), eax=0 miss
ug_list_scan:
    mov r8, [rip + ug_lcnt]
    movsx ecx, byte ptr [r8 + rdi]
    test ecx, ecx
    jle .Lls_miss
    mov r9, rdi
    shl r9, 6
    add r9, [rip + ug_lst]              # lst[pos]
    mov r10, [rip + g_nseq]
    mov r11, [rip + ug_active]
    mov rsi, [rip + g_row_off]
    mov rdx, [rsi + rdi*8]              # rows[pos]
    movsd xmm0, [rip + c_max_f64]       # m
    movsd xmm3, xmm0                    # MAX_F64
    mov r8d, 0xffffffff                 # br
    xor eax, eax                        # k = 0
.Lls_loop:
    push rax
    mov eax, dword ptr [r9 + rax*4]     # r
    mov r10d, eax
    mov r11, [rip + g_nseq]
    sub r10, r11
    cmp rax, r11
    cmovb r10, rax                      # j = node(r)
    mov r11, [rip + ug_active]
    cmp byte ptr [r11 + r10], 0
    je .Lls_next
    # t = get_half(pos, j)
    mov r11, [rsi + r10*8]              # rows[j]
    lea r11, [r11 + rdi*8]              # &rows[j][pos] if j < pos
    lea r10, [rdx + r10*8]              # &rows[pos][j] if j > pos
    cmp rax, [rip + g_nseq]             # r < N iff j > pos!
    cmovae r10, r11
    movsd xmm1, [r10]
    ucomisd xmm0, xmm1
    ja .Lls_win
    jb .Lls_next
    ucomisd xmm3, xmm1
    jbe .Lls_next
    cmp eax, r8d
    jae .Lls_next
.Lls_win:
    movapd xmm0, xmm1
    mov r8d, eax
.Lls_next:
    pop rax
    inc eax
    cmp eax, ecx
    jb .Lls_loop

    cmp r8d, 0xffffffff
    je .Lls_miss
    # Verify U9_LESS(m, br, thv[pos], thr[pos])
    mov rax, [rip + ug_thv]
    movsd xmm2, [rax + rdi*8]
    ucomisd xmm2, xmm0
    ja .Lls_hit
    jb .Lls_miss
    ucomisd xmm3, xmm0
    jbe .Lls_miss
    mov rax, [rip + ug_thr]
    cmp r8d, dword ptr [rax + rdi*4]
    jae .Lls_miss
.Lls_hit:
    mov rax, [rip + g_nseq]
    mov edx, r8d
    sub rdx, rax
    cmp r8, rax
    cmovb rdx, r8
    mov eax, 1
    ret
.Lls_miss:
    xor eax, eax
    ret

# =========================================================================
# ug_init_band(edi=b) : Sweep 1 (L1-tiled AVX2 4-wide column bands)
# =========================================================================
ug_init_band:
    push rbp
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp, 56                         # [0]=band_hi, [8]=t0, [16]=t1, [24]=i_end, [32]=colv, [40]=cthv

    lea rax, [rip + ug_bandlo]
    mov ebx, dword ptr [rax + rdi*4]    # t0 = bandlo[b]
    mov eax, dword ptr [rax + rdi*4 + 4]
    mov [rsp + 0], rax                  # band_hi = bandlo[b+1]
    cmp rbx, rax
    jae .Lib_ret

    mov r12, [rip + g_nseq]
    mov r13, [rip + g_row_off]
    mov rax, [rip + ug_colv]
    mov [rsp + 32], rax
    mov r14, [rip + ug_cthv]
    mov [rsp + 40], r14

    # Sub-tile [band_lo .. band_hi) into 512-col L1-resident strips
.Lib_tile:
    cmp rbx, [rsp + 0]
    jae .Lib_ret
    mov [rsp + 8], rbx                  # t0
    lea rbp, [rbx + UG_TILE_W]
    cmp rbp, [rsp + 0]
    cmova rbp, [rsp + 0]
    mov [rsp + 16], rbp                 # t1

    # Init colv, colj, cthv, ctn, ctw for [t0 .. t1)
    mov r8, [rsp + 32]                  # colv
    mov r9, [rip + ug_colj]
    mov r10, [rip + ug_ctn]
    mov r11, [rip + ug_ctw]
    movsd xmm5, [rip + c_max_f64]
    mov rcx, rbx
.Lib_tinit:
    movsd [r8 + rcx*8], xmm5
    mov dword ptr [r9 + rcx*4], 0
    movsd [r14 + rcx*8], xmm5
    mov byte ptr [r10 + rcx], 0
    mov byte ptr [r11 + rcx], 0
    inc rcx
    cmp rcx, rbp
    jb .Lib_tinit

    # Row sweep i = 0 .. t1 - 2
    cmp rbp, 1
    jbe .Lib_tile_next
    lea rax, [rbp - 1]
    mov [rsp + 24], rax                 # i_end = t1 - 1
    xor r15d, r15d                      # i = 0

.Lib_row:
    cmp r15, [rsp + 24]
    jae .Lib_tile_next
    mov r9, [r13 + r15*8]               # rows[i]
    lea r10, [r15 + 1]
    mov rax, [rsp + 8]                  # t0
    cmp r10, rax
    cmovb r10, rax                      # j = max(t0, i + 1)

    # AVX2 4-wide fast skip: compare rows[i][j..j+3] < cthv[j..j+3]
    cmp rbp, 4
    jb .Lib_tail
    lea r11, [rbp - 3]                  # vec limit (j + 4 <= t1 iff j < t1 - 3)
    LOOP_ALIGN
.Lib_vec4:
    cmp r10, r11
    jae .Lib_tail
    vmovupd ymm0, [r9 + r10*8]
    vcmppd ymm1, ymm0, [r14 + r10*8], 17    # _CMP_LT_OQ
    vmovmskpd eax, ymm1
    test eax, eax
    jnz .Lib_hit4
    add r10, 4
    jmp .Lib_vec4

.Lib_hit4:
    # Rare slow path: handle each set bit in eax (0..3)
    mov ebx, eax
.Lib_h4_bit:
    bsf ecx, ebx
    lea r8, [r10 + rcx]                 # j_hit = j + lane
    vmovsd xmm0, [r9 + r8*8]            # t
    call ug_band_hit_one                # uses r8=j, r15=i, r12=N, xmm0=t
    lea eax, [rbx - 1]
    and ebx, eax
    jnz .Lib_h4_bit
    add r10, 4
    jmp .Lib_vec4

.Lib_tail:
    cmp r10, rbp
    jae .Lib_row_next
    vmovsd xmm0, [r9 + r10*8]
    vmovsd xmm1, [r14 + r10*8]
    vucomisd xmm1, xmm0                 # cthv[j] vs t
    jbe .Lib_tail_next
    mov r8, r10
    call ug_band_hit_one
.Lib_tail_next:
    inc r10
    jmp .Lib_tail

.Lib_row_next:
    inc r15
    jmp .Lib_row

.Lib_tile_next:
    mov rbx, [rsp + 16]                 # next t0 = t1
    jmp .Lib_tile

.Lib_ret:
    vzeroupper
    add rsp, 56
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret

# ug_band_hit_one: internal helper for ug_init_band
# Inputs: r8=j, r15=i, r12=N, xmm0=t. Preserves r9, r10, r11, r12, r13, r14, r15, rbx, rbp.
ug_band_hit_one:
    # Check colv[j]
    mov rax, [rip + ug_colv]
    vmovsd xmm1, [rax + r8*8]
    vucomisd xmm1, xmm0
    jbe .Lbho_topk
    vmovsd [rax + r8*8], xmm0
    mov rax, [rip + ug_colj]
    mov dword ptr [rax + r8*4], r15d
.Lbho_topk:
    push r8
    push r9
    push r10
    push r11
    imul rdi, r8, 136
    add rdi, [rip + ug_ctop_v]
    imul rsi, r8, 68
    add rsi, [rip + ug_ctop_r]
    mov rax, [rip + ug_ctn]
    movzx edx, byte ptr [rax + r8]      # tkn
    mov rax, [rip + ug_ctw]
    movzx ecx, byte ptr [rax + r8]      # tkw
    lea r8d, [r15d + r12d]              # rank = i + N (ascending!)
    call ug_topk_add_gen
    pop r11
    pop r10
    pop r9
    pop r8
    mov rax, [rip + ug_ctn]
    mov byte ptr [rax + r8], dl
    mov rax, [rip + ug_ctw]
    mov byte ptr [rax + r8], cl
    cmp edx, UG_KP1
    jb .Lbho_ret
    imul rdi, r8, 136
    add rdi, [rip + ug_ctop_v]
    vmovsd xmm1, [rdi + rcx*8]
    vmovsd [r14 + r8*8], xmm1           # update cthv[j]
.Lbho_ret:
    ret

# =========================================================================
# ug_init_rows(edi=c) : Sweep 2 (AVX2 4-wide forward row scan + merge col)
# =========================================================================
ug_init_rows:
    push rbp
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp, 440                        # [0..135] tk_v[17], [136..203] tk_r[17]
                                        # [208..343] all_v[17], [344..411] all_r[17]
                                        # [416]=b2, [424]=tkn|tkw

    lea rax, [rip + ug_rowlo]
    mov ebx, dword ptr [rax + rdi*4]    # i = rowlo[c]
    mov eax, dword ptr [rax + rdi*4 + 4]
    mov [rsp + 416], rax                # b2 = rowlo[c+1]

    mov r12, [rip + g_nseq]
    mov r13, [rip + g_row_off]

.Lir_row:
    cmp rbx, [rsp + 416]
    jae .Lir_ret

    mov r9, [r13 + rbx*8]               # rows[i]
    vmovsd xmm6, [rip + c_max_f64]      # m
    xor r14d, r14d                      # mj = 0
    xor r15d, r15d                      # tkn = 0
    xor ebp, ebp                        # tkw = 0
    vbroadcastsd ymm7, [rip + c_max_f64] # tk_bound broadcast

    lea r10, [rbx + 1]                  # j = i + 1
    cmp r12, 4
    jb .Lir_tail
    lea r11, [r12 - 3]                  # vec limit (j + 4 <= N)
    LOOP_ALIGN
.Lir_vec4:
    cmp r10, r11
    jae .Lir_tail
    vmovupd ymm0, [r9 + r10*8]
    vcmppd ymm1, ymm0, ymm7, 17         # _CMP_LT_OQ
    vmovmskpd eax, ymm1
    test eax, eax
    jnz .Lir_hit4
    add r10, 4
    jmp .Lir_vec4

.Lir_hit4:
    mov [rsp + 424], eax
.Lir_h4_bit:
    mov eax, dword ptr [rsp + 424]
    bsf ecx, eax
    lea edx, [rax - 1]
    and eax, edx
    mov dword ptr [rsp + 424], eax
    lea r8, [r10 + rcx]                 # j_hit
    vmovsd xmm0, [r9 + r8*8]
    vucomisd xmm6, xmm0
    jbe .Lir_h4_tk
    vmovsd xmm6, xmm6, xmm0
    mov r14d, r8d
.Lir_h4_tk:
    lea rdi, [rsp + 0]
    lea rsi, [rsp + 136]
    mov edx, r15d
    mov ecx, ebp
    call ug_topk_add_gen
    mov r15d, edx
    mov ebp, ecx
    cmp r15d, UG_KP1
    jb .Lir_h4_next
    vbroadcastsd ymm7, [rsp + rbp*8]
.Lir_h4_next:
    cmp dword ptr [rsp + 424], 0
    jnz .Lir_h4_bit
    add r10, 4
    jmp .Lir_vec4

.Lir_tail:
    cmp r10, r12
    jae .Lir_fin_row
    vmovsd xmm0, [r9 + r10*8]
    vucomisd xmm7, xmm0                 # low f64 of ymm7 is tk_bound!
    jbe .Lir_tail_next
    vucomisd xmm6, xmm0
    jbe .Lir_t_tk
    vmovsd xmm6, xmm6, xmm0
    mov r14d, r10d
.Lir_t_tk:
    lea rdi, [rsp + 0]
    lea rsi, [rsp + 136]
    mov edx, r15d
    mov ecx, ebp
    mov r8d, r10d
    call ug_topk_add_gen
    mov r15d, edx
    mov ebp, ecx
    cmp r15d, UG_KP1
    jb .Lir_tail_next
    vbroadcastsd ymm7, [rsp + rbp*8]
.Lir_tail_next:
    inc r10
    jmp .Lir_tail

.Lir_fin_row:
    # Merge column part colv[i] (strict < so forward j > i wins ties)
    mov rax, [rip + ug_colv]
    vmovsd xmm0, [rax + rbx*8]
    vucomisd xmm6, xmm0
    jbe .Lir_store_min
    vmovsd xmm6, xmm6, xmm0
    mov rax, [rip + ug_colj]
    mov r14d, dword ptr [rax + rbx*4]
.Lir_store_min:
    mov rax, [rip + ug_mindis]
    vmovsd [rax + rbx*8], xmm6
    mov rax, [rip + ug_nearest]
    mov dword ptr [rax + rbx*4], r14d

    # Merge forward tk[0..tkn) + backward ctop[i][0..ctn[i]) into all[0..nn)
    lea rdi, [rsp + 208]                # all_v
    lea rsi, [rsp + 344]                # all_r
    xor edx, edx                        # nn = 0
    xor ecx, ecx                        # w = 0
    xor r10d, r10d
.Lir_m_fwd:
    cmp r10d, r15d
    jae .Lir_m_col
    vmovsd xmm0, [rsp + r10*8]
    mov r8d, dword ptr [rsp + 136 + r10*4]
    call ug_topk_add_gen
    inc r10d
    jmp .Lir_m_fwd

.Lir_m_col:
    mov rax, [rip + ug_ctn]
    movzx r15d, byte ptr [rax + rbx]
    imul r10, rbx, 136
    add r10, [rip + ug_ctop_v]
    imul r11, rbx, 68
    add r11, [rip + ug_ctop_r]
    xor ebp, ebp
.Lir_m_bwd:
    cmp ebp, r15d
    jae .Lir_setl
    vmovsd xmm0, [r10 + rbp*8]
    mov r8d, dword ptr [r11 + rbp*4]
    call ug_topk_add_gen
    inc ebp
    jmp .Lir_m_bwd

.Lir_setl:
    mov ecx, edx                        # nn
    mov rdi, rbx                        # node i
    lea rsi, [rsp + 208]                # all_v
    lea rdx, [rsp + 344]                # all_r
    call ug_setlist

.Lir_row_next:
    inc rbx
    jmp .Lir_row

.Lir_ret:
    vzeroupper
    add rsp, 440
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret

# =========================================================================
# ug_update_chunk(edi=c) : 3-region branchless update + im top-16 + next-im
# =========================================================================
# Macro for shared per-node update body (after xmm0 = new_d is computed & stored).
# Inputs: rax = i, xmm0 = new_d, r13 = im, r14 = jm, r15 = ug_thv,
#         r8 = act_arr, r9 = active, r10 = mindis, r11 = nearest,
#         xmm10 = cv, xmm11 = mv, xmm12 = tk_bound.
# Parameter \reg_kind: 0 = i < im (r_i_im=im, r_im_i=i+N), 1 = i > im (r_i_im=im+N, r_im_i=i)
.macro UG_UPD_BODY reg_kind, lbl_next
    # 1. Update chunk cv, cj (best dist to im)
    vucomisd xmm10, xmm0
    jbe 1f
    vbroadcastsd ymm10, xmm0
    mov dword ptr [rsp + 64], eax       # cj = i
1:
    # 2. Update mindis[i], nearest[i], detect stale, fold mv/mi
    vmovsd xmm1, [r10 + rax*8]          # md = mindis[i]
    mov ecx, dword ptr [r11 + rax*4]    # nr = nearest[i]
    vucomisd xmm1, xmm0
    ja 2f                               # new_d < md -> improve!
    cmp ecx, r14d                       # nr == jm?
    jne 3f
    mov ecx, r13d
    mov dword ptr [r11 + rax*4], r13d
3:
    cmp ecx, r13d                       # nr == im?
    jne 4f
    vucomisd xmm0, xmm1                 # new_d > md?
    jbe 4f
    # Stale! Append i to cand_buf[cand_dst++]
    mov rdx, [rsp + 32]
    mov dword ptr [rdx], eax
    add rdx, 4
    mov [rsp + 32], rdx
    jmp 5f
2:
    vmovsd xmm1, xmm1, xmm0
    vmovsd [r10 + rax*8], xmm0
    mov dword ptr [r11 + rax*4], r13d
4:
    # Final for this step: check md < mv && i != last
    vucomisd xmm11, xmm1
    jbe 5f
    cmp rax, [rsp + 48]                 # i == last?
    je 5f
    vbroadcastsd ymm11, xmm1
    mov dword ptr [rsp + 68], eax       # mi = i
5:
    # 3. 1-instruction hot thv[i] check (99.5% skipped!)
    vucomisd xmm0, [r15 + rax*8]
    ja 6f
    mov ecx, \reg_kind
    call ug_upd_list_add_cold
6:
    # 4. 1-instruction register-only tk_bound check (99.9% skipped!)
    vucomisd xmm0, xmm12
    ja \lbl_next
    mov ecx, \reg_kind
    call ug_upd_tk_cold
.endm

ug_update_chunk:
    push rbp
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp, 88                         # 6 pushes(48)+88+ret(8)=144 (16B aligned)
    # Stack frame:
    # [0]=c, [8]=out_ptr, [16]=rows_im, [24]=rows_jm,
    # [32]=cand_dst, [40]=cand_base, [48]=last, [56]=nseq,
    # [64]=cj(u32), [68]=mi(u32), [72]=tkn(u32), [76]=tkw(u32)

    mov [rsp + 0], rdi
    mov rax, rdi
    shl rax, 8
    lea rcx, [rip + ug_upd_out]
    add rax, rcx
    mov [rsp + 8], rax                  # out_ptr

    mov rbx, rdi
    imul rbx, [rip + ug_chunksize]      # a = c * chunksize
    mov rbp, rbx
    add rbp, [rip + ug_chunksize]
    mov rax, [rip + ug_act_len]
    cmp rbp, rax
    cmova rbp, rax                      # b = min(act_len, a + chunksize)

    mov rax, [rip + ug_cand_buf]
    lea rax, [rax + rbx*4]
    mov [rsp + 32], rax                 # cand_dst
    mov [rsp + 40], rax                 # cand_base

    mov rax, [rip + ug_last]
    mov [rsp + 48], rax
    mov rax, [rip + g_nseq]
    mov [rsp + 56], rax
    mov dword ptr [rsp + 64], 0         # cj = 0
    mov dword ptr [rsp + 68], 0xffffffff # mi = u32::MAX
    mov dword ptr [rsp + 72], 0         # tkn = 0
    mov dword ptr [rsp + 76], 0         # tkw = 0

    mov r12, [rip + g_row_off]
    mov r13, [rip + ug_cur_im]
    mov r14, [rip + ug_cur_jm]
    mov r15, [rip + ug_thv]
    mov rax, [r12 + r13*8]
    mov [rsp + 16], rax                 # rows[im]
    mov rax, [r12 + r14*8]
    mov [rsp + 24], rax                 # rows[jm]

    mov r8, [rip + ug_act_arr]
    mov r9, [rip + ug_active]
    mov r10, [rip + ug_mindis]
    mov r11, [rip + ug_nearest]

    vmovsd xmm8, [rip + c_sueff1]       # 0.9
    vmovsd xmm9, [rip + c_sueff05]      # 0.05
    vbroadcastsd ymm10, [rip + c_absent_999_9] # cv x 4
    vbroadcastsd ymm11, [rip + c_max_f64]      # mv x 4
    vmovapd ymm12, ymm11                       # tk_bound x 4 = MAX_F64

    # ---- Region 1: i < im (both rows[i][im] and rows[i][jm] strided) ----
    LOOP_ALIGN
.Luw_r1:
    cmp rbx, rbp
    jae .Luw_done
    mov eax, dword ptr [r8 + rbx*4]
    cmp rax, r13
    jae .Luw_r2_pre
    cmp byte ptr [r9 + rax], 0
    je .Luw_r1_next

    lea rcx, [rbx + UG_PD]
    cmp rcx, rbp
    jae .Luw_r1_nopf
    mov ecx, dword ptr [r8 + rcx*4]
    cmp rcx, r14
    jae .Luw_r1_nopf
    cmp byte ptr [r9 + rcx], 0
    je .Luw_r1_nopf
    mov rdx, [r12 + rcx*8]
    prefetcht0 [rdx + r14*8]
    cmp rcx, r13
    jae .Luw_r1_nopf
    prefetcht0 [rdx + r13*8]
.Luw_r1_nopf:
    mov rdx, [r12 + rax*8]              # rows[i]
    vmovsd xmm0, [rdx + r13*8]          # d1 = d(i, im)
    vmovsd xmm1, [rdx + r14*8]          # d2 = d(i, jm)
    vaddsd xmm2, xmm0, xmm1
    vmulsd xmm2, xmm2, xmm9
    vminsd xmm0, xmm0, xmm1
    vmulsd xmm0, xmm0, xmm8
    vaddsd xmm0, xmm0, xmm2
    vmovsd [rdx + r13*8], xmm0

    UG_UPD_BODY 0, .Luw_r1_next
.Luw_r1_next:
    inc rbx
    jmp .Luw_r1

    # ---- Region 2: im < i < jm (rows[im][i] sequential, rows[i][jm] strided) ----
.Luw_r2_pre:
    cmp rax, r13
    jne .Luw_r2
    inc rbx
    LOOP_ALIGN
.Luw_r2:
    cmp rbx, rbp
    jae .Luw_done
    mov eax, dword ptr [r8 + rbx*4]
    cmp rax, r14
    jae .Luw_r3_pre
    cmp byte ptr [r9 + rax], 0
    je .Luw_r2_next

    lea rcx, [rbx + UG_PD]
    cmp rcx, rbp
    jae .Luw_r2_nopf
    mov ecx, dword ptr [r8 + rcx*4]
    cmp rcx, r14
    jae .Luw_r2_nopf
    cmp byte ptr [r9 + rcx], 0
    je .Luw_r2_nopf
    mov rdx, [r12 + rcx*8]
    prefetcht0 [rdx + r14*8]
.Luw_r2_nopf:
    mov rsi, [rsp + 16]                 # rows[im]
    mov rdx, [r12 + rax*8]              # rows[i]
    vmovsd xmm0, [rsi + rax*8]          # d1 = rows[im][i]
    vmovsd xmm1, [rdx + r14*8]          # d2 = rows[i][jm]
    vaddsd xmm2, xmm0, xmm1
    vmulsd xmm2, xmm2, xmm9
    vminsd xmm0, xmm0, xmm1
    vmulsd xmm0, xmm0, xmm8
    vaddsd xmm0, xmm0, xmm2
    vmovsd [rsi + rax*8], xmm0

    UG_UPD_BODY 1, .Luw_r2_next
.Luw_r2_next:
    inc rbx
    jmp .Luw_r2

    # ---- Region 3: i > jm (BOTH rows[im][i] and rows[jm][i] sequential!) ----
.Luw_r3_pre:
    cmp rax, r14
    jne .Luw_r3_setup
    inc rbx
.Luw_r3_setup:
    mov rsi, [rsp + 16]                 # rows[im]
    mov rdi, [rsp + 24]                 # rows[jm]
    vbroadcastsd ymm6, [rip + c_sueff1]
    vbroadcastsd ymm7, [rip + c_sueff05]
    vmovd xmm13, r13d
    vpbroadcastd xmm13, xmm13           # [im, im, im, im]
    vmovd xmm14, r14d
    vpbroadcastd xmm14, xmm14           # [jm, jm, jm, jm]
    LOOP_ALIGN
.Luw_r3:
    cmp rbx, rbp
    jae .Luw_done
    mov eax, dword ptr [r8 + rbx*4]
    # Try 4-wide AVX2 fast path when act[q..q+3] is contiguous & all 4 alive
    lea rcx, [rbx + 4]
    cmp rcx, rbp
    ja .Luw_r3_scalar
    lea edx, [eax + 3]
    cmp dword ptr [r8 + rbx*4 + 12], edx
    jne .Luw_r3_scalar
    cmp dword ptr [r9 + rax], 0x01010101
    jne .Luw_r3_scalar

    # Exact unfused 4-wide new_d = min(d1, d2) * 0.9 + (d1 + d2) * 0.05 (ZERO FMA!)
    vmovupd ymm0, [rsi + rax*8]
    vmovupd ymm1, [rdi + rax*8]
    vaddpd ymm2, ymm0, ymm1
    vmulpd ymm2, ymm2, ymm7
    vminpd ymm0, ymm0, ymm1
    vmulpd ymm0, ymm0, ymm6
    vaddpd ymm0, ymm0, ymm2
    vmovupd [rsi + rax*8], ymm0         # Always store once (never recomputed!)

    # Check all 6 fast-path guards across 4 lanes
    vmovupd ymm1, [r10 + rax*8]         # mindis[i..i+3]
    vcmppd ymm2, ymm0, ymm10, 17        # new_d < cv
    vcmppd ymm3, ymm0, ymm1, 17         # new_d < mindis
    vorpd ymm2, ymm2, ymm3
    vcmppd ymm3, ymm1, ymm11, 17        # mindis < mv
    vorpd ymm2, ymm2, ymm3
    vcmppd ymm3, ymm0, [r15 + rax*8], 26 # !(new_d > thv) (LE_OQ | UNORD)
    vorpd ymm2, ymm2, ymm3
    vcmppd ymm3, ymm0, ymm12, 26        # !(new_d > tk_bound)
    vorpd ymm2, ymm2, ymm3
    vmovmskpd ecx, ymm2
    test ecx, ecx
    jnz .Luw_r3_quad_fix
    vmovdqu xmm4, [r11 + rax*4]         # nearest[i..i+3]
    vpcmpeqd xmm5, xmm4, xmm13          # == im
    vpcmpeqd xmm4, xmm4, xmm14          # == jm
    vpor xmm4, xmm4, xmm5
    vptest xmm4, xmm4
    jnz .Luw_r3_quad_fix

    add rbx, 4
    jmp .Luw_r3

.Luw_r3_quad_fix:
    # Finish these 4 already-stored nodes without recomputing new_d!
    vmovsd xmm0, [rsi + rax*8]
    UG_UPD_BODY 1, .Luw_r3_qf1
.Luw_r3_qf1:
    inc eax
    vmovsd xmm0, [rsi + rax*8]
    UG_UPD_BODY 1, .Luw_r3_qf2
.Luw_r3_qf2:
    inc eax
    vmovsd xmm0, [rsi + rax*8]
    UG_UPD_BODY 1, .Luw_r3_qf3
.Luw_r3_qf3:
    inc eax
    vmovsd xmm0, [rsi + rax*8]
    UG_UPD_BODY 1, .Luw_r3_qf4
.Luw_r3_qf4:
    add rbx, 4
    jmp .Luw_r3

.Luw_r3_scalar:
    cmp byte ptr [r9 + rax], 0
    je .Luw_r3_snext

    vmovsd xmm0, [rsi + rax*8]          # d1 = rows[im][i]
    vmovsd xmm1, [rdi + rax*8]          # d2 = rows[jm][i]
    vaddsd xmm2, xmm0, xmm1
    vmulsd xmm2, xmm2, xmm9
    vminsd xmm0, xmm0, xmm1
    vmulsd xmm0, xmm0, xmm8
    vaddsd xmm0, xmm0, xmm2
    vmovsd [rsi + rax*8], xmm0

    UG_UPD_BODY 1, .Luw_r3_snext
.Luw_r3_snext:
    inc rbx
    jmp .Luw_r3

.Luw_done:
    mov rdx, [rsp + 8]                  # out_ptr
    vmovsd [rdx + UOUT_CV], xmm10
    vmovsd [rdx + UOUT_MV], xmm11
    mov eax, dword ptr [rsp + 64]
    mov dword ptr [rdx + UOUT_CJ], eax
    mov eax, dword ptr [rsp + 68]
    mov dword ptr [rdx + UOUT_MI], eax
    mov rax, [rsp + 32]
    sub rax, [rsp + 40]
    shr rax, 2
    mov dword ptr [rdx + UOUT_CCNT], eax
    mov eax, dword ptr [rsp + 72]
    mov dword ptr [rdx + UOUT_TKN], eax
    vzeroupper

    add rsp, 88
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret

# Cold helper called from ug_update_chunk when !(new_d > thv[i]).
# Preserves rax, rbx, rbp, r8..r15, rsi, rdi, xmm0, xmm8..xmm12!
# Inputs: rax=i, ecx=reg_kind (0: i<im, 1: i>im), xmm0=new_d, [rsp+8..]=caller frame!
ug_upd_list_add_cold:
    push rsi
    push rdi
    # Caller frame offsets shifted by +24 (ret + rsi + rdi)
    # Compute r_i_im: im if reg_kind==0 else im + nseq
    mov edx, r13d
    test ecx, ecx
    jz .Lula_rk_ok
    add edx, dword ptr [rsp + 24 + 56]  # + nseq
.Lula_rk_ok:
    # Verify U9_LESS(new_d, r_i_im, thv[i], thr[i])
    vmovsd xmm3, [r15 + rax*8]
    vucomisd xmm3, xmm0
    ja .Lula_prec
    jb .Lula_ret                        # new_d > thv[i] or NaN
    vmovsd xmm4, [rip + c_max_f64]
    vucomisd xmm4, xmm0
    jbe .Lula_ret
    mov rsi, [rip + ug_thr]
    cmp edx, dword ptr [rsi + rax*4]
    jae .Lula_ret
.Lula_prec:
    mov rsi, [rip + ug_lcnt]
    movsx ecx, byte ptr [rsi + rax]
    test ecx, ecx
    js .Lula_ret
    mov rdi, rax
    shl rdi, 6
    add rdi, [rip + ug_lst]             # lst[i]
    # Already listed?
    xor esi, esi
.Lula_dup:
    cmp esi, ecx
    jae .Lula_not_dup
    cmp dword ptr [rdi + rsi*4], edx
    je .Lula_ret
    inc esi
    jmp .Lula_dup
.Lula_not_dup:
    cmp ecx, UG_K
    jb .Lula_append
    # Compact dead entries (jm is already marked active[jm]==0!)
    push r8
    push r10
    mov r8, [rsp + 40 + 56]             # nseq (+16 for r8,r10)
    xor esi, esi                        # m = 0
    xor ecx, ecx                        # k = 0
.Lula_cmp:
    mov r10d, dword ptr [rdi + rcx*4]   # rk
    push r10
    sub r10, r8
    cmp qword ptr [rsp], r8
    cmovb r10, [rsp]                    # x = node(rk)
    cmp byte ptr [r9 + r10], 0
    pop r10
    je .Lula_cmp_n
    mov dword ptr [rdi + rsi*4], r10d
    inc esi
.Lula_cmp_n:
    inc ecx
    cmp ecx, UG_K
    jb .Lula_cmp
    pop r10
    pop r8
    mov ecx, esi                        # compacted count
    cmp ecx, UG_K
    jb .Lula_append
    # All 16 entries alive & != im: tighten bound to (new_d, r_i_im)!
    vmovsd [r15 + rax*8], xmm0
    mov rsi, [rip + ug_thr]
    mov dword ptr [rsi + rax*4], edx
    jmp .Lula_ret
.Lula_append:
    mov dword ptr [rdi + rcx*4], edx
    inc ecx
    mov rsi, [rip + ug_lcnt]
    mov byte ptr [rsi + rax], cl
.Lula_ret:
    pop rdi
    pop rsi
    ret

# Cold helper called from ug_update_chunk when !(new_d > tk_bound).
# Preserves rax, rbx, rbp, r8..r15, rsi, rdi, xmm0, xmm8..xmm11; updates xmm12!
ug_upd_tk_cold:
    push rax
    push rsi
    push rdi
    push r8
    push r9
    # Caller frame offsets shifted by +48 (ret + 5 pushes)
    # r_im_i = i + nseq if reg_kind==0 else i
    mov r8d, eax
    test ecx, ecx
    jnz .Lutk_r_ok
    add r8d, dword ptr [rsp + 48 + 56]  # + nseq
.Lutk_r_ok:
    mov rdi, [rsp + 48 + 8]             # out_ptr
    lea rsi, [rdi + UOUT_TKR]
    add rdi, UOUT_TKV
    mov edx, dword ptr [rsp + 48 + 72]  # tkn
    mov ecx, dword ptr [rsp + 48 + 76]  # tkw
    call ug_topk_add_gen
    mov dword ptr [rsp + 48 + 72], edx
    mov dword ptr [rsp + 48 + 76], ecx
    cmp edx, UG_KP1
    jb .Lutk_ret
    vbroadcastsd ymm12, [rdi + rcx*8]   # refresh tk_bound x 4
.Lutk_ret:
    pop r9
    pop r8
    pop rdi
    pop rsi
    pop rax
    ret

# =========================================================================
# ug_rescan_chunk(edi=c) : parallel column-chunked full rescan for full[]
# =========================================================================
ug_rescan_chunk:
    push rbp
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp, 56                         # [0]=c, [8]=a, [16]=b, [24]=x, [32]=slot_ptr, [40]=p

    mov [rsp + 0], rdi
    mov rax, rdi
    imul rax, [rip + ug_chunksize]
    mov [rsp + 8], rax                  # a
    add rax, [rip + ug_chunksize]
    mov rcx, [rip + ug_act_len]
    cmp rax, rcx
    cmova rax, rcx
    mov [rsp + 16], rax                 # b

    mov r8, [rip + ug_act_arr]
    mov r9, [rip + ug_active]
    mov r12, [rip + g_row_off]

    mov qword ptr [rsp + 24], 0         # x = 0
.Lrc_x:
    mov rax, [rsp + 24]
    cmp rax, [rip + ug_nfull]
    jae .Lrc_done

    mov rcx, [rip + ug_full]
    mov r13d, dword ptr [rcx + rax*4]   # pos
    mov rcx, [rip + ug_fullpos]
    mov edx, dword ptr [rcx + rax*4]    # p
    mov [rsp + 40], rdx

    imul rax, [rip + ug_nchunks]
    add rax, [rsp + 0]                  # slot = x * nchunks + c
    shl rax, 8
    add rax, [rip + ug_res_buf]
    mov [rsp + 32], rax                 # slot_ptr

    xor r14d, r14d                      # tkn = 0
    xor r15d, r15d                      # tkw = 0
    movsd xmm12, [rip + c_max_f64]      # tk_bound

    # ---- Forward part: j > pos (act[max(a, p + 1) .. b)) ----
    mov r10, [r12 + r13*8]              # rows[pos]
    movsd xmm10, [rip + c_max_f64]      # m1
    xor r11d, r11d                      # j1 = 0
    mov rbx, [rsp + 40]
    inc rbx                             # p + 1
    cmp rbx, [rsp + 8]
    cmovb rbx, [rsp + 8]                # fstart = max(a, p + 1)
    mov rbp, [rsp + 16]                 # b
    LOOP_ALIGN
.Lrc_fwd:
    cmp rbx, rbp
    jae .Lrc_fwd_done
    mov eax, dword ptr [r8 + rbx*4]     # j
    cmp byte ptr [r9 + rax], 0
    je .Lrc_fnext
    movsd xmm0, [r10 + rax*8]           # t = rows[pos][j]
    ucomisd xmm12, xmm0                 # tk_bound vs t (1 instr checks m1 & tk!)
    jbe .Lrc_fnext
    ucomisd xmm10, xmm0
    jbe .Lrc_ftk
    movapd xmm10, xmm0
    mov r11d, eax
.Lrc_ftk:
    push r8
    push r9
    mov rdi, [rsp + 16 + 32]            # slot_ptr
    lea rsi, [rdi + RSLOT_FTKR]
    add rdi, RSLOT_FTKV
    mov edx, r14d
    mov ecx, r15d
    mov r8d, eax                        # rank = j (ascending)
    call ug_topk_add_gen
    mov r14d, edx
    mov r15d, ecx
    cmp r14d, UG_KP1
    jb .Lrc_ftk_pop
    movsd xmm12, [rdi + r15*8]
.Lrc_ftk_pop:
    pop r9
    pop r8
.Lrc_fnext:
    inc rbx
    jmp .Lrc_fwd

.Lrc_fwd_done:
    mov rax, [rsp + 32]
    movsd [rax + RSLOT_P1V], xmm10
    mov dword ptr [rax + RSLOT_P1J], r11d

    # ---- Backward part: j < pos (act[a .. min(b, p))) with software prefetch ----
    movsd xmm10, [rip + c_max_f64]      # m2
    xor r11d, r11d                      # j2 = 0
    mov rbx, [rsp + 8]                  # a
    mov rbp, [rsp + 16]                 # b
    cmp rbp, [rsp + 40]
    cmova rbp, [rsp + 40]               # bend = min(b, p)
    LOOP_ALIGN
.Lrc_bwd:
    cmp rbx, rbp
    jae .Lrc_bwd_done
    lea rcx, [rbx + UG_PD]
    cmp rcx, rbp
    jae .Lrc_b_nopf
    mov ecx, dword ptr [r8 + rcx*4]
    cmp byte ptr [r9 + rcx], 0
    je .Lrc_b_nopf
    mov rdx, [r12 + rcx*8]
    prefetcht0 [rdx + r13*8]
.Lrc_b_nopf:
    mov eax, dword ptr [r8 + rbx*4]     # j
    cmp byte ptr [r9 + rax], 0
    je .Lrc_bnext
    mov rdx, [r12 + rax*8]              # rows[j]
    movsd xmm0, [rdx + r13*8]           # t = rows[j][pos]
    ucomisd xmm12, xmm0                 # tk_bound vs t
    jbe .Lrc_bnext
    ucomisd xmm10, xmm0
    jbe .Lrc_btk
    movapd xmm10, xmm0
    mov r11d, eax
.Lrc_btk:
    push r8
    push r9
    mov rdi, [rsp + 16 + 32]            # slot_ptr
    lea rsi, [rdi + RSLOT_FTKR]
    add rdi, RSLOT_FTKV
    mov edx, r14d
    mov ecx, r15d
    mov r8d, eax
    add r8d, dword ptr [rip + g_nseq]   # rank = j + N (ascending, > forward ranks)
    call ug_topk_add_gen
    mov r14d, edx
    mov r15d, ecx
    cmp r14d, UG_KP1
    jb .Lrc_btk_pop
    movsd xmm12, [rdi + r15*8]
.Lrc_btk_pop:
    pop r9
    pop r8
.Lrc_bnext:
    inc rbx
    jmp .Lrc_bwd

.Lrc_bwd_done:
    mov rax, [rsp + 32]
    movsd [rax + RSLOT_P2V], xmm10
    mov dword ptr [rax + RSLOT_P2J], r11d
    mov dword ptr [rax + RSLOT_FTKN], r14d

    inc qword ptr [rsp + 24]
    jmp .Lrc_x

.Lrc_done:
    add rsp, 56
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
    xorpd xmm6, xmm6

    xor ebx, ebx
.Lcw_leaf:
    cmp rbx, r12
    jae .Lcw_norm
    xorpd xmm0, xmm0
    movsd xmm1, [rip + c_one]
    mov rcx, rbx
.Lcw_up:
    movsxd rdx, dword ptr [r13 + rcx*4]
    test rdx, rdx
    js .Lcw_leaf_done
    movsd xmm2, [r14 + rcx*8]
    mulsd xmm2, xmm1
    addsd xmm0, xmm2
    mulsd xmm1, xmm4
    mov rcx, rdx
    jmp .Lcw_up
.Lcw_leaf_done:
    addsd xmm0, xmm5
    movsd [r15 + rbx*8], xmm0
    addsd xmm6, xmm0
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
