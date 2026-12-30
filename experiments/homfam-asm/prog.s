# Pure x86-64 ASM Stages 3 & 6: Parallel Progressive DAG Scheduler & O(N*W) Materializer.
# Features:
#   - Exact persistent fft_try_schedule matching MAFFT disttbfast.c:2850,2925
#   - O(N) iterative pre-order DFS leaf indexing (handles arbitrary caterpillar depth)
#   - Critical-path priority binary max-heap DAG scheduler over persistent clone+futex pool
#   - Tree-stored compact 1-byte op streams + exact cached blended profiles (sz > 20, !fft_step)
#     -> ZERO O(N^2*W) caterpillar row copying during progressive alignment!
#   - O(log N) heavy-light stack subtree materializer (depth <= 17 up to 262k seqs!)
#   - Parallel O(N*W) top-down final MSA materialization directly into g_msa_buf
# 100% bit-identical to stock MAFFT 7.526.
.include "defs.inc"

.equ OP_CHUNK_SZ,    4194304        # 4 MiB per-thread op bump arena chunk
.equ MAT_SPLIT_MAX,  256            # max top-level subtrees for parallel final materialization

.section .bss
.balign 64
pg_dfs_leaves:  .skip 8     # u32[N]
pg_l0:          .skip 8     # u32[N-1] : start index in pg_dfs_leaves for step k's left subtree
pg_parent_step: .skip 8     # i32[N-1] : parent step index (-1 for root)
pg_deps:        .skip 8     # u32[N-1] : remaining unfinished children (0..2)
pg_step_ops:    .skip 8     # u8*[N-1]
pg_step_width:  .skip 8     # u32[N-1]
pg_step_prof:   .skip 8     # Profile*[N-1]
pg_heap:        .skip 8     # u32[N] : binary max-heap of ready step IDs
pg_heap_len:    .skip 8
pg_remaining:   .skip 8
.balign 64
pg_lock:        .skip 64    # u32 spinlock
.balign 64
pg_wake_seq:    .skip 64    # u32 futex word
.balign 64
pg_waiters:     .skip 64    # u32 count of sleeping workers

# Parallel final materializer task table (each task = 24 bytes: {i64 node, u64 map_ptr, u64 map_len})
.balign 64
pg_mat_tasks:   .skip 24 * MAT_SPLIT_MAX
pg_mat_ntasks:  .skip 8
pg_mat_mapbuf:  .skip 8
pg_mat_mapsz:   .skip 8
.balign 64
pg_mat_next:    .skip 64

COLD_SECTION
.global prog_run_pass, prog_release_thread_scratch

# =========================================================================
# prog_release_thread_scratch()
# Frees all per-thread DP/FFT/MAT/AUX buffers (reduces RSS between passes).
# =========================================================================
prog_release_thread_scratch:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12, [rip + g_nthreads]
    lea r13, [rip + g_thr_states]
    xor ebx, ebx
.Lprts_l:
    cmp rbx, r12
    jae .Lprts_ret
    mov rdi, [r13 + THR_IJP_PTR]
    mov rsi, [r13 + THR_IJP_CAP]
    call sys_munmap
    mov qword ptr [r13 + THR_IJP_PTR], 0
    mov qword ptr [r13 + THR_IJP_CAP], 0

    mov rdi, [r13 + THR_VEC_PTR]
    mov rsi, [r13 + THR_VEC_CAP]
    call sys_munmap
    mov qword ptr [r13 + THR_VEC_PTR], 0
    mov qword ptr [r13 + THR_VEC_CAP], 0

    mov rdi, [r13 + THR_FFT_PTR]
    mov rsi, [r13 + THR_FFT_CAP]
    call sys_munmap
    mov qword ptr [r13 + THR_FFT_PTR], 0
    mov qword ptr [r13 + THR_FFT_CAP], 0

    mov rdi, [r13 + THR_MAT_PTR]
    mov rsi, [r13 + THR_MAT_CAP]
    call sys_munmap
    mov qword ptr [r13 + THR_MAT_PTR], 0
    mov qword ptr [r13 + THR_MAT_CAP], 0

    mov rdi, [r13 + THR_AUX_PTR]
    mov rsi, [r13 + THR_AUX_CAP]
    call sys_munmap
    mov qword ptr [r13 + THR_AUX_PTR], 0
    mov qword ptr [r13 + THR_AUX_CAP], 0

    # Drain per-thread pooled cached profiles
    mov r14, [r13 + THR_PROF_CNT]
    lea r15, [r13 + THR_PROF_SLOTS]
.Lprts_pf:
    test r14, r14
    jz .Lprts_pf_done
    dec r14
    mov rdi, [r15 + r14*8]
    call prof_free_cached
    jmp .Lprts_pf
.Lprts_pf_done:
    mov qword ptr [r13 + THR_PROF_CNT], 0

    add r13, THR_SIZE
    inc rbx
    jmp .Lprts_l
.Lprts_ret:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

# ---- thr_ensure_mat(rdi=thr, rsi=bytes) -> rax=ptr ----
HOT_SECTION
thr_ensure_mat:
    cmp rsi, [rdi + THR_MAT_CAP]
    jbe .Ltem_ok
    push rdi
    push rsi
    mov rsi, [rdi + THR_MAT_CAP]
    mov rdi, [rdi + THR_MAT_PTR]
    call sys_munmap
    pop rsi
    mov rax, rsi
    shr rax, 2
    add rsi, rax
    cmp rsi, 262144
    jae .Ltem_al
    mov esi, 262144
.Ltem_al:
    add rsi, 4095
    and rsi, -4096
    push rsi
    mov rdi, rsi
    call sys_mmap_anon
    pop rsi
    pop rdi
    mov [rdi + THR_MAT_PTR], rax
    mov [rdi + THR_MAT_CAP], rsi
    ret
.Ltem_ok:
    mov rax, [rdi + THR_MAT_PTR]
    ret

# ---- thr_alloc_ops(rdi=thr, rsi=bytes) -> rax=ptr ----
# Bump allocator in per-thread mmap chunks (freed at end of progressive pass).
thr_alloc_ops:
    add rsi, 7
    and rsi, -8
    mov rax, [rdi + THR_OP_CUR]
    lea rcx, [rax + rsi]
    cmp rcx, [rdi + THR_OP_END]
    ja .Ltao_new
    mov [rdi + THR_OP_CUR], rcx
    ret
.Ltao_new:
    push rdi
    push rsi
    lea rdx, [rsi + 64]
    cmp rdx, OP_CHUNK_SZ
    jae .Ltao_sz_ok
    mov edx, OP_CHUNK_SZ
.Ltao_sz_ok:
    add rdx, 4095
    and rdx, -4096
    push rdx
    mov rdi, rdx
    call sys_mmap_anon
    pop rdx                             # chunk_sz
    pop rsi                             # req_bytes
    pop rdi                             # thr
    # Link chunk into thr->THR_OP_CHUNKS: [0]=next, [8]=sz
    mov rcx, [rdi + THR_OP_CHUNKS]
    mov [rax + 0], rcx
    mov [rax + 8], rdx
    mov [rdi + THR_OP_CHUNKS], rax
    lea rcx, [rax + 16]
    mov [rdi + THR_OP_BASE], rcx
    lea r8, [rcx + rsi]
    mov [rdi + THR_OP_CUR], r8
    lea r8, [rax + rdx]
    mov [rdi + THR_OP_END], r8
    mov rax, rcx
    ret

# =========================================================================
# prog_run_pass()
# Runs complete progressive alignment pass over the current UPGMA guide tree,
# materializes all N aligned sequences into g_msa_buf (width g_msa_width,
# stride g_msa_stride), and frees all per-pass op/profile arenas.
# =========================================================================
COLD_SECTION
prog_run_pass:
    push rbp
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp, 32

    mov r12, [rip + g_nseq]             # N
    cmp r12, 1
    ja .Lprp_multi
    # Degenerate N == 1: copy single sequence directly to g_msa_buf
    mov rax, [rip + g_raw_len]
    mov r13d, dword ptr [rax]           # W = raw_len[0]
    mov [rip + g_msa_width], r13
    lea r14, [r13 + 63]
    and r14, -64
    cmp r14, 64
    jae .Lprp_s1
    mov r14d, 64
.Lprp_s1:
    mov [rip + g_msa_stride], r14
    mov [rip + g_msa_bytes], r14
    mov rdi, r14
    call sys_mmap_anon
    mov [rip + g_msa_buf], rax
    mov rdi, rax
    mov rsi, [rip + g_raw_buf]
    mov rcx, r13
    rep movsb
    jmp .Lprp_ret

.Lprp_multi:
    lea r13, [r12 - 1]                  # nsteps = N - 1

    # Allocate per-pass arrays
    lea rdi, [r12 * 4]
    call sys_mmap_anon
    mov [rip + pg_dfs_leaves], rax

    lea rdi, [r13 * 4]
    call sys_mmap_anon
    mov [rip + pg_l0], rax

    lea rdi, [r13 * 4]
    call sys_mmap_anon
    mov [rip + pg_parent_step], rax

    lea rdi, [r13 * 4]
    call sys_mmap_anon
    mov [rip + pg_deps], rax

    mov rdi, r13
    call sys_mmap_anon
    mov [rip + g_step_fft], rax

    lea rdi, [r13 * 8]
    call sys_mmap_anon
    mov [rip + g_step_prio], rax

    lea rdi, [r13 * 8]
    call sys_mmap_anon
    mov [rip + pg_step_ops], rax

    lea rdi, [r13 * 4]
    call sys_mmap_anon
    mov [rip + pg_step_width], rax

    lea rdi, [r13 * 8]
    call sys_mmap_anon
    mov [rip + pg_step_prof], rax

    lea rdi, [r12 * 4]
    call sys_mmap_anon
    mov [rip + pg_heap], rax

    # 1. Exact persistent fft_try_schedule (disttbfast.c:2850, 2925)
    mov r8, [rip + g_step_im]
    mov r9, [rip + g_step_jm]
    mov r10, [rip + g_step_sz0]
    mov r11, [rip + g_step_sz1]
    mov r14, [rip + g_nlen]             # i32[N] persistent across passes!
    mov r15, [rip + g_step_fft]
    xor ecx, ecx                        # k = 0..nsteps-1
.Lprp_fft_sched:
    cmp rcx, r13
    jae .Lprp_dfs
    mov eax, dword ptr [r8 + rcx*4]     # im
    mov edx, dword ptr [r9 + rcx*4]     # jm
    mov esi, dword ptr [r14 + rax*4]    # nlen[im]
    mov edi, dword ptr [r14 + rdx*4]    # nlen[jm]
    xor ebx, ebx
    cmp esi, dword ptr [r10 + rcx*4]    # nlen[im] > sz0
    jle .Lprp_fs_st
    cmp edi, dword ptr [r11 + rcx*4]    # nlen[jm] > sz1
    jle .Lprp_fs_st
    mov ebx, 1
.Lprp_fs_st:
    mov byte ptr [r15 + rcx], bl
    add esi, edi
    sar esi, 1                          # truncating average (lengths >= 0)
    mov dword ptr [r14 + rax*4], esi
    inc rcx
    jmp .Lprp_fft_sched

.Lprp_dfs:
    # 2. Iterative pre-order DFS on heap stack (O(N), safe for caterpillar depth N)
    lea rdi, [r12 + r12]
    shl rdi, 2
    call sys_mmap_anon
    mov r14, rax                        # stk: u32[2*N]
    mov r8, [rip + g_step_im]
    mov r9, [rip + g_step_jm]
    mov r10, [rip + g_step_c0]
    mov r11, [rip + g_step_c1]
    mov rdi, [rip + pg_dfs_leaves]
    mov rsi, [rip + pg_l0]

    # Push root node = N + (N - 2)
    lea eax, [r12 + r13 - 1]
    mov dword ptr [r14], eax
    mov ebx, 1                          # sp = 1
    xor ebp, ebp                        # out_pos = 0
.Lprp_dfs_l:
    test rbx, rbx
    jz .Lprp_dfs_done
    dec rbx
    mov eax, dword ptr [r14 + rbx*4]    # node
    cmp rax, r12
    jb .Lprp_dfs_leaf
    sub rax, r12                        # step k
    mov dword ptr [rsi + rax*4], ebp    # pg_l0[k] = out_pos
    # Push right child first (LIFO -> left visited first!)
    movsxd rcx, dword ptr [r11 + rax*4] # c1
    test rcx, rcx
    js .Lprp_dfs_rleaf
    add rcx, r12
    jmp .Lprp_dfs_rpush
.Lprp_dfs_rleaf:
    mov ecx, dword ptr [r9 + rax*4]     # jm
.Lprp_dfs_rpush:
    mov dword ptr [r14 + rbx*4], ecx
    inc rbx
    # Push left child
    movsxd rcx, dword ptr [r10 + rax*4] # c0
    test rcx, rcx
    js .Lprp_dfs_lleaf
    add rcx, r12
    jmp .Lprp_dfs_lpush
.Lprp_dfs_lleaf:
    mov ecx, dword ptr [r8 + rax*4]     # im
.Lprp_dfs_lpush:
    mov dword ptr [r14 + rbx*4], ecx
    inc rbx
    jmp .Lprp_dfs_l

.Lprp_dfs_leaf:
    mov dword ptr [rdi + rbp*4], eax
    inc ebp
    jmp .Lprp_dfs_l

.Lprp_dfs_done:
    mov rdi, r14
    lea rsi, [r12 + r12]
    shl rsi, 2
    call sys_munmap

    # 3. Build parent_step, deps, top-down critical-path prio, and initial ready max-heap
    mov r8, [rip + g_parent]
    mov r9, [rip + pg_parent_step]
    mov r10, [rip + pg_deps]
    mov r11, [rip + g_step_c0]
    mov r14, [rip + g_step_c1]
    mov r15, [rip + g_step_prio]
    mov rdi, [rip + g_step_sz0]
    mov rsi, [rip + g_step_sz1]

    # Top-down k = nsteps-1 down to 0 computes exact path-to-root priority
    mov rcx, r13
.Lprp_prio_l:
    dec rcx
    lea rax, [r12 + rcx]                # node N + k
    movsxd rdx, dword ptr [r8 + rax*4]  # parent node (-1 for root)
    mov eax, dword ptr [rdi + rcx*4]
    add eax, dword ptr [rsi + rcx*4]    # work = sz0 + sz1
    test rdx, rdx
    js .Lprp_pr_root
    sub rdx, r12                        # parent_step
    mov dword ptr [r9 + rcx*4], edx
    add rax, [r15 + rdx*8]              # prio[k] = work + prio[parent]
    jmp .Lprp_pr_st
.Lprp_pr_root:
    mov dword ptr [r9 + rcx*4], -1
.Lprp_pr_st:
    mov [r15 + rcx*8], rax
    # Compute deps[k] = (c0 >= 0) + (c1 >= 0)
    xor edx, edx
    cmp dword ptr [r11 + rcx*4], 0
    setge dl
    xor ebx, ebx
    cmp dword ptr [r14 + rcx*4], 0
    setge bl
    add edx, ebx
    mov dword ptr [r10 + rcx*4], edx
    test rcx, rcx
    jnz .Lprp_prio_l

    # Push all initially ready steps (deps == 0) into max-heap
    mov qword ptr [rip + pg_heap_len], 0
    mov [rip + pg_remaining], r13
    mov dword ptr [rip + pg_lock], 0
    mov dword ptr [rip + pg_wake_seq], 0
    mov dword ptr [rip + pg_waiters], 0

    xor ebx, ebx
.Lprp_init_heap:
    cmp rbx, r13
    jae .Lprp_run_dag
    mov r10, [rip + pg_deps]
    cmp dword ptr [r10 + rbx*4], 0
    jne .Lprp_ih_n
    mov rdi, rbx
    call pg_heap_push
.Lprp_ih_n:
    inc rbx
    jmp .Lprp_init_heap

.Lprp_run_dag:
    # 4. Run DAG scheduler across g_nthreads
    lea rdi, [rip + prog_dag_worker]
    xor esi, esi
    mov rdx, [rip + g_nthreads]
    call pool_run

    # Free root's cached profile if any
    mov rax, [rip + pg_step_prof]
    mov rdi, [rax + r13*8 - 8]
    call prof_free_cached

    # 5. Materialize all N aligned sequences in parallel O(N*W) into g_msa_buf
    call prog_materialize_all

    # 6. Free per-pass op bump chunks across all threads
    mov r14, [rip + g_nthreads]
    lea r15, [rip + g_thr_states]
    xor ebx, ebx
.Lprp_free_op_t:
    cmp rbx, r14
    jae .Lprp_free_meta
    mov rbp, [r15 + THR_OP_CHUNKS]
.Lprp_free_op_c:
    test rbp, rbp
    jz .Lprp_free_op_tn
    mov rdi, rbp
    mov rsi, [rbp + 8]                  # chunk_sz
    mov rbp, [rbp + 0]                  # next
    call sys_munmap
    jmp .Lprp_free_op_c
.Lprp_free_op_tn:
    mov qword ptr [r15 + THR_OP_BASE], 0
    mov qword ptr [r15 + THR_OP_CUR], 0
    mov qword ptr [r15 + THR_OP_END], 0
    mov qword ptr [r15 + THR_OP_CHUNKS], 0
    add r15, THR_SIZE
    inc rbx
    jmp .Lprp_free_op_t

.Lprp_free_meta:
    mov rdi, [rip + pg_dfs_leaves]
    lea rsi, [r12 * 4]
    call sys_munmap
    mov rdi, [rip + pg_l0]
    lea rsi, [r13 * 4]
    call sys_munmap
    mov rdi, [rip + pg_parent_step]
    lea rsi, [r13 * 4]
    call sys_munmap
    mov rdi, [rip + pg_deps]
    lea rsi, [r13 * 4]
    call sys_munmap
    mov rdi, [rip + g_step_fft]
    mov rsi, r13
    call sys_munmap
    mov rdi, [rip + g_step_prio]
    lea rsi, [r13 * 8]
    call sys_munmap
    mov rdi, [rip + pg_step_ops]
    lea rsi, [r13 * 8]
    call sys_munmap
    mov rdi, [rip + pg_step_width]
    lea rsi, [r13 * 4]
    call sys_munmap
    mov rdi, [rip + pg_step_prof]
    lea rsi, [r13 * 8]
    call sys_munmap
    mov rdi, [rip + pg_heap]
    lea rsi, [r12 * 4]
    call sys_munmap

.Lprp_ret:
    add rsp, 32
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret

# =========================================================================
# Binary Max-Heap Helpers (called under pg_lock)
# Priority: larger g_step_prio wins; tie-break: smaller step ID wins.
# =========================================================================
HOT_SECTION
# pg_heap_push(rdi=step_id)
pg_heap_push:
    mov r8, [rip + pg_heap]
    mov r9, [rip + g_step_prio]
    mov rcx, [rip + pg_heap_len]        # idx
    lea rax, [rcx + 1]
    mov [rip + pg_heap_len], rax
    mov r10, [r9 + rdi*8]               # prio(step)
.Lphp_up:
    test rcx, rcx
    jz .Lphp_put
    lea rdx, [rcx - 1]
    shr rdx, 1                          # parent
    mov eax, dword ptr [r8 + rdx*4]     # p_step
    mov r11, [r9 + rax*8]               # prio(p_step)
    cmp r10, r11
    jb .Lphp_put
    ja .Lphp_swap
    cmp rdi, rax                        # tie: smaller step wins
    jae .Lphp_put
.Lphp_swap:
    mov dword ptr [r8 + rcx*4], eax
    mov rcx, rdx
    jmp .Lphp_up
.Lphp_put:
    mov dword ptr [r8 + rcx*4], edi
    ret

# pg_heap_pop() -> rax=step_id (requires pg_heap_len > 0)
pg_heap_pop:
    mov r8, [rip + pg_heap]
    mov r9, [rip + g_step_prio]
    mov eax, dword ptr [r8]             # top result
    mov rdx, [rip + pg_heap_len]
    dec rdx
    mov [rip + pg_heap_len], rdx
    test rdx, rdx
    jz .Lphpo_ret
    mov edi, dword ptr [r8 + rdx*4]     # last step
    mov r10, [r9 + rdi*8]               # prio(last)
    xor ecx, ecx                        # idx = 0
.Lphpo_dn:
    lea rsi, [rcx*2 + 1]                # left
    cmp rsi, rdx
    jae .Lphpo_put
    # Pick better child between left (rsi) and right (rsi+1)
    mov r11d, dword ptr [r8 + rsi*4]    # best_child_step
    lea rbx, [rsi + 1]
    cmp rbx, rdx
    jae .Lphpo_cmp
    push rax
    mov eax, dword ptr [r8 + rbx*4]     # right_step
    push rcx
    mov rcx, [r9 + rax*8]               # prio(right)
    cmp rcx, [r9 + r11*8]               # prio(right) vs prio(left)
    jb .Lphpo_kleft
    ja .Lphpo_gright
    cmp eax, r11d
    jae .Lphpo_kleft
.Lphpo_gright:
    mov rsi, rbx
    mov r11d, eax
.Lphpo_kleft:
    pop rcx
    pop rax
.Lphpo_cmp:
    # Compare best_child (r11) vs last (rdi, r10)
    push rbx
    mov rbx, [r9 + r11*8]
    cmp rbx, r10
    jb .Lphpo_pop_put
    ja .Lphpo_move
    cmp r11d, edi
    jae .Lphpo_pop_put
.Lphpo_move:
    pop rbx
    mov dword ptr [r8 + rcx*4], r11d
    mov rcx, rsi
    jmp .Lphpo_dn
.Lphpo_pop_put:
    pop rbx
.Lphpo_put:
    mov dword ptr [r8 + rcx*4], edi
.Lphpo_ret:
    ret

# =========================================================================
# prog_dag_worker(rdi=tid)
# Claims highest-priority ready merge step, executes it, unlocks parent.
# =========================================================================
prog_dag_worker:
    push rbp
    push rbx
    push r12
    push r13
    push r14
    push r15

    mov rax, rdi
    shl rax, 8                          # tid * THR_SIZE (256)
    lea r12, [rip + g_thr_states]
    add r12, rax                        # thr*

.Lpdw_loop:
    # Acquire spinlock
.Lpdw_acq:
    mov eax, 1
    xchg eax, dword ptr [rip + pg_lock]
    test eax, eax
    jz .Lpdw_locked
    pause
    jmp .Lpdw_acq

.Lpdw_locked:
    cmp qword ptr [rip + pg_heap_len], 0
    jne .Lpdw_pop
    cmp qword ptr [rip + pg_remaining], 0
    je .Lpdw_exit_unlock

    # Wait on futex until work arrives or pg_remaining == 0
    mov r13d, dword ptr [rip + pg_wake_seq]
    inc dword ptr [rip + pg_waiters]
    mov dword ptr [rip + pg_lock], 0

    mov eax, SYS_futex
    lea rdi, [rip + pg_wake_seq]
    mov esi, FUTEX_WAIT_PRIV
    mov edx, r13d
    xor r10d, r10d
    xor r8d, r8d
    xor r9d, r9d
    syscall

    # Re-acquire lock to decrement waiters
.Lpdw_acq2:
    mov eax, 1
    xchg eax, dword ptr [rip + pg_lock]
    test eax, eax
    jz .Lpdw_decw
    pause
    jmp .Lpdw_acq2
.Lpdw_decw:
    dec dword ptr [rip + pg_waiters]
    mov dword ptr [rip + pg_lock], 0
    jmp .Lpdw_loop

.Lpdw_exit_unlock:
    mov dword ptr [rip + pg_lock], 0
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret

.Lpdw_pop:
    call pg_heap_pop
    mov r13, rax                        # step k
    mov dword ptr [rip + pg_lock], 0

    # Execute step k completely lock-free!
    mov rdi, r13
    mov rsi, r12
    call prog_run_step

    # Complete step k: decrement pg_remaining and parent deps under lock
.Lpdw_acq3:
    mov eax, 1
    xchg eax, dword ptr [rip + pg_lock]
    test eax, eax
    jz .Lpdw_comp
    pause
    jmp .Lpdw_acq3

.Lpdw_comp:
    xor r14d, r14d                      # need_wake = 0
    dec qword ptr [rip + pg_remaining]
    jnz .Lpdw_chk_par
    mov r14d, 1                         # all done -> wake all sleepers
.Lpdw_chk_par:
    mov rax, [rip + pg_parent_step]
    movsxd rdi, dword ptr [rax + r13*4]
    test rdi, rdi
    js .Lpdw_rel3
    mov rcx, [rip + pg_deps]
    dec dword ptr [rcx + rdi*4]
    jnz .Lpdw_rel3
    call pg_heap_push
    mov r14d, 1
.Lpdw_rel3:
    xor r15d, r15d
    test r14d, r14d
    jz .Lpdw_unlk3
    inc dword ptr [rip + pg_wake_seq]
    mov r15d, dword ptr [rip + pg_waiters]
.Lpdw_unlk3:
    mov dword ptr [rip + pg_lock], 0
    test r15d, r15d
    jz .Lpdw_loop
    mov eax, SYS_futex
    lea rdi, [rip + pg_wake_seq]
    mov esi, FUTEX_WAKE_PRIV
    mov edx, 0x7fffffff
    xor r10d, r10d
    xor r8d, r8d
    xor r9d, r9d
    syscall
    jmp .Lpdw_loop

# =========================================================================
# prog_run_step(rdi=step_k, rsi=thr)
# Executes one progressive merge step (DP or FFT), records step_ops[k] &
# step_width[k], caches blended profile when !fft_step && sz0+sz1 > 20,
# and frees consumed child cached profiles.
# =========================================================================
prog_run_step:
    push rbp
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp, 320
    mov rbp, rsp

    # Frame layout [rbp + ...]:
    # +0   step_k
    # +8   thr
    # +16  c0 (i64, -1 if leaf)
    # +24  c1 (i64, -1 if leaf)
    # +32  im (u64)
    # +40  jm (u64)
    # +48  sz0 (u64)
    # +56  sz1 (u64)
    # +64  len1 (u64)
    # +72  len2 (u64)
    # +80  fft_step (u64: 0 or 1)
    # +88  cached1 (Profile* or 0)
    # +96  cached2 (Profile* or 0)
    # +104 prof1 (Profile*)
    # +112 prof2 (Profile*)
    # +120 eff1 (f64)
    # +128 eff2 (f64)
    # +136 norm_sum1 (f64)
    # +144 norm_sum2 (f64)
    # +152 wn1 (f64*)
    # +160 wn2 (f64*)
    # +168 seq_ptrs1 (u8**)
    # +176 seq_ptrs2 (u8**)
    # +184 out_ops (u8*)
    # +192 op_len (u64)
    # +200..+319 DpArgs (72B) / FftArgs (96B) scratch

    mov [rbp + 0], rdi
    mov [rbp + 8], rsi
    mov r12, rdi                        # k
    mov r13, rsi                        # thr

    # Load step metadata
    mov rax, [rip + g_step_c0]
    movsxd r14, dword ptr [rax + r12*4]
    mov [rbp + 16], r14                 # c0
    mov rax, [rip + g_step_c1]
    movsxd r15, dword ptr [rax + r12*4]
    mov [rbp + 24], r15                 # c1
    mov rax, [rip + g_step_im]
    mov eax, dword ptr [rax + r12*4]
    mov [rbp + 32], rax                 # im
    mov rax, [rip + g_step_jm]
    mov eax, dword ptr [rax + r12*4]
    mov [rbp + 40], rax                 # jm
    mov rax, [rip + g_step_sz0]
    mov eax, dword ptr [rax + r12*4]
    mov [rbp + 48], rax                 # sz0
    mov rax, [rip + g_step_sz1]
    mov eax, dword ptr [rax + r12*4]
    mov [rbp + 56], rax                 # sz1

    mov rax, [rip + g_step_fft]
    movzx eax, byte ptr [rax + r12]
    mov [rbp + 80], rax                 # fft_step

    # Determine len1 and cached1
    test r14, r14
    js .Lprs_l1_leaf
    mov rcx, [rip + pg_step_width]
    mov eax, dword ptr [rcx + r14*4]
    mov [rbp + 64], rax
    mov rcx, [rip + pg_step_prof]
    mov rax, [rcx + r14*8]
    mov [rbp + 88], rax
    jmp .Lprs_chk_c1
.Lprs_l1_leaf:
    mov rcx, [rip + g_raw_len]
    mov rdx, [rbp + 32]
    mov eax, dword ptr [rcx + rdx*4]
    mov [rbp + 64], rax
    mov qword ptr [rbp + 88], 0

.Lprs_chk_c1:
    test r15, r15
    js .Lprs_l2_leaf
    mov rcx, [rip + pg_step_width]
    mov eax, dword ptr [rcx + r15*4]
    mov [rbp + 72], rax
    mov rcx, [rip + pg_step_prof]
    mov rax, [rcx + r15*8]
    mov [rbp + 96], rax
    jmp .Lprs_chk_fast11
.Lprs_l2_leaf:
    mov rcx, [rip + g_raw_len]
    mov rdx, [rbp + 40]
    mov eax, dword ptr [rcx + rdx*4]
    mov [rbp + 72], rax
    mov qword ptr [rbp + 96], 0

.Lprs_chk_fast11:
    # Allocate ops buffer from thread bump arena: max_ops = len1 + len2 + 16
    mov rdi, r13
    mov rsi, [rbp + 64]
    add rsi, [rbp + 72]
    add rsi, 16
    call thr_alloc_ops
    mov [rbp + 184], rax                # out_ops

    # Ultra-fast path: 1-vs-1 non-FFT -> direct dp_pairwise_align11 (zero profile build!)
    cmp qword ptr [rbp + 80], 0
    jne .Lprs_general
    cmp qword ptr [rbp + 48], 1
    jne .Lprs_general
    cmp qword ptr [rbp + 56], 1
    jne .Lprs_general

    mov r8, [rip + g_raw_off]
    mov r9, [rip + g_raw_buf]
    mov rax, [rbp + 32]                 # im
    mov rdi, [r8 + rax*8]
    add rdi, r9                         # seq1
    mov rsi, [rbp + 64]                 # len1
    mov rax, [rbp + 40]                 # jm
    mov rdx, [r8 + rax*8]
    add rdx, r9                         # seq2
    mov rcx, [rbp + 72]                 # len2
    mov r8, r13                         # thr
    mov r9, [rbp + 184]                 # out_ops
    push 0                              # flags = 0 (head_gap=0, tail_gap=0)
    call dp_pairwise_align11
    add rsp, 8
    mov [rbp + 192], rax                # op_len
    jmp .Lprs_commit_ops

.Lprs_general:
    # Determine whether each side can reuse its cached profile (!fft_step && cached != 0)
    # and whether each side needs materialization (child >= 0 && !use_cache)
    xor ebx, ebx                        # use_c1 = 0
    xor edx, edx                        # use_c2 = 0
    cmp qword ptr [rbp + 80], 0
    jne .Lprs_plan_mem
    cmp qword ptr [rbp + 88], 0
    setne bl
    cmp qword ptr [rbp + 96], 0
    setne dl
.Lprs_plan_mem:
    # rbx = use_c1 (0/1), rdx = use_c2 (0/1)
    # need_mat1 = (c0 >= 0 && !use_c1), need_mat2 = (c1 >= 0 && !use_c2)
    xor r8d, r8d                        # need_mat1
    test r14, r14
    js .Lprs_pm2
    test ebx, ebx
    jnz .Lprs_pm2
    mov r8d, 1
.Lprs_pm2:
    xor r9d, r9d                        # need_mat2
    test r15, r15
    js .Lprs_pm_sz
    test edx, edx
    jnz .Lprs_pm_sz
    mov r9d, 1

.Lprs_pm_sz:
    push rbx                            # save use_c1
    push rdx                            # save use_c2
    push r8                             # save need_mat1
    push r9                             # save need_mat2

    # Compute exact bytes needed in THR_MAT_PTR:
    # wn1 (sz0*8) + wn2 (sz1*8) + seq_ptrs1 (sz0*8) + seq_ptrs2 (sz1*8)
    # + (need_mat1 ? sz0*stride1 : 0) + (need_mat2 ? sz1*stride2 : 0)
    # + ((need_mat1|need_mat2) ? 24 * max(len1,len2) * 4 : 0) + 512
    mov rax, [rbp + 48]
    add rax, [rbp + 56]
    shl rax, 4                          # (sz0 + sz1) * 16 (wn + seq_ptrs)
    add rax, 512
    test r8d, r8d
    jz .Lprs_sz_m2
    mov rcx, [rbp + 64]
    add rcx, 15
    and rcx, -16
    imul rcx, [rbp + 48]
    add rax, rcx
.Lprs_sz_m2:
    test r9d, r9d
    jz .Lprs_sz_maps
    mov rcx, [rbp + 72]
    add rcx, 15
    and rcx, -16
    imul rcx, [rbp + 56]
    add rax, rcx
.Lprs_sz_maps:
    mov ecx, r8d
    or ecx, r9d
    jz .Lprs_do_mat_alloc
    mov rcx, [rbp + 64]
    cmp rcx, [rbp + 72]
    cmovb rcx, [rbp + 72]
    imul rcx, 24 * 4                    # 24 map buffers of u32[max_len]
    add rax, rcx
.Lprs_do_mat_alloc:
    mov rdi, r13
    mov rsi, rax
    call thr_ensure_mat
    add rax, 31
    and rax, -32                        # aligned base

    # Carve pointers from THR_MAT_PTR
    mov [rbp + 152], rax                # wn1
    mov rcx, [rbp + 48]
    shl rcx, 3
    add rax, rcx
    mov [rbp + 160], rax                # wn2
    mov rcx, [rbp + 56]
    shl rcx, 3
    add rax, rcx
    mov [rbp + 168], rax                # seq_ptrs1
    mov rcx, [rbp + 48]
    shl rcx, 3
    add rax, rcx
    mov [rbp + 176], rax                # seq_ptrs2
    mov rcx, [rbp + 56]
    shl rcx, 3
    add rax, rcx
    add rax, 31
    and rax, -32

    pop r9                              # need_mat2
    pop r8                              # need_mat1
    pop rdx                             # use_c2
    pop rbx                             # use_c1

    # Save rows1/rows2/maps_base in r10/r11/rcx via stack
    mov r10, rax                        # rows1
    test r8d, r8d
    jz .Lprs_c_r2
    mov rcx, [rbp + 64]
    add rcx, 15
    and rcx, -16
    imul rcx, [rbp + 48]
    add rax, rcx
    add rax, 31
    and rax, -32
.Lprs_c_r2:
    mov r11, rax                        # rows2
    test r9d, r9d
    jz .Lprs_c_mp
    mov rcx, [rbp + 72]
    add rcx, 15
    and rcx, -16
    imul rcx, [rbp + 56]
    add rax, rcx
    add rax, 31
    and rax, -32
.Lprs_c_mp:
    # rax = maps_base
    push rbx                            # [rsp+40] use_c1
    push rdx                            # [rsp+32] use_c2
    push r8                             # [rsp+24] need_mat1
    push r9                             # [rsp+16] need_mat2
    push r10                            # [rsp+8]  rows1
    push r11                            # [rsp+0]  rows2
    mov [rbp + 296], rax                # maps_base

    # ---- Compute raw sums eff1/eff2 & normalized weights wn1/wn2 ----
    mov rax, [rip + pg_l0]
    mov r10d, dword ptr [rax + r12*4]   # l0_base
    mov r11, [rip + pg_dfs_leaves]
    mov r8, [rip + g_weights]

    # Side 1: leaves[l0_base .. l0_base + sz0]
    mov rcx, [rbp + 48]                 # sz0
    mov rdi, [rbp + 152]                # wn1
    xorpd xmm0, xmm0                    # eff1 = 0.0
    xor esi, esi
.Lprs_w1s:
    lea rax, [r10 + rsi]
    mov eax, dword ptr [r11 + rax*4]
    movsd xmm1, [r8 + rax*8]
    movsd [rdi + rsi*8], xmm1
    addsd xmm0, xmm1
    inc rsi
    cmp rsi, rcx
    jb .Lprs_w1s
    movsd [rbp + 120], xmm0             # eff1
    xorpd xmm2, xmm2                    # norm_sum1
    ucomisd xmm0, xmm2
    jbe .Lprs_w1_unif
    xor esi, esi
.Lprs_w1n:
    movsd xmm1, [rdi + rsi*8]
    divsd xmm1, xmm0
    movsd [rdi + rsi*8], xmm1
    addsd xmm2, xmm1
    inc rsi
    cmp rsi, rcx
    jb .Lprs_w1n
    jmp .Lprs_w1_done
.Lprs_w1_unif:
    movsd xmm1, [rip + c_one]
    xor esi, esi
.Lprs_w1u:
    movsd [rdi + rsi*8], xmm1
    addsd xmm2, xmm1
    inc rsi
    cmp rsi, rcx
    jb .Lprs_w1u
.Lprs_w1_done:
    movsd [rbp + 136], xmm2             # norm_sum1

    # Side 2: leaves[l0_base + sz0 .. l0_base + sz0 + sz1]
    add r10, [rbp + 48]                 # r0_base
    mov rcx, [rbp + 56]                 # sz1
    mov rdi, [rbp + 160]                # wn2
    xorpd xmm0, xmm0                    # eff2 = 0.0
    xor esi, esi
.Lprs_w2s:
    lea rax, [r10 + rsi]
    mov eax, dword ptr [r11 + rax*4]
    movsd xmm1, [r8 + rax*8]
    movsd [rdi + rsi*8], xmm1
    addsd xmm0, xmm1
    inc rsi
    cmp rsi, rcx
    jb .Lprs_w2s
    movsd [rbp + 128], xmm0             # eff2
    xorpd xmm2, xmm2                    # norm_sum2
    ucomisd xmm0, xmm2
    jbe .Lprs_w2_unif
    xor esi, esi
.Lprs_w2n:
    movsd xmm1, [rdi + rsi*8]
    divsd xmm1, xmm0
    movsd [rdi + rsi*8], xmm1
    addsd xmm2, xmm1
    inc rsi
    cmp rsi, rcx
    jb .Lprs_w2n
    jmp .Lprs_w2_done
.Lprs_w2_unif:
    movsd xmm1, [rip + c_one]
    xor esi, esi
.Lprs_w2u:
    movsd [rdi + rsi*8], xmm1
    addsd xmm2, xmm1
    inc rsi
    cmp rsi, rcx
    jb .Lprs_w2u
.Lprs_w2_done:
    movsd [rbp + 144], xmm2             # norm_sum2

    # ---- Materialize sides if needed (or bind leaf raw pointers) ----
    # Side 1:
    test r14, r14
    jns .Lprs_mat1_chk
    # Leaf im: seq_ptrs1[0] = raw_buf + raw_off[im]
    mov rcx, [rbp + 32]
    mov rax, [rip + g_raw_off]
    mov rax, [rax + rcx*8]
    add rax, [rip + g_raw_buf]
    mov rdi, [rbp + 168]
    mov [rdi], rax
    jmp .Lprs_mat2_chk
.Lprs_mat1_chk:
    cmp qword ptr [rsp + 24], 0         # need_mat1?
    je .Lprs_mat2_chk
    mov rdi, r14                        # root_step = c0
    mov rsi, [rsp + 8]                  # rows1
    mov rdx, [rbp + 168]                # seq_ptrs1
    mov rcx, [rbp + 64]
    add rcx, 15
    and rcx, -16                        # stride1
    mov r8, [rbp + 296]                 # maps_base
    call prog_materialize_subtree

.Lprs_mat2_chk:
    test r15, r15
    jns .Lprs_mat2_int
    mov rcx, [rbp + 40]
    mov rax, [rip + g_raw_off]
    mov rax, [rax + rcx*8]
    add rax, [rip + g_raw_buf]
    mov rdi, [rbp + 176]
    mov [rdi], rax
    jmp .Lprs_build_profs
.Lprs_mat2_int:
    cmp qword ptr [rsp + 16], 0         # need_mat2?
    je .Lprs_build_profs
    mov rdi, r15                        # root_step = c1
    mov rsi, [rsp + 0]                  # rows2
    mov rdx, [rbp + 176]                # seq_ptrs2
    mov rcx, [rbp + 72]
    add rcx, 15
    and rcx, -16                        # stride2
    mov r8, [rbp + 296]                 # maps_base
    call prog_materialize_subtree

.Lprs_build_profs:
    # Allocate THR_AUX_PTR for whichever of prof1 / prof2 is NOT reused from cache
    xor ebx, ebx                        # bytes1
    cmp qword ptr [rsp + 40], 0         # use_c1?
    jne .Lprs_bp_s2
    mov rdi, [rbp + 64]
    call prof_bytes_needed
    mov rbx, rax
.Lprs_bp_s2:
    xor edx, edx                        # bytes2
    cmp qword ptr [rsp + 32], 0         # use_c2?
    jne .Lprs_bp_alloc
    mov rdi, [rbp + 72]
    call prof_bytes_needed
    mov rdx, rax
.Lprs_bp_alloc:
    lea rsi, [rbx + rdx + 128]
    push rbx
    push rdx
    mov rdi, r13
    call thr_ensure_aux
    pop rdx
    pop rbx
    add rax, 63
    and rax, -64
    mov [rbp + 304], rax                # aux_cur

    # Build or bind prof1
    cmp qword ptr [rsp + 40], 0
    je .Lprs_mk_p1
    mov rax, [rbp + 88]
    mov [rbp + 104], rax
    jmp .Lprs_do_p2
.Lprs_mk_p1:
    mov rdi, [rbp + 304]
    mov rsi, [rbp + 64]
    xor edx, edx
    call prof_init_in_buf
    mov [rbp + 104], rax
    add [rbp + 304], rbx
    mov rdi, rax
    mov rsi, [rbp + 168]                # seq_ptrs1
    mov rdx, [rbp + 152]                # wn1
    mov rcx, [rbp + 48]                 # sz0
    mov r8, [rbp + 64]                  # len1
    call prof_build_from_seqs

.Lprs_do_p2:
    cmp qword ptr [rsp + 32], 0
    je .Lprs_mk_p2
    mov rax, [rbp + 96]
    mov [rbp + 112], rax
    jmp .Lprs_dispatch
.Lprs_mk_p2:
    mov rdi, [rbp + 304]
    mov rsi, [rbp + 72]
    xor edx, edx
    call prof_init_in_buf
    mov [rbp + 112], rax
    mov rdi, rax
    mov rsi, [rbp + 176]                # seq_ptrs2
    mov rdx, [rbp + 160]                # wn2
    mov rcx, [rbp + 56]                 # sz1
    mov r8, [rbp + 72]                  # len2
    call prof_build_from_seqs

.Lprs_dispatch:
    add rsp, 48                         # pop the 6 saved flags/ptrs

    cmp qword ptr [rbp + 80], 0
    jne .Lprs_call_fft

    # Non-FFT profile-profile DP (A__align, flags=0, head/tail=1.0)
    lea rdi, [rbp + 200]
    mov rax, [rbp + 104]
    mov [rdi + 0], rax                  # DP_PROF1
    mov rax, [rbp + 112]
    mov [rdi + 8], rax                  # DP_PROF2
    mov [rdi + 16], r13                 # DP_THR
    mov rax, [rbp + 184]
    mov [rdi + 24], rax                 # DP_OUT_OPS
    mov qword ptr [rdi + 32], 0         # DP_FLAGS = 0 (outgap=0)
    mov rax, [rip + c_one]
    mov [rdi + 40], rax                 # DP_HEAD1 = 1.0
    mov [rdi + 48], rax                 # DP_HEAD2 = 1.0
    mov [rdi + 56], rax                 # DP_TAIL1 = 1.0
    mov [rdi + 64], rax                 # DP_TAIL2 = 1.0
    call dp_profile_align
    mov [rbp + 192], rax                # op_len

    # Cache blended profile when !fft_step && sz0 + sz1 > 20 && eff1 + eff2 > 0.0
    mov rax, [rbp + 48]
    add rax, [rbp + 56]
    cmp rax, 20
    jbe .Lprs_free_children
    movsd xmm2, [rbp + 120]             # eff1
    movsd xmm3, [rbp + 128]             # eff2
    movapd xmm4, xmm2
    addsd xmm4, xmm3                    # total_eff
    xorpd xmm5, xmm5
    ucomisd xmm4, xmm5
    jbe .Lprs_free_children

    # Allocate cached profile for step k (per-thread pooled — zero syscalls!)
    mov rdi, [rbp + 192]
    mov rsi, r13
    call prof_alloc_cached_thr
    mov rbx, rax
    # blend_eff1 = norm_sum1 * eff1 / total_eff (exact MAFFT order!)
    movsd xmm0, [rbp + 136]
    mulsd xmm0, [rbp + 120]
    movsd xmm4, [rbp + 120]
    addsd xmm4, [rbp + 128]
    divsd xmm0, xmm4
    movsd xmm1, [rbp + 144]
    mulsd xmm1, [rbp + 128]
    divsd xmm1, xmm4

    mov rdi, rbx
    mov rsi, [rbp + 104]
    mov rdx, [rbp + 112]
    mov rcx, [rbp + 184]
    mov r8, [rbp + 192]
    call prof_blend_exact
    mov rax, [rip + pg_step_prof]
    mov [rax + r12*8], rbx
    jmp .Lprs_free_children

.Lprs_call_fft:
    lea rdi, [rbp + 200]
    mov rax, [rbp + 168]
    mov [rdi + 0], rax                  # FFT_SEQS1
    mov rax, [rbp + 176]
    mov [rdi + 8], rax                  # FFT_SEQS2
    mov rax, [rbp + 152]
    mov [rdi + 16], rax                 # FFT_EFF1
    mov rax, [rbp + 160]
    mov [rdi + 24], rax                 # FFT_EFF2
    mov rax, [rbp + 48]
    mov [rdi + 32], rax                 # FFT_CLUS1
    mov rax, [rbp + 56]
    mov [rdi + 40], rax                 # FFT_CLUS2
    mov rax, [rbp + 64]
    mov [rdi + 48], rax                 # FFT_LEN1
    mov rax, [rbp + 72]
    mov [rdi + 56], rax                 # FFT_LEN2
    mov rax, [rbp + 104]
    mov [rdi + 64], rax                 # FFT_PROF1
    mov rax, [rbp + 112]
    mov [rdi + 72], rax                 # FFT_PROF2
    mov [rdi + 80], r13                 # FFT_THR
    mov rax, [rbp + 184]
    mov [rdi + 88], rax                 # FFT_OUT_OPS
    call fft_align
    mov [rbp + 192], rax

.Lprs_free_children:
    mov rdi, [rbp + 88]
    mov rsi, r13
    call prof_free_cached_thr
    mov rdi, [rbp + 96]
    mov rsi, r13
    call prof_free_cached_thr
    test r14, r14
    js .Lprs_fc2
    mov rax, [rip + pg_step_prof]
    mov qword ptr [rax + r14*8], 0
.Lprs_fc2:
    test r15, r15
    js .Lprs_commit_ops
    mov rax, [rip + pg_step_prof]
    mov qword ptr [rax + r15*8], 0

.Lprs_commit_ops:
    # Roll back unused op arena tail & store pg_step_ops[k], pg_step_width[k]
    mov rax, [rbp + 184]                # out_ops
    mov rcx, [rbp + 192]                # op_len
    lea rdx, [rcx + 7]
    and rdx, -8
    add rdx, rax
    mov [r13 + THR_OP_CUR], rdx

    mov r8, [rip + pg_step_ops]
    mov [r8 + r12*8], rax
    mov r8, [rip + pg_step_width]
    mov dword ptr [r8 + r12*4], ecx

    add rsp, 320
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret

# =========================================================================
# prog_materialize_subtree(rdi=root_step, rsi=rows_buf, rdx=seq_ptrs, rcx=stride, r8=maps_base)
# Heavy-light O(log N) stack materializer (at most 18 live map buffers for ANY tree!).
# Writes rows in exact DFS member order [0..sz-1] and populates seq_ptrs[0..sz-1].
# =========================================================================
prog_materialize_subtree:
    push rbp
    push rbx
    push r12
    push r13
    push r14
    push r15
    # Stack frame for at most 24 saved frames (24 * 24 = 576 bytes) + 64 locals
    sub rsp, 640
    mov rbp, rsp
    # [rbp+0]=rows_buf, [rbp+8]=seq_ptrs, [rbp+16]=stride, [rbp+24]=maps_base,
    # [rbp+32]=W_sub, [rbp+40]=map_stride_bytes (W_sub*4), [rbp+48]=N
    # Stack frames at [rbp+64 + sp*24]: {+0=node(u64), +8=off(u64), +16=buf_id(u64)}

    mov [rbp + 0], rsi
    mov [rbp + 8], rdx
    mov [rbp + 16], rcx
    mov [rbp + 24], r8
    mov rax, [rip + pg_step_width]
    mov eax, dword ptr [rax + rdi*4]
    mov [rbp + 32], rax                 # W_sub
    shl rax, 2
    mov [rbp + 40], rax                 # map_stride_bytes
    mov r12, [rip + g_nseq]
    mov [rbp + 48], r12

    # Initialize buffer 0 with identity map [0..W_sub-1]
    mov r9, r8                          # maps[0]
    mov rcx, [rbp + 32]
    xor eax, eax
.Lpms_id:
    mov dword ptr [r9 + rax*4], eax
    inc eax
    cmp rax, rcx
    jb .Lpms_id

    # free_mask in r15d: bits 1..23 set (buf 0 in use -> bit 0 clear)
    mov r15d, 0x00fffffe
    xor r14d, r14d                      # sp = 0
    lea r12, [r12 + rdi]                # cur_node = N + root_step
    xor r13d, r13d                      # cur_off = 0
    xor ebx, ebx                        # cur_buf = 0

.Lpms_loop:
    cmp r12, [rbp + 48]
    jb .Lpms_leaf

    # Internal node: step s = cur_node - N
    mov r8, r12
    sub r8, [rbp + 48]                  # s
    mov rax, [rip + g_step_sz0]
    mov r9d, dword ptr [rax + r8*4]     # sz0
    mov rax, [rip + g_step_sz1]
    mov r10d, dword ptr [rax + r8*4]    # sz1

    # Child node IDs: left (rdi), right (rsi)
    mov rax, [rip + g_step_c0]
    movsxd rdi, dword ptr [rax + r8*4]
    test rdi, rdi
    js .Lpms_cl_leaf
    add rdi, [rbp + 48]
    jmp .Lpms_cr_chk
.Lpms_cl_leaf:
    mov rax, [rip + g_step_im]
    mov edi, dword ptr [rax + r8*4]
.Lpms_cr_chk:
    mov rax, [rip + g_step_c1]
    movsxd rsi, dword ptr [rax + r8*4]
    test rsi, rsi
    js .Lpms_cr_leaf
    add rsi, [rbp + 48]
    jmp .Lpms_split
.Lpms_cr_leaf:
    mov rax, [rip + g_step_jm]
    mov esi, dword ptr [rax + r8*4]

.Lpms_split:
    # Allocate a free map buffer for the LARGER child
    bsf eax, r15d                       # big_buf = lowest free bit
    btr r15d, eax                       # mark busy
    mov rcx, rax                        # big_buf

    # Compute ptrs: cur_map = maps[cur_buf], big_map = maps[big_buf]
    mov r11, rbx
    imul r11, [rbp + 40]
    add r11, [rbp + 24]                 # cur_map (source & in-place small dst)
    mov rdx, rcx
    imul rdx, [rbp + 40]
    add rdx, [rbp + 24]                 # big_map

    # Load ops & W_s for step s
    push rdi                            # save left_node
    push rsi                            # save right_node
    mov rax, [rip + pg_step_ops]
    mov rsi, [rax + r8*8]               # ops
    mov rax, [rip + pg_step_width]
    mov edi, dword ptr [rax + r8*4]     # W_s

    cmp r9, r10
    jb .Lpms_right_bigger

    # Left is larger (sz0 >= sz1): big=Left (keep != OP_INSERT), small=Right (keep != OP_DELETE)
    push rcx                            # big_buf
    xor eax, eax                        # c = 0
    xor r8d, r8d                        # wl = 0 (big_map)
    xor ecx, ecx                        # wr = 0 (cur_map in-place)
    LOOP_ALIGN
.Lpms_fl_l:
    cmp rax, rdi
    jae .Lpms_fl_done
    movzx r10d, byte ptr [rsi + rax]
    mov r12d, dword ptr [r11 + rax*4]
    cmp r10b, OP_INSERT
    je .Lpms_fl_r
    mov dword ptr [rdx + r8*4], r12d
    inc r8
.Lpms_fl_r:
    cmp r10b, OP_DELETE
    je .Lpms_fl_n
    mov dword ptr [r11 + rcx*4], r12d
    inc rcx
.Lpms_fl_n:
    inc rax
    jmp .Lpms_fl_l
.Lpms_fl_done:
    pop rcx                             # big_buf
    pop rsi                             # right_node (small)
    pop rdi                             # left_node (big)
    # Push (left_node, cur_off, big_buf) onto stack
    imul rax, r14, 24
    mov [rbp + 64 + rax], rdi
    mov [rbp + 64 + rax + 8], r13
    mov [rbp + 64 + rax + 16], rcx
    inc r14
    # Tail-loop into Right (right_node, cur_off + sz0, cur_buf)
    mov r12, rsi
    add r13, r9
    jmp .Lpms_loop

.Lpms_right_bigger:
    # Right is larger (sz1 > sz0): big=Right (keep != OP_DELETE), small=Left (keep != OP_INSERT)
    push rcx                            # big_buf
    xor eax, eax
    xor r8d, r8d                        # wr = 0 (big_map)
    xor ecx, ecx                        # wl = 0 (cur_map in-place)
    LOOP_ALIGN
.Lpms_fr_l:
    cmp rax, rdi
    jae .Lpms_fr_done
    movzx r10d, byte ptr [rsi + rax]
    mov r12d, dword ptr [r11 + rax*4]
    cmp r10b, OP_DELETE
    je .Lpms_fr_l2
    mov dword ptr [rdx + r8*4], r12d
    inc r8
.Lpms_fr_l2:
    cmp r10b, OP_INSERT
    je .Lpms_fr_n
    mov dword ptr [r11 + rcx*4], r12d
    inc rcx
.Lpms_fr_n:
    inc rax
    jmp .Lpms_fr_l
.Lpms_fr_done:
    pop rcx                             # big_buf
    pop rsi                             # right_node (big)
    pop rdi                             # left_node (small)
    # Push (right_node, cur_off + sz0, big_buf) onto stack
    imul rax, r14, 24
    mov [rbp + 64 + rax], rsi
    lea r10, [r13 + r9]
    mov [rbp + 64 + rax + 8], r10
    mov [rbp + 64 + rax + 16], rcx
    inc r14
    # Tail-loop into Left (left_node, cur_off, cur_buf)
    mov r12, rdi
    jmp .Lpms_loop

.Lpms_leaf:
    # Scatter raw sequence r12 into rows_buf[cur_off * stride] using maps[cur_buf]
    mov rdi, r13
    imul rdi, [rbp + 16]
    add rdi, [rbp + 0]                  # dst_row
    mov rax, [rbp + 8]                  # seq_ptrs
    mov [rax + r13*8], rdi

    # Fill W_sub bytes with '-'
    push rdi
    mov rcx, [rbp + 32]
    mov al, '-'
    rep stosb
    pop rdi

    # Scatter raw residues
    mov r8, [rip + g_raw_len]
    mov ecx, dword ptr [r8 + r12*4]     # raw_len
    mov r8, [rip + g_raw_off]
    mov rsi, [r8 + r12*8]
    add rsi, [rip + g_raw_buf]          # raw_seq
    mov r11, rbx
    imul r11, [rbp + 40]
    add r11, [rbp + 24]                 # cur_map
    xor edx, edx
    LOOP_ALIGN
.Lpms_scat:
    cmp rdx, rcx
    jae .Lpms_pop
    mov eax, dword ptr [r11 + rdx*4]
    mov r8b, byte ptr [rsi + rdx]
    mov byte ptr [rdi + rax], r8b
    inc rdx
    jmp .Lpms_scat

.Lpms_pop:
    # Release cur_buf back to free_mask
    bts r15d, ebx
    test r14, r14
    jz .Lpms_done
    dec r14
    imul rax, r14, 24
    mov r12, [rbp + 64 + rax]
    mov r13, [rbp + 64 + rax + 8]
    mov rbx, [rbp + 64 + rax + 16]
    jmp .Lpms_loop

.Lpms_done:
    add rsp, 640
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret

# =========================================================================
# prog_materialize_all()
# Allocates g_msa_buf (N * g_msa_stride) and fills all N final aligned
# sequences in input order in parallel O(N*W) via top-tree splitting +
# heavy-light O(log N) stack materializer!
# =========================================================================
COLD_SECTION
prog_materialize_all:
    push rbp
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp, 32

    mov r12, [rip + g_nseq]             # N
    mov rax, [rip + pg_step_width]
    mov r13d, dword ptr [rax + r12*4 - 8] # W = step_width[N-2]
    mov [rip + g_msa_width], r13

    lea r14, [r13 + 63]
    and r14, -64
    cmp r14, 64
    jae .Lpma_st_ok
    mov r14d, 64
.Lpma_st_ok:
    mov [rip + g_msa_stride], r14
    mov rax, r12
    imul rax, r14
    mov [rip + g_msa_bytes], rax
    mov rdi, rax
    call sys_mmap_anon
    mov [rip + g_msa_buf], rax

    # Target task count = min(MAT_SPLIT_MAX, max(1, 4 * g_nthreads))
    mov r15, [rip + g_nthreads]
    shl r15, 2
    cmp r15, MAT_SPLIT_MAX
    jbe .Lpma_nt_ok
    mov r15d, MAT_SPLIT_MAX
.Lpma_nt_ok:

    # Allocate map pool for top-level tasks: MAT_SPLIT_MAX * W * 4 bytes
    mov rax, r13
    shl rax, 2
    imul rax, MAT_SPLIT_MAX
    add rax, 4095
    and rax, -4096
    mov [rip + pg_mat_mapsz], rax
    mov rdi, rax
    call sys_mmap_anon
    mov [rip + pg_mat_mapbuf], rax

    # Task 0 = root (N + N - 2), identity map [0..W-1]
    mov rdi, rax
    xor ecx, ecx
.Lpma_id:
    mov dword ptr [rdi + rcx*4], ecx
    inc ecx
    cmp rcx, r13
    jb .Lpma_id

    lea r8, [rip + pg_mat_tasks]
    lea rax, [r12 + r12 - 2]
    mov [r8 + 0], rax                   # node
    mov [r8 + 8], rdi                   # map_ptr
    mov [r8 + 16], r13                  # map_len
    mov ebx, 1                          # ntasks = 1

    # Repeatedly split the largest internal task until ntasks >= target or all leaves
.Lpma_split_loop:
    cmp rbx, r15
    jae .Lpma_run
    # Find internal task with largest subtree size
    mov r9, -1                          # best_idx
    xor r10d, r10d                      # best_sz
    xor ecx, ecx
    mov r11, [rip + g_step_sz0]
    mov rdi, [rip + g_step_sz1]
.Lpma_find:
    cmp rcx, rbx
    jae .Lpma_found
    imul rax, rcx, 24
    mov rdx, [r8 + rax]                 # node
    cmp rdx, r12
    jb .Lpma_fn
    sub rdx, r12                        # step s
    mov esi, dword ptr [r11 + rdx*4]
    add esi, dword ptr [rdi + rdx*4]
    cmp rsi, r10
    jbe .Lpma_fn
    mov r10, rsi
    mov r9, rcx
.Lpma_fn:
    inc rcx
    jmp .Lpma_find

.Lpma_found:
    test r9, r9
    js .Lpma_run                        # no internal tasks left
    cmp r10, 64
    jb .Lpma_run                        # small enough already

    # Split task r9: replace slot r9 with Left (in-place map), append Right at slot rbx
    imul r14, r9, 24
    mov rdx, [r8 + r14]                 # node
    sub rdx, r12                        # step s
    mov r11, [r8 + r14 + 8]             # src_map (becomes left_map in-place!)
    mov rdi, [r8 + r14 + 16]            # W_s

    # dst right_map = pg_mat_mapbuf + rbx * W * 4
    mov rax, r13
    shl rax, 2
    imul rax, rbx
    add rax, [rip + pg_mat_mapbuf]      # right_map
    mov r10, rax

    mov rax, [rip + pg_step_ops]
    mov rsi, [rax + rdx*8]              # ops
    xor ecx, ecx                        # c = 0
    xor eax, eax                        # wl = 0
    xor ebp, ebp                        # wr = 0
.Lpma_sp_f:
    cmp rcx, rdi
    jae .Lpma_sp_fd
    push rdx
    movzx edx, byte ptr [rsi + rcx]
    mov r9d, dword ptr [r11 + rcx*4]
    cmp dl, OP_INSERT
    je .Lpma_sp_r
    mov dword ptr [r11 + rax*4], r9d
    inc rax
.Lpma_sp_r:
    cmp dl, OP_DELETE
    je .Lpma_sp_n
    mov dword ptr [r10 + rbp*4], r9d
    inc rbp
.Lpma_sp_n:
    pop rdx
    inc rcx
    jmp .Lpma_sp_f

.Lpma_sp_fd:
    # Child IDs
    mov rcx, [rip + g_step_c0]
    movsxd r9, dword ptr [rcx + rdx*4]
    test r9, r9
    js .Lpma_sl_l
    add r9, r12
    jmp .Lpma_sl_s
.Lpma_sl_l:
    mov rcx, [rip + g_step_im]
    mov r9d, dword ptr [rcx + rdx*4]
.Lpma_sl_s:
    mov [r8 + r14 + 0], r9              # left node
    mov [r8 + r14 + 16], rax            # wl

    mov rcx, [rip + g_step_c1]
    movsxd r9, dword ptr [rcx + rdx*4]
    test r9, r9
    js .Lpma_sr_l
    add r9, r12
    jmp .Lpma_sr_s
.Lpma_sr_l:
    mov rcx, [rip + g_step_jm]
    mov r9d, dword ptr [rcx + rdx*4]
.Lpma_sr_s:
    imul rsi, rbx, 24
    mov [r8 + rsi + 0], r9              # right node
    mov [r8 + rsi + 8], r10             # right_map
    mov [r8 + rsi + 16], rbp            # wr
    inc rbx
    jmp .Lpma_split_loop

.Lpma_run:
    mov [rip + pg_mat_ntasks], rbx
    mov qword ptr [rip + pg_mat_next], 0
    lea rdi, [rip + prog_mat_all_worker]
    xor esi, esi
    mov rdx, [rip + g_nthreads]
    call pool_run

    mov rdi, [rip + pg_mat_mapbuf]
    mov rsi, [rip + pg_mat_mapsz]
    call sys_munmap

    add rsp, 32
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret

# =========================================================================
# prog_mat_all_worker(rdi=tid)
# Runs heavy-light O(log N) stack materializer writing directly to g_msa_buf[leaf].
# =========================================================================
HOT_SECTION
prog_mat_all_worker:
    push rbp
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp, 640
    mov rbp, rsp

    # Reuse thr->THR_MAT_PTR for 24 map buffers of W * 4 bytes
    mov rax, rdi
    shl rax, 8
    lea r12, [rip + g_thr_states]
    add r12, rax                        # thr
    mov r13, [rip + g_msa_width]        # W
    lea rsi, [r13 * 4]
    mov [rbp + 40], rsi                 # map_stride_bytes
    imul rsi, 24
    add rsi, 256
    mov rdi, r12
    call thr_ensure_mat
    add rax, 31
    and rax, -32
    mov [rbp + 24], rax                 # maps_base
    mov [rbp + 32], r13                 # W
    mov rax, [rip + g_nseq]
    mov [rbp + 48], rax                 # N
    mov rax, [rip + g_msa_buf]
    mov [rbp + 0], rax
    mov rax, [rip + g_msa_stride]
    mov [rbp + 16], rax

.Lpmaw_claim:
    mov rax, 1
    lock xadd qword ptr [rip + pg_mat_next], rax
    cmp rax, [rip + pg_mat_ntasks]
    jae .Lpmaw_done

    lea r8, [rip + pg_mat_tasks]
    imul rax, rax, 24
    mov r12, [r8 + rax + 0]             # cur_node
    mov rsi, [r8 + rax + 8]             # init_map_ptr
    mov rcx, [r8 + rax + 16]            # init_map_len
    mov rdi, [rbp + 24]                 # maps[0]
    rep movsd

    mov r15d, 0x00fffffe                # free_mask (buf 0 busy)
    xor r14d, r14d                      # sp = 0
    xor ebx, ebx                        # cur_buf = 0

.Lpmaw_loop:
    cmp r12, [rbp + 48]
    jb .Lpmaw_leaf

    mov r8, r12
    sub r8, [rbp + 48]                  # s
    mov rax, [rip + g_step_sz0]
    mov r9d, dword ptr [rax + r8*4]     # sz0
    mov rax, [rip + g_step_sz1]
    mov r10d, dword ptr [rax + r8*4]    # sz1

    mov rax, [rip + g_step_c0]
    movsxd rdi, dword ptr [rax + r8*4]
    test rdi, rdi
    js .Lpmaw_cl_l
    add rdi, [rbp + 48]
    jmp .Lpmaw_cr_c
.Lpmaw_cl_l:
    mov rax, [rip + g_step_im]
    mov edi, dword ptr [rax + r8*4]
.Lpmaw_cr_c:
    mov rax, [rip + g_step_c1]
    movsxd rsi, dword ptr [rax + r8*4]
    test rsi, rsi
    js .Lpmaw_cr_l
    add rsi, [rbp + 48]
    jmp .Lpmaw_sp
.Lpmaw_cr_l:
    mov rax, [rip + g_step_jm]
    mov esi, dword ptr [rax + r8*4]

.Lpmaw_sp:
    bsf eax, r15d
    btr r15d, eax
    mov rcx, rax                        # big_buf
    mov r11, rbx
    imul r11, [rbp + 40]
    add r11, [rbp + 24]                 # cur_map
    mov rdx, rcx
    imul rdx, [rbp + 40]
    add rdx, [rbp + 24]                 # big_map

    push rdi
    push rsi
    mov rax, [rip + pg_step_ops]
    mov rsi, [rax + r8*8]
    mov rax, [rip + pg_step_width]
    mov edi, dword ptr [rax + r8*4]

    cmp r9, r10
    jb .Lpmaw_rbig

    push rcx
    xor eax, eax
    xor r8d, r8d
    xor ecx, ecx
    LOOP_ALIGN
.Lpmaw_fl:
    cmp rax, rdi
    jae .Lpmaw_fld
    movzx r10d, byte ptr [rsi + rax]
    mov r12d, dword ptr [r11 + rax*4]
    cmp r10b, OP_INSERT
    je .Lpmaw_flr
    mov dword ptr [rdx + r8*4], r12d
    inc r8
.Lpmaw_flr:
    cmp r10b, OP_DELETE
    je .Lpmaw_fln
    mov dword ptr [r11 + rcx*4], r12d
    inc rcx
.Lpmaw_fln:
    inc rax
    jmp .Lpmaw_fl
.Lpmaw_fld:
    pop rcx
    pop rsi
    pop rdi
    imul rax, r14, 16
    mov [rbp + 64 + rax], rdi
    mov [rbp + 64 + rax + 8], rcx
    inc r14
    mov r12, rsi
    jmp .Lpmaw_loop

.Lpmaw_rbig:
    push rcx
    xor eax, eax
    xor r8d, r8d
    xor ecx, ecx
    LOOP_ALIGN
.Lpmaw_fr:
    cmp rax, rdi
    jae .Lpmaw_frd
    movzx r10d, byte ptr [rsi + rax]
    mov r12d, dword ptr [r11 + rax*4]
    cmp r10b, OP_DELETE
    je .Lpmaw_frl
    mov dword ptr [rdx + r8*4], r12d
    inc r8
.Lpmaw_frl:
    cmp r10b, OP_INSERT
    je .Lpmaw_frn
    mov dword ptr [r11 + rcx*4], r12d
    inc rcx
.Lpmaw_frn:
    inc rax
    jmp .Lpmaw_fr
.Lpmaw_frd:
    pop rcx
    pop rsi
    pop rdi
    imul rax, r14, 16
    mov [rbp + 64 + rax], rsi
    mov [rbp + 64 + rax + 8], rcx
    inc r14
    mov r12, rdi
    jmp .Lpmaw_loop

.Lpmaw_leaf:
    # Fill g_msa_buf[leaf * g_msa_stride .. +W] with '-' and scatter raw residues
    mov rdi, r12
    imul rdi, [rbp + 16]
    add rdi, [rbp + 0]
    push rdi
    mov rcx, [rbp + 32]
    mov al, '-'
    rep stosb
    pop rdi

    mov r8, [rip + g_raw_len]
    mov ecx, dword ptr [r8 + r12*4]
    mov r8, [rip + g_raw_off]
    mov rsi, [r8 + r12*8]
    add rsi, [rip + g_raw_buf]
    mov r11, rbx
    imul r11, [rbp + 40]
    add r11, [rbp + 24]
    xor edx, edx
    LOOP_ALIGN
.Lpmaw_scat:
    cmp rdx, rcx
    jae .Lpmaw_pop
    mov eax, dword ptr [r11 + rdx*4]
    mov r8b, byte ptr [rsi + rdx]
    mov byte ptr [rdi + rax], r8b
    inc rdx
    jmp .Lpmaw_scat

.Lpmaw_pop:
    bts r15d, ebx
    test r14, r14
    jz .Lpmaw_claim
    dec r14
    imul rax, r14, 16
    mov r12, [rbp + 64 + rax]
    mov rbx, [rbp + 64 + rax + 8]
    jmp .Lpmaw_loop

.Lpmaw_done:
    add rsp, 640
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret

.section .note.GNU-stack,"",@progbits
