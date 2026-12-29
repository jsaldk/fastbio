# Pure Linux x86-64 system runtime: _start, CLI parsing, CPUID check,
# mmap/THP/munmap/I/O syscalls, and persistent clone+futex thread pool.
.include "defs.inc"

.section .rodata
msg_usage:
    .ascii "usage: mafft_asm [--thread N] [--retree R] [--maxiterate 0] [--quiet] [--amino|--nuc] <input.fa>\n"
.equ len_usage, . - msg_usage
msg_nocpu:
    .ascii "error: CPU requires AVX2 + POPCNT + OSXSAVE\n"
.equ len_nocpu, . - msg_nocpu
msg_err:
    .ascii "error: I/O, memory, or unsupported option\n"
.equ len_err, . - msg_err

opt_thread:     .asciz "--thread"
opt_retree:     .asciz "--retree"
opt_maxiter:    .asciz "--maxiterate"
opt_quiet:      .asciz "--quiet"
opt_amino:      .asciz "--amino"
opt_nuc:        .asciz "--nuc"
opt_auto:       .asciz "--auto"
opt_inputorder: .asciz "--inputorder"
opt_anysymbol:  .asciz "--anysymbol"
opt_profile:    .asciz "--profile"

.section .bss
.balign 64
.global g_nthreads, g_retree, g_is_dna, g_force_type, g_input_path, g_profile
.global g_input_buf, g_input_len, g_input_is_mmap
.global g_nseq, g_max_raw_len, g_min_raw_len
.global g_hdr_ptr, g_hdr_len, g_raw_buf, g_raw_buf_sz, g_raw_off, g_raw_len, g_nlen
.global g_amino_map, g_mat_i32, g_mat_f64, g_fft_f64
.global g_penalty_f64, g_half_penalty_f64, g_fft_winsize, g_fft_thresh_f64, g_penalty_i32
.global g_dist_ptr, g_dist_bytes, g_row_off
.global g_step_im, g_step_jm, g_step_c0, g_step_c1, g_step_sz0, g_step_sz1
.global g_step_len0, g_step_len1, g_parent, g_branch_len, g_weights, g_step_fft, g_step_prio
.global g_msa_buf, g_msa_bytes, g_msa_width, g_msa_stride
.global g_thr_states

g_nthreads:         .skip 8
g_retree:           .skip 8
g_is_dna:           .skip 8
g_force_type:       .skip 8   # 0=auto, 1=protein, 2=dna
g_input_path:       .skip 8
g_profile:          .skip 8
g_input_buf:        .skip 8
g_input_len:        .skip 8
g_input_is_mmap:    .skip 8
g_nseq:             .skip 8
g_max_raw_len:      .skip 8
g_min_raw_len:      .skip 8
g_hdr_ptr:          .skip 8
g_hdr_len:          .skip 8
g_raw_buf:          .skip 8
g_raw_buf_sz:       .skip 8
g_raw_off:          .skip 8
g_raw_len:          .skip 8
g_nlen:             .skip 8

g_amino_map:        .skip 8
g_mat_i32:          .skip 8
g_mat_f64:          .skip 8
g_fft_f64:          .skip 8
g_penalty_f64:      .skip 8
g_half_penalty_f64: .skip 8
g_fft_winsize:      .skip 8
g_fft_thresh_f64:   .skip 8
g_penalty_i32:      .skip 4
                    .skip 4

g_dist_ptr:         .skip 8
g_dist_bytes:       .skip 8
g_row_off:          .skip 8

g_step_im:          .skip 8
g_step_jm:          .skip 8
g_step_c0:          .skip 8
g_step_c1:          .skip 8
g_step_sz0:         .skip 8
g_step_sz1:         .skip 8
g_step_len0:        .skip 8
g_step_len1:        .skip 8
g_parent:           .skip 8
g_branch_len:       .skip 8
g_weights:          .skip 8
g_step_fft:         .skip 8
g_step_prio:        .skip 8

g_msa_buf:          .skip 8
g_msa_bytes:        .skip 8
g_msa_width:        .skip 8
g_msa_stride:       .skip 8

# Thread pool synchronization (cache-line isolated)
.balign 64
pool_epoch:         .skip 64
pool_done:          .skip 64
pool_fn:            .skip 8
pool_ctx:           .skip 8
pool_active:        .skip 4
pool_shutdown:      .skip 4
pool_started:       .skip 4
                    .skip 36
pool_tids:          .skip 4 * MAX_THREADS
pool_stacks:        .skip 8 * MAX_THREADS

.balign 64
g_thr_states:       .skip THR_SIZE * MAX_THREADS

.balign 64
stat_buf:           .skip 160

COLD_SECTION
.global _start
.global die_err, die_usage
.global sys_mmap_anon, sys_munmap, sys_mremap, sys_open_ro, sys_fstat_size, sys_mmap_file, sys_close
.global sys_read_all_fd, sys_write_all, sys_madvise_dontneed
.global pool_init, pool_run, pool_destroy
.global str_eq, parse_u64, sys_mono_ns, sys_prof_emit

_start:
    # Check CPU features: POPCNT (ecx bit 23), OSXSAVE (ecx bit 27), AVX (ecx bit 28)
    mov r12, [rsp]              # argc
    lea r13, [rsp + 8]          # argv
    and rsp, -16                # ensure 16-byte stack alignment

    mov eax, 1
    cpuid
    mov edx, 0x18800000         # POPCNT | OSXSAVE | AVX
    and ecx, edx
    cmp ecx, edx
    jne .Lnocpu
    xor ecx, ecx
    xgetbv
    and eax, 6                  # XMM + YMM enabled
    cmp eax, 6
    jne .Lnocpu
    mov eax, 7
    xor ecx, ecx
    cpuid
    test ebx, 32                # AVX2 (ebx bit 5)
    jz .Lnocpu

    # Defaults
    mov qword ptr [rip + g_nthreads], 1
    mov qword ptr [rip + g_retree], 2
    mov qword ptr [rip + g_force_type], 0
    mov qword ptr [rip + g_input_path], 0

    # Parse CLI arguments: argv[1..argc-1]
    mov rbx, 1
.Larg_loop:
    cmp rbx, r12
    jae .Larg_done
    mov rdi, [r13 + rbx*8]

    # Check flags starting with '-'
    cmp byte ptr [rdi], '-'
    jne .Larg_positional
    cmp byte ptr [rdi + 1], 0
    je .Larg_stdin

    lea rsi, [rip + opt_thread]
    call str_eq
    test eax, eax
    jnz .Lopt_thread

    mov rdi, [r13 + rbx*8]
    lea rsi, [rip + opt_retree]
    call str_eq
    test eax, eax
    jnz .Lopt_retree

    mov rdi, [r13 + rbx*8]
    lea rsi, [rip + opt_maxiter]
    call str_eq
    test eax, eax
    jnz .Lopt_maxiter

    mov rdi, [r13 + rbx*8]
    lea rsi, [rip + opt_quiet]
    call str_eq
    test eax, eax
    jnz .Larg_next

    mov rdi, [r13 + rbx*8]
    lea rsi, [rip + opt_inputorder]
    call str_eq
    test eax, eax
    jnz .Larg_next

    mov rdi, [r13 + rbx*8]
    lea rsi, [rip + opt_auto]
    call str_eq
    test eax, eax
    jnz .Larg_next

    mov rdi, [r13 + rbx*8]
    lea rsi, [rip + opt_amino]
    call str_eq
    test eax, eax
    jnz .Lopt_amino

    mov rdi, [r13 + rbx*8]
    lea rsi, [rip + opt_nuc]
    call str_eq
    test eax, eax
    jnz .Lopt_nuc

    mov rdi, [r13 + rbx*8]
    lea rsi, [rip + opt_profile]
    call str_eq
    test eax, eax
    jnz .Lopt_profile

    jmp die_usage

.Lopt_thread:
    inc rbx
    cmp rbx, r12
    jae die_usage
    mov rdi, [r13 + rbx*8]
    call parse_u64
    test rax, rax
    jnz .Lthr_nonzero
    mov eax, 1
.Lthr_nonzero:
    cmp rax, MAX_THREADS
    jbe .Lthr_ok
    mov eax, MAX_THREADS
.Lthr_ok:
    mov [rip + g_nthreads], rax
    jmp .Larg_next

.Lopt_retree:
    inc rbx
    cmp rbx, r12
    jae die_usage
    mov rdi, [r13 + rbx*8]
    call parse_u64
    cmp rax, 1
    jae .Lret_lo
    mov eax, 1
.Lret_lo:
    cmp rax, 3
    jbe .Lret_hi
    mov eax, 3
.Lret_hi:
    mov [rip + g_retree], rax
    jmp .Larg_next

.Lopt_maxiter:
    inc rbx
    cmp rbx, r12
    jae die_usage
    mov rdi, [r13 + rbx*8]
    call parse_u64
    # FFT-NS-2 requires --maxiterate 0
    test rax, rax
    jnz die_usage
    jmp .Larg_next

.Lopt_amino:
    mov qword ptr [rip + g_force_type], 1
    jmp .Larg_next

.Lopt_nuc:
    mov qword ptr [rip + g_force_type], 2
    jmp .Larg_next

.Lopt_profile:
    mov qword ptr [rip + g_profile], 1
    jmp .Larg_next

.Larg_stdin:
    mov qword ptr [rip + g_input_path], 0
    jmp .Larg_next

.Larg_positional:
    mov [rip + g_input_path], rdi
.Larg_next:
    inc rbx
    jmp .Larg_loop

.Larg_done:
    # Initialize per-thread state tids
    xor ecx, ecx
    lea rdx, [rip + g_thr_states]
.Linit_thr_st:
    mov [rdx + THR_TID], rcx
    add rdx, THR_SIZE
    inc rcx
    cmp rcx, MAX_THREADS
    jb .Linit_thr_st

    call mafft_main

    xor edi, edi
    mov eax, SYS_exit_group
    syscall
    ud2

.Lnocpu:
    lea rsi, [rip + msg_nocpu]
    mov edx, len_nocpu
    jmp .Ldie_msg
die_usage:
    lea rsi, [rip + msg_usage]
    mov edx, len_usage
    jmp .Ldie_msg
die_err:
    lea rsi, [rip + msg_err]
    mov edx, len_err
.Ldie_msg:
    mov edi, 2
    mov eax, SYS_write
    syscall
    mov edi, 2
    mov eax, SYS_exit_group
    syscall
    ud2

# ---- str_eq(rdi=s1, rsi=s2) -> eax=1 if equal else 0 ----
str_eq:
    xor ecx, ecx
.Lseq_loop:
    movzx eax, byte ptr [rdi + rcx]
    movzx edx, byte ptr [rsi + rcx]
    cmp eax, edx
    jne .Lseq_ne
    test eax, eax
    jz .Lseq_eq
    inc rcx
    jmp .Lseq_loop
.Lseq_eq:
    mov eax, 1
    ret
.Lseq_ne:
    xor eax, eax
    ret

# ---- parse_u64(rdi=str) -> rax ----
parse_u64:
    xor eax, eax
    cmp byte ptr [rdi], 0
    je die_usage
.Lpu_loop:
    movzx ecx, byte ptr [rdi]
    sub ecx, '0'
    cmp ecx, 9
    ja die_usage
    imul rax, rax, 10
    add rax, rcx
    inc rdi
    cmp byte ptr [rdi], 0
    jne .Lpu_loop
    ret

# ---- sys_mmap_anon(rdi=bytes) -> rax=ptr (zero-filled, THP if >= 2 MiB) ----
sys_mmap_anon:
    push rbx
    test rdi, rdi
    jnz .Lma_nz
    mov edi, 4096
.Lma_nz:
    # Page-align up to 4096
    add rdi, 4095
    and rdi, -4096
    mov rbx, rdi
    mov rsi, rdi
    xor edi, edi
    mov edx, PROT_RW
    mov r10d, MAP_ANON_PRIV
    mov r8, -1
    xor r9d, r9d
    mov eax, SYS_mmap
    syscall
    cmp rax, -4095
    jae die_err
    # Request THP for allocations >= 2 MiB
    cmp rbx, 2097152
    jb .Lma_ret
    push rax
    mov rdi, rax
    mov rsi, rbx
    mov edx, MADV_HUGEPAGE
    mov eax, SYS_madvise
    syscall
    pop rax
.Lma_ret:
    pop rbx
    ret

# ---- sys_munmap(rdi=ptr, rsi=bytes) ----
sys_munmap:
    test rdi, rdi
    jz .Lmu_ret
    test rsi, rsi
    jz .Lmu_ret
    add rsi, 4095
    and rsi, -4096
    mov eax, SYS_munmap
    syscall
.Lmu_ret:
    ret

# ---- sys_mremap(rdi=old_ptr, rsi=old_sz, rdx=new_sz) -> rax=new_ptr ----
sys_mremap:
    add rsi, 4095
    and rsi, -4096
    add rdx, 4095
    and rdx, -4096
    mov r10d, MREMAP_MAYMOVE
    mov eax, SYS_mremap
    syscall
    cmp rax, -4095
    jae die_err
    ret

# ---- sys_madvise_dontneed(rdi=ptr, rsi=bytes) ----
sys_madvise_dontneed:
    test rdi, rdi
    jz .Lmd_ret
    test rsi, rsi
    jz .Lmd_ret
    mov edx, MADV_DONTNEED
    mov eax, SYS_madvise
    syscall
.Lmd_ret:
    ret

# ---- sys_mono_ns() -> rax = CLOCK_MONOTONIC nanoseconds ----
sys_mono_ns:
    sub rsp, 24
    mov edi, 1                          # CLOCK_MONOTONIC
    mov rsi, rsp
    mov eax, SYS_clock_get
    syscall
    mov rax, [rsp]
    imul rax, rax, 1000000000
    add rax, [rsp + 8]
    add rsp, 24
    ret

# ---- sys_prof_emit(rdi=label_cstr, rsi=ns) ----
# Prints "[prof] <label>: <ms>.<us3> ms\n" to stderr when g_profile != 0.
sys_prof_emit:
    cmp qword ptr [rip + g_profile], 0
    je .Lpe_ret
    push rbx
    push r12
    sub rsp, 128
    mov r12, rsi                        # ns
    mov rsi, rdi                        # label
    mov rdi, rsp                        # out buf
    mov dword ptr [rdi], 0x6f72705b     # "[pro"
    mov word ptr [rdi + 4], 0x5d66      # "f]"
    mov byte ptr [rdi + 6], ' '
    add rdi, 7
.Lpe_lbl:
    movzx eax, byte ptr [rsi]
    test al, al
    jz .Lpe_col
    mov byte ptr [rdi], al
    inc rsi
    inc rdi
    jmp .Lpe_lbl
.Lpe_col:
    mov word ptr [rdi], 0x203a          # ": "
    add rdi, 2
    # Convert ns -> microseconds = ns / 1000
    mov rax, r12
    xor edx, edx
    mov rcx, 1000
    div rcx                             # rax = us
    xor edx, edx
    div rcx                             # rax = ms, rdx = frac_us (0..999)
    push rdx
    # Format integer ms in rax
    lea r8, [rsp + 96]                  # reverse digit scratch
    mov r9, r8
    mov rcx, 10
.Lpe_d1:
    xor edx, edx
    div rcx
    add dl, '0'
    mov byte ptr [r9], dl
    inc r9
    test rax, rax
    jnz .Lpe_d1
.Lpe_d2:
    dec r9
    mov al, byte ptr [r9]
    mov byte ptr [rdi], al
    inc rdi
    cmp r9, r8
    ja .Lpe_d2
    mov byte ptr [rdi], '.'
    inc rdi
    pop rax                             # frac_us (0..999)
    xor edx, edx
    mov ecx, 100
    div rcx
    add al, '0'
    mov byte ptr [rdi], al
    mov rax, rdx
    xor edx, edx
    mov ecx, 10
    div rcx
    add al, '0'
    add dl, '0'
    mov byte ptr [rdi + 1], al
    mov byte ptr [rdi + 2], dl
    mov dword ptr [rdi + 3], 0x0a736d20 # " ms\n"
    add rdi, 7
    mov rdx, rdi
    sub rdx, rsp                        # len
    mov rsi, rsp
    mov edi, 2
    mov eax, SYS_write
    syscall
    add rsp, 128
    pop r12
    pop rbx
.Lpe_ret:
    ret

# ---- sys_open_ro(rdi=path) -> rax=fd ----
sys_open_ro:
    mov rsi, rdi
    mov edi, AT_FDCWD
    xor edx, edx                # O_RDONLY
    xor r10d, r10d
    mov eax, SYS_openat
    syscall
    test rax, rax
    js die_err
    ret

# ---- sys_fstat_size(rdi=fd) -> rax=size ----
sys_fstat_size:
    lea rsi, [rip + stat_buf]
    mov eax, SYS_fstat
    syscall
    test rax, rax
    js die_err
    mov rax, [rip + stat_buf + STAT_ST_SIZE]
    ret

# ---- sys_mmap_file(rdi=fd, rsi=size) -> rax=ptr ----
sys_mmap_file:
    mov r8, rdi                 # fd
    xor edi, edi                # addr=NULL
    mov edx, PROT_READ
    mov r10d, MAP_PRIVATE
    xor r9d, r9d                # offset=0
    mov eax, SYS_mmap
    syscall
    cmp rax, -4095
    jae die_err
    ret

# ---- sys_close(rdi=fd) ----
sys_close:
    mov eax, SYS_close
    syscall
    ret

# ---- sys_write_all(rdi=fd, rsi=buf, rdx=len) ----
sys_write_all:
    test rdx, rdx
    jz .Lwa_done
.Lwa_loop:
    mov eax, SYS_write
    syscall
    cmp rax, -4                 # EINTR
    je .Lwa_loop
    test rax, rax
    jle die_err
    add rsi, rax
    sub rdx, rax
    jnz .Lwa_loop
.Lwa_done:
    ret

# ---- sys_read_all_fd(rdi=fd) -> rax=buf, rdx=len (reads stream into growable mmap) ----
sys_read_all_fd:
    push rbp
    push rbx
    push r12
    push r13
    push r14
    mov r12, rdi                # fd
    mov r13, 1048576            # cap = 1 MiB
    mov rdi, r13
    call sys_mmap_anon
    mov r14, rax                # buf
    xor ebx, ebx                # len = 0
.Lra_loop:
    mov rdx, r13
    sub rdx, rbx
    cmp rdx, 65536
    jae .Lra_read
    # Double capacity
    mov rdi, r14
    mov rsi, r13
    lea rdx, [r13 * 2]
    call sys_mremap
    mov r14, rax
    shl r13, 1
    mov rdx, r13
    sub rdx, rbx
.Lra_read:
    mov rdi, r12
    lea rsi, [r14 + rbx]
    mov eax, SYS_read
    syscall
    cmp rax, -4
    je .Lra_read
    test rax, rax
    js die_err
    jz .Lra_eof
    add rbx, rax
    jmp .Lra_loop
.Lra_eof:
    mov rax, r14
    mov rdx, rbx
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret

# =========================================================================
# Persistent Futex Thread Pool (clone + FUTEX_WAIT_PRIVATE/FUTEX_WAKE_PRIVATE)
# =========================================================================

# ---- pool_init() : spawns g_nthreads - 1 workers once ----
pool_init:
    push rbx
    push r12
    cmp dword ptr [rip + pool_started], 0
    jne .Lpi_done
    mov rbx, [rip + g_nthreads]
    cmp rbx, 1
    jbe .Lpi_done
    mov dword ptr [rip + pool_epoch], 0
    mov dword ptr [rip + pool_done], 0
    mov dword ptr [rip + pool_shutdown], 0
    mov dword ptr [rip + pool_started], 1
    mov r12d, 1
.Lpi_spawn:
    cmp r12, rbx
    jae .Lpi_done
    mov edi, WORKER_STACK_SZ
    call sys_mmap_anon
    lea rdx, [rip + pool_stacks]
    mov [rdx + r12*8], rax
    lea rsi, [rax + WORKER_STACK_SZ]
    and rsi, -16
    lea rdx, [rip + pool_tids]
    lea rdx, [rdx + r12*4]
    mov r10, rdx
    xor r8d, r8d
    mov edi, CLONE_THREAD_FL
    mov eax, SYS_clone
    syscall
    test rax, rax
    js die_err
    jz .Lpi_child
    inc r12
    jmp .Lpi_spawn
.Lpi_child:
    # Child thread starts here with rsp 16-byte aligned, r12 = tid
    mov rdi, r12
    call pool_worker_loop
    xor edi, edi
    mov eax, SYS_exit
    syscall
    ud2
.Lpi_done:
    pop r12
    pop rbx
    ret

HOT_SECTION
# ---- pool_worker_loop(rdi=tid) ----
pool_worker_loop:
    push rbp
    push rbx
    push r12
    push r13
    push r14
    mov r12, rdi                # tid (1..T-1)
    xor r13d, r13d              # last_epoch = 0
    mov r14, [rip + g_nthreads]
    dec r14                     # target = T - 1
.Lpw_wait:
    mov ecx, 2048
.Lpw_spin:
    mov eax, dword ptr [rip + pool_epoch]
    cmp eax, r13d
    jne .Lpw_wake
    pause
    dec ecx
    jnz .Lpw_spin
    mov eax, dword ptr [rip + pool_epoch]
    cmp eax, r13d
    jne .Lpw_wake
    lea rdi, [rip + pool_epoch]
    mov esi, FUTEX_WAIT_PRIV
    mov edx, r13d
    xor r10d, r10d
    mov eax, SYS_futex
    syscall
    jmp .Lpw_wait
.Lpw_wake:
    mov r13d, eax
    cmp dword ptr [rip + pool_shutdown], 0
    jne .Lpw_exit
    mov eax, dword ptr [rip + pool_active]
    cmp r12, rax
    jae .Lpw_skip
    mov rdi, r12
    mov rsi, [rip + pool_ctx]
    call qword ptr [rip + pool_fn]
.Lpw_skip:
    mov eax, 1
    lock xadd dword ptr [rip + pool_done], eax
    inc eax
    cmp eax, r14d
    jne .Lpw_wait
    lea rdi, [rip + pool_done]
    mov esi, FUTEX_WAKE_PRIV
    mov edx, 1
    mov eax, SYS_futex
    syscall
    jmp .Lpw_wait
.Lpw_exit:
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret

# ---- pool_run(rdi=fn, rsi=ctx, rdx=nactive) ----
# fn signature: void fn(u64 tid, void *ctx)
pool_run:
    push rbx
    push r12
    push r13
    mov rax, [rip + g_nthreads]
    cmp rax, 1
    jbe .Lpr_serial
    cmp rdx, 1
    jbe .Lpr_serial
    cmp dword ptr [rip + pool_started], 0
    je .Lpr_serial
    cmp rdx, rax
    cmova rdx, rax
    mov r12, rdi                # fn
    mov r13, rsi                # ctx
    mov rbx, rax
    dec rbx                     # target = T - 1

    mov [rip + pool_fn], rdi
    mov [rip + pool_ctx], rsi
    mov dword ptr [rip + pool_active], edx
    mov dword ptr [rip + pool_done], 0
    lock add dword ptr [rip + pool_epoch], 1
    lea rdi, [rip + pool_epoch]
    mov esi, FUTEX_WAKE_PRIV
    mov edx, 0x7fffffff
    mov eax, SYS_futex
    syscall

    # Main thread runs tid = 0
    xor edi, edi
    mov rsi, r13
    call r12

    # Wait for all T-1 workers
.Lpr_wait:
    mov ecx, 2048
.Lpr_spin:
    mov eax, dword ptr [rip + pool_done]
    cmp eax, ebx
    je .Lpr_done
    pause
    dec ecx
    jnz .Lpr_spin
    mov eax, dword ptr [rip + pool_done]
    cmp eax, ebx
    je .Lpr_done
    lea rdi, [rip + pool_done]
    mov esi, FUTEX_WAIT_PRIV
    mov edx, eax
    xor r10d, r10d
    mov eax, SYS_futex
    syscall
    jmp .Lpr_wait

.Lpr_serial:
    mov rax, rdi
    xor edi, edi
    call rax
.Lpr_done:
    pop r13
    pop r12
    pop rbx
    ret

COLD_SECTION
# ---- pool_destroy() : cleanly stops worker threads ----
pool_destroy:
    push rbx
    push r12
    cmp dword ptr [rip + pool_started], 0
    je .Lpd_ret
    mov dword ptr [rip + pool_shutdown], 1
    lock add dword ptr [rip + pool_epoch], 1
    lea rdi, [rip + pool_epoch]
    mov esi, FUTEX_WAKE_PRIV
    mov edx, 0x7fffffff
    mov eax, SYS_futex
    syscall
    mov rbx, [rip + g_nthreads]
    mov r12d, 1
.Lpd_join:
    cmp r12, rbx
    jae .Lpd_free
    lea rdi, [rip + pool_tids]
    lea rdi, [rdi + r12*4]
.Lpd_w:
    mov edx, dword ptr [rdi]
    test edx, edx
    jz .Lpd_next
    xor esi, esi                # FUTEX_WAIT (kernel CLEARTID wakes non-private)
    xor r10d, r10d
    mov eax, SYS_futex
    syscall
    jmp .Lpd_w
.Lpd_next:
    inc r12
    jmp .Lpd_join
.Lpd_free:
    mov r12d, 1
.Lpd_unmap:
    cmp r12, rbx
    jae .Lpd_done
    lea rdx, [rip + pool_stacks]
    mov rdi, [rdx + r12*8]
    mov esi, WORKER_STACK_SZ
    call sys_munmap
    inc r12
    jmp .Lpd_unmap
.Lpd_done:
    mov dword ptr [rip + pool_started], 0
.Lpd_ret:
    pop r12
    pop rbx
    ret

.section .note.GNU-stack,"",@progbits
