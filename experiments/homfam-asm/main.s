# Pure x86-64 ASM Top-Level MAFFT FFT-NS-2 Driver (mafft_main).
# Orchestrates exact stock MAFFT 7.526 FFT-NS-2 pipeline with strict RSS discipline:
#   1. Zero-copy mmap FASTA read + DNA/protein detection
#   2. Pass 1: 6-mer exact distance matrix -> UPGMA tree 1 -> drop dist matrix
#              -> Progressive pass 1 -> drop scratch
#   3. Pass 2..retree: Exact MSA distance matrix -> drop prior MSA & tree
#              -> UPGMA tree r -> drop dist matrix -> Progressive pass r
#   4. 60-col f2cl-exact FASTA output to stdout -> clean thread pool shutdown
.include "defs.inc"

.section .rodata
lbl_fasta:   .asciz "fasta_read"
lbl_kmer:    .asciz "kmer_dist"
lbl_upgma1:  .asciz "upgma_1"
lbl_prog1:   .asciz "prog_1"
lbl_msadist: .asciz "msa_dist"
lbl_upgma2:  .asciz "upgma_2"
lbl_prog2:   .asciz "prog_2"
lbl_write:   .asciz "fasta_write"

.macro PROF_LAP label
    cmp qword ptr [rip + g_profile], 0
    je 1f
    call sys_mono_ns
    mov rsi, rax
    sub rsi, r14
    mov r14, rax
    lea rdi, [rip + \label]
    call sys_prof_emit
1:
.endm

COLD_SECTION
.global mafft_main

mafft_main:
    push rbp
    push rbx
    push r12
    push r13
    push r14

    xor r14d, r14d
    cmp qword ptr [rip + g_profile], 0
    je .Lmm_start
    call sys_mono_ns
    mov r14, rax

.Lmm_start:
    # 1. Read & parse FASTA input
    call fasta_read_input
    PROF_LAP lbl_fasta

    mov r12, [rip + g_nseq]
    cmp r12, 1
    ja .Lmm_multi

    # N == 1 fast path: directly materialize & write
    call prog_run_pass
    call fasta_write_msa
    jmp .Lmm_done

.Lmm_multi:
    # Clamp retree to [1, 3] matching MAFFT scripts/mafft:1840
    mov r13, [rip + g_retree]
    cmp r13, 1
    jae .Lmm_rt_hi
    mov r13d, 1
.Lmm_rt_hi:
    cmp r13, 3
    jbe .Lmm_rt_ok
    mov r13d, 3
.Lmm_rt_ok:
    mov [rip + g_retree], r13

    # Initialize persistent clone+futex thread pool once
    mov rdi, [rip + g_nthreads]
    call pool_init

    # ---- Pass 0: 6-mer exact distance matrix -> UPGMA -> drop dist -> Progressive ----
    call kmer_compute_distances
    PROF_LAP lbl_kmer
    call upgma_build_tree
    PROF_LAP lbl_upgma1

    # Drop Pass-1 distance matrix BEFORE progressive alignment (RSS discipline!)
    mov rdi, [rip + g_dist_ptr]
    mov rsi, [rip + g_dist_bytes]
    call sys_munmap
    mov qword ptr [rip + g_dist_ptr], 0
    mov qword ptr [rip + g_dist_bytes], 0
    mov rdi, [rip + g_row_off]
    lea rsi, [r12 * 8]
    call sys_munmap
    mov qword ptr [rip + g_row_off], 0

    call prog_run_pass
    PROF_LAP lbl_prog1

    # ---- Passes 1 .. retree-1 ----
    mov ebx, 1
.Lmm_retree:
    cmp rbx, r13
    jae .Lmm_finish

    # Free thread scratch & prior tree before allocating Pass-2 distance matrix
    call prog_release_thread_scratch
    call upgma_free_tree

    # Exact MSA distance matrix from previous pass's g_msa_buf
    call msadist_compute_distances
    PROF_LAP lbl_msadist

    # Drop prior pass's MSA immediately before UPGMA
    mov rdi, [rip + g_msa_buf]
    mov rsi, [rip + g_msa_bytes]
    call sys_munmap
    mov qword ptr [rip + g_msa_buf], 0
    mov qword ptr [rip + g_msa_bytes], 0

    # Rebuild UPGMA tree from MSA distances, drop dist matrix, run progressive pass
    call upgma_build_tree
    PROF_LAP lbl_upgma2

    mov rdi, [rip + g_dist_ptr]
    mov rsi, [rip + g_dist_bytes]
    call sys_munmap
    mov qword ptr [rip + g_dist_ptr], 0
    mov qword ptr [rip + g_dist_bytes], 0
    mov rdi, [rip + g_row_off]
    lea rsi, [r12 * 8]
    call sys_munmap
    mov qword ptr [rip + g_row_off], 0

    call prog_run_pass
    PROF_LAP lbl_prog2

    inc rbx
    jmp .Lmm_retree

.Lmm_finish:
    call prog_release_thread_scratch
    call upgma_free_tree
    call pool_destroy
    call fasta_write_msa
    PROF_LAP lbl_write

    # Cleanly release final MSA buffer
    mov rdi, [rip + g_msa_buf]
    mov rsi, [rip + g_msa_bytes]
    call sys_munmap

.Lmm_done:
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret

.section .note.GNU-stack,"",@progbits
