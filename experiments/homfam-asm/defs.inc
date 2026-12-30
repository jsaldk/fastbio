# Shared constants, struct offsets, and section/alignment macros for pure x86-64 ASM MAFFT FFT-NS-2.
# Linux x86-64 ABI, GNU as (.intel_syntax noprefix). ZERO libc/C/Rust dependencies.

.intel_syntax noprefix

# ---- Linux x86-64 syscall numbers ----
.equ SYS_read,        0
.equ SYS_write,       1
.equ SYS_close,       3
.equ SYS_fstat,       5
.equ SYS_mmap,        9
.equ SYS_munmap,      11
.equ SYS_sched_yield, 24
.equ SYS_mremap,      25
.equ SYS_madvise,     28
.equ SYS_clone,       56
.equ SYS_exit,        60
.equ SYS_futex,       202
.equ SYS_clock_get,   228
.equ SYS_exit_group,  231
.equ SYS_openat,      257

# ---- Linux constants ----
.equ AT_FDCWD,        -100
.equ O_RDONLY,        0
.equ PROT_READ,       1
.equ PROT_RW,         3
.equ MAP_PRIVATE,     2
.equ MAP_ANON_PRIV,   0x22
.equ MREMAP_MAYMOVE,  1
.equ MADV_DONTNEED,   4
.equ MADV_HUGEPAGE,   14
.equ CLONE_THREAD_FL, 0x350f00
.equ FUTEX_WAIT_PRIV, 128
.equ FUTEX_WAKE_PRIV, 129
.equ STAT_ST_SIZE,    48
.equ MAX_THREADS,     64
.equ WORKER_STACK_SZ, 1048576

# ---- Algorithm constants ----
.equ NALPHA,          26
.equ NALPHA_PAD,      32
.equ KMER_TSIZE_P,    46656
.equ KMER_TSIZE_D,    4096
.equ UPGMA_K,         16
.equ MAX_HDR_LEN,     254
.equ FASTA_WRAP,      60
.equ NKOUHO,          20
.equ MAXSEG,          100000
.equ SEGMENTSIZE,     150

# ---- Alignment opcodes (compact 1-byte per column) ----
.equ OP_MATCH,        1
.equ OP_DELETE,       2   # consumes group1, inserts '-' in group2
.equ OP_INSERT,       3   # inserts '-' in group1, consumes group2

# ---- Profile struct (64 bytes header + contiguous payload) ----
.equ PROF_LEN,        0   # u64: number of columns L
.equ PROF_FREQS,      8   # ptr -> f64[L * 32]
.equ PROF_GAP,        16  # ptr -> f64[L]
.equ PROF_NONGAP,     24  # ptr -> f64[L + 4]
.equ PROF_OG,         32  # ptr -> f64[L + 4]
.equ PROF_FG,         40  # ptr -> f64[L + 4]
.equ PROF_ALLOC_SZ,   48  # u64: mmap size (0 if not owning mmap)
.equ PROF_SIZE,       64

# ---- Per-thread scratch struct (256 bytes, cache-line aligned) ----
.equ THR_TID,         0
.equ THR_IJP_PTR,     8
.equ THR_IJP_CAP,     16  # bytes
.equ THR_VEC_PTR,     24
.equ THR_VEC_CAP,     32  # bytes
.equ THR_FFT_PTR,     40
.equ THR_FFT_CAP,     48  # bytes
.equ THR_MAT_PTR,     56
.equ THR_MAT_CAP,     64  # bytes
.equ THR_OP_BASE,     72
.equ THR_OP_CUR,      80
.equ THR_OP_END,      88
.equ THR_OP_CHUNKS,   96  # linked list head of allocated op chunks
.equ THR_AUX_PTR,     104
.equ THR_AUX_CAP,     112
.equ THR_PROF_CNT,    120  # u64: number of pooled cached profiles (0..15)
.equ THR_PROF_SLOTS,  128  # Profile*[15] (128..247)
.equ THR_PROF_MAX,    15
.equ THR_SIZE,        256

# ---- Code-layout / PGO alignment macros ----
.macro HOT_SECTION
.ifdef PGO_LAYOUT
.section .text.hot,"ax",@progbits
.else
.section .text
.endif
.endm

.macro COLD_SECTION
.ifdef PGO_LAYOUT
.section .text.cold,"ax",@progbits
.else
.section .text
.endif
.endm

.macro LOOP_ALIGN
.ifdef PGO_LAYOUT
.p2align 6
.endif
.endm
