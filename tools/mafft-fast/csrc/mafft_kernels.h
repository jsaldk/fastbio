/*
 * mafft-fast C SIMD kernels: C ABI shared by the Rust crate, the scalar /
 * AVX2 / AVX-512 CPU units and (by contract) the CUDA unit.
 *
 * Batched all-pairs DP for the L-INS-i (`L__align11`) and G-INS-i
 * (`G__align11`) pairwise stage. One batch = one fixed seq1 against up to
 * LANES different seq2. Every lane executes exactly the scalar recurrence of
 * the Rust/C reference; all scores are exact integers (the caller only uses
 * this path after checking that the matrix, gap penalties and threshold are
 * integral), so the result is bit-identical to the f64 scalar path.
 *
 * Layouts (L = lanes of the chosen ISA, M = max seq2 length in the batch):
 *   a    [n + 1]            alphabet index of seq1[i]; a[n] = Z (zero row)
 *   sp   [A][M + 1][L]      sp[x][j][l] = score(x, seq2_l[j]) for j < m_l,
 *                           0 for j >= m_l, and 0 for x == Z or unscored.
 *   mlen [L]                per-lane seq2 length m_l (0 for an unused lane)
 *   ijp  [n + 1][M + 1][L]  int16 traceback codes (LOCALSTOP = INT16_MIN)
 *   work [4 * (M + 1) * L + (n + 1) * L]  int32 scratch
 */
#ifndef MAFFT_KERNELS_H
#define MAFFT_KERNELS_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define MAFFT_ISA_SCALAR 0
#define MAFFT_ISA_AVX2 1
#define MAFFT_ISA_AVX512 2

#define MAFFT_LOCALSTOP16 ((int16_t)-32768)

/* Best ISA supported by this CPU (runtime CPUID; never SIGILL). */
int mafft_cpu_best_isa(void);
/* Lane count of an ISA (scalar 8, AVX2 8, AVX-512 16). */
int mafft_isa_lanes(int isa);

/* L__align11 batch. Outputs per lane: maxwm, endali, endalj. */
void mafft_local_batch(int isa, int n, int M, const int32_t *a, const int32_t *sp,
                       const int32_t *mlen, int32_t open, int32_t ext, int32_t thr,
                       int16_t *ijp, int32_t *work, int32_t *out_maxwm,
                       int32_t *out_endi, int32_t *out_endj);

/* G__align11 batch (no warp). Output per lane: final wm at (last row, m_l). */
void mafft_global_batch(int isa, int n, int M, const int32_t *a, const int32_t *sp,
                        const int32_t *mlen, int32_t open, int32_t ext, int head_gap,
                        int tail_gap, int16_t *ijp, int32_t *work, int32_t *out_wm);

/* Exact integer `intergroup_score` pairwise kernel (see refinement.rs
 * `pairwise_score`): sum of mtx over residue columns + one gap-open
 * penalty per gap run, with C's run-consumption rule. Sequences are
 * pre-mapped to alphabet indices; GAPCODE marks '-', and unscored residues
 * use an index whose row/column is zero. */
int64_t mafft_pair_score_i32(const uint8_t *s1, const uint8_t *s2, int len,
                             const int32_t *mtx, int stride, int32_t penalty,
                             uint8_t gapcode);

#ifdef __cplusplus
}
#endif

#endif
