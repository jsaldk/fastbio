/* muscle_kernels.h - C ABI between the Rust driver and the C/CUDA kernels. */
#ifndef MUSCLE_KERNELS_H
#define MUSCLE_KERNELS_H

#include <stdint.h>
#include "muscle_core.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct mf_entry {
    float p;
    uint32_t col;
} mf_entry_t;

/* All pairwise sparse posterior matrices (one per unordered pair i<j of the
 * unique sequences, upstream InitPairs order) in CSR form plus their
 * transposes (CSC stored as CSR of the transpose). */
typedef struct mf_sparse_store {
    uint32_t nseq;
    uint64_t npairs;
    const uint32_t *seq_len;     /* [nseq] */
    const uint64_t *row_off;     /* [npairs] start of pair's row offsets in `offsets` (LX+1 entries) */
    const uint64_t *ent_off;     /* [npairs] start of pair's entries in `entries` */
    const uint32_t *offsets;     /* concatenated row offsets (relative to the pair's ent_off) */
    const mf_entry_t *entries;   /* concatenated (p, col) */
    const uint64_t *trow_off;    /* transposes: [npairs] start in `toffsets` (LY+1 entries) */
    const uint32_t *toffsets;
    const mf_entry_t *tentries;  /* (p, row) sorted by col then row; same ent_off as CSR */
} mf_sparse_store_t;

static inline uint64_t mf_pair_index(uint32_t n, uint32_t i, uint32_t j) {
    /* i < j, upstream InitPairs order */
    return (uint64_t)i * n - ((uint64_t)i * (i + 1)) / 2 + (j - i - 1);
}

/* ---- CPU entry points (runtime dispatched: AVX-512 / AVX2+FMA / base) ---- */

/* Returns the ISA level actually used: 0=base, 2=avx2, 3=avx512 */
int mf_cpu_isa(void);
void mf_force_isa(int level);

/* Number of floats of scratch needed by mf_pair_post for one pair. */
uint64_t mf_pair_work_floats(uint32_t lx, uint32_t ly);

/* Pair-HMM forward/backward posterior of one pair (upstream CalcPost +
 * MySparseMx::FromPost + CalcAlnScoreFlat).  Writes row offsets[lx+1] and
 * entries (capacity lx*ly); returns nnz; *ea = EA score / min(lx,ly). */
uint32_t mf_pair_post(const mf_hmm_t *h, const uint8_t *x, uint32_t lx,
                      const uint8_t *y, uint32_t ly, float *work,
                      uint32_t *offsets, mf_entry_t *entries, float *ea);

/* Batched variant for SIMD lanes: computes `count` pairs. Same outputs as
 * repeated mf_pair_post. ent_cap per pair is lx*ly. Each lane initializes
 * both fields of entries[0..nnz) and never reads the unused capacity. */
typedef struct mf_pair_task {
    const uint8_t *x;
    const uint8_t *y;
    uint32_t lx, ly;
    uint32_t *offsets;
    mf_entry_t *entries;
    uint32_t nnz;
    float ea;
} mf_pair_task_t;
void mf_pair_post_batch(const mf_hmm_t *h, mf_pair_task_t *tasks, uint32_t count,
                        float *work, uint64_t work_floats);
uint64_t mf_pair_batch_work_floats(const mf_pair_task_t *tasks, uint32_t count);

/* One consistency iteration for pair (X,Y): writes updated probabilities in
 * the same order as the pair's existing entries (upstream ConsPair +
 * UpdateFromPost). acc scratch: min(16, seq_len[X]) * seq_len[Y] floats. */
void mf_cons_pair(const mf_sparse_store_t *s, uint32_t X, uint32_t Y,
                  float inv_n, float *out, float *acc);

/* Profile-profile EA alignment (upstream BuildPost + CalcAlnFlat +
 * TraceBackFlat).  smi1[n1], smi2[n2] are unique-seq indexes; p2c1/p2c2 are
 * concatenated PosToCol arrays (seq k's positions start at p2c_off[k]).
 * post: c1*c2 floats, dprows: 2*(c2+1) floats, tb: (c1+1)*(c2+1) bytes.
 * path: capacity c1+c2; returns path length, *score = final score. */
uint32_t mf_align_profiles(const mf_sparse_store_t *s,
                           uint32_t n1, const uint32_t *smi1, const uint32_t *p2c1, const uint64_t *p2c1_off,
                           uint32_t n2, const uint32_t *smi2, const uint32_t *p2c2, const uint64_t *p2c2_off,
                           uint32_t c1, uint32_t c2, float *post, float *dprows, uint8_t *tb,
                           uint8_t *path, float *score);

/* Split BuildPost slice + EA DP traceback (for parallel BuildPost in Refine) */
void mf_build_post_slice(const mf_sparse_store_t *s,
                         uint32_t a_lo, uint32_t a_hi,
                         const uint32_t *smi1, const uint32_t *p2c1, const uint64_t *p2c1_off,
                         uint32_t n2, const uint32_t *smi2, const uint32_t *p2c2, const uint64_t *p2c2_off,
                         uint32_t c1, uint32_t c2, float *post);
/* Row-partitioned exact BuildPost for output rows [c1_lo, c1_hi) into post_strip
 * (length (c1_hi - c1_lo) * c2 floats). Preserves exact (a=0..n1, b=0..n2) f32 order.
 * Uses CSC transposes for S1 > S2 when s->trow_off != NULL. */
void mf_build_post_rows(const mf_sparse_store_t *s,
                        uint32_t c1_lo, uint32_t c1_hi,
                        uint32_t n1, const uint32_t *smi1, const uint32_t *p2c1, const uint64_t *p2c1_off,
                        const uint32_t *pos_lo1, const uint32_t *pos_hi1,
                        uint32_t n2, const uint32_t *smi2, const uint32_t *p2c2, const uint64_t *p2c2_off,
                        uint32_t c2, float *post_strip);
uint32_t mf_ea_dp_traceback(const float *post, uint32_t c1, uint32_t c2,
                            float *dprows, uint8_t *tb, uint8_t *path, float *score);

/* ---- reference (upstream memory layout) DP, for parity tests ---- */
void mf_fwd_full(const mf_hmm_t *h, const uint8_t *x, uint32_t lx, const uint8_t *y, uint32_t ly, float *flat);
void mf_bwd_full(const mf_hmm_t *h, const uint8_t *x, uint32_t lx, const uint8_t *y, uint32_t ly, float *flat);

#ifdef __cplusplus
}
#endif
#endif
