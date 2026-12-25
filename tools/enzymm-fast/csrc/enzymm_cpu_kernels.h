#ifndef ENZYMM_CPU_KERNELS_H
#define ENZYMM_CPU_KERNELS_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define ENZYMM_CPU_AVX2     (1u << 0)
#define ENZYMM_CPU_AVX512F  (1u << 1)

/* Detect CPU SIMD capabilities (AVX2+FMA, AVX-512F+FMA). */
uint32_t enzymm_cpu_init(void);

/*
 * Vectorized 3x3 inter-residue triplet distance filter (SoA layout).
 *
 * Given anchor triplet A (ax[0..3], ay[0..3], az[0..3]) and N candidate
 * triplets B in SoA arrays (bx0[N], by0[N], bz0[N], ..., bx2[N], by2[N], bz2[N]):
 * Writes indices j in [0, N) to out_idx[] where ALL 9 squared distances
 * d^2(A_p, B_q[j]) lie in [lo2[3*p + q], hi2[3*p + q]].
 *
 * Also checks residue-separation constraint:
 *   chain_mode == 0 (ignore_residues / ignore_atoms): b_res_seq[j] != a_res_seq
 *   chain_mode == 1 (same_chain required):            b_res_seq[j] != a_res_seq && b_chain[j] == a_chain
 *   chain_mode == 2 (diff_chain required):            (b_res_seq[j] != a_res_seq || b_chain[j] != a_chain) && b_chain[j] != a_chain
 *
 * Returns count of surviving indices written to out_idx[].
 */
int enzymm_filter_triplets_soa(
    const float *ax, const float *ay, const float *az,
    int32_t a_res_seq, uint16_t a_chain, int chain_mode,
    int n,
    const float *bx0, const float *by0, const float *bz0,
    const float *bx1, const float *by1, const float *bz1,
    const float *bx2, const float *by2, const float *bz2,
    const int32_t *b_res_seq,
    const uint16_t *b_chain,
    const float *lo2_9,
    const float *hi2_9,
    uint32_t *out_idx
);

/*
 * Indirect version: filters only indices in in_idx[0..n_in) against anchor A.
 */
int enzymm_filter_triplets_indexed(
    const float *ax, const float *ay, const float *az,
    int32_t a_res_seq, uint16_t a_chain, int chain_mode,
    int n_in, const uint32_t *in_idx,
    const float *bx0, const float *by0, const float *bz0,
    const float *bx1, const float *by1, const float *bz1,
    const float *bx2, const float *by2, const float *bz2,
    const int32_t *b_res_seq,
    const uint16_t *b_chain,
    const float *lo2_9,
    const float *hi2_9,
    uint32_t *out_idx
);

/* Internal ISA-specific implementations */
int enzymm_filter_triplets_soa_scalar(
    const float *ax, const float *ay, const float *az,
    int32_t a_res_seq, uint16_t a_chain, int chain_mode,
    int n,
    const float *bx0, const float *by0, const float *bz0,
    const float *bx1, const float *by1, const float *bz1,
    const float *bx2, const float *by2, const float *bz2,
    const int32_t *b_res_seq,
    const uint16_t *b_chain,
    const float *lo2_9,
    const float *hi2_9,
    uint32_t *out_idx
);

int enzymm_filter_triplets_soa_avx2(
    const float *ax, const float *ay, const float *az,
    int32_t a_res_seq, uint16_t a_chain, int chain_mode,
    int n,
    const float *bx0, const float *by0, const float *bz0,
    const float *bx1, const float *by1, const float *bz1,
    const float *bx2, const float *by2, const float *bz2,
    const int32_t *b_res_seq,
    const uint16_t *b_chain,
    const float *lo2_9,
    const float *hi2_9,
    uint32_t *out_idx
);

int enzymm_filter_triplets_soa_avx512f(
    const float *ax, const float *ay, const float *az,
    int32_t a_res_seq, uint16_t a_chain, int chain_mode,
    int n,
    const float *bx0, const float *by0, const float *bz0,
    const float *bx1, const float *by1, const float *bz1,
    const float *bx2, const float *by2, const float *bz2,
    const int32_t *b_res_seq,
    const uint16_t *b_chain,
    const float *lo2_9,
    const float *hi2_9,
    uint32_t *out_idx
);

#ifdef __cplusplus
}
#endif

#endif /* ENZYMM_CPU_KERNELS_H */
