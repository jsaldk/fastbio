#ifndef GCTA_SIMD_H
#define GCTA_SIMD_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* SIMD backend IDs */
#define GCTA_SIMD_AUTO   0
#define GCTA_SIMD_SCALAR 1
#define GCTA_SIMD_AVX2   2
#define GCTA_SIMD_AVX512 3

/* Return compiled/runtime-detected best SIMD level. */
int gcta_simd_detect(void);

/* Resolve requested mode (0=auto, 1=scalar, 2=avx2, 3=avx512) to active level. */
int gcta_simd_resolve(int requested);

/* Human-readable name for a SIMD level. */
const char *gcta_simd_name(int level);

/* Exact 8-lane IEEE-754 dot product (no FMA contraction) over length k (padded to multiple of 8). */
double gcta_dot_f64_8lane(const double *a, const double *b, size_t k, int simd_level);

/* Accumulate lower-triangular block C[i*ldc + j] += sum_{m=0..k-1} W[i*ldw + m] * W[j*ldw + m]
 * for i in [i0, i1), j in [j0, j1) with j <= i.
 * k MUST be a multiple of 8 (zero-padded by caller).
 * C is dense row-major (only lower triangle i >= j is updated).
 */
void gcta_syrk_block_f64(
    const double *w,
    size_t ldw,
    size_t k,
    size_t i0,
    size_t i1,
    size_t j0,
    size_t j1,
    double *c,
    size_t ldc,
    int simd_level
);

/* Compute block C[i*ldc + j] = sum_{m=0..k-1} A[i*lda + m] * B[j*ldb + m]
 * for i in [0, m_rows), j in [0, n_cols).
 * k MUST be a multiple of 8 (zero-padded by caller).
 */
void gcta_gemm_nt_f64(
    const double *a,
    size_t lda,
    const double *b,
    size_t ldb,
    size_t m_rows,
    size_t n_cols,
    size_t k,
    double *c,
    size_t ldc,
    int simd_level
);

#ifdef __cplusplus
}
#endif

#endif /* GCTA_SIMD_H */
