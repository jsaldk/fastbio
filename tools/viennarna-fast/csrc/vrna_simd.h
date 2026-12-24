#ifndef VRNA_SIMD_H
#define VRNA_SIMD_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define VRNA_INF 10000000

/* Backend ids: 0 = scalar, 1 = avx2, 2 = avx512 */
int vrna_simd_backend(void);

/* min_{k=0..len-1} (a[k] + b[k]), or VRNA_INF if len <= 0 */
int32_t vrna_min_add_i32(const int32_t *a, const int32_t *b, int len);

/* Fused 4-row min-add: computes min_{k=0..len-1}(a[k] + b_r[k]) for 4 b pointers */
void vrna_min_add4_i32(const int32_t *a,
                       const int32_t *b0, const int32_t *b1,
                       const int32_t *b2, const int32_t *b3,
                       int len, int32_t out[4]);

/* Generic internal loop vectorized sweep for u1 >= 2, u2 >= 2, 6 <= u1+u2 <= 30.
 * c_mmi_base points to C_mmi[0, 0] with row stride `stride`.
 * size_ninio_rev[u1 * 32 + idx] holds internal[u1 + u2] + ninio(|u1 - u2|)
 * arranged in increasing q order so for each p = i+1+u1 (u1 = 2..u1_max),
 * q runs from q_lo = j - 1 - u2_max to q_hi = j - 1 - u2_min (inclusive).
 */
int32_t vrna_int_generic_min_i32(const int32_t *c_mmi_base,
                                 int stride,
                                 const int32_t *size_ninio_rev,
                                 int i, int j);

/* Deterministic IEEE-754 8-lane dot product sum_{k=0..len-1} a[k] * b[k] (no FMA) */
double vrna_dot_f64(const double *a, const double *b, int len);

/* Internal per-ISA implementations */
int32_t vrna_min_add_i32_scalar(const int32_t *a, const int32_t *b, int len);
void vrna_min_add4_i32_scalar(const int32_t *a,
                              const int32_t *b0, const int32_t *b1,
                              const int32_t *b2, const int32_t *b3,
                              int len, int32_t out[4]);
int32_t vrna_int_generic_min_i32_scalar(const int32_t *c_mmi_base,
                                        int stride,
                                        const int32_t *size_ninio_rev,
                                        int i, int j);
double vrna_dot_f64_scalar(const double *a, const double *b, int len);

#if defined(__x86_64__) || defined(_M_X64)
int32_t vrna_min_add_i32_avx2(const int32_t *a, const int32_t *b, int len);
void vrna_min_add4_i32_avx2(const int32_t *a,
                            const int32_t *b0, const int32_t *b1,
                            const int32_t *b2, const int32_t *b3,
                            int len, int32_t out[4]);
int32_t vrna_int_generic_min_i32_avx2(const int32_t *c_mmi_base,
                                      int stride,
                                      const int32_t *size_ninio_rev,
                                      int i, int j);
double vrna_dot_f64_avx2(const double *a, const double *b, int len);

int32_t vrna_min_add_i32_avx512(const int32_t *a, const int32_t *b, int len);
void vrna_min_add4_i32_avx512(const int32_t *a,
                              const int32_t *b0, const int32_t *b1,
                              const int32_t *b2, const int32_t *b3,
                              int len, int32_t out[4]);
int32_t vrna_int_generic_min_i32_avx512(const int32_t *c_mmi_base,
                                        int stride,
                                        const int32_t *size_ninio_rev,
                                        int i, int j);
double vrna_dot_f64_avx512(const double *a, const double *b, int len);
#endif

#ifdef __cplusplus
}
#endif

#endif
