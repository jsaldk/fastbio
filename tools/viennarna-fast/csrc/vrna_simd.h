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

typedef struct {
    int backend;
    int32_t (*min_add_i32)(const int32_t *a, const int32_t *b, int len);
    void (*min_add4_i32)(const int32_t *a,
                         const int32_t *b0, const int32_t *b1,
                         const int32_t *b2, const int32_t *b3,
                         int len, int32_t out[4]);
    int32_t (*int_generic_min_i32)(const int32_t *c_mmi_base,
                                   int stride,
                                   const int32_t *size_ninio_rev,
                                   int i, int j);
    double (*dot_f64)(const double *a, const double *b, int len);
    void (*dot4_f64)(const double *a,
                     const double *b0, const double *b1,
                     const double *b2, const double *b3,
                     int len, double out[4]);
    double (*int_generic_dot_f64)(const double *qb_mmi_base,
                                  int stride,
                                  const double *exp_size_ninio_rev,
                                  int i, int j, int max_u);
} vrna_simd_ops;

void vrna_simd_get_ops(vrna_simd_ops *out);

/* min_{k=0..len-1} (a[k] + b[k]), or VRNA_INF if len <= 0 */
int32_t vrna_min_add_i32(const int32_t *a, const int32_t *b, int len);

/* Fused 4-row min-add: computes min_{k=0..len-1}(a[k] + b_r[k]) for 4 b pointers */
void vrna_min_add4_i32(const int32_t *a,
                       const int32_t *b0, const int32_t *b1,
                       const int32_t *b2, const int32_t *b3,
                       int len, int32_t out[4]);

/* Generic internal loop vectorized sweep for u1 >= 2, u2 >= 2, 6 <= u1+u2 <= 30. */
int32_t vrna_int_generic_min_i32(const int32_t *c_mmi_base,
                                 int stride,
                                 const int32_t *size_ninio_rev,
                                 int i, int j);

/* Deterministic IEEE-754 8-lane dot product sum_{k=0..len-1} a[k] * b[k] (no FMA) */
double vrna_dot_f64(const double *a, const double *b, int len);

/* Fused 4-row deterministic IEEE-754 8-lane dot product (no FMA) */
void vrna_dot4_f64(const double *a,
                   const double *b0, const double *b1,
                   const double *b2, const double *b3,
                   int len, double out[4]);

/* Fused generic internal loop dot product for PF: u1 >= 2, u2 >= 2, 6 <= u1+u2 <= max_u */
double vrna_int_generic_dot_f64(const double *qb_mmi_base,
                                int stride,
                                const double *exp_size_ninio_rev,
                                int i, int j, int max_u);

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
void vrna_dot4_f64_scalar(const double *a,
                          const double *b0, const double *b1,
                          const double *b2, const double *b3,
                          int len, double out[4]);
double vrna_int_generic_dot_f64_scalar(const double *qb_mmi_base,
                                       int stride,
                                       const double *exp_size_ninio_rev,
                                       int i, int j, int max_u);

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
void vrna_dot4_f64_avx2(const double *a,
                        const double *b0, const double *b1,
                        const double *b2, const double *b3,
                        int len, double out[4]);
double vrna_int_generic_dot_f64_avx2(const double *qb_mmi_base,
                                     int stride,
                                     const double *exp_size_ninio_rev,
                                     int i, int j, int max_u);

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
void vrna_dot4_f64_avx512(const double *a,
                          const double *b0, const double *b1,
                          const double *b2, const double *b3,
                          int len, double out[4]);
double vrna_int_generic_dot_f64_avx512(const double *qb_mmi_base,
                                       int stride,
                                       const double *exp_size_ninio_rev,
                                       int i, int j, int max_u);
#endif

#ifdef __cplusplus
}
#endif

#endif
