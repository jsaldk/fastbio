#ifndef PLMC_CPU_KERNELS_H
#define PLMC_CPU_KERNELS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define PLMC_CPU_AVX2    (1u << 0)
#define PLMC_CPU_AVX512  (1u << 1)

/* Initialize and return detected CPU ISA flags. */
uint32_t plmc_cpu_init(void);

/* Count exact site matches between two packed uint8 sequence rows of length n_sites. */
int plmc_cpu_seq_eq_u8(const uint8_t *a, const uint8_t *b, int n_sites);

/* Compute neighbor counts for rows s in [s_start, s_end) against t in (s, n_seqs)
 * using upper-triangular symmetry, accumulating into local_counts[0..n_seqs-1].
 * seqs_pad is row-major [n_seqs, stride_bytes] where stride_bytes is a multiple of 64.
 */
void plmc_cpu_reweight_rows_u8(
    const uint8_t *seqs_pad,
    int n_seqs,
    int stride_bytes,
    int n_sites,
    int s_start,
    int s_end,
    int cutoff_int,
    uint32_t *local_counts
);

/* Compute site i's pseudolikelihood objective and gradient contribution (FP64).
 *
 * seq_t:       [n_sites, n_seqs] uint8, gap = 255 in gap_reduce mode, else 0..q-1
 * weights:     [n_seqs] double
 * h_i:         [q] double
 * w_i:         [n_sites, q, q_pad] double (w_i[i] ignored)
 * d_i:         [n_sites, q, q_pad] double (zeroed before calling; accumulated into)
 * dh_i:        [q] double (zeroed before calling; accumulated into)
 * scratch_h:   [64 * q_pad] double (caller-owned thread-local scratch)
 * Returns site_fx (negative log-pseudolikelihood for site i).
 */
double plmc_cpu_site_eval_f64(
    int site_i,
    int n_sites,
    int n_seqs,
    int q,
    int q_pad,
    int gap_reduce,
    const uint8_t *seq_t,
    const double *weights,
    const double *h_i,
    const double *w_i,
    double *d_i,
    double *dh_i,
    double *scratch_h
);

/* Compute site i's pseudolikelihood objective and gradient contribution (FP32 compute, FP64 loss). */
double plmc_cpu_site_eval_f32(
    int site_i,
    int n_sites,
    int n_seqs,
    int q,
    int q_pad,
    int gap_reduce,
    const uint8_t *seq_t,
    const float *weights,
    const float *h_i,
    const float *w_i,
    float *d_i,
    float *dh_i,
    float *scratch_h
);

/* SIMD vector primitives for L-BFGS (FP64 and FP32 with FP64 dot accumulation). */
double plmc_cpu_dot_f64(const double *a, const double *b, size_t n);
void plmc_cpu_axpy_f64(double *y, const double *x, double alpha, size_t n);
void plmc_cpu_copy_axpy_f64(double *dst, const double *xp, const double *d, double step, size_t n);
void plmc_cpu_diff_dots_f64(
    double *s, const double *x, const double *xp,
    double *y, const double *g, const double *gp,
    size_t n, double *out_ys, double *out_yy
);

double plmc_cpu_dot_f32(const float *a, const float *b, size_t n);
void plmc_cpu_axpy_f32(float *y, const float *x, float alpha, size_t n);
void plmc_cpu_copy_axpy_f32(float *dst, const float *xp, const float *d, float step, size_t n);
void plmc_cpu_diff_dots_f32(
    float *s, const float *x, const float *xp,
    float *y, const float *g, const float *gp,
    size_t n, double *out_ys, double *out_yy
);

/* Internal ISA-specific entry points (compiled in isolated translation units). */
void plmc_avx2_reweight_rows_u8(
    const uint8_t *seqs_pad, int n_seqs, int stride_bytes, int n_sites,
    int s_start, int s_end, int cutoff_int, uint32_t *local_counts
);
double plmc_avx2_site_eval_f64(
    int site_i, int n_sites, int n_seqs, int q, int q_pad, int gap_reduce,
    const uint8_t *seq_t, const double *weights, const double *h_i,
    const double *w_i, double *d_i, double *dh_i, double *scratch_h
);
double plmc_avx2_site_eval_f32(
    int site_i, int n_sites, int n_seqs, int q, int q_pad, int gap_reduce,
    const uint8_t *seq_t, const float *weights, const float *h_i,
    const float *w_i, float *d_i, float *dh_i, float *scratch_h
);
double plmc_avx2_dot_f64(const double *a, const double *b, size_t n);
void plmc_avx2_axpy_f64(double *y, const double *x, double alpha, size_t n);
void plmc_avx2_copy_axpy_f64(double *dst, const double *xp, const double *d, double step, size_t n);
void plmc_avx2_diff_dots_f64(
    double *s, const double *x, const double *xp,
    double *y, const double *g, const double *gp,
    size_t n, double *out_ys, double *out_yy
);
double plmc_avx2_dot_f32(const float *a, const float *b, size_t n);
void plmc_avx2_axpy_f32(float *y, const float *x, float alpha, size_t n);
void plmc_avx2_copy_axpy_f32(float *dst, const float *xp, const float *d, float step, size_t n);
void plmc_avx2_diff_dots_f32(
    float *s, const float *x, const float *xp,
    float *y, const float *g, const float *gp,
    size_t n, double *out_ys, double *out_yy
);

void plmc_avx512_reweight_rows_u8(
    const uint8_t *seqs_pad, int n_seqs, int stride_bytes, int n_sites,
    int s_start, int s_end, int cutoff_int, uint32_t *local_counts
);
double plmc_avx512_site_eval_f64(
    int site_i, int n_sites, int n_seqs, int q, int q_pad, int gap_reduce,
    const uint8_t *seq_t, const double *weights, const double *h_i,
    const double *w_i, double *d_i, double *dh_i, double *scratch_h
);
double plmc_avx512_site_eval_f32(
    int site_i, int n_sites, int n_seqs, int q, int q_pad, int gap_reduce,
    const uint8_t *seq_t, const float *weights, const float *h_i,
    const float *w_i, float *d_i, float *dh_i, float *scratch_h
);
double plmc_avx512_dot_f64(const double *a, const double *b, size_t n);
void plmc_avx512_axpy_f64(double *y, const double *x, double alpha, size_t n);
void plmc_avx512_copy_axpy_f64(double *dst, const double *xp, const double *d, double step, size_t n);
void plmc_avx512_diff_dots_f64(
    double *s, const double *x, const double *xp,
    double *y, const double *g, const double *gp,
    size_t n, double *out_ys, double *out_yy
);
double plmc_avx512_dot_f32(const float *a, const float *b, size_t n);
void plmc_avx512_axpy_f32(float *y, const float *x, float alpha, size_t n);
void plmc_avx512_copy_axpy_f32(float *dst, const float *xp, const float *d, float step, size_t n);
void plmc_avx512_diff_dots_f32(
    float *s, const float *x, const float *xp,
    float *y, const float *g, const float *gp,
    size_t n, double *out_ys, double *out_yy
);

#ifdef __cplusplus
}
#endif

#endif /* PLMC_CPU_KERNELS_H */
