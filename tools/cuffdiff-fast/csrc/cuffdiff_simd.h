#ifndef CUFFDIFF_SIMD_H
#define CUFFDIFF_SIMD_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define CUFFDIFF_SIMD_AUTO   0
#define CUFFDIFF_SIMD_SCALAR 1
#define CUFFDIFF_SIMD_AVX2   2
#define CUFFDIFF_SIMD_AVX512 3

/* Select active SIMD mode (auto|scalar|avx2|avx512). Returns effective mode id. */
int32_t cuffdiff_simd_select_mode(int32_t requested);

/* Return active SIMD mode id. */
int32_t cuffdiff_simd_active_mode(void);

/* Return human-readable name for active SIMD mode. */
const char *cuffdiff_simd_active_name(void);

/* Run EM abundance estimation on a single locus using the active SIMD backend.
 * eff_len:    [n_tx] effective transcript lengths (> 0)
 * ec_counts:  [n_ec] fragment counts per equivalence class
 * ec_offsets: [n_ec + 1] CSR offsets into ec_tx_idx
 * ec_tx_idx:  [nnz] compatible transcript indices for each equivalence class
 * out_alpha:  [n_tx] output molar transcript fractions (sum to 1 if total > 0)
 * out_counts: [n_tx] output expected fragment counts per transcript
 * scratch:    [2 * n_tx] caller-provided temporary buffer
 */
int32_t cuffdiff_simd_em_locus(
    uint32_t n_tx,
    uint32_t n_ec,
    const double *eff_len,
    const double *ec_counts,
    const uint32_t *ec_offsets,
    const uint32_t *ec_tx_idx,
    uint32_t max_iter,
    double tol,
    double *out_alpha,
    double *out_counts,
    double *scratch
);

/* Compute Jensen-Shannon distance sqrt(JS(p || q)) in base-2 entropy units. */
double cuffdiff_simd_js_distance(uint32_t n, const double *p, const double *q);

/* Compute sample mean and unbiased variance (n - 1 denominator when n > 1). */
void cuffdiff_simd_mean_var(uint32_t n, const double *vals, double *out_mean, double *out_var);

/* Scalar backend. */
int32_t cuffdiff_em_scalar(
    uint32_t n_tx,
    uint32_t n_ec,
    const double *eff_len,
    const double *ec_counts,
    const uint32_t *ec_offsets,
    const uint32_t *ec_tx_idx,
    uint32_t max_iter,
    double tol,
    double *out_alpha,
    double *out_counts,
    double *scratch
);
double cuffdiff_js_scalar(uint32_t n, const double *p, const double *q);
void cuffdiff_mean_var_scalar(uint32_t n, const double *vals, double *out_mean, double *out_var);

#if defined(__x86_64__) || defined(_M_X64)
int32_t cuffdiff_em_avx2(
    uint32_t n_tx,
    uint32_t n_ec,
    const double *eff_len,
    const double *ec_counts,
    const uint32_t *ec_offsets,
    const uint32_t *ec_tx_idx,
    uint32_t max_iter,
    double tol,
    double *out_alpha,
    double *out_counts,
    double *scratch
);
double cuffdiff_js_avx2(uint32_t n, const double *p, const double *q);
void cuffdiff_mean_var_avx2(uint32_t n, const double *vals, double *out_mean, double *out_var);

int32_t cuffdiff_em_avx512(
    uint32_t n_tx,
    uint32_t n_ec,
    const double *eff_len,
    const double *ec_counts,
    const uint32_t *ec_offsets,
    const uint32_t *ec_tx_idx,
    uint32_t max_iter,
    double tol,
    double *out_alpha,
    double *out_counts,
    double *scratch
);
double cuffdiff_js_avx512(uint32_t n, const double *p, const double *q);
void cuffdiff_mean_var_avx512(uint32_t n, const double *vals, double *out_mean, double *out_var);
#endif

#ifdef __cplusplus
}
#endif

#endif
