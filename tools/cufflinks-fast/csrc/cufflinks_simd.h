#ifndef CUFFLINKS_SIMD_H
#define CUFFLINKS_SIMD_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define CUFFLINKS_SIMD_AUTO   0
#define CUFFLINKS_SIMD_SCALAR 1
#define CUFFLINKS_SIMD_AVX2   2
#define CUFFLINKS_SIMD_AVX512 3

/* Select active SIMD mode (auto|scalar|avx2|avx512). Returns effective mode id. */
int32_t cufflinks_simd_select_mode(int32_t requested);

/* Return active SIMD mode id. */
int32_t cufflinks_simd_active_mode(void);

/* Return human-readable name for active SIMD mode. */
const char *cufflinks_simd_active_name(void);

/* Run EM abundance estimation on a single locus using the active SIMD backend.
 * eff_len:    [n_tx] effective transcript lengths (> 0)
 * ec_counts:  [n_ec] fragment counts per equivalence class
 * ec_offsets: [n_ec + 1] CSR offsets into ec_tx_idx
 * ec_tx_idx:  [nnz] compatible transcript indices for each equivalence class
 * out_alpha:  [n_tx] output molar transcript fractions (sum to 1 if total > 0)
 * out_counts: [n_tx] output expected fragment counts per transcript
 * Returns number of EM iterations performed, or < 0 on invalid input.
 */
int32_t cufflinks_simd_em_locus(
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

/* Backend implementations (called via dispatch). */
int32_t cufflinks_em_scalar(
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

#if defined(__x86_64__) || defined(_M_X64)
int32_t cufflinks_em_avx2(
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

int32_t cufflinks_em_avx512(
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
#endif

#ifdef __cplusplus
}
#endif

#endif
