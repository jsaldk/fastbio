#ifndef VARSCAN_SIMD_H
#define VARSCAN_SIMD_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define VS_SIMD_AUTO   0
#define VS_SIMD_SCALAR 1
#define VS_SIMD_AVX2   2
#define VS_SIMD_AVX512 3

#define VS_LOG_FACT_MAX 65536

typedef struct {
    uint32_t qual_depth;
    uint32_t ref_fwd;
    uint32_t ref_rev;
    uint32_t a_fwd;
    uint32_t a_rev;
    uint32_t c_fwd;
    uint32_t c_rev;
    uint32_t g_fwd;
    uint32_t g_rev;
    uint32_t t_fwd;
    uint32_t t_rev;
    uint32_t star_cnt;
    uint32_t n_cnt;
    uint32_t _pad;
    uint64_t ref_qsum;
    uint64_t a_qsum;
    uint64_t c_qsum;
    uint64_t g_qsum;
    uint64_t t_qsum;
} VsPileupCounts;

/* Initialize runtime SIMD backend and log-factorial table. Returns active mode. */
int vs_simd_init(int requested_mode);

/* Active SIMD mode (1=scalar, 2=avx2, 3=avx512) and human-readable name. */
int vs_simd_active_mode(void);
const char *vs_simd_active_name(void);

/* Fast-path pileup scanner.
 * Returns 0 on success (no '+'/'-' indels encountered).
 * Returns 1 if '+' or '-' indel token is present (caller uses exact indel parser).
 */
int vs_scan_pileup(
    const uint8_t *bases,
    size_t blen,
    const uint8_t *quals,
    size_t qlen,
    uint8_t min_qual_ascii,
    VsPileupCounts *out);

/* Explicit backend entry points (for parity testing and dispatch). */
int vs_scan_pileup_scalar(
    const uint8_t *bases,
    size_t blen,
    const uint8_t *quals,
    size_t qlen,
    uint8_t min_qual_ascii,
    VsPileupCounts *out);

#if defined(__x86_64__) || defined(_M_X64)
int vs_scan_pileup_avx2(
    const uint8_t *bases,
    size_t blen,
    const uint8_t *quals,
    size_t qlen,
    uint8_t min_qual_ascii,
    VsPileupCounts *out);

int vs_scan_pileup_avx512(
    const uint8_t *bases,
    size_t blen,
    const uint8_t *quals,
    size_t qlen,
    uint8_t min_qual_ascii,
    VsPileupCounts *out);
#endif

/* Exact double-precision Fisher's exact test using precomputed log_fact table. */
const double *vs_log_fact_table(void);
double vs_log_fact(uint32_t n);

/* Single-sample variant p-value: right-tail Fisher of [[reads1, reads2], [reads1+reads2, 0]]. */
double vs_fisher_var_pval(uint32_t reads1, uint32_t reads2);

/* General 2x2 right-tail Fisher's exact test: P(X >= n22) for [[n11, n12], [n21, n22]]. */
double vs_fisher_right_tail(uint32_t n11, uint32_t n12, uint32_t n21, uint32_t n22);

/* General 2x2 left-tail Fisher's exact test: P(X <= n22) for [[n11, n12], [n21, n22]]. */
double vs_fisher_left_tail(uint32_t n11, uint32_t n12, uint32_t n21, uint32_t n22);

#ifdef __cplusplus
}
#endif

#endif /* VARSCAN_SIMD_H */
