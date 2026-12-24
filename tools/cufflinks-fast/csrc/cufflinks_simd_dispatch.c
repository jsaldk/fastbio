#include "cufflinks_simd.h"

static int32_t g_active_mode = CUFFLINKS_SIMD_AUTO;

static int32_t detect_best_mode(void) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx512f") &&
        __builtin_cpu_supports("avx512bw") &&
        __builtin_cpu_supports("avx512vl")) {
        return CUFFLINKS_SIMD_AVX512;
    }
    if (__builtin_cpu_supports("avx2")) {
        return CUFFLINKS_SIMD_AVX2;
    }
#endif
    return CUFFLINKS_SIMD_SCALAR;
}

int32_t cufflinks_simd_select_mode(int32_t requested) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    __builtin_cpu_init();
    if (requested == CUFFLINKS_SIMD_AVX512) {
        if (__builtin_cpu_supports("avx512f") &&
            __builtin_cpu_supports("avx512bw") &&
            __builtin_cpu_supports("avx512vl")) {
            g_active_mode = CUFFLINKS_SIMD_AVX512;
            return g_active_mode;
        }
        requested = CUFFLINKS_SIMD_AVX2;
    }
    if (requested == CUFFLINKS_SIMD_AVX2) {
        if (__builtin_cpu_supports("avx2")) {
            g_active_mode = CUFFLINKS_SIMD_AVX2;
            return g_active_mode;
        }
        g_active_mode = CUFFLINKS_SIMD_SCALAR;
        return g_active_mode;
    }
#endif
    if (requested == CUFFLINKS_SIMD_SCALAR) {
        g_active_mode = CUFFLINKS_SIMD_SCALAR;
        return g_active_mode;
    }
    g_active_mode = detect_best_mode();
    return g_active_mode;
}

int32_t cufflinks_simd_active_mode(void) {
    if (g_active_mode == CUFFLINKS_SIMD_AUTO) {
        g_active_mode = detect_best_mode();
    }
    return g_active_mode;
}

const char *cufflinks_simd_active_name(void) {
    switch (cufflinks_simd_active_mode()) {
        case CUFFLINKS_SIMD_AVX512: return "avx512";
        case CUFFLINKS_SIMD_AVX2:   return "avx2";
        default:                    return "scalar";
    }
}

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
) {
    int32_t mode = cufflinks_simd_active_mode();
#if defined(__x86_64__) || defined(_M_X64)
    if (mode == CUFFLINKS_SIMD_AVX512) {
        return cufflinks_em_avx512(
            n_tx, n_ec, eff_len, ec_counts, ec_offsets, ec_tx_idx,
            max_iter, tol, out_alpha, out_counts, scratch
        );
    }
    if (mode == CUFFLINKS_SIMD_AVX2) {
        return cufflinks_em_avx2(
            n_tx, n_ec, eff_len, ec_counts, ec_offsets, ec_tx_idx,
            max_iter, tol, out_alpha, out_counts, scratch
        );
    }
#endif
    return cufflinks_em_scalar(
        n_tx, n_ec, eff_len, ec_counts, ec_offsets, ec_tx_idx,
        max_iter, tol, out_alpha, out_counts, scratch
    );
}
