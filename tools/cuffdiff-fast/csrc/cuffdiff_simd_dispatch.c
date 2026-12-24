#include "cuffdiff_simd.h"
#include <stdatomic.h>

static _Atomic int32_t g_active_mode = -1;

#if defined(__x86_64__) || defined(_M_X64)
static void cpuid_ex(uint32_t leaf, uint32_t subleaf, uint32_t *eax, uint32_t *ebx, uint32_t *ecx, uint32_t *edx) {
    __asm__ volatile("cpuid"
                     : "=a"(*eax), "=b"(*ebx), "=c"(*ecx), "=d"(*edx)
                     : "a"(leaf), "c"(subleaf));
}

static uint64_t xgetbv0(void) {
    uint32_t eax = 0, edx = 0;
    __asm__ volatile(".byte 0x0f, 0x01, 0xd0" : "=a"(eax), "=d"(edx) : "c"(0));
    return ((uint64_t)edx << 32) | eax;
}

static int has_avx2(void) {
    uint32_t a, b, c, d;
    cpuid_ex(0, 0, &a, &b, &c, &d);
    if (a < 7) return 0;
    cpuid_ex(1, 0, &a, &b, &c, &d);
    if ((c & (1u << 27)) == 0 || (c & (1u << 28)) == 0) return 0;
    uint64_t xcr0 = xgetbv0();
    if ((xcr0 & 0x6u) != 0x6u) return 0;
    cpuid_ex(7, 0, &a, &b, &c, &d);
    return (b & (1u << 5)) != 0;
}

static int has_avx512(void) {
    uint32_t a, b, c, d;
    if (!has_avx2()) return 0;
    uint64_t xcr0 = xgetbv0();
    if ((xcr0 & 0xe6u) != 0xe6u) return 0;
    cpuid_ex(7, 0, &a, &b, &c, &d);
    int f  = (b & (1u << 16)) != 0;
    int bw = (b & (1u << 30)) != 0;
    int vl = (b & (1u << 31)) != 0;
    return f && bw && vl;
}
#endif

static int32_t detect_best_mode(void) {
#if defined(__x86_64__) || defined(_M_X64)
    if (has_avx512()) return CUFFDIFF_SIMD_AVX512;
    if (has_avx2()) return CUFFDIFF_SIMD_AVX2;
#endif
    return CUFFDIFF_SIMD_SCALAR;
}

int32_t cuffdiff_simd_select_mode(int32_t requested) {
    int32_t chosen = CUFFDIFF_SIMD_SCALAR;
    if (requested == CUFFDIFF_SIMD_AUTO) {
        chosen = detect_best_mode();
    } else if (requested == CUFFDIFF_SIMD_SCALAR) {
        chosen = CUFFDIFF_SIMD_SCALAR;
    } else if (requested == CUFFDIFF_SIMD_AVX2) {
#if defined(__x86_64__) || defined(_M_X64)
        chosen = has_avx2() ? CUFFDIFF_SIMD_AVX2 : CUFFDIFF_SIMD_SCALAR;
#else
        chosen = CUFFDIFF_SIMD_SCALAR;
#endif
    } else if (requested == CUFFDIFF_SIMD_AVX512) {
#if defined(__x86_64__) || defined(_M_X64)
        if (has_avx512()) chosen = CUFFDIFF_SIMD_AVX512;
        else if (has_avx2()) chosen = CUFFDIFF_SIMD_AVX2;
        else chosen = CUFFDIFF_SIMD_SCALAR;
#else
        chosen = CUFFDIFF_SIMD_SCALAR;
#endif
    } else {
        chosen = detect_best_mode();
    }
    atomic_store_explicit(&g_active_mode, chosen, memory_order_release);
    return chosen;
}

int32_t cuffdiff_simd_active_mode(void) {
    int32_t m = atomic_load_explicit(&g_active_mode, memory_order_acquire);
    if (m < 0) {
        m = detect_best_mode();
        atomic_store_explicit(&g_active_mode, m, memory_order_release);
    }
    return m;
}

const char *cuffdiff_simd_active_name(void) {
    switch (cuffdiff_simd_active_mode()) {
        case CUFFDIFF_SIMD_AVX512: return "avx512";
        case CUFFDIFF_SIMD_AVX2:   return "avx2";
        default:                   return "scalar";
    }
}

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
) {
    int32_t m = cuffdiff_simd_active_mode();
#if defined(__x86_64__) || defined(_M_X64)
    if (m == CUFFDIFF_SIMD_AVX512) {
        return cuffdiff_em_avx512(n_tx, n_ec, eff_len, ec_counts, ec_offsets, ec_tx_idx,
                                  max_iter, tol, out_alpha, out_counts, scratch);
    }
    if (m == CUFFDIFF_SIMD_AVX2) {
        return cuffdiff_em_avx2(n_tx, n_ec, eff_len, ec_counts, ec_offsets, ec_tx_idx,
                                max_iter, tol, out_alpha, out_counts, scratch);
    }
#else
    (void)m;
#endif
    return cuffdiff_em_scalar(n_tx, n_ec, eff_len, ec_counts, ec_offsets, ec_tx_idx,
                              max_iter, tol, out_alpha, out_counts, scratch);
}

double cuffdiff_simd_js_distance(uint32_t n, const double *p, const double *q) {
    int32_t m = cuffdiff_simd_active_mode();
#if defined(__x86_64__) || defined(_M_X64)
    if (m == CUFFDIFF_SIMD_AVX512) {
        return cuffdiff_js_avx512(n, p, q);
    }
    if (m == CUFFDIFF_SIMD_AVX2) {
        return cuffdiff_js_avx2(n, p, q);
    }
#else
    (void)m;
#endif
    return cuffdiff_js_scalar(n, p, q);
}

void cuffdiff_simd_mean_var(uint32_t n, const double *vals, double *out_mean, double *out_var) {
    int32_t m = cuffdiff_simd_active_mode();
#if defined(__x86_64__) || defined(_M_X64)
    if (m == CUFFDIFF_SIMD_AVX512) {
        cuffdiff_mean_var_avx512(n, vals, out_mean, out_var);
        return;
    }
    if (m == CUFFDIFF_SIMD_AVX2) {
        cuffdiff_mean_var_avx2(n, vals, out_mean, out_var);
        return;
    }
#else
    (void)m;
#endif
    cuffdiff_mean_var_scalar(n, vals, out_mean, out_var);
}
