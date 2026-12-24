#include "varscan_simd.h"

#include <math.h>
#include <stdatomic.h>
#include <string.h>

#if defined(__x86_64__) || defined(_M_X64)
#include <cpuid.h>
#endif

typedef int (*vs_scan_fn)(
    const uint8_t *, size_t, const uint8_t *, size_t, uint8_t, VsPileupCounts *);

static atomic_int g_active_mode = VS_SIMD_SCALAR;
static atomic_int g_log_fact_ready = 0;
static double g_log_fact[VS_LOG_FACT_MAX + 1];

static void init_log_fact_table(void) {
    int state = atomic_load_explicit(&g_log_fact_ready, memory_order_acquire);
    if (state == 2) return;
    int expected = 0;
    if (atomic_compare_exchange_strong(&g_log_fact_ready, &expected, 1)) {
        g_log_fact[0] = 0.0;
        g_log_fact[1] = 0.0;
        double acc = 0.0;
        for (uint32_t i = 2; i <= VS_LOG_FACT_MAX; i++) {
            acc += log((double)i);
            g_log_fact[i] = acc;
        }
        atomic_store_explicit(&g_log_fact_ready, 2, memory_order_release);
    } else {
        while (atomic_load_explicit(&g_log_fact_ready, memory_order_acquire) != 2) {
            /* spin briefly during one-time init */
        }
    }
}

#if defined(__x86_64__) || defined(_M_X64)
static uint64_t read_xcr0(void) {
    uint32_t eax = 0, edx = 0;
    __asm__ __volatile__("xgetbv" : "=a"(eax), "=d"(edx) : "c"(0));
    return ((uint64_t)edx << 32) | (uint64_t)eax;
}

static int detect_best_simd(void) {
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (!__get_cpuid(1, &eax, &ebx, &ecx, &edx)) return VS_SIMD_SCALAR;
    int has_osxsave = (ecx & (1u << 27)) != 0;
    int has_avx = (ecx & (1u << 28)) != 0;
    if (!has_osxsave || !has_avx) return VS_SIMD_SCALAR;

    uint64_t xcr0 = read_xcr0();
    int os_avx = ((xcr0 & 0x6u) == 0x6u);
    if (!os_avx) return VS_SIMD_SCALAR;

    unsigned int max_leaf = __get_cpuid_max(0, NULL);
    if (max_leaf < 7) return VS_SIMD_SCALAR;
    __cpuid_count(7, 0, eax, ebx, ecx, edx);

    int has_avx2 = (ebx & (1u << 5)) != 0;
    int has_avx512f = (ebx & (1u << 16)) != 0;
    int has_avx512bw = (ebx & (1u << 30)) != 0;
    int has_avx512vl = (ebx & (1u << 31)) != 0;
    int os_avx512 = ((xcr0 & 0xE6u) == 0xE6u);

    if (os_avx512 && has_avx512f && has_avx512bw && has_avx512vl) {
        return VS_SIMD_AVX512;
    }
    if (has_avx2) {
        return VS_SIMD_AVX2;
    }
    return VS_SIMD_SCALAR;
}
#else
static int detect_best_simd(void) {
    return VS_SIMD_SCALAR;
}
#endif

int vs_simd_init(int requested_mode) {
    init_log_fact_table();
    int best = detect_best_simd();
    int chosen = best;
    if (requested_mode == VS_SIMD_SCALAR) {
        chosen = VS_SIMD_SCALAR;
    } else if (requested_mode == VS_SIMD_AVX2) {
        chosen = (best >= VS_SIMD_AVX2) ? VS_SIMD_AVX2 : VS_SIMD_SCALAR;
    } else if (requested_mode == VS_SIMD_AVX512) {
        chosen = (best >= VS_SIMD_AVX512) ? VS_SIMD_AVX512 : best;
    } else {
        chosen = best;
    }
    atomic_store_explicit(&g_active_mode, chosen, memory_order_release);
    return chosen;
}

int vs_simd_active_mode(void) {
    return atomic_load_explicit(&g_active_mode, memory_order_acquire);
}

const char *vs_simd_active_name(void) {
    switch (vs_simd_active_mode()) {
        case VS_SIMD_AVX512: return "avx512";
        case VS_SIMD_AVX2:   return "avx2";
        default:             return "scalar";
    }
}

int vs_scan_pileup(
    const uint8_t *bases,
    size_t blen,
    const uint8_t *quals,
    size_t qlen,
    uint8_t min_qual_ascii,
    VsPileupCounts *out) {
    int mode = atomic_load_explicit(&g_active_mode, memory_order_relaxed);
#if defined(__x86_64__) || defined(_M_X64)
    if (mode == VS_SIMD_AVX512) {
        return vs_scan_pileup_avx512(bases, blen, quals, qlen, min_qual_ascii, out);
    }
    if (mode == VS_SIMD_AVX2) {
        return vs_scan_pileup_avx2(bases, blen, quals, qlen, min_qual_ascii, out);
    }
#endif
    return vs_scan_pileup_scalar(bases, blen, quals, qlen, min_qual_ascii, out);
}

const double *vs_log_fact_table(void) {
    init_log_fact_table();
    return g_log_fact;
}

double vs_log_fact(uint32_t n) {
    if (n <= VS_LOG_FACT_MAX) {
        return g_log_fact[n];
    }
    return lgamma((double)n + 1.0);
}

double vs_fisher_var_pval(uint32_t reads1, uint32_t reads2) {
    if (reads2 == 0) return 1.0;
    init_log_fact_table();
    uint32_t n = reads1 + reads2;
    /* Exact right-tail Fisher for [[reads1, reads2], [n, 0]]:
     * P = C(n, reads2) / C(2n, reads2) = (n! * (2n - reads2)!) / (reads1! * (2n)!)
     */
    double lp = vs_log_fact(n) + vs_log_fact(2u * n - reads2)
              - vs_log_fact(reads1) - vs_log_fact(2u * n);
    double p = exp(lp);
    return (p > 1.0) ? 1.0 : p;
}

/* Exact right-tail Fisher: P(X >= n22) for 2x2 table [[n11, n12], [n21, n22]]. */
double vs_fisher_right_tail(uint32_t n11, uint32_t n12, uint32_t n21, uint32_t n22) {
    init_log_fact_table();
    uint32_t r1 = n11 + n12;
    uint32_t r2 = n21 + n22;
    uint32_t c1 = n11 + n21;
    uint32_t c2 = n12 + n22;
    uint32_t N = r1 + r2;
    if (N == 0) return 1.0;

    uint32_t k_max = (r2 < c2) ? r2 : c2;
    if (n22 > k_max) return 0.0;

    double log_num = vs_log_fact(r1) + vs_log_fact(r2)
                   + vs_log_fact(c1) + vs_log_fact(c2)
                   - vs_log_fact(N);

    /* Compute starting probability at k = n22, then walk upward by recurrence. */
    uint32_t a = n11; /* c1 - r2 + k */
    uint32_t b = n12; /* c2 - k */
    uint32_t c = n21; /* r2 - k */
    uint32_t d = n22; /* k */

    double p = exp(log_num - vs_log_fact(a) - vs_log_fact(b)
                           - vs_log_fact(c) - vs_log_fact(d));
    double sum = p;
    while (d < k_max && b > 0 && c > 0) {
        double next_p = p * ((double)b * (double)c) / ((double)(d + 1u) * (double)(a + 1u));
        a++;
        b--;
        c--;
        d++;
        p = next_p;
        sum += p;
        if (p < 1e-300) break;
    }
    if (sum > 1.0) sum = 1.0;
    return sum;
}

/* Exact left-tail Fisher: P(X <= n22) for 2x2 table [[n11, n12], [n21, n22]]. */
double vs_fisher_left_tail(uint32_t n11, uint32_t n12, uint32_t n21, uint32_t n22) {
    init_log_fact_table();
    uint32_t r1 = n11 + n12;
    uint32_t r2 = n21 + n22;
    uint32_t c1 = n11 + n21;
    uint32_t c2 = n12 + n22;
    uint32_t N = r1 + r2;
    if (N == 0) return 1.0;

    uint32_t k_min = (r2 > c1) ? (r2 - c1) : 0u;
    if (n22 < k_min) return 0.0;

    double log_num = vs_log_fact(r1) + vs_log_fact(r2)
                   + vs_log_fact(c1) + vs_log_fact(c2)
                   - vs_log_fact(N);

    uint32_t a = n11;
    uint32_t b = n12;
    uint32_t c = n21;
    uint32_t d = n22;

    double p = exp(log_num - vs_log_fact(a) - vs_log_fact(b)
                           - vs_log_fact(c) - vs_log_fact(d));
    double sum = p;
    while (d > k_min && a > 0 && d > 0) {
        double next_p = p * ((double)a * (double)d) / ((double)(b + 1u) * (double)(c + 1u));
        a--;
        b++;
        c++;
        d--;
        p = next_p;
        sum += p;
        if (p < 1e-300) break;
    }
    if (sum > 1.0) sum = 1.0;
    return sum;
}
