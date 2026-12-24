#include "kmc_simd.h"

static int g_detected = -1;
static int g_active = -1;

int kmc_simd_detect(void) {
    if (g_detected >= 0) {
        return g_detected;
    }
#if defined(__x86_64__) || defined(_M_X64)
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx512f") &&
        __builtin_cpu_supports("avx512bw") &&
        __builtin_cpu_supports("avx512vl")) {
        g_detected = 2;
    } else if (__builtin_cpu_supports("avx2")) {
        g_detected = 1;
    } else {
        g_detected = 0;
    }
#else
    g_detected = 0;
#endif
    return g_detected;
}

int kmc_simd_set_mode(int mode) {
    int det = kmc_simd_detect();
    if (mode < 0) {
        g_active = det;
        return g_active;
    }
    if (mode > det || mode > 2) {
        return -1;
    }
    g_active = mode;
    return g_active;
}

int kmc_simd_active_mode(void) {
    if (g_active < 0) {
        g_active = kmc_simd_detect();
    }
    return g_active;
}

size_t kmc_extract_kmers(const uint8_t *seq,
                         size_t len,
                         int k,
                         int canonical,
                         KmcKmerState *state,
                         uint64_t *out_kmers) {
    int mode = kmc_simd_active_mode();
#if defined(__x86_64__) || defined(_M_X64)
    if (mode == 2) {
        return kmc_extract_kmers_avx512(seq, len, k, canonical, state, out_kmers);
    }
    if (mode == 1) {
        return kmc_extract_kmers_avx2(seq, len, k, canonical, state, out_kmers);
    }
#endif
    return kmc_extract_kmers_scalar(seq, len, k, canonical, state, out_kmers);
}
