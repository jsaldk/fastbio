#include "simd_kernels.h"

#if defined(__x86_64__) || defined(_M_X64)
#include <cpuid.h>
#endif

typedef void (*CountBasesFn)(const uint8_t *, size_t, uint64_t[5]);
typedef void (*AlignPairFn)(const uint8_t *, const uint8_t *, uint32_t,
                            const uint8_t *, const uint8_t *, uint32_t,
                            const PearAlignConfig *, PearAlignResult *);

static int32_t g_active_mode = PEAR_SIMD_SCALAR;
static CountBasesFn g_count_bases = pear_simd_count_bases_scalar;
static AlignPairFn g_align_pair = pear_simd_align_pair_scalar;

#if defined(__x86_64__) || defined(_M_X64)
static uint64_t read_xcr0(void) {
    uint32_t eax = 0, edx = 0;
    __asm__ __volatile__("xgetbv" : "=a"(eax), "=d"(edx) : "c"(0));
    return ((uint64_t)edx << 32) | eax;
}

static int32_t detect_best_x86_simd(void) {
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (!__get_cpuid(1, &eax, &ebx, &ecx, &edx)) {
        return PEAR_SIMD_SCALAR;
    }
    int has_osxsave = (ecx & (1u << 27)) != 0;
    int has_avx = (ecx & (1u << 28)) != 0;
    if (!has_osxsave || !has_avx) {
        return PEAR_SIMD_SCALAR;
    }
    uint64_t xcr0 = read_xcr0();
    int os_avx = ((xcr0 & 0x6u) == 0x6u);
    int os_avx512 = ((xcr0 & 0xE6u) == 0xE6u);
    if (!os_avx) {
        return PEAR_SIMD_SCALAR;
    }

    unsigned int max_leaf = __get_cpuid_max(0, NULL);
    if (max_leaf < 7) {
        return PEAR_SIMD_SCALAR;
    }
    __cpuid_count(7, 0, eax, ebx, ecx, edx);
    int has_avx2 = (ebx & (1u << 5)) != 0;
    int has_avx512f = (ebx & (1u << 16)) != 0;
    int has_avx512bw = (ebx & (1u << 30)) != 0;
    int has_avx512vl = (ebx & (1u << 31)) != 0;

    if (os_avx512 && has_avx512f && has_avx512bw && has_avx512vl) {
        return PEAR_SIMD_AVX512;
    }
    if (has_avx2) {
        return PEAR_SIMD_AVX2;
    }
    return PEAR_SIMD_SCALAR;
}
#endif

int32_t pear_simd_init(int32_t requested_mode) {
#if defined(__x86_64__) || defined(_M_X64)
    int32_t hw = detect_best_x86_simd();
#else
    int32_t hw = PEAR_SIMD_SCALAR;
#endif
    int32_t chosen = hw;
    if (requested_mode == PEAR_SIMD_SCALAR) {
        chosen = PEAR_SIMD_SCALAR;
    } else if (requested_mode == PEAR_SIMD_AVX2) {
        chosen = (hw >= PEAR_SIMD_AVX2) ? PEAR_SIMD_AVX2 : hw;
    } else if (requested_mode == PEAR_SIMD_AVX512) {
        chosen = (hw >= PEAR_SIMD_AVX512) ? PEAR_SIMD_AVX512 : hw;
    }

    g_active_mode = chosen;
#if defined(__x86_64__) || defined(_M_X64)
    if (chosen == PEAR_SIMD_AVX512) {
        g_count_bases = pear_simd_count_bases_avx512;
        g_align_pair = pear_simd_align_pair_avx512;
    } else if (chosen == PEAR_SIMD_AVX2) {
        g_count_bases = pear_simd_count_bases_avx2;
        g_align_pair = pear_simd_align_pair_avx2;
    } else {
        g_count_bases = pear_simd_count_bases_scalar;
        g_align_pair = pear_simd_align_pair_scalar;
    }
#else
    g_count_bases = pear_simd_count_bases_scalar;
    g_align_pair = pear_simd_align_pair_scalar;
#endif
    return chosen;
}

int32_t pear_simd_active_mode(void) {
    return g_active_mode;
}

void pear_simd_count_bases(const uint8_t *seq, size_t len, uint64_t counts[5]) {
    g_count_bases(seq, len, counts);
}

void pear_simd_align_pair(const uint8_t *r1_seq, const uint8_t *r1_qual, uint32_t n,
                          const uint8_t *r2_seq, const uint8_t *r2_qual, uint32_t m,
                          const PearAlignConfig *cfg,
                          PearAlignResult *out) {
    g_align_pair(r1_seq, r1_qual, n, r2_seq, r2_qual, m, cfg, out);
}
