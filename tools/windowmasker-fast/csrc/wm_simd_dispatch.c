#include "wm_simd.h"
#include <stdatomic.h>

#if defined(__x86_64__) || defined(_M_X64)
#include <cpuid.h>

static _Atomic int g_wm_simd_level = -1;

static uint64_t read_xcr0(void) {
    uint32_t eax = 0, edx = 0;
    __asm__ __volatile__("xgetbv" : "=a"(eax), "=d"(edx) : "c"(0));
    return ((uint64_t)edx << 32) | (uint64_t)eax;
}

static int wm_simd_detect_uncached(void) {
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (!__get_cpuid(1, &eax, &ebx, &ecx, &edx)) {
        return WM_SIMD_SCALAR;
    }
    /* OSXSAVE (bit 27) & AVX (bit 28) */
    if (((ecx >> 27) & 1U) == 0U || ((ecx >> 28) & 1U) == 0U) {
        return WM_SIMD_SCALAR;
    }
    uint64_t xcr0 = read_xcr0();
    if ((xcr0 & 0x6ULL) != 0x6ULL) {
        return WM_SIMD_SCALAR;
    }

    unsigned int max_leaf = __get_cpuid_max(0, NULL);
    if (max_leaf < 7) {
        return WM_SIMD_SCALAR;
    }
    __cpuid_count(7, 0, eax, ebx, ecx, edx);
    int has_avx2 = (int)((ebx >> 5) & 1U);
    int has_avx512 = (int)(((ebx >> 16) & 1U) && ((ebx >> 30) & 1U) && ((ebx >> 31) & 1U));
    if (has_avx512 && ((xcr0 & 0xE6ULL) == 0xE6ULL)) {
        return WM_SIMD_AVX512;
    }
    if (has_avx2) {
        return WM_SIMD_AVX2;
    }
    return WM_SIMD_SCALAR;
}

int wm_simd_detect(void) {
    int cached = atomic_load_explicit(&g_wm_simd_level, memory_order_relaxed);
    if (cached >= 0) {
        return cached;
    }
    int detected = wm_simd_detect_uncached();
    atomic_store_explicit(&g_wm_simd_level, detected, memory_order_relaxed);
    return detected;
}
#else
int wm_simd_detect(void) {
    return WM_SIMD_SCALAR;
}
#endif

int wm_encode_dna_strict(const uint8_t *src, uint8_t *dst, size_t len, int level) {
#if defined(__x86_64__) || defined(_M_X64)
    if (level >= WM_SIMD_AVX512) return wm_encode_dna_strict_avx512(src, dst, len);
    if (level >= WM_SIMD_AVX2)   return wm_encode_dna_strict_avx2(src, dst, len);
#else
    (void)level;
#endif
    return wm_encode_dna_strict_scalar(src, dst, len);
}

int wm_encode_dna_dust(const uint8_t *src, uint8_t *dst, size_t len, int level) {
#if defined(__x86_64__) || defined(_M_X64)
    if (level >= WM_SIMD_AVX512) return wm_encode_dna_dust_avx512(src, dst, len);
    if (level >= WM_SIMD_AVX2)   return wm_encode_dna_dust_avx2(src, dst, len);
#else
    (void)level;
#endif
    return wm_encode_dna_dust_scalar(src, dst, len);
}

void wm_pack_triplets(const uint8_t *dna, uint8_t *tri, size_t len, int level) {
#if defined(__x86_64__) || defined(_M_X64)
    if (level >= WM_SIMD_AVX512) { wm_pack_triplets_avx512(dna, tri, len); return; }
    if (level >= WM_SIMD_AVX2)   { wm_pack_triplets_avx2(dna, tri, len); return; }
#else
    (void)level;
#endif
    wm_pack_triplets_scalar(dna, tri, len);
}

void wm_normalize_upper(const uint8_t *src, uint8_t *dst, size_t len, int level) {
#if defined(__x86_64__) || defined(_M_X64)
    if (level >= WM_SIMD_AVX512) { wm_normalize_upper_avx512(src, dst, len); return; }
    if (level >= WM_SIMD_AVX2)   { wm_normalize_upper_avx2(src, dst, len); return; }
#else
    (void)level;
#endif
    wm_normalize_upper_scalar(src, dst, len);
}

void wm_extract_canon_batch(
    const uint8_t *dna,
    size_t len,
    uint32_t unit_len,
    uint32_t *out_canon,
    int level
) {
#if defined(__x86_64__) || defined(_M_X64)
    if (level >= WM_SIMD_AVX512) { wm_extract_canon_batch_avx512(dna, len, unit_len, out_canon); return; }
    if (level >= WM_SIMD_AVX2)   { wm_extract_canon_batch_avx2(dna, len, unit_len, out_canon); return; }
#else
    (void)level;
#endif
    wm_extract_canon_batch_scalar(dna, len, unit_len, out_canon);
}

void wm_classify_prefix_windows(
    const uint32_t *prefix,
    size_t n_win,
    uint32_t k_units,
    uint32_t ext_sum,
    uint32_t thr_sum,
    uint16_t *out_ext_bits,
    uint16_t *out_trig_bits,
    int level
) {
#if defined(__x86_64__) || defined(_M_X64)
    if (level >= WM_SIMD_AVX512) {
        wm_classify_prefix_windows_avx512(prefix, n_win, k_units, ext_sum, thr_sum, out_ext_bits, out_trig_bits);
        return;
    }
    if (level >= WM_SIMD_AVX2) {
        wm_classify_prefix_windows_avx2(prefix, n_win, k_units, ext_sum, thr_sum, out_ext_bits, out_trig_bits);
        return;
    }
#else
    (void)level;
#endif
    wm_classify_prefix_windows_scalar(prefix, n_win, k_units, ext_sum, thr_sum, out_ext_bits, out_trig_bits);
}
