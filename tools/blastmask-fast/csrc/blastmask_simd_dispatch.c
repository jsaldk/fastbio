#include "blastmask_simd.h"

int blastmask_simd_detect(void) {
#if defined(__x86_64__) || defined(_M_X64)
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx512f") &&
        __builtin_cpu_supports("avx512bw") &&
        __builtin_cpu_supports("avx512vl")) {
        return BLASTMASK_SIMD_AVX512;
    }
    if (__builtin_cpu_supports("avx2")) {
        return BLASTMASK_SIMD_AVX2;
    }
#endif
    return BLASTMASK_SIMD_SCALAR;
}

void blastmask_encode_aa(const uint8_t *src, uint8_t *dst, size_t len, int level) {
#if defined(__x86_64__) || defined(_M_X64)
    if (level >= BLASTMASK_SIMD_AVX512) {
        blastmask_encode_aa_avx512(src, dst, len);
        return;
    }
    if (level >= BLASTMASK_SIMD_AVX2) {
        blastmask_encode_aa_avx2(src, dst, len);
        return;
    }
#else
    (void)level;
#endif
    blastmask_encode_aa_scalar(src, dst, len);
}

int blastmask_encode_dna(const uint8_t *src, uint8_t *dst, size_t len, int level) {
#if defined(__x86_64__) || defined(_M_X64)
    if (level >= BLASTMASK_SIMD_AVX512) {
        return blastmask_encode_dna_avx512(src, dst, len);
    }
    if (level >= BLASTMASK_SIMD_AVX2) {
        return blastmask_encode_dna_avx2(src, dst, len);
    }
#else
    (void)level;
#endif
    return blastmask_encode_dna_scalar(src, dst, len);
}

void blastmask_pack_triplets(const uint8_t *dna, uint8_t *tri, size_t len, int level) {
#if defined(__x86_64__) || defined(_M_X64)
    if (level >= BLASTMASK_SIMD_AVX512) {
        blastmask_pack_triplets_avx512(dna, tri, len);
        return;
    }
    if (level >= BLASTMASK_SIMD_AVX2) {
        blastmask_pack_triplets_avx2(dna, tri, len);
        return;
    }
#else
    (void)level;
#endif
    blastmask_pack_triplets_scalar(dna, tri, len);
}

void blastmask_normalize_upper(const uint8_t *src, uint8_t *dst, size_t len, int mode, int level) {
#if defined(__x86_64__) || defined(_M_X64)
    if (level >= BLASTMASK_SIMD_AVX512) {
        blastmask_normalize_upper_avx512(src, dst, len, mode);
        return;
    }
    if (level >= BLASTMASK_SIMD_AVX2) {
        blastmask_normalize_upper_avx2(src, dst, len, mode);
        return;
    }
#else
    (void)level;
#endif
    blastmask_normalize_upper_scalar(src, dst, len, mode);
}

int blastmask_seg_has_trigger(
    const uint8_t *aa,
    size_t len,
    uint32_t window,
    const double *clog2c,
    const double *thresh_lo,
    int level
) {
    (void)level;
    return blastmask_seg_has_trigger_scalar(aa, len, window, clog2c, thresh_lo);
}

size_t blastmask_find_next_trigger(
    const double *h,
    size_t n,
    size_t start,
    double locut,
    int level
) {
#if defined(__x86_64__) || defined(_M_X64)
    if (level >= BLASTMASK_SIMD_AVX512) {
        return blastmask_find_next_trigger_avx512(h, n, start, locut);
    }
    if (level >= BLASTMASK_SIMD_AVX2) {
        return blastmask_find_next_trigger_avx2(h, n, start, locut);
    }
#else
    (void)level;
#endif
    return blastmask_find_next_trigger_scalar(h, n, start, locut);
}
