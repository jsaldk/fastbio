#include "bam_simd.h"
#include <stdatomic.h>

enum {
    SIMD_UNINIT = 0,
    SIMD_SCALAR = 1,
    SIMD_AVX2   = 2,
    SIMD_AVX512 = 3
};

static _Atomic int g_simd_level = SIMD_UNINIT;

static int detect_simd_level(void) {
    int lvl = atomic_load_explicit(&g_simd_level, memory_order_acquire);
    if (lvl != SIMD_UNINIT) {
        return lvl;
    }
    int detected = SIMD_SCALAR;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx512f") &&
        __builtin_cpu_supports("avx512bw") &&
        __builtin_cpu_supports("avx512vl")) {
        detected = SIMD_AVX512;
    } else if (__builtin_cpu_supports("avx2")) {
        detected = SIMD_AVX2;
    }
#endif
    atomic_store_explicit(&g_simd_level, detected, memory_order_release);
    return detected;
}

const char *bam_simd_backend_name(void) {
    switch (detect_simd_level()) {
        case SIMD_AVX512: return "avx512";
        case SIMD_AVX2:   return "avx2";
        default:          return "scalar";
    }
}

void bam_decode_seq(const uint8_t *packed, size_t l_seq, uint8_t *out) {
#if defined(__x86_64__)
    int lvl = detect_simd_level();
    if (lvl == SIMD_AVX512) { bam_decode_seq_avx512(packed, l_seq, out); return; }
    if (lvl == SIMD_AVX2)   { bam_decode_seq_avx2(packed, l_seq, out);   return; }
#endif
    bam_decode_seq_scalar(packed, l_seq, out);
}

void bam_decode_seq_revcomp(const uint8_t *packed, size_t l_seq, uint8_t *out) {
#if defined(__x86_64__)
    int lvl = detect_simd_level();
    if (lvl == SIMD_AVX512) { bam_decode_seq_revcomp_avx512(packed, l_seq, out); return; }
    if (lvl == SIMD_AVX2)   { bam_decode_seq_revcomp_avx2(packed, l_seq, out);   return; }
#endif
    bam_decode_seq_revcomp_scalar(packed, l_seq, out);
}

void bam_encode_seq(const uint8_t *ascii, size_t l_seq, uint8_t *packed) {
    bam_encode_seq_scalar(ascii, l_seq, packed);
}

void bam_qual_to_ascii(const uint8_t *qual, size_t l_seq, uint8_t *out) {
#if defined(__x86_64__)
    int lvl = detect_simd_level();
    if (lvl == SIMD_AVX512) { bam_qual_to_ascii_avx512(qual, l_seq, out); return; }
    if (lvl == SIMD_AVX2)   { bam_qual_to_ascii_avx2(qual, l_seq, out);   return; }
#endif
    bam_qual_to_ascii_scalar(qual, l_seq, out);
}

void bam_qual_to_ascii_rev(const uint8_t *qual, size_t l_seq, uint8_t *out) {
#if defined(__x86_64__)
    int lvl = detect_simd_level();
    if (lvl == SIMD_AVX512) { bam_qual_to_ascii_rev_avx512(qual, l_seq, out); return; }
    if (lvl == SIMD_AVX2)   { bam_qual_to_ascii_rev_avx2(qual, l_seq, out);   return; }
#endif
    bam_qual_to_ascii_rev_scalar(qual, l_seq, out);
}

void bam_ascii_to_qual(const uint8_t *ascii, size_t l_seq, uint8_t *out) {
#if defined(__x86_64__)
    int lvl = detect_simd_level();
    if (lvl == SIMD_AVX512) { bam_ascii_to_qual_avx512(ascii, l_seq, out); return; }
    if (lvl == SIMD_AVX2)   { bam_ascii_to_qual_avx2(ascii, l_seq, out);   return; }
#endif
    bam_ascii_to_qual_scalar(ascii, l_seq, out);
}

uint32_t bam_sum_qual_ge15(const uint8_t *qual, size_t l_seq) {
#if defined(__x86_64__)
    int lvl = detect_simd_level();
    if (lvl == SIMD_AVX512) { return bam_sum_qual_ge15_avx512(qual, l_seq); }
    if (lvl == SIMD_AVX2)   { return bam_sum_qual_ge15_avx2(qual, l_seq); }
#endif
    return bam_sum_qual_ge15_scalar(qual, l_seq);
}
