#include "abyss_simd.h"
#include <immintrin.h>

void abyss_encode_2bit_avx2(const uint8_t *src, uint8_t *dst, size_t len) {
    const __m256i mask_upper = _mm256_set1_epi8((char)0xDF);
    const __m256i vA = _mm256_set1_epi8('A');
    const __m256i vC = _mm256_set1_epi8('C');
    const __m256i vG = _mm256_set1_epi8('G');
    const __m256i vT = _mm256_set1_epi8('T');
    const __m256i vU = _mm256_set1_epi8('U');
    const __m256i c0 = _mm256_set1_epi8(0);
    const __m256i c1 = _mm256_set1_epi8(1);
    const __m256i c2 = _mm256_set1_epi8(2);
    const __m256i c3 = _mm256_set1_epi8(3);
    const __m256i c4 = _mm256_set1_epi8(4);

    size_t i = 0;
    for (; i + 32 <= len; i += 32) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(const void *)(src + i));
        __m256i u = _mm256_and_si256(v, mask_upper);
        __m256i mA = _mm256_cmpeq_epi8(u, vA);
        __m256i mC = _mm256_cmpeq_epi8(u, vC);
        __m256i mG = _mm256_cmpeq_epi8(u, vG);
        __m256i mTU = _mm256_or_si256(_mm256_cmpeq_epi8(u, vT), _mm256_cmpeq_epi8(u, vU));

        __m256i out = c4;
        out = _mm256_blendv_epi8(out, c0, mA);
        out = _mm256_blendv_epi8(out, c1, mC);
        out = _mm256_blendv_epi8(out, c2, mG);
        out = _mm256_blendv_epi8(out, c3, mTU);
        _mm256_storeu_si256((__m256i *)(void *)(dst + i), out);
    }
    if (i < len) {
        abyss_encode_2bit_scalar(src + i, dst + i, len - i);
    }
}

void abyss_revcomp_2bit_avx2(const uint8_t *src, uint8_t *dst, size_t len) {
    const __m256i c3 = _mm256_set1_epi8(3);
    const __m256i c4 = _mm256_set1_epi8(4);
    const __m256i rev = _mm256_setr_epi8(
        15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0,
        15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0
    );

    size_t i = 0;
    for (; i + 32 <= len; i += 32) {
        size_t s = len - i - 32;
        __m256i v = _mm256_loadu_si256((const __m256i *)(const void *)(src + s));
        __m256i shuf = _mm256_shuffle_epi8(v, rev);
        __m256i swapped = _mm256_permute2x128_si256(shuf, shuf, 0x01);
        __m256i valid = _mm256_cmpgt_epi8(c4, swapped);
        __m256i comp = _mm256_sub_epi8(c3, swapped);
        __m256i out = _mm256_blendv_epi8(c4, comp, valid);
        _mm256_storeu_si256((__m256i *)(void *)(dst + i), out);
    }
    if (i < len) {
        for (size_t j = i; j < len; ++j) {
            uint8_t b = src[len - 1 - j];
            dst[j] = (b < 4u) ? (uint8_t)(3u - b) : 4u;
        }
    }
}
