#include "sd2_simd.h"

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>

void sd2_encode_dna_2bit_avx2(const uint8_t *src, uint8_t *dst, size_t n) {
    const __m256i v_case = _mm256_set1_epi8(0x20);
    const __m256i v_a = _mm256_set1_epi8('a');
    const __m256i v_c = _mm256_set1_epi8('c');
    const __m256i v_g = _mm256_set1_epi8('g');
    const __m256i v_t = _mm256_set1_epi8('t');
    const __m256i v_u = _mm256_set1_epi8('u');
    const __m256i v_0 = _mm256_set1_epi8(0);
    const __m256i v_1 = _mm256_set1_epi8(1);
    const __m256i v_2 = _mm256_set1_epi8(2);
    const __m256i v_3 = _mm256_set1_epi8(3);
    const __m256i v_inv = _mm256_set1_epi8((char)255);

    size_t i = 0;
    for (; i + 32 <= n; i += 32) {
        __m256i x = _mm256_loadu_si256((const __m256i *)(src + i));
        __m256i lo = _mm256_or_si256(x, v_case);

        __m256i ma = _mm256_cmpeq_epi8(lo, v_a);
        __m256i mc = _mm256_cmpeq_epi8(lo, v_c);
        __m256i mg = _mm256_cmpeq_epi8(lo, v_g);
        __m256i mt = _mm256_or_si256(
            _mm256_cmpeq_epi8(lo, v_t),
            _mm256_cmpeq_epi8(lo, v_u)
        );

        __m256i res = v_inv;
        res = _mm256_blendv_epi8(res, v_0, ma);
        res = _mm256_blendv_epi8(res, v_1, mc);
        res = _mm256_blendv_epi8(res, v_2, mg);
        res = _mm256_blendv_epi8(res, v_3, mt);
        _mm256_storeu_si256((__m256i *)(dst + i), res);
    }
    if (i < n) {
        sd2_encode_dna_2bit_scalar(src + i, dst + i, n - i);
    }
}
#else
void sd2_encode_dna_2bit_avx2(const uint8_t *src, uint8_t *dst, size_t n) {
    sd2_encode_dna_2bit_scalar(src, dst, n);
}
#endif
