#include "vf_simd.h"
#include <immintrin.h>

size_t vf_encode_dna_avx2(const uint8_t *src, uint8_t *dst, size_t len) {
    const __m256i vmask_up = _mm256_set1_epi8((char)0xDF);
    const __m256i va = _mm256_set1_epi8('A');
    const __m256i vc = _mm256_set1_epi8('C');
    const __m256i vg = _mm256_set1_epi8('G');
    const __m256i vt = _mm256_set1_epi8('T');
    const __m256i v0 = _mm256_set1_epi8(0);
    const __m256i v1 = _mm256_set1_epi8(1);
    const __m256i v2 = _mm256_set1_epi8(2);
    const __m256i v3 = _mm256_set1_epi8(3);
    const __m256i v4 = _mm256_set1_epi8(4);

    size_t i = 0;
    size_t valid = 0;

    while (i + 32 <= len) {
        __m256i x = _mm256_loadu_si256((const __m256i *)(src + i));
        __m256i up = _mm256_and_si256(x, vmask_up);

        __m256i ma = _mm256_cmpeq_epi8(up, va);
        __m256i mc = _mm256_cmpeq_epi8(up, vc);
        __m256i mg = _mm256_cmpeq_epi8(up, vg);
        __m256i mt = _mm256_cmpeq_epi8(up, vt);

        __m256i res = v4;
        res = _mm256_blendv_epi8(res, v0, ma);
        res = _mm256_blendv_epi8(res, v1, mc);
        res = _mm256_blendv_epi8(res, v2, mg);
        res = _mm256_blendv_epi8(res, v3, mt);

        _mm256_storeu_si256((__m256i *)(dst + i), res);

        __m256i any = _mm256_or_si256(_mm256_or_si256(ma, mc), _mm256_or_si256(mg, mt));
        uint32_t m = (uint32_t)_mm256_movemask_epi8(any);
        valid += (size_t)__builtin_popcount(m);
        i += 32;
    }

    if (i < len) {
        valid += vf_encode_dna_scalar(src + i, dst + i, len - i);
    }
    return valid;
}
