#include "sd2_simd.h"

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>

void sd2_encode_dna_2bit_avx512(const uint8_t *src, uint8_t *dst, size_t n) {
    const __m512i v_case = _mm512_set1_epi8(0x20);
    const __m512i v_a = _mm512_set1_epi8('a');
    const __m512i v_c = _mm512_set1_epi8('c');
    const __m512i v_g = _mm512_set1_epi8('g');
    const __m512i v_t = _mm512_set1_epi8('t');
    const __m512i v_u = _mm512_set1_epi8('u');
    const __m512i v_0 = _mm512_set1_epi8(0);
    const __m512i v_1 = _mm512_set1_epi8(1);
    const __m512i v_2 = _mm512_set1_epi8(2);
    const __m512i v_3 = _mm512_set1_epi8(3);
    const __m512i v_inv = _mm512_set1_epi8((char)255);

    size_t i = 0;
    for (; i + 64 <= n; i += 64) {
        __m512i x = _mm512_loadu_si512((const void *)(src + i));
        __m512i lo = _mm512_or_si512(x, v_case);

        __mmask64 ma = _mm512_cmpeq_epi8_mask(lo, v_a);
        __mmask64 mc = _mm512_cmpeq_epi8_mask(lo, v_c);
        __mmask64 mg = _mm512_cmpeq_epi8_mask(lo, v_g);
        __mmask64 mt = _mm512_cmpeq_epi8_mask(lo, v_t) |
                       _mm512_cmpeq_epi8_mask(lo, v_u);

        __m512i res = _mm512_mask_mov_epi8(v_inv, ma, v_0);
        res = _mm512_mask_mov_epi8(res, mc, v_1);
        res = _mm512_mask_mov_epi8(res, mg, v_2);
        res = _mm512_mask_mov_epi8(res, mt, v_3);
        _mm512_storeu_si512((void *)(dst + i), res);
    }
    if (i < n) {
        sd2_encode_dna_2bit_scalar(src + i, dst + i, n - i);
    }
}
#else
void sd2_encode_dna_2bit_avx512(const uint8_t *src, uint8_t *dst, size_t n) {
    sd2_encode_dna_2bit_scalar(src, dst, n);
}
#endif
