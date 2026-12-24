#include "idba_simd.h"
#include <immintrin.h>

void idba_encode_2bit_avx512(const uint8_t *src, uint8_t *dst, size_t len) {
    const __m512i mask_upper = _mm512_set1_epi8((char)0xDF);
    const __m512i vA = _mm512_set1_epi8('A');
    const __m512i vC = _mm512_set1_epi8('C');
    const __m512i vG = _mm512_set1_epi8('G');
    const __m512i vT = _mm512_set1_epi8('T');
    const __m512i vU = _mm512_set1_epi8('U');
    const __m512i c0 = _mm512_set1_epi8(0);
    const __m512i c1 = _mm512_set1_epi8(1);
    const __m512i c2 = _mm512_set1_epi8(2);
    const __m512i c3 = _mm512_set1_epi8(3);
    const __m512i c4 = _mm512_set1_epi8(4);

    size_t i = 0;
    for (; i + 64 <= len; i += 64) {
        __m512i v = _mm512_loadu_si512((const void *)(src + i));
        __m512i u = _mm512_and_si512(v, mask_upper);
        __mmask64 mA = _mm512_cmpeq_epi8_mask(u, vA);
        __mmask64 mC = _mm512_cmpeq_epi8_mask(u, vC);
        __mmask64 mG = _mm512_cmpeq_epi8_mask(u, vG);
        __mmask64 mTU = _mm512_cmpeq_epi8_mask(u, vT) | _mm512_cmpeq_epi8_mask(u, vU);

        __m512i out = c4;
        out = _mm512_mask_mov_epi8(out, mA, c0);
        out = _mm512_mask_mov_epi8(out, mC, c1);
        out = _mm512_mask_mov_epi8(out, mG, c2);
        out = _mm512_mask_mov_epi8(out, mTU, c3);
        _mm512_storeu_si512((void *)(dst + i), out);
    }
    if (i < len) {
        idba_encode_2bit_scalar(src + i, dst + i, len - i);
    }
}

void idba_revcomp_2bit_avx512(const uint8_t *src, uint8_t *dst, size_t len) {
    const __m512i c3 = _mm512_set1_epi8(3);
    const __m512i c4 = _mm512_set1_epi8(4);
    const __m512i rev_lanes = _mm512_setr_epi64(7, 6, 5, 4, 3, 2, 1, 0);
    const __m512i rev_bytes = _mm512_broadcast_i32x4(_mm_setr_epi8(
        7, 6, 5, 4, 3, 2, 1, 0, 15, 14, 13, 12, 11, 10, 9, 8
    ));

    size_t i = 0;
    for (; i + 64 <= len; i += 64) {
        size_t s = len - i - 64;
        __m512i v = _mm512_loadu_si512((const void *)(src + s));
        __m512i p = _mm512_permutexvar_epi64(rev_lanes, v);
        __m512i r = _mm512_shuffle_epi8(p, rev_bytes);
        __mmask64 valid = _mm512_cmplt_epu8_mask(r, c4);
        __m512i comp = _mm512_sub_epi8(c3, r);
        __m512i out = _mm512_mask_mov_epi8(c4, valid, comp);
        _mm512_storeu_si512((void *)(dst + i), out);
    }
    if (i < len) {
        for (size_t j = i; j < len; ++j) {
            uint8_t b = src[len - 1 - j];
            dst[j] = (b < 4u) ? (uint8_t)(3u - b) : 4u;
        }
    }
}
