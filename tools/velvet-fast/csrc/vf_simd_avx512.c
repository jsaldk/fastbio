#include "vf_simd.h"
#include <immintrin.h>

/* Strictly unaligned loads/stores (_mm512_loadu_si512 / _mm512_storeu_si512). */
size_t vf_encode_dna_avx512(const uint8_t *src, uint8_t *dst, size_t len) {
    const __m512i vmask_up = _mm512_set1_epi8((char)0xDF);
    const __m512i va = _mm512_set1_epi8('A');
    const __m512i vc = _mm512_set1_epi8('C');
    const __m512i vg = _mm512_set1_epi8('G');
    const __m512i vt = _mm512_set1_epi8('T');
    const __m512i v0 = _mm512_set1_epi8(0);
    const __m512i v1 = _mm512_set1_epi8(1);
    const __m512i v2 = _mm512_set1_epi8(2);
    const __m512i v3 = _mm512_set1_epi8(3);
    const __m512i v4 = _mm512_set1_epi8(4);

    size_t i = 0;
    size_t valid = 0;

    while (i + 64 <= len) {
        __m512i x = _mm512_loadu_si512((const void *)(src + i));
        __m512i up = _mm512_and_si512(x, vmask_up);

        __mmask64 ma = _mm512_cmpeq_epi8_mask(up, va);
        __mmask64 mc = _mm512_cmpeq_epi8_mask(up, vc);
        __mmask64 mg = _mm512_cmpeq_epi8_mask(up, vg);
        __mmask64 mt = _mm512_cmpeq_epi8_mask(up, vt);

        __m512i res = v4;
        res = _mm512_mask_mov_epi8(res, ma, v0);
        res = _mm512_mask_mov_epi8(res, mc, v1);
        res = _mm512_mask_mov_epi8(res, mg, v2);
        res = _mm512_mask_mov_epi8(res, mt, v3);

        _mm512_storeu_si512((void *)(dst + i), res);

        __mmask64 any = ma | mc | mg | mt;
        valid += (size_t)__builtin_popcountll((unsigned long long)any);
        i += 64;
    }

    if (i < len) {
        valid += vf_encode_dna_scalar(src + i, dst + i, len - i);
    }
    return valid;
}
