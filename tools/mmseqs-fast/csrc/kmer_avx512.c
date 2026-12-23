/* SIMD ASCII amino-acid to reduced/encoded alphabet translation (AVX-512BW/VL).
 * Maps 64 raw ASCII bytes per iteration. */
#include <immintrin.h>
#include <stdint.h>
#include <stddef.h>

void mmsf_aa2num_avx512(const uint8_t *src, uint8_t *dst, size_t n, const uint8_t *lut27, const uint8_t *lut256) {
    uint8_t lo16[16], hi16[16];
    for (int i = 0; i < 16; i++) lo16[i] = lut27[i];
    for (int i = 0; i < 10; i++) hi16[i] = lut27[16 + i];
    for (int i = 10; i < 16; i++) hi16[i] = lut27[26];
    const __m512i vLo = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)lo16));
    const __m512i vHi = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)hi16));
    const __m512i vMaskDF = _mm512_set1_epi8((char)0xDF);
    const __m512i vA = _mm512_set1_epi8('A');
    const __m512i vMax26 = _mm512_set1_epi8(26);
    const __m512i vBit4 = _mm512_set1_epi8(16);
    const __m512i vFifteen = _mm512_set1_epi8(15);
    const __m512i vZero = _mm512_setzero_si512();

    size_t i = 0;
    for (; i + 64 <= n; i += 64) {
        __m512i c = _mm512_loadu_si512((const void *)(src + i));
        __mmask64 non_ascii = _mm512_cmplt_epi8_mask(c, vZero);
        __m512i u = _mm512_and_si512(c, vMaskDF);
        __m512i idx = _mm512_min_epu8(_mm512_sub_epi8(u, vA), vMax26);
        idx = _mm512_mask_mov_epi8(idx, non_ascii, vMax26);
        __mmask64 ge16 = _mm512_cmpgt_epu8_mask(idx, vFifteen);
        __m512i r_lo = _mm512_shuffle_epi8(vLo, idx);
        __m512i r_hi = _mm512_shuffle_epi8(vHi, _mm512_sub_epi8(idx, vBit4));
        __m512i res = _mm512_mask_mov_epi8(r_lo, ge16, r_hi);
        _mm512_storeu_si512((void *)(dst + i), res);
    }
    for (; i < n; i++) {
        dst[i] = lut256[src[i]];
    }
}
