/* SIMD ASCII amino-acid to reduced/encoded alphabet translation (AVX2).
 * Maps raw ASCII bytes -> code using a 27-byte table: indices 0..25 for A..Z (case-insensitive),
 * index 26 for all other bytes (non-letters, '*', etc.). */
#include <immintrin.h>
#include <stdint.h>
#include <stddef.h>

void mmsf_aa2num_avx2(const uint8_t *src, uint8_t *dst, size_t n, const uint8_t *lut27, const uint8_t *lut256) {
    /* lut27[0..25] = map('A'..'Z'), lut27[26] = x_code. */
    uint8_t lo16[16], hi16[16];
    for (int i = 0; i < 16; i++) lo16[i] = lut27[i];
    for (int i = 0; i < 10; i++) hi16[i] = lut27[16 + i];
    for (int i = 10; i < 16; i++) hi16[i] = lut27[26];
    const __m256i vLo = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)lo16));
    const __m256i vHi = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)hi16));
    const __m256i vMaskDF = _mm256_set1_epi8((char)0xDF);
    const __m256i vA = _mm256_set1_epi8('A');
    const __m256i vMax26 = _mm256_set1_epi8(26);
    const __m256i vBit4 = _mm256_set1_epi8(16);
    const __m256i vZero = _mm256_setzero_si256();
    const __m256i vHighBit = _mm256_set1_epi8((char)0x80);

    size_t i = 0;
    for (; i + 32 <= n; i += 32) {
        __m256i c = _mm256_loadu_si256((const __m256i *)(src + i));
        /* Non-ASCII bytes (high bit set) must map to x_code (index 26). */
        __m256i non_ascii = _mm256_and_si256(c, vHighBit);
        __m256i u = _mm256_and_si256(c, vMaskDF);
        /* unsigned (u - 'A'), clamped to 26 via min_epu8.
         * Note: if u < 'A', unsigned wrap puts it >= 191 > 26 -> clamps to 26. */
        __m256i idx = _mm256_min_epu8(_mm256_sub_epi8(u, vA), vMax26);
        /* Force non-ASCII to 26 as well. */
        __m256i is_non_ascii = _mm256_cmpgt_epi8(vZero, non_ascii);
        idx = _mm256_blendv_epi8(idx, vMax26, is_non_ascii);
        /* Select lo16 (idx < 16) vs hi16 (idx >= 16). */
        __m256i r_lo = _mm256_shuffle_epi8(vLo, idx);
        __m256i r_hi = _mm256_shuffle_epi8(vHi, _mm256_sub_epi8(idx, vBit4));
        __m256i sel = _mm256_cmpgt_epi8(idx, _mm256_set1_epi8(15));
        __m256i res = _mm256_blendv_epi8(r_lo, r_hi, sel);
        _mm256_storeu_si256((__m256i *)(dst + i), res);
    }
    for (; i < n; i++) {
        dst[i] = lut256[src[i]];
    }
}
