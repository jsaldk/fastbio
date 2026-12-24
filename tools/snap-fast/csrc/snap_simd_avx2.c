#include "snap_simd.h"

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>

uint32_t snap_hamming_avx2(const uint8_t *ref, const uint8_t *read,
                           size_t len, uint32_t limit) {
    uint32_t d = 0;
    size_t i = 0;
    const __m256i three = _mm256_set1_epi8(3);
    while (i + 32 <= len) {
        __m256i a = _mm256_loadu_si256((const __m256i *)(ref + i));
        __m256i b = _mm256_loadu_si256((const __m256i *)(read + i));
        __m256i eq = _mm256_cmpeq_epi8(a, b);
        /* max(a,b) > 3  <=>  subs_epu8(max(a,b), 3) != 0 */
        __m256i mx = _mm256_max_epu8(a, b);
        __m256i n_mask = _mm256_cmpgt_epi8(_mm256_subs_epu8(mx, three), _mm256_setzero_si256());
        __m256i mismatch = _mm256_or_si256(_mm256_andnot_si256(eq, _mm256_set1_epi8(-1)), n_mask);
        uint32_t bits = (uint32_t)_mm256_movemask_epi8(mismatch);
        d += (uint32_t)__builtin_popcount(bits);
        if (d > limit) {
            return limit + 1;
        }
        i += 32;
    }
    while (i < len) {
        uint8_t a = ref[i];
        uint8_t b = read[i];
        if (a != b || a >= 4 || b >= 4) {
            d++;
            if (d > limit) {
                return limit + 1;
            }
        }
        i++;
    }
    return d;
}

uint32_t snap_banded_avx2(const uint8_t *ref, size_t ref_len,
                          const uint8_t *read, size_t read_len,
                          uint32_t max_dist, uint32_t *out_end_pos) {
    uint32_t hd = UINT32_MAX;
    if (ref_len >= read_len + max_dist) {
        hd = snap_hamming_avx2(ref + max_dist, read, read_len, max_dist);
        if (hd <= 1u) {
            if (out_end_pos) *out_end_pos = (uint32_t)(read_len + max_dist);
            return hd;
        }
    }
    return snap_banded_scalar_with_hd(ref, ref_len, read, read_len, max_dist, hd, out_end_pos);
}

#endif
