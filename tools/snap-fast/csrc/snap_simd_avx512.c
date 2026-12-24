#include "snap_simd.h"

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>

/*
 * AVX-512 kernel strictly using unaligned loads/stores (_mm512_loadu_si512).
 * Zero aligned zmm memory operands are emitted.
 */
uint32_t snap_hamming_avx512(const uint8_t *ref, const uint8_t *read,
                             size_t len, uint32_t limit) {
    uint32_t d = 0;
    size_t i = 0;
    const __m512i three = _mm512_set1_epi8(3);
    while (i + 64 <= len) {
        __m512i a = _mm512_loadu_si512((const void *)(ref + i));
        __m512i b = _mm512_loadu_si512((const void *)(read + i));
        __mmask64 neq = _mm512_cmpneq_epi8_mask(a, b);
        __mmask64 a_n = _mm512_cmpgt_epu8_mask(a, three);
        __mmask64 b_n = _mm512_cmpgt_epu8_mask(b, three);
        uint64_t mismatch = (uint64_t)(neq | a_n | b_n);
        d += (uint32_t)__builtin_popcountll(mismatch);
        if (d > limit) {
            return limit + 1;
        }
        i += 64;
    }
    if (i < len) {
        size_t rem = len - i;
        __mmask64 mask = (rem == 64) ? ~0ULL : ((1ULL << rem) - 1ULL);
        __m512i a = _mm512_maskz_loadu_epi8(mask, ref + i);
        __m512i b = _mm512_maskz_loadu_epi8(mask, read + i);
        __mmask64 neq = _mm512_mask_cmpneq_epi8_mask(mask, a, b);
        __mmask64 a_n = _mm512_mask_cmpgt_epu8_mask(mask, a, three);
        __mmask64 b_n = _mm512_mask_cmpgt_epu8_mask(mask, b, three);
        uint64_t mismatch = (uint64_t)(neq | a_n | b_n);
        d += (uint32_t)__builtin_popcountll(mismatch);
        if (d > limit) {
            return limit + 1;
        }
    }
    return d;
}

uint32_t snap_banded_avx512(const uint8_t *ref, size_t ref_len,
                            const uint8_t *read, size_t read_len,
                            uint32_t max_dist, uint32_t *out_end_pos) {
    uint32_t hd = UINT32_MAX;
    if (ref_len >= read_len + max_dist) {
        hd = snap_hamming_avx512(ref + max_dist, read, read_len, max_dist);
        if (hd <= 1u) {
            if (out_end_pos) *out_end_pos = (uint32_t)(read_len + max_dist);
            return hd;
        }
    }
    return snap_banded_scalar_with_hd(ref, ref_len, read, read_len, max_dist, hd, out_end_pos);
}

#endif
