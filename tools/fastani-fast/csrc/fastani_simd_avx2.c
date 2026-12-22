#include "fastani_simd.h"
#include <immintrin.h>
#include <string.h>

size_t fastani_prep_seq_avx2(
    const uint8_t *src, size_t len,
    uint8_t *fwd_upper, uint8_t *rc_upper, uint8_t *is_bad) {
    size_t i = 0;
    size_t bad = 0;

    const __m256i v_case = _mm256_set1_epi8(0x20);
    const __m256i v_a = _mm256_set1_epi8('a');
    const __m256i v_c = _mm256_set1_epi8('c');
    const __m256i v_g = _mm256_set1_epi8('g');
    const __m256i v_t = _mm256_set1_epi8('t');
    const __m256i v_n = _mm256_set1_epi8('N');
    const __m256i v_mask7 = _mm256_set1_epi8(0x07);
    const __m256i v_one = _mm256_set1_epi8(1);
    const __m256i v_zero = _mm256_setzero_si256();
    /*
     * Uppercase ACGT low 3 bits:
     * 'A' (0x41) -> 1 -> 'T'
     * 'C' (0x43) -> 3 -> 'G'
     * 'T' (0x54) -> 4 -> 'A'
     * 'G' (0x47) -> 7 -> 'C'
     */
    const __m256i v_rc_lut = _mm256_setr_epi8(
        'N', 'T', 'N', 'G', 'A', 'N', 'N', 'C',
        'N', 'N', 'N', 'N', 'N', 'N', 'N', 'N',
        'N', 'T', 'N', 'G', 'A', 'N', 'N', 'C',
        'N', 'N', 'N', 'N', 'N', 'N', 'N', 'N');
    const __m256i v_rev16 = _mm256_setr_epi8(
        15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0,
        15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0);

    for (; i + 32 <= len; i += 32) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(src + i));
        __m256i lo = _mm256_or_si256(v, v_case);
        __m256i m_ac = _mm256_or_si256(_mm256_cmpeq_epi8(lo, v_a), _mm256_cmpeq_epi8(lo, v_c));
        __m256i m_gt = _mm256_or_si256(_mm256_cmpeq_epi8(lo, v_g), _mm256_cmpeq_epi8(lo, v_t));
        __m256i valid = _mm256_or_si256(m_ac, m_gt);

        __m256i up = _mm256_andnot_si256(v_case, v);
        up = _mm256_blendv_epi8(v_n, up, valid);
        _mm256_storeu_si256((__m256i *)(fwd_upper + i), up);

        __m256i idx = _mm256_and_si256(up, v_mask7);
        __m256i comp = _mm256_shuffle_epi8(v_rc_lut, idx);
        comp = _mm256_blendv_epi8(v_n, comp, valid);
        __m256i rev_lanes = _mm256_shuffle_epi8(comp, v_rev16);
        __m256i rev = _mm256_permute2x128_si256(rev_lanes, rev_lanes, 0x01);
        _mm256_storeu_si256((__m256i *)(rc_upper + len - 32 - i), rev);

        uint32_t vmask = (uint32_t)_mm256_movemask_epi8(valid);
        if (vmask == 0xFFFFFFFFu) {
            _mm256_storeu_si256((__m256i *)(is_bad + i), v_zero);
        } else {
            __m256i badv = _mm256_andnot_si256(valid, v_one);
            _mm256_storeu_si256((__m256i *)(is_bad + i), badv);
            bad += (size_t)__builtin_popcount(~vmask);
        }
    }

    for (; i < len; ++i) {
        uint8_t c = src[i];
        uint8_t up = 'N', rc = 'N', b = 0;
        switch (c) {
            case 'A': case 'a': up = 'A'; rc = 'T'; break;
            case 'C': case 'c': up = 'C'; rc = 'G'; break;
            case 'G': case 'g': up = 'G'; rc = 'C'; break;
            case 'T': case 't': up = 'T'; rc = 'A'; break;
            default: b = 1; bad++; break;
        }
        fwd_upper[i] = up;
        rc_upper[len - 1 - i] = rc;
        is_bad[i] = b;
    }
    return bad;
}

void fastani_hash_kmers_avx2(
    const uint8_t *fwd_upper, const uint8_t *rc_upper,
    size_t len, uint32_t k, uint32_t *out_hashes) {
    /*
     * AVX2 lacks native 64x64->64 multiply; 4-way unrolled scalar ILP using
     * hardware 1/cycle imulq outperforms emulated AVX2 64-bit multiplies.
     */
    fastani_hash_kmers_scalar(fwd_upper, rc_upper, len, k, out_hashes);
}
