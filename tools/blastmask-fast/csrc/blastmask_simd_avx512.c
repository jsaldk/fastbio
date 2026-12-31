#include "blastmask_simd.h"
#include <immintrin.h>

/*
 * AVX-512 kernels — strictly unaligned loads/stores (_mm512_loadu_* / _mm512_storeu_*),
 * zero aligned zmm memory operands.
 */

int blastmask_encode_aa_avx512(const uint8_t *src, uint8_t *dst, size_t len) {
    static const uint8_t LUT_LO_16[16] = {
        0, 20, 1, 2, 3, 4, 5, 6, 7, 20, 8, 9, 10, 11, 20, 12
    };
    static const uint8_t LUT_HI_16[16] = {
        13, 14, 15, 16, 20, 17, 18, 20, 19, 20, 20, 20, 20, 20, 20, 20
    };
    const __m512i lut_lo = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)LUT_LO_16));
    const __m512i lut_hi = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)LUT_HI_16));
    const __m512i v_20 = _mm512_set1_epi8(20);
    const __m512i v_or = _mm512_set1_epi8(0x20);
    const __m512i v_a  = _mm512_set1_epi8('a');
    const __m512i v_16 = _mm512_set1_epi8(16);
    const __m512i v_25 = _mm512_set1_epi8(25);
    const __m512i v_15 = _mm512_set1_epi8(15);

    uint64_t bogus_mask = 0;
    size_t i = 0;
    for (; i + 64 <= len; i += 64) {
        __m512i v = _mm512_loadu_si512((const void *)(src + i));
        __m512i low = _mm512_or_si512(v, v_or);
        __m512i idx = _mm512_sub_epi8(low, v_a);
        __mmask64 valid = _mm512_cmple_epu8_mask(idx, v_25);
        __mmask64 is_hi = _mm512_cmpge_epu8_mask(idx, v_16);
        __m512i r_lo = _mm512_shuffle_epi8(lut_lo, _mm512_and_si512(idx, v_15));
        __m512i r_hi = _mm512_shuffle_epi8(lut_hi, _mm512_and_si512(_mm512_sub_epi8(idx, v_16), v_15));
        __m512i res = _mm512_mask_mov_epi8(r_lo, is_hi, r_hi);
        res = _mm512_mask_mov_epi8(v_20, valid, res);
        bogus_mask |= (uint64_t)_mm512_cmpeq_epi8_mask(res, v_20);
        _mm512_storeu_si512((void *)(dst + i), res);
    }
    int any_bogus = (bogus_mask != 0ULL) ? 1 : 0;
    if (i < len) {
        any_bogus |= blastmask_encode_aa_scalar(src + i, dst + i, len - i);
    }
    return any_bogus;
}

int blastmask_encode_dna_avx512(const uint8_t *src, uint8_t *dst, size_t len) {
    const __m512i v_or   = _mm512_set1_epi8(0x20);
    const __m512i v_c    = _mm512_set1_epi8('c');
    const __m512i v_g    = _mm512_set1_epi8('g');
    const __m512i v_t    = _mm512_set1_epi8('t');
    const __m512i v_u    = _mm512_set1_epi8('u');
    const __m512i v_n    = _mm512_set1_epi8('n');
    const __m512i v_dash = _mm512_set1_epi8('-');
    const __m512i v_zero = _mm512_setzero_si512();
    const __m512i v_1    = _mm512_set1_epi8(1);
    const __m512i v_2    = _mm512_set1_epi8(2);
    const __m512i v_3    = _mm512_set1_epi8(3);
    const __m512i v_4    = _mm512_set1_epi8(4);

    uint64_t any_n_mask = 0;
    size_t i = 0;
    for (; i + 64 <= len; i += 64) {
        __m512i v = _mm512_loadu_si512((const void *)(src + i));
        __m512i low = _mm512_or_si512(v, v_or);
        __mmask64 m_c = _mm512_cmpeq_epi8_mask(low, v_c);
        __mmask64 m_g = _mm512_cmpeq_epi8_mask(low, v_g);
        __mmask64 m_t = _mm512_cmpeq_epi8_mask(low, v_t) | _mm512_cmpeq_epi8_mask(low, v_u);
        __mmask64 m_n = _mm512_cmpeq_epi8_mask(low, v_n) | _mm512_cmpeq_epi8_mask(v, v_dash);
        any_n_mask |= (uint64_t)m_n;

        __m512i out = _mm512_mask_mov_epi8(v_zero, m_c, v_1);
        out = _mm512_mask_mov_epi8(out, m_g, v_2);
        out = _mm512_mask_mov_epi8(out, m_t, v_3);
        out = _mm512_mask_mov_epi8(out, m_n, v_4);
        _mm512_storeu_si512((void *)(dst + i), out);
    }
    int any_n = (any_n_mask != 0ULL) ? 1 : 0;
    if (i < len) {
        any_n |= blastmask_encode_dna_scalar(src + i, dst + i, len - i);
    }
    return any_n;
}

void blastmask_pack_triplets_avx512(const uint8_t *dna, uint8_t *tri, size_t len) {
    if (len < 3) return;
    size_t n = len - 2;
    const __m512i m30 = _mm512_set1_epi8(0x30);
    const __m512i m0c = _mm512_set1_epi8(0x0C);
    size_t i = 0;
    for (; i + 64 <= n; i += 64) {
        __m512i b0 = _mm512_loadu_si512((const void *)(dna + i));
        __m512i b1 = _mm512_loadu_si512((const void *)(dna + i + 1));
        __m512i b2 = _mm512_loadu_si512((const void *)(dna + i + 2));
        __m512i s0 = _mm512_and_si512(_mm512_slli_epi16(b0, 4), m30);
        __m512i s1 = _mm512_and_si512(_mm512_slli_epi16(b1, 2), m0c);
        __m512i t  = _mm512_or_si512(_mm512_or_si512(s0, s1), b2);
        _mm512_storeu_si512((void *)(tri + i), t);
    }
    for (; i < n; i++) {
        tri[i] = (uint8_t)((dna[i] << 4) | (dna[i + 1] << 2) | dna[i + 2]);
    }
}

void blastmask_normalize_upper_avx512(const uint8_t *src, uint8_t *dst, size_t len, int mode) {
    const __m512i v_a  = _mm512_set1_epi8('a');
    const __m512i v_25 = _mm512_set1_epi8(25);
    const __m512i v_32 = _mm512_set1_epi8(32);

    size_t i = 0;
    if (mode == 0) {
        const __m512i v_star = _mm512_set1_epi8('*');
        const __m512i v_dash = _mm512_set1_epi8('-');
        const __m512i v_x    = _mm512_set1_epi8('X');
        for (; i + 64 <= len; i += 64) {
            __m512i v = _mm512_loadu_si512((const void *)(src + i));
            __mmask64 is_lo = _mm512_cmple_epu8_mask(_mm512_sub_epi8(v, v_a), v_25);
            __m512i up = _mm512_mask_sub_epi8(v, is_lo, v, v_32);
            __mmask64 rep = _mm512_cmpeq_epi8_mask(up, v_star) | _mm512_cmpeq_epi8_mask(up, v_dash);
            up = _mm512_mask_mov_epi8(up, rep, v_x);
            _mm512_storeu_si512((void *)(dst + i), up);
        }
    } else {
        const __m512i v_u    = _mm512_set1_epi8('U');
        const __m512i v_t    = _mm512_set1_epi8('T');
        const __m512i v_dash = _mm512_set1_epi8('-');
        const __m512i v_n    = _mm512_set1_epi8('N');
        for (; i + 64 <= len; i += 64) {
            __m512i v = _mm512_loadu_si512((const void *)(src + i));
            __mmask64 is_lo = _mm512_cmple_epu8_mask(_mm512_sub_epi8(v, v_a), v_25);
            __m512i up = _mm512_mask_sub_epi8(v, is_lo, v, v_32);
            up = _mm512_mask_mov_epi8(up, _mm512_cmpeq_epi8_mask(up, v_u), v_t);
            up = _mm512_mask_mov_epi8(up, _mm512_cmpeq_epi8_mask(up, v_dash), v_n);
            _mm512_storeu_si512((void *)(dst + i), up);
        }
    }
    if (i < len) {
        blastmask_normalize_upper_scalar(src + i, dst + i, len - i, mode);
    }
}

size_t blastmask_find_next_trigger_avx512(const double *h, size_t n, size_t start, double locut) {
    const __m512d v_zero = _mm512_setzero_pd();
    const __m512d v_lo   = _mm512_set1_pd(locut);
    size_t i = start;
    for (; i + 8 <= n; i += 8) {
        __m512d v = _mm512_loadu_pd(h + i);
        __mmask8 m = _mm512_cmp_pd_mask(v, v_zero, _CMP_GE_OQ) &
                     _mm512_cmp_pd_mask(v, v_lo, _CMP_LE_OQ);
        if (m != 0) {
            return i + (size_t)__builtin_ctz((unsigned int)m);
        }
    }
    for (; i < n; i++) {
        double v = h[i];
        if (v >= 0.0 && v <= locut) return i;
    }
    return n;
}

size_t blastmask_find_newline_avx512(const uint8_t *src, size_t len) {
    const __m512i v_nl = _mm512_set1_epi8('\n');
    size_t i = 0;
    for (; i + 64 <= len; i += 64) {
        __m512i v = _mm512_loadu_si512((const void *)(src + i));
        __mmask64 m = _mm512_cmpeq_epi8_mask(v, v_nl);
        if (m != 0ULL) {
            return i + (size_t)__builtin_ctzll((unsigned long long)m);
        }
    }
    for (; i < len; i++) {
        if (src[i] == '\n') return i;
    }
    return len;
}
