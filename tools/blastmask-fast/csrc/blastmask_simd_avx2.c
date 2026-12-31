#include "blastmask_simd.h"
#include <immintrin.h>

/*
 * AVX2 kernels — strictly unaligned loads/stores (_mm256_loadu_* / _mm256_storeu_*).
 */

int blastmask_encode_aa_avx2(const uint8_t *src, uint8_t *dst, size_t len) {
    /*
     * Map 'a'..'z' (0..25) into 0..19 (standard 20 AA) or 20 (B,J,O,U,X,Z):
     *   0:A=0  1:B=20 2:C=1  3:D=2  4:E=3  5:F=4  6:G=5  7:H=6
     *   8:I=7  9:J=20 10:K=8 11:L=9 12:M=10 13:N=11 14:O=20 15:P=12
     *  16:Q=13 17:R=14 18:S=15 19:T=16 20:U=20 21:V=17 22:W=18 23:X=20
     *  24:Y=19 25:Z=20 26..31:20
     */
    const __m256i lut_lo = _mm256_setr_epi8(
        0, 20, 1, 2, 3, 4, 5, 6, 7, 20, 8, 9, 10, 11, 20, 12,
        0, 20, 1, 2, 3, 4, 5, 6, 7, 20, 8, 9, 10, 11, 20, 12
    );
    const __m256i lut_hi = _mm256_setr_epi8(
        13, 14, 15, 16, 20, 17, 18, 20, 19, 20, 20, 20, 20, 20, 20, 20,
        13, 14, 15, 16, 20, 17, 18, 20, 19, 20, 20, 20, 20, 20, 20, 20
    );
    const __m256i v_20 = _mm256_set1_epi8(20);
    const __m256i v_or = _mm256_set1_epi8(0x20);
    const __m256i v_a  = _mm256_set1_epi8('a');
    const __m256i v_16 = _mm256_set1_epi8(16);
    const __m256i v_25 = _mm256_set1_epi8(25);
    const __m256i v_bias = _mm256_set1_epi8((char)0x80);
    const __m256i v_25_biased = _mm256_xor_si256(v_25, v_bias);
    const __m256i v_15 = _mm256_set1_epi8(15);

    __m256i acc_bogus = _mm256_setzero_si256();
    size_t i = 0;
    for (; i + 32 <= len; i += 32) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(src + i));
        __m256i low = _mm256_or_si256(v, v_or);
        __m256i idx = _mm256_sub_epi8(low, v_a);
        /* Unsigned compare: idx > 25 iff (idx ^ 0x80) > (25 ^ 0x80) */
        __m256i invalid = _mm256_cmpgt_epi8(_mm256_xor_si256(idx, v_bias), v_25_biased);
        __m256i is_hi = _mm256_cmpgt_epi8(idx, v_15);
        __m256i idx_hi = _mm256_sub_epi8(idx, v_16);
        __m256i r_lo = _mm256_shuffle_epi8(lut_lo, _mm256_and_si256(idx, v_15));
        __m256i r_hi = _mm256_shuffle_epi8(lut_hi, _mm256_and_si256(idx_hi, v_15));
        __m256i res = _mm256_blendv_epi8(r_lo, r_hi, is_hi);
        res = _mm256_blendv_epi8(res, v_20, invalid);
        acc_bogus = _mm256_or_si256(acc_bogus, _mm256_cmpeq_epi8(res, v_20));
        _mm256_storeu_si256((__m256i *)(dst + i), res);
    }
    int any_bogus = (_mm256_movemask_epi8(acc_bogus) != 0) ? 1 : 0;
    if (i < len) {
        any_bogus |= blastmask_encode_aa_scalar(src + i, dst + i, len - i);
    }
    return any_bogus;
}

int blastmask_encode_dna_avx2(const uint8_t *src, uint8_t *dst, size_t len) {
    const __m256i v_or = _mm256_set1_epi8(0x20);
    const __m256i v_c  = _mm256_set1_epi8('c');
    const __m256i v_g  = _mm256_set1_epi8('g');
    const __m256i v_t  = _mm256_set1_epi8('t');
    const __m256i v_u  = _mm256_set1_epi8('u');
    const __m256i v_n  = _mm256_set1_epi8('n');
    const __m256i v_dash = _mm256_set1_epi8('-');
    const __m256i v_1  = _mm256_set1_epi8(1);
    const __m256i v_2  = _mm256_set1_epi8(2);
    const __m256i v_3  = _mm256_set1_epi8(3);
    const __m256i v_4  = _mm256_set1_epi8(4);

    __m256i acc_n = _mm256_setzero_si256();
    size_t i = 0;
    for (; i + 32 <= len; i += 32) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(src + i));
        __m256i low = _mm256_or_si256(v, v_or);
        __m256i m_c = _mm256_cmpeq_epi8(low, v_c);
        __m256i m_g = _mm256_cmpeq_epi8(low, v_g);
        __m256i m_t = _mm256_or_si256(_mm256_cmpeq_epi8(low, v_t), _mm256_cmpeq_epi8(low, v_u));
        __m256i m_n = _mm256_or_si256(_mm256_cmpeq_epi8(low, v_n), _mm256_cmpeq_epi8(v, v_dash));
        acc_n = _mm256_or_si256(acc_n, m_n);

        __m256i out = _mm256_and_si256(m_c, v_1);
        out = _mm256_or_si256(out, _mm256_and_si256(m_g, v_2));
        out = _mm256_or_si256(out, _mm256_and_si256(m_t, v_3));
        out = _mm256_or_si256(out, _mm256_and_si256(m_n, v_4));
        _mm256_storeu_si256((__m256i *)(dst + i), out);
    }
    int any_n = (_mm256_movemask_epi8(acc_n) != 0) ? 1 : 0;
    if (i < len) {
        any_n |= blastmask_encode_dna_scalar(src + i, dst + i, len - i);
    }
    return any_n;
}

void blastmask_pack_triplets_avx2(const uint8_t *dna, uint8_t *tri, size_t len) {
    if (len < 3) return;
    size_t n = len - 2;
    size_t i = 0;
    for (; i + 32 <= n; i += 32) {
        __m256i b0 = _mm256_loadu_si256((const __m256i *)(dna + i));
        __m256i b1 = _mm256_loadu_si256((const __m256i *)(dna + i + 1));
        __m256i b2 = _mm256_loadu_si256((const __m256i *)(dna + i + 2));
        /* Shift lanes left by 4 and 2 using 16-bit shift + mask (since values are 0..3) */
        __m256i s0 = _mm256_and_si256(_mm256_slli_epi16(b0, 4), _mm256_set1_epi8(0x30));
        __m256i s1 = _mm256_and_si256(_mm256_slli_epi16(b1, 2), _mm256_set1_epi8(0x0C));
        __m256i t  = _mm256_or_si256(_mm256_or_si256(s0, s1), b2);
        _mm256_storeu_si256((__m256i *)(tri + i), t);
    }
    for (; i < n; i++) {
        tri[i] = (uint8_t)((dna[i] << 4) | (dna[i + 1] << 2) | dna[i + 2]);
    }
}

void blastmask_normalize_upper_avx2(const uint8_t *src, uint8_t *dst, size_t len, int mode) {
    const __m256i v_a = _mm256_set1_epi8('a');
    const __m256i v_25 = _mm256_set1_epi8(25);
    const __m256i v_bias = _mm256_set1_epi8((char)0x80);
    const __m256i v_25_b = _mm256_xor_si256(v_25, v_bias);
    const __m256i v_32 = _mm256_set1_epi8(32);

    size_t i = 0;
    if (mode == 0) {
        const __m256i v_star = _mm256_set1_epi8('*');
        const __m256i v_dash = _mm256_set1_epi8('-');
        const __m256i v_x    = _mm256_set1_epi8('X');
        for (; i + 32 <= len; i += 32) {
            __m256i v = _mm256_loadu_si256((const __m256i *)(src + i));
            __m256i d = _mm256_sub_epi8(v, v_a);
            __m256i not_lo = _mm256_cmpgt_epi8(_mm256_xor_si256(d, v_bias), v_25_b);
            __m256i up = _mm256_sub_epi8(v, _mm256_andnot_si256(not_lo, v_32));
            __m256i rep = _mm256_or_si256(_mm256_cmpeq_epi8(up, v_star), _mm256_cmpeq_epi8(up, v_dash));
            up = _mm256_blendv_epi8(up, v_x, rep);
            _mm256_storeu_si256((__m256i *)(dst + i), up);
        }
    } else {
        const __m256i v_u    = _mm256_set1_epi8('U');
        const __m256i v_t    = _mm256_set1_epi8('T');
        const __m256i v_dash = _mm256_set1_epi8('-');
        const __m256i v_n    = _mm256_set1_epi8('N');
        for (; i + 32 <= len; i += 32) {
            __m256i v = _mm256_loadu_si256((const __m256i *)(src + i));
            __m256i d = _mm256_sub_epi8(v, v_a);
            __m256i not_lo = _mm256_cmpgt_epi8(_mm256_xor_si256(d, v_bias), v_25_b);
            __m256i up = _mm256_sub_epi8(v, _mm256_andnot_si256(not_lo, v_32));
            up = _mm256_blendv_epi8(up, v_t, _mm256_cmpeq_epi8(up, v_u));
            up = _mm256_blendv_epi8(up, v_n, _mm256_cmpeq_epi8(up, v_dash));
            _mm256_storeu_si256((__m256i *)(dst + i), up);
        }
    }
    if (i < len) {
        blastmask_normalize_upper_scalar(src + i, dst + i, len - i, mode);
    }
}

size_t blastmask_find_next_trigger_avx2(const double *h, size_t n, size_t start, double locut) {
    const __m256d v_zero = _mm256_setzero_pd();
    const __m256d v_lo   = _mm256_set1_pd(locut);
    size_t i = start;
    for (; i + 4 <= n; i += 4) {
        __m256d v = _mm256_loadu_pd(h + i);
        __m256d ge0 = _mm256_cmp_pd(v, v_zero, _CMP_GE_OQ);
        __m256d le  = _mm256_cmp_pd(v, v_lo, _CMP_LE_OQ);
        int mask = _mm256_movemask_pd(_mm256_and_pd(ge0, le));
        if (mask != 0) {
            return i + (size_t)__builtin_ctz((unsigned int)mask);
        }
    }
    for (; i < n; i++) {
        double v = h[i];
        if (v >= 0.0 && v <= locut) return i;
    }
    return n;
}

size_t blastmask_find_newline_avx2(const uint8_t *src, size_t len) {
    const __m256i v_nl = _mm256_set1_epi8('\n');
    size_t i = 0;
    for (; i + 32 <= len; i += 32) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(src + i));
        int mask = _mm256_movemask_epi8(_mm256_cmpeq_epi8(v, v_nl));
        if (mask != 0) {
            return i + (size_t)__builtin_ctz((unsigned int)mask);
        }
    }
    for (; i < len; i++) {
        if (src[i] == '\n') return i;
    }
    return len;
}
