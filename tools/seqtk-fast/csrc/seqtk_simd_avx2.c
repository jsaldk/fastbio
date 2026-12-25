#include "seqtk_simd.h"
#include <immintrin.h>

static inline __m256i avx2_reverse_bytes(__m256i v) {
    const __m256i shuf = _mm256_setr_epi8(
        15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0,
        15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0
    );
    __m256i rev_lanes = _mm256_shuffle_epi8(v, shuf);
    return _mm256_permute2x128_si256(rev_lanes, rev_lanes, 0x01);
}

static inline int avx2_all_ascii_letters(__m256i v) {
    __m256i lower = _mm256_or_si256(v, _mm256_set1_epi8(0x20));
    __m256i shifted = _mm256_sub_epi8(lower, _mm256_set1_epi8((char)0xE1));
    __m256i is_let = _mm256_cmpgt_epi8(_mm256_set1_epi8(-102), shifted);
    return _mm256_movemask_epi8(is_let) == -1;
}

static inline __m256i avx2_comp_letters(__m256i v) {
    const __m256i lo_lut = _mm256_setr_epi8(
        '@','T','V','G','H','E','F','C','D','I','J','M','L','K','N','O',
        '@','T','V','G','H','E','F','C','D','I','J','M','L','K','N','O'
    );
    const __m256i hi_lut = _mm256_setr_epi8(
        'P','Q','Y','S','A','A','B','W','X','R','Z','[','\\',']','^','_',
        'P','Q','Y','S','A','A','B','W','X','R','Z','[','\\',']','^','_'
    );
    __m256i case_bit = _mm256_and_si256(v, _mm256_set1_epi8(0x20));
    __m256i idx = _mm256_and_si256(v, _mm256_set1_epi8(0x1F));
    /* idx in 1..15 -> bit 4 is 0; idx in 16..26 -> bit 4 is 1 */
    __m256i is_hi = _mm256_cmpgt_epi8(idx, _mm256_set1_epi8(15));
    __m256i c_lo = _mm256_shuffle_epi8(lo_lut, idx);
    __m256i c_hi = _mm256_shuffle_epi8(hi_lut, _mm256_and_si256(idx, _mm256_set1_epi8(0x0F)));
    __m256i comp = _mm256_blendv_epi8(c_lo, c_hi, is_hi);
    return _mm256_or_si256(comp, case_bit);
}

void seqtk_revcomp_copy_avx2(const uint8_t *src, uint8_t *dst, size_t len) {
    size_t i = 0;
    while (i + 32 <= len) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(src + len - i - 32));
        if (__builtin_expect(avx2_all_ascii_letters(v), 1)) {
            __m256i rc = avx2_reverse_bytes(avx2_comp_letters(v));
            _mm256_storeu_si256((__m256i *)(dst + i), rc);
        } else {
            for (size_t k = 0; k < 32; ++k) {
                dst[i + k] = seqtk_comp_tab[src[len - 1 - (i + k)]];
            }
        }
        i += 32;
    }
    if (i + 16 <= len) {
        const __m128i shuf = _mm_setr_epi8(15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0);
        const __m128i lo_lut = _mm_setr_epi8(
            '@','T','V','G','H','E','F','C','D','I','J','M','L','K','N','O'
        );
        const __m128i hi_lut = _mm_setr_epi8(
            'P','Q','Y','S','A','A','B','W','X','R','Z','[','\\',']','^','_'
        );
        __m128i v = _mm_loadu_si128((const __m128i *)(src + len - i - 16));
        __m128i lower = _mm_or_si128(v, _mm_set1_epi8(0x20));
        __m128i is_let = _mm_cmpgt_epi8(_mm_set1_epi8(-102), _mm_sub_epi8(lower, _mm_set1_epi8((char)0xE1)));
        if (__builtin_expect(_mm_movemask_epi8(is_let) == 0xFFFF, 1)) {
            __m128i case_bit = _mm_and_si128(v, _mm_set1_epi8(0x20));
            __m128i idx = _mm_and_si128(v, _mm_set1_epi8(0x1F));
            __m128i is_hi = _mm_cmpgt_epi8(idx, _mm_set1_epi8(15));
            __m128i c_lo = _mm_shuffle_epi8(lo_lut, idx);
            __m128i c_hi = _mm_shuffle_epi8(hi_lut, _mm_and_si128(idx, _mm_set1_epi8(0x0F)));
            __m128i comp = _mm_or_si128(_mm_blendv_epi8(c_lo, c_hi, is_hi), case_bit);
            _mm_storeu_si128((__m128i *)(dst + i), _mm_shuffle_epi8(comp, shuf));
        } else {
            for (size_t k = 0; k < 16; ++k) {
                dst[i + k] = seqtk_comp_tab[src[len - 1 - (i + k)]];
            }
        }
        i += 16;
    }
    for (; i < len; ++i) {
        dst[i] = seqtk_comp_tab[src[len - 1 - i]];
    }
}

void seqtk_revcomp_inplace_avx2(uint8_t *seq, size_t len) {
    size_t lo = 0;
    size_t hi = len;
    while (hi - lo >= 64) {
        hi -= 32;
        __m256i vl = _mm256_loadu_si256((const __m256i *)(seq + lo));
        __m256i vr = _mm256_loadu_si256((const __m256i *)(seq + hi));
        if (__builtin_expect(avx2_all_ascii_letters(vl) && avx2_all_ascii_letters(vr), 1)) {
            __m256i rcl = avx2_reverse_bytes(avx2_comp_letters(vl));
            __m256i rcr = avx2_reverse_bytes(avx2_comp_letters(vr));
            _mm256_storeu_si256((__m256i *)(seq + lo), rcr);
            _mm256_storeu_si256((__m256i *)(seq + hi), rcl);
        } else {
            for (size_t k = 0; k < 32; ++k) {
                uint8_t c0 = seqtk_comp_tab[seq[lo + k]];
                uint8_t c1 = seqtk_comp_tab[seq[hi + 31 - k]];
                seq[lo + k] = c1;
                seq[hi + 31 - k] = c0;
            }
        }
        lo += 32;
    }
    if (hi > lo) {
        seqtk_revcomp_inplace_scalar(seq + lo, hi - lo);
    }
}

void seqtk_reverse_copy_avx2(const uint8_t *src, uint8_t *dst, size_t len) {
    size_t i = 0;
    while (i + 32 <= len) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(src + len - i - 32));
        _mm256_storeu_si256((__m256i *)(dst + i), avx2_reverse_bytes(v));
        i += 32;
    }
    if (i + 16 <= len) {
        const __m128i shuf = _mm_setr_epi8(15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0);
        __m128i v = _mm_loadu_si128((const __m128i *)(src + len - i - 16));
        _mm_storeu_si128((__m128i *)(dst + i), _mm_shuffle_epi8(v, shuf));
        i += 16;
    }
    for (; i < len; ++i) {
        dst[i] = src[len - 1 - i];
    }
}

void seqtk_reverse_inplace_avx2(uint8_t *buf, size_t len) {
    size_t lo = 0;
    size_t hi = len;
    while (hi - lo >= 64) {
        hi -= 32;
        __m256i vl = _mm256_loadu_si256((const __m256i *)(buf + lo));
        __m256i vr = _mm256_loadu_si256((const __m256i *)(buf + hi));
        _mm256_storeu_si256((__m256i *)(buf + lo), avx2_reverse_bytes(vr));
        _mm256_storeu_si256((__m256i *)(buf + hi), avx2_reverse_bytes(vl));
        lo += 32;
    }
    if (hi > lo) {
        seqtk_reverse_inplace_scalar(buf + lo, hi - lo);
    }
}

void seqtk_comp_counts_avx2(const uint8_t *seq, size_t len, uint8_t prev_b,
                            uint8_t next_b, int upper_only, int64_t cnt[11]) {
    if (len == 0) return;

    const __m256i v_20 = _mm256_set1_epi8(0x20);
    const __m256i v_a  = _mm256_set1_epi8('a');
    const __m256i v_c  = _mm256_set1_epi8('c');
    const __m256i v_g  = _mm256_set1_epi8('g');
    const __m256i v_t  = _mm256_set1_epi8('t');
    const __m256i v_n  = _mm256_set1_epi8('n');
    const __m256i v_A_bias = _mm256_set1_epi8((char)(0x41 + 0x80));
    const __m256i v_26_cmp = _mm256_set1_epi8(-102);

    int64_t ca = 0, cc = 0, cg = 0, ct = 0, cn = 0, ccpg = 0;
    uint8_t lb_nt0 = prev_b ? seqtk_nt16_table[prev_b] : 0xFF;
    uint32_t prev_cy = (lb_nt0 == 2 || lb_nt0 == 10) ? 1u : 0u;

    size_t i = 0;
    while (i + 32 <= len) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(seq + i));
        __m256i low = _mm256_or_si256(v, v_20);
        __m256i eq_a = _mm256_cmpeq_epi8(low, v_a);
        __m256i eq_c = _mm256_cmpeq_epi8(low, v_c);
        __m256i eq_g = _mm256_cmpeq_epi8(low, v_g);
        __m256i eq_t = _mm256_cmpeq_epi8(low, v_t);
        __m256i eq_n = _mm256_cmpeq_epi8(low, v_n);
        __m256i all_ok = _mm256_or_si256(
            _mm256_or_si256(eq_a, eq_c),
            _mm256_or_si256(_mm256_or_si256(eq_g, eq_t), eq_n)
        );
        if (__builtin_expect(_mm256_movemask_epi8(all_ok) == -1, 1)) {
            uint32_t ma = (uint32_t)_mm256_movemask_epi8(eq_a);
            uint32_t mc = (uint32_t)_mm256_movemask_epi8(eq_c);
            uint32_t mg = (uint32_t)_mm256_movemask_epi8(eq_g);
            uint32_t mt = (uint32_t)_mm256_movemask_epi8(eq_t);
            uint32_t mn = (uint32_t)_mm256_movemask_epi8(eq_n);

            uint8_t nb_byte = (i + 32 < len) ? seq[i + 32] : next_b;
            uint32_t next_gr;
            if ((nb_byte | 0x20) == 'g') {
                next_gr = (1u << 31);
            } else if ((nb_byte | 0x20) == 'a' || (nb_byte | 0x20) == 'c' ||
                       (nb_byte | 0x20) == 't' || (nb_byte | 0x20) == 'n') {
                next_gr = 0u;
            } else {
                uint8_t nb_nt = seqtk_nt16_table[nb_byte];
                next_gr = (nb_nt == 4 || nb_nt == 5) ? (1u << 31) : 0u;
            }

            uint32_t cpg = (mc & ((mg >> 1) | next_gr)) |
                           (mg & ((mc << 1) | prev_cy));
            prev_cy = mc >> 31;

            if (upper_only) {
                __m256i u = _mm256_sub_epi8(v, v_A_bias);
                uint32_t um = (uint32_t)_mm256_movemask_epi8(
                    _mm256_cmpgt_epi8(v_26_cmp, u));
                ma &= um;
                mc &= um;
                mg &= um;
                mt &= um;
                mn &= um;
                cpg &= um;
            }
            ca += __builtin_popcount(ma);
            cc += __builtin_popcount(mc);
            cg += __builtin_popcount(mg);
            ct += __builtin_popcount(mt);
            cn += __builtin_popcount(mn);
            ccpg += __builtin_popcount(cpg);
        } else {
            uint8_t pb = (i > 0) ? seq[i - 1] : prev_b;
            uint8_t nb = (i + 32 < len) ? seq[i + 32] : next_b;
            seqtk_comp_counts_scalar(seq + i, 32, pb, nb, upper_only, cnt);
            uint8_t last_nt = seqtk_nt16_table[seq[i + 31]];
            prev_cy = (last_nt == 2 || last_nt == 10) ? 1u : 0u;
        }
        i += 32;
    }
    if (i + 16 <= len) {
        const __m128i s_20 = _mm_set1_epi8(0x20);
        __m128i v = _mm_loadu_si128((const __m128i *)(seq + i));
        __m128i low = _mm_or_si128(v, s_20);
        __m128i eq_a = _mm_cmpeq_epi8(low, _mm_set1_epi8('a'));
        __m128i eq_c = _mm_cmpeq_epi8(low, _mm_set1_epi8('c'));
        __m128i eq_g = _mm_cmpeq_epi8(low, _mm_set1_epi8('g'));
        __m128i eq_t = _mm_cmpeq_epi8(low, _mm_set1_epi8('t'));
        __m128i eq_n = _mm_cmpeq_epi8(low, _mm_set1_epi8('n'));
        __m128i all_ok = _mm_or_si128(
            _mm_or_si128(eq_a, eq_c),
            _mm_or_si128(_mm_or_si128(eq_g, eq_t), eq_n)
        );
        if (__builtin_expect(_mm_movemask_epi8(all_ok) == 0xFFFF, 1)) {
            uint32_t ma = (uint32_t)_mm_movemask_epi8(eq_a);
            uint32_t mc = (uint32_t)_mm_movemask_epi8(eq_c);
            uint32_t mg = (uint32_t)_mm_movemask_epi8(eq_g);
            uint32_t mt = (uint32_t)_mm_movemask_epi8(eq_t);
            uint32_t mn = (uint32_t)_mm_movemask_epi8(eq_n);

            uint8_t nb_byte = (i + 16 < len) ? seq[i + 16] : next_b;
            uint32_t next_gr;
            if ((nb_byte | 0x20) == 'g') {
                next_gr = (1u << 15);
            } else if ((nb_byte | 0x20) == 'a' || (nb_byte | 0x20) == 'c' ||
                       (nb_byte | 0x20) == 't' || (nb_byte | 0x20) == 'n') {
                next_gr = 0u;
            } else {
                uint8_t nb_nt = seqtk_nt16_table[nb_byte];
                next_gr = (nb_nt == 4 || nb_nt == 5) ? (1u << 15) : 0u;
            }

            uint32_t cpg = (mc & ((mg >> 1) | next_gr)) |
                           (mg & ((mc << 1) | prev_cy));
            if (upper_only) {
                __m128i u = _mm_sub_epi8(v, _mm_set1_epi8((char)(0x41 + 0x80)));
                uint32_t um = (uint32_t)_mm_movemask_epi8(
                    _mm_cmpgt_epi8(_mm_set1_epi8(-102), u));
                ma &= um;
                mc &= um;
                mg &= um;
                mt &= um;
                mn &= um;
                cpg &= um;
            }
            ca += __builtin_popcount(ma);
            cc += __builtin_popcount(mc);
            cg += __builtin_popcount(mg);
            ct += __builtin_popcount(mt);
            cn += __builtin_popcount(mn);
            ccpg += __builtin_popcount(cpg);
            i += 16;
        }
    }
    cnt[0] += ca;
    cnt[1] += cc;
    cnt[2] += cg;
    cnt[3] += ct;
    cnt[6] += cn;
    cnt[7] += ccpg;
    if (i < len) {
        uint8_t pb = (i > 0) ? seq[i - 1] : prev_b;
        seqtk_comp_counts_scalar(seq + i, len - i, pb, next_b, upper_only, cnt);
    }
}

void seqtk_qual_mask_avx2(uint8_t *seq, const uint8_t *qual, size_t len,
                          int qual_thres, int max_q, uint8_t mask_chr) {
    if (qual_thres < -128 || qual_thres > 127 || max_q < -128 || max_q > 127) {
        /* Handle extreme thresholds via scalar for exact int comparison */
        if (qual_thres > 127 || max_q < -128) {
            seqtk_qual_mask_scalar(seq, qual, len, qual_thres, max_q, mask_chr);
            return;
        }
        if (qual_thres < -128) qual_thres = -128;
        if (max_q > 127) max_q = 127;
    }
    const __m256i v_qlo = _mm256_set1_epi8((char)qual_thres);
    const __m256i v_qhi = _mm256_set1_epi8((char)max_q);
    const __m256i v_mch = _mm256_set1_epi8((char)mask_chr);
    const __m256i v_A_bias = _mm256_set1_epi8((char)(0x41 + 0x80));
    const __m256i v_26_cmp = _mm256_set1_epi8(-102);
    const __m256i v_20 = _mm256_set1_epi8(0x20);

    size_t i = 0;
    if (mask_chr) {
        while (i + 32 <= len) {
            __m256i qv = _mm256_loadu_si256((const __m256i *)(qual + i));
            __m256i mask = _mm256_or_si256(
                _mm256_cmpgt_epi8(v_qlo, qv),
                _mm256_cmpgt_epi8(qv, v_qhi)
            );
            if (_mm256_movemask_epi8(mask) != 0) {
                __m256i sv = _mm256_loadu_si256((const __m256i *)(seq + i));
                sv = _mm256_blendv_epi8(sv, v_mch, mask);
                _mm256_storeu_si256((__m256i *)(seq + i), sv);
            }
            i += 32;
        }
    } else {
        while (i + 32 <= len) {
            __m256i qv = _mm256_loadu_si256((const __m256i *)(qual + i));
            __m256i mask = _mm256_or_si256(
                _mm256_cmpgt_epi8(v_qlo, qv),
                _mm256_cmpgt_epi8(qv, v_qhi)
            );
            if (_mm256_movemask_epi8(mask) != 0) {
                __m256i sv = _mm256_loadu_si256((const __m256i *)(seq + i));
                __m256i is_up = _mm256_cmpgt_epi8(v_26_cmp, _mm256_sub_epi8(sv, v_A_bias));
                __m256i to_lo = _mm256_and_si256(_mm256_and_si256(mask, is_up), v_20);
                sv = _mm256_or_si256(sv, to_lo);
                _mm256_storeu_si256((__m256i *)(seq + i), sv);
            }
            i += 32;
        }
    }
    if (i < len) {
        seqtk_qual_mask_scalar(seq + i, qual + i, len - i, qual_thres, max_q, mask_chr);
    }
}

void seqtk_to_upper_avx2(uint8_t *seq, size_t len) {
    const __m256i v_a_bias = _mm256_set1_epi8((char)(0x61 + 0x80));
    const __m256i v_26_cmp = _mm256_set1_epi8(-102);
    const __m256i v_20 = _mm256_set1_epi8(0x20);
    size_t i = 0;
    while (i + 32 <= len) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(seq + i));
        __m256i is_lo = _mm256_cmpgt_epi8(v_26_cmp, _mm256_sub_epi8(v, v_a_bias));
        v = _mm256_andnot_si256(_mm256_and_si256(is_lo, v_20), v);
        _mm256_storeu_si256((__m256i *)(seq + i), v);
        i += 32;
    }
    if (i < len) seqtk_to_upper_scalar(seq + i, len - i);
}

void seqtk_to_upper_copy_avx2(const uint8_t *src, uint8_t *dst, size_t len) {
    const __m256i v_a_bias = _mm256_set1_epi8((char)(0x61 + 0x80));
    const __m256i v_26_cmp = _mm256_set1_epi8(-102);
    const __m256i v_20 = _mm256_set1_epi8(0x20);
    size_t i = 0;
    while (i + 32 <= len) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(src + i));
        __m256i is_lo = _mm256_cmpgt_epi8(v_26_cmp, _mm256_sub_epi8(v, v_a_bias));
        v = _mm256_andnot_si256(_mm256_and_si256(is_lo, v_20), v);
        _mm256_storeu_si256((__m256i *)(dst + i), v);
        i += 32;
    }
    if (i < len) seqtk_to_upper_copy_scalar(src + i, dst + i, len - i);
}

int seqtk_has_ambig_avx2(const uint8_t *seq, size_t len) {
    const __m256i v_20 = _mm256_set1_epi8(0x20);
    const __m256i v_a  = _mm256_set1_epi8('a');
    const __m256i v_c  = _mm256_set1_epi8('c');
    const __m256i v_g  = _mm256_set1_epi8('g');
    const __m256i v_t  = _mm256_set1_epi8('t');
    size_t i = 0;
    while (i + 32 <= len) {
        __m256i low = _mm256_or_si256(_mm256_loadu_si256((const __m256i *)(seq + i)), v_20);
        __m256i ok = _mm256_or_si256(
            _mm256_or_si256(_mm256_cmpeq_epi8(low, v_a), _mm256_cmpeq_epi8(low, v_c)),
            _mm256_or_si256(_mm256_cmpeq_epi8(low, v_g), _mm256_cmpeq_epi8(low, v_t))
        );
        if (_mm256_movemask_epi8(ok) != -1) return 1;
        i += 32;
    }
    return seqtk_has_ambig_scalar(seq + i, len - i);
}

void seqtk_shift_qual_avx2(uint8_t *qual, size_t len, int8_t delta) {
    const __m256i vd = _mm256_set1_epi8(delta);
    size_t i = 0;
    while (i + 32 <= len) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(qual + i));
        _mm256_storeu_si256((__m256i *)(qual + i), _mm256_sub_epi8(v, vd));
        i += 32;
    }
    if (i < len) seqtk_shift_qual_scalar(qual + i, len - i, delta);
}

int seqtk_all_qual_ge_avx2(const uint8_t *qual, size_t len, int8_t thresh) {
    const __m256i vt = _mm256_set1_epi8(thresh);
    size_t i = 0;
    while (i + 32 <= len) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(qual + i));
        if (_mm256_movemask_epi8(_mm256_cmpgt_epi8(vt, v)) != 0) return 0;
        i += 32;
    }
    return seqtk_all_qual_ge_scalar(qual + i, len - i, thresh);
}

void seqtk_fqchk_accum_u16_avx2(const uint8_t *seq, const uint8_t *qual,
                                size_t len, uint16_t *b_pos, uint16_t *q_pos) {
    const __m256i v_20 = _mm256_set1_epi8(0x20);
    const __m256i v_a  = _mm256_set1_epi8('a');
    const __m256i v_c  = _mm256_set1_epi8('c');
    const __m256i v_g  = _mm256_set1_epi8('g');
    const __m256i v_t  = _mm256_set1_epi8('t');
    const __m256i v_33 = _mm256_set1_epi8(33);
    const __m256i v_0  = _mm256_setzero_si256();
    const __m256i v_93 = _mm256_set1_epi8(93);

    uint8_t btmp[32] __attribute__((aligned(32)));
    uint8_t qtmp[32] __attribute__((aligned(32)));

    size_t i = 0;
    uint16_t *bp = b_pos;
    uint16_t *qp = q_pos;
    while (i + 32 <= len) {
        __m256i sv = _mm256_or_si256(_mm256_loadu_si256((const __m256i *)(seq + i)), v_20);
        __m256i eq_a = _mm256_cmpeq_epi8(sv, v_a);
        __m256i eq_c = _mm256_cmpeq_epi8(sv, v_c);
        __m256i eq_g = _mm256_cmpeq_epi8(sv, v_g);
        __m256i eq_t = _mm256_cmpeq_epi8(sv, v_t);
        __m256i b = _mm256_set1_epi8(4);
        b = _mm256_blendv_epi8(b, _mm256_set1_epi8(0), eq_a);
        b = _mm256_blendv_epi8(b, _mm256_set1_epi8(1), eq_c);
        b = _mm256_blendv_epi8(b, _mm256_set1_epi8(2), eq_g);
        b = _mm256_blendv_epi8(b, _mm256_set1_epi8(3), eq_t);
        _mm256_store_si256((__m256i *)btmp, b);

        __m256i qv = _mm256_loadu_si256((const __m256i *)(qual + i));
        __m256i q_sub = _mm256_subs_epi8(qv, v_33);
        q_sub = _mm256_max_epi8(q_sub, v_0);
        q_sub = _mm256_min_epi8(q_sub, v_93);
        _mm256_store_si256((__m256i *)qtmp, q_sub);

        for (size_t k = 0; k < 32; k += 4) {
            ++bp[0 + btmp[k + 0]];
            ++bp[5 + btmp[k + 1]];
            ++bp[10 + btmp[k + 2]];
            ++bp[15 + btmp[k + 3]];
            bp += 20;
            ++qp[0 + qtmp[k + 0]];
            ++qp[94 + qtmp[k + 1]];
            ++qp[188 + qtmp[k + 2]];
            ++qp[282 + qtmp[k + 3]];
            qp += 376;
        }
        i += 32;
    }
    if (i + 16 <= len) {
        const __m128i s_20 = _mm_set1_epi8(0x20);
        __m128i sv = _mm_or_si128(_mm_loadu_si128((const __m128i *)(seq + i)), s_20);
        __m128i b = _mm_set1_epi8(4);
        b = _mm_blendv_epi8(b, _mm_set1_epi8(0), _mm_cmpeq_epi8(sv, _mm_set1_epi8('a')));
        b = _mm_blendv_epi8(b, _mm_set1_epi8(1), _mm_cmpeq_epi8(sv, _mm_set1_epi8('c')));
        b = _mm_blendv_epi8(b, _mm_set1_epi8(2), _mm_cmpeq_epi8(sv, _mm_set1_epi8('g')));
        b = _mm_blendv_epi8(b, _mm_set1_epi8(3), _mm_cmpeq_epi8(sv, _mm_set1_epi8('t')));
        _mm_store_si128((__m128i *)btmp, b);

        __m128i qv = _mm_loadu_si128((const __m128i *)(qual + i));
        __m128i q_sub = _mm_subs_epi8(qv, _mm_set1_epi8(33));
        q_sub = _mm_max_epi8(q_sub, _mm_setzero_si128());
        q_sub = _mm_min_epi8(q_sub, _mm_set1_epi8(93));
        _mm_store_si128((__m128i *)qtmp, q_sub);

        for (size_t k = 0; k < 16; k += 4) {
            ++bp[0 + btmp[k + 0]];
            ++bp[5 + btmp[k + 1]];
            ++bp[10 + btmp[k + 2]];
            ++bp[15 + btmp[k + 3]];
            bp += 20;
            ++qp[0 + qtmp[k + 0]];
            ++qp[94 + qtmp[k + 1]];
            ++qp[188 + qtmp[k + 2]];
            ++qp[282 + qtmp[k + 3]];
            qp += 376;
        }
        i += 16;
    }
    if (i < len) {
        seqtk_fqchk_accum_u16_scalar(seq + i, qual + i, len - i, bp, qp);
    }
}

size_t seqtk_find_next_n15_avx2(const uint8_t *seq, size_t len, size_t start) {
    const __m256i v_20 = _mm256_set1_epi8(0x20);
    const __m256i v_a  = _mm256_set1_epi8('a');
    const __m256i v_c  = _mm256_set1_epi8('c');
    const __m256i v_g  = _mm256_set1_epi8('g');
    const __m256i v_t  = _mm256_set1_epi8('t');
    size_t i = start;
    while (i + 32 <= len) {
        __m256i low = _mm256_or_si256(_mm256_loadu_si256((const __m256i *)(seq + i)), v_20);
        __m256i ok = _mm256_or_si256(
            _mm256_or_si256(_mm256_cmpeq_epi8(low, v_a), _mm256_cmpeq_epi8(low, v_c)),
            _mm256_or_si256(_mm256_cmpeq_epi8(low, v_g), _mm256_cmpeq_epi8(low, v_t))
        );
        uint32_t m = (uint32_t)_mm256_movemask_epi8(ok);
        if (m != 0xFFFFFFFFu) {
            uint32_t bad = ~m;
            while (bad) {
                unsigned bit = (unsigned)__builtin_ctz(bad);
                if (seqtk_nt16_table[seq[i + bit]] == 15) return i + bit;
                bad &= bad - 1;
            }
        }
        i += 32;
    }
    return seqtk_find_next_n15_scalar(seq, len, i);
}

size_t seqtk_find_next_het_avx2(const uint8_t *seq, size_t len, size_t start) {
    const __m256i v_20 = _mm256_set1_epi8(0x20);
    const __m256i v_a  = _mm256_set1_epi8('a');
    const __m256i v_c  = _mm256_set1_epi8('c');
    const __m256i v_g  = _mm256_set1_epi8('g');
    const __m256i v_t  = _mm256_set1_epi8('t');
    const __m256i v_n  = _mm256_set1_epi8('n');
    size_t i = start;
    while (i + 32 <= len) {
        __m256i low = _mm256_or_si256(_mm256_loadu_si256((const __m256i *)(seq + i)), v_20);
        __m256i skip = _mm256_or_si256(
            _mm256_or_si256(_mm256_cmpeq_epi8(low, v_a), _mm256_cmpeq_epi8(low, v_c)),
            _mm256_or_si256(_mm256_or_si256(_mm256_cmpeq_epi8(low, v_g), _mm256_cmpeq_epi8(low, v_t)),
                            _mm256_cmpeq_epi8(low, v_n))
        );
        uint32_t m = (uint32_t)_mm256_movemask_epi8(skip);
        if (m != 0xFFFFFFFFu) {
            uint32_t cand = ~m;
            while (cand) {
                unsigned bit = (unsigned)__builtin_ctz(cand);
                if (seqtk_bitcnt_table[seqtk_nt16_table[seq[i + bit]]] == 2) return i + bit;
                cand &= cand - 1;
            }
        }
        i += 32;
    }
    return seqtk_find_next_het_scalar(seq, len, i);
}

size_t seqtk_find_next_gc_hit_avx2(const uint8_t *seq, size_t len,
                                   size_t start, int is_at) {
    const __m256i v_20 = _mm256_set1_epi8(0x20);
    const __m256i v1 = _mm256_set1_epi8(is_at ? 'a' : 'c');
    const __m256i v2 = _mm256_set1_epi8(is_at ? 't' : 'g');
    const __m256i v3 = _mm256_set1_epi8(is_at ? 'w' : 's');
    size_t i = start;
    while (i + 32 <= len) {
        __m256i low = _mm256_or_si256(_mm256_loadu_si256((const __m256i *)(seq + i)), v_20);
        __m256i hit = _mm256_or_si256(
            _mm256_or_si256(_mm256_cmpeq_epi8(low, v1), _mm256_cmpeq_epi8(low, v2)),
            _mm256_cmpeq_epi8(low, v3)
        );
        uint32_t m = (uint32_t)_mm256_movemask_epi8(hit);
        if (m != 0) return i + (size_t)__builtin_ctz(m);
        i += 32;
    }
    return seqtk_find_next_gc_hit_scalar(seq, len, i, is_at);
}
