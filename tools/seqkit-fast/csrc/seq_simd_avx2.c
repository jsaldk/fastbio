#include "seq_simd.h"

#if defined(__x86_64__)
#include <immintrin.h>

static inline uint64_t hsum_epi64(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i sum = _mm_add_epi64(lo, hi);
    return (uint64_t)_mm_cvtsi128_si64(sum) +
           (uint64_t)_mm_cvtsi128_si64(_mm_srli_si128(sum, 8));
}

void sk_count_gc_gap_default_avx2(const uint8_t *seq, size_t len,
                                  uint64_t *gc_out, uint64_t *gap_out) {
    const __m256i v20 = _mm256_set1_epi8(0x20);
    const __m256i vg = _mm256_set1_epi8('g');
    const __m256i vc = _mm256_set1_epi8('c');
    const __m256i vdash = _mm256_set1_epi8('-');
    const __m256i vsp = _mm256_set1_epi8(' ');
    const __m256i vdot = _mm256_set1_epi8('.');
    const __m256i zero = _mm256_setzero_si256();

    __m256i gc_tot = zero;
    __m256i gap_tot = zero;

    size_t i = 0;
    while (i + 32 <= len) {
        __m256i gc_acc = zero;
        __m256i gap_acc = zero;
        size_t chunk_end = i + 255 * 32;
        if (chunk_end > len) {
            chunk_end = len - ((len - i) & 31u);
        }
        for (; i < chunk_end; i += 32) {
            __m256i v = _mm256_loadu_si256((const __m256i *)(seq + i));
            __m256i lo = _mm256_or_si256(v, v20);
            __m256i m_gc = _mm256_or_si256(_mm256_cmpeq_epi8(lo, vg),
                                           _mm256_cmpeq_epi8(lo, vc));
            __m256i m_gap = _mm256_or_si256(
                _mm256_or_si256(_mm256_cmpeq_epi8(v, vdash),
                                _mm256_cmpeq_epi8(v, vsp)),
                _mm256_cmpeq_epi8(v, vdot));
            gc_acc = _mm256_sub_epi8(gc_acc, m_gc);
            gap_acc = _mm256_sub_epi8(gap_acc, m_gap);
        }
        gc_tot = _mm256_add_epi64(gc_tot, _mm256_sad_epu8(gc_acc, zero));
        gap_tot = _mm256_add_epi64(gap_tot, _mm256_sad_epu8(gap_acc, zero));
    }

    *gc_out += hsum_epi64(gc_tot);
    *gap_out += hsum_epi64(gap_tot);
    if (i < len) {
        sk_count_gc_gap_default_scalar(seq + i, len - i, gc_out, gap_out);
    }
}

void sk_count_g_c_avx2(const uint8_t *seq, size_t len,
                       uint64_t *g_out, uint64_t *c_out) {
    const __m256i v20 = _mm256_set1_epi8(0x20);
    const __m256i vg = _mm256_set1_epi8('g');
    const __m256i vc = _mm256_set1_epi8('c');
    const __m256i zero = _mm256_setzero_si256();

    __m256i g_tot = zero;
    __m256i c_tot = zero;

    size_t i = 0;
    while (i + 32 <= len) {
        __m256i g_acc = zero;
        __m256i c_acc = zero;
        size_t chunk_end = i + 255 * 32;
        if (chunk_end > len) {
            chunk_end = len - ((len - i) & 31u);
        }
        for (; i < chunk_end; i += 32) {
            __m256i v = _mm256_loadu_si256((const __m256i *)(seq + i));
            __m256i lo = _mm256_or_si256(v, v20);
            g_acc = _mm256_sub_epi8(g_acc, _mm256_cmpeq_epi8(lo, vg));
            c_acc = _mm256_sub_epi8(c_acc, _mm256_cmpeq_epi8(lo, vc));
        }
        g_tot = _mm256_add_epi64(g_tot, _mm256_sad_epu8(g_acc, zero));
        c_tot = _mm256_add_epi64(c_tot, _mm256_sad_epu8(c_acc, zero));
    }

    *g_out += hsum_epi64(g_tot);
    *c_out += hsum_epi64(c_tot);
    if (i < len) {
        sk_count_g_c_scalar(seq + i, len - i, g_out, c_out);
    }
}

static inline __m256i avx2_rev32(__m256i v, __m256i rev_shuf) {
    __m256i s = _mm256_shuffle_epi8(v, rev_shuf);
    return _mm256_permute2x128_si256(s, s, 0x01);
}

static inline __m256i avx2_comp32(__m256i v, __m256i tbl0, __m256i tbl1) {
    const __m256i v20 = _mm256_set1_epi8(0x20);
    const __m256i va_m1 = _mm256_set1_epi8('a' - 1);
    const __m256i vz_p1 = _mm256_set1_epi8('z' + 1);
    const __m256i va = _mm256_set1_epi8('a');
    const __m256i v15 = _mm256_set1_epi8(15);
    const __m256i v16 = _mm256_set1_epi8(16);

    __m256i lo = _mm256_or_si256(v, v20);
    __m256i is_alpha = _mm256_and_si256(_mm256_cmpgt_epi8(lo, va_m1),
                                        _mm256_cmpgt_epi8(vz_p1, lo));
    __m256i sub = _mm256_sub_epi8(lo, va);
    __m256i res_lo = _mm256_shuffle_epi8(tbl0, sub);
    __m256i res_hi = _mm256_shuffle_epi8(tbl1, _mm256_sub_epi8(sub, v16));
    __m256i ge16 = _mm256_cmpgt_epi8(sub, v15);
    __m256i comp_upper = _mm256_blendv_epi8(res_lo, res_hi, ge16);
    __m256i comp = _mm256_or_si256(comp_upper, _mm256_and_si256(v, v20));
    return _mm256_blendv_epi8(v, comp, is_alpha);
}

void sk_reverse_inplace_avx2(uint8_t *buf, size_t len) {
    const __m256i rev_shuf = _mm256_setr_epi8(
        15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0,
        15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0);
    size_t i = 0;
    size_t j = len;
    while (j - i >= 64) {
        j -= 32;
        __m256i vl = _mm256_loadu_si256((const __m256i *)(buf + i));
        __m256i vr = _mm256_loadu_si256((const __m256i *)(buf + j));
        _mm256_storeu_si256((__m256i *)(buf + i), avx2_rev32(vr, rev_shuf));
        _mm256_storeu_si256((__m256i *)(buf + j), avx2_rev32(vl, rev_shuf));
        i += 32;
    }
    if (j > i) {
        sk_reverse_inplace_scalar(buf + i, j - i);
    }
}

void sk_complement_inplace_avx2(uint8_t *buf, size_t len, int is_rna) {
    char a_comp = is_rna ? 'U' : 'T';
    const __m256i tbl0 = _mm256_setr_epi8(
        a_comp, 'V', 'G', 'H', 'E', 'F', 'C', 'D', 'I', 'J', 'M', 'L', 'K', 'N', 'O', 'P',
        a_comp, 'V', 'G', 'H', 'E', 'F', 'C', 'D', 'I', 'J', 'M', 'L', 'K', 'N', 'O', 'P');
    const __m256i tbl1 = _mm256_setr_epi8(
        'Q', 'Y', 'S', 'A', 'A', 'B', 'W', 'X', 'R', 'Z', 0, 0, 0, 0, 0, 0,
        'Q', 'Y', 'S', 'A', 'A', 'B', 'W', 'X', 'R', 'Z', 0, 0, 0, 0, 0, 0);
    size_t i = 0;
    for (; i + 32 <= len; i += 32) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(buf + i));
        _mm256_storeu_si256((__m256i *)(buf + i), avx2_comp32(v, tbl0, tbl1));
    }
    if (i < len) {
        sk_complement_inplace_scalar(buf + i, len - i, is_rna);
    }
}

void sk_revcomp_inplace_avx2(uint8_t *buf, size_t len, int is_rna) {
    const __m256i rev_shuf = _mm256_setr_epi8(
        15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0,
        15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0);
    char a_comp = is_rna ? 'U' : 'T';
    const __m256i tbl0 = _mm256_setr_epi8(
        a_comp, 'V', 'G', 'H', 'E', 'F', 'C', 'D', 'I', 'J', 'M', 'L', 'K', 'N', 'O', 'P',
        a_comp, 'V', 'G', 'H', 'E', 'F', 'C', 'D', 'I', 'J', 'M', 'L', 'K', 'N', 'O', 'P');
    const __m256i tbl1 = _mm256_setr_epi8(
        'Q', 'Y', 'S', 'A', 'A', 'B', 'W', 'X', 'R', 'Z', 0, 0, 0, 0, 0, 0,
        'Q', 'Y', 'S', 'A', 'A', 'B', 'W', 'X', 'R', 'Z', 0, 0, 0, 0, 0, 0);

    size_t i = 0;
    size_t j = len;
    while (j - i >= 64) {
        j -= 32;
        __m256i vl = _mm256_loadu_si256((const __m256i *)(buf + i));
        __m256i vr = _mm256_loadu_si256((const __m256i *)(buf + j));
        __m256i cl = avx2_rev32(avx2_comp32(vl, tbl0, tbl1), rev_shuf);
        __m256i cr = avx2_rev32(avx2_comp32(vr, tbl0, tbl1), rev_shuf);
        _mm256_storeu_si256((__m256i *)(buf + i), cr);
        _mm256_storeu_si256((__m256i *)(buf + j), cl);
        i += 32;
    }
    if (j > i) {
        sk_revcomp_inplace_scalar(buf + i, j - i, is_rna);
    }
}

void sk_to_upper_inplace_avx2(uint8_t *buf, size_t len) {
    const __m256i va_m1 = _mm256_set1_epi8('a' - 1);
    const __m256i vz_p1 = _mm256_set1_epi8('z' + 1);
    const __m256i v20 = _mm256_set1_epi8(0x20);
    size_t i = 0;
    for (; i + 32 <= len; i += 32) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(buf + i));
        __m256i m = _mm256_and_si256(_mm256_cmpgt_epi8(v, va_m1),
                                     _mm256_cmpgt_epi8(vz_p1, v));
        __m256i out = _mm256_xor_si256(v, _mm256_and_si256(m, v20));
        _mm256_storeu_si256((__m256i *)(buf + i), out);
    }
    if (i < len) {
        sk_to_upper_inplace_scalar(buf + i, len - i);
    }
}

void sk_to_lower_inplace_avx2(uint8_t *buf, size_t len) {
    const __m256i vA_m1 = _mm256_set1_epi8('A' - 1);
    const __m256i vZ_p1 = _mm256_set1_epi8('Z' + 1);
    const __m256i v20 = _mm256_set1_epi8(0x20);
    size_t i = 0;
    for (; i + 32 <= len; i += 32) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(buf + i));
        __m256i m = _mm256_and_si256(_mm256_cmpgt_epi8(v, vA_m1),
                                     _mm256_cmpgt_epi8(vZ_p1, v));
        __m256i out = _mm256_xor_si256(v, _mm256_and_si256(m, v20));
        _mm256_storeu_si256((__m256i *)(buf + i), out);
    }
    if (i < len) {
        sk_to_lower_inplace_scalar(buf + i, len - i);
    }
}

void sk_dna_to_rna_inplace_avx2(uint8_t *buf, size_t len) {
    const __m256i vT = _mm256_set1_epi8('T');
    const __m256i vt = _mm256_set1_epi8('t');
    const __m256i v1 = _mm256_set1_epi8(1);
    size_t i = 0;
    for (; i + 32 <= len; i += 32) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(buf + i));
        __m256i m = _mm256_or_si256(_mm256_cmpeq_epi8(v, vT),
                                    _mm256_cmpeq_epi8(v, vt));
        _mm256_storeu_si256((__m256i *)(buf + i),
                            _mm256_add_epi8(v, _mm256_and_si256(m, v1)));
    }
    if (i < len) {
        sk_dna_to_rna_inplace_scalar(buf + i, len - i);
    }
}

void sk_rna_to_dna_inplace_avx2(uint8_t *buf, size_t len) {
    const __m256i vU = _mm256_set1_epi8('U');
    const __m256i vu = _mm256_set1_epi8('u');
    const __m256i v1 = _mm256_set1_epi8(1);
    size_t i = 0;
    for (; i + 32 <= len; i += 32) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(buf + i));
        __m256i m = _mm256_or_si256(_mm256_cmpeq_epi8(v, vU),
                                    _mm256_cmpeq_epi8(v, vu));
        _mm256_storeu_si256((__m256i *)(buf + i),
                            _mm256_sub_epi8(v, _mm256_and_si256(m, v1)));
    }
    if (i < len) {
        sk_rna_to_dna_inplace_scalar(buf + i, len - i);
    }
}
#endif
