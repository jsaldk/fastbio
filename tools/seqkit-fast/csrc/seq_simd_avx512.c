#include "seq_simd.h"

#if defined(__x86_64__)
#include <immintrin.h>

void sk_count_gc_gap_default_avx512(const uint8_t *seq, size_t len,
                                    uint64_t *gc_out, uint64_t *gap_out) {
    const __m512i v20 = _mm512_set1_epi8(0x20);
    const __m512i vg = _mm512_set1_epi8('g');
    const __m512i vc = _mm512_set1_epi8('c');
    const __m512i vdash = _mm512_set1_epi8('-');
    const __m512i vsp = _mm512_set1_epi8(' ');
    const __m512i vdot = _mm512_set1_epi8('.');

    uint64_t gc = 0, gap = 0;
    size_t i = 0;
    for (; i + 128 <= len; i += 128) {
        __m512i v0 = _mm512_loadu_si512((const void *)(seq + i));
        __m512i v1 = _mm512_loadu_si512((const void *)(seq + i + 64));
        __m512i lo0 = _mm512_or_si512(v0, v20);
        __m512i lo1 = _mm512_or_si512(v1, v20);
        __mmask64 m_gc0 = _mm512_cmpeq_epi8_mask(lo0, vg) |
                          _mm512_cmpeq_epi8_mask(lo0, vc);
        __mmask64 m_gc1 = _mm512_cmpeq_epi8_mask(lo1, vg) |
                          _mm512_cmpeq_epi8_mask(lo1, vc);
        __mmask64 m_gap0 = _mm512_cmpeq_epi8_mask(v0, vdash) |
                           _mm512_cmpeq_epi8_mask(v0, vsp) |
                           _mm512_cmpeq_epi8_mask(v0, vdot);
        __mmask64 m_gap1 = _mm512_cmpeq_epi8_mask(v1, vdash) |
                           _mm512_cmpeq_epi8_mask(v1, vsp) |
                           _mm512_cmpeq_epi8_mask(v1, vdot);
        gc += (uint64_t)__builtin_popcountll((unsigned long long)m_gc0) +
              (uint64_t)__builtin_popcountll((unsigned long long)m_gc1);
        gap += (uint64_t)__builtin_popcountll((unsigned long long)m_gap0) +
               (uint64_t)__builtin_popcountll((unsigned long long)m_gap1);
    }
    for (; i + 64 <= len; i += 64) {
        __m512i v = _mm512_loadu_si512((const void *)(seq + i));
        __m512i lo = _mm512_or_si512(v, v20);
        __mmask64 m_gc = _mm512_cmpeq_epi8_mask(lo, vg) |
                         _mm512_cmpeq_epi8_mask(lo, vc);
        __mmask64 m_gap = _mm512_cmpeq_epi8_mask(v, vdash) |
                          _mm512_cmpeq_epi8_mask(v, vsp) |
                          _mm512_cmpeq_epi8_mask(v, vdot);
        gc += (uint64_t)__builtin_popcountll((unsigned long long)m_gc);
        gap += (uint64_t)__builtin_popcountll((unsigned long long)m_gap);
    }
    *gc_out += gc;
    *gap_out += gap;
    if (i < len) {
        sk_count_gc_gap_default_scalar(seq + i, len - i, gc_out, gap_out);
    }
}

void sk_count_g_c_avx512(const uint8_t *seq, size_t len,
                         uint64_t *g_out, uint64_t *c_out) {
    const __m512i v20 = _mm512_set1_epi8(0x20);
    const __m512i vg = _mm512_set1_epi8('g');
    const __m512i vc = _mm512_set1_epi8('c');

    uint64_t g = 0, c = 0;
    size_t i = 0;
    for (; i + 128 <= len; i += 128) {
        __m512i v0 = _mm512_loadu_si512((const void *)(seq + i));
        __m512i v1 = _mm512_loadu_si512((const void *)(seq + i + 64));
        __m512i lo0 = _mm512_or_si512(v0, v20);
        __m512i lo1 = _mm512_or_si512(v1, v20);
        g += (uint64_t)__builtin_popcountll((unsigned long long)_mm512_cmpeq_epi8_mask(lo0, vg)) +
             (uint64_t)__builtin_popcountll((unsigned long long)_mm512_cmpeq_epi8_mask(lo1, vg));
        c += (uint64_t)__builtin_popcountll((unsigned long long)_mm512_cmpeq_epi8_mask(lo0, vc)) +
             (uint64_t)__builtin_popcountll((unsigned long long)_mm512_cmpeq_epi8_mask(lo1, vc));
    }
    for (; i + 64 <= len; i += 64) {
        __m512i v = _mm512_loadu_si512((const void *)(seq + i));
        __m512i lo = _mm512_or_si512(v, v20);
        g += (uint64_t)__builtin_popcountll((unsigned long long)_mm512_cmpeq_epi8_mask(lo, vg));
        c += (uint64_t)__builtin_popcountll((unsigned long long)_mm512_cmpeq_epi8_mask(lo, vc));
    }
    *g_out += g;
    *c_out += c;
    if (i < len) {
        sk_count_g_c_scalar(seq + i, len - i, g_out, c_out);
    }
}

static inline __m512i avx512_rev64(__m512i v) {
    const __m512i shuf = _mm512_set4_epi32(
        0x00010203, 0x04050607, 0x08090a0b, 0x0c0d0e0f);
    __m512i s = _mm512_shuffle_epi8(v, shuf);
    const __m512i lane_rev = _mm512_setr_epi32(
        12, 13, 14, 15, 8, 9, 10, 11, 4, 5, 6, 7, 0, 1, 2, 3);
    return _mm512_permutexvar_epi32(lane_rev, s);
}

static inline __m512i avx512_comp64(__m512i v, __m512i tbl0, __m512i tbl1) {
    const __m512i v20 = _mm512_set1_epi8(0x20);
    const __m512i va_m1 = _mm512_set1_epi8('a' - 1);
    const __m512i vz_p1 = _mm512_set1_epi8('z' + 1);
    const __m512i va = _mm512_set1_epi8('a');
    const __m512i v15 = _mm512_set1_epi8(15);
    const __m512i v16 = _mm512_set1_epi8(16);

    __m512i lo = _mm512_or_si512(v, v20);
    __mmask64 is_alpha = _mm512_cmpgt_epi8_mask(lo, va_m1) &
                         _mm512_cmpgt_epi8_mask(vz_p1, lo);
    __m512i sub = _mm512_sub_epi8(lo, va);
    __m512i res_lo = _mm512_shuffle_epi8(tbl0, sub);
    __m512i res_hi = _mm512_shuffle_epi8(tbl1, _mm512_sub_epi8(sub, v16));
    __mmask64 ge16 = _mm512_cmpgt_epi8_mask(sub, v15);
    __m512i comp_upper = _mm512_mask_blend_epi8(ge16, res_lo, res_hi);
    __m512i comp = _mm512_or_si512(comp_upper, _mm512_and_si512(v, v20));
    return _mm512_mask_blend_epi8(is_alpha, v, comp);
}

static inline __m512i make_tbl0(int is_rna) {
    char a_comp = is_rna ? 'U' : 'T';
    __m128i t = _mm_setr_epi8(
        a_comp, 'V', 'G', 'H', 'E', 'F', 'C', 'D', 'I', 'J', 'M', 'L', 'K', 'N', 'O', 'P');
    return _mm512_broadcast_i32x4(t);
}

static inline __m512i make_tbl1(void) {
    __m128i t = _mm_setr_epi8(
        'Q', 'Y', 'S', 'A', 'A', 'B', 'W', 'X', 'R', 'Z', 0, 0, 0, 0, 0, 0);
    return _mm512_broadcast_i32x4(t);
}

void sk_reverse_inplace_avx512(uint8_t *buf, size_t len) {
    size_t i = 0;
    size_t j = len;
    while (j - i >= 128) {
        j -= 64;
        __m512i vl = _mm512_loadu_si512((const void *)(buf + i));
        __m512i vr = _mm512_loadu_si512((const void *)(buf + j));
        _mm512_storeu_si512((void *)(buf + i), avx512_rev64(vr));
        _mm512_storeu_si512((void *)(buf + j), avx512_rev64(vl));
        i += 64;
    }
    if (j > i) {
        sk_reverse_inplace_scalar(buf + i, j - i);
    }
}

void sk_complement_inplace_avx512(uint8_t *buf, size_t len, int is_rna) {
    __m512i tbl0 = make_tbl0(is_rna);
    __m512i tbl1 = make_tbl1();
    size_t i = 0;
    for (; i + 64 <= len; i += 64) {
        __m512i v = _mm512_loadu_si512((const void *)(buf + i));
        _mm512_storeu_si512((void *)(buf + i), avx512_comp64(v, tbl0, tbl1));
    }
    if (i < len) {
        sk_complement_inplace_scalar(buf + i, len - i, is_rna);
    }
}

void sk_revcomp_inplace_avx512(uint8_t *buf, size_t len, int is_rna) {
    __m512i tbl0 = make_tbl0(is_rna);
    __m512i tbl1 = make_tbl1();
    size_t i = 0;
    size_t j = len;
    while (j - i >= 128) {
        j -= 64;
        __m512i vl = _mm512_loadu_si512((const void *)(buf + i));
        __m512i vr = _mm512_loadu_si512((const void *)(buf + j));
        __m512i cl = avx512_rev64(avx512_comp64(vl, tbl0, tbl1));
        __m512i cr = avx512_rev64(avx512_comp64(vr, tbl0, tbl1));
        _mm512_storeu_si512((void *)(buf + i), cr);
        _mm512_storeu_si512((void *)(buf + j), cl);
        i += 64;
    }
    if (j > i) {
        sk_revcomp_inplace_scalar(buf + i, j - i, is_rna);
    }
}

void sk_to_upper_inplace_avx512(uint8_t *buf, size_t len) {
    const __m512i va_m1 = _mm512_set1_epi8('a' - 1);
    const __m512i vz_p1 = _mm512_set1_epi8('z' + 1);
    const __m512i v20 = _mm512_set1_epi8(0x20);
    size_t i = 0;
    for (; i + 64 <= len; i += 64) {
        __m512i v = _mm512_loadu_si512((const void *)(buf + i));
        __mmask64 m = _mm512_cmpgt_epi8_mask(v, va_m1) &
                      _mm512_cmpgt_epi8_mask(vz_p1, v);
        __m512i x = _mm512_xor_si512(v, v20);
        _mm512_storeu_si512((void *)(buf + i), _mm512_mask_blend_epi8(m, v, x));
    }
    if (i < len) {
        sk_to_upper_inplace_scalar(buf + i, len - i);
    }
}

void sk_to_lower_inplace_avx512(uint8_t *buf, size_t len) {
    const __m512i vA_m1 = _mm512_set1_epi8('A' - 1);
    const __m512i vZ_p1 = _mm512_set1_epi8('Z' + 1);
    const __m512i v20 = _mm512_set1_epi8(0x20);
    size_t i = 0;
    for (; i + 64 <= len; i += 64) {
        __m512i v = _mm512_loadu_si512((const void *)(buf + i));
        __mmask64 m = _mm512_cmpgt_epi8_mask(v, vA_m1) &
                      _mm512_cmpgt_epi8_mask(vZ_p1, v);
        __m512i x = _mm512_xor_si512(v, v20);
        _mm512_storeu_si512((void *)(buf + i), _mm512_mask_blend_epi8(m, v, x));
    }
    if (i < len) {
        sk_to_lower_inplace_scalar(buf + i, len - i);
    }
}

void sk_dna_to_rna_inplace_avx512(uint8_t *buf, size_t len) {
    const __m512i vT = _mm512_set1_epi8('T');
    const __m512i vt = _mm512_set1_epi8('t');
    const __m512i v1 = _mm512_set1_epi8(1);
    size_t i = 0;
    for (; i + 64 <= len; i += 64) {
        __m512i v = _mm512_loadu_si512((const void *)(buf + i));
        __mmask64 m = _mm512_cmpeq_epi8_mask(v, vT) |
                      _mm512_cmpeq_epi8_mask(v, vt);
        _mm512_storeu_si512((void *)(buf + i), _mm512_mask_add_epi8(v, m, v, v1));
    }
    if (i < len) {
        sk_dna_to_rna_inplace_scalar(buf + i, len - i);
    }
}

void sk_rna_to_dna_inplace_avx512(uint8_t *buf, size_t len) {
    const __m512i vU = _mm512_set1_epi8('U');
    const __m512i vu = _mm512_set1_epi8('u');
    const __m512i v1 = _mm512_set1_epi8(1);
    size_t i = 0;
    for (; i + 64 <= len; i += 64) {
        __m512i v = _mm512_loadu_si512((const void *)(buf + i));
        __mmask64 m = _mm512_cmpeq_epi8_mask(v, vU) |
                      _mm512_cmpeq_epi8_mask(v, vu);
        _mm512_storeu_si512((void *)(buf + i), _mm512_mask_sub_epi8(v, m, v, v1));
    }
    if (i < len) {
        sk_rna_to_dna_inplace_scalar(buf + i, len - i);
    }
}
#endif
