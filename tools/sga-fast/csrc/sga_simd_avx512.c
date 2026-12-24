#include "sga_simd.h"

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>

void sga_encode_2bit_avx512(const uint8_t *src, uint8_t *dst, size_t len) {
    size_t i = 0;
    const __m512i mask_case = _mm512_set1_epi8((char)0xDFu);
    const __m512i va = _mm512_set1_epi8('A');
    const __m512i vc = _mm512_set1_epi8('C');
    const __m512i vg = _mm512_set1_epi8('G');
    const __m512i vt = _mm512_set1_epi8('T');
    const __m512i vu = _mm512_set1_epi8('U');
    const __m512i v0 = _mm512_set1_epi8(0);
    const __m512i v1 = _mm512_set1_epi8(1);
    const __m512i v2 = _mm512_set1_epi8(2);
    const __m512i v3 = _mm512_set1_epi8(3);
    const __m512i v4 = _mm512_set1_epi8(4);

    for (; i + 64 <= len; i += 64) {
        __m512i x = _mm512_loadu_si512((const void *)(src + i));
        __m512i u = _mm512_and_si512(x, mask_case);
        __mmask64 ma = _mm512_cmpeq_epi8_mask(u, va);
        __mmask64 mc = _mm512_cmpeq_epi8_mask(u, vc);
        __mmask64 mg = _mm512_cmpeq_epi8_mask(u, vg);
        __mmask64 mt = _mm512_cmpeq_epi8_mask(u, vt) | _mm512_cmpeq_epi8_mask(u, vu);
        __m512i out = v4;
        out = _mm512_mask_blend_epi8(ma, out, v0);
        out = _mm512_mask_blend_epi8(mc, out, v1);
        out = _mm512_mask_blend_epi8(mg, out, v2);
        out = _mm512_mask_blend_epi8(mt, out, v3);
        _mm512_storeu_si512((void *)(dst + i), out);
    }
    if (i < len) {
        sga_encode_2bit_avx2(src + i, dst + i, len - i);
    }
}

void sga_revcomp_2bit_avx512(const uint8_t *src, uint8_t *dst, size_t len) {
    size_t i = 0;
    const __m128i rev16 = _mm_setr_epi8(
        15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0
    );
    const __m512i rev_lane = _mm512_broadcast_i32x4(rev16);
    const __m512i v3 = _mm512_set1_epi8(3);
    const __m512i v4 = _mm512_set1_epi8(4);

    for (; i + 64 <= len; i += 64) {
        __m512i x = _mm512_loadu_si512((const void *)(src + len - i - 64));
        __m512i s = _mm512_shuffle_epi8(x, rev_lane);
        __m512i r = _mm512_shuffle_i64x2(s, s, 0x1B);
        __mmask64 is_acgt = _mm512_cmplt_epu8_mask(r, v4);
        __m512i comp = _mm512_sub_epi8(v3, r);
        __m512i out = _mm512_mask_blend_epi8(is_acgt, v4, comp);
        _mm512_storeu_si512((void *)(dst + i), out);
    }
    if (i < len) {
        sga_revcomp_2bit_avx2(src, dst + i, len - i);
    }
}

int sga_prefix_eq_avx512(const uint8_t *a, const uint8_t *b, size_t len) {
    size_t i = 0;
    for (; i + 64 <= len; i += 64) {
        __m512i va = _mm512_loadu_si512((const void *)(a + i));
        __m512i vb = _mm512_loadu_si512((const void *)(b + i));
        __mmask64 neq = _mm512_cmpneq_epi8_mask(va, vb);
        if (neq != 0) return 0;
    }
    return sga_prefix_eq_avx2(a + i, b + i, len - i);
}

size_t sga_count_mismatches_avx512(const uint8_t *a, const uint8_t *b, size_t len) {
    size_t i = 0;
    size_t mm = 0;
    for (; i + 64 <= len; i += 64) {
        __m512i va = _mm512_loadu_si512((const void *)(a + i));
        __m512i vb = _mm512_loadu_si512((const void *)(b + i));
        __mmask64 neq = _mm512_cmpneq_epi8_mask(va, vb);
        mm += (size_t)__builtin_popcountll((unsigned long long)neq);
    }
    return mm + sga_count_mismatches_avx2(a + i, b + i, len - i);
}

size_t sga_mismatches_at_most_avx512(const uint8_t *a, const uint8_t *b, size_t len, size_t max_mm) {
    size_t i = 0;
    size_t mm = 0;
    for (; i + 64 <= len; i += 64) {
        __m512i va = _mm512_loadu_si512((const void *)(a + i));
        __m512i vb = _mm512_loadu_si512((const void *)(b + i));
        __mmask64 neq = _mm512_cmpneq_epi8_mask(va, vb);
        mm += (size_t)__builtin_popcountll((unsigned long long)neq);
        if (mm > max_mm) return mm;
    }
    return mm + sga_mismatches_at_most_avx2(a + i, b + i, len - i, max_mm - mm);
}

size_t sga_count_low_qual_avx512(const uint8_t *qual, size_t len, uint8_t cutoff_ascii) {
    size_t i = 0;
    size_t cnt = 0;
    const __m512i vcut = _mm512_set1_epi8((char)cutoff_ascii);
    for (; i + 64 <= len; i += 64) {
        __m512i q = _mm512_loadu_si512((const void *)(qual + i));
        __mmask64 le = _mm512_cmple_epu8_mask(q, vcut);
        cnt += (size_t)__builtin_popcountll((unsigned long long)le);
    }
    return cnt + sga_count_low_qual_avx2(qual + i, len - i, cutoff_ascii);
}
#endif
