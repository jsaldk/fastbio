#include "sga_simd.h"

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>

void sga_encode_2bit_avx2(const uint8_t *src, uint8_t *dst, size_t len) {
    size_t i = 0;
    const __m256i mask_case = _mm256_set1_epi8((char)0xDFu);
    const __m256i va = _mm256_set1_epi8('A');
    const __m256i vc = _mm256_set1_epi8('C');
    const __m256i vg = _mm256_set1_epi8('G');
    const __m256i vt = _mm256_set1_epi8('T');
    const __m256i vu = _mm256_set1_epi8('U');
    const __m256i v0 = _mm256_set1_epi8(0);
    const __m256i v1 = _mm256_set1_epi8(1);
    const __m256i v2 = _mm256_set1_epi8(2);
    const __m256i v3 = _mm256_set1_epi8(3);
    const __m256i v4 = _mm256_set1_epi8(4);

    for (; i + 32 <= len; i += 32) {
        __m256i x = _mm256_loadu_si256((const __m256i *)(src + i));
        __m256i u = _mm256_and_si256(x, mask_case);
        __m256i ma = _mm256_cmpeq_epi8(u, va);
        __m256i mc = _mm256_cmpeq_epi8(u, vc);
        __m256i mg = _mm256_cmpeq_epi8(u, vg);
        __m256i mt = _mm256_or_si256(_mm256_cmpeq_epi8(u, vt), _mm256_cmpeq_epi8(u, vu));
        __m256i out = v4;
        out = _mm256_blendv_epi8(out, v0, ma);
        out = _mm256_blendv_epi8(out, v1, mc);
        out = _mm256_blendv_epi8(out, v2, mg);
        out = _mm256_blendv_epi8(out, v3, mt);
        _mm256_storeu_si256((__m256i *)(dst + i), out);
    }
    if (i < len) {
        sga_encode_2bit_scalar(src + i, dst + i, len - i);
    }
}

void sga_revcomp_2bit_avx2(const uint8_t *src, uint8_t *dst, size_t len) {
    size_t i = 0;
    const __m256i rev_lo = _mm256_setr_epi8(
        15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0,
        15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0
    );
    const __m256i v3 = _mm256_set1_epi8(3);
    const __m256i v4 = _mm256_set1_epi8(4);

    for (; i + 32 <= len; i += 32) {
        __m256i x = _mm256_loadu_si256((const __m256i *)(src + len - i - 32));
        __m256i s = _mm256_shuffle_epi8(x, rev_lo);
        __m256i r = _mm256_permute2x128_si256(s, s, 0x01);
        __m256i is_acgt = _mm256_cmpgt_epi8(v4, r);
        __m256i comp = _mm256_sub_epi8(v3, r);
        __m256i out = _mm256_blendv_epi8(v4, comp, is_acgt);
        _mm256_storeu_si256((__m256i *)(dst + i), out);
    }
    for (; i < len; i++) {
        uint8_t b = src[len - 1 - i];
        dst[i] = (b < 4) ? (uint8_t)(3u - b) : 4u;
    }
}

int sga_prefix_eq_avx2(const uint8_t *a, const uint8_t *b, size_t len) {
    size_t i = 0;
    for (; i + 32 <= len; i += 32) {
        __m256i va = _mm256_loadu_si256((const __m256i *)(a + i));
        __m256i vb = _mm256_loadu_si256((const __m256i *)(b + i));
        __m256i cmp = _mm256_cmpeq_epi8(va, vb);
        if ((uint32_t)_mm256_movemask_epi8(cmp) != 0xFFFFFFFFu) {
            return 0;
        }
    }
    return sga_prefix_eq_scalar(a + i, b + i, len - i);
}

size_t sga_count_mismatches_avx2(const uint8_t *a, const uint8_t *b, size_t len) {
    size_t i = 0;
    size_t mm = 0;
    for (; i + 32 <= len; i += 32) {
        __m256i va = _mm256_loadu_si256((const __m256i *)(a + i));
        __m256i vb = _mm256_loadu_si256((const __m256i *)(b + i));
        __m256i cmp = _mm256_cmpeq_epi8(va, vb);
        uint32_t mask = ~(uint32_t)_mm256_movemask_epi8(cmp);
        mm += (size_t)__builtin_popcount(mask);
    }
    return mm + sga_count_mismatches_scalar(a + i, b + i, len - i);
}

size_t sga_mismatches_at_most_avx2(const uint8_t *a, const uint8_t *b, size_t len, size_t max_mm) {
    size_t i = 0;
    size_t mm = 0;
    for (; i + 32 <= len; i += 32) {
        __m256i va = _mm256_loadu_si256((const __m256i *)(a + i));
        __m256i vb = _mm256_loadu_si256((const __m256i *)(b + i));
        __m256i cmp = _mm256_cmpeq_epi8(va, vb);
        uint32_t mask = ~(uint32_t)_mm256_movemask_epi8(cmp);
        mm += (size_t)__builtin_popcount(mask);
        if (mm > max_mm) return mm;
    }
    return mm + sga_mismatches_at_most_scalar(a + i, b + i, len - i, max_mm - mm);
}

size_t sga_count_low_qual_avx2(const uint8_t *qual, size_t len, uint8_t cutoff_ascii) {
    size_t i = 0;
    size_t cnt = 0;
    __m256i vcut = _mm256_set1_epi8((char)cutoff_ascii);
    for (; i + 32 <= len; i += 32) {
        __m256i q = _mm256_loadu_si256((const __m256i *)(qual + i));
        __m256i m = _mm256_min_epu8(q, vcut);
        __m256i le = _mm256_cmpeq_epi8(m, q);
        cnt += (size_t)__builtin_popcount((uint32_t)_mm256_movemask_epi8(le));
    }
    return cnt + sga_count_low_qual_scalar(qual + i, len - i, cutoff_ascii);
}
#endif
