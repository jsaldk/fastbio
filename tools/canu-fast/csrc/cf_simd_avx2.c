#include "cf_simd.h"

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>

static void encode_acgt_avx2(const uint8_t *src, uint8_t *dst, size_t len) {
    size_t i = 0;
    const __m256i mask_uc = _mm256_set1_epi8((char)0xDF);
    const __m256i vA = _mm256_set1_epi8('A');
    const __m256i vC = _mm256_set1_epi8('C');
    const __m256i vG = _mm256_set1_epi8('G');
    const __m256i vT = _mm256_set1_epi8('T');
    const __m256i vU = _mm256_set1_epi8('U');
    const __m256i c0 = _mm256_set1_epi8(0);
    const __m256i c1 = _mm256_set1_epi8(1);
    const __m256i c2 = _mm256_set1_epi8(2);
    const __m256i c3 = _mm256_set1_epi8(3);
    const __m256i c4 = _mm256_set1_epi8(4);

    for (; i + 32 <= len; i += 32) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(src + i));
        __m256i u = _mm256_and_si256(v, mask_uc);
        __m256i mA = _mm256_cmpeq_epi8(u, vA);
        __m256i mC = _mm256_cmpeq_epi8(u, vC);
        __m256i mG = _mm256_cmpeq_epi8(u, vG);
        __m256i mT = _mm256_or_si256(_mm256_cmpeq_epi8(u, vT), _mm256_cmpeq_epi8(u, vU));
        __m256i out = c4;
        out = _mm256_blendv_epi8(out, c0, mA);
        out = _mm256_blendv_epi8(out, c1, mC);
        out = _mm256_blendv_epi8(out, c2, mG);
        out = _mm256_blendv_epi8(out, c3, mT);
        _mm256_storeu_si256((__m256i *)(dst + i), out);
    }
    for (; i < len; ++i) {
        uint8_t u = src[i] & 0xDFu;
        dst[i] = (u == 'A') ? 0u : (u == 'C') ? 1u : (u == 'G') ? 2u : (u == 'T' || u == 'U') ? 3u : 4u;
    }
}

static uint32_t sorted_u64_intersect_avx2(
    const uint64_t *a, size_t na,
    const uint64_t *b, size_t nb
) {
    size_t i = 0, j = 0;
    uint32_t count = 0;
    while (i + 4 <= na && j + 4 <= nb) {
        __m256i va = _mm256_loadu_si256((const __m256i *)(a + i));
        __m256i vb = _mm256_loadu_si256((const __m256i *)(b + j));
        uint64_t a_last = a[i + 3];
        uint64_t b_last = b[j + 3];

        __m256i r0 = _mm256_permute4x64_epi64(vb, 0x00);
        __m256i r1 = _mm256_permute4x64_epi64(vb, 0x55);
        __m256i r2 = _mm256_permute4x64_epi64(vb, 0xAA);
        __m256i r3 = _mm256_permute4x64_epi64(vb, 0xFF);
        __m256i eq = _mm256_or_si256(
            _mm256_or_si256(_mm256_cmpeq_epi64(va, r0), _mm256_cmpeq_epi64(va, r1)),
            _mm256_or_si256(_mm256_cmpeq_epi64(va, r2), _mm256_cmpeq_epi64(va, r3))
        );
        int mask = _mm256_movemask_pd(_mm256_castsi256_pd(eq));
        count += (uint32_t)__builtin_popcount((unsigned)mask);

        if (a_last < b_last) {
            i += 4;
        } else if (b_last < a_last) {
            j += 4;
        } else {
            i += 4;
            j += 4;
        }
    }
    while (i < na && j < nb) {
        uint64_t va = a[i];
        uint64_t vb = b[j];
        if (va == vb) {
            ++count;
            ++i;
            ++j;
        } else if (va < vb) {
            ++i;
        } else {
            ++j;
        }
    }
    return count;
}

static size_t count_matches_u8_avx2(const uint8_t *a, const uint8_t *b, size_t len) {
    size_t i = 0;
    size_t total = 0;
    for (; i + 32 <= len; i += 32) {
        __m256i va = _mm256_loadu_si256((const __m256i *)(a + i));
        __m256i vb = _mm256_loadu_si256((const __m256i *)(b + i));
        int mask = _mm256_movemask_epi8(_mm256_cmpeq_epi8(va, vb));
        total += (size_t)__builtin_popcount((unsigned)mask);
    }
    for (; i < len; ++i) {
        total += (a[i] == b[i]) ? 1u : 0u;
    }
    return total;
}

static uint32_t revcomp_2bit_avx2(const uint8_t *src, uint8_t *dst, size_t len) {
    size_t i = 0;
    const __m256i shuf = _mm256_setr_epi8(
        15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0,
        15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0
    );
    const __m256i v3 = _mm256_set1_epi8(3);
    const __m256i v4 = _mm256_set1_epi8(4);

    for (; i + 32 <= len; i += 32) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(src + (len - i - 32)));
        __m256i sw = _mm256_permute2x128_si256(v, v, 0x01);
        __m256i rev = _mm256_shuffle_epi8(sw, shuf);
        __m256i comp = _mm256_sub_epi8(v3, rev);
        __m256i invalid = _mm256_cmpgt_epi8(rev, v3);
        __m256i out = _mm256_blendv_epi8(comp, v4, invalid);
        _mm256_storeu_si256((__m256i *)(dst + i), out);
    }
    for (; i < len; ++i) {
        uint8_t c = src[len - 1u - i];
        dst[i] = (c < 4u) ? (uint8_t)(3u - c) : 4u;
    }
    return (uint32_t)len;
}

static const CfSimdOps AVX2_OPS = {
    CF_SIMD_AVX2,
    "avx2",
    encode_acgt_avx2,
    sorted_u64_intersect_avx2,
    count_matches_u8_avx2,
    revcomp_2bit_avx2,
};

const CfSimdOps *cf_simd_ops_avx2(void) {
    return &AVX2_OPS;
}
#else
const CfSimdOps *cf_simd_ops_avx2(void) {
    return cf_simd_ops_scalar();
}
#endif
