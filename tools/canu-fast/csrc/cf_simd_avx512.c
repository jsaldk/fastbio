#include "cf_simd.h"

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>

/* All AVX-512 loads/stores strictly use unaligned intrinsics (_mm512_loadu_* / _mm512_storeu_*). */

static void encode_acgt_avx512(const uint8_t *src, uint8_t *dst, size_t len) {
    size_t i = 0;
    const __m512i mask_uc = _mm512_set1_epi8((char)0xDF);
    const __m512i vA = _mm512_set1_epi8('A');
    const __m512i vC = _mm512_set1_epi8('C');
    const __m512i vG = _mm512_set1_epi8('G');
    const __m512i vT = _mm512_set1_epi8('T');
    const __m512i vU = _mm512_set1_epi8('U');
    const __m512i c0 = _mm512_set1_epi8(0);
    const __m512i c1 = _mm512_set1_epi8(1);
    const __m512i c2 = _mm512_set1_epi8(2);
    const __m512i c3 = _mm512_set1_epi8(3);
    const __m512i c4 = _mm512_set1_epi8(4);

    for (; i + 64 <= len; i += 64) {
        __m512i v = _mm512_loadu_si512((const void *)(src + i));
        __m512i u = _mm512_and_si512(v, mask_uc);
        __mmask64 mA = _mm512_cmpeq_epi8_mask(u, vA);
        __mmask64 mC = _mm512_cmpeq_epi8_mask(u, vC);
        __mmask64 mG = _mm512_cmpeq_epi8_mask(u, vG);
        __mmask64 mT = _mm512_cmpeq_epi8_mask(u, vT) | _mm512_cmpeq_epi8_mask(u, vU);
        __m512i out = c4;
        out = _mm512_mask_mov_epi8(out, mA, c0);
        out = _mm512_mask_mov_epi8(out, mC, c1);
        out = _mm512_mask_mov_epi8(out, mG, c2);
        out = _mm512_mask_mov_epi8(out, mT, c3);
        _mm512_storeu_si512((void *)(dst + i), out);
    }
    for (; i < len; ++i) {
        uint8_t u = src[i] & 0xDFu;
        dst[i] = (u == 'A') ? 0u : (u == 'C') ? 1u : (u == 'G') ? 2u : (u == 'T' || u == 'U') ? 3u : 4u;
    }
}

static uint32_t sorted_u64_intersect_avx512(
    const uint64_t *a, size_t na,
    const uint64_t *b, size_t nb
) {
    size_t i = 0, j = 0;
    uint32_t count = 0;
    while (i + 8 <= na && j + 8 <= nb) {
        __m512i va = _mm512_loadu_si512((const void *)(a + i));
        uint64_t a_last = a[i + 7];
        uint64_t b_last = b[j + 7];

        __mmask8 hit = 0;
        for (int k = 0; k < 8; ++k) {
            __m512i bk = _mm512_set1_epi64((long long)b[j + (size_t)k]);
            hit |= _mm512_cmpeq_epi64_mask(va, bk);
        }
        count += (uint32_t)__builtin_popcount((unsigned)hit);

        if (a_last < b_last) {
            i += 8;
        } else if (b_last < a_last) {
            j += 8;
        } else {
            i += 8;
            j += 8;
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

static size_t count_matches_u8_avx512(const uint8_t *a, const uint8_t *b, size_t len) {
    size_t i = 0;
    size_t total = 0;
    for (; i + 64 <= len; i += 64) {
        __m512i va = _mm512_loadu_si512((const void *)(a + i));
        __m512i vb = _mm512_loadu_si512((const void *)(b + i));
        __mmask64 m = _mm512_cmpeq_epi8_mask(va, vb);
        total += (size_t)__builtin_popcountll((unsigned long long)m);
    }
    for (; i < len; ++i) {
        total += (a[i] == b[i]) ? 1u : 0u;
    }
    return total;
}

static uint32_t revcomp_2bit_avx512(const uint8_t *src, uint8_t *dst, size_t len) {
    size_t i = 0;
    const __m512i lane_rev = _mm512_setr_epi64(7, 6, 5, 4, 3, 2, 1, 0);
    const __m512i bswap = _mm512_setr_epi64(
        0x0001020304050607LL, 0x08090a0b0c0d0e0fLL,
        0x0001020304050607LL, 0x08090a0b0c0d0e0fLL,
        0x0001020304050607LL, 0x08090a0b0c0d0e0fLL,
        0x0001020304050607LL, 0x08090a0b0c0d0e0fLL
    );
    const __m512i v3 = _mm512_set1_epi8(3);
    const __m512i v4 = _mm512_set1_epi8(4);

    for (; i + 64 <= len; i += 64) {
        __m512i v = _mm512_loadu_si512((const void *)(src + (len - i - 64)));
        __m512i r = _mm512_permutexvar_epi64(lane_rev, v);
        r = _mm512_shuffle_epi8(r, bswap);
        __m512i comp = _mm512_sub_epi8(v3, r);
        __mmask64 inv = _mm512_cmpgt_epu8_mask(r, v3);
        __m512i out = _mm512_mask_mov_epi8(comp, inv, v4);
        _mm512_storeu_si512((void *)(dst + i), out);
    }
    for (; i < len; ++i) {
        uint8_t c = src[len - 1u - i];
        dst[i] = (c < 4u) ? (uint8_t)(3u - c) : 4u;
    }
    return (uint32_t)len;
}

static const CfSimdOps AVX512_OPS = {
    CF_SIMD_AVX512,
    "avx512",
    encode_acgt_avx512,
    sorted_u64_intersect_avx512,
    count_matches_u8_avx512,
    revcomp_2bit_avx512,
};

const CfSimdOps *cf_simd_ops_avx512(void) {
    return &AVX512_OPS;
}
#else
const CfSimdOps *cf_simd_ops_avx512(void) {
    return cf_simd_ops_scalar();
}
#endif
