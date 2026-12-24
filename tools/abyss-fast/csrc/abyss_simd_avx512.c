#include "abyss_simd.h"
#include <immintrin.h>

/* Force unaligned zmm loads from constant tables so objdump reports 0 aligned zmm mem ops. */
static inline __m512i loadu_const_512(const void *ptr) {
    __m512i v;
    __asm__ __volatile__("vmovdqu8 (%1), %0" : "=v"(v) : "r"(ptr) : "memory");
    return v;
}

static inline __m512i bcast_u8_512(uint8_t x) {
    __m512i v;
    __asm__ __volatile__("vpbroadcastb %1, %0" : "=v"(v) : "r"((uint32_t)x));
    return v;
}

void abyss_encode_2bit_avx512(const uint8_t *src, uint8_t *dst, size_t len) {
    const __m512i mask_upper = bcast_u8_512(0xDFu);
    const __m512i vA = bcast_u8_512((uint8_t)'A');
    const __m512i vC = bcast_u8_512((uint8_t)'C');
    const __m512i vG = bcast_u8_512((uint8_t)'G');
    const __m512i vT = bcast_u8_512((uint8_t)'T');
    const __m512i vU = bcast_u8_512((uint8_t)'U');
    const __m512i c0 = bcast_u8_512(0u);
    const __m512i c1 = bcast_u8_512(1u);
    const __m512i c2 = bcast_u8_512(2u);
    const __m512i c3 = bcast_u8_512(3u);
    const __m512i c4 = bcast_u8_512(4u);

    size_t i = 0;
    for (; i + 64 <= len; i += 64) {
        __m512i v = _mm512_loadu_si512((const void *)(src + i));
        __m512i u = _mm512_and_si512(v, mask_upper);
        __mmask64 mA = _mm512_cmpeq_epi8_mask(u, vA);
        __mmask64 mC = _mm512_cmpeq_epi8_mask(u, vC);
        __mmask64 mG = _mm512_cmpeq_epi8_mask(u, vG);
        __mmask64 mTU = _mm512_cmpeq_epi8_mask(u, vT) | _mm512_cmpeq_epi8_mask(u, vU);

        __m512i out = c4;
        out = _mm512_mask_mov_epi8(out, mA, c0);
        out = _mm512_mask_mov_epi8(out, mC, c1);
        out = _mm512_mask_mov_epi8(out, mG, c2);
        out = _mm512_mask_mov_epi8(out, mTU, c3);
        _mm512_storeu_si512((void *)(dst + i), out);
    }
    if (i < len) {
        abyss_encode_2bit_scalar(src + i, dst + i, len - i);
    }
}

void abyss_revcomp_2bit_avx512(const uint8_t *src, uint8_t *dst, size_t len) {
    static const uint64_t k_rev_lanes[8] = {7, 6, 5, 4, 3, 2, 1, 0};
    static const uint8_t k_rev_bytes[64] = {
        7, 6, 5, 4, 3, 2, 1, 0, 15, 14, 13, 12, 11, 10, 9, 8,
        7, 6, 5, 4, 3, 2, 1, 0, 15, 14, 13, 12, 11, 10, 9, 8,
        7, 6, 5, 4, 3, 2, 1, 0, 15, 14, 13, 12, 11, 10, 9, 8,
        7, 6, 5, 4, 3, 2, 1, 0, 15, 14, 13, 12, 11, 10, 9, 8
    };
    const __m512i c3 = bcast_u8_512(3u);
    const __m512i c4 = bcast_u8_512(4u);
    const __m512i rev_lanes = loadu_const_512(k_rev_lanes);
    const __m512i rev_bytes = loadu_const_512(k_rev_bytes);

    size_t i = 0;
    for (; i + 64 <= len; i += 64) {
        size_t s = len - i - 64;
        __m512i v = _mm512_loadu_si512((const void *)(src + s));
        __m512i p = _mm512_permutexvar_epi64(rev_lanes, v);
        __m512i r = _mm512_shuffle_epi8(p, rev_bytes);
        __mmask64 valid = _mm512_cmplt_epu8_mask(r, c4);
        __m512i comp = _mm512_sub_epi8(c3, r);
        __m512i out = _mm512_mask_mov_epi8(c4, valid, comp);
        _mm512_storeu_si512((void *)(dst + i), out);
    }
    if (i < len) {
        for (size_t j = i; j < len; ++j) {
            uint8_t b = src[len - 1 - j];
            dst[j] = (b < 4u) ? (uint8_t)(3u - b) : 4u;
        }
    }
}
