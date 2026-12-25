/* Copyright (c) 2026 jsaldk
 * Licensed under GPL-3.0-or-later */

#if defined(__x86_64__)
#include "simd_kernels.h"
#include <immintrin.h>

static inline uint64_t kaiju_eq_mask64(const uint8_t *half, uint8_t c) {
    const __m256i vc = _mm256_set1_epi8((char)c);
    const __m256i v0 = _mm256_loadu_si256((const __m256i *)(const void *)half);
    const __m256i v1 = _mm256_loadu_si256((const __m256i *)(const void *)(half + 32));
    const uint32_t m0 = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(v0, vc));
    const uint32_t m1 = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(v1, vc));
    return (uint64_t)m0 | ((uint64_t)m1 << 32);
}

#define KAIJU_PREFIX kaiju_avx2
#include "simd_fmi_impl.h"
#undef KAIJU_PREFIX

void kaiju_avx2_dna_to_2bit_pair(const uint8_t *dna, size_t len, uint8_t *fwd, uint8_t *rc) {
    const __m256i v_case = _mm256_set1_epi8(0x20);
    const __m256i v_a    = _mm256_set1_epi8('a');
    const __m256i v_c    = _mm256_set1_epi8('c');
    const __m256i v_g    = _mm256_set1_epi8('g');
    const __m256i v_t    = _mm256_set1_epi8('t');
    const __m256i v_u    = _mm256_set1_epi8('u');
    const __m256i v_ff   = _mm256_set1_epi8((char)0xFF);
    const __m256i v_0    = _mm256_setzero_si256();
    const __m256i v_1    = _mm256_set1_epi8(1);
    const __m256i v_2    = _mm256_set1_epi8(2);
    const __m256i v_3    = _mm256_set1_epi8(3);

    size_t i = 0;
    for (; i + 32U <= len; i += 32U) {
        __m256i x = _mm256_or_si256(_mm256_loadu_si256((const __m256i *)(const void *)(dna + i)), v_case);
        __m256i ma = _mm256_cmpeq_epi8(x, v_a);
        __m256i mc = _mm256_cmpeq_epi8(x, v_c);
        __m256i mg = _mm256_cmpeq_epi8(x, v_g);
        __m256i mt = _mm256_or_si256(_mm256_cmpeq_epi8(x, v_t), _mm256_cmpeq_epi8(x, v_u));

        __m256i f = v_ff;
        f = _mm256_blendv_epi8(f, v_0, ma);
        f = _mm256_blendv_epi8(f, v_1, mc);
        f = _mm256_blendv_epi8(f, v_2, mg);
        f = _mm256_blendv_epi8(f, v_3, mt);

        __m256i r = v_ff;
        r = _mm256_blendv_epi8(r, v_3, ma);
        r = _mm256_blendv_epi8(r, v_2, mc);
        r = _mm256_blendv_epi8(r, v_1, mg);
        r = _mm256_blendv_epi8(r, v_0, mt);

        _mm256_storeu_si256((__m256i *)(void *)(fwd + i), f);
        _mm256_storeu_si256((__m256i *)(void *)(rc + i), r);
    }
    for (; i < len; ++i) {
        uint8_t b = dna[i] | 0x20U;
        if (b == 'a')      { fwd[i] = 0U; rc[i] = 3U; }
        else if (b == 'c') { fwd[i] = 1U; rc[i] = 2U; }
        else if (b == 'g') { fwd[i] = 2U; rc[i] = 1U; }
        else if (b == 't' || b == 'u') { fwd[i] = 3U; rc[i] = 0U; }
        else               { fwd[i] = 0xFFU; rc[i] = 0xFFU; }
    }
}
#endif
