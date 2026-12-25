/* Copyright (c) 2026 jsaldk
 * Licensed under GPL-3.0-or-later */

#if defined(__x86_64__)
#include "simd_kernels.h"
#include <immintrin.h>

static inline uint64_t kaiju_eq_mask64(const uint8_t *half, uint8_t c) {
    const __m512i vc = _mm512_set1_epi8((char)c);
    const __m512i v  = _mm512_loadu_si512((const void *)half);
    return (uint64_t)_mm512_cmpeq_epi8_mask(v, vc);
}

#define KAIJU_PREFIX kaiju_avx512
#include "simd_fmi_impl.h"
#undef KAIJU_PREFIX

void kaiju_avx512_dna_to_2bit_pair(const uint8_t *dna, size_t len, uint8_t *fwd, uint8_t *rc) {
    const __m512i v_case = _mm512_set1_epi8(0x20);
    const __m512i v_a    = _mm512_set1_epi8('a');
    const __m512i v_c    = _mm512_set1_epi8('c');
    const __m512i v_g    = _mm512_set1_epi8('g');
    const __m512i v_t    = _mm512_set1_epi8('t');
    const __m512i v_u    = _mm512_set1_epi8('u');
    const __m512i v_ff   = _mm512_set1_epi8((char)0xFF);
    const __m512i v_0    = _mm512_setzero_si512();
    const __m512i v_1    = _mm512_set1_epi8(1);
    const __m512i v_2    = _mm512_set1_epi8(2);
    const __m512i v_3    = _mm512_set1_epi8(3);

    size_t i = 0;
    for (; i + 64U <= len; i += 64U) {
        __m512i x = _mm512_or_si512(_mm512_loadu_si512((const void *)(dna + i)), v_case);
        __mmask64 ma = _mm512_cmpeq_epi8_mask(x, v_a);
        __mmask64 mc = _mm512_cmpeq_epi8_mask(x, v_c);
        __mmask64 mg = _mm512_cmpeq_epi8_mask(x, v_g);
        __mmask64 mt = _mm512_cmpeq_epi8_mask(x, v_t) | _mm512_cmpeq_epi8_mask(x, v_u);

        __m512i f = v_ff;
        f = _mm512_mask_mov_epi8(f, ma, v_0);
        f = _mm512_mask_mov_epi8(f, mc, v_1);
        f = _mm512_mask_mov_epi8(f, mg, v_2);
        f = _mm512_mask_mov_epi8(f, mt, v_3);

        __m512i r = v_ff;
        r = _mm512_mask_mov_epi8(r, ma, v_3);
        r = _mm512_mask_mov_epi8(r, mc, v_2);
        r = _mm512_mask_mov_epi8(r, mg, v_1);
        r = _mm512_mask_mov_epi8(r, mt, v_0);

        _mm512_storeu_si512((void *)(fwd + i), f);
        _mm512_storeu_si512((void *)(rc + i), r);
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
