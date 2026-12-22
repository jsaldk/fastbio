#include "simd_kernels.h"
#include <immintrin.h>

static inline void emit_mask64_hits(
    uint64_t mask,
    int32_t base_d,
    int32_t *hit_diags,
    int32_t max_hits,
    int32_t *hits
) {
    while (mask) {
        int bit = __builtin_ctzll(mask);
        if (*hits < max_hits) {
            hit_diags[*hits] = base_d + bit;
        }
        (*hits)++;
        mask &= (mask - 1);
    }
}

int32_t barrnap_ssv1_avx512(
    const uint8_t *seq_pad,
    int32_t d_start,
    int32_t d_end,
    const int8_t *lut1,
    int32_t m_len,
    int8_t thr_s,
    int32_t *hit_diags,
    int32_t max_hits
) {
    int32_t hits = 0;
    const __m512i v_floor = _mm512_set1_epi8(-128);
    const __m512i v_thr = _mm512_set1_epi8(thr_s);

    int32_t d = d_start;
    /* Process 256 diagonals (4 ZMM vectors) at a time */
    for (; d + 256 <= d_end; d += 256) {
        __m512i dp0 = v_floor, dp1 = v_floor, dp2 = v_floor, dp3 = v_floor;
        __m512i mx0 = v_floor, mx1 = v_floor, mx2 = v_floor, mx3 = v_floor;
        const uint8_t *sp0 = seq_pad + d;
        const uint8_t *sp1 = sp0 + 64;
        const uint8_t *sp2 = sp0 + 128;
        const uint8_t *sp3 = sp0 + 192;

        for (int32_t k = 0; k < m_len; k++) {
            __m128i lut128 = _mm_loadu_si128((const __m128i *)(lut1 + (size_t)k * 16));
            __m512i lut = _mm512_broadcast_i32x4(lut128);

            __m512i s0 = _mm512_loadu_si512((const void *)(sp0 + k));
            __m512i s1 = _mm512_loadu_si512((const void *)(sp1 + k));
            __m512i s2 = _mm512_loadu_si512((const void *)(sp2 + k));
            __m512i s3 = _mm512_loadu_si512((const void *)(sp3 + k));

            dp0 = _mm512_adds_epi8(dp0, _mm512_shuffle_epi8(lut, s0));
            dp1 = _mm512_adds_epi8(dp1, _mm512_shuffle_epi8(lut, s1));
            dp2 = _mm512_adds_epi8(dp2, _mm512_shuffle_epi8(lut, s2));
            dp3 = _mm512_adds_epi8(dp3, _mm512_shuffle_epi8(lut, s3));

            mx0 = _mm512_max_epi8(mx0, dp0);
            mx1 = _mm512_max_epi8(mx1, dp1);
            mx2 = _mm512_max_epi8(mx2, dp2);
            mx3 = _mm512_max_epi8(mx3, dp3);
        }

        __m512i any_mx = _mm512_max_epi8(_mm512_max_epi8(mx0, mx1), _mm512_max_epi8(mx2, mx3));
        if (_mm512_cmpge_epi8_mask(any_mx, v_thr)) {
            uint64_t m0 = (uint64_t)_mm512_cmpge_epi8_mask(mx0, v_thr);
            uint64_t m1 = (uint64_t)_mm512_cmpge_epi8_mask(mx1, v_thr);
            uint64_t m2 = (uint64_t)_mm512_cmpge_epi8_mask(mx2, v_thr);
            uint64_t m3 = (uint64_t)_mm512_cmpge_epi8_mask(mx3, v_thr);
            if (m0) emit_mask64_hits(m0, d, hit_diags, max_hits, &hits);
            if (m1) emit_mask64_hits(m1, d + 64, hit_diags, max_hits, &hits);
            if (m2) emit_mask64_hits(m2, d + 128, hit_diags, max_hits, &hits);
            if (m3) emit_mask64_hits(m3, d + 192, hit_diags, max_hits, &hits);
        }
    }

    for (; d + 64 <= d_end; d += 64) {
        __m512i dp0 = v_floor;
        __m512i mx0 = v_floor;
        const uint8_t *sp0 = seq_pad + d;
        for (int32_t k = 0; k < m_len; k++) {
            __m128i lut128 = _mm_loadu_si128((const __m128i *)(lut1 + (size_t)k * 16));
            __m512i lut = _mm512_broadcast_i32x4(lut128);
            __m512i s0 = _mm512_loadu_si512((const void *)(sp0 + k));
            dp0 = _mm512_adds_epi8(dp0, _mm512_shuffle_epi8(lut, s0));
            mx0 = _mm512_max_epi8(mx0, dp0);
        }
        uint64_t m0 = (uint64_t)_mm512_cmpge_epi8_mask(mx0, v_thr);
        if (m0) emit_mask64_hits(m0, d, hit_diags, max_hits, &hits);
    }

    if (d < d_end) {
        int32_t rem_cap = (hits < max_hits) ? (max_hits - hits) : 0;
        hits += barrnap_ssv1_scalar(
            seq_pad, d, d_end, lut1, m_len, thr_s,
            hit_diags + (hits < max_hits ? hits : max_hits), rem_cap
        );
    }
    return hits;
}

int32_t barrnap_ssv2_avx512(
    const uint8_t *seq_di,
    int32_t d_start,
    int32_t d_end,
    const int8_t *lut2,
    int32_t n_pairs,
    int8_t thr_s,
    int32_t *hit_diags,
    int32_t max_hits
) {
    int32_t hits = 0;
    const __m512i v_floor = _mm512_set1_epi8(-128);
    const __m512i v_thr = _mm512_set1_epi8(thr_s);

    int32_t d = d_start;
    for (; d + 256 <= d_end; d += 256) {
        __m512i dp0 = v_floor, dp1 = v_floor, dp2 = v_floor, dp3 = v_floor;
        __m512i mx0 = v_floor, mx1 = v_floor, mx2 = v_floor, mx3 = v_floor;
        const uint8_t *sp0 = seq_di + d;
        const uint8_t *sp1 = sp0 + 64;
        const uint8_t *sp2 = sp0 + 128;
        const uint8_t *sp3 = sp0 + 192;

        for (int32_t j = 0; j < n_pairs; j++) {
            __m128i lut128 = _mm_loadu_si128((const __m128i *)(lut2 + (size_t)j * 16));
            __m512i lut = _mm512_broadcast_i32x4(lut128);
            int32_t off = j * 2;

            __m512i s0 = _mm512_loadu_si512((const void *)(sp0 + off));
            __m512i s1 = _mm512_loadu_si512((const void *)(sp1 + off));
            __m512i s2 = _mm512_loadu_si512((const void *)(sp2 + off));
            __m512i s3 = _mm512_loadu_si512((const void *)(sp3 + off));

            dp0 = _mm512_adds_epi8(dp0, _mm512_shuffle_epi8(lut, s0));
            dp1 = _mm512_adds_epi8(dp1, _mm512_shuffle_epi8(lut, s1));
            dp2 = _mm512_adds_epi8(dp2, _mm512_shuffle_epi8(lut, s2));
            dp3 = _mm512_adds_epi8(dp3, _mm512_shuffle_epi8(lut, s3));

            mx0 = _mm512_max_epi8(mx0, dp0);
            mx1 = _mm512_max_epi8(mx1, dp1);
            mx2 = _mm512_max_epi8(mx2, dp2);
            mx3 = _mm512_max_epi8(mx3, dp3);
        }

        __m512i any_mx = _mm512_max_epi8(_mm512_max_epi8(mx0, mx1), _mm512_max_epi8(mx2, mx3));
        if (_mm512_cmpge_epi8_mask(any_mx, v_thr)) {
            uint64_t m0 = (uint64_t)_mm512_cmpge_epi8_mask(mx0, v_thr);
            uint64_t m1 = (uint64_t)_mm512_cmpge_epi8_mask(mx1, v_thr);
            uint64_t m2 = (uint64_t)_mm512_cmpge_epi8_mask(mx2, v_thr);
            uint64_t m3 = (uint64_t)_mm512_cmpge_epi8_mask(mx3, v_thr);
            if (m0) emit_mask64_hits(m0, d, hit_diags, max_hits, &hits);
            if (m1) emit_mask64_hits(m1, d + 64, hit_diags, max_hits, &hits);
            if (m2) emit_mask64_hits(m2, d + 128, hit_diags, max_hits, &hits);
            if (m3) emit_mask64_hits(m3, d + 192, hit_diags, max_hits, &hits);
        }
    }

    for (; d + 64 <= d_end; d += 64) {
        __m512i dp0 = v_floor;
        __m512i mx0 = v_floor;
        const uint8_t *sp0 = seq_di + d;
        for (int32_t j = 0; j < n_pairs; j++) {
            __m128i lut128 = _mm_loadu_si128((const __m128i *)(lut2 + (size_t)j * 16));
            __m512i lut = _mm512_broadcast_i32x4(lut128);
            __m512i s0 = _mm512_loadu_si512((const void *)(sp0 + j * 2));
            dp0 = _mm512_adds_epi8(dp0, _mm512_shuffle_epi8(lut, s0));
            mx0 = _mm512_max_epi8(mx0, dp0);
        }
        uint64_t m0 = (uint64_t)_mm512_cmpge_epi8_mask(mx0, v_thr);
        if (m0) emit_mask64_hits(m0, d, hit_diags, max_hits, &hits);
    }

    if (d < d_end) {
        int32_t rem_cap = (hits < max_hits) ? (max_hits - hits) : 0;
        hits += barrnap_ssv2_scalar(
            seq_di, d, d_end, lut2, n_pairs, thr_s,
            hit_diags + (hits < max_hits ? hits : max_hits), rem_cap
        );
    }
    return hits;
}
