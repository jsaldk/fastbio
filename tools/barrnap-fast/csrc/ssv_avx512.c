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
    /* Process 512 diagonals (8 ZMM vectors) at a time using strictly unaligned loads */
    for (; d + 512 <= d_end; d += 512) {
        __m512i dp0 = v_floor, dp1 = v_floor, dp2 = v_floor, dp3 = v_floor;
        __m512i dp4 = v_floor, dp5 = v_floor, dp6 = v_floor, dp7 = v_floor;
        __m512i mx0 = v_floor, mx1 = v_floor, mx2 = v_floor, mx3 = v_floor;
        __m512i mx4 = v_floor, mx5 = v_floor, mx6 = v_floor, mx7 = v_floor;
        const uint8_t *sp0 = seq_pad + d;

        for (int32_t k = 0; k < m_len; k++) {
            __m128i lut128 = _mm_loadu_si128((const __m128i *)(lut1 + (size_t)k * 16));
            __m512i lut = _mm512_broadcast_i32x4(lut128);
            const uint8_t *pk = sp0 + k;

            dp0 = _mm512_adds_epi8(dp0, _mm512_shuffle_epi8(lut, _mm512_loadu_si512((const void *)(pk + 0))));
            dp1 = _mm512_adds_epi8(dp1, _mm512_shuffle_epi8(lut, _mm512_loadu_si512((const void *)(pk + 64))));
            dp2 = _mm512_adds_epi8(dp2, _mm512_shuffle_epi8(lut, _mm512_loadu_si512((const void *)(pk + 128))));
            dp3 = _mm512_adds_epi8(dp3, _mm512_shuffle_epi8(lut, _mm512_loadu_si512((const void *)(pk + 192))));
            dp4 = _mm512_adds_epi8(dp4, _mm512_shuffle_epi8(lut, _mm512_loadu_si512((const void *)(pk + 256))));
            dp5 = _mm512_adds_epi8(dp5, _mm512_shuffle_epi8(lut, _mm512_loadu_si512((const void *)(pk + 320))));
            dp6 = _mm512_adds_epi8(dp6, _mm512_shuffle_epi8(lut, _mm512_loadu_si512((const void *)(pk + 384))));
            dp7 = _mm512_adds_epi8(dp7, _mm512_shuffle_epi8(lut, _mm512_loadu_si512((const void *)(pk + 448))));

            mx0 = _mm512_max_epi8(mx0, dp0);
            mx1 = _mm512_max_epi8(mx1, dp1);
            mx2 = _mm512_max_epi8(mx2, dp2);
            mx3 = _mm512_max_epi8(mx3, dp3);
            mx4 = _mm512_max_epi8(mx4, dp4);
            mx5 = _mm512_max_epi8(mx5, dp5);
            mx6 = _mm512_max_epi8(mx6, dp6);
            mx7 = _mm512_max_epi8(mx7, dp7);
        }

        __m512i any_lo = _mm512_max_epi8(_mm512_max_epi8(mx0, mx1), _mm512_max_epi8(mx2, mx3));
        __m512i any_hi = _mm512_max_epi8(_mm512_max_epi8(mx4, mx5), _mm512_max_epi8(mx6, mx7));
        if (_mm512_cmpge_epi8_mask(_mm512_max_epi8(any_lo, any_hi), v_thr)) {
            uint64_t m0 = (uint64_t)_mm512_cmpge_epi8_mask(mx0, v_thr);
            uint64_t m1 = (uint64_t)_mm512_cmpge_epi8_mask(mx1, v_thr);
            uint64_t m2 = (uint64_t)_mm512_cmpge_epi8_mask(mx2, v_thr);
            uint64_t m3 = (uint64_t)_mm512_cmpge_epi8_mask(mx3, v_thr);
            uint64_t m4 = (uint64_t)_mm512_cmpge_epi8_mask(mx4, v_thr);
            uint64_t m5 = (uint64_t)_mm512_cmpge_epi8_mask(mx5, v_thr);
            uint64_t m6 = (uint64_t)_mm512_cmpge_epi8_mask(mx6, v_thr);
            uint64_t m7 = (uint64_t)_mm512_cmpge_epi8_mask(mx7, v_thr);
            if (m0) emit_mask64_hits(m0, d, hit_diags, max_hits, &hits);
            if (m1) emit_mask64_hits(m1, d + 64, hit_diags, max_hits, &hits);
            if (m2) emit_mask64_hits(m2, d + 128, hit_diags, max_hits, &hits);
            if (m3) emit_mask64_hits(m3, d + 192, hit_diags, max_hits, &hits);
            if (m4) emit_mask64_hits(m4, d + 256, hit_diags, max_hits, &hits);
            if (m5) emit_mask64_hits(m5, d + 320, hit_diags, max_hits, &hits);
            if (m6) emit_mask64_hits(m6, d + 384, hit_diags, max_hits, &hits);
            if (m7) emit_mask64_hits(m7, d + 448, hit_diags, max_hits, &hits);
        }
    }

    /* Process 256 diagonals (4 ZMM vectors) at a time */
    for (; d + 256 <= d_end; d += 256) {
        __m512i dp0 = v_floor, dp1 = v_floor, dp2 = v_floor, dp3 = v_floor;
        __m512i mx0 = v_floor, mx1 = v_floor, mx2 = v_floor, mx3 = v_floor;
        const uint8_t *p = seq_pad + d;
        const int8_t *lp = lut1;
        int32_t k = 0;

        for (; k + 3 < m_len; k += 4, p += 4, lp += 64) {
            #define SSV1_512_STEP(s_idx) do { \
                __m512i lut = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)(lp + (s_idx) * 16))); \
                dp0 = _mm512_adds_epi8(dp0, _mm512_shuffle_epi8(lut, _mm512_loadu_si512((const void *)(p + (s_idx) + 0)))); \
                dp1 = _mm512_adds_epi8(dp1, _mm512_shuffle_epi8(lut, _mm512_loadu_si512((const void *)(p + (s_idx) + 64)))); \
                dp2 = _mm512_adds_epi8(dp2, _mm512_shuffle_epi8(lut, _mm512_loadu_si512((const void *)(p + (s_idx) + 128)))); \
                dp3 = _mm512_adds_epi8(dp3, _mm512_shuffle_epi8(lut, _mm512_loadu_si512((const void *)(p + (s_idx) + 192)))); \
                mx0 = _mm512_max_epi8(mx0, dp0); \
                mx1 = _mm512_max_epi8(mx1, dp1); \
                mx2 = _mm512_max_epi8(mx2, dp2); \
                mx3 = _mm512_max_epi8(mx3, dp3); \
            } while (0)
            SSV1_512_STEP(0);
            SSV1_512_STEP(1);
            SSV1_512_STEP(2);
            SSV1_512_STEP(3);
            #undef SSV1_512_STEP
        }
        for (; k < m_len; k++, p += 1, lp += 16) {
            __m512i lut = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)lp));
            dp0 = _mm512_adds_epi8(dp0, _mm512_shuffle_epi8(lut, _mm512_loadu_si512((const void *)(p + 0))));
            dp1 = _mm512_adds_epi8(dp1, _mm512_shuffle_epi8(lut, _mm512_loadu_si512((const void *)(p + 64))));
            dp2 = _mm512_adds_epi8(dp2, _mm512_shuffle_epi8(lut, _mm512_loadu_si512((const void *)(p + 128))));
            dp3 = _mm512_adds_epi8(dp3, _mm512_shuffle_epi8(lut, _mm512_loadu_si512((const void *)(p + 192))));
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
    /* Process 512 diagonals (8 ZMM vectors) at a time using strictly unaligned loads */
    for (; d + 512 <= d_end; d += 512) {
        __m512i dp0 = v_floor, dp1 = v_floor, dp2 = v_floor, dp3 = v_floor;
        __m512i dp4 = v_floor, dp5 = v_floor, dp6 = v_floor, dp7 = v_floor;
        __m512i mx0 = v_floor, mx1 = v_floor, mx2 = v_floor, mx3 = v_floor;
        __m512i mx4 = v_floor, mx5 = v_floor, mx6 = v_floor, mx7 = v_floor;
        const uint8_t *sp0 = seq_di + d;

        for (int32_t j = 0; j < n_pairs; j++) {
            __m128i lut128 = _mm_loadu_si128((const __m128i *)(lut2 + (size_t)j * 16));
            __m512i lut = _mm512_broadcast_i32x4(lut128);
            const uint8_t *pj = sp0 + j * 2;

            dp0 = _mm512_adds_epi8(dp0, _mm512_shuffle_epi8(lut, _mm512_loadu_si512((const void *)(pj + 0))));
            dp1 = _mm512_adds_epi8(dp1, _mm512_shuffle_epi8(lut, _mm512_loadu_si512((const void *)(pj + 64))));
            dp2 = _mm512_adds_epi8(dp2, _mm512_shuffle_epi8(lut, _mm512_loadu_si512((const void *)(pj + 128))));
            dp3 = _mm512_adds_epi8(dp3, _mm512_shuffle_epi8(lut, _mm512_loadu_si512((const void *)(pj + 192))));
            dp4 = _mm512_adds_epi8(dp4, _mm512_shuffle_epi8(lut, _mm512_loadu_si512((const void *)(pj + 256))));
            dp5 = _mm512_adds_epi8(dp5, _mm512_shuffle_epi8(lut, _mm512_loadu_si512((const void *)(pj + 320))));
            dp6 = _mm512_adds_epi8(dp6, _mm512_shuffle_epi8(lut, _mm512_loadu_si512((const void *)(pj + 384))));
            dp7 = _mm512_adds_epi8(dp7, _mm512_shuffle_epi8(lut, _mm512_loadu_si512((const void *)(pj + 448))));

            mx0 = _mm512_max_epi8(mx0, dp0);
            mx1 = _mm512_max_epi8(mx1, dp1);
            mx2 = _mm512_max_epi8(mx2, dp2);
            mx3 = _mm512_max_epi8(mx3, dp3);
            mx4 = _mm512_max_epi8(mx4, dp4);
            mx5 = _mm512_max_epi8(mx5, dp5);
            mx6 = _mm512_max_epi8(mx6, dp6);
            mx7 = _mm512_max_epi8(mx7, dp7);
        }

        __m512i any_lo = _mm512_max_epi8(_mm512_max_epi8(mx0, mx1), _mm512_max_epi8(mx2, mx3));
        __m512i any_hi = _mm512_max_epi8(_mm512_max_epi8(mx4, mx5), _mm512_max_epi8(mx6, mx7));
        if (_mm512_cmpge_epi8_mask(_mm512_max_epi8(any_lo, any_hi), v_thr)) {
            uint64_t m0 = (uint64_t)_mm512_cmpge_epi8_mask(mx0, v_thr);
            uint64_t m1 = (uint64_t)_mm512_cmpge_epi8_mask(mx1, v_thr);
            uint64_t m2 = (uint64_t)_mm512_cmpge_epi8_mask(mx2, v_thr);
            uint64_t m3 = (uint64_t)_mm512_cmpge_epi8_mask(mx3, v_thr);
            uint64_t m4 = (uint64_t)_mm512_cmpge_epi8_mask(mx4, v_thr);
            uint64_t m5 = (uint64_t)_mm512_cmpge_epi8_mask(mx5, v_thr);
            uint64_t m6 = (uint64_t)_mm512_cmpge_epi8_mask(mx6, v_thr);
            uint64_t m7 = (uint64_t)_mm512_cmpge_epi8_mask(mx7, v_thr);
            if (m0) emit_mask64_hits(m0, d, hit_diags, max_hits, &hits);
            if (m1) emit_mask64_hits(m1, d + 64, hit_diags, max_hits, &hits);
            if (m2) emit_mask64_hits(m2, d + 128, hit_diags, max_hits, &hits);
            if (m3) emit_mask64_hits(m3, d + 192, hit_diags, max_hits, &hits);
            if (m4) emit_mask64_hits(m4, d + 256, hit_diags, max_hits, &hits);
            if (m5) emit_mask64_hits(m5, d + 320, hit_diags, max_hits, &hits);
            if (m6) emit_mask64_hits(m6, d + 384, hit_diags, max_hits, &hits);
            if (m7) emit_mask64_hits(m7, d + 448, hit_diags, max_hits, &hits);
        }
    }

    for (; d + 256 <= d_end; d += 256) {
        __m512i dp0 = v_floor, dp1 = v_floor, dp2 = v_floor, dp3 = v_floor;
        __m512i mx0 = v_floor, mx1 = v_floor, mx2 = v_floor, mx3 = v_floor;
        const uint8_t *p = seq_di + d;
        const int8_t *lp = lut2;
        int32_t j = 0;

        for (; j + 3 < n_pairs; j += 4, p += 8, lp += 64) {
            #define SSV2_512_STEP(s_idx, off) do { \
                __m512i lut = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)(lp + (s_idx) * 16))); \
                dp0 = _mm512_adds_epi8(dp0, _mm512_shuffle_epi8(lut, _mm512_loadu_si512((const void *)(p + (off) + 0)))); \
                dp1 = _mm512_adds_epi8(dp1, _mm512_shuffle_epi8(lut, _mm512_loadu_si512((const void *)(p + (off) + 64)))); \
                dp2 = _mm512_adds_epi8(dp2, _mm512_shuffle_epi8(lut, _mm512_loadu_si512((const void *)(p + (off) + 128)))); \
                dp3 = _mm512_adds_epi8(dp3, _mm512_shuffle_epi8(lut, _mm512_loadu_si512((const void *)(p + (off) + 192)))); \
                mx0 = _mm512_max_epi8(mx0, dp0); \
                mx1 = _mm512_max_epi8(mx1, dp1); \
                mx2 = _mm512_max_epi8(mx2, dp2); \
                mx3 = _mm512_max_epi8(mx3, dp3); \
            } while (0)
            SSV2_512_STEP(0, 0);
            SSV2_512_STEP(1, 2);
            SSV2_512_STEP(2, 4);
            SSV2_512_STEP(3, 6);
            #undef SSV2_512_STEP
        }
        for (; j < n_pairs; j++, p += 2, lp += 16) {
            __m512i lut = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)lp));
            dp0 = _mm512_adds_epi8(dp0, _mm512_shuffle_epi8(lut, _mm512_loadu_si512((const void *)(p + 0))));
            dp1 = _mm512_adds_epi8(dp1, _mm512_shuffle_epi8(lut, _mm512_loadu_si512((const void *)(p + 64))));
            dp2 = _mm512_adds_epi8(dp2, _mm512_shuffle_epi8(lut, _mm512_loadu_si512((const void *)(p + 128))));
            dp3 = _mm512_adds_epi8(dp3, _mm512_shuffle_epi8(lut, _mm512_loadu_si512((const void *)(p + 192))));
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
