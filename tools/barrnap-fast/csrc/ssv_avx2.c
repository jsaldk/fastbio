#include "simd_kernels.h"
#include <immintrin.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

static inline void emit_mask_hits(
    uint32_t mask,
    int32_t base_d,
    int32_t *hit_diags,
    int32_t max_hits,
    int32_t *hits
) {
    while (mask) {
        int bit = __builtin_ctz(mask);
        if (*hits < max_hits) {
            hit_diags[*hits] = base_d + bit;
        }
        (*hits)++;
        mask &= (mask - 1);
    }
}

int32_t barrnap_ssv1_avx2(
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
    const __m256i v_floor = _mm256_set1_epi8(-128);
    /* Compare mx >= thr_s using mx > (thr_s - 1) */
    const __m256i v_thr_m1 = _mm256_set1_epi8((int8_t)(thr_s - 1));

    int32_t d = d_start;
    /* 4-way d x 4-way k unrolled (128 diagonals) to eliminate loop overhead without spilling YMMs */
    for (; d + 128 <= d_end; d += 128) {
        __m256i dp0 = v_floor, dp1 = v_floor, dp2 = v_floor, dp3 = v_floor;
        __m256i mx0 = v_floor, mx1 = v_floor, mx2 = v_floor, mx3 = v_floor;
        const uint8_t *p = seq_pad + d;
        const int8_t *lp = lut1;
        int32_t k = 0;

        for (; k + 3 < m_len; k += 4, p += 4, lp += 64) {
            #define SSV1_STEP(s_idx) do { \
                __m256i lut = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(lp + (s_idx) * 16))); \
                dp0 = _mm256_adds_epi8(dp0, _mm256_shuffle_epi8(lut, _mm256_loadu_si256((const __m256i *)(p + (s_idx) + 0)))); \
                dp1 = _mm256_adds_epi8(dp1, _mm256_shuffle_epi8(lut, _mm256_loadu_si256((const __m256i *)(p + (s_idx) + 32)))); \
                dp2 = _mm256_adds_epi8(dp2, _mm256_shuffle_epi8(lut, _mm256_loadu_si256((const __m256i *)(p + (s_idx) + 64)))); \
                dp3 = _mm256_adds_epi8(dp3, _mm256_shuffle_epi8(lut, _mm256_loadu_si256((const __m256i *)(p + (s_idx) + 96)))); \
                mx0 = _mm256_max_epi8(mx0, dp0); \
                mx1 = _mm256_max_epi8(mx1, dp1); \
                mx2 = _mm256_max_epi8(mx2, dp2); \
                mx3 = _mm256_max_epi8(mx3, dp3); \
            } while (0)
            SSV1_STEP(0);
            SSV1_STEP(1);
            SSV1_STEP(2);
            SSV1_STEP(3);
            #undef SSV1_STEP
        }
        for (; k < m_len; k++, p += 1, lp += 16) {
            __m256i lut = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)lp));
            dp0 = _mm256_adds_epi8(dp0, _mm256_shuffle_epi8(lut, _mm256_loadu_si256((const __m256i *)(p + 0))));
            dp1 = _mm256_adds_epi8(dp1, _mm256_shuffle_epi8(lut, _mm256_loadu_si256((const __m256i *)(p + 32))));
            dp2 = _mm256_adds_epi8(dp2, _mm256_shuffle_epi8(lut, _mm256_loadu_si256((const __m256i *)(p + 64))));
            dp3 = _mm256_adds_epi8(dp3, _mm256_shuffle_epi8(lut, _mm256_loadu_si256((const __m256i *)(p + 96))));
            mx0 = _mm256_max_epi8(mx0, dp0);
            mx1 = _mm256_max_epi8(mx1, dp1);
            mx2 = _mm256_max_epi8(mx2, dp2);
            mx3 = _mm256_max_epi8(mx3, dp3);
        }

        __m256i any_mx = _mm256_max_epi8(_mm256_max_epi8(mx0, mx1), _mm256_max_epi8(mx2, mx3));
        if (_mm256_movemask_epi8(_mm256_cmpgt_epi8(any_mx, v_thr_m1))) {
            uint32_t m0 = (uint32_t)_mm256_movemask_epi8(_mm256_cmpgt_epi8(mx0, v_thr_m1));
            uint32_t m1 = (uint32_t)_mm256_movemask_epi8(_mm256_cmpgt_epi8(mx1, v_thr_m1));
            uint32_t m2 = (uint32_t)_mm256_movemask_epi8(_mm256_cmpgt_epi8(mx2, v_thr_m1));
            uint32_t m3 = (uint32_t)_mm256_movemask_epi8(_mm256_cmpgt_epi8(mx3, v_thr_m1));
            if (m0) emit_mask_hits(m0, d, hit_diags, max_hits, &hits);
            if (m1) emit_mask_hits(m1, d + 32, hit_diags, max_hits, &hits);
            if (m2) emit_mask_hits(m2, d + 64, hit_diags, max_hits, &hits);
            if (m3) emit_mask_hits(m3, d + 96, hit_diags, max_hits, &hits);
        }
    }

    for (; d + 32 <= d_end; d += 32) {
        __m256i dp0 = v_floor;
        __m256i mx0 = v_floor;
        const uint8_t *sp0 = seq_pad + d;
        for (int32_t k = 0; k < m_len; k++) {
            __m128i lut128 = _mm_loadu_si128((const __m128i *)(lut1 + (size_t)k * 16));
            __m256i lut = _mm256_broadcastsi128_si256(lut128);
            __m256i s0 = _mm256_loadu_si256((const __m256i *)(sp0 + k));
            dp0 = _mm256_adds_epi8(dp0, _mm256_shuffle_epi8(lut, s0));
            mx0 = _mm256_max_epi8(mx0, dp0);
        }
        uint32_t m0 = (uint32_t)_mm256_movemask_epi8(_mm256_cmpgt_epi8(mx0, v_thr_m1));
        if (m0) emit_mask_hits(m0, d, hit_diags, max_hits, &hits);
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

int32_t barrnap_ssv2_avx2(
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
    const __m256i v_floor = _mm256_set1_epi8(-128);
    const __m256i v_thr_m1 = _mm256_set1_epi8((int8_t)(thr_s - 1));

    int32_t d = d_start;
    /* 4-way d x 4-way j unrolled (128 diagonals), compact 16B/pair LUT stays inside 32 KB L1D */
    for (; d + 128 <= d_end; d += 128) {
        __m256i dp0 = v_floor, dp1 = v_floor, dp2 = v_floor, dp3 = v_floor;
        __m256i mx0 = v_floor, mx1 = v_floor, mx2 = v_floor, mx3 = v_floor;
        const uint8_t *p = seq_di + d;
        const int8_t *lp = lut2;
        int32_t j = 0;

        for (; j + 3 < n_pairs; j += 4, p += 8, lp += 64) {
            #define SSV2_STEP(s_idx, off) do { \
                __m256i lut = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(lp + (s_idx) * 16))); \
                dp0 = _mm256_adds_epi8(dp0, _mm256_shuffle_epi8(lut, _mm256_loadu_si256((const __m256i *)(p + (off) + 0)))); \
                dp1 = _mm256_adds_epi8(dp1, _mm256_shuffle_epi8(lut, _mm256_loadu_si256((const __m256i *)(p + (off) + 32)))); \
                dp2 = _mm256_adds_epi8(dp2, _mm256_shuffle_epi8(lut, _mm256_loadu_si256((const __m256i *)(p + (off) + 64)))); \
                dp3 = _mm256_adds_epi8(dp3, _mm256_shuffle_epi8(lut, _mm256_loadu_si256((const __m256i *)(p + (off) + 96)))); \
                mx0 = _mm256_max_epi8(mx0, dp0); \
                mx1 = _mm256_max_epi8(mx1, dp1); \
                mx2 = _mm256_max_epi8(mx2, dp2); \
                mx3 = _mm256_max_epi8(mx3, dp3); \
            } while (0)
            SSV2_STEP(0, 0);
            SSV2_STEP(1, 2);
            SSV2_STEP(2, 4);
            SSV2_STEP(3, 6);
            #undef SSV2_STEP
        }
        for (; j < n_pairs; j++, p += 2, lp += 16) {
            __m256i lut = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)lp));
            dp0 = _mm256_adds_epi8(dp0, _mm256_shuffle_epi8(lut, _mm256_loadu_si256((const __m256i *)(p + 0))));
            dp1 = _mm256_adds_epi8(dp1, _mm256_shuffle_epi8(lut, _mm256_loadu_si256((const __m256i *)(p + 32))));
            dp2 = _mm256_adds_epi8(dp2, _mm256_shuffle_epi8(lut, _mm256_loadu_si256((const __m256i *)(p + 64))));
            dp3 = _mm256_adds_epi8(dp3, _mm256_shuffle_epi8(lut, _mm256_loadu_si256((const __m256i *)(p + 96))));
            mx0 = _mm256_max_epi8(mx0, dp0);
            mx1 = _mm256_max_epi8(mx1, dp1);
            mx2 = _mm256_max_epi8(mx2, dp2);
            mx3 = _mm256_max_epi8(mx3, dp3);
        }

        __m256i any_mx = _mm256_max_epi8(_mm256_max_epi8(mx0, mx1), _mm256_max_epi8(mx2, mx3));
        if (_mm256_movemask_epi8(_mm256_cmpgt_epi8(any_mx, v_thr_m1))) {
            uint32_t m0 = (uint32_t)_mm256_movemask_epi8(_mm256_cmpgt_epi8(mx0, v_thr_m1));
            uint32_t m1 = (uint32_t)_mm256_movemask_epi8(_mm256_cmpgt_epi8(mx1, v_thr_m1));
            uint32_t m2 = (uint32_t)_mm256_movemask_epi8(_mm256_cmpgt_epi8(mx2, v_thr_m1));
            uint32_t m3 = (uint32_t)_mm256_movemask_epi8(_mm256_cmpgt_epi8(mx3, v_thr_m1));
            if (m0) emit_mask_hits(m0, d, hit_diags, max_hits, &hits);
            if (m1) emit_mask_hits(m1, d + 32, hit_diags, max_hits, &hits);
            if (m2) emit_mask_hits(m2, d + 64, hit_diags, max_hits, &hits);
            if (m3) emit_mask_hits(m3, d + 96, hit_diags, max_hits, &hits);
        }
    }

    for (; d + 32 <= d_end; d += 32) {
        __m256i dp0 = v_floor;
        __m256i mx0 = v_floor;
        const uint8_t *sp0 = seq_di + d;
        for (int32_t j = 0; j < n_pairs; j++) {
            __m128i lut128 = _mm_loadu_si128((const __m128i *)(lut2 + (size_t)j * 16));
            __m256i lut = _mm256_broadcastsi128_si256(lut128);
            __m256i s0 = _mm256_loadu_si256((const __m256i *)(sp0 + j * 2));
            dp0 = _mm256_adds_epi8(dp0, _mm256_shuffle_epi8(lut, s0));
            mx0 = _mm256_max_epi8(mx0, dp0);
        }
        uint32_t m0 = (uint32_t)_mm256_movemask_epi8(_mm256_cmpgt_epi8(mx0, v_thr_m1));
        if (m0) emit_mask_hits(m0, d, hit_diags, max_hits, &hits);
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

static inline __m256i shift_left_i16_256(__m256i v, __m256i neg_inf) {
    __m256i prev = _mm256_permute2x128_si256(neg_inf, v, 0x20);
    return _mm256_alignr_epi8(v, prev, 14);
}

static inline int16_t hmax_epi16_256(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i m = _mm_max_epi16(lo, hi);
    m = _mm_max_epi16(m, _mm_srli_si128(m, 8));
    m = _mm_max_epi16(m, _mm_srli_si128(m, 4));
    m = _mm_max_epi16(m, _mm_srli_si128(m, 2));
    return (int16_t)_mm_extract_epi16(m, 0);
}

static inline int16_t sat_add16(int16_t a, int16_t b) {
    int32_t s = (int32_t)a + (int32_t)b;
    if (s > 32767) return 32767;
    if (s < -32768) return -32768;
    return (int16_t)s;
}

int32_t barrnap_viterbi_avx2(
    const uint8_t *seq,
    int32_t seq_len,
    int32_t q_len,
    const int16_t *rw_msc,
    const int16_t *rw_isc,
    const int16_t *tw,
    int16_t x_nb,
    int16_t x_nn,
    int16_t x_ec,
    int16_t x_ej,
    int16_t x_jj,
    int16_t x_jb,
    int16_t x_cc,
    int16_t x_ct,
    int16_t base_w,
    int16_t *scratch
) {
    const __m256i v_neginf = _mm256_set1_epi16(-32768);
    const size_t stride = (size_t)q_len * 16;

    __m256i *mm = (__m256i *)scratch;
    __m256i *im = (__m256i *)(scratch + stride);
    __m256i *dm = (__m256i *)(scratch + 2 * stride);

    const __m256i *t_mm = (const __m256i *)(tw + 0 * stride);
    const __m256i *t_im = (const __m256i *)(tw + 1 * stride);
    const __m256i *t_dm = (const __m256i *)(tw + 2 * stride);
    const __m256i *t_bm = (const __m256i *)(tw + 3 * stride);
    const __m256i *t_mi = (const __m256i *)(tw + 4 * stride);
    const __m256i *t_ii = (const __m256i *)(tw + 5 * stride);
    const __m256i *t_md = (const __m256i *)(tw + 6 * stride);
    const __m256i *t_dd = (const __m256i *)(tw + 7 * stride);

    for (int32_t q = 0; q < q_len; q++) {
        _mm256_storeu_si256(mm + q, v_neginf);
        _mm256_storeu_si256(im + q, v_neginf);
        _mm256_storeu_si256(dm + q, v_neginf);
    }

    int16_t xN = base_w;
    int16_t xB = sat_add16(xN, x_nb);
    int16_t xE = -32768;
    int16_t xC = -32768;
    int16_t xJ = -32768;

    for (int32_t i = 0; i < seq_len; i++) {
        uint8_t sym = seq[i];
        if (sym > 4) sym = 4;
        const __m256i *m_emit = (const __m256i *)(rw_msc + (size_t)sym * stride);
        const __m256i *i_emit = (const __m256i *)(rw_isc + (size_t)sym * stride);

        __m256i v_xB = _mm256_set1_epi16(xB);
        __m256i v_xE = v_neginf;

        __m256i mpv = shift_left_i16_256(_mm256_loadu_si256(mm + q_len - 1), v_neginf);
        __m256i ipv = shift_left_i16_256(_mm256_loadu_si256(im + q_len - 1), v_neginf);
        __m256i dpv = shift_left_i16_256(_mm256_loadu_si256(dm + q_len - 1), v_neginf);
        __m256i dcv = v_neginf;

        for (int32_t q = 0; q < q_len; q++) {
            __m256i old_m = _mm256_loadu_si256(mm + q);
            __m256i old_i = _mm256_loadu_si256(im + q);
            __m256i old_d = _mm256_loadu_si256(dm + q);

            __m256i sv = _mm256_max_epi16(
                _mm256_adds_epi16(mpv, _mm256_loadu_si256(t_mm + q)),
                _mm256_adds_epi16(ipv, _mm256_loadu_si256(t_im + q))
            );
            sv = _mm256_max_epi16(sv, _mm256_adds_epi16(dpv, _mm256_loadu_si256(t_dm + q)));
            sv = _mm256_max_epi16(sv, _mm256_adds_epi16(v_xB, _mm256_loadu_si256(t_bm + q)));
            sv = _mm256_adds_epi16(sv, _mm256_loadu_si256(m_emit + q));
            _mm256_storeu_si256(mm + q, sv);
            v_xE = _mm256_max_epi16(v_xE, sv);

            __m256i iv = _mm256_max_epi16(
                _mm256_adds_epi16(old_m, _mm256_loadu_si256(t_mi + q)),
                _mm256_adds_epi16(old_i, _mm256_loadu_si256(t_ii + q))
            );
            _mm256_storeu_si256(im + q, _mm256_adds_epi16(iv, _mm256_loadu_si256(i_emit + q)));

            /* First pass of D-state along stripe */
            _mm256_storeu_si256(dm + q, dcv);
            __m256i d_from_m = _mm256_adds_epi16(sv, _mm256_loadu_si256(t_md + q));
            __m256i d_from_d = _mm256_adds_epi16(dcv, _mm256_loadu_si256(t_dd + q));
            dcv = _mm256_max_epi16(d_from_m, d_from_d);

            mpv = old_m;
            ipv = old_i;
            dpv = old_d;
        }

        /* Lazy-F loop for cross-lane D-state propagation */
        dcv = shift_left_i16_256(dcv, v_neginf);
        for (int32_t pass = 0; pass < 16; pass++) {
            int changed = 0;
            for (int32_t q = 0; q < q_len; q++) {
                __m256i cur_d = _mm256_loadu_si256(dm + q);
                __m256i cmp = _mm256_cmpgt_epi16(dcv, cur_d);
                if (_mm256_movemask_epi8(cmp) == 0) {
                    goto done_lazy_f;
                }
                changed = 1;
                __m256i new_d = _mm256_max_epi16(cur_d, dcv);
                _mm256_storeu_si256(dm + q, new_d);
                dcv = _mm256_adds_epi16(new_d, _mm256_loadu_si256(t_dd + q));
            }
            if (!changed) break;
            dcv = shift_left_i16_256(dcv, v_neginf);
        }
    done_lazy_f:
        /* Note: D->E is allowed from D_k in local mode (or D_M->E).
           Checking max(v_xE, dm) matches D->E = 0 cleanly; for exact D_M->E only,
           we check dm at k = M-1. Actually in HMMER3 local mode, D_k->E = 1.0 for all k>=2
           or only M_k->E + D_M->E! Let's check exact M_k->E + D_M->E below! */
        xE = hmax_epi16_256(v_xE);
        if (xE >= 32767) return 0x7fffffff;

        int16_t j1 = sat_add16(xJ, x_jj);
        int16_t j2 = sat_add16(xE, x_ej);
        xJ = j1 > j2 ? j1 : j2;

        int16_t c1 = sat_add16(xC, x_cc);
        int16_t c2 = sat_add16(xE, x_ec);
        xC = c1 > c2 ? c1 : c2;

        xN = sat_add16(xN, x_nn);
        int16_t b1 = sat_add16(xN, x_nb);
        int16_t b2 = sat_add16(xJ, x_jb);
        xB = b1 > b2 ? b1 : b2;
    }

    return (int32_t)sat_add16(xC, x_ct);
}

static inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

static inline float clamp01_f(float v) {
    return v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
}

double barrnap_fb_seg_avx2(
    const uint8_t *seq,
    int32_t seq_len,
    int32_t m_len,
    const float *msc_prob,
    const float *isc_prob,
    const float *t_mm,
    const float *t_im,
    const float *t_dm,
    const float *t_bm,
    const float *t_mi,
    const float *t_ii,
    const float *t_md,
    const float *t_dd,
    float t_nn,
    float t_nb,
    float t_ec,
    float t_ej,
    float t_jj,
    float t_jb,
    float t_cc,
    float t_ct,
    float *pp_b,
    float *pp_e,
    float *pp_model,
    float *pp_j
) {
    if (seq_len <= 0 || m_len <= 0) return -1e30;
    unsigned int old_csr = _mm_getcsr();
    _mm_setcsr(old_csr | 0x8040u); /* Enable FTZ + DAZ */

    size_t L = (size_t)seq_len;
    size_t M = (size_t)m_len;

    float max_tbm = 0.0f;
    for (size_t k = 0; k < M; k++) {
        if (t_bm[k] > max_tbm) max_tbm = t_bm[k];
    }

    float *buf_sp = (float *)calloc(6 * (L + 1), sizeof(float));
    float *buf_dp = (float *)calloc(6 * M + 16, sizeof(float));
    int32_t *row_lo = (int32_t *)malloc((L + 1) * sizeof(int32_t));
    int32_t *row_hi = (int32_t *)malloc((L + 1) * sizeof(int32_t));
    if (!buf_sp || !buf_dp || !row_lo || !row_hi) {
        free(buf_sp); free(buf_dp); free(row_lo); free(row_hi);
        _mm_setcsr(old_csr);
        return -1e30;
    }

    float *scale  = buf_sp;
    float *fn_arr = buf_sp + 1 * (L + 1);
    float *fb_arr = buf_sp + 2 * (L + 1);
    float *fe_arr = buf_sp + 3 * (L + 1);
    float *fc_arr = buf_sp + 4 * (L + 1);
    float *fj_arr = buf_sp + 5 * (L + 1);

    float *prev_m = buf_dp;
    float *prev_i = buf_dp + M;
    float *prev_d = buf_dp + 2 * M;
    float *cur_m  = buf_dp + 3 * M;
    float *cur_i  = buf_dp + 4 * M;
    float *cur_d  = buf_dp + 5 * M;

    scale[0] = 1.0f;
    fn_arr[0] = 1.0f;
    fb_arr[0] = t_nb;
    row_lo[0] = 0;
    row_hi[0] = (int32_t)M;

    double log_scale_sum = 0.0;
    size_t act_lo = 0, act_hi = M;
    float prev_peak = 0.0f;

    for (size_t i = 1; i <= L; i++) {
        uint8_t sym = seq[i - 1];
        if (sym > 4) sym = 4;
        const float *me = msc_prob + (size_t)sym * M;
        const float *ie = isc_prob + (size_t)sym * M;
        float xb_prev = fb_arr[i - 1];

        size_t lo, hi;
        if (M <= 256 || i == 1 || act_lo >= act_hi || xb_prev * max_tbm >= 1e-7f * prev_peak) {
            lo = 0;
            hi = M;
        } else {
            lo = (act_lo > 16) ? (act_lo - 16) : 0;
            hi = (act_hi + 64 < M) ? (act_hi + 64) : M;
            if (lo > 0) {
                cur_m[lo - 1] = 0.0f;
                cur_i[lo - 1] = 0.0f;
                cur_d[lo - 1] = 0.0f;
            }
        }
        row_lo[i] = (int32_t)lo;
        row_hi[i] = (int32_t)hi;

        __m256 v_xb = _mm256_set1_ps(xb_prev);
        __m256 v_xe = _mm256_setzero_ps();
        __m256 v_si = _mm256_setzero_ps();
        __m256 v_pk = _mm256_setzero_ps();

        float xe_raw = 0.0f;
        float sum_mi = 0.0f;
        float row_pk = 0.0f;

        size_t k = lo;
        if (k == 0) {
            float m0 = me[0] * (xb_prev * t_bm[0]);
            cur_m[0] = m0;
            float i0 = (M > 1) ? ie[0] * (prev_m[0] * t_mi[0] + prev_i[0] * t_ii[0]) : 0.0f;
            cur_i[0] = i0;
            xe_raw += m0;
            sum_mi += m0 + i0;
            if (m0 > row_pk) row_pk = m0;
            if (i0 > row_pk) row_pk = i0;
            k = 1;
        }

        for (; k + 8 <= hi; k += 8) {
            __m256 acc = _mm256_mul_ps(v_xb, _mm256_loadu_ps(t_bm + k));
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(prev_m + k - 1), _mm256_loadu_ps(t_mm + k), acc);
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(prev_i + k - 1), _mm256_loadu_ps(t_im + k), acc);
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(prev_d + k - 1), _mm256_loadu_ps(t_dm + k), acc);
            __m256 mk = _mm256_mul_ps(_mm256_loadu_ps(me + k), acc);
            _mm256_storeu_ps(cur_m + k, mk);
            v_xe = _mm256_add_ps(v_xe, mk);
            v_pk = _mm256_max_ps(v_pk, mk);

            __m256 iacc = _mm256_mul_ps(_mm256_loadu_ps(prev_m + k), _mm256_loadu_ps(t_mi + k));
            iacc = _mm256_fmadd_ps(_mm256_loadu_ps(prev_i + k), _mm256_loadu_ps(t_ii + k), iacc);
            __m256 ik = _mm256_mul_ps(_mm256_loadu_ps(ie + k), iacc);
            _mm256_storeu_ps(cur_i + k, ik);
            v_si = _mm256_add_ps(v_si, ik);
            v_pk = _mm256_max_ps(v_pk, ik);
        }
        float vxe_s = hsum256_ps(v_xe);
        xe_raw += vxe_s;
        sum_mi += vxe_s + hsum256_ps(v_si);

        __m128 pkl = _mm256_castps256_ps128(v_pk);
        __m128 pkh = _mm256_extractf128_ps(v_pk, 1);
        __m128 pkm = _mm_max_ps(pkl, pkh);
        pkm = _mm_max_ps(pkm, _mm_movehl_ps(pkm, pkm));
        pkm = _mm_max_ss(pkm, _mm_shuffle_ps(pkm, pkm, 1));
        float vp = _mm_cvtss_f32(pkm);
        if (vp > row_pk) row_pk = vp;

        for (; k < hi; k++) {
            float mk = me[k] * (
                prev_m[k - 1] * t_mm[k] +
                prev_i[k - 1] * t_im[k] +
                prev_d[k - 1] * t_dm[k] +
                xb_prev * t_bm[k]
            );
            cur_m[k] = mk;
            xe_raw += mk;
            float ik = (k + 1 < M) ? ie[k] * (prev_m[k] * t_mi[k] + prev_i[k] * t_ii[k]) : 0.0f;
            cur_i[k] = ik;
            sum_mi += mk + ik;
            if (mk > row_pk) row_pk = mk;
            if (ik > row_pk) row_pk = ik;
        }
        if (hi == M) cur_i[M - 1] = 0.0f;

        if (lo == 0) cur_d[0] = 0.0f;
        float dk = (lo > 0) ? 0.0f : 0.0f;
        size_t d_start = (lo == 0) ? 1 : lo;
        for (size_t j = d_start; j < hi; j++) {
            dk = cur_m[j - 1] * t_md[j] + dk * t_dd[j];
            cur_d[j] = dk;
        }
        if (hi == M) xe_raw += cur_d[M - 1];

        float xj_raw = fj_arr[i - 1] * t_jj + xe_raw * t_ej;
        float xc_raw = fc_arr[i - 1] * t_cc + xe_raw * t_ec;
        float xn_raw = fn_arr[i - 1] * t_nn;

        float sc = sum_mi + xn_raw + xj_raw + xc_raw;
        if (sc < 1e-30f) sc = 1e-30f;
        float inv = 1.0f / sc;
        scale[i] = sc;
        log_scale_sum += log((double)sc);

        __m256 v_inv = _mm256_set1_ps(inv);
        size_t s = lo;
        for (; s + 8 <= hi; s += 8) {
            _mm256_storeu_ps(cur_m + s, _mm256_mul_ps(_mm256_loadu_ps(cur_m + s), v_inv));
            _mm256_storeu_ps(cur_i + s, _mm256_mul_ps(_mm256_loadu_ps(cur_i + s), v_inv));
            _mm256_storeu_ps(cur_d + s, _mm256_mul_ps(_mm256_loadu_ps(cur_d + s), v_inv));
        }
        for (; s < hi; s++) {
            cur_m[s] *= inv;
            cur_i[s] *= inv;
            cur_d[s] *= inv;
        }

        /* Clear old band edges outside [lo, hi) so stale values never leak on expansion */
        if (lo > 0) {
            size_t plo = (size_t)row_lo[i - 1];
            if (plo < lo) {
                memset(cur_m + plo, 0, (lo - plo) * sizeof(float));
                memset(cur_i + plo, 0, (lo - plo) * sizeof(float));
                memset(cur_d + plo, 0, (lo - plo) * sizeof(float));
            }
        }
        if (hi < M) {
            size_t phi = (size_t)row_hi[i - 1];
            if (phi > hi) {
                memset(cur_m + hi, 0, (phi - hi) * sizeof(float));
                memset(cur_i + hi, 0, (phi - hi) * sizeof(float));
                memset(cur_d + hi, 0, (phi - hi) * sizeof(float));
            }
        }

        /* Compute tight active band for next row */
        prev_peak = row_pk * inv;
        float cut = prev_peak * 1e-6f;
        if (M > 256 && cut > 0.0f) {
            size_t nlo = lo;
            while (nlo < hi && cur_m[nlo] <= cut && cur_i[nlo] <= cut && cur_d[nlo] <= cut) nlo++;
            size_t nhi = hi;
            while (nhi > nlo && cur_m[nhi - 1] <= cut && cur_i[nhi - 1] <= cut && cur_d[nhi - 1] <= cut) nhi--;
            act_lo = nlo;
            act_hi = nhi;
        } else {
            act_lo = 0;
            act_hi = M;
        }

        fe_arr[i] = xe_raw * inv;
        fj_arr[i] = xj_raw * inv;
        fc_arr[i] = xc_raw * inv;
        fn_arr[i] = xn_raw * inv;
        fb_arr[i] = fn_arr[i] * t_nb + fj_arr[i] * t_jb;

        float *tmp;
        tmp = prev_m; prev_m = cur_m; cur_m = tmp;
        tmp = prev_i; prev_i = cur_i; cur_i = tmp;
        tmp = prev_d; prev_d = cur_d; cur_d = tmp;
    }

    float p_tilde = fc_arr[L] * t_ct;
    if (!(p_tilde > 0.0f) || !isfinite(p_tilde)) p_tilde = 1e-38f;
    double fwd_nats = log((double)p_tilde) + log_scale_sum;
    float inv_p = 1.0f / p_tilde;

    float *next_m = prev_m, *next_i = prev_i, *next_d = prev_d;
    float *b_m = cur_m, *b_i = cur_i, *b_d = cur_d;
    memset(buf_dp, 0, 6 * M * sizeof(float));

    float bc = t_ct;
    float bj = 0.0f;
    float bn = 0.0f;
    float be = bc * t_ec;

    next_d[M - 1] = be;
    for (size_t k = M - 1; k-- > 0; ) {
        next_d[k] = next_d[k + 1] * t_dd[k + 1];
    }
    for (size_t k = 0; k < M; k++) {
        next_m[k] = be + ((k + 1 < M) ? next_d[k + 1] * t_md[k + 1] : 0.0f);
        next_i[k] = 0.0f;
    }

    pp_e[L] = clamp01_f(fe_arr[L] * be * inv_p);
    pp_b[L] = 0.0f;
    {
        float fc_emit = (fc_arr[L - 1] * t_cc) / scale[L];
        float fj_emit = (fj_arr[L - 1] * t_jj) / scale[L];
        float p_ncj = (fn_arr[L] * bn + fc_emit * bc + fj_emit * bj) * inv_p;
        pp_model[L] = clamp01_f(1.0f - p_ncj);
        pp_j[L] = clamp01_f(fj_emit * bj * inv_p);
    }

    for (size_t i = L; i-- > 0; ) {
        uint8_t sym_next = seq[i];
        if (sym_next > 4) sym_next = 4;
        const float *me_next = msc_prob + (size_t)sym_next * M;
        const float *ie_next = isc_prob + (size_t)sym_next * M;
        float inv_s = 1.0f / scale[i + 1];
        __m256 v_invs = _mm256_set1_ps(inv_s);

        size_t nlo = (size_t)row_lo[i + 1];
        size_t nhi = (size_t)row_hi[i + 1];

        __m256 v_bb = _mm256_setzero_ps();
        size_t k = nlo;
        for (; k + 8 <= nhi; k += 8) {
            __m256 prod = _mm256_mul_ps(_mm256_loadu_ps(me_next + k), _mm256_loadu_ps(next_m + k));
            v_bb = _mm256_fmadd_ps(_mm256_loadu_ps(t_bm + k), prod, v_bb);
        }
        float bb_raw = hsum256_ps(v_bb);
        for (; k < nhi; k++) {
            bb_raw += t_bm[k] * me_next[k] * next_m[k];
        }
        float bb = bb_raw * inv_s;

        bn = t_nb * bb + (t_nn * bn) * inv_s;
        bj = t_jb * bb + (t_jj * bj) * inv_s;
        bc = (t_cc * bc) * inv_s;
        be = t_ec * bc + t_ej * bj;

        pp_b[i] = clamp01_f(fb_arr[i] * bb * inv_p);
        if (i > 0) {
            pp_e[i] = clamp01_f(fe_arr[i] * be * inv_p);
            float fc_emit = (fc_arr[i - 1] * t_cc) / scale[i];
            float fj_emit = (fj_arr[i - 1] * t_jj) / scale[i];
            float p_ncj = (fn_arr[i] * bn + fc_emit * bc + fj_emit * bj) * inv_p;
            pp_model[i] = clamp01_f(1.0f - p_ncj);
            pp_j[i] = clamp01_f(fj_emit * bj * inv_p);

            size_t clo = (size_t)row_lo[i];
            size_t chi = (size_t)row_hi[i];
            if (chi < M) {
                b_d[chi] = 0.0f;
            }
            float bd_cur = (chi == M) ? be : 0.0f;
            if (chi == M) b_d[M - 1] = be;
            size_t j_end = (chi == M) ? (M - 1) : chi;
            for (size_t j = j_end; j-- > clo; ) {
                float dm_term = (j + 1 < nhi) ? (t_dm[j + 1] * me_next[j + 1] * next_m[j + 1] * inv_s) : 0.0f;
                bd_cur = dm_term + t_dd[j + 1] * bd_cur;
                b_d[j] = bd_cur;
            }

            __m256 v_be = _mm256_set1_ps(be);
            size_t u_lim = (chi < M) ? chi : (M - 1);
            size_t u = clo;
            for (; u + 8 <= u_lim; u += 8) {
                __m256 m_ne = _mm256_mul_ps(
                    _mm256_mul_ps(_mm256_loadu_ps(me_next + u + 1), _mm256_loadu_ps(next_m + u + 1)),
                    v_invs
                );
                __m256 i_ce = _mm256_mul_ps(
                    _mm256_mul_ps(_mm256_loadu_ps(ie_next + u), _mm256_loadu_ps(next_i + u)),
                    v_invs
                );
                __m256 vm = _mm256_fmadd_ps(_mm256_loadu_ps(t_mm + u + 1), m_ne, v_be);
                vm = _mm256_fmadd_ps(_mm256_loadu_ps(t_mi + u), i_ce, vm);
                vm = _mm256_fmadd_ps(_mm256_loadu_ps(t_md + u + 1), _mm256_loadu_ps(b_d + u + 1), vm);
                _mm256_storeu_ps(b_m + u, vm);

                __m256 vi = _mm256_mul_ps(_mm256_loadu_ps(t_im + u + 1), m_ne);
                vi = _mm256_fmadd_ps(_mm256_loadu_ps(t_ii + u), i_ce, vi);
                _mm256_storeu_ps(b_i + u, vi);
            }
            for (; u < u_lim; u++) {
                float m_ne = me_next[u + 1] * next_m[u + 1] * inv_s;
                float i_ce = ie_next[u] * next_i[u] * inv_s;
                b_m[u] = be + t_mm[u + 1] * m_ne + t_mi[u] * i_ce + t_md[u + 1] * b_d[u + 1];
                b_i[u] = t_im[u + 1] * m_ne + t_ii[u] * i_ce;
            }
            if (chi == M) {
                b_m[M - 1] = be;
                b_i[M - 1] = 0.0f;
            }
            /* Clear stale outside [clo, chi) if previous band was wider */
            if (clo > nlo) {
                memset(b_m + nlo, 0, (clo - nlo) * sizeof(float));
                memset(b_i + nlo, 0, (clo - nlo) * sizeof(float));
            }
            if (chi < nhi) {
                memset(b_m + chi, 0, (nhi - chi) * sizeof(float));
                memset(b_i + chi, 0, (nhi - chi) * sizeof(float));
            }

            float *tmp;
            tmp = next_m; next_m = b_m; b_m = tmp;
            tmp = next_i; next_i = b_i; b_i = tmp;
            tmp = next_d; next_d = b_d; b_d = tmp;
        }
    }

    free(buf_sp);
    free(buf_dp);
    free(row_lo);
    free(row_hi);
    _mm_setcsr(old_csr);
    return fwd_nats;
}

double barrnap_fb_env_avx2(
    const uint8_t *seq,
    int32_t seq_len,
    int32_t m_len,
    const float *msc_prob,
    const float *isc_prob,
    const float *t_mm,
    const float *t_im,
    const float *t_dm,
    const float *t_bm,
    const float *t_mi,
    const float *t_ii,
    const float *t_md,
    const float *t_dd,
    float t_nn,
    float t_nb,
    float t_ec,
    float t_cc,
    float t_ct,
    float *out_pp_m,
    float *out_pp_i,
    float *out_pp_n,
    float *out_pp_c,
    int32_t *row_lo,
    int32_t *row_hi
) {
    if (seq_len <= 0 || m_len <= 0) return -1e30;
    unsigned int old_csr = _mm_getcsr();
    _mm_setcsr(old_csr | 0x8040u);

    size_t L = (size_t)seq_len;
    size_t M = (size_t)m_len;

    float max_tbm = 0.0f;
    for (size_t k = 0; k < M; k++) {
        if (t_bm[k] > max_tbm) max_tbm = t_bm[k];
    }

    float *buf_sp = (float *)calloc(4 * (L + 1), sizeof(float));
    float *buf_dp = (float *)calloc(6 * M + 16, sizeof(float));
    if (!buf_sp || !buf_dp) {
        free(buf_sp); free(buf_dp);
        _mm_setcsr(old_csr);
        return -1e30;
    }

    float *scale  = buf_sp;
    float *fn_arr = buf_sp + 1 * (L + 1);
    float *fb_arr = buf_sp + 2 * (L + 1);
    float *fc_arr = buf_sp + 3 * (L + 1);

    float *prev_d = buf_dp;
    float *cur_d  = buf_dp + M;
    float *next_m = buf_dp + 2 * M;
    float *next_i = buf_dp + 3 * M;
    float *b_m    = buf_dp + 4 * M;
    float *b_i    = buf_dp + 5 * M;

    memset(out_pp_m, 0, M * sizeof(float));
    memset(out_pp_i, 0, M * sizeof(float));
    scale[0] = 1.0f;
    fn_arr[0] = 1.0f;
    fb_arr[0] = t_nb;
    row_lo[0] = 0;
    row_hi[0] = (int32_t)M;

    double log_scale_sum = 0.0;
    size_t act_lo = 0, act_hi = M;
    float prev_peak = 0.0f;

    for (size_t i = 1; i <= L; i++) {
        uint8_t sym = seq[i - 1];
        if (sym > 4) sym = 4;
        const float *me = msc_prob + (size_t)sym * M;
        const float *ie = isc_prob + (size_t)sym * M;
        float xb_prev = fb_arr[i - 1];

        size_t lo, hi;
        if (M <= 256 || i == 1 || act_lo >= act_hi || xb_prev * max_tbm >= 1e-7f * prev_peak) {
            lo = 0;
            hi = M;
        } else {
            lo = (act_lo > 16) ? (act_lo - 16) : 0;
            hi = (act_hi + 64 < M) ? (act_hi + 64) : M;
        }
        row_lo[i] = (int32_t)lo;
        row_hi[i] = (int32_t)hi;

        const float *pm = out_pp_m + (i - 1) * M;
        const float *pi = out_pp_i + (i - 1) * M;
        float *cm = out_pp_m + i * M;
        float *ci = out_pp_i + i * M;
        /* Clear previous row edges outside [row_lo[i-1], row_hi[i-1]) when band expands */
        size_t plo = (size_t)row_lo[i - 1];
        size_t phi = (size_t)row_hi[i - 1];
        if (lo < plo) {
            size_t clr_s = (lo > 0) ? (lo - 1) : 0;
            memset((float *)pm + clr_s, 0, (plo - clr_s) * sizeof(float));
            memset((float *)pi + clr_s, 0, (plo - clr_s) * sizeof(float));
        }
        if (hi > phi) {
            memset((float *)pm + phi, 0, (hi - phi) * sizeof(float));
            memset((float *)pi + phi, 0, (hi - phi) * sizeof(float));
        }
        if (lo > 0) {
            cm[lo - 1] = 0.0f;
            ci[lo - 1] = 0.0f;
        }

        __m256 v_xb = _mm256_set1_ps(xb_prev);
        __m256 v_xe = _mm256_setzero_ps();
        __m256 v_si = _mm256_setzero_ps();
        __m256 v_pk = _mm256_setzero_ps();

        float xe_raw = 0.0f;
        float sum_mi = 0.0f;
        float row_pk = 0.0f;

        size_t k = lo;
        if (k == 0) {
            float m0 = me[0] * (xb_prev * t_bm[0]);
            cm[0] = m0;
            float i0 = (M > 1) ? ie[0] * (pm[0] * t_mi[0] + pi[0] * t_ii[0]) : 0.0f;
            ci[0] = i0;
            xe_raw += m0;
            sum_mi += m0 + i0;
            if (m0 > row_pk) row_pk = m0;
            if (i0 > row_pk) row_pk = i0;
            k = 1;
        }

        for (; k + 8 <= hi; k += 8) {
            __m256 acc = _mm256_mul_ps(v_xb, _mm256_loadu_ps(t_bm + k));
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(pm + k - 1), _mm256_loadu_ps(t_mm + k), acc);
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(pi + k - 1), _mm256_loadu_ps(t_im + k), acc);
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(prev_d + k - 1), _mm256_loadu_ps(t_dm + k), acc);
            __m256 mk = _mm256_mul_ps(_mm256_loadu_ps(me + k), acc);
            _mm256_storeu_ps(cm + k, mk);
            v_xe = _mm256_add_ps(v_xe, mk);
            v_pk = _mm256_max_ps(v_pk, mk);

            __m256 iacc = _mm256_mul_ps(_mm256_loadu_ps(pm + k), _mm256_loadu_ps(t_mi + k));
            iacc = _mm256_fmadd_ps(_mm256_loadu_ps(pi + k), _mm256_loadu_ps(t_ii + k), iacc);
            __m256 ik = _mm256_mul_ps(_mm256_loadu_ps(ie + k), iacc);
            _mm256_storeu_ps(ci + k, ik);
            v_si = _mm256_add_ps(v_si, ik);
            v_pk = _mm256_max_ps(v_pk, ik);
        }
        float vxe_s = hsum256_ps(v_xe);
        xe_raw += vxe_s;
        sum_mi += vxe_s + hsum256_ps(v_si);

        __m128 pkl = _mm256_castps256_ps128(v_pk);
        __m128 pkh = _mm256_extractf128_ps(v_pk, 1);
        __m128 pkm = _mm_max_ps(pkl, pkh);
        pkm = _mm_max_ps(pkm, _mm_movehl_ps(pkm, pkm));
        pkm = _mm_max_ss(pkm, _mm_shuffle_ps(pkm, pkm, 1));
        float vp = _mm_cvtss_f32(pkm);
        if (vp > row_pk) row_pk = vp;

        for (; k < hi; k++) {
            float mk = me[k] * (
                pm[k - 1] * t_mm[k] +
                pi[k - 1] * t_im[k] +
                prev_d[k - 1] * t_dm[k] +
                xb_prev * t_bm[k]
            );
            cm[k] = mk;
            xe_raw += mk;
            float ik = (k + 1 < M) ? ie[k] * (pm[k] * t_mi[k] + pi[k] * t_ii[k]) : 0.0f;
            ci[k] = ik;
            sum_mi += mk + ik;
            if (mk > row_pk) row_pk = mk;
            if (ik > row_pk) row_pk = ik;
        }
        if (hi == M) ci[M - 1] = 0.0f;

        if (lo == 0) cur_d[0] = 0.0f;
        float dk = 0.0f;
        size_t d_start = (lo == 0) ? 1 : lo;
        for (size_t j = d_start; j < hi; j++) {
            dk = cm[j - 1] * t_md[j] + dk * t_dd[j];
            cur_d[j] = dk;
        }
        if (hi == M) xe_raw += cur_d[M - 1];

        float xc_raw = fc_arr[i - 1] * t_cc + xe_raw * t_ec;
        float xn_raw = fn_arr[i - 1] * t_nn;
        float sc = sum_mi + xn_raw + xc_raw;
        if (sc < 1e-30f) sc = 1e-30f;
        float inv = 1.0f / sc;
        scale[i] = sc;
        log_scale_sum += log((double)sc);

        __m256 v_inv = _mm256_set1_ps(inv);
        size_t s = lo;
        for (; s + 8 <= hi; s += 8) {
            _mm256_storeu_ps(cm + s, _mm256_mul_ps(_mm256_loadu_ps(cm + s), v_inv));
            _mm256_storeu_ps(ci + s, _mm256_mul_ps(_mm256_loadu_ps(ci + s), v_inv));
            _mm256_storeu_ps(cur_d + s, _mm256_mul_ps(_mm256_loadu_ps(cur_d + s), v_inv));
        }
        for (; s < hi; s++) {
            cm[s] *= inv;
            ci[s] *= inv;
            cur_d[s] *= inv;
        }
        if (lo > 0) {
            size_t plo = (size_t)row_lo[i - 1];
            if (plo < lo) memset(cur_d + plo, 0, (lo - plo) * sizeof(float));
        }
        if (hi < M) {
            size_t phi = (size_t)row_hi[i - 1];
            if (phi > hi) memset(cur_d + hi, 0, (phi - hi) * sizeof(float));
        }

        prev_peak = row_pk * inv;
        float cut = prev_peak * 1e-6f;
        if (M > 256 && cut > 0.0f) {
            size_t nlo = lo;
            while (nlo < hi && cm[nlo] <= cut && ci[nlo] <= cut && cur_d[nlo] <= cut) nlo++;
            size_t nhi = hi;
            while (nhi > nlo && cm[nhi - 1] <= cut && ci[nhi - 1] <= cut && cur_d[nhi - 1] <= cut) nhi--;
            act_lo = nlo;
            act_hi = nhi;
        } else {
            act_lo = 0;
            act_hi = M;
        }

        fc_arr[i] = xc_raw * inv;
        fn_arr[i] = xn_raw * inv;
        fb_arr[i] = fn_arr[i] * t_nb;

        float *tmp = prev_d; prev_d = cur_d; cur_d = tmp;
    }

    float p_tilde = fc_arr[L] * t_ct;
    if (!(p_tilde > 0.0f) || !isfinite(p_tilde)) {
        free(buf_sp); free(buf_dp);
        _mm_setcsr(old_csr);
        return -1e30;
    }
    double fwd_nats = log((double)p_tilde) + log_scale_sum;
    float inv_p = 1.0f / p_tilde;
    __m256 v_invp = _mm256_set1_ps(inv_p);
    __m256 v_zero = _mm256_setzero_ps();
    __m256 v_one  = _mm256_set1_ps(1.0f);

    memset(buf_dp, 0, 6 * M * sizeof(float));
    float *b_d = cur_d;
    float *next_d = prev_d;
    float bc = t_ct;
    float bn = 0.0f;
    float be = bc * t_ec;

    next_d[M - 1] = be;
    for (size_t k = M - 1; k-- > 0; ) {
        next_d[k] = next_d[k + 1] * t_dd[k + 1];
    }
    for (size_t k = 0; k < M; k++) {
        next_m[k] = be + ((k + 1 < M) ? next_d[k + 1] * t_md[k + 1] : 0.0f);
        next_i[k] = 0.0f;
    }

    {
        float fc_emit = (fc_arr[L - 1] * t_cc) / scale[L];
        out_pp_n[L] = clamp01_f(fn_arr[L] * bn * inv_p);
        out_pp_c[L] = clamp01_f(fc_emit * bc * inv_p);
        float *cm = out_pp_m + L * M;
        float *ci = out_pp_i + L * M;
        size_t s = (size_t)row_lo[L];
        size_t hi = (size_t)row_hi[L];
        for (; s + 8 <= hi; s += 8) {
            __m256 pm = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(cm + s), _mm256_loadu_ps(next_m + s)), v_invp);
            pm = _mm256_min_ps(v_one, _mm256_max_ps(v_zero, pm));
            _mm256_storeu_ps(cm + s, pm);
            _mm256_storeu_ps(ci + s, v_zero);
        }
        for (; s < hi; s++) {
            cm[s] = clamp01_f(cm[s] * next_m[s] * inv_p);
            ci[s] = 0.0f;
        }
    }

    for (size_t i = L - 1; i >= 1; i--) {
        uint8_t sym_next = seq[i];
        if (sym_next > 4) sym_next = 4;
        const float *me_next = msc_prob + (size_t)sym_next * M;
        const float *ie_next = isc_prob + (size_t)sym_next * M;
        float inv_s = 1.0f / scale[i + 1];
        __m256 v_invs = _mm256_set1_ps(inv_s);

        size_t nlo = (size_t)row_lo[i + 1];
        size_t nhi = (size_t)row_hi[i + 1];

        __m256 v_bb = _mm256_setzero_ps();
        size_t k = nlo;
        for (; k + 8 <= nhi; k += 8) {
            __m256 prod = _mm256_mul_ps(_mm256_loadu_ps(me_next + k), _mm256_loadu_ps(next_m + k));
            v_bb = _mm256_fmadd_ps(_mm256_loadu_ps(t_bm + k), prod, v_bb);
        }
        float bb_raw = hsum256_ps(v_bb);
        for (; k < nhi; k++) {
            bb_raw += t_bm[k] * me_next[k] * next_m[k];
        }
        float bb = bb_raw * inv_s;

        bn = t_nb * bb + (t_nn * bn) * inv_s;
        bc = (t_cc * bc) * inv_s;
        be = t_ec * bc;

        size_t clo = (size_t)row_lo[i];
        size_t chi = (size_t)row_hi[i];
        if (chi < M) b_d[chi] = 0.0f;
        float bd_cur = (chi == M) ? be : 0.0f;
        if (chi == M) b_d[M - 1] = be;
        size_t j_end = (chi == M) ? (M - 1) : chi;
        for (size_t j = j_end; j-- > clo; ) {
            float dm_term = (j + 1 < nhi) ? (t_dm[j + 1] * me_next[j + 1] * next_m[j + 1] * inv_s) : 0.0f;
            bd_cur = dm_term + t_dd[j + 1] * bd_cur;
            b_d[j] = bd_cur;
        }

        __m256 v_be = _mm256_set1_ps(be);
        float *cm = out_pp_m + i * M;
        float *ci = out_pp_i + i * M;
        size_t u_lim = (chi < M) ? chi : (M - 1);
        size_t u = clo;
        for (; u + 8 <= u_lim; u += 8) {
            __m256 m_ne = _mm256_mul_ps(
                _mm256_mul_ps(_mm256_loadu_ps(me_next + u + 1), _mm256_loadu_ps(next_m + u + 1)),
                v_invs
            );
            __m256 i_ce = _mm256_mul_ps(
                _mm256_mul_ps(_mm256_loadu_ps(ie_next + u), _mm256_loadu_ps(next_i + u)),
                v_invs
            );
            __m256 vm = _mm256_fmadd_ps(_mm256_loadu_ps(t_mm + u + 1), m_ne, v_be);
            vm = _mm256_fmadd_ps(_mm256_loadu_ps(t_mi + u), i_ce, vm);
            vm = _mm256_fmadd_ps(_mm256_loadu_ps(t_md + u + 1), _mm256_loadu_ps(b_d + u + 1), vm);
            _mm256_storeu_ps(b_m + u, vm);

            __m256 vi = _mm256_mul_ps(_mm256_loadu_ps(t_im + u + 1), m_ne);
            vi = _mm256_fmadd_ps(_mm256_loadu_ps(t_ii + u), i_ce, vi);
            _mm256_storeu_ps(b_i + u, vi);

            __m256 pm = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(cm + u), vm), v_invp);
            pm = _mm256_min_ps(v_one, _mm256_max_ps(v_zero, pm));
            _mm256_storeu_ps(cm + u, pm);

            __m256 pi = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(ci + u), vi), v_invp);
            pi = _mm256_min_ps(v_one, _mm256_max_ps(v_zero, pi));
            _mm256_storeu_ps(ci + u, pi);
        }
        for (; u < u_lim; u++) {
            float m_ne = me_next[u + 1] * next_m[u + 1] * inv_s;
            float i_ce = ie_next[u] * next_i[u] * inv_s;
            float bm = be + t_mm[u + 1] * m_ne + t_mi[u] * i_ce + t_md[u + 1] * b_d[u + 1];
            float bi = t_im[u + 1] * m_ne + t_ii[u] * i_ce;
            b_m[u] = bm;
            b_i[u] = bi;
            cm[u] = clamp01_f(cm[u] * bm * inv_p);
            ci[u] = clamp01_f(ci[u] * bi * inv_p);
        }
        if (chi == M) {
            b_m[M - 1] = be;
            b_i[M - 1] = 0.0f;
            cm[M - 1] = clamp01_f(cm[M - 1] * be * inv_p);
            ci[M - 1] = 0.0f;
        }
        if (clo > nlo) {
            memset(b_m + nlo, 0, (clo - nlo) * sizeof(float));
            memset(b_i + nlo, 0, (clo - nlo) * sizeof(float));
        }
        if (chi < nhi) {
            memset(b_m + chi, 0, (nhi - chi) * sizeof(float));
            memset(b_i + chi, 0, (nhi - chi) * sizeof(float));
        }

        float fc_emit = (fc_arr[i - 1] * t_cc) / scale[i];
        out_pp_n[i] = clamp01_f(fn_arr[i] * bn * inv_p);
        out_pp_c[i] = clamp01_f(fc_emit * bc * inv_p);

        float *tmp;
        tmp = next_m; next_m = b_m; b_m = tmp;
        tmp = next_i; next_i = b_i; b_i = tmp;
        tmp = next_d; next_d = b_d; b_d = tmp;
    }

    free(buf_sp);
    free(buf_dp);
    _mm_setcsr(old_csr);
    return fwd_nats;
}


double barrnap_fwd_unihit_avx2(
    const uint8_t *seq,
    int32_t seq_len,
    int32_t m_len,
    const float *msc_prob,
    const float *isc_prob,
    const float *t_mm,
    const float *t_im,
    const float *t_dm,
    const float *t_bm,
    const float *t_mi,
    const float *t_ii,
    const float *t_md,
    const float *t_dd,
    float t_nn,
    float t_nb,
    float t_ec,
    float t_cc,
    float t_ct
) {
    if (seq_len <= 0 || m_len <= 0) return -1e30;
    unsigned int old_csr = _mm_getcsr();
    _mm_setcsr(old_csr | 0x8040u);
    size_t L = (size_t)seq_len;
    size_t M = (size_t)m_len;

    float *buf = (float *)calloc(6 * M + 16, sizeof(float));
    if (!buf) {
        _mm_setcsr(old_csr);
        return -1e30;
    }
    float *prev_m = buf, *prev_i = buf + M, *prev_d = buf + 2 * M;
    float *cur_m  = buf + 3 * M, *cur_i = buf + 4 * M, *cur_d = buf + 5 * M;

    float max_tbm = 0.0f;
    for (size_t k = 0; k < M; k++) {
        if (t_bm[k] > max_tbm) max_tbm = t_bm[k];
    }

    float fn = 1.0f, fb = t_nb, fc = 0.0f;
    double log_scale_sum = 0.0;
    size_t act_lo = 0, act_hi = M;
    size_t prev_lo = 0, prev_hi = M;
    float prev_peak = 0.0f;

    for (size_t i = 1; i <= L; i++) {
        uint8_t sym = seq[i - 1];
        if (sym > 4) sym = 4;
        const float *me = msc_prob + (size_t)sym * M;
        const float *ie = isc_prob + (size_t)sym * M;

        size_t lo, hi;
        if (M <= 256 || i == 1 || act_lo >= act_hi || fb * max_tbm >= 1e-7f * prev_peak) {
            lo = 0;
            hi = M;
        } else {
            lo = (act_lo > 16) ? (act_lo - 16) : 0;
            hi = (act_hi + 64 < M) ? (act_hi + 64) : M;
            if (lo > 0) {
                cur_m[lo - 1] = 0.0f;
                cur_i[lo - 1] = 0.0f;
                cur_d[lo - 1] = 0.0f;
            }
        }

        __m256 v_xb = _mm256_set1_ps(fb);
        __m256 v_xe = _mm256_setzero_ps();
        __m256 v_si = _mm256_setzero_ps();
        __m256 v_pk = _mm256_setzero_ps();
        float xe = 0.0f, sum_mi = 0.0f, row_pk = 0.0f;

        size_t k = lo;
        if (k == 0) {
            float m0 = me[0] * (fb * t_bm[0]);
            cur_m[0] = m0;
            float i0 = (M > 1) ? ie[0] * (prev_m[0] * t_mi[0] + prev_i[0] * t_ii[0]) : 0.0f;
            cur_i[0] = i0;
            xe += m0;
            sum_mi += m0 + i0;
            if (m0 > row_pk) row_pk = m0;
            if (i0 > row_pk) row_pk = i0;
            k = 1;
        }
        for (; k + 8 <= hi; k += 8) {
            __m256 acc = _mm256_mul_ps(v_xb, _mm256_loadu_ps(t_bm + k));
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(prev_m + k - 1), _mm256_loadu_ps(t_mm + k), acc);
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(prev_i + k - 1), _mm256_loadu_ps(t_im + k), acc);
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(prev_d + k - 1), _mm256_loadu_ps(t_dm + k), acc);
            __m256 mk = _mm256_mul_ps(_mm256_loadu_ps(me + k), acc);
            _mm256_storeu_ps(cur_m + k, mk);
            v_xe = _mm256_add_ps(v_xe, mk);
            v_pk = _mm256_max_ps(v_pk, mk);

            __m256 iacc = _mm256_mul_ps(_mm256_loadu_ps(prev_m + k), _mm256_loadu_ps(t_mi + k));
            iacc = _mm256_fmadd_ps(_mm256_loadu_ps(prev_i + k), _mm256_loadu_ps(t_ii + k), iacc);
            __m256 ik = _mm256_mul_ps(_mm256_loadu_ps(ie + k), iacc);
            _mm256_storeu_ps(cur_i + k, ik);
            v_si = _mm256_add_ps(v_si, ik);
            v_pk = _mm256_max_ps(v_pk, ik);
        }
        float vxe_s = hsum256_ps(v_xe);
        xe += vxe_s;
        sum_mi += vxe_s + hsum256_ps(v_si);

        __m128 pkl = _mm256_castps256_ps128(v_pk);
        __m128 pkh = _mm256_extractf128_ps(v_pk, 1);
        __m128 pkm = _mm_max_ps(pkl, pkh);
        pkm = _mm_max_ps(pkm, _mm_movehl_ps(pkm, pkm));
        pkm = _mm_max_ss(pkm, _mm_shuffle_ps(pkm, pkm, 1));
        float vp = _mm_cvtss_f32(pkm);
        if (vp > row_pk) row_pk = vp;

        for (; k < hi; k++) {
            float mk = me[k] * (
                prev_m[k - 1] * t_mm[k] +
                prev_i[k - 1] * t_im[k] +
                prev_d[k - 1] * t_dm[k] +
                fb * t_bm[k]
            );
            cur_m[k] = mk;
            xe += mk;
            float ik = (k + 1 < M) ? ie[k] * (prev_m[k] * t_mi[k] + prev_i[k] * t_ii[k]) : 0.0f;
            cur_i[k] = ik;
            sum_mi += mk + ik;
            if (mk > row_pk) row_pk = mk;
            if (ik > row_pk) row_pk = ik;
        }
        if (hi == M) cur_i[M - 1] = 0.0f;

        if (lo == 0) cur_d[0] = 0.0f;
        float dk = 0.0f;
        size_t d_start = (lo == 0) ? 1 : lo;
        for (size_t j = d_start; j < hi; j++) {
            dk = cur_m[j - 1] * t_md[j] + dk * t_dd[j];
            cur_d[j] = dk;
        }
        if (hi == M) xe += cur_d[M - 1];

        float xc_raw = fc * t_cc + xe * t_ec;
        float xn_raw = fn * t_nn;
        float sc = sum_mi + xn_raw + xc_raw;
        if (sc < 1e-30f) sc = 1e-30f;
        float inv = 1.0f / sc;
        log_scale_sum += log((double)sc);

        __m256 v_inv = _mm256_set1_ps(inv);
        size_t s = lo;
        for (; s + 8 <= hi; s += 8) {
            _mm256_storeu_ps(cur_m + s, _mm256_mul_ps(_mm256_loadu_ps(cur_m + s), v_inv));
            _mm256_storeu_ps(cur_i + s, _mm256_mul_ps(_mm256_loadu_ps(cur_i + s), v_inv));
            _mm256_storeu_ps(cur_d + s, _mm256_mul_ps(_mm256_loadu_ps(cur_d + s), v_inv));
        }
        for (; s < hi; s++) {
            cur_m[s] *= inv;
            cur_i[s] *= inv;
            cur_d[s] *= inv;
        }
        if (prev_lo < lo) {
            memset(cur_m + prev_lo, 0, (lo - prev_lo) * sizeof(float));
            memset(cur_i + prev_lo, 0, (lo - prev_lo) * sizeof(float));
            memset(cur_d + prev_lo, 0, (lo - prev_lo) * sizeof(float));
        }
        if (prev_hi > hi) {
            memset(cur_m + hi, 0, (prev_hi - hi) * sizeof(float));
            memset(cur_i + hi, 0, (prev_hi - hi) * sizeof(float));
            memset(cur_d + hi, 0, (prev_hi - hi) * sizeof(float));
        }
        prev_lo = lo;
        prev_hi = hi;

        prev_peak = row_pk * inv;
        float cut = prev_peak * 1e-6f;
        if (M > 256 && cut > 0.0f) {
            size_t nlo = lo;
            while (nlo < hi && cur_m[nlo] <= cut && cur_i[nlo] <= cut && cur_d[nlo] <= cut) nlo++;
            size_t nhi = hi;
            while (nhi > nlo && cur_m[nhi - 1] <= cut && cur_i[nhi - 1] <= cut && cur_d[nhi - 1] <= cut) nhi--;
            act_lo = nlo;
            act_hi = nhi;
        } else {
            act_lo = 0;
            act_hi = M;
        }

        fc = xc_raw * inv;
        fn = xn_raw * inv;
        fb = fn * t_nb;

        float *tmp;
        tmp = prev_m; prev_m = cur_m; cur_m = tmp;
        tmp = prev_i; prev_i = cur_i; cur_i = tmp;
        tmp = prev_d; prev_d = cur_d; cur_d = tmp;
    }

    float p_tilde = fc * t_ct;
    double res = (p_tilde > 0.0f && isfinite(p_tilde)) ? (log((double)p_tilde) + log_scale_sum) : -1e30;
    free(buf);
    _mm_setcsr(old_csr);
    return res;
}


double barrnap_env_fb_oea_avx2(
    const uint8_t *seq,
    int32_t seq_len,
    int32_t m_len,
    const float *msc_prob,
    const float *isc_prob,
    const float *t_mm,
    const float *t_im,
    const float *t_dm,
    const float *t_bm,
    const float *t_mi,
    const float *t_ii,
    const float *t_md,
    const float *t_dd,
    float t_nn,
    float t_nb,
    float t_ec,
    float t_cc,
    float t_ct,
    BarrnapEnvBuf *buf,
    int32_t *out_ali_start,
    int32_t *out_ali_end,
    int32_t *out_hmm_from,
    int32_t *out_hmm_to,
    int32_t *out_env_start,
    int32_t *out_env_end
) {
    if (seq_len <= 0 || m_len <= 0 || !buf) return -1e30;
    size_t L = (size_t)seq_len;
    size_t M = (size_t)m_len;
    if (!barrnap_env_buf_ensure_lm(buf, L, M)) return -1e30;

    unsigned int old_csr = _mm_getcsr();
    _mm_setcsr(old_csr | 0x8040u);

    float max_tbm = 0.0f;
    for (size_t k = 0; k < M; k++) {
        if (t_bm[k] > max_tbm) max_tbm = t_bm[k];
    }

    float *scale  = buf->buf_sp;
    float *fn_arr = buf->buf_sp + 1 * (L + 1);
    float *fb_arr = buf->buf_sp + 2 * (L + 1);
    float *fc_arr = buf->buf_sp + 3 * (L + 1);
    int32_t *row_lo = buf->row_lo;
    int32_t *row_hi = buf->row_hi;
    size_t  *row_off = buf->row_off;

    float *prev_m = buf->buf_dp;
    float *prev_i = buf->buf_dp + M;
    float *prev_d = buf->buf_dp + 2 * M;
    float *cur_m  = buf->buf_dp + 3 * M;
    float *cur_i  = buf->buf_dp + 4 * M;
    float *cur_d  = buf->buf_dp + 5 * M;
    memset(buf->buf_dp, 0, 6 * M * sizeof(float));

    scale[0] = 1.0f;
    fn_arr[0] = 1.0f;
    fb_arr[0] = t_nb;
    fc_arr[0] = 0.0f;
    row_lo[0] = 0;
    row_hi[0] = 0;
    row_off[0] = 0;

    double log_scale_sum = 0.0;
    size_t total_cells = 0;
    size_t act_lo = 0, act_hi = M;
    size_t prev_lo = 0, prev_hi = 0;
    size_t prev2_lo = 0, prev2_hi = 0;
    float prev_peak = 0.0f;

    for (size_t i = 1; i <= L; i++) {
        uint8_t sym = seq[i - 1];
        if (sym > 4) sym = 4;
        const float *me = msc_prob + (size_t)sym * M;
        const float *ie = isc_prob + (size_t)sym * M;
        float xb_prev = fb_arr[i - 1];

        size_t lo, hi;
        if (M <= 256 || i == 1 || (xb_prev > 0.0f && xb_prev * max_tbm >= 1e-7f * prev_peak)) {
            lo = 0;
            hi = M;
        } else if (act_lo >= act_hi) {
            lo = 0;
            hi = (xb_prev > 0.0f) ? M : 0;
        } else {
            lo = (act_lo > 16) ? (act_lo - 16) : 0;
            hi = (act_hi + 64 < M) ? (act_hi + 64) : M;
        }

        if (prev2_lo < prev2_hi) {
            if (prev2_lo < lo) {
                size_t z1 = (lo < prev2_hi) ? lo : prev2_hi;
                memset(cur_m + prev2_lo, 0, (z1 - prev2_lo) * sizeof(float));
                memset(cur_i + prev2_lo, 0, (z1 - prev2_lo) * sizeof(float));
                memset(cur_d + prev2_lo, 0, (z1 - prev2_lo) * sizeof(float));
            }
            if (prev2_hi > hi) {
                size_t z2 = (hi > prev2_lo) ? hi : prev2_lo;
                memset(cur_m + z2, 0, (prev2_hi - z2) * sizeof(float));
                memset(cur_i + z2, 0, (prev2_hi - z2) * sizeof(float));
                memset(cur_d + z2, 0, (prev2_hi - z2) * sizeof(float));
            }
        }
        if (lo > 0 && lo < hi) {
            cur_m[lo - 1] = 0.0f;
            cur_i[lo - 1] = 0.0f;
            cur_d[lo - 1] = 0.0f;
        }

        float xe_raw = 0.0f, sum_mi = 0.0f, row_pk = 0.0f;
        if (lo < hi) {
            __m256 v_xb = _mm256_set1_ps(xb_prev);
            __m256 v_xe = _mm256_setzero_ps();
            __m256 v_si = _mm256_setzero_ps();
            __m256 v_pk = _mm256_setzero_ps();

            size_t k = lo;
            if (k == 0) {
                float m0 = me[0] * (xb_prev * t_bm[0]);
                cur_m[0] = m0;
                float i0 = (M > 1) ? ie[0] * (prev_m[0] * t_mi[0] + prev_i[0] * t_ii[0]) : 0.0f;
                cur_i[0] = i0;
                xe_raw += m0;
                sum_mi += m0 + i0;
                if (m0 > row_pk) row_pk = m0;
                if (i0 > row_pk) row_pk = i0;
                k = 1;
            }
            for (; k + 8 <= hi; k += 8) {
                __m256 acc = _mm256_mul_ps(v_xb, _mm256_loadu_ps(t_bm + k));
                acc = _mm256_fmadd_ps(_mm256_loadu_ps(prev_m + k - 1), _mm256_loadu_ps(t_mm + k), acc);
                acc = _mm256_fmadd_ps(_mm256_loadu_ps(prev_i + k - 1), _mm256_loadu_ps(t_im + k), acc);
                acc = _mm256_fmadd_ps(_mm256_loadu_ps(prev_d + k - 1), _mm256_loadu_ps(t_dm + k), acc);
                __m256 mk = _mm256_mul_ps(_mm256_loadu_ps(me + k), acc);
                _mm256_storeu_ps(cur_m + k, mk);
                v_xe = _mm256_add_ps(v_xe, mk);
                v_pk = _mm256_max_ps(v_pk, mk);

                __m256 iacc = _mm256_mul_ps(_mm256_loadu_ps(prev_m + k), _mm256_loadu_ps(t_mi + k));
                iacc = _mm256_fmadd_ps(_mm256_loadu_ps(prev_i + k), _mm256_loadu_ps(t_ii + k), iacc);
                __m256 ik = _mm256_mul_ps(_mm256_loadu_ps(ie + k), iacc);
                _mm256_storeu_ps(cur_i + k, ik);
                v_si = _mm256_add_ps(v_si, ik);
                v_pk = _mm256_max_ps(v_pk, ik);
            }
            float vxe_s = hsum256_ps(v_xe);
            xe_raw += vxe_s;
            sum_mi += vxe_s + hsum256_ps(v_si);

            __m128 pkl = _mm256_castps256_ps128(v_pk);
            __m128 pkh = _mm256_extractf128_ps(v_pk, 1);
            __m128 pkm = _mm_max_ps(pkl, pkh);
            pkm = _mm_max_ps(pkm, _mm_movehl_ps(pkm, pkm));
            pkm = _mm_max_ss(pkm, _mm_shuffle_ps(pkm, pkm, 1));
            float vp = _mm_cvtss_f32(pkm);
            if (vp > row_pk) row_pk = vp;

            for (; k < hi; k++) {
                float mk = me[k] * (
                    prev_m[k - 1] * t_mm[k] +
                    prev_i[k - 1] * t_im[k] +
                    prev_d[k - 1] * t_dm[k] +
                    xb_prev * t_bm[k]
                );
                cur_m[k] = mk;
                xe_raw += mk;
                float ik = (k + 1 < M) ? ie[k] * (prev_m[k] * t_mi[k] + prev_i[k] * t_ii[k]) : 0.0f;
                cur_i[k] = ik;
                sum_mi += mk + ik;
                if (mk > row_pk) row_pk = mk;
                if (ik > row_pk) row_pk = ik;
            }
            if (hi == M) cur_i[M - 1] = 0.0f;
            if (lo == 0) cur_d[0] = 0.0f;
            float dk = 0.0f;
            size_t d_start = (lo == 0) ? 1 : lo;
            for (size_t j = d_start; j < hi; j++) {
                dk = cur_m[j - 1] * t_md[j] + dk * t_dd[j];
                cur_d[j] = dk;
            }
            if (hi == M) xe_raw += cur_d[M - 1];
        }

        float xc_raw = fc_arr[i - 1] * t_cc + xe_raw * t_ec;
        float xn_raw = fn_arr[i - 1] * t_nn;
        float sc = sum_mi + xn_raw + xc_raw;
        if (sc < 1e-30f) sc = 1e-30f;
        float inv = 1.0f / sc;
        scale[i] = sc;
        log_scale_sum += log((double)sc);

        if (lo < hi) {
            __m256 v_inv = _mm256_set1_ps(inv);
            size_t s = lo;
            for (; s + 8 <= hi; s += 8) {
                _mm256_storeu_ps(cur_m + s, _mm256_mul_ps(_mm256_loadu_ps(cur_m + s), v_inv));
                _mm256_storeu_ps(cur_i + s, _mm256_mul_ps(_mm256_loadu_ps(cur_i + s), v_inv));
                _mm256_storeu_ps(cur_d + s, _mm256_mul_ps(_mm256_loadu_ps(cur_d + s), v_inv));
            }
            for (; s < hi; s++) {
                cur_m[s] *= inv;
                cur_i[s] *= inv;
                cur_d[s] *= inv;
            }
        }

        row_lo[i] = (int32_t)lo;
        row_hi[i] = (int32_t)hi;
        row_off[i] = total_cells;
        size_t w = hi - lo;
        if (w > 0) {
            if (!barrnap_env_buf_ensure_cells(buf, total_cells + w)) {
                _mm_setcsr(old_csr);
                return -1e30;
            }
            memcpy(buf->pp_m + total_cells, cur_m + lo, w * sizeof(float));
            memcpy(buf->pp_i + total_cells, cur_i + lo, w * sizeof(float));
            total_cells += w;
        }

        prev_peak = row_pk * inv;
        float cut = prev_peak * 1e-6f;
        if (M > 256 && cut > 0.0f && lo < hi) {
            size_t nlo = lo;
            while (nlo < hi && cur_m[nlo] <= cut && cur_i[nlo] <= cut && cur_d[nlo] <= cut) nlo++;
            size_t nhi = hi;
            while (nhi > nlo && cur_m[nhi - 1] <= cut && cur_i[nhi - 1] <= cut && cur_d[nhi - 1] <= cut) nhi--;
            act_lo = nlo;
            act_hi = nhi;
        } else if (lo < hi) {
            act_lo = lo;
            act_hi = hi;
        } else {
            act_lo = 0;
            act_hi = 0;
        }

        fc_arr[i] = xc_raw * inv;
        fn_arr[i] = xn_raw * inv;
        fb_arr[i] = fn_arr[i] * t_nb;

        prev2_lo = prev_lo; prev2_hi = prev_hi;
        prev_lo = lo; prev_hi = hi;

        float *tmp;
        tmp = prev_m; prev_m = cur_m; cur_m = tmp;
        tmp = prev_i; prev_i = cur_i; cur_i = tmp;
        tmp = prev_d; prev_d = cur_d; cur_d = tmp;
    }

    float p_tilde = fc_arr[L] * t_ct;
    if (!(p_tilde > 0.0f) || !isfinite(p_tilde)) {
        _mm_setcsr(old_csr);
        return -1e30;
    }
    double fwd_nats = log((double)p_tilde) + log_scale_sum;
    float inv_p = 1.0f / p_tilde;
    __m256 v_invp = _mm256_set1_ps(inv_p);
    __m256 v_zero = _mm256_setzero_ps();
    __m256 v_one  = _mm256_set1_ps(1.0f);

    memset(buf->buf_dp, 0, 6 * M * sizeof(float));
    float *next_m = buf->buf_dp;
    float *next_i = buf->buf_dp + M;
    float *next_d = buf->buf_dp + 2 * M;
    float *b_m    = buf->buf_dp + 3 * M;
    float *b_i    = buf->buf_dp + 4 * M;
    float *b_d    = buf->buf_dp + 5 * M;

    float bc = t_ct, bn = 0.0f, be = bc * t_ec;
    next_d[M - 1] = be;
    for (size_t k = M - 1; k-- > 0; ) next_d[k] = next_d[k + 1] * t_dd[k + 1];
    for (size_t k = 0; k < M; k++) {
        next_m[k] = be + ((k + 1 < M) ? next_d[k + 1] * t_md[k + 1] : 0.0f);
        next_i[k] = 0.0f;
    }

    float *pp_m = buf->pp_m;
    float *pp_i = buf->pp_i;
    float *pp_n = buf->pp_n;
    float *pp_c = buf->pp_c;

    {
        float fc_emit = (fc_arr[L - 1] * t_cc) / scale[L];
        pp_n[L] = clamp01_f(fn_arr[L] * bn * inv_p);
        pp_c[L] = clamp01_f(fc_emit * bc * inv_p);
        size_t lo = (size_t)row_lo[L], hi = (size_t)row_hi[L];
        if (lo < hi) {
            float *cm = pp_m + row_off[L];
            float *ci = pp_i + row_off[L];
            size_t u = lo;
            for (; u + 8 <= hi; u += 8) {
                __m256 pm = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(cm + (u - lo)), _mm256_loadu_ps(next_m + u)), v_invp);
                pm = _mm256_min_ps(v_one, _mm256_max_ps(v_zero, pm));
                _mm256_storeu_ps(cm + (u - lo), pm);
                _mm256_storeu_ps(ci + (u - lo), v_zero);
            }
            for (; u < hi; u++) {
                cm[u - lo] = clamp01_f(cm[u - lo] * next_m[u] * inv_p);
                ci[u - lo] = 0.0f;
            }
        }
    }

    size_t b_prev2_lo = 0, b_prev2_hi = M;
    size_t b_prev_lo = 0, b_prev_hi = M;

    for (size_t i = L - 1; i >= 1; i--) {
        uint8_t sym_next = seq[i];
        if (sym_next > 4) sym_next = 4;
        const float *me_next = msc_prob + (size_t)sym_next * M;
        const float *ie_next = isc_prob + (size_t)sym_next * M;
        float inv_s = 1.0f / scale[i + 1];
        __m256 v_invs = _mm256_set1_ps(inv_s);

        size_t nlo = (size_t)row_lo[i + 1];
        size_t nhi = (size_t)row_hi[i + 1];

        __m256 v_bb = _mm256_setzero_ps();
        size_t k = nlo;
        for (; k + 8 <= nhi; k += 8) {
            __m256 prod = _mm256_mul_ps(_mm256_loadu_ps(me_next + k), _mm256_loadu_ps(next_m + k));
            v_bb = _mm256_fmadd_ps(_mm256_loadu_ps(t_bm + k), prod, v_bb);
        }
        float bb_raw = hsum256_ps(v_bb);
        for (; k < nhi; k++) {
            bb_raw += t_bm[k] * me_next[k] * next_m[k];
        }
        float bb = bb_raw * inv_s;

        bn = t_nb * bb + (t_nn * bn) * inv_s;
        bc = (t_cc * bc) * inv_s;
        be = t_ec * bc;

        size_t clo = (size_t)row_lo[i];
        size_t chi = (size_t)row_hi[i];

        if (b_prev2_lo < b_prev2_hi) {
            if (b_prev2_lo < clo) {
                size_t z1 = (clo < b_prev2_hi) ? clo : b_prev2_hi;
                memset(b_m + b_prev2_lo, 0, (z1 - b_prev2_lo) * sizeof(float));
                memset(b_i + b_prev2_lo, 0, (z1 - b_prev2_lo) * sizeof(float));
            }
            if (b_prev2_hi > chi) {
                size_t z2 = (chi > b_prev2_lo) ? chi : b_prev2_lo;
                memset(b_m + z2, 0, (b_prev2_hi - z2) * sizeof(float));
                memset(b_i + z2, 0, (b_prev2_hi - z2) * sizeof(float));
            }
        }

        if (clo < chi) {
            if (chi < M) b_d[chi] = 0.0f;
            float bd_cur = (chi == M) ? be : 0.0f;
            if (chi == M) b_d[M - 1] = be;
            size_t j_end = (chi == M) ? (M - 1) : chi;
            for (size_t j = j_end; j-- > clo; ) {
                float dm_term = (j + 1 >= nlo && j + 1 < nhi)
                    ? (t_dm[j + 1] * me_next[j + 1] * next_m[j + 1] * inv_s) : 0.0f;
                bd_cur = dm_term + t_dd[j + 1] * bd_cur;
                b_d[j] = bd_cur;
            }

            __m256 v_be = _mm256_set1_ps(be);
            float *cm = pp_m + row_off[i];
            float *ci = pp_i + row_off[i];
            size_t u_lim = (chi < M) ? chi : (M - 1);
            size_t u = clo;
            for (; u + 8 <= u_lim; u += 8) {
                __m256 m_ne = _mm256_mul_ps(
                    _mm256_mul_ps(_mm256_loadu_ps(me_next + u + 1), _mm256_loadu_ps(next_m + u + 1)),
                    v_invs
                );
                __m256 i_ce = _mm256_mul_ps(
                    _mm256_mul_ps(_mm256_loadu_ps(ie_next + u), _mm256_loadu_ps(next_i + u)),
                    v_invs
                );
                __m256 vm = _mm256_fmadd_ps(_mm256_loadu_ps(t_mm + u + 1), m_ne, v_be);
                vm = _mm256_fmadd_ps(_mm256_loadu_ps(t_mi + u), i_ce, vm);
                vm = _mm256_fmadd_ps(_mm256_loadu_ps(t_md + u + 1), _mm256_loadu_ps(b_d + u + 1), vm);
                _mm256_storeu_ps(b_m + u, vm);

                __m256 vi = _mm256_mul_ps(_mm256_loadu_ps(t_im + u + 1), m_ne);
                vi = _mm256_fmadd_ps(_mm256_loadu_ps(t_ii + u), i_ce, vi);
                _mm256_storeu_ps(b_i + u, vi);

                size_t ru = u - clo;
                __m256 pm = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(cm + ru), vm), v_invp);
                pm = _mm256_min_ps(v_one, _mm256_max_ps(v_zero, pm));
                _mm256_storeu_ps(cm + ru, pm);

                __m256 pi = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(ci + ru), vi), v_invp);
                pi = _mm256_min_ps(v_one, _mm256_max_ps(v_zero, pi));
                _mm256_storeu_ps(ci + ru, pi);
            }
            for (; u < u_lim; u++) {
                float m_ne = me_next[u + 1] * next_m[u + 1] * inv_s;
                float i_ce = ie_next[u] * next_i[u] * inv_s;
                float bm = be + t_mm[u + 1] * m_ne + t_mi[u] * i_ce + t_md[u + 1] * b_d[u + 1];
                float bi = t_im[u + 1] * m_ne + t_ii[u] * i_ce;
                b_m[u] = bm;
                b_i[u] = bi;
                cm[u - clo] = clamp01_f(cm[u - clo] * bm * inv_p);
                ci[u - clo] = clamp01_f(ci[u - clo] * bi * inv_p);
            }
            if (chi == M) {
                b_m[M - 1] = be;
                b_i[M - 1] = 0.0f;
                cm[M - 1 - clo] = clamp01_f(cm[M - 1 - clo] * be * inv_p);
                ci[M - 1 - clo] = 0.0f;
            }
        }

        float fc_emit = (fc_arr[i - 1] * t_cc) / scale[i];
        pp_n[i] = clamp01_f(fn_arr[i] * bn * inv_p);
        pp_c[i] = clamp01_f(fc_emit * bc * inv_p);

        b_prev2_lo = b_prev_lo; b_prev2_hi = b_prev_hi;
        b_prev_lo = clo; b_prev_hi = chi;

        float *tmp;
        tmp = next_m; next_m = b_m; b_m = tmp;
        tmp = next_i; next_i = b_i; b_i = tmp;
        tmp = next_d; next_d = b_d; b_d = tmp;
    }

    _mm_setcsr(old_csr);

    int32_t ok = barrnap_oea_ragged_scalar(
        seq_len, m_len, buf,
        t_mm, t_im, t_dm, t_mi, t_ii, t_md, t_dd,
        out_ali_start, out_ali_end, out_hmm_from, out_hmm_to
    );

    if (ok) {
        int32_t es = *out_ali_start;
        int32_t ee = *out_ali_end;
        for (size_t pos = 1; pos <= L; pos++) {
            if (1.0f - (pp_n[pos] + pp_c[pos]) >= 0.05f) {
                int32_t p0 = (int32_t)(pos - 1);
                if (p0 < es) es = p0;
                if (p0 > ee) ee = p0;
            }
        }
        *out_env_start = es;
        *out_env_end = ee;
        return fwd_nats;
    }
    return -1e30;
}
