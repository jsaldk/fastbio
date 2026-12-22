#include "simd_kernels.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
#if defined(__x86_64__) || defined(_M_X64)
#include <xmmintrin.h>
#endif

static inline unsigned int ftz_daz_enable(void) {
#if defined(__x86_64__) || defined(_M_X64)
    unsigned int old = _mm_getcsr();
    _mm_setcsr(old | 0x8040u);
    return old;
#else
    return 0;
#endif
}

static inline void ftz_daz_restore(unsigned int old) {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_setcsr(old);
#else
    (void)old;
#endif
}

static inline int8_t sat_add_i8(int8_t a, int8_t b) {
    int32_t s = (int32_t)a + (int32_t)b;
    if (s > 127) return 127;
    if (s < -128) return -128;
    return (int8_t)s;
}

static inline int16_t sat_add_i16(int16_t a, int16_t b) {
    int32_t s = (int32_t)a + (int32_t)b;
    if (s > 32767) return 32767;
    if (s < -32768) return -32768;
    return (int16_t)s;
}

static inline int16_t max_i16(int16_t a, int16_t b) {
    return a > b ? a : b;
}

int32_t barrnap_ssv1_scalar(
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
    for (int32_t d = d_start; d < d_end; d++) {
        int8_t dp = -128;
        int8_t mx = -128;
        const uint8_t *sp = seq_pad + d;
        for (int32_t k = 0; k < m_len; k++) {
            uint8_t sym = sp[k];
            int8_t delta = (sym < 16) ? lut1[(size_t)k * 16 + sym] : 0;
            dp = sat_add_i8(dp, delta);
            if (dp > mx) mx = dp;
        }
        if (mx >= thr_s) {
            if (hits < max_hits) {
                hit_diags[hits] = d;
            }
            hits++;
        }
    }
    return hits;
}

int32_t barrnap_ssv2_scalar(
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
    for (int32_t d = d_start; d < d_end; d++) {
        int8_t dp = -128;
        int8_t mx = -128;
        const uint8_t *sp = seq_di + d;
        for (int32_t j = 0; j < n_pairs; j++) {
            uint8_t di = sp[2 * j];
            int8_t delta = lut2[(size_t)j * 16 + (di & 15)];
            dp = sat_add_i8(dp, delta);
            if (dp > mx) mx = dp;
        }
        if (mx >= thr_s) {
            if (hits < max_hits) {
                hit_diags[hits] = d;
            }
            hits++;
        }
    }
    return hits;
}

int32_t barrnap_viterbi_scalar(
    const uint8_t *seq,
    int32_t seq_len,
    int32_t m_len,
    const int16_t *msc,
    const int16_t *isc,
    const int16_t *tsc_mm,
    const int16_t *tsc_im,
    const int16_t *tsc_dm,
    const int16_t *tsc_bm,
    const int16_t *tsc_mi,
    const int16_t *tsc_ii,
    const int16_t *tsc_md,
    const int16_t *tsc_dd,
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
    const int16_t NEG_INF = -32768;
    int16_t *mm = scratch;
    int16_t *im = scratch + m_len;
    int16_t *dm = scratch + 2 * m_len;

    for (int32_t k = 0; k < m_len; k++) {
        mm[k] = NEG_INF;
        im[k] = NEG_INF;
        dm[k] = NEG_INF;
    }

    int16_t xN = base_w;
    int16_t xB = sat_add_i16(xN, x_nb);
    int16_t xE = NEG_INF;
    int16_t xC = NEG_INF;
    int16_t xJ = NEG_INF;

    for (int32_t i = 0; i < seq_len; i++) {
        uint8_t sym = seq[i];
        if (sym > 4) sym = 4;
        const int16_t *m_emit = msc + (size_t)sym * (size_t)m_len;
        const int16_t *i_emit = isc + (size_t)sym * (size_t)m_len;

        int16_t prev_m = NEG_INF;
        int16_t prev_i = NEG_INF;
        int16_t prev_d = NEG_INF;
        int16_t cur_e = NEG_INF;

        for (int32_t k = 0; k < m_len; k++) {
            int16_t old_m = mm[k];
            int16_t old_i = im[k];
            int16_t old_d = dm[k];

            int16_t sv = max_i16(
                sat_add_i16(prev_m, tsc_mm[k]),
                sat_add_i16(prev_i, tsc_im[k])
            );
            sv = max_i16(sv, sat_add_i16(prev_d, tsc_dm[k]));
            sv = max_i16(sv, sat_add_i16(xB, tsc_bm[k]));
            sv = sat_add_i16(sv, m_emit[k]);
            mm[k] = sv;
            if (sv > cur_e) cur_e = sv;

            int16_t iv = max_i16(
                sat_add_i16(old_m, tsc_mi[k]),
                sat_add_i16(old_i, tsc_ii[k])
            );
            im[k] = sat_add_i16(iv, i_emit[k]);

            prev_m = old_m;
            prev_i = old_i;
            prev_d = old_d;
        }

        /* D-state propagation (local mode: D[0] = -inf, D[k] from M[k-1] or D[k-1]) */
        int16_t dc = NEG_INF;
        dm[0] = NEG_INF;
        for (int32_t k = 1; k < m_len; k++) {
            dc = max_i16(
                sat_add_i16(mm[k - 1], tsc_md[k]),
                sat_add_i16(dc, tsc_dd[k])
            );
            dm[k] = dc;
        }
        /* D[M-1] -> E (in local mode M_k->E and D_M->E have score 0) */
        if (m_len > 0 && dm[m_len - 1] > cur_e) {
            cur_e = dm[m_len - 1];
        }

        xE = cur_e;
        if (xE >= 32767) return 0x7fffffff;

        xJ = max_i16(sat_add_i16(xJ, x_jj), sat_add_i16(xE, x_ej));
        xC = max_i16(sat_add_i16(xC, x_cc), sat_add_i16(xE, x_ec));
        xN = sat_add_i16(xN, x_nn);
        xB = max_i16(sat_add_i16(xN, x_nb), sat_add_i16(xJ, x_jb));
    }

    int16_t xT = sat_add_i16(xC, x_ct);
    return (int32_t)xT;
}

static inline float clamp01(float v) {
    return v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
}

double barrnap_fb_seg_scalar(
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
    unsigned int old_csr = ftz_daz_enable();

    size_t L = (size_t)seq_len;
    size_t M = (size_t)m_len;

    float *buf_sp = (float *)calloc(6 * (L + 1), sizeof(float));
    float *buf_dp = (float *)calloc(6 * M, sizeof(float));
    if (!buf_sp || !buf_dp) {
        free(buf_sp);
        free(buf_dp);
        ftz_daz_restore(old_csr);
        return -1e30;
    }

    float *scale = buf_sp;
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

    double log_scale_sum = 0.0;

    for (size_t i = 1; i <= L; i++) {
        uint8_t sym = seq[i - 1];
        if (sym > 4) sym = 4;
        const float *me = msc_prob + (size_t)sym * M;
        const float *ie = isc_prob + (size_t)sym * M;
        float xb_prev = fb_arr[i - 1];

        float xe_raw = 0.0f;
        float sum_mi = 0.0f;

        float m0 = me[0] * (xb_prev * t_bm[0]);
        cur_m[0] = m0;
        xe_raw += m0;
        float i0 = (M > 1) ? ie[0] * (prev_m[0] * t_mi[0] + prev_i[0] * t_ii[0]) : 0.0f;
        cur_i[0] = i0;
        sum_mi += m0 + i0;

        for (size_t k = 1; k < M; k++) {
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
        }

        cur_d[0] = 0.0f;
        for (size_t k = 1; k < M; k++) {
            cur_d[k] = cur_m[k - 1] * t_md[k] + cur_d[k - 1] * t_dd[k];
        }
        xe_raw += cur_d[M - 1];

        float xj_raw = fj_arr[i - 1] * t_jj + xe_raw * t_ej;
        float xc_raw = fc_arr[i - 1] * t_cc + xe_raw * t_ec;
        float xn_raw = fn_arr[i - 1] * t_nn;

        float sc = sum_mi + xn_raw + xj_raw + xc_raw;
        if (sc < 1e-30f) sc = 1e-30f;
        float inv = 1.0f / sc;
        scale[i] = sc;
        log_scale_sum += log((double)sc);

        for (size_t k = 0; k < M; k++) {
            cur_m[k] *= inv;
            cur_i[k] *= inv;
            cur_d[k] *= inv;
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

    /* Backward pass reusing buf_dp */
    float *next_m = prev_m, *next_i = prev_i, *next_d = prev_d;
    float *b_m = cur_m, *b_i = cur_i, *b_d = cur_d;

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

    pp_e[L] = clamp01(fe_arr[L] * be * inv_p);
    pp_b[L] = 0.0f;
    {
        float fc_emit = (fc_arr[L - 1] * t_cc) / scale[L];
        float fj_emit = (fj_arr[L - 1] * t_jj) / scale[L];
        float p_ncj = (fn_arr[L] * bn + fc_emit * bc + fj_emit * bj) * inv_p;
        pp_model[L] = clamp01(1.0f - p_ncj);
        pp_j[L] = clamp01(fj_emit * bj * inv_p);
    }

    for (size_t i = L; i-- > 0; ) {
        uint8_t sym_next = seq[i];
        if (sym_next > 4) sym_next = 4;
        const float *me_next = msc_prob + (size_t)sym_next * M;
        const float *ie_next = isc_prob + (size_t)sym_next * M;
        float inv_s = 1.0f / scale[i + 1];

        float bb_raw = 0.0f;
        for (size_t k = 0; k < M; k++) {
            bb_raw += t_bm[k] * me_next[k] * next_m[k];
        }
        float bb = bb_raw * inv_s;

        bn = t_nb * bb + (t_nn * bn) * inv_s;
        bj = t_jb * bb + (t_jj * bj) * inv_s;
        bc = (t_cc * bc) * inv_s;
        be = t_ec * bc + t_ej * bj;

        pp_b[i] = clamp01(fb_arr[i] * bb * inv_p);
        if (i > 0) {
            pp_e[i] = clamp01(fe_arr[i] * be * inv_p);
            float fc_emit = (fc_arr[i - 1] * t_cc) / scale[i];
            float fj_emit = (fj_arr[i - 1] * t_jj) / scale[i];
            float p_ncj = (fn_arr[i] * bn + fc_emit * bc + fj_emit * bj) * inv_p;
            pp_model[i] = clamp01(1.0f - p_ncj);
            pp_j[i] = clamp01(fj_emit * bj * inv_p);

            b_d[M - 1] = be;
            for (size_t k = M - 1; k-- > 0; ) {
                float dm_term = t_dm[k + 1] * me_next[k + 1] * next_m[k + 1] * inv_s;
                b_d[k] = dm_term + t_dd[k + 1] * b_d[k + 1];
            }
            for (size_t k = 0; k + 1 < M; k++) {
                float m_ne = me_next[k + 1] * next_m[k + 1] * inv_s;
                float i_ce = ie_next[k] * next_i[k] * inv_s;
                b_m[k] = be + t_mm[k + 1] * m_ne + t_mi[k] * i_ce + t_md[k + 1] * b_d[k + 1];
                b_i[k] = t_im[k + 1] * m_ne + t_ii[k] * i_ce;
            }
            b_m[M - 1] = be;
            b_i[M - 1] = 0.0f;

            float *tmp;
            tmp = next_m; next_m = b_m; b_m = tmp;
            tmp = next_i; next_i = b_i; b_i = tmp;
            tmp = next_d; next_d = b_d; b_d = tmp;
        }
    }

    free(buf_sp);
    free(buf_dp);
    ftz_daz_restore(old_csr);
    return fwd_nats;
}

double barrnap_fb_env_scalar(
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
    int32_t *out_row_lo,
    int32_t *out_row_hi
) {
    if (seq_len <= 0 || m_len <= 0) return -1e30;
    unsigned int old_csr = ftz_daz_enable();

    size_t L = (size_t)seq_len;
    size_t M = (size_t)m_len;
    for (size_t i = 0; i <= L; i++) {
        out_row_lo[i] = 0;
        out_row_hi[i] = (int32_t)M;
    }

    float *buf_sp = (float *)calloc(4 * (L + 1), sizeof(float));
    float *buf_dp = (float *)calloc(6 * M, sizeof(float));
    if (!buf_sp || !buf_dp) {
        free(buf_sp);
        free(buf_dp);
        ftz_daz_restore(old_csr);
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

    double log_scale_sum = 0.0;

    for (size_t i = 1; i <= L; i++) {
        uint8_t sym = seq[i - 1];
        if (sym > 4) sym = 4;
        const float *me = msc_prob + (size_t)sym * M;
        const float *ie = isc_prob + (size_t)sym * M;
        float xb_prev = fb_arr[i - 1];

        const float *pm = out_pp_m + (i - 1) * M;
        const float *pi = out_pp_i + (i - 1) * M;
        float *cm = out_pp_m + i * M;
        float *ci = out_pp_i + i * M;

        float xe_raw = 0.0f;
        float sum_mi = 0.0f;

        float m0 = me[0] * (xb_prev * t_bm[0]);
        cm[0] = m0;
        xe_raw += m0;
        float i0 = (M > 1) ? ie[0] * (pm[0] * t_mi[0] + pi[0] * t_ii[0]) : 0.0f;
        ci[0] = i0;
        sum_mi += m0 + i0;

        for (size_t k = 1; k < M; k++) {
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
        }

        cur_d[0] = 0.0f;
        for (size_t k = 1; k < M; k++) {
            cur_d[k] = cm[k - 1] * t_md[k] + cur_d[k - 1] * t_dd[k];
        }
        xe_raw += cur_d[M - 1];

        float xc_raw = fc_arr[i - 1] * t_cc + xe_raw * t_ec;
        float xn_raw = fn_arr[i - 1] * t_nn;
        float sc = sum_mi + xn_raw + xc_raw;
        if (sc < 1e-30f) sc = 1e-30f;
        float inv = 1.0f / sc;
        scale[i] = sc;
        log_scale_sum += log((double)sc);

        for (size_t k = 0; k < M; k++) {
            cm[k] *= inv;
            ci[k] *= inv;
            cur_d[k] *= inv;
        }
        fc_arr[i] = xc_raw * inv;
        fn_arr[i] = xn_raw * inv;
        fb_arr[i] = fn_arr[i] * t_nb;

        float *tmp = prev_d; prev_d = cur_d; cur_d = tmp;
    }

    float p_tilde = fc_arr[L] * t_ct;
    if (!(p_tilde > 0.0f) || !isfinite(p_tilde)) {
        free(buf_sp);
        free(buf_dp);
        ftz_daz_restore(old_csr);
        return -1e30;
    }
    double fwd_nats = log((double)p_tilde) + log_scale_sum;
    float inv_p = 1.0f / p_tilde;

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
        out_pp_n[L] = clamp01(fn_arr[L] * bn * inv_p);
        out_pp_c[L] = clamp01(fc_emit * bc * inv_p);
        float *cm = out_pp_m + L * M;
        float *ci = out_pp_i + L * M;
        for (size_t k = 0; k < M; k++) {
            cm[k] = clamp01(cm[k] * next_m[k] * inv_p);
            ci[k] = 0.0f;
        }
    }

    for (size_t i = L - 1; i >= 1; i--) {
        uint8_t sym_next = seq[i];
        if (sym_next > 4) sym_next = 4;
        const float *me_next = msc_prob + (size_t)sym_next * M;
        const float *ie_next = isc_prob + (size_t)sym_next * M;
        float inv_s = 1.0f / scale[i + 1];

        float bb_raw = 0.0f;
        for (size_t k = 0; k < M; k++) {
            bb_raw += t_bm[k] * me_next[k] * next_m[k];
        }
        float bb = bb_raw * inv_s;

        bn = t_nb * bb + (t_nn * bn) * inv_s;
        bc = (t_cc * bc) * inv_s;
        be = t_ec * bc;

        b_d[M - 1] = be;
        for (size_t k = M - 1; k-- > 0; ) {
            float dm_term = t_dm[k + 1] * me_next[k + 1] * next_m[k + 1] * inv_s;
            b_d[k] = dm_term + t_dd[k + 1] * b_d[k + 1];
        }
        for (size_t k = 0; k + 1 < M; k++) {
            float m_ne = me_next[k + 1] * next_m[k + 1] * inv_s;
            float i_ce = ie_next[k] * next_i[k] * inv_s;
            b_m[k] = be + t_mm[k + 1] * m_ne + t_mi[k] * i_ce + t_md[k + 1] * b_d[k + 1];
            b_i[k] = t_im[k + 1] * m_ne + t_ii[k] * i_ce;
        }
        b_m[M - 1] = be;
        b_i[M - 1] = 0.0f;

        float fc_emit = (fc_arr[i - 1] * t_cc) / scale[i];
        out_pp_n[i] = clamp01(fn_arr[i] * bn * inv_p);
        out_pp_c[i] = clamp01(fc_emit * bc * inv_p);

        float *cm = out_pp_m + i * M;
        float *ci = out_pp_i + i * M;
        for (size_t k = 0; k < M; k++) {
            cm[k] = clamp01(cm[k] * b_m[k] * inv_p);
            ci[k] = clamp01(ci[k] * b_i[k] * inv_p);
        }

        float *tmp;
        tmp = next_m; next_m = b_m; b_m = tmp;
        tmp = next_i; next_i = b_i; b_i = tmp;
        tmp = next_d; next_d = b_d; b_d = tmp;
    }

    free(buf_sp);
    free(buf_dp);
    ftz_daz_restore(old_csr);
    return fwd_nats;
}


double barrnap_fwd_unihit_scalar(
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
    unsigned int old_csr = ftz_daz_enable();
    size_t L = (size_t)seq_len;
    size_t M = (size_t)m_len;

    float *buf = (float *)calloc(6 * M, sizeof(float));
    if (!buf) {
        ftz_daz_restore(old_csr);
        return -1e30;
    }
    float *prev_m = buf, *prev_i = buf + M, *prev_d = buf + 2 * M;
    float *cur_m  = buf + 3 * M, *cur_i = buf + 4 * M, *cur_d = buf + 5 * M;

    float fn = 1.0f, fb = t_nb, fc = 0.0f;
    double log_scale_sum = 0.0;

    for (size_t i = 1; i <= L; i++) {
        uint8_t sym = seq[i - 1];
        if (sym > 4) sym = 4;
        const float *me = msc_prob + (size_t)sym * M;
        const float *ie = isc_prob + (size_t)sym * M;

        float m0 = me[0] * (fb * t_bm[0]);
        cur_m[0] = m0;
        float i0 = (M > 1) ? ie[0] * (prev_m[0] * t_mi[0] + prev_i[0] * t_ii[0]) : 0.0f;
        cur_i[0] = i0;
        float xe = m0;
        float sum_mi = m0 + i0;

        for (size_t k = 1; k < M; k++) {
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
        }
        cur_d[0] = 0.0f;
        float dk = 0.0f;
        for (size_t k = 1; k < M; k++) {
            dk = cur_m[k - 1] * t_md[k] + dk * t_dd[k];
            cur_d[k] = dk;
        }
        xe += cur_d[M - 1];

        float xc_raw = fc * t_cc + xe * t_ec;
        float xn_raw = fn * t_nn;
        float sc = sum_mi + xn_raw + xc_raw;
        if (sc < 1e-30f) sc = 1e-30f;
        float inv = 1.0f / sc;
        log_scale_sum += log((double)sc);

        for (size_t k = 0; k < M; k++) {
            cur_m[k] *= inv;
            cur_i[k] *= inv;
            cur_d[k] *= inv;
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
    ftz_daz_restore(old_csr);
    return res;
}

int32_t barrnap_oea_scalar(
    int32_t seq_len,
    int32_t m_len,
    const float *pp_m,
    const float *pp_i,
    const float *pp_n,
    const float *pp_c,
    const int32_t *row_lo,
    const int32_t *row_hi,
    const float *t_mm,
    const float *t_im,
    const float *t_dm,
    const float *t_mi,
    const float *t_ii,
    const float *t_md,
    const float *t_dd,
    uint8_t *bp,
    int32_t *out_ali_start,
    int32_t *out_ali_end,
    int32_t *out_hmm_from,
    int32_t *out_hmm_to
) {
    if (seq_len <= 0 || m_len <= 0) return 0;
    unsigned int old_csr = ftz_daz_enable();
    size_t L = (size_t)seq_len;
    size_t M = (size_t)m_len;
    const float NINF = -1e30f;

    float *dp = (float *)malloc(6 * M * sizeof(float));
    uint32_t *e_best_k = (uint32_t *)calloc(L + 1, sizeof(uint32_t));
    uint8_t *c_from_e = (uint8_t *)calloc(L + 1, 1);
    if (!dp || !e_best_k || !c_from_e) {
        free(dp); free(e_best_k); free(c_from_e);
        ftz_daz_restore(old_csr);
        return 0;
    }

    float *mp = dp, *ip = dp + M, *dp_prev = dp + 2 * M;
    float *mc = dp + 3 * M, *ic = dp + 4 * M, *dc = dp + 5 * M;
    for (size_t k = 0; k < M; k++) {
        mp[k] = NINF; ip[k] = NINF; dp_prev[k] = NINF;
        mc[k] = NINF; ic[k] = NINF; dc[k] = NINF;
    }

    float oa_n = 0.0f, oa_b = 0.0f, oa_c = NINF;
    size_t prev_lo = 0, prev_hi = 0;

    for (size_t i = 1; i <= L; i++) {
        size_t off = i * M;
        const float *pm_row = pp_m + off;
        const float *pi_row = pp_i + off;
        uint8_t *bp_row = bp + off;

        /* Use exact active band computed by Forward/Backward directly (zero cold-page scans!) */
        size_t lo = (size_t)row_lo[i];
        size_t hi = (size_t)row_hi[i];
        if (hi > M) hi = M;
        if (lo > hi) lo = hi;

        float best_e = NINF;
        uint32_t best_ek = 0;

        /* Reset current row slots outside [lo, hi) that were active on prev row */
        if (prev_lo < prev_hi) {
            size_t z0 = prev_lo, z1 = (lo < prev_hi) ? lo : prev_hi;
            for (size_t z = z0; z < z1; z++) { mc[z] = NINF; ic[z] = NINF; dc[z] = NINF; }
            size_t z2 = (hi > prev_lo) ? hi : prev_lo;
            for (size_t z = z2; z < prev_hi; z++) { mc[z] = NINF; ic[z] = NINF; dc[z] = NINF; }
        }

        size_t k = lo;
        if (lo < hi) {
            if (k == 0) {
                float m0 = oa_b + pm_row[0];
                mc[0] = m0;
                if (m0 > best_e) { best_e = m0; best_ek = 0; }
                uint8_t i0_bp = 0;
                float i0 = NINF;
                if (M > 1) {
                    float fm = (t_mi[0] > 0.0f) ? mp[0] : NINF;
                    float fi = (t_ii[0] > 0.0f) ? ip[0] : NINF;
                    if (fi > fm) { i0_bp = 1; i0 = fi + pi_row[0]; }
                    else         { i0 = fm + pi_row[0]; }
                }
                ic[0] = i0;
                dc[0] = NINF;
                bp_row[0] = (uint8_t)(i0_bp << 2);
                k = 1;
            } else {
                mc[k - 1] = NINF;
                dc[k - 1] = NINF;
            }

            for (; k < hi; k++) {
                float best_m = oa_b;
                uint8_t mbp = 0;
                float v1 = mp[k - 1];
                float v2 = ip[k - 1];
                float v3 = dp_prev[k - 1];
                if (t_mm[k] > 0.0f && v1 > best_m) { best_m = v1; mbp = 1; }
                if (t_im[k] > 0.0f && v2 > best_m) { best_m = v2; mbp = 2; }
                if (t_dm[k] > 0.0f && v3 > best_m) { best_m = v3; mbp = 3; }
                float mk = best_m + pm_row[k];
                mc[k] = mk;
                if (mk > best_e) { best_e = mk; best_ek = (uint32_t)k; }

                uint8_t ibp = 0;
                float ik = NINF;
                if (k + 1 < M) {
                    float fm = (t_mi[k] > 0.0f) ? mp[k] : NINF;
                    float fi = (t_ii[k] > 0.0f) ? ip[k] : NINF;
                    if (fi > fm) { ibp = 1; ik = fi + pi_row[k]; }
                    else         { ik = fm + pi_row[k]; }
                }
                ic[k] = ik;

                float dm = (t_md[k] > 0.0f) ? mc[k - 1] : NINF;
                float dd = (t_dd[k] > 0.0f) ? dc[k - 1] : NINF;
                uint8_t dbp = (dd > dm) ? 1 : 0;
                dc[k] = dbp ? dd : dm;

                bp_row[k] = (uint8_t)(mbp | (ibp << 2) | (dbp << 3));
            }
        }

        if (hi == M && dc[M - 1] > best_e) {
            best_e = dc[M - 1];
            best_ek = (uint32_t)M;
        }
        e_best_k[i] = best_ek;

        float c_stay = oa_c + pp_c[i];
        if (best_e >= c_stay) {
            oa_c = best_e;
            c_from_e[i] = 1;
        } else {
            oa_c = c_stay;
            c_from_e[i] = 0;
        }

        oa_n += pp_n[i];
        oa_b = oa_n;
        prev_lo = lo;
        prev_hi = hi;

        float *tmp;
        tmp = mp; mp = mc; mc = tmp;
        tmp = ip; ip = ic; ic = tmp;
        tmp = dp_prev; dp_prev = dc; dc = tmp;
    }

    size_t i = L;
    while (i > 0 && !c_from_e[i]) i--;
    if (i == 0) {
        free(dp); free(e_best_k); free(c_from_e);
        ftz_daz_restore(old_csr);
        return 0;
    }

    uint32_t ek = e_best_k[i];
    uint8_t state = (ek == (uint32_t)M) ? 2 : 0;
    size_t k = (ek == (uint32_t)M) ? (M - 1) : (size_t)ek;

    int32_t ali_start = 0x7fffffff, ali_end = -1;
    int32_t hmm_from = 0x7fffffff, hmm_to = -1;

    while (i > 0) {
        uint8_t code = bp[i * M + k];
        if (state == 0) {
            int32_t pos0 = (int32_t)(i - 1);
            if (pos0 < ali_start) ali_start = pos0;
            if (pos0 > ali_end) ali_end = pos0;
            int32_t hk = (int32_t)(k + 1);
            if (hk < hmm_from) hmm_from = hk;
            if (hk > hmm_to) hmm_to = hk;
            uint8_t mbp = code & 3;
            if (mbp == 0) break;
            i--; k--;
            state = (uint8_t)(mbp - 1);
        } else if (state == 1) {
            int32_t pos0 = (int32_t)(i - 1);
            if (pos0 < ali_start) ali_start = pos0;
            if (pos0 > ali_end) ali_end = pos0;
            uint8_t ibp = (code >> 2) & 1;
            i--;
            state = ibp ? 1 : 0;
        } else {
            uint8_t dbp = (code >> 3) & 1;
            if (k == 0) break;
            k--;
            state = dbp ? 2 : 0;
        }
    }

    free(dp); free(e_best_k); free(c_from_e);
    ftz_daz_restore(old_csr);

    if (ali_start > ali_end || hmm_from > hmm_to) return 0;
    *out_ali_start = ali_start;
    *out_ali_end = ali_end;
    *out_hmm_from = hmm_from;
    *out_hmm_to = hmm_to;
    return 1;
}


void barrnap_env_buf_free(BarrnapEnvBuf *buf) {
    if (!buf) return;
    free(buf->pp_m);
    free(buf->pp_i);
    free(buf->bp);
    free(buf->pp_n);
    free(buf->pp_c);
    free(buf->buf_sp);
    free(buf->row_lo);
    free(buf->row_hi);
    free(buf->row_off);
    free(buf->e_best_k);
    free(buf->c_from_e);
    free(buf->buf_dp);
    free(buf->oea_dp);
    memset(buf, 0, sizeof(*buf));
}

int barrnap_env_buf_ensure_lm(BarrnapEnvBuf *buf, size_t L, size_t M) {
    if (L + 1 > buf->cap_L) {
        size_t nl = buf->cap_L ? buf->cap_L : 512;
        while (nl < L + 1) nl *= 2;
        float *pp_n = (float *)realloc(buf->pp_n, nl * sizeof(float));
        float *pp_c = (float *)realloc(buf->pp_c, nl * sizeof(float));
        float *buf_sp = (float *)realloc(buf->buf_sp, 4 * nl * sizeof(float));
        int32_t *row_lo = (int32_t *)realloc(buf->row_lo, nl * sizeof(int32_t));
        int32_t *row_hi = (int32_t *)realloc(buf->row_hi, nl * sizeof(int32_t));
        size_t *row_off = (size_t *)realloc(buf->row_off, nl * sizeof(size_t));
        uint32_t *e_best_k = (uint32_t *)realloc(buf->e_best_k, nl * sizeof(uint32_t));
        uint8_t *c_from_e = (uint8_t *)realloc(buf->c_from_e, nl);
        if (!pp_n || !pp_c || !buf_sp || !row_lo || !row_hi || !row_off || !e_best_k || !c_from_e) {
            if (pp_n) buf->pp_n = pp_n;
            if (pp_c) buf->pp_c = pp_c;
            if (buf_sp) buf->buf_sp = buf_sp;
            if (row_lo) buf->row_lo = row_lo;
            if (row_hi) buf->row_hi = row_hi;
            if (row_off) buf->row_off = row_off;
            if (e_best_k) buf->e_best_k = e_best_k;
            if (c_from_e) buf->c_from_e = c_from_e;
            return 0;
        }
        buf->pp_n = pp_n;
        buf->pp_c = pp_c;
        buf->buf_sp = buf_sp;
        buf->row_lo = row_lo;
        buf->row_hi = row_hi;
        buf->row_off = row_off;
        buf->e_best_k = e_best_k;
        buf->c_from_e = c_from_e;
        buf->cap_L = nl;
    }
    if (M > buf->cap_M) {
        size_t nm = buf->cap_M ? buf->cap_M : 512;
        while (nm < M) nm *= 2;
        float *buf_dp = (float *)realloc(buf->buf_dp, (6 * nm + 16) * sizeof(float));
        float *oea_dp = (float *)realloc(buf->oea_dp, (6 * nm + 16) * sizeof(float));
        if (!buf_dp || !oea_dp) {
            if (buf_dp) buf->buf_dp = buf_dp;
            if (oea_dp) buf->oea_dp = oea_dp;
            return 0;
        }
        buf->buf_dp = buf_dp;
        buf->oea_dp = oea_dp;
        buf->cap_M = nm;
    }
    return 1;
}

int barrnap_env_buf_ensure_cells(BarrnapEnvBuf *buf, size_t need_cells) {
    if (need_cells <= buf->cap_cells) return 1;
    size_t nc = buf->cap_cells ? buf->cap_cells : 262144;
    while (nc < need_cells) nc *= 2;
    float *pp_m = (float *)realloc(buf->pp_m, nc * sizeof(float));
    float *pp_i = (float *)realloc(buf->pp_i, nc * sizeof(float));
    uint8_t *bp = (uint8_t *)realloc(buf->bp, nc);
    if (!pp_m || !pp_i || !bp) {
        if (pp_m) buf->pp_m = pp_m;
        if (pp_i) buf->pp_i = pp_i;
        if (bp) buf->bp = bp;
        return 0;
    }
    buf->pp_m = pp_m;
    buf->pp_i = pp_i;
    buf->bp = bp;
    buf->cap_cells = nc;
    return 1;
}

int32_t barrnap_oea_ragged_scalar(
    int32_t seq_len,
    int32_t m_len,
    BarrnapEnvBuf *buf,
    const float *t_mm,
    const float *t_im,
    const float *t_dm,
    const float *t_mi,
    const float *t_ii,
    const float *t_md,
    const float *t_dd,
    int32_t *out_ali_start,
    int32_t *out_ali_end,
    int32_t *out_hmm_from,
    int32_t *out_hmm_to
) {
    if (seq_len <= 0 || m_len <= 0) return 0;
    unsigned int old_csr = ftz_daz_enable();
    size_t L = (size_t)seq_len;
    size_t M = (size_t)m_len;
    const float NINF = -1e30f;

    float *dp = buf->oea_dp;
    uint32_t *e_best_k = buf->e_best_k;
    uint8_t *c_from_e = buf->c_from_e;
    const float *pp_m = buf->pp_m;
    const float *pp_i = buf->pp_i;
    const float *pp_n = buf->pp_n;
    const float *pp_c = buf->pp_c;
    const int32_t *row_lo = buf->row_lo;
    const int32_t *row_hi = buf->row_hi;
    const size_t *row_off = buf->row_off;
    uint8_t *bp = buf->bp;

    float *mp = dp, *ip = dp + M, *dp_prev = dp + 2 * M;
    float *mc = dp + 3 * M, *ic = dp + 4 * M, *dc = dp + 5 * M;
    for (size_t k = 0; k < M; k++) {
        mp[k] = NINF; ip[k] = NINF; dp_prev[k] = NINF;
        mc[k] = NINF; ic[k] = NINF; dc[k] = NINF;
    }

    float oa_n = 0.0f, oa_b = 0.0f, oa_c = NINF;
    size_t prev_lo = 0, prev_hi = 0;
    size_t prev2_lo = 0, prev2_hi = 0;

    for (size_t i = 1; i <= L; i++) {
        size_t lo = (size_t)row_lo[i];
        size_t hi = (size_t)row_hi[i];
        if (hi > M) hi = M;
        if (lo > hi) lo = hi;
        size_t off = row_off[i];
        const float *pm_row = pp_m + off;
        const float *pi_row = pp_i + off;
        uint8_t *bp_row = bp + off;

        float best_e = NINF;
        uint32_t best_ek = 0;

        /* Reset slots in mc/ic/dc written two rows ago that are outside [lo, hi) */
        if (prev2_lo < prev2_hi) {
            size_t z0 = prev2_lo, z1 = (lo < prev2_hi) ? lo : prev2_hi;
            for (size_t z = z0; z < z1; z++) { mc[z] = NINF; ic[z] = NINF; dc[z] = NINF; }
            size_t z2 = (hi > prev2_lo) ? hi : prev2_lo;
            for (size_t z = z2; z < prev2_hi; z++) { mc[z] = NINF; ic[z] = NINF; dc[z] = NINF; }
        }

        size_t k = lo;
        if (lo < hi) {
            if (k == 0) {
                float m0 = oa_b + pm_row[0];
                mc[0] = m0;
                if (m0 > best_e) { best_e = m0; best_ek = 0; }
                uint8_t i0_bp = 0;
                float i0 = NINF;
                if (M > 1) {
                    float fm = (t_mi[0] > 0.0f) ? mp[0] : NINF;
                    float fi = (t_ii[0] > 0.0f) ? ip[0] : NINF;
                    if (fi > fm) { i0_bp = 1; i0 = fi + pi_row[0]; }
                    else         { i0 = fm + pi_row[0]; }
                }
                ic[0] = i0;
                dc[0] = NINF;
                bp_row[0] = (uint8_t)(i0_bp << 2);
                k = 1;
            } else {
                mc[k - 1] = NINF;
                dc[k - 1] = NINF;
            }

            for (; k < hi; k++) {
                size_t rk = k - lo;
                float best_m = oa_b;
                uint8_t mbp = 0;
                float v1 = mp[k - 1];
                float v2 = ip[k - 1];
                float v3 = dp_prev[k - 1];
                if (t_mm[k] > 0.0f && v1 > best_m) { best_m = v1; mbp = 1; }
                if (t_im[k] > 0.0f && v2 > best_m) { best_m = v2; mbp = 2; }
                if (t_dm[k] > 0.0f && v3 > best_m) { best_m = v3; mbp = 3; }
                float mk = best_m + pm_row[rk];
                mc[k] = mk;
                if (mk > best_e) { best_e = mk; best_ek = (uint32_t)k; }

                uint8_t ibp = 0;
                float ik = NINF;
                if (k + 1 < M) {
                    float fm = (t_mi[k] > 0.0f) ? mp[k] : NINF;
                    float fi = (t_ii[k] > 0.0f) ? ip[k] : NINF;
                    if (fi > fm) { ibp = 1; ik = fi + pi_row[rk]; }
                    else         { ik = fm + pi_row[rk]; }
                }
                ic[k] = ik;

                float dm = (t_md[k] > 0.0f) ? mc[k - 1] : NINF;
                float dd = (t_dd[k] > 0.0f) ? dc[k - 1] : NINF;
                uint8_t dbp = (dd > dm) ? 1 : 0;
                dc[k] = dbp ? dd : dm;

                bp_row[rk] = (uint8_t)(mbp | (ibp << 2) | (dbp << 3));
            }
        }

        if (hi == M && dc[M - 1] > best_e) {
            best_e = dc[M - 1];
            best_ek = (uint32_t)M;
        }
        e_best_k[i] = best_ek;

        float c_stay = oa_c + pp_c[i];
        if (best_e >= c_stay) {
            oa_c = best_e;
            c_from_e[i] = 1;
        } else {
            oa_c = c_stay;
            c_from_e[i] = 0;
        }

        oa_n += pp_n[i];
        oa_b = oa_n;
        prev2_lo = prev_lo;
        prev2_hi = prev_hi;
        prev_lo = lo;
        prev_hi = hi;

        float *tmp;
        tmp = mp; mp = mc; mc = tmp;
        tmp = ip; ip = ic; ic = tmp;
        tmp = dp_prev; dp_prev = dc; dc = tmp;
    }

    size_t i = L;
    while (i > 0 && !c_from_e[i]) i--;
    if (i == 0) {
        ftz_daz_restore(old_csr);
        return 0;
    }

    uint32_t ek = e_best_k[i];
    uint8_t state = (ek == (uint32_t)M) ? 2 : 0;
    size_t k = (ek == (uint32_t)M) ? (M - 1) : (size_t)ek;

    int32_t ali_start = 0x7fffffff, ali_end = -1;
    int32_t hmm_from = 0x7fffffff, hmm_to = -1;

    while (i > 0) {
        size_t rlo = (size_t)row_lo[i];
        size_t rhi = (size_t)row_hi[i];
        if (k < rlo || k >= rhi) break;
        uint8_t code = bp[row_off[i] + (k - rlo)];
        if (state == 0) {
            int32_t pos0 = (int32_t)(i - 1);
            if (pos0 < ali_start) ali_start = pos0;
            if (pos0 > ali_end) ali_end = pos0;
            int32_t hk = (int32_t)(k + 1);
            if (hk < hmm_from) hmm_from = hk;
            if (hk > hmm_to) hmm_to = hk;
            uint8_t mbp = code & 3;
            if (mbp == 0) break;
            i--; k--;
            state = (uint8_t)(mbp - 1);
        } else if (state == 1) {
            int32_t pos0 = (int32_t)(i - 1);
            if (pos0 < ali_start) ali_start = pos0;
            if (pos0 > ali_end) ali_end = pos0;
            uint8_t ibp = (code >> 2) & 1;
            i--;
            state = ibp ? 1 : 0;
        } else {
            uint8_t dbp = (code >> 3) & 1;
            if (k == 0) break;
            k--;
            state = dbp ? 2 : 0;
        }
    }

    ftz_daz_restore(old_csr);
    if (ali_start > ali_end || hmm_from > hmm_to) return 0;
    *out_ali_start = ali_start;
    *out_ali_end = ali_end;
    *out_hmm_from = hmm_from;
    *out_hmm_to = hmm_to;
    return 1;
}

double barrnap_env_fb_oea_scalar(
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

    unsigned int old_csr = ftz_daz_enable();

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

        /* Clear stale entries in cur_* written two rows ago outside [lo, hi) */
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

        for (size_t s = lo; s < hi; s++) {
            cur_m[s] *= inv;
            cur_i[s] *= inv;
            cur_d[s] *= inv;
        }

        row_lo[i] = (int32_t)lo;
        row_hi[i] = (int32_t)hi;
        row_off[i] = total_cells;
        size_t w = hi - lo;
        if (w > 0) {
            if (!barrnap_env_buf_ensure_cells(buf, total_cells + w)) {
                ftz_daz_restore(old_csr);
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
        ftz_daz_restore(old_csr);
        return -1e30;
    }
    double fwd_nats = log((double)p_tilde) + log_scale_sum;
    float inv_p = 1.0f / p_tilde;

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
        pp_n[L] = clamp01(fn_arr[L] * bn * inv_p);
        pp_c[L] = clamp01(fc_emit * bc * inv_p);
        size_t lo = (size_t)row_lo[L], hi = (size_t)row_hi[L];
        if (lo < hi) {
            float *cm = pp_m + row_off[L];
            float *ci = pp_i + row_off[L];
            for (size_t u = lo; u < hi; u++) {
                cm[u - lo] = clamp01(cm[u - lo] * next_m[u] * inv_p);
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

        size_t nlo = (size_t)row_lo[i + 1];
        size_t nhi = (size_t)row_hi[i + 1];

        float bb_raw = 0.0f;
        for (size_t k = nlo; k < nhi; k++) {
            bb_raw += t_bm[k] * me_next[k] * next_m[k];
        }
        float bb = bb_raw * inv_s;

        bn = t_nb * bb + (t_nn * bn) * inv_s;
        bc = (t_cc * bc) * inv_s;
        be = t_ec * bc;

        size_t clo = (size_t)row_lo[i];
        size_t chi = (size_t)row_hi[i];

        /* Clear stale entries in b_m/b_i from two rows ago outside [clo, chi) */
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

            float *cm = pp_m + row_off[i];
            float *ci = pp_i + row_off[i];
            size_t u_lim = (chi < M) ? chi : (M - 1);
            for (size_t u = clo; u < u_lim; u++) {
                float m_ne = (u + 1 >= nlo && u + 1 < nhi) ? (me_next[u + 1] * next_m[u + 1] * inv_s) : 0.0f;
                float i_ce = (u >= nlo && u < nhi) ? (ie_next[u] * next_i[u] * inv_s) : 0.0f;
                float bm = be + t_mm[u + 1] * m_ne + t_mi[u] * i_ce + t_md[u + 1] * b_d[u + 1];
                float bi = t_im[u + 1] * m_ne + t_ii[u] * i_ce;
                b_m[u] = bm;
                b_i[u] = bi;
                cm[u - clo] = clamp01(cm[u - clo] * bm * inv_p);
                ci[u - clo] = clamp01(ci[u - clo] * bi * inv_p);
            }
            if (chi == M) {
                b_m[M - 1] = be;
                b_i[M - 1] = 0.0f;
                cm[M - 1 - clo] = clamp01(cm[M - 1 - clo] * be * inv_p);
                ci[M - 1 - clo] = 0.0f;
            }
        }

        float fc_emit = (fc_arr[i - 1] * t_cc) / scale[i];
        pp_n[i] = clamp01(fn_arr[i] * bn * inv_p);
        pp_c[i] = clamp01(fc_emit * bc * inv_p);

        b_prev2_lo = b_prev_lo; b_prev2_hi = b_prev_hi;
        b_prev_lo = clo; b_prev_hi = chi;

        float *tmp;
        tmp = next_m; next_m = b_m; b_m = tmp;
        tmp = next_i; next_i = b_i; b_i = tmp;
        tmp = next_d; next_d = b_d; b_d = tmp;
    }

    ftz_daz_restore(old_csr);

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
