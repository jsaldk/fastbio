#include "simd_kernels.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

#define NEG_INF_F (-1.0e30f)

/* Scalar striped Plan-7 Forward (width=1, q_vecs=M) */
float ifast_p7_forward_scalar(
    const ifast_p7_f32_prof_t* prof,
    const uint8_t* seq,
    size_t seq_len,
    float* out_m,
    float* out_i,
    float* out_d,
    float* out_scales,
    float* out_x
) {
    const int32_t M = prof->m_states;
    const int32_t stride = prof->q_vecs * prof->width;
    if (seq_len == 0 || M <= 0) return NEG_INF_F;

    float stack_buf[4096];
    size_t row_floats = (size_t)stride;
    size_t need = row_floats * 6;
    float* buf = (need <= 4096) ? stack_buf : (float*)malloc(need * sizeof(float));
    if (!buf) return NEG_INF_F;

    float* mp = buf;
    float* ip = buf + row_floats;
    float* dp = buf + row_floats * 2;
    float* mc = buf + row_floats * 3;
    float* ic = buf + row_floats * 4;
    float* dc = buf + row_floats * 5;

    memset(mp, 0, row_floats * sizeof(float));
    memset(ip, 0, row_floats * sizeof(float));
    memset(dp, 0, row_floats * sizeof(float));

    float xE = 0.0f;
    float xN = 1.0f;
    float xJ = 0.0f;
    float xB = prof->x_nb;
    float xC = 0.0f;

    if (out_m) memset(out_m, 0, row_floats * sizeof(float));
    if (out_i) memset(out_i, 0, row_floats * sizeof(float));
    if (out_d) memset(out_d, 0, row_floats * sizeof(float));
    if (out_scales) out_scales[0] = 1.0f;
    if (out_x) {
        out_x[0] = xE; out_x[1] = xN; out_x[2] = xJ; out_x[3] = xB; out_x[4] = xC;
    }

    double log_scale_sum = 0.0;

    for (size_t i = 1; i <= seq_len; ++i) {
        uint8_t sym = seq[i - 1];
        if (sym > 4) sym = 4;
        const float* em = prof->em + (size_t)sym * row_floats;
        const float* ei = prof->ei + (size_t)sym * row_floats;

        float e_sum = 0.0f;
        float row_sum = 0.0f;

        /* k = 0 (model state 1) */
        mc[0] = em[0] * (xB * prof->tp_bm[0]);
        ic[0] = ei[0] * (mp[0] * prof->tp_mi[0] + ip[0] * prof->tp_ii[0]);
        dc[0] = 0.0f;
        e_sum += mc[0] * prof->tp_me[0];
        row_sum += mc[0] + ic[0];

        for (int32_t k = 1; k < M; ++k) {
            float m_in = mp[k - 1] * prof->tp_mm[k]
                       + ip[k - 1] * prof->tp_im[k]
                       + dp[k - 1] * prof->tp_dm[k]
                       + xB * prof->tp_bm[k];
            float m_val = em[k] * m_in;
            float i_val = ei[k] * (mp[k] * prof->tp_mi[k] + ip[k] * prof->tp_ii[k]);
            float d_val = mc[k - 1] * prof->tp_md[k] + dc[k - 1] * prof->tp_dd[k];
            mc[k] = m_val;
            ic[k] = i_val;
            dc[k] = d_val;
            e_sum += m_val * prof->tp_me[k];
            row_sum += m_val + i_val + d_val;
        }
        /* D_M -> E transition (and in local mode D_k->E = 0 except D_M->E = 1) */
        e_sum += dc[M - 1];

        xE = e_sum;
        xJ = xJ * prof->x_jj + xE * prof->x_ej;
        xC = xC * prof->x_cc + xE * prof->x_ec;
        xN = xN * prof->x_nn;
        xB = xN * prof->x_nb + xJ * prof->x_jb;

        float sc = row_sum + xE + xN + xJ + xB + xC;
        if (sc < 1.0e-30f) sc = 1.0e-30f;
        float inv_sc = 1.0f / sc;
        log_scale_sum += log((double)sc);

        for (int32_t k = 0; k < M; ++k) {
            mc[k] *= inv_sc;
            ic[k] *= inv_sc;
            dc[k] *= inv_sc;
        }
        xE *= inv_sc;
        xN *= inv_sc;
        xJ *= inv_sc;
        xB *= inv_sc;
        xC *= inv_sc;

        if (out_m) memcpy(out_m + i * row_floats, mc, row_floats * sizeof(float));
        if (out_i) memcpy(out_i + i * row_floats, ic, row_floats * sizeof(float));
        if (out_d) memcpy(out_d + i * row_floats, dc, row_floats * sizeof(float));
        if (out_scales) out_scales[i] = sc;
        if (out_x) {
            float* ox = out_x + i * 5;
            ox[0] = xE; ox[1] = xN; ox[2] = xJ; ox[3] = xB; ox[4] = xC;
        }

        float* tmp;
        tmp = mp; mp = mc; mc = tmp;
        tmp = ip; ip = ic; ic = tmp;
        tmp = dp; dp = dc; dc = tmp;
    }

    if (buf != stack_buf) free(buf);
    double end_p = (double)xC * (double)prof->x_ct;
    if (end_p <= 0.0) return NEG_INF_F;
    return (float)(log(end_p) + log_scale_sum);
}

void ifast_p7_backward_posterior_scalar(
    const ifast_p7_f32_prof_t* prof,
    const uint8_t* seq,
    size_t seq_len,
    const float* fwd_m,
    const float* fwd_i,
    const float* fwd_d,
    const float* fwd_scales,
    const float* fwd_x,
    float* out_post_m,
    float* out_post_i,
    float* out_post_b,
    float* out_post_e,
    float* out_compo
) {
    const int32_t M = prof->m_states;
    const size_t row_floats = (size_t)(prof->q_vecs * prof->width);
    if (seq_len == 0 || M <= 0) return;

    float* bm_next = (float*)calloc(row_floats, sizeof(float));
    float* bi_next = (float*)calloc(row_floats, sizeof(float));
    float* bd_next = (float*)calloc(row_floats, sizeof(float));
    float* bm_cur  = (float*)calloc(row_floats, sizeof(float));
    float* bi_cur  = (float*)calloc(row_floats, sizeof(float));
    float* bd_cur  = (float*)calloc(row_floats, sizeof(float));
    if (!bm_next || !bi_next || !bd_next || !bm_cur || !bi_cur || !bd_cur) {
        free(bm_next); free(bi_next); free(bd_next);
        free(bm_cur);  free(bi_cur);  free(bd_cur);
        return;
    }

    if (out_compo) {
        out_compo[0] = out_compo[1] = out_compo[2] = out_compo[3] = 0.0f;
    }

    /* Normalization denominator: P(seq) in scaled space = fwd_x[L].C * x_ct */
    float tot_scaled = fwd_x[seq_len * 5 + 4] * prof->x_ct;
    float inv_tot = (tot_scaled > 1.0e-35f) ? (1.0f / tot_scaled) : 0.0f;

    /* Initialize row L */
    float bC = prof->x_ct;
    float bJ = 0.0f;
    float bN = 0.0f;
    float bB = 0.0f;
    float bE = prof->x_ec * bC;

    /* At row L, no transitions to i+1 exist; only M_k -> E and D_M -> E and D_k -> D_{k+1} */
    bd_next[M - 1] = bE;
    bm_next[M - 1] = prof->tp_me[M - 1] * bE;
    bi_next[M - 1] = 0.0f;
    for (int32_t k = M - 2; k >= 0; --k) {
        bd_next[k] = prof->bp_dd[k] * bd_next[k + 1];
        bm_next[k] = prof->tp_me[k] * bE + prof->bp_md[k] * bd_next[k + 1];
        bi_next[k] = 0.0f;
    }

    /* Accumulate posteriors for row L */
    {
        size_t i = seq_len;
        const float* fm = fwd_m + i * row_floats;
        const float* fi = fwd_i + i * row_floats;
        float* pm = out_post_m ? (out_post_m + i * (size_t)(M + 1)) : NULL;
        float* pi = out_post_i ? (out_post_i + i * (size_t)(M + 1)) : NULL;
        uint8_t sym = seq[i - 1];
        float emit_p = 0.0f;
        for (int32_t k = 0; k < M; ++k) {
            float p_m = fm[k] * bm_next[k] * inv_tot;
            float p_i = fi[k] * bi_next[k] * inv_tot;
            if (pm) pm[k + 1] = p_m;
            if (pi) pi[k + 1] = p_i;
            emit_p += p_m + p_i;
        }
        if (out_post_b) out_post_b[i] = fwd_x[i * 5 + 3] * bB * inv_tot;
        if (out_post_e) out_post_e[i] = fwd_x[i * 5 + 0] * bE * inv_tot;
        if (out_compo && sym < 4) out_compo[sym] += emit_p;
    }

    /* Scale row L backward values by 1 / fwd_scales[L] */
    {
        float inv_s = 1.0f / fwd_scales[seq_len];
        for (int32_t k = 0; k < M; ++k) {
            bm_next[k] *= inv_s;
            bi_next[k] *= inv_s;
            bd_next[k] *= inv_s;
        }
        bC *= inv_s; bJ *= inv_s; bN *= inv_s; bB *= inv_s; bE *= inv_s;
    }

    /* Backward sweep i = L-1 down to 1 */
    for (size_t i = seq_len - 1; i >= 1; --i) {
        uint8_t sym_next = seq[i]; /* residue at i+1 (1-based) */
        if (sym_next > 4) sym_next = 4;
        const float* em_n = prof->em + (size_t)sym_next * row_floats;
        const float* ei_n = prof->ei + (size_t)sym_next * row_floats;

        /* B(i) = sum_k tBM(k) * em(k, x_{i+1}) * bM(i+1, k) */
        float bB_cur = 0.0f;
        for (int32_t k = 0; k < M; ++k) {
            bB_cur += prof->tp_bm[k] * em_n[k] * bm_next[k];
        }
        float bJ_cur = prof->x_jj * bJ + prof->x_jb * bB_cur;
        float bC_cur = prof->x_cc * bC;
        float bE_cur = prof->x_ec * bC_cur + prof->x_ej * bJ_cur;
        float bN_cur = prof->x_nn * bN + prof->x_nb * bB_cur;

        /* k = M - 1 */
        bd_cur[M - 1] = bE_cur;
        bm_cur[M - 1] = prof->tp_me[M - 1] * bE_cur + prof->tp_mi[M - 1] * ei_n[M - 1] * bi_next[M - 1];
        bi_cur[M - 1] = prof->tp_ii[M - 1] * ei_n[M - 1] * bi_next[M - 1];

        for (int32_t k = M - 2; k >= 0; --k) {
            float m_next_em = em_n[k + 1] * bm_next[k + 1];
            float i_next_ei = ei_n[k] * bi_next[k];
            bd_cur[k] = prof->bp_dm[k] * m_next_em + prof->bp_dd[k] * bd_cur[k + 1];
            bm_cur[k] = prof->tp_me[k] * bE_cur
                      + prof->bp_mm[k] * m_next_em
                      + prof->tp_mi[k] * i_next_ei
                      + prof->bp_md[k] * bd_cur[k + 1];
            bi_cur[k] = prof->bp_im[k] * m_next_em + prof->tp_ii[k] * i_next_ei;
        }

        /* Accumulate posteriors for row i (before scaling by 1/fwd_scales[i]) */
        const float* fm = fwd_m + i * row_floats;
        const float* fi = fwd_i + i * row_floats;
        float* pm = out_post_m ? (out_post_m + i * (size_t)(M + 1)) : NULL;
        float* pi = out_post_i ? (out_post_i + i * (size_t)(M + 1)) : NULL;
        uint8_t sym = seq[i - 1];
        float emit_p = 0.0f;
        for (int32_t k = 0; k < M; ++k) {
            float p_m = fm[k] * bm_cur[k] * inv_tot;
            float p_i = fi[k] * bi_cur[k] * inv_tot;
            if (pm) pm[k + 1] = p_m;
            if (pi) pi[k + 1] = p_i;
            emit_p += p_m + p_i;
        }
        if (out_post_b) out_post_b[i] = fwd_x[i * 5 + 3] * bB_cur * inv_tot;
        if (out_post_e) out_post_e[i] = fwd_x[i * 5 + 0] * bE_cur * inv_tot;
        if (out_compo && sym < 4) out_compo[sym] += emit_p;

        float inv_s = 1.0f / fwd_scales[i];
        for (int32_t k = 0; k < M; ++k) {
            bm_cur[k] *= inv_s;
            bi_cur[k] *= inv_s;
            bd_cur[k] *= inv_s;
        }
        bC = bC_cur * inv_s;
        bJ = bJ_cur * inv_s;
        bN = bN_cur * inv_s;
        bB = bB_cur * inv_s;
        bE = bE_cur * inv_s;

        float* tmp;
        tmp = bm_next; bm_next = bm_cur; bm_cur = tmp;
        tmp = bi_next; bi_next = bi_cur; bi_cur = tmp;
        tmp = bd_next; bd_next = bd_cur; bd_cur = tmp;
    }

    (void)fwd_d;
    free(bm_next); free(bi_next); free(bd_next);
    free(bm_cur);  free(bi_cur);  free(bd_cur);
}

float ifast_p7_viterbi_scalar(
    const ifast_p7_f32_prof_t* prof,
    const uint8_t* seq,
    size_t seq_len
) {
    const int32_t M = prof->m_states;
    const size_t row_floats = (size_t)(prof->q_vecs * prof->width);
    if (seq_len == 0 || M <= 0) return NEG_INF_F;

    float* mp = (float*)malloc(row_floats * sizeof(float));
    float* ip = (float*)malloc(row_floats * sizeof(float));
    float* dp = (float*)malloc(row_floats * sizeof(float));
    float* mc = (float*)malloc(row_floats * sizeof(float));
    float* ic = (float*)malloc(row_floats * sizeof(float));
    float* dc = (float*)malloc(row_floats * sizeof(float));
    if (!mp || !ip || !dp || !mc || !ic || !dc) {
        free(mp); free(ip); free(dp); free(mc); free(ic); free(dc);
        return NEG_INF_F;
    }
    for (int32_t k = 0; k < M; ++k) {
        mp[k] = ip[k] = dp[k] = NEG_INF_F;
    }

    float l_nn = logf(prof->x_nn > 0 ? prof->x_nn : 1e-30f);
    float l_nb = logf(prof->x_nb > 0 ? prof->x_nb : 1e-30f);
    float l_ec = logf(prof->x_ec > 0 ? prof->x_ec : 1e-30f);
    float l_ej = (prof->x_ej > 0) ? logf(prof->x_ej) : NEG_INF_F;
    float l_cc = logf(prof->x_cc > 0 ? prof->x_cc : 1e-30f);
    float l_ct = logf(prof->x_ct > 0 ? prof->x_ct : 1e-30f);
    float l_jj = (prof->x_jj > 0) ? logf(prof->x_jj) : NEG_INF_F;
    float l_jb = (prof->x_jb > 0) ? logf(prof->x_jb) : NEG_INF_F;

    float xN = 0.0f;
    float xB = l_nb;
    float xJ = NEG_INF_F;
    float xC = NEG_INF_F;

    for (size_t i = 0; i < seq_len; ++i) {
        uint8_t sym = seq[i];
        if (sym > 4) sym = 4;
        const float* em = prof->em + (size_t)sym * row_floats;
        const float* ei = prof->ei + (size_t)sym * row_floats;
        float xE = NEG_INF_F;

        for (int32_t k = 0; k < M; ++k) {
            float m_in = xB + (prof->tp_bm[k] > 0 ? logf(prof->tp_bm[k]) : NEG_INF_F);
            if (k > 0) {
                float a = mp[k - 1] + (prof->tp_mm[k] > 0 ? logf(prof->tp_mm[k]) : NEG_INF_F);
                float b = ip[k - 1] + (prof->tp_im[k] > 0 ? logf(prof->tp_im[k]) : NEG_INF_F);
                float c = dp[k - 1] + (prof->tp_dm[k] > 0 ? logf(prof->tp_dm[k]) : NEG_INF_F);
                if (a > m_in) m_in = a;
                if (b > m_in) m_in = b;
                if (c > m_in) m_in = c;
            }
            mc[k] = m_in + (em[k] > 0 ? logf(em[k]) : NEG_INF_F);

            float i_a = mp[k] + (prof->tp_mi[k] > 0 ? logf(prof->tp_mi[k]) : NEG_INF_F);
            float i_b = ip[k] + (prof->tp_ii[k] > 0 ? logf(prof->tp_ii[k]) : NEG_INF_F);
            ic[k] = (i_a > i_b ? i_a : i_b) + (ei[k] > 0 ? logf(ei[k]) : NEG_INF_F);

            if (k == 0) {
                dc[k] = NEG_INF_F;
            } else {
                float d_a = mc[k - 1] + (prof->tp_md[k] > 0 ? logf(prof->tp_md[k]) : NEG_INF_F);
                float d_b = dc[k - 1] + (prof->tp_dd[k] > 0 ? logf(prof->tp_dd[k]) : NEG_INF_F);
                dc[k] = (d_a > d_b) ? d_a : d_b;
            }

            if (prof->tp_me[k] > 0) {
                float cand = mc[k] + logf(prof->tp_me[k]);
                if (cand > xE) xE = cand;
            }
        }
        if (dc[M - 1] > xE) xE = dc[M - 1];

        float j1 = xJ + l_jj;
        float j2 = xE + l_ej;
        xJ = (j1 > j2) ? j1 : j2;

        float c1 = xC + l_cc;
        float c2 = xE + l_ec;
        xC = (c1 > c2) ? c1 : c2;

        xN = xN + l_nn;
        float b1 = xN + l_nb;
        float b2 = xJ + l_jb;
        xB = (b1 > b2) ? b1 : b2;

        float* tmp;
        tmp = mp; mp = mc; mc = tmp;
        tmp = ip; ip = ic; ic = tmp;
        tmp = dp; dp = dc; dc = tmp;
    }

    free(mp); free(ip); free(dp); free(mc); free(ic); free(dc);
    return xC + l_ct;
}

static inline int16_t sat_add_i16(int16_t a, int16_t b) {
    int32_t s = (int32_t)a + (int32_t)b;
    if (s > 32767) return 32767;
    if (s < -32768) return -32768;
    return (int16_t)s;
}

float ifast_p7_viterbi_i16_scalar(
    const ifast_p7_i16_prof_t* prof,
    const uint8_t* seq,
    size_t seq_len
) {
    const int32_t M = prof->m_states;
    if (seq_len == 0 || M <= 0) return NEG_INF_F;
    const size_t stride = (size_t)prof->q_vecs * (size_t)prof->width;
    const int16_t NEG_I16 = -32000;

    int16_t stack_buf[6144];
    int16_t* buf = ((size_t)M * 6u <= 6144u)
        ? stack_buf
        : (int16_t*)malloc((size_t)M * 6u * sizeof(int16_t));
    if (!buf) return NEG_INF_F;

    int16_t* mp = buf;
    int16_t* ip = buf + M;
    int16_t* dp = buf + 2 * M;
    int16_t* mc = buf + 3 * M;
    int16_t* ic = buf + 4 * M;
    int16_t* dc = buf + 5 * M;

    for (int32_t k = 0; k < M; ++k) {
        mp[k] = ip[k] = dp[k] = NEG_I16;
    }

    float xN = 0.0f;
    float xB = prof->l_nb;
    float xJ = NEG_INF_F;
    float xC = NEG_INF_F;

    for (size_t i = 0; i < seq_len; ++i) {
        uint8_t sym = seq[i];
        if (sym > 4) sym = 4;
        const int16_t* em = prof->em + (size_t)sym * stride;
        const int16_t* ei = prof->ei + (size_t)sym * stride;
        int16_t xb_i16 = (xB > 32000.0f) ? 32000 : ((xB < -32000.0f) ? -32000 : (int16_t)xB);
        int16_t xE_i16 = NEG_I16;

        for (int32_t k = 0; k < M; ++k) {
            int16_t m_in = sat_add_i16(xb_i16, prof->tp_bm[k]);
            if (k > 0) {
                int16_t a = sat_add_i16(mp[k - 1], prof->tp_mm[k]);
                int16_t b = sat_add_i16(ip[k - 1], prof->tp_im[k]);
                int16_t c = sat_add_i16(dp[k - 1], prof->tp_dm[k]);
                if (a > m_in) m_in = a;
                if (b > m_in) m_in = b;
                if (c > m_in) m_in = c;
            }
            mc[k] = sat_add_i16(m_in, em[k]);
            if (mc[k] > xE_i16) xE_i16 = mc[k];

            int16_t ia = sat_add_i16(mp[k], prof->tp_mi[k]);
            int16_t ib = sat_add_i16(ip[k], prof->tp_ii[k]);
            ic[k] = sat_add_i16(ia > ib ? ia : ib, ei[k]);

            if (k == 0) {
                dc[k] = NEG_I16;
            } else {
                int16_t da = sat_add_i16(mc[k - 1], prof->tp_md[k]);
                int16_t db = sat_add_i16(dc[k - 1], prof->tp_dd[k]);
                dc[k] = (da > db) ? da : db;
            }
        }
        if (dc[M - 1] > xE_i16) xE_i16 = dc[M - 1];

        float xE = (float)xE_i16;
        float j1 = xJ + prof->l_jj, j2 = xE + prof->l_ej;
        xJ = (j1 > j2) ? j1 : j2;
        float c1 = xC + prof->l_cc, c2 = xE + prof->l_ec;
        xC = (c1 > c2) ? c1 : c2;
        xN = xN + prof->l_nn;
        float b1 = xN + prof->l_nb, b2 = xJ + prof->l_jb;
        xB = (b1 > b2) ? b1 : b2;

        int16_t* tmp;
        tmp = mp; mp = mc; mc = tmp;
        tmp = ip; ip = ic; ic = tmp;
        tmp = dp; dp = dc; dc = tmp;
    }

    if (buf != stack_buf) free(buf);
    return (xC + prof->l_ct) / prof->scale_nats;
}
