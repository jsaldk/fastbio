#include "simd_kernels.h"
#include <immintrin.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#define NEG_INF_F (-1.0e30f)

static inline __m512 shift_left_1f_avx512(__m512 v, float fill) {
    __m512 vfill = _mm512_set1_ps(fill);
    __m512i idx = _mm512_set_epi32(14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0, 16);
    return _mm512_permutex2var_ps(v, idx, vfill);
}

static inline __m512 shift_right_1f_avx512(__m512 v, float fill) {
    __m512 vfill = _mm512_set1_ps(fill);
    __m512i idx = _mm512_set_epi32(16, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1);
    return _mm512_permutex2var_ps(v, idx, vfill);
}

/* Striped 16-wide AVX-512+FMA Plan-7 Forward */
float ifast_p7_forward_avx512(
    const ifast_p7_f32_prof_t* prof,
    const uint8_t* seq,
    size_t seq_len,
    float* out_m,
    float* out_i,
    float* out_d,
    float* out_scales,
    float* out_x
) {
    const int32_t Q = prof->q_vecs;
    const int32_t M = prof->m_states;
    const size_t row_floats = (size_t)Q * 16u;
    if (seq_len == 0 || Q <= 0 || M <= 0) return NEG_INF_F;

    const int32_t last_q = (M - 1) % Q;
    const int32_t last_lane = (M - 1) / Q;
    const size_t last_idx = (size_t)last_q * 16u + (size_t)last_lane;

    __m512 stack_buf[256];
    __m512* buf = ((size_t)Q * 6u <= 256u)
        ? stack_buf
        : (__m512*)aligned_alloc(64, (size_t)Q * 6u * sizeof(__m512));
    if (!buf) return NEG_INF_F;

    __m512* mp = buf;
    __m512* ip = buf + Q;
    __m512* dp = buf + 2 * Q;
    __m512* mc = buf + 3 * Q;
    __m512* ic = buf + 4 * Q;
    __m512* dc = buf + 5 * Q;

    for (int32_t q = 0; q < Q; ++q) {
        mp[q] = ip[q] = dp[q] = _mm512_setzero_ps();
    }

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
    const int is_local = (prof->glocal == 0);
    const float local_bm = is_local ? prof->tp_bm[0] : 0.0f;
    const float carry_eps = (out_m == NULL) ? 1.0e-3f : 1.0e-7f;
    const __m512 v_carry_eps = _mm512_set1_ps(carry_eps);
    const float* __restrict__ tp_mm = prof->tp_mm;
    const float* __restrict__ tp_im = prof->tp_im;
    const float* __restrict__ tp_dm = prof->tp_dm;
    const float* __restrict__ tp_bm = prof->tp_bm;
    const float* __restrict__ tp_mi = prof->tp_mi;
    const float* __restrict__ tp_ii = prof->tp_ii;
    const float* __restrict__ tp_md = prof->tp_md;
    const float* __restrict__ tp_dd = prof->tp_dd;
    const float* __restrict__ tp_me = prof->tp_me;
    const float p_jj = prof->x_jj;
    const float p_ej = prof->x_ej;
    const float p_cc = prof->x_cc;
    const float p_ec = prof->x_ec;
    const float p_nn = prof->x_nn;
    const float p_nb = prof->x_nb;
    const float p_jb = prof->x_jb;

    for (size_t i = 1; i <= seq_len; ++i) {
        uint8_t sym = seq[i - 1];
        if (sym > 4) sym = 4;
        const float* __restrict__ em = prof->em + (size_t)sym * row_floats;
        const float* __restrict__ ei = prof->ei + (size_t)sym * row_floats;

        __m512 v_xB = _mm512_set1_ps(xB);
        __m512 v_xB_bm = _mm512_set1_ps(xB * local_bm);
        __m512 v_esum = _mm512_setzero_ps();
        __m512 v_rsum = _mm512_setzero_ps();

        __m512 prev_m = shift_left_1f_avx512(mp[Q - 1], 0.0f);
        __m512 prev_i = shift_left_1f_avx512(ip[Q - 1], 0.0f);
        __m512 prev_d = shift_left_1f_avx512(dp[Q - 1], 0.0f);

        if (is_local && out_m == NULL) {
            __m512 d_prev = _mm512_setzero_ps();
            __m512 m_prev_d = _mm512_setzero_ps();
            for (int32_t q = 0; q < Q; ++q) {
                size_t off = (size_t)q * 16u;
                __m512 cur_mp = mp[q];
                __m512 cur_ip = ip[q];
                __m512 cur_dp = dp[q];

                __m512 m_in = _mm512_fmadd_ps(prev_m, _mm512_loadu_ps(tp_mm + off), v_xB_bm);
                m_in = _mm512_fmadd_ps(prev_i, _mm512_loadu_ps(tp_im + off), m_in);
                m_in = _mm512_fmadd_ps(prev_d, _mm512_loadu_ps(tp_dm + off), m_in);
                __m512 m_val = _mm512_mul_ps(m_in, _mm512_loadu_ps(em + off));

                __m512 i_in = _mm512_mul_ps(cur_mp, _mm512_loadu_ps(tp_mi + off));
                i_in = _mm512_fmadd_ps(cur_ip, _mm512_loadu_ps(tp_ii + off), i_in);
                __m512 i_val = _mm512_mul_ps(i_in, _mm512_loadu_ps(ei + off));

                __m512 d_val = _mm512_fmadd_ps(m_prev_d, _mm512_loadu_ps(tp_md + off),
                                               _mm512_mul_ps(d_prev, _mm512_loadu_ps(tp_dd + off)));

                mc[q] = m_val;
                ic[q] = i_val;
                dc[q] = d_val;
                d_prev = d_val;
                m_prev_d = m_val;
                v_esum = _mm512_add_ps(v_esum, m_val);

                prev_m = cur_mp;
                prev_i = cur_ip;
                prev_d = cur_dp;
            }
            __m512 m_wrap = shift_left_1f_avx512(mc[Q - 1], 0.0f);
            __m512 carry = _mm512_fmadd_ps(m_wrap, _mm512_loadu_ps(tp_md),
                                           _mm512_mul_ps(shift_left_1f_avx512(dc[Q - 1], 0.0f), _mm512_loadu_ps(tp_dd)));
            __m512 d0_new = _mm512_add_ps(dc[0], carry);
            dc[0] = d0_new;
            if (_mm512_cmp_ps_mask(carry, _mm512_mul_ps(d0_new, v_carry_eps), _CMP_GT_OQ) != 0) {
                for (int pass = 0; pass < 2; ++pass) {
                    int reached_end = 1;
                    int32_t q_start = (pass == 0) ? 1 : 0;
                    for (int32_t q = q_start; q < Q; ++q) {
                        size_t off = (size_t)q * 16u;
                        __m512 add_d = _mm512_mul_ps(carry, _mm512_loadu_ps(tp_dd + off));
                        __m512 new_d = _mm512_add_ps(dc[q], add_d);
                        __m512 thr = _mm512_mul_ps(new_d, v_carry_eps);
                        __mmask16 mask = _mm512_cmp_ps_mask(add_d, thr, _CMP_GT_OQ);
                        dc[q] = new_d;
                        carry = add_d;
                        if (mask == 0) {
                            reached_end = 0;
                            break;
                        }
                    }
                    if (!reached_end) break;
                    carry = shift_left_1f_avx512(carry, 0.0f);
                }
            }
        } else {
            for (int32_t q = 0; q < Q; ++q) {
                size_t off = (size_t)q * 16u;
                __m512 cur_mp = mp[q];
                __m512 cur_ip = ip[q];
                __m512 cur_dp = dp[q];

                __m512 m_in = _mm512_mul_ps(v_xB, _mm512_loadu_ps(tp_bm + off));
                m_in = _mm512_fmadd_ps(prev_m, _mm512_loadu_ps(tp_mm + off), m_in);
                m_in = _mm512_fmadd_ps(prev_i, _mm512_loadu_ps(tp_im + off), m_in);
                m_in = _mm512_fmadd_ps(prev_d, _mm512_loadu_ps(tp_dm + off), m_in);
                __m512 m_val = _mm512_mul_ps(m_in, _mm512_loadu_ps(em + off));

                __m512 i_in = _mm512_mul_ps(cur_mp, _mm512_loadu_ps(tp_mi + off));
                i_in = _mm512_fmadd_ps(cur_ip, _mm512_loadu_ps(tp_ii + off), i_in);
                __m512 i_val = _mm512_mul_ps(i_in, _mm512_loadu_ps(ei + off));

                mc[q] = m_val;
                ic[q] = i_val;
                v_esum = _mm512_fmadd_ps(m_val, _mm512_loadu_ps(tp_me + off), v_esum);
                v_rsum = _mm512_add_ps(v_rsum, _mm512_add_ps(m_val, i_val));

                prev_m = cur_mp;
                prev_i = cur_ip;
                prev_d = cur_dp;
            }

            __m512 d_prev = _mm512_setzero_ps();
            __m512 m_prev_d = shift_left_1f_avx512(mc[Q - 1], 0.0f);
            for (int32_t q = 0; q < Q; ++q) {
                size_t off = (size_t)q * 16u;
                __m512 d_val = _mm512_fmadd_ps(m_prev_d, _mm512_loadu_ps(tp_md + off),
                                               _mm512_mul_ps(d_prev, _mm512_loadu_ps(tp_dd + off)));
                dc[q] = d_val;
                d_prev = d_val;
                m_prev_d = mc[q];
            }
            __m512 carry = shift_left_1f_avx512(dc[Q - 1], 0.0f);
            int max_passes = (out_m == NULL) ? 2 : 15;
            for (int pass = 0; pass < max_passes; ++pass) {
                int reached_end = 1;
                for (int32_t q = 0; q < Q; ++q) {
                    size_t off = (size_t)q * 16u;
                    __m512 add_d = _mm512_mul_ps(carry, _mm512_loadu_ps(tp_dd + off));
                    __m512 new_d = _mm512_add_ps(dc[q], add_d);
                    __m512 thr = _mm512_mul_ps(new_d, v_carry_eps);
                    __mmask16 mask = _mm512_cmp_ps_mask(add_d, thr, _CMP_GT_OQ);
                    dc[q] = new_d;
                    carry = add_d;
                    if (mask == 0) {
                        reached_end = 0;
                        break;
                    }
                }
                if (!reached_end) break;
                carry = shift_left_1f_avx512(carry, 0.0f);
            }
        }

        float d_last = ((const float*)dc)[last_idx];
        float e_sum = _mm512_reduce_add_ps(v_esum) + d_last;

        xE = e_sum;
        xJ = xJ * p_jj + xE * p_ej;
        xC = xC * p_cc + xE * p_ec;
        xN = xN * p_nn;
        xB = xN * p_nb + xJ * p_jb;

        if (out_m != NULL) {
            for (int32_t q = 0; q < Q; ++q) {
                v_rsum = _mm512_add_ps(v_rsum, dc[q]);
            }
            float row_sum = _mm512_reduce_add_ps(v_rsum);
            float sc = row_sum + xE + xN + xJ + xB + xC;
            if (sc < 1.0e-30f) sc = 1.0e-30f;
            float inv_sc = 1.0f / sc;
            log_scale_sum += log((double)sc);
            __m512 v_inv = _mm512_set1_ps(inv_sc);

            for (int32_t q = 0; q < Q; ++q) {
                mc[q] = _mm512_mul_ps(mc[q], v_inv);
                ic[q] = _mm512_mul_ps(ic[q], v_inv);
                dc[q] = _mm512_mul_ps(dc[q], v_inv);
            }
            xE *= inv_sc; xN *= inv_sc; xJ *= inv_sc; xB *= inv_sc; xC *= inv_sc;

            memcpy(out_m + i * row_floats, mc, row_floats * sizeof(float));
            if (out_i) memcpy(out_i + i * row_floats, ic, row_floats * sizeof(float));
            if (out_d) memcpy(out_d + i * row_floats, dc, row_floats * sizeof(float));
            if (out_scales) out_scales[i] = sc;
            if (out_x) {
                float* ox = out_x + i * 5;
                ox[0] = xE; ox[1] = xN; ox[2] = xJ; ox[3] = xB; ox[4] = xC;
            }
        } else {
            float mag = xE + xN + xJ + xB + xC;
            if ((i & 15u) == 0u || mag > 1.0e12f || mag < 1.0e-12f) {
                __m512 svec = _mm512_setzero_ps();
                for (int32_t q = 0; q < Q; ++q) {
                    svec = _mm512_add_ps(svec, _mm512_add_ps(mc[q], _mm512_add_ps(ic[q], dc[q])));
                }
                float sc = _mm512_reduce_add_ps(svec) + mag;
                if (sc < 1.0e-30f) sc = 1.0e-30f;
                float inv_sc = 1.0f / sc;
                log_scale_sum += log((double)sc);
                __m512 v_inv = _mm512_set1_ps(inv_sc);
                for (int32_t q = 0; q < Q; ++q) {
                    mc[q] = _mm512_mul_ps(mc[q], v_inv);
                    ic[q] = _mm512_mul_ps(ic[q], v_inv);
                    dc[q] = _mm512_mul_ps(dc[q], v_inv);
                }
                xE *= inv_sc; xN *= inv_sc; xJ *= inv_sc; xB *= inv_sc; xC *= inv_sc;
            }
        }

        __m512* tmp;
        tmp = mp; mp = mc; mc = tmp;
        tmp = ip; ip = ic; ic = tmp;
        tmp = dp; dp = dc; dc = tmp;
    }

    if (buf != stack_buf) free(buf);
    double end_p = (double)xC * (double)prof->x_ct;
    if (end_p <= 0.0) return NEG_INF_F;
    return (float)(log(end_p) + log_scale_sum);
}

void ifast_p7_backward_posterior_avx512(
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
    const int32_t Q = prof->q_vecs;
    const int32_t M = prof->m_states;
    const size_t row_floats = (size_t)Q * 16u;
    if (seq_len == 0 || Q <= 0 || M <= 0) return;

    const int32_t last_q = (M - 1) % Q;
    const int32_t last_lane = (M - 1) / Q;
    const size_t last_idx = (size_t)last_q * 16u + (size_t)last_lane;

    __m512 stack_buf[256];
    __m512* buf = ((size_t)Q * 6u <= 256u)
        ? stack_buf
        : (__m512*)aligned_alloc(64, (size_t)Q * 6u * sizeof(__m512));
    if (!buf) return;

    __m512* bmn = buf;
    __m512* bin = buf + Q;
    __m512* bdn = buf + 2 * Q;
    __m512* bmc = buf + 3 * Q;
    __m512* bic = buf + 4 * Q;
    __m512* bdc = buf + 5 * Q;

    if (out_compo) {
        out_compo[0] = out_compo[1] = out_compo[2] = out_compo[3] = 0.0f;
    }

    float tot_scaled = fwd_x[seq_len * 5 + 4] * prof->x_ct;
    float inv_tot = (tot_scaled > 1.0e-35f) ? (1.0f / tot_scaled) : 0.0f;

    float bC = prof->x_ct;
    float bJ = 0.0f;
    float bN = 0.0f;
    float bB = 0.0f;
    float bE = prof->x_ec * bC;

    for (int32_t q = 0; q < Q; ++q) {
        bmn[q] = bin[q] = bdn[q] = _mm512_setzero_ps();
    }
    {
        __m512 d_next = _mm512_setzero_ps();
        for (int32_t q = Q - 1; q >= 0; --q) {
            size_t off = (size_t)q * 16u;
            __m512 val = _mm512_mul_ps(_mm512_loadu_ps(prof->bp_dd + off), d_next);
            if (q == last_q) {
                float tmp[16];
                _mm512_storeu_ps(tmp, val);
                tmp[last_lane] += bE;
                val = _mm512_loadu_ps(tmp);
            }
            bdn[q] = val;
            d_next = val;
        }
        __m512 carry = shift_right_1f_avx512(bdn[0], 0.0f);
        for (int pass = 0; pass < 15; ++pass) {
            int reached_end = 1;
            for (int32_t q = Q - 1; q >= 0; --q) {
                size_t off = (size_t)q * 16u;
                __m512 add_d = _mm512_mul_ps(_mm512_loadu_ps(prof->bp_dd + off), carry);
                __m512 new_d = _mm512_add_ps(bdn[q], add_d);
                __m512 thr = _mm512_mul_ps(new_d, _mm512_set1_ps(1.0e-7f));
                __mmask16 mask = _mm512_cmp_ps_mask(add_d, thr, _CMP_GT_OQ);
                bdn[q] = new_d;
                carry = add_d;
                if (mask == 0) {
                    reached_end = 0;
                    break;
                }
            }
            if (!reached_end) break;
            carry = shift_right_1f_avx512(carry, 0.0f);
        }
    }
    __m512 v_bE = _mm512_set1_ps(bE);
    {
        __m512 d_next = shift_right_1f_avx512(bdn[0], 0.0f);
        for (int32_t q = Q - 1; q >= 0; --q) {
            size_t off = (size_t)q * 16u;
            bmn[q] = _mm512_fmadd_ps(_mm512_loadu_ps(prof->bp_md + off), d_next,
                                     _mm512_mul_ps(_mm512_loadu_ps(prof->tp_me + off), v_bE));
            d_next = bdn[q];
        }
    }

    #define ACCUM_POST512(ROW_I, BM_ARR, BI_ARR, BB_VAL, BE_VAL) do { \
        const float* fm = fwd_m + (ROW_I) * row_floats; \
        const float* fi = fwd_i + (ROW_I) * row_floats; \
        const float* bm_f = (const float*)(BM_ARR); \
        const float* bi_f = (const float*)(BI_ARR); \
        float* pm = out_post_m ? (out_post_m + (ROW_I) * (size_t)(M + 1)) : NULL; \
        float* pi = out_post_i ? (out_post_i + (ROW_I) * (size_t)(M + 1)) : NULL; \
        uint8_t sym_r = seq[(ROW_I) - 1]; \
        float emit_p = 0.0f; \
        for (int32_t q = 0; q < Q; ++q) { \
            size_t off = (size_t)q * 16u; \
            for (int32_t lane = 0; lane < 16; ++lane) { \
                int32_t k = lane * Q + q; \
                if (k < M) { \
                    float p_m = fm[off + (size_t)lane] * bm_f[off + (size_t)lane] * inv_tot; \
                    float p_i = fi[off + (size_t)lane] * bi_f[off + (size_t)lane] * inv_tot; \
                    if (pm) pm[k + 1] = p_m; \
                    if (pi) pi[k + 1] = p_i; \
                    emit_p += p_m + p_i; \
                } \
            } \
        } \
        if (out_post_b) out_post_b[(ROW_I)] = fwd_x[(ROW_I) * 5 + 3] * (BB_VAL) * inv_tot; \
        if (out_post_e) out_post_e[(ROW_I)] = fwd_x[(ROW_I) * 5 + 0] * (BE_VAL) * inv_tot; \
        if (out_compo && sym_r < 4) out_compo[sym_r] += emit_p; \
    } while (0)

    ACCUM_POST512(seq_len, bmn, bin, bB, bE);

    {
        float inv_s = 1.0f / fwd_scales[seq_len];
        __m512 v_invs = _mm512_set1_ps(inv_s);
        for (int32_t q = 0; q < Q; ++q) {
            bmn[q] = _mm512_mul_ps(bmn[q], v_invs);
            bin[q] = _mm512_mul_ps(bin[q], v_invs);
            bdn[q] = _mm512_mul_ps(bdn[q], v_invs);
        }
        bC *= inv_s; bJ *= inv_s; bN *= inv_s; bB *= inv_s; bE *= inv_s;
    }

    for (size_t i = seq_len - 1; i >= 1; --i) {
        uint8_t sym_next = seq[i];
        if (sym_next > 4) sym_next = 4;
        const float* em_n = prof->em + (size_t)sym_next * row_floats;
        const float* ei_n = prof->ei + (size_t)sym_next * row_floats;

        __m512 v_bB = _mm512_setzero_ps();
        for (int32_t q = 0; q < Q; ++q) {
            size_t off = (size_t)q * 16u;
            __m512 me = _mm512_mul_ps(_mm512_loadu_ps(em_n + off), bmn[q]);
            v_bB = _mm512_fmadd_ps(_mm512_loadu_ps(prof->tp_bm + off), me, v_bB);
            bdn[q] = me;
            bic[q] = _mm512_mul_ps(_mm512_loadu_ps(ei_n + off), bin[q]);
        }

        float bB_cur = _mm512_reduce_add_ps(v_bB);
        float bJ_cur = prof->x_jj * bJ + prof->x_jb * bB_cur;
        float bC_cur = prof->x_cc * bC;
        float bE_cur = prof->x_ec * bC_cur + prof->x_ej * bJ_cur;
        float bN_cur = prof->x_nn * bN + prof->x_nb * bB_cur;

        {
            __m512 me_next = shift_right_1f_avx512(bdn[0], 0.0f);
            __m512 d_next = _mm512_setzero_ps();
            for (int32_t q = Q - 1; q >= 0; --q) {
                size_t off = (size_t)q * 16u;
                __m512 val = _mm512_fmadd_ps(_mm512_loadu_ps(prof->bp_dm + off), me_next,
                                             _mm512_mul_ps(_mm512_loadu_ps(prof->bp_dd + off), d_next));
                if (q == last_q) {
                    float tmp[16];
                    _mm512_storeu_ps(tmp, val);
                    tmp[last_lane] += bE_cur;
                    val = _mm512_loadu_ps(tmp);
                }
                bdc[q] = val;
                d_next = val;
                me_next = bdn[q];
            }
            __m512 carry = shift_right_1f_avx512(bdc[0], 0.0f);
            for (int pass = 0; pass < 15; ++pass) {
                int reached_end = 1;
                for (int32_t q = Q - 1; q >= 0; --q) {
                    size_t off = (size_t)q * 16u;
                    __m512 add_d = _mm512_mul_ps(_mm512_loadu_ps(prof->bp_dd + off), carry);
                    __m512 new_d = _mm512_add_ps(bdc[q], add_d);
                    __m512 thr = _mm512_mul_ps(new_d, _mm512_set1_ps(1.0e-7f));
                    __mmask16 mask = _mm512_cmp_ps_mask(add_d, thr, _CMP_GT_OQ);
                    bdc[q] = new_d;
                    carry = add_d;
                    if (mask == 0) {
                        reached_end = 0;
                        break;
                    }
                }
                if (!reached_end) break;
                carry = shift_right_1f_avx512(carry, 0.0f);
            }
        }

        {
            __m512 v_bEc = _mm512_set1_ps(bE_cur);
            __m512 me_next = shift_right_1f_avx512(bdn[0], 0.0f);
            __m512 d_next = shift_right_1f_avx512(bdc[0], 0.0f);
            for (int32_t q = Q - 1; q >= 0; --q) {
                size_t off = (size_t)q * 16u;
                __m512 ie_cur = bic[q];
                __m512 bm_v = _mm512_mul_ps(_mm512_loadu_ps(prof->tp_me + off), v_bEc);
                bm_v = _mm512_fmadd_ps(_mm512_loadu_ps(prof->bp_mm + off), me_next, bm_v);
                bm_v = _mm512_fmadd_ps(_mm512_loadu_ps(prof->tp_mi + off), ie_cur, bm_v);
                bm_v = _mm512_fmadd_ps(_mm512_loadu_ps(prof->bp_md + off), d_next, bm_v);
                bmc[q] = bm_v;

                __m512 bi_v = _mm512_mul_ps(_mm512_loadu_ps(prof->bp_im + off), me_next);
                bi_v = _mm512_fmadd_ps(_mm512_loadu_ps(prof->tp_ii + off), ie_cur, bi_v);
                bic[q] = bi_v;

                me_next = bdn[q];
                d_next = bdc[q];
            }
        }

        ACCUM_POST512(i, bmc, bic, bB_cur, bE_cur);

        float inv_s = 1.0f / fwd_scales[i];
        __m512 v_invs = _mm512_set1_ps(inv_s);
        for (int32_t q = 0; q < Q; ++q) {
            bmc[q] = _mm512_mul_ps(bmc[q], v_invs);
            bic[q] = _mm512_mul_ps(bic[q], v_invs);
            bdc[q] = _mm512_mul_ps(bdc[q], v_invs);
        }
        bC = bC_cur * inv_s; bJ = bJ_cur * inv_s; bN = bN_cur * inv_s; bB = bB_cur * inv_s; bE = bE_cur * inv_s;

        __m512* tmp;
        tmp = bmn; bmn = bmc; bmc = tmp;
        tmp = bin; bin = bic; bic = tmp;
        tmp = bdn; bdn = bdc; bdc = tmp;
    }

    #undef ACCUM_POST512
    (void)fwd_d;
    if (buf != stack_buf) free(buf);
}

float ifast_p7_viterbi_avx512(
    const ifast_p7_f32_prof_t* prof,
    const uint8_t* seq,
    size_t seq_len
) {
    const int32_t Q = prof->q_vecs;
    const int32_t M = prof->m_states;
    const size_t row_floats = (size_t)Q * 16u;
    if (seq_len == 0 || Q <= 0 || M <= 0) return NEG_INF_F;

    float* lbuf = (float*)aligned_alloc(64, row_floats * 19u * sizeof(float));
    if (!lbuf) return NEG_INF_F;

    float* l_mm = lbuf + row_floats * 0;
    float* l_im = lbuf + row_floats * 1;
    float* l_dm = lbuf + row_floats * 2;
    float* l_bm = lbuf + row_floats * 3;
    float* l_mi = lbuf + row_floats * 4;
    float* l_ii = lbuf + row_floats * 5;
    float* l_md = lbuf + row_floats * 6;
    float* l_dd = lbuf + row_floats * 7;
    float* l_me = lbuf + row_floats * 8;
    float* l_em = lbuf + row_floats * 9;
    float* l_ei = lbuf + row_floats * 14;

    #define PLOG(x) ((x) > 0.0f ? logf(x) : NEG_INF_F)
    for (size_t idx = 0; idx < row_floats; ++idx) {
        l_mm[idx] = PLOG(prof->tp_mm[idx]);
        l_im[idx] = PLOG(prof->tp_im[idx]);
        l_dm[idx] = PLOG(prof->tp_dm[idx]);
        l_bm[idx] = PLOG(prof->tp_bm[idx]);
        l_mi[idx] = PLOG(prof->tp_mi[idx]);
        l_ii[idx] = PLOG(prof->tp_ii[idx]);
        l_md[idx] = PLOG(prof->tp_md[idx]);
        l_dd[idx] = PLOG(prof->tp_dd[idx]);
        l_me[idx] = PLOG(prof->tp_me[idx]);
    }
    for (size_t idx = 0; idx < row_floats * 5; ++idx) {
        l_em[idx] = PLOG(prof->em[idx]);
        l_ei[idx] = PLOG(prof->ei[idx]);
    }
    float l_nn = PLOG(prof->x_nn), l_nb = PLOG(prof->x_nb), l_ec = PLOG(prof->x_ec), l_ej = PLOG(prof->x_ej);
    float l_cc = PLOG(prof->x_cc), l_ct = PLOG(prof->x_ct), l_jj = PLOG(prof->x_jj), l_jb = PLOG(prof->x_jb);
    #undef PLOG

    __m512* dp = (__m512*)aligned_alloc(64, (size_t)Q * 6u * sizeof(__m512));
    if (!dp) { free(lbuf); return NEG_INF_F; }
    __m512 v_neginf = _mm512_set1_ps(NEG_INF_F);
    __m512* mp = dp;
    __m512* ip = dp + Q;
    __m512* d_p = dp + 2 * Q;
    __m512* mc = dp + 3 * Q;
    __m512* ic = dp + 4 * Q;
    __m512* dc = dp + 5 * Q;

    for (int32_t q = 0; q < Q; ++q) mp[q] = ip[q] = d_p[q] = v_neginf;

    const int32_t last_q = (M - 1) % Q;
    const int32_t last_lane = (M - 1) / Q;
    const size_t last_idx = (size_t)last_q * 16u + (size_t)last_lane;

    float xN = 0.0f, xB = l_nb, xJ = NEG_INF_F, xC = NEG_INF_F;

    for (size_t i = 0; i < seq_len; ++i) {
        uint8_t sym = seq[i];
        if (sym > 4) sym = 4;
        const float* em = l_em + (size_t)sym * row_floats;
        const float* ei = l_ei + (size_t)sym * row_floats;

        __m512 v_xB = _mm512_set1_ps(xB);
        __m512 v_emax = v_neginf;
        __m512 prev_m = shift_left_1f_avx512(mp[Q - 1], NEG_INF_F);
        __m512 prev_i = shift_left_1f_avx512(ip[Q - 1], NEG_INF_F);
        __m512 prev_d = shift_left_1f_avx512(d_p[Q - 1], NEG_INF_F);

        for (int32_t q = 0; q < Q; ++q) {
            size_t off = (size_t)q * 16u;
            __m512 m_in = _mm512_add_ps(v_xB, _mm512_loadu_ps(l_bm + off));
            m_in = _mm512_max_ps(m_in, _mm512_add_ps(prev_m, _mm512_loadu_ps(l_mm + off)));
            m_in = _mm512_max_ps(m_in, _mm512_add_ps(prev_i, _mm512_loadu_ps(l_im + off)));
            m_in = _mm512_max_ps(m_in, _mm512_add_ps(prev_d, _mm512_loadu_ps(l_dm + off)));
            mc[q] = _mm512_add_ps(m_in, _mm512_loadu_ps(em + off));

            __m512 i_in = _mm512_max_ps(_mm512_add_ps(mp[q], _mm512_loadu_ps(l_mi + off)),
                                        _mm512_add_ps(ip[q], _mm512_loadu_ps(l_ii + off)));
            ic[q] = _mm512_add_ps(i_in, _mm512_loadu_ps(ei + off));

            v_emax = _mm512_max_ps(v_emax, _mm512_add_ps(mc[q], _mm512_loadu_ps(l_me + off)));
            prev_m = mp[q]; prev_i = ip[q]; prev_d = d_p[q];
        }

        __m512 m_prev = shift_left_1f_avx512(mc[Q - 1], NEG_INF_F);
        __m512 d_prev = v_neginf;
        for (int32_t q = 0; q < Q; ++q) {
            size_t off = (size_t)q * 16u;
            dc[q] = _mm512_max_ps(_mm512_add_ps(m_prev, _mm512_loadu_ps(l_md + off)),
                                  _mm512_add_ps(d_prev, _mm512_loadu_ps(l_dd + off)));
            d_prev = dc[q]; m_prev = mc[q];
        }
        for (int pass = 0; pass < 15; ++pass) {
            __m512 carry = shift_left_1f_avx512(dc[Q - 1], NEG_INF_F);
            int changed = 0;
            for (int32_t q = 0; q < Q; ++q) {
                size_t off = (size_t)q * 16u;
                __m512 cand = _mm512_add_ps(carry, _mm512_loadu_ps(l_dd + off));
                __mmask16 mask = _mm512_cmp_ps_mask(cand, dc[q], _CMP_GT_OQ);
                if (mask == 0) {
                    if (q > 0 || pass > 0) break;
                } else {
                    dc[q] = _mm512_max_ps(dc[q], cand);
                    changed = 1;
                }
                carry = dc[q];
            }
            if (!changed) break;
        }

        float xE = _mm512_reduce_max_ps(v_emax);
        float d_last = ((const float*)dc)[last_idx];
        if (d_last > xE) xE = d_last;

        float j1 = xJ + l_jj, j2 = xE + l_ej;
        xJ = (j1 > j2) ? j1 : j2;
        float c1 = xC + l_cc, c2 = xE + l_ec;
        xC = (c1 > c2) ? c1 : c2;
        xN = xN + l_nn;
        float b1 = xN + l_nb, b2 = xJ + l_jb;
        xB = (b1 > b2) ? b1 : b2;

        __m512* tmp;
        tmp = mp; mp = mc; mc = tmp;
        tmp = ip; ip = ic; ic = tmp;
        tmp = d_p; d_p = dc; dc = tmp;
    }

    free(dp);
    free(lbuf);
    return xC + l_ct;
}

static inline __m512i shift_left_1i16_avx512(__m512i v, __m512i vfill) {
    __m512i lane_idx = _mm512_set_epi32(11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0, 16, 16, 16, 16);
    __m512i prev_lane = _mm512_permutex2var_epi32(v, lane_idx, vfill);
    return _mm512_alignr_epi8(v, prev_lane, 14);
}

static inline int16_t hmax_epi16_avx512(__m512i v) {
    __m256i m256 = _mm256_max_epi16(_mm512_castsi512_si256(v), _mm512_extracti64x4_epi64(v, 1));
    __m128i m = _mm_max_epi16(_mm256_castsi256_si128(m256), _mm256_extracti128_si256(m256, 1));
    m = _mm_max_epi16(m, _mm_srli_si128(m, 8));
    m = _mm_max_epi16(m, _mm_srli_si128(m, 4));
    m = _mm_max_epi16(m, _mm_srli_si128(m, 2));
    return (int16_t)_mm_extract_epi16(m, 0);
}

/* 32-wide striped i16 AVX-512 Local Viterbi filter */
float ifast_p7_viterbi_i16_avx512(
    const ifast_p7_i16_prof_t* prof,
    const uint8_t* seq,
    size_t seq_len
) {
    const int32_t Q = prof->q_vecs;
    const int32_t M = prof->m_states;
    if (seq_len == 0 || Q <= 0 || M <= 0) return NEG_INF_F;

    const size_t row_elems = (size_t)Q * 32u;
    const int32_t last_q = (M - 1) % Q;
    const int32_t last_lane = (M - 1) / Q;
    const size_t last_idx = (size_t)last_q * 32u + (size_t)last_lane;
    const __m512i v_neginf = _mm512_set1_epi16(-32000);

    __m512i stack_buf[256];
    __m512i* dp = ((size_t)Q * 6u <= 256u)
        ? stack_buf
        : (__m512i*)aligned_alloc(64, (size_t)Q * 6u * sizeof(__m512i));
    if (!dp) return NEG_INF_F;

    __m512i* mp = dp;
    __m512i* ip = dp + Q;
    __m512i* d_p = dp + 2 * Q;
    __m512i* mc = dp + 3 * Q;
    __m512i* ic = dp + 4 * Q;
    __m512i* dc = dp + 5 * Q;

    for (int32_t q = 0; q < Q; ++q) {
        mp[q] = ip[q] = d_p[q] = v_neginf;
    }

    float xN = 0.0f;
    float xB = prof->l_nb;
    float xJ = NEG_INF_F;
    float xC = NEG_INF_F;

    for (size_t i = 0; i < seq_len; ++i) {
        uint8_t sym = seq[i];
        if (sym > 4) sym = 4;
        const int16_t* em = prof->em + (size_t)sym * row_elems;
        const int16_t* ei = prof->ei + (size_t)sym * row_elems;

        int16_t xb_i16 = (xB > 32000.0f) ? 32000 : ((xB < -32000.0f) ? -32000 : (int16_t)xB);
        __m512i v_xB = _mm512_set1_epi16(xb_i16);
        __m512i v_emax = v_neginf;

        __m512i prev_m = shift_left_1i16_avx512(mp[Q - 1], v_neginf);
        __m512i prev_i = shift_left_1i16_avx512(ip[Q - 1], v_neginf);
        __m512i prev_d = shift_left_1i16_avx512(d_p[Q - 1], v_neginf);

        for (int32_t q = 0; q < Q; ++q) {
            size_t off = (size_t)q * 32u;
            __m512i m_in = _mm512_adds_epi16(v_xB, _mm512_loadu_si512((const void*)(prof->tp_bm + off)));
            m_in = _mm512_max_epi16(m_in, _mm512_adds_epi16(prev_m, _mm512_loadu_si512((const void*)(prof->tp_mm + off))));
            m_in = _mm512_max_epi16(m_in, _mm512_adds_epi16(prev_i, _mm512_loadu_si512((const void*)(prof->tp_im + off))));
            m_in = _mm512_max_epi16(m_in, _mm512_adds_epi16(prev_d, _mm512_loadu_si512((const void*)(prof->tp_dm + off))));
            __m512i m_val = _mm512_adds_epi16(m_in, _mm512_loadu_si512((const void*)(em + off)));
            mc[q] = m_val;
            v_emax = _mm512_max_epi16(v_emax, m_val);

            __m512i i_in = _mm512_max_epi16(
                _mm512_adds_epi16(mp[q], _mm512_loadu_si512((const void*)(prof->tp_mi + off))),
                _mm512_adds_epi16(ip[q], _mm512_loadu_si512((const void*)(prof->tp_ii + off)))
            );
            ic[q] = _mm512_adds_epi16(i_in, _mm512_loadu_si512((const void*)(ei + off)));

            prev_m = mp[q]; prev_i = ip[q]; prev_d = d_p[q];
        }

        __m512i m_prev = shift_left_1i16_avx512(mc[Q - 1], v_neginf);
        __m512i d_prev = v_neginf;
        for (int32_t q = 0; q < Q; ++q) {
            size_t off = (size_t)q * 32u;
            dc[q] = _mm512_max_epi16(
                _mm512_adds_epi16(m_prev, _mm512_loadu_si512((const void*)(prof->tp_md + off))),
                _mm512_adds_epi16(d_prev, _mm512_loadu_si512((const void*)(prof->tp_dd + off)))
            );
            d_prev = dc[q]; m_prev = mc[q];
        }
        for (int pass = 0; pass < 4; ++pass) {
            __m512i carry = shift_left_1i16_avx512(dc[Q - 1], v_neginf);
            int changed = 0;
            for (int32_t q = 0; q < Q; ++q) {
                size_t off = (size_t)q * 32u;
                __m512i cand = _mm512_adds_epi16(carry, _mm512_loadu_si512((const void*)(prof->tp_dd + off)));
                __mmask32 mask = _mm512_cmpgt_epi16_mask(cand, dc[q]);
                if (mask == 0) {
                    if (q > 0 || pass > 0) break;
                } else {
                    dc[q] = _mm512_max_epi16(dc[q], cand);
                    changed = 1;
                }
                carry = dc[q];
            }
            if (!changed) break;
        }

        int16_t xE_i16 = hmax_epi16_avx512(v_emax);
        int16_t d_last = ((const int16_t*)dc)[last_idx];
        if (d_last > xE_i16) xE_i16 = d_last;

        float xE = (float)xE_i16;
        float j1 = xJ + prof->l_jj, j2 = xE + prof->l_ej;
        xJ = (j1 > j2) ? j1 : j2;
        float c1 = xC + prof->l_cc, c2 = xE + prof->l_ec;
        xC = (c1 > c2) ? c1 : c2;
        xN = xN + prof->l_nn;
        float b1 = xN + prof->l_nb, b2 = xJ + prof->l_jb;
        xB = (b1 > b2) ? b1 : b2;

        __m512i* tmp;
        tmp = mp; mp = mc; mc = tmp;
        tmp = ip; ip = ic; ic = tmp;
        tmp = d_p; d_p = dc; dc = tmp;
    }

    if (dp != stack_buf) free(dp);
    return (xC + prof->l_ct) / prof->scale_nats;
}
