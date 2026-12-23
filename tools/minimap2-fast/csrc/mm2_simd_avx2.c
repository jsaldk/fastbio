#include "mm2_simd.h"
#include <immintrin.h>

static inline __m256i avx2_div100_epu32(__m256i v) {
    /* Exact v / 100 for 0 <= v <= 2^31-1 using 0x51EB851F >> 37 */
    const __m256i magic = _mm256_set1_epi32((int32_t)0x51EB851Fu);
    __m256i even = _mm256_srli_epi64(_mm256_mul_epu32(v, magic), 37);
    __m256i odd_in = _mm256_srli_epi64(v, 32);
    __m256i odd = _mm256_srli_epi64(_mm256_mul_epu32(odd_in, magic), 37);
    odd = _mm256_slli_epi64(odd, 32);
    return _mm256_blend_epi32(even, odd, 0xAA);
}

static inline __m256i avx2_ilog2_pos_epi32(__m256i dd) {
    /* Exact floor(log2(dd)) for 1 <= dd <= 16777215 via IEEE-754 float32 exponent */
    __m256 f = _mm256_cvtepi32_ps(dd);
    __m256i bits = _mm256_castps_si256(f);
    return _mm256_sub_epi32(_mm256_srli_epi32(bits, 23), _mm256_set1_epi32(127));
}

void mm2_chain_dp_avx2(
    const uint64_t* rid_rev,
    const int32_t* x,
    const int32_t* y,
    const int32_t* w,
    int32_t n,
    const Mm2ChainParams* p,
    int32_t* out_f,
    int32_t* out_p
) {
    const int32_t max_dx = p->max_dist_x;
    const int32_t max_dy = p->max_dist_y;
    const int32_t bw = p->bw;
    const int32_t max_iter = p->max_iter;
    const int32_t avg_span = p->avg_span_num;

    const __m256i v_zero = _mm256_setzero_si256();
    const __m256i v_max_dy = _mm256_set1_epi32(max_dy);
    const __m256i v_bw = _mm256_set1_epi32(bw);
    const __m256i v_avg = _mm256_set1_epi32(avg_span);
    const __m256i v_ninf = _mm256_set1_epi32(MM2_NEG_INF);
    const __m256i v_step = _mm256_set1_epi32(8);
    const __m256i v_ramp = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);

    int32_t j_start = 0;
    for (int32_t i = 0; i < n; ++i) {
        const uint64_t rr_i = rid_rev[i];
        const int32_t xi = x[i];
        const int32_t yi = y[i];
        const int32_t wi = w[i];

        while (j_start < i && (rid_rev[j_start] != rr_i || xi - x[j_start] > max_dx)) {
            ++j_start;
        }
        int32_t lo = i - max_iter;
        if (lo < j_start) lo = j_start;

        int32_t best_sc = MM2_NEG_INF;
        int32_t best_j = -1;

        int32_t j = lo;
        if (i - lo >= 8) {
            const __m256i v_xi = _mm256_set1_epi32(xi);
            const __m256i v_yi = _mm256_set1_epi32(yi);
            const __m256i v_wi = _mm256_set1_epi32(wi);
            __m256i v_best_sc = v_ninf;
            __m256i v_best_j = _mm256_set1_epi32(-1);
            __m256i v_j = _mm256_add_epi32(_mm256_set1_epi32(j), v_ramp);

            for (; j + 8 <= i; j += 8) {
                __m256i v_dx = _mm256_sub_epi32(v_xi, _mm256_loadu_si256((const __m256i*)(x + j)));
                __m256i v_dy = _mm256_sub_epi32(v_yi, _mm256_loadu_si256((const __m256i*)(y + j)));

                __m256i m_dx = _mm256_cmpgt_epi32(v_dx, v_zero);
                __m256i m_dy1 = _mm256_cmpgt_epi32(v_dy, v_zero);
                __m256i m_dy2 = _mm256_cmpgt_epi32(v_dy, v_max_dy);
                __m256i v_dd = _mm256_abs_epi32(_mm256_sub_epi32(v_dx, v_dy));
                __m256i m_bw = _mm256_cmpgt_epi32(v_dd, v_bw);

                __m256i valid = _mm256_andnot_si256(_mm256_or_si256(m_dy2, m_bw), _mm256_and_si256(m_dx, m_dy1));

                __m256i v_mind = _mm256_min_epi32(v_dx, v_dy);
                __m256i v_alpha = _mm256_min_epi32(v_mind, v_wi);

                __m256i m_dd_pos = _mm256_cmpgt_epi32(v_dd, v_zero);
                __m256i v_dd_safe = _mm256_max_epi32(v_dd, _mm256_set1_epi32(1));
                __m256i v_lin = avx2_div100_epu32(_mm256_mullo_epi32(v_dd_safe, v_avg));
                __m256i v_log = _mm256_srli_epi32(avx2_ilog2_pos_epi32(v_dd_safe), 1);
                __m256i v_beta = _mm256_and_si256(m_dd_pos, _mm256_add_epi32(v_lin, v_log));

                __m256i v_fj = _mm256_loadu_si256((const __m256i*)(out_f + j));
                __m256i v_sc = _mm256_sub_epi32(_mm256_add_epi32(v_fj, v_alpha), v_beta);
                v_sc = _mm256_blendv_epi8(v_ninf, v_sc, valid);

                /* Strictly better or equal with larger j (v_j increases monotonically) */
                __m256i m_gt = _mm256_cmpgt_epi32(v_sc, v_best_sc);
                __m256i m_eq = _mm256_and_si256(_mm256_cmpeq_epi32(v_sc, v_best_sc), valid);
                __m256i m_upd = _mm256_or_si256(m_gt, m_eq);
                v_best_sc = _mm256_blendv_epi8(v_best_sc, v_sc, m_upd);
                v_best_j = _mm256_blendv_epi8(v_best_j, v_j, m_upd);
                v_j = _mm256_add_epi32(v_j, v_step);
            }

            int32_t sc_arr[8], j_arr[8];
            _mm256_storeu_si256((__m256i*)sc_arr, v_best_sc);
            _mm256_storeu_si256((__m256i*)j_arr, v_best_j);
            for (int lane = 0; lane < 8; ++lane) {
                int32_t sc = sc_arr[lane];
                int32_t jl = j_arr[lane];
                if (sc > best_sc || (sc == best_sc && jl > best_j)) {
                    best_sc = sc;
                    best_j = jl;
                }
            }
        }

        for (; j < i; ++j) {
            int32_t dx = xi - x[j];
            int32_t dy = yi - y[j];
            if (dx <= 0 || dy <= 0 || dy > max_dy) continue;
            int32_t dd = (dx >= dy) ? (dx - dy) : (dy - dx);
            if (dd > bw) continue;
            int32_t min_d = (dx < dy) ? dx : dy;
            int32_t alpha = (min_d < wi) ? min_d : wi;
            int32_t beta = mm2_chain_beta(dd, avg_span);
            int32_t sc = out_f[j] + alpha - beta;
            if (sc > best_sc || (sc == best_sc && j > best_j)) {
                best_sc = sc;
                best_j = j;
            }
        }

        if (best_sc > wi) {
            out_f[i] = best_sc;
            out_p[i] = best_j;
        } else {
            out_f[i] = wi;
            out_p[i] = -1;
        }
    }
}

void mm2_ksw2_extd2_avx2(
    const uint8_t* q, int32_t qlen,
    const uint8_t* t, int32_t tlen,
    const Mm2AlignParams* p,
    int32_t* dp_buf,
    uint8_t* t_rev,
    uint8_t* tb_buf,
    uint32_t* cigar_out,
    Mm2AlignResult* res
) {
    res->score = 0;
    res->max_q = 0;
    res->max_t = 0;
    res->n_cigar = 0;
    res->zdropped = 0;

    const int32_t match_a = p->match_a;
    const int32_t mismatch_b = p->mismatch_b;
    const int32_t ambig = p->ambig;
    const int32_t o1 = p->o1;
    const int32_t e1 = p->e1;
    const int32_t o2 = p->o2;
    const int32_t e2 = p->e2;
    const int32_t q_open1 = o1 + e1;
    const int32_t q_open2 = o2 + e2;
    const int32_t zdrop = p->zdrop;
    const int32_t end_bonus = p->end_bonus;
    const int32_t mode = p->mode;

    if (qlen == 0 && tlen == 0) return;
    if (mode == 0) {
        if (qlen == 0) {
            int32_t c1 = o1 + tlen * e1;
            int32_t c2 = o2 + tlen * e2;
            res->score = -(c1 < c2 ? c1 : c2);
            res->max_q = 0;
            res->max_t = tlen;
            cigar_out[0] = ((uint32_t)tlen << 4) | 2u;
            res->n_cigar = 1;
            return;
        }
        if (tlen == 0) {
            int32_t c1 = o1 + qlen * e1;
            int32_t c2 = o2 + qlen * e2;
            res->score = -(c1 < c2 ? c1 : c2);
            res->max_q = qlen;
            res->max_t = 0;
            cigar_out[0] = ((uint32_t)qlen << 4) | 1u;
            res->n_cigar = 1;
            return;
        }
    } else {
        if (qlen == 0 || tlen == 0) return;
    }

    int32_t k_min, k_max, diag_stride;
    mm2_compute_band(qlen, tlen, p->band, mode, &k_min, &k_max, &diag_stride);

    for (int32_t j = 0; j < tlen; ++j) {
        t_rev[j] = t[tlen - 1 - j];
    }

    const int32_t stride = qlen + 4;
    int32_t* H_b[3];
    int32_t* E1_b[3];
    int32_t* F1_b[3];
    int32_t* E2_b[3];
    int32_t* F2_b[3];
    for (int r = 0; r < 3; ++r) {
        H_b[r]  = dp_buf + (size_t)(r * 5 + 0) * (size_t)stride + 1;
        E1_b[r] = dp_buf + (size_t)(r * 5 + 1) * (size_t)stride + 1;
        F1_b[r] = dp_buf + (size_t)(r * 5 + 2) * (size_t)stride + 1;
        E2_b[r] = dp_buf + (size_t)(r * 5 + 3) * (size_t)stride + 1;
        F2_b[r] = dp_buf + (size_t)(r * 5 + 4) * (size_t)stride + 1;
    }
    const int32_t total_dp = 15 * stride;
    for (int32_t k = 0; k < total_dp; ++k) dp_buf[k] = MM2_NEG_INF;

    H_b[1][0] = 0;

    const __m256i v_qopen1 = _mm256_set1_epi32(q_open1);
    const __m256i v_e1     = _mm256_set1_epi32(e1);
    const __m256i v_qopen2 = _mm256_set1_epi32(q_open2);
    const __m256i v_e2     = _mm256_set1_epi32(e2);
    const __m256i v_match  = _mm256_set1_epi32(match_a);
    const __m256i v_mism   = _mm256_set1_epi32(-mismatch_b);
    const __m256i v_ambig  = _mm256_set1_epi32(ambig);
    const __m256i v_three  = _mm256_set1_epi32(3);
    const __m256i v_1      = _mm256_set1_epi32(1);
    const __m256i v_2      = _mm256_set1_epi32(2);
    const __m256i v_3      = _mm256_set1_epi32(3);
    const __m256i v_4      = _mm256_set1_epi32(4);
    const __m256i v_8      = _mm256_set1_epi32(8);
    const __m256i v_16     = _mm256_set1_epi32(16);
    const __m256i v_32     = _mm256_set1_epi32(32);
    const __m256i v_64     = _mm256_set1_epi32(64);
    const __m256i v_ramp   = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    const __m256i v_step   = _mm256_set1_epi32(8);

    int32_t max_h = 0, max_i = 0, max_j = 0;
    int32_t max_qe = MM2_NEG_INF, max_qe_j = 0;
    int32_t final_score = MM2_NEG_INF;

    int r_prev2 = 0, r_prev1 = 1, r_cur = 2;
    const int32_t max_d = qlen + tlen;

    for (int32_t d = 1; d <= max_d; ++d) {
        int32_t i_lo_band = mm2_ceil_div2(d - k_max);
        int32_t i_hi_band = mm2_floor_div2(d - k_min);

        int32_t i_min = 1;
        if (d - tlen > i_min) i_min = d - tlen;
        if (i_lo_band > i_min) i_min = i_lo_band;

        int32_t i_max = qlen;
        if (d - 1 < i_max) i_max = d - 1;
        if (i_hi_band < i_max) i_max = i_hi_band;

        int32_t* H_p2  = H_b[r_prev2];
        int32_t* H_p1  = H_b[r_prev1];
        int32_t* E1_p1 = E1_b[r_prev1];
        int32_t* F1_p1 = F1_b[r_prev1];
        int32_t* E2_p1 = E2_b[r_prev1];
        int32_t* F2_p1 = F2_b[r_prev1];

        int32_t* H_c  = H_b[r_cur];
        int32_t* E1_c = E1_b[r_cur];
        int32_t* F1_c = F1_b[r_cur];
        int32_t* E2_c = E2_b[r_cur];
        int32_t* F2_c = F2_b[r_cur];

        for (int32_t g = i_min - 3; g < i_min; ++g) {
            if (g >= 0 && g <= qlen) {
                H_c[g] = E1_c[g] = F1_c[g] = E2_c[g] = F2_c[g] = MM2_NEG_INF;
            }
        }
        for (int32_t g = i_max + 1; g <= i_max + 3; ++g) {
            if (g >= 0 && g <= qlen) {
                H_c[g] = E1_c[g] = F1_c[g] = E2_c[g] = F2_c[g] = MM2_NEG_INF;
            }
        }

        if (d <= tlen && d <= k_max) {
            int32_t c1 = -(o1 + d * e1);
            int32_t c2 = -(o2 + d * e2);
            H_c[0] = (c1 > c2) ? c1 : c2;
            E1_c[0] = c1;
            E2_c[0] = c2;
            F1_c[0] = MM2_NEG_INF;
            F2_c[0] = MM2_NEG_INF;
        }
        if (d <= qlen && -d >= k_min) {
            int32_t c1 = -(o1 + d * e1);
            int32_t c2 = -(o2 + d * e2);
            H_c[d] = (c1 > c2) ? c1 : c2;
            F1_c[d] = c1;
            F2_c[d] = c2;
            E1_c[d] = MM2_NEG_INF;
            E2_c[d] = MM2_NEG_INF;
        }

        uint8_t* tb_row = tb_buf + (size_t)d * (size_t)diag_stride;
        const int32_t t_base = tlen - d;

        int32_t d_max_h = MM2_NEG_INF;
        int32_t d_max_i = -1;

        int32_t i = i_min;
        if (i_max - i_min + 1 >= 8) {
            __m256i v_dmax = _mm256_set1_epi32(MM2_NEG_INF);
            __m256i v_dmaxi = _mm256_set1_epi32(qlen + 1);
            __m256i v_i = _mm256_add_epi32(_mm256_set1_epi32(i), v_ramp);

            for (; i + 7 <= i_max; i += 8) {
                __m256i hp1_i   = _mm256_loadu_si256((const __m256i*)(H_p1 + i));
                __m256i hp1_im1 = _mm256_loadu_si256((const __m256i*)(H_p1 + i - 1));

                __m256i e1_open = _mm256_sub_epi32(hp1_i, v_qopen1);
                __m256i e1_ext  = _mm256_sub_epi32(_mm256_loadu_si256((const __m256i*)(E1_p1 + i)), v_e1);
                __m256i m_e1    = _mm256_cmpgt_epi32(e1_ext, e1_open);
                __m256i e1_v    = _mm256_max_epi32(e1_ext, e1_open);

                __m256i f1_open = _mm256_sub_epi32(hp1_im1, v_qopen1);
                __m256i f1_ext  = _mm256_sub_epi32(_mm256_loadu_si256((const __m256i*)(F1_p1 + i - 1)), v_e1);
                __m256i m_f1    = _mm256_cmpgt_epi32(f1_ext, f1_open);
                __m256i f1_v    = _mm256_max_epi32(f1_ext, f1_open);

                __m256i e2_open = _mm256_sub_epi32(hp1_i, v_qopen2);
                __m256i e2_ext  = _mm256_sub_epi32(_mm256_loadu_si256((const __m256i*)(E2_p1 + i)), v_e2);
                __m256i m_e2    = _mm256_cmpgt_epi32(e2_ext, e2_open);
                __m256i e2_v    = _mm256_max_epi32(e2_ext, e2_open);

                __m256i f2_open = _mm256_sub_epi32(hp1_im1, v_qopen2);
                __m256i f2_ext  = _mm256_sub_epi32(_mm256_loadu_si256((const __m256i*)(F2_p1 + i - 1)), v_e2);
                __m256i m_f2    = _mm256_cmpgt_epi32(f2_ext, f2_open);
                __m256i f2_v    = _mm256_max_epi32(f2_ext, f2_open);

                __m128i q8 = _mm_loadl_epi64((const __m128i*)(q + i - 1));
                __m128i t8 = _mm_loadl_epi64((const __m128i*)(t_rev + t_base + i));
                __m256i q32 = _mm256_cvtepu8_epi32(q8);
                __m256i t32 = _mm256_cvtepu8_epi32(t8);

                __m256i m_eq = _mm256_cmpeq_epi32(q32, t32);
                __m256i m_amb = _mm256_or_si256(_mm256_cmpgt_epi32(q32, v_three), _mm256_cmpgt_epi32(t32, v_three));
                __m256i sub = _mm256_blendv_epi8(v_mism, v_match, m_eq);
                sub = _mm256_blendv_epi8(sub, v_ambig, m_amb);

                __m256i h = _mm256_add_epi32(_mm256_loadu_si256((const __m256i*)(H_p2 + i - 1)), sub);
                __m256i st = _mm256_setzero_si256();

                __m256i m = _mm256_cmpgt_epi32(e1_v, h);
                h  = _mm256_blendv_epi8(h, e1_v, m);
                st = _mm256_blendv_epi8(st, v_1, m);

                m  = _mm256_cmpgt_epi32(f1_v, h);
                h  = _mm256_blendv_epi8(h, f1_v, m);
                st = _mm256_blendv_epi8(st, v_2, m);

                m  = _mm256_cmpgt_epi32(e2_v, h);
                h  = _mm256_blendv_epi8(h, e2_v, m);
                st = _mm256_blendv_epi8(st, v_3, m);

                m  = _mm256_cmpgt_epi32(f2_v, h);
                h  = _mm256_blendv_epi8(h, f2_v, m);
                st = _mm256_blendv_epi8(st, v_4, m);

                _mm256_storeu_si256((__m256i*)(H_c + i), h);
                _mm256_storeu_si256((__m256i*)(E1_c + i), e1_v);
                _mm256_storeu_si256((__m256i*)(F1_c + i), f1_v);
                _mm256_storeu_si256((__m256i*)(E2_c + i), e2_v);
                _mm256_storeu_si256((__m256i*)(F2_c + i), f2_v);

                __m256i tb = st;
                tb = _mm256_or_si256(tb, _mm256_and_si256(m_e1, v_8));
                tb = _mm256_or_si256(tb, _mm256_and_si256(m_f1, v_16));
                tb = _mm256_or_si256(tb, _mm256_and_si256(m_e2, v_32));
                tb = _mm256_or_si256(tb, _mm256_and_si256(m_f2, v_64));

                /* Pack 8 int32 tb values to 8 uint8 bytes */
                __m128i lo128 = _mm256_castsi256_si128(tb);
                __m128i hi128 = _mm256_extracti128_si256(tb, 1);
                __m128i p16 = _mm_packus_epi32(lo128, hi128);
                __m128i p8  = _mm_packus_epi16(p16, p16);
                _mm_storel_epi64((__m128i*)(tb_row + (i - i_lo_band)), p8);

                if (mode == 1) {
                    /* Strict > keeps smallest i */
                    __m256i mg = _mm256_cmpgt_epi32(h, v_dmax);
                    v_dmax = _mm256_blendv_epi8(v_dmax, h, mg);
                    v_dmaxi = _mm256_blendv_epi8(v_dmaxi, v_i, mg);
                    v_i = _mm256_add_epi32(v_i, v_step);
                }
            }

            if (mode == 1) {
                int32_t h_arr[8], i_arr[8];
                _mm256_storeu_si256((__m256i*)h_arr, v_dmax);
                _mm256_storeu_si256((__m256i*)i_arr, v_dmaxi);
                for (int lane = 0; lane < 8; ++lane) {
                    if (h_arr[lane] > d_max_h || (h_arr[lane] == d_max_h && i_arr[lane] < d_max_i)) {
                        d_max_h = h_arr[lane];
                        d_max_i = i_arr[lane];
                    }
                }
            }
        }

        for (; i <= i_max; ++i) {
            int32_t e1_open = H_p1[i] - q_open1;
            int32_t e1_ext  = E1_p1[i] - e1;
            int32_t e1_v    = (e1_ext > e1_open) ? e1_ext : e1_open;
            uint8_t tb_e1   = (e1_ext > e1_open) ? 8u : 0u;

            int32_t f1_open = H_p1[i - 1] - q_open1;
            int32_t f1_ext  = F1_p1[i - 1] - e1;
            int32_t f1_v    = (f1_ext > f1_open) ? f1_ext : f1_open;
            uint8_t tb_f1   = (f1_ext > f1_open) ? 16u : 0u;

            int32_t e2_open = H_p1[i] - q_open2;
            int32_t e2_ext  = E2_p1[i] - e2;
            int32_t e2_v    = (e2_ext > e2_open) ? e2_ext : e2_open;
            uint8_t tb_e2   = (e2_ext > e2_open) ? 32u : 0u;

            int32_t f2_open = H_p1[i - 1] - q_open2;
            int32_t f2_ext  = F2_p1[i - 1] - e2;
            int32_t f2_v    = (f2_ext > f2_open) ? f2_ext : f2_open;
            uint8_t tb_f2   = (f2_ext > f2_open) ? 64u : 0u;

            int32_t sub = mm2_sub_score(q[i - 1], t_rev[t_base + i], match_a, mismatch_b, ambig);
            int32_t h = H_p2[i - 1] + sub;
            uint8_t st = 0u;
            if (e1_v > h) { h = e1_v; st = 1u; }
            if (f1_v > h) { h = f1_v; st = 2u; }
            if (e2_v > h) { h = e2_v; st = 3u; }
            if (f2_v > h) { h = f2_v; st = 4u; }

            H_c[i]  = h;
            E1_c[i] = e1_v;
            F1_c[i] = f1_v;
            E2_c[i] = e2_v;
            F2_c[i] = f2_v;
            tb_row[i - i_lo_band] = (uint8_t)(st | tb_e1 | tb_f1 | tb_e2 | tb_f2);

            if (h > d_max_h) {
                d_max_h = h;
                d_max_i = i;
            }
        }

        if (mode == 1) {
            if (i_min <= i_max) {
                if (i_max == qlen) {
                    int32_t qe_h = H_c[qlen];
                    if (qe_h > max_qe) {
                        max_qe = qe_h;
                        max_qe_j = d - qlen;
                    }
                }
                if (d_max_h > max_h) {
                    max_h = d_max_h;
                    max_i = d_max_i;
                    max_j = d - d_max_i;
                } else if (zdrop > 0 && d_max_i >= 0) {
                    int32_t dj = (d - d_max_i) - max_j;
                    int32_t di = d_max_i - max_i;
                    if (di >= 0 && dj >= 0) {
                        int32_t diff = (di >= dj) ? (di - dj) : (dj - di);
                        if (max_h - d_max_h > zdrop + e2 * diff) {
                            res->zdropped = 1;
                            break;
                        }
                    }
                }
            }
        } else if (d == max_d) {
            final_score = H_c[qlen];
        }

        int tmp = r_prev2;
        r_prev2 = r_prev1;
        r_prev1 = r_cur;
        r_cur = tmp;
    }

    if (mode == 0) {
        res->score = final_score;
        res->max_q = qlen;
        res->max_t = tlen;
        res->n_cigar = mm2_traceback_cigar(tb_buf, diag_stride, k_max, qlen, tlen, cigar_out);
    } else {
        int32_t end_i = max_i, end_j = max_j, sc = max_h;
        if (end_bonus > 0 && max_qe != MM2_NEG_INF && max_qe + end_bonus >= max_h) {
            end_i = qlen;
            end_j = max_qe_j;
            sc = max_qe;
        }
        if (sc > 0 && (end_i > 0 || end_j > 0)) {
            res->score = sc;
            res->max_q = end_i;
            res->max_t = end_j;
            res->n_cigar = mm2_traceback_cigar(tb_buf, diag_stride, k_max, end_i, end_j, cigar_out);
        }
    }
}
