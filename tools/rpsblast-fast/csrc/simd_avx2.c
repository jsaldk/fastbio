#include "simd_kernels.h"

#if defined(__x86_64__)
#include <immintrin.h>

void rps_ungapped_xdrop_batch_avx2(
    const uint8_t *qseq,
    int32_t qlen,
    const int32_t *pssm,
    const int32_t *q_pos,
    const int32_t *db_pos,
    const int32_t *prof_start,
    const int32_t *prof_end,
    int32_t n,
    int32_t xdrop,
    RpsUngapResult *out
) {
    int32_t k = 0;
    const __m256i v_xdrop = _mm256_set1_epi32(xdrop);
    const __m256i v_one   = _mm256_set1_epi32(1);
    const __m256i v_zero  = _mm256_setzero_si256();

    for (; k + 8 <= n; k += 8) {
        int32_t q_arr[8], s_arr[8], ps_arr[8], pe_arr[8];
        int32_t sub_arr[8];
        for (int i = 0; i < 8; i++) {
            q_arr[i]  = q_pos[k + i];
            s_arr[i]  = db_pos[k + i];
            ps_arr[i] = prof_start[k + i];
            pe_arr[i] = prof_end[k + i];
        }

        /* Left extension in 8-lane lockstep */
        __m256i v_qi      = _mm256_loadu_si256((const __m256i *)q_arr);
        __m256i v_si      = _mm256_loadu_si256((const __m256i *)s_arr);
        __m256i v_score   = v_zero;
        __m256i v_best    = v_zero;
        __m256i v_best_ql = _mm256_add_epi32(v_qi, v_one);
        __m256i v_best_sl = _mm256_add_epi32(v_si, v_one);

        int32_t active_mask = 0xFF;
        int32_t qi_cur[8], si_cur[8];
        for (int i = 0; i < 8; i++) {
            qi_cur[i] = q_arr[i];
            si_cur[i] = s_arr[i];
            if (qi_cur[i] < 0 || si_cur[i] < ps_arr[i]) {
                active_mask &= ~(1 << i);
            }
        }

        while (active_mask != 0) {
            for (int i = 0; i < 8; i++) {
                if ((active_mask >> i) & 1) {
                    sub_arr[i] = pssm[(size_t)si_cur[i] * RPS_AA_SIZE + qseq[qi_cur[i]]];
                } else {
                    sub_arr[i] = 0;
                }
            }
            __m256i v_sub = _mm256_loadu_si256((const __m256i *)sub_arr);
            v_score = _mm256_add_epi32(v_score, v_sub);

            __m256i v_gt = _mm256_cmpgt_epi32(v_score, v_best);
            v_best    = _mm256_blendv_epi8(v_best, v_score, v_gt);
            v_best_ql = _mm256_blendv_epi8(v_best_ql, v_qi, v_gt);
            v_best_sl = _mm256_blendv_epi8(v_best_sl, v_si, v_gt);

            __m256i v_thresh = _mm256_sub_epi32(v_best, v_xdrop);
            __m256i v_drop   = _mm256_cmpgt_epi32(v_thresh, v_score);
            int drop_bits = _mm256_movemask_ps(_mm256_castsi256_ps(v_drop));
            active_mask &= ~drop_bits;

            v_qi = _mm256_sub_epi32(v_qi, v_one);
            v_si = _mm256_sub_epi32(v_si, v_one);
            for (int i = 0; i < 8; i++) {
                if ((active_mask >> i) & 1) {
                    qi_cur[i]--;
                    si_cur[i]--;
                    if (qi_cur[i] < 0 || si_cur[i] < ps_arr[i]) {
                        active_mask &= ~(1 << i);
                    }
                }
            }
        }

        int32_t out_ql[8], out_sl[8];
        _mm256_storeu_si256((__m256i *)out_ql, v_best_ql);
        _mm256_storeu_si256((__m256i *)out_sl, v_best_sl);

        /* Right extension in 8-lane lockstep */
        __m256i v_best_qr = _mm256_loadu_si256((const __m256i *)q_arr);
        __m256i v_best_sr = _mm256_loadu_si256((const __m256i *)s_arr);
        v_qi = _mm256_add_epi32(v_best_qr, v_one);
        v_si = _mm256_add_epi32(v_best_sr, v_one);
        v_score = v_best;

        active_mask = 0xFF;
        for (int i = 0; i < 8; i++) {
            qi_cur[i] = q_arr[i] + 1;
            si_cur[i] = s_arr[i] + 1;
            if (qi_cur[i] >= qlen || si_cur[i] >= pe_arr[i]) {
                active_mask &= ~(1 << i);
            }
        }

        while (active_mask != 0) {
            for (int i = 0; i < 8; i++) {
                if ((active_mask >> i) & 1) {
                    sub_arr[i] = pssm[(size_t)si_cur[i] * RPS_AA_SIZE + qseq[qi_cur[i]]];
                } else {
                    sub_arr[i] = 0;
                }
            }
            __m256i v_sub = _mm256_loadu_si256((const __m256i *)sub_arr);
            v_score = _mm256_add_epi32(v_score, v_sub);

            __m256i v_gt = _mm256_cmpgt_epi32(v_score, v_best);
            v_best    = _mm256_blendv_epi8(v_best, v_score, v_gt);
            v_best_qr = _mm256_blendv_epi8(v_best_qr, v_qi, v_gt);
            v_best_sr = _mm256_blendv_epi8(v_best_sr, v_si, v_gt);

            __m256i v_thresh = _mm256_sub_epi32(v_best, v_xdrop);
            __m256i v_drop   = _mm256_cmpgt_epi32(v_thresh, v_score);
            int drop_bits = _mm256_movemask_ps(_mm256_castsi256_ps(v_drop));
            active_mask &= ~drop_bits;

            v_qi = _mm256_add_epi32(v_qi, v_one);
            v_si = _mm256_add_epi32(v_si, v_one);
            for (int i = 0; i < 8; i++) {
                if ((active_mask >> i) & 1) {
                    qi_cur[i]++;
                    si_cur[i]++;
                    if (qi_cur[i] >= qlen || si_cur[i] >= pe_arr[i]) {
                        active_mask &= ~(1 << i);
                    }
                }
            }
        }

        int32_t out_sc[8], out_qr[8], out_sr[8];
        _mm256_storeu_si256((__m256i *)out_sc, v_best);
        _mm256_storeu_si256((__m256i *)out_qr, v_best_qr);
        _mm256_storeu_si256((__m256i *)out_sr, v_best_sr);

        for (int i = 0; i < 8; i++) {
            out[k + i].score   = out_sc[i];
            out[k + i].q_start = out_ql[i];
            out[k + i].q_end   = out_qr[i];
            out[k + i].s_start = out_sl[i];
            out[k + i].s_end   = out_sr[i];
        }
    }

    if (k < n) {
        rps_ungapped_xdrop_batch_scalar(
            qseq, qlen, pssm,
            q_pos + k, db_pos + k, prof_start + k, prof_end + k,
            n - k, xdrop, out + k);
    }
}

RpsGapResult rps_gapped_pssm_xdrop_avx2(
    const uint8_t *qseq,
    int32_t qlen,
    const int32_t *prof_pssm,
    int32_t slen,
    int32_t q_start,
    int32_t s_start,
    int32_t dir,
    int32_t gap_open,
    int32_t gap_extend,
    int32_t xdrop,
    int32_t *prev_h,
    int32_t *curr_h,
    int32_t *prev_e,
    int32_t *curr_e
) {
    RpsGapResult res = {0, 0, 0};
    int32_t max_i = (dir >= 0) ? (qlen - q_start) : q_start;
    int32_t max_j = (dir >= 0) ? (slen - s_start) : s_start;
    if (max_i <= 0 || max_j <= 0) return res;

    int32_t gap_oe = gap_open + gap_extend;
    int32_t best_score = 0;
    int32_t best_i = 0;
    int32_t best_j = 0;

    prev_h[0] = 0;
    prev_e[0] = RPS_NEG_INF;
    int32_t j_lo = 0;
    int32_t j_hi = 0;
    for (int32_t j = 1; j <= max_j; j++) {
        int32_t v = -(gap_open + gap_extend * j);
        if (v < -xdrop) break;
        prev_h[j] = v;
        prev_e[j] = RPS_NEG_INF;
        j_hi = j;
    }

    const __m256i v_gap_ext = _mm256_set1_epi32(gap_extend);
    const __m256i v_gap_oe  = _mm256_set1_epi32(gap_oe);
    const __m256i v_neginf  = _mm256_set1_epi32(RPS_NEG_INF);
    const __m256i v_halfinf = _mm256_set1_epi32(RPS_NEG_INF / 2);

    for (int32_t i = 1; i <= max_i; i++) {
        int32_t q_idx = (dir >= 0) ? (q_start + i - 1) : (q_start - i);
        uint8_t q_aa = qseq[q_idx];

        int32_t next_j_lo = max_j + 1;
        int32_t next_j_hi = -1;
        int32_t f_val = RPS_NEG_INF;

        int32_t j_start = j_lo;
        if (j_start == 0) {
            int32_t h0 = -(gap_open + gap_extend * i);
            int32_t thresh = best_score - xdrop;
            if (h0 >= thresh) {
                curr_h[0] = h0;
                curr_e[0] = h0;
                f_val = h0 - gap_oe;
                next_j_lo = 0;
                next_j_hi = 0;
            } else {
                curr_h[0] = RPS_NEG_INF;
                curr_e[0] = RPS_NEG_INF;
                f_val = RPS_NEG_INF;
            }
            j_start = 1;
        }

        int32_t j_limit = j_hi + 1;
        if (j_limit > max_j) j_limit = max_j;

        /* Pass 1: Vectorize vertical (E) and diagonal (H_m) inside interior [j_vec_lo..j_vec_hi] */
        int32_t j_vec_lo = (j_start > j_lo + 1) ? j_start : (j_lo + 1);
        int32_t j_vec_hi = j_hi;
        if (j_vec_hi > max_j) j_vec_hi = max_j;

        int32_t j = j_start;
        /* Leading scalar element if j_start == j_lo (so j-1 < j_lo) */
        if (j < j_vec_lo && j <= max_j) {
            int32_t h_diag = (j - 1 >= j_lo && j - 1 <= j_hi) ? prev_h[j - 1] : RPS_NEG_INF;
            int32_t s_idx = (dir >= 0) ? (s_start + j - 1) : (s_start - j);
            int32_t sub = prof_pssm[(size_t)s_idx * RPS_AA_SIZE + q_aa];
            int32_t h_m = (h_diag > RPS_NEG_INF / 2) ? (h_diag + sub) : RPS_NEG_INF;

            int32_t e_val = RPS_NEG_INF;
            if (j >= j_lo && j <= j_hi) {
                int32_t e1 = (prev_e[j] > RPS_NEG_INF / 2) ? (prev_e[j] - gap_extend) : RPS_NEG_INF;
                int32_t e2 = (prev_h[j] > RPS_NEG_INF / 2) ? (prev_h[j] - gap_oe) : RPS_NEG_INF;
                e_val = (e1 > e2) ? e1 : e2;
            }
            int32_t h = (h_m > e_val) ? h_m : e_val;
            if (f_val > h) h = f_val;
            int32_t thresh = best_score - xdrop;
            if (h < thresh) {
                curr_h[j] = RPS_NEG_INF;
                curr_e[j] = RPS_NEG_INF;
                f_val = (f_val > RPS_NEG_INF / 2) ? (f_val - gap_extend) : RPS_NEG_INF;
                if (f_val < thresh) f_val = RPS_NEG_INF;
            } else {
                curr_h[j] = h;
                curr_e[j] = e_val;
                if (h > best_score) {
                    best_score = h;
                    best_i = i;
                    best_j = j;
                }
                int32_t f_open = h - gap_oe;
                int32_t f_ext = (f_val > RPS_NEG_INF / 2) ? (f_val - gap_extend) : RPS_NEG_INF;
                f_val = (f_open > f_ext) ? f_open : f_ext;
                if (j < next_j_lo) next_j_lo = j;
                next_j_hi = j;
            }
            j++;
        }

        /* Vectorized 8-column blocks inside [j_vec_lo..=j_vec_hi] */
        for (; j + 7 <= j_vec_hi; j += 8) {
            int32_t subs[8];
            if (dir >= 0) {
                const int32_t *p = prof_pssm + (size_t)(s_start + j - 1) * RPS_AA_SIZE + q_aa;
                for (int t = 0; t < 8; t++) subs[t] = p[(size_t)t * RPS_AA_SIZE];
            } else {
                const int32_t *p = prof_pssm + (size_t)(s_start - j) * RPS_AA_SIZE + q_aa;
                for (int t = 0; t < 8; t++) subs[t] = p[-(ptrdiff_t)t * RPS_AA_SIZE];
            }

            __m256i v_sub   = _mm256_loadu_si256((const __m256i *)subs);
            __m256i v_ph_m1 = _mm256_loadu_si256((const __m256i *)(prev_h + j - 1));
            __m256i v_ph    = _mm256_loadu_si256((const __m256i *)(prev_h + j));
            __m256i v_pe    = _mm256_loadu_si256((const __m256i *)(prev_e + j));

            __m256i m_diag  = _mm256_cmpgt_epi32(v_ph_m1, v_halfinf);
            __m256i v_hm    = _mm256_blendv_epi8(v_neginf, _mm256_add_epi32(v_ph_m1, v_sub), m_diag);

            __m256i m_pe    = _mm256_cmpgt_epi32(v_pe, v_halfinf);
            __m256i v_e1    = _mm256_blendv_epi8(v_neginf, _mm256_sub_epi32(v_pe, v_gap_ext), m_pe);

            __m256i m_ph    = _mm256_cmpgt_epi32(v_ph, v_halfinf);
            __m256i v_e2    = _mm256_blendv_epi8(v_neginf, _mm256_sub_epi32(v_ph, v_gap_oe), m_ph);

            __m256i v_ev    = _mm256_max_epi32(v_e1, v_e2);
            __m256i v_hv    = _mm256_max_epi32(v_hm, v_ev);

            int32_t hv_arr[8], ev_arr[8];
            _mm256_storeu_si256((__m256i *)hv_arr, v_hv);
            _mm256_storeu_si256((__m256i *)ev_arr, v_ev);

            int32_t thresh = best_score - xdrop;
            for (int t = 0; t < 8; t++) {
                int32_t jj = j + t;
                int32_t h = hv_arr[t];
                if (f_val > h) h = f_val;
                if (h < thresh) {
                    curr_h[jj] = RPS_NEG_INF;
                    curr_e[jj] = RPS_NEG_INF;
                    f_val = (f_val > RPS_NEG_INF / 2) ? (f_val - gap_extend) : RPS_NEG_INF;
                    if (f_val < thresh) f_val = RPS_NEG_INF;
                } else {
                    curr_h[jj] = h;
                    curr_e[jj] = ev_arr[t];
                    if (h > best_score) {
                        best_score = h;
                        best_i = i;
                        best_j = jj;
                        thresh = best_score - xdrop;
                    }
                    int32_t f_open = h - gap_oe;
                    int32_t f_ext = (f_val > RPS_NEG_INF / 2) ? (f_val - gap_extend) : RPS_NEG_INF;
                    f_val = (f_open > f_ext) ? f_open : f_ext;
                    if (jj < next_j_lo) next_j_lo = jj;
                    next_j_hi = jj;
                }
            }
        }

        /* Scalar tail + horizontal F extension past j_hi */
        int32_t thresh = best_score - xdrop;
        for (; j <= max_j; j++) {
            int32_t h_diag = (j - 1 >= j_lo && j - 1 <= j_hi) ? prev_h[j - 1] : RPS_NEG_INF;
            int32_t s_idx = (dir >= 0) ? (s_start + j - 1) : (s_start - j);
            int32_t sub = prof_pssm[(size_t)s_idx * RPS_AA_SIZE + q_aa];
            int32_t h_m = (h_diag > RPS_NEG_INF / 2) ? (h_diag + sub) : RPS_NEG_INF;

            int32_t e_val = RPS_NEG_INF;
            if (j >= j_lo && j <= j_hi) {
                int32_t e1 = (prev_e[j] > RPS_NEG_INF / 2) ? (prev_e[j] - gap_extend) : RPS_NEG_INF;
                int32_t e2 = (prev_h[j] > RPS_NEG_INF / 2) ? (prev_h[j] - gap_oe) : RPS_NEG_INF;
                e_val = (e1 > e2) ? e1 : e2;
            }

            int32_t h = (h_m > e_val) ? h_m : e_val;
            if (f_val > h) h = f_val;

            if (h < thresh) {
                curr_h[j] = RPS_NEG_INF;
                curr_e[j] = RPS_NEG_INF;
                f_val = (f_val > RPS_NEG_INF / 2) ? (f_val - gap_extend) : RPS_NEG_INF;
                if (f_val < thresh) f_val = RPS_NEG_INF;
                if (j > j_limit && f_val == RPS_NEG_INF) break;
            } else {
                curr_h[j] = h;
                curr_e[j] = e_val;
                if (h > best_score) {
                    best_score = h;
                    best_i = i;
                    best_j = j;
                    thresh = best_score - xdrop;
                }
                int32_t f_open = h - gap_oe;
                int32_t f_ext = (f_val > RPS_NEG_INF / 2) ? (f_val - gap_extend) : RPS_NEG_INF;
                f_val = (f_open > f_ext) ? f_open : f_ext;
                if (j < next_j_lo) next_j_lo = j;
                next_j_hi = j;
            }
        }

        if (next_j_hi < next_j_lo) break;

        int32_t *tmp = prev_h; prev_h = curr_h; curr_h = tmp;
        tmp = prev_e; prev_e = curr_e; curr_e = tmp;
        j_lo = next_j_lo;
        j_hi = next_j_hi;
    }

    res.score = best_score;
    res.best_q = best_i;
    res.best_s = best_j;
    return res;
}
#endif /* __x86_64__ */
