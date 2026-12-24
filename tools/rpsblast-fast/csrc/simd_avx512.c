#include "simd_kernels.h"

#if defined(__x86_64__)
#include <immintrin.h>
#include <string.h>

/* CRITICAL AVX-512 ALIGNMENT RULE:
 * Strictly use unaligned loads/stores (vmovdqu32) via aligned(1) vector helpers so
 * GCC NEVER emits aligned vmovaps/vmovapd/vmovdqa/vmovdqa32/vmovdqa64 memory ops.
 */
typedef int32_t rps_v16i32 __attribute__((vector_size(64), aligned(1)));

static inline __m512i rps_loadu_i32x16(const int32_t *p) {
    rps_v16i32 v;
    memcpy(&v, p, 64);
    return (__m512i)v;
}

static inline void rps_storeu_i32x16(int32_t *p, __m512i x) {
    rps_v16i32 v = (rps_v16i32)x;
    memcpy(p, &v, 64);
}

static __attribute__((noinline)) void rps_gapped_block16_avx512(
    const int32_t *subs,
    const int32_t *prev_h_jm1,
    const int32_t *prev_h_j,
    const int32_t *prev_e_j,
    int32_t gap_extend,
    int32_t gap_oe,
    int32_t *hv_arr,
    int32_t *ev_arr
) {
    __m512i v_neginf = _mm512_set1_epi32(RPS_NEG_INF);
    __m512i v_hv = _mm512_max_epi32(
        v_neginf,
        _mm512_add_epi32(rps_loadu_i32x16(prev_h_jm1), rps_loadu_i32x16(subs)));
    __m512i v_ev = _mm512_max_epi32(
        v_neginf,
        _mm512_sub_epi32(rps_loadu_i32x16(prev_e_j), _mm512_set1_epi32(gap_extend)));
    v_ev = _mm512_max_epi32(
        v_ev,
        _mm512_max_epi32(
            v_neginf,
            _mm512_sub_epi32(rps_loadu_i32x16(prev_h_j), _mm512_set1_epi32(gap_oe))));
    v_hv = _mm512_max_epi32(v_hv, v_ev);
    rps_storeu_i32x16(hv_arr, v_hv);
    rps_storeu_i32x16(ev_arr, v_ev);
}

void rps_ungapped_xdrop_batch_avx512(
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
    const __m512i v_xdrop = _mm512_set1_epi32(xdrop);
    const __m512i v_one   = _mm512_set1_epi32(1);

    for (; k + 16 <= n; k += 16) {
        int32_t qi_cur[16], si_cur[16], sub_arr[16];
        int32_t out_ql[16], out_sl[16], out_qr[16], out_sr[16], out_sc[16];

        /* Left extension in 16-lane lockstep */
        __m512i v_qi      = _mm512_loadu_epi32((const void *)(q_pos + k));
        __m512i v_si      = _mm512_loadu_epi32((const void *)(db_pos + k));
        __m512i v_score   = _mm512_setzero_si512();
        __m512i v_best    = _mm512_setzero_si512();
        __m512i v_best_ql = _mm512_add_epi32(v_qi, v_one);
        __m512i v_best_sl = _mm512_add_epi32(v_si, v_one);

        uint32_t active_mask = 0xFFFFu;
        for (int i = 0; i < 16; i++) {
            qi_cur[i] = q_pos[k + i];
            si_cur[i] = db_pos[k + i];
            if (qi_cur[i] < 0 || si_cur[i] < prof_start[k + i]) {
                active_mask &= ~(1u << i);
            }
        }

        while (active_mask != 0) {
            for (int i = 0; i < 16; i++) {
                if ((active_mask >> i) & 1u) {
                    sub_arr[i] = pssm[(size_t)si_cur[i] * RPS_AA_SIZE + qseq[qi_cur[i]]];
                } else {
                    sub_arr[i] = 0;
                }
            }
            __m512i v_sub = _mm512_loadu_epi32((const void *)sub_arr);
            v_score = _mm512_add_epi32(v_score, v_sub);

            __mmask16 gt = _mm512_cmpgt_epi32_mask(v_score, v_best);
            v_best    = _mm512_mask_mov_epi32(v_best, gt, v_score);
            v_best_ql = _mm512_mask_mov_epi32(v_best_ql, gt, v_qi);
            v_best_sl = _mm512_mask_mov_epi32(v_best_sl, gt, v_si);

            __mmask16 drop = _mm512_cmplt_epi32_mask(v_score, _mm512_sub_epi32(v_best, v_xdrop));
            active_mask &= ~(uint32_t)drop;

            v_qi = _mm512_sub_epi32(v_qi, v_one);
            v_si = _mm512_sub_epi32(v_si, v_one);
            for (int i = 0; i < 16; i++) {
                if ((active_mask >> i) & 1u) {
                    qi_cur[i]--;
                    si_cur[i]--;
                    if (qi_cur[i] < 0 || si_cur[i] < prof_start[k + i]) {
                        active_mask &= ~(1u << i);
                    }
                }
            }
        }

        _mm512_storeu_epi32((void *)out_ql, v_best_ql);
        _mm512_storeu_epi32((void *)out_sl, v_best_sl);

        /* Right extension in 16-lane lockstep */
        __m512i v_best_qr = _mm512_loadu_epi32((const void *)(q_pos + k));
        __m512i v_best_sr = _mm512_loadu_epi32((const void *)(db_pos + k));
        v_qi = _mm512_add_epi32(v_best_qr, v_one);
        v_si = _mm512_add_epi32(v_best_sr, v_one);
        v_score = v_best;

        active_mask = 0xFFFFu;
        for (int i = 0; i < 16; i++) {
            qi_cur[i] = q_pos[k + i] + 1;
            si_cur[i] = db_pos[k + i] + 1;
            if (qi_cur[i] >= qlen || si_cur[i] >= prof_end[k + i]) {
                active_mask &= ~(1u << i);
            }
        }

        while (active_mask != 0) {
            for (int i = 0; i < 16; i++) {
                if ((active_mask >> i) & 1u) {
                    sub_arr[i] = pssm[(size_t)si_cur[i] * RPS_AA_SIZE + qseq[qi_cur[i]]];
                } else {
                    sub_arr[i] = 0;
                }
            }
            __m512i v_sub = _mm512_loadu_epi32((const void *)sub_arr);
            v_score = _mm512_add_epi32(v_score, v_sub);

            __mmask16 gt = _mm512_cmpgt_epi32_mask(v_score, v_best);
            v_best    = _mm512_mask_mov_epi32(v_best, gt, v_score);
            v_best_qr = _mm512_mask_mov_epi32(v_best_qr, gt, v_qi);
            v_best_sr = _mm512_mask_mov_epi32(v_best_sr, gt, v_si);

            __mmask16 drop = _mm512_cmplt_epi32_mask(v_score, _mm512_sub_epi32(v_best, v_xdrop));
            active_mask &= ~(uint32_t)drop;

            v_qi = _mm512_add_epi32(v_qi, v_one);
            v_si = _mm512_add_epi32(v_si, v_one);
            for (int i = 0; i < 16; i++) {
                if ((active_mask >> i) & 1u) {
                    qi_cur[i]++;
                    si_cur[i]++;
                    if (qi_cur[i] >= qlen || si_cur[i] >= prof_end[k + i]) {
                        active_mask &= ~(1u << i);
                    }
                }
            }
        }

        _mm512_storeu_epi32((void *)out_sc, v_best);
        _mm512_storeu_epi32((void *)out_qr, v_best_qr);
        _mm512_storeu_epi32((void *)out_sr, v_best_sr);

        for (int i = 0; i < 16; i++) {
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

RpsGapResult rps_gapped_pssm_xdrop_avx512(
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

        int32_t j_vec_lo = (j_start > j_lo + 1) ? j_start : (j_lo + 1);
        int32_t j_vec_hi = j_hi;
        if (j_vec_hi > max_j) j_vec_hi = max_j;

        int32_t j = j_start;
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

        /* 16-column unaligned AVX-512 blocks (zero cross-loop ZMM live ranges -> zero stack spills) */
        for (; j + 15 <= j_vec_hi; j += 16) {
            int32_t subs[16], hv_arr[16], ev_arr[16];
            if (dir >= 0) {
                const int32_t *p = prof_pssm + (size_t)(s_start + j - 1) * RPS_AA_SIZE + q_aa;
                for (int t = 0; t < 16; t++) subs[t] = p[(size_t)t * RPS_AA_SIZE];
            } else {
                const int32_t *p = prof_pssm + (size_t)(s_start - j) * RPS_AA_SIZE + q_aa;
                for (int t = 0; t < 16; t++) subs[t] = p[-(ptrdiff_t)t * RPS_AA_SIZE];
            }

            rps_gapped_block16_avx512(
                subs, prev_h + j - 1, prev_h + j, prev_e + j,
                gap_extend, gap_oe, hv_arr, ev_arr);

            int32_t thresh = best_score - xdrop;
            for (int t = 0; t < 16; t++) {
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
