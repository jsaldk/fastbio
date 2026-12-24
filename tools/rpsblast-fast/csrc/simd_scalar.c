#include "simd_kernels.h"

void rps_ungapped_xdrop_batch_scalar(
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
    for (int32_t k = 0; k < n; k++) {
        int32_t q0 = q_pos[k];
        int32_t s0 = db_pos[k];
        int32_t ps = prof_start[k];
        int32_t pe = prof_end[k];

        /* Left extension starting at (q0, s0) inclusive */
        int32_t score = 0;
        int32_t best_l = 0;
        int32_t best_ql = q0 + 1;
        int32_t best_sl = s0 + 1;

        int32_t qi = q0;
        int32_t si = s0;
        while (qi >= 0 && si >= ps) {
            uint8_t aa = qseq[qi];
            score += pssm[(size_t)si * RPS_AA_SIZE + aa];
            if (score > best_l) {
                best_l = score;
                best_ql = qi;
                best_sl = si;
            } else if (score < best_l - xdrop) {
                break;
            }
            qi--;
            si--;
        }

        /* Right extension starting at (q0 + 1, s0 + 1) */
        score = best_l;
        int32_t best = best_l;
        int32_t best_qr = q0;
        int32_t best_sr = s0;

        qi = q0 + 1;
        si = s0 + 1;
        while (qi < qlen && si < pe) {
            uint8_t aa = qseq[qi];
            score += pssm[(size_t)si * RPS_AA_SIZE + aa];
            if (score > best) {
                best = score;
                best_qr = qi;
                best_sr = si;
            } else if (score < best - xdrop) {
                break;
            }
            qi++;
            si++;
        }

        out[k].score   = best;
        out[k].q_start = best_ql;
        out[k].q_end   = best_qr;
        out[k].s_start = best_sl;
        out[k].s_end   = best_sr;
    }
}

RpsGapResult rps_gapped_pssm_xdrop_scalar(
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

    /* Row 0 initialization: H[0][0] = 0, H[0][j] = -(gap_open + gap_extend * j) */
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

        /* j = 0 column if j_lo == 0 */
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

        int32_t thresh = best_score - xdrop;
        for (int32_t j = j_start; j <= max_j; j++) {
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

        /* Swap row buffers */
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
