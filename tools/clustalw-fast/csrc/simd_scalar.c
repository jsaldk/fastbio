#include "clustalw_simd.h"

void cw_pw_forward_scalar_i32(
    const uint8_t *seq1,
    int32_t n,
    const uint8_t *seq2,
    int32_t m,
    const int32_t *mat_i32,
    int32_t gap_open,
    int32_t gap_extend,
    int32_t *hh_buf,
    int32_t *dd_buf,
    int32_t *out_max_score,
    int32_t *out_se1,
    int32_t *out_se2)
{
    int32_t max_score = 0;
    int32_t se1 = 0;
    int32_t se2 = 0;
    int32_t go_ge = gap_open + gap_extend;

    for (int32_t j = 0; j <= m; j++) {
        hh_buf[j] = 0;
        dd_buf[j] = -gap_open;
    }

    for (int32_t i = 1; i <= n; i++) {
        const int32_t *row = mat_i32 + ((int32_t)seq1[i] << 5);
        int32_t hh = 0;
        int32_t p = 0;
        int32_t f = -gap_open;
        for (int32_t j = 1; j <= m; j++) {
            int32_t f_ext = f - gap_extend;
            int32_t f_opn = hh - go_ge;
            f = (f_ext < f_opn) ? f_opn : f_ext;

            int32_t hj = hh_buf[j];
            int32_t e_ext = dd_buf[j] - gap_extend;
            int32_t e_opn = hj - go_ge;
            int32_t e = (e_ext < e_opn) ? e_opn : e_ext;

            hh = p + row[seq2[j]];
            if (hh < f) hh = f;
            if (hh < e) hh = e;
            if (hh < 0) hh = 0;

            p = hj;
            hh_buf[j] = hh;
            dd_buf[j] = e;

            if (hh > max_score) {
                max_score = hh;
                se1 = i;
                se2 = j;
            }
        }
    }

    *out_max_score = max_score;
    *out_se1 = se1;
    *out_se2 = se2;
}

void cw_pw_forward_batch_scalar_i16(
    const uint8_t *seq1,
    int32_t n,
    const uint8_t *seq2_packed,
    const int32_t *m_lens,
    int32_t max_m,
    const int16_t *mat_i16,
    const int32_t *gap_open,
    int32_t gap_extend,
    int32_t *hh_buf,
    int32_t *dd_buf,
    int32_t *out_max_score,
    int32_t *out_se1,
    int32_t *out_se2)
{
    (void)max_m;
    int32_t m = m_lens[0];
    int32_t go = gap_open[0];
    int32_t go_ge = go + gap_extend;
    int32_t max_score = 0;
    int32_t se1 = 0;
    int32_t se2 = 0;

    for (int32_t j = 0; j <= m; j++) {
        hh_buf[j] = 0;
        dd_buf[j] = -go;
    }

    for (int32_t i = 1; i <= n; i++) {
        const int16_t *row = mat_i16 + ((int32_t)seq1[i] << 5);
        int32_t hh = 0;
        int32_t p = 0;
        int32_t f = -go;
        for (int32_t j = 1; j <= m; j++) {
            int32_t f_ext = f - gap_extend;
            int32_t f_opn = hh - go_ge;
            f = (f_ext < f_opn) ? f_opn : f_ext;

            int32_t hj = hh_buf[j];
            int32_t e_ext = dd_buf[j] - gap_extend;
            int32_t e_opn = hj - go_ge;
            int32_t e = (e_ext < e_opn) ? e_opn : e_ext;

            hh = p + (int32_t)row[seq2_packed[j]];
            if (hh < f) hh = f;
            if (hh < e) hh = e;
            if (hh < 0) hh = 0;

            p = hj;
            hh_buf[j] = hh;
            dd_buf[j] = e;

            if (hh > max_score) {
                max_score = hh;
                se1 = i;
                se2 = j;
            }
        }
    }

    out_max_score[0] = max_score;
    out_se1[0] = se1;
    out_se2[0] = se2;
}

void cw_pw_reverse_batch_scalar_i16(
    const uint8_t *seq1,
    const int32_t *se1,
    int32_t max_se1,
    const uint8_t *seq2_rev_packed,
    const int32_t *se2,
    int32_t max_se2,
    const int16_t *mat_i16,
    const int32_t *gap_open,
    int32_t gap_extend,
    const int32_t *max_score,
    int32_t *hh_buf,
    int32_t *dd_buf,
    int32_t *out_sb1,
    int32_t *out_sb2)
{
    (void)max_se1;
    (void)max_se2;
    int32_t s1 = se1[0];
    int32_t s2 = se2[0];
    int32_t go = gap_open[0];
    int32_t go_ge = go + gap_extend;
    int32_t target = max_score[0];
    int32_t cost = 0;
    int32_t sb1 = 1;
    int32_t sb2 = 1;

    for (int32_t rj = 0; rj < s2; rj++) {
        hh_buf[rj] = -1;
        dd_buf[rj] = -1;
    }

    for (int32_t i = s1; i > 0; i--) {
        const int16_t *row = mat_i16 + ((int32_t)seq1[i] << 5);
        int32_t hh = -1;
        int32_t f = -1;
        int32_t p = (i == s1) ? 0 : -1;
        for (int32_t rj = 0; rj < s2; rj++) {
            int32_t f_ext = f - gap_extend;
            int32_t f_opn = hh - go_ge;
            f = (f_ext < f_opn) ? f_opn : f_ext;

            int32_t hj = hh_buf[rj];
            int32_t e_ext = dd_buf[rj] - gap_extend;
            int32_t e_opn = hj - go_ge;
            int32_t e = (e_ext < e_opn) ? e_opn : e_ext;

            hh = p + (int32_t)row[seq2_rev_packed[rj]];
            if (hh < f) hh = f;
            if (hh < e) hh = e;

            p = hj;
            hh_buf[rj] = hh;
            dd_buf[rj] = e;

            if (hh > cost) {
                cost = hh;
                sb1 = i;
                sb2 = s2 - rj;
                if (cost >= target) {
                    break;
                }
            }
        }
        if (cost >= target) {
            break;
        }
    }

    out_sb1[0] = sb1;
    out_sb2[0] = sb2;
}

void cw_pw_diff_mid_batch_scalar_i32(
    const uint8_t *seq1_fwd_packed,
    const uint8_t *seq1_rev_packed,
    const uint8_t *seq2_fwd_packed,
    const uint8_t *seq2_rev_packed,
    const int32_t *midi_vec,
    const int32_t *rev_rows_vec,
    const int32_t *n_vec,
    int32_t max_midi,
    int32_t max_rev_rows,
    int32_t max_n,
    const int32_t *tb_vec,
    const int32_t *te_vec,
    const int32_t *go_vec,
    int32_t ge,
    const int32_t *mat_i32,
    int32_t *hh_buf,
    int32_t *dd_buf,
    int32_t *rr_buf,
    int32_t *ss_buf,
    int32_t *out_midj,
    int32_t *out_type)
{
    (void)max_midi;
    (void)max_rev_rows;
    (void)max_n;
    int32_t midi = midi_vec[0];
    int32_t rev_rows = rev_rows_vec[0];
    int32_t n = n_vec[0];
    int32_t tb = tb_vec[0];
    int32_t te = te_vec[0];
    int32_t go = go_vec[0];
    int32_t go_ge = go + ge;

    hh_buf[0] = 0;
    int32_t t = -tb;
    for (int32_t j = 1; j <= n; j++) {
        t -= ge;
        hh_buf[j] = t;
        dd_buf[j] = t - go;
    }

    t = -tb;
    for (int32_t i = 1; i <= midi; i++) {
        const int32_t *row = mat_i32 + ((int32_t)seq1_fwd_packed[i] << 5);
        int32_t s = hh_buf[0];
        t -= ge;
        int32_t hh = t;
        hh_buf[0] = hh;
        int32_t f = t - go;
        for (int32_t j = 1; j <= n; j++) {
            int32_t t1 = hh - go_ge;
            f -= ge;
            if (t1 > f) f = t1;
            int32_t hj = hh_buf[j];
            int32_t t2 = hj - go_ge;
            int32_t e = dd_buf[j] - ge;
            if (t2 > e) e = t2;
            hh = s + row[seq2_fwd_packed[j]];
            if (f > hh) hh = f;
            if (e > hh) hh = e;
            s = hj;
            hh_buf[j] = hh;
            dd_buf[j] = e;
        }
    }
    dd_buf[0] = hh_buf[0];

    rr_buf[0] = 0;
    t = -te;
    for (int32_t rj = 0; rj < n; rj++) {
        t -= ge;
        rr_buf[rj + 1] = t;
        ss_buf[rj + 1] = t - go;
    }

    t = -te;
    for (int32_t ri = 0; ri < rev_rows; ri++) {
        const int32_t *row = mat_i32 + ((int32_t)seq1_rev_packed[ri] << 5);
        int32_t s = rr_buf[0];
        t -= ge;
        int32_t hh = t;
        rr_buf[0] = hh;
        int32_t f = t - go;
        for (int32_t rj = 0; rj < n; rj++) {
            int32_t col = rj + 1;
            int32_t t1 = hh - go_ge;
            f -= ge;
            if (t1 > f) f = t1;
            int32_t r_cur = rr_buf[col];
            int32_t t2 = r_cur - go_ge;
            int32_t e = ss_buf[col] - ge;
            if (t2 > e) e = t2;
            hh = s + row[seq2_rev_packed[rj]];
            if (f > hh) hh = f;
            if (e > hh) hh = e;
            s = r_cur;
            rr_buf[col] = hh;
            ss_buf[col] = e;
        }
    }
    ss_buf[0] = rr_buf[0];

    int32_t midh = hh_buf[0] + rr_buf[n];
    int32_t midj = 0;
    int32_t type = 1;
    for (int32_t j = 0; j <= n; j++) {
        int32_t rj = n - j;
        int32_t hh = hh_buf[j] + rr_buf[rj];
        if (hh >= midh && (hh > midh || (hh_buf[j] != dd_buf[j] && rr_buf[rj] == ss_buf[rj]))) {
            midh = hh;
            midj = j;
        }
    }
    for (int32_t j = n; j >= 0; j--) {
        int32_t rj = n - j;
        int32_t hh = dd_buf[j] + ss_buf[rj] + go;
        if (hh > midh) {
            midh = hh;
            midj = j;
            type = 2;
        }
    }
    out_midj[0] = midj;
    out_type[0] = type;
}

void cw_prf_score_matrix_scalar_i16(
    const int16_t *p1,
    int32_t m,
    const int16_t *p2,
    int32_t n,
    int32_t *out)
{
    for (int32_t i = 0; i < m; i++) {
        const int16_t *a = p1 + (size_t)i * 32;
        int32_t *out_row = out + (size_t)i * (size_t)n;
        for (int32_t j = 0; j < n; j++) {
            const int16_t *b = p2 + (size_t)j * 32;
            int32_t acc = 0;
            for (int32_t k = 0; k < 32; k++) {
                acc += (int32_t)a[k] * (int32_t)b[k];
            }
            out_row[j] = acc / 10;
        }
    }
}

#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif
void cw_nj_scan_block_scalar_f64(
    const double *row,
    const double *rsum,
    int32_t len,
    double fnseqs2,
    double two_sumd,
    double djq,
    double *out_min,
    int32_t *out_idx)
{
    double best = __builtin_inf();
    int32_t best_k = -1;
    for (int32_t k = 0; k < len; k++) {
        double p = fnseqs2 * row[k];
        double s = p + two_sumd;
        double d1 = s - rsum[k];
        double total = d1 - djq;
        if (total < best) {
            best = total;
            best_k = k;
        }
    }
    *out_min = best;
    *out_idx = best_k;
}
