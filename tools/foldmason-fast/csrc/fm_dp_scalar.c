#include "fm_dp.h"
#include <stdlib.h>
#include <string.h>

static inline int32_t max2_i32(int32_t a, int32_t b) { return a > b ? a : b; }

int32_t fm_sw_scalar(
    const uint8_t *q_aa, const uint8_t *q_3di, const int16_t *q_bias, int32_t q_len,
    const uint8_t *t_aa, const uint8_t *t_3di, int32_t t_len,
    const int16_t *sub_aa, const int16_t *sub_3di,
    int32_t gap_open, int32_t gap_extend,
    int32_t *h_buf, int32_t *e_buf) {
    if (q_len <= 0 || t_len <= 0) return 0;
    memset(h_buf, 0, (size_t)(t_len + 1) * sizeof(int32_t));
    memset(e_buf, 0, (size_t)(t_len + 1) * sizeof(int32_t));
    int32_t best = 0;
    int32_t neg_inf = -1000000000;
    for (int32_t i = 0; i < q_len; i++) {
        int32_t qa = (int32_t)q_aa[i] * FM_ALPH;
        int32_t q3 = (int32_t)q_3di[i] * FM_ALPH;
        int32_t bias = q_bias ? (int32_t)q_bias[i] : 0;
        const int16_t *raa = sub_aa + qa;
        const int16_t *r3d = sub_3di + q3;
        int32_t f = neg_inf;
        int32_t h_diag = 0;
        for (int32_t j = 0; j < t_len; j++) {
            int32_t h_up = h_buf[j + 1];
            int32_t e = max2_i32(e_buf[j + 1] - gap_extend, h_up - gap_open);
            e_buf[j + 1] = e;
            int32_t h_left = h_buf[j];
            f = max2_i32(f - gap_extend, h_left - gap_open);
            int32_t s = h_diag + (int32_t)raa[t_aa[j]] + (int32_t)r3d[t_3di[j]] + bias;
            int32_t h = max2_i32(0, max2_i32(s, max2_i32(e, f)));
            h_diag = h_up;
            h_buf[j + 1] = h;
            if (h > best) best = h;
        }
    }
    return best;
}

void fm_sw_batch_scalar(
    const uint8_t *q_aa, const uint8_t *q_3di, const int16_t *q_bias, int32_t q_len,
    const uint8_t *const *t_aa, const uint8_t *const *t_3di, const int32_t *t_lens,
    int32_t n_targets,
    const int16_t *sub_aa, const int16_t *sub_3di,
    int32_t gap_open, int32_t gap_extend,
    int32_t *out_scores) {
    int32_t max_t = 0;
    for (int32_t k = 0; k < n_targets; k++) {
        if (t_lens[k] > max_t) max_t = t_lens[k];
    }
    int32_t *h_buf = (int32_t *)malloc((size_t)(max_t + 1) * sizeof(int32_t));
    int32_t *e_buf = (int32_t *)malloc((size_t)(max_t + 1) * sizeof(int32_t));
    if (!h_buf || !e_buf) {
        free(h_buf);
        free(e_buf);
        for (int32_t k = 0; k < n_targets; k++) out_scores[k] = 0;
        return;
    }
    for (int32_t k = 0; k < n_targets; k++) {
        out_scores[k] = fm_sw_scalar(
            q_aa, q_3di, q_bias, q_len,
            t_aa[k], t_3di[k], t_lens[k],
            sub_aa, sub_3di, gap_open, gap_extend,
            h_buf, e_buf);
    }
    free(h_buf);
    free(e_buf);
}

void fm_prof_row_scalar(
    const float *a_3di, const float *a_aa,
    const float *b_3di_pssm, const float *b_aa_pssm,
    int32_t n_b, float bias, float *out_row) {
    for (int32_t j = 0; j < n_b; j++) {
        const float *b3 = b_3di_pssm + (size_t)j * 24;
        const float *ba = b_aa_pssm + (size_t)j * 24;
        float s = bias;
        for (int32_t c = 0; c < FM_ALPH; c++) {
            s += a_3di[c] * b3[c] + a_aa[c] * ba[c];
        }
        out_row[j] = s;
    }
}
