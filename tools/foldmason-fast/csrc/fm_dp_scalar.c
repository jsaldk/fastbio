#include "fm_dp.h"
#include <stdlib.h>
#include <string.h>

static inline int32_t max2_i32(int32_t a, int32_t b) { return a > b ? a : b; }

void fm_sw_scratch_init(FmSwScratch *s) {
    s->h_buf = NULL;
    s->e_buf = NULL;
    s->ta_t = NULL;
    s->t3_t = NULL;
    s->buf_bytes = 0;
    s->seq_bytes = 0;
}

void fm_sw_scratch_free(FmSwScratch *s) {
    free(s->h_buf);
    free(s->e_buf);
    free(s->ta_t);
    free(s->t3_t);
    fm_sw_scratch_init(s);
}

int fm_sw_scratch_ensure(FmSwScratch *s, size_t need_buf_bytes, size_t need_seq_bytes) {
    if (need_buf_bytes > s->buf_bytes) {
        size_t cap = (need_buf_bytes + 63u) & ~(size_t)63u;
        if (cap < 64u) cap = 64u;
        void *nh = aligned_alloc(64, cap);
        void *ne = aligned_alloc(64, cap);
        if (!nh || !ne) {
            free(nh);
            free(ne);
            return 0;
        }
        free(s->h_buf);
        free(s->e_buf);
        s->h_buf = nh;
        s->e_buf = ne;
        s->buf_bytes = cap;
    }
    if (need_seq_bytes > s->seq_bytes) {
        size_t cap = (need_seq_bytes + 63u) & ~(size_t)63u;
        if (cap < 64u) cap = 64u;
        uint8_t *nta = (uint8_t *)aligned_alloc(64, cap);
        uint8_t *nt3 = (uint8_t *)aligned_alloc(64, cap);
        if (!nta || !nt3) {
            free(nta);
            free(nt3);
            return 0;
        }
        free(s->ta_t);
        free(s->t3_t);
        s->ta_t = nta;
        s->t3_t = nt3;
        s->seq_bytes = cap;
    }
    return 1;
}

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

void fm_sw_batch_scalar_scratch(
    const uint8_t *q_aa, const uint8_t *q_3di, const int16_t *q_bias, int32_t q_len,
    const uint8_t *const *t_aa, const uint8_t *const *t_3di, const int32_t *t_lens,
    int32_t n_targets,
    const int16_t *sub_aa, const int16_t *sub_3di,
    int32_t gap_open, int32_t gap_extend,
    int32_t *out_scores,
    FmSwScratch *scratch) {
    int32_t max_t = 0;
    for (int32_t k = 0; k < n_targets; k++) {
        if (t_lens[k] > max_t) max_t = t_lens[k];
    }
    if (q_len <= 0 || max_t <= 0) {
        for (int32_t k = 0; k < n_targets; k++) out_scores[k] = 0;
        return;
    }
    if (!fm_sw_scratch_ensure(scratch, (size_t)(max_t + 1) * sizeof(int32_t), 0)) {
        for (int32_t k = 0; k < n_targets; k++) out_scores[k] = 0;
        return;
    }
    int32_t *h_buf = (int32_t *)scratch->h_buf;
    int32_t *e_buf = (int32_t *)scratch->e_buf;
    for (int32_t k = 0; k < n_targets; k++) {
        out_scores[k] = fm_sw_scalar(
            q_aa, q_3di, q_bias, q_len,
            t_aa[k], t_3di[k], t_lens[k],
            sub_aa, sub_3di, gap_open, gap_extend,
            h_buf, e_buf);
    }
}

void fm_sw_batch_scalar(
    const uint8_t *q_aa, const uint8_t *q_3di, const int16_t *q_bias, int32_t q_len,
    const uint8_t *const *t_aa, const uint8_t *const *t_3di, const int32_t *t_lens,
    int32_t n_targets,
    const int16_t *sub_aa, const int16_t *sub_3di,
    int32_t gap_open, int32_t gap_extend,
    int32_t *out_scores) {
    FmSwScratch s;
    fm_sw_scratch_init(&s);
    fm_sw_batch_scalar_scratch(
        q_aa, q_3di, q_bias, q_len, t_aa, t_3di, t_lens, n_targets,
        sub_aa, sub_3di, gap_open, gap_extend, out_scores, &s);
    fm_sw_scratch_free(&s);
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
