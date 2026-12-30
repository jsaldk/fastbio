#ifndef FM_DP_H
#define FM_DP_H

#include <stddef.h>
#include <stdint.h>

#define FM_ALPH 21

typedef struct {
    void *h_buf;
    void *e_buf;
    uint8_t *ta_t;
    uint8_t *t3_t;
    size_t buf_bytes;
    size_t seq_bytes;
} FmSwScratch;

void fm_sw_scratch_init(FmSwScratch *s);
void fm_sw_scratch_free(FmSwScratch *s);
int fm_sw_scratch_ensure(FmSwScratch *s, size_t need_buf_bytes, size_t need_seq_bytes);

static inline int fm_sw_can_use_i16(
    const uint8_t *q_aa, const uint8_t *q_3di, const int16_t *q_bias, int32_t q_len,
    const int16_t *sub_aa, const int16_t *sub_3di,
    int32_t gap_open, int32_t gap_extend, int32_t max_t_all, int require_i8_lut) {
    if (gap_open < 0 || gap_extend < 0) return 0;
    if ((int64_t)gap_open + (int64_t)gap_extend > 32767) return 0;
    if (max_t_all > 32767) return 0;

    int32_t aa_max[FM_ALPH], aa_min[FM_ALPH];
    int32_t s3_max[FM_ALPH], s3_min[FM_ALPH];
    for (int32_t r = 0; r < FM_ALPH; r++) {
        const int16_t *ra = sub_aa + r * FM_ALPH;
        const int16_t *r3 = sub_3di + r * FM_ALPH;
        int32_t amx = ra[0], amn = ra[0];
        int32_t smx = r3[0], smn = r3[0];
        for (int32_t c = 1; c < FM_ALPH; c++) {
            if (ra[c] > amx) amx = ra[c];
            if (ra[c] < amn) amn = ra[c];
            if (r3[c] > smx) smx = r3[c];
            if (r3[c] < smn) smn = r3[c];
        }
        aa_max[r] = amx;
        aa_min[r] = amn;
        s3_max[r] = smx;
        s3_min[r] = smn;
    }

    int64_t u_bound = 0;
    for (int32_t p = 0; p < q_len; p++) {
        int32_t qa = (int32_t)q_aa[p];
        int32_t q3 = (int32_t)q_3di[p];
        int32_t bias = q_bias ? (int32_t)q_bias[p] : 0;
        int32_t ra_mx = aa_max[qa] + bias;
        int32_t ra_mn = aa_min[qa] + bias;
        int32_t r3_mx = s3_max[q3];
        int32_t r3_mn = s3_min[q3];
        if (require_i8_lut) {
            if (ra_mn < -128 || ra_mx > 127 || r3_mn < -128 || r3_mx > 127) return 0;
        } else {
            if (ra_mn < -32768 || ra_mx > 32767) return 0;
        }
        int32_t row_mx = ra_mx + r3_mx;
        int32_t row_mn = ra_mn + r3_mn;
        if (row_mn < -32768 || row_mx > 32767) return 0;
        if (row_mx > 0) {
            u_bound += row_mx;
            if (u_bound > 32767) return 0;
        }
    }
    return 1;
}

int32_t fm_sw_scalar(
    const uint8_t *q_aa, const uint8_t *q_3di, const int16_t *q_bias, int32_t q_len,
    const uint8_t *t_aa, const uint8_t *t_3di, int32_t t_len,
    const int16_t *sub_aa, const int16_t *sub_3di,
    int32_t gap_open, int32_t gap_extend,
    int32_t *h_buf, int32_t *e_buf);

void fm_sw_batch_scalar_scratch(
    const uint8_t *q_aa, const uint8_t *q_3di, const int16_t *q_bias, int32_t q_len,
    const uint8_t *const *t_aa, const uint8_t *const *t_3di, const int32_t *t_lens,
    int32_t n_targets,
    const int16_t *sub_aa, const int16_t *sub_3di,
    int32_t gap_open, int32_t gap_extend,
    int32_t *out_scores,
    FmSwScratch *scratch);

void fm_sw_batch_avx2_scratch(
    const uint8_t *q_aa, const uint8_t *q_3di, const int16_t *q_bias, int32_t q_len,
    const uint8_t *const *t_aa, const uint8_t *const *t_3di, const int32_t *t_lens,
    int32_t n_targets,
    const int16_t *sub_aa, const int16_t *sub_3di,
    int32_t gap_open, int32_t gap_extend,
    int32_t *out_scores,
    FmSwScratch *scratch);

void fm_sw_batch_avx512_scratch(
    const uint8_t *q_aa, const uint8_t *q_3di, const int16_t *q_bias, int32_t q_len,
    const uint8_t *const *t_aa, const uint8_t *const *t_3di, const int32_t *t_lens,
    int32_t n_targets,
    const int16_t *sub_aa, const int16_t *sub_3di,
    int32_t gap_open, int32_t gap_extend,
    int32_t *out_scores,
    FmSwScratch *scratch);

void fm_sw_batch_scalar(
    const uint8_t *q_aa, const uint8_t *q_3di, const int16_t *q_bias, int32_t q_len,
    const uint8_t *const *t_aa, const uint8_t *const *t_3di, const int32_t *t_lens,
    int32_t n_targets,
    const int16_t *sub_aa, const int16_t *sub_3di,
    int32_t gap_open, int32_t gap_extend,
    int32_t *out_scores);

void fm_sw_batch_avx2(
    const uint8_t *q_aa, const uint8_t *q_3di, const int16_t *q_bias, int32_t q_len,
    const uint8_t *const *t_aa, const uint8_t *const *t_3di, const int32_t *t_lens,
    int32_t n_targets,
    const int16_t *sub_aa, const int16_t *sub_3di,
    int32_t gap_open, int32_t gap_extend,
    int32_t *out_scores);

void fm_sw_batch_avx512(
    const uint8_t *q_aa, const uint8_t *q_3di, const int16_t *q_bias, int32_t q_len,
    const uint8_t *const *t_aa, const uint8_t *const *t_3di, const int32_t *t_lens,
    int32_t n_targets,
    const int16_t *sub_aa, const int16_t *sub_3di,
    int32_t gap_open, int32_t gap_extend,
    int32_t *out_scores);

void fm_prof_row_scalar(
    const float *a_3di, const float *a_aa,
    const float *b_3di_pssm, const float *b_aa_pssm,
    int32_t n_b, float bias, float *out_row);

void fm_prof_row_avx2(
    const float *a_3di, const float *a_aa,
    const float *b_3di_pssm, const float *b_aa_pssm,
    int32_t n_b, float bias, float *out_row);

void fm_prof_row_avx512(
    const float *a_3di, const float *a_aa,
    const float *b_3di_pssm, const float *b_aa_pssm,
    int32_t n_b, float bias, float *out_row);

#endif
