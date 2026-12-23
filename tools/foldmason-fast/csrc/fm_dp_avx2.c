#include "fm_dp.h"
#include <immintrin.h>
#include <stdlib.h>
#include <string.h>

void fm_sw_batch_avx2(
    const uint8_t *q_aa, const uint8_t *q_3di, const int16_t *q_bias, int32_t q_len,
    const uint8_t *const *t_aa, const uint8_t *const *t_3di, const int32_t *t_lens,
    int32_t n_targets,
    const int16_t *sub_aa, const int16_t *sub_3di,
    int32_t gap_open, int32_t gap_extend,
    int32_t *out_scores) {
    const int32_t W = 8;
    const __m256i v_zero = _mm256_setzero_si256();
    const __m256i v_go = _mm256_set1_epi32(gap_open);
    const __m256i v_ge = _mm256_set1_epi32(gap_extend);
    const __m256i v_ninf = _mm256_set1_epi32(-1000000000);

    int32_t max_t_all = 0;
    for (int32_t k = 0; k < n_targets; k++) {
        if (t_lens[k] > max_t_all) max_t_all = t_lens[k];
    }
    if (q_len <= 0 || max_t_all <= 0) {
        for (int32_t k = 0; k < n_targets; k++) out_scores[k] = 0;
        return;
    }

    size_t vec_cap = (size_t)(max_t_all + 1);
    __m256i *h_buf = (__m256i *)aligned_alloc(32, vec_cap * sizeof(__m256i));
    __m256i *e_buf = (__m256i *)aligned_alloc(32, vec_cap * sizeof(__m256i));
    uint8_t *ta_t = (uint8_t *)malloc(vec_cap * W);
    uint8_t *t3_t = (uint8_t *)malloc(vec_cap * W);
    if (!h_buf || !e_buf || !ta_t || !t3_t) {
        free(h_buf);
        free(e_buf);
        free(ta_t);
        free(t3_t);
        fm_sw_batch_scalar(q_aa, q_3di, q_bias, q_len, t_aa, t_3di, t_lens, n_targets,
                           sub_aa, sub_3di, gap_open, gap_extend, out_scores);
        return;
    }

    for (int32_t base = 0; base < n_targets; base += W) {
        int32_t cnt = n_targets - base;
        if (cnt > W) cnt = W;
        int32_t max_t = 0;
        int32_t lens[8] = {0};
        for (int32_t k = 0; k < cnt; k++) {
            lens[k] = t_lens[base + k];
            if (lens[k] > max_t) max_t = lens[k];
        }
        if (max_t <= 0) {
            for (int32_t k = 0; k < cnt; k++) out_scores[base + k] = 0;
            continue;
        }
        memset(h_buf, 0, (size_t)(max_t + 1) * sizeof(__m256i));
        memset(e_buf, 0, (size_t)(max_t + 1) * sizeof(__m256i));
        memset(ta_t, 20, (size_t)max_t * W);
        memset(t3_t, 20, (size_t)max_t * W);
        for (int32_t k = 0; k < cnt; k++) {
            const uint8_t *sa = t_aa[base + k];
            const uint8_t *s3 = t_3di[base + k];
            int32_t lk = lens[k];
            for (int32_t j = 0; j < lk; j++) {
                ta_t[j * W + k] = sa[j];
                t3_t[j * W + k] = s3[j];
            }
        }

        __m256i v_best = v_zero;
        int32_t scores[8];
        for (int32_t i = 0; i < q_len; i++) {
            const int16_t *raa = sub_aa + (int32_t)q_aa[i] * FM_ALPH;
            const int16_t *r3d = sub_3di + (int32_t)q_3di[i] * FM_ALPH;
            int32_t bias = q_bias ? (int32_t)q_bias[i] : 0;
            __m256i v_f = v_ninf;
            __m256i v_h_diag = v_zero;
            __m256i v_h_left = v_zero;
            for (int32_t j = 0; j < max_t; j++) {
                const uint8_t *pa = ta_t + j * W;
                const uint8_t *p3 = t3_t + j * W;
                int32_t s0 = (int32_t)raa[pa[0]] + (int32_t)r3d[p3[0]] + bias;
                int32_t s1 = (int32_t)raa[pa[1]] + (int32_t)r3d[p3[1]] + bias;
                int32_t s2 = (int32_t)raa[pa[2]] + (int32_t)r3d[p3[2]] + bias;
                int32_t s3 = (int32_t)raa[pa[3]] + (int32_t)r3d[p3[3]] + bias;
                int32_t s4 = (int32_t)raa[pa[4]] + (int32_t)r3d[p3[4]] + bias;
                int32_t s5 = (int32_t)raa[pa[5]] + (int32_t)r3d[p3[5]] + bias;
                int32_t s6 = (int32_t)raa[pa[6]] + (int32_t)r3d[p3[6]] + bias;
                int32_t s7 = (int32_t)raa[pa[7]] + (int32_t)r3d[p3[7]] + bias;
                __m256i v_sub = _mm256_setr_epi32(s0, s1, s2, s3, s4, s5, s6, s7);

                __m256i v_h_up = h_buf[j + 1];
                __m256i v_e = _mm256_max_epi32(_mm256_sub_epi32(e_buf[j + 1], v_ge),
                                               _mm256_sub_epi32(v_h_up, v_go));
                e_buf[j + 1] = v_e;
                v_f = _mm256_max_epi32(_mm256_sub_epi32(v_f, v_ge),
                                       _mm256_sub_epi32(v_h_left, v_go));
                __m256i v_h = _mm256_add_epi32(v_h_diag, v_sub);
                v_h = _mm256_max_epi32(v_h, v_e);
                v_h = _mm256_max_epi32(v_h, v_f);
                v_h = _mm256_max_epi32(v_h, v_zero);

                // Mask lanes past target length so padded positions never update best.
                __m256i v_mask = _mm256_cmpgt_epi32(
                    _mm256_setr_epi32(lens[0], lens[1], lens[2], lens[3],
                                      lens[4], lens[5], lens[6], lens[7]),
                    _mm256_set1_epi32(j));
                v_best = _mm256_max_epi32(v_best, _mm256_and_si256(v_h, v_mask));

                v_h_diag = v_h_up;
                v_h_left = v_h;
                h_buf[j + 1] = v_h;
            }
        }
        _mm256_storeu_si256((__m256i *)scores, v_best);
        for (int32_t k = 0; k < cnt; k++) out_scores[base + k] = scores[k];
    }

    free(h_buf);
    free(e_buf);
    free(ta_t);
    free(t3_t);
}

void fm_prof_row_avx2(
    const float *a_3di, const float *a_aa,
    const float *b_3di_pssm, const float *b_aa_pssm,
    int32_t n_b, float bias, float *out_row) {
    const __m256 a3_0 = _mm256_loadu_ps(a_3di);
    const __m256 a3_1 = _mm256_loadu_ps(a_3di + 8);
    const __m256 a3_2 = _mm256_loadu_ps(a_3di + 16);
    const __m256 aa_0 = _mm256_loadu_ps(a_aa);
    const __m256 aa_1 = _mm256_loadu_ps(a_aa + 8);
    const __m256 aa_2 = _mm256_loadu_ps(a_aa + 16);

    for (int32_t j = 0; j < n_b; j++) {
        const float *b3 = b_3di_pssm + (size_t)j * 24;
        const float *ba = b_aa_pssm + (size_t)j * 24;
        __m256 acc = _mm256_mul_ps(a3_0, _mm256_loadu_ps(b3));
        acc = _mm256_fmadd_ps(a3_1, _mm256_loadu_ps(b3 + 8), acc);
        acc = _mm256_fmadd_ps(a3_2, _mm256_loadu_ps(b3 + 16), acc);
        acc = _mm256_fmadd_ps(aa_0, _mm256_loadu_ps(ba), acc);
        acc = _mm256_fmadd_ps(aa_1, _mm256_loadu_ps(ba + 8), acc);
        acc = _mm256_fmadd_ps(aa_2, _mm256_loadu_ps(ba + 16), acc);
        __m128 lo = _mm256_castps256_ps128(acc);
        __m128 hi = _mm256_extractf128_ps(acc, 1);
        __m128 s = _mm_add_ps(lo, hi);
        s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
        out_row[j] = bias + _mm_cvtss_f32(s);
    }
}
