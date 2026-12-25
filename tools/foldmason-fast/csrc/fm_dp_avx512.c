#include "fm_dp.h"
#include <immintrin.h>
#include <stdlib.h>
#include <string.h>

void fm_sw_batch_avx512(
    const uint8_t *q_aa, const uint8_t *q_3di, const int16_t *q_bias, int32_t q_len,
    const uint8_t *const *t_aa, const uint8_t *const *t_3di, const int32_t *t_lens,
    int32_t n_targets,
    const int16_t *sub_aa, const int16_t *sub_3di,
    int32_t gap_open, int32_t gap_extend,
    int32_t *out_scores) {
    const int32_t W = 16;
    const __m512i v_zero = _mm512_setzero_si512();
    const __m512i v_go = _mm512_set1_epi32(gap_open);
    const __m512i v_ge = _mm512_set1_epi32(gap_extend);
    const __m512i v_ninf = _mm512_set1_epi32(-1000000000);

    int32_t max_t_all = 0;
    for (int32_t k = 0; k < n_targets; k++) {
        if (t_lens[k] > max_t_all) max_t_all = t_lens[k];
    }
    if (q_len <= 0 || max_t_all <= 0) {
        for (int32_t k = 0; k < n_targets; k++) out_scores[k] = 0;
        return;
    }

    size_t vec_cap = (size_t)(max_t_all + 1);
    __m512i *h_buf = (__m512i *)aligned_alloc(64, vec_cap * sizeof(__m512i));
    __m512i *e_buf = (__m512i *)aligned_alloc(64, vec_cap * sizeof(__m512i));
    uint8_t *ta_t = (uint8_t *)malloc(vec_cap * W);
    uint8_t *t3_t = (uint8_t *)malloc(vec_cap * W);
    if (!h_buf || !e_buf || !ta_t || !t3_t) {
        free(h_buf);
        free(e_buf);
        free(ta_t);
        free(t3_t);
        fm_sw_batch_avx2(q_aa, q_3di, q_bias, q_len, t_aa, t_3di, t_lens, n_targets,
                         sub_aa, sub_3di, gap_open, gap_extend, out_scores);
        return;
    }

    for (int32_t base = 0; base < n_targets; base += W) {
        int32_t cnt = n_targets - base;
        if (cnt > W) cnt = W;
        int32_t max_t = 0;
        int32_t lens[16] = {0};
        for (int32_t k = 0; k < cnt; k++) {
            lens[k] = t_lens[base + k];
            if (lens[k] > max_t) max_t = lens[k];
        }
        if (max_t <= 0) {
            for (int32_t k = 0; k < cnt; k++) out_scores[base + k] = 0;
            continue;
        }
        memset(h_buf, 0, (size_t)(max_t + 1) * sizeof(__m512i));
        memset(e_buf, 0, (size_t)(max_t + 1) * sizeof(__m512i));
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
        __m512i v_lens = _mm512_loadu_si512(lens);
        const __m512i v_one = _mm512_set1_epi32(1);
        __m512i v_best = v_zero;
        int32_t scores[16];
        int32_t raa_lo[16], raa_hi[16], r3d_lo[16], r3d_hi[16];
        for (int32_t i = 0; i < q_len; i++) {
            const int16_t *raa = sub_aa + (int32_t)q_aa[i] * FM_ALPH;
            const int16_t *r3d = sub_3di + (int32_t)q_3di[i] * FM_ALPH;
            int32_t bias = q_bias ? (int32_t)q_bias[i] : 0;
            for (int32_t c = 0; c < 16; c++) {
                raa_lo[c] = (int32_t)raa[c] + bias;
                r3d_lo[c] = (int32_t)r3d[c];
            }
            for (int32_t c = 0; c < 5; c++) {
                raa_hi[c] = (int32_t)raa[16 + c] + bias;
                r3d_hi[c] = (int32_t)r3d[16 + c];
            }
            for (int32_t c = 5; c < 16; c++) {
                raa_hi[c] = 0;
                r3d_hi[c] = 0;
            }
            __m512i v_raa_lo = _mm512_loadu_si512(raa_lo);
            __m512i v_raa_hi = _mm512_loadu_si512(raa_hi);
            __m512i v_r3d_lo = _mm512_loadu_si512(r3d_lo);
            __m512i v_r3d_hi = _mm512_loadu_si512(r3d_hi);
            __m512i v_f = v_ninf;
            __m512i v_h_diag = v_zero;
            __m512i v_h_left = v_zero;
            __m512i v_j = v_zero;
            for (int32_t j = 0; j < max_t; j++) {
                __m512i v_idx_a = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)(ta_t + j * W)));
                __m512i v_idx_3 = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)(t3_t + j * W)));
                __m512i v_sub = _mm512_add_epi32(
                    _mm512_permutex2var_epi32(v_raa_lo, v_idx_a, v_raa_hi),
                    _mm512_permutex2var_epi32(v_r3d_lo, v_idx_3, v_r3d_hi));
                __m512i v_h_up = _mm512_loadu_si512(&h_buf[j + 1]);
                __m512i v_e_prev = _mm512_loadu_si512(&e_buf[j + 1]);
                __m512i v_e = _mm512_max_epi32(_mm512_sub_epi32(v_e_prev, v_ge),
                                               _mm512_sub_epi32(v_h_up, v_go));
                _mm512_storeu_si512(&e_buf[j + 1], v_e);
                v_f = _mm512_max_epi32(_mm512_sub_epi32(v_f, v_ge),
                                       _mm512_sub_epi32(v_h_left, v_go));
                __m512i v_h = _mm512_add_epi32(v_h_diag, v_sub);
                v_h = _mm512_max_epi32(v_h, v_e);
                v_h = _mm512_max_epi32(v_h, v_f);
                v_h = _mm512_max_epi32(v_h, v_zero);

                __mmask16 mask = _mm512_cmpgt_epi32_mask(v_lens, v_j);
                v_best = _mm512_mask_max_epi32(v_best, mask, v_best, v_h);

                v_h_diag = v_h_up;
                v_h_left = v_h;
                _mm512_storeu_si512(&h_buf[j + 1], v_h);
                v_j = _mm512_add_epi32(v_j, v_one);
            }
        }
        _mm512_storeu_si512(scores, v_best);
        for (int32_t k = 0; k < cnt; k++) out_scores[base + k] = scores[k];
    }

    free(h_buf);
    free(e_buf);
    free(ta_t);
    free(t3_t);
}

void fm_prof_row_avx512(
    const float *a_3di, const float *a_aa,
    const float *b_3di_pssm, const float *b_aa_pssm,
    int32_t n_b, float bias, float *out_row) {
    const __m512 a3_0 = _mm512_loadu_ps(a_3di);
    const __m256 a3_1 = _mm256_loadu_ps(a_3di + 16);
    const __m512 aa_0 = _mm512_loadu_ps(a_aa);
    const __m256 aa_1 = _mm256_loadu_ps(a_aa + 16);

    for (int32_t j = 0; j < n_b; j++) {
        const float *b3 = b_3di_pssm + (size_t)j * 24;
        const float *ba = b_aa_pssm + (size_t)j * 24;
        __m512 acc16 = _mm512_mul_ps(a3_0, _mm512_loadu_ps(b3));
        acc16 = _mm512_fmadd_ps(aa_0, _mm512_loadu_ps(ba), acc16);
        __m256 acc8 = _mm256_mul_ps(a3_1, _mm256_loadu_ps(b3 + 16));
        acc8 = _mm256_fmadd_ps(aa_1, _mm256_loadu_ps(ba + 16), acc8);
        float s = _mm512_reduce_add_ps(acc16);
        __m128 lo = _mm256_castps256_ps128(acc8);
        __m128 hi = _mm256_extractf128_ps(acc8, 1);
        __m128 r = _mm_add_ps(lo, hi);
        r = _mm_add_ps(r, _mm_movehl_ps(r, r));
        r = _mm_add_ss(r, _mm_shuffle_ps(r, r, 1));
        out_row[j] = bias + s + _mm_cvtss_f32(r);
    }
}
