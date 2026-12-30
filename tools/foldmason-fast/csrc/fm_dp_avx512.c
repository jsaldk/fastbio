#include "fm_dp.h"
#include <immintrin.h>
#include <stdlib.h>
#include <string.h>

static void fm_sw_batch_avx512_i16_impl(
    const uint8_t *q_aa, const uint8_t *q_3di, const int16_t *q_bias, int32_t q_len,
    const uint8_t *const *t_aa, const uint8_t *const *t_3di, const int32_t *t_lens,
    int32_t n_targets,
    const int16_t *sub_aa, const int16_t *sub_3di,
    int32_t gap_open, int32_t gap_extend,
    int32_t max_t_all,
    int32_t *out_scores,
    FmSwScratch *scratch) {
    const int32_t W = 32;
    size_t vec_cap = (size_t)(max_t_all + 1);
    if (!fm_sw_scratch_ensure(scratch, vec_cap * sizeof(__m512i), vec_cap * (size_t)W)) {
        fm_sw_batch_avx2_scratch(
            q_aa, q_3di, q_bias, q_len, t_aa, t_3di, t_lens, n_targets,
            sub_aa, sub_3di, gap_open, gap_extend, out_scores, scratch);
        return;
    }
    __m512i *h_buf = (__m512i *)scratch->h_buf;
    __m512i *e_buf = (__m512i *)scratch->e_buf;
    uint8_t *ta_t = scratch->ta_t;
    uint8_t *t3_t = scratch->t3_t;

    const __m512i v_zero = _mm512_setzero_si512();
    const __m512i v_go = _mm512_set1_epi16((int16_t)gap_open);
    const __m512i v_ge = _mm512_set1_epi16((int16_t)gap_extend);
    const __m512i v_ninf = _mm512_set1_epi16((int16_t)-32768);
    const __m512i v_one = _mm512_set1_epi16(1);

    for (int32_t base = 0; base < n_targets; base += W) {
        int32_t cnt = n_targets - base;
        if (cnt > W) cnt = W;
        int32_t max_t = 0;
        int32_t min_t = INT32_MAX;
        int16_t lens[32] = {0};
        for (int32_t k = 0; k < cnt; k++) {
            int32_t lk = t_lens[base + k];
            lens[k] = (int16_t)lk;
            if (lk > max_t) max_t = lk;
            if (lk < min_t) min_t = lk;
        }
        if (max_t <= 0) {
            for (int32_t k = 0; k < cnt; k++) out_scores[base + k] = 0;
            continue;
        }
        if (min_t < 0) min_t = 0;

        memset(h_buf, 0, (size_t)(max_t + 1) * sizeof(__m512i));
        memset(e_buf, 0, (size_t)(max_t + 1) * sizeof(__m512i));
        if (cnt < W || min_t < max_t) {
            memset(ta_t, 20, (size_t)max_t * (size_t)W);
            memset(t3_t, 20, (size_t)max_t * (size_t)W);
        }
        for (int32_t k = 0; k < cnt; k++) {
            const uint8_t *sa = t_aa[base + k];
            const uint8_t *s3 = t_3di[base + k];
            int32_t lk = lens[k];
            for (int32_t j = 0; j < lk; j++) {
                ta_t[(size_t)j * (size_t)W + (size_t)k] = sa[j];
                t3_t[(size_t)j * (size_t)W + (size_t)k] = s3[j];
            }
        }

        const __m512i v_lens = _mm512_loadu_si512(lens);
        __m512i v_best = v_zero;
        int16_t aa_tbl[32], s3_tbl[32];
        memset(aa_tbl, 0, sizeof(aa_tbl));
        memset(s3_tbl, 0, sizeof(s3_tbl));

        for (int32_t i = 0; i < q_len; i++) {
            const int16_t *raa = sub_aa + (int32_t)q_aa[i] * FM_ALPH;
            const int16_t *r3d = sub_3di + (int32_t)q_3di[i] * FM_ALPH;
            int32_t bias = q_bias ? (int32_t)q_bias[i] : 0;
            for (int32_t c = 0; c < FM_ALPH; c++) {
                aa_tbl[c] = (int16_t)((int32_t)raa[c] + bias);
                s3_tbl[c] = r3d[c];
            }
            const __m512i v_raa_tbl = _mm512_loadu_si512(aa_tbl);
            const __m512i v_r3d_tbl = _mm512_loadu_si512(s3_tbl);
            __m512i v_f = v_ninf;
            __m512i v_h_diag = v_zero;
            __m512i v_h_left = v_zero;

            for (int32_t j = 0; j < min_t; j++) {
                __m512i v_idx_a = _mm512_cvtepu8_epi16(
                    _mm256_loadu_si256((const __m256i *)(ta_t + (size_t)j * 32)));
                __m512i v_idx_3 = _mm512_cvtepu8_epi16(
                    _mm256_loadu_si256((const __m256i *)(t3_t + (size_t)j * 32)));
                __m512i v_sub = _mm512_add_epi16(
                    _mm512_permutexvar_epi16(v_idx_a, v_raa_tbl),
                    _mm512_permutexvar_epi16(v_idx_3, v_r3d_tbl));

                __m512i v_h_up = _mm512_loadu_si512(&h_buf[j + 1]);
                __m512i v_e_prev = _mm512_loadu_si512(&e_buf[j + 1]);
                __m512i v_e = _mm512_max_epi16(_mm512_subs_epi16(v_e_prev, v_ge),
                                               _mm512_subs_epi16(v_h_up, v_go));
                _mm512_storeu_si512(&e_buf[j + 1], v_e);
                v_f = _mm512_max_epi16(_mm512_subs_epi16(v_f, v_ge),
                                       _mm512_subs_epi16(v_h_left, v_go));
                __m512i v_h = _mm512_adds_epi16(v_h_diag, v_sub);
                v_h = _mm512_max_epi16(v_h, v_e);
                v_h = _mm512_max_epi16(v_h, v_f);
                v_h = _mm512_max_epi16(v_h, v_zero);

                v_best = _mm512_max_epi16(v_best, v_h);

                v_h_diag = v_h_up;
                v_h_left = v_h;
                _mm512_storeu_si512(&h_buf[j + 1], v_h);
            }

            if (min_t < max_t) {
                __m512i v_j = _mm512_set1_epi16((int16_t)min_t);
                for (int32_t j = min_t; j < max_t; j++) {
                    __m512i v_idx_a = _mm512_cvtepu8_epi16(
                        _mm256_loadu_si256((const __m256i *)(ta_t + (size_t)j * 32)));
                    __m512i v_idx_3 = _mm512_cvtepu8_epi16(
                        _mm256_loadu_si256((const __m256i *)(t3_t + (size_t)j * 32)));
                    __m512i v_sub = _mm512_add_epi16(
                        _mm512_permutexvar_epi16(v_idx_a, v_raa_tbl),
                        _mm512_permutexvar_epi16(v_idx_3, v_r3d_tbl));

                    __m512i v_h_up = _mm512_loadu_si512(&h_buf[j + 1]);
                    __m512i v_e_prev = _mm512_loadu_si512(&e_buf[j + 1]);
                    __m512i v_e = _mm512_max_epi16(_mm512_subs_epi16(v_e_prev, v_ge),
                                                   _mm512_subs_epi16(v_h_up, v_go));
                    _mm512_storeu_si512(&e_buf[j + 1], v_e);
                    v_f = _mm512_max_epi16(_mm512_subs_epi16(v_f, v_ge),
                                           _mm512_subs_epi16(v_h_left, v_go));
                    __m512i v_h = _mm512_adds_epi16(v_h_diag, v_sub);
                    v_h = _mm512_max_epi16(v_h, v_e);
                    v_h = _mm512_max_epi16(v_h, v_f);
                    v_h = _mm512_max_epi16(v_h, v_zero);

                    __mmask32 mask = _mm512_cmpgt_epi16_mask(v_lens, v_j);
                    v_best = _mm512_mask_max_epi16(v_best, mask, v_best, v_h);

                    v_h_diag = v_h_up;
                    v_h_left = v_h;
                    _mm512_storeu_si512(&h_buf[j + 1], v_h);
                    v_j = _mm512_add_epi16(v_j, v_one);
                }
            }
        }
        int16_t scores[32];
        _mm512_storeu_si512(scores, v_best);
        for (int32_t k = 0; k < cnt; k++) out_scores[base + k] = (int32_t)scores[k];
    }
}

static void fm_sw_batch_avx512_i32_impl(
    const uint8_t *q_aa, const uint8_t *q_3di, const int16_t *q_bias, int32_t q_len,
    const uint8_t *const *t_aa, const uint8_t *const *t_3di, const int32_t *t_lens,
    int32_t n_targets,
    const int16_t *sub_aa, const int16_t *sub_3di,
    int32_t gap_open, int32_t gap_extend,
    int32_t max_t_all,
    int32_t *out_scores,
    FmSwScratch *scratch) {
    const int32_t W = 16;
    size_t vec_cap = (size_t)(max_t_all + 1);
    if (!fm_sw_scratch_ensure(scratch, vec_cap * sizeof(__m512i), vec_cap * (size_t)W)) {
        fm_sw_batch_avx2_scratch(
            q_aa, q_3di, q_bias, q_len, t_aa, t_3di, t_lens, n_targets,
            sub_aa, sub_3di, gap_open, gap_extend, out_scores, scratch);
        return;
    }
    __m512i *h_buf = (__m512i *)scratch->h_buf;
    __m512i *e_buf = (__m512i *)scratch->e_buf;
    uint8_t *ta_t = scratch->ta_t;
    uint8_t *t3_t = scratch->t3_t;

    const __m512i v_zero = _mm512_setzero_si512();
    const __m512i v_go = _mm512_set1_epi32(gap_open);
    const __m512i v_ge = _mm512_set1_epi32(gap_extend);
    const __m512i v_ninf = _mm512_set1_epi32(-1000000000);
    const __m512i v_one = _mm512_set1_epi32(1);

    for (int32_t base = 0; base < n_targets; base += W) {
        int32_t cnt = n_targets - base;
        if (cnt > W) cnt = W;
        int32_t max_t = 0;
        int32_t min_t = INT32_MAX;
        int32_t lens[16] = {0};
        for (int32_t k = 0; k < cnt; k++) {
            int32_t lk = t_lens[base + k];
            lens[k] = lk;
            if (lk > max_t) max_t = lk;
            if (lk < min_t) min_t = lk;
        }
        if (max_t <= 0) {
            for (int32_t k = 0; k < cnt; k++) out_scores[base + k] = 0;
            continue;
        }
        if (min_t < 0) min_t = 0;

        memset(h_buf, 0, (size_t)(max_t + 1) * sizeof(__m512i));
        memset(e_buf, 0, (size_t)(max_t + 1) * sizeof(__m512i));
        if (cnt < W || min_t < max_t) {
            memset(ta_t, 20, (size_t)max_t * (size_t)W);
            memset(t3_t, 20, (size_t)max_t * (size_t)W);
        }
        for (int32_t k = 0; k < cnt; k++) {
            const uint8_t *sa = t_aa[base + k];
            const uint8_t *s3 = t_3di[base + k];
            int32_t lk = lens[k];
            for (int32_t j = 0; j < lk; j++) {
                ta_t[(size_t)j * (size_t)W + (size_t)k] = sa[j];
                t3_t[(size_t)j * (size_t)W + (size_t)k] = s3[j];
            }
        }
        __m512i v_lens = _mm512_loadu_si512(lens);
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
            for (int32_t j = 0; j < min_t; j++) {
                __m512i v_idx_a = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)(ta_t + (size_t)j * (size_t)W)));
                __m512i v_idx_3 = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)(t3_t + (size_t)j * (size_t)W)));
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

                v_best = _mm512_max_epi32(v_best, v_h);

                v_h_diag = v_h_up;
                v_h_left = v_h;
                _mm512_storeu_si512(&h_buf[j + 1], v_h);
            }
            if (min_t < max_t) {
                __m512i v_j = _mm512_set1_epi32(min_t);
                for (int32_t j = min_t; j < max_t; j++) {
                    __m512i v_idx_a = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)(ta_t + (size_t)j * (size_t)W)));
                    __m512i v_idx_3 = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)(t3_t + (size_t)j * (size_t)W)));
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
        }
        _mm512_storeu_si512(scores, v_best);
        for (int32_t k = 0; k < cnt; k++) out_scores[base + k] = scores[k];
    }
}

void fm_sw_batch_avx512_scratch(
    const uint8_t *q_aa, const uint8_t *q_3di, const int16_t *q_bias, int32_t q_len,
    const uint8_t *const *t_aa, const uint8_t *const *t_3di, const int32_t *t_lens,
    int32_t n_targets,
    const int16_t *sub_aa, const int16_t *sub_3di,
    int32_t gap_open, int32_t gap_extend,
    int32_t *out_scores,
    FmSwScratch *scratch) {
    int32_t max_t_all = 0;
    for (int32_t k = 0; k < n_targets; k++) {
        if (t_lens[k] > max_t_all) max_t_all = t_lens[k];
    }
    if (q_len <= 0 || max_t_all <= 0) {
        for (int32_t k = 0; k < n_targets; k++) out_scores[k] = 0;
        return;
    }
    if (fm_sw_can_use_i16(
            q_aa, q_3di, q_bias, q_len, sub_aa, sub_3di, gap_open, gap_extend, max_t_all, 0)) {
        fm_sw_batch_avx512_i16_impl(
            q_aa, q_3di, q_bias, q_len, t_aa, t_3di, t_lens, n_targets,
            sub_aa, sub_3di, gap_open, gap_extend, max_t_all, out_scores, scratch);
    } else {
        fm_sw_batch_avx512_i32_impl(
            q_aa, q_3di, q_bias, q_len, t_aa, t_3di, t_lens, n_targets,
            sub_aa, sub_3di, gap_open, gap_extend, max_t_all, out_scores, scratch);
    }
}

void fm_sw_batch_avx512(
    const uint8_t *q_aa, const uint8_t *q_3di, const int16_t *q_bias, int32_t q_len,
    const uint8_t *const *t_aa, const uint8_t *const *t_3di, const int32_t *t_lens,
    int32_t n_targets,
    const int16_t *sub_aa, const int16_t *sub_3di,
    int32_t gap_open, int32_t gap_extend,
    int32_t *out_scores) {
    FmSwScratch s;
    fm_sw_scratch_init(&s);
    fm_sw_batch_avx512_scratch(
        q_aa, q_3di, q_bias, q_len, t_aa, t_3di, t_lens, n_targets,
        sub_aa, sub_3di, gap_open, gap_extend, out_scores, &s);
    fm_sw_scratch_free(&s);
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
