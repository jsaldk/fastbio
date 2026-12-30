#include "fm_dp.h"
#include <immintrin.h>
#include <stdlib.h>
#include <string.h>

static void fm_sw_batch_avx2_i16_impl(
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
    if (!fm_sw_scratch_ensure(scratch, vec_cap * sizeof(__m256i), vec_cap * (size_t)W)) {
        fm_sw_batch_scalar_scratch(
            q_aa, q_3di, q_bias, q_len, t_aa, t_3di, t_lens, n_targets,
            sub_aa, sub_3di, gap_open, gap_extend, out_scores, scratch);
        return;
    }
    __m256i *h_buf = (__m256i *)scratch->h_buf;
    __m256i *e_buf = (__m256i *)scratch->e_buf;
    uint8_t *ta_t = scratch->ta_t;
    uint8_t *t3_t = scratch->t3_t;

    const __m256i v_zero = _mm256_setzero_si256();
    const __m256i v_go = _mm256_set1_epi16((int16_t)gap_open);
    const __m256i v_ge = _mm256_set1_epi16((int16_t)gap_extend);
    const __m256i v_ninf = _mm256_set1_epi16((int16_t)-32768);
    const __m256i v_one = _mm256_set1_epi16(1);
    const __m128i v_15 = _mm_set1_epi8(15);

    for (int32_t base = 0; base < n_targets; base += W) {
        int32_t cnt = n_targets - base;
        if (cnt > W) cnt = W;
        int32_t max_t = 0;
        int32_t min_t = INT32_MAX;
        int16_t lens[16] = {0};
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

        memset(h_buf, 0, (size_t)(max_t + 1) * sizeof(__m256i));
        memset(e_buf, 0, (size_t)(max_t + 1) * sizeof(__m256i));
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

        const __m256i v_lens = _mm256_loadu_si256((const __m256i *)lens);
        __m256i v_best = v_zero;
        int8_t aa_lo[16], aa_hi[16], s3_lo[16], s3_hi[16];
        memset(aa_hi, 0, sizeof(aa_hi));
        memset(s3_hi, 0, sizeof(s3_hi));

        for (int32_t i = 0; i < q_len; i++) {
            const int16_t *raa = sub_aa + (int32_t)q_aa[i] * FM_ALPH;
            const int16_t *r3d = sub_3di + (int32_t)q_3di[i] * FM_ALPH;
            int32_t bias = q_bias ? (int32_t)q_bias[i] : 0;
            for (int32_t c = 0; c < 16; c++) {
                aa_lo[c] = (int8_t)(raa[c] + bias);
                s3_lo[c] = (int8_t)r3d[c];
            }
            for (int32_t c = 0; c < 5; c++) {
                aa_hi[c] = (int8_t)(raa[16 + c] + bias);
                s3_hi[c] = (int8_t)r3d[16 + c];
            }
            const __m128i lut_aa_lo = _mm_loadu_si128((const __m128i *)aa_lo);
            const __m128i lut_aa_hi = _mm_loadu_si128((const __m128i *)aa_hi);
            const __m128i lut_3d_lo = _mm_loadu_si128((const __m128i *)s3_lo);
            const __m128i lut_3d_hi = _mm_loadu_si128((const __m128i *)s3_hi);

            __m256i v_f = v_ninf;
            __m256i v_h_diag = v_zero;
            __m256i v_h_left = v_zero;

            for (int32_t j = 0; j < min_t; j++) {
                __m128i ia = _mm_loadu_si128((const __m128i *)(ta_t + (size_t)j * 16));
                __m128i i3 = _mm_loadu_si128((const __m128i *)(t3_t + (size_t)j * 16));
                __m128i sa = _mm_blendv_epi8(
                    _mm_shuffle_epi8(lut_aa_lo, ia),
                    _mm_shuffle_epi8(lut_aa_hi, ia),
                    _mm_cmpgt_epi8(ia, v_15));
                __m128i s3 = _mm_blendv_epi8(
                    _mm_shuffle_epi8(lut_3d_lo, i3),
                    _mm_shuffle_epi8(lut_3d_hi, i3),
                    _mm_cmpgt_epi8(i3, v_15));
                __m256i v_sub = _mm256_add_epi16(_mm256_cvtepi8_epi16(sa), _mm256_cvtepi8_epi16(s3));

                __m256i v_h_up = _mm256_loadu_si256(&h_buf[j + 1]);
                __m256i v_e_prev = _mm256_loadu_si256(&e_buf[j + 1]);
                __m256i v_e = _mm256_max_epi16(_mm256_subs_epi16(v_e_prev, v_ge),
                                               _mm256_subs_epi16(v_h_up, v_go));
                _mm256_storeu_si256(&e_buf[j + 1], v_e);
                v_f = _mm256_max_epi16(_mm256_subs_epi16(v_f, v_ge),
                                       _mm256_subs_epi16(v_h_left, v_go));
                __m256i v_h = _mm256_adds_epi16(v_h_diag, v_sub);
                v_h = _mm256_max_epi16(v_h, v_e);
                v_h = _mm256_max_epi16(v_h, v_f);
                v_h = _mm256_max_epi16(v_h, v_zero);

                v_best = _mm256_max_epi16(v_best, v_h);

                v_h_diag = v_h_up;
                v_h_left = v_h;
                _mm256_storeu_si256(&h_buf[j + 1], v_h);
            }

            if (min_t < max_t) {
                __m256i v_j = _mm256_set1_epi16((int16_t)min_t);
                for (int32_t j = min_t; j < max_t; j++) {
                    __m128i ia = _mm_loadu_si128((const __m128i *)(ta_t + (size_t)j * 16));
                    __m128i i3 = _mm_loadu_si128((const __m128i *)(t3_t + (size_t)j * 16));
                    __m128i sa = _mm_blendv_epi8(
                        _mm_shuffle_epi8(lut_aa_lo, ia),
                        _mm_shuffle_epi8(lut_aa_hi, ia),
                        _mm_cmpgt_epi8(ia, v_15));
                    __m128i s3 = _mm_blendv_epi8(
                        _mm_shuffle_epi8(lut_3d_lo, i3),
                        _mm_shuffle_epi8(lut_3d_hi, i3),
                        _mm_cmpgt_epi8(i3, v_15));
                    __m256i v_sub = _mm256_add_epi16(_mm256_cvtepi8_epi16(sa), _mm256_cvtepi8_epi16(s3));

                    __m256i v_h_up = _mm256_loadu_si256(&h_buf[j + 1]);
                    __m256i v_e_prev = _mm256_loadu_si256(&e_buf[j + 1]);
                    __m256i v_e = _mm256_max_epi16(_mm256_subs_epi16(v_e_prev, v_ge),
                                                   _mm256_subs_epi16(v_h_up, v_go));
                    _mm256_storeu_si256(&e_buf[j + 1], v_e);
                    v_f = _mm256_max_epi16(_mm256_subs_epi16(v_f, v_ge),
                                           _mm256_subs_epi16(v_h_left, v_go));
                    __m256i v_h = _mm256_adds_epi16(v_h_diag, v_sub);
                    v_h = _mm256_max_epi16(v_h, v_e);
                    v_h = _mm256_max_epi16(v_h, v_f);
                    v_h = _mm256_max_epi16(v_h, v_zero);

                    __m256i v_mask = _mm256_cmpgt_epi16(v_lens, v_j);
                    v_best = _mm256_max_epi16(v_best, _mm256_and_si256(v_h, v_mask));

                    v_h_diag = v_h_up;
                    v_h_left = v_h;
                    _mm256_storeu_si256(&h_buf[j + 1], v_h);
                    v_j = _mm256_add_epi16(v_j, v_one);
                }
            }
        }
        int16_t scores[16];
        _mm256_storeu_si256((__m256i *)scores, v_best);
        for (int32_t k = 0; k < cnt; k++) out_scores[base + k] = (int32_t)scores[k];
    }
}

static void fm_sw_batch_avx2_i32_impl(
    const uint8_t *q_aa, const uint8_t *q_3di, const int16_t *q_bias, int32_t q_len,
    const uint8_t *const *t_aa, const uint8_t *const *t_3di, const int32_t *t_lens,
    int32_t n_targets,
    const int16_t *sub_aa, const int16_t *sub_3di,
    int32_t gap_open, int32_t gap_extend,
    int32_t max_t_all,
    int32_t *out_scores,
    FmSwScratch *scratch) {
    const int32_t W = 8;
    size_t vec_cap = (size_t)(max_t_all + 1);
    if (!fm_sw_scratch_ensure(scratch, vec_cap * sizeof(__m256i), vec_cap * (size_t)W)) {
        fm_sw_batch_scalar_scratch(
            q_aa, q_3di, q_bias, q_len, t_aa, t_3di, t_lens, n_targets,
            sub_aa, sub_3di, gap_open, gap_extend, out_scores, scratch);
        return;
    }
    __m256i *h_buf = (__m256i *)scratch->h_buf;
    __m256i *e_buf = (__m256i *)scratch->e_buf;
    uint8_t *ta_t = scratch->ta_t;
    uint8_t *t3_t = scratch->t3_t;

    const __m256i v_zero = _mm256_setzero_si256();
    const __m256i v_go = _mm256_set1_epi32(gap_open);
    const __m256i v_ge = _mm256_set1_epi32(gap_extend);
    const __m256i v_ninf = _mm256_set1_epi32(-1000000000);
    const __m256i v_one = _mm256_set1_epi32(1);

    for (int32_t base = 0; base < n_targets; base += W) {
        int32_t cnt = n_targets - base;
        if (cnt > W) cnt = W;
        int32_t max_t = 0;
        int32_t min_t = INT32_MAX;
        int32_t lens[8] = {0};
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

        memset(h_buf, 0, (size_t)(max_t + 1) * sizeof(__m256i));
        memset(e_buf, 0, (size_t)(max_t + 1) * sizeof(__m256i));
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

        const __m256i v_lens = _mm256_loadu_si256((const __m256i *)lens);
        __m256i v_best = v_zero;
        int32_t scores[8];
        int32_t raa_b[FM_ALPH];
        int32_t r3d_i[FM_ALPH];
        for (int32_t i = 0; i < q_len; i++) {
            const int16_t *raa = sub_aa + (int32_t)q_aa[i] * FM_ALPH;
            const int16_t *r3d = sub_3di + (int32_t)q_3di[i] * FM_ALPH;
            int32_t bias = q_bias ? (int32_t)q_bias[i] : 0;
            for (int32_t c = 0; c < FM_ALPH; c++) {
                raa_b[c] = (int32_t)raa[c] + bias;
                r3d_i[c] = (int32_t)r3d[c];
            }
            __m256i v_f = v_ninf;
            __m256i v_h_diag = v_zero;
            __m256i v_h_left = v_zero;
            for (int32_t j = 0; j < min_t; j++) {
                const uint8_t *pa = ta_t + (size_t)j * (size_t)W;
                const uint8_t *p3 = t3_t + (size_t)j * (size_t)W;
                __m256i v_sub = _mm256_setr_epi32(
                    raa_b[pa[0]] + r3d_i[p3[0]],
                    raa_b[pa[1]] + r3d_i[p3[1]],
                    raa_b[pa[2]] + r3d_i[p3[2]],
                    raa_b[pa[3]] + r3d_i[p3[3]],
                    raa_b[pa[4]] + r3d_i[p3[4]],
                    raa_b[pa[5]] + r3d_i[p3[5]],
                    raa_b[pa[6]] + r3d_i[p3[6]],
                    raa_b[pa[7]] + r3d_i[p3[7]]);

                __m256i v_h_up = _mm256_loadu_si256(&h_buf[j + 1]);
                __m256i v_e_prev = _mm256_loadu_si256(&e_buf[j + 1]);
                __m256i v_e = _mm256_max_epi32(_mm256_sub_epi32(v_e_prev, v_ge),
                                               _mm256_sub_epi32(v_h_up, v_go));
                _mm256_storeu_si256(&e_buf[j + 1], v_e);
                v_f = _mm256_max_epi32(_mm256_sub_epi32(v_f, v_ge),
                                       _mm256_sub_epi32(v_h_left, v_go));
                __m256i v_h = _mm256_add_epi32(v_h_diag, v_sub);
                v_h = _mm256_max_epi32(v_h, v_e);
                v_h = _mm256_max_epi32(v_h, v_f);
                v_h = _mm256_max_epi32(v_h, v_zero);

                v_best = _mm256_max_epi32(v_best, v_h);

                v_h_diag = v_h_up;
                v_h_left = v_h;
                _mm256_storeu_si256(&h_buf[j + 1], v_h);
            }
            if (min_t < max_t) {
                __m256i v_j = _mm256_set1_epi32(min_t);
                for (int32_t j = min_t; j < max_t; j++) {
                    const uint8_t *pa = ta_t + (size_t)j * (size_t)W;
                    const uint8_t *p3 = t3_t + (size_t)j * (size_t)W;
                    __m256i v_sub = _mm256_setr_epi32(
                        raa_b[pa[0]] + r3d_i[p3[0]],
                        raa_b[pa[1]] + r3d_i[p3[1]],
                        raa_b[pa[2]] + r3d_i[p3[2]],
                        raa_b[pa[3]] + r3d_i[p3[3]],
                        raa_b[pa[4]] + r3d_i[p3[4]],
                        raa_b[pa[5]] + r3d_i[p3[5]],
                        raa_b[pa[6]] + r3d_i[p3[6]],
                        raa_b[pa[7]] + r3d_i[p3[7]]);

                    __m256i v_h_up = _mm256_loadu_si256(&h_buf[j + 1]);
                    __m256i v_e_prev = _mm256_loadu_si256(&e_buf[j + 1]);
                    __m256i v_e = _mm256_max_epi32(_mm256_sub_epi32(v_e_prev, v_ge),
                                                   _mm256_sub_epi32(v_h_up, v_go));
                    _mm256_storeu_si256(&e_buf[j + 1], v_e);
                    v_f = _mm256_max_epi32(_mm256_sub_epi32(v_f, v_ge),
                                           _mm256_sub_epi32(v_h_left, v_go));
                    __m256i v_h = _mm256_add_epi32(v_h_diag, v_sub);
                    v_h = _mm256_max_epi32(v_h, v_e);
                    v_h = _mm256_max_epi32(v_h, v_f);
                    v_h = _mm256_max_epi32(v_h, v_zero);

                    __m256i v_mask = _mm256_cmpgt_epi32(v_lens, v_j);
                    v_best = _mm256_max_epi32(v_best, _mm256_and_si256(v_h, v_mask));

                    v_h_diag = v_h_up;
                    v_h_left = v_h;
                    _mm256_storeu_si256(&h_buf[j + 1], v_h);
                    v_j = _mm256_add_epi32(v_j, v_one);
                }
            }
        }
        _mm256_storeu_si256((__m256i *)scores, v_best);
        for (int32_t k = 0; k < cnt; k++) out_scores[base + k] = scores[k];
    }
}

void fm_sw_batch_avx2_scratch(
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
            q_aa, q_3di, q_bias, q_len, sub_aa, sub_3di, gap_open, gap_extend, max_t_all, 1)) {
        fm_sw_batch_avx2_i16_impl(
            q_aa, q_3di, q_bias, q_len, t_aa, t_3di, t_lens, n_targets,
            sub_aa, sub_3di, gap_open, gap_extend, max_t_all, out_scores, scratch);
    } else {
        fm_sw_batch_avx2_i32_impl(
            q_aa, q_3di, q_bias, q_len, t_aa, t_3di, t_lens, n_targets,
            sub_aa, sub_3di, gap_open, gap_extend, max_t_all, out_scores, scratch);
    }
}

void fm_sw_batch_avx2(
    const uint8_t *q_aa, const uint8_t *q_3di, const int16_t *q_bias, int32_t q_len,
    const uint8_t *const *t_aa, const uint8_t *const *t_3di, const int32_t *t_lens,
    int32_t n_targets,
    const int16_t *sub_aa, const int16_t *sub_3di,
    int32_t gap_open, int32_t gap_extend,
    int32_t *out_scores) {
    FmSwScratch s;
    fm_sw_scratch_init(&s);
    fm_sw_batch_avx2_scratch(
        q_aa, q_3di, q_bias, q_len, t_aa, t_3di, t_lens, n_targets,
        sub_aa, sub_3di, gap_open, gap_extend, out_scores, &s);
    fm_sw_scratch_free(&s);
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
