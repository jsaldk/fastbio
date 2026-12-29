#include "clustalw_simd.h"
#include <immintrin.h>
#include <string.h>

static inline void build_row_luts_avx2(
    const int16_t *row,
    __m128i *lut_lo0, __m128i *lut_hi0,
    __m128i *lut_lo1, __m128i *lut_hi1)
{
    uint8_t lo0[16], hi0[16], lo1[16], hi1[16];
    for (int k = 0; k < 16; k++) {
        uint16_t v0 = (uint16_t)row[k];
        uint16_t v1 = (uint16_t)row[k + 16];
        lo0[k] = (uint8_t)(v0 & 0xFFu);
        hi0[k] = (uint8_t)(v0 >> 8);
        lo1[k] = (uint8_t)(v1 & 0xFFu);
        hi1[k] = (uint8_t)(v1 >> 8);
    }
    *lut_lo0 = _mm_loadu_si128((const __m128i *)lo0);
    *lut_hi0 = _mm_loadu_si128((const __m128i *)hi0);
    *lut_lo1 = _mm_loadu_si128((const __m128i *)lo1);
    *lut_hi1 = _mm_loadu_si128((const __m128i *)hi1);
}

static inline void build_row_luts_i32_avx2(
    const int32_t *row,
    __m128i *lut_lo0, __m128i *lut_hi0,
    __m128i *lut_lo1, __m128i *lut_hi1)
{
    uint8_t lo0[16], hi0[16], lo1[16], hi1[16];
    for (int k = 0; k < 16; k++) {
        uint16_t v0 = (uint16_t)(int16_t)row[k];
        uint16_t v1 = (uint16_t)(int16_t)row[k + 16];
        lo0[k] = (uint8_t)(v0 & 0xFFu);
        hi0[k] = (uint8_t)(v0 >> 8);
        lo1[k] = (uint8_t)(v1 & 0xFFu);
        hi1[k] = (uint8_t)(v1 >> 8);
    }
    *lut_lo0 = _mm_loadu_si128((const __m128i *)lo0);
    *lut_hi0 = _mm_loadu_si128((const __m128i *)hi0);
    *lut_lo1 = _mm_loadu_si128((const __m128i *)lo1);
    *lut_hi1 = _mm_loadu_si128((const __m128i *)hi1);
}

static inline __m256i lookup_8_scores_avx2(
    const uint8_t *col8,
    __m128i lut_lo0, __m128i lut_hi0,
    __m128i lut_lo1, __m128i lut_hi1)
{
    __m128i idx = _mm_loadl_epi64((const __m128i *)col8);
    __m128i mask_hi = _mm_slli_epi16(idx, 3);
    __m128i lo = _mm_blendv_epi8(
        _mm_shuffle_epi8(lut_lo0, idx),
        _mm_shuffle_epi8(lut_lo1, idx),
        mask_hi);
    __m128i hi = _mm_blendv_epi8(
        _mm_shuffle_epi8(lut_hi0, idx),
        _mm_shuffle_epi8(lut_hi1, idx),
        mask_hi);
    __m128i s16 = _mm_unpacklo_epi8(lo, hi);
    return _mm256_cvtepi16_epi32(s16);
}

void cw_pw_forward_batch_avx2_i16(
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
    const __m256i v_zero = _mm256_setzero_si256();
    const __m256i v_go = _mm256_loadu_si256((const __m256i *)gap_open);
    const __m256i v_neg_go = _mm256_sub_epi32(v_zero, v_go);
    const __m256i v_ge = _mm256_set1_epi32(gap_extend);
    const __m256i v_go_ge = _mm256_add_epi32(v_go, v_ge);
    const __m256i v_mlens = _mm256_loadu_si256((const __m256i *)m_lens);

    int32_t min_m = m_lens[0];
    for (int k = 1; k < 8; k++) {
        if (m_lens[k] < min_m) min_m = m_lens[k];
    }

    __m256i v_max = v_zero;
    __m256i v_se1 = v_zero;
    __m256i v_se2 = v_zero;

    for (int32_t j = 0; j <= max_m; j++) {
        _mm256_storeu_si256((__m256i *)(hh_buf + (size_t)j * 8), v_zero);
        _mm256_storeu_si256((__m256i *)(dd_buf + (size_t)j * 8), v_neg_go);
    }

    for (int32_t i = 1; i <= n; i++) {
        __m128i lut_lo0, lut_hi0, lut_lo1, lut_hi1;
        build_row_luts_avx2(mat_i16 + ((int32_t)seq1[i] << 5),
                            &lut_lo0, &lut_hi0, &lut_lo1, &lut_hi1);

        __m256i hh = v_zero;
        __m256i p = v_zero;
        __m256i f = v_neg_go;
        __m256i row_gt = v_zero;

        for (int32_t j = 1; j <= min_m; j++) {
            __m256i f_ext = _mm256_sub_epi32(f, v_ge);
            __m256i f_opn = _mm256_sub_epi32(hh, v_go_ge);
            f = _mm256_max_epi32(f_ext, f_opn);

            __m256i hj = _mm256_loadu_si256((const __m256i *)(hh_buf + (size_t)j * 8));
            __m256i dj = _mm256_loadu_si256((const __m256i *)(dd_buf + (size_t)j * 8));
            __m256i e_ext = _mm256_sub_epi32(dj, v_ge);
            __m256i e_opn = _mm256_sub_epi32(hj, v_go_ge);
            __m256i e = _mm256_max_epi32(e_ext, e_opn);

            __m256i sc = lookup_8_scores_avx2(seq2_packed + (size_t)j * 8,
                                              lut_lo0, lut_hi0, lut_lo1, lut_hi1);
            __m256i m = _mm256_max_epi32(_mm256_max_epi32(_mm256_add_epi32(p, sc), e), v_zero);
            hh = _mm256_max_epi32(m, f);

            p = hj;
            _mm256_storeu_si256((__m256i *)(hh_buf + (size_t)j * 8), hh);
            _mm256_storeu_si256((__m256i *)(dd_buf + (size_t)j * 8), e);

            __m256i gt = _mm256_cmpgt_epi32(hh, v_max);
            v_max = _mm256_max_epi32(v_max, hh);
            v_se2 = _mm256_blendv_epi8(v_se2, _mm256_set1_epi32(j), gt);
            row_gt = _mm256_or_si256(row_gt, gt);
        }

        for (int32_t j = min_m + 1; j <= max_m; j++) {
            __m256i f_ext = _mm256_sub_epi32(f, v_ge);
            __m256i f_opn = _mm256_sub_epi32(hh, v_go_ge);
            f = _mm256_max_epi32(f_ext, f_opn);

            __m256i hj = _mm256_loadu_si256((const __m256i *)(hh_buf + (size_t)j * 8));
            __m256i dj = _mm256_loadu_si256((const __m256i *)(dd_buf + (size_t)j * 8));
            __m256i e_ext = _mm256_sub_epi32(dj, v_ge);
            __m256i e_opn = _mm256_sub_epi32(hj, v_go_ge);
            __m256i e = _mm256_max_epi32(e_ext, e_opn);

            __m256i sc = lookup_8_scores_avx2(seq2_packed + (size_t)j * 8,
                                              lut_lo0, lut_hi0, lut_lo1, lut_hi1);
            __m256i m = _mm256_max_epi32(_mm256_max_epi32(_mm256_add_epi32(p, sc), e), v_zero);
            hh = _mm256_max_epi32(m, f);

            p = hj;
            _mm256_storeu_si256((__m256i *)(hh_buf + (size_t)j * 8), hh);
            _mm256_storeu_si256((__m256i *)(dd_buf + (size_t)j * 8), e);

            __m256i active = _mm256_cmpgt_epi32(v_mlens, _mm256_set1_epi32(j - 1));
            __m256i gt = _mm256_and_si256(_mm256_cmpgt_epi32(hh, v_max), active);
            v_max = _mm256_blendv_epi8(v_max, hh, gt);
            v_se2 = _mm256_blendv_epi8(v_se2, _mm256_set1_epi32(j), gt);
            row_gt = _mm256_or_si256(row_gt, gt);
        }

        v_se1 = _mm256_blendv_epi8(v_se1, _mm256_set1_epi32(i), row_gt);
    }

    _mm256_storeu_si256((__m256i *)out_max_score, v_max);
    _mm256_storeu_si256((__m256i *)out_se1, v_se1);
    _mm256_storeu_si256((__m256i *)out_se2, v_se2);
}

void cw_pw_reverse_batch_avx2_i16(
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
    const __m256i v_zero = _mm256_setzero_si256();
    const __m256i v_neg1 = _mm256_set1_epi32(-1);
    const __m256i v_one  = _mm256_set1_epi32(1);
    const __m256i v_ge   = _mm256_set1_epi32(gap_extend);
    const __m256i v_go   = _mm256_loadu_si256((const __m256i *)gap_open);
    const __m256i v_go_ge = _mm256_add_epi32(v_go, v_ge);
    const __m256i v_se1  = _mm256_loadu_si256((const __m256i *)se1);
    const __m256i v_se2  = _mm256_loadu_si256((const __m256i *)se2);
    const __m256i v_target = _mm256_loadu_si256((const __m256i *)max_score);
    const __m256i v_target_m1 = _mm256_sub_epi32(v_target, v_one);

    int32_t min_se1 = se1[0];
    int32_t min_se2 = se2[0];
    for (int k = 1; k < 8; k++) {
        if (se1[k] < min_se1) min_se1 = se1[k];
        if (se2[k] < min_se2) min_se2 = se2[k];
    }

    __m256i v_cost = v_zero;
    __m256i v_sb1 = v_one;
    __m256i v_sb2 = v_one;
    __m256i v_done = _mm256_or_si256(
        _mm256_cmpgt_epi32(v_one, v_se1),
        _mm256_or_si256(_mm256_cmpgt_epi32(v_one, v_se2), _mm256_cmpgt_epi32(v_one, v_target)));

    for (int32_t rj = 0; rj < max_se2; rj++) {
        _mm256_storeu_si256((__m256i *)(hh_buf + (size_t)rj * 8), v_neg1);
        _mm256_storeu_si256((__m256i *)(dd_buf + (size_t)rj * 8), v_neg1);
    }

    for (int32_t i = max_se1; i > 0; i--) {
        if (_mm256_movemask_epi8(v_done) == -1) {
            break;
        }
        __m128i lut_lo0, lut_hi0, lut_lo1, lut_hi1;
        build_row_luts_avx2(mat_i16 + ((int32_t)seq1[i] << 5),
                            &lut_lo0, &lut_hi0, &lut_lo1, &lut_hi1);

        __m256i vi = _mm256_set1_epi32(i);
        __m256i is_start_row = _mm256_cmpeq_epi32(vi, v_se1);
        __m256i active_i = _mm256_cmpgt_epi32(v_se1, _mm256_set1_epi32(i - 1));
        __m256i row_elig = _mm256_andnot_si256(v_done, active_i);
        int all_started = (i <= min_se1);

        __m256i hh = v_neg1;
        __m256i f = v_neg1;
        __m256i p = _mm256_blendv_epi8(v_neg1, v_zero, is_start_row);
        __m256i row_gt = v_zero;

        for (int32_t rj = 0; rj < max_se2; rj++) {
            __m256i f_ext = _mm256_sub_epi32(f, v_ge);
            __m256i f_opn = _mm256_sub_epi32(hh, v_go_ge);
            f = _mm256_max_epi32(f_ext, f_opn);

            __m256i hj = _mm256_loadu_si256((const __m256i *)(hh_buf + (size_t)rj * 8));
            __m256i dj = _mm256_loadu_si256((const __m256i *)(dd_buf + (size_t)rj * 8));
            __m256i e_ext = _mm256_sub_epi32(dj, v_ge);
            __m256i e_opn = _mm256_sub_epi32(hj, v_go_ge);
            __m256i e = _mm256_max_epi32(e_ext, e_opn);

            __m256i sc = lookup_8_scores_avx2(seq2_rev_packed + (size_t)rj * 8,
                                              lut_lo0, lut_hi0, lut_lo1, lut_hi1);
            hh = _mm256_add_epi32(p, sc);
            hh = _mm256_max_epi32(hh, f);
            hh = _mm256_max_epi32(hh, e);

            p = hj;
            if (all_started) {
                _mm256_storeu_si256((__m256i *)(hh_buf + (size_t)rj * 8), hh);
                _mm256_storeu_si256((__m256i *)(dd_buf + (size_t)rj * 8), e);
            } else {
                _mm256_storeu_si256((__m256i *)(hh_buf + (size_t)rj * 8),
                                    _mm256_blendv_epi8(v_neg1, hh, active_i));
                _mm256_storeu_si256((__m256i *)(dd_buf + (size_t)rj * 8),
                                    _mm256_blendv_epi8(v_neg1, e, active_i));
            }

            __m256i elig = row_elig;
            if (rj >= min_se2) {
                elig = _mm256_and_si256(elig, _mm256_cmpgt_epi32(v_se2, _mm256_set1_epi32(rj)));
            }
            __m256i gt = _mm256_and_si256(_mm256_cmpgt_epi32(hh, v_cost), elig);
            v_cost = _mm256_blendv_epi8(v_cost, hh, gt);
            __m256i orig_j = _mm256_sub_epi32(v_se2, _mm256_set1_epi32(rj));
            v_sb2 = _mm256_blendv_epi8(v_sb2, orig_j, gt);
            row_gt = _mm256_or_si256(row_gt, gt);

            __m256i reached = _mm256_and_si256(
                _mm256_cmpgt_epi32(v_cost, v_target_m1), gt);
            v_done = _mm256_or_si256(v_done, reached);
            row_elig = _mm256_andnot_si256(v_done, active_i);
        }

        v_sb1 = _mm256_blendv_epi8(v_sb1, vi, row_gt);
    }

    _mm256_storeu_si256((__m256i *)out_sb1, v_sb1);
    _mm256_storeu_si256((__m256i *)out_sb2, v_sb2);
}

void cw_pw_diff_mid_batch_avx2_i32(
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
    const __m256i v_zero = _mm256_setzero_si256();
    const __m256i v_ge   = _mm256_set1_epi32(ge);
    const __m256i v_go   = _mm256_loadu_si256((const __m256i *)go_vec);
    const __m256i v_go_ge = _mm256_add_epi32(v_go, v_ge);
    const __m256i v_tb   = _mm256_loadu_si256((const __m256i *)tb_vec);
    const __m256i v_te   = _mm256_loadu_si256((const __m256i *)te_vec);
    const __m256i v_midi = _mm256_loadu_si256((const __m256i *)midi_vec);
    const __m256i v_revr = _mm256_loadu_si256((const __m256i *)rev_rows_vec);

    int32_t min_midi = midi_vec[0];
    int32_t min_revr = rev_rows_vec[0];
    for (int k = 1; k < 8; k++) {
        if (midi_vec[k] < min_midi) min_midi = midi_vec[k];
        if (rev_rows_vec[k] < min_revr) min_revr = rev_rows_vec[k];
    }

    /* Forward half: i = 1..max_midi */
    _mm256_storeu_si256((__m256i *)hh_buf, v_zero);
    __m256i t = _mm256_sub_epi32(v_zero, v_tb);
    for (int32_t j = 1; j <= max_n; j++) {
        t = _mm256_sub_epi32(t, v_ge);
        _mm256_storeu_si256((__m256i *)(hh_buf + (size_t)j * 8), t);
        _mm256_storeu_si256((__m256i *)(dd_buf + (size_t)j * 8), _mm256_sub_epi32(t, v_go));
    }

    t = _mm256_sub_epi32(v_zero, v_tb);
    for (int32_t i = 1; i <= max_midi; i++) {
        const uint8_t *r1p = seq1_fwd_packed + (size_t)i * 8;
        uint64_t r1_u64;
        memcpy(&r1_u64, r1p, 8);
        int same_r1 = (r1_u64 == (uint64_t)r1p[0] * 0x0101010101010101ULL);

        __m256i s = _mm256_loadu_si256((const __m256i *)hh_buf);
        t = _mm256_sub_epi32(t, v_ge);
        __m256i hh = t;
        __m256i f = _mm256_sub_epi32(t, v_go);

        if (i <= min_midi) {
            _mm256_storeu_si256((__m256i *)hh_buf, hh);
            if (same_r1) {
                __m128i lut_lo0, lut_hi0, lut_lo1, lut_hi1;
                build_row_luts_i32_avx2(mat_i32 + ((int32_t)r1p[0] << 5),
                                        &lut_lo0, &lut_hi0, &lut_lo1, &lut_hi1);
                for (int32_t j = 1; j <= max_n; j++) {
                    __m256i f_ext = _mm256_sub_epi32(f, v_ge);
                    __m256i f_opn = _mm256_sub_epi32(hh, v_go_ge);
                    f = _mm256_max_epi32(f_ext, f_opn);

                    __m256i hj = _mm256_loadu_si256((const __m256i *)(hh_buf + (size_t)j * 8));
                    __m256i dj = _mm256_loadu_si256((const __m256i *)(dd_buf + (size_t)j * 8));
                    __m256i e_ext = _mm256_sub_epi32(dj, v_ge);
                    __m256i e_opn = _mm256_sub_epi32(hj, v_go_ge);
                    __m256i e = _mm256_max_epi32(e_ext, e_opn);

                    __m256i sc = lookup_8_scores_avx2(seq2_fwd_packed + (size_t)j * 8,
                                                      lut_lo0, lut_hi0, lut_lo1, lut_hi1);

                    hh = _mm256_add_epi32(s, sc);
                    hh = _mm256_max_epi32(hh, f);
                    hh = _mm256_max_epi32(hh, e);

                    s = hj;
                    _mm256_storeu_si256((__m256i *)(hh_buf + (size_t)j * 8), hh);
                    _mm256_storeu_si256((__m256i *)(dd_buf + (size_t)j * 8), e);
                }
            } else {
                const int32_t *p0 = mat_i32 + ((int32_t)r1p[0] << 5);
                const int32_t *p1 = mat_i32 + ((int32_t)r1p[1] << 5);
                const int32_t *p2 = mat_i32 + ((int32_t)r1p[2] << 5);
                const int32_t *p3 = mat_i32 + ((int32_t)r1p[3] << 5);
                const int32_t *p4 = mat_i32 + ((int32_t)r1p[4] << 5);
                const int32_t *p5 = mat_i32 + ((int32_t)r1p[5] << 5);
                const int32_t *p6 = mat_i32 + ((int32_t)r1p[6] << 5);
                const int32_t *p7 = mat_i32 + ((int32_t)r1p[7] << 5);
                for (int32_t j = 1; j <= max_n; j++) {
                    __m256i f_ext = _mm256_sub_epi32(f, v_ge);
                    __m256i f_opn = _mm256_sub_epi32(hh, v_go_ge);
                    f = _mm256_max_epi32(f_ext, f_opn);

                    __m256i hj = _mm256_loadu_si256((const __m256i *)(hh_buf + (size_t)j * 8));
                    __m256i dj = _mm256_loadu_si256((const __m256i *)(dd_buf + (size_t)j * 8));
                    __m256i e_ext = _mm256_sub_epi32(dj, v_ge);
                    __m256i e_opn = _mm256_sub_epi32(hj, v_go_ge);
                    __m256i e = _mm256_max_epi32(e_ext, e_opn);

                    const uint8_t *c = seq2_fwd_packed + (size_t)j * 8;
                    __m256i sc = _mm256_setr_epi32(
                        p0[c[0]], p1[c[1]], p2[c[2]], p3[c[3]],
                        p4[c[4]], p5[c[5]], p6[c[6]], p7[c[7]]);

                    hh = _mm256_add_epi32(s, sc);
                    hh = _mm256_max_epi32(hh, f);
                    hh = _mm256_max_epi32(hh, e);

                    s = hj;
                    _mm256_storeu_si256((__m256i *)(hh_buf + (size_t)j * 8), hh);
                    _mm256_storeu_si256((__m256i *)(dd_buf + (size_t)j * 8), e);
                }
            }
        } else {
            __m256i active = _mm256_cmpgt_epi32(v_midi, _mm256_set1_epi32(i - 1));
            _mm256_storeu_si256((__m256i *)hh_buf, _mm256_blendv_epi8(s, hh, active));
            const int32_t *p0 = mat_i32 + ((int32_t)r1p[0] << 5);
            const int32_t *p1 = mat_i32 + ((int32_t)r1p[1] << 5);
            const int32_t *p2 = mat_i32 + ((int32_t)r1p[2] << 5);
            const int32_t *p3 = mat_i32 + ((int32_t)r1p[3] << 5);
            const int32_t *p4 = mat_i32 + ((int32_t)r1p[4] << 5);
            const int32_t *p5 = mat_i32 + ((int32_t)r1p[5] << 5);
            const int32_t *p6 = mat_i32 + ((int32_t)r1p[6] << 5);
            const int32_t *p7 = mat_i32 + ((int32_t)r1p[7] << 5);
            for (int32_t j = 1; j <= max_n; j++) {
                __m256i f_ext = _mm256_sub_epi32(f, v_ge);
                __m256i f_opn = _mm256_sub_epi32(hh, v_go_ge);
                f = _mm256_max_epi32(f_ext, f_opn);

                __m256i hj = _mm256_loadu_si256((const __m256i *)(hh_buf + (size_t)j * 8));
                __m256i dj = _mm256_loadu_si256((const __m256i *)(dd_buf + (size_t)j * 8));
                __m256i e_ext = _mm256_sub_epi32(dj, v_ge);
                __m256i e_opn = _mm256_sub_epi32(hj, v_go_ge);
                __m256i e = _mm256_max_epi32(e_ext, e_opn);

                const uint8_t *c = seq2_fwd_packed + (size_t)j * 8;
                __m256i sc = _mm256_setr_epi32(
                    p0[c[0]], p1[c[1]], p2[c[2]], p3[c[3]],
                    p4[c[4]], p5[c[5]], p6[c[6]], p7[c[7]]);

                hh = _mm256_add_epi32(s, sc);
                hh = _mm256_max_epi32(hh, f);
                hh = _mm256_max_epi32(hh, e);

                s = hj;
                _mm256_storeu_si256((__m256i *)(hh_buf + (size_t)j * 8), _mm256_blendv_epi8(hj, hh, active));
                _mm256_storeu_si256((__m256i *)(dd_buf + (size_t)j * 8), _mm256_blendv_epi8(dj, e, active));
            }
        }
    }
    _mm256_storeu_si256((__m256i *)dd_buf, _mm256_loadu_si256((const __m256i *)hh_buf));

    /* Reverse half: ri = 0..max_rev_rows-1 */
    _mm256_storeu_si256((__m256i *)rr_buf, v_zero);
    t = _mm256_sub_epi32(v_zero, v_te);
    for (int32_t rj = 0; rj < max_n; rj++) {
        t = _mm256_sub_epi32(t, v_ge);
        _mm256_storeu_si256((__m256i *)(rr_buf + (size_t)(rj + 1) * 8), t);
        _mm256_storeu_si256((__m256i *)(ss_buf + (size_t)(rj + 1) * 8), _mm256_sub_epi32(t, v_go));
    }

    t = _mm256_sub_epi32(v_zero, v_te);
    for (int32_t ri = 0; ri < max_rev_rows; ri++) {
        const uint8_t *r1p = seq1_rev_packed + (size_t)ri * 8;
        uint64_t r1_u64;
        memcpy(&r1_u64, r1p, 8);
        int same_r1 = (r1_u64 == (uint64_t)r1p[0] * 0x0101010101010101ULL);

        __m256i s = _mm256_loadu_si256((const __m256i *)rr_buf);
        t = _mm256_sub_epi32(t, v_ge);
        __m256i hh = t;
        __m256i f = _mm256_sub_epi32(t, v_go);

        if (ri < min_revr) {
            _mm256_storeu_si256((__m256i *)rr_buf, hh);
            if (same_r1) {
                __m128i lut_lo0, lut_hi0, lut_lo1, lut_hi1;
                build_row_luts_i32_avx2(mat_i32 + ((int32_t)r1p[0] << 5),
                                        &lut_lo0, &lut_hi0, &lut_lo1, &lut_hi1);
                for (int32_t rj = 0; rj < max_n; rj++) {
                    size_t col = (size_t)(rj + 1) * 8;
                    __m256i f_ext = _mm256_sub_epi32(f, v_ge);
                    __m256i f_opn = _mm256_sub_epi32(hh, v_go_ge);
                    f = _mm256_max_epi32(f_ext, f_opn);

                    __m256i r_cur = _mm256_loadu_si256((const __m256i *)(rr_buf + col));
                    __m256i s_cur = _mm256_loadu_si256((const __m256i *)(ss_buf + col));
                    __m256i e_ext = _mm256_sub_epi32(s_cur, v_ge);
                    __m256i e_opn = _mm256_sub_epi32(r_cur, v_go_ge);
                    __m256i e = _mm256_max_epi32(e_ext, e_opn);

                    __m256i sc = lookup_8_scores_avx2(seq2_rev_packed + (size_t)rj * 8,
                                                      lut_lo0, lut_hi0, lut_lo1, lut_hi1);

                    hh = _mm256_add_epi32(s, sc);
                    hh = _mm256_max_epi32(hh, f);
                    hh = _mm256_max_epi32(hh, e);

                    s = r_cur;
                    _mm256_storeu_si256((__m256i *)(rr_buf + col), hh);
                    _mm256_storeu_si256((__m256i *)(ss_buf + col), e);
                }
            } else {
                const int32_t *p0 = mat_i32 + ((int32_t)r1p[0] << 5);
                const int32_t *p1 = mat_i32 + ((int32_t)r1p[1] << 5);
                const int32_t *p2 = mat_i32 + ((int32_t)r1p[2] << 5);
                const int32_t *p3 = mat_i32 + ((int32_t)r1p[3] << 5);
                const int32_t *p4 = mat_i32 + ((int32_t)r1p[4] << 5);
                const int32_t *p5 = mat_i32 + ((int32_t)r1p[5] << 5);
                const int32_t *p6 = mat_i32 + ((int32_t)r1p[6] << 5);
                const int32_t *p7 = mat_i32 + ((int32_t)r1p[7] << 5);
                for (int32_t rj = 0; rj < max_n; rj++) {
                    size_t col = (size_t)(rj + 1) * 8;
                    __m256i f_ext = _mm256_sub_epi32(f, v_ge);
                    __m256i f_opn = _mm256_sub_epi32(hh, v_go_ge);
                    f = _mm256_max_epi32(f_ext, f_opn);

                    __m256i r_cur = _mm256_loadu_si256((const __m256i *)(rr_buf + col));
                    __m256i s_cur = _mm256_loadu_si256((const __m256i *)(ss_buf + col));
                    __m256i e_ext = _mm256_sub_epi32(s_cur, v_ge);
                    __m256i e_opn = _mm256_sub_epi32(r_cur, v_go_ge);
                    __m256i e = _mm256_max_epi32(e_ext, e_opn);

                    const uint8_t *c = seq2_rev_packed + (size_t)rj * 8;
                    __m256i sc = _mm256_setr_epi32(
                        p0[c[0]], p1[c[1]], p2[c[2]], p3[c[3]],
                        p4[c[4]], p5[c[5]], p6[c[6]], p7[c[7]]);

                    hh = _mm256_add_epi32(s, sc);
                    hh = _mm256_max_epi32(hh, f);
                    hh = _mm256_max_epi32(hh, e);

                    s = r_cur;
                    _mm256_storeu_si256((__m256i *)(rr_buf + col), hh);
                    _mm256_storeu_si256((__m256i *)(ss_buf + col), e);
                }
            }
        } else {
            __m256i active = _mm256_cmpgt_epi32(v_revr, _mm256_set1_epi32(ri));
            _mm256_storeu_si256((__m256i *)rr_buf, _mm256_blendv_epi8(s, hh, active));
            const int32_t *p0 = mat_i32 + ((int32_t)r1p[0] << 5);
            const int32_t *p1 = mat_i32 + ((int32_t)r1p[1] << 5);
            const int32_t *p2 = mat_i32 + ((int32_t)r1p[2] << 5);
            const int32_t *p3 = mat_i32 + ((int32_t)r1p[3] << 5);
            const int32_t *p4 = mat_i32 + ((int32_t)r1p[4] << 5);
            const int32_t *p5 = mat_i32 + ((int32_t)r1p[5] << 5);
            const int32_t *p6 = mat_i32 + ((int32_t)r1p[6] << 5);
            const int32_t *p7 = mat_i32 + ((int32_t)r1p[7] << 5);
            for (int32_t rj = 0; rj < max_n; rj++) {
                size_t col = (size_t)(rj + 1) * 8;
                __m256i f_ext = _mm256_sub_epi32(f, v_ge);
                __m256i f_opn = _mm256_sub_epi32(hh, v_go_ge);
                f = _mm256_max_epi32(f_ext, f_opn);

                __m256i r_cur = _mm256_loadu_si256((const __m256i *)(rr_buf + col));
                __m256i s_cur = _mm256_loadu_si256((const __m256i *)(ss_buf + col));
                __m256i e_ext = _mm256_sub_epi32(s_cur, v_ge);
                __m256i e_opn = _mm256_sub_epi32(r_cur, v_go_ge);
                __m256i e = _mm256_max_epi32(e_ext, e_opn);

                const uint8_t *c = seq2_rev_packed + (size_t)rj * 8;
                __m256i sc = _mm256_setr_epi32(
                    p0[c[0]], p1[c[1]], p2[c[2]], p3[c[3]],
                    p4[c[4]], p5[c[5]], p6[c[6]], p7[c[7]]);

                hh = _mm256_add_epi32(s, sc);
                hh = _mm256_max_epi32(hh, f);
                hh = _mm256_max_epi32(hh, e);

                s = r_cur;
                _mm256_storeu_si256((__m256i *)(rr_buf + col), _mm256_blendv_epi8(r_cur, hh, active));
                _mm256_storeu_si256((__m256i *)(ss_buf + col), _mm256_blendv_epi8(s_cur, e, active));
            }
        }
    }
    _mm256_storeu_si256((__m256i *)ss_buf, _mm256_loadu_si256((const __m256i *)rr_buf));

    /* Find exact (midj, type) per lane */
    for (int k = 0; k < 8; k++) {
        int32_t n = n_vec[k];
        int32_t go = go_vec[k];
        int32_t midh = hh_buf[k] + rr_buf[(size_t)n * 8 + (size_t)k];
        int32_t midj = 0;
        int32_t type = 1;
        for (int32_t j = 0; j <= n; j++) {
            size_t fj = (size_t)j * 8 + (size_t)k;
            size_t rj = (size_t)(n - j) * 8 + (size_t)k;
            int32_t hh = hh_buf[fj] + rr_buf[rj];
            if (hh >= midh && (hh > midh || (hh_buf[fj] != dd_buf[fj] && rr_buf[rj] == ss_buf[rj]))) {
                midh = hh;
                midj = j;
            }
        }
        for (int32_t j = n; j >= 0; j--) {
            size_t fj = (size_t)j * 8 + (size_t)k;
            size_t rj = (size_t)(n - j) * 8 + (size_t)k;
            int32_t hh = dd_buf[fj] + ss_buf[rj] + go;
            if (hh > midh) {
                midh = hh;
                midj = j;
                type = 2;
            }
        }
        out_midj[k] = midj;
        out_type[k] = type;
    }
}

static inline int32_t hsum_epi32_avx2(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_srli_si128(s, 8));
    s = _mm_add_epi32(s, _mm_srli_si128(s, 4));
    return _mm_cvtsi128_si32(s);
}

void cw_prf_score_matrix_avx2_i16(
    const int16_t *p1,
    int32_t m,
    const int16_t *p2,
    int32_t n,
    int32_t *out)
{
    for (int32_t i = 0; i < m; i++) {
        const int16_t *a = p1 + (size_t)i * 32;
        __m256i a0 = _mm256_loadu_si256((const __m256i *)a);
        __m256i a1 = _mm256_loadu_si256((const __m256i *)(a + 16));
        int32_t *out_row = out + (size_t)i * (size_t)n;

        int32_t j = 0;
        for (; j + 4 <= n; j += 4) {
            const int16_t *b0 = p2 + (size_t)(j + 0) * 32;
            const int16_t *b1 = p2 + (size_t)(j + 1) * 32;
            const int16_t *b2 = p2 + (size_t)(j + 2) * 32;
            const int16_t *b3 = p2 + (size_t)(j + 3) * 32;

            __m256i d0 = _mm256_add_epi32(
                _mm256_madd_epi16(a0, _mm256_loadu_si256((const __m256i *)b0)),
                _mm256_madd_epi16(a1, _mm256_loadu_si256((const __m256i *)(b0 + 16))));
            __m256i d1 = _mm256_add_epi32(
                _mm256_madd_epi16(a0, _mm256_loadu_si256((const __m256i *)b1)),
                _mm256_madd_epi16(a1, _mm256_loadu_si256((const __m256i *)(b1 + 16))));
            __m256i d2 = _mm256_add_epi32(
                _mm256_madd_epi16(a0, _mm256_loadu_si256((const __m256i *)b2)),
                _mm256_madd_epi16(a1, _mm256_loadu_si256((const __m256i *)(b2 + 16))));
            __m256i d3 = _mm256_add_epi32(
                _mm256_madd_epi16(a0, _mm256_loadu_si256((const __m256i *)b3)),
                _mm256_madd_epi16(a1, _mm256_loadu_si256((const __m256i *)(b3 + 16))));

            __m256i h01 = _mm256_hadd_epi32(d0, d1);
            __m256i h23 = _mm256_hadd_epi32(d2, d3);
            __m256i h = _mm256_hadd_epi32(h01, h23);
            __m128i s = _mm_add_epi32(_mm256_castsi256_si128(h),
                                      _mm256_extracti128_si256(h, 1));
            int32_t tmp[4];
            _mm_storeu_si128((__m128i *)tmp, s);
            out_row[j + 0] = tmp[0] / 10;
            out_row[j + 1] = tmp[1] / 10;
            out_row[j + 2] = tmp[2] / 10;
            out_row[j + 3] = tmp[3] / 10;
        }
        for (; j < n; j++) {
            const int16_t *b = p2 + (size_t)j * 32;
            __m256i d = _mm256_add_epi32(
                _mm256_madd_epi16(a0, _mm256_loadu_si256((const __m256i *)b)),
                _mm256_madd_epi16(a1, _mm256_loadu_si256((const __m256i *)(b + 16))));
            out_row[j] = hsum_epi32_avx2(d) / 10;
        }
    }
}

#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif
void cw_nj_scan_block_avx2_f64(
    const double *row,
    const double *rsum,
    int32_t len,
    double fnseqs2,
    double two_sumd,
    double djq,
    double *out_min,
    int32_t *out_idx)
{
    __m256d v_fn2 = _mm256_set1_pd(fnseqs2);
    __m256d v_2s  = _mm256_set1_pd(two_sumd);
    __m256d v_djq = _mm256_set1_pd(djq);
    __m256d v_min = _mm256_set1_pd(__builtin_inf());
    __m256i v_idx = _mm256_set1_epi64x(-1);
    __m256i v_k   = _mm256_setr_epi64x(0, 1, 2, 3);
    __m256i v_4   = _mm256_set1_epi64x(4);

    int32_t k = 0;
    for (; k + 4 <= len; k += 4) {
        __m256d vd = _mm256_loadu_pd(row + k);
        __m256d vr = _mm256_loadu_pd(rsum + k);
        __m256d vp = _mm256_mul_pd(v_fn2, vd);
        __m256d vs = _mm256_add_pd(vp, v_2s);
        __m256d vt = _mm256_sub_pd(_mm256_sub_pd(vs, vr), v_djq);
        __m256d m  = _mm256_cmp_pd(vt, v_min, _CMP_LT_OQ);
        v_min = _mm256_blendv_pd(v_min, vt, m);
        v_idx = _mm256_blendv_epi8(v_idx, v_k, _mm256_castpd_si256(m));
        v_k = _mm256_add_epi64(v_k, v_4);
    }

    double mins[4];
    int64_t idxs[4];
    _mm256_storeu_pd(mins, v_min);
    _mm256_storeu_si256((__m256i *)idxs, v_idx);

    double best = __builtin_inf();
    int32_t best_k = -1;
    for (int lane = 0; lane < 4; lane++) {
        int32_t idx = (int32_t)idxs[lane];
        if (idx >= 0 && (mins[lane] < best || (mins[lane] == best && idx < best_k))) {
            best = mins[lane];
            best_k = idx;
        }
    }

    for (; k < len; k++) {
        double total = ((fnseqs2 * row[k]) + two_sumd) - rsum[k] - djq;
        if (total < best) {
            best = total;
            best_k = k;
        }
    }
    *out_min = best;
    *out_idx = best_k;
}
