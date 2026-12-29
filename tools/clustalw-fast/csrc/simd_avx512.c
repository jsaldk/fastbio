#include "clustalw_simd.h"
#include <immintrin.h>
#include <string.h>

static inline __m512i load_row_i16_from_i32_avx512(const int32_t *row) {
    int16_t tmp[32];
    for (int k = 0; k < 32; k++) {
        tmp[k] = (int16_t)row[k];
    }
    return _mm512_loadu_si512((const void *)tmp);
}

static inline __m512i lookup_16_scores_avx512(
    const uint8_t *col16,
    __m512i v_row)
{
    __m256i idx16 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)col16));
    __m512i idx512 = _mm512_castsi256_si512(idx16);
    __m512i perm = _mm512_permutexvar_epi16(idx512, v_row);
    return _mm512_cvtepi16_epi32(_mm512_castsi512_si256(perm));
}

void cw_pw_forward_batch_avx512_i16(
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
    const __m512i v_zero = _mm512_setzero_si512();
    const __m512i v_go = _mm512_loadu_si512((const void *)gap_open);
    const __m512i v_neg_go = _mm512_sub_epi32(v_zero, v_go);
    const __m512i v_ge = _mm512_set1_epi32(gap_extend);
    const __m512i v_go_ge = _mm512_add_epi32(v_go, v_ge);
    const __m512i v_mlens = _mm512_loadu_si512((const void *)m_lens);

    int32_t min_m = m_lens[0];
    for (int k = 1; k < 16; k++) {
        if (m_lens[k] < min_m) min_m = m_lens[k];
    }

    __m512i v_max = v_zero;
    __m512i v_se1 = v_zero;
    __m512i v_se2 = v_zero;

    for (int32_t j = 0; j <= max_m; j++) {
        _mm512_storeu_si512((void *)(hh_buf + (size_t)j * 16), v_zero);
        _mm512_storeu_si512((void *)(dd_buf + (size_t)j * 16), v_neg_go);
    }

    for (int32_t i = 1; i <= n; i++) {
        __m512i v_row = _mm512_loadu_si512((const void *)(mat_i16 + ((int32_t)seq1[i] << 5)));
        __m512i hh = v_zero;
        __m512i p = v_zero;
        __m512i f = v_neg_go;
        __mmask16 row_gt = 0;

        for (int32_t j = 1; j <= min_m; j++) {
            __m512i f_ext = _mm512_sub_epi32(f, v_ge);
            __m512i f_opn = _mm512_sub_epi32(hh, v_go_ge);
            f = _mm512_max_epi32(f_ext, f_opn);

            __m512i hj = _mm512_loadu_si512((const void *)(hh_buf + (size_t)j * 16));
            __m512i dj = _mm512_loadu_si512((const void *)(dd_buf + (size_t)j * 16));
            __m512i e_ext = _mm512_sub_epi32(dj, v_ge);
            __m512i e_opn = _mm512_sub_epi32(hj, v_go_ge);
            __m512i e = _mm512_max_epi32(e_ext, e_opn);

            __m512i sc = lookup_16_scores_avx512(seq2_packed + (size_t)j * 16, v_row);
            hh = _mm512_add_epi32(p, sc);
            hh = _mm512_max_epi32(hh, f);
            hh = _mm512_max_epi32(hh, e);
            hh = _mm512_max_epi32(hh, v_zero);

            p = hj;
            _mm512_storeu_si512((void *)(hh_buf + (size_t)j * 16), hh);
            _mm512_storeu_si512((void *)(dd_buf + (size_t)j * 16), e);

            __mmask16 gt = _mm512_cmpgt_epi32_mask(hh, v_max);
            v_max = _mm512_mask_mov_epi32(v_max, gt, hh);
            v_se2 = _mm512_mask_mov_epi32(v_se2, gt, _mm512_set1_epi32(j));
            row_gt |= gt;
        }

        for (int32_t j = min_m + 1; j <= max_m; j++) {
            __m512i f_ext = _mm512_sub_epi32(f, v_ge);
            __m512i f_opn = _mm512_sub_epi32(hh, v_go_ge);
            f = _mm512_max_epi32(f_ext, f_opn);

            __m512i hj = _mm512_loadu_si512((const void *)(hh_buf + (size_t)j * 16));
            __m512i dj = _mm512_loadu_si512((const void *)(dd_buf + (size_t)j * 16));
            __m512i e_ext = _mm512_sub_epi32(dj, v_ge);
            __m512i e_opn = _mm512_sub_epi32(hj, v_go_ge);
            __m512i e = _mm512_max_epi32(e_ext, e_opn);

            __m512i sc = lookup_16_scores_avx512(seq2_packed + (size_t)j * 16, v_row);
            hh = _mm512_add_epi32(p, sc);
            hh = _mm512_max_epi32(hh, f);
            hh = _mm512_max_epi32(hh, e);
            hh = _mm512_max_epi32(hh, v_zero);

            p = hj;
            _mm512_storeu_si512((void *)(hh_buf + (size_t)j * 16), hh);
            _mm512_storeu_si512((void *)(dd_buf + (size_t)j * 16), e);

            __mmask16 active = _mm512_cmpge_epi32_mask(v_mlens, _mm512_set1_epi32(j));
            __mmask16 gt = _mm512_mask_cmpgt_epi32_mask(active, hh, v_max);
            v_max = _mm512_mask_mov_epi32(v_max, gt, hh);
            v_se2 = _mm512_mask_mov_epi32(v_se2, gt, _mm512_set1_epi32(j));
            row_gt |= gt;
        }

        v_se1 = _mm512_mask_mov_epi32(v_se1, row_gt, _mm512_set1_epi32(i));
    }

    _mm512_storeu_si512((void *)out_max_score, v_max);
    _mm512_storeu_si512((void *)out_se1, v_se1);
    _mm512_storeu_si512((void *)out_se2, v_se2);
}

void cw_pw_reverse_batch_avx512_i16(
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
    const __m512i v_zero = _mm512_setzero_si512();
    const __m512i v_neg1 = _mm512_set1_epi32(-1);
    const __m512i v_one  = _mm512_set1_epi32(1);
    const __m512i v_ge   = _mm512_set1_epi32(gap_extend);
    const __m512i v_go   = _mm512_loadu_si512((const void *)gap_open);
    const __m512i v_go_ge = _mm512_add_epi32(v_go, v_ge);
    const __m512i v_se1  = _mm512_loadu_si512((const void *)se1);
    const __m512i v_se2  = _mm512_loadu_si512((const void *)se2);
    const __m512i v_target = _mm512_loadu_si512((const void *)max_score);

    int32_t min_se1 = se1[0];
    int32_t min_se2 = se2[0];
    for (int k = 1; k < 16; k++) {
        if (se1[k] < min_se1) min_se1 = se1[k];
        if (se2[k] < min_se2) min_se2 = se2[k];
    }

    __m512i v_cost = v_zero;
    __m512i v_sb1 = v_one;
    __m512i v_sb2 = v_one;
    __mmask16 done_m = _mm512_cmple_epi32_mask(v_se1, v_zero)
                     | _mm512_cmple_epi32_mask(v_se2, v_zero)
                     | _mm512_cmple_epi32_mask(v_target, v_zero);

    for (int32_t rj = 0; rj < max_se2; rj++) {
        _mm512_storeu_si512((void *)(hh_buf + (size_t)rj * 16), v_neg1);
        _mm512_storeu_si512((void *)(dd_buf + (size_t)rj * 16), v_neg1);
    }

    for (int32_t i = max_se1; i > 0; i--) {
        if (done_m == 0xFFFFu) {
            break;
        }
        __m512i v_row = _mm512_loadu_si512((const void *)(mat_i16 + ((int32_t)seq1[i] << 5)));
        __m512i vi = _mm512_set1_epi32(i);
        __mmask16 is_start_row = _mm512_cmpeq_epi32_mask(vi, v_se1);
        __mmask16 active_i = _mm512_cmpge_epi32_mask(v_se1, vi);
        __mmask16 row_elig = active_i & (uint16_t)(~done_m);
        int all_started = (i <= min_se1);

        __m512i hh = v_neg1;
        __m512i f = v_neg1;
        __m512i p = _mm512_mask_mov_epi32(v_neg1, is_start_row, v_zero);
        __mmask16 row_gt = 0;

        for (int32_t rj = 0; rj < max_se2; rj++) {
            __m512i f_ext = _mm512_sub_epi32(f, v_ge);
            __m512i f_opn = _mm512_sub_epi32(hh, v_go_ge);
            f = _mm512_max_epi32(f_ext, f_opn);

            __m512i hj = _mm512_loadu_si512((const void *)(hh_buf + (size_t)rj * 16));
            __m512i dj = _mm512_loadu_si512((const void *)(dd_buf + (size_t)rj * 16));
            __m512i e_ext = _mm512_sub_epi32(dj, v_ge);
            __m512i e_opn = _mm512_sub_epi32(hj, v_go_ge);
            __m512i e = _mm512_max_epi32(e_ext, e_opn);

            __m512i sc = lookup_16_scores_avx512(seq2_rev_packed + (size_t)rj * 16, v_row);
            hh = _mm512_add_epi32(p, sc);
            hh = _mm512_max_epi32(hh, f);
            hh = _mm512_max_epi32(hh, e);

            p = hj;
            if (all_started) {
                _mm512_storeu_si512((void *)(hh_buf + (size_t)rj * 16), hh);
                _mm512_storeu_si512((void *)(dd_buf + (size_t)rj * 16), e);
            } else {
                _mm512_storeu_si512((void *)(hh_buf + (size_t)rj * 16),
                                    _mm512_mask_mov_epi32(v_neg1, active_i, hh));
                _mm512_storeu_si512((void *)(dd_buf + (size_t)rj * 16),
                                    _mm512_mask_mov_epi32(v_neg1, active_i, e));
            }

            __mmask16 elig = row_elig;
            if (rj >= min_se2) {
                elig &= _mm512_cmpgt_epi32_mask(v_se2, _mm512_set1_epi32(rj));
            }
            __mmask16 gt = _mm512_mask_cmpgt_epi32_mask(elig, hh, v_cost);
            v_cost = _mm512_mask_mov_epi32(v_cost, gt, hh);
            __m512i orig_j = _mm512_sub_epi32(v_se2, _mm512_set1_epi32(rj));
            v_sb2 = _mm512_mask_mov_epi32(v_sb2, gt, orig_j);
            row_gt |= gt;

            __mmask16 reached = _mm512_mask_cmpge_epi32_mask(gt, v_cost, v_target);
            done_m |= reached;
            row_elig = active_i & (uint16_t)(~done_m);
        }

        v_sb1 = _mm512_mask_mov_epi32(v_sb1, row_gt, vi);
    }

    _mm512_storeu_si512((void *)out_sb1, v_sb1);
    _mm512_storeu_si512((void *)out_sb2, v_sb2);
}

void cw_pw_diff_mid_batch_avx512_i32(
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
    const __m512i v_zero = _mm512_setzero_si512();
    const __m512i v_ge   = _mm512_set1_epi32(ge);
    const __m512i v_go   = _mm512_loadu_si512((const void *)go_vec);
    const __m512i v_go_ge = _mm512_add_epi32(v_go, v_ge);
    const __m512i v_tb   = _mm512_loadu_si512((const void *)tb_vec);
    const __m512i v_te   = _mm512_loadu_si512((const void *)te_vec);
    const __m512i v_midi = _mm512_loadu_si512((const void *)midi_vec);
    const __m512i v_revr = _mm512_loadu_si512((const void *)rev_rows_vec);

    int32_t min_midi = midi_vec[0];
    int32_t min_revr = rev_rows_vec[0];
    for (int k = 1; k < 16; k++) {
        if (midi_vec[k] < min_midi) min_midi = midi_vec[k];
        if (rev_rows_vec[k] < min_revr) min_revr = rev_rows_vec[k];
    }

    /* Forward half */
    _mm512_storeu_si512((void *)hh_buf, v_zero);
    __m512i t = _mm512_sub_epi32(v_zero, v_tb);
    for (int32_t j = 1; j <= max_n; j++) {
        t = _mm512_sub_epi32(t, v_ge);
        _mm512_storeu_si512((void *)(hh_buf + (size_t)j * 16), t);
        _mm512_storeu_si512((void *)(dd_buf + (size_t)j * 16), _mm512_sub_epi32(t, v_go));
    }

    t = _mm512_sub_epi32(v_zero, v_tb);
    for (int32_t i = 1; i <= max_midi; i++) {
        const uint8_t *r1p = seq1_fwd_packed + (size_t)i * 16;
        uint64_t r1_lo, r1_hi;
        memcpy(&r1_lo, r1p, 8);
        memcpy(&r1_hi, r1p + 8, 8);
        uint64_t rep = (uint64_t)r1p[0] * 0x0101010101010101ULL;
        int same_r1 = (r1_lo == rep && r1_hi == rep);

        __m512i s = _mm512_loadu_si512((const void *)hh_buf);
        t = _mm512_sub_epi32(t, v_ge);
        __m512i hh = t;
        __m512i f = _mm512_sub_epi32(t, v_go);

        if (i <= min_midi) {
            _mm512_storeu_si512((void *)hh_buf, hh);
            if (same_r1) {
                __m512i v_row = load_row_i16_from_i32_avx512(mat_i32 + ((int32_t)r1p[0] << 5));
                for (int32_t j = 1; j <= max_n; j++) {
                    __m512i f_ext = _mm512_sub_epi32(f, v_ge);
                    __m512i f_opn = _mm512_sub_epi32(hh, v_go_ge);
                    f = _mm512_max_epi32(f_ext, f_opn);

                    __m512i hj = _mm512_loadu_si512((const void *)(hh_buf + (size_t)j * 16));
                    __m512i dj = _mm512_loadu_si512((const void *)(dd_buf + (size_t)j * 16));
                    __m512i e_ext = _mm512_sub_epi32(dj, v_ge);
                    __m512i e_opn = _mm512_sub_epi32(hj, v_go_ge);
                    __m512i e = _mm512_max_epi32(e_ext, e_opn);

                    __m512i sc = lookup_16_scores_avx512(seq2_fwd_packed + (size_t)j * 16, v_row);

                    hh = _mm512_add_epi32(s, sc);
                    hh = _mm512_max_epi32(hh, f);
                    hh = _mm512_max_epi32(hh, e);

                    s = hj;
                    _mm512_storeu_si512((void *)(hh_buf + (size_t)j * 16), hh);
                    _mm512_storeu_si512((void *)(dd_buf + (size_t)j * 16), e);
                }
            } else {
                __m512i r1 = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)r1p));
                __m512i r1_sh = _mm512_slli_epi32(r1, 5);
                for (int32_t j = 1; j <= max_n; j++) {
                    __m512i f_ext = _mm512_sub_epi32(f, v_ge);
                    __m512i f_opn = _mm512_sub_epi32(hh, v_go_ge);
                    f = _mm512_max_epi32(f_ext, f_opn);

                    __m512i hj = _mm512_loadu_si512((const void *)(hh_buf + (size_t)j * 16));
                    __m512i dj = _mm512_loadu_si512((const void *)(dd_buf + (size_t)j * 16));
                    __m512i e_ext = _mm512_sub_epi32(dj, v_ge);
                    __m512i e_opn = _mm512_sub_epi32(hj, v_go_ge);
                    __m512i e = _mm512_max_epi32(e_ext, e_opn);

                    __m512i r2 = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)(seq2_fwd_packed + (size_t)j * 16)));
                    __m512i idx = _mm512_or_si512(r1_sh, r2);
                    __m512i sc = _mm512_i32gather_epi32(idx, mat_i32, 4);

                    hh = _mm512_add_epi32(s, sc);
                    hh = _mm512_max_epi32(hh, f);
                    hh = _mm512_max_epi32(hh, e);

                    s = hj;
                    _mm512_storeu_si512((void *)(hh_buf + (size_t)j * 16), hh);
                    _mm512_storeu_si512((void *)(dd_buf + (size_t)j * 16), e);
                }
            }
        } else {
            __m512i r1 = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)r1p));
            __m512i r1_sh = _mm512_slli_epi32(r1, 5);
            __mmask16 active = _mm512_cmpge_epi32_mask(v_midi, _mm512_set1_epi32(i));
            _mm512_storeu_si512((void *)hh_buf, _mm512_mask_mov_epi32(s, active, hh));
            for (int32_t j = 1; j <= max_n; j++) {
                __m512i f_ext = _mm512_sub_epi32(f, v_ge);
                __m512i f_opn = _mm512_sub_epi32(hh, v_go_ge);
                f = _mm512_max_epi32(f_ext, f_opn);

                __m512i hj = _mm512_loadu_si512((const void *)(hh_buf + (size_t)j * 16));
                __m512i dj = _mm512_loadu_si512((const void *)(dd_buf + (size_t)j * 16));
                __m512i e_ext = _mm512_sub_epi32(dj, v_ge);
                __m512i e_opn = _mm512_sub_epi32(hj, v_go_ge);
                __m512i e = _mm512_max_epi32(e_ext, e_opn);

                __m512i r2 = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)(seq2_fwd_packed + (size_t)j * 16)));
                __m512i idx = _mm512_or_si512(r1_sh, r2);
                __m512i sc = _mm512_i32gather_epi32(idx, mat_i32, 4);

                hh = _mm512_add_epi32(s, sc);
                hh = _mm512_max_epi32(hh, f);
                hh = _mm512_max_epi32(hh, e);

                s = hj;
                _mm512_storeu_si512((void *)(hh_buf + (size_t)j * 16), _mm512_mask_mov_epi32(hj, active, hh));
                _mm512_storeu_si512((void *)(dd_buf + (size_t)j * 16), _mm512_mask_mov_epi32(dj, active, e));
            }
        }
    }
    _mm512_storeu_si512((void *)dd_buf, _mm512_loadu_si512((const void *)hh_buf));

    /* Reverse half */
    _mm512_storeu_si512((void *)rr_buf, v_zero);
    t = _mm512_sub_epi32(v_zero, v_te);
    for (int32_t rj = 0; rj < max_n; rj++) {
        t = _mm512_sub_epi32(t, v_ge);
        _mm512_storeu_si512((void *)(rr_buf + (size_t)(rj + 1) * 16), t);
        _mm512_storeu_si512((void *)(ss_buf + (size_t)(rj + 1) * 16), _mm512_sub_epi32(t, v_go));
    }

    t = _mm512_sub_epi32(v_zero, v_te);
    for (int32_t ri = 0; ri < max_rev_rows; ri++) {
        const uint8_t *r1p = seq1_rev_packed + (size_t)ri * 16;
        uint64_t r1_lo, r1_hi;
        memcpy(&r1_lo, r1p, 8);
        memcpy(&r1_hi, r1p + 8, 8);
        uint64_t rep = (uint64_t)r1p[0] * 0x0101010101010101ULL;
        int same_r1 = (r1_lo == rep && r1_hi == rep);

        __m512i s = _mm512_loadu_si512((const void *)rr_buf);
        t = _mm512_sub_epi32(t, v_ge);
        __m512i hh = t;
        __m512i f = _mm512_sub_epi32(t, v_go);

        if (ri < min_revr) {
            _mm512_storeu_si512((void *)rr_buf, hh);
            if (same_r1) {
                __m512i v_row = load_row_i16_from_i32_avx512(mat_i32 + ((int32_t)r1p[0] << 5));
                for (int32_t rj = 0; rj < max_n; rj++) {
                    size_t col = (size_t)(rj + 1) * 16;
                    __m512i f_ext = _mm512_sub_epi32(f, v_ge);
                    __m512i f_opn = _mm512_sub_epi32(hh, v_go_ge);
                    f = _mm512_max_epi32(f_ext, f_opn);

                    __m512i r_cur = _mm512_loadu_si512((const void *)(rr_buf + col));
                    __m512i s_cur = _mm512_loadu_si512((const void *)(ss_buf + col));
                    __m512i e_ext = _mm512_sub_epi32(s_cur, v_ge);
                    __m512i e_opn = _mm512_sub_epi32(r_cur, v_go_ge);
                    __m512i e = _mm512_max_epi32(e_ext, e_opn);

                    __m512i sc = lookup_16_scores_avx512(seq2_rev_packed + (size_t)rj * 16, v_row);

                    hh = _mm512_add_epi32(s, sc);
                    hh = _mm512_max_epi32(hh, f);
                    hh = _mm512_max_epi32(hh, e);

                    s = r_cur;
                    _mm512_storeu_si512((void *)(rr_buf + col), hh);
                    _mm512_storeu_si512((void *)(ss_buf + col), e);
                }
            } else {
                __m512i r1 = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)r1p));
                __m512i r1_sh = _mm512_slli_epi32(r1, 5);
                for (int32_t rj = 0; rj < max_n; rj++) {
                    size_t col = (size_t)(rj + 1) * 16;
                    __m512i f_ext = _mm512_sub_epi32(f, v_ge);
                    __m512i f_opn = _mm512_sub_epi32(hh, v_go_ge);
                    f = _mm512_max_epi32(f_ext, f_opn);

                    __m512i r_cur = _mm512_loadu_si512((const void *)(rr_buf + col));
                    __m512i s_cur = _mm512_loadu_si512((const void *)(ss_buf + col));
                    __m512i e_ext = _mm512_sub_epi32(s_cur, v_ge);
                    __m512i e_opn = _mm512_sub_epi32(r_cur, v_go_ge);
                    __m512i e = _mm512_max_epi32(e_ext, e_opn);

                    __m512i r2 = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)(seq2_rev_packed + (size_t)rj * 16)));
                    __m512i idx = _mm512_or_si512(r1_sh, r2);
                    __m512i sc = _mm512_i32gather_epi32(idx, mat_i32, 4);

                    hh = _mm512_add_epi32(s, sc);
                    hh = _mm512_max_epi32(hh, f);
                    hh = _mm512_max_epi32(hh, e);

                    s = r_cur;
                    _mm512_storeu_si512((void *)(rr_buf + col), hh);
                    _mm512_storeu_si512((void *)(ss_buf + col), e);
                }
            }
        } else {
            __m512i r1 = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)r1p));
            __m512i r1_sh = _mm512_slli_epi32(r1, 5);
            __mmask16 active = _mm512_cmpgt_epi32_mask(v_revr, _mm512_set1_epi32(ri));
            _mm512_storeu_si512((void *)rr_buf, _mm512_mask_mov_epi32(s, active, hh));
            for (int32_t rj = 0; rj < max_n; rj++) {
                size_t col = (size_t)(rj + 1) * 16;
                __m512i f_ext = _mm512_sub_epi32(f, v_ge);
                __m512i f_opn = _mm512_sub_epi32(hh, v_go_ge);
                f = _mm512_max_epi32(f_ext, f_opn);

                __m512i r_cur = _mm512_loadu_si512((const void *)(rr_buf + col));
                __m512i s_cur = _mm512_loadu_si512((const void *)(ss_buf + col));
                __m512i e_ext = _mm512_sub_epi32(s_cur, v_ge);
                __m512i e_opn = _mm512_sub_epi32(r_cur, v_go_ge);
                __m512i e = _mm512_max_epi32(e_ext, e_opn);

                __m512i r2 = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)(seq2_rev_packed + (size_t)rj * 16)));
                __m512i idx = _mm512_or_si512(r1_sh, r2);
                __m512i sc = _mm512_i32gather_epi32(idx, mat_i32, 4);

                hh = _mm512_add_epi32(s, sc);
                hh = _mm512_max_epi32(hh, f);
                hh = _mm512_max_epi32(hh, e);

                s = r_cur;
                _mm512_storeu_si512((void *)(rr_buf + col), _mm512_mask_mov_epi32(r_cur, active, hh));
                _mm512_storeu_si512((void *)(ss_buf + col), _mm512_mask_mov_epi32(s_cur, active, e));
            }
        }
    }
    _mm512_storeu_si512((void *)ss_buf, _mm512_loadu_si512((const void *)rr_buf));

    for (int k = 0; k < 16; k++) {
        int32_t n = n_vec[k];
        int32_t go = go_vec[k];
        int32_t midh = hh_buf[k] + rr_buf[(size_t)n * 16 + (size_t)k];
        int32_t midj = 0;
        int32_t type = 1;
        for (int32_t j = 0; j <= n; j++) {
            size_t fj = (size_t)j * 16 + (size_t)k;
            size_t rj = (size_t)(n - j) * 16 + (size_t)k;
            int32_t hh = hh_buf[fj] + rr_buf[rj];
            if (hh >= midh && (hh > midh || (hh_buf[fj] != dd_buf[fj] && rr_buf[rj] == ss_buf[rj]))) {
                midh = hh;
                midj = j;
            }
        }
        for (int32_t j = n; j >= 0; j--) {
            size_t fj = (size_t)j * 16 + (size_t)k;
            size_t rj = (size_t)(n - j) * 16 + (size_t)k;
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

void cw_prf_score_matrix_avx512_i16(
    const int16_t *p1,
    int32_t m,
    const int16_t *p2,
    int32_t n,
    int32_t *out)
{
    for (int32_t i = 0; i < m; i++) {
        __m512i a = _mm512_loadu_si512((const void *)(p1 + (size_t)i * 32));
        int32_t *out_row = out + (size_t)i * (size_t)n;
        int32_t j = 0;
        for (; j + 4 <= n; j += 4) {
            __m512i d0 = _mm512_madd_epi16(a, _mm512_loadu_si512((const void *)(p2 + (size_t)(j + 0) * 32)));
            __m512i d1 = _mm512_madd_epi16(a, _mm512_loadu_si512((const void *)(p2 + (size_t)(j + 1) * 32)));
            __m512i d2 = _mm512_madd_epi16(a, _mm512_loadu_si512((const void *)(p2 + (size_t)(j + 2) * 32)));
            __m512i d3 = _mm512_madd_epi16(a, _mm512_loadu_si512((const void *)(p2 + (size_t)(j + 3) * 32)));
            __m256i s0 = _mm256_add_epi32(_mm512_castsi512_si256(d0), _mm512_extracti64x4_epi64(d0, 1));
            __m256i s1 = _mm256_add_epi32(_mm512_castsi512_si256(d1), _mm512_extracti64x4_epi64(d1, 1));
            __m256i s2 = _mm256_add_epi32(_mm512_castsi512_si256(d2), _mm512_extracti64x4_epi64(d2, 1));
            __m256i s3 = _mm256_add_epi32(_mm512_castsi512_si256(d3), _mm512_extracti64x4_epi64(d3, 1));
            __m256i h01 = _mm256_hadd_epi32(s0, s1);
            __m256i h23 = _mm256_hadd_epi32(s2, s3);
            __m256i h = _mm256_hadd_epi32(h01, h23);
            __m128i r = _mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256(h, 1));
            int32_t tmp[4];
            _mm_storeu_si128((__m128i *)tmp, r);
            out_row[j + 0] = tmp[0] / 10;
            out_row[j + 1] = tmp[1] / 10;
            out_row[j + 2] = tmp[2] / 10;
            out_row[j + 3] = tmp[3] / 10;
        }
        for (; j < n; j++) {
            __m512i d = _mm512_madd_epi16(a, _mm512_loadu_si512((const void *)(p2 + (size_t)j * 32)));
            out_row[j] = _mm512_reduce_add_epi32(d) / 10;
        }
    }
}

#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif
void cw_nj_scan_block_avx512_f64(
    const double *row,
    const double *rsum,
    int32_t len,
    double fnseqs2,
    double two_sumd,
    double djq,
    double *out_min,
    int32_t *out_idx)
{
    __m512d v_fn2 = _mm512_set1_pd(fnseqs2);
    __m512d v_2s  = _mm512_set1_pd(two_sumd);
    __m512d v_djq = _mm512_set1_pd(djq);
    __m512d v_min = _mm512_set1_pd(__builtin_inf());
    __m512i v_idx = _mm512_set1_epi64(-1);
    __m512i v_k   = _mm512_setr_epi64(0, 1, 2, 3, 4, 5, 6, 7);
    __m512i v_8   = _mm512_set1_epi64(8);

    int32_t k = 0;
    for (; k + 8 <= len; k += 8) {
        __m512d vd = _mm512_loadu_pd(row + k);
        __m512d vr = _mm512_loadu_pd(rsum + k);
        __m512d vp = _mm512_mul_pd(v_fn2, vd);
        __m512d vs = _mm512_add_pd(vp, v_2s);
        __m512d vt = _mm512_sub_pd(_mm512_sub_pd(vs, vr), v_djq);
        __mmask8 m = _mm512_cmp_pd_mask(vt, v_min, _CMP_LT_OQ);
        v_min = _mm512_mask_mov_pd(v_min, m, vt);
        v_idx = _mm512_mask_mov_epi64(v_idx, m, v_k);
        v_k = _mm512_add_epi64(v_k, v_8);
    }

    double mins[8];
    int64_t idxs[8];
    _mm512_storeu_pd(mins, v_min);
    _mm512_storeu_si512((void *)idxs, v_idx);

    double best = __builtin_inf();
    int32_t best_k = -1;
    for (int lane = 0; lane < 8; lane++) {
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
