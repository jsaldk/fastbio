#include "diag_simd.h"
#include <immintrin.h>
#include <string.h>

static inline int32_t avx2_max_window(const int32_t *pref, size_t dlen, size_t win) {
    size_t lim = dlen - win + 1;
    __m256i vmax = _mm256_setzero_si256();
    size_t k = 0;
    for (; k + 8 <= lim; k += 8) {
        __m256i ps = _mm256_loadu_si256((const __m256i *)(pref + k));
        __m256i pe = _mm256_loadu_si256((const __m256i *)(pref + k + win));
        __m256i diff = _mm256_sub_epi32(pe, ps);
        vmax = _mm256_max_epi32(vmax, diff);
    }
    int32_t tmp[8];
    _mm256_storeu_si256((__m256i *)tmp, vmax);
    int32_t mx = tmp[0];
    for (int i = 1; i < 8; ++i) {
        if (tmp[i] > mx) mx = tmp[i];
    }
    for (; k < lim; ++k) {
        int32_t v = pref[k + win] - pref[k];
        if (v > mx) mx = v;
    }
    return mx;
}

size_t dialignt_scan_pair_avx2(
    const uint8_t *seq_a,
    size_t la,
    const uint8_t *seq_b,
    size_t lb,
    const DiagPairConfig *cfg,
    uint8_t *scratch_u8,
    int32_t *scratch_i32,
    DiagRawFrag *out_buf,
    size_t out_cap)
{
    if (la == 0 || lb == 0) return 0;

    const size_t stride = ((la > lb) ? la : lb) + 64;
    int32_t *pref = scratch_i32;
    int32_t *bad_pref = scratch_i32 + stride;
    int32_t *best_w = scratch_i32 + 2 * stride;
    int32_t *best_l = scratch_i32 + 3 * stride;
    uint8_t *sc = scratch_u8;

    const uint8_t *smat = cfg->score_mat;
    const int32_t *neg_ln_p = cfg->neg_ln_p;
    const int32_t *corr_lut = cfg->corr_lut;
    const int32_t *min_score_len = cfg->min_score_len;
    const int32_t min_len = cfg->min_len;
    const int32_t max_frag_len = cfg->max_frag_len;
    const int32_t score_stride = cfg->score_stride;
    const int32_t max_single = cfg->max_single_score;
    const int32_t log_f_q16 = cfg->log_f_q16;
    const int32_t r_thresh = cfg->r_thresh_q16;
    const int32_t low_win = cfg->low_win_max;
    const int32_t min_wsum = cfg->min_win_sum;
    const int32_t use_bad = (low_win > 1 && min_wsum > 0);
    const int32_t is_dna_id = cfg->is_dna_id;

    int32_t global_min_score = 0x3fffffff;
    for (int32_t l = min_len; l <= max_frag_len; ++l) {
        if (min_score_len[l] <= l * max_single && min_score_len[l] < global_min_score) {
            global_min_score = min_score_len[l];
        }
    }
    if (global_min_score == 0x3fffffff) return 0;

    const __m256i v4 = _mm256_set1_epi8(4);
    const __m256i v1 = _mm256_set1_epi8(1);

    size_t total_out = 0;
    const int64_t d_min = -((int64_t)la - 1);
    const int64_t d_max = (int64_t)lb - 1;

    for (int64_t d = d_min; d <= d_max; ++d) {
        const size_t a0 = (d < 0) ? (size_t)(-d) : 0;
        const size_t b0 = (d > 0) ? (size_t)d : 0;
        const size_t rem_a = la - a0;
        const size_t rem_b = lb - b0;
        const size_t dlen = (rem_a < rem_b) ? rem_a : rem_b;
        if ((int32_t)dlen < min_len) continue;

        const uint8_t *pa = seq_a + a0;
        const uint8_t *pb = seq_b + b0;

        pref[0] = 0;
        int32_t acc = 0;
        if (is_dna_id) {
            size_t k = 0;
            for (; k + 32 <= dlen; k += 32) {
                __m256i va = _mm256_loadu_si256((const __m256i *)(pa + k));
                __m256i vb = _mm256_loadu_si256((const __m256i *)(pb + k));
                __m256i eq = _mm256_cmpeq_epi8(va, vb);
                __m256i lt4 = _mm256_cmpgt_epi8(v4, va);
                __m256i s = _mm256_and_si256(_mm256_and_si256(eq, lt4), v1);
                _mm256_storeu_si256((__m256i *)(sc + k), s);
            }
            for (; k < dlen; ++k) {
                uint8_t ca = pa[k];
                uint8_t cb = pb[k];
                sc[k] = (ca == cb && ca < 4) ? 1 : 0;
            }
            for (k = 0; k < dlen; ++k) {
                acc += (int32_t)sc[k];
                pref[k + 1] = acc;
            }
        } else {
            for (size_t k = 0; k < dlen; ++k) {
                uint8_t s = smat[((uint32_t)pa[k] << 5) | (uint32_t)pb[k]];
                sc[k] = s;
                acc += (int32_t)s;
                pref[k + 1] = acc;
            }
        }

        if (acc < global_min_score) continue;

        int32_t l_hi = max_frag_len;
        if ((size_t)l_hi > dlen) l_hi = (int32_t)dlen;

        int32_t max_win_hi = ((size_t)l_hi < dlen) ? avx2_max_window(pref, dlen, (size_t)l_hi) : acc;
        if (max_win_hi < global_min_score) continue;

        int32_t max_win_16 = (l_hi > 16 && dlen > 16) ? avx2_max_window(pref, dlen, 16) : max_win_hi;

        int32_t any_hit = 0;
        int32_t bad_ready = 0;

        for (int32_t l = min_len; l <= l_hi; ++l) {
            int32_t min_s = min_score_len[l];
            if (min_s > l * max_single) continue;
            if (min_s > max_win_hi) continue;
            if (l <= 16 && min_s > max_win_16) continue;

            const int32_t *nlp_row = neg_ln_p + (size_t)l * (size_t)score_stride;
            const size_t limit = dlen - (size_t)l + 1;
            const int32_t check_bad_l = (use_bad && l >= low_win);
            const __m256i v_thresh = _mm256_set1_epi32(min_s - 1);

            size_t k = 0;
            for (; k + 8 <= limit; k += 8) {
                __m256i ps = _mm256_loadu_si256((const __m256i *)(pref + k));
                __m256i pe = _mm256_loadu_si256((const __m256i *)(pref + k + (size_t)l));
                __m256i diff = _mm256_sub_epi32(pe, ps);
                __m256i cmp = _mm256_cmpgt_epi32(diff, v_thresh);
                uint32_t mask = (uint32_t)_mm256_movemask_ps(_mm256_castsi256_ps(cmp));
                while (mask != 0) {
                    uint32_t lane = (uint32_t)__builtin_ctz(mask);
                    mask &= mask - 1u;
                    size_t pos = k + (size_t)lane;
                    if (sc[pos] == 0 || sc[pos + (size_t)l - 1] == 0) continue;
                    if (check_bad_l) {
                        if (!bad_ready) {
                            bad_pref[0] = 0;
                            int32_t bacc = 0;
                            for (size_t p = 0; p < dlen; ++p) {
                                if ((int32_t)p >= low_win - 1) {
                                    int32_t ws = pref[p + 1] - pref[p + 1 - (size_t)low_win];
                                    if (ws < min_wsum) bacc += 1;
                                }
                                bad_pref[p + 1] = bacc;
                            }
                            bad_ready = 1;
                        }
                        if (bad_pref[pos + (size_t)l] != bad_pref[pos + (size_t)low_win - 1]) {
                            continue;
                        }
                    }
                    int32_t s = pref[pos + (size_t)l] - pref[pos];
                    int32_t sc_idx = (s < score_stride) ? s : (score_stride - 1);
                    int32_t w = diag_weight_q16(nlp_row[sc_idx], log_f_q16, corr_lut);
                    if (w > r_thresh) {
                        if (!any_hit) {
                            memset(best_w, 0, dlen * sizeof(int32_t));
                            memset(best_l, 0, dlen * sizeof(int32_t));
                            any_hit = 1;
                        }
                        int32_t cur_w = best_w[pos];
                        if (w > cur_w || (w == cur_w && l > best_l[pos])) {
                            best_w[pos] = w;
                            best_l[pos] = l;
                        }
                    }
                }
            }
            for (; k < limit; ++k) {
                int32_t s = pref[k + (size_t)l] - pref[k];
                if (s < min_s) continue;
                if (sc[k] == 0 || sc[k + (size_t)l - 1] == 0) continue;
                if (check_bad_l) {
                    if (!bad_ready) {
                        bad_pref[0] = 0;
                        int32_t bacc = 0;
                        for (size_t p = 0; p < dlen; ++p) {
                            if ((int32_t)p >= low_win - 1) {
                                int32_t ws = pref[p + 1] - pref[p + 1 - (size_t)low_win];
                                if (ws < min_wsum) bacc += 1;
                            }
                            bad_pref[p + 1] = bacc;
                        }
                        bad_ready = 1;
                    }
                    if (bad_pref[k + (size_t)l] != bad_pref[k + (size_t)low_win - 1]) {
                        continue;
                    }
                }
                int32_t sc_idx = (s < score_stride) ? s : (score_stride - 1);
                int32_t w = diag_weight_q16(nlp_row[sc_idx], log_f_q16, corr_lut);
                if (w > r_thresh) {
                    if (!any_hit) {
                        memset(best_w, 0, dlen * sizeof(int32_t));
                        memset(best_l, 0, dlen * sizeof(int32_t));
                        any_hit = 1;
                    }
                    int32_t cur_w = best_w[k];
                    if (w > cur_w || (w == cur_w && l > best_l[k])) {
                        best_w[k] = w;
                        best_l[k] = l;
                    }
                }
            }
        }

        if (!any_hit) continue;

        int32_t prev_end = -1;
        int32_t prev_w = -1;
        for (size_t k = 0; k < dlen; ++k) {
            int32_t w = best_w[k];
            int32_t l = best_l[k];
            if (w <= r_thresh || l == 0) continue;
            int32_t end = (int32_t)k + l;
            if (end <= prev_end && w <= prev_w) continue;
            if (total_out < out_cap) {
                DiagRawFrag f;
                f.pos_a = (uint16_t)(a0 + k);
                f.pos_b = (uint16_t)(b0 + k);
                f.len = (uint16_t)l;
                f.raw_score = (uint16_t)(pref[k + (size_t)l] - pref[k]);
                f.weight_q16 = w;
                out_buf[total_out] = f;
            }
            total_out++;
            if (end > prev_end || w > prev_w) {
                prev_end = end;
                prev_w = w;
            }
        }
    }

    return total_out;
}
