#include "diag_simd.h"
#include <immintrin.h>
#include <string.h>

/* Strictly unaligned AVX-512 loads/stores ONLY (_mm512_loadu_si512 / _mm512_storeu_si512).
 * Each SIMD loop lives in a tiny noinline leaf function with zero function calls so GCC
 * NEVER spills any zmm register to stack or loads aligned rodata. */

static __attribute__((noinline)) void avx512_dna_score_diag(
    const uint8_t *pa,
    const uint8_t *pb,
    uint8_t *sc,
    size_t dlen)
{
    int32_t c4 = 0x04040404;
    int32_t c1 = 0x01010101;
    __asm__("" : "+r"(c4), "+r"(c1));
    const __m512i v4 = _mm512_set1_epi32(c4);
    const __m512i v1 = _mm512_set1_epi32(c1);

    size_t k = 0;
    for (; k + 64 <= dlen; k += 64) {
        __m512i va = _mm512_loadu_si512((const void *)(pa + k));
        __m512i vb = _mm512_loadu_si512((const void *)(pb + k));
        __mmask64 eq = _mm512_cmpeq_epi8_mask(va, vb);
        __mmask64 lt4 = _mm512_cmplt_epu8_mask(va, v4);
        __m512i s = _mm512_maskz_mov_epi8(eq & lt4, v1);
        _mm512_storeu_si512((void *)(sc + k), s);
    }
    for (; k < dlen; ++k) {
        uint8_t ca = pa[k];
        uint8_t cb = pb[k];
        sc[k] = (ca == cb && ca < 4) ? 1 : 0;
    }
}

static __attribute__((noinline)) int32_t avx512_max_window(
    const int32_t *pref,
    size_t dlen,
    size_t win)
{
    size_t lim = dlen - win + 1;
    __m512i vmax = _mm512_setzero_si512();
    size_t k = 0;
    for (; k + 16 <= lim; k += 16) {
        __m512i ps = _mm512_loadu_si512((const void *)(pref + k));
        __m512i pe = _mm512_loadu_si512((const void *)(pref + k + win));
        __m512i diff = _mm512_sub_epi32(pe, ps);
        vmax = _mm512_max_epi32(vmax, diff);
    }
    int32_t mx = _mm512_reduce_max_epi32(vmax);
    for (; k < lim; ++k) {
        int32_t v = pref[k + win] - pref[k];
        if (v > mx) mx = v;
    }
    return mx;
}

static __attribute__((noinline)) size_t avx512_find_hits_for_len(
    const int32_t *pref,
    size_t limit,
    size_t l,
    int32_t min_s,
    int32_t *hit_positions)
{
    __asm__("" : "+r"(min_s));
    const __m512i v_min_s = _mm512_set1_epi32(min_s);
    size_t n_hits = 0;
    size_t k = 0;
    for (; k + 16 <= limit; k += 16) {
        __m512i ps = _mm512_loadu_si512((const void *)(pref + k));
        __m512i pe = _mm512_loadu_si512((const void *)(pref + k + l));
        __m512i diff = _mm512_sub_epi32(pe, ps);
        uint32_t mask = (uint32_t)_mm512_cmpge_epi32_mask(diff, v_min_s);
        while (mask != 0) {
            uint32_t lane = (uint32_t)__builtin_ctz(mask);
            mask &= mask - 1u;
            hit_positions[n_hits++] = (int32_t)(k + (size_t)lane);
        }
    }
    for (; k < limit; ++k) {
        if (pref[k + l] - pref[k] >= min_s) {
            hit_positions[n_hits++] = (int32_t)k;
        }
    }
    return n_hits;
}

/* Fused 4-length AVX-512 scan: loads pref[k] once and emits packed (len_idx << 24) | pos hits. */
static __attribute__((noinline)) size_t avx512_find_hits_4len(
    const int32_t *pref,
    size_t dlen,
    const int32_t ls[4],
    const int32_t mss[4],
    int32_t *hit_packed,
    size_t hit_cap)
{
    int32_t ms0 = mss[0], ms1 = mss[1], ms2 = mss[2], ms3 = mss[3];
    __asm__("" : "+r"(ms0), "+r"(ms1), "+r"(ms2), "+r"(ms3));
    const __m512i v0 = _mm512_set1_epi32(ms0);
    const __m512i v1 = _mm512_set1_epi32(ms1);
    const __m512i v2 = _mm512_set1_epi32(ms2);
    const __m512i v3 = _mm512_set1_epi32(ms3);
    const size_t l0 = (size_t)ls[0];
    const size_t l1 = (size_t)ls[1];
    const size_t l2 = (size_t)ls[2];
    const size_t l3 = (size_t)ls[3];
    const size_t lim3 = dlen - l3 + 1;

    size_t n_hits = 0;
    size_t k = 0;
    for (; k + 16 <= lim3; k += 16) {
        __m512i ps = _mm512_loadu_si512((const void *)(pref + k));
        __mmask16 m0 = _mm512_cmpge_epi32_mask(_mm512_sub_epi32(_mm512_loadu_si512((const void *)(pref + k + l0)), ps), v0);
        __mmask16 m1 = _mm512_cmpge_epi32_mask(_mm512_sub_epi32(_mm512_loadu_si512((const void *)(pref + k + l1)), ps), v1);
        __mmask16 m2 = _mm512_cmpge_epi32_mask(_mm512_sub_epi32(_mm512_loadu_si512((const void *)(pref + k + l2)), ps), v2);
        __mmask16 m3 = _mm512_cmpge_epi32_mask(_mm512_sub_epi32(_mm512_loadu_si512((const void *)(pref + k + l3)), ps), v3);
        if ((m0 | m1 | m2 | m3) != 0) {
            if (n_hits + 64 > hit_cap) return hit_cap + 1;
            uint32_t u0 = (uint32_t)m0;
            while (u0) { uint32_t ln = (uint32_t)__builtin_ctz(u0); u0 &= u0 - 1u; hit_packed[n_hits++] = (int32_t)(k + ln); }
            uint32_t u1 = (uint32_t)m1;
            while (u1) { uint32_t ln = (uint32_t)__builtin_ctz(u1); u1 &= u1 - 1u; hit_packed[n_hits++] = (int32_t)((1u << 24) | (k + ln)); }
            uint32_t u2 = (uint32_t)m2;
            while (u2) { uint32_t ln = (uint32_t)__builtin_ctz(u2); u2 &= u2 - 1u; hit_packed[n_hits++] = (int32_t)((2u << 24) | (k + ln)); }
            uint32_t u3 = (uint32_t)m3;
            while (u3) { uint32_t ln = (uint32_t)__builtin_ctz(u3); u3 &= u3 - 1u; hit_packed[n_hits++] = (int32_t)((3u << 24) | (k + ln)); }
        }
    }
    for (int j = 0; j < 4; ++j) {
        size_t l = (size_t)ls[j];
        int32_t ms = mss[j];
        size_t lim = dlen - l + 1;
        int32_t tag = (int32_t)((uint32_t)j << 24);
        for (size_t kt = k; kt < lim; ++kt) {
            if (pref[kt + l] - pref[kt] >= ms) {
                if (n_hits >= hit_cap) return hit_cap + 1;
                hit_packed[n_hits++] = tag | (int32_t)kt;
            }
        }
    }
    return n_hits;
}

static inline void avx512_record_hit(
    size_t pos,
    int32_t l,
    size_t dlen,
    const uint8_t *sc,
    const int32_t *pref,
    int32_t *bad_pref,
    int32_t *best_w,
    int32_t *best_l,
    int32_t *any_hit,
    int32_t *bad_ready,
    size_t *hit_min_k,
    size_t *hit_max_k,
    const int32_t *nlp_row,
    int32_t score_stride,
    int32_t log_f_q16,
    const int32_t *corr_lut,
    int32_t r_thresh,
    int32_t check_bad_l,
    int32_t low_win,
    int32_t min_wsum)
{
    if (sc[pos] == 0 || sc[pos + (size_t)l - 1] == 0) return;
    if (check_bad_l) {
        if (!*bad_ready) {
            bad_pref[0] = 0;
            int32_t bacc = 0;
            for (size_t p = 0; p < dlen; ++p) {
                if ((int32_t)p >= low_win - 1) {
                    int32_t ws = pref[p + 1] - pref[p + 1 - (size_t)low_win];
                    if (ws < min_wsum) bacc += 1;
                }
                bad_pref[p + 1] = bacc;
            }
            *bad_ready = 1;
        }
        if (bad_pref[pos + (size_t)l] != bad_pref[pos + (size_t)low_win - 1]) {
            return;
        }
    }
    int32_t s = pref[pos + (size_t)l] - pref[pos];
    int32_t sc_idx = (s < score_stride) ? s : (score_stride - 1);
    int32_t w = diag_weight_q16(nlp_row[sc_idx], log_f_q16, corr_lut);
    if (w > r_thresh) {
        if (!*any_hit) {
            memset(best_w, 0, dlen * sizeof(int32_t));
            memset(best_l, 0, dlen * sizeof(int32_t));
            *any_hit = 1;
            *hit_min_k = pos;
            *hit_max_k = pos;
        } else {
            if (pos < *hit_min_k) *hit_min_k = pos;
            if (pos > *hit_max_k) *hit_max_k = pos;
        }
        int32_t cur_w = best_w[pos];
        if (w > cur_w || (w == cur_w && l > best_l[pos])) {
            best_w[pos] = w;
            best_l[pos] = l;
        }
    }
}

size_t dialignt_scan_pair_avx512(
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
    int32_t *hit_pos = scratch_i32 + 4 * stride;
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

    size_t total_out = 0;
    const int64_t d_min = -((int64_t)la - 1);
    const int64_t d_max = (int64_t)lb - 1;
    int32_t active_l[256];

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
            avx512_dna_score_diag(pa, pb, sc, dlen);
            size_t k = 0;
            for (; k + 4 <= dlen; k += 4) {
                int32_t a1 = acc + (int32_t)sc[k];
                int32_t a2 = a1 + (int32_t)sc[k + 1];
                int32_t a3 = a2 + (int32_t)sc[k + 2];
                int32_t a4 = a3 + (int32_t)sc[k + 3];
                pref[k + 1] = a1;
                pref[k + 2] = a2;
                pref[k + 3] = a3;
                pref[k + 4] = a4;
                acc = a4;
            }
            for (; k < dlen; ++k) {
                acc += (int32_t)sc[k];
                pref[k + 1] = acc;
            }
        } else {
            size_t k = 0;
            for (; k + 4 <= dlen; k += 4) {
                uint8_t s0 = smat[((uint32_t)pa[k] << 5) | (uint32_t)pb[k]];
                uint8_t s1 = smat[((uint32_t)pa[k + 1] << 5) | (uint32_t)pb[k + 1]];
                uint8_t s2 = smat[((uint32_t)pa[k + 2] << 5) | (uint32_t)pb[k + 2]];
                uint8_t s3 = smat[((uint32_t)pa[k + 3] << 5) | (uint32_t)pb[k + 3]];
                sc[k] = s0;
                sc[k + 1] = s1;
                sc[k + 2] = s2;
                sc[k + 3] = s3;
                int32_t a1 = acc + (int32_t)s0;
                int32_t a2 = a1 + (int32_t)s1;
                int32_t a3 = a2 + (int32_t)s2;
                int32_t a4 = a3 + (int32_t)s3;
                pref[k + 1] = a1;
                pref[k + 2] = a2;
                pref[k + 3] = a3;
                pref[k + 4] = a4;
                acc = a4;
            }
            for (; k < dlen; ++k) {
                uint8_t s = smat[((uint32_t)pa[k] << 5) | (uint32_t)pb[k]];
                sc[k] = s;
                acc += (int32_t)s;
                pref[k + 1] = acc;
            }
        }

        if (acc < global_min_score) continue;

        int32_t l_hi = max_frag_len;
        if ((size_t)l_hi > dlen) l_hi = (int32_t)dlen;

        int32_t max_win_hi = ((size_t)l_hi < dlen) ? avx512_max_window(pref, dlen, (size_t)l_hi) : acc;
        if (max_win_hi < global_min_score) continue;

        int32_t max_win_32 = (l_hi > 32 && dlen > 32) ? avx512_max_window(pref, dlen, 32) : max_win_hi;
        int32_t max_win_24 = (l_hi > 24 && dlen > 24) ? avx512_max_window(pref, dlen, 24) : max_win_32;
        int32_t max_win_16 = (l_hi > 16 && dlen > 16) ? avx512_max_window(pref, dlen, 16) : max_win_24;
        int32_t max_win_8  = (l_hi > 8  && dlen > 8)  ? avx512_max_window(pref, dlen, 8)  : max_win_16;

        int32_t any_hit = 0;
        int32_t bad_ready = 0;
        size_t hit_min_k = dlen;
        size_t hit_max_k = 0;

        int32_t l_cur = min_len;
        while (l_cur <= l_hi) {
            int32_t n_active = 0;
            for (; l_cur <= l_hi && n_active < 256; ++l_cur) {
                int32_t min_s = min_score_len[l_cur];
                if (min_s > l_cur * max_single) continue;
                if (min_s > max_win_hi) continue;
                if (l_cur <= 32 && min_s > max_win_32) continue;
                if (l_cur <= 24 && min_s > max_win_24) continue;
                if (l_cur <= 16 && min_s > max_win_16) continue;
                if (l_cur <= 8  && min_s > max_win_8)  continue;
                active_l[n_active++] = l_cur;
            }

            int32_t ai = 0;
            for (; ai + 4 <= n_active; ai += 4) {
                int32_t ls[4] = { active_l[ai], active_l[ai + 1], active_l[ai + 2], active_l[ai + 3] };
                int32_t mss[4] = { min_score_len[ls[0]], min_score_len[ls[1]], min_score_len[ls[2]], min_score_len[ls[3]] };
                const size_t n_hits = avx512_find_hits_4len(pref, dlen, ls, mss, hit_pos, stride);
                if (n_hits <= stride) {
                    for (size_t h = 0; h < n_hits; ++h) {
                        uint32_t packed = (uint32_t)hit_pos[h];
                        int32_t l = ls[packed >> 24];
                        size_t pos = (size_t)(packed & 0x00ffffffu);
                        avx512_record_hit(
                            pos, l, dlen, sc, pref, bad_pref, best_w, best_l, &any_hit, &bad_ready,
                            &hit_min_k, &hit_max_k, neg_ln_p + (size_t)l * (size_t)score_stride,
                            score_stride, log_f_q16, corr_lut, r_thresh,
                            use_bad && l >= low_win, low_win, min_wsum);
                    }
                } else {
                    for (int j = 0; j < 4; ++j) {
                        int32_t l = ls[j];
                        const size_t limit = dlen - (size_t)l + 1;
                        const size_t nh = avx512_find_hits_for_len(pref, limit, (size_t)l, mss[j], hit_pos);
                        const int32_t *nlp_row = neg_ln_p + (size_t)l * (size_t)score_stride;
                        const int32_t check_bad_l = (use_bad && l >= low_win);
                        for (size_t h = 0; h < nh; ++h) {
                            avx512_record_hit(
                                (size_t)hit_pos[h], l, dlen, sc, pref, bad_pref, best_w, best_l, &any_hit, &bad_ready,
                                &hit_min_k, &hit_max_k, nlp_row, score_stride, log_f_q16, corr_lut, r_thresh,
                                check_bad_l, low_win, min_wsum);
                        }
                    }
                }
            }

            for (; ai < n_active; ++ai) {
                int32_t l = active_l[ai];
                int32_t min_s = min_score_len[l];
                const size_t limit = dlen - (size_t)l + 1;
                const size_t n_hits = avx512_find_hits_for_len(pref, limit, (size_t)l, min_s, hit_pos);
                if (n_hits == 0) continue;
                const int32_t *nlp_row = neg_ln_p + (size_t)l * (size_t)score_stride;
                const int32_t check_bad_l = (use_bad && l >= low_win);
                for (size_t h = 0; h < n_hits; ++h) {
                    avx512_record_hit(
                        (size_t)hit_pos[h], l, dlen, sc, pref, bad_pref, best_w, best_l, &any_hit, &bad_ready,
                        &hit_min_k, &hit_max_k, nlp_row, score_stride, log_f_q16, corr_lut, r_thresh,
                        check_bad_l, low_win, min_wsum);
                }
            }
        }

        if (!any_hit) continue;

        int32_t prev_end = -1;
        int32_t prev_w = -1;
        for (size_t k = hit_min_k; k <= hit_max_k; ++k) {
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
