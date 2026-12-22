#include "bt2_simd.h"
#include <immintrin.h>
#include <string.h>

int32_t bt2_ungapped_score_avx512(
    const uint8_t *read, const uint8_t *qual_pen, const uint8_t *ref,
    int32_t len, int32_t ma, int32_t np, int32_t min_score,
    int32_t *out_mm, int32_t *out_n
) {
    int32_t score = 0;
    int32_t mm = 0;
    int32_t nc = 0;
    int32_t i = 0;
    const __m512i v3 = _mm512_set1_epi8(3);

    for (; i + 64 <= len; i += 64) {
        __m512i vr = _mm512_loadu_si512((const void *)(read + i));
        __m512i vf = _mm512_loadu_si512((const void *)(ref + i));
        __m512i vor = _mm512_or_si512(vr, vf);
        uint64_t nmask = (uint64_t)_mm512_cmpgt_epu8_mask(vor, v3);
        uint64_t neqmask = (uint64_t)_mm512_cmpneq_epu8_mask(vr, vf);
        uint64_t diffmask = neqmask & (~nmask);

        if ((nmask | diffmask) == 0) {
            score += 64 * ma;
            continue;
        }
        int32_t matches = 64 - __builtin_popcountll(nmask | diffmask);
        score += matches * ma;

        if (nmask) {
            int32_t ncnt = __builtin_popcountll(nmask);
            nc += ncnt;
            score -= ncnt * np;
        }
        while (diffmask) {
            int bit = __builtin_ctzll(diffmask);
            diffmask &= diffmask - 1;
            score -= (int32_t)qual_pen[i + bit];
            mm += 1;
        }
        if (ma == 0 && score < min_score) {
            if (out_mm) *out_mm = mm;
            if (out_n)  *out_n  = nc;
            return score;
        }
    }

    for (; i < len; ++i) {
        uint8_t rb = read[i];
        uint8_t fb = ref[i];
        if ((rb | fb) >= 4) {
            score -= np;
            nc += 1;
        } else if (rb == fb) {
            score += ma;
        } else {
            score -= (int32_t)qual_pen[i];
            mm += 1;
        }
        if (ma == 0 && score < min_score) {
            if (out_mm) *out_mm = mm;
            if (out_n)  *out_n  = nc;
            return score;
        }
    }

    if (out_mm) *out_mm = mm;
    if (out_n)  *out_n  = nc;
    return score;
}

int32_t bt2_find_16mer_window_avx512(
    const uint8_t *haystack, int32_t hay_len, const uint8_t *needle16,
    int32_t *out_pos, int32_t max_hits
) {
    if (hay_len < 16 || max_hits <= 0) return 0;
    int32_t hits = 0;
    int32_t limit = hay_len - 16;
    __m512i vb0  = _mm512_set1_epi8((char)needle16[0]);
    __m512i vb7  = _mm512_set1_epi8((char)needle16[7]);
    __m512i vb15 = _mm512_set1_epi8((char)needle16[15]);
    __m128i vneedle = _mm_loadu_si128((const __m128i *)needle16);

    int32_t i = 0;
    for (; i + 63 <= limit; i += 64) {
        __m512i h0  = _mm512_loadu_si512((const void *)(haystack + i));
        __m512i h7  = _mm512_loadu_si512((const void *)(haystack + i + 7));
        __m512i h15 = _mm512_loadu_si512((const void *)(haystack + i + 15));
        uint64_t mask = (uint64_t)_mm512_cmpeq_epi8_mask(h0, vb0)
                      & (uint64_t)_mm512_cmpeq_epi8_mask(h7, vb7)
                      & (uint64_t)_mm512_cmpeq_epi8_mask(h15, vb15);
        while (mask) {
            int bit = __builtin_ctzll(mask);
            mask &= mask - 1;
            int32_t pos = i + bit;
            __m128i cand = _mm_loadu_si128((const __m128i *)(haystack + pos));
            if (_mm_movemask_epi8(_mm_cmpeq_epi8(cand, vneedle)) == 0xFFFF) {
                out_pos[hits++] = pos;
                if (hits >= max_hits) return hits;
            }
        }
    }
    for (; i <= limit; ++i) {
        if (haystack[i] == needle16[0] && haystack[i + 15] == needle16[15]) {
            __m128i cand = _mm_loadu_si128((const __m128i *)(haystack + i));
            if (_mm_movemask_epi8(_mm_cmpeq_epi8(cand, vneedle)) == 0xFFFF) {
                out_pos[hits++] = i;
                if (hits >= max_hits) return hits;
            }
        }
    }
    return hits;
}

/* All 32 i16 diagonals fit in ONE single __m512i register! */
bt2_dp_result_t bt2_banded_dp32_avx512(
    const uint8_t *read, const uint8_t *qual_pen, int32_t read_len,
    const uint8_t *ref_win, int32_t ref_win_len, int32_t band_w,
    int32_t valid_d_lo, int32_t valid_d_hi,
    int32_t ma, int32_t np, int32_t rdg_open, int32_t rdg_ext,
    int32_t rfg_open, int32_t rfg_ext, int32_t gbar, int32_t is_local,
    uint8_t *tb
) {
    int16_t init_H[32];
    for (int d = 0; d < 32; ++d) {
        if (is_local) {
            init_H[d] = (d < band_w) ? 0 : BT2_NEG_INF;
        } else {
            init_H[d] = (d >= valid_d_lo && d <= valid_d_hi && d < band_w) ? 0 : BT2_NEG_INF;
        }
    }
    __mmask32 band_mask = (band_w >= 32) ? 0xFFFFFFFFu : ((1u << band_w) - 1u);
    __m512i H = _mm512_loadu_si512((const void *)init_H);
    __m512i E = _mm512_set1_epi16(BT2_NEG_INF);

    const __m512i v_ninf    = _mm512_set1_epi16(BT2_NEG_INF);
    const __m512i v_zero    = _mm512_setzero_si512();
    const __m512i v_rdg_oe  = _mm512_set1_epi16((int16_t)(rdg_open + rdg_ext));
    const __m512i v_rdg_ext = _mm512_set1_epi16((int16_t)rdg_ext);
    const __m512i v_rfg_oe  = _mm512_set1_epi16((int16_t)(rfg_open + rfg_ext));
    const __m512i v_rfg_ext = _mm512_set1_epi16((int16_t)rfg_ext);
    const __m512i v_ma      = _mm512_set1_epi16((int16_t)ma);
    const __m512i v_np      = _mm512_set1_epi16(-(int16_t)np);
    const __m512i v_4       = _mm512_set1_epi16(4);
    const __m512i v_5       = _mm512_set1_epi16(5);

    /* Permutation indices for shift-right-1 (d+1) and shift-left-1 (d-1) across 32 i16 lanes */
    int16_t idx_sr[32], idx_sl[32];
    for (int d = 0; d < 32; ++d) {
        idx_sr[d] = (int16_t)((d < 31) ? (d + 1) : 32); /* 32 picks lane 0 of 2nd source (v_ninf) */
        idx_sl[d] = (int16_t)((d > 0)  ? (d - 1) : 32);
    }
    const __m512i v_idx_sr = _mm512_loadu_si512((const void *)idx_sr);
    const __m512i v_idx_sl = _mm512_loadu_si512((const void *)idx_sl);

    int32_t best_score = is_local ? 0 : (int32_t)BT2_NEG_INF;
    int32_t best_row = -1;
    int32_t best_diag = -1;
    uint8_t ref_pad[32];

    for (int32_t i = 0; i < read_len; ++i) {
        const uint8_t *rp;
        if (i + 32 <= ref_win_len) {
            rp = ref_win + i;
        } else {
            int32_t avail = ref_win_len - i;
            if (avail > 0) memcpy(ref_pad, ref_win + i, (size_t)avail);
            if (avail < 32) memset(ref_pad + (avail > 0 ? avail : 0), 5, (size_t)(32 - (avail > 0 ? avail : 0)));
            rp = ref_pad;
        }

        __m256i r8 = _mm256_loadu_si256((const __m256i *)rp);
        __m512i ref16 = _mm512_cvtepu8_epi16(r8);
        __mmask32 valid = band_mask & _mm512_cmplt_epi16_mask(ref16, v_5);

        uint8_t rb = read[i];
        __m512i sub;
        if (rb >= 4) {
            sub = v_np;
        } else {
            __m512i v_rb   = _mm512_set1_epi16((int16_t)rb);
            __m512i v_mpen = _mm512_set1_epi16(-(int16_t)qual_pen[i]);
            __mmask32 eq_m = _mm512_cmpeq_epi16_mask(ref16, v_rb);
            __mmask32 n_m  = _mm512_cmpeq_epi16_mask(ref16, v_4);
            sub = _mm512_mask_blend_epi16(eq_m, v_mpen, v_ma);
            sub = _mm512_mask_blend_epi16(n_m, sub, v_np);
        }

        __mmask32 h_ok = valid & _mm512_cmpgt_epi16_mask(H, v_ninf);
        __m512i M = _mm512_mask_blend_epi16(h_ok, v_ninf, _mm512_max_epi16(_mm512_adds_epi16(H, sub), v_ninf));

        int allow_gaps = (i >= gbar && i < read_len - gbar) ? 1 : 0;
        __m512i E_next = v_ninf;
        __mmask32 e_ext_m = 0;

        if (allow_gaps) {
            __m512i H_sr = _mm512_permutex2var_epi16(H, v_idx_sr, v_ninf);
            __m512i E_sr = _mm512_permutex2var_epi16(E, v_idx_sr, v_ninf);
            __m512i eo = _mm512_max_epi16(_mm512_subs_epi16(H_sr, v_rfg_oe), v_ninf);
            __m512i ee = _mm512_max_epi16(_mm512_subs_epi16(E_sr, v_rfg_ext), v_ninf);
            e_ext_m = _mm512_cmpge_epi16_mask(ee, eo);
            E_next = _mm512_mask_blend_epi16(valid, v_ninf, _mm512_max_epi16(eo, ee));
        }

        __m512i H_next = _mm512_max_epi16(M, E_next);
        if (is_local) {
            H_next = _mm512_mask_blend_epi16(band_mask, v_ninf, _mm512_max_epi16(H_next, v_zero));
        }

        uint8_t *tb_row = tb ? (tb + (size_t)i * BT2_BAND_LANES) : NULL;
        if (tb_row) {
            int16_t m_arr[32], e_arr[32];
            _mm512_storeu_si512((void *)m_arr, M);
            _mm512_storeu_si512((void *)e_arr, E_next);
            for (int d = 0; d < band_w; ++d) {
                uint8_t bits = (allow_gaps && (d + 1 < band_w) && rp[d] < 5 && ((e_ext_m >> d) & 1u)) ? BT2_TB_E_EXT : 0;
                int16_t h = m_arr[d];
                uint8_t src = BT2_TB_DIAG;
                if (e_arr[d] > h) {
                    h = e_arr[d];
                    src = BT2_TB_E;
                }
                if (is_local && h <= 0) {
                    src = BT2_TB_STOP;
                }
                tb_row[d] = (uint8_t)(bits | src);
            }
        }

        if (allow_gaps) {
            const __m512i v_rdg_open = _mm512_set1_epi16((int16_t)rdg_open);
            __m512i F = _mm512_permutex2var_epi16(H_next, v_idx_sl, v_ninf);
            F = _mm512_mask_blend_epi16(valid, v_ninf, _mm512_max_epi16(_mm512_subs_epi16(F, v_rdg_oe), v_ninf));
            __m512i thr = _mm512_max_epi16(_mm512_subs_epi16(H_next, v_rdg_open), v_ninf);
            __mmask32 gt = _mm512_cmpgt_epi16_mask(F, thr);
            if (gt != 0 || tb_row != NULL) {
                if (tb_row == NULL) {
                    do {
                        H_next = _mm512_max_epi16(H_next, F);
                        __m512i F_sl = _mm512_permutex2var_epi16(F, v_idx_sl, v_ninf);
                        F = _mm512_mask_blend_epi16(valid, v_ninf, _mm512_max_epi16(_mm512_subs_epi16(F_sl, v_rdg_ext), v_ninf));
                        thr = _mm512_max_epi16(_mm512_subs_epi16(H_next, v_rdg_open), v_ninf);
                        gt = _mm512_cmpgt_epi16_mask(F, thr);
                    } while (gt != 0);
                } else {
                    int16_t h_arr[32];
                    _mm512_storeu_si512((void *)h_arr, H_next);
                    int16_t f_cur = BT2_NEG_INF;
                    int16_t rdg_oe_s = (int16_t)(rdg_open + rdg_ext);
                    int16_t rdg_ext_s = (int16_t)rdg_ext;
                    for (int d = 1; d < band_w; ++d) {
                        if (rp[d] >= 5) {
                            f_cur = BT2_NEG_INF;
                            continue;
                        }
                        int16_t f_open = (h_arr[d - 1] <= BT2_NEG_INF) ? BT2_NEG_INF : (int16_t)(h_arr[d - 1] - rdg_oe_s);
                        int16_t f_ext  = (f_cur <= BT2_NEG_INF) ? BT2_NEG_INF : (int16_t)(f_cur - rdg_ext_s);
                        uint8_t f_ext_flag = 0;
                        if (f_ext >= f_open) {
                            f_cur = f_ext;
                            f_ext_flag = BT2_TB_F_EXT;
                        } else {
                            f_cur = f_open;
                        }
                        if (f_cur > h_arr[d]) {
                            h_arr[d] = f_cur;
                            tb_row[d] = (uint8_t)((tb_row[d] & (uint8_t)~(0x03 | BT2_TB_F_EXT)) | BT2_TB_F | f_ext_flag);
                        } else if (f_ext_flag) {
                            tb_row[d] |= BT2_TB_F_EXT;
                        }
                    }
                    H_next = _mm512_loadu_si512((const void *)h_arr);
                }
            }
        }

        H = H_next;
        E = E_next;

        if (is_local) {
            __m512i v_best = _mm512_set1_epi16((int16_t)best_score);
            if ((band_mask & _mm512_cmpgt_epi16_mask(H, v_best)) != 0) {
                int16_t h_arr[32];
                _mm512_storeu_si512((void *)h_arr, H);
                for (int d = 0; d < band_w; ++d) {
                    if (h_arr[d] > best_score) {
                        best_score = h_arr[d];
                        best_row = i;
                        best_diag = d;
                    }
                }
            }
        }
    }

    if (!is_local) {
        best_row = read_len - 1;
        int16_t h_arr[32];
        _mm512_storeu_si512((void *)h_arr, H);
        for (int d = 0; d < band_w; ++d) {
            if (h_arr[d] > best_score) {
                best_score = h_arr[d];
                best_diag = d;
            }
        }
    }

    bt2_dp_result_t res;
    res.score = best_score;
    res.end_row = best_row;
    res.end_diag = best_diag;
    return res;
}
