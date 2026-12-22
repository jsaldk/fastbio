#include "bt2_simd.h"
#include <immintrin.h>
#include <string.h>

int32_t bt2_ungapped_score_avx2(
    const uint8_t *read, const uint8_t *qual_pen, const uint8_t *ref,
    int32_t len, int32_t ma, int32_t np, int32_t min_score,
    int32_t *out_mm, int32_t *out_n
) {
    int32_t score = 0;
    int32_t mm = 0;
    int32_t nc = 0;
    int32_t i = 0;
    const __m256i v3 = _mm256_set1_epi8(3);

    for (; i + 32 <= len; i += 32) {
        __m256i vr = _mm256_loadu_si256((const __m256i *)(read + i));
        __m256i vf = _mm256_loadu_si256((const __m256i *)(ref + i));
        __m256i vor = _mm256_or_si256(vr, vf);
        /* (rb | fb) >= 4 iff unsigned > 3; since values <= 5, signed cmpgt(vor, 3) is exact. */
        uint32_t nmask = (uint32_t)_mm256_movemask_epi8(_mm256_cmpgt_epi8(vor, v3));
        uint32_t eqmask = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(vr, vf));
        uint32_t diffmask = (~eqmask) & (~nmask);

        if ((nmask | diffmask) == 0) {
            score += 32 * ma;
            continue;
        }
        int32_t matches = 32 - __builtin_popcount(nmask | diffmask);
        score += matches * ma;

        if (nmask) {
            int32_t ncnt = __builtin_popcount(nmask);
            nc += ncnt;
            score -= ncnt * np;
        }
        while (diffmask) {
            int bit = __builtin_ctz(diffmask);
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

int32_t bt2_find_16mer_window_avx2(
    const uint8_t *haystack, int32_t hay_len, const uint8_t *needle16,
    int32_t *out_pos, int32_t max_hits
) {
    if (hay_len < 16 || max_hits <= 0) return 0;
    int32_t hits = 0;
    int32_t limit = hay_len - 16;
    __m256i vb0  = _mm256_set1_epi8((char)needle16[0]);
    __m256i vb7  = _mm256_set1_epi8((char)needle16[7]);
    __m256i vb15 = _mm256_set1_epi8((char)needle16[15]);
    __m128i vneedle = _mm_loadu_si128((const __m128i *)needle16);

    int32_t i = 0;
    for (; i + 31 <= limit; i += 32) {
        __m256i h0  = _mm256_loadu_si256((const __m256i *)(haystack + i));
        __m256i h7  = _mm256_loadu_si256((const __m256i *)(haystack + i + 7));
        __m256i h15 = _mm256_loadu_si256((const __m256i *)(haystack + i + 15));
        __m256i m = _mm256_and_si256(
            _mm256_cmpeq_epi8(h0, vb0),
            _mm256_and_si256(_mm256_cmpeq_epi8(h7, vb7), _mm256_cmpeq_epi8(h15, vb15)));
        uint32_t mask = (uint32_t)_mm256_movemask_epi8(m);
        while (mask) {
            int bit = __builtin_ctz(mask);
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

/* Shift 32 i16 lanes (lo = lanes 0..15, hi = lanes 16..31) right by 1 lane:
 * dst[d] = src[d+1] for d < 31, dst[31] = fill.
 */
static inline void shift_right_1_i16x32(
    __m256i lo, __m256i hi, int16_t fill, __m256i *out_lo, __m256i *out_hi
) {
    /* Extract lane 0 of hi into lane 15 of lo, and lane 8 of each 256-bit reg across 128-bit lanes. */
    __m256i lo_cross = _mm256_permute2x128_si256(lo, hi, 0x21); /* [lo_hi128, hi_lo128] */
    *out_lo = _mm256_alignr_epi8(lo_cross, lo, 2);

    __m256i vfill = _mm256_set1_epi16(fill);
    __m256i hi_cross = _mm256_permute2x128_si256(hi, vfill, 0x21); /* [hi_hi128, fill] */
    *out_hi = _mm256_alignr_epi8(hi_cross, hi, 2);
}

/* Shift 32 i16 lanes left by 1 lane:
 * dst[0] = fill, dst[d] = src[d-1] for d >= 1.
 */
static inline void shift_left_1_i16x32(
    __m256i lo, __m256i hi, int16_t fill, __m256i *out_lo, __m256i *out_hi
) {
    __m256i vfill = _mm256_set1_epi16(fill);
    __m256i lo_prev = _mm256_permute2x128_si256(vfill, lo, 0x21); /* [fill, lo_lo128] */
    *out_lo = _mm256_alignr_epi8(lo, lo_prev, 14);

    __m256i hi_prev = _mm256_permute2x128_si256(lo, hi, 0x21); /* [lo_hi128, hi_lo128] */
    *out_hi = _mm256_alignr_epi8(hi, hi_prev, 14);
}

bt2_dp_result_t bt2_banded_dp32_avx2(
    const uint8_t *read, const uint8_t *qual_pen, int32_t read_len,
    const uint8_t *ref_win, int32_t ref_win_len, int32_t band_w,
    int32_t valid_d_lo, int32_t valid_d_hi,
    int32_t ma, int32_t np, int32_t rdg_open, int32_t rdg_ext,
    int32_t rfg_open, int32_t rfg_ext, int32_t gbar, int32_t is_local,
    uint8_t *tb
) {
    int16_t init_H[32];
    int16_t init_E[32];
    int16_t band_mask_arr[32];
    for (int d = 0; d < 32; ++d) {
        if (is_local) {
            init_H[d] = (d < band_w) ? 0 : BT2_NEG_INF;
        } else {
            init_H[d] = (d >= valid_d_lo && d <= valid_d_hi && d < band_w) ? 0 : BT2_NEG_INF;
        }
        init_E[d] = BT2_NEG_INF;
        band_mask_arr[d] = (d < band_w) ? (int16_t)-1 : 0;
    }

    __m256i H_lo = _mm256_loadu_si256((const __m256i *)init_H);
    __m256i H_hi = _mm256_loadu_si256((const __m256i *)(init_H + 16));
    __m256i E_lo = _mm256_loadu_si256((const __m256i *)init_E);
    __m256i E_hi = _mm256_loadu_si256((const __m256i *)(init_E + 16));

    const __m256i v_band_lo = _mm256_loadu_si256((const __m256i *)band_mask_arr);
    const __m256i v_band_hi = _mm256_loadu_si256((const __m256i *)(band_mask_arr + 16));
    const __m256i v_ninf = _mm256_set1_epi16(BT2_NEG_INF);
    const __m256i v_zero = _mm256_setzero_si256();
    const __m256i v_rdg_oe  = _mm256_set1_epi16((int16_t)(rdg_open + rdg_ext));
    const __m256i v_rdg_ext = _mm256_set1_epi16((int16_t)rdg_ext);
    const __m256i v_rfg_oe  = _mm256_set1_epi16((int16_t)(rfg_open + rfg_ext));
    const __m256i v_rfg_ext = _mm256_set1_epi16((int16_t)rfg_ext);
    const __m256i v_ma = _mm256_set1_epi16((int16_t)ma);
    const __m256i v_np = _mm256_set1_epi16(-(int16_t)np);
    const __m256i v_4_16 = _mm256_set1_epi16(4);
    const __m256i v_5_16 = _mm256_set1_epi16(5);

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

        __m128i r_lo8 = _mm_loadu_si128((const __m128i *)rp);
        __m128i r_hi8 = _mm_loadu_si128((const __m128i *)(rp + 16));
        __m256i ref_lo = _mm256_cvtepu8_epi16(r_lo8);
        __m256i ref_hi = _mm256_cvtepu8_epi16(r_hi8);

        /* Mask of valid reference cells (fb < 5 AND d < band_w) */
        __m256i valid_lo = _mm256_and_si256(v_band_lo, _mm256_cmpgt_epi16(v_5_16, ref_lo));
        __m256i valid_hi = _mm256_and_si256(v_band_hi, _mm256_cmpgt_epi16(v_5_16, ref_hi));

        uint8_t rb = read[i];
        __m256i sub_lo, sub_hi;
        if (rb >= 4) {
            sub_lo = v_np;
            sub_hi = v_np;
        } else {
            __m256i v_rb = _mm256_set1_epi16((int16_t)rb);
            __m256i v_mpen = _mm256_set1_epi16(-(int16_t)qual_pen[i]);
            __m256i eq_lo = _mm256_cmpeq_epi16(ref_lo, v_rb);
            __m256i eq_hi = _mm256_cmpeq_epi16(ref_hi, v_rb);
            __m256i n_lo  = _mm256_cmpeq_epi16(ref_lo, v_4_16);
            __m256i n_hi  = _mm256_cmpeq_epi16(ref_hi, v_4_16);
            sub_lo = _mm256_blendv_epi8(v_mpen, v_ma, eq_lo);
            sub_hi = _mm256_blendv_epi8(v_mpen, v_ma, eq_hi);
            sub_lo = _mm256_blendv_epi8(sub_lo, v_np, n_lo);
            sub_hi = _mm256_blendv_epi8(sub_hi, v_np, n_hi);
        }

        /* M = H + sub (masked with valid and clamped above BT2_NEG_INF) */
        __m256i M_lo = _mm256_adds_epi16(H_lo, sub_lo);
        __m256i M_hi = _mm256_adds_epi16(H_hi, sub_hi);
        M_lo = _mm256_blendv_epi8(v_ninf, _mm256_max_epi16(M_lo, v_ninf), valid_lo);
        M_hi = _mm256_blendv_epi8(v_ninf, _mm256_max_epi16(M_hi, v_ninf), valid_hi);
        /* Also if H was <= BT2_NEG_INF, keep M = BT2_NEG_INF */
        M_lo = _mm256_blendv_epi8(v_ninf, M_lo, _mm256_cmpgt_epi16(H_lo, v_ninf));
        M_hi = _mm256_blendv_epi8(v_ninf, M_hi, _mm256_cmpgt_epi16(H_hi, v_ninf));

        int allow_gaps = (i >= gbar && i < read_len - gbar) ? 1 : 0;
        __m256i E_next_lo = v_ninf;
        __m256i E_next_hi = v_ninf;
        __m256i e_from_ext_lo = v_zero;
        __m256i e_from_ext_hi = v_zero;

        if (allow_gaps) {
            __m256i H_sr_lo, H_sr_hi, E_sr_lo, E_sr_hi;
            shift_right_1_i16x32(H_lo, H_hi, BT2_NEG_INF, &H_sr_lo, &H_sr_hi);
            shift_right_1_i16x32(E_lo, E_hi, BT2_NEG_INF, &E_sr_lo, &E_sr_hi);

            __m256i eo_lo = _mm256_max_epi16(_mm256_subs_epi16(H_sr_lo, v_rfg_oe), v_ninf);
            __m256i eo_hi = _mm256_max_epi16(_mm256_subs_epi16(H_sr_hi, v_rfg_oe), v_ninf);
            __m256i ee_lo = _mm256_max_epi16(_mm256_subs_epi16(E_sr_lo, v_rfg_ext), v_ninf);
            __m256i ee_hi = _mm256_max_epi16(_mm256_subs_epi16(E_sr_hi, v_rfg_ext), v_ninf);

            /* Match scalar tie-break: if (e_ext >= e_open) choose e_ext */
            e_from_ext_lo = _mm256_xor_si256(_mm256_cmpgt_epi16(eo_lo, ee_lo), _mm256_set1_epi16(-1));
            e_from_ext_hi = _mm256_xor_si256(_mm256_cmpgt_epi16(eo_hi, ee_hi), _mm256_set1_epi16(-1));

            E_next_lo = _mm256_blendv_epi8(v_ninf, _mm256_max_epi16(eo_lo, ee_lo), valid_lo);
            E_next_hi = _mm256_blendv_epi8(v_ninf, _mm256_max_epi16(eo_hi, ee_hi), valid_hi);
        }

        __m256i H_next_lo = _mm256_max_epi16(M_lo, E_next_lo);
        __m256i H_next_hi = _mm256_max_epi16(M_hi, E_next_hi);
        if (is_local) {
            H_next_lo = _mm256_blendv_epi8(v_ninf, _mm256_max_epi16(H_next_lo, v_zero), v_band_lo);
            H_next_hi = _mm256_blendv_epi8(v_ninf, _mm256_max_epi16(H_next_hi, v_zero), v_band_hi);
        }

        /* Write initial traceback if requested */
        uint8_t *tb_row = tb ? (tb + (size_t)i * BT2_BAND_LANES) : NULL;
        if (tb_row) {
            /* Compute exact 8-bit tb per lane matching scalar */
            int16_t m_arr[32], e_arr[32], eext_arr[32];
            _mm256_storeu_si256((__m256i *)m_arr, M_lo);
            _mm256_storeu_si256((__m256i *)(m_arr + 16), M_hi);
            _mm256_storeu_si256((__m256i *)e_arr, E_next_lo);
            _mm256_storeu_si256((__m256i *)(e_arr + 16), E_next_hi);
            _mm256_storeu_si256((__m256i *)eext_arr, e_from_ext_lo);
            _mm256_storeu_si256((__m256i *)(eext_arr + 16), e_from_ext_hi);
            for (int d = 0; d < band_w; ++d) {
                uint8_t bits = (allow_gaps && (d + 1 < band_w) && rp[d] < 5 && eext_arr[d]) ? BT2_TB_E_EXT : 0;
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

        /* Lazy-F horizontal recurrence (exact Farrar condition: continue while any F > H_next - rdg_open) */
        if (allow_gaps) {
            const __m256i v_rdg_open = _mm256_set1_epi16((int16_t)rdg_open);
            __m256i F_lo, F_hi;
            shift_left_1_i16x32(H_next_lo, H_next_hi, BT2_NEG_INF, &F_lo, &F_hi);
            F_lo = _mm256_blendv_epi8(v_ninf, _mm256_max_epi16(_mm256_subs_epi16(F_lo, v_rdg_oe), v_ninf), valid_lo);
            F_hi = _mm256_blendv_epi8(v_ninf, _mm256_max_epi16(_mm256_subs_epi16(F_hi, v_rdg_oe), v_ninf), valid_hi);

            __m256i thr_lo = _mm256_max_epi16(_mm256_subs_epi16(H_next_lo, v_rdg_open), v_ninf);
            __m256i thr_hi = _mm256_max_epi16(_mm256_subs_epi16(H_next_hi, v_rdg_open), v_ninf);
            __m256i gt_lo = _mm256_cmpgt_epi16(F_lo, thr_lo);
            __m256i gt_hi = _mm256_cmpgt_epi16(F_hi, thr_hi);
            if (_mm256_movemask_epi8(_mm256_or_si256(gt_lo, gt_hi)) != 0 || tb_row != NULL) {
                if (tb_row == NULL) {
                    /* Score-only lazy-F loop in registers */
                    do {
                        H_next_lo = _mm256_max_epi16(H_next_lo, F_lo);
                        H_next_hi = _mm256_max_epi16(H_next_hi, F_hi);
                        __m256i F_sl_lo, F_sl_hi;
                        shift_left_1_i16x32(F_lo, F_hi, BT2_NEG_INF, &F_sl_lo, &F_sl_hi);
                        F_lo = _mm256_blendv_epi8(v_ninf, _mm256_max_epi16(_mm256_subs_epi16(F_sl_lo, v_rdg_ext), v_ninf), valid_lo);
                        F_hi = _mm256_blendv_epi8(v_ninf, _mm256_max_epi16(_mm256_subs_epi16(F_sl_hi, v_rdg_ext), v_ninf), valid_hi);
                        thr_lo = _mm256_max_epi16(_mm256_subs_epi16(H_next_lo, v_rdg_open), v_ninf);
                        thr_hi = _mm256_max_epi16(_mm256_subs_epi16(H_next_hi, v_rdg_open), v_ninf);
                        gt_lo = _mm256_cmpgt_epi16(F_lo, thr_lo);
                        gt_hi = _mm256_cmpgt_epi16(F_hi, thr_hi);
                    } while (_mm256_movemask_epi8(_mm256_or_si256(gt_lo, gt_hi)) != 0);
                } else {
                    /* Exact traceback F pass */
                    int16_t h_arr[32];
                    _mm256_storeu_si256((__m256i *)h_arr, H_next_lo);
                    _mm256_storeu_si256((__m256i *)(h_arr + 16), H_next_hi);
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
                    H_next_lo = _mm256_loadu_si256((const __m256i *)h_arr);
                    H_next_hi = _mm256_loadu_si256((const __m256i *)(h_arr + 16));
                }
            }
        }

        H_lo = H_next_lo;
        H_hi = H_next_hi;
        E_lo = E_next_lo;
        E_hi = E_next_hi;

        if (is_local) {
            __m256i v_best = _mm256_set1_epi16((int16_t)best_score);
            __m256i cmp_lo = _mm256_and_si256(v_band_lo, _mm256_cmpgt_epi16(H_lo, v_best));
            __m256i cmp_hi = _mm256_and_si256(v_band_hi, _mm256_cmpgt_epi16(H_hi, v_best));
            if (_mm256_movemask_epi8(_mm256_or_si256(cmp_lo, cmp_hi)) != 0) {
                int16_t h_arr[32];
                _mm256_storeu_si256((__m256i *)h_arr, H_lo);
                _mm256_storeu_si256((__m256i *)(h_arr + 16), H_hi);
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
        _mm256_storeu_si256((__m256i *)h_arr, H_lo);
        _mm256_storeu_si256((__m256i *)(h_arr + 16), H_hi);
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
