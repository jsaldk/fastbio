#include "bt2_simd.h"
#include <string.h>

int32_t bt2_ungapped_score_scalar(
    const uint8_t *read, const uint8_t *qual_pen, const uint8_t *ref,
    int32_t len, int32_t ma, int32_t np, int32_t min_score,
    int32_t *out_mm, int32_t *out_n
) {
    int32_t score = 0;
    int32_t mm = 0;
    int32_t nc = 0;
    for (int32_t i = 0; i < len; ++i) {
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

int32_t bt2_find_16mer_window_scalar(
    const uint8_t *haystack, int32_t hay_len, const uint8_t *needle16,
    int32_t *out_pos, int32_t max_hits
) {
    if (hay_len < 16 || max_hits <= 0) return 0;
    int32_t hits = 0;
    int32_t limit = hay_len - 16;
    uint8_t b0 = needle16[0];
    uint8_t b15 = needle16[15];
    for (int32_t i = 0; i <= limit; ++i) {
        if (haystack[i] == b0 && haystack[i + 15] == b15) {
            if (memcmp(haystack + i, needle16, 16) == 0) {
                out_pos[hits++] = i;
                if (hits >= max_hits) break;
            }
        }
    }
    return hits;
}

bt2_dp_result_t bt2_banded_dp32_scalar(
    const uint8_t *read, const uint8_t *qual_pen, int32_t read_len,
    const uint8_t *ref_win, int32_t ref_win_len, int32_t band_w,
    int32_t valid_d_lo, int32_t valid_d_hi,
    int32_t ma, int32_t np, int32_t rdg_open, int32_t rdg_ext,
    int32_t rfg_open, int32_t rfg_ext, int32_t gbar, int32_t is_local,
    uint8_t *tb
) {
    int16_t H[BT2_BAND_LANES];
    int16_t E[BT2_BAND_LANES];
    int16_t H_next[BT2_BAND_LANES];
    int16_t E_next[BT2_BAND_LANES];

    int16_t rdg_oe = (int16_t)(rdg_open + rdg_ext);
    int16_t rfg_oe = (int16_t)(rfg_open + rfg_ext);

    for (int d = 0; d < BT2_BAND_LANES; ++d) {
        if (is_local) {
            H[d] = 0;
            E[d] = BT2_NEG_INF;
        } else {
            H[d] = (d >= valid_d_lo && d <= valid_d_hi && d < band_w) ? 0 : BT2_NEG_INF;
            E[d] = BT2_NEG_INF;
        }
    }

    int32_t best_score = is_local ? 0 : (int32_t)BT2_NEG_INF;
    int32_t best_row = -1;
    int32_t best_diag = -1;

    for (int32_t i = 0; i < read_len; ++i) {
        uint8_t rb = read[i];
        int16_t mpen = -(int16_t)qual_pen[i];
        int allow_gaps = (i >= gbar && i < read_len - gbar) ? 1 : 0;
        uint8_t *tb_row = tb ? (tb + (size_t)i * BT2_BAND_LANES) : NULL;

        /* Step 1: diagonal M + vertical E (ref gap / read insertion) */
        for (int d = 0; d < band_w; ++d) {
            int32_t rpos = i + d;
            uint8_t fb = (rpos >= 0 && rpos < ref_win_len) ? ref_win[rpos] : 5;
            int16_t sub;
            if (fb >= 5) {
                sub = BT2_NEG_INF;
            } else if ((rb | fb) >= 4) {
                sub = -(int16_t)np;
            } else if (rb == fb) {
                sub = (int16_t)ma;
            } else {
                sub = mpen;
            }

            int16_t m_val = BT2_NEG_INF;
            if (fb < 5 && H[d] > BT2_NEG_INF) {
                int32_t tmp = (int32_t)H[d] + (int32_t)sub;
                m_val = (tmp < BT2_NEG_INF) ? BT2_NEG_INF : (int16_t)tmp;
            }

            int16_t e_val = BT2_NEG_INF;
            uint8_t tb_bits = 0;
            if (allow_gaps && (d + 1 < band_w) && fb < 5) {
                int32_t eo_tmp = (H[d + 1] <= BT2_NEG_INF) ? BT2_NEG_INF : ((int32_t)H[d + 1] - rfg_oe);
                int32_t ee_tmp = (E[d + 1] <= BT2_NEG_INF) ? BT2_NEG_INF : ((int32_t)E[d + 1] - rfg_ext);
                int16_t e_open = (eo_tmp < BT2_NEG_INF) ? BT2_NEG_INF : (int16_t)eo_tmp;
                int16_t e_ext  = (ee_tmp < BT2_NEG_INF) ? BT2_NEG_INF : (int16_t)ee_tmp;
                if (e_ext >= e_open) {
                    e_val = e_ext;
                    tb_bits |= BT2_TB_E_EXT;
                } else {
                    e_val = e_open;
                }
            }
            E_next[d] = e_val;

            int16_t h_val = m_val;
            uint8_t h_src = BT2_TB_DIAG;
            if (e_val > h_val) {
                h_val = e_val;
                h_src = BT2_TB_E;
            }
            if (is_local && h_val <= 0) {
                h_val = 0;
                h_src = BT2_TB_STOP;
            }
            H_next[d] = h_val;
            if (tb_row) tb_row[d] = (uint8_t)(tb_bits | h_src);
        }

        /* Step 2: horizontal F (read gap / ref deletion) */
        if (allow_gaps) {
            int16_t f_cur = BT2_NEG_INF;
            for (int d = 1; d < band_w; ++d) {
                int32_t rpos = i + d;
                if (rpos < 0 || rpos >= ref_win_len || ref_win[rpos] >= 5) {
                    f_cur = BT2_NEG_INF;
                    continue;
                }
                int16_t f_open = (H_next[d - 1] <= BT2_NEG_INF) ? BT2_NEG_INF : (int16_t)(H_next[d - 1] - rdg_oe);
                int16_t f_ext  = (f_cur <= BT2_NEG_INF) ? BT2_NEG_INF : (int16_t)(f_cur - rdg_ext);
                uint8_t f_from_ext = 0;
                if (f_ext >= f_open) {
                    f_cur = f_ext;
                    f_from_ext = BT2_TB_F_EXT;
                } else {
                    f_cur = f_open;
                }
                if (f_cur > H_next[d]) {
                    H_next[d] = f_cur;
                    if (tb_row) {
                        tb_row[d] = (uint8_t)((tb_row[d] & (uint8_t)~(0x03 | BT2_TB_F_EXT)) | BT2_TB_F | f_from_ext);
                    }
                } else if (tb_row && f_from_ext) {
                    tb_row[d] |= BT2_TB_F_EXT;
                }
            }
        }

        for (int d = 0; d < band_w; ++d) {
            H[d] = H_next[d];
            E[d] = E_next[d];
            if (is_local && H[d] > best_score) {
                best_score = H[d];
                best_row = i;
                best_diag = d;
            }
        }
    }

    if (!is_local) {
        best_row = read_len - 1;
        for (int d = 0; d < band_w; ++d) {
            if (H[d] > best_score) {
                best_score = H[d];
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
