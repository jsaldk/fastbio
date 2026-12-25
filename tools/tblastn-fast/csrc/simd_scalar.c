#include "simd_kernels.h"
#include <string.h>

#define AA_X_CODE 20
#define NEG_INF   (-1000000000)

static const uint8_t A10_LUT[32] = {
    0, 7, 7, 2, 1, 7, 2, 4, 5, 6, 6, 7, 6, 3, 8, 9,
    9, 3, 3, 6, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10
};

void tblastn_scalar_translate_frame(
    const uint8_t *nt,
    uint32_t       nt_len,
    int8_t         frame,
    const uint8_t *gcode_64,
    uint8_t       *out_aa
) {
    uint32_t phase = (uint32_t)(frame > 0 ? frame - 1 : (-frame) - 1);
    if (nt_len < phase + 3) return;
    uint32_t n_codons = (nt_len - phase) / 3;
    if (frame > 0) {
        const uint8_t *p = nt + phase;
        for (uint32_t i = 0; i < n_codons; ++i, p += 3) {
            uint8_t b0 = p[0], b1 = p[1], b2 = p[2];
            out_aa[i] = ((b0 | b1 | b2) < 4)
                ? gcode_64[(b0 << 4) | (b1 << 2) | b2]
                : AA_X_CODE;
        }
    } else {
        const uint8_t *p = nt + (nt_len - 1 - phase);
        for (uint32_t i = 0; i < n_codons; ++i, p -= 3) {
            uint8_t b0 = p[0], b1 = p[-1], b2 = p[-2];
            if ((b0 | b1 | b2) < 4) {
                uint32_t idx = ((uint32_t)(3 - b0) << 4) |
                               ((uint32_t)(3 - b1) << 2) |
                               (uint32_t)(3 - b2);
                out_aa[i] = gcode_64[idx];
            } else {
                out_aa[i] = AA_X_CODE;
            }
        }
    }
}

void tblastn_scalar_convert_a10(const uint8_t *src_aa, uint32_t len, uint8_t *dst_a10) {
    for (uint32_t i = 0; i < len; ++i) {
        uint8_t b = src_aa[i];
        dst_a10[i] = (b < 26) ? A10_LUT[b] : TBLASTN_A10_INVAL;
    }
}

static inline void pack_matrix_32(const int8_t * restrict matrix_26x26, int8_t m32[TBLASTN_ALPHA_SIZE * 32]) {
    for (int r = 0; r < TBLASTN_ALPHA_SIZE; ++r) {
        memcpy(m32 + (r << 5), matrix_26x26 + r * TBLASTN_ALPHA_SIZE, TBLASTN_ALPHA_SIZE);
    }
}

static inline void ungapped_extend_spaced(
    const uint8_t * restrict q_concat,
    uint32_t                 q_pos,
    const uint8_t * restrict s_concat,
    uint32_t                 s_pos,
    const int8_t  * restrict m32,
    int32_t                  x_drop,
    int32_t       * restrict out_score,
    uint32_t      * restrict out_q_start,
    uint32_t      * restrict out_q_end,
    uint32_t      * restrict out_s_start,
    uint32_t      * restrict out_s_end
) {
    int32_t score = (int32_t)m32[((int)q_concat[q_pos] << 5) + (int)s_concat[s_pos]];
    int32_t best = score;
    int32_t best_left = 0;

    {
        int32_t cur = score;
        int32_t k = 1;
        for (;;) {
            uint8_t qa = q_concat[(int32_t)q_pos - k];
            uint8_t sa = s_concat[(int32_t)s_pos - k];
            if (qa == TBLASTN_SENTINEL || sa == TBLASTN_SENTINEL) break;
            cur += (int32_t)m32[((int)qa << 5) + (int)sa];
            if (cur > best) {
                best = cur;
                best_left = k;
            } else if (best - cur > x_drop) {
                break;
            }
            ++k;
        }
    }

    int32_t best_right = 1;
    {
        int32_t cur = best;
        int32_t r = 1;
        for (;;) {
            uint8_t qa = q_concat[q_pos + (uint32_t)r];
            uint8_t sa = s_concat[s_pos + (uint32_t)r];
            if (qa == TBLASTN_SENTINEL || sa == TBLASTN_SENTINEL) break;
            cur += (int32_t)m32[((int)qa << 5) + (int)sa];
            if (cur > best) {
                best = cur;
                best_right = r + 1;
            } else if (best - cur > x_drop) {
                break;
            }
            ++r;
        }
    }

    *out_score   = best;
    *out_q_start = q_pos - (uint32_t)best_left;
    *out_q_end   = q_pos + (uint32_t)best_right;
    *out_s_start = s_pos - (uint32_t)best_left;
    *out_s_end   = s_pos + (uint32_t)best_right;
}

uint32_t tblastn_scalar_scan_spaced_seed(
    const uint8_t  * restrict subj_concat,
    const uint8_t  * restrict subj_a10,
    uint32_t                  pos_begin,
    uint32_t                  pos_end,
    const uint8_t             mask[6],
    const uint8_t  * restrict q_concat,
    const uint32_t * restrict q_pos_to_unit,
    const int32_t  * restrict q_unit_cutoffs,
    const uint32_t * restrict seed_bitset,
    const uint32_t * restrict seed_offsets,
    const uint32_t * restrict seed_entries,
    const int8_t   * restrict matrix_26x26,
    int32_t                   seed_score_min,
    int32_t                   x_drop_ungap,
    SimdRawHit     * restrict out_hits,
    uint32_t                  max_hits
) {
    uint32_t m0 = mask[0], m1 = mask[1], m2 = mask[2];
    uint32_t m3 = mask[3], m4 = mask[4], m5 = mask[5];
    uint32_t hit_count = 0;
    int8_t m32[TBLASTN_ALPHA_SIZE * 32];
    pack_matrix_32(matrix_26x26, m32);

    for (uint32_t s_pos = pos_begin; s_pos < pos_end; ++s_pos) {
        uint8_t a0 = subj_a10[s_pos + m0];
        uint8_t a1 = subj_a10[s_pos + m1];
        uint8_t a2 = subj_a10[s_pos + m2];
        uint8_t a3 = subj_a10[s_pos + m3];
        uint8_t a4 = subj_a10[s_pos + m4];
        uint8_t a5 = subj_a10[s_pos + m5];
        if ((a0 | a1 | a2 | a3 | a4 | a5) > 9u &&
            (a0 >= 10 || a1 >= 10 || a2 >= 10 || a3 >= 10 || a4 >= 10 || a5 >= 10)) {
            continue;
        }

        uint32_t k = (uint32_t)(a0 * 10u + a1) * 10000u
                   + (uint32_t)(a2 * 10u + a3) * 100u
                   + (uint32_t)(a4 * 10u + a5);
        if (((seed_bitset[k >> 5] >> (k & 31u)) & 1u) == 0u) continue;

        uint32_t beg = seed_offsets[k];
        uint32_t end = seed_offsets[k + 1u];
        const int8_t *r0 = m32 + ((int)subj_concat[s_pos + m0] << 5);
        const int8_t *r1 = m32 + ((int)subj_concat[s_pos + m1] << 5);
        const int8_t *r2 = m32 + ((int)subj_concat[s_pos + m2] << 5);
        const int8_t *r3 = m32 + ((int)subj_concat[s_pos + m3] << 5);
        const int8_t *r4 = m32 + ((int)subj_concat[s_pos + m4] << 5);
        const int8_t *r5 = m32 + ((int)subj_concat[s_pos + m5] << 5);

        for (uint32_t idx = beg; idx < end; ++idx) {
            uint32_t q_pos = seed_entries[idx];
            int32_t s6 = (int32_t)r0[q_concat[q_pos + m0]]
                       + (int32_t)r1[q_concat[q_pos + m1]]
                       + (int32_t)r2[q_concat[q_pos + m2]]
                       + (int32_t)r3[q_concat[q_pos + m3]]
                       + (int32_t)r4[q_concat[q_pos + m4]]
                       + (int32_t)r5[q_concat[q_pos + m5]];
            if (s6 < seed_score_min) continue;

            int32_t u_score;
            uint32_t qs, qe, ss, se;
            ungapped_extend_spaced(
                q_concat, q_pos, subj_concat, s_pos,
                m32, x_drop_ungap,
                &u_score, &qs, &qe, &ss, &se);
            uint32_t qu = q_pos_to_unit[q_pos];
            if (u_score >= q_unit_cutoffs[qu]) {
                if (hit_count < max_hits) {
                    SimdRawHit h;
                    h.q_pos   = q_pos;
                    h.s_pos   = s_pos;
                    h.q_start = qs;
                    h.q_end   = qe;
                    h.s_start = ss;
                    h.s_end   = se;
                    h.score   = u_score;
                    h._pad    = 0;
                    out_hits[hit_count] = h;
                }
                ++hit_count;
            }
        }
    }
    return hit_count;
}

int32_t tblastn_scalar_gapped_half_score(
    const uint8_t * restrict q_base,
    int32_t                  q_len,
    const uint8_t * restrict s_base,
    int32_t                  s_len,
    int32_t                  dir,
    const int8_t  * restrict matrix_26x26,
    int32_t                  gap_open,
    int32_t                  gap_extend,
    int32_t                  x_drop_gap,
    int32_t       * restrict H,
    int32_t       * restrict E,
    int32_t                  scratch_cap
) {
    if (q_len <= 0 || s_len <= 0) return 0;
    int32_t mask = scratch_cap - 1;
    int32_t g_oe = gap_open + gap_extend;
    int32_t best = 0;
    int32_t cutoff = -x_drop_gap;
    int32_t j_lo = 0;
    int32_t j_hi = 0;
    int use_mask = (s_len + 2 >= scratch_cap);

    H[0] = 0;
    E[0] = NEG_INF;
    for (int32_t j = 1; j <= s_len; ++j) {
        int32_t sc = -(gap_open + j * gap_extend);
        if (sc < -x_drop_gap) break;
        if (j + 2 >= scratch_cap) return INT32_MIN;
        int32_t slot = use_mask ? (j & mask) : j;
        H[slot] = sc;
        E[slot] = NEG_INF;
        j_hi = j;
    }

    for (int32_t i = 1; i <= q_len; ++i) {
        uint8_t qa = (dir > 0) ? q_base[i - 1] : q_base[-i];
        const int8_t *mrow = matrix_26x26 + (int)qa * TBLASTN_ALPHA_SIZE;

        int32_t diag_h = (j_lo == 0) ? H[0] : NEG_INF;
        int32_t f = NEG_INF;
        int32_t first_ok = s_len + 1;
        int32_t last_ok = -1;

        if (j_lo == 0) {
            int32_t sc = -(gap_open + i * gap_extend);
            if (sc >= cutoff) {
                H[0] = sc;
                E[0] = sc;
                f = sc - g_oe;
                first_ok = 0;
                last_ok = 0;
            } else {
                H[0] = NEG_INF;
                E[0] = NEG_INF;
                f = NEG_INF;
            }
        }

        int32_t j_start = (j_lo == 0) ? 1 : j_lo;
        if (!use_mask) {
            if (dir > 0) {
                for (int32_t j = j_start; j <= j_hi; ++j) {
                    int32_t old_h = H[j];
                    int32_t old_e = E[j];
                    int32_t e_val = old_h - g_oe;
                    int32_t e_ext = old_e - gap_extend;
                    if (e_ext > e_val) e_val = e_ext;

                    int32_t h_val = diag_h + (int32_t)mrow[s_base[j - 1]];
                    if (e_val > h_val) h_val = e_val;
                    if (f > h_val) h_val = f;

                    diag_h = old_h;
                    if (h_val > best) {
                        best = h_val;
                        cutoff = best - x_drop_gap;
                    }

                    if (h_val >= cutoff) {
                        H[j] = h_val;
                        E[j] = e_val;
                        int32_t nf = h_val - g_oe;
                        int32_t fe = f - gap_extend;
                        f = (fe > nf) ? fe : nf;
                        if (first_ok > j) first_ok = j;
                        last_ok = j;
                    } else {
                        H[j] = NEG_INF;
                        E[j] = NEG_INF;
                        f = NEG_INF;
                    }
                }
            } else {
                for (int32_t j = j_start; j <= j_hi; ++j) {
                    int32_t old_h = H[j];
                    int32_t old_e = E[j];
                    int32_t e_val = old_h - g_oe;
                    int32_t e_ext = old_e - gap_extend;
                    if (e_ext > e_val) e_val = e_ext;

                    int32_t h_val = diag_h + (int32_t)mrow[s_base[-j]];
                    if (e_val > h_val) h_val = e_val;
                    if (f > h_val) h_val = f;

                    diag_h = old_h;
                    if (h_val > best) {
                        best = h_val;
                        cutoff = best - x_drop_gap;
                    }

                    if (h_val >= cutoff) {
                        H[j] = h_val;
                        E[j] = e_val;
                        int32_t nf = h_val - g_oe;
                        int32_t fe = f - gap_extend;
                        f = (fe > nf) ? fe : nf;
                        if (first_ok > j) first_ok = j;
                        last_ok = j;
                    } else {
                        H[j] = NEG_INF;
                        E[j] = NEG_INF;
                        f = NEG_INF;
                    }
                }
            }
        } else {
            for (int32_t j = j_start; j <= j_hi; ++j) {
                int32_t slot = j & mask;
                int32_t old_h = H[slot];
                int32_t old_e = E[slot];
                int32_t e_val = old_h - g_oe;
                int32_t e_ext = old_e - gap_extend;
                if (e_ext > e_val) e_val = e_ext;

                uint8_t sa = (dir > 0) ? s_base[j - 1] : s_base[-j];
                int32_t h_val = diag_h + (int32_t)mrow[sa];
                if (e_val > h_val) h_val = e_val;
                if (f > h_val) h_val = f;

                diag_h = old_h;
                if (h_val > best) {
                    best = h_val;
                    cutoff = best - x_drop_gap;
                }

                if (h_val >= cutoff) {
                    H[slot] = h_val;
                    E[slot] = e_val;
                    int32_t nf = h_val - g_oe;
                    int32_t fe = f - gap_extend;
                    f = (fe > nf) ? fe : nf;
                    if (first_ok > j) first_ok = j;
                    last_ok = j;
                } else {
                    H[slot] = NEG_INF;
                    E[slot] = NEG_INF;
                    f = NEG_INF;
                }
            }
        }

        int32_t next_j_hi = last_ok;
        for (int32_t j = j_hi + 1; j <= s_len; ++j) {
            int32_t h_val = f;
            if (j == j_hi + 1) {
                uint8_t sa = (dir > 0) ? s_base[j - 1] : s_base[-j];
                int32_t d_val = diag_h + (int32_t)mrow[sa];
                if (d_val > h_val) h_val = d_val;
            }
            if (h_val > best) {
                best = h_val;
                cutoff = best - x_drop_gap;
            }
            if (h_val < cutoff) break;
            if (first_ok <= j && (j - first_ok + 2 >= scratch_cap)) return INT32_MIN;
            int32_t slot = use_mask ? (j & mask) : j;
            H[slot] = h_val;
            E[slot] = NEG_INF;
            int32_t nf = h_val - g_oe;
            int32_t fe = f - gap_extend;
            f = (fe > nf) ? fe : nf;
            if (first_ok > j) first_ok = j;
            next_j_hi = j;
        }

        if (first_ok > next_j_hi) break;
        if (next_j_hi - first_ok + 2 >= scratch_cap) return INT32_MIN;
        j_lo = first_ok;
        j_hi = next_j_hi;
    }

    return best;
}
