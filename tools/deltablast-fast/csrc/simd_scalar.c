#include "simd_kernels.h"
#include <stdlib.h>
#include <string.h>
#include <limits.h>

static const uint8_t NCBISTDAA_LUT[32] = {
    25,  0, 21,  4,  3,  6, 13,  7,  8,  9, 11, 10, 12,  2, 14,  5,
     1, 15, 16, 19, 17, 20, 18, 22, 23, 24, 11, 10, 20, 20, 20, 20
};

static const uint16_t MUL400[20] = {
       0,  400,  800, 1200, 1600, 2000, 2400, 2800, 3200, 3600,
    4000, 4400, 4800, 5200, 5600, 6000, 6400, 6800, 7200, 7600
};
static const uint16_t MUL20[20] = {
       0,   20,   40,   60,   80,  100,  120,  140,  160,  180,
     200,  220,  240,  260,  280,  300,  320,  340,  360,  380
};

void delta_scalar_decode_ncbistdaa(
    const uint8_t *src,
    uint32_t       len,
    uint8_t       *dst
) {
    for (uint32_t i = 0; i < len; ++i) {
        uint8_t b = src[i];
        dst[i] = (b < 28) ? NCBISTDAA_LUT[b] : 20;
    }
}

/* Altschul (1997) exact two-hit ungapped X-drop extension:
   1. Extend LEFT from (q_pos, s_local) first.
   2. In two-hit mode (min_left_reach > 0), if left-extension drops out BEFORE reaching
      the first word (reached_left < min_left_reach), abort immediately (returns 0 = not connected).
   3. Otherwise extend RIGHT from (q_pos + 3, s_local + 3), returning 1 and exact bounds. */
static inline int pssm_ungapped_two_hit_extend(
    const int8_t  * __restrict pssm_32,
    uint32_t                   q_len,
    uint32_t                   q_pos,
    const uint8_t * __restrict s_seq,
    uint32_t                   s_len,
    uint32_t                   s_local,
    uint32_t                   min_left_reach,
    int32_t                    x_drop,
    int32_t       *            out_score,
    uint32_t      *            out_qs,
    uint32_t      *            out_qe,
    uint32_t      *            out_ss,
    uint32_t      *            out_se
) {
    int32_t score = (int32_t)pssm_32[(q_pos) * 32u + s_seq[s_local]]
                  + (int32_t)pssm_32[(q_pos + 1u) * 32u + s_seq[s_local + 1u]]
                  + (int32_t)pssm_32[(q_pos + 2u) * 32u + s_seq[s_local + 2u]];
    int32_t best = score;
    uint32_t best_left = 0u;
    uint32_t reached_left = 0u;

    {
        uint32_t max_l = (q_pos < s_local) ? q_pos : s_local;
        int32_t cur = score;
        for (uint32_t k = 1u; k <= max_l; ++k) {
            cur += (int32_t)pssm_32[(q_pos - k) * 32u + s_seq[s_local - k]];
            reached_left = k;
            if (cur > best) {
                best = cur;
                best_left = k;
            } else if (best - cur > x_drop) {
                break;
            }
        }
    }

    if (min_left_reach > 0u && reached_left < min_left_reach) {
        return 0;
    }

    uint32_t best_right = 3u;
    {
        uint32_t rem_q = q_len - q_pos;
        uint32_t rem_s = s_len - s_local;
        uint32_t max_r = (rem_q < rem_s) ? rem_q : rem_s;
        int32_t cur = best;
        for (uint32_t r = 3u; r < max_r; ++r) {
            cur += (int32_t)pssm_32[(q_pos + r) * 32u + s_seq[s_local + r]];
            if (cur > best) {
                best = cur;
                best_right = r + 1u;
            } else if (best - cur > x_drop) {
                break;
            }
        }
    }

    *out_score = best;
    *out_qs = q_pos - best_left;
    *out_qe = q_pos + best_right;
    *out_ss = s_local - best_left;
    *out_se = s_local + best_right;
    return 1;
}

uint32_t delta_scalar_scan_pssm_chunk(
    const uint8_t  * __restrict subj_concat,
    const uint32_t * __restrict subj_offsets,
    const uint32_t * __restrict subj_lens,
    uint32_t        oid_begin,
    uint32_t        oid_end,
    const int8_t   * __restrict pssm_32,
    uint32_t        q_len,
    const uint32_t * __restrict pv_250,
    const uint32_t * __restrict offsets_8001,
    const uint32_t * __restrict entries,
    int32_t         window_size,
    int32_t         x_drop_ungap,
    int32_t         ungapped_cutoff,
    int32_t        * __restrict diag_last,
    uint32_t        diag_size,
    DeltaRawHit     * __restrict out_hits,
    uint32_t        max_hits
) {
    if (oid_begin >= oid_end || q_len < 3u) return 0;

    int32_t win = window_size;
    uint32_t diag_mask = diag_size - 1u;
    int32_t init_val = -2000;

    for (uint32_t i = 0; i < diag_size; ++i) diag_last[i] = init_val;
    int32_t s_base = 0;
    uint32_t total_hits = 0u;

    for (uint32_t oid = oid_begin; oid < oid_end; ++oid) {
        uint32_t s_len = subj_lens[oid];
        if (s_len < 3u) continue;
        const uint8_t *s_seq = subj_concat + subj_offsets[oid];
        uint32_t s_end = s_len - 2u;

        if (__builtin_expect(s_base > 0x1FFFFFFF - (int32_t)s_len - 128, 0)) {
            for (uint32_t i = 0; i < diag_size; ++i) diag_last[i] = init_val;
            s_base = 0;
        }

        uint8_t a0 = s_seq[0];
        uint8_t a1 = s_seq[1];
        for (uint32_t s_pos = 0; s_pos < s_end; ++s_pos) {
            uint8_t a2 = s_seq[s_pos + 2u];
            if (__builtin_expect((a0 < 20u) & (a1 < 20u) & (a2 < 20u), 1)) {
                uint32_t code = (uint32_t)MUL400[a0] + (uint32_t)MUL20[a1] + (uint32_t)a2;
                if ((pv_250[code >> 5] & (1u << (code & 31u))) != 0u) {
                    int32_t g_s = s_base + (int32_t)s_pos;
                    uint32_t beg = offsets_8001[code];
                    uint32_t end = offsets_8001[code + 1u];

                    for (uint32_t idx = beg; idx < end; ++idx) {
                        uint32_t q_pos = entries[idx];
                        uint32_t d = (q_pos - s_pos) & diag_mask;
                        int32_t ent = diag_last[d];
                        int32_t last_g = ent >> 1;

                        if (ent & 1) {
                            if (g_s < last_g) continue;
                            diag_last[d] = (g_s << 1);
                            if (win > 0) continue;
                        } else if (win > 0) {
                            int32_t diff = g_s - last_g;
                            if (diff > win) {
                                diag_last[d] = (g_s << 1);
                                continue;
                            }
                            if (diff < 3) {
                                continue;
                            }
                            int32_t u_score;
                            uint32_t qs, qe, ss, se;
                            uint32_t min_reach = (uint32_t)(diff - 2);
                            if (!pssm_ungapped_two_hit_extend(
                                    pssm_32, q_len, q_pos, s_seq, s_len, s_pos,
                                    min_reach, x_drop_ungap, &u_score, &qs, &qe, &ss, &se)) {
                                diag_last[d] = (g_s << 1);
                                continue;
                            }
                            diag_last[d] = ((s_base + (int32_t)se) << 1) | 1;
                            if (u_score >= ungapped_cutoff) {
                                if (total_hits < max_hits) {
                                    DeltaRawHit h;
                                    h.subj_oid = oid;
                                    h.q_start  = qs;
                                    h.q_end    = qe;
                                    h.s_start  = ss;
                                    h.s_end    = se;
                                    h.seed_q   = (qs + qe) >> 1;
                                    h.seed_s   = (ss + se) >> 1;
                                    h.score    = u_score;
                                    out_hits[total_hits] = h;
                                }
                                ++total_hits;
                            }
                            continue;
                        }

                        /* One-hit mode (win == 0) */
                        int32_t u_score;
                        uint32_t qs, qe, ss, se;
                        pssm_ungapped_two_hit_extend(
                            pssm_32, q_len, q_pos, s_seq, s_len, s_pos,
                            0u, x_drop_ungap, &u_score, &qs, &qe, &ss, &se);
                        diag_last[d] = ((s_base + (int32_t)se) << 1) | 1;
                        if (u_score >= ungapped_cutoff) {
                            if (total_hits < max_hits) {
                                DeltaRawHit h;
                                h.subj_oid = oid;
                                h.q_start  = qs;
                                h.q_end    = qe;
                                h.s_start  = ss;
                                h.s_end    = se;
                                h.seed_q   = (qs + qe) >> 1;
                                h.seed_s   = (ss + se) >> 1;
                                h.score    = u_score;
                                out_hits[total_hits] = h;
                            }
                            ++total_hits;
                        }
                    }
                }
            }
            a0 = a1;
            a1 = a2;
        }
        s_base += (int32_t)s_len + win + 64;
    }
    return total_hits;
}

uint32_t delta_simd_scan_pssm_group_chunk(
    const uint8_t       * __restrict subj_concat,
    const uint32_t      * __restrict subj_offsets,
    const uint32_t      * __restrict subj_lens,
    uint32_t             oid_begin,
    uint32_t             oid_end,
    uint32_t             num_members,
    const int8_t *const * __restrict pssm_ptrs,
    const uint32_t      * __restrict q_lens,
    const int32_t       * __restrict ungapped_cutoffs,
    const uint32_t      * __restrict diag_offsets,
    const uint32_t      * __restrict diag_masks,
    const uint32_t      * __restrict pv_250,
    const uint32_t      * __restrict offsets_8001,
    const uint32_t      * __restrict packed_entries,
    int32_t              window_size,
    int32_t              x_drop_ungap,
    int32_t             * __restrict diag_pool,
    uint32_t             diag_pool_len,
    DeltaGroupHit        * __restrict out_hits,
    uint32_t             max_hits
) {
    if (oid_begin >= oid_end || num_members == 0u) return 0u;

    int32_t win = window_size;
    int32_t init_val = -2000;

    for (uint32_t i = 0; i < diag_pool_len; ++i) diag_pool[i] = init_val;
    int32_t s_base = 0;
    uint32_t total_hits = 0u;

    for (uint32_t oid = oid_begin; oid < oid_end; ++oid) {
        uint32_t s_len = subj_lens[oid];
        if (s_len < 3u) continue;
        const uint8_t *s_seq = subj_concat + subj_offsets[oid];
        uint32_t s_end = s_len - 2u;

        if (__builtin_expect(s_base > 0x1FFFFFFF - (int32_t)s_len - 128, 0)) {
            for (uint32_t i = 0; i < diag_pool_len; ++i) diag_pool[i] = init_val;
            s_base = 0;
        }

        uint8_t a0 = s_seq[0];
        uint8_t a1 = s_seq[1];
        for (uint32_t s_pos = 0; s_pos < s_end; ++s_pos) {
            uint8_t a2 = s_seq[s_pos + 2u];
            if (__builtin_expect((a0 < 20u) & (a1 < 20u) & (a2 < 20u), 1)) {
                uint32_t code = (uint32_t)MUL400[a0] + (uint32_t)MUL20[a1] + (uint32_t)a2;
                if ((pv_250[code >> 5] & (1u << (code & 31u))) != 0u) {
                    int32_t g_s = s_base + (int32_t)s_pos;
                    uint32_t beg = offsets_8001[code];
                    uint32_t end = offsets_8001[code + 1u];

                    for (uint32_t idx = beg; idx < end; ++idx) {
                        uint32_t packed = packed_entries[idx];
                        uint32_t m      = packed >> 20;
                        uint32_t q_pos  = packed & 0xFFFFFu;

                        int32_t *diag_last = diag_pool + diag_offsets[m];
                        uint32_t d = (q_pos - s_pos) & diag_masks[m];
                        int32_t ent = diag_last[d];
                        int32_t last_g = ent >> 1;

                        if (ent & 1) {
                            if (g_s < last_g) continue;
                            diag_last[d] = (g_s << 1);
                            if (win > 0) continue;
                        } else if (win > 0) {
                            int32_t diff = g_s - last_g;
                            if (diff > win) {
                                diag_last[d] = (g_s << 1);
                                continue;
                            }
                            if (diff < 3) {
                                continue;
                            }
                            int32_t u_score;
                            uint32_t qs, qe, ss, se;
                            uint32_t min_reach = (uint32_t)(diff - 2);
                            if (!pssm_ungapped_two_hit_extend(
                                    pssm_ptrs[m], q_lens[m], q_pos, s_seq, s_len, s_pos,
                                    min_reach, x_drop_ungap, &u_score, &qs, &qe, &ss, &se)) {
                                diag_last[d] = (g_s << 1);
                                continue;
                            }
                            diag_last[d] = ((s_base + (int32_t)se) << 1) | 1;
                            if (u_score >= ungapped_cutoffs[m]) {
                                if (total_hits < max_hits) {
                                    DeltaGroupHit h;
                                    h.q_idx    = m;
                                    h.subj_oid = oid;
                                    h.q_start  = qs;
                                    h.q_end    = qe;
                                    h.s_start  = ss;
                                    h.s_end    = se;
                                    h.seed_q   = (qs + qe) >> 1;
                                    h.seed_s   = (ss + se) >> 1;
                                    h.score    = u_score;
                                    h._pad     = 0;
                                    out_hits[total_hits] = h;
                                }
                                ++total_hits;
                            }
                            continue;
                        }

                        /* One-hit mode (win == 0) */
                        int32_t u_score;
                        uint32_t qs, qe, ss, se;
                        pssm_ungapped_two_hit_extend(
                            pssm_ptrs[m], q_lens[m], q_pos, s_seq, s_len, s_pos,
                            0u, x_drop_ungap, &u_score, &qs, &qe, &ss, &se);
                        diag_last[d] = ((s_base + (int32_t)se) << 1) | 1;
                        if (u_score >= ungapped_cutoffs[m]) {
                            if (total_hits < max_hits) {
                                DeltaGroupHit h;
                                h.q_idx    = m;
                                h.subj_oid = oid;
                                h.q_start  = qs;
                                h.q_end    = qe;
                                h.s_start  = ss;
                                h.s_end    = se;
                                h.seed_q   = (qs + qe) >> 1;
                                h.seed_s   = (ss + se) >> 1;
                                h.score    = u_score;
                                h._pad     = 0;
                                out_hits[total_hits] = h;
                            }
                            ++total_hits;
                        }
                    }
                }
            }
            a0 = a1;
            a1 = a2;
        }
        s_base += (int32_t)s_len + win + 64;
    }
    return total_hits;
}

int32_t delta_scalar_pssm_gapped_half(
    const int8_t  *pssm_32,
    int32_t        q_len,
    int32_t        seed_q,
    const uint8_t *s_seq,
    int32_t        s_len,
    int32_t        seed_s,
    int32_t        dir,
    int32_t        gap_open,
    int32_t        gap_extend,
    int32_t        x_drop_gap,
    int32_t       *scratch_h,
    int32_t       *scratch_e,
    int32_t        scratch_cap
) {
    int32_t q_rem = (dir > 0) ? (q_len - seed_q) : seed_q;
    int32_t s_rem = (dir > 0) ? (s_len - seed_s) : seed_s;
    if (q_rem <= 0 || s_rem <= 0) return 0;
    if (s_rem + 2 > scratch_cap) return INT32_MIN;

    int32_t g_oe = gap_open + gap_extend;
    int32_t best = 0;

    int32_t j_lo = 0;
    int32_t j_hi = 0;
    scratch_h[0] = 0;
    scratch_e[0] = DELTA_NEG_INF;
    for (int32_t j = 1; j <= s_rem; ++j) {
        int32_t sc = -(gap_open + j * gap_extend);
        if (sc < -x_drop_gap) break;
        scratch_h[j] = sc;
        scratch_e[j] = DELTA_NEG_INF;
        j_hi = j;
    }

    for (int32_t i = 1; i <= q_rem; ++i) {
        int32_t row_cutoff = best - x_drop_gap;
        int32_t qi = (dir > 0) ? (seed_q + i - 1) : (seed_q - i);
        const int8_t *row = pssm_32 + (size_t)qi * DELTA_PSSM_STRIDE;

        int32_t prev_lo = j_lo;
        int32_t prev_hi = j_hi;
        int32_t f = DELTA_NEG_INF;
        int32_t prev_diag_h = DELTA_NEG_INF;
        int32_t first_ok = s_rem + 1;
        int32_t last_ok = -1;
        int32_t row_max = best;

        for (int32_t j = prev_lo; j <= s_rem; ++j) {
            if (j == 0) {
                int32_t old_h0 = scratch_h[0];
                int32_t sc = -(gap_open + i * gap_extend);
                prev_diag_h = old_h0;
                if (sc >= row_cutoff) {
                    scratch_h[0] = sc;
                    scratch_e[0] = sc;
                    f = sc - g_oe;
                    first_ok = 0;
                    last_ok = 0;
                    if (sc > row_max) row_max = sc;
                } else {
                    scratch_h[0] = DELTA_NEG_INF;
                    scratch_e[0] = DELTA_NEG_INF;
                    f = DELTA_NEG_INF;
                }
                continue;
            }

            if (j > prev_hi + 1 && f < row_cutoff) {
                break;
            }

            int32_t old_h = (j >= prev_lo && j <= prev_hi) ? scratch_h[j] : DELTA_NEG_INF;
            int32_t old_e = (j >= prev_lo && j <= prev_hi) ? scratch_e[j] : DELTA_NEG_INF;
            int32_t e_open = old_h - g_oe;
            int32_t e_ext  = old_e - gap_extend;
            int32_t e_val  = (e_ext > e_open) ? e_ext : e_open;

            uint8_t sa = (dir > 0) ? s_seq[seed_s + j - 1] : s_seq[seed_s - j];
            int32_t d_val = (prev_diag_h > DELTA_NEG_INF / 2)
                          ? (prev_diag_h + (int32_t)row[sa])
                          : DELTA_NEG_INF;
            prev_diag_h = old_h;

            int32_t h_val = (d_val >= e_val) ? d_val : e_val;
            if (f > h_val) h_val = f;

            if (h_val >= row_cutoff) {
                scratch_h[j] = h_val;
                scratch_e[j] = e_val;
                if (h_val > row_max) row_max = h_val;
                int32_t f_open = h_val - g_oe;
                int32_t f_ext  = f - gap_extend;
                f = (f_ext > f_open) ? f_ext : f_open;
                if (first_ok > j) first_ok = j;
                last_ok = j;
            } else {
                scratch_h[j] = DELTA_NEG_INF;
                scratch_e[j] = DELTA_NEG_INF;
                f = DELTA_NEG_INF;
                if (j > prev_hi) break;
            }
        }

        if (last_ok < 0) break;
        best = row_max;
        j_lo = first_ok;
        j_hi = last_ok;
    }

    return best;
}

static inline uint32_t fast_handle_qpos_u16_twohit(
    const int8_t   * __restrict pssm_32,
    uint32_t        q_len,
    uint32_t        q_pos,
    const uint8_t  * __restrict s_seq,
    uint32_t        s_len,
    uint32_t        s_pos,
    uint32_t        oid,
    uint32_t        s_base,
    uint32_t        g_s2,
    uint32_t        win2,
    int32_t         x_drop_ungap,
    int32_t         ungapped_cutoff,
    uint16_t       * __restrict diag16,
    uint32_t        diag_mask,
    DeltaRawHit     * __restrict out_hits,
    uint32_t        max_hits,
    uint32_t        total_hits
) {
    uint32_t d = (q_pos - s_pos) & diag_mask;
    uint32_t ent = (uint32_t)diag16[d];
    uint32_t udiff = g_s2 - ent;
    if (__builtin_expect(udiff > win2, 1)) {
        if (__builtin_expect((ent & 1u) == 0u || g_s2 + 1u >= ent, 1)) {
            diag16[d] = (uint16_t)g_s2;
        }
        return total_hits;
    }
    if (__builtin_expect((ent & 1u) != 0u, 0)) {
        diag16[d] = (uint16_t)g_s2;
        return total_hits;
    }
    if (udiff < 6u) return total_hits;

    int32_t u_score;
    uint32_t qs, qe, ss, se;
    uint32_t min_reach = (udiff >> 1) - 2u;
    if (!pssm_ungapped_two_hit_extend(
            pssm_32, q_len, q_pos, s_seq, s_len, s_pos,
            min_reach, x_drop_ungap, &u_score, &qs, &qe, &ss, &se)) {
        diag16[d] = (uint16_t)g_s2;
        return total_hits;
    }
    diag16[d] = (uint16_t)(((s_base + se) << 1) | 1u);
    if (u_score >= ungapped_cutoff) {
        if (total_hits < max_hits) {
            DeltaRawHit h;
            h.subj_oid = oid; h.q_start = qs; h.q_end = qe;
            h.s_start = ss; h.s_end = se;
            h.seed_q = (qs + qe) >> 1; h.seed_s = (ss + se) >> 1;
            h.score = u_score;
            out_hits[total_hits] = h;
        }
        ++total_hits;
    }
    return total_hits;
}

/* Inline helper for processing a single query hit q_pos in the uint16_t fast scanner. */
static inline uint32_t fast_handle_qpos_u16(
    const int8_t   * __restrict pssm_32,
    uint32_t        q_len,
    uint32_t        q_pos,
    const uint8_t  * __restrict s_seq,
    uint32_t        s_len,
    uint32_t        s_pos,
    uint32_t        oid,
    uint32_t        s_base,
    uint32_t        g_s,
    int32_t         win,
    int32_t         x_drop_ungap,
    int32_t         ungapped_cutoff,
    uint16_t       * __restrict diag16,
    uint32_t        diag_mask,
    DeltaRawHit     * __restrict out_hits,
    uint32_t        max_hits,
    uint32_t        total_hits
) {
    uint32_t d = (q_pos - s_pos) & diag_mask;
    uint16_t ent = diag16[d];
    int32_t last_g = (int32_t)(ent >> 1);

    if (ent & 1u) {
        if ((int32_t)g_s < last_g) return total_hits;
        diag16[d] = (uint16_t)(g_s << 1);
        if (win > 0) return total_hits;
    } else if (win > 0) {
        int32_t diff = (int32_t)g_s - last_g;
        if (diff > win) {
            diag16[d] = (uint16_t)(g_s << 1);
            return total_hits;
        }
        if (diff < 3) {
            return total_hits;
        }
        int32_t u_score;
        uint32_t qs, qe, ss, se;
        uint32_t min_reach = (uint32_t)(diff - 2);
        if (!pssm_ungapped_two_hit_extend(
                pssm_32, q_len, q_pos, s_seq, s_len, s_pos,
                min_reach, x_drop_ungap, &u_score, &qs, &qe, &ss, &se)) {
            diag16[d] = (uint16_t)(g_s << 1);
            return total_hits;
        }
        diag16[d] = (uint16_t)(((s_base + se) << 1) | 1u);
        if (u_score >= ungapped_cutoff) {
            if (total_hits < max_hits) {
                DeltaRawHit h;
                h.subj_oid = oid;
                h.q_start  = qs;
                h.q_end    = qe;
                h.s_start  = ss;
                h.s_end    = se;
                h.seed_q   = (qs + qe) >> 1;
                h.seed_s   = (ss + se) >> 1;
                h.score    = u_score;
                out_hits[total_hits] = h;
            }
            ++total_hits;
        }
        return total_hits;
    }

    int32_t u_score;
    uint32_t qs, qe, ss, se;
    pssm_ungapped_two_hit_extend(
        pssm_32, q_len, q_pos, s_seq, s_len, s_pos,
        0u, x_drop_ungap, &u_score, &qs, &qe, &ss, &se);
    diag16[d] = (uint16_t)(((s_base + se) << 1) | 1u);
    if (u_score >= ungapped_cutoff) {
        if (total_hits < max_hits) {
            DeltaRawHit h;
            h.subj_oid = oid;
            h.q_start  = qs;
            h.q_end    = qe;
            h.s_start  = ss;
            h.s_end    = se;
            h.seed_q   = (qs + qe) >> 1;
            h.seed_s   = (ss + se) >> 1;
            h.score    = u_score;
            out_hits[total_hits] = h;
        }
        ++total_hits;
    }
    return total_hits;
}

static uint32_t fast_scan_giant_subject_i32(
    const uint8_t  * __restrict s_seq,
    uint32_t        s_len,
    uint32_t        oid,
    const int8_t   * __restrict pssm_32,
    uint32_t        q_len,
    const uint32_t * __restrict cell_8000,
    const uint16_t * __restrict overflow_u16,
    int32_t         win,
    int32_t         x_drop_ungap,
    int32_t         ungapped_cutoff,
    uint32_t        diag_size,
    DeltaRawHit     * __restrict out_hits,
    uint32_t        max_hits,
    uint32_t        total_hits
) {
    int32_t *diag32 = (int32_t *)malloc((size_t)diag_size * sizeof(int32_t));
    if (!diag32) return total_hits;
    int32_t init_val = (-1000 - win) << 1;
    for (uint32_t i = 0; i < diag_size; ++i) diag32[i] = init_val;
    uint32_t diag_mask = diag_size - 1u;
    uint32_t s_end = s_len - 2u;

    uint8_t a0 = s_seq[0];
    uint8_t a1 = s_seq[1];
    for (uint32_t s_pos = 0; s_pos < s_end; ++s_pos) {
        uint8_t a2 = s_seq[s_pos + 2u];
        if (__builtin_expect((a0 < 20u) & (a1 < 20u) & (a2 < 20u), 1)) {
            uint32_t code = (uint32_t)MUL400[a0] + (uint32_t)MUL20[a1] + (uint32_t)a2;
            uint32_t cell = cell_8000[code];
            if (cell != 0u) {
                uint32_t qbuf[2];
                uint32_t cnt = 0u;
                const uint16_t *ov_ptr = NULL;
                if ((cell & 0x80000000u) == 0u) {
                    qbuf[0] = cell - 1u;
                    cnt = 1u;
                } else if ((cell & 0x40000000u) == 0u) {
                    qbuf[0] = cell & 0x7FFFu;
                    qbuf[1] = (cell >> 15) & 0x7FFFu;
                    cnt = 2u;
                } else {
                    cnt = (cell >> 16) & 0x3FFFu;
                    ov_ptr = overflow_u16 + (cell & 0xFFFFu);
                }
                int32_t g_s = (int32_t)s_pos;
                for (uint32_t k = 0; k < cnt; ++k) {
                    uint32_t q_pos = ov_ptr ? (uint32_t)ov_ptr[k] : qbuf[k];
                    uint32_t d = (q_pos - s_pos) & diag_mask;
                    int32_t ent = diag32[d];
                    int32_t last_g = ent >> 1;
                    if (ent & 1) {
                        if (g_s < last_g) continue;
                        diag32[d] = (g_s << 1);
                        if (win > 0) continue;
                    } else if (win > 0) {
                        int32_t diff = g_s - last_g;
                        if (diff > win) {
                            diag32[d] = (g_s << 1);
                            continue;
                        }
                        if (diff < 3) continue;
                        int32_t u_score;
                        uint32_t qs, qe, ss, se;
                        if (!pssm_ungapped_two_hit_extend(
                                pssm_32, q_len, q_pos, s_seq, s_len, s_pos,
                                (uint32_t)(diff - 2), x_drop_ungap, &u_score, &qs, &qe, &ss, &se)) {
                            diag32[d] = (g_s << 1);
                            continue;
                        }
                        diag32[d] = ((int32_t)se << 1) | 1;
                        if (u_score >= ungapped_cutoff) {
                            if (total_hits < max_hits) {
                                DeltaRawHit h = { oid, qs, qe, ss, se, (qs + qe) >> 1, (ss + se) >> 1, u_score };
                                out_hits[total_hits] = h;
                            }
                            ++total_hits;
                        }
                        continue;
                    }
                    int32_t u_score;
                    uint32_t qs, qe, ss, se;
                    pssm_ungapped_two_hit_extend(
                        pssm_32, q_len, q_pos, s_seq, s_len, s_pos,
                        0u, x_drop_ungap, &u_score, &qs, &qe, &ss, &se);
                    diag32[d] = ((int32_t)se << 1) | 1;
                    if (u_score >= ungapped_cutoff) {
                        if (total_hits < max_hits) {
                            DeltaRawHit h = { oid, qs, qe, ss, se, (qs + qe) >> 1, (ss + se) >> 1, u_score };
                            out_hits[total_hits] = h;
                        }
                        ++total_hits;
                    }
                }
            }
        }
        a0 = a1;
        a1 = a2;
    }
    free(diag32);
    return total_hits;
}

uint32_t delta_fast_scan_pssm_chunk(
    const uint8_t  * __restrict subj_concat,
    const uint32_t * __restrict subj_offsets,
    const uint32_t * __restrict subj_lens,
    uint32_t        oid_begin,
    uint32_t        oid_end,
    const int8_t   * __restrict pssm_32,
    uint32_t        q_len,
    const uint32_t * __restrict cell_8000,
    const uint16_t * __restrict overflow_u16,
    int32_t         window_size,
    int32_t         x_drop_ungap,
    int32_t         ungapped_cutoff,
    uint16_t       * __restrict diag16,
    uint32_t        diag_size,
    DeltaRawHit     * __restrict out_hits,
    uint32_t        max_hits
) {
    if (oid_begin >= oid_end || q_len < 3u) return 0u;

    int32_t win = window_size > 0 ? window_size : 0;
    uint32_t diag_mask = diag_size - 1u;
    uint32_t init_base = (uint32_t)win + 128u;
    uint32_t s_base = init_base;
    memset(diag16, 0, (size_t)diag_size * sizeof(uint16_t));
    uint32_t total_hits = 0u;

    for (uint32_t oid = oid_begin; oid < oid_end; ++oid) {
        uint32_t s_len = subj_lens[oid];
        if (s_len < 3u) continue;
        const uint8_t *s_seq = subj_concat + subj_offsets[oid];

        if (__builtin_expect(s_len >= 28000u || win > 512, 0)) {
            total_hits = fast_scan_giant_subject_i32(
                s_seq, s_len, oid, pssm_32, q_len, cell_8000, overflow_u16,
                win, x_drop_ungap, ungapped_cutoff, diag_size, out_hits, max_hits, total_hits);
            continue;
        }

        if (__builtin_expect(s_base + s_len + (uint32_t)win + 64u > 32700u, 0)) {
            memset(diag16, 0, (size_t)diag_size * sizeof(uint16_t));
            s_base = init_base;
        }

        uint32_t s_end = s_len - 2u;
        uint8_t a0 = s_seq[0];
        uint8_t a1 = s_seq[1];
        if (__builtin_expect(win > 0, 1)) {
            uint32_t win2 = (uint32_t)win << 1;
            for (uint32_t s_pos = 0; s_pos < s_end; ++s_pos) {
                uint8_t a2 = s_seq[s_pos + 2u];
                if (__builtin_expect((a0 < 20u) & (a1 < 20u) & (a2 < 20u), 1)) {
                    uint32_t code = (uint32_t)MUL400[a0] + (uint32_t)MUL20[a1] + (uint32_t)a2;
                    uint32_t cell = cell_8000[code];
                    if (cell != 0u) {
                        uint32_t g_s2 = (s_base + s_pos) << 1;
                        if (__builtin_expect((cell & 0x80000000u) == 0u, 1)) {
                            total_hits = fast_handle_qpos_u16_twohit(
                                pssm_32, q_len, cell - 1u, s_seq, s_len, s_pos, oid,
                                s_base, g_s2, win2, x_drop_ungap, ungapped_cutoff,
                                diag16, diag_mask, out_hits, max_hits, total_hits);
                        } else if ((cell & 0x40000000u) == 0u) {
                            total_hits = fast_handle_qpos_u16_twohit(
                                pssm_32, q_len, cell & 0x7FFFu, s_seq, s_len, s_pos, oid,
                                s_base, g_s2, win2, x_drop_ungap, ungapped_cutoff,
                                diag16, diag_mask, out_hits, max_hits, total_hits);
                            total_hits = fast_handle_qpos_u16_twohit(
                                pssm_32, q_len, (cell >> 15) & 0x7FFFu, s_seq, s_len, s_pos, oid,
                                s_base, g_s2, win2, x_drop_ungap, ungapped_cutoff,
                                diag16, diag_mask, out_hits, max_hits, total_hits);
                        } else {
                            uint32_t cnt = (cell >> 16) & 0x3FFFu;
                            const uint16_t *ov = overflow_u16 + (cell & 0xFFFFu);
                            for (uint32_t k = 0; k < cnt; ++k) {
                                total_hits = fast_handle_qpos_u16_twohit(
                                    pssm_32, q_len, (uint32_t)ov[k], s_seq, s_len, s_pos, oid,
                                    s_base, g_s2, win2, x_drop_ungap, ungapped_cutoff,
                                    diag16, diag_mask, out_hits, max_hits, total_hits);
                            }
                        }
                    }
                }
                a0 = a1;
                a1 = a2;
            }
        } else {
            for (uint32_t s_pos = 0; s_pos < s_end; ++s_pos) {
                uint8_t a2 = s_seq[s_pos + 2u];
                if (__builtin_expect((a0 < 20u) & (a1 < 20u) & (a2 < 20u), 1)) {
                    uint32_t code = (uint32_t)MUL400[a0] + (uint32_t)MUL20[a1] + (uint32_t)a2;
                    uint32_t cell = cell_8000[code];
                    if (cell != 0u) {
                        uint32_t g_s = s_base + s_pos;
                        if (__builtin_expect((cell & 0x80000000u) == 0u, 1)) {
                            total_hits = fast_handle_qpos_u16(
                                pssm_32, q_len, cell - 1u, s_seq, s_len, s_pos, oid,
                                s_base, g_s, win, x_drop_ungap, ungapped_cutoff,
                                diag16, diag_mask, out_hits, max_hits, total_hits);
                        } else if ((cell & 0x40000000u) == 0u) {
                            total_hits = fast_handle_qpos_u16(
                                pssm_32, q_len, cell & 0x7FFFu, s_seq, s_len, s_pos, oid,
                                s_base, g_s, win, x_drop_ungap, ungapped_cutoff,
                                diag16, diag_mask, out_hits, max_hits, total_hits);
                            total_hits = fast_handle_qpos_u16(
                                pssm_32, q_len, (cell >> 15) & 0x7FFFu, s_seq, s_len, s_pos, oid,
                                s_base, g_s, win, x_drop_ungap, ungapped_cutoff,
                                diag16, diag_mask, out_hits, max_hits, total_hits);
                        } else {
                            uint32_t cnt = (cell >> 16) & 0x3FFFu;
                            const uint16_t *ov = overflow_u16 + (cell & 0xFFFFu);
                            for (uint32_t k = 0; k < cnt; ++k) {
                                total_hits = fast_handle_qpos_u16(
                                    pssm_32, q_len, (uint32_t)ov[k], s_seq, s_len, s_pos, oid,
                                    s_base, g_s, win, x_drop_ungap, ungapped_cutoff,
                                    diag16, diag_mask, out_hits, max_hits, total_hits);
                            }
                        }
                    }
                }
                a0 = a1;
                a1 = a2;
            }
        }
        s_base += s_len + (uint32_t)win + 64u;
    }
    return total_hits;
}

static inline uint32_t fast_group_handle_u16_twohit(
    const int8_t *const * __restrict pssm_ptrs,
    const uint32_t      * __restrict q_lens,
    const int32_t       * __restrict ungapped_cutoffs,
    const uint32_t      * __restrict diag_offsets,
    const uint32_t      * __restrict diag_masks,
    uint32_t             packed15,
    const uint8_t       * __restrict s_seq,
    uint32_t             s_len,
    uint32_t             s_pos,
    uint32_t             oid,
    uint32_t             s_base,
    uint32_t             g_s2,
    uint32_t             win2,
    int32_t              x_drop_ungap,
    uint16_t            * __restrict diag_pool_u16,
    DeltaGroupHit        * __restrict out_hits,
    uint32_t             max_hits,
    uint32_t             total_hits
) {
    uint32_t m     = packed15 >> 12;
    uint32_t q_pos = packed15 & 0xFFFu;
    uint16_t *diag16 = diag_pool_u16 + diag_offsets[m];
    uint32_t d = (q_pos - s_pos) & diag_masks[m];
    uint32_t ent = (uint32_t)diag16[d];
    uint32_t udiff = g_s2 - ent;
    if (__builtin_expect(udiff > win2, 1)) {
        if (__builtin_expect((ent & 1u) == 0u || g_s2 + 1u >= ent, 1)) {
            diag16[d] = (uint16_t)g_s2;
        }
        return total_hits;
    }
    if (__builtin_expect((ent & 1u) != 0u, 0)) {
        diag16[d] = (uint16_t)g_s2;
        return total_hits;
    }
    if (udiff < 6u) return total_hits;

    int32_t u_score;
    uint32_t qs, qe, ss, se;
    if (!pssm_ungapped_two_hit_extend(
            pssm_ptrs[m], q_lens[m], q_pos, s_seq, s_len, s_pos,
            (udiff >> 1) - 2u, x_drop_ungap, &u_score, &qs, &qe, &ss, &se)) {
        diag16[d] = (uint16_t)g_s2;
        return total_hits;
    }
    diag16[d] = (uint16_t)(((s_base + se) << 1) | 1u);
    if (u_score >= ungapped_cutoffs[m]) {
        if (total_hits < max_hits) {
            DeltaGroupHit h;
            h.q_idx = m; h.subj_oid = oid;
            h.q_start = qs; h.q_end = qe;
            h.s_start = ss; h.s_end = se;
            h.seed_q = (qs + qe) >> 1; h.seed_s = (ss + se) >> 1;
            h.score = u_score; h._pad = 0;
            out_hits[total_hits] = h;
        }
        ++total_hits;
    }
    return total_hits;
}

static inline uint32_t fast_group_handle_u16(
    const int8_t *const * __restrict pssm_ptrs,
    const uint32_t      * __restrict q_lens,
    const int32_t       * __restrict ungapped_cutoffs,
    const uint32_t      * __restrict diag_offsets,
    const uint32_t      * __restrict diag_masks,
    uint32_t             packed15,
    const uint8_t       * __restrict s_seq,
    uint32_t             s_len,
    uint32_t             s_pos,
    uint32_t             oid,
    uint32_t             s_base,
    uint32_t             g_s,
    int32_t              win,
    int32_t              x_drop_ungap,
    uint16_t            * __restrict diag_pool_u16,
    DeltaGroupHit        * __restrict out_hits,
    uint32_t             max_hits,
    uint32_t             total_hits
) {
    uint32_t m     = packed15 >> 12;
    uint32_t q_pos = packed15 & 0xFFFu;
    uint16_t *diag16 = diag_pool_u16 + diag_offsets[m];
    uint32_t d = (q_pos - s_pos) & diag_masks[m];
    uint16_t ent = diag16[d];
    int32_t last_g = (int32_t)(ent >> 1);

    if (ent & 1u) {
        if ((int32_t)g_s < last_g) return total_hits;
        diag16[d] = (uint16_t)(g_s << 1);
        if (win > 0) return total_hits;
    } else if (win > 0) {
        int32_t diff = (int32_t)g_s - last_g;
        if (diff > win) {
            diag16[d] = (uint16_t)(g_s << 1);
            return total_hits;
        }
        if (diff < 3) return total_hits;
        int32_t u_score;
        uint32_t qs, qe, ss, se;
        if (!pssm_ungapped_two_hit_extend(
                pssm_ptrs[m], q_lens[m], q_pos, s_seq, s_len, s_pos,
                (uint32_t)(diff - 2), x_drop_ungap, &u_score, &qs, &qe, &ss, &se)) {
            diag16[d] = (uint16_t)(g_s << 1);
            return total_hits;
        }
        diag16[d] = (uint16_t)(((s_base + se) << 1) | 1u);
        if (u_score >= ungapped_cutoffs[m]) {
            if (total_hits < max_hits) {
                DeltaGroupHit h;
                h.q_idx = m; h.subj_oid = oid;
                h.q_start = qs; h.q_end = qe;
                h.s_start = ss; h.s_end = se;
                h.seed_q = (qs + qe) >> 1; h.seed_s = (ss + se) >> 1;
                h.score = u_score; h._pad = 0;
                out_hits[total_hits] = h;
            }
            ++total_hits;
        }
        return total_hits;
    }

    int32_t u_score;
    uint32_t qs, qe, ss, se;
    pssm_ungapped_two_hit_extend(
        pssm_ptrs[m], q_lens[m], q_pos, s_seq, s_len, s_pos,
        0u, x_drop_ungap, &u_score, &qs, &qe, &ss, &se);
    diag16[d] = (uint16_t)(((s_base + se) << 1) | 1u);
    if (u_score >= ungapped_cutoffs[m]) {
        if (total_hits < max_hits) {
            DeltaGroupHit h;
            h.q_idx = m; h.subj_oid = oid;
            h.q_start = qs; h.q_end = qe;
            h.s_start = ss; h.s_end = se;
            h.seed_q = (qs + qe) >> 1; h.seed_s = (ss + se) >> 1;
            h.score = u_score; h._pad = 0;
            out_hits[total_hits] = h;
        }
        ++total_hits;
    }
    return total_hits;
}

static uint32_t fast_group_giant_i32(
    const uint8_t       * __restrict s_seq,
    uint32_t             s_len,
    uint32_t             oid,
    const int8_t *const * __restrict pssm_ptrs,
    const uint32_t      * __restrict q_lens,
    const int32_t       * __restrict ungapped_cutoffs,
    const uint32_t      * __restrict diag_offsets,
    const uint32_t      * __restrict diag_masks,
    uint32_t             diag_pool_len,
    const uint32_t      * __restrict cell_8000,
    const uint16_t      * __restrict overflow_u16,
    int32_t              win,
    int32_t              x_drop_ungap,
    DeltaGroupHit        * __restrict out_hits,
    uint32_t             max_hits,
    uint32_t             total_hits
) {
    int32_t *diag32 = (int32_t *)malloc((size_t)diag_pool_len * sizeof(int32_t));
    if (!diag32) return total_hits;
    int32_t init_val = (-1000 - win) << 1;
    for (uint32_t i = 0; i < diag_pool_len; ++i) diag32[i] = init_val;
    uint32_t s_end = s_len - 2u;
    uint8_t a0 = s_seq[0], a1 = s_seq[1];
    for (uint32_t s_pos = 0; s_pos < s_end; ++s_pos) {
        uint8_t a2 = s_seq[s_pos + 2u];
        if (__builtin_expect((a0 < 20u) & (a1 < 20u) & (a2 < 20u), 1)) {
            uint32_t code = (uint32_t)MUL400[a0] + (uint32_t)MUL20[a1] + (uint32_t)a2;
            uint32_t cell = cell_8000[code];
            if (cell != 0u) {
                uint32_t ebuf[2];
                uint32_t cnt = 0u;
                const uint16_t *ov_ptr = NULL;
                if ((cell & 0x80000000u) == 0u)      { ebuf[0] = cell - 1u; cnt = 1u; }
                else if ((cell & 0x40000000u) == 0u) { ebuf[0] = cell & 0x7FFFu; ebuf[1] = (cell >> 15) & 0x7FFFu; cnt = 2u; }
                else                                 { cnt = (cell >> 16) & 0x3FFFu; ov_ptr = overflow_u16 + (cell & 0xFFFFu); }
                int32_t g_s = (int32_t)s_pos;
                for (uint32_t k = 0; k < cnt; ++k) {
                    uint32_t p15 = ov_ptr ? (uint32_t)ov_ptr[k] : ebuf[k];
                    uint32_t m = p15 >> 12;
                    uint32_t q_pos = p15 & 0xFFFu;
                    int32_t *dl = diag32 + diag_offsets[m];
                    uint32_t d = (q_pos - s_pos) & diag_masks[m];
                    int32_t ent = dl[d];
                    int32_t last_g = ent >> 1;
                    if (ent & 1) {
                        if (g_s < last_g) continue;
                        dl[d] = (g_s << 1);
                        if (win > 0) continue;
                    } else if (win > 0) {
                        int32_t diff = g_s - last_g;
                        if (diff > win) { dl[d] = (g_s << 1); continue; }
                        if (diff < 3) continue;
                        int32_t u_score; uint32_t qs, qe, ss, se;
                        if (!pssm_ungapped_two_hit_extend(
                                pssm_ptrs[m], q_lens[m], q_pos, s_seq, s_len, s_pos,
                                (uint32_t)(diff - 2), x_drop_ungap, &u_score, &qs, &qe, &ss, &se)) {
                            dl[d] = (g_s << 1); continue;
                        }
                        dl[d] = ((int32_t)se << 1) | 1;
                        if (u_score >= ungapped_cutoffs[m]) {
                            if (total_hits < max_hits) {
                                DeltaGroupHit h = { m, oid, qs, qe, ss, se, (qs + qe) >> 1, (ss + se) >> 1, u_score, 0 };
                                out_hits[total_hits] = h;
                            }
                            ++total_hits;
                        }
                        continue;
                    }
                    int32_t u_score; uint32_t qs, qe, ss, se;
                    pssm_ungapped_two_hit_extend(
                        pssm_ptrs[m], q_lens[m], q_pos, s_seq, s_len, s_pos,
                        0u, x_drop_ungap, &u_score, &qs, &qe, &ss, &se);
                    dl[d] = ((int32_t)se << 1) | 1;
                    if (u_score >= ungapped_cutoffs[m]) {
                        if (total_hits < max_hits) {
                            DeltaGroupHit h = { m, oid, qs, qe, ss, se, (qs + qe) >> 1, (ss + se) >> 1, u_score, 0 };
                            out_hits[total_hits] = h;
                        }
                        ++total_hits;
                    }
                }
            }
        }
        a0 = a1; a1 = a2;
    }
    free(diag32);
    return total_hits;
}

uint32_t delta_fast_scan_pssm_group_chunk(
    const uint8_t       * __restrict subj_concat,
    const uint32_t      * __restrict subj_offsets,
    const uint32_t      * __restrict subj_lens,
    uint32_t             oid_begin,
    uint32_t             oid_end,
    uint32_t             num_members,
    const int8_t *const * __restrict pssm_ptrs,
    const uint32_t      * __restrict q_lens,
    const int32_t       * __restrict ungapped_cutoffs,
    const uint32_t      * __restrict diag_offsets,
    const uint32_t      * __restrict diag_masks,
    const uint32_t      * __restrict cell_8000,
    const uint16_t      * __restrict overflow_u16,
    int32_t              window_size,
    int32_t              x_drop_ungap,
    uint16_t            * __restrict diag_pool_u16,
    uint32_t             diag_pool_len,
    DeltaGroupHit        * __restrict out_hits,
    uint32_t             max_hits
) {
    if (oid_begin >= oid_end || num_members == 0u) return 0u;
    int32_t win = window_size > 0 ? window_size : 0;
    uint32_t init_base = (uint32_t)win + 128u;
    uint32_t s_base = init_base;
    memset(diag_pool_u16, 0, (size_t)diag_pool_len * sizeof(uint16_t));
    uint32_t total_hits = 0u;

    for (uint32_t oid = oid_begin; oid < oid_end; ++oid) {
        uint32_t s_len = subj_lens[oid];
        if (s_len < 3u) continue;
        const uint8_t *s_seq = subj_concat + subj_offsets[oid];

        if (__builtin_expect(s_len >= 28000u || win > 512, 0)) {
            total_hits = fast_group_giant_i32(
                s_seq, s_len, oid, pssm_ptrs, q_lens, ungapped_cutoffs,
                diag_offsets, diag_masks, diag_pool_len, cell_8000, overflow_u16,
                win, x_drop_ungap, out_hits, max_hits, total_hits);
            continue;
        }

        if (__builtin_expect(s_base + s_len + (uint32_t)win + 64u > 32700u, 0)) {
            memset(diag_pool_u16, 0, (size_t)diag_pool_len * sizeof(uint16_t));
            s_base = init_base;
        }

        uint32_t s_end = s_len - 2u;
        uint8_t a0 = s_seq[0];
        uint8_t a1 = s_seq[1];
        if (__builtin_expect(win > 0, 1)) {
            uint32_t win2 = (uint32_t)win << 1;
            for (uint32_t s_pos = 0; s_pos < s_end; ++s_pos) {
                uint8_t a2 = s_seq[s_pos + 2u];
                if (__builtin_expect((a0 < 20u) & (a1 < 20u) & (a2 < 20u), 1)) {
                    uint32_t code = (uint32_t)MUL400[a0] + (uint32_t)MUL20[a1] + (uint32_t)a2;
                    uint32_t cell = cell_8000[code];
                    if (cell != 0u) {
                        uint32_t g_s2 = (s_base + s_pos) << 1;
                        if ((cell & 0x80000000u) == 0u) {
                            total_hits = fast_group_handle_u16_twohit(
                                pssm_ptrs, q_lens, ungapped_cutoffs, diag_offsets, diag_masks,
                                cell - 1u, s_seq, s_len, s_pos, oid, s_base, g_s2,
                                win2, x_drop_ungap, diag_pool_u16, out_hits, max_hits, total_hits);
                        } else if ((cell & 0x40000000u) == 0u) {
                            total_hits = fast_group_handle_u16_twohit(
                                pssm_ptrs, q_lens, ungapped_cutoffs, diag_offsets, diag_masks,
                                cell & 0x7FFFu, s_seq, s_len, s_pos, oid, s_base, g_s2,
                                win2, x_drop_ungap, diag_pool_u16, out_hits, max_hits, total_hits);
                            total_hits = fast_group_handle_u16_twohit(
                                pssm_ptrs, q_lens, ungapped_cutoffs, diag_offsets, diag_masks,
                                (cell >> 15) & 0x7FFFu, s_seq, s_len, s_pos, oid, s_base, g_s2,
                                win2, x_drop_ungap, diag_pool_u16, out_hits, max_hits, total_hits);
                        } else {
                            uint32_t cnt = (cell >> 16) & 0x3FFFu;
                            const uint16_t *ov = overflow_u16 + (cell & 0xFFFFu);
                            for (uint32_t k = 0; k < cnt; ++k) {
                                total_hits = fast_group_handle_u16_twohit(
                                    pssm_ptrs, q_lens, ungapped_cutoffs, diag_offsets, diag_masks,
                                    (uint32_t)ov[k], s_seq, s_len, s_pos, oid, s_base, g_s2,
                                    win2, x_drop_ungap, diag_pool_u16, out_hits, max_hits, total_hits);
                            }
                        }
                    }
                }
                a0 = a1;
                a1 = a2;
            }
        } else {
            for (uint32_t s_pos = 0; s_pos < s_end; ++s_pos) {
                uint8_t a2 = s_seq[s_pos + 2u];
                if (__builtin_expect((a0 < 20u) & (a1 < 20u) & (a2 < 20u), 1)) {
                    uint32_t code = (uint32_t)MUL400[a0] + (uint32_t)MUL20[a1] + (uint32_t)a2;
                    uint32_t cell = cell_8000[code];
                    if (cell != 0u) {
                        uint32_t g_s = s_base + s_pos;
                        if ((cell & 0x80000000u) == 0u) {
                            total_hits = fast_group_handle_u16(
                                pssm_ptrs, q_lens, ungapped_cutoffs, diag_offsets, diag_masks,
                                cell - 1u, s_seq, s_len, s_pos, oid, s_base, g_s,
                                win, x_drop_ungap, diag_pool_u16, out_hits, max_hits, total_hits);
                        } else if ((cell & 0x40000000u) == 0u) {
                            total_hits = fast_group_handle_u16(
                                pssm_ptrs, q_lens, ungapped_cutoffs, diag_offsets, diag_masks,
                                cell & 0x7FFFu, s_seq, s_len, s_pos, oid, s_base, g_s,
                                win, x_drop_ungap, diag_pool_u16, out_hits, max_hits, total_hits);
                            total_hits = fast_group_handle_u16(
                                pssm_ptrs, q_lens, ungapped_cutoffs, diag_offsets, diag_masks,
                                (cell >> 15) & 0x7FFFu, s_seq, s_len, s_pos, oid, s_base, g_s,
                                win, x_drop_ungap, diag_pool_u16, out_hits, max_hits, total_hits);
                        } else {
                            uint32_t cnt = (cell >> 16) & 0x3FFFu;
                            const uint16_t *ov = overflow_u16 + (cell & 0xFFFFu);
                            for (uint32_t k = 0; k < cnt; ++k) {
                                total_hits = fast_group_handle_u16(
                                    pssm_ptrs, q_lens, ungapped_cutoffs, diag_offsets, diag_masks,
                                    (uint32_t)ov[k], s_seq, s_len, s_pos, oid, s_base, g_s,
                                    win, x_drop_ungap, diag_pool_u16, out_hits, max_hits, total_hits);
                            }
                        }
                    }
                }
                a0 = a1;
                a1 = a2;
            }
        }
        s_base += s_len + (uint32_t)win + 64u;
    }
    return total_hits;
}

/* Thread-local reusable scratch for fast zero-allocation C11 banded PSSM traceback */
typedef struct {
    int32_t *h_prev;
    int32_t *e_prev;
    int32_t *h_cur;
    int32_t *e_cur;
    size_t   row_cap;
    uint8_t *tb_buf;
    size_t   tb_cap;
    size_t  *row_jlo;
    size_t  *row_off;
    size_t   q_cap;
} TbScratch;

static _Thread_local TbScratch g_tb = {0};

static int tb_ensure_row(size_t need) {
    if (need <= g_tb.row_cap) return 0;
    size_t ncap = need < 256 ? 256 : need * 2;
    int32_t *hp = (int32_t *)realloc(g_tb.h_prev, ncap * sizeof(int32_t));
    int32_t *ep = (int32_t *)realloc(g_tb.e_prev, ncap * sizeof(int32_t));
    int32_t *hc = (int32_t *)realloc(g_tb.h_cur,  ncap * sizeof(int32_t));
    int32_t *ec = (int32_t *)realloc(g_tb.e_cur,  ncap * sizeof(int32_t));
    if (!hp || !ep || !hc || !ec) return -1;
    g_tb.h_prev = hp; g_tb.e_prev = ep; g_tb.h_cur = hc; g_tb.e_cur = ec;
    g_tb.row_cap = ncap;
    return 0;
}

static int tb_ensure_tb(size_t need) {
    if (need <= g_tb.tb_cap) return 0;
    size_t ncap = need < 65536 ? 65536 : need * 2;
    uint8_t *p = (uint8_t *)realloc(g_tb.tb_buf, ncap);
    if (!p) return -1;
    g_tb.tb_buf = p;
    g_tb.tb_cap = ncap;
    return 0;
}

static int tb_ensure_q(size_t need) {
    if (need <= g_tb.q_cap) return 0;
    size_t ncap = need < 1024 ? 1024 : need * 2;
    size_t *jl = (size_t *)realloc(g_tb.row_jlo, ncap * sizeof(size_t));
    size_t *ro = (size_t *)realloc(g_tb.row_off, ncap * sizeof(size_t));
    if (!jl || !ro) return -1;
    g_tb.row_jlo = jl; g_tb.row_off = ro;
    g_tb.q_cap = ncap;
    return 0;
}

int32_t delta_c_pssm_half_traceback(
    const int8_t  * __restrict pssm_32,
    int32_t        q_len_total,
    int32_t        seed_q,
    const uint8_t * __restrict s_seq,
    int32_t        s_len_total,
    int32_t        seed_s,
    int32_t        dir,
    int32_t        gap_open,
    int32_t        gap_extend,
    int32_t        x_drop_final,
    uint8_t       * __restrict out_ops,
    int32_t        out_ops_cap,
    int32_t       *out_ops_len,
    int32_t       *out_best_i,
    int32_t       *out_best_j
) {
    *out_ops_len = 0;
    *out_best_i  = 0;
    *out_best_j  = 0;
    int32_t q_len = (dir > 0) ? (q_len_total - seed_q) : seed_q;
    int32_t s_len = (dir > 0) ? (s_len_total - seed_s) : seed_s;
    if (q_len <= 0 || s_len <= 0) return 0;

    if (tb_ensure_row((size_t)s_len + 4) != 0 ||
        tb_ensure_q((size_t)q_len + 4) != 0 ||
        tb_ensure_tb((size_t)s_len + 64) != 0) {
        return 0;
    }

    int32_t g_oe = gap_open + gap_extend;
    int32_t best = 0;
    int32_t best_i = 0;
    int32_t best_j = 0;

    int32_t j_lo = 0;
    int32_t j_hi = 0;
    g_tb.row_jlo[0] = 0;
    g_tb.row_off[0] = 0;
    g_tb.h_prev[0] = 0;
    g_tb.e_prev[0] = DELTA_NEG_INF;
    g_tb.tb_buf[0] = 0;
    size_t tb_len = 1;

    for (int32_t j = 1; j <= s_len; ++j) {
        int32_t sc = -(gap_open + j * gap_extend);
        if (sc < -x_drop_final) break;
        g_tb.h_prev[j] = sc;
        g_tb.e_prev[j] = DELTA_NEG_INF;
        g_tb.tb_buf[tb_len++] = (uint8_t)(2u | (j > 1 ? 8u : 0u));
        j_hi = j;
    }

    for (int32_t i = 1; i <= q_len; ++i) {
        int32_t qi = (dir > 0) ? (seed_q + i - 1) : (seed_q - i);
        const int8_t *pssm_row = pssm_32 + (size_t)qi * DELTA_PSSM_STRIDE;
        int32_t row_cutoff = best - x_drop_final;
        int32_t prev_lo = j_lo;
        int32_t prev_hi = j_hi;

        if (tb_len + (size_t)(s_len - prev_lo + 4) > g_tb.tb_cap) {
            if (tb_ensure_tb(tb_len + (size_t)(s_len - prev_lo + 4)) != 0) break;
        }

        int32_t * __restrict h_prev = g_tb.h_prev;
        int32_t * __restrict e_prev = g_tb.e_prev;
        int32_t * __restrict h_cur  = g_tb.h_cur;
        int32_t * __restrict e_cur  = g_tb.e_cur;
        uint8_t * __restrict tb_row = g_tb.tb_buf + tb_len;

        int32_t f = DELTA_NEG_INF;
        uint8_t f_ext_flag = 0;
        int32_t first_ok = s_len + 1;
        int32_t last_ok = -1;
        int32_t cur_len = 0;
        int32_t prev_diag_h = DELTA_NEG_INF;
        int32_t j = prev_lo;

        if (j == 0) {
            prev_diag_h = h_prev[0];
            int32_t sc = -(gap_open + i * gap_extend);
            if (sc >= row_cutoff) {
                h_cur[0] = sc;
                e_cur[0] = sc;
                tb_row[0] = (uint8_t)(1u | (i > 1 ? 4u : 0u));
                f = sc - g_oe;
                f_ext_flag = 0;
                first_ok = 0;
                last_ok = 0;
            } else {
                h_cur[0] = DELTA_NEG_INF;
                e_cur[0] = DELTA_NEG_INF;
                tb_row[0] = 0;
                f = DELTA_NEG_INF;
                f_ext_flag = 0;
            }
            cur_len = 1;
            j = 1;
        }

        /* Fast branch-reduced interior loop: j in [max(prev_lo,1) .. min(prev_hi, s_len)] */
        int32_t j_mid_end = (prev_hi < s_len) ? prev_hi : s_len;
        if (dir > 0) {
            const uint8_t *s_base_p = s_seq + seed_s - 1;
            for (; j <= j_mid_end; ++j) {
                int32_t k = j - prev_lo;
                int32_t old_h = h_prev[k];
                int32_t old_e = e_prev[k];
                int32_t e_open = old_h - g_oe;
                int32_t e_ext  = old_e - gap_extend;
                int32_t e_val  = (e_ext > e_open) ? e_ext : e_open;
                uint8_t e_flag = (e_ext > e_open) ? 4u : 0u;

                int32_t d_val = (prev_diag_h > DELTA_NEG_INF / 2)
                              ? (prev_diag_h + (int32_t)pssm_row[s_base_p[j]])
                              : DELTA_NEG_INF;
                prev_diag_h = old_h;

                int32_t h_val;
                uint8_t h_src;
                if (d_val >= e_val && d_val >= f) { h_val = d_val; h_src = 0u; }
                else if (e_val >= f)              { h_val = e_val; h_src = 1u; }
                else                              { h_val = f;     h_src = 2u; }

                uint8_t code = h_src | e_flag | f_ext_flag;
                if (h_val > best) { best = h_val; best_i = i; best_j = j; }

                if (h_val >= row_cutoff) {
                    h_cur[cur_len] = h_val;
                    e_cur[cur_len] = e_val;
                    tb_row[cur_len] = code;
                    ++cur_len;
                    int32_t f_open = h_val - g_oe;
                    int32_t f_ext  = f - gap_extend;
                    if (f_ext > f_open) { f = f_ext; f_ext_flag = 8u; }
                    else                { f = f_open; f_ext_flag = 0u; }
                    if (last_ok < 0) first_ok = j;
                    last_ok = j;
                } else {
                    h_cur[cur_len] = DELTA_NEG_INF;
                    e_cur[cur_len] = DELTA_NEG_INF;
                    tb_row[cur_len] = code;
                    ++cur_len;
                    f = DELTA_NEG_INF;
                    f_ext_flag = 0;
                }
            }
        } else {
            const uint8_t *s_base_p = s_seq + seed_s;
            for (; j <= j_mid_end; ++j) {
                int32_t k = j - prev_lo;
                int32_t old_h = h_prev[k];
                int32_t old_e = e_prev[k];
                int32_t e_open = old_h - g_oe;
                int32_t e_ext  = old_e - gap_extend;
                int32_t e_val  = (e_ext > e_open) ? e_ext : e_open;
                uint8_t e_flag = (e_ext > e_open) ? 4u : 0u;

                int32_t d_val = (prev_diag_h > DELTA_NEG_INF / 2)
                              ? (prev_diag_h + (int32_t)pssm_row[s_base_p[-j]])
                              : DELTA_NEG_INF;
                prev_diag_h = old_h;

                int32_t h_val;
                uint8_t h_src;
                if (d_val >= e_val && d_val >= f) { h_val = d_val; h_src = 0u; }
                else if (e_val >= f)              { h_val = e_val; h_src = 1u; }
                else                              { h_val = f;     h_src = 2u; }

                uint8_t code = h_src | e_flag | f_ext_flag;
                if (h_val > best) { best = h_val; best_i = i; best_j = j; }

                if (h_val >= row_cutoff) {
                    h_cur[cur_len] = h_val;
                    e_cur[cur_len] = e_val;
                    tb_row[cur_len] = code;
                    ++cur_len;
                    int32_t f_open = h_val - g_oe;
                    int32_t f_ext  = f - gap_extend;
                    if (f_ext > f_open) { f = f_ext; f_ext_flag = 8u; }
                    else                { f = f_open; f_ext_flag = 0u; }
                    if (last_ok < 0) first_ok = j;
                    last_ok = j;
                } else {
                    h_cur[cur_len] = DELTA_NEG_INF;
                    e_cur[cur_len] = DELTA_NEG_INF;
                    tb_row[cur_len] = code;
                    ++cur_len;
                    f = DELTA_NEG_INF;
                    f_ext_flag = 0;
                }
            }
        }

        /* Tail loop: j > prev_hi (first cell j == prev_hi + 1 may match via prev_diag_h) */
        for (; j <= s_len; ++j) {
            if (j > prev_hi + 1 && f < row_cutoff) break;
            uint8_t sa = (dir > 0) ? s_seq[seed_s + j - 1] : s_seq[seed_s - j];
            int32_t d_val = (j == prev_hi + 1 && prev_diag_h > DELTA_NEG_INF / 2)
                          ? (prev_diag_h + (int32_t)pssm_row[sa])
                          : DELTA_NEG_INF;
            prev_diag_h = DELTA_NEG_INF;

            int32_t h_val;
            uint8_t h_src;
            if (d_val >= DELTA_NEG_INF - g_oe && d_val >= f) { h_val = d_val; h_src = 0u; }
            else if (DELTA_NEG_INF - g_oe >= f)              { h_val = DELTA_NEG_INF - g_oe; h_src = 1u; }
            else                                                { h_val = f; h_src = 2u; }

            uint8_t code = h_src | f_ext_flag;
            if (h_val > best) { best = h_val; best_i = i; best_j = j; }

            if (h_val >= row_cutoff) {
                h_cur[cur_len] = h_val;
                e_cur[cur_len] = DELTA_NEG_INF - g_oe;
                tb_row[cur_len] = code;
                ++cur_len;
                int32_t f_open = h_val - g_oe;
                int32_t f_ext  = f - gap_extend;
                if (f_ext > f_open) { f = f_ext; f_ext_flag = 8u; }
                else                { f = f_open; f_ext_flag = 0u; }
                if (last_ok < 0) first_ok = j;
                last_ok = j;
            } else {
                h_cur[cur_len] = DELTA_NEG_INF;
                e_cur[cur_len] = DELTA_NEG_INF;
                tb_row[cur_len] = code;
                ++cur_len;
                f = DELTA_NEG_INF;
                f_ext_flag = 0;
                break;
            }
        }

        if (last_ok < 0) break;

        int32_t trim_start = first_ok - prev_lo;
        int32_t trim_len   = last_ok - first_ok + 1;
        if (trim_start == 0) {
            int32_t *th = g_tb.h_prev; g_tb.h_prev = g_tb.h_cur; g_tb.h_cur = th;
            int32_t *te = g_tb.e_prev; g_tb.e_prev = g_tb.e_cur; g_tb.e_cur = te;
        } else {
            memcpy(h_prev, h_cur + trim_start, (size_t)trim_len * sizeof(int32_t));
            memcpy(e_prev, e_cur + trim_start, (size_t)trim_len * sizeof(int32_t));
            memmove(tb_row, tb_row + trim_start, (size_t)trim_len);
        }
        g_tb.row_jlo[i] = (size_t)first_ok;
        g_tb.row_off[i] = tb_len;
        tb_len += (size_t)trim_len;
        j_lo = first_ok;
        j_hi = last_ok;
    }

    int32_t ci = best_i;
    int32_t cj = best_j;
    uint8_t state = 0;
    int32_t n_ops = 0;
    while (ci > 0 || cj > 0) {
        uint8_t code = g_tb.tb_buf[g_tb.row_off[ci] + ((size_t)cj - g_tb.row_jlo[ci])];
        if (state == 0) {
            uint8_t src = code & 3u;
            if (src == 0u) {
                if (n_ops < out_ops_cap) out_ops[n_ops] = 0u;
                ++n_ops;
                --ci; --cj;
            } else if (src == 1u) {
                state = 1u;
            } else {
                state = 2u;
            }
        } else if (state == 1u) {
            if (n_ops < out_ops_cap) out_ops[n_ops] = 1u;
            ++n_ops;
            --ci;
            if ((code & 4u) == 0u) state = 0u;
        } else {
            if (n_ops < out_ops_cap) out_ops[n_ops] = 2u;
            ++n_ops;
            --cj;
            if ((code & 8u) == 0u) state = 0u;
        }
    }

    if (dir > 0 && n_ops > 1 && n_ops <= out_ops_cap) {
        for (int32_t l = 0, r = n_ops - 1; l < r; ++l, --r) {
            uint8_t tmp = out_ops[l];
            out_ops[l] = out_ops[r];
            out_ops[r] = tmp;
        }
    }
    *out_ops_len = n_ops;
    *out_best_i  = best_i;
    *out_best_j  = best_j;
    return best;
}


/* ===== Stage-1 RPS-BLAST Scalar Kernels ===== */

void delta_rps_ungapped_xdrop_batch_scalar(
    const uint8_t *qseq,
    int32_t qlen,
    const int32_t *pssm,
    const int32_t *q_pos,
    const int32_t *db_pos,
    const int32_t *prof_start,
    const int32_t *prof_end,
    int32_t n,
    int32_t xdrop,
    DeltaRpsUngapResult *out
) {
    for (int32_t k = 0; k < n; k++) {
        int32_t q0 = q_pos[k];
        int32_t s0 = db_pos[k];
        int32_t ps = prof_start[k];
        int32_t pe = prof_end[k];

        /* Left extension starting at (q0, s0) inclusive */
        int32_t score = 0;
        int32_t best_l = 0;
        int32_t best_ql = q0 + 1;
        int32_t best_sl = s0 + 1;

        int32_t qi = q0;
        int32_t si = s0;
        while (qi >= 0 && si >= ps) {
            uint8_t aa = qseq[qi];
            score += pssm[(size_t)si * DELTA_RPS_AA_SIZE + aa];
            if (score > best_l) {
                best_l = score;
                best_ql = qi;
                best_sl = si;
            } else if (score < best_l - xdrop) {
                break;
            }
            qi--;
            si--;
        }

        /* Right extension starting at (q0 + 1, s0 + 1) */
        score = best_l;
        int32_t best = best_l;
        int32_t best_qr = q0;
        int32_t best_sr = s0;

        qi = q0 + 1;
        si = s0 + 1;
        while (qi < qlen && si < pe) {
            uint8_t aa = qseq[qi];
            score += pssm[(size_t)si * DELTA_RPS_AA_SIZE + aa];
            if (score > best) {
                best = score;
                best_qr = qi;
                best_sr = si;
            } else if (score < best - xdrop) {
                break;
            }
            qi++;
            si++;
        }

        out[k].score   = best;
        out[k].q_start = best_ql;
        out[k].q_end   = best_qr;
        out[k].s_start = best_sl;
        out[k].s_end   = best_sr;
    }
}

DeltaRpsGapResult delta_rps_gapped_pssm_xdrop_scalar(
    const uint8_t *qseq,
    int32_t qlen,
    const int32_t *prof_pssm,
    int32_t slen,
    int32_t q_start,
    int32_t s_start,
    int32_t dir,
    int32_t gap_open,
    int32_t gap_extend,
    int32_t xdrop,
    int32_t *prev_h,
    int32_t *curr_h,
    int32_t *prev_e,
    int32_t *curr_e
) {
    DeltaRpsGapResult res = {0, 0, 0};
    int32_t max_i = (dir >= 0) ? (qlen - q_start) : q_start;
    int32_t max_j = (dir >= 0) ? (slen - s_start) : s_start;
    if (max_i <= 0 || max_j <= 0) return res;

    int32_t gap_oe = gap_open + gap_extend;
    int32_t best_score = 0;
    int32_t best_i = 0;
    int32_t best_j = 0;

    /* Row 0 initialization: H[0][0] = 0, H[0][j] = -(gap_open + gap_extend * j) */
    prev_h[0] = 0;
    prev_e[0] = DELTA_NEG_INF;
    int32_t j_lo = 0;
    int32_t j_hi = 0;
    for (int32_t j = 1; j <= max_j; j++) {
        int32_t v = -(gap_open + gap_extend * j);
        if (v < -xdrop) break;
        prev_h[j] = v;
        prev_e[j] = DELTA_NEG_INF;
        j_hi = j;
    }

    for (int32_t i = 1; i <= max_i; i++) {
        int32_t q_idx = (dir >= 0) ? (q_start + i - 1) : (q_start - i);
        uint8_t q_aa = qseq[q_idx];

        int32_t next_j_lo = max_j + 1;
        int32_t next_j_hi = -1;
        int32_t f_val = DELTA_NEG_INF;

        /* j = 0 column if j_lo == 0 */
        int32_t j_start = j_lo;
        if (j_start == 0) {
            int32_t h0 = -(gap_open + gap_extend * i);
            int32_t thresh = best_score - xdrop;
            if (h0 >= thresh) {
                curr_h[0] = h0;
                curr_e[0] = h0;
                f_val = h0 - gap_oe;
                next_j_lo = 0;
                next_j_hi = 0;
            } else {
                curr_h[0] = DELTA_NEG_INF;
                curr_e[0] = DELTA_NEG_INF;
                f_val = DELTA_NEG_INF;
            }
            j_start = 1;
        }

        int32_t j_limit = j_hi + 1;
        if (j_limit > max_j) j_limit = max_j;

        int32_t thresh = best_score - xdrop;
        for (int32_t j = j_start; j <= max_j; j++) {
            int32_t h_diag = (j - 1 >= j_lo && j - 1 <= j_hi) ? prev_h[j - 1] : DELTA_NEG_INF;
            int32_t s_idx = (dir >= 0) ? (s_start + j - 1) : (s_start - j);
            int32_t sub = prof_pssm[(size_t)s_idx * DELTA_RPS_AA_SIZE + q_aa];
            int32_t h_m = (h_diag > DELTA_NEG_INF / 2) ? (h_diag + sub) : DELTA_NEG_INF;

            int32_t e_val = DELTA_NEG_INF;
            if (j >= j_lo && j <= j_hi) {
                int32_t e1 = (prev_e[j] > DELTA_NEG_INF / 2) ? (prev_e[j] - gap_extend) : DELTA_NEG_INF;
                int32_t e2 = (prev_h[j] > DELTA_NEG_INF / 2) ? (prev_h[j] - gap_oe) : DELTA_NEG_INF;
                e_val = (e1 > e2) ? e1 : e2;
            }

            int32_t h = (h_m > e_val) ? h_m : e_val;
            if (f_val > h) h = f_val;

            if (h < thresh) {
                curr_h[j] = DELTA_NEG_INF;
                curr_e[j] = DELTA_NEG_INF;
                f_val = (f_val > DELTA_NEG_INF / 2) ? (f_val - gap_extend) : DELTA_NEG_INF;
                if (f_val < thresh) f_val = DELTA_NEG_INF;
                if (j > j_limit && f_val == DELTA_NEG_INF) break;
            } else {
                curr_h[j] = h;
                curr_e[j] = e_val;
                if (h > best_score) {
                    best_score = h;
                    best_i = i;
                    best_j = j;
                    thresh = best_score - xdrop;
                }
                int32_t f_open = h - gap_oe;
                int32_t f_ext = (f_val > DELTA_NEG_INF / 2) ? (f_val - gap_extend) : DELTA_NEG_INF;
                f_val = (f_open > f_ext) ? f_open : f_ext;
                if (j < next_j_lo) next_j_lo = j;
                next_j_hi = j;
            }
        }

        if (next_j_hi < next_j_lo) break;

        /* Swap row buffers */
        int32_t *tmp = prev_h; prev_h = curr_h; curr_h = tmp;
        tmp = prev_e; prev_e = curr_e; curr_e = tmp;
        j_lo = next_j_lo;
        j_hi = next_j_hi;
    }

    res.score = best_score;
    res.best_q = best_i;
    res.best_s = best_j;
    return res;
}

