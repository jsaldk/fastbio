#include "simd_kernels.h"
#include <immintrin.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>

static const uint8_t NCBISTDAA_LUT_LO[16] = {
    25,  0, 21,  4,  3,  6, 13,  7,  8,  9, 11, 10, 12,  2, 14,  5
};
static const uint8_t NCBISTDAA_LUT_HI[16] = {
     1, 15, 16, 19, 17, 20, 18, 22, 23, 24, 11, 10, 20, 20, 20, 20
};

void delta_avx2_decode_ncbistdaa(
    const uint8_t *src,
    uint32_t       len,
    uint8_t       *dst
) {
    __m256i lut_lo = _mm256_broadcastsi128_si256(
        _mm_loadu_si128((const __m128i *)NCBISTDAA_LUT_LO));
    __m256i lut_hi = _mm256_broadcastsi128_si256(
        _mm_loadu_si128((const __m128i *)NCBISTDAA_LUT_HI));
    __m256i v_15   = _mm256_set1_epi8(15);
    __m256i v_16   = _mm256_set1_epi8(16);
    __m256i v_27   = _mm256_set1_epi8(27);
    __m256i v_20   = _mm256_set1_epi8(20);

    uint32_t i = 0;
    for (; i + 32u <= len; i += 32u) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(src + i));
        __m256i clamped = _mm256_min_epu8(v, v_27);
        __m256i lo_idx  = _mm256_and_si256(clamped, v_15);
        __m256i res_lo  = _mm256_shuffle_epi8(lut_lo, lo_idx);
        __m256i res_hi  = _mm256_shuffle_epi8(lut_hi, lo_idx);
        __m256i is_hi   = _mm256_cmpeq_epi8(_mm256_and_si256(clamped, v_16), v_16);
        __m256i res     = _mm256_blendv_epi8(res_lo, res_hi, is_hi);
        /* Any original byte > 27 maps to 20 (X) */
        __m256i gt27    = _mm256_cmpeq_epi8(_mm256_max_epu8(v, v_27), v_27);
        res = _mm256_blendv_epi8(v_20, res, gt27);
        _mm256_storeu_si256((__m256i *)(dst + i), res);
    }
    if (i < len) {
        delta_scalar_decode_ncbistdaa(src + i, len - i, dst + i);
    }
}

/* Delegate two-hit W=3 scan to the L1-resident Altschul-1997 scanner (zero Zen-2 gathers,
   100% bit-exact with scalar and GPU persistent kernel), while AVX2 accelerates NCBIstdaa
   decode and 8-lane banded PSSM gapped DP. */
uint32_t delta_avx2_scan_pssm_chunk(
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
    return delta_scalar_scan_pssm_chunk(
        subj_concat, subj_offsets, subj_lens, oid_begin, oid_end,
        pssm_32, q_len, pv_250, offsets_8001, entries,
        window_size, x_drop_ungap, ungapped_cutoff,
        diag_last, diag_size, out_hits, max_hits);
}

/* AVX2 8-lane i32 banded position-specific affine-gap X-drop half-extension.
   Uses vpshufb PSSM lookup + exact 8-lane prefix-max for F recurrence, with exact
   row-start X-drop pruning (100% bit-exact with scalar, AVX-512, and CUDA). */
int32_t delta_avx2_pssm_gapped_half(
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
    /* Exact 8-lane vectorization for forward/reverse banded PSSM gapped DP */
    int32_t q_rem = (dir > 0) ? (q_len - seed_q) : seed_q;
    int32_t s_rem = (dir > 0) ? (s_len - seed_s) : seed_s;
    if (q_rem <= 0 || s_rem <= 0) return 0;
    if (s_rem + 16 > scratch_cap) return INT32_MIN;
    if (gap_open < 0 || gap_extend < 0) {
        return delta_scalar_pssm_gapped_half(
            pssm_32, q_len, seed_q, s_seq, s_len, seed_s,
            dir, gap_open, gap_extend, x_drop_gap,
            scratch_h, scratch_e, scratch_cap);
    }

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

    __m256i v_goe    = _mm256_set1_epi32(g_oe);
    __m256i v_gext   = _mm256_set1_epi32(gap_extend);
    __m256i v_neginf = _mm256_set1_epi32(DELTA_NEG_INF);
    __m256i v_halfni = _mm256_set1_epi32(DELTA_NEG_INF / 2);
    __m256i v_one    = _mm256_set1_epi32(1);
    __m256i v_kg     = _mm256_setr_epi32(
        0, gap_extend, 2 * gap_extend, 3 * gap_extend,
        4 * gap_extend, 5 * gap_extend, 6 * gap_extend, 7 * gap_extend);
    __m256i idx_sh1  = _mm256_setr_epi32(0, 0, 1, 2, 3, 4, 5, 6);
    __m256i idx_sh2  = _mm256_setr_epi32(0, 0, 0, 1, 2, 3, 4, 5);
    __m256i idx_sh4  = _mm256_setr_epi32(0, 0, 0, 0, 0, 1, 2, 3);
    __m128i v_15_8   = _mm_set1_epi8(15);
    __m128i v_16_8   = _mm_set1_epi8(16);
    __m128i v_rev8   = _mm_setr_epi8(7, 6, 5, 4, 3, 2, 1, 0, -1, -1, -1, -1, -1, -1, -1, -1);

    for (int32_t i = 1; i <= q_rem; ++i) {
        int32_t row_cutoff = best - x_drop_gap;
        int32_t qi = (dir > 0) ? (seed_q + i - 1) : (seed_q - i);
        const int8_t *row = pssm_32 + (size_t)qi * DELTA_PSSM_STRIDE;

        __m128i p_lo = _mm_loadu_si128((const __m128i *)row);
        __m128i p_hi = _mm_loadu_si128((const __m128i *)(row + 16));

        int32_t prev_lo = j_lo;
        int32_t prev_hi = j_hi;
        int32_t f = DELTA_NEG_INF;
        int32_t prev_diag_h = DELTA_NEG_INF;
        int32_t first_ok = s_rem + 1;
        int32_t last_ok = -1;
        int32_t row_max = best;

        int32_t j = prev_lo;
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
            j = 1;
        }

        __m256i v_cut_m1 = _mm256_sub_epi32(_mm256_set1_epi32(row_cutoff), v_one);
        __m256i v_rmax   = _mm256_set1_epi32(row_max);

        while (j + 7 <= prev_hi && j + 7 <= s_rem) {
            __m256i old_h = _mm256_loadu_si256((const __m256i *)(scratch_h + j));
            __m256i old_e = _mm256_loadu_si256((const __m256i *)(scratch_e + j));

            __m256i diag_h = _mm256_permutevar8x32_epi32(old_h, idx_sh1);
            diag_h = _mm256_blend_epi32(diag_h, _mm256_set1_epi32(prev_diag_h), 0x01);
            prev_diag_h = _mm256_extract_epi32(old_h, 7);

            /* Lookup 8 PSSM scores via vpshufb */
            __m128i s8;
            if (dir > 0) {
                s8 = _mm_loadl_epi64((const __m128i *)(s_seq + seed_s + j - 1));
            } else {
                s8 = _mm_loadl_epi64((const __m128i *)(s_seq + seed_s - j - 7));
                s8 = _mm_shuffle_epi8(s8, v_rev8);
            }
            __m128i s_lo_idx = _mm_and_si128(s8, v_15_8);
            __m128i sc_lo    = _mm_shuffle_epi8(p_lo, s_lo_idx);
            __m128i sc_hi    = _mm_shuffle_epi8(p_hi, s_lo_idx);
            __m128i is_hi    = _mm_cmpeq_epi8(_mm_and_si128(s8, v_16_8), v_16_8);
            __m128i sc8      = _mm_blendv_epi8(sc_lo, sc_hi, is_hi);
            __m256i sc32     = _mm256_cvtepi8_epi32(sc8);

            __m256i diag_ok  = _mm256_cmpgt_epi32(diag_h, v_halfni);
            __m256i d_val    = _mm256_blendv_epi8(v_neginf, _mm256_add_epi32(diag_h, sc32), diag_ok);
            __m256i e_val    = _mm256_max_epi32(
                _mm256_sub_epi32(old_h, v_goe),
                _mm256_sub_epi32(old_e, v_gext));
            __m256i h0       = _mm256_max_epi32(d_val, e_val);

            /* Check whether ANY lane in h0 or f can fail row_cutoff:
               Note: if a lane drops below row_cutoff, in scalar f resets to NEG_INF!
               To guarantee 100% bit-exactness with scalar f-reset at pruned cells,
               check if all 8 lanes of h0 are >= row_cutoff OR fall back to scalar for boundary blocks! */
            __m256i all_ok_mask = _mm256_cmpgt_epi32(h0, v_cut_m1);
            int ok_bits = _mm256_movemask_ps(_mm256_castsi256_ps(all_ok_mask));
            if (__builtin_expect(ok_bits == 0xFF, 1)) {
                __m256i h0_sub = _mm256_sub_epi32(h0, v_goe);
                __m256i h0_sh1 = _mm256_permutevar8x32_epi32(h0_sub, idx_sh1);
                __m256i x = _mm256_add_epi32(h0_sh1, v_kg);
                x = _mm256_blend_epi32(x, _mm256_set1_epi32(f), 0x01);

                /* 3-step exact inclusive prefix-max across 8 lanes */
                __m256i s1 = _mm256_permutevar8x32_epi32(x, idx_sh1);
                s1 = _mm256_blend_epi32(s1, v_neginf, 0x01);
                x  = _mm256_max_epi32(x, s1);

                __m256i s2 = _mm256_permutevar8x32_epi32(x, idx_sh2);
                s2 = _mm256_blend_epi32(s2, v_neginf, 0x03);
                x  = _mm256_max_epi32(x, s2);

                __m256i s4 = _mm256_permutevar8x32_epi32(x, idx_sh4);
                s4 = _mm256_blend_epi32(s4, v_neginf, 0x0F);
                x  = _mm256_max_epi32(x, s4);

                __m256i f_vec = _mm256_sub_epi32(x, v_kg);
                __m256i h_val = _mm256_max_epi32(h0, f_vec);

                _mm256_storeu_si256((__m256i *)(scratch_h + j), h_val);
                _mm256_storeu_si256((__m256i *)(scratch_e + j), e_val);
                v_rmax = _mm256_max_epi32(v_rmax, h_val);

                int32_t h_last = _mm256_extract_epi32(h_val, 7);
                int32_t f_last = _mm256_extract_epi32(f_vec, 7);
                int32_t f_open = h_last - g_oe;
                int32_t f_ext  = f_last - gap_extend;
                f = (f_ext > f_open) ? f_ext : f_open;

                if (first_ok > j) first_ok = j;
                last_ok = j + 7;
            } else {
                /* Boundary block where some lane may drop below row_cutoff:
                   exact scalar step over the already-computed h0/e_val vectors! */
                int32_t h0_arr[8], e_arr[8];
                _mm256_storeu_si256((__m256i *)h0_arr, h0);
                _mm256_storeu_si256((__m256i *)e_arr, e_val);
                int32_t local_max = DELTA_NEG_INF;
                for (int k = 0; k < 8; ++k) {
                    int32_t hv = (f > h0_arr[k]) ? f : h0_arr[k];
                    if (hv >= row_cutoff) {
                        scratch_h[j + k] = hv;
                        scratch_e[j + k] = e_arr[k];
                        if (hv > local_max) local_max = hv;
                        int32_t fo = hv - g_oe;
                        int32_t fe = f - gap_extend;
                        f = (fe > fo) ? fe : fo;
                        if (first_ok > j + k) first_ok = j + k;
                        last_ok = j + k;
                    } else {
                        scratch_h[j + k] = DELTA_NEG_INF;
                        scratch_e[j + k] = DELTA_NEG_INF;
                        f = DELTA_NEG_INF;
                    }
                }
                v_rmax = _mm256_max_epi32(v_rmax, _mm256_set1_epi32(local_max));
            }
            j += 8;
        }

        /* Horizontal max of v_rmax */
        {
            __m128i lo = _mm256_castsi256_si128(v_rmax);
            __m128i hi = _mm256_extracti128_si256(v_rmax, 1);
            __m128i m  = _mm_max_epi32(lo, hi);
            m = _mm_max_epi32(m, _mm_shuffle_epi32(m, _MM_SHUFFLE(2, 3, 0, 1)));
            m = _mm_max_epi32(m, _mm_shuffle_epi32(m, _MM_SHUFFLE(1, 0, 3, 2)));
            row_max = _mm_cvtsi128_si32(m);
        }

        int32_t j_mid_end = (prev_hi < s_rem) ? prev_hi : s_rem;
        for (; j <= j_mid_end; ++j) {
            int32_t old_h = scratch_h[j];
            int32_t old_e = scratch_e[j];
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
            }
        }
        for (; j <= s_rem; ++j) {
            if (j > prev_hi + 1 && f < row_cutoff) break;
            uint8_t sa = (dir > 0) ? s_seq[seed_s + j - 1] : s_seq[seed_s - j];
            int32_t d_val = (prev_diag_h > DELTA_NEG_INF / 2)
                          ? (prev_diag_h + (int32_t)row[sa])
                          : DELTA_NEG_INF;
            prev_diag_h = DELTA_NEG_INF;
            int32_t e_val = DELTA_NEG_INF - g_oe;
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
                break;
            }
        }

        if (last_ok < 0) break;
        best = row_max;
        j_lo = first_ok;
        j_hi = last_ok;
    }

    return best;
}


/* ===== Stage-1 RPS-BLAST SIMD Kernels ===== */

#if defined(__x86_64__)
#include <immintrin.h>

void delta_rps_ungapped_xdrop_batch_avx2(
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
    int32_t k = 0;
    const __m256i v_xdrop = _mm256_set1_epi32(xdrop);
    const __m256i v_one   = _mm256_set1_epi32(1);
    const __m256i v_zero  = _mm256_setzero_si256();

    for (; k + 8 <= n; k += 8) {
        int32_t q_arr[8], s_arr[8], ps_arr[8], pe_arr[8];
        int32_t sub_arr[8];
        for (int i = 0; i < 8; i++) {
            q_arr[i]  = q_pos[k + i];
            s_arr[i]  = db_pos[k + i];
            ps_arr[i] = prof_start[k + i];
            pe_arr[i] = prof_end[k + i];
        }

        /* Left extension in 8-lane lockstep */
        __m256i v_qi      = _mm256_loadu_si256((const __m256i *)q_arr);
        __m256i v_si      = _mm256_loadu_si256((const __m256i *)s_arr);
        __m256i v_score   = v_zero;
        __m256i v_best    = v_zero;
        __m256i v_best_ql = _mm256_add_epi32(v_qi, v_one);
        __m256i v_best_sl = _mm256_add_epi32(v_si, v_one);

        int32_t active_mask = 0xFF;
        int32_t qi_cur[8], si_cur[8];
        for (int i = 0; i < 8; i++) {
            qi_cur[i] = q_arr[i];
            si_cur[i] = s_arr[i];
            if (qi_cur[i] < 0 || si_cur[i] < ps_arr[i]) {
                active_mask &= ~(1 << i);
            }
        }

        while (active_mask != 0) {
            for (int i = 0; i < 8; i++) {
                if ((active_mask >> i) & 1) {
                    sub_arr[i] = pssm[(size_t)si_cur[i] * DELTA_RPS_AA_SIZE + qseq[qi_cur[i]]];
                } else {
                    sub_arr[i] = 0;
                }
            }
            __m256i v_sub = _mm256_loadu_si256((const __m256i *)sub_arr);
            v_score = _mm256_add_epi32(v_score, v_sub);

            __m256i v_gt = _mm256_cmpgt_epi32(v_score, v_best);
            v_best    = _mm256_blendv_epi8(v_best, v_score, v_gt);
            v_best_ql = _mm256_blendv_epi8(v_best_ql, v_qi, v_gt);
            v_best_sl = _mm256_blendv_epi8(v_best_sl, v_si, v_gt);

            __m256i v_thresh = _mm256_sub_epi32(v_best, v_xdrop);
            __m256i v_drop   = _mm256_cmpgt_epi32(v_thresh, v_score);
            int drop_bits = _mm256_movemask_ps(_mm256_castsi256_ps(v_drop));
            active_mask &= ~drop_bits;

            v_qi = _mm256_sub_epi32(v_qi, v_one);
            v_si = _mm256_sub_epi32(v_si, v_one);
            for (int i = 0; i < 8; i++) {
                if ((active_mask >> i) & 1) {
                    qi_cur[i]--;
                    si_cur[i]--;
                    if (qi_cur[i] < 0 || si_cur[i] < ps_arr[i]) {
                        active_mask &= ~(1 << i);
                    }
                }
            }
        }

        int32_t out_ql[8], out_sl[8];
        _mm256_storeu_si256((__m256i *)out_ql, v_best_ql);
        _mm256_storeu_si256((__m256i *)out_sl, v_best_sl);

        /* Right extension in 8-lane lockstep */
        __m256i v_best_qr = _mm256_loadu_si256((const __m256i *)q_arr);
        __m256i v_best_sr = _mm256_loadu_si256((const __m256i *)s_arr);
        v_qi = _mm256_add_epi32(v_best_qr, v_one);
        v_si = _mm256_add_epi32(v_best_sr, v_one);
        v_score = v_best;

        active_mask = 0xFF;
        for (int i = 0; i < 8; i++) {
            qi_cur[i] = q_arr[i] + 1;
            si_cur[i] = s_arr[i] + 1;
            if (qi_cur[i] >= qlen || si_cur[i] >= pe_arr[i]) {
                active_mask &= ~(1 << i);
            }
        }

        while (active_mask != 0) {
            for (int i = 0; i < 8; i++) {
                if ((active_mask >> i) & 1) {
                    sub_arr[i] = pssm[(size_t)si_cur[i] * DELTA_RPS_AA_SIZE + qseq[qi_cur[i]]];
                } else {
                    sub_arr[i] = 0;
                }
            }
            __m256i v_sub = _mm256_loadu_si256((const __m256i *)sub_arr);
            v_score = _mm256_add_epi32(v_score, v_sub);

            __m256i v_gt = _mm256_cmpgt_epi32(v_score, v_best);
            v_best    = _mm256_blendv_epi8(v_best, v_score, v_gt);
            v_best_qr = _mm256_blendv_epi8(v_best_qr, v_qi, v_gt);
            v_best_sr = _mm256_blendv_epi8(v_best_sr, v_si, v_gt);

            __m256i v_thresh = _mm256_sub_epi32(v_best, v_xdrop);
            __m256i v_drop   = _mm256_cmpgt_epi32(v_thresh, v_score);
            int drop_bits = _mm256_movemask_ps(_mm256_castsi256_ps(v_drop));
            active_mask &= ~drop_bits;

            v_qi = _mm256_add_epi32(v_qi, v_one);
            v_si = _mm256_add_epi32(v_si, v_one);
            for (int i = 0; i < 8; i++) {
                if ((active_mask >> i) & 1) {
                    qi_cur[i]++;
                    si_cur[i]++;
                    if (qi_cur[i] >= qlen || si_cur[i] >= pe_arr[i]) {
                        active_mask &= ~(1 << i);
                    }
                }
            }
        }

        int32_t out_sc[8], out_qr[8], out_sr[8];
        _mm256_storeu_si256((__m256i *)out_sc, v_best);
        _mm256_storeu_si256((__m256i *)out_qr, v_best_qr);
        _mm256_storeu_si256((__m256i *)out_sr, v_best_sr);

        for (int i = 0; i < 8; i++) {
            out[k + i].score   = out_sc[i];
            out[k + i].q_start = out_ql[i];
            out[k + i].q_end   = out_qr[i];
            out[k + i].s_start = out_sl[i];
            out[k + i].s_end   = out_sr[i];
        }
    }

    if (k < n) {
        delta_rps_ungapped_xdrop_batch_scalar(
            qseq, qlen, pssm,
            q_pos + k, db_pos + k, prof_start + k, prof_end + k,
            n - k, xdrop, out + k);
    }
}

DeltaRpsGapResult delta_rps_gapped_pssm_xdrop_avx2(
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

    const __m256i v_gap_ext = _mm256_set1_epi32(gap_extend);
    const __m256i v_gap_oe  = _mm256_set1_epi32(gap_oe);
    const __m256i v_neginf  = _mm256_set1_epi32(DELTA_NEG_INF);
    const __m256i v_halfinf = _mm256_set1_epi32(DELTA_NEG_INF / 2);

    for (int32_t i = 1; i <= max_i; i++) {
        int32_t q_idx = (dir >= 0) ? (q_start + i - 1) : (q_start - i);
        uint8_t q_aa = qseq[q_idx];

        int32_t next_j_lo = max_j + 1;
        int32_t next_j_hi = -1;
        int32_t f_val = DELTA_NEG_INF;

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

        /* Pass 1: Vectorize vertical (E) and diagonal (H_m) inside interior [j_vec_lo..j_vec_hi] */
        int32_t j_vec_lo = (j_start > j_lo + 1) ? j_start : (j_lo + 1);
        int32_t j_vec_hi = j_hi;
        if (j_vec_hi > max_j) j_vec_hi = max_j;

        int32_t j = j_start;
        /* Leading scalar element if j_start == j_lo (so j-1 < j_lo) */
        if (j < j_vec_lo && j <= max_j) {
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
            int32_t thresh = best_score - xdrop;
            if (h < thresh) {
                curr_h[j] = DELTA_NEG_INF;
                curr_e[j] = DELTA_NEG_INF;
                f_val = (f_val > DELTA_NEG_INF / 2) ? (f_val - gap_extend) : DELTA_NEG_INF;
                if (f_val < thresh) f_val = DELTA_NEG_INF;
            } else {
                curr_h[j] = h;
                curr_e[j] = e_val;
                if (h > best_score) {
                    best_score = h;
                    best_i = i;
                    best_j = j;
                }
                int32_t f_open = h - gap_oe;
                int32_t f_ext = (f_val > DELTA_NEG_INF / 2) ? (f_val - gap_extend) : DELTA_NEG_INF;
                f_val = (f_open > f_ext) ? f_open : f_ext;
                if (j < next_j_lo) next_j_lo = j;
                next_j_hi = j;
            }
            j++;
        }

        /* Vectorized 8-column blocks inside [j_vec_lo..=j_vec_hi] */
        for (; j + 7 <= j_vec_hi; j += 8) {
            int32_t subs[8];
            if (dir >= 0) {
                const int32_t *p = prof_pssm + (size_t)(s_start + j - 1) * DELTA_RPS_AA_SIZE + q_aa;
                for (int t = 0; t < 8; t++) subs[t] = p[(size_t)t * DELTA_RPS_AA_SIZE];
            } else {
                const int32_t *p = prof_pssm + (size_t)(s_start - j) * DELTA_RPS_AA_SIZE + q_aa;
                for (int t = 0; t < 8; t++) subs[t] = p[-(ptrdiff_t)t * DELTA_RPS_AA_SIZE];
            }

            __m256i v_sub   = _mm256_loadu_si256((const __m256i *)subs);
            __m256i v_ph_m1 = _mm256_loadu_si256((const __m256i *)(prev_h + j - 1));
            __m256i v_ph    = _mm256_loadu_si256((const __m256i *)(prev_h + j));
            __m256i v_pe    = _mm256_loadu_si256((const __m256i *)(prev_e + j));

            __m256i m_diag  = _mm256_cmpgt_epi32(v_ph_m1, v_halfinf);
            __m256i v_hm    = _mm256_blendv_epi8(v_neginf, _mm256_add_epi32(v_ph_m1, v_sub), m_diag);

            __m256i m_pe    = _mm256_cmpgt_epi32(v_pe, v_halfinf);
            __m256i v_e1    = _mm256_blendv_epi8(v_neginf, _mm256_sub_epi32(v_pe, v_gap_ext), m_pe);

            __m256i m_ph    = _mm256_cmpgt_epi32(v_ph, v_halfinf);
            __m256i v_e2    = _mm256_blendv_epi8(v_neginf, _mm256_sub_epi32(v_ph, v_gap_oe), m_ph);

            __m256i v_ev    = _mm256_max_epi32(v_e1, v_e2);
            __m256i v_hv    = _mm256_max_epi32(v_hm, v_ev);

            int32_t hv_arr[8], ev_arr[8];
            _mm256_storeu_si256((__m256i *)hv_arr, v_hv);
            _mm256_storeu_si256((__m256i *)ev_arr, v_ev);

            int32_t thresh = best_score - xdrop;
            for (int t = 0; t < 8; t++) {
                int32_t jj = j + t;
                int32_t h = hv_arr[t];
                if (f_val > h) h = f_val;
                if (h < thresh) {
                    curr_h[jj] = DELTA_NEG_INF;
                    curr_e[jj] = DELTA_NEG_INF;
                    f_val = (f_val > DELTA_NEG_INF / 2) ? (f_val - gap_extend) : DELTA_NEG_INF;
                    if (f_val < thresh) f_val = DELTA_NEG_INF;
                } else {
                    curr_h[jj] = h;
                    curr_e[jj] = ev_arr[t];
                    if (h > best_score) {
                        best_score = h;
                        best_i = i;
                        best_j = jj;
                        thresh = best_score - xdrop;
                    }
                    int32_t f_open = h - gap_oe;
                    int32_t f_ext = (f_val > DELTA_NEG_INF / 2) ? (f_val - gap_extend) : DELTA_NEG_INF;
                    f_val = (f_open > f_ext) ? f_open : f_ext;
                    if (jj < next_j_lo) next_j_lo = jj;
                    next_j_hi = jj;
                }
            }
        }

        /* Scalar tail + horizontal F extension past j_hi */
        int32_t thresh = best_score - xdrop;
        for (; j <= max_j; j++) {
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
#endif /* __x86_64__ */

