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

void psiblast_avx2_decode_ncbistdaa(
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
        psiblast_scalar_decode_ncbistdaa(src + i, len - i, dst + i);
    }
}

/* Delegate two-hit W=3 scan to the L1-resident Altschul-1997 scanner (zero Zen-2 gathers,
   100% bit-exact with scalar and GPU persistent kernel), while AVX2 accelerates NCBIstdaa
   decode and 8-lane banded PSSM gapped DP. */
uint32_t psiblast_avx2_scan_pssm_chunk(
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
    SimdRawHit     * __restrict out_hits,
    uint32_t        max_hits
) {
    return psiblast_scalar_scan_pssm_chunk(
        subj_concat, subj_offsets, subj_lens, oid_begin, oid_end,
        pssm_32, q_len, pv_250, offsets_8001, entries,
        window_size, x_drop_ungap, ungapped_cutoff,
        diag_last, diag_size, out_hits, max_hits);
}

/* AVX2 8-lane i32 banded position-specific affine-gap X-drop half-extension.
   Uses vpshufb PSSM lookup + exact 8-lane prefix-max for F recurrence, with exact
   row-start X-drop pruning (100% bit-exact with scalar, AVX-512, and CUDA). */
int32_t psiblast_avx2_pssm_gapped_half(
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
        return psiblast_scalar_pssm_gapped_half(
            pssm_32, q_len, seed_q, s_seq, s_len, seed_s,
            dir, gap_open, gap_extend, x_drop_gap,
            scratch_h, scratch_e, scratch_cap);
    }

    int32_t g_oe = gap_open + gap_extend;
    int32_t best = 0;

    int32_t j_lo = 0;
    int32_t j_hi = 0;
    scratch_h[0] = 0;
    scratch_e[0] = PSIBLAST_NEG_INF;
    for (int32_t j = 1; j <= s_rem; ++j) {
        int32_t sc = -(gap_open + j * gap_extend);
        if (sc < -x_drop_gap) break;
        scratch_h[j] = sc;
        scratch_e[j] = PSIBLAST_NEG_INF;
        j_hi = j;
    }

    __m256i v_goe    = _mm256_set1_epi32(g_oe);
    __m256i v_gext   = _mm256_set1_epi32(gap_extend);
    __m256i v_neginf = _mm256_set1_epi32(PSIBLAST_NEG_INF);
    __m256i v_halfni = _mm256_set1_epi32(PSIBLAST_NEG_INF / 2);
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
        const int8_t *row = pssm_32 + (size_t)qi * PSIBLAST_PSSM_STRIDE;

        __m128i p_lo = _mm_loadu_si128((const __m128i *)row);
        __m128i p_hi = _mm_loadu_si128((const __m128i *)(row + 16));

        int32_t prev_lo = j_lo;
        int32_t prev_hi = j_hi;
        int32_t f = PSIBLAST_NEG_INF;
        int32_t prev_diag_h = PSIBLAST_NEG_INF;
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
                scratch_h[0] = PSIBLAST_NEG_INF;
                scratch_e[0] = PSIBLAST_NEG_INF;
                f = PSIBLAST_NEG_INF;
            }
            j = 1;
        }

        __m256i v_cut_m1 = _mm256_sub_epi32(_mm256_set1_epi32(row_cutoff), v_one);
        __m256i v_rmax   = _mm256_set1_epi32(row_max);

        /* Main 8-wide SIMD band loop strictly inside [1 .. prev_hi] and s_rem */
        while (j + 7 <= prev_hi && j + 7 <= s_rem) {
            __m256i old_h = _mm256_loadu_si256((const __m256i *)(scratch_h + j));
            __m256i old_e = _mm256_loadu_si256((const __m256i *)(scratch_e + j));

            /* diag_h = [prev_diag_h, old_h[0..6]] via single lane permute + blend */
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

            __m256i all_ok_mask = _mm256_cmpgt_epi32(h0, v_cut_m1);
            int ok_bits = _mm256_movemask_ps(_mm256_castsi256_ps(all_ok_mask));
            if (__builtin_expect(ok_bits == 0xFF, 1)) {
                /* ALL 8 cells are guaranteed >= row_cutoff -> zero f-resets possible. */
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
                int32_t h0_arr[8], e_arr[8];
                _mm256_storeu_si256((__m256i *)h0_arr, h0);
                _mm256_storeu_si256((__m256i *)e_arr, e_val);
                int32_t local_max = PSIBLAST_NEG_INF;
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
                        scratch_h[j + k] = PSIBLAST_NEG_INF;
                        scratch_e[j + k] = PSIBLAST_NEG_INF;
                        f = PSIBLAST_NEG_INF;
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

        /* Split branchless scalar tail: interior [j..=min(prev_hi, s_rem)] then right F-ext. */
        int32_t j_mid_end = (prev_hi < s_rem) ? prev_hi : s_rem;
        for (; j <= j_mid_end; ++j) {
            int32_t old_h = scratch_h[j];
            int32_t old_e = scratch_e[j];
            int32_t e_open = old_h - g_oe;
            int32_t e_ext  = old_e - gap_extend;
            int32_t e_val  = (e_ext > e_open) ? e_ext : e_open;

            uint8_t sa = (dir > 0) ? s_seq[seed_s + j - 1] : s_seq[seed_s - j];
            int32_t d_val = (prev_diag_h > PSIBLAST_NEG_INF / 2)
                          ? (prev_diag_h + (int32_t)row[sa])
                          : PSIBLAST_NEG_INF;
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
                scratch_h[j] = PSIBLAST_NEG_INF;
                scratch_e[j] = PSIBLAST_NEG_INF;
                f = PSIBLAST_NEG_INF;
            }
        }
        for (; j <= s_rem; ++j) {
            if (j > prev_hi + 1 && f < row_cutoff) break;
            uint8_t sa = (dir > 0) ? s_seq[seed_s + j - 1] : s_seq[seed_s - j];
            int32_t d_val = (prev_diag_h > PSIBLAST_NEG_INF / 2)
                          ? (prev_diag_h + (int32_t)row[sa])
                          : PSIBLAST_NEG_INF;
            prev_diag_h = PSIBLAST_NEG_INF;
            int32_t e_val = PSIBLAST_NEG_INF - g_oe;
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
                scratch_h[j] = PSIBLAST_NEG_INF;
                scratch_e[j] = PSIBLAST_NEG_INF;
                f = PSIBLAST_NEG_INF;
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
