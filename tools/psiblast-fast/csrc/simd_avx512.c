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

void psiblast_avx512_decode_ncbistdaa(
    const uint8_t *src,
    uint32_t       len,
    uint8_t       *dst
) {
    __m512i lut_lo = _mm512_broadcast_i32x4(
        _mm_loadu_si128((const __m128i *)NCBISTDAA_LUT_LO));
    __m512i lut_hi = _mm512_broadcast_i32x4(
        _mm_loadu_si128((const __m128i *)NCBISTDAA_LUT_HI));
    __m512i v_15 = _mm512_set1_epi8(15);
    __m512i v_16 = _mm512_set1_epi8(16);
    __m512i v_27 = _mm512_set1_epi8(27);
    __m512i v_20 = _mm512_set1_epi8(20);

    uint32_t i = 0;
    for (; i + 64u <= len; i += 64u) {
        __m512i v = _mm512_loadu_si512((const void *)(src + i));
        __mmask64 in_rng = _mm512_cmple_epu8_mask(v, v_27);
        __m512i lo_idx   = _mm512_and_si512(v, v_15);
        __mmask64 is_hi  = _mm512_test_epi8_mask(v, v_16);
        __m512i res_lo   = _mm512_shuffle_epi8(lut_lo, lo_idx);
        __m512i res_hi   = _mm512_shuffle_epi8(lut_hi, lo_idx);
        __m512i res      = _mm512_mask_mov_epi8(res_lo, is_hi, res_hi);
        res = _mm512_mask_mov_epi8(v_20, in_rng, res);
        _mm512_storeu_si512((void *)(dst + i), res);
    }
    if (i < len) {
        psiblast_avx2_decode_ncbistdaa(src + i, len - i, dst + i);
    }
}

uint32_t psiblast_avx512_scan_pssm_chunk(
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

/* AVX-512 16-lane i32 banded position-specific affine-gap X-drop half-extension.
   100% bit-exact with scalar, AVX2, and CUDA. */
int32_t psiblast_avx512_pssm_gapped_half(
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
    if (s_rem + 32 > scratch_cap) return INT32_MIN;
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

    __m512i v_goe    = _mm512_set1_epi32(g_oe);
    __m512i v_gext   = _mm512_set1_epi32(gap_extend);
    __m512i v_neginf = _mm512_set1_epi32(PSIBLAST_NEG_INF);
    __m512i v_halfni = _mm512_set1_epi32(PSIBLAST_NEG_INF / 2);
    __m512i v_kg     = _mm512_setr_epi32(
        0, gap_extend, 2 * gap_extend, 3 * gap_extend,
        4 * gap_extend, 5 * gap_extend, 6 * gap_extend, 7 * gap_extend,
        8 * gap_extend, 9 * gap_extend, 10 * gap_extend, 11 * gap_extend,
        12 * gap_extend, 13 * gap_extend, 14 * gap_extend, 15 * gap_extend);
    __m512i idx_sh1  = _mm512_setr_epi32(0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14);
    __m512i idx_sh2  = _mm512_setr_epi32(0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13);
    __m512i idx_sh4  = _mm512_setr_epi32(0, 0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11);
    __m512i idx_sh8  = _mm512_setr_epi32(0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7);
    __m128i v_15_8   = _mm_set1_epi8(15);
    __m128i v_16_8   = _mm_set1_epi8(16);
    __m128i v_rev16  = _mm_setr_epi8(15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0);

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

        __m512i v_cut  = _mm512_set1_epi32(row_cutoff);
        __m512i v_rmax = _mm512_set1_epi32(row_max);

        while (j + 15 <= prev_hi && j + 15 <= s_rem) {
            __m512i old_h = _mm512_loadu_si512((const void *)(scratch_h + j));
            __m512i old_e = _mm512_loadu_si512((const void *)(scratch_e + j));

            __m512i diag_h = _mm512_permutexvar_epi32(idx_sh1, old_h);
            diag_h = _mm512_mask_mov_epi32(diag_h, 0x0001, _mm512_set1_epi32(prev_diag_h));
            prev_diag_h = scratch_h[j + 15];

            __m128i s16;
            if (dir > 0) {
                s16 = _mm_loadu_si128((const __m128i *)(s_seq + seed_s + j - 1));
            } else {
                s16 = _mm_loadu_si128((const __m128i *)(s_seq + seed_s - j - 15));
                s16 = _mm_shuffle_epi8(s16, v_rev16);
            }
            __m128i s_lo_idx = _mm_and_si128(s16, v_15_8);
            __m128i sc_lo    = _mm_shuffle_epi8(p_lo, s_lo_idx);
            __m128i sc_hi    = _mm_shuffle_epi8(p_hi, s_lo_idx);
            __m128i is_hi    = _mm_cmpeq_epi8(_mm_and_si128(s16, v_16_8), v_16_8);
            __m128i sc16     = _mm_blendv_epi8(sc_lo, sc_hi, is_hi);
            __m512i sc32     = _mm512_cvtepi8_epi32(sc16);

            __mmask16 diag_ok = _mm512_cmpgt_epi32_mask(diag_h, v_halfni);
            __m512i d_val     = _mm512_mask_add_epi32(v_neginf, diag_ok, diag_h, sc32);
            __m512i e_val     = _mm512_max_epi32(
                _mm512_sub_epi32(old_h, v_goe),
                _mm512_sub_epi32(old_e, v_gext));
            __m512i h0        = _mm512_max_epi32(d_val, e_val);

            __mmask16 ok_mask = _mm512_cmpge_epi32_mask(h0, v_cut);
            if (__builtin_expect(ok_mask == 0xFFFF, 1)) {
                __m512i h0_sub = _mm512_sub_epi32(h0, v_goe);
                __m512i h0_sh1 = _mm512_permutexvar_epi32(idx_sh1, h0_sub);
                __m512i x = _mm512_add_epi32(h0_sh1, v_kg);
                x = _mm512_mask_mov_epi32(x, 0x0001, _mm512_set1_epi32(f));

                /* 4-step exact inclusive prefix-max across 16 lanes */
                x = _mm512_mask_max_epi32(x, 0xFFFE, x, _mm512_permutexvar_epi32(idx_sh1, x));
                x = _mm512_mask_max_epi32(x, 0xFFFC, x, _mm512_permutexvar_epi32(idx_sh2, x));
                x = _mm512_mask_max_epi32(x, 0xFFF0, x, _mm512_permutexvar_epi32(idx_sh4, x));
                x = _mm512_mask_max_epi32(x, 0xFF00, x, _mm512_permutexvar_epi32(idx_sh8, x));

                __m512i f_vec = _mm512_sub_epi32(x, v_kg);
                __m512i h_val = _mm512_max_epi32(h0, f_vec);

                _mm512_storeu_si512((void *)(scratch_h + j), h_val);
                _mm512_storeu_si512((void *)(scratch_e + j), e_val);
                v_rmax = _mm512_max_epi32(v_rmax, h_val);

                int32_t h_last = _mm_extract_epi32(_mm512_extracti32x4_epi32(h_val, 3), 3);
                int32_t f_last = _mm_extract_epi32(_mm512_extracti32x4_epi32(f_vec, 3), 3);
                int32_t f_open = h_last - g_oe;
                int32_t f_ext  = f_last - gap_extend;
                f = (f_ext > f_open) ? f_ext : f_open;

                if (first_ok > j) first_ok = j;
                last_ok = j + 15;
            } else {
                int32_t h0_arr[16], e_arr[16];
                _mm512_storeu_si512((void *)h0_arr, h0);
                _mm512_storeu_si512((void *)e_arr, e_val);
                int32_t local_max = PSIBLAST_NEG_INF;
                for (int k = 0; k < 16; ++k) {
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
                v_rmax = _mm512_max_epi32(v_rmax, _mm512_set1_epi32(local_max));
            }
            j += 16;
        }

        row_max = _mm512_reduce_max_epi32(v_rmax);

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
