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

void delta_avx512_decode_ncbistdaa(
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
        delta_avx2_decode_ncbistdaa(src + i, len - i, dst + i);
    }
}

uint32_t delta_avx512_scan_pssm_chunk(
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

static inline __m512i delta_loadu_zmm_opaque(const int32_t *p) {
    __asm__ volatile("" : "+r"(p));
    return _mm512_loadu_si512((const void *)p);
}

/* AVX-512 16-lane i32 banded position-specific affine-gap X-drop half-extension.
   100% bit-exact with scalar, AVX2, and CUDA. */
int32_t delta_avx512_pssm_gapped_half(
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

    __m512i v_goe    = _mm512_set1_epi32(g_oe);
    __m512i v_gext   = _mm512_set1_epi32(gap_extend);
    __m512i v_neginf = _mm512_set1_epi32(DELTA_NEG_INF);
    __m512i v_halfni = _mm512_set1_epi32(DELTA_NEG_INF / 2);
    __m512i v_kg     = _mm512_setr_epi32(
        0, gap_extend, 2 * gap_extend, 3 * gap_extend,
        4 * gap_extend, 5 * gap_extend, 6 * gap_extend, 7 * gap_extend,
        8 * gap_extend, 9 * gap_extend, 10 * gap_extend, 11 * gap_extend,
        12 * gap_extend, 13 * gap_extend, 14 * gap_extend, 15 * gap_extend);
    static const int32_t IDX_SH1[16] = {0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14};
    static const int32_t IDX_SH2[16] = {0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13};
    static const int32_t IDX_SH4[16] = {0, 0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
    static const int32_t IDX_SH8[16] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7};
    __m512i idx_sh1  = delta_loadu_zmm_opaque(IDX_SH1);
    __m512i idx_sh2  = delta_loadu_zmm_opaque(IDX_SH2);
    __m512i idx_sh4  = delta_loadu_zmm_opaque(IDX_SH4);
    __m512i idx_sh8  = delta_loadu_zmm_opaque(IDX_SH8);
    __m128i v_15_8   = _mm_set1_epi8(15);
    __m128i v_16_8   = _mm_set1_epi8(16);
    __m128i v_rev16  = _mm_setr_epi8(15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0);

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
            if (ok_mask == 0xFFFF) {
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
                int32_t local_max = DELTA_NEG_INF;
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
                        scratch_h[j + k] = DELTA_NEG_INF;
                        scratch_e[j + k] = DELTA_NEG_INF;
                        f = DELTA_NEG_INF;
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
#include <string.h>

/* CRITICAL AVX-512 ALIGNMENT RULE:
 * Strictly use unaligned loads/stores (vmovdqu32) via aligned(1) vector helpers so
 * GCC NEVER emits aligned vmovaps/vmovapd/vmovdqa/vmovdqa32/vmovdqa64 memory ops.
 */
typedef int32_t delta_rps_v16i32 __attribute__((vector_size(64), aligned(1)));

static inline __m512i delta_rps_loadu_i32x16(const int32_t *p) {
    delta_rps_v16i32 v;
    memcpy(&v, p, 64);
    return (__m512i)v;
}

static inline void delta_rps_storeu_i32x16(int32_t *p, __m512i x) {
    delta_rps_v16i32 v = (delta_rps_v16i32)x;
    memcpy(p, &v, 64);
}

static __attribute__((noinline)) void delta_rps_gapped_block16_avx512(
    const int32_t *subs,
    const int32_t *prev_h_jm1,
    const int32_t *prev_h_j,
    const int32_t *prev_e_j,
    int32_t gap_extend,
    int32_t gap_oe,
    int32_t *hv_arr,
    int32_t *ev_arr
) {
    __m512i v_neginf = _mm512_set1_epi32(DELTA_NEG_INF);
    __m512i v_hv = _mm512_max_epi32(
        v_neginf,
        _mm512_add_epi32(delta_rps_loadu_i32x16(prev_h_jm1), delta_rps_loadu_i32x16(subs)));
    __m512i v_ev = _mm512_max_epi32(
        v_neginf,
        _mm512_sub_epi32(delta_rps_loadu_i32x16(prev_e_j), _mm512_set1_epi32(gap_extend)));
    v_ev = _mm512_max_epi32(
        v_ev,
        _mm512_max_epi32(
            v_neginf,
            _mm512_sub_epi32(delta_rps_loadu_i32x16(prev_h_j), _mm512_set1_epi32(gap_oe))));
    v_hv = _mm512_max_epi32(v_hv, v_ev);
    delta_rps_storeu_i32x16(hv_arr, v_hv);
    delta_rps_storeu_i32x16(ev_arr, v_ev);
}

void delta_rps_ungapped_xdrop_batch_avx512(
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
    const __m512i v_xdrop = _mm512_set1_epi32(xdrop);
    const __m512i v_one   = _mm512_set1_epi32(1);

    for (; k + 16 <= n; k += 16) {
        int32_t qi_cur[16], si_cur[16], sub_arr[16];
        int32_t out_ql[16], out_sl[16], out_qr[16], out_sr[16], out_sc[16];

        /* Left extension in 16-lane lockstep */
        __m512i v_qi      = _mm512_loadu_epi32((const void *)(q_pos + k));
        __m512i v_si      = _mm512_loadu_epi32((const void *)(db_pos + k));
        __m512i v_score   = _mm512_setzero_si512();
        __m512i v_best    = _mm512_setzero_si512();
        __m512i v_best_ql = _mm512_add_epi32(v_qi, v_one);
        __m512i v_best_sl = _mm512_add_epi32(v_si, v_one);

        uint32_t active_mask = 0xFFFFu;
        for (int i = 0; i < 16; i++) {
            qi_cur[i] = q_pos[k + i];
            si_cur[i] = db_pos[k + i];
            if (qi_cur[i] < 0 || si_cur[i] < prof_start[k + i]) {
                active_mask &= ~(1u << i);
            }
        }

        while (active_mask != 0) {
            for (int i = 0; i < 16; i++) {
                if ((active_mask >> i) & 1u) {
                    sub_arr[i] = pssm[(size_t)si_cur[i] * DELTA_RPS_AA_SIZE + qseq[qi_cur[i]]];
                } else {
                    sub_arr[i] = 0;
                }
            }
            __m512i v_sub = _mm512_loadu_epi32((const void *)sub_arr);
            v_score = _mm512_add_epi32(v_score, v_sub);

            __mmask16 gt = _mm512_cmpgt_epi32_mask(v_score, v_best);
            v_best    = _mm512_mask_mov_epi32(v_best, gt, v_score);
            v_best_ql = _mm512_mask_mov_epi32(v_best_ql, gt, v_qi);
            v_best_sl = _mm512_mask_mov_epi32(v_best_sl, gt, v_si);

            __mmask16 drop = _mm512_cmplt_epi32_mask(v_score, _mm512_sub_epi32(v_best, v_xdrop));
            active_mask &= ~(uint32_t)drop;

            v_qi = _mm512_sub_epi32(v_qi, v_one);
            v_si = _mm512_sub_epi32(v_si, v_one);
            for (int i = 0; i < 16; i++) {
                if ((active_mask >> i) & 1u) {
                    qi_cur[i]--;
                    si_cur[i]--;
                    if (qi_cur[i] < 0 || si_cur[i] < prof_start[k + i]) {
                        active_mask &= ~(1u << i);
                    }
                }
            }
        }

        _mm512_storeu_epi32((void *)out_ql, v_best_ql);
        _mm512_storeu_epi32((void *)out_sl, v_best_sl);

        /* Right extension in 16-lane lockstep */
        __m512i v_best_qr = _mm512_loadu_epi32((const void *)(q_pos + k));
        __m512i v_best_sr = _mm512_loadu_epi32((const void *)(db_pos + k));
        v_qi = _mm512_add_epi32(v_best_qr, v_one);
        v_si = _mm512_add_epi32(v_best_sr, v_one);
        v_score = v_best;

        active_mask = 0xFFFFu;
        for (int i = 0; i < 16; i++) {
            qi_cur[i] = q_pos[k + i] + 1;
            si_cur[i] = db_pos[k + i] + 1;
            if (qi_cur[i] >= qlen || si_cur[i] >= prof_end[k + i]) {
                active_mask &= ~(1u << i);
            }
        }

        while (active_mask != 0) {
            for (int i = 0; i < 16; i++) {
                if ((active_mask >> i) & 1u) {
                    sub_arr[i] = pssm[(size_t)si_cur[i] * DELTA_RPS_AA_SIZE + qseq[qi_cur[i]]];
                } else {
                    sub_arr[i] = 0;
                }
            }
            __m512i v_sub = _mm512_loadu_epi32((const void *)sub_arr);
            v_score = _mm512_add_epi32(v_score, v_sub);

            __mmask16 gt = _mm512_cmpgt_epi32_mask(v_score, v_best);
            v_best    = _mm512_mask_mov_epi32(v_best, gt, v_score);
            v_best_qr = _mm512_mask_mov_epi32(v_best_qr, gt, v_qi);
            v_best_sr = _mm512_mask_mov_epi32(v_best_sr, gt, v_si);

            __mmask16 drop = _mm512_cmplt_epi32_mask(v_score, _mm512_sub_epi32(v_best, v_xdrop));
            active_mask &= ~(uint32_t)drop;

            v_qi = _mm512_add_epi32(v_qi, v_one);
            v_si = _mm512_add_epi32(v_si, v_one);
            for (int i = 0; i < 16; i++) {
                if ((active_mask >> i) & 1u) {
                    qi_cur[i]++;
                    si_cur[i]++;
                    if (qi_cur[i] >= qlen || si_cur[i] >= prof_end[k + i]) {
                        active_mask &= ~(1u << i);
                    }
                }
            }
        }

        _mm512_storeu_epi32((void *)out_sc, v_best);
        _mm512_storeu_epi32((void *)out_qr, v_best_qr);
        _mm512_storeu_epi32((void *)out_sr, v_best_sr);

        for (int i = 0; i < 16; i++) {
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

DeltaRpsGapResult delta_rps_gapped_pssm_xdrop_avx512(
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

        int32_t j_vec_lo = (j_start > j_lo + 1) ? j_start : (j_lo + 1);
        int32_t j_vec_hi = j_hi;
        if (j_vec_hi > max_j) j_vec_hi = max_j;

        int32_t j = j_start;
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

        /* 16-column unaligned AVX-512 blocks (zero cross-loop ZMM live ranges -> zero stack spills) */
        for (; j + 15 <= j_vec_hi; j += 16) {
            int32_t subs[16], hv_arr[16], ev_arr[16];
            if (dir >= 0) {
                const int32_t *p = prof_pssm + (size_t)(s_start + j - 1) * DELTA_RPS_AA_SIZE + q_aa;
                for (int t = 0; t < 16; t++) subs[t] = p[(size_t)t * DELTA_RPS_AA_SIZE];
            } else {
                const int32_t *p = prof_pssm + (size_t)(s_start - j) * DELTA_RPS_AA_SIZE + q_aa;
                for (int t = 0; t < 16; t++) subs[t] = p[-(ptrdiff_t)t * DELTA_RPS_AA_SIZE];
            }

            delta_rps_gapped_block16_avx512(
                subs, prev_h + j - 1, prev_h + j, prev_e + j,
                gap_extend, gap_oe, hv_arr, ev_arr);

            int32_t thresh = best_score - xdrop;
            for (int t = 0; t < 16; t++) {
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

