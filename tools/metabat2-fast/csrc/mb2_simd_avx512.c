#include "mb2_simd_common.h"
#include <immintrin.h>

/* 4x4 register-tiled AVX-512BW vpmaddwd exact dot product for 160 int16 elements (5 x 32).
 * Uses strictly unaligned _mm512_loadu_si512 (zero aligned user-buffer ZMM ops).
 * dist_sq(a, b) = norm2[a] + norm2[b] - 2 * dot(a, b) is 0-ULP bit-exact with scalar. */
static inline void mb2_dot_4x4_avx512(
    const int16_t* a0, const int16_t* a1, const int16_t* a2, const int16_t* a3,
    const int16_t* b0, const int16_t* b1, const int16_t* b2, const int16_t* b3,
    int32_t out[4][4]
) {
    __m512i c00 = _mm512_setzero_si512(), c01 = _mm512_setzero_si512(), c02 = _mm512_setzero_si512(), c03 = _mm512_setzero_si512();
    __m512i c10 = _mm512_setzero_si512(), c11 = _mm512_setzero_si512(), c12 = _mm512_setzero_si512(), c13 = _mm512_setzero_si512();
    __m512i c20 = _mm512_setzero_si512(), c21 = _mm512_setzero_si512(), c22 = _mm512_setzero_si512(), c23 = _mm512_setzero_si512();
    __m512i c30 = _mm512_setzero_si512(), c31 = _mm512_setzero_si512(), c32 = _mm512_setzero_si512(), c33 = _mm512_setzero_si512();

    #pragma GCC unroll 5
    for (int k = 0; k < MB2_TNF_PAD; k += 32) {
        __m512i va0 = _mm512_loadu_si512((const void*)(a0 + k));
        __m512i va1 = _mm512_loadu_si512((const void*)(a1 + k));
        __m512i va2 = _mm512_loadu_si512((const void*)(a2 + k));
        __m512i va3 = _mm512_loadu_si512((const void*)(a3 + k));

        __m512i vb0 = _mm512_loadu_si512((const void*)(b0 + k));
        c00 = _mm512_add_epi32(c00, _mm512_madd_epi16(va0, vb0));
        c10 = _mm512_add_epi32(c10, _mm512_madd_epi16(va1, vb0));
        c20 = _mm512_add_epi32(c20, _mm512_madd_epi16(va2, vb0));
        c30 = _mm512_add_epi32(c30, _mm512_madd_epi16(va3, vb0));

        __m512i vb1 = _mm512_loadu_si512((const void*)(b1 + k));
        c01 = _mm512_add_epi32(c01, _mm512_madd_epi16(va0, vb1));
        c11 = _mm512_add_epi32(c11, _mm512_madd_epi16(va1, vb1));
        c21 = _mm512_add_epi32(c21, _mm512_madd_epi16(va2, vb1));
        c31 = _mm512_add_epi32(c31, _mm512_madd_epi16(va3, vb1));

        __m512i vb2 = _mm512_loadu_si512((const void*)(b2 + k));
        c02 = _mm512_add_epi32(c02, _mm512_madd_epi16(va0, vb2));
        c12 = _mm512_add_epi32(c12, _mm512_madd_epi16(va1, vb2));
        c22 = _mm512_add_epi32(c22, _mm512_madd_epi16(va2, vb2));
        c32 = _mm512_add_epi32(c32, _mm512_madd_epi16(va3, vb2));

        __m512i vb3 = _mm512_loadu_si512((const void*)(b3 + k));
        c03 = _mm512_add_epi32(c03, _mm512_madd_epi16(va0, vb3));
        c13 = _mm512_add_epi32(c13, _mm512_madd_epi16(va1, vb3));
        c23 = _mm512_add_epi32(c23, _mm512_madd_epi16(va2, vb3));
        c33 = _mm512_add_epi32(c33, _mm512_madd_epi16(va3, vb3));
    }

    out[0][0] = _mm512_reduce_add_epi32(c00); out[0][1] = _mm512_reduce_add_epi32(c01);
    out[0][2] = _mm512_reduce_add_epi32(c02); out[0][3] = _mm512_reduce_add_epi32(c03);
    out[1][0] = _mm512_reduce_add_epi32(c10); out[1][1] = _mm512_reduce_add_epi32(c11);
    out[1][2] = _mm512_reduce_add_epi32(c12); out[1][3] = _mm512_reduce_add_epi32(c13);
    out[2][0] = _mm512_reduce_add_epi32(c20); out[2][1] = _mm512_reduce_add_epi32(c21);
    out[2][2] = _mm512_reduce_add_epi32(c22); out[2][3] = _mm512_reduce_add_epi32(c23);
    out[3][0] = _mm512_reduce_add_epi32(c30); out[3][1] = _mm512_reduce_add_epi32(c31);
    out[3][2] = _mm512_reduce_add_epi32(c32); out[3][3] = _mm512_reduce_add_epi32(c33);
}

static inline int32_t mb2_dist_sq_1x1_avx512(const int16_t* a, const int16_t* b) {
    __m512i acc = _mm512_setzero_si512();
    #pragma GCC unroll 5
    for (int k = 0; k < MB2_TNF_PAD; k += 32) {
        __m512i va = _mm512_loadu_si512((const void*)(a + k));
        __m512i vb = _mm512_loadu_si512((const void*)(b + k));
        __m512i d = _mm512_sub_epi16(va, vb);
        acc = _mm512_add_epi32(acc, _mm512_madd_epi16(d, d));
    }
    return _mm512_reduce_add_epi32(acc);
}

void mb2_knn_rows_avx512(
    const int16_t* tnf_q14,
    const float* inv_len,
    const float* abd_mean,
    const float* abd_var,
    const Mb2GraphParams* p,
    uint32_t row_start,
    uint32_t row_end,
    uint32_t* out_nbr,
    uint32_t* out_score,
    uint16_t* out_ptnf,
    uint32_t* out_deg,
    uint16_t* out_best_tnf
) {
    const uint32_t n = p->n_contigs;
    const uint32_t max_e = p->max_edges;
    const float pref_mult = mb2_tnf_prefilter_mult(p->min_p_tnf_prefilter);
    int32_t* norm2 = mb2_alloc_norm2_q14(tnf_q14, n);
    if (!norm2) {
        mb2_knn_rows_scalar(tnf_q14, inv_len, abd_mean, abd_var, p, row_start, row_end,
                            out_nbr, out_score, out_ptnf, out_deg, out_best_tnf);
        return;
    }
    const float max_inv_len = mb2_compute_max_inv_len(inv_len, n);

    uint32_t i = row_start;
    for (; i + 4 <= row_end; i += 4) {
        uint32_t h_len[4] = {0, 0, 0, 0};
        uint16_t best_pt[4] = {0, 0, 0, 0};
        float cur_pref[4] = {pref_mult, pref_mult, pref_mult, pref_mult};
        int32_t row_ub[4] = {0x7FFFFFFF, 0x7FFFFFFF, 0x7FFFFFFF, 0x7FFFFFFF};
        uint32_t last_floor[4] = {0, 0, 0, 0};
        uint32_t* h_nbr[4];
        uint32_t* h_sc[4];
        uint16_t* h_pt[4];
        const int16_t* ti[4];
        float ili[4];
        int32_t ni[4];

        for (int r = 0; r < 4; ++r) {
            uint32_t rel = (i + (uint32_t)r) - row_start;
            h_nbr[r] = out_nbr + (size_t)rel * max_e;
            h_sc[r] = out_score + (size_t)rel * max_e;
            h_pt[r] = out_ptnf + (size_t)rel * max_e;
            ti[r] = tnf_q14 + (size_t)(i + (uint32_t)r) * MB2_TNF_PAD;
            ili[r] = inv_len[i + (uint32_t)r];
            ni[r] = norm2[i + (uint32_t)r];
        }

        uint32_t j = 0;
        for (; j + 4 <= n; j += 4) {
            const int16_t* tj0 = tnf_q14 + (size_t)(j + 0) * MB2_TNF_PAD;
            const int16_t* tj1 = tnf_q14 + (size_t)(j + 1) * MB2_TNF_PAD;
            const int16_t* tj2 = tnf_q14 + (size_t)(j + 2) * MB2_TNF_PAD;
            const int16_t* tj3 = tnf_q14 + (size_t)(j + 3) * MB2_TNF_PAD;
            int32_t dot[4][4];
            mb2_dot_4x4_avx512(ti[0], ti[1], ti[2], ti[3], tj0, tj1, tj2, tj3, dot);
            const int32_t nj0 = norm2[j + 0];
            const int32_t nj1 = norm2[j + 1];
            const int32_t nj2 = norm2[j + 2];
            const int32_t nj3 = norm2[j + 3];

            if (j + 4 <= i || j >= i + 4) {
                for (int r = 0; r < 4; ++r) {
                    const int32_t n_i = ni[r];
                    const int32_t d0 = n_i + nj0 - (dot[r][0] << 1);
                    const int32_t d1 = n_i + nj1 - (dot[r][1] << 1);
                    const int32_t d2 = n_i + nj2 - (dot[r][2] << 1);
                    const int32_t d3 = n_i + nj3 - (dot[r][3] << 1);
                    const int32_t ub = row_ub[r];
                    if ((d0 > ub) & (d1 > ub) & (d2 > ub) & (d3 > ub)) {
                        continue;
                    }
                    const uint32_t row_id = i + (uint32_t)r;
                    const int32_t darr[4] = {d0, d1, d2, d3};
                    for (int c = 0; c < 4; ++c) {
                        if (darr[c] > row_ub[r]) continue;
                        uint32_t col_id = j + (uint32_t)c;
                        uint32_t prev_floor = last_floor[r];
                        mb2_eval_pair_into_heap(
                            row_id, col_id, darr[c], ili[r], inv_len[col_id], pref_mult,
                            &cur_pref[r], &last_floor[r],
                            abd_mean, abd_var, p,
                            h_nbr[r], h_sc[r], h_pt[r], &h_len[r], &best_pt[r]
                        );
                        if (last_floor[r] != prev_floor) {
                            row_ub[r] = mb2_row_max_dsq_ub(best_pt[r], cur_pref[r], ili[r], max_inv_len);
                        }
                    }
                }
            } else {
                const int32_t nj[4] = {nj0, nj1, nj2, nj3};
                for (int r = 0; r < 4; ++r) {
                    const uint32_t row_id = i + (uint32_t)r;
                    const int32_t n_i = ni[r];
                    for (int c = 0; c < 4; ++c) {
                        uint32_t col_id = j + (uint32_t)c;
                        if (col_id == row_id) continue;
                        int32_t dsq = n_i + nj[c] - (dot[r][c] << 1);
                        if (dsq > row_ub[r]) continue;
                        uint32_t prev_floor = last_floor[r];
                        mb2_eval_pair_into_heap(
                            row_id, col_id, dsq, ili[r], inv_len[col_id], pref_mult,
                            &cur_pref[r], &last_floor[r],
                            abd_mean, abd_var, p,
                            h_nbr[r], h_sc[r], h_pt[r], &h_len[r], &best_pt[r]
                        );
                        if (last_floor[r] != prev_floor) {
                            row_ub[r] = mb2_row_max_dsq_ub(best_pt[r], cur_pref[r], ili[r], max_inv_len);
                        }
                    }
                }
            }
        }
        for (; j < n; ++j) {
            const int16_t* tj = tnf_q14 + (size_t)j * MB2_TNF_PAD;
            float ilj = inv_len[j];
            for (int r = 0; r < 4; ++r) {
                uint32_t row_id = i + (uint32_t)r;
                if (j == row_id) continue;
                int32_t dsq = mb2_dist_sq_1x1_avx512(ti[r], tj);
                mb2_eval_pair_into_heap(
                    row_id, j, dsq, ili[r], ilj, pref_mult,
                    &cur_pref[r], &last_floor[r],
                    abd_mean, abd_var, p,
                    h_nbr[r], h_sc[r], h_pt[r], &h_len[r], &best_pt[r]
                );
            }
        }
        for (int r = 0; r < 4; ++r) {
            uint32_t rel = (i + (uint32_t)r) - row_start;
            out_deg[rel] = h_len[r];
            out_best_tnf[rel] = best_pt[r];
        }
    }

    for (; i < row_end; ++i) {
        uint32_t rel = i - row_start;
        uint32_t* h_nbr = out_nbr + (size_t)rel * max_e;
        uint32_t* h_sc = out_score + (size_t)rel * max_e;
        uint16_t* h_pt = out_ptnf + (size_t)rel * max_e;
        uint32_t h_len = 0;
        uint16_t best_pt = 0;
        float cur_pref = pref_mult;
        uint32_t last_floor = 0;

        const int16_t* ti = tnf_q14 + (size_t)i * MB2_TNF_PAD;
        float ili = inv_len[i];
        for (uint32_t j = 0; j < n; ++j) {
            if (j == i) continue;
            const int16_t* tj = tnf_q14 + (size_t)j * MB2_TNF_PAD;
            int32_t dsq = mb2_dist_sq_1x1_avx512(ti, tj);
            mb2_eval_pair_into_heap(
                i, j, dsq, ili, inv_len[j], pref_mult, &cur_pref, &last_floor,
                abd_mean, abd_var, p,
                h_nbr, h_sc, h_pt, &h_len, &best_pt
            );
        }
        out_deg[rel] = h_len;
        out_best_tnf[rel] = best_pt;
    }

    free(norm2);
}
