#include "mb2_simd_common.h"
#include <immintrin.h>

static inline int32_t mb2_hsum256_epi32(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_srli_si128(s, 8));
    s = _mm_add_epi32(s, _mm_srli_si128(s, 4));
    return _mm_cvtsi128_si32(s);
}

/* Horizontally sum 2 __m256i vectors into two int32 scalars [sum(v0), sum(v1)]. */
static inline void mb2_hsum2_256_epi32(__m256i v0, __m256i v1, int32_t* s0, int32_t* s1) {
    __m256i h = _mm256_hadd_epi32(v0, v1);
    h = _mm256_hadd_epi32(h, h);
    __m128i lo = _mm256_castsi256_si128(h);
    __m128i hi = _mm256_extracti128_si256(h, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    *s0 = _mm_cvtsi128_si32(s);
    *s1 = _mm_extract_epi32(s, 1);
}

/* 4x2 register-tiled AVX2 vpmaddwd exact dot product for 144 int16 elements (9 x 16).
 * Uses 8 accumulators + 4 va + 1 vb = 13 YMM registers (ZERO register spills on AVX2!).
 * dist_sq(a, b) = norm2[a] + norm2[b] - 2 * dot(a, b) is 0-ULP bit-exact with scalar. */
static inline void mb2_dot_4x2_avx2(
    const int16_t* a0, const int16_t* a1, const int16_t* a2, const int16_t* a3,
    const int16_t* b0, const int16_t* b1,
    int32_t out[4][2]
) {
    __m256i c00 = _mm256_setzero_si256(), c01 = _mm256_setzero_si256();
    __m256i c10 = _mm256_setzero_si256(), c11 = _mm256_setzero_si256();
    __m256i c20 = _mm256_setzero_si256(), c21 = _mm256_setzero_si256();
    __m256i c30 = _mm256_setzero_si256(), c31 = _mm256_setzero_si256();

    #pragma GCC unroll 9
    for (int k = 0; k < 144; k += 16) {
        __m256i va0 = _mm256_loadu_si256((const __m256i*)(a0 + k));
        __m256i va1 = _mm256_loadu_si256((const __m256i*)(a1 + k));
        __m256i va2 = _mm256_loadu_si256((const __m256i*)(a2 + k));
        __m256i va3 = _mm256_loadu_si256((const __m256i*)(a3 + k));

        __m256i vb = _mm256_loadu_si256((const __m256i*)(b0 + k));
        c00 = _mm256_add_epi32(c00, _mm256_madd_epi16(va0, vb));
        c10 = _mm256_add_epi32(c10, _mm256_madd_epi16(va1, vb));
        c20 = _mm256_add_epi32(c20, _mm256_madd_epi16(va2, vb));
        c30 = _mm256_add_epi32(c30, _mm256_madd_epi16(va3, vb));

        vb = _mm256_loadu_si256((const __m256i*)(b1 + k));
        c01 = _mm256_add_epi32(c01, _mm256_madd_epi16(va0, vb));
        c11 = _mm256_add_epi32(c11, _mm256_madd_epi16(va1, vb));
        c21 = _mm256_add_epi32(c21, _mm256_madd_epi16(va2, vb));
        c31 = _mm256_add_epi32(c31, _mm256_madd_epi16(va3, vb));
    }

    mb2_hsum2_256_epi32(c00, c01, &out[0][0], &out[0][1]);
    mb2_hsum2_256_epi32(c10, c11, &out[1][0], &out[1][1]);
    mb2_hsum2_256_epi32(c20, c21, &out[2][0], &out[2][1]);
    mb2_hsum2_256_epi32(c30, c31, &out[3][0], &out[3][1]);
}

static inline int32_t mb2_dist_sq_1x1_avx2(const int16_t* a, const int16_t* b) {
    __m256i acc = _mm256_setzero_si256();
    #pragma GCC unroll 9
    for (int k = 0; k < 144; k += 16) {
        __m256i va = _mm256_loadu_si256((const __m256i*)(a + k));
        __m256i vb = _mm256_loadu_si256((const __m256i*)(b + k));
        __m256i d = _mm256_sub_epi16(va, vb);
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(d, d));
    }
    return mb2_hsum256_epi32(acc);
}

void mb2_knn_rows_avx2(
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
        for (; j + 2 <= n; j += 2) {
            const int16_t* tj0 = tnf_q14 + (size_t)(j + 0) * MB2_TNF_PAD;
            const int16_t* tj1 = tnf_q14 + (size_t)(j + 1) * MB2_TNF_PAD;
            int32_t dot[4][2];
            mb2_dot_4x2_avx2(ti[0], ti[1], ti[2], ti[3], tj0, tj1, dot);
            const int32_t nj0 = norm2[j + 0];
            const int32_t nj1 = norm2[j + 1];

            if (j + 2 <= i || j >= i + 4) {
                for (int r = 0; r < 4; ++r) {
                    const int32_t n_i = ni[r];
                    const int32_t d0 = n_i + nj0 - (dot[r][0] << 1);
                    const int32_t d1 = n_i + nj1 - (dot[r][1] << 1);
                    const int32_t ub = row_ub[r];
                    if ((d0 > ub) & (d1 > ub)) {
                        continue;
                    }
                    const uint32_t row_id = i + (uint32_t)r;
                    if (d0 <= row_ub[r]) {
                        uint32_t col_id = j + 0u;
                        uint32_t prev_floor = last_floor[r];
                        mb2_eval_pair_into_heap(
                            row_id, col_id, d0, ili[r], inv_len[col_id], pref_mult,
                            &cur_pref[r], &last_floor[r],
                            abd_mean, abd_var, p,
                            h_nbr[r], h_sc[r], h_pt[r], &h_len[r], &best_pt[r]
                        );
                        if (last_floor[r] != prev_floor) {
                            row_ub[r] = mb2_row_max_dsq_ub(best_pt[r], cur_pref[r], ili[r], max_inv_len);
                        }
                    }
                    if (d1 <= row_ub[r]) {
                        uint32_t col_id = j + 1u;
                        uint32_t prev_floor = last_floor[r];
                        mb2_eval_pair_into_heap(
                            row_id, col_id, d1, ili[r], inv_len[col_id], pref_mult,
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
                const int32_t nj[2] = {nj0, nj1};
                for (int r = 0; r < 4; ++r) {
                    const uint32_t row_id = i + (uint32_t)r;
                    const int32_t n_i = ni[r];
                    for (int c = 0; c < 2; ++c) {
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
                int32_t dsq = mb2_dist_sq_1x1_avx2(ti[r], tj);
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
            int32_t dsq = mb2_dist_sq_1x1_avx2(ti, tj);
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
