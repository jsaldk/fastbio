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

/* 4x4 register-tiled AVX2 vpmaddwd exact squared distance for 160 int16 elements (10 x 16).
 * Every accumulation is exact int32 (associative/commutative => 0-ULP bit-exact with scalar!). */
static inline void mb2_dist_sq_4x4_avx2(
    const int16_t* a0, const int16_t* a1, const int16_t* a2, const int16_t* a3,
    const int16_t* b0, const int16_t* b1, const int16_t* b2, const int16_t* b3,
    int32_t out[4][4]
) {
    __m256i c00 = _mm256_setzero_si256(), c01 = _mm256_setzero_si256(), c02 = _mm256_setzero_si256(), c03 = _mm256_setzero_si256();
    __m256i c10 = _mm256_setzero_si256(), c11 = _mm256_setzero_si256(), c12 = _mm256_setzero_si256(), c13 = _mm256_setzero_si256();
    __m256i c20 = _mm256_setzero_si256(), c21 = _mm256_setzero_si256(), c22 = _mm256_setzero_si256(), c23 = _mm256_setzero_si256();
    __m256i c30 = _mm256_setzero_si256(), c31 = _mm256_setzero_si256(), c32 = _mm256_setzero_si256(), c33 = _mm256_setzero_si256();

    /* Only 136 elements are non-zero (lanes 136..159 are 0), so 9 x 16 = 144 covers all 136! */
    for (int k = 0; k < 144; k += 16) {
        __m256i va0 = _mm256_loadu_si256((const __m256i*)(a0 + k));
        __m256i va1 = _mm256_loadu_si256((const __m256i*)(a1 + k));
        __m256i va2 = _mm256_loadu_si256((const __m256i*)(a2 + k));
        __m256i va3 = _mm256_loadu_si256((const __m256i*)(a3 + k));

        __m256i vb0 = _mm256_loadu_si256((const __m256i*)(b0 + k));
        __m256i d;
        d = _mm256_sub_epi16(va0, vb0); c00 = _mm256_add_epi32(c00, _mm256_madd_epi16(d, d));
        d = _mm256_sub_epi16(va1, vb0); c10 = _mm256_add_epi32(c10, _mm256_madd_epi16(d, d));
        d = _mm256_sub_epi16(va2, vb0); c20 = _mm256_add_epi32(c20, _mm256_madd_epi16(d, d));
        d = _mm256_sub_epi16(va3, vb0); c30 = _mm256_add_epi32(c30, _mm256_madd_epi16(d, d));

        __m256i vb1 = _mm256_loadu_si256((const __m256i*)(b1 + k));
        d = _mm256_sub_epi16(va0, vb1); c01 = _mm256_add_epi32(c01, _mm256_madd_epi16(d, d));
        d = _mm256_sub_epi16(va1, vb1); c11 = _mm256_add_epi32(c11, _mm256_madd_epi16(d, d));
        d = _mm256_sub_epi16(va2, vb1); c21 = _mm256_add_epi32(c21, _mm256_madd_epi16(d, d));
        d = _mm256_sub_epi16(va3, vb1); c31 = _mm256_add_epi32(c31, _mm256_madd_epi16(d, d));

        __m256i vb2 = _mm256_loadu_si256((const __m256i*)(b2 + k));
        d = _mm256_sub_epi16(va0, vb2); c02 = _mm256_add_epi32(c02, _mm256_madd_epi16(d, d));
        d = _mm256_sub_epi16(va1, vb2); c12 = _mm256_add_epi32(c12, _mm256_madd_epi16(d, d));
        d = _mm256_sub_epi16(va2, vb2); c22 = _mm256_add_epi32(c22, _mm256_madd_epi16(d, d));
        d = _mm256_sub_epi16(va3, vb2); c32 = _mm256_add_epi32(c32, _mm256_madd_epi16(d, d));

        __m256i vb3 = _mm256_loadu_si256((const __m256i*)(b3 + k));
        d = _mm256_sub_epi16(va0, vb3); c03 = _mm256_add_epi32(c03, _mm256_madd_epi16(d, d));
        d = _mm256_sub_epi16(va1, vb3); c13 = _mm256_add_epi32(c13, _mm256_madd_epi16(d, d));
        d = _mm256_sub_epi16(va2, vb3); c23 = _mm256_add_epi32(c23, _mm256_madd_epi16(d, d));
        d = _mm256_sub_epi16(va3, vb3); c33 = _mm256_add_epi32(c33, _mm256_madd_epi16(d, d));
    }

    out[0][0] = mb2_hsum256_epi32(c00); out[0][1] = mb2_hsum256_epi32(c01);
    out[0][2] = mb2_hsum256_epi32(c02); out[0][3] = mb2_hsum256_epi32(c03);
    out[1][0] = mb2_hsum256_epi32(c10); out[1][1] = mb2_hsum256_epi32(c11);
    out[1][2] = mb2_hsum256_epi32(c12); out[1][3] = mb2_hsum256_epi32(c13);
    out[2][0] = mb2_hsum256_epi32(c20); out[2][1] = mb2_hsum256_epi32(c21);
    out[2][2] = mb2_hsum256_epi32(c22); out[2][3] = mb2_hsum256_epi32(c23);
    out[3][0] = mb2_hsum256_epi32(c30); out[3][1] = mb2_hsum256_epi32(c31);
    out[3][2] = mb2_hsum256_epi32(c32); out[3][3] = mb2_hsum256_epi32(c33);
}

static inline int32_t mb2_dist_sq_1x1_avx2(const int16_t* a, const int16_t* b) {
    __m256i acc = _mm256_setzero_si256();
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

    uint32_t i = row_start;
    for (; i + 4 <= row_end; i += 4) {
        uint32_t h_len[4] = {0, 0, 0, 0};
        uint16_t best_pt[4] = {0, 0, 0, 0};
        float cur_pref[4] = {pref_mult, pref_mult, pref_mult, pref_mult};
        uint32_t last_floor[4] = {0, 0, 0, 0};
        uint32_t* h_nbr[4];
        uint32_t* h_sc[4];
        uint16_t* h_pt[4];
        const int16_t* ti[4];
        float ili[4];

        for (int r = 0; r < 4; ++r) {
            uint32_t rel = (i + (uint32_t)r) - row_start;
            h_nbr[r] = out_nbr + (size_t)rel * max_e;
            h_sc[r] = out_score + (size_t)rel * max_e;
            h_pt[r] = out_ptnf + (size_t)rel * max_e;
            ti[r] = tnf_q14 + (size_t)(i + (uint32_t)r) * MB2_TNF_PAD;
            ili[r] = inv_len[i + (uint32_t)r];
        }

        uint32_t j = 0;
        for (; j + 4 <= n; j += 4) {
            const int16_t* tj0 = tnf_q14 + (size_t)(j + 0) * MB2_TNF_PAD;
            const int16_t* tj1 = tnf_q14 + (size_t)(j + 1) * MB2_TNF_PAD;
            const int16_t* tj2 = tnf_q14 + (size_t)(j + 2) * MB2_TNF_PAD;
            const int16_t* tj3 = tnf_q14 + (size_t)(j + 3) * MB2_TNF_PAD;
            int32_t dsq[4][4];
            mb2_dist_sq_4x4_avx2(ti[0], ti[1], ti[2], ti[3], tj0, tj1, tj2, tj3, dsq);

            for (int r = 0; r < 4; ++r) {
                uint32_t row_id = i + (uint32_t)r;
                for (int c = 0; c < 4; ++c) {
                    uint32_t col_id = j + (uint32_t)c;
                    if (col_id == row_id) continue;
                    mb2_eval_pair_into_heap(
                        row_id, col_id, dsq[r][c], ili[r], inv_len[col_id], pref_mult,
                        &cur_pref[r], &last_floor[r],
                        abd_mean, abd_var, p,
                        h_nbr[r], h_sc[r], h_pt[r], &h_len[r], &best_pt[r]
                    );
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
}
