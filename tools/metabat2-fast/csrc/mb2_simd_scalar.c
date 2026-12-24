#include "mb2_simd_common.h"

static const uint8_t MB2_BASE_LUT[256] = {
    255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,
    255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,
    255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,
    255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,
    255,  0,255,  1,255,255,255,  2,255,255,255,255,255,255,255,255,
    255,255,255,255,  3,255,255,255,255,255,255,255,255,255,255,255,
    255,  0,255,  1,255,255,255,  2,255,255,255,255,255,255,255,255,
    255,255,255,255,  3,255,255,255,255,255,255,255,255,255,255,255,
    255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,
    255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,
    255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,
    255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,
    255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,
    255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,
    255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,
    255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255
};

void mb2_count_tnf_seq(
    const uint8_t* seq,
    size_t len,
    const uint8_t* canon_lut,
    uint32_t* counts136
) {
    memset(counts136, 0, MB2_TNF_DIM * sizeof(uint32_t));
    uint32_t code = 0;
    uint32_t valid = 0;
    for (size_t i = 0; i < len; ++i) {
        uint8_t b = MB2_BASE_LUT[seq[i]];
        if (b < 4u) {
            code = ((code << 2) | (uint32_t)b) & 0xFFu;
            valid += 1;
            if (valid >= 4u) {
                counts136[canon_lut[code]] += 1u;
            }
        } else {
            valid = 0;
            code = 0;
        }
    }
}

static inline int32_t mb2_dist_sq_scalar(const int16_t* a, const int16_t* b) {
    int32_t sum = 0;
    for (int k = 0; k < MB2_TNF_DIM; ++k) {
        int32_t d = (int32_t)a[k] - (int32_t)b[k];
        sum += d * d;
    }
    return sum;
}

void mb2_score_pair_ref(
    const int16_t* tnf_a,
    const int16_t* tnf_b,
    float inv_len_a,
    float inv_len_b,
    const float* mean_a,
    const float* var_a,
    const float* mean_b,
    const float* var_b,
    uint32_t n_samples,
    float min_cv,
    float w_abd,
    float* out_p_tnf,
    float* out_p_abd,
    uint32_t* out_score_u32
) {
    int32_t dsq = mb2_dist_sq_scalar(tnf_a, tnf_b);
    float pt = mb2_tnf_prob_from_sq(dsq, inv_len_a + inv_len_b);
    float pa = (n_samples > 0) ? mb2_abd_prob(mean_a, var_a, mean_b, var_b, n_samples, min_cv) : 1.0f;
    uint32_t sc = mb2_composite_score_u32(pt, pa, w_abd);
    *out_p_tnf = pt;
    *out_p_abd = pa;
    *out_score_u32 = sc;
}

void mb2_knn_rows_scalar(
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

    for (uint32_t i = row_start; i < row_end; ++i) {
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
            int32_t dsq = mb2_dist_sq_scalar(ti, tj);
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
