#ifndef MB2_SIMD_COMMON_H
#define MB2_SIMD_COMMON_H

#include "mb2_simd.h"
#include "mb2_math.h"

/* Compute exact tightened prefilter multiplier once heap is full.
 * Guaranteed 100% mathematically exact: any pair that could enter the heap
 * OR improve best_tnf_u16 passes the returned multiplier. */
static inline float mb2_tighten_prefilter(
    uint32_t heap_min_score,
    uint16_t best_tnf_u16,
    float init_pref_mult,
    float w_abd
) {
    if (best_tnf_u16 < 60000u || heap_min_score == 0u) {
        return init_pref_mult;
    }
    float min_p_comp = (float)heap_min_score * 1.0e-6f;
    float min_p_tnf_heap = (w_abd <= 0.0f)
        ? min_p_comp
        : mb2_exp_rn(mb2_log_rn(min_p_comp) / (1.0f - w_abd));
    float best_p = (float)best_tnf_u16 * (1.0f / 65535.0f);
    float eff_p = (min_p_tnf_heap < best_p) ? min_p_tnf_heap : best_p;
    float m = mb2_tnf_prefilter_mult(eff_p);
    return (m < init_pref_mult) ? m : init_pref_mult;
}

/* Process one candidate pair (i, j) given exact dist_sq_i32. */
static inline void mb2_eval_pair_into_heap(
    uint32_t i,
    uint32_t j,
    int32_t dist_sq,
    float inv_len_i,
    float inv_len_j,
    float init_pref_mult,
    float* cur_pref_mult,
    uint32_t* last_heap_floor,
    const float* abd_mean,
    const float* abd_var,
    const Mb2GraphParams* p,
    uint32_t* heap_nbr,
    uint32_t* heap_score,
    uint16_t* heap_ptnf,
    uint32_t* heap_len,
    uint16_t* best_tnf_u16
) {
    float inv_sum = inv_len_i + inv_len_j;
    float base_var = MB2_TNF_BIO_VAR + MB2_TNF_LEN_COEFF * inv_sum;
    if ((float)dist_sq > (*cur_pref_mult) * base_var) {
        if (*best_tnf_u16 >= 60000u) {
            return;
        }
        float p_tnf = mb2_tnf_prob_from_sq(dist_sq, inv_sum);
        uint16_t pt16 = (uint16_t)(p_tnf * 65535.0f + 0.5f);
        if (pt16 > *best_tnf_u16) *best_tnf_u16 = pt16;
        return;
    }

    float p_tnf = mb2_tnf_prob_from_sq(dist_sq, inv_sum);
    uint16_t pt16 = (uint16_t)(p_tnf * 65535.0f + 0.5f);
    if (pt16 > *best_tnf_u16) *best_tnf_u16 = pt16;

    if (p_tnf < p->min_p_tnf_user) {
        return;
    }

    float p_abd = 1.0f;
    if (p->n_samples > 0) {
        size_t off_i = (size_t)i * (size_t)p->n_samples;
        size_t off_j = (size_t)j * (size_t)p->n_samples;
        p_abd = mb2_abd_prob(
            abd_mean + off_i,
            abd_var + off_i,
            abd_mean + off_j,
            abd_var + off_j,
            p->n_samples,
            p->min_cv
        );
    }

    uint32_t score = mb2_composite_score_u32(p_tnf, p_abd, p->w_abd);
    if (score >= p->min_score_u32) {
        mb2_topk_push(
            heap_nbr,
            heap_score,
            heap_ptnf,
            heap_len,
            p->max_edges,
            j,
            score,
            pt16
        );
        if (*heap_len == p->max_edges && heap_score[0] > *last_heap_floor) {
            *last_heap_floor = heap_score[0];
            *cur_pref_mult = mb2_tighten_prefilter(
                heap_score[0],
                *best_tnf_u16,
                init_pref_mult,
                p->w_abd
            );
        }
    }
}

#endif /* MB2_SIMD_COMMON_H */
