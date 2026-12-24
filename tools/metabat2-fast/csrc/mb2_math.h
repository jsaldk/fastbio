#ifndef MB2_MATH_H
#define MB2_MATH_H

#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <math.h>

#define MB2_TNF_DIM 136
#define MB2_TNF_PAD 160
#define MB2_TNF_SCALE 14000.0f
#define MB2_TNF_INV_SCALE_SQ (1.0f / (MB2_TNF_SCALE * MB2_TNF_SCALE))

/* Intra-genome biological baseline variance + finite-length sampling coefficient */
#define MB2_TNF_BIO_VAR 0.0064f
#define MB2_TNF_LEN_COEFF 120.0f
#define MB2_TNF_MID_MULT 1.45f
#define MB2_TNF_SCALE_MULT 0.22f

#ifdef __CUDACC__
#define MB2_HD __host__ __device__ __forceinline__
#else
#define MB2_HD static inline
#endif

MB2_HD uint32_t mb2_f32_to_u32(float x) {
    uint32_t u;
    memcpy(&u, &x, sizeof(u));
    return u;
}

MB2_HD float mb2_u32_to_f32(uint32_t u) {
    float x;
    memcpy(&x, &u, sizeof(x));
    return x;
}

/* Pure IEEE-754 deterministic exp(x), 0-ULP identical on CPU (-ffp-contract=off) and GPU (--fmad=false). */
MB2_HD float mb2_exp_rn(float x) {
    if (x <= -87.0f) return 0.0f;
    if (x >= 88.0f) return 1.65163625e38f;
    float z = x * 1.4426950408889634f;
    int32_t k = (z >= 0.0f) ? (int32_t)(z + 0.5f) : (int32_t)(z - 0.5f);
    float kf = (float)k;
    float r = (x - kf * 0.693145751953125f) - kf * 1.428606765330187e-6f;
    float p = 0.0013888889f;
    p = 0.0083333338f + r * p;
    p = 0.0416666679f + r * p;
    p = 0.1666666716f + r * p;
    p = 0.5f + r * p;
    p = 1.0f + r * p;
    p = 1.0f + r * p;
    uint32_t pow2_bits = (uint32_t)(k + 127) << 23;
    return p * mb2_u32_to_f32(pow2_bits);
}

/* Pure IEEE-754 deterministic ln(x) for x > 0. */
MB2_HD float mb2_log_rn(float x) {
    if (x <= 1.0e-37f) return -85.19565f;
    uint32_t bits = mb2_f32_to_u32(x);
    int32_t e = (int32_t)((bits >> 23) & 0xFFu) - 127;
    float m = mb2_u32_to_f32((bits & 0x007FFFFFu) | 0x3F800000u);
    if (m > 1.4142135623730951f) {
        m = m * 0.5f;
        e += 1;
    }
    float t = (m - 1.0f) / (m + 1.0f);
    float s = t * t;
    float p = 0.11111111f;
    p = 0.14285715f + s * p;
    p = 0.2f + s * p;
    p = 0.33333334f + s * p;
    p = 1.0f + s * p;
    return (2.0f * t) * p + (float)e * 0.6931471805599453f;
}

/* Pure IEEE-754 deterministic erfc(x) via Abramowitz & Stegun 7.1.26. */
MB2_HD float mb2_erfc_rn(float x) {
    int neg = (x < 0.0f);
    float ax = neg ? -x : x;
    if (ax >= 9.0f) return neg ? 2.0f : 0.0f;
    float t = 1.0f / (1.0f + 0.3275911f * ax);
    float p = 1.061405429f;
    p = -1.453152027f + t * p;
    p = 1.421413741f + t * p;
    p = -0.284496736f + t * p;
    p = 0.254829592f + t * p;
    float r = (t * p) * mb2_exp_rn(-(ax * ax));
    if (r < 0.0f) r = 0.0f;
    if (r > 1.0f) r = 1.0f;
    return neg ? (2.0f - r) : r;
}

/* Pure IEEE-754 deterministic cbrt(x) for x > 0. */
MB2_HD float mb2_cbrt_rn(float x) {
    if (x <= 0.0f) return 0.0f;
    float y = mb2_exp_rn(mb2_log_rn(x) * 0.3333333432674408f);
    float y2 = y * y;
    y = y - (y2 * y - x) / (3.0f * y2);
    y2 = y * y;
    y = y - (y2 * y - x) / (3.0f * y2);
    return y;
}

/* TNF logistic similarity probability in [0, 1] from exact integer squared distance. */
MB2_HD float mb2_tnf_prob_from_sq(int32_t dist_sq_i32, float inv_len_sum) {
    float d2 = (float)dist_sq_i32 * MB2_TNF_INV_SCALE_SQ;
    float d = (d2 > 0.0f) ? sqrtf(d2) : 0.0f;
    float sigma = sqrtf(MB2_TNF_BIO_VAR + MB2_TNF_LEN_COEFF * inv_len_sum);
    float b = MB2_TNF_MID_MULT * sigma;
    float c = MB2_TNF_SCALE_MULT * sigma;
    float z = (d - b) / c;
    if (z >= 40.0f) return 0.0f;
    if (z <= -40.0f) return 1.0f;
    return 1.0f / (1.0f + mb2_exp_rn(z));
}

/* Pre-filter multiplier C such that P_TNF >= min_p_tnf => dist_sq_i32 <= C * (BIO_VAR + LEN_COEFF * inv_len_sum). */
MB2_HD float mb2_tnf_prefilter_mult(float min_p_tnf) {
    if (min_p_tnf <= 1.0e-5f) return 1.0e20f;
    if (min_p_tnf >= 0.99999f) return 0.0f;
    float z_max = mb2_log_rn((1.0f - min_p_tnf) / min_p_tnf);
    float mult = MB2_TNF_MID_MULT + MB2_TNF_SCALE_MULT * z_max;
    if (mult <= 0.0f) return 0.0f;
    /* Add tiny safety margin (1.001) so rounding never falsely prunes a boundary pair. */
    float m2 = mult * mult * 1.001f;
    return m2 * (MB2_TNF_SCALE * MB2_TNF_SCALE);
}

/* Multi-sample abundance similarity probability in [0, 1] via chi-square survival (exact for k=1,2; Wilson-Hilferty for k>=3). */
MB2_HD float mb2_abd_prob(
    const float* mean_a,
    const float* var_a,
    const float* mean_b,
    const float* var_b,
    uint32_t n_samples,
    float min_cv
) {
    float chi2 = 0.0f;
    uint32_t n_eff = 0;
    for (uint32_t s = 0; s < n_samples; ++s) {
        float ma = mean_a[s];
        float mb = mean_b[s];
        if (ma >= min_cv || mb >= min_cv) {
            float diff = ma - mb;
            float denom = var_a[s] + var_b[s];
            chi2 = chi2 + (diff * diff) / denom;
            n_eff += 1;
        }
    }
    if (n_eff == 0) return 0.0f;
    if (n_eff == 1) {
        return mb2_erfc_rn(sqrtf(chi2 * 0.5f));
    }
    if (n_eff == 2) {
        return mb2_exp_rn(-0.5f * chi2);
    }
    if (chi2 <= 0.0f) return 1.0f;
    float kf = (float)n_eff;
    float a = 2.0f / (9.0f * kf);
    float x = mb2_cbrt_rn(chi2 / kf);
    float z = (x - (1.0f - a)) / sqrtf(a);
    float p = 0.5f * mb2_erfc_rn(z * 0.7071067811865475f);
    if (p < 0.0f) p = 0.0f;
    if (p > 1.0f) p = 1.0f;
    return p;
}

/* Adaptive abundance weight w_abd in [0, 0.75]. */
MB2_HD float mb2_abd_weight(uint32_t n_samples) {
    if (n_samples == 0) return 0.0f;
    float w = (float)n_samples / ((float)n_samples + 1.5f);
    return (w > 0.75f) ? 0.75f : w;
}

/* Compute exact deterministic composite score in [0, 1000000] (percent * 10000). */
MB2_HD uint32_t mb2_composite_score_u32(float p_tnf, float p_abd, float w_abd) {
    if (p_tnf <= 1.0e-7f) return 0u;
    float p_comp;
    if (w_abd <= 0.0f) {
        p_comp = p_tnf;
    } else {
        if (p_abd <= 1.0e-7f) return 0u;
        float lp = (1.0f - w_abd) * mb2_log_rn(p_tnf) + w_abd * mb2_log_rn(p_abd);
        p_comp = mb2_exp_rn(lp);
    }
    if (p_comp <= 0.0f) return 0u;
    if (p_comp >= 1.0f) return 1000000u;
    return (uint32_t)(p_comp * 1000000.0f + 0.5f);
}

/* Min-heap comparator: returns 1 if edge A is WORSE than edge B (i.e. A sits higher in min-heap to be evicted first).
 * Higher score is better; on tie, SMALLER neighbor id is better (so LARGER neighbor id is worse). */
MB2_HD int mb2_edge_worse(uint32_t score_a, uint32_t nbr_a, uint32_t score_b, uint32_t nbr_b) {
    return (score_a < score_b) || (score_a == score_b && nbr_a > nbr_b);
}

/* Push (score, p_tnf_u16, nbr) into a fixed-capacity min-heap of size max_edges. */
MB2_HD void mb2_topk_push(
    uint32_t* heap_nbr,
    uint32_t* heap_score,
    uint16_t* heap_ptnf,
    uint32_t* heap_len,
    uint32_t max_edges,
    uint32_t nbr,
    uint32_t score,
    uint16_t ptnf_u16
) {
    uint32_t len = *heap_len;
    if (max_edges == 0) return;
    if (len < max_edges) {
        uint32_t pos = len;
        *heap_len = len + 1;
        while (pos > 0) {
            uint32_t parent = (pos - 1) >> 1;
            if (mb2_edge_worse(score, nbr, heap_score[parent], heap_nbr[parent])) {
                heap_nbr[pos] = heap_nbr[parent];
                heap_score[pos] = heap_score[parent];
                heap_ptnf[pos] = heap_ptnf[parent];
                pos = parent;
            } else {
                break;
            }
        }
        heap_nbr[pos] = nbr;
        heap_score[pos] = score;
        heap_ptnf[pos] = ptnf_u16;
    } else if (mb2_edge_worse(heap_score[0], heap_nbr[0], score, nbr)) {
        uint32_t pos = 0;
        for (;;) {
            uint32_t left = (pos << 1) + 1;
            if (left >= max_edges) break;
            uint32_t right = left + 1;
            uint32_t worst = left;
            if (right < max_edges && mb2_edge_worse(heap_score[right], heap_nbr[right], heap_score[left], heap_nbr[left])) {
                worst = right;
            }
            if (mb2_edge_worse(heap_score[worst], heap_nbr[worst], score, nbr)) {
                heap_nbr[pos] = heap_nbr[worst];
                heap_score[pos] = heap_score[worst];
                heap_ptnf[pos] = heap_ptnf[worst];
                pos = worst;
            } else {
                break;
            }
        }
        heap_nbr[pos] = nbr;
        heap_score[pos] = score;
        heap_ptnf[pos] = ptnf_u16;
    }
}

#endif /* MB2_MATH_H */
