#include "simd_kernels.h"
#include <math.h>

static inline float log2_sum_exp_scalar(float a, float b) {
    if (a < -1.0e20f) return b;
    if (b < -1.0e20f) return a;
    float hi = (a >= b) ? a : b;
    float diff = fabsf(a - b);
    if (diff >= 24.0f) return hi;
    return hi + log2f(1.0f + exp2f(-diff));
}

void ifast_cm_cyk_relax_scalar(float* dst, const float* src, float add_val, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        float cand = src[i] + add_val;
        if (cand > dst[i]) dst[i] = cand;
    }
}

void ifast_cm_inside_relax_scalar(float* dst, const float* src, float add_val, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        dst[i] = log2_sum_exp_scalar(dst[i], src[i] + add_val);
    }
}

void ifast_cm_add_emit_vec_scalar(float* dst, const float* emit_vec, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        dst[i] += emit_vec[i];
    }
}

static inline void cm_add_const_scalar(float* dst, float val, size_t n) {
    for (size_t i = 0; i < n; ++i) dst[i] += val;
}

#define CM_RELAX_CYK(dst, src, add_val, n)    ifast_cm_cyk_relax_scalar((dst), (src), (add_val), (n))
#define CM_RELAX_INSIDE(dst, src, add_val, n) ifast_cm_inside_relax_scalar((dst), (src), (add_val), (n))
#define CM_ADD_CONST(dst, add_val, n)         cm_add_const_scalar((dst), (add_val), (n))
#define CM_DP_FN                              ifast_cm_dp_scalar
#include "cm_dp_body.inc"
