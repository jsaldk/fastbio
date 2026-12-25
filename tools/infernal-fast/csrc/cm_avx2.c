#include "simd_kernels.h"
#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

/* Fast vectorized 2^(-x) for x in [0, 24], accurate to ~1e-5 relative error */
static inline __m256 fast_exp2_neg_avx2(__m256 x) {
    /* Clamp x to [0, 24] */
    x = _mm256_min_ps(_mm256_max_ps(x, _mm256_setzero_ps()), _mm256_set1_ps(24.0f));
    /* Split -x = k + f, where k = floor(-x) in [-24, 0], f in [0, 1) */
    __m256 nx = _mm256_sub_ps(_mm256_setzero_ps(), x);
    __m256 kf = _mm256_floor_ps(nx);
    __m256 f = _mm256_sub_ps(nx, kf);
    /* Minimax polynomial for 2^f on [0, 1] */
    __m256 p = _mm256_set1_ps(0.0018775767f);
    p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(0.0089893397f));
    p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(0.055826318f));
    p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(0.24015362f));
    p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(0.69315308f));
    p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(1.0f));
    /* Multiply by 2^k via IEEE-754 exponent bits */
    __m256i ki = _mm256_add_epi32(_mm256_cvtps_epi32(kf), _mm256_set1_epi32(127));
    __m256 pow2k = _mm256_castsi256_ps(_mm256_slli_epi32(ki, 23));
    return _mm256_mul_ps(p, pow2k);
}

/* Fast vectorized log2(1 + t) for t in [0, 1], accurate to < 2e-5 bits via atanh series:
 * z = t / (2 + t) in [0, 1/3], log2(1 + t) = (2/ln2) * z * (1 + z^2/3 + z^4/5 + z^6/7).
 * Uses reciprocal + 1 Newton-Raphson refinement to avoid slow vdivps. */
static inline __m256 fast_log2_1p_avx2(__m256 t) {
    __m256 d = _mm256_add_ps(_mm256_set1_ps(2.0f), t);
    __m256 r = _mm256_rcp_ps(d);
    r = _mm256_mul_ps(r, _mm256_fnmadd_ps(d, r, _mm256_set1_ps(2.0f)));
    __m256 z = _mm256_mul_ps(t, r);
    __m256 z2 = _mm256_mul_ps(z, z);
    __m256 p = _mm256_set1_ps(1.0f / 7.0f);
    p = _mm256_fmadd_ps(p, z2, _mm256_set1_ps(1.0f / 5.0f));
    p = _mm256_fmadd_ps(p, z2, _mm256_set1_ps(1.0f / 3.0f));
    p = _mm256_fmadd_ps(p, z2, _mm256_set1_ps(1.0f));
    return _mm256_mul_ps(_mm256_mul_ps(_mm256_set1_ps(2.8853900817779268f), z), p);
}

static inline __m128 fast_exp2_neg_sse(__m128 x) {
    x = _mm_min_ps(_mm_max_ps(x, _mm_setzero_ps()), _mm_set1_ps(24.0f));
    __m128 nx = _mm_sub_ps(_mm_setzero_ps(), x);
    __m128 kf = _mm_floor_ps(nx);
    __m128 f = _mm_sub_ps(nx, kf);
    __m128 p = _mm_set1_ps(0.0018775767f);
    p = _mm_fmadd_ps(p, f, _mm_set1_ps(0.0089893397f));
    p = _mm_fmadd_ps(p, f, _mm_set1_ps(0.055826318f));
    p = _mm_fmadd_ps(p, f, _mm_set1_ps(0.24015362f));
    p = _mm_fmadd_ps(p, f, _mm_set1_ps(0.69315308f));
    p = _mm_fmadd_ps(p, f, _mm_set1_ps(1.0f));
    __m128i ki = _mm_add_epi32(_mm_cvtps_epi32(kf), _mm_set1_epi32(127));
    __m128 pow2k = _mm_castsi128_ps(_mm_slli_epi32(ki, 23));
    return _mm_mul_ps(p, pow2k);
}

static inline __m128 fast_log2_1p_sse(__m128 t) {
    __m128 d = _mm_add_ps(_mm_set1_ps(2.0f), t);
    __m128 r = _mm_rcp_ps(d);
    r = _mm_mul_ps(r, _mm_fnmadd_ps(d, r, _mm_set1_ps(2.0f)));
    __m128 z = _mm_mul_ps(t, r);
    __m128 z2 = _mm_mul_ps(z, z);
    __m128 p = _mm_set1_ps(1.0f / 7.0f);
    p = _mm_fmadd_ps(p, z2, _mm_set1_ps(1.0f / 5.0f));
    p = _mm_fmadd_ps(p, z2, _mm_set1_ps(1.0f / 3.0f));
    p = _mm_fmadd_ps(p, z2, _mm_set1_ps(1.0f));
    return _mm_mul_ps(_mm_mul_ps(_mm_set1_ps(2.8853900817779268f), z), p);
}

void ifast_cm_cyk_relax_avx2(float* dst, const float* src, float add_val, size_t n) {
    __m256 v_add = _mm256_set1_ps(add_val);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 d = _mm256_loadu_ps(dst + i);
        __m256 s = _mm256_add_ps(_mm256_loadu_ps(src + i), v_add);
        _mm256_storeu_ps(dst + i, _mm256_max_ps(d, s));
    }
    for (; i < n; ++i) {
        float cand = src[i] + add_val;
        if (cand > dst[i]) dst[i] = cand;
    }
}

void ifast_cm_inside_relax_avx2(float* dst, const float* src, float add_val, size_t n) {
    const __m256 v_add = _mm256_set1_ps(add_val);
    const __m256 v_cut = _mm256_set1_ps(24.0f);
    const __m256 v_zero = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 a = _mm256_loadu_ps(dst + i);
        __m256 b = _mm256_add_ps(_mm256_loadu_ps(src + i), v_add);
        __m256 hi = _mm256_max_ps(a, b);
        __m256 lo = _mm256_min_ps(a, b);
        __m256 diff = _mm256_sub_ps(hi, lo);
        __m256 active = _mm256_cmp_ps(diff, v_cut, _CMP_LT_OQ);
        if (_mm256_movemask_ps(active) == 0) {
            _mm256_storeu_ps(dst + i, hi);
        } else {
            __m256 t = fast_exp2_neg_avx2(diff);
            __m256 corr = _mm256_and_ps(active, fast_log2_1p_avx2(t));
            _mm256_storeu_ps(dst + i, _mm256_add_ps(hi, _mm256_max_ps(corr, v_zero)));
        }
    }
    for (; i < n; ++i) {
        float a = dst[i];
        float b = src[i] + add_val;
        float hi = (a >= b) ? a : b;
        float diff = fabsf(a - b);
        dst[i] = (diff >= 24.0f) ? hi : (hi + log2f(1.0f + exp2f(-diff)));
    }
}

void ifast_cm_add_emit_vec_avx2(float* dst, const float* emit_vec, size_t n) {
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 d = _mm256_loadu_ps(dst + i);
        __m256 e = _mm256_loadu_ps(emit_vec + i);
        _mm256_storeu_ps(dst + i, _mm256_add_ps(d, e));
    }
    for (; i < n; ++i) {
        dst[i] += emit_vec[i];
    }
}

static inline void cm_cyk_relax_inline_avx2(float* dst, const float* src, float add_val, size_t n) {
    __m256 v_add = _mm256_set1_ps(add_val);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 d = _mm256_loadu_ps(dst + i);
        __m256 s = _mm256_add_ps(_mm256_loadu_ps(src + i), v_add);
        _mm256_storeu_ps(dst + i, _mm256_max_ps(d, s));
    }
    if (i + 4 <= n) {
        __m128 v4 = _mm256_castps256_ps128(v_add);
        __m128 d4 = _mm_loadu_ps(dst + i);
        __m128 s4 = _mm_add_ps(_mm_loadu_ps(src + i), v4);
        _mm_storeu_ps(dst + i, _mm_max_ps(d4, s4));
        i += 4;
    }
    for (; i < n; ++i) {
        float cand = src[i] + add_val;
        if (cand > dst[i]) dst[i] = cand;
    }
}

/* Fast scalar 2^(-x) and log2(1+t) matching the AVX2 polynomial for narrow band tails */
static inline float fast_exp2_neg_scalar(float x) {
    if (x < 0.0f) x = 0.0f;
    if (x > 24.0f) x = 24.0f;
    float nx = -x;
    float kf = floorf(nx);
    float f = nx - kf;
    float p = 0.0018775767f;
    p = fmaf(p, f, 0.0089893397f);
    p = fmaf(p, f, 0.055826318f);
    p = fmaf(p, f, 0.24015362f);
    p = fmaf(p, f, 0.69315308f);
    p = fmaf(p, f, 1.0f);
    int32_t ki = ((int32_t)kf + 127) << 23;
    float pow2k;
    memcpy(&pow2k, &ki, sizeof(float));
    return p * pow2k;
}

static inline float fast_log2_1p_scalar(float t) {
    float z = t / (2.0f + t);
    float z2 = z * z;
    float p = 1.0f / 7.0f;
    p = fmaf(p, z2, 1.0f / 5.0f);
    p = fmaf(p, z2, 1.0f / 3.0f);
    p = fmaf(p, z2, 1.0f);
    return 2.8853900817779268f * z * p;
}

static inline void cm_inside_relax_inline_avx2(float* dst, const float* src, float add_val, size_t n) {
    const __m256 v_add = _mm256_set1_ps(add_val);
    const __m256 v_cut = _mm256_set1_ps(24.0f);
    const __m256 v_zero = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 a = _mm256_loadu_ps(dst + i);
        __m256 b = _mm256_add_ps(_mm256_loadu_ps(src + i), v_add);
        __m256 hi = _mm256_max_ps(a, b);
        __m256 lo = _mm256_min_ps(a, b);
        __m256 diff = _mm256_sub_ps(hi, lo);
        __m256 active = _mm256_cmp_ps(diff, v_cut, _CMP_LT_OQ);
        if (_mm256_movemask_ps(active) == 0) {
            _mm256_storeu_ps(dst + i, hi);
        } else {
            __m256 t = fast_exp2_neg_avx2(diff);
            __m256 corr = _mm256_and_ps(active, fast_log2_1p_avx2(t));
            _mm256_storeu_ps(dst + i, _mm256_add_ps(hi, _mm256_max_ps(corr, v_zero)));
        }
    }
    if (i + 4 <= n) {
        __m128 v4 = _mm256_castps256_ps128(v_add);
        __m128 a = _mm_loadu_ps(dst + i);
        __m128 b = _mm_add_ps(_mm_loadu_ps(src + i), v4);
        __m128 hi = _mm_max_ps(a, b);
        __m128 lo = _mm_min_ps(a, b);
        __m128 diff = _mm_sub_ps(hi, lo);
        __m128 active = _mm_cmp_ps(diff, _mm256_castps256_ps128(v_cut), _CMP_LT_OQ);
        if (_mm_movemask_ps(active) == 0) {
            _mm_storeu_ps(dst + i, hi);
        } else {
            __m128 t = fast_exp2_neg_sse(diff);
            __m128 corr = _mm_and_ps(active, fast_log2_1p_sse(t));
            _mm_storeu_ps(dst + i, _mm_add_ps(hi, _mm_max_ps(corr, _mm_setzero_ps())));
        }
        i += 4;
    }
    for (; i < n; ++i) {
        float a = dst[i];
        float b = src[i] + add_val;
        float hi = (a >= b) ? a : b;
        float diff = fabsf(a - b);
        dst[i] = (diff >= 24.0f) ? hi : (hi + fast_log2_1p_scalar(fast_exp2_neg_scalar(diff)));
    }
}

static inline void cm_add_const_inline_avx2(float* dst, float val, size_t n) {
    __m256 v = _mm256_set1_ps(val);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_ps(dst + i, _mm256_add_ps(_mm256_loadu_ps(dst + i), v));
    }
    if (i + 4 <= n) {
        __m128 v4 = _mm256_castps256_ps128(v);
        _mm_storeu_ps(dst + i, _mm_add_ps(_mm_loadu_ps(dst + i), v4));
        i += 4;
    }
    for (; i < n; ++i) dst[i] += val;
}

#define CM_RELAX_CYK(dst, src, add_val, n)    cm_cyk_relax_inline_avx2((dst), (src), (add_val), (n))
#define CM_RELAX_INSIDE(dst, src, add_val, n) cm_inside_relax_inline_avx2((dst), (src), (add_val), (n))
#define CM_ADD_CONST(dst, add_val, n)         cm_add_const_inline_avx2((dst), (add_val), (n))
#define CM_DP_FN                              ifast_cm_dp_avx2
#include "cm_dp_body.inc"
