#include "simd_kernels.h"
#include <immintrin.h>
#include <math.h>

static inline __m512 fast_exp2_neg_avx512(__m512 x) {
    x = _mm512_min_ps(_mm512_max_ps(x, _mm512_setzero_ps()), _mm512_set1_ps(24.0f));
    __m512 nx = _mm512_sub_ps(_mm512_setzero_ps(), x);
    __m512 kf = _mm512_roundscale_ps(nx, _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC);
    __m512 f = _mm512_sub_ps(nx, kf);
    __m512 p = _mm512_set1_ps(0.0018775767f);
    p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(0.0089893397f));
    p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(0.055826318f));
    p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(0.24015362f));
    p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(0.69315308f));
    p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(1.0f));
    __m512i ki = _mm512_add_epi32(_mm512_cvtps_epi32(kf), _mm512_set1_epi32(127));
    __m512 pow2k = _mm512_castsi512_ps(_mm512_slli_epi32(ki, 23));
    return _mm512_mul_ps(p, pow2k);
}

static inline __m512 fast_log2_1p_avx512(__m512 t) {
    __m512 d = _mm512_add_ps(_mm512_set1_ps(2.0f), t);
    __m512 r = _mm512_rcp14_ps(d);
    r = _mm512_mul_ps(r, _mm512_fnmadd_ps(d, r, _mm512_set1_ps(2.0f)));
    __m512 z = _mm512_mul_ps(t, r);
    __m512 z2 = _mm512_mul_ps(z, z);
    __m512 p = _mm512_set1_ps(1.0f / 7.0f);
    p = _mm512_fmadd_ps(p, z2, _mm512_set1_ps(1.0f / 5.0f));
    p = _mm512_fmadd_ps(p, z2, _mm512_set1_ps(1.0f / 3.0f));
    p = _mm512_fmadd_ps(p, z2, _mm512_set1_ps(1.0f));
    return _mm512_mul_ps(_mm512_mul_ps(_mm512_set1_ps(2.8853900817779268f), z), p);
}

void ifast_cm_cyk_relax_avx512(float* dst, const float* src, float add_val, size_t n) {
    __m512 v_add = _mm512_set1_ps(add_val);
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        __m512 d = _mm512_loadu_ps(dst + i);
        __m512 s = _mm512_add_ps(_mm512_loadu_ps(src + i), v_add);
        _mm512_storeu_ps(dst + i, _mm512_max_ps(d, s));
    }
    for (; i < n; ++i) {
        float cand = src[i] + add_val;
        if (cand > dst[i]) dst[i] = cand;
    }
}

void ifast_cm_inside_relax_avx512(float* dst, const float* src, float add_val, size_t n) {
    const __m512 v_add = _mm512_set1_ps(add_val);
    const __m512 v_cut = _mm512_set1_ps(24.0f);
    const __m512 v_zero = _mm512_setzero_ps();
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        __m512 a = _mm512_loadu_ps(dst + i);
        __m512 b = _mm512_add_ps(_mm512_loadu_ps(src + i), v_add);
        __m512 hi = _mm512_max_ps(a, b);
        __m512 lo = _mm512_min_ps(a, b);
        __m512 diff = _mm512_sub_ps(hi, lo);
        __mmask16 active = _mm512_cmp_ps_mask(diff, v_cut, _CMP_LT_OQ);
        if (active == 0) {
            _mm512_storeu_ps(dst + i, hi);
        } else {
            __m512 t = fast_exp2_neg_avx512(diff);
            __m512 corr = _mm512_maskz_mov_ps(active, _mm512_max_ps(fast_log2_1p_avx512(t), v_zero));
            _mm512_storeu_ps(dst + i, _mm512_add_ps(hi, corr));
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

void ifast_cm_add_emit_vec_avx512(float* dst, const float* emit_vec, size_t n) {
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        __m512 d = _mm512_loadu_ps(dst + i);
        __m512 e = _mm512_loadu_ps(emit_vec + i);
        _mm512_storeu_ps(dst + i, _mm512_add_ps(d, e));
    }
    for (; i < n; ++i) {
        dst[i] += emit_vec[i];
    }
}

static inline void cm_cyk_relax_inline_avx512(float* dst, const float* src, float add_val, size_t n) {
    __m512 v_add = _mm512_set1_ps(add_val);
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        __m512 d = _mm512_loadu_ps(dst + i);
        __m512 s = _mm512_add_ps(_mm512_loadu_ps(src + i), v_add);
        _mm512_storeu_ps(dst + i, _mm512_max_ps(d, s));
    }
    for (; i < n; ++i) {
        float cand = src[i] + add_val;
        if (cand > dst[i]) dst[i] = cand;
    }
}

static inline void cm_inside_relax_inline_avx512(float* dst, const float* src, float add_val, size_t n) {
    const __m512 v_add = _mm512_set1_ps(add_val);
    const __m512 v_cut = _mm512_set1_ps(24.0f);
    const __m512 v_zero = _mm512_setzero_ps();
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        __m512 a = _mm512_loadu_ps(dst + i);
        __m512 b = _mm512_add_ps(_mm512_loadu_ps(src + i), v_add);
        __m512 hi = _mm512_max_ps(a, b);
        __m512 lo = _mm512_min_ps(a, b);
        __m512 diff = _mm512_sub_ps(hi, lo);
        __mmask16 active = _mm512_cmp_ps_mask(diff, v_cut, _CMP_LT_OQ);
        if (active == 0) {
            _mm512_storeu_ps(dst + i, hi);
        } else {
            __m512 t = fast_exp2_neg_avx512(diff);
            __m512 corr = _mm512_maskz_mov_ps(active, _mm512_max_ps(fast_log2_1p_avx512(t), v_zero));
            _mm512_storeu_ps(dst + i, _mm512_add_ps(hi, corr));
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

static inline void cm_add_const_inline_avx512(float* dst, float val, size_t n) {
    __m512 v = _mm512_set1_ps(val);
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        _mm512_storeu_ps(dst + i, _mm512_add_ps(_mm512_loadu_ps(dst + i), v));
    }
    for (; i < n; ++i) dst[i] += val;
}

#define CM_RELAX_CYK(dst, src, add_val, n)    cm_cyk_relax_inline_avx512((dst), (src), (add_val), (n))
#define CM_RELAX_INSIDE(dst, src, add_val, n) cm_inside_relax_inline_avx512((dst), (src), (add_val), (n))
#define CM_ADD_CONST(dst, add_val, n)         cm_add_const_inline_avx512((dst), (add_val), (n))
#define CM_DP_FN                              ifast_cm_dp_avx512
#include "cm_dp_body.inc"
