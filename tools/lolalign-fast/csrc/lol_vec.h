/* 8-lane float vector helpers (GCC vector extensions).
 * Lane semantics follow 256-bit AVX2 arithmetic so that the forward-backward recursion reproduces the
 * reference rounding exactly when the engine is compiled for AVX2/AVX-512 (FMA available). */
#ifndef LOL_VEC_H
#define LOL_VEC_H
#include <stdint.h>
#include <string.h>
#include <math.h>
#include "lol_libm.h"

typedef float v8 __attribute__((vector_size(32)));
typedef int32_t v8i __attribute__((vector_size(32)));
typedef uint32_t v8u __attribute__((vector_size(32)));

static inline v8 vld(const float *p) { v8 r; memcpy(&r, p, 32); return r; }
static inline void vst(float *p, v8 v) { memcpy(p, &v, 32); }
static inline v8 vset(float x) { return (v8){x, x, x, x, x, x, x, x}; }
static inline v8 vzero(void) { return (v8){0, 0, 0, 0, 0, 0, 0, 0}; }
static inline v8 vasf(v8i x) { v8 r; memcpy(&r, &x, 32); return r; }
static inline v8i vasi(v8 x) { v8i r; memcpy(&r, &x, 32); return r; }

#if defined(__FMA__)
#define vfma8(a, b, c) __builtin_ia32_vfmaddps256((a), (b), (c))
#else
/* no FMA unit: per-lane correctly rounded fmaf keeps results identical to the FMA builds */
static inline v8 vfma8(v8 a, v8 b, v8 c) {
    v8 r;
    for (int i = 0; i < 8; i++) r[i] = __builtin_fmaf(a[i], b[i], c[i]);
    return r;
}
#endif
#if defined(__AVX__)
#define VROUND(x) __builtin_ia32_roundps256((x), 8)
#else
static inline v8 vround8_soft(v8 x) { v8 r; for (int i = 0; i < 8; i++) r[i] = rintf(x[i]); return r; }
#define VROUND(x) vround8_soft(x)
#endif
#define VFMA(a, b, c) vfma8((a), (b), (c))
#define VT v8
#define VI v8i
#define VU v8u
#define VN(n) n
#include "lol_vecfn.inc"
#undef VT
#undef VI
#undef VU
#undef VN
#undef VROUND

#if defined(__AVX512F__)
#include <immintrin.h>
typedef float v16 __attribute__((vector_size(64)));
typedef int32_t v16i __attribute__((vector_size(64)));
typedef uint32_t v16u __attribute__((vector_size(64)));
static inline v16 vld16(const float *p) { v16 r; memcpy(&r, p, 64); return r; }
static inline void vst16(float *p, v16 v) { memcpy(p, &v, 64); }
static inline v16 vset16(float x) { return (v16){x, x, x, x, x, x, x, x, x, x, x, x, x, x, x, x}; }
static inline v16 vzero16(void) { return vset16(0.0f); }
static inline v16 vasf16(v16i x) { v16 r; memcpy(&r, &x, 64); return r; }
static inline v16i vasi16(v16 x) { v16i r; memcpy(&r, &x, 64); return r; }
#define VFMA16(a, b, c) ((v16)_mm512_fmadd_ps((__m512)(a), (__m512)(b), (__m512)(c)))
#define VROUND(x) ((v16)_mm512_roundscale_ps((__m512)(x), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC))
#define VT v16
#define VI v16i
#define VU v16u
#define VN(n) n##16
#include "lol_vecfn.inc"
#undef VT
#undef VI
#undef VU
#undef VN
#undef VROUND
/* lane moves through memory: portable to GCC 11 (no __builtin_shufflevector); compiles to register moves */
static inline v8 vlo(v16 a) { v8 r; memcpy(&r, &a, 32); return r; }
static inline v8 vhi(v16 a) { v8 r; memcpy(&r, (const char *)&a + 32, 32); return r; }
static inline v16 vcat(v8 a, v8 b) { v16 r; memcpy(&r, &a, 32); memcpy((char *)&r + 32, &b, 32); return r; }
#endif

static inline float vexp1(float x) { return vexp(vset(x))[0]; }
static inline float vlog1(float x) { return vlog(vset(x))[0]; }

/* Inclusive prefix sum across 8 lanes (log-step, same association as the AVX2 shift/add scan). */
static inline v8 vprefix(v8 a) {
    const v8 z = vzero();
    a = a + __builtin_shuffle(a, z, (v8i){8, 0, 1, 2, 3, 4, 5, 6});
    a = a + __builtin_shuffle(a, z, (v8i){8, 8, 0, 1, 2, 3, 4, 5});
    a = a + __builtin_shuffle(a, z, (v8i){8, 8, 8, 8, 0, 1, 2, 3});
    return a;
}

static inline v8 vrev(v8 a) { return __builtin_shuffle(a, (v8i){7, 6, 5, 4, 3, 2, 1, 0}); }

/* horizontal max (SSE-style pairwise on each 128-bit half, then max of halves) */
static inline float vhmax(v8 v) {
    float lo1 = v[0] > v[1] ? v[0] : v[1];
    float lo2 = v[2] > v[3] ? v[2] : v[3];
    float lo = lo1 > lo2 ? lo1 : lo2;
    float hi1 = v[4] > v[5] ? v[4] : v[5];
    float hi2 = v[6] > v[7] ? v[6] : v[7];
    float hi = hi1 > hi2 ? hi1 : hi2;
    return lo < hi ? hi : lo;
}

/* horizontal add with the AVX2 association ((x0+x4)+(x2+x6)) + ((x1+x5)+(x3+x7)) */
static inline float vhadd(v8 v) {
    float a0 = v[4] + v[0], a1 = v[5] + v[1], a2 = v[6] + v[2], a3 = v[7] + v[3];
    float b0 = a0 + a2, b1 = a1 + a3;
    return b0 + b1;
}

#endif
