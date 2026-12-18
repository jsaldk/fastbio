/* muscle_core.h - exact scalar primitives shared by every backend
 * (CPU base / AVX2 / AVX-512 C units and the CUDA kernels).
 *
 * muscle-fast is a GPL-3.0 reimplementation of MUSCLE 5.3 (Robert C. Edgar).
 * Floating-point semantics replicate the upstream binary built with the
 * upstream flags (-O3 -ffast-math -march=native, GCC 11): every place where
 * that build contracts into an FMA or reassociates is reproduced explicitly
 * here, so results are bit-identical on every backend.  Translation units
 * including this header MUST be compiled with -ffp-contract=off and without
 * -ffast-math.
 *
 * mf_expf() reproduces glibc 2.35 __expf_fma (sysdeps/ieee754/flt-32/e_expf.c,
 * LGPL-2.1+, Szabolcs Nagy / ARM optimized-routines) operation-for-operation.
 */
#ifndef MUSCLE_CORE_H
#define MUSCLE_CORE_H

#include <stdint.h>
#include <string.h>

#ifdef __CUDACC__
#define MF_HD __device__ __forceinline__
#define MF_FMAF(a, b, c) __fmaf_rn((a), (b), (c))
#define MF_FMA(a, b, c) __fma_rn((a), (b), (c))
#else
#include <math.h>
#define MF_HD static inline
#if defined(__FMA__)
#define MF_FMAF(a, b, c) __builtin_fmaf((a), (b), (c))
#define MF_FMA(a, b, c) __builtin_fma((a), (b), (c))
#else
#define MF_FMAF(a, b, c) fmaf((a), (b), (c))
#define MF_FMA(a, b, c) fma((a), (b), (c))
#endif
#endif

#define MF_LOG_ZERO (-2e20f)
#define MF_LOG_UNDERFLOW_THRESHOLD 7.5f
#define MF_MIN_SPARSE_PROB 0.01f
/* logf(0.01f) as evaluated by upstream static init (verified by harness) */
#define MF_MIN_SPARSE_SCORE_BITS 0xc0935d8eu

enum { MF_M = 0, MF_IX = 1, MF_IY = 2, MF_JX = 3, MF_JY = 4, MF_NS = 5 };

typedef struct mf_hmm {
    float start[5];
    float trans[5][5];
    float ins[256];
    float match[256 * 256];
} mf_hmm_t;

/* Scalar HMM constants in the form used by the DP kernels. */
typedef struct mf_hmmc {
    float tSM, tSI, tSJ, tMM, tMI, tMJ, tII, tIM, tJJ, tJM;
} mf_hmmc_t;

MF_HD float mf_u2f(uint32_t u) {
    float f;
    memcpy(&f, &u, 4);
    return f;
}

MF_HD double mf_u2d(uint64_t u) {
    double d;
    memcpy(&d, &u, 8);
    return d;
}

MF_HD uint64_t mf_d2u(double d) {
    uint64_t u;
    memcpy(&u, &d, 8);
    return u;
}

MF_HD uint32_t mf_f2u(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    return u;
}

/* LOGEXP1(x) = log(exp(x)+1), 0 <= x <= 7.5, upstream piecewise cubic
 * evaluated as a Horner FMA chain (as compiled upstream). */
MF_HD float mf_logexp1(float x) {
    if (x <= 1.00f)
        return MF_FMAF(MF_FMAF(MF_FMAF(-0.009350833524763f, x, 0.130659527668286f), x, 0.498799810682272f), x, 0.693203116424741f);
    if (x <= 2.50f)
        return MF_FMAF(MF_FMAF(MF_FMAF(-0.014532321752540f, x, 0.139942324101744f), x, 0.495635523139337f), x, 0.692140569840976f);
    if (x <= 4.50f)
        return MF_FMAF(MF_FMAF(MF_FMAF(-0.004605031767994f, x, 0.063427417320019f), x, 0.695956496475118f), x, 0.514272634594009f);
    return MF_FMAF(MF_FMAF(MF_FMAF(-0.000458661602210f, x, 0.009695946122598f), x, 0.930734667215156f), x, 0.168037164329057f);
}

MF_HD float mf_log_add(float x, float y) {
    if (x < y)
        return (x == MF_LOG_ZERO || y - x >= MF_LOG_UNDERFLOW_THRESHOLD) ? y : mf_logexp1(y - x) + x;
    return (y == MF_LOG_ZERO || x - y >= MF_LOG_UNDERFLOW_THRESHOLD) ? x : mf_logexp1(x - y) + y;
}

MF_HD float mf_log_add5(float a, float b, float c, float d, float e) {
    return mf_log_add(a, mf_log_add(b, mf_log_add(c, mf_log_add(d, e))));
}

/* glibc 2.35 __expf_fma, exact. */
#ifndef __CUDACC__
static const uint64_t mf_exp2f_tab[32] = {
#else
__device__ __constant__ uint64_t mf_exp2f_tab_dev[32] = {
#endif
    0x3ff0000000000000ULL, 0x3fefd9b0d3158574ULL, 0x3fefb5586cf9890fULL, 0x3fef9301d0125b51ULL,
    0x3fef72b83c7d517bULL, 0x3fef54873168b9aaULL, 0x3fef387a6e756238ULL, 0x3fef1e9df51fdee1ULL,
    0x3fef06fe0a31b715ULL, 0x3feef1a7373aa9cbULL, 0x3feedea64c123422ULL, 0x3feece086061892dULL,
    0x3feebfdad5362a27ULL, 0x3feeb42b569d4f82ULL, 0x3feeab07dd485429ULL, 0x3feea47eb03a5585ULL,
    0x3feea09e667f3bcdULL, 0x3fee9f75e8ec5f74ULL, 0x3feea11473eb0187ULL, 0x3feea589994cce13ULL,
    0x3feeace5422aa0dbULL, 0x3feeb737b0cdc5e5ULL, 0x3feec49182a3f090ULL, 0x3feed503b23e255dULL,
    0x3feee89f995ad3adULL, 0x3feeff76f2fb5e47ULL, 0x3fef199bdd85529cULL, 0x3fef3720dcef9069ULL,
    0x3fef5818dcfba487ULL, 0x3fef7c97337b9b5fULL, 0x3fefa4afa2a490daULL, 0x3fefd0765b6e4540ULL,
};
#ifdef __CUDACC__
#define MF_EXP2F_TAB mf_exp2f_tab_dev
#else
#define MF_EXP2F_TAB mf_exp2f_tab
#endif

/* Valid for the posterior domain (finite x, -88 < x < 88); the DP only calls
 * it for MIN_SPARSE_SCORE <= x < 0. */
MF_HD float mf_expf(float x) {
    const double InvLn2N = 0x1.71547652b82fep+0 * 32;
    const double SHIFT = 0x1.8p+52;
    const double C0 = 0x1.c6af84b912394p-5 / 32 / 32 / 32;
    const double C1 = 0x1.ebfce50fac4f3p-3 / 32 / 32;
    const double C2 = 0x1.62e42ff0c52d6p-1 / 32;
    double xd = (double)x;
    double kd = MF_FMA(InvLn2N, xd, SHIFT);
    uint64_t ki = mf_d2u(kd);
    kd -= SHIFT;
    double r = MF_FMA(InvLn2N, xd, -kd);
    uint64_t t = MF_EXP2F_TAB[ki % 32];
    t += ki << (52 - 5);
    double s = mf_u2d(t);
    double z = MF_FMA(C0, r, C1);
    double r2 = r * r;
    double y = MF_FMA(r, C2, 1.0);
    y = MF_FMA(z, r2, y);
    y = y * s;
    return (float)y;
}

/* Posterior value for one cell: upstream CalcPostFlat. */
MF_HD float mf_post_value(float fwd, float bwd, float total) {
    float score = (fwd + bwd) - total;
    if (score < mf_u2f(MF_MIN_SPARSE_SCORE_BITS))
        return 0.0f;
    return score >= 0.0f ? 1.0f : mf_expf(score);
}

/* Upstream Best3 (no traceback) */
MF_HD float mf_best3(float x1, float x2, float x3) {
    if (x1 >= x2)
        return x1 >= x3 ? x1 : x3;
    return x2 >= x3 ? x2 : x3;
}

#endif
