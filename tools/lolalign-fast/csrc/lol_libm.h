/* Scalar expf/logf with the exact arithmetic of the reference C library (table-driven, FMA variant),
 * so that every engine (CPU, GPU) reproduces the reference results bit for bit. The tables are the
 * standard 2^(i/32) and log(c) tables of the algorithm (Szabolcs Nagy, 2017). */
#ifndef LOL_LIBM_H
#define LOL_LIBM_H
#include <stdint.h>
#include <string.h>
#include <math.h>

static const uint64_t LM_EXP_T[32] = {
    0x3ff0000000000000ULL,
    0x3fefd9b0d3158574ULL,
    0x3fefb5586cf9890fULL,
    0x3fef9301d0125b51ULL,
    0x3fef72b83c7d517bULL,
    0x3fef54873168b9aaULL,
    0x3fef387a6e756238ULL,
    0x3fef1e9df51fdee1ULL,
    0x3fef06fe0a31b715ULL,
    0x3feef1a7373aa9cbULL,
    0x3feedea64c123422ULL,
    0x3feece086061892dULL,
    0x3feebfdad5362a27ULL,
    0x3feeb42b569d4f82ULL,
    0x3feeab07dd485429ULL,
    0x3feea47eb03a5585ULL,
    0x3feea09e667f3bcdULL,
    0x3fee9f75e8ec5f74ULL,
    0x3feea11473eb0187ULL,
    0x3feea589994cce13ULL,
    0x3feeace5422aa0dbULL,
    0x3feeb737b0cdc5e5ULL,
    0x3feec49182a3f090ULL,
    0x3feed503b23e255dULL,
    0x3feee89f995ad3adULL,
    0x3feeff76f2fb5e47ULL,
    0x3fef199bdd85529cULL,
    0x3fef3720dcef9069ULL,
    0x3fef5818dcfba487ULL,
    0x3fef7c97337b9b5fULL,
    0x3fefa4afa2a490daULL,
    0x3fefd0765b6e4540ULL};
static const double LM_EXP_INVLN2N = 0x1.71547652b82fep+5, LM_EXP_SHIFT = 0x1.8p+52;
static const double LM_EXP_C[3] = {0x1.c6af84b912394p-20, 0x1.ebfce50fac4f3p-13, 0x1.62e42ff0c52d6p-6};
static const double LM_LOG_T[16][2] = {
    {0x1.661ec79f8f3bep+0, -0x1.57bf7808caadep-2},
    {0x1.571ed4aaf883dp+0, -0x1.2bef0a7c06ddbp-2},
    {0x1.49539f0f010b0p+0, -0x1.01eae7f513a67p-2},
    {0x1.3c995b0b80385p+0, -0x1.b31d8a68224e9p-3},
    {0x1.30d190c8864a5p+0, -0x1.6574f0ac07758p-3},
    {0x1.25e227b0b8ea0p+0, -0x1.1aa2bc79c8100p-3},
    {0x1.1bb4a4a1a343fp+0, -0x1.a4e76ce8c0e5ep-4},
    {0x1.12358f08ae5bap+0, -0x1.1973c5a611cccp-4},
    {0x1.0953f419900a7p+0, -0x1.252f438e10c1ep-5},
    {0x1.0000000000000p+0, 0x0.0p+0},
    {0x1.e608cfd9a47acp-1, 0x1.aa5aa5df25984p-5},
    {0x1.ca4b31f026aa0p-1, 0x1.c5e53aa362eb4p-4},
    {0x1.b2036576afce6p-1, 0x1.526e57720db08p-3},
    {0x1.9c2d163a1aa2dp-1, 0x1.bc2860d224770p-3},
    {0x1.886e6037841edp-1, 0x1.1058bc8a07ee1p-2},
    {0x1.767dcf5534862p-1, 0x1.4043057b6ee09p-2}};
static const double LM_LOG_LN2 = 0x1.62e42fefa39efp-1;
static const double LM_LOG_A[3] = {-0x1.00ea348b88334p-2, 0x1.5575b0be00b6ap-2, -0x1.ffffef20a4123p-2};

static inline uint32_t lm_asu(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static inline float lm_asf(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }
static inline double lm_asd(uint64_t u) { double x; memcpy(&x, &u, 8); return x; }
static inline uint64_t lm_asu64(double x) { uint64_t u; memcpy(&u, &x, 8); return u; }

static inline float lm_expf(float x) {
    uint32_t abstop = (lm_asu(x) >> 20) & 0x7ff;
    if (__builtin_expect(abstop >= (lm_asu(88.0f) >> 20), 0)) {
        if (lm_asu(x) == lm_asu(-INFINITY)) return 0.0f;
        if (abstop >= (lm_asu(INFINITY) >> 20)) return x + x;
        if (x > 0x1.62e42ep6f) return INFINITY;
        if (x < -0x1.9fe368p6f) return 0.0f;
    }
    double xd = (double)x;
    double z = LM_EXP_INVLN2N * xd;
    double kd = z + LM_EXP_SHIFT;
    uint64_t ki = lm_asu64(kd);
    kd -= LM_EXP_SHIFT;
    double r = __builtin_fma(LM_EXP_INVLN2N, xd, -kd); /* the reference build fuses z - kd */
    uint64_t t = LM_EXP_T[ki % 32];
    t += ki << 47;
    double s = lm_asd(t);
    double zz = __builtin_fma(LM_EXP_C[0], r, LM_EXP_C[1]);
    double r2 = r * r;
    double y = __builtin_fma(LM_EXP_C[2], r, 1.0);
    y = __builtin_fma(zz, r2, y);
    y = y * s;
    return (float)y;
}

static inline float lm_logf(float x) {
    uint32_t ix = lm_asu(x);
    if (__builtin_expect(ix == 0x3f800000, 0)) return 0.0f;
    if (__builtin_expect(ix - 0x00800000 >= 0x7f800000 - 0x00800000, 0)) {
        if (ix * 2 == 0) return -INFINITY;
        if (ix == 0x7f800000) return x;
        if ((ix & 0x80000000) || ix * 2 >= 0xff000000) return (x - x) / (x - x);
        ix = lm_asu(x * 0x1p23f);
        ix -= 23 << 23;
    }
    uint32_t tmp = ix - 0x3f330000;
    int i = (tmp >> 19) % 16;
    int k = (int32_t)tmp >> 23;
    uint32_t iz = ix - (tmp & 0x1ff << 23);
    double invc = LM_LOG_T[i][0], logc = LM_LOG_T[i][1];
    double z = (double)lm_asf(iz);
    double r = __builtin_fma(z, invc, -1.0);
    double y0 = __builtin_fma((double)k, LM_LOG_LN2, logc);
    double r2 = r * r;
    double y = __builtin_fma(LM_LOG_A[1], r, LM_LOG_A[2]);
    y = __builtin_fma(LM_LOG_A[0], r2, y);
    y = __builtin_fma(y, r2, y0 + r);
    return (float)y;
}
#endif
