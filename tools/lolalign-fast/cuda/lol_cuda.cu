/* lolalign-fast CUDA engine: the alignment core of LoL-align (seed search, anchor refinement with the blocked
 * forward-backward, best-seed selection), one warp per (query, target) pair.
 *
 * Every floating-point operation mirrors the CPU engine (csrc/lol_core.c, csrc/lol_fwbw.h, csrc/lol_vecfn.inc,
 * csrc/lol_libm.h) operation by operation, so both engines give bit-identical results. The file must be built
 * with -fmad=false (no multiply-add contraction); every fused multiply-add is written explicitly.
 *
 * Forward-backward: each 16-column block is swept row by row with one column per lane (lanes 0-15 forward,
 * 16-31 backward); the per-row scalars of a chain are shared across its half-warp and blocks hand their
 * boundary column to the next block through memory. All gap rectangles of a refinement iteration are processed
 * in one batch. A refinement whose temperature retries are exhausted (the reference then keeps stale
 * probabilities) is flagged and recomputed by the CPU engine, so results stay identical.
 *
 * The host finishes each pair with lol_post (backtrace, LDDT, probability features, normalisation). */
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <float.h>

#define N_START 10
#define CAND_SEEDS 10
#define REFINE_SEEDS 3
#define FB_BLK 16
#define FB_MINEXP (-125.0f)
#define WPB 4 /* warps per block */
#define FULL 0xffffffffu

#define EXPORT extern "C" __attribute__((visibility("default")))

/* ---------------------------------------------------------------- constants */
__constant__ float c_W1[2][3] = {{-1.3584513e-04f, 7.6149112e-01f, -8.1348085e-01f},
                                 {9.9329501e-01f, 5.7029408e-01f, 6.0702705e-01f}};
__constant__ float c_B1[3] = {0.7043129f, 0.374659f, 0.39905924f};
__constant__ float c_W2[3] = {-0.776632f, 0.61055756f, 0.5823986f};
__constant__ float c_B2 = 0.38799961f;
__constant__ float c_fbpar[128]; /* lol_gpu_tables: [mode*64]: exp_go, exp_ge, vj[16], wj[16], ege[16] */

static const uint64_t H_EXP_T[32] = {
    0x3ff0000000000000ULL, 0x3fefd9b0d3158574ULL, 0x3fefb5586cf9890fULL, 0x3fef9301d0125b51ULL,
    0x3fef72b83c7d517bULL, 0x3fef54873168b9aaULL, 0x3fef387a6e756238ULL, 0x3fef1e9df51fdee1ULL,
    0x3fef06fe0a31b715ULL, 0x3feef1a7373aa9cbULL, 0x3feedea64c123422ULL, 0x3feece086061892dULL,
    0x3feebfdad5362a27ULL, 0x3feeb42b569d4f82ULL, 0x3feeab07dd485429ULL, 0x3feea47eb03a5585ULL,
    0x3feea09e667f3bcdULL, 0x3fee9f75e8ec5f74ULL, 0x3feea11473eb0187ULL, 0x3feea589994cce13ULL,
    0x3feeace5422aa0dbULL, 0x3feeb737b0cdc5e5ULL, 0x3feec49182a3f090ULL, 0x3feed503b23e255dULL,
    0x3feee89f995ad3adULL, 0x3feeff76f2fb5e47ULL, 0x3fef199bdd85529cULL, 0x3fef3720dcef9069ULL,
    0x3fef5818dcfba487ULL, 0x3fef7c97337b9b5fULL, 0x3fefa4afa2a490daULL, 0x3fefd0765b6e4540ULL};
static const double H_LOG_T[16][2] = {
    {0x1.661ec79f8f3bep+0, -0x1.57bf7808caadep-2}, {0x1.571ed4aaf883dp+0, -0x1.2bef0a7c06ddbp-2},
    {0x1.49539f0f010b0p+0, -0x1.01eae7f513a67p-2}, {0x1.3c995b0b80385p+0, -0x1.b31d8a68224e9p-3},
    {0x1.30d190c8864a5p+0, -0x1.6574f0ac07758p-3}, {0x1.25e227b0b8ea0p+0, -0x1.1aa2bc79c8100p-3},
    {0x1.1bb4a4a1a343fp+0, -0x1.a4e76ce8c0e5ep-4}, {0x1.12358f08ae5bap+0, -0x1.1973c5a611cccp-4},
    {0x1.0953f419900a7p+0, -0x1.252f438e10c1ep-5}, {0x1.0000000000000p+0, 0x0.0p+0},
    {0x1.e608cfd9a47acp-1, 0x1.aa5aa5df25984p-5}, {0x1.ca4b31f026aa0p-1, 0x1.c5e53aa362eb4p-4},
    {0x1.b2036576afce6p-1, 0x1.526e57720db08p-3}, {0x1.9c2d163a1aa2dp-1, 0x1.bc2860d224770p-3},
    {0x1.886e6037841edp-1, 0x1.1058bc8a07ee1p-2}, {0x1.767dcf5534862p-1, 0x1.4043057b6ee09p-2}};
__constant__ uint64_t c_expT[32];
__constant__ double c_logT[32];
/* float-pair splits of the same tables and constants (lol_cuda_run fills them from the doubles):
 * c_fsv[i] = 2^(i/32) as stored, c_flt[i] = invc, logc; c_fk: InvLn2N (3 parts), C0, C1, C2, Ln2, A0, A1, A2 */
__constant__ float c_fsv[32][2];
__constant__ float c_flt[16][4];
__constant__ float c_fk[24];

#ifdef LOL_PROF
__device__ unsigned long long g_prof[32];
#define PT0 long long _pt = clock64()
#define PLAP(k) do { long long _n = clock64(); if ((threadIdx.x & 31) == 0) atomicAdd(&g_prof[k], (unsigned long long)(_n - _pt)); _pt = _n; } while (0)
#else
#define PT0 (void)0
#define PLAP(k) (void)0
#endif

/* tables copied to shared memory (divergent lookups) */
__shared__ uint64_t s_expT[32];
__shared__ double s_logT[32];
__shared__ float s_fsv[32][2];
__shared__ float s_flt[16][4];

/* ---------------------------------------------------------------- scalar libm (lol_libm.h) */
__device__ __noinline__ float d_expf64(float x) {
    uint32_t ux = __float_as_uint(x);
    uint32_t abstop = (ux >> 20) & 0x7ff;
    if (abstop >= (0x42b00000u >> 20)) {
        if (ux == 0xff800000u) return 0.0f;
        if (abstop >= (0x7f800000u >> 20)) return __fadd_rn(x, x);
        if (x > 0x1.62e42ep6f) return __int_as_float(0x7f800000);
        if (x < -0x1.9fe368p6f) return 0.0f;
    }
    const double INVLN2N = 0x1.71547652b82fep+5, SHIFT = 0x1.8p+52;
    double xd = (double)x;
    double z = __dmul_rn(INVLN2N, xd);
    double kd = __dadd_rn(z, SHIFT);
    uint64_t ki = (uint64_t)__double_as_longlong(kd);
    kd = __dsub_rn(kd, SHIFT);
    double r = __fma_rn(INVLN2N, xd, -kd);
    uint64_t t = s_expT[ki % 32];
    t += ki << 47;
    double s = __longlong_as_double((long long)t);
    double zz = __fma_rn(0x1.c6af84b912394p-20, r, 0x1.ebfce50fac4f3p-13);
    double r2 = __dmul_rn(r, r);
    double y = __fma_rn(0x1.62e42ff0c52d6p-6, r, 1.0);
    y = __fma_rn(zz, r2, y);
    y = __dmul_rn(y, s);
    return __double2float_rn(y);
}

__device__ __noinline__ float d_logf64(float x) {
    uint32_t ix = __float_as_uint(x);
    if (ix == 0x3f800000u) return 0.0f;
    if (ix - 0x00800000u >= 0x7f800000u - 0x00800000u) {
        if (ix * 2 == 0) return __int_as_float(0xff800000);
        if (ix == 0x7f800000u) return x;
        if ((ix & 0x80000000u) || ix * 2 >= 0xff000000u) {
            float d = __fsub_rn(x, x);
            return __fdiv_rn(d, d);
        }
        ix = __float_as_uint(__fmul_rn(x, 0x1p23f));
        ix -= 23u << 23;
    }
    uint32_t tmp = ix - 0x3f330000u;
    int i = (tmp >> 19) % 16;
    int k = (int32_t)tmp >> 23;
    uint32_t iz = ix - (tmp & (0x1ffu << 23));
    double invc = s_logT[2 * i], logc = s_logT[2 * i + 1];
    double z = (double)__uint_as_float(iz);
    double r = __fma_rn(z, invc, -1.0);
    double y0 = __fma_rn((double)k, 0x1.62e42fefa39efp-1, logc);
    double r2 = __dmul_rn(r, r);
    double y = __fma_rn(0x1.5575b0be00b6ap-2, r, -0x1.ffffef20a4123p-2);
    y = __fma_rn(-0x1.00ea348b88334p-2, r2, y);
    y = __fma_rn(y, r2, __dadd_rn(y0, r));
    return __double2float_rn(y);
}

/* ---------------------------------------------------------------- float-only expf/logf, same results
 * The reference functions evaluate a short polynomial in double precision and round once to float. On GPUs with
 * slow FP64 the same evaluation is carried in double-float (pairs of floats, ~2^-46 relative error); the rounded
 * float is accepted only when the double-float value is farther than a safe margin (2^-36 relative, far above
 * both evaluation errors) from a float rounding boundary, otherwise the FP64 code decides. Results are therefore
 * identical to the FP64 code for every input (verified by lol_cuda_selftest). */
struct df { float h, l; };
__device__ __forceinline__ df qts(float a, float b) { float s = a + b; return {s, b - (s - a)}; }
__device__ __forceinline__ df ts(float a, float b) {
    float s = a + b, bb = s - a;
    return {s, (a - (s - bb)) + (b - bb)};
}
__device__ __forceinline__ df tp(float a, float b) { float p = a * b; return {p, __fmaf_rn(a, b, -p)}; }
__device__ __forceinline__ df dmul(df a, df b) {
    df p = tp(a.h, b.h);
    return qts(p.h, __fmaf_rn(a.h, b.l, __fmaf_rn(a.l, b.h, p.l)));
}
__device__ __forceinline__ df dadd(df a, df b) {
    df s = ts(a.h, b.h);
    return qts(s.h, s.l + (a.l + b.l));
}
/* round a double-float to float if that is unambiguous at relative margin 2^-36; ok=false otherwise */
__device__ __forceinline__ float df_round(df y, bool &ok) {
    float f = y.h + y.l;
    float res = (y.h - f) + y.l;
    float af = fabsf(f);
    if (!(af >= 0x1p-125f) || af > 0x1p127f) { ok = false; return f; }
    float nb = res >= 0.0f ? nextafterf(f, __int_as_float(0x7f800000)) : nextafterf(f, __int_as_float(0xff800000));
    float half = 0.5f * fabsf(nb - f);
    ok = fabsf(res) < half - af * 0x1p-36f;
    return f;
}

__device__ __forceinline__ float d_expf(float x) {
    uint32_t ux = __float_as_uint(x);
    uint32_t abstop = (ux >> 20) & 0x7ff;
    if (abstop >= (0x42b00000u >> 20)) return d_expf64(x);
    /* z = InvLn2N * x, k = nearest integer, r = z - k */
    df z = tp(x, c_fk[0]);
    df z2 = tp(x, c_fk[1]);
    z = dadd(z, {z2.h, z2.l + x * c_fk[2]});
    float kf = rintf(z.h);
    float fr = (z.h - kf) + z.l;
    if (fr > 0.5f) { kf += 1.0f; } else if (fr < -0.5f) { kf -= 1.0f; }
    df r = qts(z.h - kf, z.l);
    if (fabsf(fabsf(r.h) - 0.5f) < 0x1p-30f) return d_expf64(x);
    const int k = (int)kf;
    /* poly = 1 + C2 r + (C0 r + C1) r^2 */
    df zz = dadd(dmul({c_fk[3], c_fk[4]}, r), {c_fk[5], c_fk[6]});
    df r2 = dmul(r, r);
    df y = dadd(dmul({c_fk[7], c_fk[8]}, r), {1.0f, 0.0f});
    y = dadd(dmul(zz, r2), y);
    const int i = k & 31, q = k >> 5;
    y = dmul(y, {s_fsv[i][0], s_fsv[i][1]});
    y.h = ldexpf(y.h, q);
    y.l = ldexpf(y.l, q);
    bool ok;
    float f = df_round(y, ok);
    return ok ? f : d_expf64(x);
}

__device__ __forceinline__ float d_logf(float x) {
    uint32_t ix = __float_as_uint(x);
    if (ix == 0x3f800000u) return 0.0f;
    if (ix - 0x00800000u >= 0x7f800000u - 0x00800000u) return d_logf64(x);
    uint32_t tmp = ix - 0x3f330000u;
    int i = (tmp >> 19) % 16;
    int k = (int32_t)tmp >> 23;
    uint32_t iz = ix - (tmp & (0x1ffu << 23));
    float z = __uint_as_float(iz);
    /* r = z * invc - 1 */
    df p = tp(z, s_flt[i][0]);
    df r = ts(p.h - 1.0f, p.l + z * s_flt[i][1]);
    /* y0 = k ln2 + logc */
    const float kf = (float)k;
    df y0 = tp(kf, c_fk[9]);
    y0 = dadd({y0.h, y0.l + kf * c_fk[10]}, {s_flt[i][2], s_flt[i][3]});
    df r2 = dmul(r, r);
    df y = dadd(dmul({c_fk[13], c_fk[14]}, r), {c_fk[15], c_fk[16]});
    y = dadd(dmul({c_fk[11], c_fk[12]}, r2), y);
    y = dadd(dmul(y, r2), dadd(y0, r));
    bool ok;
    float f = df_round(y, ok);
    return ok ? f : d_logf64(x);
}

/* ---------------------------------------------------------------- vector math, one lane (lol_vecfn.inc) */
__device__ __forceinline__ float fm(float a, float b, float c) { return __fmaf_rn(a, b, c); }
__device__ __forceinline__ float vmaxf(float a, float b) { return a > b ? a : b; }

__device__ __forceinline__ float ve(float x0) {
    const float P0 = 1.0f / 2.0f, P1 = 1.0f / 6.0f, P2 = 1.0f / 24.0f;
    const float P3 = 1.0f / 120.0f, P4 = 1.0f / 720.0f, P5 = 1.0f / 5040.0f;
    float x = x0;
    float r = rintf(__fmul_rn(x0, (float)1.44269504088896340736));
    x = fm(r, -0.693359375f, x);
    x = fm(r, 2.12194440e-4f, x);
    float x2 = __fmul_rn(x, x);
    float x4 = __fmul_rn(x2, x2);
    float z = fm(fm(P3, x, P2), x2, fm(fm(P5, x, P4), x4, fm(P1, x, P0)));
    z = fm(z, x2, x);
    float a = __fadd_rn(r, 127.0f + 8388608.0f);
    float n2 = __int_as_float(__float_as_int(a) << 23);
    z = fm(z, n2, n2);
    float ax = __int_as_float(__float_as_int(x0) & 0x7FFFFFFF);
    bool inrange = ax < 87.3f;
    bool neg = __float_as_int(x0) < 0;
    float rr = neg ? 0.0f : __int_as_float(0x7f800000);
    z = inrange ? z : rr;
    z = (x0 != x0) ? x0 : z;
    return z;
}

__device__ __forceinline__ float vl(float x0) {
    const float LN2_HI = 0.693359375f, LN2_LO = -2.12194440e-4f;
    const float P0 = 3.3333331174E-1f, P1 = -2.4999993993E-1f, P2 = 2.0000714765E-1f;
    const float P3 = -1.6668057665E-1f, P4 = 1.4249322787E-1f, P5 = -1.2420140846E-1f;
    const float P6 = 1.1676998740E-1f, P7 = -1.1514610310E-1f, P8 = 7.0376836292E-2f;
    const float thr = (float)(1.41421356237309504880 * 0.5);
    uint32_t xi = __float_as_uint(x0);
    float m = __uint_as_float((xi & 0x007FFFFFu) | 0x3F000000u);
    int ei = (int)((xi << 1) >> 24) - 0x7F;
    float e = (float)ei;
    bool blend = m > thr;
    float m2x = __fadd_rn(m, m);
    m = blend ? m : m2x;
    m = __fsub_rn(m, 1.0f);
    float e1 = __fadd_rn(e, 1.0f);
    e = blend ? e1 : e;
    float x2 = __fmul_rn(m, m);
    float x4 = __fmul_rn(x2, x2);
    float x8 = __fmul_rn(x4, x4);
    float res = fm(fm(fm(P7, m, P6), x2, fm(P5, m, P4)), x4, fm(fm(P3, m, P2), x2, fm(x8, P8, fm(P1, m, P0))));
    float m2 = __fmul_rn(m, m);
    res = __fmul_rn(res, __fmul_rn(m2, m));
    res = fm(e, LN2_LO, res);
    res = __fadd_rn(res, fm(-m2, 0.5f, m));
    res = fm(e, LN2_HI, res);
    uint32_t expo = xi & 0x7F800000u;
    bool notfinite = ((xi << 1) & 0xFF000000u) == 0xFF000000u;
    res = notfinite ? x0 : res;
    res = (x0 < 1.17549435e-38f) ? __int_as_float(0xffc00000) : res;
    res = (expo == 0) ? __int_as_float(0xff800000) : res;
    return res;
}

/* ---------------------------------------------------------------- job / workspace */
struct Job {
    /* chains */
    const int *len;
    const long long *off;
    const float *x, *y, *z;
    const uint8_t *aa, *ss;
    /* pairs (already ordered for load balance) */
    int npairs;
    const int *pq, *pt;
    /* tables */
    const float *ps;  /* [420*420] */
    const float *sd;  /* [2*sdmax+1] */
    int sdmax;
    int multidomain;
    /* outputs */
    float *out_f;           /* [npairs*3]: maxLol, maxAA3Di, normSelf */
    int *out_al;            /* [npairs] */
    uint8_t *out_flags;     /* query flags then target flags */
    const long long *fl_off;
    /* workspace */
    char *ws;
    size_t ws_stride;
    int cap, ld;
    int *counter;
};

struct WS {
    float *S, *PM, *dij, *dkl, *zm, *bw, *ex;
    uint8_t *aq, *at; /* [N_START][cap16] */
    float *vec, *vsh, *rmaxP, *rmz, *rlse, *bnd;
    int *fq, *ft, *ancQ, *ancT, *rects, *lrects, *rnan;
    int cap16;
};

static __host__ __device__ size_t ws_layout(int cap, int ld, WS *w, char *base) {
    size_t o = 0;
    const size_t mat = (size_t)cap * ld * sizeof(float);
#define take(n) (o += (((size_t)(n)) + 255) & ~(size_t)255, base ? base + o - ((((size_t)(n)) + 255) & ~(size_t)255) : (char *)nullptr)
    const int cap16 = (cap + 16 + 15) & ~15;
    WS t;
    t.S = (float *)take(mat); t.PM = (float *)take(mat); t.dij = (float *)take(mat); t.dkl = (float *)take(mat);
    t.zm = (float *)take(mat); t.bw = (float *)take(mat); t.ex = (float *)take(mat);
    t.aq = (uint8_t *)take((size_t)N_START * cap16); t.at = (uint8_t *)take((size_t)N_START * cap16);
    t.vec = (float *)take(cap16 * 4); t.vsh = (float *)take(cap16 * 4);
    t.rmaxP = (float *)take(cap16 * 4); t.rmz = (float *)take(cap16 * 4); t.rlse = (float *)take(cap16 * 4);
    t.bnd = (float *)take((size_t)4 * cap16 * 3 * 4);
    t.fq = (int *)take(cap16 * 4); t.ft = (int *)take(cap16 * 4);
    t.ancQ = (int *)take(cap16 * 4); t.ancT = (int *)take(cap16 * 4);
    t.rnan = (int *)take((size_t)cap16 * 4);
    t.rects = (int *)take((size_t)cap16 * 4 * 4); t.lrects = (int *)take((size_t)cap16 * 4 * 4);
    t.cap16 = cap16;
    if (w) *w = t;
    return o;
#undef take
}

struct Pair {
    int qLen, tLen, ld;
    const float *qx, *qy, *qz, *tx, *ty, *tz;
    const uint8_t *qa, *qs, *ta, *ts;
};

__device__ __forceinline__ int lane_id() { return threadIdx.x & 31; }

/* per-warp shared state */
struct WarpSh {
    int saIndex[N_START], aLen[N_START], naLen[N_START];
    float saScore[N_START];
    int misc[8];
};

/* ---------------------------------------------------------------- MLP on (distance difference, sequence separation) */
/* scalar path (lol_score_vec / tail of lol_score_row) */
__device__ __forceinline__ float mlp_s(float s, float dd, float sd) {
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        float h = __fmul_rn(sd, c_W1[0][k]);
        h = fm(dd, c_W1[1][k], h);
        h = __fadd_rn(h, c_B1[k]);
        h = (0.0f < h) ? h : 0.0f;
        s = fm(h, c_W2[k], s);
    }
    return __fadd_rn(s, c_B2);
}
/* vector path of lol_score_row */
__device__ __forceinline__ float mlp_v(float s, float dd, float sd) {
    float h[3];
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        h[k] = __fadd_rn(__fmul_rn(sd, c_W1[0][k]), fm(dd, c_W1[1][k], c_B1[k]));
        h[k] = vmaxf(h[k], 0.0f);
    }
    s = fm(h[0], c_W2[0], s);
    s = fm(h[1], c_W2[1], s);
    s = fm(h[2], c_W2[2], s);
    return __fadd_rn(s, c_B2);
}

/* ---------------------------------------------------------------- forward-backward over a list of rectangles */
struct FbIn {
    const int *rects; /* [nr][4] rows [g0,g1) x cols [g2,g3) of S */
    int nr;
    float T;
    int mode;
    int toPM; /* posterior into PM at the rectangle's columns (refinement) instead of zm at local columns */
};

/* One column block (16 columns starting at start) of rectangle (g0, R, C): lanes 0-15 run the forward chain and
 * lanes 16-31 the backward chain, one column per lane, row by row. The per-row scalars of a chain (running
 * scale, boundary values) are uniform across its half-warp. The previous block's boundary column comes from
 * bndIn (rows 1..R, 3 values each), this block's goes to bndOut. Returns the maximum stored forward value
 * (lane 0) and whether a NaN was stored. */
__device__ void fb_sweep(const Pair &P, const WS &w, const float *par, int g0, int R, int C, int b, int nb,
                         const float *bndIn0, float *bndOut0, float *mzOut, int *nanOut) {
    const int lane = lane_id();
    const int q = lane & 15, d = lane >> 4;
    const int ld = P.ld;
    const float exp_go = par[0], exp_ge = par[1];
    const float vj = par[2 + q], wj = par[18 + q], ege = par[34 + q];
    const int start = b * FB_BLK;
    const int mc = min(start + FB_BLK, C) - start;
    const int cols = (mc != FB_BLK) ? ((mc + 7) / 8) * 8 : FB_BLK;
    const bool act = q < cols;
    const int nck = cols / 8;
    const float *bndIn = b ? bndIn0 + (size_t)d * w.cap16 * 3 : nullptr;
    float *bndOut = (b < nb - 1) ? bndOut0 + (size_t)d * w.cap16 * 3 : nullptr;

    float zmP = 0.f, zeS = 0.f, zfS = 0.f;
    float zmP0 = 0.f, ze0 = 0.f, zf0 = 0.f, zmC0, ze_i0, cur = 0.f, mI, eI, fI;
    float vm = __int_as_float(0x7fc00000);
    int sawNan = 0;
    {
        float n0 = FB_MINEXP, n1 = FB_MINEXP, n2 = FB_MINEXP;
        if (bndIn) { n0 = bndIn[0]; n1 = bndIn[1]; n2 = bndIn[2]; }
        zmC0 = d_expf(n0);
        ze_i0 = d_expf(n1);
        mI = n0; eI = n1; fI = n2;
    }
    for (int i = 1; i <= R; i++) {
        const float vExpMax = d_expf(-cur);
        const int srow = d ? (R - i) : (i - 1);
        const float *erow = w.ex + (size_t)(g0 + srow) * ld;
        float sc = 0.0f;
        if (act) {
            if (!d) sc = erow[start + q];
            else if (q < mc) sc = erow[C - start - 1 - q];
        }
        float zp = __shfl_up_sync(FULL, zmP, 1, 16);
        float ze = __shfl_up_sync(FULL, zeS, 1, 16);
        float zf = __shfl_up_sync(FULL, zfS, 1, 16);
        if (q == 0) { zp = zmP0; ze = ze0; zf = zf0; }
        float u = __fmul_rn(__fadd_rn(__fadd_rn(zp, ze), __fadd_rn(zf, vExpMax)), sc);
        /* lane maximum over the two 8-column vectors, then the SSE-style horizontal max */
        float hv = vmaxf(-FLT_MAX, u);
        float u8 = __shfl_down_sync(FULL, u, 8, 16);
        if (nck == 2) hv = vmaxf(hv, u8);
        float h1 = __shfl_down_sync(FULL, hv, 1, 16);
        float p2 = vmaxf(hv, h1);                    /* lanes 0,2,4,6 */
        float p2b = __shfl_down_sync(FULL, p2, 2, 16);
        float p4 = vmaxf(p2, p2b);                   /* lanes 0 (lo), 4 (hi) */
        float hi = __shfl_down_sync(FULL, p4, 4, 16);
        float zmMax = p4 < hi ? hi : p4;
        zmMax = __shfl_sync(FULL, zmMax, 0, 16);
        zfS = __fdiv_rn(fm(zfS, exp_ge, __fmul_rn(zmP, exp_go)), zmMax);
        /* cumulative gap-open terms: 8-lane log-step scans, carried into the second vector */
        float z = __shfl_up_sync(FULL, u, 1, 16);
        if (q == 0) z = zmC0;
        float cs = __fmul_rn(z, vj);
        const int m8 = q & 7;
        float t1 = __shfl_up_sync(FULL, cs, 1, 8);
        cs = __fadd_rn(cs, m8 >= 1 ? t1 : 0.0f);
        float t2 = __shfl_up_sync(FULL, cs, 2, 8);
        cs = __fadd_rn(cs, m8 >= 2 ? t2 : 0.0f);
        float t4 = __shfl_up_sync(FULL, cs, 4, 8);
        cs = __fadd_rn(cs, m8 >= 4 ? t4 : 0.0f);
        if (q < 8) cs = __fadd_rn(cs, 0.0f);
        float last = __shfl_sync(FULL, cs, 7, 16);
        if (q >= 8) cs = __fadd_rn(cs, last);
        zeS = __fdiv_rn(fm(ze_i0, ege, __fdiv_rn(cs, wj)), zmMax);
        const float logzm = d_logf(zmMax);
        const float cur2 = __fadd_rn(cur, logzm);
        const float zc = __fdiv_rn(u, zmMax);
        if (act) {
            const float l = __fadd_rn(vl(zc), cur2);
            if (!d) {
                w.zm[(size_t)(g0 + i - 1) * ld + start + q] = l;
                vm = vmaxf(vm, l);
                sawNan |= (l != l);
            } else if (q < mc) {
                w.bw[(size_t)(g0 + R - i) * ld + C - start - 1 - q] = l;
            }
        }
        /* boundary values (last real column) for the next block: lanes 0..2 */
        {
            float bz = __shfl_sync(FULL, zc, mc - 1, 16);
            float be = __shfl_sync(FULL, zeS, mc - 1, 16);
            float bf = __shfl_sync(FULL, zfS, mc - 1, 16);
            float x = q == 0 ? bz : (q == 1 ? be : bf);
            float o = __fadd_rn(vl(x), cur2);
            if (bndOut && q < 3) bndOut[(size_t)(i - 1) * 3 + q] = o;
        }
        zmP = zc;
        cur = cur2;
        if (i < R) {
            float n0 = FB_MINEXP, n1 = FB_MINEXP, n2 = FB_MINEXP;
            if (bndIn) { const float *zz = bndIn + (size_t)i * 3; n0 = zz[0]; n1 = zz[1]; n2 = zz[2]; }
            n0 = __fsub_rn(n0, cur2);
            n1 = __fsub_rn(n1, cur2);
            float arg = q == 0 ? n0 : q == 1 ? n1 : q == 2 ? __fsub_rn(mI, logzm) : q == 3 ? __fsub_rn(eI, logzm)
                                                                                        : __fsub_rn(fI, cur2);
            float e = ve(arg);
            zmC0 = __shfl_sync(FULL, e, 0, 16);
            ze_i0 = __shfl_sync(FULL, e, 1, 16);
            zmP0 = __shfl_sync(FULL, e, 2, 16);
            ze0 = __shfl_sync(FULL, e, 3, 16);
            zf0 = __shfl_sync(FULL, e, 4, 16);
            mI = n0; eI = n1; fI = n2;
        }
    }
    /* forward maximum over this block (stored values incl. padding columns); NaN handled by the CPU engine */
    float m = (d == 0 && act) ? vm : -FLT_MAX;
    if (m != m) m = -FLT_MAX;
#pragma unroll
    for (int o = 8; o; o >>= 1) {
        float x = __shfl_xor_sync(FULL, m, o);
        m = (m < x) ? x : m;
    }
    sawNan = __any_sync(FULL, sawNan);
    if (lane == 0) {
        float a = *mzOut;
        *mzOut = (a < m) ? m : a;
        *nanOut |= sawNan;
    }
    __syncwarp();
}

/* Forward-backward over rectangles rects[0..nr) of S (temperature T, parameter set mode). Leaves the posterior of
 * rectangle r in zm rows [g0,g1), columns [0,C) (or in PM at its own columns when in.toPM) and its maximum in
 * rmaxP[r]. */
__device__ void fb_batch(const Pair &P, const WS &w, WarpSh &sh, const FbIn &in) {
    const int lane = lane_id();
    const int ld = P.ld;
    const float T = in.T;
    PT0;
    if (lane == 0) sh.misc[0] = 0;
    /* scaled scores and their exponentials (padding to a multiple of 8 columns: FB_MINEXP) */
    for (int r = 0; r < in.nr; r++) {
        const int g0 = in.rects[4 * r], R = in.rects[4 * r + 1] - g0;
        const int g2 = in.rects[4 * r + 2], C = in.rects[4 * r + 3] - g2;
        const int CP = ((C + 7) / 8) * 8;
        const int n = R * CP;
        for (int c = lane; c < n; c += 32) {
            const int i = c / CP, j = c - i * CP;
            float v = (j < C) ? __fdiv_rn(w.S[(size_t)(g0 + i) * ld + g2 + j], T) : FB_MINEXP;
            w.ex[(size_t)(g0 + i) * ld + j] = ve(v);
        }
    }
    __syncwarp();
    PLAP(10);
    /* column blocks in order; the maximum of the stored forward values is folded per rectangle */
    const float *par = &c_fbpar[in.mode * 64];
    for (int r = 0; r < in.nr; r++) {
        const int g0 = in.rects[4 * r], R = in.rects[4 * r + 1] - g0;
        const int C = in.rects[4 * r + 3] - in.rects[4 * r + 2];
        if (lane == 0) w.rmz[r] = -FLT_MAX;
        __syncwarp();
        if (R <= 0 || C <= 0) continue;
        const int nb = C / FB_BLK + (C % FB_BLK != 0);
        if (lane == 0) sh.misc[0] = 0;
        __syncwarp();
#ifdef LOL_PROF
        if (lane == 0) atomicAdd(&g_prof[27], (unsigned long long)R * nb);
#endif
        for (int b = 0; b < nb; b++)
            fb_sweep(P, w, par, g0, R, C, b, nb, w.bnd + (size_t)(b & 1) * 2 * w.cap16 * 3,
                     w.bnd + (size_t)((b + 1) & 1) * 2 * w.cap16 * 3, &w.rmz[r], &sh.misc[0]);
        if (sh.misc[0]) {
            /* a NaN among the stored forward values: replay the CPU fold exactly (per 8-lane vector position,
             * rows in order inside a block, blocks combined in order; a NaN resets the running maximum) */
#ifdef LOL_PROF
            if (lane == 0) atomicAdd(&g_prof[25], 1ull);
#endif
            float vMax = -FLT_MAX;
            if (lane < 8)
                for (int b = 0; b < nb; b++) {
                    const int start = b * FB_BLK, mc = min(start + FB_BLK, C) - start;
                    const int nck = (mc != FB_BLK) ? (mc + 7) / 8 : 2;
                    float x = __int_as_float(0x7fc00000);
                    int nan = 0;
                    for (int i = 0; i < R; i++)
                        for (int k = 0; k < nck; k++) {
                            const float v = w.zm[(size_t)(g0 + i) * ld + start + 8 * k + lane];
                            x = vmaxf(x, v);
                            nan |= (v != v);
                        }
                    vMax = (nan || vMax != vMax) ? x : (vMax > x ? vMax : x);
                }
            float mz = -FLT_MAX;
            for (int k = 0; k < 8; k++) {
                const float v = __shfl_sync(FULL, vMax, k);
                mz = (mz < v) ? v : mz;
            }
            if (lane == 0) w.rmz[r] = mz;
            __syncwarp();
        }
    }
    __syncwarp();
    PLAP(11);
    PLAP(12);
    if (in.nr >= 4) {
        /* sum_exp fused with the exponentials: 8 lane accumulators per rectangle, row-major order */
        for (int r0 = 0; r0 < in.nr; r0 += 4) {
            const int r = r0 + (lane >> 3), k = lane & 7;
            float acc = 0.0f;
            if (r < in.nr) {
                const int g0 = in.rects[4 * r], R = in.rects[4 * r + 1] - g0;
                const int C = in.rects[4 * r + 3] - in.rects[4 * r + 2];
                const int CP = ((C + 7) / 8) * 8;
                const float mz = w.rmz[r];
                for (int i = 0; i < R; i++) {
                    const float *zr = w.zm + (size_t)(g0 + i) * ld + k;
                    for (int j = 0; j < CP; j += 8) acc = __fadd_rn(acc, ve(__fsub_rn(zr[j], mz)));
                }
            }
            float v[8];
#pragma unroll
            for (int m = 0; m < 8; m++) v[m] = __shfl_sync(FULL, acc, (lane & ~7) + m);
            if (r < in.nr && k == 0) {
                float a0 = __fadd_rn(v[4], v[0]), a1 = __fadd_rn(v[5], v[1]);
                float a2 = __fadd_rn(v[6], v[2]), a3 = __fadd_rn(v[7], v[3]);
                float sum = __fadd_rn(0.0f, __fadd_rn(__fadd_rn(a0, a2), __fadd_rn(a1, a3)));
                w.rlse[r] = __fadd_rn(w.rmz[r], d_logf(sum));
            }
        }
    } else {
    /* exp(zm - max) into ex (ex is no longer needed) */
    for (int r = 0; r < in.nr; r++) {
        const int g0 = in.rects[4 * r], R = in.rects[4 * r + 1] - g0;
        const int C = in.rects[4 * r + 3] - in.rects[4 * r + 2];
        const int CP = ((C + 7) / 8) * 8;
        const float mz = w.rmz[r];
        const int n = R * CP;
        for (int c = lane; c < n; c += 32) {
            const int i = c / CP, j = c - i * CP;
            const size_t a = (size_t)(g0 + i) * ld + j;
            w.ex[a] = ve(__fsub_rn(w.zm[a], mz));
        }
    }
    __syncwarp();
    /* sum_exp: 8 lane accumulators in row-major order, then the AVX2 horizontal add */
    for (int r = 0; r < in.nr; r++) {
        const int k = lane & 7, part = lane >> 3;
        const int g0 = in.rects[4 * r], R = in.rects[4 * r + 1] - g0;
        const int C = in.rects[4 * r + 3] - in.rects[4 * r + 2];
        const int CP = ((C + 7) / 8) * 8;
        float acc = 0.0f;
        if (part == 0)
            for (int i = 0; i < R; i++) {
                const float *er = w.ex + (size_t)(g0 + i) * ld + k;
                for (int j = 0; j < CP; j += 8) acc = __fadd_rn(acc, er[j]);
            }
        float v[8];
#pragma unroll
        for (int m = 0; m < 8; m++) v[m] = __shfl_sync(FULL, acc, m);
        if (lane == 0) {
            float a0 = __fadd_rn(v[4], v[0]), a1 = __fadd_rn(v[5], v[1]);
            float a2 = __fadd_rn(v[6], v[2]), a3 = __fadd_rn(v[7], v[3]);
            float sum = __fadd_rn(0.0f, __fadd_rn(__fadd_rn(a0, a2), __fadd_rn(a1, a3)));
            w.rlse[r] = __fadd_rn(w.rmz[r], d_logf(sum));
        }
    }
    }
    __syncwarp();
    PLAP(13);
    /* posterior and its maximum */
    for (int r = 0; r < in.nr; r++) {
        const int g0 = in.rects[4 * r], R = in.rects[4 * r + 1] - g0;
        const int g2 = in.rects[4 * r + 2], C = in.rects[4 * r + 3] - g2;
        const int cend = (C / 8) * 8;
        const float lse = w.rlse[r];
        const int n = R * C;
        float *dst = in.toPM ? w.PM + g2 : w.zm;
        float mp = 0.0f;
        int sawNan = 0;
        for (int c = lane; c < n; c += 32) {
            const int i = c / C, j = c - i * C;
            const size_t a = (size_t)(g0 + i) * ld + j;
            const float sf = __fdiv_rn(w.S[(size_t)(g0 + i) * ld + g2 + j], T);
            float p;
            if (j < cend) {
                p = ve(__fsub_rn(__fadd_rn(w.zm[a], w.bw[a]), __fadd_rn(sf, lse)));
                sawNan |= (p != p);
            } else {
                p = d_expf(__fsub_rn(__fsub_rn(__fadd_rn(w.zm[a], w.bw[a]), sf), lse));
            }
            dst[a] = p;
            mp = (mp < p) ? p : mp;
        }
#pragma unroll
        for (int o = 16; o; o >>= 1) {
            float x = __shfl_xor_sync(FULL, mp, o);
            mp = (mp < x) ? x : mp;
        }
        if (__any_sync(FULL, sawNan)) {
            /* max_ps lane semantics: a NaN resets the running lane maximum; replay in the CPU order */
#ifdef LOL_PROF
            if (lane == 0) atomicAdd(&g_prof[24], 1ull);
#endif
            __syncwarp();
            float vm = 0.0f;
            if (lane < 8)
                for (int i = 0; i < R; i++)
                    for (int j = lane; j < cend; j += 8) vm = vmaxf(vm, dst[(size_t)(g0 + i) * ld + j]);
            float m2 = 0.0f;
            for (int i = 0; i < R; i++)
                for (int j = cend; j < C; j++) {
                    const float p = dst[(size_t)(g0 + i) * ld + j];
                    m2 = (m2 < p) ? p : m2;
                }
            for (int k = 0; k < 8; k++) {
                const float v = __shfl_sync(FULL, vm, k);
                m2 = (m2 < v) ? v : m2;
            }
            mp = m2;
        }
        if (lane == 0) w.rmaxP[r] = (R > 0 && C > 0) ? mp : 0.0f;
    }
    __syncwarp();
    PLAP(14);
}

/* ---------------------------------------------------------------- serial helpers (lane-redundant) */
__device__ void calc_gap(const uint8_t *aq, const uint8_t *at, int *gaps, int qLen, int tLen) {
    gaps[0] = -1;
    int iq = gaps[1], it = gaps[3];
    while (aq[iq] != 0 || at[it] != 0) {
        if (aq[iq] != 0 && at[it] != 0) { iq++; it++; }
        else if (aq[iq] == 0) iq++;
        else if (at[it] == 0) it++;
        if (iq == qLen || it == tLen) { gaps[0] = -1; return; }
    }
    gaps[0] = iq;
    gaps[2] = it;
    while (aq[iq] == 0 || at[it] == 0) {
        if (aq[iq] == 0 && at[it] == 0) { iq++; it++; }
        else if (aq[iq] == 0) iq++;
        else if (at[it] == 0) it++;
        if (iq == qLen || it == tLen) { iq = qLen; it = tLen; break; }
    }
    gaps[1] = iq;
    gaps[3] = it;
}

/* gap rectangles as enumerated by the reference loops (lane 0 writes, all lanes get the count) */
__device__ int gap_list(const uint8_t *aq, const uint8_t *at, int rowLimit, int tLen, int *out) {
    int n = 0;
    if (lane_id() == 0) {
        int gaps[4] = {0, 0, 0, 0};
        while (gaps[1] < rowLimit && gaps[3] < tLen) {
            calc_gap(aq, at, gaps, rowLimit, tLen);
            if (gaps[0] == -1) break;
            out[4 * n] = gaps[0]; out[4 * n + 1] = gaps[1]; out[4 * n + 2] = gaps[2]; out[4 * n + 3] = gaps[3];
            n++;
        }
    }
    n = __shfl_sync(FULL, n, 0);
    __syncwarp();
    return n;
}

__device__ __forceinline__ float dist_cut(const float *x, const float *y, const float *z, int i, int j, int cutoff) {
    if (i == j) return 0.0f;
    const int a = min(i, j), b = max(i, j);
    float dx = __fsub_rn(x[a], x[b]);
    float dy = __fsub_rn(y[a], y[b]);
    float dz = __fsub_rn(z[a], z[b]);
    float distSq = fm(dz, dz, fm(dx, dx, __fmul_rn(dy, dy)));
    if (cutoff && distSq > 400.0f) return 0.0f;
    return __fsqrt_rn(distSq);
}

__device__ __forceinline__ float wsum_lane0(const float *v, int n) {
    float s = 0.0f;
    for (int i = 0; i < n; i++) s = __fadd_rn(s, v[i]);
    return s;
}

/* fq/ft = positions of the non-zero flags, in order (warp compaction) */
__device__ void compact(const uint8_t *f, int len, int *out) {
    const int lane = lane_id();
    int base = 0;
    for (int c = 0; c < len; c += 32) {
        const int i = c + lane;
        const bool on = i < len && f[i] != 0;
        const unsigned m = __ballot_sync(FULL, on);
        if (on) out[base + __popc(m & ((1u << lane) - 1))] = i;
        base += __popc(m);
    }
    __syncwarp();
}

__device__ __forceinline__ float psc(const Job &J, const Pair &P, int qi, int ti) {
    return __ldg(&J.ps[(size_t)(P.qa[qi] * 20 + P.qs[qi]) * 420 + P.ta[ti] * 20 + P.ts[ti]]);
}

/* vec[j] = di_score(fq[j], ft[j]) + sum_i mlp(|dij - dkl|, sd(fq[i]-fq[j])) over i in order (lane per j) */
__device__ void lol_total(const Job &J, const Pair &P, const WS &w, int al, float *vec, int mode) {
    const int ld = P.ld;
    for (int j = lane_id(); j < al; j += 32) {
        const int qj = w.fq[j], tj = w.ft[j];
        float s = (mode == 0) ? psc(J, P, qj, tj) : 0.0f;
        for (int i = 0; i < al; i++) {
            const int qi = w.fq[i];
            const float dq = w.dij[(size_t)qi * ld + qj];
            if (dq > 0.0f) {
                float dist = (mode == 2) ? 0.0f : fabsf(__fsub_rn(dq, w.dkl[(size_t)w.ft[i] * ld + tj]));
                s = mlp_s(s, dist, J.sd[J.sdmax + qi - qj]);
            }
        }
        vec[j] = s;
    }
    __syncwarp();
}

/* ---------------------------------------------------------------- one pair */
__device__ void align_pair(const Job &J, const WS &w, WarpSh &sh, int pi) {
    const int lane = lane_id();
    const int qn = J.pq[pi], tn = J.pt[pi];
    Pair P;
    P.qLen = J.len[qn]; P.tLen = J.len[tn]; P.ld = J.ld;
    const long long qo = J.off[qn], to = J.off[tn];
    P.qx = J.x + qo; P.qy = J.y + qo; P.qz = J.z + qo; P.qa = J.aa + qo; P.qs = J.ss + qo;
    P.tx = J.x + to; P.ty = J.y + to; P.tz = J.z + to; P.ta = J.aa + to; P.ts = J.ss + to;
    const int qLen = P.qLen, tLen = P.tLen, ld = P.ld, cap16 = w.cap16;
    const int md = J.multidomain;
    float *S = w.S;

    PT0;
    int sal = (qLen <= 15) ? 0 : 3;
    if (tLen <= 15 && qLen > 15) sal = (tLen < 4) ? 0 : 1;

    /* distances, scores, flags */
    for (int c = lane; c < qLen * qLen; c += 32) {
        const int i = c / qLen, j = c - i * qLen;
        w.dij[(size_t)i * ld + j] = dist_cut(P.qx, P.qy, P.qz, i, j, 1);
    }
    for (int c = lane; c < tLen * tLen; c += 32) {
        const int i = c / tLen, j = c - i * tLen;
        w.dkl[(size_t)i * ld + j] = dist_cut(P.tx, P.ty, P.tz, i, j, 0);
    }
    for (int c = lane; c < qLen * tLen; c += 32) {
        const int i = c / tLen, j = c - i * tLen;
        S[(size_t)i * ld + j] = psc(J, P, i, j);
    }
    const int maxAL = max(qLen, tLen) + 1;
    for (int c = lane; c < N_START * maxAL; c += 32) {
        const int s = c / maxAL, i = c - s * maxAL;
        w.aq[s * cap16 + i] = 0;
        w.at[s * cap16 + i] = 0;
    }
    if (lane < N_START) { sh.saIndex[lane] = lane; sh.saScore[lane] = 0.0f; sh.aLen[lane] = 0; sh.naLen[lane] = 0; }
    __syncwarp();

    PLAP(0);
    /* ---- seed search: forward-backward over the full matrix ---- */
    if (lane == 0) { w.rects[0] = 0; w.rects[1] = qLen; w.rects[2] = 0; w.rects[3] = tLen; }
    __syncwarp();
    FbIn fin;
    fin.rects = w.rects; fin.nr = 1; fin.mode = 0; fin.T = 2.0f; fin.toPM = 0;
    fb_batch(P, w, sh, fin);
    float fbMaxP = w.rmaxP[0];
    while (fbMaxP == 0.0f && fin.T <= 30.0f) {
        fin.T = __fadd_rn(fin.T, 2.0f);
        fb_batch(P, w, sh, fin);
        fbMaxP = w.rmaxP[0];
    }
    int bad = 0;
    PLAP(1);
    float *Pm = w.zm; /* posterior of the full matrix (rect-local columns == global columns) */

    for (int sa = 0; sa < CAND_SEEDS; sa++) {
        if (fbMaxP == 0.0f) {
            if (lane == 0) { sh.saScore[sa] = 0.0f; sh.aLen[sa] = 0; sh.naLen[sa] = 0; }
            __syncwarp();
            continue;
        }
        int mx = 0, my = 0;
        float ms = 0.0f;
        if (sa % 2 == 0) {
            for (int i = sal; i < qLen - sal; ++i) {
                const float *pr = Pm + (size_t)i * ld;
                float bv = 0.0f; int bj = -1; /* row max (non-NaN) and its last column */
                for (int j = sal + lane; j < tLen - sal; j += 32) {
                    float p = pr[j];
                    if (p == p && (bj < 0 || p >= bv)) { bv = p; bj = j; }
                }
#pragma unroll
                for (int o = 16; o; o >>= 1) {
                    float ov = __shfl_xor_sync(FULL, bv, o);
                    int oj = __shfl_xor_sync(FULL, bj, o);
                    if (oj >= 0 && (bj < 0 || ov > bv || (ov == bv && oj > bj))) { bv = ov; bj = oj; }
                }
                if (bj >= 0 && bv >= ms) { ms = bv; mx = i; my = bj; }
                if (ms >= fbMaxP) break;
            }
        } else {
            for (int i = qLen - sal - 1; i > sal; --i) {
                const float *pr = Pm + (size_t)i * ld;
                float bv = 0.0f; int bj = -1;
                for (int j = sal + 1 + lane; j <= tLen - sal - 1; j += 32) {
                    float p = pr[j];
                    if (p == p && (bj < 0 || p >= bv)) { bv = p; bj = j; }
                }
#pragma unroll
                for (int o = 16; o; o >>= 1) {
                    float ov = __shfl_xor_sync(FULL, bv, o);
                    int oj = __shfl_xor_sync(FULL, bj, o);
                    if (oj >= 0 && (bj < 0 || ov > bv || (ov == bv && oj > bj))) { bv = ov; bj = oj; }
                }
                if (bj >= 0 && bv > ms) { ms = bv; mx = i; my = bj; }
                if (ms >= fbMaxP) break;
            }
        }
        const int mn = mx < my ? mx : my;
        const int startRow = mx - mn, startCol = my - mn;
        const int dl = qLen - startRow < tLen - startCol ? qLen - startRow : tLen - startCol;
        for (int j = lane; j < dl; j += 32) {
            float v = S[(size_t)(startRow + j) * ld + startCol + j];
            if (j == mn) v = __fadd_rn(v, 200.0f);
            for (int i = -sal; i < sal; i++) {
                if (mx + i < 0 || mx + i >= qLen || my + i < 0 || my + i >= tLen) continue;
                const float dq = w.dij[(size_t)(mx + i) * ld + startRow + j];
                if (dq > 0) {
                    float dist = fabsf(__fsub_rn(dq, w.dkl[(size_t)(my + i) * ld + startCol + j]));
                    v = mlp_s(v, dist, J.sd[J.sdmax + mx + i - startRow + j]);
                }
            }
            w.vec[j] = v;
        }
        __syncwarp();
        if (lane == 0) {
            float curv = w.vec[0], best = w.vec[0];
            for (int i = 1; i < dl; ++i) {
                float a = w.vec[i];
                float s2 = __fadd_rn(curv, a);
                curv = (a < s2) ? s2 : a;
                best = (best < curv) ? curv : best;
            }
            sh.saScore[sa] = best;
            uint8_t *aq = w.aq + sa * cap16, *at = w.at + sa * cap16;
            int nal = sh.naLen[sa];
            for (int i = mx - sal; i <= mx + sal; ++i) {
                int mi = my + i - mx;
                if (i < 0 || i >= qLen || mi < 0 || mi >= tLen) continue;
                aq[i] = 2;
                at[mi] = 2;
                Pm[(size_t)i * ld + mi] = 0.0f;
                S[(size_t)i * ld + mi] = 0.0f;
                nal++;
            }
            sh.naLen[sa] = nal;
            sh.aLen[sa] = nal;
        }
        __syncwarp();
    }
    for (int c = lane; c < qLen * tLen; c += 32) {
        const int i = c / tLen, j = c - i * tLen;
        S[(size_t)i * ld + j] = 0.0f;
    }
    if (lane == 0) {
        int *idx = sh.saIndex;
        const float *s = sh.saScore;
        for (int i = 1; i < CAND_SEEDS; i++) {
            int v = idx[i];
            int j = i;
            if (s[v] < s[idx[0]]) {
                for (int k = i; k > 0; k--) idx[k] = idx[k - 1];
                idx[0] = v;
                continue;
            }
            while (s[v] < s[idx[j - 1]]) { idx[j] = idx[j - 1]; j--; }
            idx[j] = v;
        }
    }
    __syncwarp();

    PLAP(2);
    /* ---- anchor refinement ---- */
    float T = 4.0f;
    int minIdx = qLen, maxIdx = 0;
    for (int it = 0; it < REFINE_SEEDS; it++) {
        const int sa = sh.saIndex[CAND_SEEDS - it - 1];
        uint8_t *aq = w.aq + sa * cap16, *at = w.at + sa * cap16;
        int addSeq = 0;
        for (int iteration = 0; iteration < 1000; iteration++) {
            /* LoL score matrix: contributions of the new anchors (flag 2) to every gap rectangle */
            const int nA = sh.naLen[sa];
            if (lane == 0) {
                int anchorQ = 0, anchorT = 0;
                for (int a = 0; a < nA; a++) {
                    for (int x = anchorQ + 1; x < qLen; x++) if (aq[x] == 2) { anchorQ = x; break; }
                    for (int x = anchorT + 1; x < tLen; x++) if (at[x] == 2) { anchorT = x; break; }
                    w.ancQ[a] = anchorQ; w.ancT[a] = anchorT;
                }
            }
            const int nl = gap_list(aq, at, qLen, tLen, w.lrects);
            int lmin = minIdx, lmax = maxIdx;
            for (int g = 0; g < nl; g++) {
                const int g0 = w.lrects[4 * g], g1 = w.lrects[4 * g + 1], g2 = w.lrects[4 * g + 2], g3 = w.lrects[4 * g + 3];
                const int R = g1 - g0, C = g3 - g2;
                if (nA > 0)
                    for (int j = g0 + lane; j < g1; j += 32) {
                        bool any = false;
                        for (int a = 0; a < nA; a++) any |= w.dij[(size_t)w.ancQ[a] * ld + j] > 0;
                        if (any) { lmin = min(lmin, j); lmax = max(lmax, j + 1); }
                    }
                const int vend = (C / 8) * 8;
                const int n = R * C;
                if (nA > 0)
                    for (int c = lane; c < n; c += 32) {
                        const int i = c / C, l = c - i * C;
                        const int j = g0 + i;
                        float *sp = &S[(size_t)j * ld + g2 + l];
                        float s = *sp;
                        for (int a = 0; a < nA; a++) {
                            const int aQ = w.ancQ[a];
                            const float dq = w.dij[(size_t)aQ * ld + j];
                            if (dq > 0) {
                                const float dd = fabsf(__fsub_rn(dq, w.dkl[(size_t)w.ancT[a] * ld + g2 + l]));
                                const float sd = J.sd[J.sdmax + aQ - j];
                                s = (l < vend) ? mlp_v(s, dd, sd) : mlp_s(s, dd, sd);
                            }
                        }
                        *sp = s;
                    }
            }
#pragma unroll
            for (int o = 16; o; o >>= 1) {
                lmin = min(lmin, __shfl_xor_sync(FULL, lmin, o));
                lmax = max(lmax, __shfl_xor_sync(FULL, lmax, o));
            }
            minIdx = lmin; maxIdx = lmax;
            for (int i = lane; i < qLen; i += 32) if (aq[i] == 2) aq[i] = 1;
            for (int i = lane; i < tLen; i += 32) if (at[i] == 2) at[i] = 1;
            if (lane == 0) sh.naLen[0] = 0;
            __syncwarp();
            PLAP(3);

            /* forward-backward over the gap rectangles below maxIdx */
            float maxP = (iteration == 0) ? 0.5f : 0.7f;
            const int nr = gap_list(aq, at, maxIdx, tLen, w.rects);
            if (nr > 0) {
                for (;;) {
                    FbIn in;
                    in.rects = w.rects; in.nr = nr; in.mode = 1; in.T = T; in.toPM = 1;
                    fb_batch(P, w, sh, in);
                    int fail = -1;
                    for (int r = 0; r < nr; r++) {
                        const float m = w.rmaxP[r];
                        maxP = (maxP < m) ? m : maxP;
                        if (m == 0.0f) { fail = r; break; }
                    }
                    if (fail < 0) break;
                    /* the reference keeps stale probabilities after giving up: left to the CPU engine */
                    if (T > 30.0f) {
#ifdef LOL_PROF
                        if (lane == 0) atomicAdd(&g_prof[26], 1ull);
#endif
                        bad = 1; break;
                    }
                    T = __fadd_rn(T, 2.0f);
                }
            }
            if (bad) { if (lane == 0) J.out_al[pi] = -1; __syncwarp(); return; }
            T = 4.0f;
            PLAP(4);

            /* new anchors: first column above maxP-0.1 in each row of each gap */
            if (lane == 0) sh.naLen[sa] = 0;
            __syncwarp();
            /* reference: p > maxP - 0.1 in double; equivalently p > (that threshold rounded down to float) */
            const float thr = __double2float_rd(__dsub_rn((double)maxP, 0.1));
            int newA = 0;
            for (int r = 0; r < nr; r++) {
                const int g0 = w.rects[4 * r], g1 = w.rects[4 * r + 1], g2 = w.rects[4 * r + 2], g3 = w.rects[4 * r + 3];
                for (int i = g0; i < g1; i++) {
                    if (aq[i] != 0) continue;
                    const float *pr = w.PM + (size_t)i * ld;
                    for (int j0 = g2; j0 < g3; j0 += 32) {
                        const int j = j0 + lane;
                        const bool hit = j < g3 && pr[j] > thr && at[j] == 0;
                        const unsigned m = __ballot_sync(FULL, hit);
                        if (m) {
                            const int jj = j0 + __ffs(m) - 1;
                            if (lane == 0) { aq[i] = 2; at[jj] = 2; }
                            newA++;
                            break;
                        }
                    }
                    __syncwarp();
                }
            }
            if (lane == 0) { sh.aLen[sa] += newA; sh.naLen[sa] = newA; }
            __syncwarp();
            PLAP(5);
            if (newA == 0) {
                if (!addSeq && md == 1) {
                    addSeq = 1;
                    minIdx = 0;
                    maxIdx = qLen;
                    for (int c = lane; c < qLen * tLen; c += 32) {
                        const int i = c / tLen, j = c - i * tLen;
                        S[(size_t)i * ld + j] = __fadd_rn(S[(size_t)i * ld + j], psc(J, P, i, j));
                    }
                    const int tmp = sh.saIndex[N_START - it - 1 - REFINE_SEEDS];
                    uint8_t *aqt = w.aq + tmp * cap16, *att = w.at + tmp * cap16;
                    for (int i = lane; i < qLen; i += 32) aqt[i] = aq[i] != 0 ? 1 : 0;
                    for (int i = lane; i < tLen; i += 32) att[i] = at[i] != 0 ? 1 : 0;
                    __syncwarp();
                    if (lane == 0) sh.aLen[tmp] = sh.aLen[sa];
                    __syncwarp();
                } else break;
            }
        }
        for (int c = lane; c < qLen * tLen; c += 32) {
            const int i = c / tLen, j = c - i * tLen;
            S[(size_t)i * ld + j] = 0.0f;
        }
        __syncwarp();
    }

    PLAP(6);
    /* ---- best refined seed by total LoL score ---- */
    float maxLol = FLT_MIN;
    int best = 0;
    const int seedIter = REFINE_SEEDS * (md ? 2 : 1);
    for (int it = 0; it < seedIter; it++) {
        const int sa = sh.saIndex[N_START - it - 1];
        compact(w.aq + sa * cap16, qLen, w.fq);
        compact(w.at + sa * cap16, tLen, w.ft);
        const int al = sh.aLen[sa];
        lol_total(J, P, w, al, w.vec, 0);
        float tot = 0.0f;
        if (lane == 0) tot = wsum_lane0(w.vec, al);
        tot = __shfl_sync(FULL, tot, 0);
        if (tot > maxLol) { maxLol = tot; best = sa; }
        __syncwarp();
    }
    compact(w.aq + best * cap16, qLen, w.fq);
    compact(w.at + best * cap16, tLen, w.ft);
    const int al = sh.aLen[best];
    for (int j = lane; j < al; j += 32) w.vsh[j] = psc(J, P, w.fq[j], w.ft[j]);
    __syncwarp();
    float maxAA3Di = 0.0f;
    if (lane == 0) maxAA3Di = wsum_lane0(w.vsh, al);
    __syncwarp();
    lol_total(J, P, w, al, w.vsh, 2); /* self: distance difference 0 */
    lol_total(J, P, w, al, w.vec, 1);
    if (lane == 0) {
        float normSelf = 0.0f, ml = 0.0f;
        for (int i = 0; i < al; i++) {
            ml = __fadd_rn(ml, w.vec[i]);
            if (w.vsh[i] != 0) {
                float nc = __fdiv_rn(w.vec[i], w.vsh[i]);
                normSelf = __fadd_rn(normSelf, nc == nc ? nc : 0.0f);
            }
        }
        J.out_f[3 * pi] = ml;
        J.out_f[3 * pi + 1] = maxAA3Di;
        J.out_f[3 * pi + 2] = normSelf;
        J.out_al[pi] = al;
    }
    PLAP(7);
    uint8_t *fo = J.out_flags + J.fl_off[pi];
    for (int i = lane; i < qLen; i += 32) fo[i] = w.aq[best * cap16 + i];
    for (int i = lane; i < tLen; i += 32) fo[qLen + i] = w.at[best * cap16 + i];
    __syncwarp();
}

#ifndef LOL_MINB
#define LOL_MINB 1
#endif
__global__ void __launch_bounds__(WPB * 32, LOL_MINB) lol_kernel(Job J) {
    __shared__ WarpSh shw[WPB];
    if (threadIdx.x < 32) {
        s_expT[threadIdx.x] = c_expT[threadIdx.x];
        s_logT[threadIdx.x] = c_logT[threadIdx.x];
        s_fsv[threadIdx.x][0] = c_fsv[threadIdx.x][0];
        s_fsv[threadIdx.x][1] = c_fsv[threadIdx.x][1];
        if (threadIdx.x < 16)
            for (int k = 0; k < 4; k++) s_flt[threadIdx.x][k] = c_flt[threadIdx.x][k];
    }
    __syncthreads();
    const int wid = threadIdx.x >> 5;
    const int slot = blockIdx.x * WPB + wid;
    WS w;
    ws_layout(J.cap, J.ld, &w, J.ws + (size_t)slot * J.ws_stride);
    WarpSh &sh = shw[wid];
    for (;;) {
        int pi = 0;
        if (lane_id() == 0) pi = atomicAdd(J.counter, 1);
        pi = __shfl_sync(FULL, pi, 0);
        if (pi >= J.npairs) break;
        align_pair(J, w, sh, pi);
    }
}

/* ---------------------------------------------------------------- host API */
static char g_err[512];
static void set_err(const char *what, cudaError_t e) {
    snprintf(g_err, sizeof g_err, "%s: %s", what, cudaGetErrorString(e));
}
#define CK(x, what)                         \
    do {                                    \
        cudaError_t _e = (x);               \
        if (_e != cudaSuccess) {            \
            set_err(what, _e);              \
            goto fail;                      \
        }                                   \
    } while (0)

static void split2(double d, float *o) {
    o[0] = (float)d;
    o[1] = (float)(d - (double)o[0]);
}
static cudaError_t upload_tables(void) {
    float fsv[32][2], flt[16][4], fk[24];
    memset(fk, 0, sizeof fk);
    for (int i = 0; i < 32; i++) {
        uint64_t b = H_EXP_T[i] + ((uint64_t)i << 47);
        double d;
        memcpy(&d, &b, 8);
        split2(d, fsv[i]);
    }
    for (int i = 0; i < 16; i++) { split2(H_LOG_T[i][0], &flt[i][0]); split2(H_LOG_T[i][1], &flt[i][2]); }
    const double invln2n = 0x1.71547652b82fep+5;
    fk[0] = (float)invln2n;
    fk[1] = (float)(invln2n - (double)fk[0]);
    fk[2] = (float)(invln2n - (double)fk[0] - (double)fk[1]);
    split2(0x1.c6af84b912394p-20, &fk[3]);  /* C0 */
    split2(0x1.ebfce50fac4f3p-13, &fk[5]);  /* C1 */
    split2(0x1.62e42ff0c52d6p-6, &fk[7]);   /* C2 */
    split2(0x1.62e42fefa39efp-1, &fk[9]);   /* Ln2 */
    split2(-0x1.00ea348b88334p-2, &fk[11]); /* A0 */
    split2(0x1.5575b0be00b6ap-2, &fk[13]);  /* A1 */
    split2(-0x1.ffffef20a4123p-2, &fk[15]); /* A2 */
    cudaError_t e;
    if ((e = cudaMemcpyToSymbol(c_fsv, fsv, sizeof fsv)) != cudaSuccess) return e;
    if ((e = cudaMemcpyToSymbol(c_flt, flt, sizeof flt)) != cudaSuccess) return e;
    if ((e = cudaMemcpyToSymbol(c_fk, fk, sizeof fk)) != cudaSuccess) return e;
    if ((e = cudaMemcpyToSymbol(c_expT, H_EXP_T, sizeof H_EXP_T)) != cudaSuccess) return e;
    return cudaMemcpyToSymbol(c_logT, H_LOG_T, sizeof H_LOG_T);
}

/* Self-test: float-only expf/logf against the FP64 code on n inputs (a sweep of the ranges the engine uses plus
 * random bit patterns). Returns the number of differing results (0 expected), or -1 on a CUDA error. */
__global__ void selftest_kernel(unsigned long long n, unsigned int seed, unsigned long long *bad) {
    if (threadIdx.x < 32) {
        s_expT[threadIdx.x] = c_expT[threadIdx.x];
        s_logT[threadIdx.x] = c_logT[threadIdx.x];
        s_fsv[threadIdx.x][0] = c_fsv[threadIdx.x][0];
        s_fsv[threadIdx.x][1] = c_fsv[threadIdx.x][1];
        if (threadIdx.x < 16)
            for (int k = 0; k < 4; k++) s_flt[threadIdx.x][k] = c_flt[threadIdx.x][k];
    }
    __syncthreads();
    unsigned long long cnt = 0;
    for (unsigned long long t = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x; t < n;
         t += (unsigned long long)gridDim.x * blockDim.x) {
        uint32_t h = (uint32_t)t * 2654435761u ^ seed;
        h ^= h >> 15; h *= 2246822519u; h ^= h >> 13;
        /* exp: uniform in [-110, 90]; log: random positive finite floats */
        float xe = -110.0f + 200.0f * (float)(h >> 8) * 0x1p-24f;
        float xl = __uint_as_float(h & 0x7fffffffu);
        if (__float_as_uint(d_expf(xe)) != __float_as_uint(d_expf64(xe))) cnt++;
        if (xl == xl && __float_as_uint(d_logf(xl)) != __float_as_uint(d_logf64(xl))) cnt++;
        float xm = __uint_as_float(0x3f000000u + (h & 0x00ffffffu)); /* [0.5, 2): the cancellation-prone range */
        if (__float_as_uint(d_logf(xm)) != __float_as_uint(d_logf64(xm))) cnt++;
    }
    if (cnt) atomicAdd(bad, cnt);
}

EXPORT long long lol_cuda_selftest(long long n) {
    unsigned long long *d = nullptr, h = 0;
    if (upload_tables() != cudaSuccess) return -1;
    if (cudaMalloc(&d, 8) != cudaSuccess) return -1;
    cudaMemset(d, 0, 8);
    selftest_kernel<<<1024, 256>>>((unsigned long long)n, 12345u, d);
    if (cudaMemcpy(&h, d, 8, cudaMemcpyDeviceToHost) != cudaSuccess) { cudaFree(d); return -1; }
    cudaFree(d);
    return (long long)h;
}


EXPORT int lol_cuda_abi_version(void) { return 2; }
/* development: per-phase clock totals of the last run (zeros unless built with -DLOL_PROF) */
static unsigned long long h_prof[32];
EXPORT void lol_cuda_prof(unsigned long long *out) { memcpy(out, h_prof, sizeof h_prof); }
EXPORT const char *lol_cuda_last_error(void) { return g_err; }

EXPORT int lol_cuda_info(char *buf, int n) {
    int cnt = 0;
    cudaError_t e = cudaGetDeviceCount(&cnt);
    if (e != cudaSuccess || cnt <= 0) {
        snprintf(buf, n, "no usable CUDA device (%s)", e != cudaSuccess ? cudaGetErrorString(e) : "count 0");
        return 0;
    }
    cudaDeviceProp p;
    if (cudaGetDeviceProperties(&p, 0) != cudaSuccess) { snprintf(buf, n, "cudaGetDeviceProperties failed"); return 0; }
    int rv = 0;
    cudaRuntimeGetVersion(&rv);
    snprintf(buf, n, "%s (sm_%d%d, %d SMs, %.1f GiB, CUDA runtime %d.%d)", p.name, p.major, p.minor,
             p.multiProcessorCount, p.totalGlobalMem / 1073741824.0, rv / 1000, (rv % 1000) / 10);
    return cnt;
}

/* Host-side description of one batch. */
struct LolGpuBatch {
    int nchains;
    const int *len;
    const long long *off;  /* residue offset of each chain */
    long long nres;
    const float *x, *y, *z;
    const uint8_t *aa, *ss;
    int npairs;
    const int *pq, *pt;
    const long long *fl_off; /* flag offsets (qLen+tLen bytes per pair) */
    long long fl_total;
    const float *ps, *sd;
    int sdmax;
    const float *fbpar;
    int multidomain;
    int max_len;
    long long mem_budget; /* bytes for the workspaces (0: automatic) */
    /* outputs */
    float *out_f;
    int *out_al;
    uint8_t *out_flags;
    /* statistics */
    double kernel_ms;
    long long ws_bytes;
    int slots;
    long long dev_bytes; /* device memory allocated for this batch */
};

EXPORT int lol_cuda_run(LolGpuBatch *B) {
    g_err[0] = 0;
    int dev = 0;
    cudaDeviceProp prop;
    const int cap = B->max_len + 2;
    const int ld = ((cap + 16 + 15) / 16) * 16;
    size_t stride = ws_layout(cap, ld, nullptr, nullptr);
    size_t freeB = 0, totalB = 0;
    void *d_len = 0, *d_off = 0, *d_x = 0, *d_y = 0, *d_z = 0, *d_aa = 0, *d_ss = 0, *d_pq = 0, *d_pt = 0;
    void *d_fl = 0, *d_flo = 0, *d_ps = 0, *d_sd = 0, *d_of = 0, *d_al = 0, *d_ws = 0, *d_cnt = 0;
    cudaEvent_t e0 = 0, e1 = 0;
    int slots = 0, blocks = 0;
    long long budget, dbytes = 0;
    Job J;
    memset(&J, 0, sizeof J);
    CK(cudaSetDevice(dev), "cudaSetDevice");
    CK(cudaGetDeviceProperties(&prop, dev), "cudaGetDeviceProperties");
    CK(cudaMemGetInfo(&freeB, &totalB), "cudaMemGetInfo");
    budget = B->mem_budget > 0 ? B->mem_budget : (long long)(freeB * 0.6);
    {
        /* persistent kernel: workspaces only for warps that can be resident at the same time */
        int bps = 0;
        CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bps, lol_kernel, WPB * 32, 0), "occupancy");
        const int maxSlots = prop.multiProcessorCount * (bps > 0 ? bps : 1) * WPB;
        slots = (int)(budget / (long long)stride);
        if (slots > maxSlots) slots = maxSlots;
        slots = (slots / WPB) * WPB;
        if (slots < WPB) {
            snprintf(g_err, sizeof g_err, "not enough GPU memory for chains of %d residues (%.1f MiB per warp)",
                     B->max_len, stride / 1048576.0);
            return -1;
        }
        if (slots > B->npairs * 1LL + WPB) slots = ((B->npairs + WPB - 1) / WPB) * WPB;
        blocks = slots / WPB;
    }
    CK(cudaMemcpyToSymbol(c_fbpar, B->fbpar, sizeof(float) * 128), "upload fb params");
    CK(upload_tables(), "upload tables");
#define UP(dst, src, bytes, what)                                              \
    CK(cudaMalloc(&dst, (bytes) ? (bytes) : 4), "cudaMalloc " what);           \
    dbytes += (bytes) ? (long long)(bytes) : 4;                                \
    if (bytes) CK(cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice), "upload " what);
    UP(d_len, B->len, sizeof(int) * B->nchains, "len");
    UP(d_off, B->off, sizeof(long long) * B->nchains, "off");
    UP(d_x, B->x, sizeof(float) * B->nres, "x");
    UP(d_y, B->y, sizeof(float) * B->nres, "y");
    UP(d_z, B->z, sizeof(float) * B->nres, "z");
    UP(d_aa, B->aa, B->nres, "aa");
    UP(d_ss, B->ss, B->nres, "ss");
    UP(d_pq, B->pq, sizeof(int) * B->npairs, "pq");
    UP(d_pt, B->pt, sizeof(int) * B->npairs, "pt");
    UP(d_flo, B->fl_off, sizeof(long long) * B->npairs, "flag offsets");
    UP(d_ps, B->ps, sizeof(float) * 420 * 420, "pair scores");
    UP(d_sd, B->sd, sizeof(float) * (2 * B->sdmax + 1), "sequence separations");
    CK(cudaMalloc(&d_fl, B->fl_total ? B->fl_total : 4), "cudaMalloc flags");
    CK(cudaMalloc(&d_of, sizeof(float) * 3 * (B->npairs ? B->npairs : 1)), "cudaMalloc out");
    CK(cudaMalloc(&d_al, sizeof(int) * (B->npairs ? B->npairs : 1)), "cudaMalloc out_al");
    CK(cudaMalloc(&d_ws, stride * slots), "cudaMalloc workspace");
    CK(cudaMemset(d_ws, 0, stride * slots), "clear workspace");
    CK(cudaMalloc(&d_cnt, sizeof(int)), "cudaMalloc counter");
    dbytes += (long long)(B->fl_total ? B->fl_total : 4) + 16LL * (B->npairs ? B->npairs : 1) + (long long)stride * slots + 4;
    CK(cudaMemset(d_cnt, 0, sizeof(int)), "clear counter");
    J.len = (const int *)d_len; J.off = (const long long *)d_off;
    J.x = (const float *)d_x; J.y = (const float *)d_y; J.z = (const float *)d_z;
    J.aa = (const uint8_t *)d_aa; J.ss = (const uint8_t *)d_ss;
    J.npairs = B->npairs; J.pq = (const int *)d_pq; J.pt = (const int *)d_pt;
    J.ps = (const float *)d_ps; J.sd = (const float *)d_sd; J.sdmax = B->sdmax;
    J.multidomain = B->multidomain;
    J.out_f = (float *)d_of; J.out_al = (int *)d_al; J.out_flags = (uint8_t *)d_fl;
    J.fl_off = (const long long *)d_flo;
    J.ws = (char *)d_ws; J.ws_stride = stride; J.cap = cap; J.ld = ld;
    J.counter = (int *)d_cnt;
    CK(cudaEventCreate(&e0), "event");
    CK(cudaEventCreate(&e1), "event");
#ifdef LOL_PROF
    memset(h_prof, 0, sizeof h_prof);
    CK(cudaMemcpyToSymbol(g_prof, h_prof, sizeof h_prof), "prof");
#endif
    CK(cudaEventRecord(e0), "event");
    if (B->npairs > 0) lol_kernel<<<blocks, WPB * 32>>>(J);
    CK(cudaGetLastError(), "kernel launch");
    CK(cudaEventRecord(e1), "event");
    CK(cudaEventSynchronize(e1), "kernel");
    {
        float ms = 0;
        cudaEventElapsedTime(&ms, e0, e1);
        B->kernel_ms = ms;
    }
#ifdef LOL_PROF
    CK(cudaMemcpyFromSymbol(h_prof, g_prof, sizeof h_prof), "prof");
#endif
    CK(cudaMemcpy(B->out_f, d_of, sizeof(float) * 3 * B->npairs, cudaMemcpyDeviceToHost), "download");
    CK(cudaMemcpy(B->out_al, d_al, sizeof(int) * B->npairs, cudaMemcpyDeviceToHost), "download");
    CK(cudaMemcpy(B->out_flags, d_fl, B->fl_total, cudaMemcpyDeviceToHost), "download flags");
    B->ws_bytes = (long long)stride * slots;
    B->slots = slots;
    B->dev_bytes = dbytes;
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    cudaFree(d_len); cudaFree(d_off); cudaFree(d_x); cudaFree(d_y); cudaFree(d_z); cudaFree(d_aa); cudaFree(d_ss);
    cudaFree(d_pq); cudaFree(d_pt); cudaFree(d_flo); cudaFree(d_ps); cudaFree(d_sd); cudaFree(d_fl); cudaFree(d_of);
    cudaFree(d_al); cudaFree(d_ws); cudaFree(d_cnt);
    return 0;
fail:
    if (e0) cudaEventDestroy(e0);
    if (e1) cudaEventDestroy(e1);
    cudaFree(d_len); cudaFree(d_off); cudaFree(d_x); cudaFree(d_y); cudaFree(d_z); cudaFree(d_aa); cudaFree(d_ss);
    cudaFree(d_pq); cudaFree(d_pt); cudaFree(d_flo); cudaFree(d_ps); cudaFree(d_sd); cudaFree(d_fl); cudaFree(d_of);
    cudaFree(d_al); cudaFree(d_ws); cudaFree(d_cnt);
    return -1;
}
