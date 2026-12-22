/* 3Di structural alphabet encoder (VQ-VAE encoder of local backbone geometry), double precision.
 * Compiled once with FMA contraction (as the reference build) and once without for CPUs lacking FMA. */
#include "lol_core.h"
#include "lol_weights.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

#ifdef LOL_3DI_FMA
#define TDI_FN(name) name##_fma
#else
#define TDI_FN(name) name##_nofma
#endif

/* ---- 3Di structural alphabet (VQ-VAE encoder of local backbone geometry) ---- */
typedef struct { double x, y, z; } d3;
static inline d3 d3add(d3 a, d3 b) { a.x = a.x + b.x; a.y = a.y + b.y; a.z = a.z + b.z; return a; }
static inline d3 d3sub(d3 a, d3 b) { a.x = a.x - b.x; a.y = a.y - b.y; a.z = a.z - b.z; return a; }
static inline d3 d3norm(d3 a) {
    double len = sqrt(a.x * a.x + a.y * a.y + a.z * a.z);
    a.x = a.x / len; a.y = a.y / len; a.z = a.z / len;
    return a;
}
static inline d3 d3cross(d3 a, d3 b) {
    d3 r = {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
    return r;
}
static inline d3 d3scale(d3 a, double f) { a.x *= f; a.y *= f; a.z *= f; return a; }
static inline double d3dot(d3 a, d3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static inline double d3dist(d3 a, d3 b) {
    const double dx = a.x - b.x, dy = a.y - b.y, dz = a.z - b.z;
    return sqrt(dx * dx + dy * dy + dz * dz);
}
static d3 approx_cb(d3 ca, d3 n, d3 c) {
    d3 v1 = d3norm(d3sub(c, ca));
    d3 v2 = d3norm(d3sub(n, ca));
    d3 b1 = d3add(v2, d3scale(v1, 1 / 3.0));
    d3 b2 = d3cross(v1, b1);
    d3 u1 = d3norm(b1);
    d3 u2 = d3norm(b2);
    d3 v4 = d3add(d3scale(v1, -1 / 3.0), d3scale(d3sub(d3scale(u1, -1 / 2.0), d3scale(u2, sqrt(3) / 2.0)), sqrt(8) / 3.0));
    return d3add(ca, d3scale(v4, 1.5336));
}
static double deg2rad(double d) { return (d / 180) * 3.14159265359; }
static d3 virtual_center(d3 ca, d3 cb, d3 n, double alpha, double beta, double d) {
    alpha = deg2rad(alpha);
    beta = deg2rad(beta);
    d3 v = d3sub(cb, ca);
    d3 a = d3sub(cb, ca);
    d3 b = d3sub(n, ca);
    d3 k = d3norm(d3cross(a, b));
    v = d3add(d3add(d3scale(v, cos(alpha)), d3scale(d3cross(k, v), sin(alpha))), d3scale(d3scale(k, d3dot(k, v)), 1 - cos(alpha)));
    k = d3norm(d3sub(n, ca));
    v = d3add(d3add(d3scale(v, cos(beta)), d3scale(d3cross(k, v), sin(beta))), d3scale(d3scale(k, d3dot(k, v)), 1 - cos(beta)));
    return d3add(ca, d3scale(v, d));
}
static const double CENT[20][2] = {
    {-1.0729, -0.3600}, {-0.1356, -1.8914}, {0.4948, -0.4205}, {-0.9874, 0.8128}, {-1.6621, -0.4259},
    {2.1394, 0.0486},   {1.5558, -0.1503},  {2.9179, 1.1437},  {-2.8814, 0.9956}, {-1.1400, -2.0068},
    {3.2025, 1.7356},   {1.7769, -1.3037},  {0.6901, -1.2554}, {-1.1061, -1.3397}, {2.1495, -0.8030},
    {2.3060, -1.4988},  {2.5522, 0.6046},   {0.7786, -2.1660}, {-2.3030, 0.3813}, {1.0290, 0.8772}};

static void dense(const float *in, int nin, const float *wgt, const float *bias, int nout, int act, float *out) {
    float tmp[16];
    for (int j = 0; j < nout; j++) tmp[j] = 0.0f;
    for (int i = 0; i < nin; i++)
        for (int j = 0; j < nout; j++) tmp[j] += in[i] * wgt[i * nout + j];
    for (int j = 0; j < nout; j++) tmp[j] += bias[j];
    if (act == 2) for (int j = 0; j < nout; j++) if (tmp[j] < 0.0) tmp[j] = 0.0;
    for (int j = 0; j < nout; j++) out[j] = tmp[j];
}

#if defined(LOL_3DI_FMA) && defined(LOL_3DI_BOUNDS)
#include <immintrin.h>
#include <float.h>
#include <limits.h>
/* Four consecutive blocks of residues. Spatial bounds are conservative
 * across chain breaks, missing atoms and subsequently invalidated masks. */
enum { BLOCK = 8, TILE = 4 * BLOCK };
typedef struct { double lo[3][4], hi[3][4]; } bounds4;

static int bounded_partners(int len, const d3 *p, uint8_t *mask, int *partner) {
    if (len < 128 || len > INT_MAX - TILE) return 0;
    int tiles = (len - 3) / TILE + 1;
    bounds4 *boxes = malloc((size_t)tiles * sizeof(*boxes));
    if (!boxes) return 0;
    for (int t = 0; t < tiles; ++t) {
        for (int k = 0; k < 4; ++k) {
            double lo[3] = {INFINITY, INFINITY, INFINITY};
            double hi[3] = {-INFINITY, -INFINITY, -INFINITY};
            int start = 1 + t*TILE + k*BLOCK;
            for (int j = start; j < start + BLOCK && j < len-1; ++j) {
                if (!mask[j]) continue;
                double v[3] = {p[j].x, p[j].y, p[j].z};
                for (int axis = 0; axis < 3; ++axis) {
                    if (v[axis] < lo[axis]) lo[axis] = v[axis];
                    if (v[axis] > hi[axis]) hi[axis] = v[axis];
                }
            }
            for (int axis = 0; axis < 3; ++axis) {
                boxes[t].lo[axis][k] = lo[axis];
                boxes[t].hi[axis][k] = hi[axis];
            }
        }
    }
    for (int i = 1; i < len-1; ++i) {
        /* Adjacent centers are only an upper bound. Always replay surviving
         * candidates in ascending index order, preserving ties after sqrt. */
        double best = INFINITY;
        if (i > 1 && mask[i-1]) best = d3dist(p[i], p[i-1]);
        if (i < len-2 && mask[i+1]) {
            double d = d3dist(p[i], p[i+1]);
            if (d < best) best = d;
        }
        if (!(best < INFINITY)) best = INFINITY;
        double minD = INFINITY;
        __m256d query[3] = {_mm256_set1_pd(p[i].x), _mm256_set1_pd(p[i].y), _mm256_set1_pd(p[i].z)};
        /* Allow roundoff from both squared distances, sqrt and FMA. */
        __m256d bound = _mm256_set1_pd(best * best * (1.0 + 1e-12) + DBL_MIN);
        for (int t = 0; t < tiles; ++t) {
            __m256d sq = _mm256_setzero_pd();
            for (int a = 0; a < 3; ++a) {
                __m256d x = query[a];
                __m256d nearest = _mm256_min_pd(_mm256_loadu_pd(boxes[t].hi[a]),
                                                _mm256_max_pd(_mm256_loadu_pd(boxes[t].lo[a]), x));
                __m256d d = _mm256_sub_pd(nearest, x);
                sq = _mm256_fmadd_pd(d, d, sq);
            }
            unsigned live = _mm256_movemask_pd(_mm256_cmp_pd(sq, bound, _CMP_LE_OQ));
            while (live) {
                int start = 1 + t*TILE + __builtin_ctz(live)*BLOCK;
                live &= live-1;
                for (int j = start; j < start + BLOCK && j < len-1; ++j) {
                    if (i == j || !mask[j]) continue;
                    double d = d3dist(p[i], p[j]);
                    if (d < minD) { minD = d; partner[i] = j; }
                }
            }
        }
        if (partner[i] == -1) mask[i] = 0;
    }
    free(boxes);
    return 1;
}
#endif

void TDI_FN(lol_threedi)(int len, const double *ca_, const double *n_, const double *c_, double *cb_, uint8_t *states) {
    const d3 *ca = (const d3 *)ca_, *n = (const d3 *)n_, *c = (const d3 *)c_;
    d3 *cb = (d3 *)cb_;
    int *partner = (int *)malloc(sizeof(int) * (len + 1));
    uint8_t *mask = (uint8_t *)malloc(len + 1), *mcopy = (uint8_t *)malloc(len + 1);
    double (*feat)[10] = malloc(sizeof(double) * 10 * (len + 1));
    for (int i = 0; i < len; i++) partner[i] = -1;
    for (int i = 0; i < len; i++) {
        if (isnan(cb[i].x)) cb[i] = approx_cb(ca[i], n[i], c[i]);
        cb[i] = virtual_center(ca[i], cb[i], n[i], 270, 0, 2);
    }
    for (int i = 0; i < len; i++) mask[i] = !(isnan(ca[i].x) || isnan(c[i].x) || isnan(n[i].x));
#if defined(LOL_3DI_FMA) && defined(LOL_3DI_BOUNDS)
    if (!bounded_partners(len, cb, mask, partner))
#endif
    for (int i = 1; i < len - 1; i++) {
        double minD = INFINITY;
        for (int j = 1; j < len - 1; j++) {
            if (i != j && mask[j]) {
                double dd = d3dist(cb[i], cb[j]);
                if (dd < minD) { minD = dd; partner[i] = j; }
            }
        }
        if (partner[i] == -1) mask[i] = 0;
    }
    memcpy(mcopy, mask, len);
    for (int i = 1; i < len - 1; i++) {
        int j = partner[i];
        if (mcopy[i - 1] && mcopy[i] && mcopy[i + 1] && j >= 1 && mcopy[j - 1] && mcopy[j] && mcopy[j + 1]) {
            d3 u1 = d3norm(d3sub(ca[i], ca[i - 1]));
            d3 u2 = d3norm(d3sub(ca[i + 1], ca[i]));
            d3 u3 = d3norm(d3sub(ca[j], ca[j - 1]));
            d3 u4 = d3norm(d3sub(ca[j + 1], ca[j]));
            d3 u5 = d3norm(d3sub(ca[j], ca[i]));
            double *f = feat[i];
            f[0] = d3dot(u1, u2); f[1] = d3dot(u3, u4); f[2] = d3dot(u1, u5); f[3] = d3dot(u3, u5);
            f[4] = d3dot(u1, u4); f[5] = d3dot(u2, u3); f[6] = d3dot(u1, u3);
            f[7] = d3dist(ca[i], ca[j]);
            f[8] = copysign(fmin(fabs((double)(j - i)), 4), (double)(j - i));
            f[9] = copysign(log(fabs((double)(j - i)) + 1), (double)(j - i));
        } else {
            mask[i] = 0;
        }
    }
    if (len > 0) { mask[0] = 0; mask[len - 1] = 0; }
    for (int i = 0; i < len; i++) {
        uint8_t st = 2;
        if (mask[i]) {
            float in[10], h1[10], h2[10], o[2];
            for (int k = 0; k < 10; k++) in[k] = (float)feat[i][k];
            dense(in, TDI_L0_IN, TDI_L0_W, TDI_L0_B, TDI_L0_OUT, TDI_L0_ACT, h1);
            dense(h1, TDI_L1_IN, TDI_L1_W, TDI_L1_B, TDI_L1_OUT, TDI_L1_ACT, h2);
            dense(h2, TDI_L2_IN, TDI_L2_W, TDI_L2_B, TDI_L2_OUT, TDI_L2_ACT, o);
            double e0 = (double)o[0], e1 = (double)o[1];
            double minD = INFINITY;
            for (int s = 0; s < 20; s++) {
                double sum = 0.0;
                double d0 = e0 - CENT[s][0];
                sum += d0 * d0;
                double d1 = e1 - CENT[s][1];
                sum += d1 * d1;
                if (sum < minD) { st = (uint8_t)s; minD = sum; }
            }
        }
        states[i] = st;
    }
    free(partner); free(mask); free(mcopy); free(feat);
}
