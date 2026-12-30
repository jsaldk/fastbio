/* Clean-room 3Di structural alphabet VQ-VAE encoder in double precision.
 * Compiled in FMA and non-FMA variants; dispatched at runtime via CPUID. */
#include "fs_weights.h"
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef FS_3DI_FMA
#define TDI_FN(name) name##_fma
#else
#define TDI_FN(name) name##_nofma
#endif

typedef struct { double x, y, z; } d3;

static inline d3 d3add(d3 a, d3 b) { a.x += b.x; a.y += b.y; a.z += b.z; return a; }
static inline d3 d3sub(d3 a, d3 b) { a.x -= b.x; a.y -= b.y; a.z -= b.z; return a; }
static inline d3 d3scale(d3 a, double f) { a.x *= f; a.y *= f; a.z *= f; return a; }
static inline double d3dot(d3 a, d3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static inline d3 d3cross(d3 a, d3 b) {
    d3 r = {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
    return r;
}
static inline d3 d3norm(d3 a) {
    double len = sqrt(a.x * a.x + a.y * a.y + a.z * a.z);
    a.x /= len; a.y /= len; a.z /= len;
    return a;
}
static inline double d3dist(d3 a, d3 b) {
    double dx = a.x - b.x, dy = a.y - b.y, dz = a.z - b.z;
    return sqrt(dx * dx + dy * dy + dz * dz);
}

static d3 approx_cb(d3 ca, d3 n, d3 c) {
    d3 v1 = d3norm(d3sub(c, ca));
    d3 v2 = d3norm(d3sub(n, ca));
    d3 b1 = d3add(v2, d3scale(v1, 1.0 / 3.0));
    d3 b2 = d3cross(v1, b1);
    d3 u1 = d3norm(b1);
    d3 u2 = d3norm(b2);
    d3 v4 = d3add(
        d3scale(v1, -1.0 / 3.0),
        d3scale(d3sub(d3scale(u1, -0.5), d3scale(u2, sqrt(3.0) / 2.0)), sqrt(8.0) / 3.0));
    return d3add(ca, d3scale(v4, 1.5336));
}

static double deg2rad(double d) { return (d / 180.0) * 3.14159265359; }

static d3 virtual_center(d3 ca, d3 cb, d3 n, double alpha, double beta, double d) {
    alpha = deg2rad(alpha);
    beta = deg2rad(beta);
    d3 v = d3sub(cb, ca);
    d3 a = d3sub(cb, ca);
    d3 b = d3sub(n, ca);
    d3 k = d3norm(d3cross(a, b));
    v = d3add(d3add(d3scale(v, cos(alpha)), d3scale(d3cross(k, v), sin(alpha))),
              d3scale(d3scale(k, d3dot(k, v)), 1.0 - cos(alpha)));
    k = d3norm(d3sub(n, ca));
    v = d3add(d3add(d3scale(v, cos(beta)), d3scale(d3cross(k, v), sin(beta))),
              d3scale(d3scale(k, d3dot(k, v)), 1.0 - cos(beta)));
    return d3add(ca, d3scale(v, d));
}

static const double CENT[20][2] = {
    {-1.0729, -0.3600}, {-0.1356, -1.8914}, {0.4948, -0.4205},  {-0.9874, 0.8128},  {-1.6621, -0.4259},
    {2.1394, 0.0486},   {1.5558, -0.1503},  {2.9179, 1.1437},   {-2.8814, 0.9956},  {-1.1400, -2.0068},
    {3.2025, 1.7356},   {1.7769, -1.3037},  {0.6901, -1.2554},  {-1.1061, -1.3397}, {2.1495, -0.8030},
    {2.3060, -1.4988},  {2.5522, 0.6046},   {0.7786, -2.1660},  {-2.3030, 0.3813},  {1.0290, 0.8772}
};

static inline void dense(const float *in, int nin, const float *wgt, const float *bias, int nout, int act, float *out) {
    float tmp[16];
    for (int j = 0; j < nout; j++) tmp[j] = 0.0f;
    for (int i = 0; i < nin; i++) {
        float x = in[i];
        const float *w = wgt + i * nout;
        for (int j = 0; j < nout; j++) tmp[j] += x * w[j];
    }
    for (int j = 0; j < nout; j++) tmp[j] += bias[j];
    if (act == 2) {
        for (int j = 0; j < nout; j++) {
            if (tmp[j] < 0.0f) tmp[j] = 0.0f;
        }
    }
    for (int j = 0; j < nout; j++) out[j] = tmp[j];
}

int TDI_FN(fs_threedi_with_alloc)(
    int len,
    const double *ca_,
    const double *n_,
    const double *c_,
    double *cb_,
    uint8_t *states,
    void *(*alloc_fn)(size_t)
) {
    if (len < 0) return -1;
    if (len == 0) return 0;
    if (!ca_ || !n_ || !c_ || !cb_ || !states || !alloc_fn) return -1;
    const d3 *ca = (const d3 *)ca_, *n = (const d3 *)n_, *c = (const d3 *)c_;
    d3 *cb = (d3 *)cb_;

    /* Stack-backed scratch for common chain lengths (<= 512, ~65 KiB < 128 KiB musl thread stack)
     * eliminates 7 malloc/free per chain; precomputing unit CA differences once (adapted from
     * foldseek-golf 23a15c17) cuts 4x sqrt/norm. */
    enum { STACK_CAP = 512 };
    int s_partner[STACK_CAP];
    uint8_t s_mask[STACK_CAP], s_mcopy[STACK_CAP];
    double s_vcx[STACK_CAP], s_vcy[STACK_CAP], s_vcz[STACK_CAP];
    d3 s_u[STACK_CAP];
    double s_feat[STACK_CAP][10];

    int *partner = s_partner;
    uint8_t *mask = s_mask, *mcopy = s_mcopy;
    double *vcx = s_vcx, *vcy = s_vcy, *vcz = s_vcz;
    d3 *uvec = s_u;
    double (*feat)[10] = s_feat;
    void *heap_buf = NULL;

    if (len > STACK_CAP) {
        size_t sz = (size_t)len;
        if (sz > (SIZE_MAX - 64) / (16 * sizeof(double) + sizeof(int) + 2)) return -1;
        size_t off_mask  = ((sz * sizeof(int) + 7) & ~(size_t)7);
        size_t off_mcopy = off_mask + ((sz + 7) & ~(size_t)7);
        size_t off_vcx   = off_mcopy + ((sz + 7) & ~(size_t)7);
        size_t off_vcy   = off_vcx + sz * sizeof(double);
        size_t off_vcz   = off_vcy + sz * sizeof(double);
        size_t off_uvec  = off_vcz + sz * sizeof(double);
        size_t off_feat  = off_uvec + sz * sizeof(d3);
        size_t total     = off_feat + sz * 10 * sizeof(double);
        heap_buf = alloc_fn(total);
        if (!heap_buf) return -1;
        uint8_t *base = (uint8_t *)heap_buf;
        partner = (int *)base;
        mask    = base + off_mask;
        mcopy   = base + off_mcopy;
        vcx     = (double *)(base + off_vcx);
        vcy     = (double *)(base + off_vcy);
        vcz     = (double *)(base + off_vcz);
        uvec    = (d3 *)(base + off_uvec);
        feat    = (double (*)[10])(base + off_feat);
    }

    for (int i = 0; i < len; i++) {
        partner[i] = -1;
        if (isnan(cb[i].x)) cb[i] = approx_cb(ca[i], n[i], c[i]);
        cb[i] = virtual_center(ca[i], cb[i], n[i], 270.0, 0.0, 2.0);
        vcx[i] = cb[i].x;
        vcy[i] = cb[i].y;
        vcz[i] = cb[i].z;
        mask[i] = !(isnan(ca[i].x) || isnan(c[i].x) || isnan(n[i].x));
    }

    for (int i = 0; i < len - 1; i++) {
        if (mask[i] && mask[i + 1]) {
            uvec[i] = d3norm(d3sub(ca[i + 1], ca[i]));
        } else {
            uvec[i].x = 0.0; uvec[i].y = 0.0; uvec[i].z = 0.0;
        }
    }

    /* Squared distance is strictly monotonic with sqrt -> identical nearest partner without sqrt calls. */
    for (int i = 1; i < len - 1; i++) {
        double ix = vcx[i], iy = vcy[i], iz = vcz[i];
        double minD2 = INFINITY;
        int best = -1;
        for (int j = 1; j < len - 1; j++) {
            if (i != j && mask[j]) {
                double dx = ix - vcx[j], dy = iy - vcy[j], dz = iz - vcz[j];
                double d2 = dx * dx + dy * dy + dz * dz;
                if (d2 < minD2) {
                    minD2 = d2;
                    best = j;
                }
            }
        }
        partner[i] = best;
        if (best == -1) mask[i] = 0;
    }

    memcpy(mcopy, mask, (size_t)len);
    for (int i = 1; i < len - 1; i++) {
        int j = partner[i];
        if (mcopy[i - 1] && mcopy[i] && mcopy[i + 1] && j >= 1 && mcopy[j - 1] && mcopy[j] && mcopy[j + 1]) {
            d3 u1 = uvec[i - 1];
            d3 u2 = uvec[i];
            d3 u3 = uvec[j - 1];
            d3 u4 = uvec[j];
            d3 u5 = d3norm(d3sub(ca[j], ca[i]));
            double *f = feat[i];
            f[0] = d3dot(u1, u2);
            f[1] = d3dot(u3, u4);
            f[2] = d3dot(u1, u5);
            f[3] = d3dot(u3, u5);
            f[4] = d3dot(u1, u4);
            f[5] = d3dot(u2, u3);
            f[6] = d3dot(u1, u3);
            f[7] = d3dist(ca[i], ca[j]);
            f[8] = copysign(fmin(fabs((double)(j - i)), 4.0), (double)(j - i));
            f[9] = copysign(log(fabs((double)(j - i)) + 1.0), (double)(j - i));
        } else {
            mask[i] = 0;
        }
    }
    mask[0] = 0;
    mask[len - 1] = 0;

    for (int i = 0; i < len; i++) {
        uint8_t st = 2; /* 'D' default for masked/terminal residues */
        if (mask[i]) {
            float in[10], h1[10], h2[10], o[2];
            for (int k = 0; k < 10; k++) in[k] = (float)feat[i][k];
            dense(in, TDI_L0_IN, TDI_L0_W, TDI_L0_B, TDI_L0_OUT, TDI_L0_ACT, h1);
            dense(h1, TDI_L1_IN, TDI_L1_W, TDI_L1_B, TDI_L1_OUT, TDI_L1_ACT, h2);
            dense(h2, TDI_L2_IN, TDI_L2_W, TDI_L2_B, TDI_L2_OUT, TDI_L2_ACT, o);
            double e0 = (double)o[0], e1 = (double)o[1];
            double minD = INFINITY;
            for (int s = 0; s < 20; s++) {
                double d0 = e0 - CENT[s][0];
                double d1 = e1 - CENT[s][1];
                double sum = d0 * d0 + d1 * d1;
                if (sum < minD) {
                    st = (uint8_t)s;
                    minD = sum;
                }
            }
        }
        states[i] = st;
    }

    if (heap_buf) free(heap_buf);
    return 0;
}

int TDI_FN(fs_threedi)(int len, const double *ca_, const double *n_, const double *c_, double *cb_, uint8_t *states) {
    return TDI_FN(fs_threedi_with_alloc)(len, ca_, n_, c_, cb_, states, malloc);
}
