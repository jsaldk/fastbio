/* Accessibility kernels with runtime CPU dispatch (AVX-512F / AVX2 / scalar).
 *
 * Every accept/reject decision that influences the result is evaluated with
 * exactly the expression upstream DSSP uses, in double precision, with every
 * product and sum separately rounded (-ffp-contract=off, no FMA intrinsics),
 * so all paths are bit-identical to the reference. Approximate (float)
 * arithmetic is used only to *skip* work that provably cannot change a
 * decision, always with margins many orders of magnitude above rounding.
 */
#include <stdint.h>
#include <stddef.h>
#include <immintrin.h>

/* 0 = scalar, 1 = AVX2, 2 = AVX-512F */
int dssp_cpu_level(void)
{
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx512f"))
        return 2;
    if (__builtin_cpu_supports("avx2"))
        return 1;
    return 0;
}

static inline int popc8(unsigned v) { return __builtin_popcount(v & 0xFFu); }

/* ------------------------------------------------------------------------
 * Scalar reference gather: exact f64 MAccumulator test.
 */
int dssp_gather_scalar(double ax, double ay, double az, double ra1,
                       const double *xs, const double *ys, const double *zs, const double *rb1, const double *rrb,
                       int s, int e, double *ox, double *oy, double *oz, double *orr, double *od, int n)
{
    for (int j = s; j < e; ++j) {
        double dx = ax - xs[j], dy = ay - ys[j], dz = az - zs[j];
        double dist = dx * dx + dy * dy + dz * dz;
        double t = ra1 + rb1[j];
        t = t * t;
        if (dist < t && dist > 0.0001) {
            ox[n] = xs[j] - ax;
            oy[n] = ys[j] - ay;
            oz[n] = zs[j] - az;
            orr[n] = rrb[j];
            od[n] = dist;
            ++n;
        }
    }
    return n;
}

/* Exact f64 membership check for boundary-ambiguous candidates (<0.01% of atoms). */
static inline int exact_in_range(double ax, double ay, double az, double ra1,
                                 const double *xs, const double *ys, const double *zs, const double *rb1,
                                 int j)
{
    double dx = ax - xs[j], dy = ay - ys[j], dz = az - zs[j];
    double dist = dx * dx + dy * dy + dz * dz;
    double t = ra1 + rb1[j];
    t = t * t;
    return dist < t && dist > 0.0001;
}

/* Close (<3.5 A) emitted forward from 0..n_close; far (>=3.5 A) emitted
 * backward from cap..far_pos, then packed right after n_close via memmove
 * (zero fixed stack caps, zero overflow risk, half the bytes vs f64). */
static inline int pack_far(int n_close, int far_pos, int cap,
                           float *oxf, float *oyf, float *ozf, float *orrf, float *odf, uint32_t *oidx)
{
    int n_far = cap - far_pos;
    if (n_far > 0 && far_pos != n_close) {
        __builtin_memmove(oxf + n_close, oxf + far_pos, (size_t)n_far * sizeof(float));
        __builtin_memmove(oyf + n_close, oyf + far_pos, (size_t)n_far * sizeof(float));
        __builtin_memmove(ozf + n_close, ozf + far_pos, (size_t)n_far * sizeof(float));
        __builtin_memmove(orrf + n_close, orrf + far_pos, (size_t)n_far * sizeof(float));
        __builtin_memmove(odf + n_close, odf + far_pos, (size_t)n_far * sizeof(float));
        __builtin_memmove(oidx + n_close, oidx + far_pos, (size_t)n_far * sizeof(uint32_t));
    }
    return n_close + n_far;
}

__attribute__((target("avx2")))
int dssp_gather_f32_avx2(double ax, double ay, double az, double ra1,
                         float axf, float ayf, float azf,
                         const float *xsf, const float *ysf, const float *zsf, const float *rb1f, const float *rrbf,
                         const double *xs, const double *ys, const double *zs, const double *rb1,
                         int s, int e, int cap,
                         float *oxf, float *oyf, float *ozf, float *orrf, float *odf, uint32_t *oidx)
{
    int n_close = 0, far_pos = cap;
    __m256 vax = _mm256_set1_ps(axf), vay = _mm256_set1_ps(ayf), vaz = _mm256_set1_ps(azf);
    __m256 vra = _mm256_set1_ps((float)ra1);
    __m256 vmarg = _mm256_set1_ps(2e-3f);
    __m256 vmin_hi = _mm256_set1_ps(2e-4f);
    __m256 vmin_lo = _mm256_set1_ps(5e-5f);
    int j = s;
    for (; j + 8 <= e; j += 8) {
        __m256 dx = _mm256_sub_ps(_mm256_loadu_ps(xsf + j), vax);
        __m256 dy = _mm256_sub_ps(_mm256_loadu_ps(ysf + j), vay);
        __m256 dz = _mm256_sub_ps(_mm256_loadu_ps(zsf + j), vaz);
        __m256 d = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(dx, dx), _mm256_mul_ps(dy, dy)), _mm256_mul_ps(dz, dz));
        __m256 t = _mm256_add_ps(vra, _mm256_loadu_ps(rb1f + j));
        t = _mm256_mul_ps(t, t);
        unsigned cand = (unsigned)_mm256_movemask_ps(
            _mm256_and_ps(_mm256_cmp_ps(d, _mm256_add_ps(t, vmarg), _CMP_LT_OQ),
                          _mm256_cmp_ps(d, vmin_lo, _CMP_GT_OQ)));
        if (!cand)
            continue;
        unsigned sure = (unsigned)_mm256_movemask_ps(
            _mm256_and_ps(_mm256_cmp_ps(d, _mm256_sub_ps(t, vmarg), _CMP_LT_OQ),
                          _mm256_cmp_ps(d, vmin_hi, _CMP_GT_OQ)));
        float dxa[8], dya[8], dza[8], da[8];
        _mm256_storeu_ps(dxa, dx);
        _mm256_storeu_ps(dya, dy);
        _mm256_storeu_ps(dza, dz);
        _mm256_storeu_ps(da, d);
        unsigned amb = cand & ~sure;
        while (amb) {
            int l = __builtin_ctz(amb);
            amb &= amb - 1;
            if (exact_in_range(ax, ay, az, ra1, xs, ys, zs, rb1, j + l))
                sure |= (1u << l);
        }
        while (sure) {
            int l = __builtin_ctz(sure);
            sure &= sure - 1;
            float dv = da[l];
            int idx = j + l;
            int dst = dv < 12.25f ? n_close++ : --far_pos;
            oxf[dst] = dxa[l];
            oyf[dst] = dya[l];
            ozf[dst] = dza[l];
            orrf[dst] = rrbf[idx];
            odf[dst] = dv;
            oidx[dst] = (uint32_t)idx;
        }
    }
    for (; j < e; ++j) {
        if (exact_in_range(ax, ay, az, ra1, xs, ys, zs, rb1, j)) {
            float dx = xsf[j] - axf, dy = ysf[j] - ayf, dz = zsf[j] - azf;
            float dv = (dx * dx + dy * dy) + dz * dz;
            int dst = dv < 12.25f ? n_close++ : --far_pos;
            oxf[dst] = dx;
            oyf[dst] = dy;
            ozf[dst] = dz;
            orrf[dst] = rrbf[j];
            odf[dst] = dv;
            oidx[dst] = (uint32_t)j;
        }
    }
    return pack_far(n_close, far_pos, cap, oxf, oyf, ozf, orrf, odf, oidx);
}

__attribute__((target("avx512f")))
int dssp_gather_f32_avx512(double ax, double ay, double az, double ra1,
                           float axf, float ayf, float azf,
                           const float *xsf, const float *ysf, const float *zsf, const float *rb1f, const float *rrbf,
                           const double *xs, const double *ys, const double *zs, const double *rb1,
                           int s, int e, int cap,
                           float *oxf, float *oyf, float *ozf, float *orrf, float *odf, uint32_t *oidx)
{
    int n_close = 0, far_pos = cap;
    __m512 vax = _mm512_set1_ps(axf), vay = _mm512_set1_ps(ayf), vaz = _mm512_set1_ps(azf);
    __m512 vra = _mm512_set1_ps((float)ra1);
    __m512 vmarg = _mm512_set1_ps(2e-3f);
    __m512 vmin_hi = _mm512_set1_ps(2e-4f);
    __m512 vmin_lo = _mm512_set1_ps(5e-5f);
    int j = s;
    for (; j + 16 <= e; j += 16) {
        __m512 dx = _mm512_sub_ps(_mm512_loadu_ps(xsf + j), vax);
        __m512 dy = _mm512_sub_ps(_mm512_loadu_ps(ysf + j), vay);
        __m512 dz = _mm512_sub_ps(_mm512_loadu_ps(zsf + j), vaz);
        __m512 d = _mm512_add_ps(_mm512_add_ps(_mm512_mul_ps(dx, dx), _mm512_mul_ps(dy, dy)), _mm512_mul_ps(dz, dz));
        __m512 t = _mm512_add_ps(vra, _mm512_loadu_ps(rb1f + j));
        t = _mm512_mul_ps(t, t);
        unsigned cand = (unsigned)(_mm512_cmp_ps_mask(d, _mm512_add_ps(t, vmarg), _CMP_LT_OQ) &
                                   _mm512_cmp_ps_mask(d, vmin_lo, _CMP_GT_OQ));
        if (!cand)
            continue;
        unsigned sure = (unsigned)(_mm512_cmp_ps_mask(d, _mm512_sub_ps(t, vmarg), _CMP_LT_OQ) &
                                   _mm512_cmp_ps_mask(d, vmin_hi, _CMP_GT_OQ));
        float dxa[16], dya[16], dza[16], da[16];
        _mm512_storeu_ps(dxa, dx);
        _mm512_storeu_ps(dya, dy);
        _mm512_storeu_ps(dza, dz);
        _mm512_storeu_ps(da, d);
        unsigned amb = cand & ~sure;
        while (amb) {
            int l = __builtin_ctz(amb);
            amb &= amb - 1;
            if (exact_in_range(ax, ay, az, ra1, xs, ys, zs, rb1, j + l))
                sure |= (1u << l);
        }
        while (sure) {
            int l = __builtin_ctz(sure);
            sure &= sure - 1;
            float dv = da[l];
            int idx = j + l;
            int dst = dv < 12.25f ? n_close++ : --far_pos;
            oxf[dst] = dxa[l];
            oyf[dst] = dya[l];
            ozf[dst] = dza[l];
            orrf[dst] = rrbf[idx];
            odf[dst] = dv;
            oidx[dst] = (uint32_t)idx;
        }
    }
    for (; j < e; ++j) {
        if (exact_in_range(ax, ay, az, ra1, xs, ys, zs, rb1, j)) {
            float dx = xsf[j] - axf, dy = ysf[j] - ayf, dz = zsf[j] - azf;
            float dv = (dx * dx + dy * dy) + dz * dz;
            int dst = dv < 12.25f ? n_close++ : --far_pos;
            oxf[dst] = dx;
            oyf[dst] = dy;
            ozf[dst] = dz;
            orrf[dst] = rrbf[j];
            odf[dst] = dv;
            oidx[dst] = (uint32_t)j;
        }
    }
    return pack_far(n_close, far_pos, cap, oxf, oyf, ozf, orrf, odf, oidx);
}

/* ------------------------------------------------------------------------
 * Kernel v3: compact-patch angular culling + dot-product float pre-test +
 * exact double fallback for ambiguous lanes.
 */
typedef struct {
    const double *x, *y, *z;    /* scaled dots of this atom class, blocks of 8 */
    const uint8_t *live;
    int nblk;
    const float *ux, *uy, *uz;  /* unit block centres, padded to 64 */
    double R, cosb, sinb;
    const float *xf, *yf, *zf;  /* the scaled dots rounded to float */
} dssp_dots_t;

static inline double cull_thr(double R, double dk, double rr, double cosb, double sinb, double *L_out)
{
    double L = __builtin_sqrt(dk);
    double c0 = (R * R + dk - rr) / (2.0 * R * L);
    *L_out = L;
    if (!(c0 > -cosb))          /* cap + beta covers everything (also NaN) */
        return -2.0;
    if (c0 > 1.0)
        c0 = 1.0;
    double s0 = __builtin_sqrt(1.0 - c0 * c0);
    return c0 * cosb - s0 * sinb - 1e-4;
}

int dssp_count_free3_scalar(const dssp_dots_t *D, const double *cx, const double *cy, const double *cz,
                            const double *rr, const double *cd, int nc)
{
    uint8_t fr[64];
    uint64_t open = 0;
    for (int b = 0; b < D->nblk; ++b) {
        fr[b] = D->live[b];
        if (D->live[b])
            open |= 1ull << b;
    }
    for (int k = 0; k < nc && open; ++k) {
        double L, thr = cull_thr(D->R, cd[k], rr[k], D->cosb, D->sinb, &L);
        float ux = (float)(cx[k] / L), uy = (float)(cy[k] / L), uz = (float)(cz[k] / L);
        float tf = (float)thr;
        for (int b = 0; b < D->nblk; ++b) {
            if (!((open >> b) & 1))
                continue;
            if (thr > -1.5) {
                float dp = ux * D->ux[b] + uy * D->uy[b] + uz * D->uz[b];
                if (!(dp >= tf))
                    continue;
            }
            unsigned m = fr[b];
            for (int l = 0; l < 8; ++l) {
                if (!((m >> l) & 1))
                    continue;
                int i = b * 8 + l;
                double dx = D->x[i] - cx[k], dy = D->y[i] - cy[k], dz = D->z[i] - cz[k];
                double d = dx * dx + dy * dy + dz * dz;
                if (!(rr[k] < d))
                    m &= ~(1u << l);
            }
            fr[b] = (uint8_t)m;
            if (!m)
                open &= ~(1ull << b);
        }
    }
    int n = 0;
    while (open) {
        int b = __builtin_ctzll(open);
        open &= open - 1;
        n += popc8(fr[b]);
    }
    return n;
}

__attribute__((target("avx2")))
static inline void cull_batch8f_avx2(const dssp_dots_t *D, const float *cxf, const float *cyf, const float *czf,
                                     const float *rrf, const float *cdf, int k, int m,
                                     float *thr, float *fx, float *fy, float *fz, float *tin, float *half_thr)
{
    __m256 R2 = _mm256_set1_ps((float)(D->R * D->R));
    __m256 twoR = _mm256_set1_ps((float)(2.0 * D->R));
    __m256 half = _mm256_set1_ps(0.5f);
    __m256 cosb = _mm256_set1_ps((float)D->cosb);
    __m256 sinb = _mm256_set1_ps((float)D->sinb);
    __m256 ncosb = _mm256_set1_ps((float)(-D->cosb));
    __m256 one = _mm256_set1_ps(1.0f);
    __m256 zero = _mm256_setzero_ps();
    __m256 marg = _mm256_set1_ps(2e-3f);
    __m256 eps_s = _mm256_set1_ps(2e-4f);
    __m256 all = _mm256_set1_ps(-2.0f);
    __m256 three = _mm256_set1_ps(3.0f);
    __m256 lmin = _mm256_set1_ps(0.25f);

    __m256 d, r, x, y, z;
    if (m >= 8) {
        d = _mm256_loadu_ps(cdf + k);
        r = _mm256_loadu_ps(rrf + k);
        x = _mm256_loadu_ps(cxf + k);
        y = _mm256_loadu_ps(cyf + k);
        z = _mm256_loadu_ps(czf + k);
    } else {
        float db[8] = {1, 1, 1, 1, 1, 1, 1, 1}, rb[8] = {0}, xb[8] = {0}, yb[8] = {0}, zb[8] = {0};
        for (int l = 0; l < m; ++l) {
            db[l] = cdf[k + l];
            rb[l] = rrf[k + l];
            xb[l] = cxf[k + l];
            yb[l] = cyf[k + l];
            zb[l] = czf[k + l];
        }
        d = _mm256_loadu_ps(db);
        r = _mm256_loadu_ps(rb);
        x = _mm256_loadu_ps(xb);
        y = _mm256_loadu_ps(yb);
        z = _mm256_loadu_ps(zb);
    }
    __m256 num = _mm256_sub_ps(_mm256_add_ps(R2, d), r);
    _mm256_storeu_ps(half_thr, _mm256_mul_ps(half, num));
    __m256 L = _mm256_sqrt_ps(d);
    __m256 lbad = _mm256_cmp_ps(L, lmin, _CMP_LE_OQ);
    __m256 c0 = _mm256_div_ps(num, _mm256_mul_ps(twoR, L));
    __m256 cover = _mm256_or_ps(lbad, _mm256_cmp_ps(c0, ncosb, _CMP_NGT_UQ));
    c0 = _mm256_min_ps(c0, one);
    __m256 s0 = _mm256_sqrt_ps(_mm256_add_ps(_mm256_max_ps(_mm256_sub_ps(one, _mm256_mul_ps(c0, c0)), zero), eps_s));
    __m256 t = _mm256_sub_ps(_mm256_sub_ps(_mm256_mul_ps(c0, cosb), _mm256_mul_ps(s0, sinb)), marg);
    t = _mm256_blendv_ps(t, all, cover);
    _mm256_storeu_ps(thr, t);
    __m256 ti = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(c0, cosb), _mm256_mul_ps(s0, sinb)), marg);
    __m256 ok = _mm256_andnot_ps(lbad, _mm256_cmp_ps(c0, cosb, _CMP_LT_OQ));
    ti = _mm256_blendv_ps(three, ti, ok);
    _mm256_storeu_ps(tin, ti);
    __m256 inv = _mm256_div_ps(one, L);
    _mm256_storeu_ps(fx, _mm256_mul_ps(x, inv));
    _mm256_storeu_ps(fy, _mm256_mul_ps(y, inv));
    _mm256_storeu_ps(fz, _mm256_mul_ps(z, inv));
}

__attribute__((target("avx2")))
static inline unsigned exact8_avx2(const dssp_dots_t *D, int i, double cx, double cy, double cz, double rr)
{
    __m256d kx = _mm256_set1_pd(cx), ky = _mm256_set1_pd(cy), kz = _mm256_set1_pd(cz), kr = _mm256_set1_pd(rr);
    __m256d dx0 = _mm256_sub_pd(_mm256_loadu_pd(D->x + i), kx), dx1 = _mm256_sub_pd(_mm256_loadu_pd(D->x + i + 4), kx);
    __m256d dy0 = _mm256_sub_pd(_mm256_loadu_pd(D->y + i), ky), dy1 = _mm256_sub_pd(_mm256_loadu_pd(D->y + i + 4), ky);
    __m256d dz0 = _mm256_sub_pd(_mm256_loadu_pd(D->z + i), kz), dz1 = _mm256_sub_pd(_mm256_loadu_pd(D->z + i + 4), kz);
    __m256d d0 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(dx0, dx0), _mm256_mul_pd(dy0, dy0)), _mm256_mul_pd(dz0, dz0));
    __m256d d1 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(dx1, dx1), _mm256_mul_pd(dy1, dy1)), _mm256_mul_pd(dz1, dz1));
    return (unsigned)_mm256_movemask_pd(_mm256_cmp_pd(kr, d0, _CMP_LT_OQ)) |
           ((unsigned)_mm256_movemask_pd(_mm256_cmp_pd(kr, d1, _CMP_LT_OQ)) << 4);
}

__attribute__((target("avx2")))
int dssp_count_free3_f32_avx2(const dssp_dots_t *D, double ax, double ay, double az,
                              const double *nb_x, const double *nb_y, const double *nb_z, const double *nb_rr,
                              const float *cxf, const float *cyf, const float *czf,
                              const float *rrf, const float *cdf, const uint32_t *cidx, int nc)
{
    uint8_t fr[64];
    uint64_t open = 0;
    for (int b = 0; b < D->nblk; ++b) {
        fr[b] = D->live[b];
        if (D->live[b])
            open |= 1ull << b;
    }
    const float R2f = (float)(D->R * D->R);
    int nb8 = (D->nblk + 7) & ~7;
    for (int k0 = 0; k0 < nc && open; k0 += 8) {
        int m_batch = nc - k0 < 8 ? nc - k0 : 8;
        int sparse = __builtin_popcountll(open) <= 3;
        float thr[8], fx[8], fy[8], fz[8], tin[8], half_thr[8];
        if (!sparse) {
            cull_batch8f_avx2(D, cxf, cyf, czf, rrf, cdf, k0, m_batch, thr, fx, fy, fz, tin, half_thr);
        }
        for (int l = 0; l < m_batch && open; ++l) {
            int k = k0 + l;
            uint64_t tm;
            float hthr;
            if (!sparse) {
                hthr = half_thr[l];
                if (__builtin_popcountll(open) > 3 && thr[l] > -1.5f) {
                    __m256 ux = _mm256_set1_ps(fx[l]), uy = _mm256_set1_ps(fy[l]), uz = _mm256_set1_ps(fz[l]);
                    __m256 tf = _mm256_set1_ps(thr[l]), ti = _mm256_set1_ps(tin[l]);
                    uint64_t inner = 0;
                    tm = 0;
                    for (int j = 0; j < nb8; j += 8) {
                        __m256 dp = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(ux, _mm256_loadu_ps(D->ux + j)),
                                                                _mm256_mul_ps(uy, _mm256_loadu_ps(D->uy + j))),
                                                  _mm256_mul_ps(uz, _mm256_loadu_ps(D->uz + j)));
                        tm |= (uint64_t)(unsigned)_mm256_movemask_ps(_mm256_cmp_ps(dp, tf, _CMP_GE_OQ)) << j;
                        inner |= (uint64_t)(unsigned)_mm256_movemask_ps(_mm256_cmp_ps(dp, ti, _CMP_GE_OQ)) << j;
                    }
                    open &= ~inner;
                    tm &= open;
                } else {
                    tm = open;
                }
            } else {
                hthr = 0.5f * (R2f + cdf[k] - rrf[k]);
                tm = open;
            }
            if (!tm)
                continue;
            __m256 kxf = _mm256_set1_ps(cxf[k]), kyf = _mm256_set1_ps(cyf[k]), kzf = _mm256_set1_ps(czf[k]);
            __m256 lo_dot = _mm256_set1_ps(hthr - 2e-3f);
            __m256 hi_dot = _mm256_set1_ps(hthr + 2e-3f);
            int have_exact = 0;
            double exd = 0.0, eyd = 0.0, ezd = 0.0, errd = 0.0;
            while (tm) {
                int b = __builtin_ctzll(tm);
                tm &= tm - 1;
                int i = b * 8;
                __m256 dot = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(_mm256_loadu_ps(D->xf + i), kxf),
                                                         _mm256_mul_ps(_mm256_loadu_ps(D->yf + i), kyf)),
                                           _mm256_mul_ps(_mm256_loadu_ps(D->zf + i), kzf));
                unsigned out = (unsigned)_mm256_movemask_ps(_mm256_cmp_ps(dot, lo_dot, _CMP_LT_OQ));
                unsigned in = (unsigned)_mm256_movemask_ps(_mm256_cmp_ps(dot, hi_dot, _CMP_GT_OQ));
                unsigned m = fr[b];
                unsigned amb = m & ~(out | in);
                if (amb) {
                    if (!have_exact) {
                        uint32_t id = cidx[k];
                        exd = nb_x[id] - ax;
                        eyd = nb_y[id] - ay;
                        ezd = nb_z[id] - az;
                        errd = nb_rr[id];
                        have_exact = 1;
                    }
                    out |= amb & exact8_avx2(D, i, exd, eyd, ezd, errd);
                }
                m &= out;
                fr[b] = (uint8_t)m;
                if (!m)
                    open &= ~(1ull << b);
            }
        }
    }
    int n = 0;
    while (open) {
        int b = __builtin_ctzll(open);
        open &= open - 1;
        n += popc8(fr[b]);
    }
    return n;
}

__attribute__((target("avx512f,avx2")))
int dssp_count_free3_f32_avx512(const dssp_dots_t *D, double ax, double ay, double az,
                                const double *nb_x, const double *nb_y, const double *nb_z, const double *nb_rr,
                                const float *cxf, const float *cyf, const float *czf,
                                const float *rrf, const float *cdf, const uint32_t *cidx, int nc)
{
    uint8_t fr[64];
    uint64_t open = 0;
    for (int b = 0; b < D->nblk; ++b) {
        fr[b] = D->live[b];
        if (D->live[b])
            open |= 1ull << b;
    }
    const float R2f = (float)(D->R * D->R);
    int nb16 = (D->nblk + 15) & ~15;
    for (int k0 = 0; k0 < nc && open; k0 += 8) {
        int m_batch = nc - k0 < 8 ? nc - k0 : 8;
        int sparse = __builtin_popcountll(open) <= 3;
        float thr[8], fx[8], fy[8], fz[8], tin[8], half_thr[8];
        if (!sparse) {
            cull_batch8f_avx2(D, cxf, cyf, czf, rrf, cdf, k0, m_batch, thr, fx, fy, fz, tin, half_thr);
        }
        for (int l = 0; l < m_batch && open; ++l) {
            int k = k0 + l;
            uint64_t tm;
            float hthr;
            if (!sparse) {
                hthr = half_thr[l];
                if (__builtin_popcountll(open) > 3 && thr[l] > -1.5f) {
                    __m512 ux = _mm512_set1_ps(fx[l]), uy = _mm512_set1_ps(fy[l]), uz = _mm512_set1_ps(fz[l]);
                    __m512 tf = _mm512_set1_ps(thr[l]), ti = _mm512_set1_ps(tin[l]);
                    uint64_t inner = 0;
                    tm = 0;
                    for (int j = 0; j < nb16; j += 16) {
                        __m512 dp = _mm512_add_ps(_mm512_add_ps(_mm512_mul_ps(ux, _mm512_loadu_ps(D->ux + j)),
                                                                _mm512_mul_ps(uy, _mm512_loadu_ps(D->uy + j))),
                                                  _mm512_mul_ps(uz, _mm512_loadu_ps(D->uz + j)));
                        tm |= (uint64_t)_mm512_cmp_ps_mask(dp, tf, _CMP_GE_OQ) << j;
                        inner |= (uint64_t)_mm512_cmp_ps_mask(dp, ti, _CMP_GE_OQ) << j;
                    }
                    open &= ~inner;
                    tm &= open;
                } else {
                    tm = open;
                }
            } else {
                hthr = 0.5f * (R2f + cdf[k] - rrf[k]);
                tm = open;
            }
            if (!tm)
                continue;
            __m256 kxf = _mm256_set1_ps(cxf[k]), kyf = _mm256_set1_ps(cyf[k]), kzf = _mm256_set1_ps(czf[k]);
            __m256 lo_dot = _mm256_set1_ps(hthr - 2e-3f);
            __m256 hi_dot = _mm256_set1_ps(hthr + 2e-3f);
            int have_exact = 0;
            double exd = 0.0, eyd = 0.0, ezd = 0.0, errd = 0.0;
            while (tm) {
                int b = __builtin_ctzll(tm);
                tm &= tm - 1;
                int i = b * 8;
                __m256 dot = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(_mm256_loadu_ps(D->xf + i), kxf),
                                                         _mm256_mul_ps(_mm256_loadu_ps(D->yf + i), kyf)),
                                           _mm256_mul_ps(_mm256_loadu_ps(D->zf + i), kzf));
                unsigned out = (unsigned)_mm256_movemask_ps(_mm256_cmp_ps(dot, lo_dot, _CMP_LT_OQ));
                unsigned in = (unsigned)_mm256_movemask_ps(_mm256_cmp_ps(dot, hi_dot, _CMP_GT_OQ));
                unsigned m = fr[b];
                unsigned amb = m & ~(out | in);
                if (amb) {
                    if (!have_exact) {
                        uint32_t id = cidx[k];
                        exd = nb_x[id] - ax;
                        eyd = nb_y[id] - ay;
                        ezd = nb_z[id] - az;
                        errd = nb_rr[id];
                        have_exact = 1;
                    }
                    __m512d dx = _mm512_sub_pd(_mm512_loadu_pd(D->x + i), _mm512_set1_pd(exd));
                    __m512d dy = _mm512_sub_pd(_mm512_loadu_pd(D->y + i), _mm512_set1_pd(eyd));
                    __m512d dz = _mm512_sub_pd(_mm512_loadu_pd(D->z + i), _mm512_set1_pd(ezd));
                    __m512d d = _mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(dx, dx), _mm512_mul_pd(dy, dy)), _mm512_mul_pd(dz, dz));
                    out |= amb & (unsigned)_mm512_cmp_pd_mask(_mm512_set1_pd(errd), d, _CMP_LT_OQ);
                }
                m &= out;
                fr[b] = (uint8_t)m;
                if (!m)
                    open &= ~(1ull << b);
            }
        }
    }
    int n = 0;
    while (open) {
        int b = __builtin_ctzll(open);
        open &= open - 1;
        n += popc8(fr[b]);
    }
    return n;
}
