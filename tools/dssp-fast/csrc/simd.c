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
 * Candidate gather over a contiguous range [s, e) of cell-sorted atoms:
 * keep atom j when 1e-4 < |a - b_j|^2 < (ra1 + rb1[j])^2, exactly upstream's
 * MAccumulator test. Emits loc = b - a, rr = rb1^2 (precomputed per atom)
 * and the squared distance. Returns the new output count.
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

#define BKT_CAP 64

/* Emit 4-bucket distance-ordered candidates (exact same set as linear gather,
 * ordered <2.5A, 2.5-3.5A, 3.5-4.5A, >=4.5A so buried atoms close early). */
static inline void bkt_flush(int n_in, int n0, int n1, int n2, int n3,
                             const double *x0, const double *y0, const double *z0, const double *r0, const double *d0,
                             const double *x1, const double *y1, const double *z1, const double *r1, const double *d1,
                             const double *x2, const double *y2, const double *z2, const double *r2, const double *d2,
                             double *ox, double *oy, double *oz, double *orr, double *od)
{
    int nf = n0 + n1 + n2;
    if (nf == 0)
        return;
    if (n3 > 0) {
        __builtin_memmove(ox + n_in + nf, ox + n_in, (size_t)n3 * sizeof(double));
        __builtin_memmove(oy + n_in + nf, oy + n_in, (size_t)n3 * sizeof(double));
        __builtin_memmove(oz + n_in + nf, oz + n_in, (size_t)n3 * sizeof(double));
        __builtin_memmove(orr + n_in + nf, orr + n_in, (size_t)n3 * sizeof(double));
        __builtin_memmove(od + n_in + nf, od + n_in, (size_t)n3 * sizeof(double));
    }
    if (n0 > 0) {
        __builtin_memcpy(ox + n_in, x0, (size_t)n0 * sizeof(double));
        __builtin_memcpy(oy + n_in, y0, (size_t)n0 * sizeof(double));
        __builtin_memcpy(oz + n_in, z0, (size_t)n0 * sizeof(double));
        __builtin_memcpy(orr + n_in, r0, (size_t)n0 * sizeof(double));
        __builtin_memcpy(od + n_in, d0, (size_t)n0 * sizeof(double));
    }
    if (n1 > 0) {
        __builtin_memcpy(ox + n_in + n0, x1, (size_t)n1 * sizeof(double));
        __builtin_memcpy(oy + n_in + n0, y1, (size_t)n1 * sizeof(double));
        __builtin_memcpy(oz + n_in + n0, z1, (size_t)n1 * sizeof(double));
        __builtin_memcpy(orr + n_in + n0, r1, (size_t)n1 * sizeof(double));
        __builtin_memcpy(od + n_in + n0, d1, (size_t)n1 * sizeof(double));
    }
    if (n2 > 0) {
        __builtin_memcpy(ox + n_in + n0 + n1, x2, (size_t)n2 * sizeof(double));
        __builtin_memcpy(oy + n_in + n0 + n1, y2, (size_t)n2 * sizeof(double));
        __builtin_memcpy(oz + n_in + n0 + n1, z2, (size_t)n2 * sizeof(double));
        __builtin_memcpy(orr + n_in + n0 + n1, r2, (size_t)n2 * sizeof(double));
        __builtin_memcpy(od + n_in + n0 + n1, d2, (size_t)n2 * sizeof(double));
    }
}

__attribute__((target("avx512f")))
int dssp_gather_avx512(double ax, double ay, double az, double ra1,
                       const double *xs, const double *ys, const double *zs, const double *rb1, const double *rrb,
                       int s, int e, double *ox, double *oy, double *oz, double *orr, double *od, int n)
{
    double x0[BKT_CAP], y0[BKT_CAP], z0[BKT_CAP], r0[BKT_CAP], d0[BKT_CAP];
    double x1[BKT_CAP], y1[BKT_CAP], z1[BKT_CAP], r1[BKT_CAP], d1[BKT_CAP];
    double x2[BKT_CAP], y2[BKT_CAP], z2[BKT_CAP], r2[BKT_CAP], d2[BKT_CAP];
    int n_in = n, n0 = 0, n1 = 0, n2 = 0, n3 = 0;

    __m512d vax = _mm512_set1_pd(ax), vay = _mm512_set1_pd(ay), vaz = _mm512_set1_pd(az);
    __m512d vra = _mm512_set1_pd(ra1), vmin = _mm512_set1_pd(0.0001);
    int j = s;
    for (; j + 8 <= e; j += 8) {
        __m512d bx = _mm512_loadu_pd(xs + j), by = _mm512_loadu_pd(ys + j), bz = _mm512_loadu_pd(zs + j);
        __m512d dx = _mm512_sub_pd(bx, vax), dy = _mm512_sub_pd(by, vay), dz = _mm512_sub_pd(bz, vaz);
        __m512d dist = _mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(dx, dx), _mm512_mul_pd(dy, dy)), _mm512_mul_pd(dz, dz));
        __m512d t = _mm512_add_pd(vra, _mm512_loadu_pd(rb1 + j));
        t = _mm512_mul_pd(t, t);
        __mmask8 m = _mm512_cmp_pd_mask(dist, t, _CMP_LT_OQ) & _mm512_cmp_pd_mask(dist, vmin, _CMP_GT_OQ);
        if (m) {
            double dxa[8], dya[8], dza[8], da[8], rra[8];
            _mm512_storeu_pd(dxa, dx);
            _mm512_storeu_pd(dya, dy);
            _mm512_storeu_pd(dza, dz);
            _mm512_storeu_pd(da, dist);
            _mm512_storeu_pd(rra, _mm512_loadu_pd(rrb + j));
            unsigned um = (unsigned)m;
            while (um) {
                int l = __builtin_ctz(um);
                um &= um - 1;
                double dval = da[l], rx = rra[l];
                if (dval < 6.25 && n0 < BKT_CAP) {
                    x0[n0] = dxa[l]; y0[n0] = dya[l]; z0[n0] = dza[l]; r0[n0] = rx; d0[n0] = dval; ++n0;
                } else if (dval < 12.25 && n1 < BKT_CAP) {
                    x1[n1] = dxa[l]; y1[n1] = dya[l]; z1[n1] = dza[l]; r1[n1] = rx; d1[n1] = dval; ++n1;
                } else if (dval < 20.25 && n2 < BKT_CAP) {
                    x2[n2] = dxa[l]; y2[n2] = dya[l]; z2[n2] = dza[l]; r2[n2] = rx; d2[n2] = dval; ++n2;
                } else {
                    int p = n_in + n3++;
                    ox[p] = dxa[l]; oy[p] = dya[l]; oz[p] = dza[l]; orr[p] = rx; od[p] = dval;
                }
            }
        }
    }
    if (j < e) {
        __mmask8 lm = (__mmask8)((1u << (e - j)) - 1);
        __m512d bx = _mm512_maskz_loadu_pd(lm, xs + j), by = _mm512_maskz_loadu_pd(lm, ys + j), bz = _mm512_maskz_loadu_pd(lm, zs + j);
        __m512d dx = _mm512_sub_pd(bx, vax), dy = _mm512_sub_pd(by, vay), dz = _mm512_sub_pd(bz, vaz);
        __m512d dist = _mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(dx, dx), _mm512_mul_pd(dy, dy)), _mm512_mul_pd(dz, dz));
        __m512d t = _mm512_add_pd(vra, _mm512_maskz_loadu_pd(lm, rb1 + j));
        t = _mm512_mul_pd(t, t);
        __mmask8 m = lm & _mm512_cmp_pd_mask(dist, t, _CMP_LT_OQ) & _mm512_cmp_pd_mask(dist, vmin, _CMP_GT_OQ);
        if (m) {
            double dxa[8], dya[8], dza[8], da[8], rra[8];
            _mm512_storeu_pd(dxa, dx);
            _mm512_storeu_pd(dya, dy);
            _mm512_storeu_pd(dza, dz);
            _mm512_storeu_pd(da, dist);
            _mm512_storeu_pd(rra, _mm512_maskz_loadu_pd(lm, rrb + j));
            unsigned um = (unsigned)m;
            while (um) {
                int l = __builtin_ctz(um);
                um &= um - 1;
                double dval = da[l], rx = rra[l];
                if (dval < 6.25 && n0 < BKT_CAP) {
                    x0[n0] = dxa[l]; y0[n0] = dya[l]; z0[n0] = dza[l]; r0[n0] = rx; d0[n0] = dval; ++n0;
                } else if (dval < 12.25 && n1 < BKT_CAP) {
                    x1[n1] = dxa[l]; y1[n1] = dya[l]; z1[n1] = dza[l]; r1[n1] = rx; d1[n1] = dval; ++n1;
                } else if (dval < 20.25 && n2 < BKT_CAP) {
                    x2[n2] = dxa[l]; y2[n2] = dya[l]; z2[n2] = dza[l]; r2[n2] = rx; d2[n2] = dval; ++n2;
                } else {
                    int p = n_in + n3++;
                    ox[p] = dxa[l]; oy[p] = dya[l]; oz[p] = dza[l]; orr[p] = rx; od[p] = dval;
                }
            }
        }
    }
    bkt_flush(n_in, n0, n1, n2, n3, x0, y0, z0, r0, d0, x1, y1, z1, r1, d1, x2, y2, z2, r2, d2, ox, oy, oz, orr, od);
    return n_in + n0 + n1 + n2 + n3;
}

__attribute__((target("avx2")))
int dssp_gather_avx2(double ax, double ay, double az, double ra1,
                     const double *xs, const double *ys, const double *zs, const double *rb1, const double *rrb,
                     int s, int e, double *ox, double *oy, double *oz, double *orr, double *od, int n)
{
    double x0[BKT_CAP], y0[BKT_CAP], z0[BKT_CAP], r0[BKT_CAP], d0[BKT_CAP];
    double x1[BKT_CAP], y1[BKT_CAP], z1[BKT_CAP], r1[BKT_CAP], d1[BKT_CAP];
    double x2[BKT_CAP], y2[BKT_CAP], z2[BKT_CAP], r2[BKT_CAP], d2[BKT_CAP];
    int n_in = n, n0 = 0, n1 = 0, n2 = 0, n3 = 0;

    __m256d vax = _mm256_set1_pd(ax), vay = _mm256_set1_pd(ay), vaz = _mm256_set1_pd(az);
    __m256d vra = _mm256_set1_pd(ra1), vmin = _mm256_set1_pd(0.0001);
    int j = s;
    for (; j + 4 <= e; j += 4) {
        __m256d bx = _mm256_loadu_pd(xs + j), by = _mm256_loadu_pd(ys + j), bz = _mm256_loadu_pd(zs + j);
        __m256d dx = _mm256_sub_pd(bx, vax), dy = _mm256_sub_pd(by, vay), dz = _mm256_sub_pd(bz, vaz);
        __m256d dist = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(dx, dx), _mm256_mul_pd(dy, dy)), _mm256_mul_pd(dz, dz));
        __m256d t = _mm256_add_pd(vra, _mm256_loadu_pd(rb1 + j));
        t = _mm256_mul_pd(t, t);
        int m = _mm256_movemask_pd(_mm256_and_pd(_mm256_cmp_pd(dist, t, _CMP_LT_OQ), _mm256_cmp_pd(dist, vmin, _CMP_GT_OQ)));
        if (m) {
            double dxa[4], dya[4], dza[4], da[4];
            _mm256_storeu_pd(dxa, dx);
            _mm256_storeu_pd(dya, dy);
            _mm256_storeu_pd(dza, dz);
            _mm256_storeu_pd(da, dist);
            while (m) {
                int l = __builtin_ctz(m);
                m &= m - 1;
                double dval = da[l], rx = rrb[j + l];
                if (dval < 6.25 && n0 < BKT_CAP) {
                    x0[n0] = dxa[l]; y0[n0] = dya[l]; z0[n0] = dza[l]; r0[n0] = rx; d0[n0] = dval; ++n0;
                } else if (dval < 12.25 && n1 < BKT_CAP) {
                    x1[n1] = dxa[l]; y1[n1] = dya[l]; z1[n1] = dza[l]; r1[n1] = rx; d1[n1] = dval; ++n1;
                } else if (dval < 20.25 && n2 < BKT_CAP) {
                    x2[n2] = dxa[l]; y2[n2] = dya[l]; z2[n2] = dza[l]; r2[n2] = rx; d2[n2] = dval; ++n2;
                } else {
                    int p = n_in + n3++;
                    ox[p] = dxa[l]; oy[p] = dya[l]; oz[p] = dza[l]; orr[p] = rx; od[p] = dval;
                }
            }
        }
    }
    for (; j < e; ++j) {
        double dx = xs[j] - ax, dy = ys[j] - ay, dz = zs[j] - az;
        double dval = dx * dx + dy * dy + dz * dz;
        double t = ra1 + rb1[j];
        t = t * t;
        if (dval < t && dval > 0.0001) {
            double rx = rrb[j];
            if (dval < 6.25 && n0 < BKT_CAP) {
                x0[n0] = dx; y0[n0] = dy; z0[n0] = dz; r0[n0] = rx; d0[n0] = dval; ++n0;
            } else if (dval < 12.25 && n1 < BKT_CAP) {
                x1[n1] = dx; y1[n1] = dy; z1[n1] = dz; r1[n1] = rx; d1[n1] = dval; ++n1;
            } else if (dval < 20.25 && n2 < BKT_CAP) {
                x2[n2] = dx; y2[n2] = dy; z2[n2] = dz; r2[n2] = rx; d2[n2] = dval; ++n2;
            } else {
                int p = n_in + n3++;
                ox[p] = dx; oy[p] = dy; oz[p] = dz; orr[p] = rx; od[p] = dval;
            }
        }
    }
    bkt_flush(n_in, n0, n1, n2, n3, x0, y0, z0, r0, d0, x1, y1, z1, r1, d1, x2, y2, z2, r2, d2, ox, oy, oz, orr, od);
    return n_in + n0 + n1 + n2 + n3;
}

/* ------------------------------------------------------------------------
 * Kernel v3: angular culling. Dots of an atom lie on a sphere of radius R
 * (unit directions v). Candidate k (centre loc, |loc|^2 = dk, radius^2 rr)
 * can contain the dot R*v only if v.u >= c0 = (R^2 + dk - rr) / (2 R L),
 * u = loc/L. A block whose unit centre direction is within beta of all its
 * dots can only be touched if angle(centre, u) <= acos(c0) + beta, i.e.
 * centre.u >= cos(acos(c0) + beta). That cheap test runs in float with a
 * 1e-4 margin (float error ~1e-6), so it only ever skips (candidate, block)
 * pairs that provably contain no dot; touched pairs use the exact double
 * predicate rr < (dx*dx + dy*dy) + dz*dz.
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
    for (int b = 0; b < D->nblk; ++b)
        n += popc8(fr[b]);
    return n;
}

/* Per-candidate cull data (float, 8-wide AVX2): outer threshold, unit
 * direction, inner threshold, evaluated lazily in batches of 8. */
__attribute__((target("avx2")))
static inline void cull_batch8f_avx2(const dssp_dots_t *D, const double *cx, const double *cy, const double *cz,
                                     const double *rr, const double *cd, int k, int m,
                                     float *thr, float *fx, float *fy, float *fz, float *tin)
{
    __m256 R2 = _mm256_set1_ps((float)(D->R * D->R));
    __m256 twoR = _mm256_set1_ps((float)(2.0 * D->R));
    __m256 cosb = _mm256_set1_ps((float)D->cosb);
    __m256 sinb = _mm256_set1_ps((float)D->sinb);
    __m256 ncosb = _mm256_set1_ps((float)(-D->cosb));
    __m256 one = _mm256_set1_ps(1.0f);
    __m256 zero = _mm256_setzero_ps();
    __m256 marg = _mm256_set1_ps(1e-3f);
    __m256 eps_s = _mm256_set1_ps(2e-4f);
    __m256 all = _mm256_set1_ps(-2.0f);
    __m256 three = _mm256_set1_ps(3.0f);
    __m256 lmin = _mm256_set1_ps(0.25f);

    __m256 d, r, x, y, z;
    if (m >= 8) {
        d = _mm256_set_m128(_mm256_cvtpd_ps(_mm256_loadu_pd(cd + k + 4)), _mm256_cvtpd_ps(_mm256_loadu_pd(cd + k)));
        r = _mm256_set_m128(_mm256_cvtpd_ps(_mm256_loadu_pd(rr + k + 4)), _mm256_cvtpd_ps(_mm256_loadu_pd(rr + k)));
        x = _mm256_set_m128(_mm256_cvtpd_ps(_mm256_loadu_pd(cx + k + 4)), _mm256_cvtpd_ps(_mm256_loadu_pd(cx + k)));
        y = _mm256_set_m128(_mm256_cvtpd_ps(_mm256_loadu_pd(cy + k + 4)), _mm256_cvtpd_ps(_mm256_loadu_pd(cy + k)));
        z = _mm256_set_m128(_mm256_cvtpd_ps(_mm256_loadu_pd(cz + k + 4)), _mm256_cvtpd_ps(_mm256_loadu_pd(cz + k)));
    } else {
        float db[8] = {1, 1, 1, 1, 1, 1, 1, 1}, rb[8] = {0}, xb[8] = {0}, yb[8] = {0}, zb[8] = {0};
        for (int l = 0; l < m; ++l) {
            db[l] = (float)cd[k + l];
            rb[l] = (float)rr[k + l];
            xb[l] = (float)cx[k + l];
            yb[l] = (float)cy[k + l];
            zb[l] = (float)cz[k + l];
        }
        d = _mm256_loadu_ps(db);
        r = _mm256_loadu_ps(rb);
        x = _mm256_loadu_ps(xb);
        y = _mm256_loadu_ps(yb);
        z = _mm256_loadu_ps(zb);
    }
    __m256 L = _mm256_sqrt_ps(d);
    __m256 lbad = _mm256_cmp_ps(L, lmin, _CMP_LE_OQ);
    __m256 c0 = _mm256_div_ps(_mm256_sub_ps(_mm256_add_ps(R2, d), r), _mm256_mul_ps(twoR, L));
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

/* exact double predicate for the 8 dots of block starting at i: bit set
 * where the dot is outside candidate k (rr < (dx*dx + dy*dy) + dz*dz) */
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

/* AVX2 version of the culled kernel (lazy 8-wide float cull batches,
 * conservative angular bounds, exact double fallback for ambiguous lanes). */
__attribute__((target("avx2")))
int dssp_count_free3_avx2(const dssp_dots_t *D, const double *cx, const double *cy, const double *cz,
                          const double *rr, const double *cd, int nc)
{
    uint8_t fr[64];
    uint64_t open = 0;
    for (int b = 0; b < D->nblk; ++b) {
        fr[b] = D->live[b];
        if (D->live[b])
            open |= 1ull << b;
    }
    int nb8 = (D->nblk + 7) & ~7;
    for (int k0 = 0; k0 < nc && open; k0 += 8) {
        int m_batch = nc - k0 < 8 ? nc - k0 : 8;
        float thr[8], fx[8], fy[8], fz[8], tin[8];
        cull_batch8f_avx2(D, cx, cy, cz, rr, cd, k0, m_batch, thr, fx, fy, fz, tin);
        for (int l = 0; l < m_batch && open; ++l) {
            int k = k0 + l;
            uint64_t tm;
            if (thr[l] > -1.5f) {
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
                inner &= open;
                while (inner) {
                    int b = __builtin_ctzll(inner);
                    inner &= inner - 1;
                    fr[b] = 0;
                    open &= ~(1ull << b);
                }
                tm &= open;
            } else {
                tm = open;
            }
            if (!tm)
                continue;
            /* float pre-test: |d_float - d| < 1e-4 here (coordinates < 10 A),
             * so lanes outside rr -+ 1e-3 are decided; the rest use doubles */
            __m256 kxf = _mm256_set1_ps((float)cx[k]), kyf = _mm256_set1_ps((float)cy[k]), kzf = _mm256_set1_ps((float)cz[k]);
            __m256 hi = _mm256_set1_ps((float)rr[k] + 1e-3f), lo = _mm256_set1_ps((float)rr[k] - 1e-3f);
            while (tm) {
                int b = __builtin_ctzll(tm);
                tm &= tm - 1;
                int i = b * 8;
                __m256 ex = _mm256_sub_ps(_mm256_loadu_ps(D->xf + i), kxf);
                __m256 ey = _mm256_sub_ps(_mm256_loadu_ps(D->yf + i), kyf);
                __m256 ez = _mm256_sub_ps(_mm256_loadu_ps(D->zf + i), kzf);
                __m256 df = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(ex, ex), _mm256_mul_ps(ey, ey)), _mm256_mul_ps(ez, ez));
                unsigned out = (unsigned)_mm256_movemask_ps(_mm256_cmp_ps(df, hi, _CMP_GT_OQ));
                unsigned in = (unsigned)_mm256_movemask_ps(_mm256_cmp_ps(df, lo, _CMP_LT_OQ));
                unsigned m = fr[b];
                unsigned amb = m & ~(out | in);
                if (amb)
                    out |= amb & exact8_avx2(D, i, cx[k], cy[k], cz[k], rr[k]);
                m &= out;
                fr[b] = (uint8_t)m;
                if (!m)
                    open &= ~(1ull << b);
            }
        }
    }
    int n = 0;
    for (int b = 0; b < D->nblk; ++b)
        n += popc8(fr[b]);
    return n;
}

__attribute__((target("avx512f")))
static inline void cull_batch8_avx512(const dssp_dots_t *D, const double *cx, const double *cy, const double *cz,
                                      const double *rr, const double *cd, int k, int m,
                                      float *thr, float *fx, float *fy, float *fz, float *tin)
{
    __m512d R2 = _mm512_set1_pd(D->R * D->R), twoR = _mm512_set1_pd(2.0 * D->R);
    __m512d cosb = _mm512_set1_pd(D->cosb), sinb = _mm512_set1_pd(D->sinb), ncosb = _mm512_set1_pd(-D->cosb);
    __m512d one = _mm512_set1_pd(1.0), marg = _mm512_set1_pd(1e-4), all = _mm512_set1_pd(-2.0);
    __mmask8 lm = m >= 8 ? 0xFF : (__mmask8)((1u << m) - 1);
    __m512d d = _mm512_mask_loadu_pd(one, lm, cd + k);
    __m512d r = _mm512_maskz_loadu_pd(lm, rr + k);
    __m512d L = _mm512_sqrt_pd(d);
    __m512d c0 = _mm512_div_pd(_mm512_sub_pd(_mm512_add_pd(R2, d), r), _mm512_mul_pd(twoR, L));
    __mmask8 cover = _mm512_cmp_pd_mask(c0, ncosb, _CMP_NGT_UQ);
    c0 = _mm512_min_pd(c0, one);
    __m512d s0 = _mm512_sqrt_pd(_mm512_max_pd(_mm512_sub_pd(one, _mm512_mul_pd(c0, c0)), _mm512_setzero_pd()));
    __m512d t = _mm512_sub_pd(_mm512_sub_pd(_mm512_mul_pd(c0, cosb), _mm512_mul_pd(s0, sinb)), marg);
    t = _mm512_mask_blend_pd(cover, t, all);
    _mm256_storeu_ps(thr, _mm512_cvtpd_ps(t));
    /* inner threshold: every dot of a block whose centre satisfies
     * centre.u >= cos(alpha - beta) + 1e-4 is strictly inside the cap
     * (alpha = acos(c0) >= beta required, else no inner test: 3.0) */
    __m512d ti = _mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(c0, cosb), _mm512_mul_pd(s0, sinb)), marg);
    __mmask8 ok = _mm512_cmp_pd_mask(c0, cosb, _CMP_LT_OQ);
    ti = _mm512_mask_blend_pd(ok, _mm512_set1_pd(3.0), ti);
    _mm256_storeu_ps(tin, _mm512_cvtpd_ps(ti));
    __m512d inv = _mm512_div_pd(one, L);
    _mm256_storeu_ps(fx, _mm512_cvtpd_ps(_mm512_mul_pd(_mm512_maskz_loadu_pd(lm, cx + k), inv)));
    _mm256_storeu_ps(fy, _mm512_cvtpd_ps(_mm512_mul_pd(_mm512_maskz_loadu_pd(lm, cy + k), inv)));
    _mm256_storeu_ps(fz, _mm512_cvtpd_ps(_mm512_mul_pd(_mm512_maskz_loadu_pd(lm, cz + k), inv)));
}

__attribute__((target("avx512f,avx2")))
int dssp_count_free3_avx512(const dssp_dots_t *D, const double *cx, const double *cy, const double *cz,
                            const double *rr, const double *cd, int nc)
{
    uint8_t fr[64];
    uint64_t open = 0;
    for (int b = 0; b < D->nblk; ++b) {
        fr[b] = D->live[b];
        if (D->live[b])
            open |= 1ull << b;
    }
    int nb16 = (D->nblk + 15) & ~15;
    for (int k0 = 0; k0 < nc && open; k0 += 8) {
        int m_batch = nc - k0 < 8 ? nc - k0 : 8;
        float thr[8], fx[8], fy[8], fz[8], tin[8];
        cull_batch8_avx512(D, cx, cy, cz, rr, cd, k0, m_batch, thr, fx, fy, fz, tin);
        for (int l = 0; l < m_batch && open; ++l) {
            int k = k0 + l;
            uint64_t tm;
            if (thr[l] > -1.5f) {
                __m512 ux = _mm512_set1_ps(fx[l]), uy = _mm512_set1_ps(fy[l]), uz = _mm512_set1_ps(fz[l]), tf = _mm512_set1_ps(thr[l]);
                __m512 ti = _mm512_set1_ps(tin[l]);
                uint64_t inner = 0;
                tm = 0;
                for (int j = 0; j < nb16; j += 16) {
                    __m512 dp = _mm512_add_ps(_mm512_add_ps(_mm512_mul_ps(ux, _mm512_loadu_ps(D->ux + j)),
                                                            _mm512_mul_ps(uy, _mm512_loadu_ps(D->uy + j))),
                                              _mm512_mul_ps(uz, _mm512_loadu_ps(D->uz + j)));
                    tm |= (uint64_t)_mm512_cmp_ps_mask(dp, tf, _CMP_GE_OQ) << j;
                    inner |= (uint64_t)_mm512_cmp_ps_mask(dp, ti, _CMP_GE_OQ) << j;
                }
                inner &= open;
                while (inner) {
                    int b = __builtin_ctzll(inner);
                    inner &= inner - 1;
                    fr[b] = 0;
                    open &= ~(1ull << b);
                }
                tm &= open;
            } else {
                tm = open;
            }
            if (!tm)
                continue;
            /* float pre-test as in the AVX2 kernel; undecided lanes use doubles */
            __m256 kxf = _mm256_set1_ps((float)cx[k]), kyf = _mm256_set1_ps((float)cy[k]), kzf = _mm256_set1_ps((float)cz[k]);
            __m256 hi = _mm256_set1_ps((float)rr[k] + 1e-3f), lo = _mm256_set1_ps((float)rr[k] - 1e-3f);
            while (tm) {
                int b = __builtin_ctzll(tm);
                tm &= tm - 1;
                int i = b * 8;
                __m256 ex = _mm256_sub_ps(_mm256_loadu_ps(D->xf + i), kxf);
                __m256 ey = _mm256_sub_ps(_mm256_loadu_ps(D->yf + i), kyf);
                __m256 ez = _mm256_sub_ps(_mm256_loadu_ps(D->zf + i), kzf);
                __m256 df = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(ex, ex), _mm256_mul_ps(ey, ey)), _mm256_mul_ps(ez, ez));
                unsigned out = (unsigned)_mm256_movemask_ps(_mm256_cmp_ps(df, hi, _CMP_GT_OQ));
                unsigned in = (unsigned)_mm256_movemask_ps(_mm256_cmp_ps(df, lo, _CMP_LT_OQ));
                unsigned m = fr[b];
                unsigned amb = m & ~(out | in);
                if (amb) {
                    __m512d dx = _mm512_sub_pd(_mm512_loadu_pd(D->x + i), _mm512_set1_pd(cx[k]));
                    __m512d dy = _mm512_sub_pd(_mm512_loadu_pd(D->y + i), _mm512_set1_pd(cy[k]));
                    __m512d dz = _mm512_sub_pd(_mm512_loadu_pd(D->z + i), _mm512_set1_pd(cz[k]));
                    __m512d d = _mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(dx, dx), _mm512_mul_pd(dy, dy)), _mm512_mul_pd(dz, dz));
                    out |= amb & (unsigned)_mm512_cmp_pd_mask(_mm512_set1_pd(rr[k]), d, _CMP_LT_OQ);
                }
                m &= out;
                fr[b] = (uint8_t)m;
                if (!m)
                    open &= ~(1ull << b);
            }
        }
    }
    int n = 0;
    for (int b = 0; b < D->nblk; ++b)
        n += popc8(fr[b]);
    return n;
}
