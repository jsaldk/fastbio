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

__attribute__((target("avx512f")))
int dssp_gather_avx512(double ax, double ay, double az, double ra1,
                       const double *xs, const double *ys, const double *zs, const double *rb1, const double *rrb,
                       int s, int e, double *ox, double *oy, double *oz, double *orr, double *od, int n)
{
    __m512d vax = _mm512_set1_pd(ax), vay = _mm512_set1_pd(ay), vaz = _mm512_set1_pd(az);
    __m512d vra = _mm512_set1_pd(ra1), vmin = _mm512_set1_pd(0.0001);
    int j = s;
    for (; j + 8 <= e; j += 8) {
        __m512d bx = _mm512_loadu_pd(xs + j), by = _mm512_loadu_pd(ys + j), bz = _mm512_loadu_pd(zs + j);
        __m512d dx = _mm512_sub_pd(vax, bx), dy = _mm512_sub_pd(vay, by), dz = _mm512_sub_pd(vaz, bz);
        __m512d dist = _mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(dx, dx), _mm512_mul_pd(dy, dy)), _mm512_mul_pd(dz, dz));
        __m512d t = _mm512_add_pd(vra, _mm512_loadu_pd(rb1 + j));
        t = _mm512_mul_pd(t, t);
        __mmask8 m = _mm512_cmp_pd_mask(dist, t, _CMP_LT_OQ) & _mm512_cmp_pd_mask(dist, vmin, _CMP_GT_OQ);
        if (m) {
            _mm512_storeu_pd(ox + n, _mm512_maskz_compress_pd(m, _mm512_sub_pd(bx, vax)));
            _mm512_storeu_pd(oy + n, _mm512_maskz_compress_pd(m, _mm512_sub_pd(by, vay)));
            _mm512_storeu_pd(oz + n, _mm512_maskz_compress_pd(m, _mm512_sub_pd(bz, vaz)));
            _mm512_storeu_pd(orr + n, _mm512_maskz_compress_pd(m, _mm512_loadu_pd(rrb + j)));
            _mm512_storeu_pd(od + n, _mm512_maskz_compress_pd(m, dist));
            n += __builtin_popcount((unsigned)m);
        }
    }
    if (j < e) {
        __mmask8 lm = (__mmask8)((1u << (e - j)) - 1);
        __m512d bx = _mm512_maskz_loadu_pd(lm, xs + j), by = _mm512_maskz_loadu_pd(lm, ys + j), bz = _mm512_maskz_loadu_pd(lm, zs + j);
        __m512d dx = _mm512_sub_pd(vax, bx), dy = _mm512_sub_pd(vay, by), dz = _mm512_sub_pd(vaz, bz);
        __m512d dist = _mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(dx, dx), _mm512_mul_pd(dy, dy)), _mm512_mul_pd(dz, dz));
        __m512d t = _mm512_add_pd(vra, _mm512_maskz_loadu_pd(lm, rb1 + j));
        t = _mm512_mul_pd(t, t);
        __mmask8 m = lm & _mm512_cmp_pd_mask(dist, t, _CMP_LT_OQ) & _mm512_cmp_pd_mask(dist, vmin, _CMP_GT_OQ);
        if (m) {
            _mm512_storeu_pd(ox + n, _mm512_maskz_compress_pd(m, _mm512_sub_pd(bx, vax)));
            _mm512_storeu_pd(oy + n, _mm512_maskz_compress_pd(m, _mm512_sub_pd(by, vay)));
            _mm512_storeu_pd(oz + n, _mm512_maskz_compress_pd(m, _mm512_sub_pd(bz, vaz)));
            _mm512_storeu_pd(orr + n, _mm512_maskz_compress_pd(m, _mm512_maskz_loadu_pd(lm, rrb + j)));
            _mm512_storeu_pd(od + n, _mm512_maskz_compress_pd(m, dist));
            n += __builtin_popcount((unsigned)m);
        }
    }
    return n;
}

__attribute__((target("avx2")))
int dssp_gather_avx2(double ax, double ay, double az, double ra1,
                     const double *xs, const double *ys, const double *zs, const double *rb1, const double *rrb,
                     int s, int e, double *ox, double *oy, double *oz, double *orr, double *od, int n)
{
    __m256d vax = _mm256_set1_pd(ax), vay = _mm256_set1_pd(ay), vaz = _mm256_set1_pd(az);
    __m256d vra = _mm256_set1_pd(ra1), vmin = _mm256_set1_pd(0.0001);
    int j = s;
    for (; j + 4 <= e; j += 4) {
        __m256d bx = _mm256_loadu_pd(xs + j), by = _mm256_loadu_pd(ys + j), bz = _mm256_loadu_pd(zs + j);
        __m256d dx = _mm256_sub_pd(vax, bx), dy = _mm256_sub_pd(vay, by), dz = _mm256_sub_pd(vaz, bz);
        __m256d dist = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(dx, dx), _mm256_mul_pd(dy, dy)), _mm256_mul_pd(dz, dz));
        __m256d t = _mm256_add_pd(vra, _mm256_loadu_pd(rb1 + j));
        t = _mm256_mul_pd(t, t);
        int m = _mm256_movemask_pd(_mm256_and_pd(_mm256_cmp_pd(dist, t, _CMP_LT_OQ), _mm256_cmp_pd(dist, vmin, _CMP_GT_OQ)));
        while (m) {
            int l = __builtin_ctz(m);
            m &= m - 1;
            int jj = j + l;
            ox[n] = xs[jj] - ax;
            oy[n] = ys[jj] - ay;
            oz[n] = zs[jj] - az;
            orr[n] = rrb[jj];
            od[n] = ((double *)&dist)[l];
            ++n;
        }
    }
    return dssp_gather_scalar(ax, ay, az, ra1, xs, ys, zs, rb1, rrb, j, e, ox, oy, oz, orr, od, n);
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

#define CULL_MAX 512

/* Per-candidate cull data (float): outer threshold, unit direction, inner
 * threshold; see cull_pass_avx512 for the derivation. */
__attribute__((target("avx2")))
static void cull_pass_avx2(const dssp_dots_t *D, const double *cx, const double *cy, const double *cz, const double *rr,
                           const double *cd, int nc, float *thr, float *fx, float *fy, float *fz, float *tin)
{
    __m256d R2 = _mm256_set1_pd(D->R * D->R), twoR = _mm256_set1_pd(2.0 * D->R);
    __m256d cosb = _mm256_set1_pd(D->cosb), sinb = _mm256_set1_pd(D->sinb), ncosb = _mm256_set1_pd(-D->cosb);
    __m256d one = _mm256_set1_pd(1.0), marg = _mm256_set1_pd(1e-4), all = _mm256_set1_pd(-2.0), three = _mm256_set1_pd(3.0);
    for (int k = 0; k < nc; k += 4) {
        double db[4] = {1.0, 1.0, 1.0, 1.0}, rb[4] = {0, 0, 0, 0}, xb[4] = {0, 0, 0, 0}, yb[4] = {0, 0, 0, 0}, zb[4] = {0, 0, 0, 0};
        int m = nc - k < 4 ? nc - k : 4;
        for (int l = 0; l < m; ++l) {
            db[l] = cd[k + l];
            rb[l] = rr[k + l];
            xb[l] = cx[k + l];
            yb[l] = cy[k + l];
            zb[l] = cz[k + l];
        }
        __m256d d = _mm256_loadu_pd(db), r = _mm256_loadu_pd(rb);
        __m256d L = _mm256_sqrt_pd(d);
        __m256d c0 = _mm256_div_pd(_mm256_sub_pd(_mm256_add_pd(R2, d), r), _mm256_mul_pd(twoR, L));
        __m256d cover = _mm256_cmp_pd(c0, ncosb, _CMP_NGT_UQ);
        c0 = _mm256_min_pd(c0, one);
        __m256d s0 = _mm256_sqrt_pd(_mm256_max_pd(_mm256_sub_pd(one, _mm256_mul_pd(c0, c0)), _mm256_setzero_pd()));
        __m256d t = _mm256_sub_pd(_mm256_sub_pd(_mm256_mul_pd(c0, cosb), _mm256_mul_pd(s0, sinb)), marg);
        t = _mm256_blendv_pd(t, all, cover);
        _mm_storeu_ps(thr + k, _mm256_cvtpd_ps(t));
        __m256d ti = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(c0, cosb), _mm256_mul_pd(s0, sinb)), marg);
        __m256d ok = _mm256_cmp_pd(c0, cosb, _CMP_LT_OQ);
        ti = _mm256_blendv_pd(three, ti, ok);
        _mm_storeu_ps(tin + k, _mm256_cvtpd_ps(ti));
        __m256d inv = _mm256_div_pd(one, L);
        _mm_storeu_ps(fx + k, _mm256_cvtpd_ps(_mm256_mul_pd(_mm256_loadu_pd(xb), inv)));
        _mm_storeu_ps(fy + k, _mm256_cvtpd_ps(_mm256_mul_pd(_mm256_loadu_pd(yb), inv)));
        _mm_storeu_ps(fz + k, _mm256_cvtpd_ps(_mm256_mul_pd(_mm256_loadu_pd(zb), inv)));
    }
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

/* AVX2 version of the culled kernel (same culling as the AVX-512 kernel;
 * the culls are conservative, so every kernel returns the same count). */
__attribute__((target("avx2")))
int dssp_count_free3_avx2(const dssp_dots_t *D, const double *cx, const double *cy, const double *cz,
                          const double *rr, const double *cd, int nc)
{
    if (nc > CULL_MAX)
        return dssp_count_free3_scalar(D, cx, cy, cz, rr, cd, nc);
    float thr[CULL_MAX + 8], fx[CULL_MAX + 8], fy[CULL_MAX + 8], fz[CULL_MAX + 8], tin[CULL_MAX + 8];
    cull_pass_avx2(D, cx, cy, cz, rr, cd, nc, thr, fx, fy, fz, tin);
    uint8_t fr[64];
    uint64_t open = 0;
    for (int b = 0; b < D->nblk; ++b) {
        fr[b] = D->live[b];
        if (D->live[b])
            open |= 1ull << b;
    }
    int nb8 = (D->nblk + 7) & ~7;
    for (int k = 0; k < nc && open; ++k) {
        uint64_t tm;
        if (thr[k] > -1.5f) {
            __m256 ux = _mm256_set1_ps(fx[k]), uy = _mm256_set1_ps(fy[k]), uz = _mm256_set1_ps(fz[k]);
            __m256 tf = _mm256_set1_ps(thr[k]), ti = _mm256_set1_ps(tin[k]);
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
    int n = 0;
    for (int b = 0; b < D->nblk; ++b)
        n += popc8(fr[b]);
    return n;
}

__attribute__((target("avx512f")))
static void cull_pass_avx512(const dssp_dots_t *D, const double *cx, const double *cy, const double *cz,
                             const double *rr, const double *cd, int nc, float *thr, float *fx, float *fy, float *fz,
                             float *tin)
{
    __m512d R = _mm512_set1_pd(D->R), R2 = _mm512_set1_pd(D->R * D->R), twoR = _mm512_set1_pd(2.0 * D->R);
    __m512d cosb = _mm512_set1_pd(D->cosb), sinb = _mm512_set1_pd(D->sinb), ncosb = _mm512_set1_pd(-D->cosb);
    __m512d one = _mm512_set1_pd(1.0), marg = _mm512_set1_pd(1e-4), all = _mm512_set1_pd(-2.0);
    (void)R;
    for (int k = 0; k < nc; k += 8) {
        __mmask8 lm = nc - k >= 8 ? 0xFF : (__mmask8)((1u << (nc - k)) - 1);
        __m512d d = _mm512_mask_loadu_pd(one, lm, cd + k);
        __m512d r = _mm512_maskz_loadu_pd(lm, rr + k);
        __m512d L = _mm512_sqrt_pd(d);
        __m512d c0 = _mm512_div_pd(_mm512_sub_pd(_mm512_add_pd(R2, d), r), _mm512_mul_pd(twoR, L));
        __mmask8 cover = _mm512_cmp_pd_mask(c0, ncosb, _CMP_NGT_UQ);
        c0 = _mm512_min_pd(c0, one);
        __m512d s0 = _mm512_sqrt_pd(_mm512_max_pd(_mm512_sub_pd(one, _mm512_mul_pd(c0, c0)), _mm512_setzero_pd()));
        __m512d t = _mm512_sub_pd(_mm512_sub_pd(_mm512_mul_pd(c0, cosb), _mm512_mul_pd(s0, sinb)), marg);
        t = _mm512_mask_blend_pd(cover, t, all);
        _mm256_storeu_ps(thr + k, _mm512_cvtpd_ps(t));
        /* inner threshold: every dot of a block whose centre satisfies
         * centre.u >= cos(alpha - beta) + 1e-4 is strictly inside the cap
         * (alpha = acos(c0) >= beta required, else no inner test: 3.0) */
        __m512d ti = _mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(c0, cosb), _mm512_mul_pd(s0, sinb)), marg);
        __mmask8 ok = _mm512_cmp_pd_mask(c0, cosb, _CMP_LT_OQ);
        ti = _mm512_mask_blend_pd(ok, _mm512_set1_pd(3.0), ti);
        _mm256_storeu_ps(tin + k, _mm512_cvtpd_ps(ti));
        __m512d inv = _mm512_div_pd(one, L);
        _mm256_storeu_ps(fx + k, _mm512_cvtpd_ps(_mm512_mul_pd(_mm512_maskz_loadu_pd(lm, cx + k), inv)));
        _mm256_storeu_ps(fy + k, _mm512_cvtpd_ps(_mm512_mul_pd(_mm512_maskz_loadu_pd(lm, cy + k), inv)));
        _mm256_storeu_ps(fz + k, _mm512_cvtpd_ps(_mm512_mul_pd(_mm512_maskz_loadu_pd(lm, cz + k), inv)));
    }
}

__attribute__((target("avx512f,avx2")))
int dssp_count_free3_avx512(const dssp_dots_t *D, const double *cx, const double *cy, const double *cz,
                            const double *rr, const double *cd, int nc)
{
    if (nc > CULL_MAX)
        return dssp_count_free3_scalar(D, cx, cy, cz, rr, cd, nc);
    float thr[CULL_MAX + 8], fx[CULL_MAX + 8], fy[CULL_MAX + 8], fz[CULL_MAX + 8], tin[CULL_MAX + 8];
    cull_pass_avx512(D, cx, cy, cz, rr, cd, nc, thr, fx, fy, fz, tin);
    uint8_t fr[64];
    uint64_t open = 0;
    for (int b = 0; b < D->nblk; ++b) {
        fr[b] = D->live[b];
        if (D->live[b])
            open |= 1ull << b;
    }
    int nb16 = (D->nblk + 15) & ~15;
    for (int k = 0; k < nc && open; ++k) {
        uint64_t tm;
        if (thr[k] > -1.5f) {
            __m512 ux = _mm512_set1_ps(fx[k]), uy = _mm512_set1_ps(fy[k]), uz = _mm512_set1_ps(fz[k]), tf = _mm512_set1_ps(thr[k]);
            __m512 ti = _mm512_set1_ps(tin[k]);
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
    int n = 0;
    for (int b = 0; b < D->nblk; ++b)
        n += popc8(fr[b]);
    return n;
}
