/* Reference-exact transcendental functions for the Kabsch eigen-solver.
 *
 * The reference build's atan2 is correctly rounded, and its sin/cos come from
 * the x87 fsincos instruction (extended result stored to double).  Current
 * libms are merely faithful, which perturbs the rotation by an ulp now and
 * then.  atan2 is evaluated here in double-double (~2^-100) and rounded once;
 * sin/cos use fsincos itself on x86-64 hosts and an emulation elsewhere.
 * Plain IEEE double arithmetic only: compile without FMA contraction.
 * Shared by the CPU and CUDA back ends. */
#ifndef TMF_CRMATH_H
#define TMF_CRMATH_H

#include <string.h>

#ifndef TMF_DEV
#define TMF_DEV static inline
#endif
#ifndef TMF_CONST
#define TMF_CONST static const
#endif
#ifndef TMF_LIBM_ATAN2
#include <math.h>
#define TMF_LIBM_ATAN2 atan2
#define TMF_RINT rint
#endif

typedef struct { double hi, lo; } tmf_dd;

TMF_DEV tmf_dd tmf_dd_quick(double a, double b)
{
    tmf_dd r; r.hi = a + b; r.lo = b - (r.hi - a); return r;
}
TMF_DEV tmf_dd tmf_dd_two_sum(double a, double b)
{
    tmf_dd r; double bb;
    r.hi = a + b; bb = r.hi - a;
    r.lo = (a - (r.hi - bb)) + (b - bb);
    return r;
}
/* exact product by Dekker splitting (no FMA dependence; |a|,|b| < 2^996) */
TMF_DEV tmf_dd tmf_dd_two_prod(double a, double b)
{
    const double split = 134217729.0; /* 2^27 + 1 */
    double t, ah, al, bh, bl;
    tmf_dd r;
    t = split * a; ah = t - (t - a); al = a - ah;
    t = split * b; bh = t - (t - b); bl = b - bh;
    r.hi = a * b;
    r.lo = ((ah * bh - r.hi) + ah * bl + al * bh) + al * bl;
    return r;
}
TMF_DEV tmf_dd tmf_dd_add(tmf_dd a, tmf_dd b)
{
    tmf_dd s = tmf_dd_two_sum(a.hi, b.hi), t = tmf_dd_two_sum(a.lo, b.lo);
    s.lo += t.hi; s = tmf_dd_quick(s.hi, s.lo);
    s.lo += t.lo; return tmf_dd_quick(s.hi, s.lo);
}
TMF_DEV tmf_dd tmf_dd_mul(tmf_dd a, tmf_dd b)
{
    tmf_dd p = tmf_dd_two_prod(a.hi, b.hi);
    p.lo += a.hi * b.lo + a.lo * b.hi;
    return tmf_dd_quick(p.hi, p.lo);
}
TMF_DEV tmf_dd tmf_dd_mul_d(tmf_dd a, double b)
{
    tmf_dd p = tmf_dd_two_prod(a.hi, b);
    p.lo += a.lo * b;
    return tmf_dd_quick(p.hi, p.lo);
}
TMF_DEV tmf_dd tmf_dd_neg(tmf_dd a) { a.hi = -a.hi; a.lo = -a.lo; return a; }

/* 1/n! as double-double, n = 0..51 */
TMF_CONST tmf_dd tmf_inv_fact[52] = {
    {1.0, 0.0},
    {1.0, 0.0},
    {0.5, 0.0},
    {0.16666666666666666, 9.25185853854297e-18},
    {0.041666666666666664, 2.3129646346357427e-18},
    {0.008333333333333333, 1.1564823173178714e-19},
    {0.001388888888888889, -5.300543954373577e-20},
    {0.0001984126984126984, 1.7209558293420705e-22},
    {2.48015873015873e-05, 2.1511947866775882e-23},
    {2.7557319223985893e-06, -1.858393274046472e-22},
    {2.755731922398589e-07, 2.3767714622250297e-23},
    {2.505210838544172e-08, -1.448814070935912e-24},
    {2.08767569878681e-09, -1.20734505911326e-25},
    {1.6059043836821613e-10, 1.2585294588752098e-26},
    {1.1470745597729725e-11, 2.0655512752830745e-28},
    {7.647163731819816e-13, 7.03872877733453e-30},
    {4.779477332387385e-14, 4.399205485834081e-31},
    {2.8114572543455206e-15, 1.6508842730861433e-31},
    {1.5619206968586225e-16, 1.1910679660273754e-32},
    {8.22063524662433e-18, 2.2141894119604265e-34},
    {4.110317623312165e-19, 1.4412973378659527e-36},
    {1.9572941063391263e-20, -1.3643503830087908e-36},
    {8.896791392450574e-22, -7.911402614872376e-38},
    {3.868170170630684e-23, -8.843177655482344e-40},
    {1.6117375710961184e-24, -3.6846573564509766e-41},
    {6.446950284384474e-26, -1.9330404233703465e-42},
    {2.4795962632247976e-27, -1.2953730964765229e-43},
    {9.183689863795546e-29, 1.4303150396787322e-45},
    {3.279889237069838e-30, 1.5117542744029879e-46},
    {1.1309962886447716e-31, 1.0498015412959506e-47},
    {3.7699876288159054e-33, 2.5870347832750324e-49},
    {1.216125041553518e-34, 5.586290567888806e-51},
    {3.8003907548547434e-36, 1.7457158024652518e-52},
    {1.151633562077195e-37, -6.09957445788454e-54},
    {3.387157535521162e-39, 5.09056148151085e-56},
    {9.67759295863189e-41, 3.202295548645562e-57},
    {2.6882202662866363e-42, 5.355061165943334e-59},
    {7.265460179153071e-44, -4.364097149354446e-61},
    {1.911963205040282e-45, -2.7860822176883126e-62},
    {4.902469756513544e-47, -1.213019100517928e-63},
    {1.2256174391283858e-48, 6.033927348315605e-68},
    {2.9893108271424046e-50, -1.0407247703033156e-66},
    {7.117406731291439e-52, 3.1742075384205573e-68},
    {1.6552108677421951e-53, 4.147105190494824e-70},
    {3.7618428812322616e-55, 2.2597135911236184e-71},
    {8.359650847182804e-57, -5.0402798850883064e-73},
    {1.817315401561479e-58, 1.365069339879366e-74},
    {3.866628513960594e-60, -1.564355005786389e-76},
    {8.055476070751236e-62, 8.255818478070949e-78},
    {1.643974708316579e-63, -4.080880981844294e-80},
    {3.287949416633158e-65, 5.332251403646481e-82},
    {6.446959640457172e-67, 2.8542499223476843e-83},
};

/* sin and cos of a double |x| <= 3.2 in double-double by Taylor series. */
TMF_DEV void tmf_dd_sincos(double x, tmf_dd *s_out, tmf_dd *c_out)
{
    tmf_dd x2 = tmf_dd_two_prod(x, x), s = tmf_inv_fact[49], c = tmf_inv_fact[50];
    int k;
    for (k = 47; k >= 1; k -= 2) {
        s = tmf_dd_add(tmf_inv_fact[k], tmf_dd_neg(tmf_dd_mul(s, x2)));
        c = tmf_dd_add(tmf_inv_fact[k + 1], tmf_dd_neg(tmf_dd_mul(c, x2)));
    }
    /* c = sum (-1)^k x^2k / (2k+2)!, so cos = 1 - x^2 c */
    *c_out = tmf_dd_add(tmf_inv_fact[0], tmf_dd_neg(tmf_dd_mul(c, x2)));
    *s_out = tmf_dd_mul_d(s, x);
}

TMF_DEV double tmf_cr_sin(double x) { tmf_dd s, c; tmf_dd_sincos(x, &s, &c); return s.hi + s.lo; }
TMF_DEV double tmf_cr_cos(double x) { tmf_dd s, c; tmf_dd_sincos(x, &s, &c); return c.hi + c.lo; }

/* Correctly rounded atan2 for y > 0: one double-double Newton step on
 * y*cos(z) - x*sin(z) = 0 from the libm value.  Zeros, infinities and NaN go
 * straight to libm, where every implementation is exact. */
TMF_DEV double tmf_cr_atan2(double y, double x)
{
    double z0;
    tmf_dd s, c, num, den;
#ifdef TMF_FAST_TRIG
    return TMF_LIBM_ATAN2(y, x);
#endif
    if (!(y > 0.0) || x == 0.0 || x != x || y - y != 0.0 || x - x != 0.0)
        return TMF_LIBM_ATAN2(y, x);
#if defined(__x86_64__) && !defined(__CUDA_ARCH__) && !defined(TMF_NO_X87)
    {
        /* x87 fpatan is accurate to ~1 extended ulp (2^-11 double ulp): if
         * the extended value is clearly away from a rounding midpoint, its
         * rounding is the correctly rounded result. */
        long double v = atan2l((long double)y, (long double)x);
        double r = (double)v;
        long double err = v - (long double)r;           /* exact */
        long double half = (long double)(nextafter(r, 2.0 * r) - r) * 0.5L;
        if (half < 0) half = -half;
        long double a = err < 0 ? -err : err;
        if (half - a > half * (1.0L / 64.0L)) return r;
    }
#endif
    z0 = TMF_LIBM_ATAN2(y, x);
    tmf_dd_sincos(z0, &s, &c);
    num = tmf_dd_add(tmf_dd_mul_d(c, y), tmf_dd_mul_d(s, -x));
    den = tmf_dd_add(tmf_dd_mul_d(c, x), tmf_dd_mul_d(s, y));
    return z0 + (num.hi + num.lo) / (den.hi + den.lo);
}

/* Round a normalized double-double to a 64-bit significand and then to
 * double, as an x87 result stored to memory.  Only an exact tie in the second
 * rounding can move the result off hi. */
TMF_DEV double tmf_dd_round_via_ext(tmf_dd v)
{
    unsigned long long bits;
    int ex;
    double ulp64, q;
    if (v.lo == 0.0 || v.hi == 0.0) return v.hi;
    memcpy(&bits, &v.hi, 8);
    ex = (int)((bits >> 52) & 0x7ff);
    if (ex <= 63 || ex == 0x7ff) return v.hi;
    if ((bits & 0xfffffffffffffull) == 0 && (v.lo < 0.0) == (v.hi > 0.0))
        return v.hi; /* below a power of two the tie lands on the even hi */
    bits = (unsigned long long)(ex - 63) << 52; /* ulp(hi) / 2048 */
    memcpy(&ulp64, &bits, 8);
    q = TMF_RINT(v.lo / ulp64);
    if (q == 1024.0 || q == -1024.0) {
        memcpy(&bits, &v.hi, 8);
        if (bits & 1) return v.hi + q * 2.0 * ulp64;
    }
    return v.hi;
}

/* sin and cos as x87 fsincos delivers them (|x| <= pi/2).  x86-64 hosts run
 * the instruction itself, bit-identical to the reference on the same machine;
 * elsewhere (GPU) the correctly rounded value is pushed through the same
 * double rounding, which differs from hardware in ~3e-5 of calls by one ulp. */
TMF_DEV void tmf_ref_sincos(double x, double *s, double *c)
{
#if defined(TMF_FAST_TRIG)
    *s = sin(x); *c = cos(x);
#elif defined(__x86_64__) && !defined(__CUDA_ARCH__) && !defined(TMF_NO_X87)
    long double ls, lc;
    __asm__("fsincos" : "=t"(lc), "=u"(ls) : "0"((long double)x));
    *s = (double)ls; *c = (double)lc;
#else
    tmf_dd ds, dc;
    tmf_dd_sincos(x, &ds, &dc);
    *s = tmf_dd_round_via_ext(ds);
    *c = tmf_dd_round_via_ext(dc);
#endif
}

#endif
