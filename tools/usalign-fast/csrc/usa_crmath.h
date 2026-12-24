/* Portable, pure IEEE-754 deterministic math helpers for Kabsch 3x3 SVD.
 * Uses only IEEE-754 double +, -, *, / (compiled with -ffp-contract=off on CPU
 * and --fmad=false -prec-div=true -prec-sqrt=true -ftz=false on CUDA), ensuring
 * 100% bit-identical results across x86 scalar/AVX2/AVX-512 and CUDA 12/13 GPUs. */
#ifndef USA_CRMATH_H
#define USA_CRMATH_H

#ifndef USA_DEV
#define USA_DEV static inline
#endif

/* Pure IEEE-754 atan(u) for |u| <= tan(pi/8) = sqrt(2)-1 (~0.41421356237309505).
 * 22-term alternating series: |u|^45 / 45 < 1.2e-19 << 2^-53. */
USA_DEV double usa_atan_small(double u)
{
    double u2 = u * u;
    double s = -1.0 / 43.0;
    s = (1.0 / 41.0) + s * u2;
    s = (-1.0 / 39.0) + s * u2;
    s = (1.0 / 37.0) + s * u2;
    s = (-1.0 / 35.0) + s * u2;
    s = (1.0 / 33.0) + s * u2;
    s = (-1.0 / 31.0) + s * u2;
    s = (1.0 / 29.0) + s * u2;
    s = (-1.0 / 27.0) + s * u2;
    s = (1.0 / 25.0) + s * u2;
    s = (-1.0 / 23.0) + s * u2;
    s = (1.0 / 21.0) + s * u2;
    s = (-1.0 / 19.0) + s * u2;
    s = (1.0 / 17.0) + s * u2;
    s = (-1.0 / 15.0) + s * u2;
    s = (1.0 / 13.0) + s * u2;
    s = (-1.0 / 11.0) + s * u2;
    s = (1.0 / 9.0) + s * u2;
    s = (-1.0 / 7.0) + s * u2;
    s = (1.0 / 5.0) + s * u2;
    s = (-1.0 / 3.0) + s * u2;
    s = 1.0 + s * u2;
    return u * s;
}

/* Pure IEEE-754 atan2(y, x) for y >= 0, returning angle in [0, pi]. */
USA_DEV double usa_cr_atan2(double y, double x)
{
    const double PI = 3.14159265358979323846;
    const double PI_2 = 1.57079632679489661923;
    const double PI_4 = 0.78539816339744830962;
    const double TAN_PI_8 = 0.41421356237309504880;
    if (y <= 0.0) {
        return (x < 0.0) ? PI : 0.0;
    }
    if (x == 0.0) {
        return PI_2;
    }
    double ax = (x < 0.0) ? -x : x;
    double a;
    if (y <= ax) {
        double t = y / ax;
        if (t <= TAN_PI_8) {
            a = usa_atan_small(t);
        } else {
            double u = (t - 1.0) / (t + 1.0);
            a = PI_4 + usa_atan_small(u);
        }
    } else {
        double t = ax / y;
        if (t <= TAN_PI_8) {
            a = PI_2 - usa_atan_small(t);
        } else {
            double u = (t - 1.0) / (t + 1.0);
            a = PI_4 - usa_atan_small(u);
        }
    }
    return (x < 0.0) ? (PI - a) : a;
}

/* Pure IEEE-754 sin(z) and cos(z) for 0 <= z <= pi/3 (~1.0472).
 * Residual < 1e-20 << 2^-53. Bit-identical across CPU and GPU. */
USA_DEV void usa_cr_sincos(double z, double *s_out, double *c_out)
{
    double z2 = z * z;
    double s = 1.0 / 51090942171709440000.0;        /* +1/21! (k=10, even) */
    s = (-1.0 / 121645100408832000.0) + s * z2;     /* -1/19! (k=9) */
    s = (1.0 / 355687428096000.0) + s * z2;         /* +1/17! (k=8) */
    s = (-1.0 / 1307674368000.0) + s * z2;          /* -1/15! (k=7) */
    s = (1.0 / 6227020800.0) + s * z2;              /* +1/13! (k=6) */
    s = (-1.0 / 39916800.0) + s * z2;               /* -1/11! (k=5) */
    s = (1.0 / 362880.0) + s * z2;                  /* +1/9!  (k=4) */
    s = (-1.0 / 5040.0) + s * z2;                   /* -1/7!  (k=3) */
    s = (1.0 / 120.0) + s * z2;                     /* +1/5!  (k=2) */
    s = (-1.0 / 6.0) + s * z2;                      /* -1/3!  (k=1) */
    s = 1.0 + s * z2;                               /* +1/1!  (k=0) */
    *s_out = z * s;

    double c = -1.0 / 1124000727777607680000.0;     /* -1/22! (k=11, odd) */
    c = (1.0 / 2432902008176640000.0) + c * z2;     /* +1/20! (k=10) */
    c = (-1.0 / 6402373705728000.0) + c * z2;       /* -1/18! (k=9) */
    c = (1.0 / 20922789888000.0) + c * z2;          /* +1/16! (k=8) */
    c = (-1.0 / 87178291200.0) + c * z2;            /* -1/14! (k=7) */
    c = (1.0 / 479001600.0) + c * z2;               /* +1/12! (k=6) */
    c = (-1.0 / 3628800.0) + c * z2;                /* -1/10! (k=5) */
    c = (1.0 / 40320.0) + c * z2;                   /* +1/8!  (k=4) */
    c = (-1.0 / 720.0) + c * z2;                    /* -1/6!  (k=3) */
    c = (1.0 / 24.0) + c * z2;                      /* +1/4!  (k=2) */
    c = (-1.0 / 2.0) + c * z2;                      /* -1/2!  (k=1) */
    c = 1.0 + c * z2;                               /* +1/0!  (k=0) */
    *c_out = c;
}

#endif
