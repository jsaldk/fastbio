/* Type-generic Cephes-style vector math, instantiated by lol_vec.h for 8 and 16 lanes.
 * Elementwise: every lane gives the same result whatever the vector width. */
/* select b where mask lane is all-ones, else a (blendv with full masks) */
static inline VT VN(vsel)(VT a, VT b, VI m) { return VN(vasf)((VN(vasi)(a) & ~m) | (VN(vasi)(b) & m)); }
/* AVX max_ps semantics: a > b ? a : b */
static inline VT VN(vmax)(VT a, VT b) { return VN(vsel)(b, a, (VI)(a > b)); }

static inline VT VN(vround)(VT x) { return VROUND(x); }

static inline VT VN(vpoly5)(VT x, VT c0, VT c1, VT c2, VT c3, VT c4, VT c5) {
    VT x2 = x * x;
    VT x4 = x2 * x2;
    return VN(VFMA)(VN(VFMA)(c3, x, c2), x2, VN(VFMA)(VN(VFMA)(c5, x, c4), x4, VN(VFMA)(c1, x, c0)));
}

static inline VT VN(vpoly8)(VT x, VT c0, VT c1, VT c2, VT c3, VT c4, VT c5, VT c6, VT c7, VT c8) {
    VT x2 = x * x;
    VT x4 = x2 * x2;
    VT x8 = x4 * x4;
    return VN(VFMA)(VN(VFMA)(VN(VFMA)(c7, x, c6), x2, VN(VFMA)(c5, x, c4)), x4,
                VN(VFMA)(VN(VFMA)(c3, x, c2), x2, VN(VFMA)(x8, c8, VN(VFMA)(c1, x, c0))));
}

static inline VT VN(vpow2n)(VT n) {
    VT a = n + VN(vset)(127.0f + 8388608.0f);
    VI b = VN(vasi)(a);
    return VN(vasf)(b << 23);
}

/* Cephes-style vector exp, |x| >= 87.3 saturates to 0/inf, NaN passes through. */
static inline VT VN(vexp)(VT x0) {
    const VT P0 = VN(vset)(1.0f / 2.0f), P1 = VN(vset)(1.0f / 6.0f), P2 = VN(vset)(1.0f / 24.0f);
    const VT P3 = VN(vset)(1.0f / 120.0f), P4 = VN(vset)(1.0f / 720.0f), P5 = VN(vset)(1.0f / 5040.0f);
    VT x = x0;
    VT r = VN(vround)(x0 * VN(vset)((float)1.44269504088896340736));
    x = VN(VFMA)(r, VN(vset)(-0.693359375f), x);
    x = VN(VFMA)(r, VN(vset)(2.12194440e-4f), x);
    VT x2 = x * x;
    VT z = VN(vpoly5)(x, P0, P1, P2, P3, P4, P5);
    z = VN(VFMA)(z, x2, x);
    VT n2 = VN(vpow2n)(r);
    z = VN(VFMA)(z, n2, n2);
    VT ax = VN(vasf)(VN(vasi)(x0) & 0x7FFFFFFF);
    VI inrange = (VI)(ax < VN(vset)(87.3f));
    VI signm = VN(vasi)(x0) >> 31;
    VT rr = VN(vsel)(VN(vset)(INFINITY), VN(vzero)(), signm);
    z = VN(vsel)(rr, z, inrange);
    z = VN(vsel)(z, x0, (VI)(x0 != x0));
    return z;
}

/* Cephes-style vector log; 0/subnormal -> -inf, negative -> -NaN, inf/NaN pass through. */
static inline VT VN(vlog)(VT x0) {
    const VT LN2_HI = VN(vset)(0.693359375f), LN2_LO = VN(vset)(-2.12194440e-4f);
    const VT P0 = VN(vset)(3.3333331174E-1f), P1 = VN(vset)(-2.4999993993E-1f), P2 = VN(vset)(2.0000714765E-1f);
    const VT P3 = VN(vset)(-1.6668057665E-1f), P4 = VN(vset)(1.4249322787E-1f), P5 = VN(vset)(-1.2420140846E-1f);
    const VT P6 = VN(vset)(1.1676998740E-1f), P7 = VN(vset)(-1.1514610310E-1f), P8 = VN(vset)(7.0376836292E-2f);
    const VT thr = VN(vset)((float)(1.41421356237309504880 * 0.5));
    const VT one = VN(vset)(1.0f);
    VU xi;
    memcpy(&xi, &x0, sizeof xi);
    VU mi = (xi & 0x007FFFFFu) | 0x3F000000u;
    VT m;
    memcpy(&m, &mi, sizeof m);
    VI ei = (VI)((xi << 1) >> 24) - 0x7F;
    VT e = __builtin_convertvector(ei, VT);
    VI blend = (VI)(m > thr);
    VI notblend = (VI)(m <= thr);
    VT m2x = m + m;
    m = VN(vsel)(m, m2x, notblend);
    m = m - one;
    VT e1 = e + one;
    e = VN(vsel)(e, e1, blend);
    VT res = VN(vpoly8)(m, P0, P1, P2, P3, P4, P5, P6, P7, P8);
    VT m2 = m * m;
    res = res * (m2 * m);
    res = VN(VFMA)(e, LN2_LO, res);
    res = res + VN(VFMA)(-m2, VN(vset)(0.5f), m);
    res = VN(VFMA)(e, LN2_HI, res);
    VI expo = (VI)(xi & 0x7F800000u);
    VI notfinite = (VI)(((xi << 1) & 0xFF000000u) == 0xFF000000u);
    res = VN(vsel)(res, x0, notfinite);
    res = VN(vsel)(res, VN(vset)(-NAN), (VI)(x0 < VN(vset)(1.17549435e-38f)));
    res = VN(vsel)(res, VN(vset)(-INFINITY), (VI)(expo == 0));
    return res;
}

