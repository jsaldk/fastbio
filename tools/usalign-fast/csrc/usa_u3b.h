/* Closed-form Kabsch 3x3 rigid-body superposition (u3b, Kabsch 1976/1978),
 * double precision, using pure IEEE-754 arithmetic (usa_crmath.h).
 * Shared identically between the CPU C11 engine and the CUDA GPU kernels. */
#ifndef USA_U3B_H
#define USA_U3B_H

#ifndef USA_DEV
#define USA_DEV static inline
#endif

#ifndef USA_SQRT
#include <math.h>
#define USA_SQRT sqrt
#define USA_FABS fabs
#endif

#include "usa_crmath.h"

typedef struct {
    double s1x, s1y, s1z, s2x, s2y, s2z;
    double sxx, sxy, sxz, syx, syy, syz, szx, szy, szz;
} usa_u3b_sums;

/* mode: 0 = rms only, 1 = u,t only, 2 = rms + u,t. */
USA_DEV void usa_u3b_finish(const usa_u3b_sums *S, int n, int mode, double e0,
                            double *rms_out, double u[3][3], double t[3])
{
    const double zero = 0.0;
    const double sqrt3 = 1.73205080756887729353;
    const double tol = 1.0e-2;
    const double third = 1.0 / 3.0;
    const int ip[9] = {0, 1, 3, 1, 2, 4, 3, 4, 5};
    const int ip2312[4] = {1, 2, 0, 1};
    double r[3][3], xc[3], yc[3], a[3][3], b[3][3], e[3], rr[6], ss[6];
    double d, spur, det, cof, h, g, cth, sth, sqrth, p, sigma, rms = 0.0;
    int i, j, k, l, m1, m;

    if (n < 1) {
        for (i = 0; i < 3; i++) {
            t[i] = zero;
            for (j = 0; j < 3; j++) u[i][j] = (i == j) ? 1.0 : zero;
        }
        *rms_out = zero;
        return;
    }

    double rn = 1.0 / (double)n;
    xc[0] = S->s1x * rn; xc[1] = S->s1y * rn; xc[2] = S->s1z * rn;
    yc[0] = S->s2x * rn; yc[1] = S->s2y * rn; yc[2] = S->s2z * rn;

    r[0][0] = S->sxx - (S->s1x * S->s2x) * rn;
    r[1][0] = S->sxy - (S->s1x * S->s2y) * rn;
    r[2][0] = S->sxz - (S->s1x * S->s2z) * rn;
    r[0][1] = S->syx - (S->s1y * S->s2x) * rn;
    r[1][1] = S->syy - (S->s1y * S->s2y) * rn;
    r[2][1] = S->syz - (S->s1y * S->s2z) * rn;
    r[0][2] = S->szx - (S->s1z * S->s2x) * rn;
    r[1][2] = S->szy - (S->s1z * S->s2y) * rn;
    r[2][2] = S->szz - (S->s1z * S->s2z) * rn;

    det = (r[0][0] * ((r[1][1] * r[2][2]) - (r[1][2] * r[2][1]))
         + r[0][2] * ((r[1][0] * r[2][1]) - (r[1][1] * r[2][0])))
        - r[0][1] * ((r[1][0] * r[2][2]) - (r[1][2] * r[2][0]));
    sigma = det;

    m = 0;
    for (j = 0; j < 3; j++) {
        for (i = 0; i <= j; i++) {
            rr[m] = (r[0][i] * r[0][j] + r[1][i] * r[1][j]) + r[2][i] * r[2][j];
            m++;
        }
    }

    spur = ((rr[0] + rr[2]) + rr[5]) * third;
    cof = (((((rr[2] * rr[5] - rr[4] * rr[4]) + rr[0] * rr[5])
             - rr[3] * rr[3]) + rr[0] * rr[2]) - rr[1] * rr[1]) * third;
    det = det * det;

    for (i = 0; i < 3; i++) e[i] = spur;
    if (spur <= zero) {
        for (i = 0; i < 3; i++)
            for (j = 0; j < 3; j++) u[i][j] = (i == j) ? 1.0 : zero;
        goto L40;
    }
    d = spur * spur;
    h = d - cof;
    g = (spur * cof - det) * 0.5 - spur * h;
    if (h <= zero) {
        if (mode == 0) goto L50;
        for (i = 0; i < 3; i++)
            for (j = 0; j < 3; j++) a[i][j] = (i == j) ? 1.0 : zero;
        goto L30;
    }
    sqrth = USA_SQRT(h);
    d = h * h * h - g * g;
    d = (d > zero) ? d : zero;
    d = usa_cr_atan2(USA_SQRT(d), -g) * third;
    {
        double sn, cs;
        usa_cr_sincos(d, &sn, &cs);
        cth = sqrth * cs;
        sth = sqrth * sqrt3 * sn;
    }
    e[0] = (spur + cth) + cth;
    e[1] = (spur - cth) + sth;
    e[2] = (spur - cth) - sth;

    if (mode == 0) goto L50;

    for (l = 0; l < 3; l += 2) {
        d = e[l];
        double dm0 = d - rr[0], dm2 = d - rr[2], dm5 = d - rr[5];
        ss[0] = dm2 * dm5 - rr[4] * rr[4];
        ss[2] = dm0 * dm5 - rr[3] * rr[3];
        ss[5] = dm0 * dm2 - rr[1] * rr[1];

        if (USA_FABS(ss[0]) >= USA_FABS(ss[2])) {
            j = 0;
            if (USA_FABS(ss[0]) < USA_FABS(ss[5])) j = 2;
        } else if (USA_FABS(ss[2]) >= USA_FABS(ss[5])) {
            j = 1;
        } else {
            j = 2;
        }

        if (j == 0) {
            ss[1] = dm5 * rr[1] + rr[3] * rr[4];
            ss[3] = dm2 * rr[3] + rr[1] * rr[4];
        } else if (j == 1) {
            ss[1] = dm5 * rr[1] + rr[3] * rr[4];
            ss[4] = dm0 * rr[4] + rr[1] * rr[3];
        } else {
            ss[3] = dm2 * rr[3] + rr[1] * rr[4];
            ss[4] = dm0 * rr[4] + rr[1] * rr[3];
        }

        j = 3 * j;
        for (i = 0; i < 3; i++) a[i][l] = ss[ip[i + j]];
        d = (a[0][l] * a[0][l] + a[1][l] * a[1][l]) + a[2][l] * a[2][l];
        if (d > zero) d = 1.0 / USA_SQRT(d);
        for (i = 0; i < 3; i++) a[i][l] = a[i][l] * d;
    }

    d = (a[0][0] * a[0][2] + a[1][0] * a[1][2]) + a[2][0] * a[2][2];
    if ((e[0] - e[1]) > (e[1] - e[2])) { m1 = 2; m = 0; }
    else { m1 = 0; m = 2; }

    p = zero;
    for (i = 0; i < 3; i++) {
        a[i][m1] = a[i][m1] - d * a[i][m];
        p = p + a[i][m1] * a[i][m1];
    }
    if (p <= tol) {
        p = 1.0;
        j = 0;
        for (i = 0; i < 3; i++) {
            if (p < USA_FABS(a[i][m])) continue;
            p = USA_FABS(a[i][m]);
            j = i;
        }
        k = ip2312[j];
        l = ip2312[j + 1];
        p = USA_SQRT(a[k][m] * a[k][m] + a[l][m] * a[l][m]);
        if (p <= tol) {
            for (i = 0; i < 3; i++)
                for (j = 0; j < 3; j++) u[i][j] = (i == j) ? 1.0 : zero;
            goto L40;
        }
        a[j][m1] = zero;
        a[k][m1] = -a[l][m] / p;
        a[l][m1] = a[k][m] / p;
    } else {
        p = 1.0 / USA_SQRT(p);
        for (i = 0; i < 3; i++) a[i][m1] = a[i][m1] * p;
    }

    a[0][1] = a[1][2] * a[2][0] - a[1][0] * a[2][2];
    a[1][1] = a[2][2] * a[0][0] - a[2][0] * a[0][2];
    a[2][1] = a[0][2] * a[1][0] - a[0][0] * a[1][2];

L30:
    for (l = 0; l < 2; l++) {
        for (i = 0; i < 3; i++)
            b[i][l] = (r[i][0] * a[0][l] + r[i][1] * a[1][l]) + r[i][2] * a[2][l];
        d = (b[0][l] * b[0][l] + b[1][l] * b[1][l]) + b[2][l] * b[2][l];
        if (d > zero) d = 1.0 / USA_SQRT(d);
        for (i = 0; i < 3; i++) b[i][l] = b[i][l] * d;
    }
    d = (b[0][0] * b[0][1] + b[1][0] * b[1][1]) + b[2][0] * b[2][1];
    p = zero;
    for (i = 0; i < 3; i++) {
        b[i][1] = b[i][1] - d * b[i][0];
        p = p + b[i][1] * b[i][1];
    }
    if (p <= tol) {
        p = 1.0;
        j = 0;
        for (i = 0; i < 3; i++) {
            if (p < USA_FABS(b[i][0])) continue;
            p = USA_FABS(b[i][0]);
            j = i;
        }
        k = ip2312[j];
        l = ip2312[j + 1];
        p = USA_SQRT(b[k][0] * b[k][0] + b[l][0] * b[l][0]);
        if (p <= tol) {
            for (i = 0; i < 3; i++)
                for (j = 0; j < 3; j++) u[i][j] = (i == j) ? 1.0 : zero;
            goto L40;
        }
        b[j][1] = zero;
        b[k][1] = -b[l][0] / p;
        b[l][1] = b[k][0] / p;
    } else {
        p = 1.0 / USA_SQRT(p);
        for (i = 0; i < 3; i++) b[i][1] = b[i][1] * p;
    }

    b[0][2] = b[1][0] * b[2][1] - b[1][1] * b[2][0];
    b[1][2] = b[2][0] * b[0][1] - b[2][1] * b[0][0];
    b[2][2] = b[0][0] * b[1][1] - b[0][1] * b[1][0];

    for (i = 0; i < 3; i++) {
        for (j = 0; j < 3; j++) {
            u[i][j] = (b[i][0] * a[j][0] + b[i][1] * a[j][1]) + b[i][2] * a[j][2];
        }
    }

L40:
    for (i = 0; i < 3; i++) {
        t[i] = ((yc[i] - u[i][0] * xc[0]) - u[i][1] * xc[1]) - u[i][2] * xc[2];
    }
    if (mode == 1) {
        *rms_out = zero;
        return;
    }
L50:
    for (i = 0; i < 3; i++) {
        if (e[i] < zero) e[i] = zero;
        e[i] = USA_SQRT(e[i]);
    }
    d = e[2];
    if (sigma < 0.0) d = -d;
    d = (d + e[1]) + e[0];
    if (mode == 2 || mode == 0) {
        rms = (e0 - d) - d;
        if (rms < 0.0) rms = 0.0;
    }
    *rms_out = rms;
}

#endif
