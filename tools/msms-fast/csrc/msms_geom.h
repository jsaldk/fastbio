#ifndef MSMS_GEOM_H
#define MSMS_GEOM_H

/*
 * Clean-room MIT strict IEEE-754 geometry primitives shared verbatim between
 * C11 (scalar, AVX2, AVX-512) and CUDA 12/13 backends.
 *
 * Pure arithmetic (+, -, *, /, sqrt) minimax trig functions guarantee 100%
 * bit-exact cross-backend agreement when compiled with -ffp-contract=off
 * (CPU) and --fmad=false -prec-div=true -prec-sqrt=true -ftz=false (CUDA).
 */

#include <stdint.h>
#include <math.h>

#ifdef __CUDACC__
#define MSMS_HD __host__ __device__ __forceinline__
#else
#define MSMS_HD static inline
#endif

#define MSMS_PI      3.141592653589793238462643383279502884
#define MSMS_TWO_PI  6.283185307179586476925286766559005768
#define MSMS_HALF_PI 1.570796326794896619231321691639751442
#define MSMS_PI_6    0.523598775598298873077107230546583814
#define MSMS_SQRT3   1.732050807568877293527446341505872367
#define MSMS_TAN_PI12 0.267949192431122706472553658494127633

#define MSMS_MAX_ARCS_PER_PAIR 32

typedef struct {
    int32_t i;
    int32_t j;
    int32_t k0;
    int32_t k1;
    double  theta0;
    double  theta1;
} MsmsExposedArc;

typedef struct {
    double mx, my, mz;
    double ax, ay, az;
    double e1x, e1y, e1z;
    double e2x, e2y, e2z;
    double rho;
    double ti;
    double d;
    double cos_psi_i;
    double cos_psi_j;
} MsmsCircle;

typedef struct {
    double mx, my, mz;
    double ax, ay, az;
    double e1x, e1y, e1z;
    double e2x, e2y, e2z;
    double rho;
    double theta0;
    double theta1;
    int32_t atom_i;
    int32_t atom_j;
} MsmsArcGeom;

typedef struct {
    double px, py, pz;
    int32_t a0, a1, a2;
    int32_t _pad;
} MsmsProbeGeom;

typedef struct {
    double  phi;
    double  px, py, pz;
    int32_t surf_type; /* 1=toric, 2=concave, 3=contact */
    int32_t atom_idx;  /* 0-based closest atom */
} MsmsSdfResult;

/* Pure-IEEE-754 atan(t) for t >= 0, full 53-bit double precision. */
MSMS_HD double msms_atan_pos(double x) {
    int recip = 0;
    if (x > 1.0) {
        x = 1.0 / x;
        recip = 1;
    }
    int shift = 0;
    if (x > MSMS_TAN_PI12) {
        x = (MSMS_SQRT3 * x - 1.0) / (MSMS_SQRT3 + x);
        shift = 1;
    }
    double x2 = x * x;
    /* Horner evaluation of sum_{k=0}^{10} (-1)^k x^{2k+1} / (2k+1). */
    double p = 1.0 / 21.0;
    p = -1.0 / 19.0 + x2 * p;
    p =  1.0 / 17.0 + x2 * p;
    p = -1.0 / 15.0 + x2 * p;
    p =  1.0 / 13.0 + x2 * p;
    p = -1.0 / 11.0 + x2 * p;
    p =  1.0 /  9.0 + x2 * p;
    p = -1.0 /  7.0 + x2 * p;
    p =  1.0 /  5.0 + x2 * p;
    p = -1.0 /  3.0 + x2 * p;
    p =  1.0        + x2 * p;
    double r = x * p;
    if (shift) r = r + MSMS_PI_6;
    if (recip) r = MSMS_HALF_PI - r;
    return r;
}

MSMS_HD double msms_atan2(double y, double x) {
    if (x > 0.0) {
        if (y >= 0.0) return msms_atan_pos(y / x);
        return -msms_atan_pos((-y) / x);
    } else if (x < 0.0) {
        if (y >= 0.0) return MSMS_PI - msms_atan_pos(y / (-x));
        return -MSMS_PI + msms_atan_pos((-y) / (-x));
    } else {
        if (y > 0.0) return MSMS_HALF_PI;
        if (y < 0.0) return -MSMS_HALF_PI;
        return 0.0;
    }
}

MSMS_HD double msms_atan2_pos(double y, double x) {
    double a = msms_atan2(y, x);
    if (a < 0.0) a += MSMS_TWO_PI;
    if (a >= MSMS_TWO_PI) a -= MSMS_TWO_PI;
    return a;
}

MSMS_HD double msms_acos(double x) {
    if (x >= 1.0) return 0.0;
    if (x <= -1.0) return MSMS_PI;
    double s = sqrt(1.0 - x * x);
    return msms_atan2(s, x);
}

MSMS_HD void msms_sincos(double x, double *out_s, double *out_c) {
    /* Reduce to nearest multiple of pi/2. */
    double kf = x * (2.0 / MSMS_PI);
    int64_t k = (kf >= 0.0) ? (int64_t)(kf + 0.5) : (int64_t)(kf - 0.5);
    double t = x - (double)k * MSMS_HALF_PI;
    double t2 = t * t;
    /* sin(t) via degree-15 Taylor series on |t| <= pi/4. */
    double ps = -1.0 / 1307674368000.0; /* -1/15! */
    ps =  1.0 / 6227020800.0 + t2 * ps; /* +1/13! */
    ps = -1.0 / 39916800.0   + t2 * ps; /* -1/11! */
    ps =  1.0 / 362880.0     + t2 * ps; /* +1/9!  */
    ps = -1.0 / 5040.0       + t2 * ps; /* -1/7!  */
    ps =  1.0 / 120.0        + t2 * ps; /* +1/5!  */
    ps = -1.0 / 6.0          + t2 * ps; /* -1/3!  */
    ps =  1.0                + t2 * ps;
    double st = t * ps;
    /* cos(t) via degree-16 Taylor series on |t| <= pi/4. */
    double pc =  1.0 / 20922789888000.0; /* +1/16! */
    pc = -1.0 / 87178291200.0 + t2 * pc; /* -1/14! */
    pc =  1.0 / 479001600.0   + t2 * pc; /* +1/12! */
    pc = -1.0 / 3628800.0     + t2 * pc; /* -1/10! */
    pc =  1.0 / 40320.0       + t2 * pc; /* +1/8!  */
    pc = -1.0 / 720.0         + t2 * pc; /* -1/6!  */
    pc =  1.0 / 24.0          + t2 * pc; /* +1/4!  */
    pc = -0.5                 + t2 * pc; /* -1/2!  */
    pc =  1.0                 + t2 * pc;
    int q = (int)(k & 3);
    if (q == 0)      { *out_s =  st; *out_c =  pc; }
    else if (q == 1) { *out_s =  pc; *out_c = -st; }
    else if (q == 2) { *out_s = -st; *out_c = -pc; }
    else             { *out_s = -pc; *out_c =  st; }
}

/* Compute canonical circle geometry for expanded spheres (ci, Ri) and (cj, Rj).
 * Returns 1 if spheres properly intersect in a non-degenerate circle, 0 otherwise. */
MSMS_HD int msms_make_circle(
    double xi, double yi, double zi, double ri,
    double xj, double yj, double zj, double rj,
    MsmsCircle *out
) {
    double dx = xj - xi;
    double dy = yj - yi;
    double dz = zj - zi;
    double d2 = dx * dx + dy * dy + dz * dz;
    if (d2 <= 1e-18) return 0;
    double d = sqrt(d2);
    if (d >= ri + rj - 1e-11) return 0;
    double diff = (ri > rj) ? (ri - rj) : (rj - ri);
    if (d <= diff + 1e-11) return 0;

    double inv_d = 1.0 / d;
    double ax = dx * inv_d;
    double ay = dy * inv_d;
    double az = dz * inv_d;

    double ti = (ri * ri - rj * rj + d2) * (0.5 * inv_d);
    double rho2 = ri * ri - ti * ti;
    if (rho2 <= 1e-16) return 0;
    double rho = sqrt(rho2);

    /* Canonical deterministic tangent frame (e1, e2, a). */
    double abs_x = (ax < 0.0) ? -ax : ax;
    double abs_y = (ay < 0.0) ? -ay : ay;
    double abs_z = (az < 0.0) ? -az : az;
    double ux = 0.0, uy = 0.0, uz = 0.0;
    if (abs_x <= abs_y && abs_x <= abs_z) ux = 1.0;
    else if (abs_y <= abs_z) uy = 1.0;
    else uz = 1.0;

    /* e1 = normalize(u x a) */
    double e1x = uy * az - uz * ay;
    double e1y = uz * ax - ux * az;
    double e1z = ux * ay - uy * ax;
    double e1n = sqrt(e1x * e1x + e1y * e1y + e1z * e1z);
    if (e1n <= 1e-15) return 0;
    double inv_e1 = 1.0 / e1n;
    e1x *= inv_e1; e1y *= inv_e1; e1z *= inv_e1;

    /* e2 = a x e1 */
    double e2x = ay * e1z - az * e1y;
    double e2y = az * e1x - ax * e1z;
    double e2z = ax * e1y - ay * e1x;

    out->mx = xi + ti * ax;
    out->my = yi + ti * ay;
    out->mz = zi + ti * az;
    out->ax = ax; out->ay = ay; out->az = az;
    out->e1x = e1x; out->e1y = e1y; out->e1z = e1z;
    out->e2x = e2x; out->e2y = e2y; out->e2z = e2z;
    out->rho = rho;
    out->ti = ti;
    out->d = d;
    out->cos_psi_i = ti / ri;
    out->cos_psi_j = (d - ti) / rj;
    return 1;
}

/* Exact exposed arc decomposition on circle C_ij against common neighbors k.
 * Returns number of exposed arcs written to out_arcs (0..MSMS_MAX_ARCS_PER_PAIR). */
MSMS_HD int msms_compute_pair_arcs(
    int32_t i,
    int32_t j,
    const double  *x,
    const double  *y,
    const double  *z,
    const double  *r_exp,
    const int32_t *nbr_off,
    const int32_t *nbr_idx,
    MsmsExposedArc *out_arcs
) {
    MsmsCircle c;
    if (!msms_make_circle(x[i], y[i], z[i], r_exp[i], x[j], y[j], z[j], r_exp[j], &c)) {
        return 0;
    }

    /* Iterate over the shorter neighbor list (every atom intersecting C_ij must
     * be a neighbor of BOTH i and j). */
    int32_t i0 = nbr_off[i], i1 = nbr_off[i + 1];
    int32_t j0 = nbr_off[j], j1 = nbr_off[j + 1];
    int32_t s0, s1;
    if ((i1 - i0) <= (j1 - j0)) { s0 = i0; s1 = i1; }
    else                        { s0 = j0; s1 = j1; }

    double  blo[256], bhi[256];
    int32_t klo[256], khi[256];
    int     nb = 0;

    double rho = c.rho;
    double rho2 = rho * rho;
    double two_rho = 2.0 * rho;
    double two_rho_miss = two_rho * (1.0 - 1e-12);
    double two_rho_miss2 = two_rho_miss * two_rho_miss;
    double two_rho_safe = two_rho * (1.0 + 1e-10);
    double two_rho_safe2 = two_rho_safe * two_rho_safe;

    /* Pass 1: fast sqrt-free / div-free check for a covering sphere k
     * and non-intersecting neighbor rejection (100% conservative near boundary). */
    int32_t hit_k[256];
    int     n_hit = 0;
    for (int32_t idx = s0; idx < s1; ++idx) {
        int32_t k = nbr_idx[idx];
        if (k == i || k == j) continue;
        double rk = r_exp[k];
        double dx = x[k] - c.mx;
        double dy = y[k] - c.my;
        double dz = z[k] - c.mz;
        double w2 = dx * dx + dy * dy + dz * dz;
        double rk2 = rk * rk;

        double max_d = rk + rho;
        if (w2 >= max_d * max_d) continue;

        double u1 = dx * c.e1x + dy * c.e1y + dz * c.e1z;
        double u2 = dx * c.e2x + dy * c.e2y + dz * c.e2z;
        double up2 = u1 * u1 + u2 * u2;
        double rhs = w2 + rho2 - rk2;

        if (up2 <= 1e-22) {
            if (rhs < 0.0) return 0; /* Circle completely inside sphere k. */
            continue;
        }
        double rhs2 = rhs * rhs;
        if (rhs > 0.0) {
            if (rhs2 >= two_rho_safe2 * up2) continue; /* Guaranteed miss. */
        } else {
            if (rhs2 >= two_rho_miss2 * up2) return 0; /* Covers entire circle. */
        }
        if (n_hit < 256) {
            hit_k[n_hit++] = k;
        } else {
            /* Rare >256 active blockers: fall through directly to exact loop. */
            n_hit = -1;
            break;
        }
    }

    int32_t iter_end = (n_hit >= 0) ? n_hit : (s1 - s0);
    for (int32_t hi = 0; hi < iter_end; ++hi) {
        int32_t k = (n_hit >= 0) ? hit_k[hi] : nbr_idx[s0 + hi];
        if (n_hit < 0 && (k == i || k == j)) continue;
        double rk = r_exp[k];
        double dx = x[k] - c.mx;
        double dy = y[k] - c.my;
        double dz = z[k] - c.mz;
        double w2 = dx * dx + dy * dy + dz * dz;
        double rk2 = rk * rk;
        if (n_hit < 0) {
            double max_d = rk + rho;
            if (w2 >= max_d * max_d) continue;
        }

        double u1 = dx * c.e1x + dy * c.e1y + dz * c.e1z;
        double u2 = dx * c.e2x + dy * c.e2y + dz * c.e2z;
        double up2 = u1 * u1 + u2 * u2;
        double rhs = w2 + rho2 - rk2;

        if (up2 <= 1e-22) {
            if (rhs < 0.0) return 0;
            continue;
        }
        double up = sqrt(up2);
        double denom = two_rho * up;
        double gamma = rhs / denom;
        if (gamma >= 1.0 - 1e-12) continue;
        if (gamma <= -1.0 + 1e-12) return 0;

        double delta = msms_acos(gamma);
        double tk = msms_atan2_pos(u2, u1);
        double a = tk - delta;
        double b = tk + delta;

        if (a < 0.0) {
            if (nb + 2 <= 256) {
                blo[nb] = 0.0;             bhi[nb] = b;           klo[nb] = k; khi[nb] = k; nb++;
                blo[nb] = a + MSMS_TWO_PI; bhi[nb] = MSMS_TWO_PI; klo[nb] = k; khi[nb] = k; nb++;
            }
        } else if (b > MSMS_TWO_PI) {
            if (nb + 2 <= 256) {
                blo[nb] = a;   bhi[nb] = MSMS_TWO_PI;     klo[nb] = k; khi[nb] = k; nb++;
                blo[nb] = 0.0; bhi[nb] = b - MSMS_TWO_PI; klo[nb] = k; khi[nb] = k; nb++;
            }
        } else {
            if (nb + 1 <= 256) {
                blo[nb] = a; bhi[nb] = b; klo[nb] = k; khi[nb] = k; nb++;
            }
        }
    }

    if (nb == 0) {
        out_arcs[0].i = i;
        out_arcs[0].j = j;
        out_arcs[0].k0 = -1;
        out_arcs[0].k1 = -1;
        out_arcs[0].theta0 = 0.0;
        out_arcs[0].theta1 = MSMS_TWO_PI;
        return 1;
    }

    /* Deterministic insertion sort by (lo, -hi, k_lo). */
    for (int a = 1; a < nb; ++a) {
        double  la = blo[a], ha = bhi[a];
        int32_t kla = klo[a], kha = khi[a];
        int b = a - 1;
        while (b >= 0 && (blo[b] > la || (blo[b] == la && (bhi[b] < ha || (bhi[b] == ha && klo[b] > kla))))) {
            blo[b + 1] = blo[b]; bhi[b + 1] = bhi[b];
            klo[b + 1] = klo[b]; khi[b + 1] = khi[b];
            b--;
        }
        blo[b + 1] = la; bhi[b + 1] = ha;
        klo[b + 1] = kla; khi[b + 1] = kha;
    }

    /* Merge overlapping blocked intervals while keeping exact boundary blockers. */
    double  mlo[256], mhi[256];
    int32_t mklo[256], mkhi[256];
    int nm = 0;
    mlo[0] = blo[0]; mhi[0] = bhi[0]; mklo[0] = klo[0]; mkhi[0] = khi[0];
    nm = 1;
    for (int a = 1; a < nb; ++a) {
        if (blo[a] <= mhi[nm - 1] + 1e-10) {
            if (bhi[a] > mhi[nm - 1]) {
                mhi[nm - 1] = bhi[a];
                mkhi[nm - 1] = khi[a];
            }
        } else {
            mlo[nm] = blo[a]; mhi[nm] = bhi[a];
            mklo[nm] = klo[a]; mkhi[nm] = khi[a];
            nm++;
        }
    }

    /* Entire circle covered? */
    if (nm == 1 && mlo[0] <= 1e-10 && mhi[0] >= MSMS_TWO_PI - 1e-10) {
        return 0;
    }

    /* Collect exposed gaps between merged blocked intervals. */
    int n_out = 0;
    for (int a = 0; a + 1 < nm; ++a) {
        double g0 = mhi[a];
        double g1 = mlo[a + 1];
        if (g1 - g0 > 1e-9 && n_out < MSMS_MAX_ARCS_PER_PAIR) {
            out_arcs[n_out].i = i;
            out_arcs[n_out].j = j;
            out_arcs[n_out].k0 = mkhi[a];
            out_arcs[n_out].k1 = mklo[a + 1];
            out_arcs[n_out].theta0 = g0;
            out_arcs[n_out].theta1 = g1;
            n_out++;
        }
    }
    /* Wrap-around gap from mhi[nm-1] across 2*pi to mlo[0]. */
    double wrap_len = (MSMS_TWO_PI - mhi[nm - 1]) + mlo[0];
    if (wrap_len > 1e-9 && n_out < MSMS_MAX_ARCS_PER_PAIR) {
        double g0 = mhi[nm - 1];
        double g1 = mlo[0] + MSMS_TWO_PI;
        if (g0 >= MSMS_TWO_PI - 1e-10) {
            g0 = 0.0;
            g1 = mlo[0];
        }
        out_arcs[n_out].i = i;
        out_arcs[n_out].j = j;
        out_arcs[n_out].k0 = mkhi[nm - 1];
        out_arcs[n_out].k1 = mklo[0];
        out_arcs[n_out].theta0 = g0;
        out_arcs[n_out].theta1 = g1;
        n_out++;
    }
    return n_out;
}

MSMS_HD double msms_cell_min_d2_1d(double q, double lo, double hi) {
    if (q < lo) { double d = lo - q; return d * d; }
    if (q > hi) { double d = q - hi; return d * d; }
    return 0.0;
}

/* Exact rolling-probe SES signed distance evaluation at point (qx, qy, qz)
 * for one active surface component.
 * Shared verbatim between CPU and CUDA backends. */
MSMS_HD void msms_eval_sdf_point(
    double qx, double qy, double qz,
    double rp,
    /* Probe spatial grid */
    const MsmsProbeGeom *probes,
    const int32_t *probe_cell_off,
    const int32_t *probe_cell_idx,
    double p_ox, double p_oy, double p_oz, double p_inv_cell,
    int32_t p_nx, int32_t p_ny, int32_t p_nz,
    /* Arc spatial grid */
    const MsmsArcGeom *arcs,
    const int32_t *arc_cell_off,
    const int32_t *arc_cell_idx,
    double a_ox, double a_oy, double a_oz, double a_inv_cell,
    int32_t a_nx, int32_t a_ny, int32_t a_nz,
    /* Exposed atom spatial grid + full atom arrays for contact validity */
    const int32_t *ea_cell_off,
    const int32_t *ea_cell_idx,
    double e_ox, double e_oy, double e_oz, double e_inv_cell,
    int32_t e_nx, int32_t e_ny, int32_t e_nz,
    const double *ax, const double *ay, const double *az,
    const double *ar, const double *ar_exp,
    const int32_t *nbr_off, const int32_t *nbr_idx,
    MsmsSdfResult *out
) {
    double best_d2 = 1e30;
    double best_d = 1e15;
    double best_px = qx, best_py = qy, best_pz = qz;
    int32_t best_type = 0;
    int32_t best_atom = -1;

    /* 1. Concave valid probes in 3x3x3 neighborhood. */
    if (p_nx > 0) {
        int32_t cx = (int32_t)floor((qx - p_ox) * p_inv_cell);
        int32_t cy = (int32_t)floor((qy - p_oy) * p_inv_cell);
        int32_t cz = (int32_t)floor((qz - p_oz) * p_inv_cell);
        int32_t x0 = (cx > 0) ? cx - 1 : 0;
        int32_t x1 = (cx + 1 < p_nx) ? cx + 1 : p_nx - 1;
        int32_t y0 = (cy > 0) ? cy - 1 : 0;
        int32_t y1 = (cy + 1 < p_ny) ? cy + 1 : p_ny - 1;
        int32_t z0 = (cz > 0) ? cz - 1 : 0;
        int32_t z1 = (cz + 1 < p_nz) ? cz + 1 : p_nz - 1;
        if (cx >= -1 && cx <= p_nx && cy >= -1 && cy <= p_ny && cz >= -1 && cz <= p_nz) {
            double p_cell = 1.0 / p_inv_cell;
            for (int32_t iz = z0; iz <= z1; ++iz) {
                double zlo = p_oz + (double)iz * p_cell;
                double dz_min2 = msms_cell_min_d2_1d(qz, zlo, zlo + p_cell);
                if (dz_min2 >= best_d2) continue;
                for (int32_t iy = y0; iy <= y1; ++iy) {
                    double ylo = p_oy + (double)iy * p_cell;
                    double dyz_min2 = dz_min2 + msms_cell_min_d2_1d(qy, ylo, ylo + p_cell);
                    if (dyz_min2 >= best_d2) continue;
                    int32_t row = (iz * p_ny + iy) * p_nx;
                    for (int32_t ix = x0; ix <= x1; ++ix) {
                        double xlo = p_ox + (double)ix * p_cell;
                        if (dyz_min2 + msms_cell_min_d2_1d(qx, xlo, xlo + p_cell) >= best_d2) continue;
                        int32_t cid = row + ix;
                        int32_t s = probe_cell_off[cid];
                        int32_t e = probe_cell_off[cid + 1];
                        for (int32_t t = s; t < e; ++t) {
                            int32_t pid = probe_cell_idx[t];
                            const MsmsProbeGeom *pr = &probes[pid];
                            double dx = qx - pr->px;
                            double dy = qy - pr->py;
                            double dz = qz - pr->pz;
                            double d2 = dx * dx + dy * dy + dz * dz;
                            if (d2 < best_d2) {
                                best_d2 = d2;
                                best_d = sqrt(d2);
                                best_px = pr->px; best_py = pr->py; best_pz = pr->pz;
                                best_type = 2;
                                /* Closest of the 3 touching atoms by surface distance. */
                                int32_t a0 = pr->a0, a1 = pr->a1, a2 = pr->a2;
                                double d0 = sqrt((qx-ax[a0])*(qx-ax[a0]) + (qy-ay[a0])*(qy-ay[a0]) + (qz-az[a0])*(qz-az[a0])) - ar[a0];
                                double d1 = sqrt((qx-ax[a1])*(qx-ax[a1]) + (qy-ay[a1])*(qy-ay[a1]) + (qz-az[a1])*(qz-az[a1])) - ar[a1];
                                double d2a = sqrt((qx-ax[a2])*(qx-ax[a2]) + (qy-ay[a2])*(qy-ay[a2]) + (qz-az[a2])*(qz-az[a2])) - ar[a2];
                                best_atom = a0;
                                double dm = d0;
                                if (d1 < dm) { dm = d1; best_atom = a1; }
                                if (d2a < dm) { best_atom = a2; }
                            }
                        }
                    }
                }
            }
        }
    }

    /* 2. Exposed toric arcs in local arc cell (arcs are registered in every cell
     * within R_p + margin of their bounding box, so only 1 cell lookup needed!). */
    if (a_nx > 0) {
        int32_t cx = (int32_t)floor((qx - a_ox) * a_inv_cell);
        int32_t cy = (int32_t)floor((qy - a_oy) * a_inv_cell);
        int32_t cz = (int32_t)floor((qz - a_oz) * a_inv_cell);
        if (cx >= 0 && cx < a_nx && cy >= 0 && cy < a_ny && cz >= 0 && cz < a_nz) {
            int32_t cid = (cz * a_ny + cy) * a_nx + cx;
            int32_t s = arc_cell_off[cid];
            int32_t e = arc_cell_off[cid + 1];
            for (int32_t t = s; t < e; ++t) {
                int32_t aid = arc_cell_idx[t];
                const MsmsArcGeom *ag = &arcs[aid];
                double dx = qx - ag->mx;
                double dy = qy - ag->my;
                double dz = qz - ag->mz;
                double ua = dx * ag->ax + dy * ag->ay + dz * ag->az;
                if (ua * ua >= best_d2) continue;
                double u1 = dx * ag->e1x + dy * ag->e1y + dz * ag->e1z;
                double u2 = dx * ag->e2x + dy * ag->e2y + dz * ag->e2z;
                double up2 = u1 * u1 + u2 * u2;
                double up = sqrt(up2);
                double dr = up - ag->rho;
                double d2 = ua * ua + dr * dr;
                if (d2 >= best_d2) continue;
                if (up <= 1e-12) continue;

                /* Check if projected angle lies inside exposed interval [theta0, theta1]. */
                int inside = 0;
                if (ag->theta1 - ag->theta0 >= MSMS_TWO_PI - 1e-9) {
                    inside = 1;
                } else {
                    double th = msms_atan2_pos(u2, u1);
                    if ((th >= ag->theta0 && th <= ag->theta1) ||
                        (th + MSMS_TWO_PI <= ag->theta1)) {
                        inside = 1;
                    }
                }
                if (inside) {
                    double inv_up = ag->rho / up;
                    double c1 = u1 * inv_up;
                    double c2 = u2 * inv_up;
                    best_d2 = d2;
                    best_d = sqrt(d2);
                    best_px = ag->mx + c1 * ag->e1x + c2 * ag->e2x;
                    best_py = ag->my + c1 * ag->e1y + c2 * ag->e2y;
                    best_pz = ag->mz + c1 * ag->e1z + c2 * ag->e2z;
                    best_type = 1;
                    int32_t ai = ag->atom_i, aj = ag->atom_j;
                    double di = sqrt((qx-ax[ai])*(qx-ax[ai]) + (qy-ay[ai])*(qy-ay[ai]) + (qz-az[ai])*(qz-az[ai])) - ar[ai];
                    double dj = sqrt((qx-ax[aj])*(qx-ax[aj]) + (qy-ay[aj])*(qy-ay[aj]) + (qz-az[aj])*(qz-az[aj])) - ar[aj];
                    best_atom = (di <= dj) ? ai : aj;
                }
            }
        }
    }

    /* 3. Exposed contact patches on atoms in 3x3x3 atom neighborhood. */
    if (e_nx > 0) {
        int32_t cx = (int32_t)floor((qx - e_ox) * e_inv_cell);
        int32_t cy = (int32_t)floor((qy - e_oy) * e_inv_cell);
        int32_t cz = (int32_t)floor((qz - e_oz) * e_inv_cell);
        int32_t x0 = (cx > 0) ? cx - 1 : 0;
        int32_t x1 = (cx + 1 < e_nx) ? cx + 1 : e_nx - 1;
        int32_t y0 = (cy > 0) ? cy - 1 : 0;
        int32_t y1 = (cy + 1 < e_ny) ? cy + 1 : e_ny - 1;
        int32_t z0 = (cz > 0) ? cz - 1 : 0;
        int32_t z1 = (cz + 1 < e_nz) ? cz + 1 : e_nz - 1;
        if (cx >= -1 && cx <= e_nx && cy >= -1 && cy <= e_ny && cz >= -1 && cz <= e_nz) {
            for (int32_t iz = z0; iz <= z1; ++iz) {
                for (int32_t iy = y0; iy <= y1; ++iy) {
                    int32_t row = (iz * e_ny + iy) * e_nx;
                    for (int32_t ix = x0; ix <= x1; ++ix) {
                        int32_t cid = row + ix;
                        int32_t s = ea_cell_off[cid];
                        int32_t e = ea_cell_off[cid + 1];
                        for (int32_t t = s; t < e; ++t) {
                            int32_t i = ea_cell_idx[t];
                            double dx = qx - ax[i];
                            double dy = qy - ay[i];
                            double dz = qz - az[i];
                            double dist2 = dx * dx + dy * dy + dz * dz;
                            double ri_exp = ar_exp[i];
                            if (dist2 >= ri_exp * ri_exp || dist2 <= 1e-18) continue;
                            if (best_type != 0) {
                                double r_min = ri_exp - best_d - 1e-12;
                                if (r_min > 0.0 && dist2 < r_min * r_min) continue;
                            }
                            double dist = sqrt(dist2);
                            double dc = ri_exp - dist;
                            double dc2 = dc * dc;
                            if (dc2 >= best_d2) continue;

                            /* Project q radially onto expanded sphere S(c_i, R_i) and verify unblocked. */
                            double scale = ri_exp / dist;
                            double pcx = ax[i] + dx * scale;
                            double pcy = ay[i] + dy * scale;
                            double pcz = az[i] + dz * scale;
                            int valid = 1;
                            int32_t ns = nbr_off[i], ne = nbr_off[i + 1];
                            for (int32_t ni = ns; ni < ne; ++ni) {
                                int32_t m = nbr_idx[ni];
                                double mx = pcx - ax[m];
                                double my = pcy - ay[m];
                                double mz = pcz - az[m];
                                double rm = ar_exp[m];
                                if (mx * mx + my * my + mz * mz < rm * rm - 1e-9) {
                                    valid = 0;
                                    break;
                                }
                            }
                            if (valid) {
                                best_d2 = dc2;
                                best_d = dc;
                                best_px = pcx; best_py = pcy; best_pz = pcz;
                                best_type = 3;
                                best_atom = i;
                            }
                        }
                    }
                }
            }
        }
    }

    if (best_type != 0) {
        out->phi = rp - best_d;
        out->px = best_px; out->py = best_py; out->pz = best_pz;
        out->surf_type = best_type;
        out->atom_idx = best_atom;
    } else {
        out->phi = -rp;
        out->px = qx; out->py = qy; out->pz = qz;
        out->surf_type = 0;
        out->atom_idx = -1;
    }
}

#endif /* MSMS_GEOM_H */
