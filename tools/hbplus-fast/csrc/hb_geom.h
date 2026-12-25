#ifndef HB_GEOM_H
#define HB_GEOM_H

#include <stdint.h>
#include <math.h>

#ifdef __CUDACC__
#define HB_HD __host__ __device__ static __forceinline__
#else
#define HB_HD static inline
#endif

#define HB_FLAG_DONOR    0x01u
#define HB_FLAG_ACCEPTOR 0x02u

#define HB_DKIND_NONE    0u
#define HB_DKIND_FIXED   1u
#define HB_DKIND_CONE    2u
#define HB_DKIND_FREE    3u

#define HB_GET_DKIND(f)  (((f) >> 2) & 0x03u)
#define HB_GET_NH(f)     (((f) >> 4) & 0x03u)
#define HB_GET_NAA(f)    (((f) >> 6) & 0x03u)

typedef struct {
    int32_t d_idx;   /* donor atom index (or col-1 atom in -N mode) */
    int32_t a_idx;   /* acceptor atom index (or col-2 atom in -N mode) */
    double  da;      /* D-A distance (A) */
    double  dha;     /* D-H-A angle (deg), -1.0 if unavailable */
    double  ha;      /* H-A distance (A), -1.0 if unavailable */
    double  haaa;    /* H-A-AA angle (deg), -1.0 if unavailable */
    double  daaa;    /* D-A-AA angle (deg), -1.0 if unavailable */
} HbHit;

typedef struct {
    double  d_max;      /* max D-A distance (default 3.9) */
    double  h_max;      /* max H-A distance (default 2.5) */
    double  dha_min;    /* min D-H-A angle deg (default 90.0) */
    double  haaa_min;   /* min H-A-AA angle deg (default 90.0) */
    double  daaa_min;   /* min D-A-AA angle deg (default 90.0) */
    int32_t nb_mode;    /* 0 = H-bond (.hb2), 1 = non-bonded (.nb2) */
} HbParams;

typedef struct {
    double  d_max;
    double  d_max_pad2;
    double  h_max;
    double  h_max_pad2;
    double  dha_min;
    double  haaa_min;
    double  daaa_min;
    double  cos_dha_pad;
    double  cos_haaa_pad;
    double  cos_daaa_pad;
    int32_t nb_mode;
} HbParamsPre;

HB_HD HbParamsPre hb_precompute_params(const HbParams *p) {
    const double DEG2RAD = 0.01745329251994329577;
    const double PAD = 1e-9;
    HbParamsPre out;
    out.d_max = p->d_max;
    double dpad = p->d_max + 1e-12;
    out.d_max_pad2 = dpad * dpad;
    out.h_max = p->h_max;
    double hpad = p->h_max + 1e-12;
    out.h_max_pad2 = hpad * hpad;
    out.dha_min = p->dha_min;
    out.haaa_min = p->haaa_min;
    out.daaa_min = p->daaa_min;
    out.cos_dha_pad = (p->dha_min <= 0.0) ? 2.0 : ((p->dha_min == 90.0) ? PAD : (cos(p->dha_min * DEG2RAD) + PAD));
    out.cos_haaa_pad = (p->haaa_min <= 0.0) ? 2.0 : ((p->haaa_min == 90.0) ? PAD : (cos(p->haaa_min * DEG2RAD) + PAD));
    out.cos_daaa_pad = (p->daaa_min <= 0.0) ? 2.0 : ((p->daaa_min == 90.0) ? PAD : (cos(p->daaa_min * DEG2RAD) + PAD));
    out.nb_mode = p->nb_mode;
    return out;
}

/* Pure IEEE-754 double-precision asin(z) for 0 <= z <= 0.5 using exact
 * 24-term Taylor series: sum_{k=0}^{24} c_k z^{2k+1}.
 * Uses ONLY +, -, *, / so CPU (-ffp-contract=off) and CUDA (--fmad=false)
 * produce 100% bit-identical results across all architectures. */
HB_HD double hb_asin_small(double z) {
    double z2 = z * z;
    double p = 2.0942704286299502e-03; /* k=24 */
    p = p * z2 + 2.2300375971110858e-03; /* k=23 */
    p = p * z2 + 2.3811974999416300e-03; /* k=22 */
    p = p * z2 + 2.5501711867649200e-03; /* k=21 */
    p = p * z2 + 2.7399527173957363e-03; /* k=20 */
    p = p * z2 + 2.9541928379592217e-03; /* k=19 */
    p = p * z2 + 3.1973558478152546e-03; /* k=18 */
    p = p * z2 + 3.4750265864488022e-03; /* k=17 */
    p = p * z2 + 3.7943485735920312e-03; /* k=16 */
    p = p * z2 + 4.1646529269473503e-03; /* k=15 */
    p = p * z2 + 4.5984276468112346e-03; /* k=14 */
    p = p * z2 + 5.1127029258852400e-03; /* k=13 */
    p = p * z2 + 5.7311035948236647e-03; /* k=12 */
    p = p * z2 + 6.4869713163795570e-03; /* k=11 */
    p = p * z2 + 7.4281579413019803e-03; /* k=10 */
    p = p * z2 + 8.6274238866886069e-03; /* k=9 */
    p = p * z2 + 1.0199375303527579e-02; /* k=8 */
    p = p * z2 + 1.2331592684369984e-02; /* k=7 */
    p = p * z2 + 1.5356445312500000e-02; /* k=6 */
    p = p * z2 + 1.9886363636363636e-02; /* k=5 */
    p = p * z2 + 2.7126736111111112e-02; /* k=4 */
    p = p * z2 + 4.0178571428571425e-02; /* k=3 */
    p = p * z2 + 7.5000000000000000e-02; /* k=2 */
    p = p * z2 + 1.6666666666666666e-01; /* k=1 */
    return z + z * (z2 * p);
}

HB_HD double hb_acos_deg(double c) {
    const double PI = 3.14159265358979323846;
    const double HALF_PI = 1.57079632679489661923;
    const double RAD2DEG = 57.29577951308232087680;
    if (c >= 1.0) return 0.0;
    if (c <= -1.0) return 180.0;
    double ac = (c < 0.0) ? -c : c;
    double rad;
    if (ac <= 0.5) {
        rad = HALF_PI - ((c < 0.0) ? -hb_asin_small(ac) : hb_asin_small(ac));
    } else {
        double s = sqrt(0.5 * (1.0 - ac));
        double a2 = 2.0 * hb_asin_small(s);
        rad = (c < 0.0) ? (PI - a2) : a2;
    }
    return rad * RAD2DEG;
}

/* Angle A-B-C in degrees (vertex at B). Returns -1.0 if degenerate. */
HB_HD double hb_angle_deg(
    double ax, double ay, double az,
    double bx, double by, double bz,
    double cx, double cy, double cz
) {
    double ux = ax - bx, uy = ay - by, uz = az - bz;
    double vx = cx - bx, vy = cy - by, vz = cz - bz;
    double lu2 = ux * ux + uy * uy + uz * uz;
    double lv2 = vx * vx + vy * vy + vz * vz;
    if (lu2 <= 1e-24 || lv2 <= 1e-24) return -1.0;
    double denom = sqrt(lu2 * lv2);
    if (denom <= 1e-24) return -1.0;
    double c = (ux * vx + uy * vy + uz * vz) / denom;
    return hb_acos_deg(c);
}

/* Fast cosine-gated angle A-B-C in degrees. Rejects early without hb_acos_deg
 * when the angle clearly fails min_deg (cos_reject = cos(min_deg) + eps).
 * Returns -2.0 on fast-reject, -1.0 if degenerate, or exact angle in degrees. */
HB_HD double hb_angle_deg_min(
    double ax, double ay, double az,
    double bx, double by, double bz,
    double cx, double cy, double cz,
    double cos_reject
) {
    double ux = ax - bx, uy = ay - by, uz = az - bz;
    double vx = cx - bx, vy = cy - by, vz = cz - bz;
    double lu2 = ux * ux + uy * uy + uz * uz;
    double lv2 = vx * vx + vy * vy + vz * vz;
    if (lu2 <= 1e-24 || lv2 <= 1e-24) return -1.0;
    double denom = sqrt(lu2 * lv2);
    if (denom <= 1e-24) return -1.0;
    double c = (ux * vx + uy * vy + uz * vz) / denom;
    if (c > cos_reject) return -2.0;
    return hb_acos_deg(c);
}

/* Fast exclusion check in sorted covalent exclusion slice [lo, hi). */
HB_HD int hb_is_excluded(const int32_t *excl_idx, int32_t lo, int32_t hi, int32_t target) {
    if (lo >= hi || target < excl_idx[lo] || target > excl_idx[hi - 1]) return 0;
    int32_t len = hi - lo;
    if (len <= 16) {
        for (int32_t k = lo; k < hi; ++k) {
            int32_t v = excl_idx[k];
            if (v >= target) return (v == target);
        }
        return 0;
    }
    while (lo < hi) {
        int32_t mid = lo + ((hi - lo) >> 1);
        int32_t v = excl_idx[mid];
        if (v == target) return 1;
        if (v < target) lo = mid + 1;
        else hi = mid;
    }
    return 0;
}

/* Compute cone-optimized H position for rotatable donor D toward acceptor A.
 * u = (ux, uy, uz) unit vector along DD->D; r_cos = r*cos(pi-theta), r_sin = r*sin(pi-theta). */
HB_HD void hb_cone_h(
    double dx, double dy, double dz,
    double ax, double ay, double az,
    double ux, double uy, double uz,
    double r_cos, double r_sin,
    double *hx_out, double *hy_out, double *hz_out
) {
    double vx = ax - dx, vy = ay - dy, vz = az - dz;
    double proj = vx * ux + vy * uy + vz * uz;
    double px = vx - proj * ux;
    double py = vy - proj * uy;
    double pz = vz - proj * uz;
    double lp2 = px * px + py * py + pz * pz;
    double wx, wy, wz;
    if (lp2 > 1e-24) {
        double inv = 1.0 / sqrt(lp2);
        wx = px * inv;
        wy = py * inv;
        wz = pz * inv;
    } else {
        /* Deterministic orthogonal fallback when A lies collinear with DD-D */
        double axu = (ux < 0.0) ? -ux : ux;
        double ayu = (uy < 0.0) ? -uy : uy;
        double rx, ry, rz;
        if (axu <= ayu) { rx = 1.0; ry = 0.0; rz = 0.0; }
        else            { rx = 0.0; ry = 1.0; rz = 0.0; }
        double dp = rx * ux + ry * uy + rz * uz;
        rx -= dp * ux; ry -= dp * uy; rz -= dp * uz;
        double inv = 1.0 / sqrt(rx * rx + ry * ry + rz * rz);
        wx = rx * inv; wy = ry * inv; wz = rz * inv;
    }
    *hx_out = dx + r_cos * ux + r_sin * wx;
    *hy_out = dy + r_cos * uy + r_sin * wy;
    *hz_out = dz + r_cos * uz + r_sin * wz;
}

/* Fast directed donor -> acceptor hydrogen bond evaluator using precomputed
 * squared cutoffs and cosine reject thresholds. Bit-exact with hb_eval_hbond_dir. */
HB_HD int hb_eval_hbond_dir_pre(
    int32_t d, int32_t a, double da,
    const double *x, const double *y, const double *z,
    const uint8_t *flags,
    const double *hx, const double *hy, const double *hz,
    const int32_t *aa0, const int32_t *aa1,
    const HbParamsPre *p,
    HbHit *out
) {
    uint8_t fd = flags[d];
    uint8_t fa = flags[a];
    if (!(fd & HB_FLAG_DONOR) || !(fa & HB_FLAG_ACCEPTOR)) return 0;

    double dx = x[d], dy = y[d], dz = z[d];
    double ax = x[a], ay = y[a], az = z[a];
    uint32_t n_aa = HB_GET_NAA(fa);

    double daaa_rep = -1.0;
    if (n_aa > 0) {
        int32_t k0 = aa0[a];
        double ang0 = hb_angle_deg_min(dx, dy, dz, ax, ay, az, x[k0], y[k0], z[k0], p->cos_daaa_pad);
        if (ang0 < p->daaa_min) return 0;
        daaa_rep = ang0;
        if (n_aa > 1) {
            int32_t k1 = aa1[a];
            double ang1 = hb_angle_deg_min(dx, dy, dz, ax, ay, az, x[k1], y[k1], z[k1], p->cos_daaa_pad);
            if (ang1 < p->daaa_min) return 0;
            if (ang1 < daaa_rep) daaa_rep = ang1;
        }
    }

    uint32_t dkind = HB_GET_DKIND(fd);
    if (dkind == HB_DKIND_FREE) {
        double free_dmax = p->h_max + 1.0;
        if (p->d_max < free_dmax) free_dmax = p->d_max;
        if (da > free_dmax) return 0;
        out->d_idx = d;
        out->a_idx = a;
        out->da    = da;
        out->dha   = -1.0;
        out->ha    = -1.0;
        out->haaa  = -1.0;
        out->daaa  = daaa_rep;
        return 1;
    }

    if (dkind == HB_DKIND_CONE) {
        int32_t b3 = d * 3;
        double hxp, hyp, hzp;
        hb_cone_h(dx, dy, dz, ax, ay, az,
                  hx[b3], hy[b3], hz[b3],
                  hx[b3 + 1], hy[b3 + 1],
                  &hxp, &hyp, &hzp);
        double dxh = hxp - ax, dyh = hyp - ay, dzh = hzp - az;
        double ha2 = dxh * dxh + dyh * dyh + dzh * dzh;
        if (ha2 > p->h_max_pad2) return 0;
        double ha = sqrt(ha2);
        if (ha > p->h_max) return 0;
        double dha = hb_angle_deg_min(dx, dy, dz, hxp, hyp, hzp, ax, ay, az, p->cos_dha_pad);
        if (dha < p->dha_min) return 0;
        double haaa_rep = -1.0;
        if (n_aa > 0) {
            int32_t k0 = aa0[a];
            double ang0 = hb_angle_deg_min(hxp, hyp, hzp, ax, ay, az, x[k0], y[k0], z[k0], p->cos_haaa_pad);
            if (ang0 < p->haaa_min) return 0;
            haaa_rep = ang0;
            if (n_aa > 1) {
                int32_t k1 = aa1[a];
                double ang1 = hb_angle_deg_min(hxp, hyp, hzp, ax, ay, az, x[k1], y[k1], z[k1], p->cos_haaa_pad);
                if (ang1 < p->haaa_min) return 0;
            }
        }
        out->d_idx = d;
        out->a_idx = a;
        out->da    = da;
        out->dha   = dha;
        out->ha    = ha;
        out->haaa  = haaa_rep;
        out->daaa  = daaa_rep;
        return 1;
    }

    uint32_t nh = HB_GET_NH(fd);
    int found = 0;
    double best_ha = 1e30;
    double best_dha = -1.0;
    double best_haaa = -1.0;
    int32_t b3 = d * 3;
    for (uint32_t k = 0; k < nh; ++k) {
        double hxp = hx[b3 + (int32_t)k];
        double hyp = hy[b3 + (int32_t)k];
        double hzp = hz[b3 + (int32_t)k];
        double dxh = hxp - ax, dyh = hyp - ay, dzh = hzp - az;
        double ha2 = dxh * dxh + dyh * dyh + dzh * dzh;
        if (ha2 > p->h_max_pad2) continue;
        double ha = sqrt(ha2);
        if (ha > p->h_max) continue;
        double dha = hb_angle_deg_min(dx, dy, dz, hxp, hyp, hzp, ax, ay, az, p->cos_dha_pad);
        if (dha < p->dha_min) continue;
        double haaa_rep = -1.0;
        if (n_aa > 0) {
            int32_t k0 = aa0[a];
            double ang0 = hb_angle_deg_min(hxp, hyp, hzp, ax, ay, az, x[k0], y[k0], z[k0], p->cos_haaa_pad);
            if (ang0 < p->haaa_min) continue;
            haaa_rep = ang0;
            if (n_aa > 1) {
                int32_t k1 = aa1[a];
                double ang1 = hb_angle_deg_min(hxp, hyp, hzp, ax, ay, az, x[k1], y[k1], z[k1], p->cos_haaa_pad);
                if (ang1 < p->haaa_min) continue;
            }
        }
        if (!found || ha < best_ha) {
            found = 1;
            best_ha = ha;
            best_dha = dha;
            best_haaa = haaa_rep;
        }
    }
    if (!found) return 0;
    out->d_idx = d;
    out->a_idx = a;
    out->da    = da;
    out->dha   = best_dha;
    out->ha    = best_ha;
    out->haaa  = best_haaa;
    out->daaa  = daaa_rep;
    return 1;
}

/* Evaluate directed donor -> acceptor hydrogen bond.
 * Returns 1 if valid H-bond (populating *out), 0 otherwise. */
HB_HD int hb_eval_hbond_dir(
    int32_t d, int32_t a, double da,
    const double *x, const double *y, const double *z,
    const uint8_t *flags,
    const double *hx, const double *hy, const double *hz,
    const int32_t *aa0, const int32_t *aa1,
    const HbParams *p,
    HbHit *out
) {
    uint8_t fd = flags[d];
    uint8_t fa = flags[a];
    if (!(fd & HB_FLAG_DONOR) || !(fa & HB_FLAG_ACCEPTOR)) return 0;

    double dx = x[d], dy = y[d], dz = z[d];
    double ax = x[a], ay = y[a], az = z[a];
    uint32_t n_aa = HB_GET_NAA(fa);

    /* Check D-A-AA angle(s) first (independent of H position) */
    double daaa_rep = -1.0;
    if (n_aa > 0) {
        int32_t k0 = aa0[a];
        double ang0 = hb_angle_deg(dx, dy, dz, ax, ay, az, x[k0], y[k0], z[k0]);
        if (ang0 < p->daaa_min) return 0;
        daaa_rep = ang0;
        if (n_aa > 1) {
            int32_t k1 = aa1[a];
            double ang1 = hb_angle_deg(dx, dy, dz, ax, ay, az, x[k1], y[k1], z[k1]);
            if (ang1 < p->daaa_min) return 0;
            if (ang1 < daaa_rep) daaa_rep = ang1;
        }
    }

    uint32_t dkind = HB_GET_DKIND(fd);
    if (dkind == HB_DKIND_FREE) {
        double free_dmax = p->h_max + 1.0;
        if (p->d_max < free_dmax) free_dmax = p->d_max;
        if (da > free_dmax) return 0;
        out->d_idx = d;
        out->a_idx = a;
        out->da    = da;
        out->dha   = -1.0;
        out->ha    = -1.0;
        out->haaa  = -1.0;
        out->daaa  = daaa_rep;
        return 1;
    }

    if (dkind == HB_DKIND_CONE) {
        int32_t b3 = d * 3;
        double hxp, hyp, hzp;
        hb_cone_h(dx, dy, dz, ax, ay, az,
                  hx[b3], hy[b3], hz[b3],
                  hx[b3 + 1], hy[b3 + 1],
                  &hxp, &hyp, &hzp);
        double dxh = hxp - ax, dyh = hyp - ay, dzh = hzp - az;
        double ha = sqrt(dxh * dxh + dyh * dyh + dzh * dzh);
        if (ha > p->h_max) return 0;
        double dha = hb_angle_deg(dx, dy, dz, hxp, hyp, hzp, ax, ay, az);
        if (dha < p->dha_min) return 0;
        double haaa_rep = -1.0;
        if (n_aa > 0) {
            int32_t k0 = aa0[a];
            double ang0 = hb_angle_deg(hxp, hyp, hzp, ax, ay, az, x[k0], y[k0], z[k0]);
            if (ang0 < p->haaa_min) return 0;
            haaa_rep = ang0;
            if (n_aa > 1) {
                int32_t k1 = aa1[a];
                double ang1 = hb_angle_deg(hxp, hyp, hzp, ax, ay, az, x[k1], y[k1], z[k1]);
                if (ang1 < p->haaa_min) return 0;
                /* Report primary antecedent angle when both pass, matching HBPLUS */
            }
        }
        out->d_idx = d;
        out->a_idx = a;
        out->da    = da;
        out->dha   = dha;
        out->ha    = ha;
        out->haaa  = haaa_rep;
        out->daaa  = daaa_rep;
        return 1;
    }

    /* HB_DKIND_FIXED: check each explicit/fixed H and take best (smallest H-A) passing */
    uint32_t nh = HB_GET_NH(fd);
    int found = 0;
    double best_ha = 1e30;
    double best_dha = -1.0;
    double best_haaa = -1.0;
    int32_t b3 = d * 3;
    for (uint32_t k = 0; k < nh; ++k) {
        double hxp = hx[b3 + (int32_t)k];
        double hyp = hy[b3 + (int32_t)k];
        double hzp = hz[b3 + (int32_t)k];
        double dxh = hxp - ax, dyh = hyp - ay, dzh = hzp - az;
        double ha = sqrt(dxh * dxh + dyh * dyh + dzh * dzh);
        if (ha > p->h_max) continue;
        double dha = hb_angle_deg(dx, dy, dz, hxp, hyp, hzp, ax, ay, az);
        if (dha < p->dha_min) continue;
        double haaa_rep = -1.0;
        if (n_aa > 0) {
            int32_t k0 = aa0[a];
            double ang0 = hb_angle_deg(hxp, hyp, hzp, ax, ay, az, x[k0], y[k0], z[k0]);
            if (ang0 < p->haaa_min) continue;
            haaa_rep = ang0;
            if (n_aa > 1) {
                int32_t k1 = aa1[a];
                double ang1 = hb_angle_deg(hxp, hyp, hzp, ax, ay, az, x[k1], y[k1], z[k1]);
                if (ang1 < p->haaa_min) continue;
            }
        }
        if (!found || ha < best_ha) {
            found = 1;
            best_ha = ha;
            best_dha = dha;
            best_haaa = haaa_rep;
        }
    }
    if (!found) return 0;
    out->d_idx = d;
    out->a_idx = a;
    out->da    = da;
    out->dha   = best_dha;
    out->ha    = best_ha;
    out->haaa  = best_haaa;
    out->daaa  = daaa_rep;
    return 1;
}

/* Evaluate non-bonded contact for unordered pair (i < j): col-1 = j, col-2 = i. */
HB_HD void hb_eval_nb_pair(
    int32_t i, int32_t j, double da,
    const double *x, const double *y, const double *z,
    const uint8_t *flags,
    const double *hx, const double *hy, const double *hz,
    const int32_t *aa0, const int32_t *aa1,
    HbHit *out
) {
    /* In HBPLUS -N mode, partner j > i is printed in col-1 ("DONOR") and i in col-2 ("ACCEPTOR"). */
    int32_t d = j;
    int32_t a = i;
    double dx = x[d], dy = y[d], dz = z[d];
    double ax = x[a], ay = y[a], az = z[a];
    uint8_t fd = flags[d];
    uint8_t fa = flags[a];
    uint32_t n_aa = HB_GET_NAA(fa);

    double daaa_rep = -1.0;
    if (n_aa > 0) {
        int32_t k0 = aa0[a];
        daaa_rep = hb_angle_deg(dx, dy, dz, ax, ay, az, x[k0], y[k0], z[k0]);
        if (n_aa > 1) {
            int32_t k1 = aa1[a];
            double ang1 = hb_angle_deg(dx, dy, dz, ax, ay, az, x[k1], y[k1], z[k1]);
            if (ang1 < daaa_rep) daaa_rep = ang1;
        }
    }

    double dha = -1.0, ha = -1.0, haaa_rep = -1.0;
    uint32_t dkind = HB_GET_DKIND(fd);
    if (dkind == HB_DKIND_CONE) {
        int32_t b3 = d * 3;
        double hxp, hyp, hzp;
        hb_cone_h(dx, dy, dz, ax, ay, az,
                  hx[b3], hy[b3], hz[b3],
                  hx[b3 + 1], hy[b3 + 1],
                  &hxp, &hyp, &hzp);
        double dxh = hxp - ax, dyh = hyp - ay, dzh = hzp - az;
        ha = sqrt(dxh * dxh + dyh * dyh + dzh * dzh);
        dha = hb_angle_deg(dx, dy, dz, hxp, hyp, hzp, ax, ay, az);
        if (n_aa > 0) {
            int32_t k0 = aa0[a];
            haaa_rep = hb_angle_deg(hxp, hyp, hzp, ax, ay, az, x[k0], y[k0], z[k0]);
        }
    } else if (dkind == HB_DKIND_FIXED) {
        uint32_t nh = HB_GET_NH(fd);
        double best_ha2 = 1e60;
        int32_t best_k = -1;
        int32_t b3 = d * 3;
        for (uint32_t k = 0; k < nh; ++k) {
            double hxp = hx[b3 + (int32_t)k];
            double hyp = hy[b3 + (int32_t)k];
            double hzp = hz[b3 + (int32_t)k];
            double dxh = hxp - ax, dyh = hyp - ay, dzh = hzp - az;
            double cand_ha2 = dxh * dxh + dyh * dyh + dzh * dzh;
            if (cand_ha2 < best_ha2) {
                best_ha2 = cand_ha2;
                best_k = (int32_t)k;
            }
        }
        if (best_k >= 0) {
            double hxp = hx[b3 + best_k];
            double hyp = hy[b3 + best_k];
            double hzp = hz[b3 + best_k];
            ha = sqrt(best_ha2);
            dha = hb_angle_deg(dx, dy, dz, hxp, hyp, hzp, ax, ay, az);
            if (n_aa > 0) {
                int32_t k0 = aa0[a];
                haaa_rep = hb_angle_deg(hxp, hyp, hzp, ax, ay, az, x[k0], y[k0], z[k0]);
            }
        }
    }

    out->d_idx = d;
    out->a_idx = a;
    out->da    = da;
    out->dha   = dha;
    out->ha    = ha;
    out->haaa  = haaa_rep;
    out->daaa  = daaa_rep;
}

/* Process a candidate pair (a_orig, b_orig) that passed float32 dist2 screening.
 * Appends 0, 1, or 2 hits to out_buf (up to out_cap). Returns number of hits emitted. */
HB_HD int hb_eval_candidate_pair(
    int32_t a_orig, int32_t b_orig,
    const double *x, const double *y, const double *z,
    const uint8_t *flags,
    const double *hx, const double *hy, const double *hz,
    const int32_t *aa0, const int32_t *aa1,
    const int32_t *excl_off, const int32_t *excl_idx,
    const HbParams *p,
    HbHit *tmp_hits
) {
    int32_t lo = (a_orig < b_orig) ? a_orig : b_orig;
    int32_t hi = (a_orig < b_orig) ? b_orig : a_orig;
    if (lo == hi) return 0;

    /* Fast role reject before f64 sqrt/exclusion check in H-bond mode */
    if (!p->nb_mode) {
        uint8_t fl = flags[lo], fh = flags[hi];
        int can_lh = ((fl & HB_FLAG_DONOR) && (fh & HB_FLAG_ACCEPTOR));
        int can_hl = ((fh & HB_FLAG_DONOR) && (fl & HB_FLAG_ACCEPTOR));
        if (!can_lh && !can_hl) return 0;
    }

    double dx = x[lo] - x[hi];
    double dy = y[lo] - y[hi];
    double dz = z[lo] - z[hi];
    double da2 = dx * dx + dy * dy + dz * dz;
    double dpad = p->d_max + 1e-12;
    if (da2 > dpad * dpad) return 0;

    if (hb_is_excluded(excl_idx, excl_off[lo], excl_off[lo + 1], hi)) return 0;

    double da = sqrt(da2);
    if (da > p->d_max) return 0;

    if (p->nb_mode) {
        hb_eval_nb_pair(lo, hi, da, x, y, z, flags, hx, hy, hz, aa0, aa1, &tmp_hits[0]);
        return 1;
    }

    int n = 0;
    if (hb_eval_hbond_dir(lo, hi, da, x, y, z, flags, hx, hy, hz, aa0, aa1, p, &tmp_hits[n])) {
        ++n;
    }
    if (hb_eval_hbond_dir(hi, lo, da, x, y, z, flags, hx, hy, hz, aa0, aa1, p, &tmp_hits[n])) {
        ++n;
    }
    return n;
}

#endif /* HB_GEOM_H */
