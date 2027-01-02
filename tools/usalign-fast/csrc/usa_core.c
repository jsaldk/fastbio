/* Clean-room C11 structural alignment engine for usalign-fast.
 * Implements the published US-align / TM-align / RNA-align algorithms
 * (Zhang et al. 2022 Nature Methods; Zhang & Skolnick 2005 NAR; Gong et al. 2019)
 * with strict IEEE-754 float32 scoring/DP and double Kabsch superposition,
 * matching the CUDA GPU backend 100% bit-for-bit. */
#include "usa.h"
#include "usa_u3b.h"
#include "usa_simd.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#define USA_MEMO_BITS 11
#define USA_MEMO_CAP (1 << USA_MEMO_BITS)

#define USA_DPC_SLOTS 512
#define USA_DPC_MAX_ENT 192

struct usa_memo_ent {
    uint64_t k1, k2;
    uint32_t gen;
    int it;
};

struct usa_dpc_ent {
    uint64_t h1, h2;
    int32_t inv_off;
    int32_t max_rem[2];
    float tm;
    double u[3][3];
    double t[3];
};

struct usa_dpc_slot {
    uint32_t gen;
    uint16_t ent_idx;
};

struct usa_ws {
    int cap1, cap2, capn;
    int dp_bits_isa;
    float *dp_scratch;
    uint8_t *dp_bits;
    float *rxr, *ryr, *rzr;
    int *invmap, *invmap0, *invmap_best, *invmap_tmp;
    int *sec1, *sec2;
    float *xa, *ya, *za, *xb, *yb, *zb;
    double *a_dbl, *b_dbl, *xy_dbl;
    float *dis2_buf;
    int *i_ali, *k_ali;
    struct usa_memo_ent *memo;
    uint32_t memo_gen;
    struct usa_dpc_slot *dpc_slots;
    struct usa_dpc_ent *dpc_ents;
    int *dpc_inv;
    int dpc_cap_ents;
    int dpc_n;
    uint32_t dpc_gen;
};

/* ------------------------------------------------------------------------ */
/* SIMD dispatch                                                            */
/* ------------------------------------------------------------------------ */
static void usa_dp_scalar(const usa_dp_args *a);

static int g_isa_resolved = 0;
static int g_isa_level = 0; /* 0=scalar, 2=avx2, 3=avx512 */

static void resolve_isa(void)
{
    if (__atomic_load_n(&g_isa_resolved, __ATOMIC_ACQUIRE)) return;
    int lvl = 0;
    const char *env = getenv("USALIGN_FAST_ISA");
    if (env && env[0]) {
        if (strcmp(env, "scalar") == 0) { lvl = 0; goto done; }
        if (strcmp(env, "avx2") == 0) { lvl = 2; goto done; }
        if (strcmp(env, "avx512") == 0) { lvl = 3; goto done; }
    }
#if defined(__x86_64__)
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx512f") &&
        __builtin_cpu_supports("avx512bw") &&
        __builtin_cpu_supports("avx512vl") &&
        __builtin_cpu_supports("avx512dq") &&
        __builtin_cpu_supports("avx2")) {
        lvl = 3;
    } else if (__builtin_cpu_supports("avx2")) {
        lvl = 2;
    } else {
        lvl = 0;
    }
#else
    lvl = 0;
#endif
done:
    __atomic_store_n(&g_isa_level, lvl, __ATOMIC_RELAXED);
    __atomic_store_n(&g_isa_resolved, 1, __ATOMIC_RELEASE);
}

static inline int current_isa(void)
{
    resolve_isa();
    return __atomic_load_n(&g_isa_level, __ATOMIC_RELAXED);
}

const char *usa_simd_name(void)
{
    int lvl = current_isa();
    if (lvl == 3) return "avx512";
    if (lvl == 2) return "avx2";
    return "scalar";
}

static inline void run_dp(const usa_dp_args *a)
{
    int lvl = current_isa();
    if (lvl == 3) usa_dp_avx512(a);
    else if (lvl == 2) usa_dp_avx2(a);
    else usa_dp_scalar(a);
}

/* ------------------------------------------------------------------------ */
/* Exact d0(L) and per-pair parameters                                      */
/* ------------------------------------------------------------------------ */
float usa_d0(float L, int is_rna)
{
    if (is_rna) {
        if (L >= 30.0f) {
            float v = 0.6f * sqrtf(L - 0.5f) - 2.5f;
            return v > 0.3f ? v : 0.3f;
        }
        if (L >= 24.0f) return 0.7f;
        if (L >= 20.0f) return 0.6f;
        if (L >= 16.0f) return 0.5f;
        if (L >= 12.0f) return 0.4f;
        return 0.3f;
    } else {
        if (L > 21.0f) {
            float v = 1.24f * cbrtf(L - 15.0f) - 1.8f;
            return v > 0.5f ? v : 0.5f;
        }
        return 0.5f;
    }
}

void usa_pair_params(int n1, int n2, const usa_opts *o, float *P)
{
    int lmin = n1 < n2 ? n1 : n2;
    int is_rna = o ? o->is_rna : 0;
    float d0_min = is_rna ? 0.3f : 0.5f;
    float d0 = usa_d0((float)lmin, is_rna);
    if (d0 < d0_min) d0 = d0_min;
    float d00 = d0;
    if (d00 > 8.0f) d00 = 8.0f;
    float d00_floor = is_rna ? (lmin < 30 ? 1.0f : 2.5f) : 4.5f;
    if (d00 < d00_floor) d00 = d00_floor;
    float d8 = 1.5f * powf((float)(lmin > 1 ? lmin : 1), 0.3f) + 3.5f;

    P[USA_P_D0] = d0;
    P[USA_P_D0MIN] = d0_min;
    P[USA_P_D00] = d00;
    P[USA_P_D002] = d00 * d00;
    P[USA_P_D8] = d8;
    P[USA_P_ANSEQ] = (float)lmin;
    P[USA_P_D0_1] = usa_d0((float)n1, is_rna);
    P[USA_P_D0_2] = usa_d0((float)n2, is_rna);
    float an_ave = 0.5f * ((float)n1 + (float)n2);
    P[USA_P_AN_AVE] = an_ave;
    P[USA_P_D0_AVE] = usa_d0(an_ave, is_rna);
    float an_fix = (o && o->fix && o->l_fix > 0.0f) ? o->l_fix : (float)n2;
    P[USA_P_AN_FIX] = an_fix;
    P[USA_P_D0_FIX] = usa_d0(an_fix, is_rna);
}

/* ------------------------------------------------------------------------ */
/* Workspace lifecycle                                                      */
/* ------------------------------------------------------------------------ */
usa_ws *usa_ws_new(void)
{
    return (usa_ws *)calloc(1, sizeof(usa_ws));
}

static void ws_free_arrays(usa_ws *w)
{
    free(w->dp_scratch); free(w->dp_bits);
    free(w->rxr); free(w->ryr); free(w->rzr);
    free(w->invmap); free(w->invmap0); free(w->invmap_best); free(w->invmap_tmp);
    free(w->sec1); free(w->sec2);
    free(w->xa); free(w->ya); free(w->za);
    free(w->xb); free(w->yb); free(w->zb);
    free(w->a_dbl); free(w->b_dbl); free(w->xy_dbl);
    free(w->dis2_buf);
    free(w->i_ali); free(w->k_ali);
    free(w->memo);
    free(w->dpc_slots); free(w->dpc_ents); free(w->dpc_inv);
}

void usa_ws_free(usa_ws *w)
{
    if (!w) return;
    ws_free_arrays(w);
    free(w);
}

static void *xcalloc(size_t n, size_t s)
{
    void *p = calloc(n ? n : 1, s);
    if (!p) abort();
    return p;
}

static void ws_reserve(usa_ws *w, int n1, int n2)
{
    int isa = current_isa();
    int nm = (n1 > n2 ? n1 : n2) + 8;
    if (n1 <= w->cap1 && n2 <= w->cap2 && nm <= w->capn && w->dp_bits && w->dp_bits_isa == isa) return;
    ws_free_arrays(w);
    int c1 = n1 > w->cap1 ? n1 : w->cap1;
    int c2 = n2 > w->cap2 ? n2 : w->cap2;
    int cn = (c1 > c2 ? c1 : c2) + 8;
    w->cap1 = c1; w->cap2 = c2; w->capn = cn;
    w->dp_bits_isa = isa;
    w->dp_scratch = (float *)xcalloc(8 * ((size_t)c1 + 64), sizeof(float));
    size_t bits_bytes;
    if (isa == 3) {
        size_t nb = ((size_t)c2 + 15) / 16;
        bits_bytes = 2 * nb * ((size_t)c1 + 16) * 2;
    } else if (isa == 2) {
        size_t nb = ((size_t)c2 + 7) / 8;
        bits_bytes = 2 * nb * ((size_t)c1 + 8);
    } else {
        bits_bytes = 2 * (size_t)(c1 + 1) * (size_t)(c2 + 1);
    }
    w->dp_bits = (uint8_t *)xcalloc(bits_bytes, 1);
    w->rxr = (float *)xcalloc((size_t)c1 + 4, sizeof(float));
    w->ryr = (float *)xcalloc((size_t)c1 + 4, sizeof(float));
    w->rzr = (float *)xcalloc((size_t)c1 + 4, sizeof(float));
#define A(f, T) w->f = (T *)xcalloc((size_t)cn + 2, sizeof(T))
    A(invmap, int); A(invmap0, int); A(invmap_best, int); A(invmap_tmp, int);
    A(sec1, int); A(sec2, int);
    A(xa, float); A(ya, float); A(za, float);
    A(xb, float); A(yb, float); A(zb, float);
    A(dis2_buf, float);
    A(k_ali, int);
#undef A
    w->i_ali = (int *)xcalloc((size_t)cn + 16, sizeof(int));
    w->a_dbl = (double *)xcalloc(4 * ((size_t)c1 + 2), sizeof(double));
    w->b_dbl = (double *)xcalloc(4 * ((size_t)c2 + 2), sizeof(double));
    w->xy_dbl = (double *)xcalloc(8 * ((size_t)cn + 2), sizeof(double));
    w->memo = (struct usa_memo_ent *)xcalloc(USA_MEMO_CAP, sizeof(struct usa_memo_ent));
    w->memo_gen = 0;
    int cap_ents = (c2 > 0) ? (int)((262144u) / ((size_t)c2 * sizeof(int))) : USA_DPC_MAX_ENT;
    if (cap_ents > USA_DPC_MAX_ENT) cap_ents = USA_DPC_MAX_ENT;
    if (cap_ents < 32) cap_ents = 32;
    w->dpc_cap_ents = cap_ents;
    w->dpc_slots = (struct usa_dpc_slot *)xcalloc(USA_DPC_SLOTS, sizeof(struct usa_dpc_slot));
    w->dpc_ents = (struct usa_dpc_ent *)xcalloc((size_t)cap_ents, sizeof(struct usa_dpc_ent));
    w->dpc_inv = (int *)xcalloc((size_t)cap_ents * (size_t)(c2 > 0 ? c2 : 1), sizeof(int));
    w->dpc_n = 0;
    w->dpc_gen = 0;
}

/* ------------------------------------------------------------------------ */
/* Scalar DP (strictly bit-identical to AVX2, AVX-512, and CUDA DP)         */
/* ------------------------------------------------------------------------ */
static void usa_dp_scalar(const usa_dp_args *a)
{
    const int n1 = a->n1, n2 = a->n2;
    const float gap = a->gap;
    const float rc = a->rc;
    const int mode = a->implicit;
    float *val_prev = a->scratch;
    float *val_curr = val_prev + (n1 + 2);
    uint8_t *dir_prev = (uint8_t *)(val_curr + (n1 + 2));
    uint8_t *dir_curr = dir_prev + (n1 + 2);
    size_t stride = (size_t)(n1 + 1);
    uint8_t *dmat = a->bits;
    uint8_t *vmat = a->bits + (size_t)(n2 + 1) * stride;

    for (int i = 0; i <= n1; i++) {
        val_prev[i] = 0.0f;
        dir_prev[i] = 0;
    }
    for (int j = 1; j <= n2; j++) {
        val_curr[0] = 0.0f;
        dir_curr[0] = 0;
        const float x2j = (mode == 1 || mode == 3) ? a->x2[j] : 0.0f;
        const float y2j = (mode == 1 || mode == 3) ? a->y2[j] : 0.0f;
        const float z2j = (mode == 1 || mode == 3) ? a->z2[j] : 0.0f;
        const int s2j = (mode == 2 || mode == 3) ? a->sec2[j] : 0;
        uint8_t *dcol = dmat + (size_t)j * stride;
        uint8_t *vcol = vmat + (size_t)j * stride;
        for (int i = 1; i <= n1; i++) {
            float S;
            if (mode == 1) {
                float dx = a->xr[i] - x2j;
                float dy = a->yr[i] - y2j;
                float dz = a->zr[i] - z2j;
                float dd = (dx * dx + dy * dy) + dz * dz;
                S = 1.0f / (dd * rc + 1.0f);
            } else if (mode == 2) {
                S = (a->sec1[i] == s2j) ? 1.0f : 0.0f;
            } else {
                float dx = a->xr[i] - x2j;
                float dy = a->yr[i] - y2j;
                float dz = a->zr[i] - z2j;
                float dd = (dx * dx + dy * dy) + dz * dz;
                S = 1.0f / (dd * rc + 1.0f);
                if (a->sec1[i] == s2j) S = S + 0.5f;
            }
            float D = val_prev[i - 1] + S;
            float H = dir_curr[i - 1] ? (val_curr[i - 1] + gap) : val_curr[i - 1];
            float V = dir_prev[i] ? (val_prev[i] + gap) : val_prev[i];
            int path = (D >= H) && (D >= V);
            int vge = (V >= H);
            float val = path ? D : (vge ? V : H);
            dcol[i] = (uint8_t)path;
            vcol[i] = (uint8_t)vge;
            val_curr[i] = val;
            dir_curr[i] = (uint8_t)path;
        }
        float *tv = val_prev; val_prev = val_curr; val_curr = tv;
        uint8_t *td = dir_prev; dir_prev = dir_curr; dir_curr = td;
    }

    int *invmap = a->invmap;
    for (int j = 1; j <= n2; j++) invmap[j] = -1;
    int i = n1, j = n2;
    while (i > 0 && j > 0) {
        size_t off = (size_t)j * stride + (size_t)i;
        if (dmat[off]) {
            invmap[j] = i;
            i--; j--;
        } else if (vmat[off]) {
            j--;
        } else {
            i--;
        }
    }
}

/* ------------------------------------------------------------------------ */
/* Kabsch u3b & geometry helpers                                            */
/* ------------------------------------------------------------------------ */
static inline float rotx(const double u[3][3], const double t[3], int r, float x, float y, float z)
{
    return (float)(((u[r][0] * (double)x + u[r][1] * (double)y) + t[r]) + u[r][2] * (double)z);
}

static inline float dist2f(float ax, float ay, float az, float bx, float by, float bz)
{
    float dx = ax - bx, dy = ay - by, dz = az - bz;
    return (dx * dx + dy * dy) + dz * dz;
}

static inline float rot_score_d8(int n,
                                 const float *ax, const float *ay, const float *az,
                                 const float *bx, const float *by, const float *bz,
                                 const double u[3][3], const double t[3],
                                 float rc, float d82)
{
    int lvl = current_isa();
    if (lvl == 3) {
        return usa_rot_score_d8_avx512(n, ax, ay, az, bx, by, bz, u, t, rc, d82);
    } else if (lvl == 2) {
        return usa_rot_score_d8_avx2(n, ax, ay, az, bx, by, bz, u, t, rc, d82);
    } else {
        float sc = 0.0f;
        for (int k = 0; k < n; k++) {
            float rx = rotx(u, t, 0, ax[k], ay[k], az[k]);
            float ry = rotx(u, t, 1, ax[k], ay[k], az[k]);
            float rz = rotx(u, t, 2, ax[k], ay[k], az[k]);
            float d2 = dist2f(rx, ry, rz, bx[k], by[k], bz[k]);
            if (d2 <= d82) sc = sc + (1.0f / (d2 * rc + 1.0f));
        }
        return sc;
    }
}

static inline float rot_score_tm(int n,
                                 const float *ax, const float *ay, const float *az,
                                 const float *bx, const float *by, const float *bz,
                                 const double u[3][3], const double t[3],
                                 float rc, float d_tmp2, float d82, int use_d8,
                                 float *dis2_out, int *ia_out, int *n_cut_out)
{
    int lvl = current_isa();
    if (lvl == 3) {
        return usa_rot_score_tm_avx512(n, ax, ay, az, bx, by, bz, u, t, rc, d_tmp2, d82, use_d8, dis2_out, ia_out, n_cut_out);
    } else if (lvl == 2) {
        return usa_rot_score_tm_avx2(n, ax, ay, az, bx, by, bz, u, t, rc, d_tmp2, d82, use_d8, dis2_out, ia_out, n_cut_out);
    } else {
        int n_cut = 0;
        float sc = 0.0f;
        for (int k = 0; k < n; k++) {
            float rx = rotx(u, t, 0, ax[k], ay[k], az[k]);
            float ry = rotx(u, t, 1, ax[k], ay[k], az[k]);
            float rz = rotx(u, t, 2, ax[k], ay[k], az[k]);
            float d2 = dist2f(rx, ry, rz, bx[k], by[k], bz[k]);
            dis2_out[k] = d2;
            if (d2 < d_tmp2) ia_out[++n_cut] = k + 1;
            if (!use_d8 || d2 <= d82) sc = sc + (1.0f / (d2 * rc + 1.0f));
        }
        *n_cut_out = n_cut;
        return sc;
    }
}

static inline void u3b_from_arrays(const float *restrict ax, const float *restrict ay, const float *restrict az,
                                   const float *restrict bx, const float *restrict by, const float *restrict bz,
                                   const int *restrict idx, int offa, int offb, int n, int mode,
                                   double *rms, double u[3][3], double t[3])
{
    usa_u3b_sums S;
    memset(&S, 0, sizeof(S));
    double e0 = 0.0;
    if (n >= 1) {
        double s1x = 0, s1y = 0, s1z = 0, s2x = 0, s2y = 0, s2z = 0;
        double sxx = 0, sxy = 0, sxz = 0, syx = 0, syy = 0, syz = 0, szx = 0, szy = 0, szz = 0;
        if (!idx) {
            const float *restrict pax = ax + offa;
            const float *restrict pay = ay + offa;
            const float *restrict paz = az + offa;
            const float *restrict pbx = bx + offb;
            const float *restrict pby = by + offb;
            const float *restrict pbz = bz + offb;
            for (int m = 0; m < n; m++) {
                double c1x = (double)pax[m], c1y = (double)pay[m], c1z = (double)paz[m];
                double c2x = (double)pbx[m], c2y = (double)pby[m], c2z = (double)pbz[m];
                s1x += c1x; s1y += c1y; s1z += c1z;
                s2x += c2x; s2y += c2y; s2z += c2z;
                sxx += c1x * c2x; sxy += c1x * c2y; sxz += c1x * c2z;
                syx += c1y * c2x; syy += c1y * c2y; syz += c1y * c2z;
                szx += c1z * c2x; szy += c1z * c2y; szz += c1z * c2z;
            }
        } else {
            for (int m = 0; m < n; m++) {
                int i = idx[m];
                double c1x = (double)ax[i], c1y = (double)ay[i], c1z = (double)az[i];
                double c2x = (double)bx[i], c2y = (double)by[i], c2z = (double)bz[i];
                s1x += c1x; s1y += c1y; s1z += c1z;
                s2x += c2x; s2y += c2y; s2z += c2z;
                sxx += c1x * c2x; sxy += c1x * c2y; sxz += c1x * c2z;
                syx += c1y * c2x; syy += c1y * c2y; syz += c1y * c2z;
                szx += c1z * c2x; szy += c1z * c2y; szz += c1z * c2z;
            }
        }
        S.s1x = s1x; S.s1y = s1y; S.s1z = s1z;
        S.s2x = s2x; S.s2y = s2y; S.s2z = s2z;
        S.sxx = sxx; S.sxy = sxy; S.sxz = sxz;
        S.syx = syx; S.syy = syy; S.syz = syz;
        S.szx = szx; S.szy = szy; S.szz = szz;
        if (mode == 0 || mode == 2) {
            double rn = 1.0 / (double)n;
            double xc0 = s1x * rn, xc1 = s1y * rn, xc2 = s1z * rn;
            double yc0 = s2x * rn, yc1 = s2y * rn, yc2 = s2z * rn;
            if (!idx) {
                for (int m = 0; m < n; m++) {
                    double qx = (double)ax[offa + m] - xc0, qy = (double)ay[offa + m] - xc1, qz = (double)az[offa + m] - xc2;
                    double px = (double)bx[offb + m] - yc0, py = (double)by[offb + m] - yc1, pz = (double)bz[offb + m] - yc2;
                    e0 += qz * qz; e0 += pz * pz;
                    e0 += qx * qx; e0 += px * px;
                    e0 += qy * qy; e0 += py * py;
                }
            } else {
                for (int m = 0; m < n; m++) {
                    int i = idx[m];
                    double qx = (double)ax[i] - xc0, qy = (double)ay[i] - xc1, qz = (double)az[i] - xc2;
                    double px = (double)bx[i] - yc0, py = (double)by[i] - yc1, pz = (double)bz[i] - yc2;
                    e0 += qz * qz; e0 += pz * pz;
                    e0 += qx * qx; e0 += px * px;
                    e0 += qy * qy; e0 += py * py;
                }
            }
        }
    }
    usa_u3b_finish(&S, n, mode, e0, rms, u, t);
}

void usa_u3b(const double *x, const double *y, int n, int mode, double *rms,
             double u[3][3], double t[3])
{
    usa_u3b_sums S;
    memset(&S, 0, sizeof(S));
    double e0 = 0.0;
    if (n >= 1) {
        for (int m = 0; m < n; m++) {
            double c1x = x[3 * m], c1y = x[3 * m + 1], c1z = x[3 * m + 2];
            double c2x = y[3 * m], c2y = y[3 * m + 1], c2z = y[3 * m + 2];
            S.s1x += c1x; S.s1y += c1y; S.s1z += c1z;
            S.s2x += c2x; S.s2y += c2y; S.s2z += c2z;
            S.sxx += c1x * c2x; S.sxy += c1x * c2y; S.sxz += c1x * c2z;
            S.syx += c1y * c2x; S.syy += c1y * c2y; S.syz += c1y * c2z;
            S.szx += c1z * c2x; S.szy += c1z * c2y; S.szz += c1z * c2z;
        }
        if (mode == 0 || mode == 2) {
            double rn = 1.0 / (double)n;
            double xc0 = S.s1x * rn, xc1 = S.s1y * rn, xc2 = S.s1z * rn;
            double yc0 = S.s2x * rn, yc1 = S.s2y * rn, yc2 = S.s2z * rn;
            for (int m = 0; m < n; m++) {
                double qx = x[3 * m] - xc0, qy = x[3 * m + 1] - xc1, qz = x[3 * m + 2] - xc2;
                double px = y[3 * m] - yc0, py = y[3 * m + 1] - yc1, pz = y[3 * m + 2] - yc2;
                e0 += qz * qz; e0 += pz * pz;
                e0 += qx * qx; e0 += px * px;
                e0 += qy * qy; e0 += py * py;
            }
        }
    }
    usa_u3b_finish(&S, n, mode, e0, rms, u, t);
}

/* ------------------------------------------------------------------------ */
/* Secondary structure assignment (Protein CA & RNA C3')                    */
/* ------------------------------------------------------------------------ */
static inline float pdist(const float *x, const float *y, const float *z, int i, int j)
{
    return sqrtf(dist2f(x[i], y[i], z[i], x[j], y[j], z[j]));
}

static void make_sec(const float *x, const float *y, const float *z, int n, int is_rna, int *sec)
{
    for (int i = 1; i <= n; i++) sec[i] = 1;
    if (n < 5) return;
    if (!is_rna) {
        for (int i = 3; i <= n - 2; i++) {
            float d13 = pdist(x, y, z, i - 2, i);
            float d14 = pdist(x, y, z, i - 2, i + 1);
            float d15 = pdist(x, y, z, i - 2, i + 2);
            float d24 = pdist(x, y, z, i - 1, i + 1);
            float d25 = pdist(x, y, z, i - 1, i + 2);
            float d35 = pdist(x, y, z, i, i + 2);
            float delta = 2.1f;
            if (fabsf(d15 - 6.37f) < delta && fabsf(d14 - 5.18f) < delta &&
                fabsf(d25 - 5.18f) < delta && fabsf(d13 - 5.45f) < delta &&
                fabsf(d24 - 5.45f) < delta && fabsf(d35 - 5.45f) < delta) {
                sec[i] = 2; /* helix */
            } else {
                delta = 1.42f;
                if (fabsf(d15 - 13.0f) < delta && fabsf(d14 - 10.4f) < delta &&
                    fabsf(d25 - 10.4f) < delta && fabsf(d13 - 6.1f) < delta &&
                    fabsf(d24 - 6.1f) < delta && fabsf(d35 - 6.1f) < delta) {
                    sec[i] = 4; /* strand */
                } else if (d15 < 8.0f) {
                    sec[i] = 3; /* turn */
                }
            }
        }
        /* smooth single-residue helix/strand islands */
        for (int i = 3; i <= n - 2; i++) {
            if (sec[i] == 2 || sec[i] == 4) {
                if (sec[i - 1] != sec[i] && sec[i + 1] != sec[i]) sec[i] = 1;
            }
        }
    } else {
        /* RNA C3'-C3' local A-form geometry */
        for (int i = 3; i <= n - 2; i++) {
            float d13 = pdist(x, y, z, i - 2, i);
            float d24 = pdist(x, y, z, i - 1, i + 1);
            float d35 = pdist(x, y, z, i, i + 2);
            float d14 = pdist(x, y, z, i - 2, i + 1);
            float d25 = pdist(x, y, z, i - 1, i + 2);
            if (fabsf(d13 - 10.2f) < 2.2f && fabsf(d24 - 10.2f) < 2.2f &&
                fabsf(d35 - 10.2f) < 2.2f && fabsf(d14 - 14.2f) < 3.0f &&
                fabsf(d25 - 14.2f) < 3.0f) {
                sec[i] = 2; /* A-form stem */
            }
        }
    }
}

static inline void u3b_finish_from_15(const double s15[15], int n, double *rms,
                                      double u[3][3], double t[3])
{
    usa_u3b_sums S;
    S.s1x = s15[0];  S.s1y = s15[1];  S.s1z = s15[2];
    S.s2x = s15[3];  S.s2y = s15[4];  S.s2z = s15[5];
    S.sxx = s15[6];  S.sxy = s15[7];  S.sxz = s15[8];
    S.syx = s15[9];  S.syy = s15[10]; S.syz = s15[11];
    S.szx = s15[12]; S.szy = s15[13]; S.szz = s15[14];
    usa_u3b_finish(&S, n, 1, 0.0, rms, u, t);
}

static inline void u3b_mode1_packed(const usa_ws *w, const int *idx, int start, int n,
                                    double *rms, double u[3][3], double t[3])
{
    if (current_isa() >= 2 && n >= 1) {
        double s15[15];
        usa_u3b_sums_packed_avx2(w->xy_dbl, idx, start, n, s15);
        u3b_finish_from_15(s15, n, rms, u, t);
    } else {
        u3b_from_arrays(w->xa, w->ya, w->za, w->xb, w->yb, w->zb, idx, start, start, n, 1, rms, u, t);
    }
}

static inline void u3b_mode1_ab(const usa_ws *w, const usa_chain *a, const usa_chain *b,
                                int offa, int offb, int n,
                                double *rms, double u[3][3], double t[3])
{
    if (current_isa() >= 2 && n >= 1) {
        double s15[15];
        usa_u3b_sums_ab_avx2(w->a_dbl + (size_t)offa * 4, w->b_dbl + (size_t)offb * 4, n, s15);
        u3b_finish_from_15(s15, n, rms, u, t);
    } else {
        u3b_from_arrays(a->x, a->y, a->z, b->x, b->y, b->z, NULL, offa, offb, n, 1, rms, u, t);
    }
}

/* ------------------------------------------------------------------------ */
/* Trajectory memoization (exact pruning with convergence propagation)      */
/* ------------------------------------------------------------------------ */
static inline uint64_t mix64(uint64_t h)
{
    h ^= h >> 33; h *= 0xff51afd7ed558ccdULL;
    h ^= h >> 33; h *= 0xc4ceb9fe1a85ec53ULL;
    h ^= h >> 33;
    return h;
}

/* Returns:
 *   0: visit state (stored/updated entry pointer returned in *ent_out)
 *   1: prune (already visited at <= it, not known converged)
 *   2: prune (already converged, i.e., e->it == 0) */
static int memo_visit(usa_ws *w, const int *k_ali, int ka, int it, struct usa_memo_ent **ent_out)
{
    uint64_t h1 = 0x243F6A8885A308D3ULL ^ (uint64_t)ka;
    uint64_t h2 = 0x13198A2E03707344ULL + (uint64_t)ka;
    for (int q = 0; q < ka; q++) {
        uint64_t v = (uint64_t)(uint32_t)k_ali[q];
        h1 = (h1 ^ v) * 0x9e3779b97f4a7c15ULL;
        h2 = (h2 + v) * 0xbf58476d1ce4e5b9ULL;
    }
    h1 = mix64(h1);
    h2 = mix64(h2);
    unsigned mask = USA_MEMO_CAP - 1;
    unsigned slot = (unsigned)h1 & mask;
    for (int probe = 0; probe < 8; probe++) {
        struct usa_memo_ent *e = &w->memo[(slot + (unsigned)probe) & mask];
        if (e->gen != w->memo_gen) {
            e->gen = w->memo_gen; e->k1 = h1; e->k2 = h2; e->it = it;
            *ent_out = e;
            return 0;
        }
        if (e->k1 == h1 && e->k2 == h2) {
            *ent_out = e;
            if (e->it == 0) return 2;
            if (it >= e->it) return 1;
            e->it = it;
            return 0;
        }
    }
    *ent_out = NULL;
    return 0;
}

/* ------------------------------------------------------------------------ */
/* Core TM-score superposition search (shared by search & final scoring)    */
/* ------------------------------------------------------------------------ */
static inline float rot_and_score(usa_ws *w, int n_ali, const double u[3][3], const double t[3],
                                  float d_cut, float d0, float d8,
                                  int use_d8, float norm_len, int *n_cut_out)
{
    float d_tmp = d_cut;
    float d_tmp2 = d_tmp * d_tmp;
    float d82 = d8 * d8;
    float rc = 1.0f / (d0 * d0);
    float *restrict d2p = w->dis2_buf;
    int *restrict ia = w->i_ali;
    int n_cut = 0;
    float score_sum = rot_score_tm(n_ali, w->xa + 1, w->ya + 1, w->za + 1,
                                   w->xb + 1, w->yb + 1, w->zb + 1,
                                   u, t, rc, d_tmp2, d82, use_d8,
                                   d2p, ia, &n_cut);
    while (n_cut < 3 && n_ali > 3) {
        d_tmp = d_tmp + 0.5f;
        d_tmp2 = d_tmp * d_tmp;
        n_cut = 0;
        for (int k = 0; k < n_ali; k++) {
            if (d2p[k] < d_tmp2) ia[++n_cut] = k + 1;
        }
    }
    *n_cut_out = n_cut;
    return score_sum / norm_len;
}

/* Search optimal (u_best, t_best) for aligned pairs already loaded in w->xa/ya/za, w->xb/yb/zb [1..n_ali].
 * simplify_step: 40 for fast/search, 1 for final exact scoring.
 * use_d8: 1 during alignment search, 0 for exact final TM-score. */
static float tmscore_search(usa_ws *w, int n_ali, float d0, float d0_min, float d8,
                            float norm_len, int use_d8, int simplify_step, int max_it,
                            double u_best[3][3], double t_best[3])
{
    for (int i = 0; i < 3; i++) {
        t_best[i] = 0.0;
        for (int j = 0; j < 3; j++) u_best[i][j] = (i == j) ? 1.0 : 0.0;
    }
    if (n_ali < 1) return 0.0f;
    if (n_ali <= 3) {
        double rms = 0.0;
        u3b_from_arrays(w->xa, w->ya, w->za, w->xb, w->yb, w->zb, NULL, 1, 1, n_ali, 1, &rms, u_best, t_best);
        int nc = 0;
        return rot_and_score(w, n_ali, u_best, t_best, d0 + 1.0f, d0, d8, use_d8, norm_len, &nc);
    }

    int n_init_max = 6;
    int L_ini[8];
    int L_ini_min = 4;
    if (n_ali < 4) L_ini_min = n_ali;
    int n_init = 0;
    for (int i = 0; i < n_init_max - 1; i++) {
        int L = n_ali / (1 << i);
        if (L <= L_ini_min) break;
        L_ini[n_init++] = L;
    }
    L_ini[n_init++] = L_ini_min;

    float d_search = d0 + 1.0f;
    if (d_search < d0_min) d_search = d0_min;
    float d_init = use_d8 ? (d0 - 1.0f) : d_search;
    if (d_init < d0_min) d_init = d0_min;

    w->memo_gen++;
    if (w->memo_gen == 0) {
        memset(w->memo, 0, sizeof(struct usa_memo_ent) * USA_MEMO_CAP);
        w->memo_gen = 1;
    }

    if (current_isa() >= 2) {
        double *xy = w->xy_dbl;
        for (int k = 1; k <= n_ali; k++) {
            double *p = xy + (size_t)k * 8;
            p[0] = (double)w->xa[k]; p[1] = (double)w->ya[k]; p[2] = (double)w->za[k]; p[3] = 0.0;
            p[4] = (double)w->xb[k]; p[5] = (double)w->yb[k]; p[6] = (double)w->zb[k]; p[7] = 0.0;
        }
    }

    float best_score = -1.0f;
    double u[3][3], t[3], rms = 0.0;

    for (int i_init = 0; i_init < n_init; i_init++) {
        int L = L_ini[i_init];
        int i_max = n_ali - L + 1;
        int jump = simplify_step;
        if (jump < 1) jump = 1;
        for (int i_start = 1; i_start <= i_max; i_start += jump) {
            int ka = L;
            int contig = 1;
            u3b_mode1_packed(w, NULL, i_start, ka, &rms, u, t);
            int n_cut = 0;
            float sc = rot_and_score(w, n_ali, u, t, d_init,
                                     d0, d8, use_d8, norm_len, &n_cut);
            if (sc > best_score) {
                best_score = sc;
                memcpy(u_best, u, sizeof(u));
                memcpy(t_best, t, sizeof(t));
            }
            struct usa_memo_ent *mchain[32];
            int mchain_n = 0;
            int converged = 0;
            for (int it = 1; it <= max_it; it++) {
                int ka_new = n_cut;
                if (ka_new < 3) { converged = 1; break; }
                int same = (ka_new == ka);
                if (same) {
                    if (contig) {
                        for (int q = 0; q < ka_new; q++) {
                            if (w->i_ali[q + 1] != i_start + q) { same = 0; break; }
                        }
                    } else {
                        for (int q = 0; q < ka_new; q++) {
                            if (w->i_ali[q + 1] != w->k_ali[q]) { same = 0; break; }
                        }
                    }
                }
                if (same) { converged = 1; break; }
                ka = ka_new;
                contig = 0;
                memcpy(w->k_ali, w->i_ali + 1, (size_t)ka * sizeof(int));
                struct usa_memo_ent *me = NULL;
                int mv = memo_visit(w, w->k_ali, ka, it, &me);
                if (mv == 2) { converged = 1; break; }
                if (mv == 1) {
                    for (int q = 0; q < mchain_n; q++) {
                        if (mchain[q] == me) { converged = 1; break; }
                    }
                    break;
                }
                if (me && mchain_n < 32) mchain[mchain_n++] = me;
                u3b_mode1_packed(w, w->k_ali, 0, ka, &rms, u, t);
                sc = rot_and_score(w, n_ali, u, t, d_search, d0, d8, use_d8, norm_len, &n_cut);
                if (sc > best_score) {
                    best_score = sc;
                    memcpy(u_best, u, sizeof(u));
                    memcpy(t_best, t, sizeof(t));
                }
            }
            if (converged) {
                for (int q = 0; q < mchain_n; q++) mchain[q]->it = 0;
            }
            if (i_start < i_max && i_start + jump > i_max) {
                i_start = i_max - jump; /* ensure tail window i_max is evaluated */
            }
        }
    }
    return best_score;
}

/* Load aligned pairs from invmap[1..n2] into w->xa..zb and return count. */
static int load_invmap(usa_ws *w, const usa_chain *a, const usa_chain *b, const int *invmap)
{
    int k = 0;
    for (int j = 1; j <= b->n; j++) {
        int i = invmap[j];
        if (i >= 1 && i <= a->n) {
            k++;
            w->xa[k] = a->x[i]; w->ya[k] = a->y[i]; w->za[k] = a->z[i];
            w->xb[k] = b->x[j]; w->yb[k] = b->y[j]; w->zb[k] = b->z[j];
        }
    }
    return k;
}

static void rotate_chain1(usa_ws *w, const usa_chain *a, const double u[3][3], const double t[3])
{
    for (int i = 1; i <= a->n; i++) {
        float x = a->x[i], y = a->y[i], z = a->z[i];
        w->rxr[i] = rotx(u, t, 0, x, y, z);
        w->ryr[i] = rotx(u, t, 1, x, y, z);
        w->rzr[i] = rotx(u, t, 2, x, y, z);
    }
}

/* Exact per-pair alignment cache lookup (128-bit hash + full invmap memcmp -> zero collisions). */
static void hash_invmap(const int *inv1, int n2, uint64_t *h1_out, uint64_t *h2_out)
{
    uint64_t h1 = 0x243F6A8885A308D3ULL ^ (uint64_t)(uint32_t)n2;
    uint64_t h2 = 0x13198A2E03707344ULL + (uint64_t)(uint32_t)n2;
    for (int j = 0; j < n2; j++) {
        uint64_t v = (uint64_t)(uint32_t)(inv1[j] + 2);
        h1 = (h1 ^ v) * 0x9e3779b97f4a7c15ULL;
        h2 = (h2 + v) * 0xbf58476d1ce4e5b9ULL;
    }
    *h1_out = mix64(h1);
    *h2_out = mix64(h2);
}

static struct usa_dpc_ent *dpc_lookup(usa_ws *w, const int *inv1, int n2,
                                      uint64_t h1, uint64_t h2, unsigned *empty_slot_out)
{
    const unsigned mask = USA_DPC_SLOTS - 1;
    const unsigned base = (unsigned)h1 & mask;
    *empty_slot_out = USA_DPC_SLOTS;
    for (unsigned probe = 0; probe < 16; probe++) {
        unsigned pos = (base + probe) & mask;
        struct usa_dpc_slot *sl = &w->dpc_slots[pos];
        if (sl->gen != w->dpc_gen) {
            *empty_slot_out = pos;
            return NULL;
        }
        struct usa_dpc_ent *e = &w->dpc_ents[sl->ent_idx];
        if (e->h1 == h1 && e->h2 == h2 &&
            memcmp(w->dpc_inv + e->inv_off, inv1, (size_t)n2 * sizeof(int)) == 0) {
            return e;
        }
    }
    return NULL;
}

/* Iterative DP refinement starting from invmap0[1..n2].
 * Updates invmap_best, best_tm, u_best, t_best when improved.
 * Uses exact per-pair (invmap0 -> (tm, u, t), max_rem[g]) memoization with full
 * invmap verification so output is 100% bit-identical to uncached refinement. */
static void dp_iter(usa_ws *w, const usa_chain *a, const usa_chain *b,
                    const float *P, int fast, int max_iter, int do_gap0,
                    const int *invmap_init, float *best_tm, int *invmap_best,
                    double u_best[3][3], double t_best[3])
{
    const float d0_s = P[USA_P_D00];
    const float d0_min = P[USA_P_D0MIN];
    const float d8 = P[USA_P_D8];
    const float anseq = P[USA_P_ANSEQ];
    const float rc = 1.0f / (d0_s * d0_s);
    const int simplify = 40;
    const int score_it = fast ? 2 : 5;
    const float gaps[2] = {-0.6f, 0.0f};
    const int n_gaps = do_gap0 ? 2 : 1;
    const int n2 = b->n;

    double u[3][3], t[3];
    const int DPC_INF = 1000000;
    for (int g = 0; g < n_gaps; g++) {
        float gap = gaps[g];
        memcpy(w->invmap0 + 1, invmap_init + 1, (size_t)n2 * sizeof(int));
        int it_lim = (g == 0) ? max_iter : (fast ? 2 : 5);
        struct usa_dpc_ent *dpath[64];
        int dpath_n = 0;
        int converged = 0;
        for (int it = 0; it < it_lim; it++) {
            int rem = it_lim - it;
            uint64_t h1, h2;
            hash_invmap(w->invmap0 + 1, n2, &h1, &h2);
            unsigned empty_slot = USA_DPC_SLOTS;
            struct usa_dpc_ent *ce = dpc_lookup(w, w->invmap0 + 1, n2, h1, h2, &empty_slot);
            if (ce) {
                /* Exact match: its tm was already compared against *best_tm. */
                if (ce->max_rem[g] >= DPC_INF) { converged = 1; break; }
                if (rem <= ce->max_rem[g]) {
                    for (int q = 0; q < dpath_n; q++) {
                        if (dpath[q] == ce) { converged = 1; break; }
                    }
                    break;
                }
                ce->max_rem[g] = rem;
                if (dpath_n < 64) dpath[dpath_n++] = ce;
                if (rem == 1) break;
                memcpy(u, ce->u, sizeof(u));
                memcpy(t, ce->t, sizeof(t));
            } else {
                int n_ali = load_invmap(w, a, b, w->invmap0);
                if (n_ali < 3) { converged = 1; break; }
                float tm = tmscore_search(w, n_ali, d0_s, d0_min, d8, anseq, 1, simplify, score_it, u, t);
                if (tm > *best_tm) {
                    *best_tm = tm;
                    memcpy(invmap_best + 1, w->invmap0 + 1, (size_t)n2 * sizeof(int));
                    memcpy(u_best, u, sizeof(u));
                    memcpy(t_best, t, sizeof(t));
                }
                if (empty_slot < USA_DPC_SLOTS && w->dpc_n < w->dpc_cap_ents) {
                    int idx = w->dpc_n++;
                    struct usa_dpc_ent *ne = &w->dpc_ents[idx];
                    ne->h1 = h1;
                    ne->h2 = h2;
                    ne->inv_off = idx * n2;
                    ne->max_rem[0] = 0;
                    ne->max_rem[1] = 0;
                    ne->max_rem[g] = rem;
                    ne->tm = tm;
                    memcpy(ne->u, u, sizeof(u));
                    memcpy(ne->t, t, sizeof(t));
                    memcpy(w->dpc_inv + ne->inv_off, w->invmap0 + 1, (size_t)n2 * sizeof(int));
                    w->dpc_slots[empty_slot].gen = w->dpc_gen;
                    w->dpc_slots[empty_slot].ent_idx = (uint16_t)idx;
                    if (dpath_n < 64) dpath[dpath_n++] = ne;
                }
                if (rem == 1) break;
            }
            rotate_chain1(w, a, u, t);
            usa_dp_args da;
            da.n1 = a->n; da.n2 = n2;
            da.implicit = 1;
            da.xr = w->rxr; da.yr = w->ryr; da.zr = w->rzr;
            da.x2 = b->x; da.y2 = b->y; da.z2 = b->z;
            da.sec1 = NULL; da.sec2 = NULL;
            da.rc = rc; da.gap = gap;
            da.scratch = w->dp_scratch; da.bits = w->dp_bits;
            da.invmap = w->invmap;
            run_dp(&da);
            if (memcmp(w->invmap + 1, w->invmap0 + 1, (size_t)n2 * sizeof(int)) == 0) {
                converged = 1;
                break;
            }
            memcpy(w->invmap0 + 1, w->invmap + 1, (size_t)n2 * sizeof(int));
        }
        if (converged) {
            for (int q = 0; q < dpath_n; q++) dpath[q]->max_rem[g] = DPC_INF;
        }
    }
}

/* Fast gapless threading pre-scorer: finds the best rigid-body shift along
 * the two chains using single-pass Kabsch on fragment windows. */
static void get_initial_gapless(usa_ws *w, const usa_chain *a, const usa_chain *b,
                                const float *P, int fast, int *invmap_out)
{
    int n1 = a->n, n2 = b->n;
    int min_len = n1 < n2 ? n1 : n2;
    int min_ali = min_len / 2;
    if (min_ali <= 4) min_ali = 4;
    if (min_ali > min_len) min_ali = min_len;

    int n1_min = -n2 + min_ali;
    int n1_max = n1 - min_ali;
    int step = fast ? 2 : 1;
    if (n1_max - n1_min > 400 && fast) step = 4;

    float d0_s = P[USA_P_D00];
    float rc = 1.0f / (d0_s * d0_s);
    float d82 = P[USA_P_D8] * P[USA_P_D8];
    float best_sc = -1.0f;
    int best_shift = 0;
    double u[3][3], t[3], rms = 0.0;

    for (int shift = n1_min; shift <= n1_max; shift += step) {
        int i_start = shift >= 0 ? (shift + 1) : 1;
        int j_start = shift >= 0 ? 1 : (1 - shift);
        int len = n1 - i_start + 1;
        if (n2 - j_start + 1 < len) len = n2 - j_start + 1;
        if (len < 3) continue;

        /* score full overlap + middle half window for robustness */
        int n_win = (len >= 12) ? 2 : 1;
        for (int wi = 0; wi < n_win; wi++) {
            int wlen = (wi == 0) ? len : (len / 2);
            int woff = (wi == 0) ? 0 : (len / 4);
            u3b_mode1_ab(w, a, b, i_start + woff, j_start + woff, wlen, &rms, u, t);
            float sc = rot_score_d8(len, a->x + i_start, a->y + i_start, a->z + i_start,
                                    b->x + j_start, b->y + j_start, b->z + j_start,
                                    u, t, rc, d82);
            if (sc > best_sc) {
                best_sc = sc;
                best_shift = shift;
            }
        }
    }

    for (int j = 1; j <= n2; j++) invmap_out[j] = -1;
    int i_start = best_shift >= 0 ? (best_shift + 1) : 1;
    int j_start = best_shift >= 0 ? 1 : (1 - best_shift);
    int len = n1 - i_start + 1;
    if (n2 - j_start + 1 < len) len = n2 - j_start + 1;
    for (int k = 0; k < len; k++) invmap_out[j_start + k] = i_start + k;
}

/* Init 2: Secondary structure DP (on-the-fly SIMD implicit=2, zero score matrix). */
static void get_initial_ss(usa_ws *w, const usa_chain *a, const usa_chain *b, int *invmap_out)
{
    usa_dp_args da;
    da.n1 = a->n; da.n2 = b->n;
    da.implicit = 2;
    da.xr = NULL; da.yr = NULL; da.zr = NULL;
    da.x2 = NULL; da.y2 = NULL; da.z2 = NULL;
    da.sec1 = w->sec1; da.sec2 = w->sec2;
    da.rc = 0.0f; da.gap = -1.0f;
    da.scratch = w->dp_scratch; da.bits = w->dp_bits;
    da.invmap = invmap_out;
    run_dp(&da);
}

/* Init 3/4: Distance + 0.5*SS DP from a given rotation (on-the-fly SIMD implicit=3). */
static void get_initial_ssplus(usa_ws *w, const usa_chain *a, const usa_chain *b,
                               const double u[3][3], const double t[3],
                               float d0_s, int *invmap_out)
{
    float rc = 1.0f / (d0_s * d0_s);
    rotate_chain1(w, a, u, t);
    usa_dp_args da;
    da.n1 = a->n; da.n2 = b->n;
    da.implicit = 3;
    da.xr = w->rxr; da.yr = w->ryr; da.zr = w->rzr;
    da.x2 = b->x; da.y2 = b->y; da.z2 = b->z;
    da.sec1 = w->sec1; da.sec2 = w->sec2;
    da.rc = rc; da.gap = -1.0f;
    da.scratch = w->dp_scratch; da.bits = w->dp_bits;
    da.invmap = invmap_out;
    run_dp(&da);
}

/* Init 5: Fragment gapless superposition search (finds domain/local/non-linear correspondences). */
static void get_initial_fgt(usa_ws *w, const usa_chain *a, const usa_chain *b,
                            const float *P, int fast, int *invmap_out)
{
    int n1 = a->n, n2 = b->n;
    int min_len = n1 < n2 ? n1 : n2;
    int frag_lens[2];
    int n_frags = 0;
    int f1 = min_len / 2; if (f1 > 30) f1 = 30; if (f1 < 4) f1 = min_len < 4 ? min_len : 4;
    int f2 = min_len / 3; if (f2 > 16) f2 = 16; if (f2 < 4) f2 = min_len < 4 ? min_len : 4;
    frag_lens[n_frags++] = f1;
    if (!fast && f2 != f1 && f2 >= 4) frag_lens[n_frags++] = f2;

    int jump1 = n1 / (fast ? 8 : 14); if (jump1 < 2) jump1 = 2;
    int jump2 = n2 / (fast ? 8 : 14); if (jump2 < 2) jump2 = 2;

    float d0_s = P[USA_P_D00];
    float rc = 1.0f / (d0_s * d0_s);
    float d82 = P[USA_P_D8] * P[USA_P_D8];
    float best_sc = -1.0f;
    double best_u[3][3], best_t[3];
    for (int i = 0; i < 3; i++) {
        best_t[i] = 0.0;
        for (int j = 0; j < 3; j++) best_u[i][j] = (i == j) ? 1.0 : 0.0;
    }

    double u[3][3], t[3], rms = 0.0;
    for (int fi = 0; fi < n_frags; fi++) {
        int fl = frag_lens[fi];
        if (fl < 3 || fl > n1 || fl > n2) continue;
        for (int i0 = 1; i0 <= n1 - fl + 1; i0 += jump1) {
            for (int j0 = 1; j0 <= n2 - fl + 1; j0 += jump2) {
                u3b_mode1_ab(w, a, b, i0, j0, fl, &rms, u, t);
                /* fast diagonal-band extension score around (i0, j0) */
                int d_lo = -(i0 < j0 ? i0 - 1 : j0 - 1);
                int d_hi = (n1 - i0) < (n2 - j0) ? (n1 - i0) : (n2 - j0);
                int d_len = d_hi - d_lo + 1;
                float sc = rot_score_d8(d_len, a->x + i0 + d_lo, a->y + i0 + d_lo, a->z + i0 + d_lo,
                                        b->x + j0 + d_lo, b->y + j0 + d_lo, b->z + j0 + d_lo,
                                        u, t, rc, d82);
                if (sc > best_sc) {
                    best_sc = sc;
                    memcpy(best_u, u, sizeof(u));
                    memcpy(best_t, t, sizeof(t));
                }
            }
        }
    }

    rotate_chain1(w, a, best_u, best_t);
    usa_dp_args da;
    da.n1 = n1; da.n2 = n2;
    da.implicit = 1;
    da.xr = w->rxr; da.yr = w->ryr; da.zr = w->rzr;
    da.x2 = b->x; da.y2 = b->y; da.z2 = b->z;
    da.sec1 = NULL; da.sec2 = NULL;
    da.rc = rc; da.gap = -0.6f;
    da.scratch = w->dp_scratch; da.bits = w->dp_bits;
    da.invmap = invmap_out;
    run_dp(&da);
}

/* Compute exact final TM-scores, RMSD, rotation matrix, and pairwise distances. */
static int finalize_alignment(usa_ws *w, const usa_chain *a, const usa_chain *b,
                              const usa_opts *o, const float *P,
                              const int *m1_in, const int *m2_in, int l_ali,
                              usa_result *r)
{
    memset(r, 0, sizeof(*r) - 3 * sizeof(void *)); /* preserve m1, m2, dpair ptrs */
    r->d0_1 = P[USA_P_D0_1];
    r->d0_2 = P[USA_P_D0_2];
    r->d0_ave = P[USA_P_D0_AVE];
    r->d0_fix_out = P[USA_P_D0_FIX];
    r->l_ali = l_ali;
    for (int i = 0; i < 3; i++) {
        r->t[i] = 0.0;
        for (int j = 0; j < 3; j++) r->u[i][j] = (i == j) ? 1.0 : 0.0;
    }
    if (l_ali < 1) return 0;

    for (int k = 1; k <= l_ali; k++) {
        int i = m1_in[k], j = m2_in[k];
        r->m1[k] = i;
        r->m2[k] = j;
        w->xa[k] = a->x[i]; w->ya[k] = a->y[i]; w->za[k] = a->z[i];
        w->xb[k] = b->x[j]; w->yb[k] = b->y[j]; w->zb[k] = b->z[j];
    }

    /* RMSD over all aligned pairs via Kabsch mode 0 */
    double rms_sum = 0.0, u_tmp[3][3], t_tmp[3];
    u3b_from_arrays(w->xa, w->ya, w->za, w->xb, w->yb, w->zb, NULL, 1, 1, l_ali, 0, &rms_sum, u_tmp, t_tmp);
    r->rmsd = (float)sqrt(rms_sum / (double)l_ali);

    float d0_min = P[USA_P_D0MIN];
    float d8 = P[USA_P_D8];
    int simp = (l_ali <= 40) ? 1 : ((o && o->fast) ? 20 : 4);
    int iters = (o && o->fast) ? 10 : 20;

    /* TM1: normalized by length of Structure 1 */
    double u1[3][3], t1[3];
    r->tm1 = tmscore_search(w, l_ali, r->d0_1, d0_min, d8, (float)a->n, 0, simp, iters, u1, t1);

    /* TM2: normalized by length of Structure 2 (default rotation matrix) */
    double u2[3][3], t2[3];
    if (a->n == b->n) {
        r->tm2 = r->tm1;
        memcpy(u2, u1, sizeof(u1));
        memcpy(t2, t1, sizeof(t1));
    } else {
        r->tm2 = tmscore_search(w, l_ali, r->d0_2, d0_min, d8, (float)b->n, 0, simp, iters, u2, t2);
    }
    memcpy(r->u, u2, sizeof(u2));
    memcpy(r->t, t2, sizeof(t2));
    r->have_matrix = (l_ali >= 3) ? 1 : 0;

    if (o && o->ave) {
        if (a->n == b->n) {
            r->tm_ave = r->tm1;
            memcpy(r->u, u1, sizeof(u1));
            memcpy(r->t, t1, sizeof(t1));
        } else {
            double ua[3][3], ta[3];
            r->tm_ave = tmscore_search(w, l_ali, r->d0_ave, d0_min, d8, P[USA_P_AN_AVE], 0, simp, iters, ua, ta);
            memcpy(r->u, ua, sizeof(ua));
            memcpy(r->t, ta, sizeof(ta));
        }
    }
    if (o && o->fix) {
        double uf[3][3], tf[3];
        r->tm_fix = tmscore_search(w, l_ali, r->d0_fix_out, d0_min, d8, P[USA_P_AN_FIX], 0, simp, iters, uf, tf);
        memcpy(r->u, uf, sizeof(uf));
        memcpy(r->t, tf, sizeof(tf));
    }
    if (o && o->dfix) {
        double ud[3][3], td[3];
        float d_u = o->d0_fix > 0.0f ? o->d0_fix : r->d0_2;
        float len_u = (o->fix && o->l_fix > 0.0f) ? o->l_fix : (o->ave ? P[USA_P_AN_AVE] : (float)b->n);
        r->tm_d0 = tmscore_search(w, l_ali, d_u, d0_min, d8, len_u, 0, simp, iters, ud, td);
        memcpy(r->u, ud, sizeof(ud));
        memcpy(r->t, td, sizeof(td));
    }

    /* Final distances using the selected rotation (r->u, r->t) */
    for (int k = 1; k <= l_ali; k++) {
        float rx = rotx(r->u, r->t, 0, w->xa[k], w->ya[k], w->za[k]);
        float ry = rotx(r->u, r->t, 1, w->xa[k], w->ya[k], w->za[k]);
        float rz = rotx(r->u, r->t, 2, w->xa[k], w->ya[k], w->za[k]);
        r->dpair[k] = sqrtf(dist2f(rx, ry, rz, w->xb[k], w->yb[k], w->zb[k]));
    }
    return 0;
}

/* ------------------------------------------------------------------------ */
/* Public API: monomer alignment                                            */
/* ------------------------------------------------------------------------ */
int usa_align_monomer(usa_ws *w, const usa_chain *a, const usa_chain *b,
                      const usa_opts *o, const int *seed_invmap, usa_result *r)
{
    if (!w || !a || !b || !r || a->n < 1 || b->n < 1) return -1;
    ws_reserve(w, a->n, b->n);

    float P[USA_NPARAM];
    usa_opts lo;
    if (o) lo = *o; else memset(&lo, 0, sizeof(lo));
    usa_pair_params(a->n, b->n, &lo, P);

    if (lo.se) {
        return usa_align_se(w, a, b, &lo, r);
    }

    if (lo.stick && seed_invmap) {
        int l_ali = 0;
        for (int j = 1; j <= b->n; j++) {
            int i = seed_invmap[j];
            if (i >= 1 && i <= a->n) {
                l_ali++;
                w->i_ali[l_ali] = i;
                w->k_ali[l_ali] = j;
            }
        }
        return finalize_alignment(w, a, b, &lo, P, w->i_ali, w->k_ali, l_ali, r);
    }

    make_sec(a->x, a->y, a->z, a->n, lo.is_rna, w->sec1);
    make_sec(b->x, b->y, b->z, b->n, lo.is_rna, w->sec2);

    if (current_isa() >= 2) {
        for (int i = 1; i <= a->n; i++) {
            double *p = w->a_dbl + (size_t)i * 4;
            p[0] = (double)a->x[i]; p[1] = (double)a->y[i]; p[2] = (double)a->z[i]; p[3] = 0.0;
        }
        for (int j = 1; j <= b->n; j++) {
            double *p = w->b_dbl + (size_t)j * 4;
            p[0] = (double)b->x[j]; p[1] = (double)b->y[j]; p[2] = (double)b->z[j]; p[3] = 0.0;
        }
    }

    /* Reset per-pair exact dp_iter cache */
    w->dpc_n = 0;
    w->dpc_gen++;
    if (w->dpc_gen == 0) {
        memset(w->dpc_slots, 0, sizeof(struct usa_dpc_slot) * USA_DPC_SLOTS);
        w->dpc_gen = 1;
    }

    float best_tm = -1.0f;
    double u_best[3][3], t_best[3];
    for (int i = 0; i < 3; i++) {
        t_best[i] = 0.0;
        for (int j = 0; j < 3; j++) u_best[i][j] = (i == j) ? 1.0 : 0.0;
    }
    for (int j = 1; j <= b->n; j++) w->invmap_best[j] = -1;

    int max_it = lo.fast ? 2 : 30;
    int max_it_sub = lo.fast ? 2 : 10;

    /* Optional user seed (-i) */
    if (lo.seed && seed_invmap) {
        dp_iter(w, a, b, P, lo.fast, max_it, 1, seed_invmap, &best_tm, w->invmap_best, u_best, t_best);
    }

    /* Init 1: Gapless threading */
    get_initial_gapless(w, a, b, P, lo.fast, w->invmap_tmp);
    dp_iter(w, a, b, P, lo.fast, max_it, 1, w->invmap_tmp, &best_tm, w->invmap_best, u_best, t_best);

    /* Init 2: Secondary structure DP */
    get_initial_ss(w, a, b, w->invmap_tmp);
    dp_iter(w, a, b, P, lo.fast, max_it_sub, 0, w->invmap_tmp, &best_tm, w->invmap_best, u_best, t_best);

    /* Init 3: Local superposition + SS DP from current best superposition */
    if (best_tm > 0.0f) {
        get_initial_ssplus(w, a, b, u_best, t_best, P[USA_P_D00], w->invmap_tmp);
        dp_iter(w, a, b, P, lo.fast, max_it_sub, 0, w->invmap_tmp, &best_tm, w->invmap_best, u_best, t_best);
    }

    /* Init 4: Fragment gapless superposition search */
    get_initial_fgt(w, a, b, P, lo.fast, w->invmap_tmp);
    dp_iter(w, a, b, P, lo.fast, max_it, 1, w->invmap_tmp, &best_tm, w->invmap_best, u_best, t_best);

    /* Init 5: SS+distance polish from best overall superposition */
    if (!lo.fast && best_tm > 0.0f) {
        get_initial_ssplus(w, a, b, u_best, t_best, P[USA_P_D00], w->invmap_tmp);
        dp_iter(w, a, b, P, lo.fast, max_it_sub, 1, w->invmap_tmp, &best_tm, w->invmap_best, u_best, t_best);
    }

    /* Extract final aligned pairs within d8 under best search superposition (standard US-align/TM-align) */
    float d82 = P[USA_P_D8] * P[USA_P_D8];
    int l_ali = 0;
    for (int j = 1; j <= b->n; j++) {
        int i = w->invmap_best[j];
        if (i >= 1 && i <= a->n) {
            float rx = rotx(u_best, t_best, 0, a->x[i], a->y[i], a->z[i]);
            float ry = rotx(u_best, t_best, 1, a->x[i], a->y[i], a->z[i]);
            float rz = rotx(u_best, t_best, 2, a->x[i], a->y[i], a->z[i]);
            float d2 = dist2f(rx, ry, rz, b->x[j], b->y[j], b->z[j]);
            if (d2 <= d82) {
                l_ali++;
                w->i_ali[l_ali] = i;
                w->k_ali[l_ali] = j;
            }
        }
    }
    if (l_ali < 3) {
        l_ali = 0;
        for (int j = 1; j <= b->n; j++) {
            int i = w->invmap_best[j];
            if (i >= 1 && i <= a->n) {
                l_ali++;
                w->i_ali[l_ali] = i;
                w->k_ali[l_ali] = j;
            }
        }
    }

    return finalize_alignment(w, a, b, &lo, P, w->i_ali, w->k_ali, l_ali, r);
}

/* ------------------------------------------------------------------------ */
/* Public API: fixed alignment scoring (-I, -byresi, multimer final)        */
/* ------------------------------------------------------------------------ */
int usa_score_fixed(usa_ws *w, const usa_chain *a, const usa_chain *b,
                    const usa_opts *o, const int *m1_in, const int *m2_in,
                    int n_pairs, usa_result *r)
{
    if (!w || !a || !b || !r || a->n < 1 || b->n < 1) return -1;
    ws_reserve(w, a->n, b->n);
    float P[USA_NPARAM];
    usa_opts lo;
    if (o) lo = *o; else memset(&lo, 0, sizeof(lo));
    usa_pair_params(a->n, b->n, &lo, P);
    return finalize_alignment(w, a, b, &lo, P, m1_in, m2_in, n_pairs, r);
}

/* ------------------------------------------------------------------------ */
/* Public API: -se (alignment without superposition)                        */
/* ------------------------------------------------------------------------ */
int usa_align_se(usa_ws *w, const usa_chain *a, const usa_chain *b,
                 const usa_opts *o, usa_result *r)
{
    if (!w || !a || !b || !r || a->n < 1 || b->n < 1) return -1;
    ws_reserve(w, a->n, b->n);
    float P[USA_NPARAM];
    usa_opts lo;
    if (o) lo = *o; else memset(&lo, 0, sizeof(lo));
    usa_pair_params(a->n, b->n, &lo, P);

    double u_id[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
    double t_id[3] = {0, 0, 0};
    rotate_chain1(w, a, u_id, t_id);

    float d0_s = P[USA_P_D00];
    float rc = 1.0f / (d0_s * d0_s);
    usa_dp_args da;
    da.n1 = a->n; da.n2 = b->n;
    da.implicit = 1;
    da.xr = w->rxr; da.yr = w->ryr; da.zr = w->rzr;
    da.x2 = b->x; da.y2 = b->y; da.z2 = b->z;
    da.sec1 = NULL; da.sec2 = NULL;
    da.rc = rc; da.gap = -0.6f;
    da.scratch = w->dp_scratch; da.bits = w->dp_bits;
    da.invmap = w->invmap;
    run_dp(&da);

    /* Keep pairs within d8 (standard -se behavior) */
    float d82 = P[USA_P_D8] * P[USA_P_D8];
    int l_ali = 0;
    double sum_d2 = 0.0;
    float s1 = 0.0f, s2 = 0.0f, s_ave = 0.0f, s_fix = 0.0f, s_d0 = 0.0f;
    float rc1 = 1.0f / (P[USA_P_D0_1] * P[USA_P_D0_1]);
    float rc2 = 1.0f / (P[USA_P_D0_2] * P[USA_P_D0_2]);
    float rc_ave = 1.0f / (P[USA_P_D0_AVE] * P[USA_P_D0_AVE]);
    float rc_fix = 1.0f / (P[USA_P_D0_FIX] * P[USA_P_D0_FIX]);
    float d_u = (lo.dfix && lo.d0_fix > 0.0f) ? lo.d0_fix : P[USA_P_D0_2];
    float rc_d0 = 1.0f / (d_u * d_u);

    for (int j = 1; j <= b->n; j++) {
        int i = w->invmap[j];
        if (i >= 1 && i <= a->n) {
            float d2 = dist2f(a->x[i], a->y[i], a->z[i], b->x[j], b->y[j], b->z[j]);
            if (d2 <= d82) {
                l_ali++;
                r->m1[l_ali] = i;
                r->m2[l_ali] = j;
                r->dpair[l_ali] = sqrtf(d2);
                sum_d2 += (double)d2;
                s1 = s1 + 1.0f / (d2 * rc1 + 1.0f);
                s2 = s2 + 1.0f / (d2 * rc2 + 1.0f);
                s_ave = s_ave + 1.0f / (d2 * rc_ave + 1.0f);
                s_fix = s_fix + 1.0f / (d2 * rc_fix + 1.0f);
                s_d0 = s_d0 + 1.0f / (d2 * rc_d0 + 1.0f);
            }
        }
    }
    r->l_ali = l_ali;
    r->d0_1 = P[USA_P_D0_1];
    r->d0_2 = P[USA_P_D0_2];
    r->d0_ave = P[USA_P_D0_AVE];
    r->d0_fix_out = P[USA_P_D0_FIX];
    r->tm1 = s1 / (float)a->n;
    r->tm2 = s2 / (float)b->n;
    r->tm_ave = s_ave / P[USA_P_AN_AVE];
    r->tm_fix = s_fix / P[USA_P_AN_FIX];
    r->tm_d0 = s_d0 / (lo.fix && lo.l_fix > 0.0f ? lo.l_fix : (lo.ave ? P[USA_P_AN_AVE] : (float)b->n));
    r->rmsd = l_ali > 0 ? (float)sqrt(sum_d2 / (double)l_ali) : 0.0f;
    memcpy(r->u, u_id, sizeof(u_id));
    memcpy(r->t, t_id, sizeof(t_id));
    r->have_matrix = 1;
    return 0;
}

/* ------------------------------------------------------------------------ */
/* Public API: chain-constrained DP under a fixed complex rotation (-mm 1)  */
/* ------------------------------------------------------------------------ */
float usa_dp_under_rot(usa_ws *w, const usa_chain *a, const usa_chain *b,
                       const double u[3][3], const double t[3],
                       float d0_search, float gap_open, int *invmap_out)
{
    if (!w || !a || !b || a->n < 1 || b->n < 1) return 0.0f;
    ws_reserve(w, a->n, b->n);
    rotate_chain1(w, a, u, t);
    float rc = 1.0f / (d0_search * d0_search);
    usa_dp_args da;
    da.n1 = a->n; da.n2 = b->n;
    da.implicit = 1;
    da.xr = w->rxr; da.yr = w->ryr; da.zr = w->rzr;
    da.x2 = b->x; da.y2 = b->y; da.z2 = b->z;
    da.sec1 = NULL; da.sec2 = NULL;
    da.rc = rc; da.gap = gap_open;
    da.scratch = w->dp_scratch; da.bits = w->dp_bits;
    da.invmap = invmap_out;
    run_dp(&da);

    float sum = 0.0f;
    for (int j = 1; j <= b->n; j++) {
        int i = invmap_out[j];
        if (i >= 1 && i <= a->n) {
            float d2 = dist2f(w->rxr[i], w->ryr[i], w->rzr[i], b->x[j], b->y[j], b->z[j]);
            sum = sum + 1.0f / (d2 * rc + 1.0f);
        }
    }
    return sum;
}
