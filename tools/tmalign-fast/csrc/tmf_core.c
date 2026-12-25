/* Native port of the TM-align Fortran engine (version 20190822).
 * Every floating-point operation mirrors the reference executable: REAL*4
 * coordinates and scores, REAL*8 Kabsch, and the evaluation order produced by
 * its optimizing compiler (reciprocal multiplication, reassociated sums,
 * 4-lane partial sums in get_GL). Arrays are 1-based like the original. */
#include "tmf.h"
#include "tmf_u3b.h"
#include "tmf_simd.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "tmf_tables.h"

#ifndef TMF_IMPL
#define TMF_IMPL tmf_scalar
#endif

static int tmf_isa_level = -1;
static int tmf_detect_isa(void);

/* ------------------------------------------------------------------------ */
/* workspace                                                                 */
/* ------------------------------------------------------------------------ */
struct tmf_memo_ent { uint64_t k1, k2; uint32_t gen; int it; };
#define TMF_MEMO_BITS 13
#define TMF_MEMO_CAP (1 << TMF_MEMO_BITS)

struct tmf_ws {
    int cap1, cap2, capn;
    /* structures */
    int n1, n2;
    const float *x1, *y1, *z1, *x2, *y2, *z2;
    const int *mm1, *mm2;
    /* search parameters (common/d0, d0min, d00, d8) */
    float d0, anseq, d0_min, d00, d002, d8;
    /* DP */
    float *score;      /* (n1+1)*(n2+1), column major: score[j*(n1+1)+i] */
    int sc_implicit;   /* score defined by (sc_u, sc_t, sc_rc), not stored */
    double sc_u[3][3], sc_t[3];
    float sc_rc;
    float *rxr, *ryr, *rzr;        /* rotated chain 1 for implicit scores */
    float *dp_scratch;
    uint8_t *dp_bits;
    float gap_open;
    int *invmap, *invmap0, *invmap_i;
    float TM, TMmax;
    int *isec, *jsec;
    double u[3][3], t[3];          /* common/ut */
    /* TMscore engine (common stru/para/align/nscore/scores) */
    float *xa, *ya, *za;           /* local copy of model                 */
    float *xt, *yt, *zt;           /* rotated model                        */
    float *xb, *yb, *zb;
    int nseqA, nseqB, n_ali;
    float d, d0s;
    int *i_ali, n_cut;
    int *k_ali, *k_ali0, *iL0;
    double score_v;
    /* scratch for get_GL / get_score / main */
    float *xo1, *yo1, *zo1, *xo2, *yo2, *zo2, *dis2, *inv_buf;
    double *r1, *r2;
    float *tx1, *ty1, *tz1, *tx2, *ty2, *tz2;
    int *ifr;
    /* trajectory memo for the TMscore engine (exact pruning) */
    struct tmf_memo_ent *memo;
    uint32_t memo_gen;
    int memo_used;
};

tmf_ws *tmf_ws_new(void)
{
    tmf_ws *w = (tmf_ws *)calloc(1, sizeof(tmf_ws));
    return w;
}

static void ws_free_arrays(tmf_ws *w)
{
    free(w->score); free(w->dp_scratch); free(w->dp_bits);
    free(w->rxr); free(w->ryr); free(w->rzr);
    free(w->invmap); free(w->invmap0); free(w->invmap_i);
    free(w->isec); free(w->jsec);
    free(w->xa); free(w->ya); free(w->za);
    free(w->xt); free(w->yt); free(w->zt);
    free(w->xb); free(w->yb); free(w->zb);
    free(w->i_ali); free(w->k_ali); free(w->k_ali0); free(w->iL0);
    free(w->xo1); free(w->yo1); free(w->zo1);
    free(w->xo2); free(w->yo2); free(w->zo2); free(w->dis2); free(w->inv_buf);
    free(w->r1); free(w->r2);
    free(w->tx1); free(w->ty1); free(w->tz1);
    free(w->tx2); free(w->ty2); free(w->tz2);
    free(w->ifr);
    free(w->memo);
}

void tmf_ws_free(tmf_ws *w)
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

static void ws_reserve(tmf_ws *w, int n1, int n2)
{
    int nm = (n1 > n2 ? n1 : n2) + 8;
    if (n1 <= w->cap1 && n2 <= w->cap2 && nm <= w->capn) return;
    ws_free_arrays(w);
    int c1 = n1 > w->cap1 ? n1 : w->cap1;
    int c2 = n2 > w->cap2 ? n2 : w->cap2;
    int cn = (c1 > c2 ? c1 : c2) + 8;
    w->cap1 = c1; w->cap2 = c2; w->capn = cn;
    size_t cells = (size_t)(c1 + 1) * (size_t)(c2 + 1);
    w->score = xcalloc(cells, sizeof(float));
    w->dp_scratch = xcalloc(8 * ((size_t)c1 + 64) + 6 * ((size_t)c2 + 64), sizeof(float));
    if (tmf_isa_level < 0) tmf_isa_level = tmf_detect_isa();
    size_t simd_bits = 2 * ((size_t)c2 / 8 + 2) * ((size_t)c1 + 80);
    w->dp_bits = xcalloc(tmf_isa_level >= 2 ? simd_bits : (2 * cells + simd_bits), 1);
    w->rxr = xcalloc((size_t)c1 + 2, sizeof(float));
    w->ryr = xcalloc((size_t)c1 + 2, sizeof(float));
    w->rzr = xcalloc((size_t)c1 + 2, sizeof(float));
#define A(f, T) w->f = (T *)xcalloc((size_t)cn + 1, sizeof(T))
    A(invmap, int); A(invmap0, int); A(invmap_i, int);
    A(isec, int); A(jsec, int);
    A(xa, float); A(ya, float); A(za, float);
    A(xt, float); A(yt, float); A(zt, float);
    A(xb, float); A(yb, float); A(zb, float);
    A(i_ali, int); A(k_ali, int); A(k_ali0, int); A(iL0, int);
    A(xo1, float); A(yo1, float); A(zo1, float);
    A(xo2, float); A(yo2, float); A(zo2, float); A(dis2, float); A(inv_buf, float);
    A(tx1, float); A(ty1, float); A(tz1, float);
    A(tx2, float); A(ty2, float); A(tz2, float);
    A(ifr, int);
#undef A
    w->r1 = (double *)xcalloc(3 * ((size_t)cn + 1), sizeof(double));
    w->r2 = (double *)xcalloc(3 * ((size_t)cn + 1), sizeof(double));
    w->memo = (struct tmf_memo_ent *)xcalloc(TMF_MEMO_CAP, sizeof(struct tmf_memo_ent));
    w->memo_gen = 0;
}

/* ------------------------------------------------------------------------ */
/* u3b                                                                       */
/* ------------------------------------------------------------------------ */
static inline void u3b_sums(const double *x, const double *y, int n, tmf_u3b_sums *S)
{
    double s1x = 0, s1y = 0, s1z = 0, s2x = 0, s2y = 0, s2z = 0;
    double sxx = 0, sxy = 0, sxz = 0, syx = 0, syy = 0, syz = 0, szx = 0, szy = 0, szz = 0;
    for (int m = 0; m < n; m++) {
        double c1x = x[3 * m], c1y = x[3 * m + 1], c1z = x[3 * m + 2];
        double c2x = y[3 * m], c2y = y[3 * m + 1], c2z = y[3 * m + 2];
        s1x += c1x; s1y += c1y; s1z += c1z;
        s2x += c2x; s2y += c2y; s2z += c2z;
        sxx += c1x * c2x; sxy += c1x * c2y; sxz += c1x * c2z;
        syx += c1y * c2x; syy += c1y * c2y; syz += c1y * c2z;
        szx += c1z * c2x; szy += c1z * c2y; szz += c1z * c2z;
    }
    S->s1x = s1x; S->s1y = s1y; S->s1z = s1z;
    S->s2x = s2x; S->s2y = s2y; S->s2z = s2z;
    S->sxx = sxx; S->sxy = sxy; S->sxz = sxz;
    S->syx = syx; S->syy = syy; S->syz = syz;
    S->szx = szx; S->szy = szy; S->szz = szz;
}

static inline void u3b_sums_idx_f(const float *x1, const float *y1, const float *z1,
                                  const float *x2, const float *y2, const float *z2,
                                  const int *idx, int cnt, tmf_u3b_sums *S)
{
    double s1x = 0, s1y = 0, s1z = 0, s2x = 0, s2y = 0, s2z = 0;
    double sxx = 0, sxy = 0, sxz = 0, syx = 0, syy = 0, syz = 0, szx = 0, szy = 0, szz = 0;
    for (int i = 0; i < cnt; i++) {
        int m = idx[i];
        double c1x = (double)x1[m], c1y = (double)y1[m], c1z = (double)z1[m];
        double c2x = (double)x2[m], c2y = (double)y2[m], c2z = (double)z2[m];
        s1x += c1x; s1y += c1y; s1z += c1z;
        s2x += c2x; s2y += c2y; s2z += c2z;
        sxx += c1x * c2x; sxy += c1x * c2y; sxz += c1x * c2z;
        syx += c1y * c2x; syy += c1y * c2y; syz += c1y * c2z;
        szx += c1z * c2x; szy += c1z * c2y; szz += c1z * c2z;
    }
    S->s1x = s1x; S->s1y = s1y; S->s1z = s1z;
    S->s2x = s2x; S->s2y = s2y; S->s2z = s2z;
    S->sxx = sxx; S->sxy = sxy; S->sxz = sxz;
    S->syx = syx; S->syy = syy; S->syz = syz;
    S->szx = szx; S->szy = szy; S->szz = szz;
}

static inline void u3b_sums_soa_f(const float *x1, const float *y1, const float *z1,
                                  const float *x2, const float *y2, const float *z2,
                                  int n, tmf_u3b_sums *S)
{
    double s1x = 0, s1y = 0, s1z = 0, s2x = 0, s2y = 0, s2z = 0;
    double sxx = 0, sxy = 0, sxz = 0, syx = 0, syy = 0, syz = 0, szx = 0, szy = 0, szz = 0;
    for (int i = 0; i < n; i++) {
        double c1x = (double)x1[i], c1y = (double)y1[i], c1z = (double)z1[i];
        double c2x = (double)x2[i], c2y = (double)y2[i], c2z = (double)z2[i];
        s1x += c1x; s1y += c1y; s1z += c1z;
        s2x += c2x; s2y += c2y; s2z += c2z;
        sxx += c1x * c2x; sxy += c1x * c2y; sxz += c1x * c2z;
        syx += c1y * c2x; syy += c1y * c2y; syz += c1y * c2z;
        szx += c1z * c2x; szy += c1z * c2y; szz += c1z * c2z;
    }
    S->s1x = s1x; S->s1y = s1y; S->s1z = s1z;
    S->s2x = s2x; S->s2y = s2y; S->s2z = s2z;
    S->sxx = sxx; S->sxy = sxy; S->sxz = sxz;
    S->syx = syx; S->syy = syy; S->syz = syz;
    S->szx = szx; S->szy = szy; S->szz = szz;
}

static inline void tmf_u3b_mode1_idx(const float *x1, const float *y1, const float *z1,
                                     const float *x2, const float *y2, const float *z2,
                                     const int *idx, int cnt, double u[3][3], double t[3])
{
    tmf_u3b_sums S;
    double rms;
    if (cnt >= 1) u3b_sums_idx_f(x1, y1, z1, x2, y2, z2, idx, cnt, &S);
    else memset(&S, 0, sizeof(S));
    tmf_u3b_finish(&S, cnt, 1, 0.0, &rms, u, t);
}

static inline void tmf_u3b_mode1_soa(const float *x1, const float *y1, const float *z1,
                                     const float *x2, const float *y2, const float *z2,
                                     int n, double u[3][3], double t[3])
{
    tmf_u3b_sums S;
    double rms;
    if (n >= 1) u3b_sums_soa_f(x1, y1, z1, x2, y2, z2, n, &S);
    else memset(&S, 0, sizeof(S));
    tmf_u3b_finish(&S, n, 1, 0.0, &rms, u, t);
}

static inline void rotx_dist2_dispatch(const double u[3][3], const double t[3],
                                       const float *x1, const float *y1, const float *z1,
                                       const float *x2, const float *y2, const float *z2,
                                       int n, float rc,
                                       float *xt, float *yt, float *zt,
                                       float *dis2_out, float *inv_out)
{
    if (tmf_isa_level < 0) tmf_isa_level = tmf_detect_isa();
#if defined(__x86_64__)
    if (tmf_isa_level == 3) {
        tmf_rotx_dist2_avx512(u, t, x1, y1, z1, x2, y2, z2, n, rc, xt, yt, zt, dis2_out, inv_out);
        return;
    }
    if (tmf_isa_level == 2) {
        tmf_rotx_dist2_avx2(u, t, x1, y1, z1, x2, y2, z2, n, rc, xt, yt, zt, dis2_out, inv_out);
        return;
    }
#endif
    for (int i = 0; i < n; i++) {
        double x = (double)x1[i], y = (double)y1[i], z = (double)z1[i];
        float xx = (float)(((u[0][0] * x + u[0][1] * y) + t[0]) + u[0][2] * z);
        float yy = (float)(((u[1][0] * x + u[1][1] * y) + t[1]) + u[1][2] * z);
        float zz = (float)(((u[2][0] * x + u[2][1] * y) + t[2]) + u[2][2] * z);
        if (xt) { xt[i] = xx; yt[i] = yy; zt[i] = zz; }
        float ex = xx - x2[i], ey = yy - y2[i], ez = zz - z2[i];
        float d2 = (ex * ex + ey * ey) + ez * ez;
        if (dis2_out) dis2_out[i] = d2;
        if (inv_out) inv_out[i] = 1.0f / (d2 * rc + 1.0f);
    }
}

void tmf_u3b(const double *x, const double *y, int n, int mode, double *rms,
             double u[3][3], double t[3])
{
    tmf_u3b_sums S;
    double e0 = 0.0;
    if (n >= 1) {
        u3b_sums(x, y, n, &S);
        if (mode == 0 || mode == 2) {
            double rn = 1.0 / (double)n;
            double xc0 = S.s1x * rn, xc1 = S.s1y * rn, xc2 = S.s1z * rn;
            double yc0 = S.s2x * rn, yc1 = S.s2y * rn, yc2 = S.s2z * rn;
            for (int m = 0; m < n; m++) {
                double ax = x[3 * m] - xc0, ay = x[3 * m + 1] - xc1, az = x[3 * m + 2] - xc2;
                double bx = y[3 * m] - yc0, by = y[3 * m + 1] - yc1, bz = y[3 * m + 2] - yc2;
                e0 += az * az; e0 += bz * bz;
                e0 += ax * ax; e0 += bx * bx;
                e0 += ay * ay; e0 += by * by;
            }
        }
    } else {
        memset(&S, 0, sizeof(S));
    }
    tmf_u3b_finish(&S, n, mode, e0, rms, u, t);
}

/* ------------------------------------------------------------------------ */
/* helpers                                                                   */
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

#define SC(w, i, j) ((w)->score[(size_t)(j) * (size_t)((w)->n1 + 1) + (size_t)(i)])

/* ------------------------------------------------------------------------ */
/* TMscore engine: score_fun8 / score_fun                                    */
/* ------------------------------------------------------------------------ */
static void rot_and_score_fun8(tmf_ws *w, double u[3][3], double t[3])
{
    float d_tmp = w->d;
    float d_tmp2 = d_tmp * d_tmp;
    float d82 = w->d8 * w->d8;
    float rc = 1.0f / (w->d0s * w->d0s);
    int n_ali = w->n_ali;
    float *dis2 = w->dis2;
    float *inv = w->inv_buf;
    rotx_dist2_dispatch(u, t, w->xa + 1, w->ya + 1, w->za + 1,
                        w->xb + 1, w->yb + 1, w->zb + 1,
                        n_ali, rc, NULL, NULL, NULL, dis2 + 1, inv + 1);
    for (;;) {
        int n_cut = 0;
        float score_sum = 0.0f;
        for (int k = 1; k <= n_ali; k++) {
            float d2 = dis2[k];
            if (d2 < d_tmp2) w->i_ali[++n_cut] = k;
            score_sum = score_sum + ((d2 <= d82) ? inv[k] : 0.0f);
        }
        if (n_cut < 3 && n_ali > 3) {
            d_tmp = d_tmp + 0.5f;
            d_tmp2 = d_tmp * d_tmp;
            continue;
        }
        w->n_cut = n_cut;
        w->score_v = (double)(score_sum / (float)w->nseqB);
        return;
    }
}

static void rot_and_score_fun(tmf_ws *w, double u[3][3], double t[3])
{
    float d_tmp = w->d;
    float d_tmp2 = d_tmp * d_tmp;
    float rc = 1.0f / (w->d0s * w->d0s);
    int n_ali = w->n_ali;
    float *dis2 = w->dis2;
    float *inv = w->inv_buf;
    rotx_dist2_dispatch(u, t, w->xa + 1, w->ya + 1, w->za + 1,
                        w->xb + 1, w->yb + 1, w->zb + 1,
                        n_ali, rc, NULL, NULL, NULL, dis2 + 1, inv + 1);
    for (;;) {
        int n_cut = 0;
        float score_sum = 0.0f;
        for (int k = 1; k <= n_ali; k++) {
            if (dis2[k] < d_tmp2) w->i_ali[++n_cut] = k;
            score_sum = score_sum + inv[k];
        }
        if (n_cut < 3 && n_ali > 3) {
            d_tmp = d_tmp + 0.5f;
            d_tmp2 = d_tmp * d_tmp;
            continue;
        }
        w->n_cut = n_cut;
        w->score_v = (double)(score_sum / (float)w->nseqB);
        return;
    }
}

static inline void rotate_model(tmf_ws *w, double u[3][3], double t[3])
{
    for (int j = 1; j <= w->nseqA; j++) {
        float x = w->xa[j], y = w->ya[j], z = w->za[j];
        w->xt[j] = rotx(u, t, 0, x, y, z);
        w->yt[j] = rotx(u, t, 1, x, y, z);
        w->zt[j] = rotx(u, t, 2, x, y, z);
    }
}

static inline void load_pairs(tmf_ws *w, const int *idx, int cnt)
{
    double *r1 = w->r1, *r2 = w->r2;
    for (int i = 0; i < cnt; i++) {
        int m = idx[i];
        r1[3 * i] = w->xa[m]; r1[3 * i + 1] = w->ya[m]; r1[3 * i + 2] = w->za[m];
        r2[3 * i] = w->xb[m]; r2[3 * i + 1] = w->yb[m]; r2[3 * i + 2] = w->zb[m];
    }
}

/* simple 64-bit mixing for memo keys */
static inline uint64_t mix64(uint64_t h)
{
    h ^= h >> 33; h *= 0xff51afd7ed558ccdULL;
    h ^= h >> 33; h *= 0xc4ceb9fe1a85ec53ULL;
    h ^= h >> 33;
    return h;
}

/* Trajectory memo.  An iteration of the TMscore engine is a pure function of
 * the aligned set it starts from (d, d0 and coordinates are fixed within one
 * call).  If that set was already expanded at an iteration index <= the
 * current one, every state reachable from here has already been scored, and
 * because the best score is only replaced on a strict improvement nothing
 * can change: the rest of the trajectory is skipped.  Sets are identified by
 * two independent 64-bit hashes. Returns 1 if the trajectory can stop. */
static int memo_visit(tmf_ws *w, const int *k_ali, int ka, int it)
{
    uint64_t h1 = 0x243F6A8885A308D3ULL ^ (uint64_t)ka, h2 = 0x13198A2E03707344ULL + (uint64_t)ka;
    for (int q = 0; q < ka; q++) {
        uint64_t v = (uint64_t)(uint32_t)k_ali[q];
        h1 = (h1 ^ v) * 0x9E3779B97F4A7C15ULL;
        h1 ^= h1 >> 29;
        h2 = (h2 + v + 0x632BE59BD9B4E019ULL) * 0xBF58476D1CE4E5B9ULL;
        h2 ^= h2 >> 31;
    }
    h1 = mix64(h1);
    h2 = mix64(h2 ^ 0x94D049BB133111EBULL);
    uint32_t mask = TMF_MEMO_CAP - 1, pos = (uint32_t)h1 & mask;
    for (int probe = 0; probe < 64; probe++, pos = (pos + 1) & mask) {
        struct tmf_memo_ent *e = &w->memo[pos];
        if (e->gen != w->memo_gen) {
            if (w->memo_used >= TMF_MEMO_CAP / 2) return 0; /* table full: no pruning */
            e->gen = w->memo_gen; e->k1 = h1; e->k2 = h2; e->it = it;
            w->memo_used++;
            return 0;
        }
        if (e->k1 == h1 && e->k2 == h2) {
            if (e->it <= it) return 1;
            e->it = it;
            return 0;
        }
    }
    return 0;
}

static int nomemo_flag = -1;
static int getenv_nomemo(void)
{
    if (nomemo_flag < 0) nomemo_flag = getenv("TMALIGN_FAST_NOMEMO") != NULL;
    return nomemo_flag;
}

/* kind: 0 = TMscore8_search (step 40, score_fun8), 1 = TMscore8 (step 1,
 * score_fun8), 2 = TMscore (step 1, score_fun). Returns TM (REAL). The
 * best superposition is left in w->u/t, and if rot_out the model arrays
 * x1,y1,z1 receive the rotated coordinates. */
static float tm_engine(tmf_ws *w, int kind, float dx, int L1, float *x1, float *y1, float *z1,
                       int L2, const float *x2, const float *y2, const float *z2, int rot_out,
                       int step)
{
    w->nseqA = L1;
    w->nseqB = L2;
    for (int i = 1; i <= L1; i++) {
        w->xa[i] = x1[i]; w->ya[i] = y1[i]; w->za[i] = z1[i];
        w->xb[i] = x2[i]; w->yb[i] = y2[i]; w->zb[i] = z2[i];
    }
    int n_ali = L1;
    w->n_ali = n_ali;
    float d0 = dx;
    if (d0 < w->d0_min) d0 = w->d0_min;
    w->d0s = d0;
    float d0_search = d0;
    if (d0_search > 8.0f) d0_search = 8.0f;
    if (d0_search < 4.5f) d0_search = 4.5f;

    const int n_it = 20, n_init_max = 6;
    int L_ini[8];
    int n_init = 0, L_ini_min = 4;
    if (n_ali < 4) L_ini_min = n_ali;
    int i;
    for (i = 1; i <= n_init_max - 1; i++) {
        n_init++;
        L_ini[n_init] = n_ali / (1 << (n_init - 1));
        if (L_ini[n_init] <= L_ini_min) {
            L_ini[n_init] = L_ini_min;
            goto done_ini;
        }
    }
    n_init++;
    L_ini[n_init] = L_ini_min;
done_ini:;

    double score_max = -1.0;
    int ka0 = 0;
    double u[3][3], t[3];
    int *k_ali = w->k_ali, *k_ali0 = w->k_ali0, *i_ali = w->i_ali;
    void (*sfun)(tmf_ws *, double[3][3], double[3]) = (kind == 2) ? rot_and_score_fun : rot_and_score_fun8;
    /* the memo relies on ordered scores; 0/0 (empty chain) yields NaN */
    int use_memo = L2 > 0 && !getenv_nomemo();
    if (use_memo) {
        w->memo_gen++;
        if (w->memo_gen == 0) { memset(w->memo, 0, sizeof(struct tmf_memo_ent) * TMF_MEMO_CAP); w->memo_gen = 1; }
        w->memo_used = 0;
    }

    for (int i_init = 1; i_init <= n_init; i_init++) {
        int L_init = L_ini[i_init];
        int iL_max = n_ali - L_init + 1;
        int n_shift;
        if (step == 1) {
            n_shift = iL_max;
            for (int k = 1; k <= n_shift; k++) w->iL0[k] = k;
        } else {
            int k = 0;
            for (int ii = 1; ii <= iL_max; ii += step) w->iL0[++k] = ii;
            if (k == 0 || w->iL0[k] < iL_max) w->iL0[++k] = iL_max;
            n_shift = k;
        }
        for (int i_shift = 1; i_shift <= n_shift; i_shift++) {
            int iL = w->iL0[i_shift];
            int ka = L_init;
            for (int q = 0; q < L_init; q++) k_ali[q] = iL + q;
            tmf_u3b_mode1_soa(w->xa + iL, w->ya + iL, w->za + iL,
                              w->xb + iL, w->yb + iL, w->zb + iL, ka, u, t);
            w->d = d0_search - 1.0f;
            sfun(w, u, t);
            if (!(score_max >= w->score_v)) { /* as compiled: NaN replaces */
                score_max = w->score_v;
                ka0 = ka;
                memcpy(k_ali0, k_ali, sizeof(int) * (size_t)ka0);
            }
            w->d = d0_search + 1.0f;
            for (int it = 1; it <= n_it; it++) {
                ka = w->n_cut;
                memcpy(k_ali, i_ali + 1, sizeof(int) * (size_t)ka);
                if (use_memo && memo_visit(w, k_ali, ka, it)) break;
                tmf_u3b_mode1_idx(w->xa, w->ya, w->za, w->xb, w->yb, w->zb, k_ali, ka, u, t);
                sfun(w, u, t);
                if (!(score_max >= w->score_v)) { /* as compiled: NaN replaces */
                    score_max = w->score_v;
                    ka0 = ka;
                    memcpy(k_ali0, k_ali, sizeof(int) * (size_t)ka);
                }
                if (it == n_it) break;
                if (w->n_cut == ka && !memcmp(i_ali + 1, k_ali, sizeof(int) * (size_t)ka)) break;
            }
        }
    }

    if (kind != 2 || rot_out) {
        tmf_u3b_mode1_idx(w->xa, w->ya, w->za, w->xb, w->yb, w->zb, k_ali0, ka0, u, t);
        memcpy(w->u, u, sizeof(u));
        memcpy(w->t, t, sizeof(t));
        for (int j = 1; j <= L1; j++) {
            float x = w->xa[j], y = w->ya[j], z = w->za[j];
            x1[j] = rotx(u, t, 0, x, y, z);
            y1[j] = rotx(u, t, 1, x, y, z);
            z1[j] = rotx(u, t, 2, x, y, z);
        }
    } else {
        /* reference leaves common/ut at the last iterate (not read later) */
        memcpy(w->u, u, sizeof(u));
        memcpy(w->t, t, sizeof(t));
    }
    return (float)score_max;
}

/* ------------------------------------------------------------------------ */
/* DP                                                                        */
/* ------------------------------------------------------------------------ */

/* Scalar reference DP (same cell arithmetic as the SIMD kernels). */
static void dp_scalar(const tmf_dp_args *a)
{
    int n1 = a->n1, n2 = a->n2;
    size_t ld = (size_t)n1 + 1;
    float *colp = a->scratch, *colc = colp + ld;
    uint8_t *dirp = a->bits, *dirc = dirp + ld;     /* two dir columns */
    uint8_t *dbits = a->bits + 2 * ld;              /* per cell: 1 dir, 2 v>=h */
    float gap = a->gap;
    for (int i = 0; i <= n1; i++) { colp[i] = 0.0f; dirp[i] = 0; }
    for (int j = 1; j <= n2; j++) {
        colc[0] = 0.0f; dirc[0] = 0;
        uint8_t *cb = dbits + (size_t)j * ld;
        for (int i = 1; i <= n1; i++) {
            float sc;
            if (a->implicit) {
                float dx = a->xr[i] - a->x2[j], dy = a->yr[i] - a->y2[j], dz = a->zr[i] - a->z2[j];
                float dd = (dx * dx + dy * dy) + dz * dz;
                sc = 1.0f / (dd * a->rc + 1.0f);
            } else {
                sc = a->score[(size_t)j * ld + i];
            }
            float D = colp[i - 1] + sc;
            float H = colc[i - 1];
            if (dirc[i - 1]) H = H + gap;
            float V = colp[i];
            if (dirp[i]) V = V + gap;
            int vge = V >= H;
            if (D >= H && D >= V) { dirc[i] = 1; colc[i] = D; }
            else { dirc[i] = 0; colc[i] = vge ? V : H; }
            cb[i] = (uint8_t)(dirc[i] | (vge << 1));
        }
        float *tf = colp; colp = colc; colc = tf;
        uint8_t *tu = dirp; dirp = dirc; dirc = tu;
    }
    int *invmap = a->invmap;
    for (int j = 1; j <= n2; j++) invmap[j] = -1;
    int i = n1, j = n2;
    while (i > 0 && j > 0) {
        uint8_t c = dbits[(size_t)j * ld + i];
        if (c & 1) { invmap[j] = i; i--; j--; }
        else if (c & 2) j--;
        else i--;
    }
}

static void dp(tmf_ws *w)
{
    tmf_dp_args a;
    a.n1 = w->n1; a.n2 = w->n2;
    a.gap = w->gap_open;
    a.implicit = w->sc_implicit;
    a.xr = w->rxr; a.yr = w->ryr; a.zr = w->rzr;
    a.x2 = w->x2; a.y2 = w->y2; a.z2 = w->z2;
    a.rc = w->sc_rc;
    a.score = w->score;
    a.scratch = w->dp_scratch;
    a.bits = w->dp_bits;
    a.invmap = w->invmap;
    if (w->sc_implicit) {
        for (int i = 1; i <= w->n1; i++) {
            float x = w->x1[i], y = w->y1[i], z = w->z1[i];
            w->rxr[i] = rotx(w->sc_u, w->sc_t, 0, x, y, z);
            w->ryr[i] = rotx(w->sc_u, w->sc_t, 1, x, y, z);
            w->rzr[i] = rotx(w->sc_u, w->sc_t, 2, x, y, z);
        }
    }
    if (tmf_isa_level < 0) tmf_isa_level = tmf_detect_isa();
#if defined(__x86_64__)
    if (tmf_isa_level == 3) { tmf_dp_avx512(&a); return; }
    if (tmf_isa_level == 2) { tmf_dp_avx2(&a); return; }
#endif
    dp_scalar(&a);
}

/* ------------------------------------------------------------------------ */
/* get_GL                                                                    */
/* ------------------------------------------------------------------------ */
/* sum of 1/(dis2*rc+1) over 1..n with the reference's 4-lane reduction */
static inline float gl_sum4(const float *dis2, int n, float rc)
{
    if (n < 4) {
        float s = 0.0f;
        for (int i = 1; i <= n; i++) s = s + 1.0f / (dis2[i] * rc + 1.0f);
        return s;
    }
    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    int nv = n / 4;
    for (int b = 0; b < nv; b++) {
        int i = 1 + 4 * b;
        v0 = v0 + 1.0f / (dis2[i] * rc + 1.0f);
        v1 = v1 + 1.0f / (dis2[i + 1] * rc + 1.0f);
        v2 = v2 + 1.0f / (dis2[i + 2] * rc + 1.0f);
        v3 = v3 + 1.0f / (dis2[i + 3] * rc + 1.0f);
    }
    float s = (v0 + v2) + (v1 + v3);
    for (int i = 4 * nv + 1; i <= n; i++) s = s + 1.0f / (dis2[i] * rc + 1.0f);
    return s;
}

static inline void gl_u3b_filtered(const tmf_ws *w, int n_al, float d002t,
                                   double u[3][3], double t[3])
{
    double rms;
    for (;;) {
        double s1x = 0, s1y = 0, s1z = 0, s2x = 0, s2y = 0, s2z = 0;
        double sxx = 0, sxy = 0, sxz = 0, syx = 0, syy = 0, syz = 0, szx = 0, szy = 0, szz = 0;
        int cnt = 0;
        for (int i = 1; i <= n_al; i++) {
            if (w->dis2[i] <= d002t) {
                double c1x = (double)w->xo1[i], c1y = (double)w->yo1[i], c1z = (double)w->zo1[i];
                double c2x = (double)w->xo2[i], c2y = (double)w->yo2[i], c2z = (double)w->zo2[i];
                s1x += c1x; s1y += c1y; s1z += c1z;
                s2x += c2x; s2y += c2y; s2z += c2z;
                sxx += c1x * c2x; sxy += c1x * c2y; sxz += c1x * c2z;
                syx += c1y * c2x; syy += c1y * c2y; syz += c1y * c2z;
                szx += c1z * c2x; szy += c1z * c2y; szz += c1z * c2z;
                cnt++;
            }
        }
        if (cnt < 3 && n_al > 3) { d002t = d002t + 0.5f; continue; }
        tmf_u3b_sums S = {s1x, s1y, s1z, s2x, s2y, s2z, sxx, sxy, sxz, syx, syy, syz, szx, szy, szz};
        tmf_u3b_finish(&S, cnt, 1, 0.0, &rms, u, t);
        return;
    }
}

static inline float gl_sum4_inv(const float *inv, int n)
{
    if (n < 4) {
        float s = 0.0f;
        for (int i = 1; i <= n; i++) s = s + inv[i];
        return s;
    }
    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    int nv = n / 4;
    for (int b = 0; b < nv; b++) {
        int i = 1 + 4 * b;
        v0 = v0 + inv[i];
        v1 = v1 + inv[i + 1];
        v2 = v2 + inv[i + 2];
        v3 = v3 + inv[i + 3];
    }
    float s = (v0 + v2) + (v1 + v3);
    for (int i = 4 * nv + 1; i <= n; i++) s = s + inv[i];
    return s;
}

static float get_GL(tmf_ws *w)
{
    int n_al = 0;
    double s1x = 0, s1y = 0, s1z = 0, s2x = 0, s2y = 0, s2z = 0;
    double sxx = 0, sxy = 0, sxz = 0, syx = 0, syy = 0, syz = 0, szx = 0, szy = 0, szz = 0;
    for (int j = 1; j <= w->n2; j++) {
        int i = w->invmap[j];
        if (i > 0) {
            n_al++;
            float x1 = w->x1[i], y1 = w->y1[i], z1 = w->z1[i];
            float x2 = w->x2[j], y2 = w->y2[j], z2 = w->z2[j];
            w->xo1[n_al] = x1; w->yo1[n_al] = y1; w->zo1[n_al] = z1;
            w->xo2[n_al] = x2; w->yo2[n_al] = y2; w->zo2[n_al] = z2;
            double c1x = (double)x1, c1y = (double)y1, c1z = (double)z1;
            double c2x = (double)x2, c2y = (double)y2, c2z = (double)z2;
            s1x += c1x; s1y += c1y; s1z += c1z;
            s2x += c2x; s2y += c2y; s2z += c2z;
            sxx += c1x * c2x; sxy += c1x * c2y; sxz += c1x * c2z;
            syx += c1y * c2x; syy += c1y * c2y; syz += c1y * c2z;
            szx += c1z * c2x; szy += c1z * c2y; szz += c1z * c2z;
        }
    }
    double u[3][3], t[3], rms;
    tmf_u3b_sums S = {s1x, s1y, s1z, s2x, s2y, s2z, sxx, sxy, sxz, syx, syy, syz, szx, szy, szz};
    tmf_u3b_finish(&S, n_al, 1, 0.0, &rms, u, t);
    float rc = 1.0f / (w->d0 * w->d0);
    rotx_dist2_dispatch(u, t, w->xo1 + 1, w->yo1 + 1, w->zo1 + 1,
                        w->xo2 + 1, w->yo2 + 1, w->zo2 + 1,
                        n_al, rc, NULL, NULL, NULL, w->dis2 + 1, w->inv_buf + 1);
    float GL = 0.0f;
    for (int i = 1; i <= n_al; i++) GL = GL + w->inv_buf[i];

    gl_u3b_filtered(w, n_al, w->d002, u, t);
    rotx_dist2_dispatch(u, t, w->xo1 + 1, w->yo1 + 1, w->zo1 + 1,
                        w->xo2 + 1, w->yo2 + 1, w->zo2 + 1,
                        n_al, rc, NULL, NULL, NULL, w->dis2 + 1, w->inv_buf + 1);
    float G2 = gl_sum4_inv(w->inv_buf, n_al);

    gl_u3b_filtered(w, n_al, w->d002 + 1.0f, u, t);
    /* the reference's scalar remainder of this loop sums (dy2+dz2)+dx2 */
    int nvec = n_al >= 4 ? (n_al / 4) * 4 : 0;
    if (nvec > 0) {
        rotx_dist2_dispatch(u, t, w->xo1 + 1, w->yo1 + 1, w->zo1 + 1,
                            w->xo2 + 1, w->yo2 + 1, w->zo2 + 1,
                            nvec, rc, NULL, NULL, NULL, w->dis2 + 1, w->inv_buf + 1);
    }
    for (int i = nvec + 1; i <= n_al; i++) {
        float xx = rotx(u, t, 0, w->xo1[i], w->yo1[i], w->zo1[i]);
        float yy = rotx(u, t, 1, w->xo1[i], w->yo1[i], w->zo1[i]);
        float zz = rotx(u, t, 2, w->xo1[i], w->yo1[i], w->zo1[i]);
        float dx = xx - w->xo2[i], dy = yy - w->yo2[i], dz = zz - w->zo2[i];
        float d2 = (dy * dy + dz * dz) + dx * dx;
        w->dis2[i] = d2;
        w->inv_buf[i] = 1.0f / (d2 * rc + 1.0f);
    }
    float G3 = gl_sum4_inv(w->inv_buf, n_al);
    if (G2 > GL) GL = G2;
    if (G3 > GL) GL = G3;
    return GL;
}

/* ------------------------------------------------------------------------ */
/* get_score / get_score1                                                    */
/* ------------------------------------------------------------------------ */
/* The score matrix of the reference, 1/(dis^2/d0^2 + 1), is consumed by
 * exactly one DP; it is kept implicit (superposition + d0) and evaluated
 * inside the DP kernel.  materialize_score() writes it out when a caller
 * needs to modify it. */
static void fill_score(tmf_ws *w, double u[3][3], double t[3], float d02)
{
    memcpy(w->sc_u, u, sizeof(w->sc_u));
    memcpy(w->sc_t, t, sizeof(w->sc_t));
    w->sc_rc = 1.0f / d02;
    w->sc_implicit = 1;
}

static void materialize_score(tmf_ws *w)
{
    if (!w->sc_implicit) return;
    float rc = w->sc_rc;
    int n1 = w->n1, n2 = w->n2;
    size_t ld = (size_t)n1 + 1;
    for (int i = 1; i <= n1; i++) {
        float xx = rotx(w->sc_u, w->sc_t, 0, w->x1[i], w->y1[i], w->z1[i]);
        float yy = rotx(w->sc_u, w->sc_t, 1, w->x1[i], w->y1[i], w->z1[i]);
        float zz = rotx(w->sc_u, w->sc_t, 2, w->x1[i], w->y1[i], w->z1[i]);
        for (int j = 1; j <= n2; j++) {
            float dd = dist2f(xx, yy, zz, w->x2[j], w->y2[j], w->z2[j]);
            w->score[(size_t)j * ld + i] = 1.0f / (dd * rc + 1.0f);
        }
    }
    w->sc_implicit = 0;
}

static void get_score(tmf_ws *w)
{
    int n_al = 0;
    for (int j = 1; j <= w->n2; j++) {
        int i = w->invmap[j];
        if (i > 0) {
            n_al++;
            w->tx1[n_al] = w->x1[i]; w->ty1[n_al] = w->y1[i]; w->tz1[n_al] = w->z1[i];
            w->tx2[n_al] = w->x2[j]; w->ty2[n_al] = w->y2[j]; w->tz2[n_al] = w->z2[j];
        }
    }
    float TM = tm_engine(w, 0, w->d0, n_al, w->tx1, w->ty1, w->tz1, n_al, w->tx2, w->ty2,
                         w->tz2, 1, 40);
    w->TM = TM * (float)n_al / w->anseq;
    fill_score(w, w->u, w->t, w->d0 * w->d0);
}

static void get_score1(tmf_ws *w)
{
    double s1x = 0, s1y = 0, s1z = 0, s2x = 0, s2y = 0, s2z = 0;
    double sxx = 0, sxy = 0, sxz = 0, syx = 0, syy = 0, syz = 0, szx = 0, szy = 0, szz = 0;
    int n_al = 0;
    for (int j = 1; j <= w->n2; j++) {
        int i = w->invmap[j];
        if (i > 0) {
            double c1x = (double)w->x1[i], c1y = (double)w->y1[i], c1z = (double)w->z1[i];
            double c2x = (double)w->x2[j], c2y = (double)w->y2[j], c2z = (double)w->z2[j];
            s1x += c1x; s1y += c1y; s1z += c1z;
            s2x += c2x; s2y += c2y; s2z += c2z;
            sxx += c1x * c2x; sxy += c1x * c2y; sxz += c1x * c2z;
            syx += c1y * c2x; syy += c1y * c2y; syz += c1y * c2z;
            szx += c1z * c2x; szy += c1z * c2y; szz += c1z * c2z;
            n_al++;
        }
    }
    double u[3][3], t[3], rms;
    tmf_u3b_sums S = {s1x, s1y, s1z, s2x, s2y, s2z, sxx, sxy, sxz, syx, syy, syz, szx, szy, szz};
    tmf_u3b_finish(&S, n_al, 1, 0.0, &rms, u, t);
    float d01 = w->d0 + 1.5f;
    if (d01 < w->d0_min) d01 = w->d0_min;
    float d02 = d01 * d01;
    fill_score(w, u, t, d02);
}

/* ------------------------------------------------------------------------ */
/* initial alignments                                                        */
/* ------------------------------------------------------------------------ */
static void get_initial1(tmf_ws *w, int fast)
{
    float aL = (float)(w->n1 < w->n2 ? w->n1 : w->n2);
    int idel = (int)(aL / 2.0f);
    if (idel <= 5) idel = 5;
    int n1 = -w->n2 + idel, n2 = w->n1 - idel;
    float GL_max = 0.0f;
    int stepk = fast ? 5 : 1;
    for (int ishift = n1; ishift <= n2; ishift += stepk) {
        int L = 0;
        for (int j = 1; j <= w->n2; j++) {
            int i = j + ishift;
            if (i >= 1 && i <= w->n1) { L++; w->invmap[j] = i; }
            else w->invmap[j] = -1;
        }
        if (L >= idel) {
            float GL = get_GL(w);
            if (GL > GL_max) {
                GL_max = GL;
                memcpy(w->invmap_i + 1, w->invmap + 1, sizeof(int) * (size_t)w->n2);
            }
        }
    }
}

static inline float diszy(const float *x, const float *y, const float *z, int i1, int i2)
{
    float dx = x[i1] - x[i2], dy = y[i1] - y[i2], dz = z[i1] - z[i2];
    return sqrtf((dx * dx + dy * dy) + dz * dz);
}

static int make_sec(float d13, float d14, float d15, float d24, float d25, float d35)
{
    float delta = 2.1f;
    if (fabsf(d15 - 6.37f) < delta && fabsf(d14 - 5.18f) < delta &&
        fabsf(d25 - 5.18f) < delta && fabsf(d13 - 5.45f) < delta &&
        fabsf(d24 - 5.45f) < delta && fabsf(d35 - 5.45f) < delta)
        return 2;
    delta = 1.42f;
    if (fabsf(d15 - 13.0f) < delta && fabsf(d14 - 10.4f) < delta &&
        fabsf(d25 - 10.4f) < delta && fabsf(d13 - 6.1f) < delta &&
        fabsf(d24 - 6.1f) < delta && fabsf(d35 - 6.1f) < delta)
        return 4;
    if (d15 < 8.0f) return 3;
    return 1;
}

static void assign_sec(const float *x, const float *y, const float *z, int n, int *sec)
{
    for (int i = 1; i <= n; i++) {
        sec[i] = 1;
        int j1 = i - 2, j2 = i - 1, j3 = i, j4 = i + 1, j5 = i + 2;
        if (j1 >= 1 && j5 <= n) {
            float d13 = diszy(x, y, z, j1, j3), d14 = diszy(x, y, z, j1, j4);
            float d15 = diszy(x, y, z, j1, j5), d24 = diszy(x, y, z, j2, j4);
            float d25 = diszy(x, y, z, j2, j5), d35 = diszy(x, y, z, j3, j5);
            sec[i] = make_sec(d13, d14, d15, d24, d25, d35);
        }
    }
}

static void get_initial2(tmf_ws *w)
{
    assign_sec(w->x1, w->y1, w->z1, w->n1, w->isec);
    assign_sec(w->x2, w->y2, w->z2, w->n2, w->jsec);
    size_t ld = (size_t)w->n1 + 1;
    for (int j = 1; j <= w->n2; j++)
        for (int i = 1; i <= w->n1; i++)
            w->score[(size_t)j * ld + i] = (w->isec[i] == w->jsec[j]) ? 1.0f : 0.0f;
    w->sc_implicit = 0;
    w->gap_open = -1.0f;
    dp(w);
    memcpy(w->invmap_i + 1, w->invmap + 1, sizeof(int) * (size_t)w->n2);
}

static void get_initial3(tmf_ws *w)
{
    memcpy(w->invmap + 1, w->invmap0 + 1, sizeof(int) * (size_t)w->n2);
    get_score1(w);
    materialize_score(w);
    size_t ld = (size_t)w->n1 + 1;
    for (int j = 1; j <= w->n2; j++)
        for (int i = 1; i <= w->n1; i++)
            if (w->isec[i] == w->jsec[j]) w->score[(size_t)j * ld + i] = 0.5f + w->score[(size_t)j * ld + i];
    w->gap_open = -1.0f;
    dp(w);
    memcpy(w->invmap_i + 1, w->invmap + 1, sizeof(int) * (size_t)w->n2);
}

static void get_initial4(tmf_ws *w, int fast)
{
    const float fra_min = fast ? 8.0f : 4.0f;
    const float fra_min1 = fra_min - 1.0f;
    const float dcu0 = 4.25f;
    float GL_max = 0.0f;
    int *ifr = w->ifr;
    for (int k = 2; k >= 1; k--) {
        const float *x = (k == 1) ? w->x1 : w->x2;
        const float *y = (k == 1) ? w->y1 : w->y2;
        const float *z = (k == 1) ? w->z1 : w->z2;
        const int *mm = (k == 1) ? w->mm1 : w->mm2;
        int nseq0 = (k == 1) ? w->n1 : w->n2;
        float dcu = dcu0;
        float r_min = (float)nseq0 / 3.0f;
        if (r_min > fra_min) r_min = fra_min;
        int best_start, Lfr_max;
        for (;;) {
            int cur_start = 1, cur_len = 1;
            best_start = 1; Lfr_max = 0;
            /* first fragment */
            int nfr_len_first = 1;
            (void)nfr_len_first;
            for (int i = 2; i <= nseq0; i++) {
                float dis = diszy(x, y, z, i - 1, i);
                int contin = 0;
                if (dcu > dcu0) {
                    if (dis < dcu) contin = 1;
                } else if (mm[i] == mm[i - 1] + 1) {
                    if (dis < dcu) contin = 1;
                }
                if (contin) cur_len++;
                else {
                    if (Lfr_max < cur_len) { Lfr_max = cur_len; best_start = cur_start; }
                    cur_start = i; cur_len = 1;
                }
            }
            if (Lfr_max < cur_len) { Lfr_max = cur_len; best_start = cur_start; }
            if ((float)Lfr_max < r_min) { dcu = dcu + 0.01f; continue; }
            break;
        }
        int L_fr = Lfr_max;
        for (int i = 1; i <= L_fr; i++) ifr[i] = best_start + i - 1;
        if (k == 1) {
            if (L_fr == w->n1) {
                int n1 = (int)((float)w->n1 * 0.1f);
                int n2 = (int)((float)w->n1 * 0.89f);
                int j = 0;
                for (int i = n1; i <= n2; i++) { j++; ifr[j] = ifr[n1 + j]; }
                L_fr = j;
            }
            int nseq1_ = L_fr;
            float aL = (float)(nseq1_ < w->n2 ? nseq1_ : w->n2);
            int idel = (int)(aL / 2.5f);
            if ((float)idel <= fra_min1) idel = (int)fra_min1;
            int n1 = -w->n2 + idel, n2 = nseq1_ - idel;
            int stepk = fast ? 3 : 1;
            for (int ishift = n1; ishift <= n2; ishift += stepk) {
                int L = 0;
                for (int j = 1; j <= w->n2; j++) {
                    int i = j + ishift;
                    if (i >= 1 && i <= nseq1_) { L++; w->invmap[j] = ifr[i]; }
                    else w->invmap[j] = -1;
                }
                if (L >= idel) {
                    float GL = get_GL(w);
                    if (GL > GL_max) {
                        GL_max = GL;
                        memcpy(w->invmap_i + 1, w->invmap + 1, sizeof(int) * (size_t)w->n2);
                    }
                }
            }
        } else {
            if (L_fr == w->n2) {
                int n1 = (int)((float)w->n2 * 0.1f);
                int n2 = (int)((float)w->n2 * 0.89f);
                int j = 0;
                for (int i = n1; i <= n2; i++) { j++; ifr[j] = ifr[n1 + j]; }
                L_fr = j;
            }
            int nseq2_ = L_fr;
            float aL = (float)(w->n1 < nseq2_ ? w->n1 : nseq2_);
            int idel = (int)(aL / 2.5f);
            if ((float)idel <= fra_min1) idel = (int)fra_min1;
            int n1 = -nseq2_ + idel, n2 = w->n1 - idel;
            int stepk = fast ? 3 : 1;
            for (int ishift = n1; ishift <= n2; ishift += stepk) {
                int L = 0;
                for (int j = 1; j <= w->n2; j++) w->invmap[j] = -1;
                for (int j = 1; j <= nseq2_; j++) {
                    int i = j + ishift;
                    if (i >= 1 && i <= w->n1) { L++; w->invmap[ifr[j]] = i; }
                }
                if (L >= idel) {
                    float GL = get_GL(w);
                    if (GL > GL_max) {
                        GL_max = GL;
                        memcpy(w->invmap_i + 1, w->invmap + 1, sizeof(int) * (size_t)w->n2);
                    }
                }
            }
        }
    }
}

static void get_initial5(tmf_ws *w, int fast)
{
    int n1s = w->n1, n2s = w->n2;
    float d01 = w->d0 + 1.5f;
    if (d01 < w->d0_min) d01 = w->d0_min;
    float d02 = d01 * d01;
    float GLmaxA = 0.0f;
    int aL = n1s < n2s ? n1s : n2s;
    int n_jump1 = n1s > 250 ? 45 : n1s > 200 ? 35 : n1s > 150 ? 25 : 15;
    if (n_jump1 > n1s / 3) n_jump1 = n1s / 3;
    int n_jump2 = n2s > 250 ? 45 : n2s > 200 ? 35 : n2s > 150 ? 25 : 15;
    if (n_jump2 > n2s / 3) n_jump2 = n2s / 3;
    if (fast) { n_jump1 *= 5; n_jump2 *= 5; }
    if (n_jump1 < 1) n_jump1 = 1;
    if (n_jump2 < 1) n_jump2 = 1;
    int n_frag[2] = {20, 100};
    if (n_frag[0] > aL / 3) n_frag[0] = aL / 3;
    if (n_frag[1] > aL / 2) n_frag[1] = aL / 2;
    for (int i_frag = 0; i_frag < 2; i_frag++) {
        int nf = n_frag[i_frag];
        int m1 = n1s - nf + 1, m2 = n2s - nf + 1;
        for (int ii = 1; ii <= m1; ii += n_jump1) {
            for (int jj = 1; jj <= m2; jj += n_jump2) {
                double u[3][3], t[3];
                tmf_u3b_mode1_soa(w->x1 + ii, w->y1 + ii, w->z1 + ii,
                                  w->x2 + jj, w->y2 + jj, w->z2 + jj, nf, u, t);
                fill_score(w, u, t, d02);
                dp(w);
                float GL = get_GL(w);
                if (GL > GLmaxA) {
                    GLmaxA = GL;
                    memcpy(w->invmap_i + 1, w->invmap + 1, sizeof(int) * (size_t)w->n2);
                }
            }
        }
    }
}

/* ------------------------------------------------------------------------ */
/* standard_TMscore (user alignments)                                        */
/* ------------------------------------------------------------------------ */
static void standard_tmscore(tmf_ws *w, float *TM2, int *L_ali, float *RMSD)
{
    w->d0_min = 0.5f;
    float anseq = (float)w->n2;
    float d0;
    if (anseq > 21.0f) d0 = 1.24f * tmf_cbrt(anseq - 15.0f) - 1.8f;
    else d0 = w->d0_min;
    if (d0 < w->d0_min) d0 = w->d0_min;
    int n_al = 0;
    double *r1 = w->r1, *r2 = w->r2;
    for (int j = 1; j <= w->n2; j++) {
        if (w->invmap[j] > 0) {
            int i = w->invmap[j];
            n_al++;
            w->tx1[n_al] = w->x1[i]; w->ty1[n_al] = w->y1[i]; w->tz1[n_al] = w->z1[i];
            w->tx2[n_al] = w->x2[j]; w->ty2[n_al] = w->y2[j]; w->tz2[n_al] = w->z2[j];
            int k = n_al - 1;
            r1[3 * k] = w->x1[i]; r1[3 * k + 1] = w->y1[i]; r1[3 * k + 2] = w->z1[i];
            r2[3 * k] = w->x2[j]; r2[3 * k + 1] = w->y2[j]; r2[3 * k + 2] = w->z2[j];
        }
    }
    double u[3][3], t[3], rms;
    tmf_u3b(r1, r2, n_al, 0, &rms, u, t);
    *L_ali = n_al;
    *RMSD = (float)sqrt(rms / (double)n_al);
    float TM8 = tm_engine(w, 2, d0, n_al, w->tx1, w->ty1, w->tz1, n_al, w->tx2, w->ty2, w->tz2, 0, 1);
    *TM2 = TM8 * (float)n_al / anseq;
}

static void user_invmap(tmf_ws *w, const tmf_user_aln *ua, int stick)
{
    for (int j = 1; j <= w->n2; j++) w->invmap[j] = -1;
    int i1 = 0, i2 = 0;
    int L = ua->len1 < ua->len2 ? ua->len1 : ua->len2;
    for (int i = 0; i < L; i++) {
        if (ua->seq1[i] != '-') i1++;
        if (stick && i1 > w->n1) continue;
        if (ua->seq2[i] != '-') {
            i2++;
            if (i2 > w->n2) continue;
            if (ua->seq1[i] != '-') w->invmap[i2] = i1;
        }
    }
}

/* ------------------------------------------------------------------------ */
/* TM_align driver                                                           */
/* ------------------------------------------------------------------------ */
static inline void take_if_better(tmf_ws *w)
{
    if (w->TM > w->TMmax) {
        w->TMmax = w->TM;
        memcpy(w->invmap0 + 1, w->invmap + 1, sizeof(int) * (size_t)w->n2);
    }
}

static void dp_iterate(tmf_ws *w, int g_first, int n_iter, int check_conv, float *TM_old)
{
    static const float gapp[3] = {0.0f, -0.6f, 0.0f};
    for (int ig = g_first; ig <= 2; ig++) {
        w->gap_open = gapp[ig];
        for (int id = 1; id <= n_iter; id++) {
            dp(w);
            get_score(w);
            take_if_better(w);
            if (check_conv) {
                if (id > 1) {
                    float diff = fabsf(w->TM - *TM_old);
                    if (diff < 0.000001f) break;
                }
                *TM_old = w->TM;
            }
        }
    }
}

static void tm_align_search(tmf_ws *w, const tmf_opts *o, const tmf_user_aln *ua,
                            float *TM_ali, int *L_ali, float *rmsd_ali)
{
    w->TMmax = 0.0f;
    float ddcc = 0.4f;
    if (w->anseq <= 40.0f) ddcc = 0.1f;
    float TM_old = 0.0f;
    int it_long = o->fast ? 2 : 30;

    if (o->stick) {
        user_invmap(w, ua, 1);
        standard_tmscore(w, TM_ali, L_ali, rmsd_ali);
        get_score(w);
        take_if_better(w);
        return;
    }
    get_initial1(w, o->fast);
    memcpy(w->invmap + 1, w->invmap_i + 1, sizeof(int) * (size_t)w->n2);
    get_score(w);
    take_if_better(w);
    dp_iterate(w, 1, it_long, 1, &TM_old);

    get_initial2(w);
    memcpy(w->invmap + 1, w->invmap_i + 1, sizeof(int) * (size_t)w->n2);
    get_score(w);
    take_if_better(w);
    if (!(w->TM <= w->TMmax * 0.2f)) dp_iterate(w, 1, it_long, 1, &TM_old);

    get_initial5(w, o->fast);
    memcpy(w->invmap + 1, w->invmap_i + 1, sizeof(int) * (size_t)w->n2);
    get_score(w);
    take_if_better(w);
    if (!(w->TM <= w->TMmax * ddcc)) dp_iterate(w, 1, 2, 1, &TM_old);

    get_initial3(w);
    memcpy(w->invmap + 1, w->invmap_i + 1, sizeof(int) * (size_t)w->n2);
    get_score(w);
    take_if_better(w);
    if (!(w->TM <= w->TMmax * ddcc)) dp_iterate(w, 1, it_long, 1, &TM_old);

    get_initial4(w, o->fast);
    memcpy(w->invmap + 1, w->invmap_i + 1, sizeof(int) * (size_t)w->n2);
    get_score(w);
    take_if_better(w);
    if (!(w->TM <= w->TMmax * ddcc)) dp_iterate(w, 2, 2, 0, &TM_old);

    if (o->seed) {
        user_invmap(w, ua, 0);
        standard_tmscore(w, TM_ali, L_ali, rmsd_ali);
        get_score(w);
        take_if_better(w);
        dp_iterate(w, 1, 30, 0, &TM_old);
    }
}

static float d0_of_len(float anseq)
{
    float d0;
    if (anseq > 21.0f) d0 = 1.24f * tmf_cbrt(anseq - 15.0f) - 1.8f;
    else d0 = 0.5f;
    if (d0 < 0.5f) d0 = 0.5f;
    return d0;
}

void tmf_pair_params(int n1, int n2, const tmf_opts *o, float *P)
{
    float anseq_min = (float)(n1 < n2 ? n1 : n2);
    float d0;
    if (anseq_min > 19.0f) d0 = 1.24f * tmf_cbrt(anseq_min - 15.0f) - 1.8f;
    else d0 = 0.168f;
    float d0_min = d0 + 0.8f;
    if (d0 < d0_min) d0 = d0_min;
    float d00 = d0;
    if (d00 > 8.0f) d00 = 8.0f;
    if (d00 < 4.5f) d00 = 4.5f;
    P[TMF_P_ANSEQ] = anseq_min;
    P[TMF_P_D8] = 1.5f * tmf_pow03(anseq_min) + 3.5f;
    P[TMF_P_D0] = d0;
    P[TMF_P_D0MIN] = d0_min;
    P[TMF_P_D00] = d00;
    P[TMF_P_D002] = d00 * d00;
    P[TMF_P_D0_1] = d0_of_len((float)n1);
    P[TMF_P_D0_2] = d0_of_len((float)n2);
    P[TMF_P_AN_AVE] = (float)(n1 + n2) / 2.0f;
    P[TMF_P_D0_AVE] = d0_of_len(P[TMF_P_AN_AVE]);
    P[TMF_P_AN_FIX] = (float)(o ? o->l_fix : 0);
    P[TMF_P_D0_FIX] = d0_of_len(P[TMF_P_AN_FIX]);
}

int tmf_align(tmf_ws *w, const tmf_chain *a, const tmf_chain *b, const tmf_opts *o,
              const tmf_user_aln *ua, tmf_result *r)
{
    int n1 = a->n, n2 = b->n;
    ws_reserve(w, n1, n2);
    w->n1 = n1; w->n2 = n2;
    w->x1 = a->x; w->y1 = a->y; w->z1 = a->z; w->mm1 = a->resi;
    w->x2 = b->x; w->y2 = b->y; w->z2 = b->z; w->mm2 = b->resi;
    memset(w->invmap0, 0, sizeof(int) * ((size_t)w->capn + 1));
    memset(w->invmap_i, 0, sizeof(int) * ((size_t)w->capn + 1));

    float P[TMF_NPARAM];
    tmf_pair_params(n1, n2, o, P);
    w->d0 = P[TMF_P_D0]; w->d0_min = P[TMF_P_D0MIN]; w->d00 = P[TMF_P_D00];
    w->d002 = P[TMF_P_D002]; w->d8 = P[TMF_P_D8]; w->anseq = P[TMF_P_ANSEQ];

    float TM_ali = 0, rmsd_ali = 0;
    int L_ali = 0;
    tm_align_search(w, o, ua, &TM_ali, &L_ali, &rmsd_ali);
    r->tm_ali = TM_ali; r->l_ali = L_ali; r->rmsd_ali = rmsd_ali;

    /* refine alignment by cutting dis > d8 */
    float *xt1 = w->tx1, *yt1 = w->ty1, *zt1 = w->tz1;
    float *xt2 = w->tx2, *yt2 = w->ty2, *zt2 = w->tz2;
    int *m1 = r->m1, *m2 = r->m2;
    int n_al = 0;
    for (int j = 1; j <= n2; j++) {
        if (w->invmap0[j] > 0) {
            int i = w->invmap0[j];
            n_al++;
            xt1[n_al] = w->x1[i]; yt1[n_al] = w->y1[i]; zt1[n_al] = w->z1[i];
            xt2[n_al] = w->x2[j]; yt2[n_al] = w->y2[j]; zt2[n_al] = w->z2[j];
            m1[n_al] = i; m2[n_al] = j;
        }
    }
    (void)tm_engine(w, 1, w->d0, n_al, xt1, yt1, zt1, n_al, xt2, yt2, zt2, 1, 1);
    int j = 0;
    double *r1 = w->r1, *r2 = w->r2;
    for (int i = 1; i <= n_al; i++) {
        float dx = xt1[i] - xt2[i], dy = yt1[i] - yt2[i], dz = zt1[i] - zt2[i];
        float dis2 = sqrtf((dx * dx + dy * dy) + dz * dz);
        if (dis2 <= w->d8 || o->stick) {
            j++;
            xt1[j] = xt1[i]; yt1[j] = yt1[i]; zt1[j] = zt1[i];
            xt2[j] = xt2[i]; yt2[j] = yt2[i]; zt2[j] = zt2[i];
            int k = j - 1;
            r1[3 * k] = xt1[i]; r1[3 * k + 1] = yt1[i]; r1[3 * k + 2] = zt1[i];
            r2[3 * k] = xt2[i]; r2[3 * k + 1] = yt2[i]; r2[3 * k + 2] = zt2[i];
            m1[j] = m1[i]; m2[j] = m2[i];
        }
    }
    int n8_al = j;
    r->n8_al = n8_al;
    double u[3][3], t[3], rms;
    tmf_u3b(r1, r2, n8_al, 0, &rms, u, t);
    r->rmsd = (float)sqrt(rms / (double)n8_al);

    /* output TM-scores */
    w->d0_min = 0.5f;
    int irmx = o->need_rot ? 1 : 0;
    float anseq = (float)n1;
    float d0 = d0_of_len(anseq);
    float TM8 = tm_engine(w, 2, d0, n8_al, xt1, yt1, zt1, n8_al, xt2, yt2, zt2, 0, 1);
    r->tm1 = TM8 * (float)n8_al / anseq;
    anseq = (float)n2;
    d0 = d0_of_len(anseq);
    TM8 = tm_engine(w, 2, d0, n8_al, xt1, yt1, zt1, n8_al, xt2, yt2, zt2, irmx, 1);
    r->tm2 = TM8 * (float)n8_al / anseq;
    if (o->ave) {
        anseq = (float)(n1 + n2) / 2.0f;
        d0 = d0_of_len(anseq);
        TM8 = tm_engine(w, 2, d0, n8_al, xt1, yt1, zt1, n8_al, xt2, yt2, zt2, irmx, 1);
        r->tm_ave = TM8 * (float)n8_al / anseq;
    }
    if (o->fix) {
        anseq = (float)o->l_fix;
        d0 = d0_of_len(anseq);
        TM8 = tm_engine(w, 2, d0, n8_al, xt1, yt1, zt1, n8_al, xt2, yt2, zt2, irmx, 1);
        r->tm_fix = TM8 * (float)n8_al / anseq;
    }
    if (o->dfix) {
        d0 = o->d0_fix;
        TM8 = tm_engine(w, 2, d0, n8_al, xt1, yt1, zt1, n8_al, xt2, yt2, zt2, irmx, 1);
        r->tm_d0 = TM8 * (float)n8_al / (float)n2;
    }
    r->d0_out_last = d0;
    r->anseq_out_last = anseq;

    /* rotation matrix for -m / -o */
    r->have_matrix = 0;
    if (o->need_rot) {
        int L = 0;
        for (int i = 1; i <= n8_al; i++) {
            int k = m1[i];
            r1[3 * L] = w->x1[k]; r1[3 * L + 1] = w->y1[k]; r1[3 * L + 2] = w->z1[k];
            r2[3 * L] = xt1[i]; r2[3 * L + 1] = yt1[i]; r2[3 * L + 2] = zt1[i];
            L++;
        }
        if (L > 3) {
            tmf_u3b(r1, r2, L, 1, &rms, r->u, r->t);
            r->have_matrix = 1;
        } else {
            memcpy(r->u, u, sizeof(u));
            memcpy(r->t, t, sizeof(t));
        }
    }
    for (int i = 1; i <= n8_al; i++) {
        float dx = xt1[i] - xt2[i], dy = yt1[i] - yt2[i], dz = zt1[i] - zt2[i];
        r->dpair[i] = sqrtf((dx * dx + dy * dy) + dz * dz);
        if (r->xs1) { r->xs1[i] = xt1[i]; r->ys1[i] = yt1[i]; r->zs1[i] = zt1[i]; }
    }
    return 0;
}

/* ------------------------------------------------------------------------ */
/* run-time ISA selection                                                    */
/* ------------------------------------------------------------------------ */
static int tmf_detect_isa(void)
{
    int hw = 0;
#if defined(__x86_64__)
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
        __builtin_cpu_supports("avx512vl") && __builtin_cpu_supports("avx512dq"))
        hw = 3;
    else if (__builtin_cpu_supports("avx2"))
        hw = 2;
#endif
    /* TMALIGN_FAST_ISA=scalar|avx2|avx512 caps the level (never above hardware) */
    const char *e = getenv("TMALIGN_FAST_ISA");
    if (e) {
        int want = hw;
        if (!strcmp(e, "scalar")) want = 0;
        else if (!strcmp(e, "avx2")) want = 2;
        else if (!strcmp(e, "avx512")) want = 3;
        if (want < hw) hw = want;
    }
    return hw;
}

const char *tmf_simd_name(void)
{
    if (tmf_isa_level < 0) tmf_isa_level = tmf_detect_isa();
    switch (tmf_isa_level) {
    case 3: return "avx512";
    case 2: return "avx2";
    default: return "scalar";
    }
}
