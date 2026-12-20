/* Blocked local forward-backward (affine gaps) over a dense score matrix, in scaled
 * probability space, giving posterior match probabilities P[i][j]. Rows = query range,
 * columns = target range. Lane/blocking structure reproduces the reference rounding. */
#ifndef LOL_FWBW_H
#define LOL_FWBW_H
#include "lol_vec.h"
#include <float.h>

#define FB_BLK 16
#define FB_VS 8
#define FB_MINEXP (-125.0f)

typedef struct {
    int cap, ld;            /* row capacity, row stride (floats) */
    float *sf;              /* scaled scores [cap*ld] */
    float *zm;              /* log forward (+backward) -> posterior P [cap*ld] */
    float vj[FB_BLK], wj[FB_BLK], ege[FB_BLK];
    float go, ge, temperature, exp_go, exp_ge;
    float maxP, max_zm, sum_exp;
    int rows, cols, colpad, blocks;
    uint64_t cells, calls;
    float *ex;              /* exp of scaled scores (0 in padding) [cap*ld] */
    float *bw;              /* log backward ZM [cap*ld] */
    struct fbch *ch;        /* chain state [2*nbmax] */
    int nbmax;
} fwbw;

/* State of one (direction, column block) chain of the blocked recursion. */
typedef struct fbch {
    v8 zmP[2], zeS[2], zfS[2];  /* previous-row ZM and current ZE/ZF for block columns 1..16 */
    v8 vmx; v8i vnan;           /* forward chain: running max of stored log ZM (from NaN) and NaN seen */
    float zmP0, ze0, zf0, zmC0; /* column-0 boundary values */
    float zr[8][4];             /* ring of boundary values handed to the next block */
    float cur, logzm, ze_i0, mI, eI, fI;
    int start, mc, cols, nck;
} fbch;

/* [s, v0..v6]: the 8 lanes starting one column to the left */
static inline v8 vshr1(float s, v8 v) {
    return __builtin_shuffle(v, vset(s), (v8i){8, 0, 1, 2, 3, 4, 5, 6});
}

static void fb_reset_params(fwbw *f, float go, float ge, float T) {
    f->go = go; f->ge = ge; f->temperature = T;
    f->exp_go = lm_expf(go / T);
    f->exp_ge = lm_expf(ge / T);
    const float L1 = (float)(FB_BLK - 1);
    for (int i = 0; i < FB_BLK; i++) {
        float fi = (float)i;
        f->vj[i] = lm_expf(__builtin_fmaf(-fi, ge, __builtin_fmaf(L1, ge, go)) / T);
        f->wj[i] = lm_expf(__builtin_fmaf(L1, ge, -(fi * ge)) / T);
    }
    for (int i = 0; i < FB_BLK; i++) {
        float fi = (float)i;
        f->ege[i] = lm_expf(__builtin_fmaf(fi, ge, ge) / T);
    }
}

static inline void fb_first_exp(float *bc0, float *zei0, float *bp0, float *ze0, float *zf0,
                                float a0, float a1, float a2, float a3, float a4) {
    v8 v = (v8){a0, a1, a2, a3, a4, 0.0f, 0.0f, 0.0f};
    v = vexp(v);
    *bc0 = v[0]; *zei0 = v[1]; *bp0 = v[2]; *ze0 = v[3]; *zf0 = v[4];
}

/* rows [g0,g1) x cols [g2,g3) of the input matrix divided by the temperature, plus their exponentials */
static void fb_init_scores(fwbw *f, const float *in, int ild, const int *g) {
    f->rows = g[1] - g[0];
    f->cols = g[3] - g[2];
    f->colpad = ((f->cols + FB_VS - 1) / FB_VS) * FB_VS;
    f->blocks = f->cols / FB_BLK + (f->cols % FB_BLK != 0);
    const float T = f->temperature;
    const int C = f->cols, CP = f->colpad, CE = (C / FB_VS) * FB_VS;
    const v8 vT = vset(T);
    for (int i = 0; i < f->rows; i++) {
        const float *src = in + (size_t)(i + g[0]) * ild + g[2];
        float *dst = f->sf + (size_t)i * f->ld;
        float *ex = f->ex + (size_t)i * f->ld;
        int j = 0;
        for (; j < CE; j += FB_VS) {
            v8 v = vld(src + j) / vT;
            vst(dst + j, v);
            vst(ex + j, vexp(v));
        }
        if (j < CP) {
            v8 v = vset(FB_MINEXP);
            for (int k = 0; j + k < C; k++) v[k] = src[j + k] / T;
            vst(dst + j, v);
            vst(ex + j, vexp(v));
        }
    }
}

/* Advance chain c (direction d) by row i (1-based). zin: boundary ring of the block to the left (NULL for block 0).
 * Block state stays in whole vectors (shifted in registers), avoiding the misaligned store/reload
 * round trips of a column-offset buffer; the arithmetic is the reference recursion unchanged. */
static inline void fb_row(fwbw *f, fbch *c, int d, int i, const fbch *zin) {
    const int R = f->rows, C = f->cols, ld = f->ld;
    const int start = c->start, mc = c->mc, nck = c->nck;
    const v8 vExpMax = vset(lm_expf(-c->cur));
    const v8 vZeI0 = vset(c->ze_i0);
    v8 vZmax = vset(-FLT_MAX);
    const int srow = d ? (R - i) : (i - 1);
    const float *erow = f->ex + (size_t)srow * ld;
    v8 zc[2];
    for (int k = 0; k < nck; k++) {
        const int j = 8 * k + 1;
        v8 zp = vshr1(k ? c->zmP[0][7] : c->zmP0, c->zmP[k]);
        v8 ze = vshr1(k ? c->zeS[0][7] : c->ze0, c->zeS[k]);
        v8 zf = vshr1(k ? c->zfS[0][7] : c->zf0, c->zfS[k]);
        v8 sc;
        if (!d) {
            sc = vld(&erow[start + j - 1]);
        } else {
            int rj = C - start - j + 1;
            if (rj >= FB_VS) {
                sc = vrev(vld(&erow[rj - FB_VS]));
            } else {
                v8 sb = vzero();
                for (int q = 0; q < rj; q++) sb[FB_VS - rj + q] = erow[q];
                sc = vrev(sb);
            }
        }
        v8 u = (zp + ze) + (zf + vExpMax);
        u = u * sc;
        vZmax = vmax(vZmax, u);
        zc[k] = u;
    }
    const float zmMax = vhmax(vZmax);
    const v8 vZmMax = vset(zmMax);
    const v8 vgo = vset(f->exp_go), vge = vset(f->exp_ge);
    for (int k = 0; k < nck; k++) {
        v8 u = VFMA(c->zfS[k], vge, c->zmP[k] * vgo); /* reference: fma(zf, exp_ge, zmPrev*exp_go) */
        c->zfS[k] = u / vZmMax;
    }
    v8 vLast = vzero();
    for (int k = 0; k < nck; k++) {
        v8 z = vshr1(k ? zc[0][7] : c->zmC0, zc[k]);
        v8 cs = z * vld(&f->vj[8 * k]);
        cs = vprefix(cs);
        cs = cs + vLast;
        vLast = vset(cs[FB_VS - 1]);
        v8 u = VFMA(vZeI0, vld(&f->ege[8 * k]), cs / vld(&f->wj[8 * k]));
        c->zeS[k] = u / vZmMax;
    }
    const float logzm = lm_logf(zmMax);
    const float cur = c->cur + logzm;
    const v8 vCur = vset(cur);
    for (int k = 0; k < nck; k++) zc[k] = zc[k] / vZmMax;
    if (!d) {
        float *zrow = f->zm + (size_t)(i - 1) * ld + start;
        for (int k = 0; k < nck; k++) {
            v8 l = vlog(zc[k]) + vCur;
            c->vmx = vmax(c->vmx, l);
            c->vnan |= (v8i)(l != l);
            vst(&zrow[8 * k], l);
        }
    } else {
        const int full = mc / FB_VS, rem = mc % FB_VS;
        int fbs = C - start;
        float *brow = f->bw + (size_t)(R - i) * ld;
        for (int k = 0; k < full; k++) {
            fbs -= FB_VS;
            vst(&brow[fbs], vrev(vlog(zc[k]) + vCur));
        }
        if (rem) {
            v8 l = vlog(zc[full]) + vCur;
            for (int q = 0; q < rem; q++) brow[rem - q - 1] = l[q];
        }
    }
    {
        const int kk = (mc - 1) >> 3, ll = (mc - 1) & 7;
        v8 nz = (v8){zc[kk][ll], c->zeS[kk][ll], c->zfS[kk][ll], 1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
        nz = vlog(nz) + vCur;
        float *o = c->zr[(i - 1) & 7];
        o[0] = nz[0]; o[1] = nz[1]; o[2] = nz[2];
    }
    for (int k = 0; k < nck; k++) c->zmP[k] = zc[k];
    c->cur = cur; c->logzm = logzm;
    if (i < R) {
        float n0, n1, n2;
        if (zin) { const float *z = zin->zr[i & 7]; n0 = z[0]; n1 = z[1]; n2 = z[2]; }
        else { n0 = FB_MINEXP; n1 = FB_MINEXP; n2 = FB_MINEXP; }
        n0 -= cur; n1 -= cur;
        fb_first_exp(&c->zmC0, &c->ze_i0, &c->zmP0, &c->ze0, &c->zf0,
                     n0, n1, c->mI - logzm, c->eI - logzm, c->fI - cur);
        c->mI = n0; c->eI = n1; c->fI = n2;
    }
}

static inline void fb_chain_init(fwbw *f, fbch *c, int b, const fbch *zin) {
    const int C = f->cols;
    c->start = b * FB_BLK;
    const int end = c->start + FB_BLK;
    c->mc = (end < C ? end : C) - c->start;
    c->cols = (c->mc != FB_BLK) ? ((c->mc + FB_VS - 1) / FB_VS) * FB_VS : FB_BLK;
    c->nck = c->cols / FB_VS;
    c->zmP[0] = c->zmP[1] = c->zeS[0] = c->zeS[1] = c->zfS[0] = c->zfS[1] = vzero();
    c->vmx = vset(NAN);
    c->vnan = (v8i){0, 0, 0, 0, 0, 0, 0, 0};
    c->zmP0 = 0.0f; c->ze0 = 0.0f; c->zf0 = 0.0f;
    float n0 = FB_MINEXP, n1 = FB_MINEXP, n2 = FB_MINEXP;
    if (zin) { n0 = zin->zr[0][0]; n1 = zin->zr[0][1]; n2 = zin->zr[0][2]; }
    c->zmC0 = lm_expf(n0);
    c->ze_i0 = lm_expf(n1);
    c->cur = 0.0f; c->logzm = 0.0f;
    c->mI = n0; c->eI = n1; c->fI = n2;
}

/* Forward and backward sweeps of all column blocks run as a wavefront of independent chains
 * (block b processes row t-2b+1 at step t), which hides the long per-row dependency latency.
 * Every chain performs exactly the reference operations, so results are unchanged. */
static void fb_run(fwbw *f) {
    const int R = f->rows, CP = f->colpad, C = f->cols, ld = f->ld, nb = f->blocks;
    f->calls++;
    f->cells += (uint64_t)R * (uint64_t)C;
    fbch *ch = f->ch;
    const int steps = R > 0 ? R + 2 * (nb - 1) : 0;
    for (int t = 0; t < steps; t++) {
        int bLo = (t - R + 2) / 2;
        if (bLo < 0) bLo = 0;
        int bHi = t / 2;
        if (bHi > nb - 1) bHi = nb - 1;
        for (int b = bLo; b <= bHi; b++) {
            const int i = t - 2 * b + 1;
            for (int d = 0; d < 2; d++) {
                fbch *c = &ch[d * f->nbmax + b];
                const fbch *zin = b ? &ch[d * f->nbmax + b - 1] : NULL;
                if (i == 1) fb_chain_init(f, c, b, zin);
                fb_row(f, c, d, i, zin);
            }
        }
    }
    /* The reference accumulates max(acc, x) (x wins unless acc > x, so NaN resets) block by block, row by
     * row. Each chain kept the fold of its own rows started from NaN; folding the chains in block order
     * gives the reference value, NaN cases included. */
    v8 vMax = vset(-FLT_MAX);
    for (int b = 0; b < nb; b++) {
        const fbch *c = &ch[b];
        for (int k = 0; k < FB_VS; k++) {
            float a = vMax[k], m = c->vmx[k];
            vMax[k] = (c->vnan[k] || a != a) ? m : (a > m ? a : m);
        }
    }
    float max_zm = -FLT_MAX;
    for (int k = 0; k < FB_VS; k++) max_zm = (max_zm < vMax[k]) ? vMax[k] : max_zm;
    const v8 vmz = vset(max_zm);
    v8 vsum = vzero();
    for (int i = 0; i < R; i++) {
        const float *zr = f->zm + (size_t)i * ld;
        for (int j = 0; j < CP; j += FB_VS) vsum = vsum + vexp(vld(&zr[j]) - vmz);
    }
    float sum_exp = 0.0f;
    sum_exp += vhadd(vsum);
    f->max_zm = max_zm;
    f->sum_exp = sum_exp;
    /* posterior */
    const float lse = max_zm + lm_logf(sum_exp);
    const v8 vlse = vset(lse);
    const int cend = (C / FB_VS) * FB_VS;
    float maxP = 0.0f;
    v8 vMaxP = vzero();
    for (int i = 0; i < R; i++) {
        float *zr = f->zm + (size_t)i * ld;
        const float *br = f->bw + (size_t)i * ld;
        const float *sr = f->sf + (size_t)i * ld;
        for (int j = 0; j < cend; j += FB_VS) {
            v8 p = vexp((vld(&zr[j]) + vld(&br[j])) - (vld(&sr[j]) + vlse));
            vst(&zr[j], p);
            vMaxP = vmax(vMaxP, p);
        }
        for (int j = cend; j < C; j++) {
            zr[j] = lm_expf((zr[j] + br[j]) - sr[j] - lse);
            maxP = (maxP < zr[j]) ? zr[j] : maxP;
        }
    }
    for (int k = 0; k < FB_VS; k++) maxP = (maxP < vMaxP[k]) ? vMaxP[k] : maxP;
    f->maxP = maxP;
}

#endif
