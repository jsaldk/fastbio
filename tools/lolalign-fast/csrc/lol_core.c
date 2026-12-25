/* lolalign-fast core engine (CPU). See lol_core.h. */
#include "lol_core.h"
#include "lol_fwbw.h"
#include "lol_weights.h"
#include <stdatomic.h>
#include <stdlib.h>
#include <stdio.h>

#ifndef LOL_ISA
#define LOL_ISA 0
#endif
#if LOL_ISA == 2
#define LOL_FN(name) name##_avx2
#elif LOL_ISA == 3
#define LOL_FN(name) name##_avx512
#else
#define LOL_FN(name) name##_scalar
#endif

/* ---- reference constants ---- */
#define N_START 10          /* max(candidateSeeds, 2*refineSeeds) */
#define CAND_SEEDS 10
#define REFINE_SEEDS 3
static const float SA_GO = -6.0f, SA_GE = -3.0f, SA_T = 2.0f;
static const float LOL_GO = -1.5f, LOL_GE = -0.0f, LOL_MINP = 0.7f, LOL_T = 4.0f;
static const float W1[2][3] = {{-1.3584513e-04f, 7.6149112e-01f, -8.1348085e-01f},
                               {9.9329501e-01f, 5.7029408e-01f, 6.0702705e-01f}};
static const float B1[3] = {0.7043129f, 0.374659f, 0.39905924f};
static const float W2[3] = {-0.776632f, 0.61055756f, 0.5823986f};
static const float B2 = 0.38799961f;

/* BLOSUM62 (half-bit matrix scaled by 1.4, rounded) in alphabet order ACDEFGHIKLMNPQRSTVWYX */
static const int SUBAA[21][21] = {
#include "lol_blosum.inc"
};
static const float M3DI[20][20] = {
#include "lol_m3di.inc"
};

static inline float pair_score(int qa, int qs, int ta, int ts) {
    return (float)__builtin_fma((double)SUBAA[qa][ta], 1.4, (double)M3DI[qs][ts] * 2.1);
}

static _Atomic int ps_state = 0;
static float PS_LUT[420 * 420];

static void ps_lut_init(void) {
    if (atomic_load_explicit(&ps_state, memory_order_acquire) == 2) return;
    int expected = 0;
    if (atomic_compare_exchange_strong(&ps_state, &expected, 1)) {
        for (int qa = 0; qa < 21; qa++)
            for (int qs = 0; qs < 20; qs++)
                for (int ta = 0; ta < 21; ta++)
                    for (int ts = 0; ts < 20; ts++)
                        PS_LUT[(size_t)(qa * 20 + qs) * 420 + ta * 20 + ts] = pair_score(qa, qs, ta, ts);
        atomic_store_explicit(&ps_state, 2, memory_order_release);
    } else {
        while (atomic_load_explicit(&ps_state, memory_order_acquire) != 2) {}
    }
}

/* ---- workspace ---- */
struct lol_ws {
    int cap, ld;
    float *lolS;      /* lolScoreMatrix [cap*ld] */
    float *probM;     /* probabilityMatrix [cap*ld] */
    float *dij;       /* query distances with 20A cutoff [cap*ld] */
    float *dkl;       /* target distances [cap*ld] */
    fwbw fb;
    uint8_t *aq[N_START], *at[N_START]; /* anchor flags 0/1/2 */
    int saIndex[N_START];
    float saScore[N_START];
    int aLen[N_START], naLen[N_START];
    float *lolDist, *lolSeqDist, *lolVec, *lolVecSh;
    float *sd_lut;
    uint16_t *t_idx;
    int *finQ, *finT;
    /* query */
    lol_chain q;
    float qqScore;
    int startAL;
    int minIdx, maxIdx;
    /* LDDT (query) */
    uint8_t *lddtClose; /* [cap*cap] */
    float *lddtNorm;
    float *lddtRed;
    int *q2a, *a2q, *a2t;
    /* probability (query + target adjacency) */
    int *qDeg, *tDeg;
    int *qEs, *qEd, *qEb, nqE;
    int *tEs, *tEd, *tEb, ntE;
    float *qH6, *tH6;
    int eCap;
    uint8_t *amask;
    int *nAlnNb;
    uint64_t mlp;
    uint64_t iters;
    char *bt;
    uint64_t prof[8];
#ifdef LOL_PROF
    uint8_t dirty[8192];
    int prevR[4096][4], nPrev, curR[4096][4], nCur;
    uint64_t cellsSkippable, cellsRefine, itCells[8], itCalls[8];
#endif
};
#ifdef LOL_PROF
#include <x86intrin.h>
#define PROF_T0 uint64_t _pt = __rdtsc()
#define PROF_LAP(k) do { uint64_t _n = __rdtsc(); w->prof[k] += _n - _pt; _pt = _n; } while (0)
#else
#define PROF_T0 (void)0
#define PROF_LAP(k) (void)0
#endif

static void *xalloc_raw(size_t n) {
    void *p = calloc(1, n ? n : 64);
    if (!p) { fprintf(stderr, "lolalign-fast: out of memory\n"); exit(1); }
    return p;
}

static void *xalloc(size_t n) {
    void *p = NULL;
    if (posix_memalign(&p, 64, n ? n : 64) != 0) { fprintf(stderr, "lolalign-fast: out of memory\n"); exit(1); }
    memset(p, 0, n);
    return p;
}

lol_ws *LOL_FN(lol_ws_new)(int max_len) {
    ps_lut_init();
    lol_ws *w = (lol_ws *)xalloc(sizeof(lol_ws));
    int cap = max_len + 2;
    int ld = ((cap + 16 + 15) / 16) * 16;
    w->cap = cap; w->ld = ld;
    size_t m = (size_t)cap * ld * sizeof(float);
    w->lolS = xalloc_raw(m); w->probM = xalloc_raw(m); w->dij = xalloc_raw(m); w->dkl = xalloc_raw(m);
    w->fb.cap = cap; w->fb.ld = ld;
    w->fb.sf = xalloc_raw(m); w->fb.zm = xalloc_raw(m);
    w->fb.ex = xalloc_raw(m); w->fb.bw = xalloc_raw(m);
    w->fb.nbmax = cap / FB_BLK + 2;
    w->fb.ch = xalloc(sizeof(fbch) * 2 * (size_t)w->fb.nbmax);
    for (int s = 0; s < N_START; s++) { w->aq[s] = xalloc(cap + 16); w->at[s] = xalloc(cap + 16); }
    size_t fv = (size_t)(ld + 16) * sizeof(float);
    w->lolDist = xalloc(fv); w->lolSeqDist = xalloc(fv); w->lolVec = xalloc(fv); w->lolVecSh = xalloc(fv);
    int sd_n = 2 * cap + 32;
    w->sd_lut = xalloc_raw((size_t)sd_n * sizeof(float));
    w->sd_lut[0] = 0.0f;
    for (int d = 1; d < sd_n; d++) w->sd_lut[d] = (float)(double)lm_logf(1 + fabsf((float)d));
    w->t_idx = xalloc_raw((size_t)cap * sizeof(uint16_t));
    w->finQ = xalloc(cap * sizeof(int)); w->finT = xalloc(cap * sizeof(int));
    w->lddtClose = xalloc_raw((size_t)cap * cap);
    w->lddtNorm = xalloc(cap * sizeof(float)); w->lddtRed = xalloc(cap * sizeof(float));
    w->q2a = xalloc(cap * sizeof(int)); w->a2q = xalloc(cap * sizeof(int)); w->a2t = xalloc(cap * sizeof(int));
    w->qDeg = xalloc(cap * sizeof(int)); w->tDeg = xalloc(cap * sizeof(int));
    w->eCap = cap * 64;
    w->qEs = xalloc(w->eCap * sizeof(int)); w->qEd = xalloc(w->eCap * sizeof(int)); w->qEb = xalloc(w->eCap * sizeof(int));
    w->tEs = xalloc(w->eCap * sizeof(int)); w->tEd = xalloc(w->eCap * sizeof(int)); w->tEb = xalloc(w->eCap * sizeof(int));
    w->qH6 = xalloc((size_t)cap * 6 * sizeof(float)); w->tH6 = xalloc((size_t)cap * 6 * sizeof(float));
    w->amask = xalloc(cap); w->nAlnNb = xalloc(cap * sizeof(int));
    w->bt = xalloc((size_t)cap * 2 + 16);
    return w;
}

void LOL_FN(lol_ws_free)(lol_ws *w) {
    if (!w) return;
    free(w->lolS); free(w->probM); free(w->dij); free(w->dkl);
    free(w->fb.sf); free(w->fb.zm); free(w->fb.ex); free(w->fb.bw); free(w->fb.ch);
    for (int s = 0; s < N_START; s++) { free(w->aq[s]); free(w->at[s]); }
    free(w->lolDist); free(w->lolSeqDist); free(w->lolVec); free(w->lolVecSh);
    free(w->sd_lut); free(w->t_idx);
    free(w->finQ); free(w->finT); free(w->lddtClose); free(w->lddtNorm); free(w->lddtRed);
    free(w->q2a); free(w->a2q); free(w->a2t); free(w->qDeg); free(w->tDeg);
    free(w->qEs); free(w->qEd); free(w->qEb); free(w->tEs); free(w->tEd); free(w->tEb);
    free(w->qH6); free(w->tH6); free(w->amask); free(w->nAlnNb); free(w->bt);
    free(w);
}

void LOL_FN(lol_get_stats)(lol_ws *w, lol_stats *s) {
#ifdef LOL_PROF
    fprintf(stderr, "PROF");
    for (int k = 0; k < 8; k++) fprintf(stderr, " %d:%.3g", k, (double)w->prof[k]);
    fprintf(stderr, " skippable %.3g / %.3g\n", (double)w->cellsSkippable, (double)w->cellsRefine);
    for (int k = 0; k < 8; k++) fprintf(stderr, " it%d cells %.3g calls %.3g |", k, (double)w->itCells[k], (double)w->itCalls[k]);
    fprintf(stderr, "\n");
#endif
    s->fwbw_cells = w->fb.cells; s->fwbw_calls = w->fb.calls; s->mlp_evals = w->mlp; s->iters = w->iters;
}

/* ---- geometry ---- */
static void dist_matrix(const float *x, const float *y, const float *z, int len, float *d, int ld, int cutoff) {
    const float cutSq = 20.0f * 20.0f;
    for (int i = 0; i < len; i++) {
        d[(size_t)i * ld + i] = 0.0f;
        for (int j = i + 1; j < len; j++) {
            float dx = x[i] - x[j];
            float dy = y[i] - y[j];
            float dz = z[i] - z[j];
            float distSq = __builtin_fmaf(dz, dz, __builtin_fmaf(dx, dx, dy * dy));
            float v;
            if (cutoff && distSq > cutSq) v = 0.0f;
            else v = sqrtf(distSq);
            d[(size_t)i * ld + j] = v;
            d[(size_t)j * ld + i] = v;
        }
    }
}

/* product that must stay a separately rounded multiply (the reference stores it before the next add) */
static inline float mul_nc(float a, float b) {
    float r = a * b;
    __asm__("" : "+x"(r)); /* opaque: blocks FMA contraction without touching memory */
    return r;
}

static inline float seq_dist_lut(const lol_ws *w, int d) {
    return d >= 0 ? w->sd_lut[d] : -w->sd_lut[-d];
}

/* MLP on (distance difference, signed log sequence separation), accumulated into score;
 * entries with dist < 0 are skipped */
static void lol_score_vec(lol_ws *w, const float *dist, const float *dSeq, float *score, int length) {
    for (int i = 0; i < length; ++i) {
        if (dist[i] >= 0) {
            w->mlp++;
            for (int k = 0; k < 3; ++k) {
                float h = mul_nc(dSeq[i], W1[0][k]);
                h = __builtin_fmaf(dist[i], W1[1][k], h);
                h += B1[k];
                h = (0.0f < h) ? h : 0.0f;
                score[i] = __builtin_fmaf(h, W2[k], score[i]);
            }
            score[i] += B2;
        }
    }
}

/* row version: constant sequence separation, fused fabsf(dq - dtr[i]), accumulated into score[0..length) */
static void lol_score_row_fused(lol_ws *w, float dq, const float *dtr, float dSeq, float *score, int length) {
    const v8 zero = vzero();
    const v8 vdq = vset(dq);
    const v8 seq0 = vset(dSeq) * vset(W1[0][0]);
    const v8 seq1 = vset(dSeq) * vset(W1[0][1]);
    const v8 seq2 = vset(dSeq) * vset(W1[0][2]);
    const v8 w10 = vset(W1[1][0]), w11 = vset(W1[1][1]), w12 = vset(W1[1][2]);
    const v8 b10 = vset(B1[0]), b11 = vset(B1[1]), b12 = vset(B1[2]);
    const v8 w20 = vset(W2[0]), w21 = vset(W2[1]), w22 = vset(W2[2]);
    const v8 b2 = vset(B2);
    w->mlp += (uint64_t)(length > 0 ? length : 0);
    int i = 0;
#if defined(__AVX512F__)
    const v16 zero16 = vzero16();
    const v16 vdq16 = vset16(dq);
    const v16 seq0_16 = vset16(dSeq) * vset16(W1[0][0]);
    const v16 seq1_16 = vset16(dSeq) * vset16(W1[0][1]);
    const v16 seq2_16 = vset16(dSeq) * vset16(W1[0][2]);
    const v16 w10_16 = vset16(W1[1][0]), w11_16 = vset16(W1[1][1]), w12_16 = vset16(W1[1][2]);
    const v16 b10_16 = vset16(B1[0]), b11_16 = vset16(B1[1]), b12_16 = vset16(B1[2]);
    const v16 w20_16 = vset16(W2[0]), w21_16 = vset16(W2[1]), w22_16 = vset16(W2[2]);
    const v16 b2_16 = vset16(B2);
    for (; i <= length - 16; i += 16) {
        v16 diff = vdq16 - vld16(&dtr[i]);
        v16 dd = vasf16(vasi16(diff) & 0x7FFFFFFF);
        v16 h0 = seq0_16 + VFMA16(dd, w10_16, b10_16);
        v16 h1 = seq1_16 + VFMA16(dd, w11_16, b11_16);
        v16 h2 = seq2_16 + VFMA16(dd, w12_16, b12_16);
        h0 = vmax16(h0, zero16); h1 = vmax16(h1, zero16); h2 = vmax16(h2, zero16);
        v16 s = vld16(&score[i]);
        s = VFMA16(h0, w20_16, s);
        s = VFMA16(h1, w21_16, s);
        s = VFMA16(h2, w22_16, s);
        s = s + b2_16;
        vst16(&score[i], s);
    }
#endif
    for (; i <= length - FB_VS; i += FB_VS) {
        v8 diff = vdq - vld(&dtr[i]);
        v8 dd = vasf(vasi(diff) & 0x7FFFFFFF);
        v8 h0 = seq0 + VFMA(dd, w10, b10);
        v8 h1 = seq1 + VFMA(dd, w11, b11);
        v8 h2 = seq2 + VFMA(dd, w12, b12);
        h0 = vmax(h0, zero); h1 = vmax(h1, zero); h2 = vmax(h2, zero);
        v8 s = vld(&score[i]);
        s = VFMA(h0, w20, s);
        s = VFMA(h1, w21, s);
        s = VFMA(h2, w22, s);
        s = s + b2;
        vst(&score[i], s);
    }
    for (; i < length; ++i) {
        float dd = fabsf(dq - dtr[i]);
        for (int k = 0; k < 3; ++k) {
            float h = mul_nc(dSeq, W1[0][k]);
            h = __builtin_fmaf(dd, W1[1][k], h);
            h += B1[k];
            h = (0.0f < h) ? h : 0.0f;
            score[i] = __builtin_fmaf(h, W2[k], score[i]);
        }
        score[i] += B2;
    }
}

static void di_score(const lol_ws *w, const lol_chain *t, int n, const int *fq, const int *ft, float *out) {
    for (int i = 0; i < n; ++i) {
        int q = fq[i], tt = ft[i];
        out[i] = pair_score(w->q.aa[q], w->q.ss[q], t->aa[tt], t->ss[tt]);
    }
}

/* The reference tests  p > maxP - 0.1  with a double constant, i.e. in double precision.
   For float p that equals  p > t  with t = the double threshold rounded toward -inf to float. */
static float anchor_threshold(float maxP) {
    const double td = (double)maxP - 0.1;
    float t = (float)td;
    if ((double)t > td) { /* step one float down */
        uint32_t u;
        memcpy(&u, &t, 4);
        if (t > 0) u -= 1; else if (t < 0) u += 1; else u = 0x80000001u;
        memcpy(&t, &u, 4);
    }
    return t;
}

static void calc_gap(const uint8_t *aq, const uint8_t *at, int *gaps, int qLen, int tLen) {
    gaps[0] = -1;
    int iq = gaps[1], it = gaps[3];
    while (aq[iq] != 0 || at[it] != 0) {
        if (aq[iq] != 0 && at[it] != 0) { iq++; it++; }
        else if (aq[iq] == 0) iq++;
        else if (at[it] == 0) it++;
        if (iq == qLen || it == tLen) { gaps[0] = -1; return; }
    }
    gaps[0] = iq;
    gaps[2] = it;
    while (aq[iq] == 0 || at[it] == 0) {
        if (aq[iq] == 0 && at[it] == 0) { iq++; it++; }
        else if (aq[iq] == 0) iq++;
        else if (at[it] == 0) it++;
        if (iq == qLen || it == tLen) { iq = qLen; it = tLen; break; }
    }
    gaps[1] = iq;
    gaps[3] = it;
}

static float max_subarray(const float *a, int n) {
    float cur = a[0], best = a[0];
    for (int i = 1; i < n; ++i) {
        cur = (a[i] < cur + a[i]) ? cur + a[i] : a[i];
        best = (best < cur) ? cur : best;
    }
    return best;
}

/* stable-enough index sort by ascending score (std::sort semantics differ only on ties) */
static void index_sort(const float *s, int *idx, int n) {
    /* insertion sort; std::sort on <=16 elements is an insertion sort too */
    for (int i = 1; i < n; i++) {
        int v = idx[i];
        int j = i;
        if (s[v] < s[idx[0]]) {
            memmove(&idx[1], &idx[0], sizeof(int) * i);
            idx[0] = v;
            continue;
        }
        while (s[v] < s[idx[j - 1]]) { idx[j] = idx[j - 1]; j--; }
        idx[j] = v;
    }
}

static void lol_matrix(lol_ws *w, const uint8_t *aq, const uint8_t *at, int nA, const int *gaps,
                       int qLen, int tLen) {
    const int g0 = gaps[0], g1 = gaps[1], g2 = gaps[2], g3 = gaps[3];
    int anchorQ = 0, anchorT = 0;
    const int ld = w->ld;
    const int len = g3 - g2;
    for (int i = 0; i < nA; i++) {
        for (int a = anchorQ + 1; a < qLen; a++) if (aq[a] == 2) { anchorQ = a; break; }
        for (int a = anchorT + 1; a < tLen; a++) if (at[a] == 2) { anchorT = a; break; }
        const float *dqr = w->dij + (size_t)anchorQ * ld;
        const float *dtr = w->dkl + (size_t)anchorT * ld + g2;
        for (int j = g0; j < g1; j++) {
            float dq = dqr[j];
            if (dq > 0) {
                if (j < w->minIdx) w->minIdx = j;
                if (j + 1 > w->maxIdx) w->maxIdx = j + 1;
                float sd = seq_dist_lut(w, anchorQ - j);
                lol_score_row_fused(w, dq, dtr, sd, w->lolS + (size_t)j * ld + g2, len);
#ifdef LOL_PROF
                w->dirty[j] = 1;
#endif
            }
        }
    }
}

static void align_start_anchors(lol_ws *w, uint8_t *aq, uint8_t *at, int maxQ, int maxT, int *alen,
                                float *P, int pld, int tLen) {
    for (int i = maxQ - w->startAL; i <= maxQ + w->startAL; ++i) {
        int mi = maxT + i - maxQ;
        if (i < 0 || i >= w->q.len || mi < 0 || mi >= tLen) continue;
        aq[i] = 2;
        at[mi] = 2;
        P[(size_t)i * pld + mi] = 0;
        w->lolS[(size_t)i * w->ld + mi] = 0;
        *alen = *alen + 1;
    }
}

/* ---- LDDT ---- */
static inline float dist3(float ax, float ay, float az, float bx, float by, float bz) {
    float D2 = 0;
    float d;
    d = ax - bx; D2 = __builtin_fmaf(d, d, D2);
    d = ay - by; D2 = __builtin_fmaf(d, d, D2);
    d = az - bz; D2 = __builtin_fmaf(d, d, D2);
    return sqrtf(D2);
}

static void lddt_init_query(lol_ws *w) {
    const int L = w->q.len;
    const float *x = w->q.x, *y = w->q.y, *z = w->q.z;
    memset(w->lddtNorm, 0, sizeof(float) * L);
    for (int col = 0; col < L; col++) {
        for (int row = 0; row < L; row++) {
            float distance = dist3(x[row], y[row], z[row], x[col], y[col], z[col]);
            uint8_t close = (col != row) && (distance < 15.0f);
            w->lddtClose[(size_t)col * L + row] = close;
            w->lddtClose[(size_t)row * L + col] = close;
            w->lddtNorm[col] += close;
        }
        if (w->lddtNorm[col] != 0) w->lddtNorm[col] = 1 / w->lddtNorm[col];
        else w->lddtNorm[col] = INFINITY;
    }
}

/* cigar: uncompressed ops starting at the first M; returns avg lddt (double) */
static double lddt_score(lol_ws *w, const lol_chain *t, int qi, int ti, const char *cig, int clen) {
    const int Lq = w->q.len;
    int na = 0;
    for (int k = 0; k < Lq; k++) w->q2a[k] = -1;
    for (int k = 0; k < clen; k++) {
        char c = cig[k];
        if (c == 'M') { w->a2q[na] = qi; w->q2a[qi] = na; w->a2t[na] = ti; na++; qi++; ti++; }
        else if (c == 'D') ti++;
        else if (c == 'I') { w->q2a[qi] = -1; qi++; }
    }
    float *red = w->lddtRed;
    for (int a = 0; a < na; a++) red[a] = 0;
    const float *qx = w->q.x, *qy = w->q.y, *qz = w->q.z;
    for (int a1 = 0; a1 < na; a1++) {
        int q1 = w->a2q[a1];
        const uint8_t *cl = w->lddtClose + (size_t)q1 * Lq;
        for (int a2 = a1 + 1; a2 < na; a2++) {
            int q2 = w->a2q[a2];
            if (!cl[q2]) continue;
            float distance = dist3(qx[q1], qy[q1], qz[q1], qx[q2], qy[q2], qz[q2]);
            int t1 = w->a2t[a1], t2 = w->a2t[a2];
            float dsub = dist3(t->x[t1], t->y[t1], t->z[t1], t->x[t2], t->y[t2], t->z[t2]);
            float dl = fabsf(distance - dsub);
            float sc = (float)(0.25 * ((dl < 0.5f) + (dl < 1.0f) + (dl < 2.0f) + (dl < 4.0f)));
            red[a2] += sc;
            red[a1] += sc;
        }
    }
    for (int a = 0; a < na; a++) red[a] *= w->lddtNorm[w->a2q[a]];
    float sum = 0.0f;
    int sl = na;
    for (int a = 0; a < na; a++) {
        if (isnan(red[a])) sl--;
        else sum += red[a];
    }
    return (double)(sum / (float)sl);
}

/* ---- homology probability classifier ---- */
static inline int sep_bin(int s) {
    int a = s < 0 ? -s : s, b = 0;
    if (a >= 5) ++b;
    if (a >= 13) ++b;
    if (a >= 31) ++b;
    if (a >= 51) ++b;
    if (a >= 101) ++b;
    return b;
}

static int build_adj(lol_ws *w, int N, const float *x, const float *y, const float *z, int *deg, int **pes,
                     int **ped, int **peb, int isq) {
    const float R2 = 20.0f * 20.0f;
    int n = 0;
    for (int i = 0; i < N; i++) deg[i] = 0;
    for (int i = 0; i < N; ++i) {
        for (int j = i + 1; j < N; ++j) {
            float dx = x[i] - x[j], dy = y[i] - y[j], dz = z[i] - z[j];
            if (__builtin_fmaf(dz, dz, __builtin_fmaf(dx, dx, dy * dy)) < R2) {
                ++deg[i]; ++deg[j];
                if (n >= w->eCap) {
                    int nc = w->eCap * 2;
                    w->qEs = realloc(w->qEs, nc * sizeof(int)); w->qEd = realloc(w->qEd, nc * sizeof(int)); w->qEb = realloc(w->qEb, nc * sizeof(int));
                    w->tEs = realloc(w->tEs, nc * sizeof(int)); w->tEd = realloc(w->tEd, nc * sizeof(int)); w->tEb = realloc(w->tEb, nc * sizeof(int));
                    w->eCap = nc;
                }
                int *es = isq ? w->qEs : w->tEs, *ed = isq ? w->qEd : w->tEd, *eb = isq ? w->qEb : w->tEb;
                es[n] = i; ed[n] = j; eb[n] = sep_bin(i - j);
                n++;
            }
        }
    }
    *pes = isq ? w->qEs : w->tEs; *ped = isq ? w->qEd : w->tEd; *peb = isq ? w->qEb : w->tEb;
    return n;
}

static void res_hist6(int N, const int *es, const int *ed, const int *eb, int ne, float *out) {
    memset(out, 0, sizeof(float) * (size_t)N * 6);
    for (int e = 0; e < ne; ++e) {
        int b = eb[e];
        out[(size_t)es[e] * 6 + b] += 1.0f;
        out[(size_t)ed[e] * 6 + b] += 1.0f;
    }
    for (int i = 0; i < N; ++i) {
        float *row = &out[(size_t)i * 6];
        float tot = 0.0f;
        for (int b = 0; b < 6; ++b) tot += row[b];
        if (tot > 0.0f) for (int b = 0; b < 6; ++b) row[b] /= tot;
    }
}

static void anf_hist(lol_ws *w, int N, const int *deg, const int *es, const int *ed, int ne, const int *aln, int nAln, float *out) {
    for (int i = 0; i < 7; ++i) out[i] = 0.0f;
    if (N == 0 || ne == 0) return;
    uint8_t *amask = w->amask;
    int *nb = w->nAlnNb;
    memset(amask, 0, N);
    for (int k = 0; k < nAln; ++k) { int a = aln[k]; if (a >= 0 && a < N) amask[a] = 1; }
    memset(nb, 0, sizeof(int) * N);
    for (int e = 0; e < ne; ++e) {
        int s = es[e], d = ed[e];
        nb[s] += amask[d];
        nb[d] += amask[s];
    }
    static const float EDGES[8] = {0.0f, 0.25f, 0.5f, 0.6f, 0.7f, 0.8f, 0.9f, 1.0001f};
    float tot = 0.0f;
    for (int i = 0; i < N; ++i) {
        if (!amask[i] || deg[i] <= 0) continue;
        float frac = (float)nb[i] / ((float)deg[i] + 5.0f);
        int b = 6;
        for (int k = 0; k < 7; ++k) if (frac >= EDGES[k] && frac < EDGES[k + 1]) { b = k; break; }
        out[b] += 1.0f; tot += 1.0f;
    }
    if (tot > 0.0f) for (int i = 0; i < 7; ++i) out[i] /= tot;
}

static inline void to5(const float *h6, float *h5) {
    h5[0] = h6[0]; h5[1] = h6[1]; h5[2] = h6[2]; h5[3] = h6[3] + h6[4]; h5[4] = h6[5];
}

/* probability features 8..38 (8..14 query / 15..21 target neighbourhood, 22..26 max histogram difference,
 * 27..32 query separation profile, 33..38 aligned-contact fractions); 0..7 are set by lol_finish */
static void prob_features(lol_ws *w, const lol_chain *t, const int *qA, const int *tA, int nAln, float *feat) {
    const int qN = w->q.len, tN = t->len;
    int *tes, *ted, *teb;
    w->ntE = build_adj(w, tN, t->x, t->y, t->z, w->tDeg, &tes, &ted, &teb, 0);
    res_hist6(tN, tes, ted, teb, w->ntE, w->tH6);
    float h[7];
    anf_hist(w, qN, w->qDeg, w->qEs, w->qEd, w->nqE, qA, nAln, h);
    for (int i = 0; i < 7; ++i) feat[8 + i] = h[i];
    anf_hist(w, tN, w->tDeg, tes, ted, w->ntE, tA, nAln, h);
    for (int i = 0; i < 7; ++i) feat[15 + i] = h[i];
    /* tamax */
    {
        float out[5] = {0, 0, 0, 0, 0}, q5[5], t5[5];
        int any = 0;
        for (int k = 0; k < nAln; ++k) {
            int qi = qA[k], ti = tA[k];
            if (qi < 0 || qi >= qN || ti < 0 || ti >= tN) continue;
            to5(&w->qH6[(size_t)qi * 6], q5);
            to5(&w->tH6[(size_t)ti * 6], t5);
            for (int b = 0; b < 5; ++b) { float a = fabsf(q5[b] - t5[b]); if (a > out[b]) out[b] = a; }
            any = 1;
        }
        if (!any) for (int i = 0; i < 5; ++i) out[i] = 0.0f;
        for (int i = 0; i < 5; ++i) feat[22 + i] = out[i];
    }
    /* qsep */
    {
        float out[6] = {0, 0, 0, 0, 0, 0};
        int cnt = 0;
        for (int k = 0; k < nAln; ++k) {
            int qi = qA[k];
            if (qi < 0 || qi >= qN) continue;
            const float *row = &w->qH6[(size_t)qi * 6];
            for (int b = 0; b < 6; ++b) out[b] += row[b];
            ++cnt;
        }
        if (cnt > 0) for (int b = 0; b < 6; ++b) out[b] /= (float)cnt;
        for (int i = 0; i < 6; ++i) feat[27 + i] = out[i];
    }
    /* qfrac */
    {
        float out[6] = {0, 0, 0, 0, 0, 0};
        if (w->nqE > 0) {
            uint8_t *mask = w->amask;
            memset(mask, 0, qN);
            for (int k = 0; k < nAln; ++k) { int a = qA[k]; if (a >= 0 && a < qN) mask[a] = 1; }
            double all_cnt[6] = {0}, aln_cnt[6] = {0};
            for (int e = 0; e < w->nqE; ++e) {
                int b = w->qEb[e];
                uint8_t ms = mask[w->qEs[e]], md = mask[w->qEd[e]];
                all_cnt[b] += (double)ms + (double)md;
                if (ms && md) aln_cnt[b] += 2.0;
            }
            for (int b = 0; b < 6; ++b) out[b] = all_cnt[b] > 0.0 ? (float)(aln_cnt[b] / all_cnt[b]) : 0.0f;
        }
        for (int i = 0; i < 6; ++i) feat[33 + i] = out[i];
    }
}

/* ---- query setup ---- */
float LOL_FN(lol_set_query)(lol_ws *w, const lol_chain *q, int multidomain) {
    w->q = *q;
    const int L = q->len;
    lddt_init_query(w);
    int *es, *ed, *eb;
    w->nqE = build_adj(w, L, q->x, q->y, q->z, w->qDeg, &es, &ed, &eb, 1);
    res_hist6(L, w->qEs, w->qEd, w->qEb, w->nqE, w->qH6);
    w->startAL = (L < 10) ? 0 : 3;
    dist_matrix(q->x, q->y, q->z, L, w->dij, w->ld, 1);
    for (int i = 0; i < L; i++) w->finQ[i] = i;
    di_score(w, q, L, w->finQ, w->finQ, w->lolVec);
    float diScore = 0;
    float qq = 0;
    for (int i = 0; i < L; i++) { diScore += w->lolVec[i]; w->lolVec[i] = 0; }
    for (int i = 0; i < L; i++) {
        const float *dr = w->dij + (size_t)i * w->ld;
        for (int j = 0; j < L; j++) {
            if (dr[j] > 0) { w->lolDist[j] = 0; w->lolSeqDist[j] = seq_dist_lut(w, i - j); }
            else { w->lolDist[j] = -1; w->lolSeqDist[j] = -1; }
        }
        lol_score_vec(w, w->lolDist, w->lolSeqDist, w->lolVec, L);
    }
    for (int i = 0; i < L; i++) qq += w->lolVec[i];
    qq = __builtin_fmaf(3.0f, diScore, qq); /* reference contracts qq + 3*di into one FMA */
    if (multidomain == 0) qq = qq / pow(L * L, 0.25);
    w->qqScore = qq;
#ifdef LOL_TRACE
    fprintf(stderr, "TRACE qq %.9g di %.9g\n", qq, diScore);
#endif
    return qq;
}

/* ---- alignment ---- */
void LOL_FN(lol_post)(lol_ws *w, const lol_chain *t, int multidomain, const uint8_t *aqb, const uint8_t *atb, int al,
                      float maxLol, float maxAA3Di, float normSelf, lol_result *res, char *cigarOut);
void LOL_FN(lol_align)(lol_ws *w, const lol_chain *t, int multidomain, lol_result *res, char *cigarOut) {
    const int qLen = w->q.len, tLen = t->len, ld = w->ld;
    fwbw *fb = &w->fb;
    /* per-target start-anchor length, as in the reference driver */
    if (qLen <= 15) w->startAL = 0; else w->startAL = 3;
    if (tLen <= 15 && qLen > 15) w->startAL = (tLen < 4) ? 0 : 1;

    w->maxIdx = 0;
    w->minIdx = qLen;
    float *S = w->lolS;
    uint16_t *t_idx = w->t_idx;
    for (int j = 0; j < tLen; ++j) t_idx[j] = (uint16_t)(t->aa[j] * 20 + t->ss[j]);
    for (int i = 0; i < qLen; ++i) {
        float *r = S + (size_t)i * ld;
        const float *prow = PS_LUT + (size_t)(w->q.aa[i] * 20 + w->q.ss[i]) * 420;
        for (int j = 0; j < tLen; ++j) r[j] = prow[t_idx[j]];
    }
    for (int i = 0; i < N_START; i++) { w->saIndex[i] = i; w->saScore[i] = 0; }
    dist_matrix(t->x, t->y, t->z, tLen, w->dkl, ld, 0);
    const int maxAL = (qLen > tLen ? qLen : tLen) + 1;
    for (int s = 0; s < N_START; s++) {
        w->aLen[s] = 0; w->naLen[s] = 0;
        memset(w->aq[s], 0, maxAL); memset(w->at[s], 0, maxAL);
    }
    int gaps[4] = {0, qLen, 0, tLen};
    PROF_T0;
    PROF_LAP(0);
    fb_reset_params(fb, SA_GO, SA_GE, SA_T);
    fb_init_scores(fb, S, ld, gaps);
    fb_run(fb);
    while (fb->maxP == 0 && fb->temperature <= 30) {
        fb->temperature += 2;
        fb_init_scores(fb, S, ld, gaps);
        fb_run(fb);
    }
    float *P = fb->zm;
    const int sal = w->startAL;
    PROF_LAP(1);
#ifdef LOL_TRACE
    {
        uint64_t hS = 0, hP = 0;
        for (int i = 0; i < qLen; i++) for (int j = 0; j < tLen; j++) {
            uint32_t b; memcpy(&b, &P[(size_t)i * ld + j], 4); hP = hP * 1000003u + b;
            memcpy(&b, &S[(size_t)i * ld + j], 4); hS = hS * 1000003u + b;
        }
        fprintf(stderr, "TRACE p1 hS %llx hP %llx P142 %a P74 %a\n", (unsigned long long)hS, (unsigned long long)hP,
                qLen > 142 && tLen > 136 ? P[142 * ld + 136] : 0.f, qLen > 74 ? P[74 * ld + 71] : 0.f);
    }
#endif
    for (int sa = 0; sa < CAND_SEEDS; sa++) {
        if (fb->maxP == 0) { w->saScore[sa] = 0; w->aLen[sa] = 0; w->naLen[sa] = 0; continue; }
        int mx = 0, my = 0;
        float ms = 0;
        if (sa % 2 == 0) {
            for (int i = sal; i < qLen - sal; ++i) {
                const float *pr = P + (size_t)i * ld;
                for (int j = sal; j < tLen - sal; ++j) {
                    float p = pr[j];
                    if (p >= ms) { ms = p; mx = i; my = j; }
                }
                if (ms >= fb->maxP) break;
            }
        } else {
            for (int i = qLen - sal - 1; i > sal; --i) {
                const float *pr = P + (size_t)i * ld;
                for (int j = tLen - sal - 1; j > sal; --j) {
                    float p = pr[j];
                    if (p > ms) { ms = p; mx = i; my = j; }
                }
                if (ms >= fb->maxP) break;
            }
        }
        int mn = mx < my ? mx : my;
        int startRow = mx - mn, startCol = my - mn;
        int dl = qLen - startRow < tLen - startCol ? qLen - startRow : tLen - startCol;
        float *vec = w->lolVec;
        for (int i = 0; i < dl; i++) vec[i] = S[(size_t)(startRow + i) * ld + startCol + i];
        vec[mn] += 200;
        for (int i = -sal; i < sal; i++) {
            if (mx + i < 0 || mx + i >= qLen || my + i < 0 || my + i >= tLen) continue;
            const float *dqr = w->dij + (size_t)(mx + i) * ld;
            const float *dtr = w->dkl + (size_t)(my + i) * ld;
            for (int j = 0; j < dl; j++) {
                if (dqr[startRow + j] > 0) {
                    w->lolDist[j] = fabsf(dqr[startRow + j] - dtr[startCol + j]);
                    w->lolSeqDist[j] = seq_dist_lut(w, mx + i - startRow + j);
                } else { w->lolDist[j] = -1; w->lolSeqDist[j] = -1; }
            }
            lol_score_vec(w, w->lolDist, w->lolSeqDist, vec, dl);
        }
        w->saScore[sa] = max_subarray(vec, dl);
        align_start_anchors(w, w->aq[sa], w->at[sa], mx, my, &w->naLen[sa], P, ld, tLen);
        w->aLen[sa] = w->naLen[sa];
#ifdef LOL_TRACE
        fprintf(stderr, "TRACE seed %d x %d y %d sc %a len %d maxP %a\n", sa, mx, my, w->saScore[sa], w->aLen[sa], fb->maxP);
#endif
    }
    for (int i = 0; i < qLen; ++i) memset(S + (size_t)i * ld, 0, tLen * sizeof(float));
    index_sort(w->saScore, w->saIndex, CAND_SEEDS);

    PROF_LAP(2);
    fb_reset_params(fb, LOL_GO, LOL_GE, LOL_T);
    const int refineIter = REFINE_SEEDS < CAND_SEEDS ? REFINE_SEEDS : CAND_SEEDS;
    float *PM = w->probM;
    for (int it = 0; it < refineIter; it++) {
        const int sa = w->saIndex[CAND_SEEDS - it - 1];
        uint8_t *aq = w->aq[sa], *at = w->at[sa];
        int addSeq = 0;
        for (int iteration = 0; iteration < 1000; iteration++) {
            w->iters++;
#ifdef LOL_PROF
            if (iteration == 0) { w->nPrev = 0; w->nCur = 0; memset(w->dirty, 0, qLen); }
#endif
            gaps[0] = gaps[1] = gaps[2] = gaps[3] = 0;
            while (gaps[1] < qLen && gaps[3] < tLen) {
                calc_gap(aq, at, gaps, qLen, tLen);
                if (gaps[0] != -1) lol_matrix(w, aq, at, w->naLen[sa], gaps, qLen, tLen);
                else break;
            }
            PROF_LAP(3);
            for (int i = 0; i < qLen; i++) if (aq[i] == 2) aq[i] = 1;
            for (int i = 0; i < tLen; i++) if (at[i] == 2) at[i] = 1;
            w->naLen[0] = 0;
            gaps[0] = w->minIdx; gaps[1] = 0; gaps[2] = 0; gaps[3] = 0;
            float maxP = (iteration == 0) ? 0.5f : LOL_MINP;
            while (gaps[1] < w->maxIdx && gaps[3] < tLen) {
                calc_gap(aq, at, gaps, w->maxIdx, tLen);
                if (gaps[0] != -1) {
#ifdef LOL_PROF
                    {
                        int clean = 1;
                        for (int r = gaps[0]; r < gaps[1]; r++) if (w->dirty[r]) { clean = 0; break; }
                        int found = 0;
                        for (int k = 0; k < w->nPrev; k++) if (!memcmp(w->prevR[k], gaps, 16)) { found = 1; break; }
                        uint64_t c = (uint64_t)(gaps[1] - gaps[0]) * (gaps[3] - gaps[2]);
                        w->cellsRefine += c;
                        { int b = iteration < 4 ? iteration : iteration < 10 ? 4 : iteration < 20 ? 5 : iteration < 50 ? 6 : 7; w->itCells[b] += c; w->itCalls[b]++; }
                        if (clean && found && iteration > 0) w->cellsSkippable += c;
                        if (w->nCur < 4096) memcpy(w->curR[w->nCur++], gaps, 16);
                    }
#endif
                    fb_init_scores(fb, S, ld, gaps);
                    fb_run(fb);
                    maxP = (maxP < fb->maxP) ? fb->maxP : maxP;
                    if (fb->maxP == 0) {
                        if (fb->temperature > 30) { fb->temperature = LOL_T; break; }
                        fb->temperature += 2;
                        gaps[0] = gaps[1] = gaps[2] = gaps[3] = 0;
                        continue;
                    }
                    const int rc = gaps[3] - gaps[2];
                    for (int i = 0; i < gaps[1] - gaps[0]; ++i)
                        memcpy(PM + (size_t)(i + gaps[0]) * ld + gaps[2], fb->zm + (size_t)i * ld, rc * sizeof(float));
                } else break;
            }
            fb->temperature = LOL_T;
#ifdef LOL_PROF
            memcpy(w->prevR, w->curR, sizeof(int) * 4 * w->nCur); w->nPrev = w->nCur; w->nCur = 0;
            memset(w->dirty, 0, qLen);
#endif
            PROF_LAP(4);
            w->naLen[sa] = 0;
            gaps[0] = w->minIdx; gaps[1] = 0; gaps[2] = 0; gaps[3] = 0;
            const float thr = anchor_threshold(maxP);
            while (gaps[1] < w->maxIdx && gaps[3] < tLen) {
                calc_gap(aq, at, gaps, w->maxIdx, tLen);
                if (gaps[0] != -1) {
                    for (int i = gaps[0]; i < gaps[1]; i++) {
                        const float *pr = PM + (size_t)i * ld;
                        for (int j = gaps[2]; j < gaps[3]; j++) {
                            if (pr[j] > thr) {
                                if (aq[i] == 0 && at[j] == 0) {
                                    aq[i] = 2; at[j] = 2;
                                    w->aLen[sa] += 1; w->naLen[sa] += 1;
                                    break;
                                }
                            }
                        }
                    }
                } else break;
            }
#ifdef LOL_TRACE
            fprintf(stderr, "TRACE it %d sa %d len %d new %d maxP %a\n", iteration, sa, w->aLen[sa], w->naLen[sa], maxP);
#endif
            if (w->naLen[sa] == 0) {
                if (!addSeq && multidomain == 1) {
                    addSeq = 1;
#ifdef LOL_PROF
                    memset(w->dirty, 1, qLen);
#endif
                    w->minIdx = 0;
                    w->maxIdx = qLen;
                    for (int i = 0; i < qLen; ++i) {
                        float *r = S + (size_t)i * ld;
                        const float *prow = PS_LUT + (size_t)(w->q.aa[i] * 20 + w->q.ss[i]) * 420;
                        for (int j = 0; j < tLen; ++j) r[j] += prow[t_idx[j]];
                    }
                    const int tmp = w->saIndex[N_START - it - 1 - REFINE_SEEDS];
                    w->aLen[tmp] = w->aLen[sa];
                    for (int i = 0; i < qLen; i++) w->aq[tmp][i] = aq[i] != 0 ? 1 : 0;
                    for (int i = 0; i < tLen; i++) w->at[tmp][i] = at[i] != 0 ? 1 : 0;
                } else break;
            }
        }
        for (int i = 0; i < qLen; ++i) memset(S + (size_t)i * ld, 0, tLen * sizeof(float));
        PROF_LAP(5);
    }

    /* ---- pick the best refined seed by total LoL score ---- */
    float maxLol = FLT_MIN;
    int best = 0;
    int seedIter = REFINE_SEEDS * (multidomain ? 2 : 1);
    int *fq = w->finQ, *ft = w->finT;
    float *vec = w->lolVec;
    for (int it = 0; it < seedIter; it++) {
        const int sa = w->saIndex[N_START - it - 1];
        int n = 0;
        for (int i = 0; i < qLen; i++) if (w->aq[sa][i] != 0) fq[n++] = i;
        n = 0;
        for (int i = 0; i < tLen; i++) if (w->at[sa][i] != 0) ft[n++] = i;
        const int al = w->aLen[sa];
        di_score(w, t, al, fq, ft, vec);
        for (int i = 0; i < al; i++) {
            const float *dqr = w->dij + (size_t)fq[i] * ld;
            const float *dtr = w->dkl + (size_t)ft[i] * ld;
            for (int j = 0; j < al; j++) {
                if (dqr[fq[j]] > 0.0) {
                    w->lolDist[j] = fabsf(dqr[fq[j]] - dtr[ft[j]]);
                    w->lolSeqDist[j] = seq_dist_lut(w, fq[i] - fq[j]);
                } else { w->lolDist[j] = -1; w->lolSeqDist[j] = -1; }
            }
            lol_score_vec(w, w->lolDist, w->lolSeqDist, vec, al);
        }
        float tot = 0;
        for (int i = 0; i < al; i++) tot += vec[i];
#ifdef LOL_TRACE
        fprintf(stderr, "TRACE sel %d tot %a len %d\n", sa, tot, al);
#endif
        if (tot > maxLol) { maxLol = tot; best = sa; }
    }
    {
        int n = 0;
        for (int i = 0; i < qLen; i++) if (w->aq[best][i] != 0) fq[n++] = i;
        n = 0;
        for (int i = 0; i < tLen; i++) if (w->at[best][i] != 0) ft[n++] = i;
    }
    const int al = w->aLen[best];
    di_score(w, t, al, fq, ft, vec);
    float maxAA3Di = 0;
    for (int i = 0; i < al; i++) maxAA3Di += vec[i];
    float *vsh = w->lolVecSh;
    for (int i = 0; i < qLen; i++) { vsh[i] = 0; vec[i] = 0; }
    for (int i = 0; i < al; i++) {
        const float *dqr = w->dij + (size_t)fq[i] * ld;
        for (int j = 0; j < al; j++) {
            if (dqr[fq[j]] > 0.0) { w->lolDist[j] = 0; w->lolSeqDist[j] = seq_dist_lut(w, fq[i] - fq[j]); }
            else { w->lolDist[j] = -1; w->lolSeqDist[j] = -1; }
        }
        lol_score_vec(w, w->lolDist, w->lolSeqDist, vsh, al);
    }
    for (int i = 0; i < al; i++) {
        const float *dqr = w->dij + (size_t)fq[i] * ld;
        const float *dtr = w->dkl + (size_t)ft[i] * ld;
        for (int j = 0; j < al; j++) {
            if (dqr[fq[j]] > 0.0) {
                w->lolDist[j] = fabsf(dqr[fq[j]] - dtr[ft[j]]);
                w->lolSeqDist[j] = seq_dist_lut(w, fq[i] - fq[j]);
            } else { w->lolDist[j] = -1; w->lolSeqDist[j] = -1; }
        }
        lol_score_vec(w, w->lolDist, w->lolSeqDist, vec, al);
    }
    float normSelf = 0, nanCheck = 0;
    maxLol = 0;
    for (int i = 0; i < al; i++) {
        maxLol += vec[i];
        if (vsh[i] != 0) {
            nanCheck = vec[i] / (vsh[i]);
            normSelf += nanCheck == nanCheck ? nanCheck : 0;
        }
    }
    LOL_FN(lol_post)(w, t, multidomain, w->aq[best], w->at[best], al, maxLol, maxAA3Di, normSelf, res, cigarOut);
}

/* Everything after the choice of the best anchor set: backtrace, coordinates, LDDT, probability features and
 * normalisation. Shared by the CPU engine and the CUDA path (which delivers the anchor flags and raw scores). */
void LOL_FN(lol_post)(lol_ws *w, const lol_chain *t, int multidomain, const uint8_t *aqb, const uint8_t *atb, int al,
                      float maxLol, float maxAA3Di, float normSelf, lol_result *res, char *cigarOut) {
    const int qLen = w->q.len;
    int *fq = w->finQ, *ft = w->finT;
    float seqId = 0.0f;
    /* backtrace over full sequences: M / D (target gap) / I (query gap) */
    char *bt = w->bt;
    int btn = 0;
    {
        int matches = 0, qc = 0, tc = 0;
        while (matches < al) {
            char op;
            if (aqb[qc] != 0 && atb[tc] != 0) {
                op = 'M'; matches++;
                if (w->q.seq[qc] == t->seq[tc]) seqId += 1.0f;
                qc++; tc++;
            } else if (atb[tc] == 0) { op = 'D'; tc++; }
            else { op = 'I'; qc++; }
            bt[btn++] = op;
        }
    }
    lol_core_out o;
    o.maxLol = maxLol; o.maxAA3Di = maxAA3Di; o.normSelf = normSelf; o.seqIdCnt = seqId; o.al = al;
#ifdef LOL_TRACE
    fprintf(stderr, "TRACE fin lol %.9g aa3di %.9g norm %.9g al %d\n", maxLol, maxAA3Di, normSelf, al);
#endif
    /* trim leading gaps */
    int firstM = btn, qSkip = 0, tSkip = 0;
    for (int i = 0; i < btn; i++) {
        char c = bt[i];
        if (c == 'M') { firstM = i; break; }
        if (c == 'I') qSkip++; else if (c == 'D') tSkip++;
    }
    int qs = qSkip, ts = tSkip, qe = qs, te = ts;
    for (int i = firstM; i < btn; i++) {
        char c = bt[i];
        if (c == 'M') { qe++; te++; } else if (c == 'I') qe++; else if (c == 'D') te++;
    }
    qe--; te--;
    o.qs = qs; o.ts = ts; o.qe = qe; o.te = te;
    /* compressed cigar length */
    int clen = 0;
    {
        int i = firstM;
        while (i < btn) {
            int j = i;
            while (j < btn && bt[j] == bt[i]) j++;
            int cnt = j - i;
            int digits = 1;
            for (int v = cnt; v >= 10; v /= 10) digits++;
            clen += digits + 1;
            i = j;
        }
    }
    o.clen = clen;
    /* aligned region features */
    const char *aln = bt + firstM;
    const int alnN = btn - firstM;
    int nq = 0, alnlen = 0, gapopen = 0, numGaps = 0;
    {
        int qp = qs, tp = ts;
        char prev = 0;
        for (int i = 0; i < alnN; ++i) {
            char op = aln[i];
            ++alnlen;
            if (op == 'M') { fq[nq] = qp++; ft[nq] = tp++; nq++; }
            else {
                ++numGaps;
                if (op != prev) ++gapopen;
                if (op == 'I') ++qp; else if (op == 'D') ++tp;
            }
            prev = op;
        }
    }
    o.alnN = alnN; o.alnlen = alnlen; o.gapopen = gapopen; o.numGaps = numGaps;
    o.lddt = lddt_score(w, t, qs, ts, aln, alnN);
    prob_features(w, t, fq, ft, nq, o.feat);
    lol_finish(&o, w->qqScore, qLen, t->len, multidomain, res);
    if (cigarOut) memcpy(cigarOut, aln, alnN);
}

int LOL_FN(lol_isa_level)(void) { return LOL_ISA; }

void LOL_FN(lol_identity)(const lol_chain *q, lol_result *res, char *cigar) {
    res->eval = 1.0f; res->score = 10000; res->seqid = 1.0f; res->qcov = 1.0f; res->tcov = 1.0f;
    res->qstart = 0; res->qend = q->len - 1; res->tstart = 0; res->tend = q->len - 1;
    res->nmatch = q->len;
    int digits = 1;
    for (int v = q->len; v >= 10; v /= 10) digits++;
    res->alnlen = q->len; /* identity results carry the full length */
    if (cigar) memset(cigar, 'M', q->len);
    res->cigar_len = q->len;
    (void)digits;
}

