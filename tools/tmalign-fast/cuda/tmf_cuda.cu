/* CUDA back end for tmalign-fast: one warp aligns one structure pair, the
 * whole TM-align search (5 initial alignments, Kabsch, DP refinement, final
 * TM-scores) runs on the device with no host round trips.
 *
 * Numerics follow the CPU engine (csrc/tmf_core.c): single-precision
 * coordinates and scores, double-precision Kabsch with the reference's
 * evaluation order, sequential single-precision sums (done with warp
 * shuffles in order), FMA contraction disabled (--fmad=false).
 *
 * Parallel structure inside a warp:
 *   - element-wise loops (rotation, distances, score terms) are lane-strided;
 *   - order-dependent sums are folded in sequence through __shfl_sync;
 *   - the 15 Kabsch accumulators run on 15 lanes, each in sequence;
 *   - the DP is a skewed wavefront: lane k owns column J0+k and lags k rows,
 *     neighbours travel through shuffles and the traceback bits are stored
 *     as one ballot word per step. */
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <algorithm>
#include <vector>
#include <chrono>

#define TMF_DEV static __device__ __forceinline__
#define TMF_CONST static __device__ const
#define TMF_FAST_TRIG
#define TMF_SQRT sqrt
#define TMF_FABS fabs
#define TMF_LIBM_ATAN2 atan2
#define TMF_RINT rint
#include "../csrc/tmf_u3b.h"
#include "tmf_cuda.h"

#define FULL 0xffffffffu

#ifdef TMFC_PROF
__device__ unsigned long long tmfc_prof[16];
#define PB(v) long long v = clock64()
#define PE(v, k) do { if ((threadIdx.x & 31) == 0) { unsigned long long d_ = (unsigned long long)(clock64() - v); atomicAdd(&tmfc_prof[k], d_); if (k == 7) atomicMax(&tmfc_prof[15], d_); } } while (0)
#else
#define PB(v)
#define PE(v, k)
#endif

/* parameter slots (must match tmf.h) */
enum {
    P_D0, P_D0MIN, P_D00, P_D002, P_D8, P_ANSEQ,
    P_D0_1, P_D0_2, P_AN_AVE, P_D0_AVE, P_AN_FIX, P_D0_FIX, NPARAM
};

static __device__ __forceinline__ int lane_id() { return threadIdx.x & 31; }
static __device__ __forceinline__ unsigned lanemask_lt()
{
    unsigned r;
    asm("mov.u32 %0, %%lanemask_lt;" : "=r"(r));
    return r;
}

struct Opts {
    int fast, ave, fix, dfix;
    float d0_fix;
};

/* exact trajectory memo of the TMscore engine (see tmf_core.c memo_visit) */
struct MemoEnt { unsigned long long k1, k2; unsigned gen; int it; };
#define MEMO_BITS 11
#define MEMO_CAP (1 << MEMO_BITS)

struct WS {
    int n1, n2;
    const float *x1, *y1, *z1, *x2, *y2, *z2;
    const int *mm1, *mm2;
    float d0, anseq, d0_min, d00, d002, d8;
    float gap_open;
    int sc_mode; /* 0: distance score, 1: sec. structure match, 2: both */
    double sc_u[3][3], sc_t[3];
    float sc_rc;
    float TM, TMmax;
    double u[3][3], t[3];
    int nseqA, nseqB, n_ali, n_cut;
    float d, d0s;
    double score_v;
    int *invmap, *invmap0, *invmap_i, *isec, *jsec, *ibufA, *ibufB, *k_ali0, *idx;
    float *xa, *ya, *za, *xb, *yb, *zb, *xt, *yt, *zt;
    float *xo1, *yo1, *zo1, *xo2, *yo2, *zo2, *dis2;
    float *tx1, *ty1, *tz1, *tx2, *ty2, *tz2;
    float *rxr, *ryr, *rzr, *bv;
    uint8_t *bd;
    uint2 *bits;
    int *i_ali, *k_ali; /* point into ibufA / ibufB, 1-based */
    int *invbest, *m1s, *m2s;
    int wid, nw;        /* warp index in the block / warps per pair */
    MemoEnt *memo;
    unsigned memo_gen;
    int memo_used;
    size_t warp_bytes;  /* stride between the workspaces of the block's warps */
};

/* pointer p of warp `wid` translated to the same field of warp q */
template <class T>
static __device__ __forceinline__ T *peer(const WS &w, T *p, int q)
{
    return (T *)((char *)p + (long long)(q - w.wid) * (long long)w.warp_bytes);
}

/* Block-wide first-maximum merge.  Each warp proposes (s, t, it) -- its best
 * score and the position (task t, iteration it) where it was first reached,
 * t < 0 for none.  Returns the warp whose candidate comes first among the
 * maxima, as a sequential "replace if strictly better" scan would pick it;
 * a NaN proposal wins outright (the reference lets NaN replace). */
#define NWMAX 8
static __device__ int merge_first_max(const WS &w, double s, int t, int it, int extra, double *s_out, int *extra_out)
{
    __shared__ double sh_s[NWMAX];
    __shared__ int sh_t[NWMAX], sh_it[NWMAX], sh_x[NWMAX];
    if (w.nw == 1) {
        *s_out = s;
        *extra_out = extra;
        return t >= 0 ? 0 : -1;
    }
    __syncthreads();
    if (lane_id() == 0) { sh_s[w.wid] = s; sh_t[w.wid] = t; sh_it[w.wid] = it; sh_x[w.wid] = extra; }
    __syncthreads();
    int win = -1;
    double bs = 0.0;
    int bt = 0, bi = 0;
    for (int q = 0; q < w.nw; q++) {
        int tq = sh_t[q];
        if (tq < 0) continue;
        double sq = sh_s[q];
        int iq = sh_it[q];
        if (sq != sq) { win = q; bs = sq; break; }
        if (win < 0 || sq > bs || (sq == bs && (tq < bt || (tq == bt && iq < bi)))) {
            win = q; bs = sq; bt = tq; bi = iq;
        }
    }
    *s_out = bs;
    *extra_out = win >= 0 ? sh_x[win] : 0;
    __syncthreads();
    return win;
}

static __device__ __forceinline__ void block_sync(const WS &w)
{
    if (w.nw > 1) __syncthreads();
}


static __device__ __forceinline__ float rotx(const double u[3][3], const double t[3], int r,
                                             float x, float y, float z)
{
    return (float)(((u[r][0] * (double)x + u[r][1] * (double)y) + t[r]) + u[r][2] * (double)z);
}

static __device__ __forceinline__ float dist2f(float ax, float ay, float az, float bx, float by, float bz)
{
    float dx = ax - bx, dy = ay - by, dz = az - bz;
    return (dx * dx + dy * dy) + dz * dz;
}

static __device__ __forceinline__ float inv1(float dis2, float rc)
{
    return 1.0f / (dis2 * rc + 1.0f);
}

/* acc + t_0 + t_1 + ... + t_31 in order, t_q held by lane q.  Lanes past the
 * end must hold +0: sums here start at +0 and never become -0, so adding +0
 * is exact. */
static __device__ __forceinline__ float seq_add32(float acc, float term)
{
    float t[32];
#pragma unroll
    for (int q = 0; q < 32; q++) t[q] = __shfl_sync(FULL, term, q);
#pragma unroll
    for (int q = 0; q < 32; q++) acc = acc + t[q];
    return acc;
}

template <class T>
static __device__ __forceinline__ void wcopy(T *dst, const T *src, int lo, int hi)
{
    for (int i = lo + lane_id(); i <= hi; i += 32) dst[i] = src[i];
    __syncwarp();
}

/* ------------------------------------------------------------------------ */
/* Kabsch                                                                     */
/* ------------------------------------------------------------------------ */
/* element m pairs a[ia] with b[ib]; ia = idx ? idx[m] : offa + m (same for b) */
static __device__ void u3b_w(const float *ax, const float *ay, const float *az,
                             const float *bx, const float *by, const float *bz,
                             const int *idx, int offa, int offb, int n, int mode,
                             double *rms, double u[3][3], double t[3])
{
    /* accumulator order: s1x s1y s1z s2x s2y s2z sxx sxy sxz syx syy syz szx szy szz */
    const int ln = lane_id();
    const int qa = (ln < 3) ? ln : (ln < 6) ? 3 : (ln - 6) / 3;
    const int qb = (ln < 3) ? 3 : (ln < 6) ? ln - 3 : (ln - 6) % 3;
    const float *pa = qa == 0 ? ax : qa == 1 ? ay : az;
    const float *pb = qb == 0 ? bx : qb == 1 ? by : bz;
    PB(p0);
    double acc = 0.0;
    if (ln < 15) {
        if (idx) {
#pragma unroll 4
            for (int m = 0; m < n; m++) {
                int i = idx[m];
                double a = qa == 3 ? 1.0 : (double)pa[i];
                double b = qb == 3 ? 1.0 : (double)pb[i];
                acc += a * b;
            }
        } else {
#pragma unroll 4
            for (int m = 0; m < n; m++) {
                double a = qa == 3 ? 1.0 : (double)pa[offa + m];
                double b = qb == 3 ? 1.0 : (double)pb[offb + m];
                acc += a * b;
            }
        }
    }
    tmf_u3b_sums S;
    S.s1x = __shfl_sync(FULL, acc, 0); S.s1y = __shfl_sync(FULL, acc, 1); S.s1z = __shfl_sync(FULL, acc, 2);
    S.s2x = __shfl_sync(FULL, acc, 3); S.s2y = __shfl_sync(FULL, acc, 4); S.s2z = __shfl_sync(FULL, acc, 5);
    S.sxx = __shfl_sync(FULL, acc, 6); S.sxy = __shfl_sync(FULL, acc, 7); S.sxz = __shfl_sync(FULL, acc, 8);
    S.syx = __shfl_sync(FULL, acc, 9); S.syy = __shfl_sync(FULL, acc, 10); S.syz = __shfl_sync(FULL, acc, 11);
    S.szx = __shfl_sync(FULL, acc, 12); S.szy = __shfl_sync(FULL, acc, 13); S.szz = __shfl_sync(FULL, acc, 14);
    PE(p0, 0);
    PB(p1);
    double e0 = 0.0;
    if (n >= 1 && (mode == 0 || mode == 2)) {
        double rn = 1.0 / (double)n;
        double xc0 = S.s1x * rn, xc1 = S.s1y * rn, xc2 = S.s1z * rn;
        double yc0 = S.s2x * rn, yc1 = S.s2y * rn, yc2 = S.s2z * rn;
        for (int m = 0; m < n; m++) {
            int ia = idx ? idx[m] : offa + m, ib = idx ? idx[m] : offb + m;
            double qx = (double)ax[ia] - xc0, qy = (double)ay[ia] - xc1, qz = (double)az[ia] - xc2;
            double px = (double)bx[ib] - yc0, py = (double)by[ib] - yc1, pz = (double)bz[ib] - yc2;
            e0 += qz * qz; e0 += pz * pz;
            e0 += qx * qx; e0 += px * px;
            e0 += qy * qy; e0 += py * py;
        }
    }
    tmf_u3b_finish(&S, n, mode, e0, rms, u, t);
    PE(p1, 1);
}

/* ------------------------------------------------------------------------ */
/* TMscore engine                                                             */
/* ------------------------------------------------------------------------ */
static __device__ void score_fun_w(WS &w, int kind8)
{
    PB(p2);
    const int ln = lane_id();
    float d_tmp = w.d;
    float d_tmp2 = d_tmp * d_tmp;
    float d82 = w.d8 * w.d8;
    float rc = 1.0f / (w.d0s * w.d0s);
    int n_ali = w.n_ali;
    for (;;) {
        int n_cut = 0;
        float score_sum = 0.0f;
        for (int base = 1; base <= n_ali; base += 32) {
            int k = base + ln;
            bool valid = k <= n_ali;
            float dis2 = 0.0f;
            if (valid) dis2 = dist2f(w.xt[k], w.yt[k], w.zt[k], w.xb[k], w.yb[k], w.zb[k]);
            bool cut = valid && dis2 < d_tmp2;
            unsigned m = __ballot_sync(FULL, cut);
            if (cut) w.i_ali[n_cut + 1 + __popc(m & lanemask_lt())] = k;
            n_cut += __popc(m);
            float term = 0.0f;
            if (valid && (!kind8 || dis2 <= d82)) term = inv1(dis2, rc);
            /* terms skipped by the reference contribute exactly +0 */
            score_sum = seq_add32(score_sum, term);
        }
        if (n_cut < 3 && n_ali > 3) {
            d_tmp = d_tmp + 0.5f;
            d_tmp2 = d_tmp * d_tmp;
            continue;
        }
        __syncwarp();
        w.n_cut = n_cut;
        w.score_v = (double)(score_sum / (float)w.nseqB);
        PE(p2, 2);
        return;
    }
}

static __device__ __forceinline__ void rotate_model_w(WS &w, const double u[3][3], const double t[3])
{
    PB(p3);
    for (int j = 1 + lane_id(); j <= w.nseqA; j += 32) {
        float x = w.xa[j], y = w.ya[j], z = w.za[j];
        w.xt[j] = rotx(u, t, 0, x, y, z);
        w.yt[j] = rotx(u, t, 1, x, y, z);
        w.zt[j] = rotx(u, t, 2, x, y, z);
    }
    __syncwarp();
    PE(p3, 3);
}

static __device__ __forceinline__ unsigned long long mix64(unsigned long long h)
{
    h ^= h >> 33; h *= 0xff51afd7ed558ccdULL;
    h ^= h >> 33; h *= 0xc4ceb9fe1a85ec53ULL;
    h ^= h >> 33;
    return h;
}

/* An engine iteration is a pure function of the aligned set it starts from.
 * If this warp already expanded the same set at an iteration index <= it,
 * everything reachable has been scored at earlier positions of the scan and
 * cannot win (ties go to the earliest position), so the trajectory stops.
 * Sets (ascending index lists) are keyed by two independent 64-bit hashes of
 * (position, value).  Returns 1 to stop. */
static __device__ int memo_visit_w(WS &w, const int *k_ali1, int ka, int it)
{
    const int ln = lane_id();
    unsigned long long h1 = 0, h2 = 0;
    for (int q = ln; q < ka; q += 32) {
        unsigned long long v = ((unsigned long long)(unsigned)q << 32) | (unsigned)k_ali1[q + 1];
        h1 += mix64(v ^ 0x243F6A8885A308D3ULL);
        h2 += mix64((v + 0x632BE59BD9B4E019ULL) * 0xBF58476D1CE4E5B9ULL);
    }
#pragma unroll
    for (int o = 16; o >= 1; o >>= 1) {
        h1 += __shfl_xor_sync(FULL, h1, o);
        h2 += __shfl_xor_sync(FULL, h2, o);
    }
    h1 = mix64(h1 ^ (unsigned long long)ka);
    h2 = mix64(h2 ^ 0x94D049BB133111EBULL ^ ((unsigned long long)ka << 20));
    int stop = 0;
    if (ln == 0) {
        unsigned mask = MEMO_CAP - 1, pos = (unsigned)h1 & mask;
        for (int probe = 0; probe < 32; probe++, pos = (pos + 1) & mask) {
            MemoEnt *e = &w.memo[pos];
            if (e->gen != w.memo_gen) {
                if (w.memo_used < MEMO_CAP / 2) {
                    e->gen = w.memo_gen; e->k1 = h1; e->k2 = h2; e->it = it;
                    w.memo_used++;
                }
                break;
            }
            if (e->k1 == h1 && e->k2 == h2) {
                if (e->it <= it) stop = 1;
                else e->it = it;
                break;
            }
        }
    }
    w.memo_used = __shfl_sync(FULL, w.memo_used, 0);
    return __shfl_sync(FULL, stop, 0);
}

/* kind: 0 = TMscore8_search (step 40), 1 = TMscore8, 2 = TMscore */
static __device__ float tm_engine_w(WS &w, int kind, float dx, int L1, float *x1, float *y1, float *z1,
                                    int L2, const float *x2, const float *y2, const float *z2, int rot_out,
                                    int step)
{
    const int ln = lane_id();
    w.nseqA = L1;
    w.nseqB = L2;
    for (int i = 1 + ln; i <= L1; i += 32) {
        w.xa[i] = x1[i]; w.ya[i] = y1[i]; w.za[i] = z1[i];
        w.xb[i] = x2[i]; w.yb[i] = y2[i]; w.zb[i] = z2[i];
    }
    __syncwarp();
    int n_ali = L1;
    w.n_ali = n_ali;
    float d0 = dx;
    if (d0 < w.d0_min) d0 = w.d0_min;
    w.d0s = d0;
    float d0_search = d0;
    if (d0_search > 8.0f) d0_search = 8.0f;
    if (d0_search < 4.5f) d0_search = 4.5f;

    const int n_it = 20, n_init_max = 6;
    int L_ini[8];
    int n_init = 0, L_ini_min = 4;
    if (n_ali < 4) L_ini_min = n_ali;
    bool done = false;
    for (int i = 1; i <= n_init_max - 1; i++) {
        n_init++;
        L_ini[n_init] = n_ali / (1 << (n_init - 1));
        if (L_ini[n_init] <= L_ini_min) {
            L_ini[n_init] = L_ini_min;
            done = true;
            break;
        }
    }
    if (!done) {
        n_init++;
        L_ini[n_init] = L_ini_min;
    }

    double score_max = -1.0; /* this warp's best, first reached at (best_t, best_it) */
    int best_t = -1, best_it = 0;
    int ka0 = 0;
    double u[3][3], t[3], rms;
    const int kind8 = kind != 2;
    w.i_ali = w.ibufA;
    w.k_ali = w.ibufB;
    int task = -1;
    const bool use_memo = L2 > 0;
    if (use_memo) {
        w.memo_gen++;
        if (w.memo_gen == 0) {
            for (int q = ln; q < MEMO_CAP; q += 32) w.memo[q].gen = 0;
            __syncwarp();
            w.memo_gen = 1;
        }
        w.memo_used = 0;
    }

    for (int i_init = 1; i_init <= n_init; i_init++) {
        int L_init = L_ini[i_init];
        int iL_max = n_ali - L_init + 1;
        int n_shift, n_reg;
        if (step == 1) {
            n_shift = iL_max;
            n_reg = iL_max;
        } else {
            n_reg = iL_max >= 1 ? (iL_max - 1) / step + 1 : 0;
            int last = 1 + (n_reg - 1) * step;
            n_shift = (n_reg == 0 || last < iL_max) ? n_reg + 1 : n_reg;
        }
        for (int i_shift = 1; i_shift <= n_shift; i_shift++) {
            task++;
            if (task % w.nw != w.wid) continue;
            int iL = (i_shift <= n_reg) ? 1 + (i_shift - 1) * step : iL_max;
            int ka = L_init;
            u3b_w(w.xa, w.ya, w.za, w.xb, w.yb, w.zb, nullptr, iL, iL, ka, 1, &rms, u, t);
            rotate_model_w(w, u, t);
            w.d = d0_search - 1.0f;
            score_fun_w(w, kind8);
            if (!(score_max >= w.score_v)) {
                score_max = w.score_v;
                best_t = task; best_it = 0;
                ka0 = ka;
                for (int q = ln; q < ka; q += 32) w.k_ali0[q] = iL + q;
                __syncwarp();
            }
            w.d = d0_search + 1.0f;
            for (int it = 1; it <= n_it; it++) {
                /* k_ali <- i_ali (swap buffers; i_ali is rewritten by score_fun) */
                int *tmp = w.k_ali; w.k_ali = w.i_ali; w.i_ali = tmp;
                ka = w.n_cut;
                if (use_memo && memo_visit_w(w, w.k_ali, ka, it)) break;
                u3b_w(w.xa, w.ya, w.za, w.xb, w.yb, w.zb, w.k_ali + 1, 0, 0, ka, 1, &rms, u, t);
                rotate_model_w(w, u, t);
                score_fun_w(w, kind8);
                if (!(score_max >= w.score_v)) {
                    score_max = w.score_v;
                    best_t = task; best_it = it;
                    ka0 = ka;
                    for (int q = ln; q < ka; q += 32) w.k_ali0[q] = w.k_ali[q + 1];
                    __syncwarp();
                }
                if (it == n_it) break;
                if (w.n_cut == ka) {
                    int neq = 0;
                    for (int base = 1; base <= ka; base += 32) {
                        int q = base + ln;
                        bool eq = q <= ka && w.i_ali[q] == w.k_ali[q];
                        neq += __popc(__ballot_sync(FULL, eq));
                    }
                    if (w.n_cut == neq) break;
                }
            }
        }
    }
    int win = merge_first_max(w, score_max, best_t, best_it, ka0, &score_max, &ka0);
    const int *kbest = peer(w, w.k_ali0, win < 0 ? w.wid : win);

    if (kind != 2 || rot_out) {
        u3b_w(w.xa, w.ya, w.za, w.xb, w.yb, w.zb, kbest, 0, 0, ka0, 1, &rms, u, t);
        for (int r = 0; r < 3; r++) {
            w.t[r] = t[r];
            for (int c = 0; c < 3; c++) w.u[r][c] = u[r][c];
        }
        for (int j = 1 + ln; j <= L1; j += 32) {
            float x = w.xa[j], y = w.ya[j], z = w.za[j];
            x1[j] = rotx(u, t, 0, x, y, z);
            y1[j] = rotx(u, t, 1, x, y, z);
            z1[j] = rotx(u, t, 2, x, y, z);
        }
        __syncwarp();
    } else {
        for (int r = 0; r < 3; r++) {
            w.t[r] = t[r];
            for (int c = 0; c < 3; c++) w.u[r][c] = u[r][c];
        }
    }
    block_sync(w); /* peers are done reading the winner's k_ali0 */
    return (float)score_max;
}

/* ------------------------------------------------------------------------ */
/* DP (skewed wavefront, lane = column)                                       */
/* ------------------------------------------------------------------------ */
/* The column blocks are dealt round-robin to the block's warps: warp w runs
 * block r*nw + w in round r.  Lane 0 reads the left boundary column written by
 * the previous block's lane 31 (row s is final once that warp has completed
 * step s + 31), synchronised through per-warp progress counters in shared
 * memory.  One boundary buffer per warp is enough: a producer can only reuse
 * it after the whole ring of warps, including the consumer, has moved on. */
/* coop: all warps of the block run this DP together (serial sections);
 * otherwise the calling warp runs it alone (inside a task-parallel loop). */
static __device__ void dp_w(WS &w, bool coop)
{
    __shared__ volatile int prog[NWMAX];
    PB(p4);
    const int ln = lane_id();
    const int n1 = w.n1, n2 = w.n2;
    const int mode = w.sc_mode;
    const int nw = coop ? w.nw : 1, wid = coop ? w.wid : 0;
    if (mode != 1) {
        for (int i = 1 + ln; i <= n1; i += 32) {
            float x = w.x1[i], y = w.y1[i], z = w.z1[i];
            w.rxr[i] = rotx(w.sc_u, w.sc_t, 0, x, y, z);
            w.ryr[i] = rotx(w.sc_u, w.sc_t, 1, x, y, z);
            w.rzr[i] = rotx(w.sc_u, w.sc_t, 2, x, y, z);
        }
    }
    for (int i = ln; i <= n1 + 32; i += 32) { w.bv[i] = 0.0f; w.bd[i] = 0; }
    if (coop && ln == 0) prog[wid] = -1;
    __syncwarp();
    if (coop) block_sync(w);
    const int S2 = n1 + 64, NQ = (n1 + 32 + 31) >> 5;
    const int nb = (n2 + 31) >> 5;
    const float gap = w.gap_open, rc = w.sc_rc;
    const int pw = (wid + nw - 1) % nw;
    const volatile float *pbv = coop ? peer(w, w.bv, pw) : w.bv;
    const volatile uint8_t *pbd = coop ? peer(w, w.bd, pw) : w.bd;
    uint2 *bits = coop ? peer(w, w.bits, 0) : w.bits;
    for (int r = 0;; r++) {
        const int b = r * nw + wid;
        if (b >= nb) break;
        const int pr = (wid == 0) ? r - 1 : r;
        const bool has_left = b > 0;
        int known = -1;
        const int j = 1 + 32 * b + ln;
        const bool jv = j <= n2;
        const float X2 = jv ? w.x2[j] : 0.0f, Y2 = jv ? w.y2[j] : 0.0f, Z2 = jv ? w.z2[j] : 0.0f;
        const int js = jv ? w.jsec[j] : -7;
        float myv = 0.0f, diag = 0.0f;
        int myd = 0;
        /* lane k's path / V>=H bits of steps 32q..32q+31 at bw[q*32 + k] */
        uint2 *bw = bits + (size_t)b * NQ * 32;
        unsigned pbits = 0, vbits = 0;
        for (int s = 1; s <= n1 + 31; s++) {
            const int i = s - ln;
            float lv = __shfl_up_sync(FULL, myv, 1);
            int ld = __shfl_up_sync(FULL, myd, 1);
            if (ln == 0) {
                if (s <= n1 && has_left) {
                    if (nw > 1) {
                        int need = pr * S2 + s + 31;
                        while (known < need) known = prog[pw];
                    }
                    lv = pbv[s]; ld = pbd[s];
                } else {
                    lv = 0.0f; ld = 0;
                }
            }
            const int ic = i < 1 ? 1 : (i > n1 ? n1 : i);
            float sc;
            if (mode == 1) {
                sc = (w.isec[ic] == js) ? 1.0f : 0.0f;
            } else {
                float dx = w.rxr[ic] - X2, dy = w.ryr[ic] - Y2, dz = w.rzr[ic] - Z2;
                float dd = (dx * dx + dy * dy) + dz * dz;
                sc = 1.0f / (dd * rc + 1.0f);
                if (mode == 2 && w.isec[ic] == js) sc = 0.5f + sc;
            }
            float D = diag + sc;
            float H = myd ? myv + gap : myv;
            float V = ld ? lv + gap : lv;
            bool vge = V >= H;
            bool path = (D >= H) && (D >= V);
            float val = path ? D : (vge ? V : H);
            pbits |= (unsigned)path << (s & 31);
            vbits |= (unsigned)vge << (s & 31);
            if ((s & 31) == 31 || s == n1 + 31) {
                bw[(s >> 5) * 32 + ln] = make_uint2(pbits, vbits);
                pbits = 0; vbits = 0;
            }
            diag = lv;
            if (i >= 1) { myv = val; myd = path ? 1 : 0; }
            if (ln == 31 && i >= 1 && i <= n1) { w.bv[i] = val; w.bd[i] = (uint8_t)myd; }
            if (nw > 1 && ((s & 7) == 0 || s == n1 + 31)) {
                __threadfence_block();
                __syncwarp();
                if (ln == 0) prog[wid] = r * S2 + s;
            }
        }
        __syncwarp();
    }
    if (coop) block_sync(w);
    PE(p4, 4);
    PB(p5);
    /* traceback through a 32-step window of ballot words held in registers */
    for (int jj = 1 + ln; jj <= n2; jj += 32) w.invmap[jj] = -1;
    __syncwarp();
    int i = n1, j = n2, wkey = -1;
    uint2 mine = make_uint2(0, 0);
    while (i > 0 && j > 0) {
        int b = (j - 1) >> 5, k = (j - 1) & 31, s = i + k;
        int key = b * NQ + (s >> 5);
        if (key != wkey) {
            wkey = key;
            mine = bits[(size_t)key * 32 + ln];
        }
        unsigned px = __shfl_sync(FULL, mine.x, k) >> (s & 31);
        unsigned py = __shfl_sync(FULL, mine.y, k) >> (s & 31);
        if (px & 1u) {
            if (ln == 0) w.invmap[j] = i;
            i--; j--;
        } else if (py & 1u) {
            j--;
        } else {
            i--;
        }
    }
    __syncwarp();
    if (coop) block_sync(w); /* the next DP may overwrite the shared bits */
    PE(p5, 5);
}

/* ------------------------------------------------------------------------ */
/* get_GL                                                                     */
/* ------------------------------------------------------------------------ */
/* indices i in 1..n with dis2[i] <= thr, compacted into idx[0..] */
static __device__ int select_le(WS &w, int n, float thr)
{
    const int ln = lane_id();
    int c = 0;
    for (int base = 1; base <= n; base += 32) {
        int i = base + ln;
        bool f = i <= n && w.dis2[i] <= thr;
        unsigned m = __ballot_sync(FULL, f);
        if (f) w.idx[c + __popc(m & lanemask_lt())] = i;
        c += __popc(m);
    }
    __syncwarp();
    return c;
}

/* reference 4-lane reduction of 1/(dis2*rc+1) over 1..n */
static __device__ float gl_sum4_w(WS &w, int n, float rc)
{
    const int ln = lane_id();
    if (n < 4) {
        float term = (1 + ln <= n) ? inv1(w.dis2[1 + ln], rc) : 0.0f;
        return seq_add32(0.0f, term);
    }
    int nv4 = (n / 4) * 4;
    float v = 0.0f;
    for (int base = 1; base <= nv4; base += 32) {
        int i = base + ln;
        float term = (i <= nv4) ? inv1(w.dis2[i], rc) : 0.0f;
        float t[8];
#pragma unroll
        for (int q = 0; q < 8; q++) t[q] = __shfl_sync(FULL, term, 4 * q + (ln & 3));
#pragma unroll
        for (int q = 0; q < 8; q++) v = v + t[q];
    }
    float v0 = __shfl_sync(FULL, v, 0), v1 = __shfl_sync(FULL, v, 1);
    float v2 = __shfl_sync(FULL, v, 2), v3 = __shfl_sync(FULL, v, 3);
    float s = (v0 + v2) + (v1 + v3);
    int rem = n - nv4;
    float term = (ln < rem) ? inv1(w.dis2[nv4 + 1 + ln], rc) : 0.0f;
    return seq_add32(s, term);
}

static __device__ float get_GL_w(WS &w)
{
    PB(p6);
    const int ln = lane_id();
    int n_al = 0;
    for (int base = 1; base <= w.n2; base += 32) {
        int j = base + ln;
        int i = j <= w.n2 ? w.invmap[j] : -1;
        bool f = i > 0;
        unsigned m = __ballot_sync(FULL, f);
        if (f) {
            int k = n_al + 1 + __popc(m & lanemask_lt());
            w.xo1[k] = w.x1[i]; w.yo1[k] = w.y1[i]; w.zo1[k] = w.z1[i];
            w.xo2[k] = w.x2[j]; w.yo2[k] = w.y2[j]; w.zo2[k] = w.z2[j];
        }
        n_al += __popc(m);
    }
    __syncwarp();
    double u[3][3], t[3], rms;
    u3b_w(w.xo1, w.yo1, w.zo1, w.xo2, w.yo2, w.zo2, nullptr, 1, 1, n_al, 1, &rms, u, t);
    float rc = 1.0f / (w.d0 * w.d0);
    float GL = 0.0f;
    for (int base = 1; base <= n_al; base += 32) {
        int i = base + ln;
        float term = 0.0f;
        if (i <= n_al) {
            float xx = rotx(u, t, 0, w.xo1[i], w.yo1[i], w.zo1[i]);
            float yy = rotx(u, t, 1, w.xo1[i], w.yo1[i], w.zo1[i]);
            float zz = rotx(u, t, 2, w.xo1[i], w.yo1[i], w.zo1[i]);
            float d2 = dist2f(xx, yy, zz, w.xo2[i], w.yo2[i], w.zo2[i]);
            w.dis2[i] = d2;
            term = inv1(d2, rc);
        }
        GL = seq_add32(GL, term);
    }
    __syncwarp();
    float d002t = w.d002;
    int j;
    for (;;) {
        j = select_le(w, n_al, d002t);
        if (j < 3 && n_al > 3) { d002t = d002t + 0.5f; continue; }
        break;
    }
    u3b_w(w.xo1, w.yo1, w.zo1, w.xo2, w.yo2, w.zo2, w.idx, 0, 0, j, 1, &rms, u, t);
    for (int i = 1 + ln; i <= n_al; i += 32) {
        float xx = rotx(u, t, 0, w.xo1[i], w.yo1[i], w.zo1[i]);
        float yy = rotx(u, t, 1, w.xo1[i], w.yo1[i], w.zo1[i]);
        float zz = rotx(u, t, 2, w.xo1[i], w.yo1[i], w.zo1[i]);
        w.dis2[i] = dist2f(xx, yy, zz, w.xo2[i], w.yo2[i], w.zo2[i]);
    }
    __syncwarp();
    float G2 = gl_sum4_w(w, n_al, rc);
    d002t = w.d002 + 1.0f;
    for (;;) {
        j = select_le(w, n_al, d002t);
        if (j < 3 && n_al > 3) { d002t = d002t + 0.5f; continue; }
        break;
    }
    u3b_w(w.xo1, w.yo1, w.zo1, w.xo2, w.yo2, w.zo2, w.idx, 0, 0, j, 1, &rms, u, t);
    int nvec = n_al >= 4 ? (n_al / 4) * 4 : 0;
    for (int i = 1 + ln; i <= n_al; i += 32) {
        float xx = rotx(u, t, 0, w.xo1[i], w.yo1[i], w.zo1[i]);
        float yy = rotx(u, t, 1, w.xo1[i], w.yo1[i], w.zo1[i]);
        float zz = rotx(u, t, 2, w.xo1[i], w.yo1[i], w.zo1[i]);
        if (i <= nvec) {
            w.dis2[i] = dist2f(xx, yy, zz, w.xo2[i], w.yo2[i], w.zo2[i]);
        } else {
            float dx = xx - w.xo2[i], dy = yy - w.yo2[i], dz = zz - w.zo2[i];
            w.dis2[i] = (dy * dy + dz * dz) + dx * dx;
        }
    }
    __syncwarp();
    float G3 = gl_sum4_w(w, n_al, rc);
    if (G2 > GL) GL = G2;
    if (G3 > GL) GL = G3;
    PE(p6, 6);
    return GL;
}

/* ------------------------------------------------------------------------ */
/* scores and initial alignments                                              */
/* ------------------------------------------------------------------------ */
static __device__ __forceinline__ void set_score(WS &w, const double u[3][3], const double t[3], float d02)
{
    for (int r = 0; r < 3; r++) {
        w.sc_t[r] = t[r];
        for (int c = 0; c < 3; c++) w.sc_u[r][c] = u[r][c];
    }
    w.sc_rc = 1.0f / d02;
    w.sc_mode = 0;
}

/* aligned pairs of invmap -> tx1.. / tx2.. (1-based); returns count */
static __device__ int gather_aligned(WS &w, const int *map)
{
    const int ln = lane_id();
    int n_al = 0;
    for (int base = 1; base <= w.n2; base += 32) {
        int j = base + ln;
        int i = j <= w.n2 ? map[j] : -1;
        bool f = i > 0;
        unsigned m = __ballot_sync(FULL, f);
        if (f) {
            int k = n_al + 1 + __popc(m & lanemask_lt());
            w.tx1[k] = w.x1[i]; w.ty1[k] = w.y1[i]; w.tz1[k] = w.z1[i];
            w.tx2[k] = w.x2[j]; w.ty2[k] = w.y2[j]; w.tz2[k] = w.z2[j];
        }
        n_al += __popc(m);
    }
    __syncwarp();
    return n_al;
}

static __device__ void get_score_w(WS &w)
{
    int n_al = gather_aligned(w, w.invmap);
    float TM = tm_engine_w(w, 0, w.d0, n_al, w.tx1, w.ty1, w.tz1, n_al, w.tx2, w.ty2, w.tz2, 1, 40);
    w.TM = TM * (float)n_al / w.anseq;
    set_score(w, w.u, w.t, w.d0 * w.d0);
}

static __device__ void get_score1_w(WS &w)
{
    int n_al = gather_aligned(w, w.invmap);
    double u[3][3], t[3], rms;
    u3b_w(w.tx1, w.ty1, w.tz1, w.tx2, w.ty2, w.tz2, nullptr, 1, 1, n_al, 1, &rms, u, t);
    float d01 = w.d0 + 1.5f;
    if (d01 < w.d0_min) d01 = w.d0_min;
    set_score(w, u, t, d01 * d01);
}

static __device__ __forceinline__ void keep_invmap_i(WS &w) { wcopy(w.invmap_i, w.invmap, 1, w.n2); }

static __device__ void get_initial1_w(WS &w, int fast)
{
    const int ln = lane_id();
    float aL = (float)(w.n1 < w.n2 ? w.n1 : w.n2);
    int idel = (int)(aL / 2.0f);
    if (idel <= 5) idel = 5;
    int n1 = -w.n2 + idel, n2 = w.n1 - idel;
    float GL_max = 0.0f;
    int best_t = -1, best_shift = 0, task = -1;
    int stepk = fast ? 5 : 1;
    for (int ishift = n1; ishift <= n2; ishift += stepk) {
        task++;
        if (task % w.nw != w.wid) continue;
        int lo = 1 > 1 - ishift ? 1 : 1 - ishift;
        int hi = w.n2 < w.n1 - ishift ? w.n2 : w.n1 - ishift;
        int L = hi >= lo ? hi - lo + 1 : 0;
        if (L >= idel) {
            for (int j = 1 + ln; j <= w.n2; j += 32) {
                int i = j + ishift;
                w.invmap[j] = (i >= 1 && i <= w.n1) ? i : -1;
            }
            __syncwarp();
            float GL = get_GL_w(w);
            if (GL > GL_max) { GL_max = GL; best_t = task; best_shift = ishift; }
        }
    }
    double gs;
    int ishift;
    if (merge_first_max(w, GL_max, best_t, 0, best_shift, &gs, &ishift) >= 0) {
        for (int j = 1 + ln; j <= w.n2; j += 32) {
            int i = j + ishift;
            w.invmap_i[j] = (i >= 1 && i <= w.n1) ? i : -1;
        }
        __syncwarp();
    }
}

static __device__ __forceinline__ float diszy(const float *x, const float *y, const float *z, int i1, int i2)
{
    float dx = x[i1] - x[i2], dy = y[i1] - y[i2], dz = z[i1] - z[i2];
    return sqrtf((dx * dx + dy * dy) + dz * dz);
}

static __device__ int make_sec(float d13, float d14, float d15, float d24, float d25, float d35)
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

static __device__ void assign_sec_w(const float *x, const float *y, const float *z, int n, int *sec)
{
    for (int i = 1 + lane_id(); i <= n; i += 32) {
        int s = 1;
        if (i - 2 >= 1 && i + 2 <= n) {
            float d13 = diszy(x, y, z, i - 2, i), d14 = diszy(x, y, z, i - 2, i + 1);
            float d15 = diszy(x, y, z, i - 2, i + 2), d24 = diszy(x, y, z, i - 1, i + 1);
            float d25 = diszy(x, y, z, i - 1, i + 2), d35 = diszy(x, y, z, i, i + 2);
            s = make_sec(d13, d14, d15, d24, d25, d35);
        }
        sec[i] = s;
    }
    __syncwarp();
}

static __device__ void get_initial2_w(WS &w)
{
    assign_sec_w(w.x1, w.y1, w.z1, w.n1, w.isec);
    assign_sec_w(w.x2, w.y2, w.z2, w.n2, w.jsec);
    w.sc_mode = 1;
    w.gap_open = -1.0f;
    dp_w(w, true);
    keep_invmap_i(w);
}

static __device__ void get_initial3_w(WS &w)
{
    wcopy(w.invmap, w.invmap0, 1, w.n2);
    get_score1_w(w);
    w.sc_mode = 2;
    w.gap_open = -1.0f;
    dp_w(w, true);
    keep_invmap_i(w);
}

/* longest run of continuous residues (reference fragment search) */
static __device__ void longest_fragment(WS &w, const float *x, const float *y, const float *z, const int *mm,
                                        int nseq0, float r_min, int *best_start_out, int *Lfr_out)
{
    const int ln = lane_id();
    const float dcu0 = 4.25f;
    float dcu = dcu0;
    for (;;) {
        for (int i = 2 + ln; i <= nseq0; i += 32) {
            float dis = diszy(x, y, z, i - 1, i);
            int contin = 0;
            if (dcu > dcu0) {
                if (dis < dcu) contin = 1;
            } else if (mm[i] == mm[i - 1] + 1) {
                if (dis < dcu) contin = 1;
            }
            w.idx[i] = contin;
        }
        __syncwarp();
        int cur_start = 1, cur_len = 1, best_start = 1, Lfr_max = 0;
        for (int i = 2; i <= nseq0; i++) {
            if (w.idx[i]) cur_len++;
            else {
                if (Lfr_max < cur_len) { Lfr_max = cur_len; best_start = cur_start; }
                cur_start = i; cur_len = 1;
            }
        }
        if (Lfr_max < cur_len) { Lfr_max = cur_len; best_start = cur_start; }
        __syncwarp();
        if ((float)Lfr_max < r_min) { dcu = dcu + 0.01f; continue; }
        *best_start_out = best_start;
        *Lfr_out = Lfr_max;
        return;
    }
}

/* invmap of one fragment-search shift; k = 1: chain-1 fragment, 2: chain-2 */
static __device__ __forceinline__ void frag_invmap(WS &w, int *map, int k, int base, int nseq_, int ishift)
{
    const int ln = lane_id();
    if (k == 1) {
        for (int j = 1 + ln; j <= w.n2; j += 32) {
            int i = j + ishift;
            map[j] = (i >= 1 && i <= nseq_) ? base + i : -1;
        }
    } else {
        for (int jj = 1 + ln; jj <= w.n2; jj += 32) {
            int jf = jj - base;
            int i = jf + ishift;
            map[jj] = (jf >= 1 && jf <= nseq_ && i >= 1 && i <= w.n1) ? i : -1;
        }
    }
    __syncwarp();
}

static __device__ void get_initial4_w(WS &w, int fast)
{
    const float fra_min = fast ? 8.0f : 4.0f;
    const float fra_min1 = fra_min - 1.0f;
    float GL_max = 0.0f;
    int best_t = -1, best_code = 0, task = -1;
    int kbase[3], knseq[3];
    for (int k = 2; k >= 1; k--) {
        const float *x = (k == 1) ? w.x1 : w.x2;
        const float *y = (k == 1) ? w.y1 : w.y2;
        const float *z = (k == 1) ? w.z1 : w.z2;
        const int *mm = (k == 1) ? w.mm1 : w.mm2;
        int nseq0 = (k == 1) ? w.n1 : w.n2;
        float r_min = (float)nseq0 / 3.0f;
        if (r_min > fra_min) r_min = fra_min;
        int best_start, L_fr;
        longest_fragment(w, x, y, z, mm, nseq0, r_min, &best_start, &L_fr);
        /* ifr(i) = base + i */
        int base = best_start - 1;
        if (L_fr == nseq0) {
            int n1 = (int)((float)nseq0 * 0.1f);
            int n2 = (int)((float)nseq0 * 0.89f);
            base = base + n1;
            L_fr = n2 >= n1 ? n2 - n1 + 1 : 0;
        }
        int nseq_ = L_fr;
        kbase[k] = base; knseq[k] = nseq_;
        int other = (k == 1) ? w.n2 : w.n1;
        float aL = (float)(nseq_ < other ? nseq_ : other);
        int idel = (int)(aL / 2.5f);
        if ((float)idel <= fra_min1) idel = (int)fra_min1;
        int n1 = (k == 1) ? -w.n2 + idel : -nseq_ + idel;
        int n2 = (k == 1) ? nseq_ - idel : w.n1 - idel;
        int stepk = fast ? 3 : 1;
        for (int ishift = n1; ishift <= n2; ishift += stepk) {
            task++;
            if (task % w.nw != w.wid) continue;
            int lo = 1 > 1 - ishift ? 1 : 1 - ishift;
            int hi = (k == 1) ? (w.n2 < nseq_ - ishift ? w.n2 : nseq_ - ishift)
                              : (nseq_ < w.n1 - ishift ? nseq_ : w.n1 - ishift);
            int L = hi >= lo ? hi - lo + 1 : 0;
            if (L >= idel) {
                frag_invmap(w, w.invmap, k, base, nseq_, ishift);
                float GL = get_GL_w(w);
                if (GL > GL_max) { GL_max = GL; best_t = task; best_code = ishift * 4 + k; }
            }
        }
    }
    double gs;
    int code;
    if (merge_first_max(w, GL_max, best_t, 0, best_code, &gs, &code) >= 0) {
        int k = code & 3;
        int ishift = (code - k) / 4;
        frag_invmap(w, w.invmap_i, k, kbase[k], knseq[k], ishift);
    }
}

static __device__ void get_initial5_w(WS &w, int fast)
{
    int n1s = w.n1, n2s = w.n2;
    float d01 = w.d0 + 1.5f;
    if (d01 < w.d0_min) d01 = w.d0_min;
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
    int best_t = -1, task = -1;
    for (int i_frag = 0; i_frag < 2; i_frag++) {
        int nf = n_frag[i_frag];
        int m1 = n1s - nf + 1, m2 = n2s - nf + 1;
        for (int ii = 1; ii <= m1; ii += n_jump1) {
            for (int jj = 1; jj <= m2; jj += n_jump2) {
                task++;
                if (task % w.nw != w.wid) continue;
                double u[3][3], t[3], rms;
                u3b_w(w.x1, w.y1, w.z1, w.x2, w.y2, w.z2, nullptr, ii, jj, nf, 1, &rms, u, t);
                set_score(w, u, t, d02);
                dp_w(w, false);
                float GL = get_GL_w(w);
                if (GL > GLmaxA) {
                    GLmaxA = GL;
                    best_t = task;
                    wcopy(w.invbest, w.invmap, 1, w.n2);
                }
            }
        }
    }
    double gs;
    int dummy;
    int win = merge_first_max(w, GLmaxA, best_t, 0, 0, &gs, &dummy);
    if (win >= 0) wcopy(w.invmap_i, (const int *)peer(w, w.invbest, win), 1, w.n2);
    block_sync(w);
}

static __device__ __forceinline__ void take_if_better(WS &w)
{
    if (w.TM > w.TMmax) {
        w.TMmax = w.TM;
        wcopy(w.invmap0, w.invmap, 1, w.n2);
    }
}

static __device__ void dp_iterate_w(WS &w, int g_first, int n_iter, int check_conv, float *TM_old)
{
    for (int ig = g_first; ig <= 2; ig++) {
        w.gap_open = (ig == 1) ? -0.6f : 0.0f;
        for (int id = 1; id <= n_iter; id++) {
            dp_w(w, true);
            get_score_w(w);
            take_if_better(w);
            if (check_conv) {
                if (id > 1) {
                    float diff = fabsf(w.TM - *TM_old);
                    if (diff < 0.000001f) break;
                }
                *TM_old = w.TM;
            }
        }
    }
}

static __device__ void tm_align_search_w(WS &w, const Opts &o)
{
    w.TMmax = 0.0f;
    float ddcc = 0.4f;
    if (w.anseq <= 40.0f) ddcc = 0.1f;
    float TM_old = 0.0f;
    int it_long = o.fast ? 2 : 30;

    PB(q8);
    get_initial1_w(w, o.fast);
    wcopy(w.invmap, w.invmap_i, 1, w.n2);
    get_score_w(w);
    take_if_better(w);
    PE(q8, 8); PB(q9);
    dp_iterate_w(w, 1, it_long, 1, &TM_old);
    PE(q9, 9); PB(q10);

    get_initial2_w(w);
    wcopy(w.invmap, w.invmap_i, 1, w.n2);
    get_score_w(w);
    take_if_better(w);
    if (!(w.TM <= w.TMmax * 0.2f)) dp_iterate_w(w, 1, it_long, 1, &TM_old);
    PE(q10, 10); PB(q11);

    get_initial5_w(w, o.fast);
    wcopy(w.invmap, w.invmap_i, 1, w.n2);
    get_score_w(w);
    take_if_better(w);
    PE(q11, 11); PB(q12);
    if (!(w.TM <= w.TMmax * ddcc)) dp_iterate_w(w, 1, 2, 1, &TM_old);

    get_initial3_w(w);
    wcopy(w.invmap, w.invmap_i, 1, w.n2);
    get_score_w(w);
    take_if_better(w);
    if (!(w.TM <= w.TMmax * ddcc)) dp_iterate_w(w, 1, it_long, 1, &TM_old);
    PE(q12, 12); PB(q13);

    get_initial4_w(w, o.fast);
    wcopy(w.invmap, w.invmap_i, 1, w.n2);
    get_score_w(w);
    take_if_better(w);
    PE(q13, 13); PB(q14);
    if (!(w.TM <= w.TMmax * ddcc)) dp_iterate_w(w, 2, 2, 0, &TM_old);
    PE(q14, 14);
}

/* ------------------------------------------------------------------------ */
/* full pair                                                                  */
/* ------------------------------------------------------------------------ */
static __device__ void align_pair(WS &w, const float *P, const Opts &o, tmfc_res *res,
                                  int *m1o, int *m2o, float *dpair)
{
    int *m1 = w.m1s, *m2 = w.m2s;
    const int ln = lane_id();
    for (int i = 1 + ln; i <= w.n2; i += 32) { w.invmap0[i] = 0; w.invmap_i[i] = 0; }
    __syncwarp();
    w.d0 = P[P_D0]; w.d0_min = P[P_D0MIN]; w.d00 = P[P_D00];
    w.d002 = P[P_D002]; w.d8 = P[P_D8]; w.anseq = P[P_ANSEQ];

    tm_align_search_w(w, o);

    /* aligned pairs of the best alignment */
    float *xt1 = w.tx1, *yt1 = w.ty1, *zt1 = w.tz1;
    float *xt2 = w.tx2, *yt2 = w.ty2, *zt2 = w.tz2;
    int n_al = 0;
    for (int base = 1; base <= w.n2; base += 32) {
        int j = base + ln;
        int i = j <= w.n2 ? w.invmap0[j] : -1;
        bool f = i > 0;
        unsigned m = __ballot_sync(FULL, f);
        if (f) {
            int k = n_al + 1 + __popc(m & lanemask_lt());
            xt1[k] = w.x1[i]; yt1[k] = w.y1[i]; zt1[k] = w.z1[i];
            xt2[k] = w.x2[j]; yt2[k] = w.y2[j]; zt2[k] = w.z2[j];
            m1[k] = i; m2[k] = j;
        }
        n_al += __popc(m);
    }
    __syncwarp();
    (void)tm_engine_w(w, 1, w.d0, n_al, xt1, yt1, zt1, n_al, xt2, yt2, zt2, 1, 1);

    /* keep pairs with distance <= d8 (order preserving, in place) */
    int j = 0;
    for (int base = 1; base <= n_al; base += 32) {
        int i = base + ln;
        bool v = i <= n_al;
        float a1 = 0, b1 = 0, c1 = 0, a2 = 0, b2 = 0, c2 = 0;
        int q1 = 0, q2 = 0;
        bool keep = false;
        if (v) {
            a1 = xt1[i]; b1 = yt1[i]; c1 = zt1[i];
            a2 = xt2[i]; b2 = yt2[i]; c2 = zt2[i];
            q1 = m1[i]; q2 = m2[i];
            float dx = a1 - a2, dy = b1 - b2, dz = c1 - c2;
            float dis = sqrtf((dx * dx + dy * dy) + dz * dz);
            keep = dis <= w.d8;
        }
        unsigned m = __ballot_sync(FULL, keep);
        __syncwarp();
        if (keep) {
            int k = j + 1 + __popc(m & lanemask_lt());
            xt1[k] = a1; yt1[k] = b1; zt1[k] = c1;
            xt2[k] = a2; yt2[k] = b2; zt2[k] = c2;
            m1[k] = q1; m2[k] = q2;
        }
        j += __popc(m);
        __syncwarp();
    }
    int n8_al = j;
    double u[3][3], t[3], rms;
    u3b_w(xt1, yt1, zt1, xt2, yt2, zt2, nullptr, 1, 1, n8_al, 0, &rms, u, t);
    float rmsd = (float)sqrt(rms / (double)n8_al);

    w.d0_min = 0.5f;
    float tm1, tm2, tm_ave = 0.0f, tm_fix = 0.0f, tm_d0 = 0.0f;
    float anseq = (float)w.n1;
    float d0 = P[P_D0_1];
    float TM8 = tm_engine_w(w, 2, d0, n8_al, xt1, yt1, zt1, n8_al, xt2, yt2, zt2, 0, 1);
    tm1 = TM8 * (float)n8_al / anseq;
    anseq = (float)w.n2;
    d0 = P[P_D0_2];
    TM8 = tm_engine_w(w, 2, d0, n8_al, xt1, yt1, zt1, n8_al, xt2, yt2, zt2, 0, 1);
    tm2 = TM8 * (float)n8_al / anseq;
    if (o.ave) {
        anseq = P[P_AN_AVE];
        d0 = P[P_D0_AVE];
        TM8 = tm_engine_w(w, 2, d0, n8_al, xt1, yt1, zt1, n8_al, xt2, yt2, zt2, 0, 1);
        tm_ave = TM8 * (float)n8_al / anseq;
    }
    if (o.fix) {
        anseq = P[P_AN_FIX];
        d0 = P[P_D0_FIX];
        TM8 = tm_engine_w(w, 2, d0, n8_al, xt1, yt1, zt1, n8_al, xt2, yt2, zt2, 0, 1);
        tm_fix = TM8 * (float)n8_al / anseq;
    }
    if (o.dfix) {
        d0 = o.d0_fix;
        TM8 = tm_engine_w(w, 2, d0, n8_al, xt1, yt1, zt1, n8_al, xt2, yt2, zt2, 0, 1);
        tm_d0 = TM8 * (float)n8_al / (float)w.n2;
    }
    if (w.wid == 0) {
        for (int i = 1 + ln; i <= n8_al; i += 32) {
            float dx = xt1[i] - xt2[i], dy = yt1[i] - yt2[i], dz = zt1[i] - zt2[i];
            dpair[i] = sqrtf((dx * dx + dy * dy) + dz * dz);
            m1o[i] = m1[i];
            m2o[i] = m2[i];
        }
    }
    if (ln == 0 && w.wid == 0) {
        res->tm1 = tm1; res->tm2 = tm2; res->tm_ave = tm_ave; res->tm_fix = tm_fix; res->tm_d0 = tm_d0;
        res->rmsd = rmsd; res->d0_last = d0; res->anseq_last = anseq; res->n8_al = n8_al;
    }
    __syncwarp();
}

/* ------------------------------------------------------------------------ */
/* kernel                                                                     */
/* ------------------------------------------------------------------------ */
struct KArgs {
    const float *x, *y, *z;
    const int *resi;
    const long long *soff;   /* structure s, residue i (1-based) at soff[s] + i - 1 */
    const int *slen;
    const int *pa, *pb;      /* pair -> structures */
    const int *order;        /* processing order */
    const float *params;     /* NPARAM per pair */
    const long long *ooff;   /* output offsets for m1/m2/dpair */
    int npairs;
    Opts o;
    tmfc_res *res;
    int *m1, *m2;
    float *dpair;
    char *arena;
    size_t warp_bytes;
    int cn, nbmax;           /* capacities */
    int *counter;
};

static __device__ __forceinline__ char *carve(char *&p, size_t bytes)
{
    char *r = p;
    p += (bytes + 127) & ~(size_t)127;
    return r;
}

#ifndef TMFC_MINB
#define TMFC_MINB 2
#endif
/* blockDim.x = 32 * nw: the nw warps of a block share one pair */
#ifndef TMFC_MAXNREG
#define TMFC_MAXNREG 168
#endif
__global__ void __maxnreg__(TMFC_MAXNREG) tmfc_kernel(KArgs a)
{
    __shared__ int sh_pair;
    const int ln = lane_id();
    const int nw = blockDim.x >> 5, wid = threadIdx.x >> 5;
    const long long gw = (long long)blockIdx.x * nw + wid;
    char *p = a.arena + (size_t)gw * a.warp_bytes;
    WS w;
    w.nw = nw; w.wid = wid; w.warp_bytes = a.warp_bytes;
    const size_t ci = (size_t)a.cn * sizeof(int), cf = (size_t)a.cn * sizeof(float);
    w.invmap = (int *)carve(p, ci); w.invmap0 = (int *)carve(p, ci); w.invmap_i = (int *)carve(p, ci);
    w.isec = (int *)carve(p, ci); w.jsec = (int *)carve(p, ci); w.ibufA = (int *)carve(p, ci);
    w.ibufB = (int *)carve(p, ci); w.k_ali0 = (int *)carve(p, ci); w.idx = (int *)carve(p, ci);
    w.invbest = (int *)carve(p, ci); w.m1s = (int *)carve(p, ci); w.m2s = (int *)carve(p, ci);
    w.xa = (float *)carve(p, cf); w.ya = (float *)carve(p, cf); w.za = (float *)carve(p, cf);
    w.xb = (float *)carve(p, cf); w.yb = (float *)carve(p, cf); w.zb = (float *)carve(p, cf);
    w.xt = (float *)carve(p, cf); w.yt = (float *)carve(p, cf); w.zt = (float *)carve(p, cf);
    w.xo1 = (float *)carve(p, cf); w.yo1 = (float *)carve(p, cf); w.zo1 = (float *)carve(p, cf);
    w.xo2 = (float *)carve(p, cf); w.yo2 = (float *)carve(p, cf); w.zo2 = (float *)carve(p, cf);
    w.dis2 = (float *)carve(p, cf);
    w.tx1 = (float *)carve(p, cf); w.ty1 = (float *)carve(p, cf); w.tz1 = (float *)carve(p, cf);
    w.tx2 = (float *)carve(p, cf); w.ty2 = (float *)carve(p, cf); w.tz2 = (float *)carve(p, cf);
    w.rxr = (float *)carve(p, cf); w.ryr = (float *)carve(p, cf); w.rzr = (float *)carve(p, cf);
    w.bv = (float *)carve(p, cf);
    w.bd = (uint8_t *)carve(p, (size_t)a.cn);
    w.bits = (uint2 *)carve(p, (size_t)a.nbmax * (size_t)(a.cn + 32) * sizeof(uint2));
    w.memo = (MemoEnt *)carve(p, sizeof(MemoEnt) * MEMO_CAP);
    w.memo_gen = 0;
    for (;;) {
        __syncthreads();
        if (threadIdx.x == 0) sh_pair = atomicAdd(a.counter, 1);
        __syncthreads();
        int k = sh_pair;
        if (k >= a.npairs) break;
        int pr = a.order[k];
        int sa = a.pa[pr], sb = a.pb[pr];
        long long oa = a.soff[sa] - 1, ob = a.soff[sb] - 1;
        w.n1 = a.slen[sa]; w.n2 = a.slen[sb];
        w.x1 = a.x + oa; w.y1 = a.y + oa; w.z1 = a.z + oa; w.mm1 = a.resi + oa;
        w.x2 = a.x + ob; w.y2 = a.y + ob; w.z2 = a.z + ob; w.mm2 = a.resi + ob;
        long long oo = a.ooff[pr];
        PB(p7);
        align_pair(w, a.params + (size_t)pr * NPARAM, a.o, a.res + pr, a.m1 + oo, a.m2 + oo, a.dpair + oo);
        PE(p7, 7);
    }
    (void)ln;
}

/* ------------------------------------------------------------------------ */
/* host API                                                                   */
/* ------------------------------------------------------------------------ */
static void set_err(char *err, int len, const char *what, cudaError_t e)
{
    if (err && len > 0) snprintf(err, (size_t)len, "%s: %s", what, cudaGetErrorString(e));
}

extern "C" __attribute__((visibility("default"))) int tmfc_probe(char *desc, int len)
{
    int n = 0;
    cudaError_t e = cudaGetDeviceCount(&n);
    if (e != cudaSuccess) { set_err(desc, len, "cudaGetDeviceCount", e); return -1; }
    if (n <= 0) { if (desc && len > 0) snprintf(desc, (size_t)len, "no CUDA device"); return -1; }
    cudaDeviceProp pr;
    e = cudaGetDeviceProperties(&pr, 0);
    if (e != cudaSuccess) { set_err(desc, len, "cudaGetDeviceProperties", e); return -1; }
    /* make sure a kernel image for this device exists */
    cudaFuncAttributes fa;
    e = cudaFuncGetAttributes(&fa, tmfc_kernel);
    if (e != cudaSuccess) { set_err(desc, len, "kernel image", e); return -1; }
    int rt = 0, drv = 0;
    cudaRuntimeGetVersion(&rt);
    cudaDriverGetVersion(&drv);
    if (desc && len > 0)
        snprintf(desc, (size_t)len, "%s (sm_%d%d, %d SMs, %.1f GiB), %d device(s), runtime %d.%d, driver %d.%d",
                 pr.name, pr.major, pr.minor, pr.multiProcessorCount,
                 (double)pr.totalGlobalMem / (1024.0 * 1024.0 * 1024.0), n, rt / 1000, (rt % 1000) / 10,
                 drv / 1000, (drv % 1000) / 10);
    return 0;
}

#define CK(call)                                                   \
    do {                                                           \
        cudaError_t e_ = (call);                                   \
        if (e_ != cudaSuccess) { set_err(err, errlen, #call, e_); goto fail; } \
    } while (0)

extern "C" __attribute__((visibility("default"))) int tmfc_align(const tmfc_batch *b, tmfc_res *res, int *m1, int *m2, float *dpair,
                          char *err, int errlen)
{
    int rc = -1;
    float *dx = 0, *dy = 0, *dz = 0, *dparams = 0, *ddp = 0;
    int *dresi = 0, *dslen = 0, *dpa = 0, *dpb = 0, *dorder = 0, *dm1 = 0, *dm2 = 0, *dcounter = 0;
    long long *dsoff = 0, *dooff = 0;
    tmfc_res *dres = 0;
    char *darena = 0;
    const int ns = b->nstruct, np = b->npairs;
    if (np <= 0) return 0;
    long long ntot = b->soff[ns - 1] + b->slen[ns - 1];
    long long nout = b->ooff[np - 1] + b->ocap[np - 1];
    int maxn = 0;
    for (int k = 0; k < np; k++) {
        int n1 = b->slen[b->pa[k]], n2 = b->slen[b->pb[k]];
        if (n1 > maxn) maxn = n1;
        if (n2 > maxn) maxn = n2;
    }
    std::vector<int> order(np);
    for (int k = 0; k < np; k++) order[k] = k;
    std::stable_sort(order.begin(), order.end(), [&](int p, int q) {
        long long cp = (long long)b->slen[b->pa[p]] * b->slen[b->pb[p]];
        long long cq = (long long)b->slen[b->pa[q]] * b->slen[b->pb[q]];
        return cp > cq;
    });

    int dev = 0;
    cudaDeviceProp pr;
    cudaStream_t st[2] = {0, 0};
    CK(cudaGetDevice(&dev));
    CK(cudaGetDeviceProperties(&pr, dev));
    {
        int cn = maxn + 64;
        int nbmax = (maxn + 31) / 32;
        size_t ci = ((size_t)cn * 4 + 127) & ~(size_t)127;
        size_t warp_bytes = 12 * ci + 26 * ci + (((size_t)cn + 127) & ~(size_t)127) +
                            ((sizeof(MemoEnt) * MEMO_CAP + 127) & ~(size_t)127) +
                            (((size_t)nbmax * (cn + 32) * 8 + 127) & ~(size_t)127);
        size_t freeb = 0, totb = 0;
        CK(cudaMemGetInfo(&freeb, &totb));
        int occ1 = 0, occ8 = 0;
        CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ1, tmfc_kernel, 32, 0));
        CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ8, tmfc_kernel, 256, 0));
        long long wcap = (long long)pr.multiProcessorCount * (occ1 > 0 ? occ1 : 1);
        long long need_in = (long long)(ntot + 1) * 16 + (long long)np * (16 + 4 * NPARAM + 8 + sizeof(tmfc_res)) +
                            nout * 12 + 1024;
        long long budget = (long long)(freeb * 0.85) - need_in - (256ll << 20);
        long long maxw = budget > 0 ? budget / (long long)warp_bytes : 0;
        if (wcap > maxw) wcap = maxw;
        if (wcap < 8) {
            if (err && errlen > 0) snprintf(err, (size_t)errlen, "not enough device memory for length %d", maxn);
            goto fail;
        }
        /* The most expensive pairs (cost ~ n1*n2) get a block of 8 warps so the
         * slowest pair does not set the wall time; the rest run one warp each. */
        int nh = 0;
        if ((long long)np * 8 <= wcap) {
            nh = np;
        } else {
            double tot = 0.0;
            for (int k = 0; k < np; k++) tot += (double)b->slen[b->pa[k]] * b->slen[b->pb[k]];
            double makespan = tot / (double)wcap;
            long long hcap = wcap / 16;
            while (nh < np && nh < hcap) {
                int q = order[nh];
                double c = (double)b->slen[b->pa[q]] * b->slen[b->pb[q]];
                if (c * 4.0 < makespan) break;
                nh++;
            }
        }
        int nl = np - nh;
        long long gh = 0, gl = 0;
        if (nh > 0) {
            gh = (long long)pr.multiProcessorCount * (occ8 > 0 ? occ8 : 1);
            if (nl > 0 && gh * 8 > wcap / 2) gh = wcap / 16;
            if (gh * 8 > wcap) gh = wcap / 8;
            if (gh > nh) gh = nh;
            if (gh < 1) gh = 1;
        }
        int nwl = 1;
        if (nl > 0) {
            long long avail = wcap - gh * 8;
            if (avail < 1) avail = 1;
            while (nwl < 8 && (long long)nl * nwl * 2 <= avail) nwl *= 2;
            gl = avail / nwl;
            if (gl > nl) gl = nl;
            if (gl < 1) gl = 1;
        }
        long long nwarps = gh * 8 + gl * nwl;
        CK(cudaMalloc(&dx, (ntot + 1) * sizeof(float)));
        CK(cudaMalloc(&dy, (ntot + 1) * sizeof(float)));
        CK(cudaMalloc(&dz, (ntot + 1) * sizeof(float)));
        CK(cudaMalloc(&dresi, (ntot + 1) * sizeof(int)));
        CK(cudaMalloc(&dsoff, ns * sizeof(long long)));
        CK(cudaMalloc(&dslen, ns * sizeof(int)));
        CK(cudaMalloc(&dpa, np * sizeof(int)));
        CK(cudaMalloc(&dpb, np * sizeof(int)));
        CK(cudaMalloc(&dorder, np * sizeof(int)));
        CK(cudaMalloc(&dparams, (size_t)np * NPARAM * sizeof(float)));
        CK(cudaMalloc(&dooff, np * sizeof(long long)));
        CK(cudaMalloc(&dres, np * sizeof(tmfc_res)));
        CK(cudaMalloc(&dm1, nout * sizeof(int)));
        CK(cudaMalloc(&dm2, nout * sizeof(int)));
        CK(cudaMalloc(&ddp, nout * sizeof(float)));
        CK(cudaMalloc(&dcounter, 2 * sizeof(int)));
        CK(cudaMalloc(&darena, (size_t)nwarps * warp_bytes));
        CK(cudaMemset(darena, 0, (size_t)nwarps * warp_bytes));
        CK(cudaMemcpy(dx, b->x, ntot * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dy, b->y, ntot * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dz, b->z, ntot * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dresi, b->resi, ntot * sizeof(int), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dsoff, b->soff, ns * sizeof(long long), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dslen, b->slen, ns * sizeof(int), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dpa, b->pa, np * sizeof(int), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dpb, b->pb, np * sizeof(int), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dorder, order.data(), np * sizeof(int), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dparams, b->params, (size_t)np * NPARAM * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dooff, b->ooff, np * sizeof(long long), cudaMemcpyHostToDevice));
        CK(cudaMemset(dcounter, 0, 2 * sizeof(int)));
        CK(cudaMemset(dres, 0, np * sizeof(tmfc_res)));
        CK(cudaStreamCreateWithFlags(&st[0], cudaStreamNonBlocking));
        CK(cudaStreamCreateWithFlags(&st[1], cudaStreamNonBlocking));

        KArgs ka;
        ka.x = dx; ka.y = dy; ka.z = dz; ka.resi = dresi; ka.soff = dsoff; ka.slen = dslen;
        ka.pa = dpa; ka.pb = dpb; ka.params = dparams; ka.ooff = dooff;
        ka.o.fast = b->fast; ka.o.ave = b->ave; ka.o.fix = b->fix; ka.o.dfix = b->dfix; ka.o.d0_fix = b->d0_fix;
        ka.res = dres; ka.m1 = dm1; ka.m2 = dm2; ka.dpair = ddp;
        ka.warp_bytes = warp_bytes; ka.cn = cn; ka.nbmax = nbmax;
        auto tk0 = std::chrono::steady_clock::now();
        if (nh > 0) {
            KArgs kh = ka;
            kh.order = dorder; kh.npairs = nh; kh.arena = darena; kh.counter = dcounter;
            tmfc_kernel<<<(unsigned)gh, 256, 0, st[0]>>>(kh);
            CK(cudaGetLastError());
        }
        if (nl > 0) {
            KArgs kl = ka;
            kl.order = dorder + nh; kl.npairs = nl; kl.arena = darena + (size_t)gh * 8 * warp_bytes;
            kl.counter = dcounter + 1;
            tmfc_kernel<<<(unsigned)gl, 32 * nwl, 0, st[1]>>>(kl);
            CK(cudaGetLastError());
        }
        if (getenv("TMALIGN_FAST_GPU_VERBOSE")) {
            /* Every device buffer is allocated above, before any kernel runs,
             * so this is the peak device allocation of the whole call. */
            double dev_mib = ((double)(ntot + 1) * (3 * sizeof(float) + sizeof(int)) +
                              (double)ns * (sizeof(long long) + sizeof(int)) +
                              (double)np * (3 * sizeof(int) + NPARAM * sizeof(float) + sizeof(long long) + sizeof(tmfc_res)) +
                              (double)nout * (2 * sizeof(int) + sizeof(float)) + 2 * sizeof(int) +
                              (double)nwarps * warp_bytes) / 1048576.0;
            fprintf(stderr, "tmfc: %d pairs, maxn %d, heavy %d pairs on %lld x 8 warps, light %d pairs on %lld x %d warps, %.1f MiB/warp, device buffers %.1f MiB on %s\n",
                    np, maxn, nh, gh, nl, gl, nwl, warp_bytes / 1048576.0, dev_mib, pr.name);
        }
        CK(cudaDeviceSynchronize());
        if (getenv("TMALIGN_FAST_GPU_VERBOSE"))
            fprintf(stderr, "tmfc: kernels %.3f s\n",
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - tk0).count());
#ifdef TMFC_PROF
        {
            unsigned long long pv[16];
            cudaMemcpyFromSymbol(pv, tmfc_prof, sizeof(pv));
            const char *nm[16] = {"u3b_sums", "u3b_finish", "score_fun", "rotate", "dp_fill", "traceback", "get_GL(incl u3b)", "pair_total",
                                  "S:init1+score", "S:iter1", "S:init2+iter", "S:init5+score", "S:iter5+init3+iter", "S:init4+score", "S:iter4", "max_pair"};
            for (int q = 0; q < 16; q++) fprintf(stderr, "prof %-18s %8.3f Gcyc %6.1f%%\n", nm[q], pv[q] * 1e-9, 100.0 * pv[q] / (double)(pv[7] ? pv[7] : 1));
        }
#endif
        CK(cudaMemcpy(res, dres, np * sizeof(tmfc_res), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(m1, dm1, nout * sizeof(int), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(m2, dm2, nout * sizeof(int), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(dpair, ddp, nout * sizeof(float), cudaMemcpyDeviceToHost));
    }
    rc = 0;
fail:
    cudaFree(dx); cudaFree(dy); cudaFree(dz); cudaFree(dresi); cudaFree(dsoff); cudaFree(dslen);
    cudaFree(dpa); cudaFree(dpb); cudaFree(dorder); cudaFree(dparams); cudaFree(dooff); cudaFree(dres);
    cudaFree(dm1); cudaFree(dm2); cudaFree(ddp); cudaFree(dcounter); cudaFree(darena);
    if (st[0]) cudaStreamDestroy(st[0]);
    if (st[1]) cudaStreamDestroy(st[1]);
    return rc;
}
