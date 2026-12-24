/* Optional CUDA 13 / CUDA 12 GPU backend for usalign-fast.
 * One warp (32 lanes) aligns one structure pair completely on the device
 * (secondary structure, all 5 initializations, iterative Kabsch + 32-wide
 * skewed-wavefront NW DP, and exact final TM-score/RMSD), with zero host
 * round trips.
 *
 * Strict IEEE-754 arithmetic (--fmad=false -prec-div=true -prec-sqrt=true
 * -ftz=false) + shared pure-IEEE Kabsch (csrc/usa_u3b.h) + deterministic
 * sequential reductions ensure 100% BIT-EXACT parity with the CPU backend
 * across scalar, AVX2, AVX-512, CUDA 12, CUDA 13, and all SM architectures. */
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <algorithm>
#include <vector>

#define USA_DEV static __device__ __forceinline__
#define USA_SQRT sqrt
#define USA_FABS fabs
#include "../csrc/usa_u3b.h"
#include "usa_cuda.h"

#define FULL 0xffffffffu
#define USA_MEMO_BITS 11
#define USA_MEMO_CAP (1 << USA_MEMO_BITS)

enum {
    P_D0, P_D0MIN, P_D00, P_D002, P_D8, P_ANSEQ,
    P_D0_1, P_D0_2, P_AN_AVE, P_D0_AVE, P_AN_FIX, P_D0_FIX, NPARAM
};

struct MemoEnt {
    unsigned long long k1, k2;
    unsigned gen;
    int it;
};

struct OptsDev {
    int fast, ave, fix, dfix;
    float d0_fix;
};

struct WarpWS {
    int *invmap, *invmap0, *invmap_best, *invmap_tmp;
    int *sec1, *sec2, *i_ali, *k_ali;
    float *xa, *ya, *za, *xb, *yb, *zb, *xt, *yt, *zt;
    float *rxr, *ryr, *rzr, *bv;
    uint8_t *bd;
    uint2 *bits;
    MemoEnt *memo;
    unsigned memo_gen;
};

static __device__ __forceinline__ int lane_id() { return threadIdx.x & 31; }

static __device__ __forceinline__ unsigned lanemask_lt()
{
    unsigned r;
    asm("mov.u32 %0, %%lanemask_lt;" : "=r"(r));
    return r;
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

/* Exact sequential sum in lane order 0..31 so FP32 rounding matches CPU identically. */
static __device__ __forceinline__ float seq_add32(float acc, float term)
{
    float v[32];
#pragma unroll
    for (int q = 0; q < 32; q++) v[q] = __shfl_sync(FULL, term, q);
#pragma unroll
    for (int q = 0; q < 32; q++) acc = acc + v[q];
    return acc;
}

/* ------------------------------------------------------------------------ */
/* Warp-parallel Kabsch u3b (15 lanes accumulate 15 sums in exact order)    */
/* ------------------------------------------------------------------------ */
static __device__ __noinline__ void u3b_w(const float *ax, const float *ay, const float *az,
                             const float *bx, const float *by, const float *bz,
                             const int *idx, int offa, int offb, int n, int mode,
                             double *rms, double u[3][3], double t[3])
{
    const int ln = lane_id();
    const int qa = (ln < 3) ? ln : (ln < 6) ? 3 : (ln - 6) / 3;
    const int qb = (ln < 3) ? 3 : (ln < 6) ? (ln - 3) : (ln - 6) % 3;
    const float *pa = (qa == 0) ? ax : (qa == 1) ? ay : az;
    const float *pb = (qb == 0) ? bx : (qb == 1) ? by : bz;

    double acc = 0.0;
    if (ln < 15) {
        if (idx) {
            for (int m = 0; m < n; m++) {
                int i = idx[m];
                double a = (qa == 3) ? 1.0 : (double)pa[i];
                double b = (qb == 3) ? 1.0 : (double)pb[i];
                acc = acc + a * b;
            }
        } else {
            for (int m = 0; m < n; m++) {
                double a = (qa == 3) ? 1.0 : (double)pa[offa + m];
                double b = (qb == 3) ? 1.0 : (double)pb[offb + m];
                acc = acc + a * b;
            }
        }
    }

    usa_u3b_sums S;
    S.s1x = __shfl_sync(FULL, acc, 0);  S.s1y = __shfl_sync(FULL, acc, 1);  S.s1z = __shfl_sync(FULL, acc, 2);
    S.s2x = __shfl_sync(FULL, acc, 3);  S.s2y = __shfl_sync(FULL, acc, 4);  S.s2z = __shfl_sync(FULL, acc, 5);
    S.sxx = __shfl_sync(FULL, acc, 6);  S.sxy = __shfl_sync(FULL, acc, 7);  S.sxz = __shfl_sync(FULL, acc, 8);
    S.syx = __shfl_sync(FULL, acc, 9);  S.syy = __shfl_sync(FULL, acc, 10); S.syz = __shfl_sync(FULL, acc, 11);
    S.szx = __shfl_sync(FULL, acc, 12); S.szy = __shfl_sync(FULL, acc, 13); S.szz = __shfl_sync(FULL, acc, 14);

    double e0 = 0.0;
    if (n >= 1 && (mode == 0 || mode == 2)) {
        if (ln == 0) {
            double rn = 1.0 / (double)n;
            double xc0 = S.s1x * rn, xc1 = S.s1y * rn, xc2 = S.s1z * rn;
            double yc0 = S.s2x * rn, yc1 = S.s2y * rn, yc2 = S.s2z * rn;
            for (int m = 0; m < n; m++) {
                int ia = idx ? idx[m] : (offa + m);
                int ib = idx ? idx[m] : (offb + m);
                double qx = (double)ax[ia] - xc0, qy = (double)ay[ia] - xc1, qz = (double)az[ia] - xc2;
                double px = (double)bx[ib] - yc0, py = (double)by[ib] - yc1, pz = (double)bz[ib] - yc2;
                e0 = e0 + qz * qz; e0 = e0 + pz * pz;
                e0 = e0 + qx * qx; e0 = e0 + px * px;
                e0 = e0 + qy * qy; e0 = e0 + py * py;
            }
        }
        e0 = __shfl_sync(FULL, e0, 0);
    }

    double rms_l = 0.0;
    double ul[3][3], tl[3];
    if (ln == 0) {
        usa_u3b_finish(&S, n, mode, e0, &rms_l, ul, tl);
    }
    *rms = __shfl_sync(FULL, rms_l, 0);
#pragma unroll
    for (int r = 0; r < 3; r++) {
        t[r] = __shfl_sync(FULL, tl[r], 0);
#pragma unroll
        for (int c = 0; c < 3; c++) {
            u[r][c] = __shfl_sync(FULL, ul[r][c], 0);
        }
    }
}

/* ------------------------------------------------------------------------ */
/* Secondary structure assignment                                           */
/* ------------------------------------------------------------------------ */
static __device__ __forceinline__ float pdist_d(const float *x, const float *y, const float *z, int i, int j)
{
    return sqrtf(dist2f(x[i], y[i], z[i], x[j], y[j], z[j]));
}

static __device__ __noinline__ void make_sec_w(const float *x, const float *y, const float *z, int n, int is_rna, int *sec)
{
    const int ln = lane_id();
    for (int i = 1 + ln; i <= n; i += 32) sec[i] = 1;
    __syncwarp();
    if (n < 5) return;
    if (!is_rna) {
        for (int i = 3 + ln; i <= n - 2; i += 32) {
            float d13 = pdist_d(x, y, z, i - 2, i);
            float d14 = pdist_d(x, y, z, i - 2, i + 1);
            float d15 = pdist_d(x, y, z, i - 2, i + 2);
            float d24 = pdist_d(x, y, z, i - 1, i + 1);
            float d25 = pdist_d(x, y, z, i - 1, i + 2);
            float d35 = pdist_d(x, y, z, i, i + 2);
            float delta = 2.1f;
            int s = 1;
            if (fabsf(d15 - 6.37f) < delta && fabsf(d14 - 5.18f) < delta &&
                fabsf(d25 - 5.18f) < delta && fabsf(d13 - 5.45f) < delta &&
                fabsf(d24 - 5.45f) < delta && fabsf(d35 - 5.45f) < delta) {
                s = 2;
            } else {
                delta = 1.42f;
                if (fabsf(d15 - 13.0f) < delta && fabsf(d14 - 10.4f) < delta &&
                    fabsf(d25 - 10.4f) < delta && fabsf(d13 - 6.1f) < delta &&
                    fabsf(d24 - 6.1f) < delta && fabsf(d35 - 6.1f) < delta) {
                    s = 4;
                } else if (d15 < 8.0f) {
                    s = 3;
                }
            }
            sec[i] = s;
        }
        __syncwarp();
        if (ln == 0) {
            for (int i = 3; i <= n - 2; i++) {
                if (sec[i] == 2 || sec[i] == 4) {
                    if (sec[i - 1] != sec[i] && sec[i + 1] != sec[i]) sec[i] = 1;
                }
            }
        }
        __syncwarp();
    } else {
        for (int i = 3 + ln; i <= n - 2; i += 32) {
            float d13 = pdist_d(x, y, z, i - 2, i);
            float d24 = pdist_d(x, y, z, i - 1, i + 1);
            float d35 = pdist_d(x, y, z, i, i + 2);
            float d14 = pdist_d(x, y, z, i - 2, i + 1);
            float d25 = pdist_d(x, y, z, i - 1, i + 2);
            if (fabsf(d13 - 10.2f) < 2.2f && fabsf(d24 - 10.2f) < 2.2f &&
                fabsf(d35 - 10.2f) < 2.2f && fabsf(d14 - 14.2f) < 3.0f &&
                fabsf(d25 - 14.2f) < 3.0f) {
                sec[i] = 2;
            }
        }
        __syncwarp();
    }
}

/* ------------------------------------------------------------------------ */
/* Trajectory memoization (exact match to CPU usa_core.c)                   */
/* ------------------------------------------------------------------------ */
static __device__ __forceinline__ unsigned long long mix64_d(unsigned long long h)
{
    h ^= h >> 33; h *= 0xff51afd7ed558ccdULL;
    h ^= h >> 33; h *= 0xc4ceb9fe1a85ec53ULL;
    h ^= h >> 33;
    return h;
}

static __device__ __noinline__ int memo_visit_w(WarpWS &w, int ka, int it)
{
    int stop = 0;
    if (lane_id() == 0) {
        unsigned long long h1 = 0x243F6A8885A308D3ULL ^ (unsigned long long)ka;
        unsigned long long h2 = 0x13198A2E03707344ULL + (unsigned long long)ka;
        for (int q = 0; q < ka; q++) {
            unsigned long long v = (unsigned long long)(unsigned int)w.k_ali[q];
            h1 = mix64_d(h1 ^ (v + 0x9e3779b97f4a7c15ULL));
            h2 = mix64_d(h2 + v * 0xbf58476d1ce4e5b9ULL);
        }
        unsigned mask = USA_MEMO_CAP - 1;
        unsigned slot = (unsigned)h1 & mask;
        for (int probe = 0; probe < 8; probe++) {
            MemoEnt *e = &w.memo[(slot + (unsigned)probe) & mask];
            if (e->gen != w.memo_gen) {
                e->gen = w.memo_gen; e->k1 = h1; e->k2 = h2; e->it = it;
                break;
            }
            if (e->k1 == h1 && e->k2 == h2) {
                if (it >= e->it) { stop = 1; break; }
                e->it = it;
                break;
            }
        }
    }
    return __shfl_sync(FULL, stop, 0);
}

/* ------------------------------------------------------------------------ */
/* 32-lane skewed-wavefront Needleman-Wunsch DP                             */
/* sc_mode: 0=distance, 1=SS match, 2=distance + 0.5*SS                     */
/* ------------------------------------------------------------------------ */
static __device__ __noinline__ void dp_w(WarpWS &w, int n1, int n2,
                            const float *x2, const float *y2, const float *z2,
                            int sc_mode, float rc, float gap, int *invmap_out)
{
    const int ln = lane_id();
    const int nb = (n2 + 31) >> 5;
    const int L = n1 + 32;

    for (int i = ln; i <= n1; i += 32) {
        w.bv[i] = 0.0f;
        w.bd[i] = 0;
    }
    __syncwarp();

    for (int b = 0; b < nb; b++) {
        const int j = 1 + b * 32 + ln;
        const bool col_ok = (j <= n2);
        const float x2j = (col_ok && sc_mode != 1) ? x2[j] : 0.0f;
        const float y2j = (col_ok && sc_mode != 1) ? y2[j] : 0.0f;
        const float z2j = (col_ok && sc_mode != 1) ? z2[j] : 0.0f;
        const int sj = (col_ok && sc_mode != 0) ? w.sec2[j] : 0;

        float P1 = 0.0f, L1 = 0.0f;
        int P1d = 0;
        uint2 *bptr = w.bits + (size_t)b * (size_t)L;

        for (int s = 1; s < n1 + 32; s++) {
            float inv = (s <= n1) ? w.bv[s] : 0.0f;
            int ind = (s <= n1) ? (int)w.bd[s] : 0;
            float L2 = L1;
            float sh_v = __shfl_up_sync(FULL, P1, 1);
            int sh_d = __shfl_up_sync(FULL, P1d, 1);
            L1 = (ln == 0) ? inv : sh_v;
            int L1d = (ln == 0) ? ind : sh_d;

            int i = s - ln;
            bool act = col_ok && (i >= 1) && (i <= n1);
            float S = 0.0f;
            if (act) {
                if (sc_mode == 0) {
                    float d2 = dist2f(w.rxr[i], w.ryr[i], w.rzr[i], x2j, y2j, z2j);
                    S = 1.0f / (d2 * rc + 1.0f);
                } else if (sc_mode == 1) {
                    S = (w.sec1[i] == sj) ? 1.0f : 0.0f;
                } else {
                    float d2 = dist2f(w.rxr[i], w.ryr[i], w.rzr[i], x2j, y2j, z2j);
                    S = 1.0f / (d2 * rc + 1.0f);
                    if (w.sec1[i] == sj) S = S + 0.5f;
                }
            }

            float D = L2 + S;
            float H = P1d ? (P1 + gap) : P1;
            float V = L1d ? (L1 + gap) : L1;
            int path = (D >= H) && (D >= V);
            int vge = (V >= H);
            float val = path ? D : (vge ? V : H);
            if (!act) {
                val = 0.0f;
                path = 0;
            }

            unsigned dbit = __ballot_sync(FULL, path != 0);
            unsigned vbit = __ballot_sync(FULL, vge != 0);
            if (ln == 0) {
                bptr[s] = make_uint2(dbit, vbit);
            }
            P1 = val;
            P1d = path;
            if (ln == 31 && i >= 1 && i <= n1) {
                w.bv[i] = val;
                w.bd[i] = (uint8_t)path;
            }
        }
        __syncwarp();
    }

    for (int j = 1 + ln; j <= n2; j += 32) invmap_out[j] = -1;
    __syncwarp();
    if (ln == 0) {
        int i = n1, j = n2;
        while (i > 0 && j > 0) {
            int b = (j - 1) >> 5;
            int k = (j - 1) & 31;
            int s = i + k;
            uint2 wbits = w.bits[(size_t)b * (size_t)L + (size_t)s];
            if ((wbits.x >> k) & 1u) {
                invmap_out[j] = i;
                i--; j--;
            } else if ((wbits.y >> k) & 1u) {
                j--;
            } else {
                i--;
            }
        }
    }
    __syncwarp();
}

/* ------------------------------------------------------------------------ */
/* TM-score search (warp-parallel, bit-identical to CPU)                    */
/* ------------------------------------------------------------------------ */
static __device__ void rotate_xa_to_xt_w(WarpWS &w, int n_ali, const double u[3][3], const double t[3])
{
    for (int k = 1 + lane_id(); k <= n_ali; k += 32) {
        float x = w.xa[k], y = w.ya[k], z = w.za[k];
        w.xt[k] = rotx(u, t, 0, x, y, z);
        w.yt[k] = rotx(u, t, 1, x, y, z);
        w.zt[k] = rotx(u, t, 2, x, y, z);
    }
    __syncwarp();
}

static __device__ void rotate_chain1_w(WarpWS &w, int n1, const float *x1, const float *y1, const float *z1,
                                       const double u[3][3], const double t[3])
{
    for (int i = 1 + lane_id(); i <= n1; i += 32) {
        float x = x1[i], y = y1[i], z = z1[i];
        w.rxr[i] = rotx(u, t, 0, x, y, z);
        w.ryr[i] = rotx(u, t, 1, x, y, z);
        w.rzr[i] = rotx(u, t, 2, x, y, z);
    }
    __syncwarp();
}

static __device__ __noinline__ float score_fun_eval_w(WarpWS &w, int n_ali, float d_cut, float d0, float d8,
                                         int use_d8, float norm_len, int *n_cut_out)
{
    const int ln = lane_id();
    float d_tmp = d_cut;
    float d_tmp2 = d_tmp * d_tmp;
    float d82 = d8 * d8;
    float rc = 1.0f / (d0 * d0);
    for (;;) {
        int n_cut = 0;
        float score_sum = 0.0f;
        for (int base = 1; base <= n_ali; base += 32) {
            int k = base + ln;
            bool valid = (k <= n_ali);
            float dis2 = 0.0f;
            if (valid) dis2 = dist2f(w.xt[k], w.yt[k], w.zt[k], w.xb[k], w.yb[k], w.zb[k]);
            bool cut = valid && (dis2 < d_tmp2);
            unsigned m = __ballot_sync(FULL, cut);
            if (cut) w.i_ali[n_cut + 1 + __popc(m & lanemask_lt())] = k;
            n_cut += __popc(m);
            float term = 0.0f;
            if (valid && (!use_d8 || dis2 <= d82)) term = 1.0f / (dis2 * rc + 1.0f);
            score_sum = seq_add32(score_sum, term);
        }
        if (n_cut < 3 && n_ali > 3) {
            d_tmp = d_tmp + 0.5f;
            d_tmp2 = d_tmp * d_tmp;
            continue;
        }
        __syncwarp();
        *n_cut_out = n_cut;
        return score_sum / norm_len;
    }
}

static __device__ __noinline__ float tmscore_search_w(WarpWS &w, int n_ali, float d0, float d0_min, float d8,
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
        u3b_w(w.xa, w.ya, w.za, w.xb, w.yb, w.zb, nullptr, 1, 1, n_ali, 1, &rms, u_best, t_best);
        rotate_xa_to_xt_w(w, n_ali, u_best, t_best);
        int nc = 0;
        return score_fun_eval_w(w, n_ali, d0 + 1.0f, d0, d8, use_d8, norm_len, &nc);
    }

    int L_ini[8];
    int L_ini_min = (n_ali < 4) ? n_ali : 4;
    int n_init = 0;
    for (int i = 0; i < 5; i++) {
        int L = n_ali / (1 << i);
        if (L <= L_ini_min) break;
        L_ini[n_init++] = L;
    }
    L_ini[n_init++] = L_ini_min;

    float d_search = d0 + 1.0f;
    if (d_search < d0_min) d_search = d0_min;
    float d_init = use_d8 ? (d0 - 1.0f) : d_search;
    if (d_init < d0_min) d_init = d0_min;

    w.memo_gen++;
    if (w.memo_gen == 0) {
        for (int i = lane_id(); i < USA_MEMO_CAP; i += 32) {
            w.memo[i].gen = 0;
        }
        __syncwarp();
        w.memo_gen = 1;
    }

    const int ln = lane_id();
    float best_score = -1.0f;
    double u[3][3], t[3], rms = 0.0;

    for (int i_init = 0; i_init < n_init; i_init++) {
        int L = L_ini[i_init];
        int i_max = n_ali - L + 1;
        int jump = simplify_step < 1 ? 1 : simplify_step;
        for (int i_start = 1; i_start <= i_max; i_start += jump) {
            int ka = L;
            for (int q = ln; q < ka; q += 32) w.k_ali[q] = i_start + q;
            __syncwarp();
            u3b_w(w.xa, w.ya, w.za, w.xb, w.yb, w.zb, w.k_ali, 0, 0, ka, 1, &rms, u, t);
            rotate_xa_to_xt_w(w, n_ali, u, t);
            int n_cut = 0;
            float sc = score_fun_eval_w(w, n_ali, d_init, d0, d8, use_d8, norm_len, &n_cut);
            if (sc > best_score) {
                best_score = sc;
                for (int r = 0; r < 3; r++) {
                    t_best[r] = t[r];
                    for (int c = 0; c < 3; c++) u_best[r][c] = u[r][c];
                }
            }
            for (int it = 1; it <= max_it; it++) {
                int ka_new = n_cut;
                if (ka_new < 3) break;
                int diff = (ka_new != ka);
                if (!diff) {
                    int my_diff = 0;
                    for (int q = ln; q < ka_new; q += 32) {
                        if (w.i_ali[q + 1] != w.k_ali[q]) my_diff = 1;
                    }
                    diff = (__ballot_sync(FULL, my_diff != 0) != 0);
                }
                if (!diff) break;
                ka = ka_new;
                for (int q = ln; q < ka; q += 32) w.k_ali[q] = w.i_ali[q + 1];
                __syncwarp();
                if (memo_visit_w(w, ka, it)) break;
                u3b_w(w.xa, w.ya, w.za, w.xb, w.yb, w.zb, w.k_ali, 0, 0, ka, 1, &rms, u, t);
                rotate_xa_to_xt_w(w, n_ali, u, t);
                sc = score_fun_eval_w(w, n_ali, d_search, d0, d8, use_d8, norm_len, &n_cut);
                if (sc > best_score) {
                    best_score = sc;
                    for (int r = 0; r < 3; r++) {
                        t_best[r] = t[r];
                        for (int c = 0; c < 3; c++) u_best[r][c] = u[r][c];
                    }
                }
            }
            if (i_start < i_max && i_start + jump > i_max) {
                i_start = i_max - jump;
            }
        }
    }
    return best_score;
}

static __device__ int load_invmap_w(WarpWS &w, int n1, int n2,
                                    const float *x1, const float *y1, const float *z1,
                                    const float *x2, const float *y2, const float *z2,
                                    const int *invmap)
{
    int k = 0;
    if (lane_id() == 0) {
        for (int j = 1; j <= n2; j++) {
            int i = invmap[j];
            if (i >= 1 && i <= n1) {
                k++;
                w.xa[k] = x1[i]; w.ya[k] = y1[i]; w.za[k] = z1[i];
                w.xb[k] = x2[j]; w.yb[k] = y2[j]; w.zb[k] = z2[j];
            }
        }
    }
    k = __shfl_sync(FULL, k, 0);
    __syncwarp();
    return k;
}

static __device__ __noinline__ void dp_iter_w(WarpWS &w, int n1, int n2,
                                 const float *x1, const float *y1, const float *z1,
                                 const float *x2, const float *y2, const float *z2,
                                 const float *P, int fast, int max_iter, int do_gap0,
                                 const int *invmap_init, float *best_tm, int *invmap_best,
                                 double u_best[3][3], double t_best[3])
{
    const int ln = lane_id();
    const float d0_s = P[P_D00];
    const float d0_min = P[P_D0MIN];
    const float d8 = P[P_D8];
    const float anseq = P[P_ANSEQ];
    const float rc = 1.0f / (d0_s * d0_s);
    const int score_it = fast ? 2 : 5;
    const float gaps[2] = {-0.6f, 0.0f};
    const int n_gaps = do_gap0 ? 2 : 1;

    double u[3][3], t[3];
    for (int g = 0; g < n_gaps; g++) {
        float gap = gaps[g];
        for (int j = 1 + ln; j <= n2; j += 32) w.invmap0[j] = invmap_init[j];
        __syncwarp();
        int it_lim = (g == 0) ? max_iter : (fast ? 2 : 5);
        for (int it = 0; it < it_lim; it++) {
            int n_ali = load_invmap_w(w, n1, n2, x1, y1, z1, x2, y2, z2, w.invmap0);
            if (n_ali < 3) break;
            float tm = tmscore_search_w(w, n_ali, d0_s, d0_min, d8, anseq, 1, 40, score_it, u, t);
            if (tm > *best_tm) {
                *best_tm = tm;
                for (int j = 1 + ln; j <= n2; j += 32) invmap_best[j] = w.invmap0[j];
                __syncwarp();
                for (int r = 0; r < 3; r++) {
                    t_best[r] = t[r];
                    for (int c = 0; c < 3; c++) u_best[r][c] = u[r][c];
                }
            }
            if (it == it_lim - 1) break;
            rotate_chain1_w(w, n1, x1, y1, z1, u, t);
            dp_w(w, n1, n2, x2, y2, z2, 0, rc, gap, w.invmap);
            int my_diff = 0;
            for (int j = 1 + ln; j <= n2; j += 32) {
                if (w.invmap[j] != w.invmap0[j]) my_diff = 1;
            }
            if (__ballot_sync(FULL, my_diff != 0) == 0) break;
            for (int j = 1 + ln; j <= n2; j += 32) w.invmap0[j] = w.invmap[j];
            __syncwarp();
        }
    }
}

static __device__ __noinline__ void get_initial_gapless_w(WarpWS &w, int n1, int n2,
                                             const float *x1, const float *y1, const float *z1,
                                             const float *x2, const float *y2, const float *z2,
                                             const float *P, int fast, int *invmap_out)
{
    const int ln = lane_id();
    int min_len = n1 < n2 ? n1 : n2;
    int min_ali = min_len / 2;
    if (min_ali <= 4) min_ali = 4;
    if (min_ali > min_len) min_ali = min_len;

    int n1_min = -n2 + min_ali;
    int n1_max = n1 - min_ali;
    int step = fast ? 2 : 1;
    if (n1_max - n1_min > 400 && fast) step = 4;

    float d0_s = P[P_D00];
    float rc = 1.0f / (d0_s * d0_s);
    float d82 = P[P_D8] * P[P_D8];
    float best_sc = -1.0f;
    int best_shift = 0;
    double u[3][3], t[3], rms = 0.0;

    for (int shift = n1_min; shift <= n1_max; shift += step) {
        int i_start = shift >= 0 ? (shift + 1) : 1;
        int j_start = shift >= 0 ? 1 : (1 - shift);
        int len = n1 - i_start + 1;
        if (n2 - j_start + 1 < len) len = n2 - j_start + 1;
        if (len < 3) continue;

        int n_win = (len >= 12) ? 2 : 1;
        for (int wi = 0; wi < n_win; wi++) {
            int wlen = (wi == 0) ? len : (len / 2);
            int woff = (wi == 0) ? 0 : (len / 4);
            u3b_w(x1, y1, z1, x2, y2, z2, nullptr, i_start + woff, j_start + woff, wlen, 1, &rms, u, t);
            float sc = 0.0f;
            for (int base = 0; base < len; base += 32) {
                int k = base + ln;
                float term = 0.0f;
                if (k < len) {
                    int ia = i_start + k, ib = j_start + k;
                    float rx = rotx(u, t, 0, x1[ia], y1[ia], z1[ia]);
                    float ry = rotx(u, t, 1, x1[ia], y1[ia], z1[ia]);
                    float rz = rotx(u, t, 2, x1[ia], y1[ia], z1[ia]);
                    float d2 = dist2f(rx, ry, rz, x2[ib], y2[ib], z2[ib]);
                    if (d2 <= d82) term = 1.0f / (d2 * rc + 1.0f);
                }
                sc = seq_add32(sc, term);
            }
            if (sc > best_sc) {
                best_sc = sc;
                best_shift = shift;
            }
        }
    }

    for (int j = 1 + ln; j <= n2; j += 32) invmap_out[j] = -1;
    __syncwarp();
    int i_start = best_shift >= 0 ? (best_shift + 1) : 1;
    int j_start = best_shift >= 0 ? 1 : (1 - best_shift);
    int len = n1 - i_start + 1;
    if (n2 - j_start + 1 < len) len = n2 - j_start + 1;
    for (int k = ln; k < len; k += 32) invmap_out[j_start + k] = i_start + k;
    __syncwarp();
}

static __device__ __noinline__ void get_initial_fgt_w(WarpWS &w, int n1, int n2,
                                         const float *x1, const float *y1, const float *z1,
                                         const float *x2, const float *y2, const float *z2,
                                         const float *P, int fast, int *invmap_out)
{
    const int ln = lane_id();
    int min_len = n1 < n2 ? n1 : n2;
    int frag_lens[2];
    int n_frags = 0;
    int f1 = min_len / 2; if (f1 > 30) f1 = 30; if (f1 < 4) f1 = min_len < 4 ? min_len : 4;
    int f2 = min_len / 3; if (f2 > 16) f2 = 16; if (f2 < 4) f2 = min_len < 4 ? min_len : 4;
    frag_lens[n_frags++] = f1;
    if (!fast && f2 != f1 && f2 >= 4) frag_lens[n_frags++] = f2;

    int jump1 = n1 / (fast ? 8 : 14); if (jump1 < 2) jump1 = 2;
    int jump2 = n2 / (fast ? 8 : 14); if (jump2 < 2) jump2 = 2;

    float d0_s = P[P_D00];
    float rc = 1.0f / (d0_s * d0_s);
    float d82 = P[P_D8] * P[P_D8];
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
                u3b_w(x1, y1, z1, x2, y2, z2, nullptr, i0, j0, fl, 1, &rms, u, t);
                int d_lo = -(i0 < j0 ? i0 - 1 : j0 - 1);
                int d_hi = (n1 - i0) < (n2 - j0) ? (n1 - i0) : (n2 - j0);
                int d_cnt = d_hi - d_lo + 1;
                float sc = 0.0f;
                for (int base = 0; base < d_cnt; base += 32) {
                    int off = base + ln;
                    float term = 0.0f;
                    if (off < d_cnt) {
                        int d = d_lo + off;
                        int ia = i0 + d, ib = j0 + d;
                        float rx = rotx(u, t, 0, x1[ia], y1[ia], z1[ia]);
                        float ry = rotx(u, t, 1, x1[ia], y1[ia], z1[ia]);
                        float rz = rotx(u, t, 2, x1[ia], y1[ia], z1[ia]);
                        float d2 = dist2f(rx, ry, rz, x2[ib], y2[ib], z2[ib]);
                        if (d2 <= d82) term = 1.0f / (d2 * rc + 1.0f);
                    }
                    sc = seq_add32(sc, term);
                }
                if (sc > best_sc) {
                    best_sc = sc;
                    for (int r = 0; r < 3; r++) {
                        best_t[r] = t[r];
                        for (int c = 0; c < 3; c++) best_u[r][c] = u[r][c];
                    }
                }
            }
        }
    }

    rotate_chain1_w(w, n1, x1, y1, z1, best_u, best_t);
    dp_w(w, n1, n2, x2, y2, z2, 0, rc, -0.6f, invmap_out);
}

/* ------------------------------------------------------------------------ */
/* Main persistent-warp alignment kernel                                    */
/* ------------------------------------------------------------------------ */
struct DevCtx {
    const float *x, *y, *z;
    const int64_t *soff;
    const int *slen, *srna;
    const int *pa, *pb, *order;
    const float *params;
    const int64_t *ooff;
    int npairs;
    OptsDev o;
    usac_res *res;
    int *m1_out, *m2_out;
    float *dp_out;
    int *next_task;
    char *ws_base;
    size_t ws_stride;
    int max_len;
};

static __device__ WarpWS bind_ws(char *base, int max_len)
{
    WarpWS w;
    size_t p = 0;
    auto alloc = [&](size_t bytes, size_t align) -> char * {
        p = (p + align - 1) & ~(align - 1);
        char *ret = base + p;
        p += bytes;
        return ret;
    };
    int nm = max_len + 4;
    w.invmap = (int *)alloc((size_t)nm * sizeof(int), 16);
    w.invmap0 = (int *)alloc((size_t)nm * sizeof(int), 16);
    w.invmap_best = (int *)alloc((size_t)nm * sizeof(int), 16);
    w.invmap_tmp = (int *)alloc((size_t)nm * sizeof(int), 16);
    w.sec1 = (int *)alloc((size_t)nm * sizeof(int), 16);
    w.sec2 = (int *)alloc((size_t)nm * sizeof(int), 16);
    w.i_ali = (int *)alloc((size_t)nm * sizeof(int), 16);
    w.k_ali = (int *)alloc((size_t)nm * sizeof(int), 16);
    w.xa = (float *)alloc((size_t)nm * sizeof(float), 16);
    w.ya = (float *)alloc((size_t)nm * sizeof(float), 16);
    w.za = (float *)alloc((size_t)nm * sizeof(float), 16);
    w.xb = (float *)alloc((size_t)nm * sizeof(float), 16);
    w.yb = (float *)alloc((size_t)nm * sizeof(float), 16);
    w.zb = (float *)alloc((size_t)nm * sizeof(float), 16);
    w.xt = (float *)alloc((size_t)nm * sizeof(float), 16);
    w.yt = (float *)alloc((size_t)nm * sizeof(float), 16);
    w.zt = (float *)alloc((size_t)nm * sizeof(float), 16);
    w.rxr = (float *)alloc((size_t)nm * sizeof(float), 16);
    w.ryr = (float *)alloc((size_t)nm * sizeof(float), 16);
    w.rzr = (float *)alloc((size_t)nm * sizeof(float), 16);
    w.bv = (float *)alloc((size_t)nm * sizeof(float), 16);
    w.bd = (uint8_t *)alloc((size_t)nm, 16);
    size_t nb = ((size_t)max_len + 31) >> 5;
    size_t L = (size_t)max_len + 32;
    w.bits = (uint2 *)alloc(nb * L * sizeof(uint2), 16);
    w.memo = (MemoEnt *)alloc(USA_MEMO_CAP * sizeof(MemoEnt), 16);
    w.memo_gen = 0;
    return w;
}

static size_t calc_ws_stride(int max_len)
{
    size_t p = 0;
    auto bump = [&](size_t bytes, size_t align) {
        p = (p + align - 1) & ~(align - 1);
        p += bytes;
    };
    int nm = max_len + 4;
    for (int k = 0; k < 8; k++) bump((size_t)nm * sizeof(int), 16);
    for (int k = 0; k < 13; k++) bump((size_t)nm * sizeof(float), 16);
    bump((size_t)nm, 16);
    size_t nb = ((size_t)max_len + 31) >> 5;
    size_t L = (size_t)max_len + 32;
    bump(nb * L * sizeof(uint2), 16);
    bump(USA_MEMO_CAP * sizeof(MemoEnt), 16);
    return (p + 255) & ~(size_t)255;
}

__global__ void usac_align_kernel(DevCtx ctx)
{
    const int ln = lane_id();
    const int global_warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    WarpWS w = bind_ws(ctx.ws_base + (size_t)global_warp * ctx.ws_stride, ctx.max_len);
    for (int i = ln; i < USA_MEMO_CAP; i += 32) w.memo[i].gen = 0;
    __syncwarp();

    for (;;) {
        int task = 0;
        if (ln == 0) task = atomicAdd(ctx.next_task, 1);
        task = __shfl_sync(FULL, task, 0);
        if (task >= ctx.npairs) break;

        int pid = ctx.order[task];
        int ia = ctx.pa[pid], ib = ctx.pb[pid];
        int n1 = ctx.slen[ia], n2 = ctx.slen[ib];
        /* 1-based pointers: soff[ia] points to element 1, so -1 gives 1-based base */
        const float *x1 = ctx.x + ctx.soff[ia] - 1;
        const float *y1 = ctx.y + ctx.soff[ia] - 1;
        const float *z1 = ctx.z + ctx.soff[ia] - 1;
        const float *x2 = ctx.x + ctx.soff[ib] - 1;
        const float *y2 = ctx.y + ctx.soff[ib] - 1;
        const float *z2 = ctx.z + ctx.soff[ib] - 1;
        int is_rna = (ctx.srna[ia] && ctx.srna[ib]) ? 1 : 0;
        const float *P = ctx.params + (size_t)pid * NPARAM;

        make_sec_w(x1, y1, z1, n1, is_rna, w.sec1);
        make_sec_w(x2, y2, z2, n2, is_rna, w.sec2);

        float best_tm = -1.0f;
        double u_best[3][3], t_best[3];
        for (int r = 0; r < 3; r++) {
            t_best[r] = 0.0;
            for (int c = 0; c < 3; c++) u_best[r][c] = (r == c) ? 1.0 : 0.0;
        }
        for (int j = 1 + ln; j <= n2; j += 32) w.invmap_best[j] = -1;
        __syncwarp();

        int max_it = ctx.o.fast ? 2 : 30;
        int max_it_sub = ctx.o.fast ? 2 : 10;
        float rc_s = 1.0f / (P[P_D00] * P[P_D00]);

        /* Init 1: Gapless threading */
        get_initial_gapless_w(w, n1, n2, x1, y1, z1, x2, y2, z2, P, ctx.o.fast, w.invmap_tmp);
        dp_iter_w(w, n1, n2, x1, y1, z1, x2, y2, z2, P, ctx.o.fast, max_it, 1, w.invmap_tmp, &best_tm, w.invmap_best, u_best, t_best);

        /* Init 2: SS DP */
        dp_w(w, n1, n2, x2, y2, z2, 1, 0.0f, -1.0f, w.invmap_tmp);
        dp_iter_w(w, n1, n2, x1, y1, z1, x2, y2, z2, P, ctx.o.fast, max_it_sub, 0, w.invmap_tmp, &best_tm, w.invmap_best, u_best, t_best);

        /* Init 3: Local superposition + SS DP */
        if (best_tm > 0.0f) {
            rotate_chain1_w(w, n1, x1, y1, z1, u_best, t_best);
            dp_w(w, n1, n2, x2, y2, z2, 2, rc_s, -1.0f, w.invmap_tmp);
            dp_iter_w(w, n1, n2, x1, y1, z1, x2, y2, z2, P, ctx.o.fast, max_it_sub, 0, w.invmap_tmp, &best_tm, w.invmap_best, u_best, t_best);
        }

        /* Init 4: Fragment gapless search */
        get_initial_fgt_w(w, n1, n2, x1, y1, z1, x2, y2, z2, P, ctx.o.fast, w.invmap_tmp);
        dp_iter_w(w, n1, n2, x1, y1, z1, x2, y2, z2, P, ctx.o.fast, max_it, 1, w.invmap_tmp, &best_tm, w.invmap_best, u_best, t_best);

        /* Init 5: SS+distance polish */
        if (!ctx.o.fast && best_tm > 0.0f) {
            rotate_chain1_w(w, n1, x1, y1, z1, u_best, t_best);
            dp_w(w, n1, n2, x2, y2, z2, 2, rc_s, -1.0f, w.invmap_tmp);
            dp_iter_w(w, n1, n2, x1, y1, z1, x2, y2, z2, P, ctx.o.fast, max_it_sub, 1, w.invmap_tmp, &best_tm, w.invmap_best, u_best, t_best);
        }

        /* Extract pairs within d8 */
        int64_t ooff = ctx.ooff[pid];
        int *pm1 = ctx.m1_out + ooff;
        int *pm2 = ctx.m2_out + ooff;
        float *pdp = ctx.dp_out + ooff;

        int l_ali = 0;
        if (ln == 0) {
            float d82 = P[P_D8] * P[P_D8];
            for (int j = 1; j <= n2; j++) {
                int i = w.invmap_best[j];
                if (i >= 1 && i <= n1) {
                    float rx = rotx(u_best, t_best, 0, x1[i], y1[i], z1[i]);
                    float ry = rotx(u_best, t_best, 1, x1[i], y1[i], z1[i]);
                    float rz = rotx(u_best, t_best, 2, x1[i], y1[i], z1[i]);
                    float d2 = dist2f(rx, ry, rz, x2[j], y2[j], z2[j]);
                    if (d2 <= d82) {
                        l_ali++;
                        pm1[l_ali] = i;
                        pm2[l_ali] = j;
                    }
                }
            }
            if (l_ali < 3) {
                l_ali = 0;
                for (int j = 1; j <= n2; j++) {
                    int i = w.invmap_best[j];
                    if (i >= 1 && i <= n1) {
                        l_ali++;
                        pm1[l_ali] = i;
                        pm2[l_ali] = j;
                    }
                }
            }
        }
        l_ali = __shfl_sync(FULL, l_ali, 0);
        __syncwarp();

        for (int k = 1 + ln; k <= l_ali; k += 32) {
            int i = pm1[k], j = pm2[k];
            w.xa[k] = x1[i]; w.ya[k] = y1[i]; w.za[k] = z1[i];
            w.xb[k] = x2[j]; w.yb[k] = y2[j]; w.zb[k] = z2[j];
        }
        __syncwarp();

        usac_res out;
        memset(&out, 0, sizeof(out));
        out.d0_1 = P[P_D0_1];
        out.d0_2 = P[P_D0_2];
        out.d0_ave = P[P_D0_AVE];
        out.d0_fix_out = P[P_D0_FIX];
        out.l_ali = l_ali;
        for (int r = 0; r < 3; r++) {
            out.t[r] = 0.0;
            for (int c = 0; c < 3; c++) out.u[r][c] = (r == c) ? 1.0 : 0.0;
        }

        if (l_ali >= 1) {
            double rms_sum = 0.0, u_tmp[3][3], t_tmp[3];
            u3b_w(w.xa, w.ya, w.za, w.xb, w.yb, w.zb, nullptr, 1, 1, l_ali, 0, &rms_sum, u_tmp, t_tmp);
            out.rmsd = (float)sqrt(rms_sum / (double)l_ali);

            float d0_min = P[P_D0MIN];
            float d8 = P[P_D8];
            int simp = (l_ali <= 40) ? 1 : (ctx.o.fast ? 20 : 4);
            int iters = ctx.o.fast ? 10 : 20;

            double u1[3][3], t1[3], u2[3][3], t2[3];
            out.tm1 = tmscore_search_w(w, l_ali, out.d0_1, d0_min, d8, (float)n1, 0, simp, iters, u1, t1);
            out.tm2 = tmscore_search_w(w, l_ali, out.d0_2, d0_min, d8, (float)n2, 0, simp, iters, u2, t2);
            for (int r = 0; r < 3; r++) {
                out.t[r] = t2[r];
                for (int c = 0; c < 3; c++) out.u[r][c] = u2[r][c];
            }
            out.have_matrix = (l_ali >= 3) ? 1 : 0;

            if (ctx.o.ave) {
                double ua[3][3], ta[3];
                out.tm_ave = tmscore_search_w(w, l_ali, out.d0_ave, d0_min, d8, P[P_AN_AVE], 0, simp, iters, ua, ta);
                for (int r = 0; r < 3; r++) { out.t[r] = ta[r]; for (int c = 0; c < 3; c++) out.u[r][c] = ua[r][c]; }
            }
            if (ctx.o.fix) {
                double uf[3][3], tf[3];
                out.tm_fix = tmscore_search_w(w, l_ali, out.d0_fix_out, d0_min, d8, P[P_AN_FIX], 0, simp, iters, uf, tf);
                for (int r = 0; r < 3; r++) { out.t[r] = tf[r]; for (int c = 0; c < 3; c++) out.u[r][c] = uf[r][c]; }
            }
            if (ctx.o.dfix) {
                double ud[3][3], td[3];
                float d_u = ctx.o.d0_fix > 0.0f ? ctx.o.d0_fix : out.d0_2;
                float len_u = (ctx.o.fix && P[P_AN_FIX] > 0.0f) ? P[P_AN_FIX] : (ctx.o.ave ? P[P_AN_AVE] : (float)n2);
                out.tm_d0 = tmscore_search_w(w, l_ali, d_u, d0_min, d8, len_u, 0, simp, iters, ud, td);
                for (int r = 0; r < 3; r++) { out.t[r] = td[r]; for (int c = 0; c < 3; c++) out.u[r][c] = ud[r][c]; }
            }

            for (int k = 1 + ln; k <= l_ali; k += 32) {
                float rx = rotx(out.u, out.t, 0, w.xa[k], w.ya[k], w.za[k]);
                float ry = rotx(out.u, out.t, 1, w.xa[k], w.ya[k], w.za[k]);
                float rz = rotx(out.u, out.t, 2, w.xa[k], w.ya[k], w.za[k]);
                pdp[k] = sqrtf(dist2f(rx, ry, rz, w.xb[k], w.yb[k], w.zb[k]));
            }
            __syncwarp();
        }

        if (ln == 0) {
            ctx.res[pid] = out;
        }
        __syncwarp();
    }
}

/* ------------------------------------------------------------------------ */
/* Exported C ABI                                                           */
/* ------------------------------------------------------------------------ */
#define CK(call) do { cudaError_t e_ = (call); if (e_ != cudaSuccess) { \
    if (err && err_cap > 0) snprintf(err, (size_t)err_cap, "CUDA error: %s", cudaGetErrorString(e_)); \
    rc = -1; goto cleanup; } } while (0)

extern "C" __attribute__((visibility("default")))
int usac_probe(char *desc, int cap)
{
    int cnt = 0;
    cudaError_t e = cudaGetDeviceCount(&cnt);
    if (e != cudaSuccess || cnt <= 0) {
        if (desc && cap > 0) snprintf(desc, (size_t)cap, "%s", e != cudaSuccess ? cudaGetErrorString(e) : "no CUDA device");
        return -1;
    }
    int dev = 0;
    cudaDeviceProp prop;
    e = cudaGetDeviceProperties(&prop, dev);
    if (e != cudaSuccess) {
        if (desc && cap > 0) snprintf(desc, (size_t)cap, "%s", cudaGetErrorString(e));
        return -1;
    }
    int rt = 0;
    cudaRuntimeGetVersion(&rt);
    if (desc && cap > 0) {
        snprintf(desc, (size_t)cap, "%s (sm_%d%d, CUDA %d.%d)", prop.name, prop.major, prop.minor, rt / 1000, (rt % 1000) / 10);
    }
    return 0;
}

extern "C" __attribute__((visibility("default")))
int usac_align(const usac_batch *b, usac_res *res, int *m1, int *m2, float *dpair,
               char *err, int err_cap)
{
    if (!b || b->npairs <= 0) return 0;
    int rc = 0;

    int max_len = 1;
    int64_t total_coords = 1;
    for (int i = 0; i < b->nstruct; i++) {
        if (b->slen[i] > max_len) max_len = b->slen[i];
        int64_t end = b->soff[i] + (int64_t)b->slen[i];
        if (end > total_coords) total_coords = end;
    }
    int64_t total_out = 0;
    for (int k = 0; k < b->npairs; k++) {
        int64_t end = b->ooff[k] + b->ocap[k];
        if (end > total_out) total_out = end;
    }

    /* Sort pairs descending by n1 * n2 to eliminate tail stragglers */
    std::vector<int> h_order((size_t)b->npairs);
    for (int k = 0; k < b->npairs; k++) h_order[k] = k;
    std::sort(h_order.begin(), h_order.end(), [&](int a, int c) {
        long long wa = (long long)b->slen[b->pa[a]] * (long long)b->slen[b->pb[a]];
        long long wc = (long long)b->slen[b->pa[c]] * (long long)b->slen[b->pb[c]];
        if (wa != wc) return wa > wc;
        return a < c;
    });

    size_t ws_stride = calc_ws_stride(max_len);
    size_t free_mem = 0, tot_mem = 0;
    cudaMemGetInfo(&free_mem, &tot_mem);
    size_t budget = (free_mem > 256ULL * 1024 * 1024) ? (free_mem / 2) : (128ULL * 1024 * 1024);
    if (budget > 768ULL * 1024 * 1024) budget = 768ULL * 1024 * 1024;

    int warps_per_block = 8;
    int max_warps = (int)(budget / ws_stride);
    if (max_warps < warps_per_block) max_warps = warps_per_block;
    if (max_warps > 4096) max_warps = 4096;
    int n_warps = b->npairs < max_warps ? b->npairs : max_warps;
    int n_blocks = (n_warps + warps_per_block - 1) / warps_per_block;
    n_warps = n_blocks * warps_per_block;

    float *d_x = nullptr, *d_y = nullptr, *d_z = nullptr, *d_params = nullptr, *d_dp = nullptr;
    int64_t *d_soff = nullptr, *d_ooff = nullptr;
    int *d_slen = nullptr, *d_srna = nullptr, *d_pa = nullptr, *d_pb = nullptr, *d_order = nullptr;
    int *d_m1 = nullptr, *d_m2 = nullptr, *d_next = nullptr;
    usac_res *d_res = nullptr;
    char *d_ws = nullptr;

    CK(cudaMalloc(&d_x, (size_t)total_coords * sizeof(float)));
    CK(cudaMalloc(&d_y, (size_t)total_coords * sizeof(float)));
    CK(cudaMalloc(&d_z, (size_t)total_coords * sizeof(float)));
    CK(cudaMalloc(&d_soff, (size_t)b->nstruct * sizeof(int64_t)));
    CK(cudaMalloc(&d_slen, (size_t)b->nstruct * sizeof(int)));
    CK(cudaMalloc(&d_srna, (size_t)b->nstruct * sizeof(int)));
    CK(cudaMalloc(&d_pa, (size_t)b->npairs * sizeof(int)));
    CK(cudaMalloc(&d_pb, (size_t)b->npairs * sizeof(int)));
    CK(cudaMalloc(&d_order, (size_t)b->npairs * sizeof(int)));
    CK(cudaMalloc(&d_params, (size_t)b->npairs * NPARAM * sizeof(float)));
    CK(cudaMalloc(&d_ooff, (size_t)b->npairs * sizeof(int64_t)));
    CK(cudaMalloc(&d_res, (size_t)b->npairs * sizeof(usac_res)));
    CK(cudaMalloc(&d_m1, (size_t)(total_out > 0 ? total_out : 1) * sizeof(int)));
    CK(cudaMalloc(&d_m2, (size_t)(total_out > 0 ? total_out : 1) * sizeof(int)));
    CK(cudaMalloc(&d_dp, (size_t)(total_out > 0 ? total_out : 1) * sizeof(float)));
    CK(cudaMalloc(&d_next, sizeof(int)));
    CK(cudaMalloc(&d_ws, (size_t)n_warps * ws_stride));

    CK(cudaMemcpy(d_x, b->x, (size_t)total_coords * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_y, b->y, (size_t)total_coords * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_z, b->z, (size_t)total_coords * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_soff, b->soff, (size_t)b->nstruct * sizeof(int64_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_slen, b->slen, (size_t)b->nstruct * sizeof(int), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_srna, b->srna, (size_t)b->nstruct * sizeof(int), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_pa, b->pa, (size_t)b->npairs * sizeof(int), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_pb, b->pb, (size_t)b->npairs * sizeof(int), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_order, h_order.data(), (size_t)b->npairs * sizeof(int), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_params, b->params, (size_t)b->npairs * NPARAM * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_ooff, b->ooff, (size_t)b->npairs * sizeof(int64_t), cudaMemcpyHostToDevice));
    CK(cudaMemset(d_next, 0, sizeof(int)));

    {
        DevCtx ctx;
        ctx.x = d_x; ctx.y = d_y; ctx.z = d_z;
        ctx.soff = d_soff; ctx.slen = d_slen; ctx.srna = d_srna;
        ctx.pa = d_pa; ctx.pb = d_pb; ctx.order = d_order;
        ctx.params = d_params; ctx.ooff = d_ooff;
        ctx.npairs = b->npairs;
        ctx.o.fast = b->fast; ctx.o.ave = b->ave; ctx.o.fix = b->fix;
        ctx.o.dfix = b->dfix; ctx.o.d0_fix = b->d0_fix;
        ctx.res = d_res; ctx.m1_out = d_m1; ctx.m2_out = d_m2; ctx.dp_out = d_dp;
        ctx.next_task = d_next;
        ctx.ws_base = d_ws; ctx.ws_stride = ws_stride; ctx.max_len = max_len;

        usac_align_kernel<<<n_blocks, warps_per_block * 32>>>(ctx);
        CK(cudaGetLastError());
        CK(cudaDeviceSynchronize());
    }

    CK(cudaMemcpy(res, d_res, (size_t)b->npairs * sizeof(usac_res), cudaMemcpyDeviceToHost));
    if (total_out > 0) {
        CK(cudaMemcpy(m1, d_m1, (size_t)total_out * sizeof(int), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(m2, d_m2, (size_t)total_out * sizeof(int), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(dpair, d_dp, (size_t)total_out * sizeof(float), cudaMemcpyDeviceToHost));
    }

cleanup:
    cudaFree(d_x); cudaFree(d_y); cudaFree(d_z);
    cudaFree(d_soff); cudaFree(d_slen); cudaFree(d_srna);
    cudaFree(d_pa); cudaFree(d_pb); cudaFree(d_order);
    cudaFree(d_params); cudaFree(d_ooff);
    cudaFree(d_res); cudaFree(d_m1); cudaFree(d_m2); cudaFree(d_dp);
    cudaFree(d_next); cudaFree(d_ws);
    return rc;
}
