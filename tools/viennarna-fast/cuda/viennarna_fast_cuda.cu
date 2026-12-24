#include "../include/viennarna_fast_cuda.h"
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define VRNA_INF 10000000
#define TURN 3
#define MAXLOOP 30

#define EXPORT __attribute__((visibility("default")))

/* Compact constant-memory parameter block (fits completely inside 64 KB HW constant cache!). */
struct ConstParams {
    int32_t terminal_au;
    int32_t ml_closing;
    int32_t ml_intern;
    int32_t ml_base;
    int32_t ninio;
    int32_t max_ninio;
    double  lxc;
    double  kt_dcal;
    double  kt_kcal;

    int32_t dangles;
    int32_t no_lp;
    int32_t no_gu;
    int32_t no_closing_gu;
    int32_t no_tetra;
    int32_t circ;
    int32_t max_bp_span;

    int32_t hairpin[31];
    int32_t bulge[31];
    int32_t internal[31];
    int32_t stack[7][7];
    int32_t dangle5[7][5];
    int32_t dangle3[7][5];
    int32_t mismatch_h[7][5][5];
    int32_t mismatch_i[7][5][5];
    int32_t mismatch_1ni[7][5][5];
    int32_t mismatch_23i[7][5][5];
    int32_t mismatch_m[7][5][5];
    int32_t mismatch_ext[7][5][5];
    int32_t size_ninio_rev[32 * 32];

    int16_t int11[576];
    int16_t int21[2304];
    int16_t int22[9216];

    int32_t  num_tri;
    uint32_t tri_keys[8];
    int32_t  tri_e[8];
    int32_t  num_tetra;
    uint32_t tetra_keys[32];
    int32_t  tetra_e[32];
    int32_t  num_hexa;
    uint32_t hexa_keys[16];
    int32_t  hexa_e[16];
};

__device__ __constant__ ConstParams cP;
__device__ __constant__ uint8_t d_rev_pair[7] = {0, 2, 1, 4, 3, 6, 5};

/* Precomputed Boltzmann tables for fast GPU partition function (stored in global read-only L2 cache). */
struct PfExpDev {
    double exp_ml_close;
    double exp_ml_base;
    double exp_term_au;
    double exp_ml_intern;
    double exp_stack[7][7];
    double exp_bulge[31];
    double exp_dangle5[7][5];
    double exp_dangle3[7][5];
    double exp_mismatch_m[7][5][5];
    double exp_mismatch_ext[7][5][5];
    double exp_mismatch_i[7][5][5];
    double exp_mismatch_1ni[7][5][5];
    double exp_mismatch_23i[7][5][5];
    double exp_size_ninio_rev[32 * 32]; /* exp(-size_ninio_rev / kt_dcal), unscaled */
    double exp_int11[576];
    double exp_int21[2304];
    double exp_int22[9216];
};

static void fill_const_params(ConstParams *dst, const VrnaCudaParams *src) {
    dst->terminal_au = src->terminal_au;
    dst->ml_closing = src->ml_closing;
    dst->ml_intern = src->ml_intern;
    dst->ml_base = src->ml_base;
    dst->ninio = src->ninio;
    dst->max_ninio = src->max_ninio;
    dst->lxc = src->lxc;
    dst->kt_dcal = src->kt_dcal;
    dst->kt_kcal = src->kt_kcal;
    dst->dangles = src->dangles;
    dst->no_lp = src->no_lp;
    dst->no_gu = src->no_gu;
    dst->no_closing_gu = src->no_closing_gu;
    dst->no_tetra = src->no_tetra;
    dst->circ = src->circ;
    dst->max_bp_span = src->max_bp_span;
    memcpy(dst->hairpin, src->hairpin, sizeof(dst->hairpin));
    memcpy(dst->bulge, src->bulge, sizeof(dst->bulge));
    memcpy(dst->internal, src->internal, sizeof(dst->internal));
    memcpy(dst->stack, src->stack, sizeof(dst->stack));
    memcpy(dst->dangle5, src->dangle5, sizeof(dst->dangle5));
    memcpy(dst->dangle3, src->dangle3, sizeof(dst->dangle3));
    memcpy(dst->mismatch_h, src->mismatch_h, sizeof(dst->mismatch_h));
    memcpy(dst->mismatch_i, src->mismatch_i, sizeof(dst->mismatch_i));
    memcpy(dst->mismatch_1ni, src->mismatch_1ni, sizeof(dst->mismatch_1ni));
    memcpy(dst->mismatch_23i, src->mismatch_23i, sizeof(dst->mismatch_23i));
    memcpy(dst->mismatch_m, src->mismatch_m, sizeof(dst->mismatch_m));
    memcpy(dst->mismatch_ext, src->mismatch_ext, sizeof(dst->mismatch_ext));
    memcpy(dst->size_ninio_rev, src->size_ninio_rev, sizeof(dst->size_ninio_rev));
    for (int k = 0; k < 576; ++k) dst->int11[k] = (int16_t)src->int11[k];
    for (int k = 0; k < 2304; ++k) dst->int21[k] = (int16_t)src->int21[k];
    for (int k = 0; k < 9216; ++k) dst->int22[k] = (int16_t)src->int22[k];
    dst->num_tri = src->num_tri;
    memcpy(dst->tri_keys, src->tri_keys, sizeof(dst->tri_keys));
    memcpy(dst->tri_e, src->tri_e, sizeof(dst->tri_e));
    dst->num_tetra = src->num_tetra;
    memcpy(dst->tetra_keys, src->tetra_keys, sizeof(dst->tetra_keys));
    memcpy(dst->tetra_e, src->tetra_e, sizeof(dst->tetra_e));
    dst->num_hexa = src->num_hexa;
    memcpy(dst->hexa_keys, src->hexa_keys, sizeof(dst->hexa_keys));
    memcpy(dst->hexa_e, src->hexa_e, sizeof(dst->hexa_e));
}

static void fill_pf_exp_host(PfExpDev *e, const VrnaCudaParams *p) {
    double kt = p->kt_dcal;
    auto bz = [kt](int32_t d) { return exp(-(double)d / kt); };
    e->exp_ml_close = bz(p->ml_closing);
    e->exp_ml_base = bz(p->ml_base);
    e->exp_term_au = bz(p->terminal_au);
    e->exp_ml_intern = bz(p->ml_intern);
    for (int i = 0; i < 7; ++i)
        for (int j = 0; j < 7; ++j) e->exp_stack[i][j] = bz(p->stack[i][j]);
    for (int i = 0; i < 31; ++i) e->exp_bulge[i] = bz(p->bulge[i]);
    for (int t = 0; t < 7; ++t)
        for (int x = 0; x < 5; ++x) {
            e->exp_dangle5[t][x] = bz(p->dangle5[t][x]);
            e->exp_dangle3[t][x] = bz(p->dangle3[t][x]);
        }
    for (int t = 0; t < 7; ++t)
        for (int x = 0; x < 5; ++x)
            for (int y = 0; y < 5; ++y) {
                e->exp_mismatch_m[t][x][y] = bz(p->mismatch_m[t][x][y]);
                e->exp_mismatch_ext[t][x][y] = bz(p->mismatch_ext[t][x][y]);
                e->exp_mismatch_i[t][x][y] = bz(p->mismatch_i[t][x][y]);
                e->exp_mismatch_1ni[t][x][y] = bz(p->mismatch_1ni[t][x][y]);
                e->exp_mismatch_23i[t][x][y] = bz(p->mismatch_23i[t][x][y]);
            }
    for (int k = 0; k < 32 * 32; ++k) {
        e->exp_size_ninio_rev[k] = (p->size_ninio_rev[k] < VRNA_INF) ? bz(p->size_ninio_rev[k]) : 0.0;
    }
    for (int k = 0; k < 576; ++k) e->exp_int11[k] = bz(p->int11[k]);
    for (int k = 0; k < 2304; ++k) e->exp_int21[k] = bz(p->int21[k]);
    for (int k = 0; k < 9216; ++k) e->exp_int22[k] = bz(p->int22[k]);
}

__device__ __forceinline__ uint8_t d_pair_type(uint8_t a, uint8_t b, int no_gu) {
    uint8_t t = 0;
    if (a == 2 && b == 3) t = 1;
    else if (a == 3 && b == 2) t = 2;
    else if (a == 3 && b == 4) t = 3;
    else if (a == 4 && b == 3) t = 4;
    else if (a == 1 && b == 4) t = 5;
    else if (a == 4 && b == 1) t = 6;
    if (no_gu && (t == 3 || t == 4)) return 0;
    return t;
}

__device__ __forceinline__ bool d_can_close(uint8_t t, int no_closing_gu) {
    return t != 0 && !(no_closing_gu && (t == 3 || t == 4));
}

__device__ __forceinline__ int32_t d_e_int11(uint8_t t1, uint8_t t2, uint8_t x, uint8_t y) {
    if (t1 == 0 || t2 == 0 || x == 0 || y == 0)
        return cP.internal[2] + cP.mismatch_1ni[t1][x][y];
    int idx = (((t1 - 1) * 6 + (t2 - 1)) * 4 + (x - 1)) * 4 + (y - 1);
    return (int32_t)cP.int11[idx];
}

__device__ __forceinline__ int32_t d_e_int21(uint8_t t1, uint8_t t2, uint8_t x, uint8_t y, uint8_t z) {
    if (t1 == 0 || t2 == 0 || x == 0 || y == 0 || z == 0)
        return cP.internal[3] + cP.ninio;
    int idx = ((((t1 - 1) * 6 + (t2 - 1)) * 4 + (x - 1)) * 4 + (y - 1)) * 4 + (z - 1);
    return (int32_t)cP.int21[idx];
}

__device__ __forceinline__ int32_t d_e_int22(uint8_t t1, uint8_t t2, uint8_t x1, uint8_t x2, uint8_t y2, uint8_t y1) {
    if (t1 == 0 || t2 == 0 || x1 == 0 || x2 == 0 || y2 == 0 || y1 == 0)
        return cP.internal[4];
    int idx = (((((t1 - 1) * 6 + (t2 - 1)) * 4 + (x1 - 1)) * 4 + (x2 - 1)) * 4 + (y2 - 1)) * 4 + (y1 - 1);
    return (int32_t)cP.int22[idx];
}

__device__ __forceinline__ uint32_t d_pack_bases(const uint8_t *seq, int start, int len) {
    uint32_t k = 0;
    for (int m = 0; m < len; ++m) k = (k << 3) | (uint32_t)seq[start + m];
    return k;
}

__device__ __forceinline__ int32_t d_e_hairpin(const uint8_t *seq, int i, int j, uint8_t t) {
    int size = j - i - 1;
    if (size < TURN) return VRNA_INF;
    if (!cP.no_tetra) {
        if (size == 3) {
            uint32_t key = d_pack_bases(seq, i, 5);
            for (int k = 0; k < cP.num_tri; ++k)
                if (cP.tri_keys[k] == key) return cP.tri_e[k];
            return cP.hairpin[3] + (t > 2 ? cP.terminal_au : 0);
        } else if (size == 4) {
            uint32_t key = d_pack_bases(seq, i, 6);
            for (int k = 0; k < cP.num_tetra; ++k)
                if (cP.tetra_keys[k] == key) return cP.tetra_e[k];
        } else if (size == 6) {
            uint32_t key = d_pack_bases(seq, i, 8);
            for (int k = 0; k < cP.num_hexa; ++k)
                if (cP.hexa_keys[k] == key) return cP.hexa_e[k];
        }
    }
    int32_t e = (size <= MAXLOOP)
                    ? cP.hairpin[size]
                    : (cP.hairpin[30] + (int32_t)(cP.lxc * log((double)size / 30.0)));
    return e + cP.mismatch_h[t][seq[i + 1]][seq[j - 1]];
}

__device__ __forceinline__ int32_t d_e_hairpin_circ(const uint8_t *seq, int n, int i, int j, uint8_t rt) {
    int size = n - (j - i + 1);
    if (size < TURN) return VRNA_INF;
    if (!cP.no_tetra && (size == 3 || size == 4 || size == 6)) {
        uint32_t key = (uint32_t)seq[j];
        for (int k = j + 1; k < n; ++k) key = (key << 3) | (uint32_t)seq[k];
        for (int k = 0; k <= i; ++k) key = (key << 3) | (uint32_t)seq[k];
        if (size == 3) {
            for (int k = 0; k < cP.num_tri; ++k)
                if (cP.tri_keys[k] == key) return cP.tri_e[k];
            return cP.hairpin[3] + (rt > 2 ? cP.terminal_au : 0);
        } else if (size == 4) {
            for (int k = 0; k < cP.num_tetra; ++k)
                if (cP.tetra_keys[k] == key) return cP.tetra_e[k];
        } else if (size == 6) {
            for (int k = 0; k < cP.num_hexa; ++k)
                if (cP.hexa_keys[k] == key) return cP.hexa_e[k];
        }
    }
    int32_t e = (size <= MAXLOOP)
                    ? cP.hairpin[size]
                    : (cP.hairpin[30] + (int32_t)(cP.lxc * log((double)size / 30.0)));
    return e + cP.mismatch_h[rt][seq[(j + 1) % n]][seq[(i + n - 1) % n]];
}

__device__ __forceinline__ int32_t d_e_loop_int(uint8_t t1, uint8_t t2, int u1, int u2,
                                                uint8_t s_i1, uint8_t s_j1, uint8_t s_p1, uint8_t s_q1) {
    if (u1 == 0 && u2 == 0) return cP.stack[t1][t2];
    uint8_t rt2 = d_rev_pair[t2];
    if (u1 == 0 || u2 == 0) {
        int u = u1 + u2;
        int32_t base = (u <= MAXLOOP) ? cP.bulge[u] : (cP.bulge[30] + (int32_t)(cP.lxc * log((double)u / 30.0)));
        if (u == 1) return base + cP.stack[t1][t2];
        int32_t e = base;
        if (t1 > 2) e += cP.terminal_au;
        if (t2 > 2) e += cP.terminal_au;
        return e;
    }
    if (u1 == 1 && u2 == 1) return d_e_int11(t1, t2, s_i1, s_j1);
    if (u1 == 1 && u2 == 2) return d_e_int21(t1, t2, s_i1, s_j1, s_q1);
    if (u1 == 2 && u2 == 1) return d_e_int21(rt2, d_rev_pair[t1], s_j1, s_p1, s_i1);
    if (u1 == 2 && u2 == 2) return d_e_int22(t1, t2, s_i1, s_p1, s_q1, s_j1);
    int usum = u1 + u2;
    int diff = u1 > u2 ? (u1 - u2) : (u2 - u1);
    int32_t asym = diff * cP.ninio;
    if (asym > cP.max_ninio) asym = cP.max_ninio;
    int32_t base = ((usum <= MAXLOOP) ? cP.internal[usum] : (cP.internal[30] + (int32_t)(cP.lxc * log((double)usum / 30.0)))) + asym;
    if (u1 == 1 || u2 == 1)
        return base + cP.mismatch_1ni[t1][s_i1][s_j1] + cP.mismatch_1ni[rt2][s_q1][s_p1];
    if (usum == 5)
        return base + cP.mismatch_23i[t1][s_i1][s_j1] + cP.mismatch_23i[rt2][s_q1][s_p1];
    return base + cP.mismatch_i[t1][s_i1][s_j1] + cP.mismatch_i[rt2][s_q1][s_p1];
}

__device__ __forceinline__ int32_t d_e_ext_stem(uint8_t t, uint8_t s5, uint8_t s3) {
    int32_t e = (t > 2) ? cP.terminal_au : 0;
    if (cP.dangles == 2) {
        if (s5 != 0 && s3 != 0) e += cP.mismatch_ext[t][s5][s3];
        else if (s5 != 0) e += cP.dangle5[t][s5];
        else if (s3 != 0) e += cP.dangle3[t][s3];
    }
    return e;
}

__device__ __forceinline__ int32_t d_e_ml_stem(uint8_t t, uint8_t s5, uint8_t s3) {
    int32_t e = cP.ml_intern + ((t > 2) ? cP.terminal_au : 0);
    if (cP.dangles == 2) {
        if (s5 != 0 && s3 != 0) e += cP.mismatch_m[t][s5][s3];
        else if (s5 != 0) e += cP.dangle5[t][s5];
        else if (s3 != 0) e += cP.dangle3[t][s3];
    }
    return e;
}

__device__ __forceinline__ int32_t warp_min_i32(int32_t v) {
    v = min(v, __shfl_down_sync(0xffffffffu, v, 16));
    v = min(v, __shfl_down_sync(0xffffffffu, v, 8));
    v = min(v, __shfl_down_sync(0xffffffffu, v, 4));
    v = min(v, __shfl_down_sync(0xffffffffu, v, 2));
    v = min(v, __shfl_down_sync(0xffffffffu, v, 1));
    return v;
}

/* Warp-cooperative cell computation: all 32 lanes work together with 100% coalesced loads! */
__device__ __forceinline__ void mfe_compute_cell_warp(
    int i, int j, int n, int stride, int lane,
    const uint8_t * __restrict__ seq,
    int32_t * __restrict__ C,
    int32_t * __restrict__ C_use,
    int32_t * __restrict__ C_mmi,
    int32_t * __restrict__ FM,
    int32_t * __restrict__ FM1_T,
    int32_t * __restrict__ FM2)
{
    int idx = i * stride + j;
    int span = j - i;
    uint8_t t1 = (cP.max_bp_span < 0 || (span + 1) <= cP.max_bp_span)
                     ? d_pair_type(seq[i], seq[j], cP.no_gu)
                     : 0;

    int32_t c_use_val = VRNA_INF;
    if (t1 != 0) {
        int32_t best_stack = VRNA_INF;
        int32_t lane_best = VRNA_INF;
        int max_u = span - (TURN + 3);
        if (max_u > MAXLOOP) max_u = MAXLOOP;
        bool can_c = d_can_close(t1, cP.no_closing_gu);

        if (lane == 0) {
            if (span >= TURN + 3) {
                int32_t inner = C[(i + 1) * stride + (j - 1)];
                if (inner < VRNA_INF) {
                    uint8_t t2 = d_pair_type(seq[i + 1], seq[j - 1], cP.no_gu);
                    if (t2 != 0) best_stack = cP.stack[t1][t2] + inner;
                }
            }
            if (can_c) {
                lane_best = d_e_hairpin(seq, i, j, t1);
                if (span >= 2 * (TURN + 2) + 1) {
                    int32_t f2 = FM2[(i + 1) * stride + (j - 1)];
                    if (f2 < VRNA_INF) {
                        int32_t ml_e = cP.ml_closing + d_e_ml_stem(d_rev_pair[t1], seq[j - 1], seq[i + 1]) + f2;
                        lane_best = min(lane_best, ml_e);
                    }
                }
            }
        }

        if (can_c && max_u >= 1) {
            uint8_t s_i1 = seq[i + 1];
            uint8_t s_j1 = seq[j - 1];
            uint8_t rt1 = d_rev_pair[t1];
            int u = lane + 1; /* lanes 0..29 -> u = 1..30 */

            /* Parallel left bulges (u1 = u, u2 = 0) & right bulges (u1 = 0, u2 = u) */
            if (u <= max_u) {
                /* Left bulge */
                int p = i + 1 + u;
                int qb = j - 1;
                int32_t inner_l = C_use[p * stride + qb];
                if (inner_l < VRNA_INF) {
                    uint8_t t2 = d_pair_type(seq[p], seq[qb], cP.no_gu);
                    if (d_can_close(t2, cP.no_closing_gu)) {
                        int32_t e = (u == 1)
                                        ? (cP.bulge[1] + cP.stack[t1][t2] + inner_l)
                                        : (cP.bulge[u] + (t1 > 2 ? cP.terminal_au : 0) + (t2 > 2 ? cP.terminal_au : 0) + inner_l);
                        lane_best = min(lane_best, e);
                    }
                }
                /* Right bulge (coalesced across lanes!) */
                int pb = i + 1;
                int q = j - 1 - u;
                int32_t inner_r = C_use[pb * stride + q];
                if (inner_r < VRNA_INF) {
                    uint8_t t2 = d_pair_type(seq[pb], seq[q], cP.no_gu);
                    if (d_can_close(t2, cP.no_closing_gu)) {
                        int32_t e = (u == 1)
                                        ? (cP.bulge[1] + cP.stack[t1][t2] + inner_r)
                                        : (cP.bulge[u] + (t1 > 2 ? cP.terminal_au : 0) + (t2 > 2 ? cP.terminal_au : 0) + inner_r);
                        lane_best = min(lane_best, e);
                    }
                }
            }

            /* Parallel 1x(u>=3) and (u>=3)x1 across lanes u = 3..max_u-1 */
            if (u >= 3 && u <= max_u - 1) {
                int32_t mm_out = cP.mismatch_1ni[t1][s_i1][s_j1];
                /* 1 x u: p = i+2, q = j-1-u */
                int p1 = i + 2, q1 = j - 1 - u;
                int32_t in1 = C_use[p1 * stride + q1];
                if (in1 < VRNA_INF) {
                    uint8_t t2 = d_pair_type(seq[p1], seq[q1], cP.no_gu);
                    if (d_can_close(t2, cP.no_closing_gu)) {
                        int32_t e = cP.size_ninio_rev[1 * 32 + (30 - u)] + mm_out +
                                    cP.mismatch_1ni[d_rev_pair[t2]][seq[q1 + 1]][s_i1] + in1;
                        lane_best = min(lane_best, e);
                    }
                }
                /* u x 1: p = i+1+u, q = j-2 */
                int p2 = i + 1 + u, q2 = j - 2;
                int32_t in2 = C_use[p2 * stride + q2];
                if (in2 < VRNA_INF) {
                    uint8_t t2 = d_pair_type(seq[p2], seq[q2], cP.no_gu);
                    if (d_can_close(t2, cP.no_closing_gu)) {
                        int32_t e = cP.size_ninio_rev[u * 32 + (30 - 1)] + mm_out +
                                    cP.mismatch_1ni[d_rev_pair[t2]][s_j1][seq[p2 - 1]] + in2;
                        lane_best = min(lane_best, e);
                    }
                }
            }

            /* 6 special small internal loops distributed across lanes 0..5 (zero serial chain!) */
            if (lane == 0 && max_u >= 2) {
                /* 1x1 */
                int p = i + 2, q = j - 2;
                int32_t inner = C_use[p * stride + q];
                if (inner < VRNA_INF) {
                    uint8_t t2 = d_pair_type(seq[p], seq[q], cP.no_gu);
                    if (d_can_close(t2, cP.no_closing_gu)) lane_best = min(lane_best, d_e_int11(t1, t2, s_i1, s_j1) + inner);
                }
            } else if (lane == 1 && max_u >= 3) {
                /* 1x2 */
                int p = i + 2, q = j - 3;
                int32_t inner = C_use[p * stride + q];
                if (inner < VRNA_INF) {
                    uint8_t t2 = d_pair_type(seq[p], seq[q], cP.no_gu);
                    if (d_can_close(t2, cP.no_closing_gu)) lane_best = min(lane_best, d_e_int21(t1, t2, s_i1, s_j1, seq[q + 1]) + inner);
                }
            } else if (lane == 2 && max_u >= 3) {
                /* 2x1 */
                int p = i + 3, q = j - 2;
                int32_t inner = C_use[p * stride + q];
                if (inner < VRNA_INF) {
                    uint8_t t2 = d_pair_type(seq[p], seq[q], cP.no_gu);
                    if (d_can_close(t2, cP.no_closing_gu)) lane_best = min(lane_best, d_e_int21(d_rev_pair[t2], rt1, s_j1, seq[p - 1], s_i1) + inner);
                }
            } else if (lane == 3 && max_u >= 4) {
                /* 2x2 */
                int p = i + 3, q = j - 3;
                int32_t inner = C_use[p * stride + q];
                if (inner < VRNA_INF) {
                    uint8_t t2 = d_pair_type(seq[p], seq[q], cP.no_gu);
                    if (d_can_close(t2, cP.no_closing_gu)) lane_best = min(lane_best, d_e_int22(t1, t2, s_i1, seq[p - 1], seq[q + 1], s_j1) + inner);
                }
            } else if (lane == 4 && max_u >= 5) {
                /* 2x3 */
                int p = i + 3, q = j - 4;
                int32_t inner = C_use[p * stride + q];
                if (inner < VRNA_INF) {
                    uint8_t t2 = d_pair_type(seq[p], seq[q], cP.no_gu);
                    if (d_can_close(t2, cP.no_closing_gu)) {
                        int32_t e = cP.internal[5] + cP.ninio + cP.mismatch_23i[t1][s_i1][s_j1] +
                                    cP.mismatch_23i[d_rev_pair[t2]][seq[q + 1]][seq[p - 1]] + inner;
                        lane_best = min(lane_best, e);
                    }
                }
            } else if (lane == 5 && max_u >= 5) {
                /* 3x2 */
                int p = i + 4, q = j - 3;
                int32_t inner = C_use[p * stride + q];
                if (inner < VRNA_INF) {
                    uint8_t t2 = d_pair_type(seq[p], seq[q], cP.no_gu);
                    if (d_can_close(t2, cP.no_closing_gu)) {
                        int32_t e = cP.internal[5] + cP.ninio + cP.mismatch_23i[t1][s_i1][s_j1] +
                                    cP.mismatch_23i[d_rev_pair[t2]][seq[q + 1]][seq[p - 1]] + inner;
                        lane_best = min(lane_best, e);
                    }
                }
            }

            /* Generic internal loops u1 >= 2, u2 >= 2, 6 <= u1+u2 <= 30 (100% coalesced!) */
            if (max_u >= 6) {
                int32_t gbest = VRNA_INF;
                int u1_max = max_u - 2;
                if (u1_max > 28) u1_max = 28;
                for (int u1 = 2; u1 <= u1_max; ++u1) {
                    int p = i + 1 + u1;
                    int u2_min = (u1 == 2) ? 4 : (u1 == 3 ? 3 : 2);
                    int u2_max = max_u - u1;
                    if (u2_max < u2_min) continue;
                    int cnt = u2_max - u2_min + 1;
                    if (lane < cnt) {
                        int q_lo = j - 1 - u2_max;
                        int32_t v = C_mmi[p * stride + q_lo + lane] + cP.size_ninio_rev[u1 * 32 + (30 - u2_max) + lane];
                        gbest = min(gbest, v);
                    }
                }
                if (gbest < VRNA_INF) {
                    lane_best = min(lane_best, gbest + cP.mismatch_i[t1][s_i1][s_j1]);
                }
            }
        }

        lane_best = warp_min_i32(lane_best);
        if (lane == 0) {
            int32_t cij = min(lane_best, best_stack);
            c_use_val = cP.no_lp ? best_stack : cij;
            C[idx] = cij;
            if (cP.no_lp) C_use[idx] = c_use_val;
            if (c_use_val < VRNA_INF && can_c && i > 0 && j + 1 < n) {
                C_mmi[idx] = c_use_val + cP.mismatch_i[d_rev_pair[t1]][seq[j + 1]][seq[i - 1]];
            } else {
                C_mmi[idx] = VRNA_INF;
            }
        }
    } else if (lane == 0) {
        C[idx] = VRNA_INF;
        if (cP.no_lp) C_use[idx] = VRNA_INF;
        C_mmi[idx] = VRNA_INF;
    }

    /* 100% coalesced warp-cooperative FM2[i, j] = min_k (FM[i, k] + FM1_T[j, k+1])! */
    int32_t sp = VRNA_INF;
    if (span >= 2 * (TURN + 1) + 1) {
        int k_start = i + TURN + 1;
        int k_end = j - TURN - 1;
        const int32_t * __restrict__ rfm = FM + i * stride;
        const int32_t * __restrict__ rfm1t = FM1_T + j * stride;
        int k = k_start + lane;
        for (; k + 96 < k_end; k += 128) {
            sp = min(sp, rfm[k]      + rfm1t[k + 1]);
            sp = min(sp, rfm[k + 32] + rfm1t[k + 33]);
            sp = min(sp, rfm[k + 64] + rfm1t[k + 65]);
            sp = min(sp, rfm[k + 96] + rfm1t[k + 97]);
        }
        for (; k < k_end; k += 32) {
            sp = min(sp, rfm[k] + rfm1t[k + 1]);
        }
    }
    sp = warp_min_i32(sp);

    if (lane == 0) {
        int32_t f1 = (j > i + TURN + 1) ? FM1_T[(j - 1) * stride + i] : VRNA_INF;
        if (f1 < VRNA_INF) f1 += cP.ml_base;
        if (t1 != 0 && c_use_val < VRNA_INF) {
            uint8_t s5 = (i > 0) ? seq[i - 1] : (cP.circ ? seq[n - 1] : 0);
            uint8_t s3 = (j + 1 < n) ? seq[j + 1] : (cP.circ ? seq[0] : 0);
            int32_t e = c_use_val + d_e_ml_stem(t1, s5, s3);
            if (e < f1) f1 = e;
        }
        FM1_T[j * stride + i] = f1;
        FM2[idx] = sp;
        int32_t fm_ij = min(f1, sp);
        if (i + 1 < j) {
            int32_t dn = FM[(i + 1) * stride + j];
            if (dn < VRNA_INF && dn + cP.ml_base < fm_ij) fm_ij = dn + cP.ml_base;
        }
        FM[idx] = fm_ij;
    }
}

/* Exact iterative traceback matching CPU fold.rs tie-breaking 100% byte-for-byte. */
__device__ void mfe_traceback_1t(
    int n, int stride,
    const uint8_t * __restrict__ seq,
    const int32_t * __restrict__ C,
    const int32_t * __restrict__ C_use,
    const int32_t * __restrict__ FM,
    const int32_t * __restrict__ FM1_T,
    const int32_t * __restrict__ FM2,
    int32_t * __restrict__ F_buf,
    int32_t * __restrict__ out_energy,
    uint8_t * __restrict__ out_db)
{
    for (int k = 0; k < n; ++k) out_db[k] = '.';
    if (n < TURN + 2) { *out_energy = 0; return; }

    int32_t energy_dcal = 0;
    int circ_kind = 0, cp1 = 0, cq1 = 0, cp2 = 0, cq2 = 0;

    if (!cP.circ) {
        for (int j = 0; j < n; ++j) {
            int32_t best = (j > 0) ? F_buf[j - 1] : 0;
            uint8_t s3 = (j + 1 < n) ? seq[j + 1] : 0;
            int i_lim = j - TURN;
            for (int i = 0; i < i_lim; ++i) {
                int32_t cv = C_use[i * stride + j];
                if (cv < VRNA_INF) {
                    uint8_t t = d_pair_type(seq[i], seq[j], cP.no_gu);
                    if (t != 0) {
                        uint8_t s5 = (i > 0) ? seq[i - 1] : 0;
                        int32_t prev = (i > 0) ? F_buf[i - 1] : 0;
                        int32_t e = prev + cv + d_e_ext_stem(t, s5, s3);
                        if (e < best) best = e;
                    }
                }
            }
            F_buf[j] = best;
        }
        energy_dcal = F_buf[n - 1];
    } else {
        energy_dcal = 0;
        for (int p = 0; p < n; ++p) {
            for (int q = p + TURN + 1; q < n; ++q) {
                int32_t cv = C_use[p * stride + q];
                if (cv >= VRNA_INF || n - (q - p + 1) < TURN) continue;
                uint8_t t = d_pair_type(seq[p], seq[q], cP.no_gu);
                if (!d_can_close(t, cP.no_closing_gu)) continue;
                int32_t e = cv + d_e_hairpin_circ(seq, n, p, q, d_rev_pair[t]);
                if (e < energy_dcal) { energy_dcal = e; circ_kind = 1; cp1 = p; cq1 = q; }
            }
        }
        int p1_max = MAXLOOP < (n - 1) ? MAXLOOP : (n - 1);
        for (int p1 = 0; p1 <= p1_max; ++p1) {
            for (int q2_inv = 0; q2_inv <= MAXLOOP - p1 && q2_inv < n; ++q2_inv) {
                int q2 = n - 1 - q2_inv;
                if (q2 <= p1 + 2 * (TURN + 1)) continue;
                int u2 = p1 + q2_inv;
                int max_u1 = MAXLOOP - u2;
                for (int q1 = p1 + TURN + 1; q1 < q2; ++q1) {
                    int32_t cv1 = C_use[p1 * stride + q1];
                    if (cv1 >= VRNA_INF) continue;
                    uint8_t t1 = d_pair_type(seq[p1], seq[q1], cP.no_gu);
                    uint8_t rt1 = d_rev_pair[t1];
                    int p2_hi = q1 + 1 + max_u1;
                    if (p2_hi > q2 - TURN - 1) p2_hi = q2 - TURN - 1;
                    for (int p2 = q1 + 1; p2 <= p2_hi; ++p2) {
                        int32_t cv2 = C_use[p2 * stride + q2];
                        if (cv2 >= VRNA_INF) continue;
                        uint8_t t2 = d_pair_type(seq[p2], seq[q2], cP.no_gu);
                        int u1 = p2 - q1 - 1;
                        if (u1 + u2 > 0 && (!d_can_close(t1, cP.no_closing_gu) || !d_can_close(t2, cP.no_closing_gu))) continue;
                        int32_t el = d_e_loop_int(rt1, t2, u1, u2, seq[(q1 + 1) % n], seq[(p1 + n - 1) % n], seq[(p2 + n - 1) % n], seq[(q2 + 1) % n]);
                        int32_t e = cv1 + cv2 + el;
                        if (e < energy_dcal) { energy_dcal = e; circ_kind = 2; cp1 = p1; cq1 = q1; cp2 = p2; cq2 = q2; }
                    }
                }
            }
        }
        for (int k = TURN + 1; k < n - 2 * (TURN + 1); ++k) {
            int32_t l = FM[0 * stride + k];
            int32_t r = FM2[(k + 1) * stride + (n - 1)];
            if (l < VRNA_INF && r < VRNA_INF) {
                int32_t e = cP.ml_closing + l + r;
                if (e < energy_dcal) { energy_dcal = e; circ_kind = 3; cp1 = k; }
            }
        }
    }

    *out_energy = energy_dcal;
    if (!cP.circ && energy_dcal >= 0 && F_buf[n - 1] == 0) return;

    struct Frame { int16_t i; int16_t j; uint8_t kind; };
    Frame stk[2048];
    int top = 0;

    if (cP.circ) {
        if (circ_kind == 1) stk[top++] = {(int16_t)cp1, (int16_t)cq1, (uint8_t)(cP.no_lp ? 1 : 0)};
        else if (circ_kind == 2) {
            uint8_t knd = (cP.no_lp && ((cp2 - cq1 - 1) + (n - 1 - cq2) + cp1 > 0)) ? 1 : 0;
            stk[top++] = {(int16_t)cp2, (int16_t)cq2, knd};
            stk[top++] = {(int16_t)cp1, (int16_t)cq1, knd};
        } else if (circ_kind == 3) {
            stk[top++] = {(int16_t)(cp1 + 1), (int16_t)(n - 1), 2};
            stk[top++] = {0, (int16_t)cp1, 3};
        }
    } else {
        int j = n - 1;
        while (j > 0) {
            int32_t target = F_buf[j];
            if (F_buf[j - 1] == target) { --j; continue; }
            uint8_t s3 = (j + 1 < n) ? seq[j + 1] : 0;
            int i_lim = j - TURN;
            bool found = false;
            for (int i = 0; i < i_lim; ++i) {
                uint8_t t = d_pair_type(seq[i], seq[j], cP.no_gu);
                if (t != 0 && C_use[i * stride + j] < VRNA_INF) {
                    uint8_t s5 = (i > 0) ? seq[i - 1] : 0;
                    int32_t prev = (i > 0) ? F_buf[i - 1] : 0;
                    if (prev + C_use[i * stride + j] + d_e_ext_stem(t, s5, s3) == target) {
                        if (top < 2047) stk[top++] = {(int16_t)i, (int16_t)j, (uint8_t)(cP.no_lp ? 1 : 0)};
                        if (i == 0) { j = 0; found = true; break; }
                        j = i - 1; found = true; break;
                    }
                }
            }
            if (!found) break;
        }
    }

    while (top > 0) {
        Frame fr = stk[--top];
        int i = fr.i, j = fr.j;
        if (fr.kind == 0 || fr.kind == 1) {
            bool must_stack = (fr.kind == 1);
            out_db[i] = '('; out_db[j] = ')';
            uint8_t t1 = d_pair_type(seq[i], seq[j], cP.no_gu);
            int32_t target = must_stack ? C_use[i * stride + j] : C[i * stride + j];
            bool done = false;
            if (j - i >= TURN + 3) {
                int p = i + 1, q = j - 1;
                uint8_t t2 = d_pair_type(seq[p], seq[q], cP.no_gu);
                if (t2 != 0 && C[p * stride + q] < VRNA_INF && cP.stack[t1][t2] + C[p * stride + q] == target) {
                    if (top < 2047) stk[top++] = {(int16_t)p, (int16_t)q, 0};
                    done = true;
                }
            }
            if (done || must_stack) continue;
            if (d_can_close(t1, cP.no_closing_gu) && d_e_hairpin(seq, i, j, t1) == target) continue;
            int max_u = (j - i) - (TURN + 3);
            if (max_u > MAXLOOP) max_u = MAXLOOP;
            if (d_can_close(t1, cP.no_closing_gu)) {
                for (int u1 = 0; u1 <= max_u && !done; ++u1) {
                    int p = i + 1 + u1;
                    for (int u2 = 0; u2 <= max_u - u1; ++u2) {
                        if (u1 == 0 && u2 == 0) continue;
                        int q = j - 1 - u2;
                        int32_t inner = C_use[p * stride + q];
                        if (inner >= VRNA_INF) continue;
                        uint8_t t2 = d_pair_type(seq[p], seq[q], cP.no_gu);
                        if (!d_can_close(t2, cP.no_closing_gu)) continue;
                        int32_t e = d_e_loop_int(t1, t2, u1, u2, seq[i + 1], seq[j - 1], seq[p - 1], seq[q + 1]) + inner;
                        if (e == target) {
                            if (top < 2047) stk[top++] = {(int16_t)p, (int16_t)q, (uint8_t)(cP.no_lp ? 1 : 0)};
                            done = true; break;
                        }
                    }
                }
            }
            if (!done && top < 2047) stk[top++] = {(int16_t)(i + 1), (int16_t)(j - 1), 2};
        } else if (fr.kind == 2) {
            int32_t target = FM2[i * stride + j];
            int k_start = i + TURN + 1, k_end = j - TURN - 1;
            for (int k = k_start; k < k_end; ++k) {
                int32_t l = FM[i * stride + k], r = FM1_T[j * stride + (k + 1)];
                if (l < VRNA_INF && r < VRNA_INF && l + r == target) {
                    if (top < 2046) {
                        stk[top++] = {(int16_t)(k + 1), (int16_t)j, 4};
                        stk[top++] = {(int16_t)i, (int16_t)k, 3};
                    }
                    break;
                }
            }
        } else if (fr.kind == 3) {
            int32_t target = FM[i * stride + j];
            if (FM1_T[j * stride + i] == target) {
                if (top < 2047) stk[top++] = {(int16_t)i, (int16_t)j, 4};
            } else if (i + 1 < j && FM[(i + 1) * stride + j] + cP.ml_base == target) {
                if (top < 2047) stk[top++] = {(int16_t)(i + 1), (int16_t)j, 3};
            } else if (FM2[i * stride + j] == target) {
                if (top < 2047) stk[top++] = {(int16_t)i, (int16_t)j, 2};
            }
        } else if (fr.kind == 4) {
            int jj = j;
            while (jj > i + TURN) {
                int32_t target = FM1_T[jj * stride + i];
                if (jj > i + TURN + 1 && FM1_T[(jj - 1) * stride + i] < VRNA_INF &&
                    FM1_T[(jj - 1) * stride + i] + cP.ml_base == target) {
                    --jj; continue;
                }
                uint8_t t = d_pair_type(seq[i], seq[jj], cP.no_gu);
                if (t != 0 && C_use[i * stride + jj] < VRNA_INF) {
                    uint8_t s5 = (i > 0) ? seq[i - 1] : (cP.circ ? seq[n - 1] : 0);
                    uint8_t s3 = (jj + 1 < n) ? seq[jj + 1] : (cP.circ ? seq[0] : 0);
                    if (C_use[i * stride + jj] + d_e_ml_stem(t, s5, s3) == target) {
                        if (top < 2047) stk[top++] = {(int16_t)i, (int16_t)jj, (uint8_t)(cP.no_lp ? 1 : 0)};
                        break;
                    }
                }
                --jj;
            }
        }
    }
}

/* Kernel A: 1 threadblock (8 warps = 256 threads) per RNA — 100% coalesced warp-cooperative! */
__global__ void vrna_mfe_batch_kernel(
    int num_seqs,
    const uint8_t * __restrict__ seqs_concat,
    const int32_t * __restrict__ offsets,
    const int64_t * __restrict__ mat_offsets,
    int32_t * __restrict__ workspace,
    int32_t * __restrict__ out_energies,
    uint8_t * __restrict__ out_structs)
{
    int sid = blockIdx.x;
    if (sid >= num_seqs) return;
    int off = offsets[sid];
    int n = offsets[sid + 1] - off;
    if (n <= 0) return;
    int stride = n;

    extern __shared__ uint8_t s_seq[];
    for (int k = threadIdx.x; k < n; k += blockDim.x) s_seq[k] = seqs_concat[off + k];
    __syncthreads();

    int64_t msize = (int64_t)n * (int64_t)stride;
    int32_t *base = workspace + mat_offsets[sid];
    int32_t *C     = base;
    int32_t *C_mmi = base + 1 * msize;
    int32_t *FM    = base + 2 * msize;
    int32_t *FM1_T = base + 3 * msize;
    int32_t *FM2   = base + 4 * msize;
    int32_t *C_use = cP.no_lp ? (base + 5 * msize) : C;
    int32_t *F_buf = base + (cP.no_lp ? 6 : 5) * msize;

    int64_t init_cnt = (int64_t)(cP.no_lp ? 6 : 5) * msize;
    for (int64_t k = threadIdx.x; k < init_cnt; k += blockDim.x) base[k] = VRNA_INF;
    __syncthreads();

    int warp_id = threadIdx.x >> 5;
    int lane    = threadIdx.x & 31;
    int n_warps = blockDim.x >> 5;

    for (int span = TURN + 1; span < n; ++span) {
        int count = n - span;
        for (int i = warp_id; i < count; i += n_warps) {
            mfe_compute_cell_warp(i, i + span, n, stride, lane, s_seq, C, C_use, C_mmi, FM, FM1_T, FM2);
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        mfe_traceback_1t(n, stride, s_seq, C, C_use, FM, FM1_T, FM2, F_buf, &out_energies[sid], out_structs + off);
    }
}

/* Kernel B: Multi-block warp-cooperative anti-diagonal kernel for long single/few RNAs (L >= 512)! */
__global__ void vrna_mfe_long_diag_kernel(
    int n, int stride, int span,
    const uint8_t * __restrict__ seq,
    int32_t * __restrict__ C,
    int32_t * __restrict__ C_use,
    int32_t * __restrict__ C_mmi,
    int32_t * __restrict__ FM,
    int32_t * __restrict__ FM1_T,
    int32_t * __restrict__ FM2)
{
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane    = threadIdx.x & 31;
    int i = warp_id;
    int j = i + span;
    if (j >= n) return;
    mfe_compute_cell_warp(i, j, n, stride, lane, seq, C, C_use, C_mmi, FM, FM1_T, FM2);
}

__global__ void vrna_mfe_long_init_kernel(int32_t *buf, int64_t n_elems) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_elems) buf[idx] = VRNA_INF;
}

__global__ void vrna_mfe_long_tb_kernel(
    int n, int stride,
    const uint8_t * __restrict__ seq,
    const int32_t * __restrict__ C,
    const int32_t * __restrict__ C_use,
    const int32_t * __restrict__ FM,
    const int32_t * __restrict__ FM1_T,
    const int32_t * __restrict__ FM2,
    int32_t * __restrict__ F_buf,
    int32_t * __restrict__ out_e,
    uint8_t * __restrict__ out_db)
{
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        mfe_traceback_1t(n, stride, seq, C, C_use, FM, FM1_T, FM2, F_buf, out_e, out_db);
    }
}

/* ==================== Fast Precomputed-Exp McCaskill Partition Function GPU Kernel ==================== */

__device__ __forceinline__ double d_pf_ext_stem_fast(const PfExpDev *E, uint8_t t, uint8_t s5, uint8_t s3, int d_pf) {
    double w = (t > 2) ? E->exp_term_au : 1.0;
    if (d_pf == 2) {
        if (s5 != 0 && s3 != 0) w *= E->exp_mismatch_ext[t][s5][s3];
        else if (s5 != 0) w *= E->exp_dangle5[t][s5];
        else if (s3 != 0) w *= E->exp_dangle3[t][s3];
    }
    return w;
}

__device__ __forceinline__ double d_pf_ml_stem_fast(const PfExpDev *E, uint8_t t, uint8_t s5, uint8_t s3, int d_pf) {
    double w = E->exp_ml_intern * ((t > 2) ? E->exp_term_au : 1.0);
    if (d_pf == 2) {
        if (s5 != 0 && s3 != 0) w *= E->exp_mismatch_m[t][s5][s3];
        else if (s5 != 0) w *= E->exp_dangle5[t][s5];
        else if (s3 != 0) w *= E->exp_dangle3[t][s3];
    }
    return w;
}

__device__ __forceinline__ double d_dot_f64_8lane(const double *a, const double *b, int len) {
    double acc[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    int k = 0;
    for (; k + 8 <= len; k += 8) {
        acc[0] = __dadd_rn(acc[0], __dmul_rn(a[k + 0], b[k + 0]));
        acc[1] = __dadd_rn(acc[1], __dmul_rn(a[k + 1], b[k + 1]));
        acc[2] = __dadd_rn(acc[2], __dmul_rn(a[k + 2], b[k + 2]));
        acc[3] = __dadd_rn(acc[3], __dmul_rn(a[k + 3], b[k + 3]));
        acc[4] = __dadd_rn(acc[4], __dmul_rn(a[k + 4], b[k + 4]));
        acc[5] = __dadd_rn(acc[5], __dmul_rn(a[k + 5], b[k + 5]));
        acc[6] = __dadd_rn(acc[6], __dmul_rn(a[k + 6], b[k + 6]));
        acc[7] = __dadd_rn(acc[7], __dmul_rn(a[k + 7], b[k + 7]));
    }
    double tail = 0.0;
    for (; k < len; ++k) tail = __dadd_rn(tail, __dmul_rn(a[k], b[k]));
    double s04 = __dadd_rn(acc[0], acc[4]);
    double s15 = __dadd_rn(acc[1], acc[5]);
    double s26 = __dadd_rn(acc[2], acc[6]);
    double s37 = __dadd_rn(acc[3], acc[7]);
    return __dadd_rn(__dadd_rn(__dadd_rn(s04, s26), __dadd_rn(s15, s37)), tail);
}

__device__ __forceinline__ double d_pf_int_fast(
    const PfExpDev *E, const double *scale,
    uint8_t t1, uint8_t t2, int u1, int u2,
    uint8_t s_i1, uint8_t s_j1, uint8_t s_p1, uint8_t s_q1)
{
    int usum = u1 + u2;
    double sc = scale[usum + 2];
    if (usum == 0) return E->exp_stack[t1][t2] * sc;
    uint8_t rt2 = d_rev_pair[t2];
    if (u1 == 0 || u2 == 0) {
        if (usum == 1) return E->exp_bulge[1] * E->exp_stack[t1][t2] * sc;
        double w = E->exp_bulge[usum] * sc;
        if (t1 > 2) w *= E->exp_term_au;
        if (t2 > 2) w *= E->exp_term_au;
        return w;
    }
    if (u1 == 1 && u2 == 1) {
        int idx = (((t1 - 1) * 6 + (t2 - 1)) * 4 + (s_i1 - 1)) * 4 + (s_j1 - 1);
        return E->exp_int11[idx] * sc;
    }
    if (u1 == 1 && u2 == 2) {
        int idx = ((((t1 - 1) * 6 + (t2 - 1)) * 4 + (s_i1 - 1)) * 4 + (s_j1 - 1)) * 4 + (s_q1 - 1);
        return E->exp_int21[idx] * sc;
    }
    if (u1 == 2 && u2 == 1) {
        uint8_t rt1 = d_rev_pair[t1];
        int idx = ((((rt2 - 1) * 6 + (rt1 - 1)) * 4 + (s_j1 - 1)) * 4 + (s_p1 - 1)) * 4 + (s_i1 - 1);
        return E->exp_int21[idx] * sc;
    }
    if (u1 == 2 && u2 == 2) {
        int idx = (((((t1 - 1) * 6 + (t2 - 1)) * 4 + (s_i1 - 1)) * 4 + (s_p1 - 1)) * 4 + (s_q1 - 1)) * 4 + (s_j1 - 1);
        return E->exp_int22[idx] * sc;
    }
    double base_sc = E->exp_size_ninio_rev[u1 * 32 + (30 - u2)] * sc;
    if (u1 == 1 || u2 == 1)
        return base_sc * E->exp_mismatch_1ni[t1][s_i1][s_j1] * E->exp_mismatch_1ni[rt2][s_q1][s_p1];
    if (usum == 5)
        return base_sc * E->exp_mismatch_23i[t1][s_i1][s_j1] * E->exp_mismatch_23i[rt2][s_q1][s_p1];
    return base_sc * E->exp_mismatch_i[t1][s_i1][s_j1] * E->exp_mismatch_i[rt2][s_q1][s_p1];
}

__global__ void vrna_pf_batch_kernel(
    const PfExpDev * __restrict__ E,
    int num_seqs,
    const uint8_t * __restrict__ seqs_concat,
    const int32_t * __restrict__ offsets,
    const int32_t * __restrict__ mfe_energies,
    const int64_t * __restrict__ mat_offsets,
    double * __restrict__ workspace,
    double * __restrict__ out_ens_kcal,
    double * __restrict__ out_cdist,
    double * __restrict__ out_div,
    uint8_t * __restrict__ out_summary,
    uint8_t * __restrict__ out_centroid)
{
    int sid = blockIdx.x;
    if (sid >= num_seqs) return;
    int off = offsets[sid];
    int n = offsets[sid + 1] - off;
    if (n < TURN + 2) {
        if (threadIdx.x == 0) {
            out_ens_kcal[sid] = 0.0;
            out_cdist[sid] = 0.0;
            out_div[sid] = 0.0;
            for (int k = 0; k < n; ++k) { out_summary[off + k] = '.'; out_centroid[off + k] = '.'; }
        }
        return;
    }

    int stride = n;
    int64_t msize = (int64_t)n * (int64_t)stride;
    double *base = workspace + mat_offsets[sid];
    double *Qb     = base;
    double *Qb_mmi = base + 1 * msize;
    double *Qm     = base + 2 * msize;
    double *Qm_T   = base + 3 * msize;
    double *Qm1_T  = base + 4 * msize;
    double *Q1     = base + 5 * msize;
    double *Qm2    = base + 6 * msize;
    double *W_out  = base + 7 * msize;
    double *R_ne_T = base + 8 * msize;
    double *R_an_T = base + 9 * msize;
    double *W_in   = cP.no_lp ? (base + 10 * msize) : nullptr;
    double *Qb_use = cP.no_lp ? (base + 11 * msize) : Qb;
    double *aux    = base + (cP.no_lp ? 12 : 10) * msize;
    int sc_len = (n + 2 > 34) ? (n + 2) : 34;
    double *scale  = aux;
    double *q_pref = scale + sc_len;
    double *q_suff = q_pref + (n + 1);
    double *w_crow = q_suff + (n + 1);
    double *l_emp  = w_crow + n;
    double *p_left = l_emp + n;
    double *p_rgt  = p_left + n;

    int64_t zero_cnt = (int64_t)(cP.no_lp ? 12 : 10) * msize;
    for (int64_t k = threadIdx.x; k < zero_cnt; k += blockDim.x) base[k] = 0.0;

    extern __shared__ uint8_t s_seq[];
    for (int k = threadIdx.x; k < n; k += blockDim.x) s_seq[k] = seqs_concat[off + k];

    __shared__ double s_log_pf_scale;
    __shared__ double s_ml_step;
    if (threadIdx.x == 0) {
        double mfe_kcal = (double)mfe_energies[sid] / 100.0;
        double m = mfe_kcal < 0.0 ? mfe_kcal : 0.0;
        double pfs = exp(-1.07 * m / ((double)n * cP.kt_kcal));
        if (pfs < 1.0) pfs = 1.0;
        s_log_pf_scale = log(pfs);
        scale[0] = 1.0;
        double inv = 1.0 / pfs;
        for (int k = 1; k < sc_len; ++k) scale[k] = scale[k - 1] * inv;
        s_ml_step = E->exp_ml_base * scale[1];
        for (int k = 0; k < n; ++k) { l_emp[k] = 0.0; p_left[k] = 0.0; p_rgt[k] = 0.0; }
    }
    __syncthreads();

    double ml_step = s_ml_step;
    double exp_ml_close = E->exp_ml_close;
    int d_pf = (cP.dangles == 0) ? 0 : 2;
    double kt_dcal = cP.kt_dcal;

    /* Inside anti-diagonal sweep with ZERO inner-loop exp() calls + Qb_mmi generic fast path! */
    for (int span = TURN + 1; span < n; ++span) {
        int count = n - span;
        for (int i = threadIdx.x; i < count; i += blockDim.x) {
            int j = i + span;
            int idx = i * stride + j;
            uint8_t t1 = (cP.max_bp_span < 0 || (span + 1) <= cP.max_bp_span)
                             ? d_pair_type(s_seq[i], s_seq[j], cP.no_gu)
                             : 0;
            double qu = 0.0;
            if (t1 != 0) {
                double q_stack = 0.0;
                if (span >= TURN + 3) {
                    double inner = Qb[(i + 1) * stride + (j - 1)];
                    if (inner > 0.0) {
                        uint8_t t2 = d_pair_type(s_seq[i + 1], s_seq[j - 1], cP.no_gu);
                        if (t2 != 0) q_stack = inner * E->exp_stack[t1][t2] * scale[2];
                    }
                }
                double q_loop = 0.0;
                if (d_can_close(t1, cP.no_closing_gu)) {
                    int32_t hp_e = d_e_hairpin(s_seq, i, j, t1);
                    q_loop += exp(-(double)hp_e / kt_dcal) * scale[span + 1];

                    int max_u = span - (TURN + 3);
                    if (max_u > MAXLOOP) max_u = MAXLOOP;
                    if (max_u >= 1) {
                        uint8_t s_i1 = s_seq[i + 1], s_j1 = s_seq[j - 1];
                        /* Bulges (u1=0 or u2=0) */
                        for (int u = 1; u <= max_u; ++u) {
                            /* left bulge */
                            int p = i + 1 + u, qb = j - 1;
                            double in_l = Qb_use[p * stride + qb];
                            if (in_l > 0.0) {
                                uint8_t t2 = d_pair_type(s_seq[p], s_seq[qb], cP.no_gu);
                                if (d_can_close(t2, cP.no_closing_gu))
                                    q_loop += in_l * d_pf_int_fast(E, scale, t1, t2, u, 0, s_i1, s_j1, 0, 0);
                            }
                            /* right bulge */
                            int pb = i + 1, q = j - 1 - u;
                            double in_r = Qb_use[pb * stride + q];
                            if (in_r > 0.0) {
                                uint8_t t2 = d_pair_type(s_seq[pb], s_seq[q], cP.no_gu);
                                if (d_can_close(t2, cP.no_closing_gu))
                                    q_loop += in_r * d_pf_int_fast(E, scale, t1, t2, 0, u, s_i1, s_j1, 0, 0);
                            }
                        }
                        /* u1 == 1 and u2 == 1 and 2x2/2x3/3x2 */
                        if (max_u >= 2) {
                            int p = i + 2;
                            for (int u2 = 1; u2 <= max_u - 1; ++u2) {
                                int q = j - 1 - u2;
                                double inner = Qb_use[p * stride + q];
                                if (inner > 0.0) {
                                    uint8_t t2 = d_pair_type(s_seq[p], s_seq[q], cP.no_gu);
                                    if (d_can_close(t2, cP.no_closing_gu))
                                        q_loop += inner * d_pf_int_fast(E, scale, t1, t2, 1, u2, s_i1, s_j1, s_seq[p - 1], s_seq[q + 1]);
                                }
                            }
                        }
                        if (max_u >= 3) {
                            int q = j - 2;
                            for (int u1 = 2; u1 <= max_u - 1; ++u1) {
                                int p = i + 1 + u1;
                                double inner = Qb_use[p * stride + q];
                                if (inner > 0.0) {
                                    uint8_t t2 = d_pair_type(s_seq[p], s_seq[q], cP.no_gu);
                                    if (d_can_close(t2, cP.no_closing_gu))
                                        q_loop += inner * d_pf_int_fast(E, scale, t1, t2, u1, 1, s_i1, s_j1, s_seq[p - 1], s_seq[q + 1]);
                                }
                            }
                        }
                        if (max_u >= 4) {
                            int p = i + 3, q = j - 3;
                            double inner = Qb_use[p * stride + q];
                            if (inner > 0.0) {
                                uint8_t t2 = d_pair_type(s_seq[p], s_seq[q], cP.no_gu);
                                if (d_can_close(t2, cP.no_closing_gu))
                                    q_loop += inner * d_pf_int_fast(E, scale, t1, t2, 2, 2, s_i1, s_j1, s_seq[p - 1], s_seq[q + 1]);
                            }
                        }
                        if (max_u >= 5) {
                            int pairs23[2][2] = {{2, 3}, {3, 2}};
                            for (int m = 0; m < 2; ++m) {
                                int u1 = pairs23[m][0], u2 = pairs23[m][1];
                                int p = i + 1 + u1, q = j - 1 - u2;
                                double inner = Qb_use[p * stride + q];
                                if (inner > 0.0) {
                                    uint8_t t2 = d_pair_type(s_seq[p], s_seq[q], cP.no_gu);
                                    if (d_can_close(t2, cP.no_closing_gu))
                                        q_loop += inner * d_pf_int_fast(E, scale, t1, t2, u1, u2, s_i1, s_j1, s_seq[p - 1], s_seq[q + 1]);
                                }
                            }
                        }
                        /* Generic u1 >= 2, u2 >= 2, 6 <= u1+u2 <= 30 using precomputed Qb_mmi! */
                        if (max_u >= 6) {
                            double gsum = 0.0;
                            int u1_max = max_u - 2;
                            if (u1_max > 28) u1_max = 28;
                            for (int u1 = 2; u1 <= u1_max; ++u1) {
                                int p = i + 1 + u1;
                                int u2_min = (u1 == 2) ? 4 : (u1 == 3 ? 3 : 2);
                                int u2_max = max_u - u1;
                                if (u2_max < u2_min) continue;
                                const double *qp = Qb_mmi + p * stride;
                                const double *sn = E->exp_size_ninio_rev + u1 * 32;
                                for (int u2 = u2_min; u2 <= u2_max; ++u2) {
                                    double v = qp[j - 1 - u2];
                                    if (v > 0.0) gsum += v * sn[30 - u2] * scale[u1 + u2 + 2];
                                }
                            }
                            q_loop += gsum * E->exp_mismatch_i[t1][s_i1][s_j1];
                        }
                    }
                    if (span >= 2 * (TURN + 2) + 1) {
                        double q2 = Qm2[(i + 1) * stride + (j - 1)];
                        if (q2 > 0.0) {
                            q_loop += q2 * exp_ml_close * d_pf_ml_stem_fast(E, d_rev_pair[t1], s_seq[j - 1], s_seq[i + 1], d_pf) * scale[2];
                        }
                    }
                }
                double qtot = q_loop + q_stack;
                qu = cP.no_lp ? q_stack : qtot;
                Qb[idx] = qtot;
                if (cP.no_lp) Qb_use[idx] = qu;
                if (qu > 0.0 && d_can_close(t1, cP.no_closing_gu) && i > 0 && j + 1 < n) {
                    Qb_mmi[idx] = qu * E->exp_mismatch_i[d_rev_pair[t1]][s_seq[j + 1]][s_seq[i - 1]];
                }
            }
            double v_qm1 = (j > i + TURN + 1) ? (Qm1_T[(j - 1) * stride + i] * ml_step) : 0.0;
            if (t1 != 0 && qu > 0.0) {
                uint8_t s5 = (i > 0) ? s_seq[i - 1] : 0;
                uint8_t s3 = (j + 1 < n) ? s_seq[j + 1] : 0;
                v_qm1 += qu * d_pf_ml_stem_fast(E, t1, s5, s3, d_pf);
            }
            Qm1_T[j * stride + i] = v_qm1;
            double v_q1 = v_qm1 + ((i + 1 < j) ? (Q1[(i + 1) * stride + j] * ml_step) : 0.0);
            Q1[idx] = v_q1;

            double v_qm2 = 0.0;
            if (span >= 2 * (TURN + 1) + 1) {
                int k_start = i + TURN + 1, k_end = j - TURN - 1;
                if (k_end > k_start) {
                    v_qm2 = d_dot_f64_8lane(Qm + i * stride + k_start, Qm1_T + j * stride + (k_start + 1), k_end - k_start);
                }
            }
            Qm2[idx] = v_qm2;
            double v_qm = v_q1 + v_qm2;
            Qm[idx] = v_qm;
            Qm_T[j * stride + i] = v_qm;
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        q_pref[0] = 1.0;
        for (int j = 0; j < n; ++j) {
            double sum = q_pref[j] * scale[1];
            uint8_t s3 = (j + 1 < n) ? s_seq[j + 1] : 0;
            for (int i = 0; i < j - TURN; ++i) {
                double qv = Qb_use[i * stride + j];
                if (qv > 0.0) {
                    uint8_t t = d_pair_type(s_seq[i], s_seq[j], cP.no_gu);
                    sum += q_pref[i] * qv * d_pf_ext_stem_fast(E, t, (i > 0) ? s_seq[i - 1] : 0, s3, d_pf);
                }
            }
            q_pref[j + 1] = sum;
        }
        q_suff[n] = 1.0;
        for (int i = n - 1; i >= 0; --i) {
            double sum = q_suff[i + 1] * scale[1];
            uint8_t s5 = (i > 0) ? s_seq[i - 1] : 0;
            for (int j = i + TURN + 1; j < n; ++j) {
                double qv = Qb_use[i * stride + j];
                if (qv > 0.0) {
                    uint8_t t = d_pair_type(s_seq[i], s_seq[j], cP.no_gu);
                    sum += qv * d_pf_ext_stem_fast(E, t, s5, (j + 1 < n) ? s_seq[j + 1] : 0, d_pf) * q_suff[j + 1];
                }
            }
            q_suff[i] = sum;
        }
    }
    __syncthreads();

    for (int idx_flat = threadIdx.x; idx_flat < n * n; idx_flat += blockDim.x) {
        int i = idx_flat / n, j = idx_flat % n;
        if (j > i + TURN && Qb_use[i * stride + j] > 0.0) {
            uint8_t t = d_pair_type(s_seq[i], s_seq[j], cP.no_gu);
            W_out[i * stride + j] = q_pref[i] * d_pf_ext_stem_fast(E, t, (i > 0) ? s_seq[i - 1] : 0, (j + 1 < n) ? s_seq[j + 1] : 0, d_pf) * q_suff[j + 1];
        }
    }
    __syncthreads();

    /* Outside sweep with precomputed Boltzmann tables (ZERO exp() calls!) */
    for (int i = 0; i < n; ++i) {
        if (i > 0) {
            const double *qm_row_t = Qm_T + (i - 1) * stride;
            for (int j = i + TURN + 1 + threadIdx.x; j < n; j += blockDim.x) {
                double le = l_emp[j] * ml_step + R_ne_T[j * stride + (i - 1)];
                l_emp[j] = le;
                if (Qb_use[i * stride + j] <= 0.0) continue;
                double ml_w = le;
                if (i >= 2) ml_w += d_dot_f64_8lane(qm_row_t + 1, R_an_T + j * stride, i - 1);
                if (ml_w > 0.0) {
                    uint8_t t = d_pair_type(s_seq[i], s_seq[j], cP.no_gu);
                    W_out[i * stride + j] += ml_w * d_pf_ml_stem_fast(E, t, s_seq[i - 1], (j + 1 < n) ? s_seq[j + 1] : 0, d_pf);
                }
            }
            __syncthreads();
        }

        for (int j = threadIdx.x; j < n; j += blockDim.x) w_crow[j] = 0.0;
        __syncthreads();

        for (int j = i + TURN + 1 + threadIdx.x; j < n; j += blockDim.x) {
            int idx = i * stride + j;
            uint8_t t1 = d_pair_type(s_seq[i], s_seq[j], cP.no_gu);
            if (t1 == 0) continue;
            double w_stack = cP.no_lp ? (W_out[idx] + W_in[idx]) : W_out[idx];
            double w_loops = cP.no_lp ? W_in[idx] : W_out[idx];

            if (w_stack > 0.0 && j - i >= TURN + 3) {
                int p = i + 1, q = j - 1;
                if (Qb[p * stride + q] > 0.0) {
                    uint8_t t2 = d_pair_type(s_seq[p], s_seq[q], cP.no_gu);
                    if (t2 != 0) {
                        double c = w_stack * E->exp_stack[t1][t2] * scale[2];
                        if (cP.no_lp) atomicAdd(&W_in[p * stride + q], c);
                        else atomicAdd(&W_out[p * stride + q], c);
                    }
                }
            }
            if (w_loops <= 0.0 || !d_can_close(t1, cP.no_closing_gu)) continue;

            int max_u = (j - i) - (TURN + 3);
            if (max_u > MAXLOOP) max_u = MAXLOOP;
            if (max_u >= 1) {
                uint8_t s_i1 = s_seq[i + 1], s_j1 = s_seq[j - 1];
                for (int u1 = 0; u1 <= max_u; ++u1) {
                    int p = i + 1 + u1;
                    int max_u2 = max_u - u1;
                    for (int u2 = 0; u2 <= max_u2; ++u2) {
                        if (u1 == 0 && u2 == 0) continue;
                        int q = j - 1 - u2;
                        if (Qb_use[p * stride + q] <= 0.0) continue;
                        uint8_t t2 = d_pair_type(s_seq[p], s_seq[q], cP.no_gu);
                        if (!d_can_close(t2, cP.no_closing_gu)) continue;
                        double w_int = d_pf_int_fast(E, scale, t1, t2, u1, u2, s_i1, s_j1, s_seq[p - 1], s_seq[q + 1]);
                        atomicAdd(&W_out[p * stride + q], w_loops * w_int);
                    }
                }
            }
            if (j - i >= 2 * (TURN + 2) + 1) {
                w_crow[j] = w_loops * exp_ml_close * d_pf_ml_stem_fast(E, d_rev_pair[t1], s_seq[j - 1], s_seq[i + 1], d_pf) * scale[2];
            }
        }
        __syncthreads();

        for (int j = i + 1 + threadIdx.x; j < n - 1; j += blockDim.x) {
            double r_ne = (j + 2 < n) ? d_dot_f64_8lane(w_crow + j + 2, Qm + (j + 1) * stride + (j + 1), n - (j + 2)) : 0.0;
            double r_emp = 0.0, pw = 1.0;
            for (int l = j + 1; l < n; ++l) {
                if (w_crow[l] > 0.0) r_emp += w_crow[l] * pw;
                pw *= ml_step;
            }
            R_ne_T[j * stride + i] = r_ne;
            R_an_T[j * stride + i] = r_ne + r_emp;
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        double z_tot = q_pref[n];
        double inv_z = (z_tot > 0.0) ? (1.0 / z_tot) : 0.0;
        double div = 0.0, cdist = 0.0;
        for (int k = 0; k < n; ++k) out_centroid[off + k] = '.';
        for (int i = 0; i < n; ++i) {
            for (int j = i + TURN + 1; j < n; ++j) {
                int idx = i * stride + j;
                double raw = cP.no_lp ? (Qb_use[idx] * W_out[idx] + Qb[idx] * W_in[idx]) : (Qb[idx] * W_out[idx]);
                if (raw > 0.0) {
                    double p = raw * inv_z;
                    if (p > 1.0) p = 1.0;
                    p_left[i] += p; p_rgt[j] += p;
                    div += 2.0 * p * (1.0 - p);
                    if (p > 0.5) { out_centroid[off + i] = '('; out_centroid[off + j] = ')'; cdist += 1.0 - p; }
                    else cdist += p;
                }
            }
        }
        for (int i = 0; i < n; ++i) {
            double pl = p_left[i], pr = p_rgt[i];
            double pu = 1.0 - pl - pr;
            if (pu < 0.0) pu = 0.0;
            uint8_t ch = (pu > 0.66) ? '.' : (pl > 0.66) ? '(' : (pr > 0.66) ? ')' :
                         (pu > 0.33) ? ',' : (pl > 0.33) ? '{' : (pr > 0.33) ? '}' : '|';
            out_summary[off + i] = ch;
        }
        out_ens_kcal[sid] = (z_tot > 0.0) ? (-cP.kt_kcal * (log(z_tot) + (double)n * s_log_pf_scale)) : 0.0;
        out_cdist[sid] = cdist;
        out_div[sid] = div;
    }
}

/* ==================== Exported C ABI ==================== */

extern "C" {

EXPORT int vrna_cuda_probe(int *out_abi, int *out_cuda_version, int *out_device_count,
                           char *name_buf, int name_cap) {
    if (out_abi) *out_abi = VRNA_CUDA_ABI_VERSION;
    int rt_ver = 0;
    cudaRuntimeGetVersion(&rt_ver);
    if (out_cuda_version) *out_cuda_version = rt_ver;
    int cnt = 0;
    cudaError_t err = cudaGetDeviceCount(&cnt);
    if (err != cudaSuccess || cnt <= 0) {
        if (out_device_count) *out_device_count = 0;
        return -1;
    }
    if (out_device_count) *out_device_count = cnt;
    if (name_buf && name_cap > 0) {
        cudaDeviceProp prop;
        if (cudaGetDeviceProperties(&prop, 0) == cudaSuccess) {
            strncpy(name_buf, prop.name, (size_t)(name_cap - 1));
            name_buf[name_cap - 1] = '\0';
        } else {
            name_buf[0] = '\0';
        }
    }
    return 0;
}

EXPORT int vrna_cuda_mfe_batch(const VrnaCudaParams *params,
                               int num_seqs,
                               const uint8_t *seqs_concat,
                               const int32_t *offsets,
                               int32_t *out_energies,
                               uint8_t *out_structs) {
    if (!params || num_seqs <= 0 || !seqs_concat || !offsets || !out_energies || !out_structs) return -1;
    int max_len = 0;
    for (int s = 0; s < num_seqs; ++s) {
        int L = offsets[s + 1] - offsets[s];
        if (L > max_len) max_len = L;
    }
    if (max_len == 0) return 0;

    ConstParams h_cp;
    fill_const_params(&h_cp, params);
    if (cudaMemcpyToSymbol(cP, &h_cp, sizeof(ConstParams)) != cudaSuccess) return -2;

    int mats_per_seq = params->no_lp ? 6 : 5;
    int rc = 0;

    if (num_seqs < 16 && max_len >= 512) {
        int64_t max_elems = (int64_t)mats_per_seq * (int64_t)max_len * (int64_t)max_len + max_len;
        int32_t *d_work = nullptr; uint8_t *d_seq = nullptr; int32_t *d_e = nullptr; uint8_t *d_db = nullptr;
        if (cudaMalloc(&d_work, (size_t)max_elems * sizeof(int32_t)) != cudaSuccess ||
            cudaMalloc(&d_seq, (size_t)max_len) != cudaSuccess ||
            cudaMalloc(&d_e, sizeof(int32_t)) != cudaSuccess ||
            cudaMalloc(&d_db, (size_t)max_len) != cudaSuccess) {
            cudaFree(d_work); cudaFree(d_seq); cudaFree(d_e); cudaFree(d_db);
            return -4;
        }
        for (int s = 0; s < num_seqs; ++s) {
            int off = offsets[s], n = offsets[s + 1] - off;
            if (n < TURN + 2) { out_energies[s] = 0; memset(out_structs + off, '.', (size_t)n); continue; }
            cudaMemcpy(d_seq, seqs_concat + off, (size_t)n, cudaMemcpyHostToDevice);
            int64_t msize = (int64_t)n * (int64_t)n;
            int64_t init_n = (int64_t)mats_per_seq * msize;
            vrna_mfe_long_init_kernel<<<(int)((init_n + 255) / 256), 256>>>(d_work, init_n);

            int32_t *C = d_work, *C_mmi = d_work + msize, *FM = d_work + 2 * msize,
                    *FM1_T = d_work + 3 * msize, *FM2 = d_work + 4 * msize;
            int32_t *C_use = params->no_lp ? (d_work + 5 * msize) : C;
            int32_t *F_buf = d_work + (int64_t)mats_per_seq * msize;

            for (int span = TURN + 1; span < n; ++span) {
                int cells = n - span;
                vrna_mfe_long_diag_kernel<<<(cells + 7) / 8, 256>>>(n, n, span, d_seq, C, C_use, C_mmi, FM, FM1_T, FM2);
            }
            vrna_mfe_long_tb_kernel<<<1, 1>>>(n, n, d_seq, C, C_use, FM, FM1_T, FM2, F_buf, d_e, d_db);
            if (cudaDeviceSynchronize() != cudaSuccess) { rc = -5; break; }
            cudaMemcpy(&out_energies[s], d_e, sizeof(int32_t), cudaMemcpyDeviceToHost);
            cudaMemcpy(out_structs + off, d_db, (size_t)n, cudaMemcpyDeviceToHost);
        }
        cudaFree(d_work); cudaFree(d_seq); cudaFree(d_e); cudaFree(d_db);
        return rc;
    }

    const int64_t MAX_BUDGET_ELEMS = (768LL * 1024LL * 1024LL) / (int64_t)sizeof(int32_t);
    int64_t *h_mat_off = (int64_t *)malloc((size_t)(num_seqs + 1) * sizeof(int64_t));
    int32_t *h_sub_off = (int32_t *)malloc((size_t)(num_seqs + 1) * sizeof(int32_t));
    if (!h_mat_off || !h_sub_off) { free(h_mat_off); free(h_sub_off); return -6; }

    int start = 0;
    while (start < num_seqs && rc == 0) {
        int end = start; int64_t cur_elems = 0; int chunk_max_len = 0;
        while (end < num_seqs) {
            int L = offsets[end + 1] - offsets[end];
            int64_t need = (int64_t)mats_per_seq * (int64_t)L * (int64_t)L + L;
            if (end > start && cur_elems + need > MAX_BUDGET_ELEMS) break;
            h_mat_off[end - start] = cur_elems;
            cur_elems += need;
            if (L > chunk_max_len) chunk_max_len = L;
            ++end;
        }
        int cnt = end - start, base_off = offsets[start], total_chars = offsets[end] - base_off;
        for (int k = 0; k <= cnt; ++k) h_sub_off[k] = offsets[start + k] - base_off;

        uint8_t *d_seqs = nullptr; int32_t *d_offs = nullptr; int64_t *d_moffs = nullptr;
        int32_t *d_work = nullptr; int32_t *d_out_e = nullptr; uint8_t *d_out_db = nullptr;

        if (cudaMalloc(&d_seqs, (size_t)(total_chars > 0 ? total_chars : 1)) != cudaSuccess ||
            cudaMalloc(&d_offs, (size_t)(cnt + 1) * sizeof(int32_t)) != cudaSuccess ||
            cudaMalloc(&d_moffs, (size_t)cnt * sizeof(int64_t)) != cudaSuccess ||
            cudaMalloc(&d_work, (size_t)(cur_elems > 0 ? cur_elems : 1) * sizeof(int32_t)) != cudaSuccess ||
            cudaMalloc(&d_out_e, (size_t)cnt * sizeof(int32_t)) != cudaSuccess ||
            cudaMalloc(&d_out_db, (size_t)(total_chars > 0 ? total_chars : 1)) != cudaSuccess) {
            rc = -7;
        } else {
            cudaMemcpy(d_seqs, seqs_concat + base_off, (size_t)total_chars, cudaMemcpyHostToDevice);
            cudaMemcpy(d_offs, h_sub_off, (size_t)(cnt + 1) * sizeof(int32_t), cudaMemcpyHostToDevice);
            cudaMemcpy(d_moffs, h_mat_off, (size_t)cnt * sizeof(int64_t), cudaMemcpyHostToDevice);

            size_t shmem = (size_t)((chunk_max_len + 15) & ~15);
            vrna_mfe_batch_kernel<<<cnt, 256, shmem>>>(cnt, d_seqs, d_offs, d_moffs, d_work, d_out_e, d_out_db);
            if (cudaDeviceSynchronize() != cudaSuccess) rc = -8;
            else {
                cudaMemcpy(out_energies + start, d_out_e, (size_t)cnt * sizeof(int32_t), cudaMemcpyDeviceToHost);
                cudaMemcpy(out_structs + base_off, d_out_db, (size_t)total_chars, cudaMemcpyDeviceToHost);
            }
        }
        cudaFree(d_seqs); cudaFree(d_offs); cudaFree(d_moffs);
        cudaFree(d_work); cudaFree(d_out_e); cudaFree(d_out_db);
        start = end;
    }

    free(h_mat_off); free(h_sub_off);
    return rc;
}

EXPORT int vrna_cuda_pf_batch(const VrnaCudaParams *params,
                              int num_seqs,
                              const uint8_t *seqs_concat,
                              const int32_t *offsets,
                              const int32_t *mfe_energies,
                              double *out_ens_kcal,
                              double *out_centroid_dist,
                              double *out_diversity,
                              uint8_t *out_prob_summary,
                              uint8_t *out_centroid_structs) {
    if (!params || num_seqs <= 0 || !seqs_concat || !offsets || !mfe_energies) return -1;

    ConstParams h_cp;
    fill_const_params(&h_cp, params);
    if (cudaMemcpyToSymbol(cP, &h_cp, sizeof(ConstParams)) != cudaSuccess) return -2;

    PfExpDev *h_exp = (PfExpDev *)malloc(sizeof(PfExpDev));
    if (!h_exp) return -2;
    fill_pf_exp_host(h_exp, params);
    PfExpDev *d_exp = nullptr;
    if (cudaMalloc(&d_exp, sizeof(PfExpDev)) != cudaSuccess ||
        cudaMemcpy(d_exp, h_exp, sizeof(PfExpDev), cudaMemcpyHostToDevice) != cudaSuccess) {
        free(h_exp); cudaFree(d_exp); return -3;
    }
    free(h_exp);

    int mats_per_seq = params->no_lp ? 12 : 10;
    const int64_t MAX_BUDGET_DOUBLES = (768LL * 1024LL * 1024LL) / (int64_t)sizeof(double);
    int64_t *h_mat_off = (int64_t *)malloc((size_t)(num_seqs + 1) * sizeof(int64_t));
    int32_t *h_sub_off = (int32_t *)malloc((size_t)(num_seqs + 1) * sizeof(int32_t));
    if (!h_mat_off || !h_sub_off) { free(h_mat_off); free(h_sub_off); cudaFree(d_exp); return -4; }

    int rc = 0, start = 0;
    while (start < num_seqs && rc == 0) {
        int end = start; int64_t cur_elems = 0; int chunk_max_len = 0;
        while (end < num_seqs) {
            int L = offsets[end + 1] - offsets[end];
            int sc_len = (L + 2 > 34) ? (L + 2) : 34;
            int64_t need = (int64_t)mats_per_seq * (int64_t)L * (int64_t)L + sc_len + 6 * L + 4;
            if (end > start && cur_elems + need > MAX_BUDGET_DOUBLES) break;
            h_mat_off[end - start] = cur_elems;
            cur_elems += need;
            if (L > chunk_max_len) chunk_max_len = L;
            ++end;
        }
        int cnt = end - start, base_off = offsets[start], total_chars = offsets[end] - base_off;
        for (int k = 0; k <= cnt; ++k) h_sub_off[k] = offsets[start + k] - base_off;

        uint8_t *d_seqs = nullptr; int32_t *d_offs = nullptr; int32_t *d_mfe = nullptr;
        int64_t *d_moffs = nullptr; double *d_work = nullptr; double *d_ens = nullptr;
        double *d_cdist = nullptr; double *d_div = nullptr; uint8_t *d_sum = nullptr; uint8_t *d_cen = nullptr;

        if (cudaMalloc(&d_seqs, (size_t)(total_chars > 0 ? total_chars : 1)) != cudaSuccess ||
            cudaMalloc(&d_offs, (size_t)(cnt + 1) * sizeof(int32_t)) != cudaSuccess ||
            cudaMalloc(&d_mfe, (size_t)cnt * sizeof(int32_t)) != cudaSuccess ||
            cudaMalloc(&d_moffs, (size_t)cnt * sizeof(int64_t)) != cudaSuccess ||
            cudaMalloc(&d_work, (size_t)(cur_elems > 0 ? cur_elems : 1) * sizeof(double)) != cudaSuccess ||
            cudaMalloc(&d_ens, (size_t)cnt * sizeof(double)) != cudaSuccess ||
            cudaMalloc(&d_cdist, (size_t)cnt * sizeof(double)) != cudaSuccess ||
            cudaMalloc(&d_div, (size_t)cnt * sizeof(double)) != cudaSuccess ||
            cudaMalloc(&d_sum, (size_t)(total_chars > 0 ? total_chars : 1)) != cudaSuccess ||
            cudaMalloc(&d_cen, (size_t)(total_chars > 0 ? total_chars : 1)) != cudaSuccess) {
            rc = -5;
        } else {
            cudaMemcpy(d_seqs, seqs_concat + base_off, (size_t)total_chars, cudaMemcpyHostToDevice);
            cudaMemcpy(d_offs, h_sub_off, (size_t)(cnt + 1) * sizeof(int32_t), cudaMemcpyHostToDevice);
            cudaMemcpy(d_mfe, mfe_energies + start, (size_t)cnt * sizeof(int32_t), cudaMemcpyHostToDevice);
            cudaMemcpy(d_moffs, h_mat_off, (size_t)cnt * sizeof(int64_t), cudaMemcpyHostToDevice);

            size_t shmem = (size_t)((chunk_max_len + 15) & ~15);
            vrna_pf_batch_kernel<<<cnt, 256, shmem>>>(
                d_exp, cnt, d_seqs, d_offs, d_mfe, d_moffs, d_work, d_ens, d_cdist, d_div, d_sum, d_cen);
            if (cudaDeviceSynchronize() != cudaSuccess) rc = -6;
            else {
                cudaMemcpy(out_ens_kcal + start, d_ens, (size_t)cnt * sizeof(double), cudaMemcpyDeviceToHost);
                cudaMemcpy(out_centroid_dist + start, d_cdist, (size_t)cnt * sizeof(double), cudaMemcpyDeviceToHost);
                cudaMemcpy(out_diversity + start, d_div, (size_t)cnt * sizeof(double), cudaMemcpyDeviceToHost);
                cudaMemcpy(out_prob_summary + base_off, d_sum, (size_t)total_chars, cudaMemcpyDeviceToHost);
                cudaMemcpy(out_centroid_structs + base_off, d_cen, (size_t)total_chars, cudaMemcpyDeviceToHost);
            }
        }
        cudaFree(d_seqs); cudaFree(d_offs); cudaFree(d_mfe); cudaFree(d_moffs);
        cudaFree(d_work); cudaFree(d_ens); cudaFree(d_cdist); cudaFree(d_div);
        cudaFree(d_sum); cudaFree(d_cen);
        start = end;
    }

    free(h_mat_off); free(h_sub_off); cudaFree(d_exp);
    return rc;
}

} /* extern "C" */
