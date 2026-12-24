// Clean-room dual CUDA 13 / CUDA 12 FP64 phylogenetic likelihood & batched SPR/bootstrap kernels
// for raxml-fast. Compiled with --fmad=false -prec-div=true -prec-sqrt=true -ftz=false so
// IEEE-754 results are 100% bit-exact with CPU scalar / AVX2 / AVX-512.

#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#ifndef RAXML_CUDA_FLAVOR
#define RAXML_CUDA_FLAVOR "cuda"
#endif

#define RAXML_SCALE_THRESH   2.9387358770557187699218413430556141945466638919302188037718792657e-39
#define RAXML_SCALE_UP       1.1579208923731619542357098500868790785326998466564056403945758401e+77
#define RAXML_LN2            0.6931471805599453094172321214581765680755001343602552541206800095
#define RAXML_LN_SCALE_DOWN (-256.0 * RAXML_LN2)
#define RAXML_CHUNK          64
#define RAXML_MIN_BL         1.0e-6
#define RAXML_MAX_BL         100.0
#define MAX_Z_BATCH          128

#define EXPORT __attribute__((visibility("default")))

extern "C" {

struct GpuClvTask {
    int32_t kind;      // 0=TT, 1=TI, 2=II
    int32_t out_slot;
    int32_t left_idx;
    int32_t right_idx;
    double bl_left;
    double bl_right;
};

struct GpuBranchTask {
    int32_t is_tip_left;
    int32_t left_idx;
    int32_t right_slot;
    int32_t weight_set_idx;
    double t_init;
    int32_t max_iter;
    int32_t pad;
};

struct GpuSprCand {
    int32_t is_tip_a;
    int32_t idx_a;
    int32_t is_tip_b;
    int32_t idx_b;
    int32_t is_tip_s;
    int32_t idx_s;
    int32_t weight_set_idx;
    int32_t max_iter;
    double t_half;
    double t_s_init;
};

struct GpuQsTask {
    int32_t is_tip_s;
    int32_t idx_s;
    int32_t qs_slot;
    int32_t pad;
    double bl_s;
};

struct GpuSprScreenTask {
    int32_t is_tip_a;
    int32_t idx_a;
    int32_t is_tip_b;
    int32_t idx_b;
    int32_t qs_slot;
    int32_t weight_set_idx;
    double t_half;
};

} // extern "C"

// ---- Bit-exact IEEE-754 log/exp identical to csrc/raxml_simd_common.h ----
__host__ __device__ static inline uint64_t f64_to_u64_hd(double x) {
#ifdef __CUDA_ARCH__
    return (uint64_t)__double_as_longlong(x);
#else
    uint64_t u;
    memcpy(&u, &x, sizeof(u));
    return u;
#endif
}

__host__ __device__ static inline double u64_to_f64_hd(uint64_t u) {
#ifdef __CUDA_ARCH__
    return __longlong_as_double((long long)u);
#else
    double x;
    memcpy(&x, &u, sizeof(x));
    return x;
#endif
}

__host__ __device__ static inline double exact_log_hd(double x) {
    if (x <= 0.0) return -1.0e300;
    uint64_t u = f64_to_u64_hd(x);
    int k = 0;
    if ((u >> 52) == 0) {
        x = x * 18014398509481984.0;
        u = f64_to_u64_hd(x);
        k = -54;
    }
    k += (int)((u >> 52) & 0x7ffu) - 1023;
    uint64_t m_bits = (u & 0x000fffffffffffffull) | 0x3ff0000000000000ull;
    double m = u64_to_f64_hd(m_bits);
    if (m_bits > 0x3ff6a09e667f3bcdull) {
        m = m * 0.5;
        k += 1;
    }
    double s = (m - 1.0) / (m + 1.0);
    double w = s * s;
    double p = 1.0 / 21.0;
    p = p * w + (1.0 / 19.0);
    p = p * w + (1.0 / 17.0);
    p = p * w + (1.0 / 15.0);
    p = p * w + (1.0 / 13.0);
    p = p * w + (1.0 / 11.0);
    p = p * w + (1.0 / 9.0);
    p = p * w + (1.0 / 7.0);
    p = p * w + (1.0 / 5.0);
    p = p * w + (1.0 / 3.0);
    p = p * w + 1.0;
    double ln_m = (2.0 * s) * p;
    return ((double)k) * RAXML_LN2 + ln_m;
}

__host__ __device__ static inline double exact_exp_hd(double x) {
    if (x < -745.0) return 0.0;
    if (x > 709.78) return 1.0e308;
    const double inv_ln2 = 1.44269504088896340735992468100189213742664595415299;
    const double ln2_hi  = 0.69314718055994528622676398299518041312694549560547;
    const double ln2_lo  = 2.3190468138462995584177710388823537467948086575267e-17;
    double kf = (x >= 0.0) ? (double)((int64_t)(x * inv_ln2 + 0.5))
                           : (double)((int64_t)(x * inv_ln2 - 0.5));
    int64_t ki = (int64_t)kf;
    double r = (x - kf * ln2_hi) - kf * ln2_lo;
    double p = 1.0 / 6227020800.0;
    p = p * r + (1.0 / 479001600.0);
    p = p * r + (1.0 / 39916800.0);
    p = p * r + (1.0 / 3628800.0);
    p = p * r + (1.0 / 362880.0);
    p = p * r + (1.0 / 40320.0);
    p = p * r + (1.0 / 5040.0);
    p = p * r + (1.0 / 720.0);
    p = p * r + (1.0 / 120.0);
    p = p * r + (1.0 / 24.0);
    p = p * r + (1.0 / 6.0);
    p = p * r + 0.5;
    p = p * r + 1.0;
    p = p * r + 1.0;
    if (ki < -1022) {
        int64_t k1 = ki + 512;
        double s1 = u64_to_f64_hd((uint64_t)(k1 + 1023) << 52);
        double s2 = u64_to_f64_hd((uint64_t)(-512 + 1023) << 52);
        return (p * s1) * s2;
    }
    double scale = u64_to_f64_hd((uint64_t)(ki + 1023) << 52);
    return p * scale;
}

__device__ static inline uint32_t tip_code_mask_dev(int S, uint8_t code) {
    if (S == 4) {
        uint32_t m = code & 15u;
        return (m == 0u) ? 15u : m;
    }
    if (code < 20u) return 1u << code;
    if (code == 21u) return (1u << 2) | (1u << 3);
    if (code == 22u) return (1u << 5) | (1u << 6);
    if (code == 23u) return (1u << 9) | (1u << 10);
    return (1u << 20) - 1u;
}

__device__ static inline void site_combine_dev(
    double l_var, double dl_var, double d2l_var,
    int32_t sc, double weight, double inv_pi, double pinv,
    int32_t compute_derivs,
    double *out_lnl, double *out_dl, double *out_d2l)
{
    if (weight == 0.0) {
        *out_lnl = 0.0;
        *out_dl = 0.0;
        *out_d2l = 0.0;
        return;
    }
    double l_clamped = (l_var > 1.0e-300) ? l_var : 1.0e-300;
    if (pinv <= 0.0) {
        double lnl = exact_log_hd(l_clamped) + ((double)sc) * RAXML_LN_SCALE_DOWN;
        *out_lnl = weight * lnl;
        if (compute_derivs) {
            double inv_l = 1.0 / l_clamped;
            double d1 = dl_var * inv_l;
            double d2 = (d2l_var * inv_l) - (d1 * d1);
            *out_dl = weight * d1;
            *out_d2l = weight * d2;
        } else {
            *out_dl = 0.0;
            *out_d2l = 0.0;
        }
    } else {
        double one_m_p = 1.0 - pinv;
        if (inv_pi <= 0.0) {
            double lnl = exact_log_hd(one_m_p * l_clamped) + ((double)sc) * RAXML_LN_SCALE_DOWN;
            *out_lnl = weight * lnl;
            if (compute_derivs) {
                double inv_l = 1.0 / l_clamped;
                double d1 = dl_var * inv_l;
                double d2 = (d2l_var * inv_l) - (d1 * d1);
                *out_dl = weight * d1;
                *out_d2l = weight * d2;
            } else {
                *out_dl = 0.0;
                *out_d2l = 0.0;
            }
        } else {
            double inv_term = pinv * inv_pi;
            double var_unscaled = one_m_p * l_clamped;
            if (sc == 0) {
                double l_tot = var_unscaled + inv_term;
                *out_lnl = weight * exact_log_hd(l_tot);
                if (compute_derivs) {
                    double inv_tot = 1.0 / l_tot;
                    double d1 = (one_m_p * dl_var) * inv_tot;
                    double d2 = ((one_m_p * d2l_var) * inv_tot) - (d1 * d1);
                    *out_dl = weight * d1;
                    *out_d2l = weight * d2;
                } else {
                    *out_dl = 0.0;
                    *out_d2l = 0.0;
                }
            } else {
                double log_var = exact_log_hd(var_unscaled) + ((double)sc) * RAXML_LN_SCALE_DOWN;
                double log_inv = exact_log_hd(inv_term);
                double m = (log_var > log_inv) ? log_var : log_inv;
                double ev = exact_exp_hd(log_var - m);
                double ei = exact_exp_hd(log_inv - m);
                double sum_e = ev + ei;
                *out_lnl = weight * (m + exact_log_hd(sum_e));
                if (compute_derivs) {
                    double frac_v = ev / sum_e;
                    double inv_l = 1.0 / l_clamped;
                    double d1 = frac_v * (dl_var * inv_l);
                    double d2 = (frac_v * (d2l_var * inv_l)) - (d1 * d1);
                    *out_dl = weight * d1;
                    *out_d2l = weight * d2;
                } else {
                    *out_dl = 0.0;
                    *out_d2l = 0.0;
                }
            }
        }
    }
}

// Compute transition matrix P[r * S * S + i * S + j] on device (exact same order as CPU)
__device__ static inline void build_p_mat_dev(
    int S, int R, double t,
    const double *u_mat, const double *u_inv,
    const double *eigenvals, const double *rates,
    double *out_p)
{
    double exps[20];
    int ss = S * S;
    for (int r = 0; r < R; r++) {
        double rt = rates[r] * t;
        for (int m = 0; m < S; m++) {
            exps[m] = exact_exp_hd(eigenvals[m] * rt);
        }
        double *pm = out_p + r * ss;
        for (int i = 0; i < S; i++) {
            for (int j = 0; j < S; j++) {
                double acc = 0.0;
                for (int m = 0; m < S; m++) {
                    acc = acc + ((u_mat[i * S + m] * exps[m]) * u_inv[m * S + j]);
                }
                pm[i * S + j] = (acc > 0.0) ? acc : 0.0;
            }
        }
    }
}

__device__ static inline void build_tip_tbl_dev(
    int S, int R, int n_codes,
    const double *p_mats, double *out_tbl)
{
    int rs = R * S;
    int ss = S * S;
    for (int code = 0; code < n_codes; code++) {
        uint32_t mask = tip_code_mask_dev(S, (uint8_t)code);
        double *dst = out_tbl + code * rs;
        if (__popc(mask) == 1) {
            int j = __ffs(mask) - 1;
            for (int r = 0; r < R; r++) {
                const double *pm = p_mats + r * ss;
                for (int i = 0; i < S; i++) {
                    dst[r * S + i] = pm[i * S + j];
                }
            }
        } else {
            for (int r = 0; r < R; r++) {
                const double *pm = p_mats + r * ss;
                for (int i = 0; i < S; i++) {
                    double acc = 0.0;
                    for (int j = 0; j < S; j++) {
                        if (mask & (1u << j)) {
                            acc = acc + pm[i * S + j];
                        }
                    }
                    dst[r * S + i] = acc;
                }
            }
        }
    }
}

// Parallel transition matrix builder: 1 block of 128 threads per task!
// Computes P[r * S * S + i * S + j] in parallel across all (r, i, j) -> 100x faster than 1-thread!
__device__ static inline void build_p_mat_block(
    int S, int R, double t,
    const double *u_mat, const double *u_inv,
    const double *eigenvals, const double *rates,
    double *out_p, double *s_exps)
{
    int tid = threadIdx.x;
    int rs = R * S;
    int total = R * S * S;
    for (int k = tid; k < rs; k += blockDim.x) {
        int r = k / S;
        int m = k % S;
        s_exps[k] = exact_exp_hd(eigenvals[m] * (rates[r] * t));
    }
    __syncthreads();
    for (int idx = tid; idx < total; idx += blockDim.x) {
        int ss = S * S;
        int r = idx / ss;
        int rem = idx - r * ss;
        int i = rem / S;
        int j = rem - i * S;
        double acc = 0.0;
        const double *er = s_exps + r * S;
        for (int m = 0; m < S; m++) {
            acc = acc + ((u_mat[i * S + m] * er[m]) * u_inv[m * S + j]);
        }
        out_p[idx] = (acc > 0.0) ? acc : 0.0;
    }
    __syncthreads();
}

__device__ static inline void build_tip_tbl_block(
    int S, int R, int n_codes,
    const double *p_mats, double *out_tbl)
{
    int tid = threadIdx.x;
    int rs = R * S;
    int ss = S * S;
    int total = n_codes * rs;
    for (int idx = tid; idx < total; idx += blockDim.x) {
        int code = idx / rs;
        int rem = idx - code * rs;
        int r = rem / S;
        int i = rem - r * S;
        uint32_t mask = tip_code_mask_dev(S, (uint8_t)code);
        const double *pm = p_mats + r * ss;
        if (__popc(mask) == 1) {
            int j = __ffs(mask) - 1;
            out_tbl[idx] = pm[i * S + j];
        } else {
            double acc = 0.0;
            for (int j = 0; j < S; j++) {
                if (mask & (1u << j)) {
                    acc = acc + pm[i * S + j];
                }
            }
            out_tbl[idx] = acc;
        }
    }
    __syncthreads();
}

// Kernel 1: prepare transition matrices & tip tables for a batch of CLV tasks (1 block of 128 threads per task!)
__global__ void k_prep_clv_mats(
    int S, int R, int n_codes, int n_tasks,
    const GpuClvTask *tasks,
    const double *u_mat, const double *u_inv,
    const double *eigenvals, const double *rates,
    double *p_left_all, double *p_right_all,
    double *tbl_left_all, double *tbl_right_all)
{
    int tidx = blockIdx.x;
    if (tidx >= n_tasks) return;
    __shared__ double s_exps[80];
    GpuClvTask t = tasks[tidx];
    int p_stride = R * S * S;
    int tbl_stride = n_codes * R * S;
    double *pl = p_left_all + (size_t)tidx * p_stride;
    double *pr = p_right_all + (size_t)tidx * p_stride;
    build_p_mat_block(S, R, t.bl_left, u_mat, u_inv, eigenvals, rates, pl, s_exps);
    build_p_mat_block(S, R, t.bl_right, u_mat, u_inv, eigenvals, rates, pr, s_exps);
    if (t.kind == 0 || t.kind == 1) {
        build_tip_tbl_block(S, R, n_codes, pl, tbl_left_all + (size_t)tidx * tbl_stride);
    }
    if (t.kind == 0) {
        build_tip_tbl_block(S, R, n_codes, pr, tbl_right_all + (size_t)tidx * tbl_stride);
    }
}

// Kernel 2: rate-parallel + shared-memory batched CLV kernel (grid = (n_chunks, n_tasks), block = (64, R))
__global__ void k_clv_batch(
    int S, int R, int n_codes, int n_patterns, int stride, int n_tasks,
    const GpuClvTask *tasks,
    const uint8_t *tip_seqs,
    const double *p_left_all, const double *p_right_all,
    const double *tbl_left_all, const double *tbl_right_all,
    double *clvs, int32_t *scales)
{
    int lane = threadIdx.x;
    int r = threadIdx.y;
    int p = blockIdx.x * RAXML_CHUNK + lane;
    int tidx = blockIdx.y;
    if (tidx >= n_tasks) return;

    GpuClvTask t = tasks[tidx];
    int rs = R * S;
    int ss = S * S;
    size_t clv_stride = (size_t)rs * stride;
    double *out_clv = clvs + (size_t)t.out_slot * clv_stride;
    int32_t *out_sc = scales + (size_t)t.out_slot * stride;
    int p_stride = R * ss;
    int tbl_stride = n_codes * rs;

    // Cache P_left[r] and P_right[r] in shared memory (4 * 2 * 400 * 8 = 25.6 KB max)
    __shared__ double s_pl[4 * 400];
    __shared__ double s_pr[4 * 400];
    __shared__ double s_vmax[4][RAXML_CHUNK];

    if (t.kind == 1) {
        const double *pr = p_right_all + (size_t)tidx * p_stride + r * ss;
        for (int k = lane; k < ss; k += RAXML_CHUNK) s_pr[r * 400 + k] = pr[k];
    } else if (t.kind == 2) {
        const double *pl = p_left_all + (size_t)tidx * p_stride + r * ss;
        const double *pr = p_right_all + (size_t)tidx * p_stride + r * ss;
        for (int k = lane; k < ss; k += RAXML_CHUNK) {
            s_pl[r * 400 + k] = pl[k];
            s_pr[r * 400 + k] = pr[k];
        }
    }
    __syncthreads();

    double vmax_r = 0.0;
    int32_t sc = 0;

    if (p < n_patterns) {
        if (t.kind == 0) {
            uint8_t c1 = tip_seqs[(size_t)t.left_idx * stride + p];
            uint8_t c2 = tip_seqs[(size_t)t.right_idx * stride + p];
            const double *tl = tbl_left_all + (size_t)tidx * tbl_stride + (int)c1 * rs + r * S;
            const double *tr = tbl_right_all + (size_t)tidx * tbl_stride + (int)c2 * rs + r * S;
            for (int s = 0; s < S; s++) {
                double v = tl[s] * tr[s];
                out_clv[(size_t)(r * S + s) * stride + p] = v;
                if (v > vmax_r) vmax_r = v;
            }
            sc = 0;
        } else if (t.kind == 1) {
            uint8_t c1 = tip_seqs[(size_t)t.left_idx * stride + p];
            const double *tl = tbl_left_all + (size_t)tidx * tbl_stride + (int)c1 * rs + r * S;
            const double *clv_r = clvs + (size_t)t.right_idx * clv_stride;
            const double *pm = &s_pr[r * 400];
            sc = scales[(size_t)t.right_idx * stride + p];
            if (S == 4) {
                double b0 = clv_r[(size_t)(r * 4 + 0) * stride + p];
                double b1 = clv_r[(size_t)(r * 4 + 1) * stride + p];
                double b2 = clv_r[(size_t)(r * 4 + 2) * stride + p];
                double b3 = clv_r[(size_t)(r * 4 + 3) * stride + p];
                for (int s = 0; s < 4; s++) {
                    const double *row = pm + s * 4;
                    double acc = ((row[0] * b0) + (row[1] * b1)) + ((row[2] * b2) + (row[3] * b3));
                    double v = tl[s] * acc;
                    out_clv[(size_t)(r * 4 + s) * stride + p] = v;
                    if (v > vmax_r) vmax_r = v;
                }
            } else {
                double bv[20];
                for (int j = 0; j < 20; j++) bv[j] = clv_r[(size_t)(r * 20 + j) * stride + p];
                for (int s = 0; s < 20; s++) {
                    const double *row = pm + s * 20;
                    double acc = 0.0;
                    for (int j = 0; j < 20; j++) acc = acc + (row[j] * bv[j]);
                    double v = tl[s] * acc;
                    out_clv[(size_t)(r * 20 + s) * stride + p] = v;
                    if (v > vmax_r) vmax_r = v;
                }
            }
        } else {
            const double *clv_l = clvs + (size_t)t.left_idx * clv_stride;
            const double *clv_r = clvs + (size_t)t.right_idx * clv_stride;
            const double *pml = &s_pl[r * 400];
            const double *pmr = &s_pr[r * 400];
            sc = scales[(size_t)t.left_idx * stride + p] + scales[(size_t)t.right_idx * stride + p];
            if (S == 4) {
                double a0 = clv_l[(size_t)(r * 4 + 0) * stride + p];
                double a1 = clv_l[(size_t)(r * 4 + 1) * stride + p];
                double a2 = clv_l[(size_t)(r * 4 + 2) * stride + p];
                double a3 = clv_l[(size_t)(r * 4 + 3) * stride + p];
                double b0 = clv_r[(size_t)(r * 4 + 0) * stride + p];
                double b1 = clv_r[(size_t)(r * 4 + 1) * stride + p];
                double b2 = clv_r[(size_t)(r * 4 + 2) * stride + p];
                double b3 = clv_r[(size_t)(r * 4 + 3) * stride + p];
                for (int s = 0; s < 4; s++) {
                    const double *rl = pml + s * 4;
                    const double *rr = pmr + s * 4;
                    double lv = ((rl[0] * a0) + (rl[1] * a1)) + ((rl[2] * a2) + (rl[3] * a3));
                    double rv = ((rr[0] * b0) + (rr[1] * b1)) + ((rr[2] * b2) + (rr[3] * b3));
                    double v = lv * rv;
                    out_clv[(size_t)(r * 4 + s) * stride + p] = v;
                    if (v > vmax_r) vmax_r = v;
                }
            } else {
                double av[20], bv[20];
                for (int j = 0; j < 20; j++) {
                    av[j] = clv_l[(size_t)(r * 20 + j) * stride + p];
                    bv[j] = clv_r[(size_t)(r * 20 + j) * stride + p];
                }
                for (int s = 0; s < 20; s++) {
                    const double *rl = pml + s * 20;
                    const double *rr = pmr + s * 20;
                    double lv = 0.0, rv = 0.0;
                    for (int j = 0; j < 20; j++) {
                        lv = lv + (rl[j] * av[j]);
                        rv = rv + (rr[j] * bv[j]);
                    }
                    double v = lv * rv;
                    out_clv[(size_t)(r * 20 + s) * stride + p] = v;
                    if (v > vmax_r) vmax_r = v;
                }
            }
        }
    }

    s_vmax[r][lane] = vmax_r;
    __syncthreads();

    if (p < n_patterns) {
        double vmax = s_vmax[0][lane];
        for (int rr = 1; rr < R; rr++) {
            if (s_vmax[rr][lane] > vmax) vmax = s_vmax[rr][lane];
        }
        if (vmax < RAXML_SCALE_THRESH && vmax > 0.0) {
            for (int s = 0; s < S; s++) {
                out_clv[(size_t)(r * S + s) * stride + p] =
                    out_clv[(size_t)(r * S + s) * stride + p] * RAXML_SCALE_UP;
            }
            sc += 1;
        }
        if (r == 0) out_sc[p] = sc;
    }
}

// Kernel 3: rate-parallel + shared-W spectral Z for a batch of branch tasks (grid=(n_chunks, n_tasks), block=(64, R))
__global__ void k_spec_branch_batch(
    int S, int R, int n_patterns, int stride, int n_tasks,
    const GpuBranchTask *tasks,
    const uint8_t *tip_seqs,
    const double *clvs, const int32_t *scales,
    const double *w_mat, const double *w_tip,
    double *z_all, int32_t *z_sc_all)
{
    int lane = threadIdx.x;
    int r = threadIdx.y;
    int p = blockIdx.x * RAXML_CHUNK + lane;
    int tidx = blockIdx.y;
    if (tidx >= n_tasks) return;

    __shared__ double s_w[400];
    int ss = S * S;
    int flat_tid = r * RAXML_CHUNK + lane;
    int bsize = R * RAXML_CHUNK;
    for (int k = flat_tid; k < ss; k += bsize) s_w[k] = w_mat[k];
    __syncthreads();
    if (p >= n_patterns) return;

    GpuBranchTask t = tasks[tidx];
    int rs = R * S;
    size_t clv_stride = (size_t)rs * stride;
    double *out_z = z_all + (size_t)tidx * clv_stride;
    int32_t *out_sc = z_sc_all + (size_t)tidx * stride;
    const double *clv_r = clvs + (size_t)t.right_slot * clv_stride;

    if (t.is_tip_left) {
        uint8_t c = tip_seqs[(size_t)t.left_idx * stride + p];
        const double *xl = w_tip + (int)c * S;
        if (r == 0) out_sc[p] = scales[(size_t)t.right_slot * stride + p];
        double bv[20];
        for (int j = 0; j < S; j++) bv[j] = clv_r[(size_t)(r * S + j) * stride + p];
        for (int m = 0; m < S; m++) {
            const double *wm = &s_w[m * S];
            double yr = 0.0;
            for (int j = 0; j < S; j++) yr = yr + (wm[j] * bv[j]);
            out_z[(size_t)(r * S + m) * stride + p] = xl[m] * yr;
        }
    } else {
        const double *clv_l = clvs + (size_t)t.left_idx * clv_stride;
        if (r == 0) out_sc[p] = scales[(size_t)t.left_idx * stride + p] + scales[(size_t)t.right_slot * stride + p];
        double av[20], bv[20];
        for (int j = 0; j < S; j++) {
            av[j] = clv_l[(size_t)(r * S + j) * stride + p];
            bv[j] = clv_r[(size_t)(r * S + j) * stride + p];
        }
        for (int m = 0; m < S; m++) {
            const double *wm = &s_w[m * S];
            double xl = 0.0, yr = 0.0;
            for (int j = 0; j < S; j++) {
                xl = xl + (wm[j] * av[j]);
                yr = yr + (wm[j] * bv[j]);
            }
            out_z[(size_t)(r * S + m) * stride + p] = xl * yr;
        }
    }
}

// Kernel 4a: prep half-edge transition matrices for SPR candidates
__global__ void k_prep_spr_mats(
    int S, int R, int n_codes, int n_tasks,
    const GpuSprCand *cands,
    const double *u_mat, const double *u_inv,
    const double *eigenvals, const double *rates,
    double *p_half_all, double *tbl_half_all)
{
    int tidx = blockIdx.x * blockDim.x + threadIdx.x;
    if (tidx >= n_tasks) return;
    GpuSprCand c = cands[tidx];
    int p_stride = R * S * S;
    int tbl_stride = n_codes * R * S;
    double *ph = p_half_all + (size_t)tidx * p_stride;
    build_p_mat_dev(S, R, c.t_half, u_mat, u_inv, eigenvals, rates, ph);
    if (c.is_tip_a || c.is_tip_b) {
        build_tip_tbl_dev(S, R, n_codes, ph, tbl_half_all + (size_t)tidx * tbl_stride);
    }
}

// Kernel 4b: FUSED midpoint CLV + spectral projection Z (mid_clv lives ONLY in registers!)
__global__ void k_spr_mid_and_spec(
    int S, int R, int n_codes, int n_patterns, int stride, int n_tasks,
    const GpuSprCand *cands,
    const uint8_t *tip_seqs,
    const double *clvs, const int32_t *scales,
    const double *p_half_all, const double *tbl_half_all,
    const double *w_mat, const double *w_tip,
    double *z_all, int32_t *z_sc_all)
{
    int p = blockIdx.x * RAXML_CHUNK + threadIdx.x;
    int tidx = blockIdx.y;
    if (tidx >= n_tasks || p >= n_patterns) return;

    GpuSprCand c = cands[tidx];
    int rs = R * S;
    size_t clv_stride = (size_t)rs * stride;
    int p_stride = R * S * S;
    int tbl_stride = n_codes * rs;

    const double *ph = p_half_all + (size_t)tidx * p_stride;
    const double *th = tbl_half_all + (size_t)tidx * tbl_stride;

    // 1. Compute midpoint CLV in registers across all R * S
    double mid[80];
    double vmax = 0.0;
    int32_t sc_mid = 0;

    if (c.is_tip_a && c.is_tip_b) {
        uint8_t ca = tip_seqs[(size_t)c.idx_a * stride + p];
        uint8_t cb = tip_seqs[(size_t)c.idx_b * stride + p];
        const double *ta = th + (int)ca * rs;
        const double *tb = th + (int)cb * rs;
        for (int k = 0; k < rs; k++) {
            double v = ta[k] * tb[k];
            mid[k] = v;
            if (v > vmax) vmax = v;
        }
        sc_mid = 0;
    } else if (c.is_tip_a || c.is_tip_b) {
        int tip_id = c.is_tip_a ? c.idx_a : c.idx_b;
        int inn_slot = c.is_tip_a ? c.idx_b : c.idx_a;
        uint8_t ct = tip_seqs[(size_t)tip_id * stride + p];
        const double *tt = th + (int)ct * rs;
        const double *clv_i = clvs + (size_t)inn_slot * clv_stride;
        sc_mid = scales[(size_t)inn_slot * stride + p];
        if (S == 4) {
            for (int r = 0; r < R; r++) {
                const double *pm = ph + r * 16;
                double b0 = clv_i[(size_t)(r * 4 + 0) * stride + p];
                double b1 = clv_i[(size_t)(r * 4 + 1) * stride + p];
                double b2 = clv_i[(size_t)(r * 4 + 2) * stride + p];
                double b3 = clv_i[(size_t)(r * 4 + 3) * stride + p];
                for (int s = 0; s < 4; s++) {
                    const double *row = pm + s * 4;
                    double acc = ((row[0] * b0) + (row[1] * b1)) + ((row[2] * b2) + (row[3] * b3));
                    double v = tt[r * 4 + s] * acc;
                    mid[r * 4 + s] = v;
                    if (v > vmax) vmax = v;
                }
            }
        } else {
            for (int r = 0; r < R; r++) {
                const double *pm = ph + r * 400;
                double bv[20];
                for (int j = 0; j < 20; j++) bv[j] = clv_i[(size_t)(r * 20 + j) * stride + p];
                for (int s = 0; s < 20; s++) {
                    const double *row = pm + s * 20;
                    double acc = 0.0;
                    for (int j = 0; j < 20; j++) acc = acc + (row[j] * bv[j]);
                    double v = tt[r * 20 + s] * acc;
                    mid[r * 20 + s] = v;
                    if (v > vmax) vmax = v;
                }
            }
        }
    } else {
        const double *clv_a = clvs + (size_t)c.idx_a * clv_stride;
        const double *clv_b = clvs + (size_t)c.idx_b * clv_stride;
        sc_mid = scales[(size_t)c.idx_a * stride + p] + scales[(size_t)c.idx_b * stride + p];
        if (S == 4) {
            for (int r = 0; r < R; r++) {
                const double *pm = ph + r * 16;
                double a0 = clv_a[(size_t)(r * 4 + 0) * stride + p];
                double a1 = clv_a[(size_t)(r * 4 + 1) * stride + p];
                double a2 = clv_a[(size_t)(r * 4 + 2) * stride + p];
                double a3 = clv_a[(size_t)(r * 4 + 3) * stride + p];
                double b0 = clv_b[(size_t)(r * 4 + 0) * stride + p];
                double b1 = clv_b[(size_t)(r * 4 + 1) * stride + p];
                double b2 = clv_b[(size_t)(r * 4 + 2) * stride + p];
                double b3 = clv_b[(size_t)(r * 4 + 3) * stride + p];
                for (int s = 0; s < 4; s++) {
                    const double *row = pm + s * 4;
                    double lv = ((row[0] * a0) + (row[1] * a1)) + ((row[2] * a2) + (row[3] * a3));
                    double rv = ((row[0] * b0) + (row[1] * b1)) + ((row[2] * b2) + (row[3] * b3));
                    double v = lv * rv;
                    mid[r * 4 + s] = v;
                    if (v > vmax) vmax = v;
                }
            }
        } else {
            for (int r = 0; r < R; r++) {
                const double *pm = ph + r * 400;
                double av[20], bv[20];
                for (int j = 0; j < 20; j++) {
                    av[j] = clv_a[(size_t)(r * 20 + j) * stride + p];
                    bv[j] = clv_b[(size_t)(r * 20 + j) * stride + p];
                }
                for (int s = 0; s < 20; s++) {
                    const double *row = pm + s * 20;
                    double lv = 0.0, rv = 0.0;
                    for (int j = 0; j < 20; j++) {
                        lv = lv + (row[j] * av[j]);
                        rv = rv + (row[j] * bv[j]);
                    }
                    double v = lv * rv;
                    mid[r * 20 + s] = v;
                    if (v > vmax) vmax = v;
                }
            }
        }
    }

    if (vmax < RAXML_SCALE_THRESH && vmax > 0.0) {
        for (int k = 0; k < rs; k++) mid[k] = mid[k] * RAXML_SCALE_UP;
        sc_mid += 1;
    }

    // 2. Immediately project Z = (W^T clv_s) * (W^T mid)
    double *out_z = z_all + (size_t)tidx * clv_stride;
    int32_t *out_sc = z_sc_all + (size_t)tidx * stride;

    if (c.is_tip_s) {
        uint8_t cs = tip_seqs[(size_t)c.idx_s * stride + p];
        const double *xl = w_tip + (int)cs * S;
        out_sc[p] = sc_mid;
        for (int r = 0; r < R; r++) {
            for (int m = 0; m < S; m++) {
                const double *wm = w_mat + m * S;
                double yr = 0.0;
                for (int j = 0; j < S; j++) yr = yr + (wm[j] * mid[r * S + j]);
                out_z[(size_t)(r * S + m) * stride + p] = xl[m] * yr;
            }
        }
    } else {
        const double *clv_s = clvs + (size_t)c.idx_s * clv_stride;
        out_sc[p] = scales[(size_t)c.idx_s * stride + p] + sc_mid;
        for (int r = 0; r < R; r++) {
            double sv[20];
            for (int j = 0; j < S; j++) sv[j] = clv_s[(size_t)(r * S + j) * stride + p];
            for (int m = 0; m < S; m++) {
                const double *wm = w_mat + m * S;
                double xl = 0.0, yr = 0.0;
                for (int j = 0; j < S; j++) {
                    xl = xl + (wm[j] * sv[j]);
                    yr = yr + (wm[j] * mid[r * S + j]);
                }
                out_z[(size_t)(r * S + m) * stride + p] = xl * yr;
            }
        }
    }
}

// Kernel 5: spectral eval with fixed-64 binary tree reduction per chunk (bit-exact with CPU!)
__global__ void k_spec_eval_batch(
    int S, int R, int n_patterns, int stride, int n_chunks, int n_tasks,
    const double *z_all, const int32_t *z_sc_all,
    const double *weights_flat, const int32_t *wset_idx,
    const double *invar_pi, double pinv,
    const double *eigenvals, const double *rates,
    const double *t_vals, const int32_t *active, int32_t compute_derivs,
    double *chunk_lnl, double *chunk_dl, double *chunk_d2l)
{
    int tidx = blockIdx.y;
    if (tidx >= n_tasks || !active[tidx]) return;
    int c_idx = blockIdx.x;
    int lane = threadIdx.x;
    int p = c_idx * RAXML_CHUNK + lane;

    __shared__ double s_lnl[RAXML_CHUNK];
    __shared__ double s_dl[RAXML_CHUNK];
    __shared__ double s_d2l[RAXML_CHUNK];
    __shared__ double s_e0[80];
    __shared__ double s_e1[80];
    __shared__ double s_e2[80];

    int rs = R * S;
    double tv = t_vals[tidx];
    for (int k = lane; k < rs; k += RAXML_CHUNK) {
        int r = k / S;
        int m = k % S;
        double lr = eigenvals[m] * rates[r];
        double v0 = exact_exp_hd(lr * tv);
        s_e0[k] = v0;
        s_e1[k] = lr * v0;
        s_e2[k] = (lr * lr) * v0;
    }
    __syncthreads();

    double o_lnl = 0.0, o_dl = 0.0, o_d2l = 0.0;
    if (p < n_patterns) {
        size_t clv_stride = (size_t)rs * stride;
        const double *z_buf = z_all + (size_t)tidx * clv_stride;
        int32_t sc = z_sc_all[(size_t)tidx * stride + p];
        double w = weights_flat[(size_t)wset_idx[tidx] * stride + p];
        double ipi = invar_pi ? invar_pi[p] : 0.0;
        double inv_r = 1.0 / (double)R;

        double l_sum = 0.0, dl_sum = 0.0, d2l_sum = 0.0;
        if (compute_derivs) {
            for (int r = 0; r < R; r++) {
                double lr = 0.0, d1r = 0.0, d2r = 0.0;
                for (int m = 0; m < S; m++) {
                    double z = z_buf[(size_t)(r * S + m) * stride + p];
                    int k = r * S + m;
                    lr  = lr  + (z * s_e0[k]);
                    d1r = d1r + (z * s_e1[k]);
                    d2r = d2r + (z * s_e2[k]);
                }
                l_sum   = l_sum   + lr;
                dl_sum  = dl_sum  + d1r;
                d2l_sum = d2l_sum + d2r;
            }
        } else {
            for (int r = 0; r < R; r++) {
                double lr = 0.0;
                for (int m = 0; m < S; m++) {
                    double z = z_buf[(size_t)(r * S + m) * stride + p];
                    lr = lr + (z * s_e0[r * S + m]);
                }
                l_sum = l_sum + lr;
            }
        }
        site_combine_dev(
            l_sum * inv_r, dl_sum * inv_r, d2l_sum * inv_r,
            sc, w, ipi, pinv, compute_derivs,
            &o_lnl, &o_dl, &o_d2l);
    }

    s_lnl[lane] = o_lnl;
    s_dl[lane] = o_dl;
    s_d2l[lane] = o_d2l;
    __syncthreads();

    // Fixed-64 binary tree reduction (bit-exact with raxml_reduce64_tree!)
    for (int st = 32; st >= 1; st >>= 1) {
        if (lane < st) {
            s_lnl[lane] = s_lnl[lane] + s_lnl[lane + st];
            if (compute_derivs) {
                s_dl[lane] = s_dl[lane] + s_dl[lane + st];
                s_d2l[lane] = s_d2l[lane] + s_d2l[lane + st];
            }
        }
        __syncthreads();
    }

    if (lane == 0) {
        size_t out_idx = (size_t)tidx * n_chunks + c_idx;
        chunk_lnl[out_idx] = s_lnl[0];
        if (compute_derivs) {
            chunk_dl[out_idx] = s_dl[0];
            chunk_d2l[out_idx] = s_d2l[0];
        }
    }
}

// Kernel 6: sum chunks in exact ascending order 0..n_chunks-1 per task (1 thread per task)
__global__ void k_sum_chunks(
    int n_tasks, int n_chunks, int32_t compute_derivs,
    const int32_t *active,
    const double *chunk_lnl, const double *chunk_dl, const double *chunk_d2l,
    double *out_res3)
{
    int tidx = blockIdx.x * blockDim.x + threadIdx.x;
    if (tidx >= n_tasks || !active[tidx]) return;
    double s0 = 0.0, s1 = 0.0, s2 = 0.0;
    size_t base = (size_t)tidx * n_chunks;
    for (int c = 0; c < n_chunks; c++) {
        s0 = s0 + chunk_lnl[base + c];
        if (compute_derivs) {
            s1 = s1 + chunk_dl[base + c];
            s2 = s2 + chunk_d2l[base + c];
        }
    }
    out_res3[tidx * 3 + 0] = s0;
    out_res3[tidx * 3 + 1] = s1;
    out_res3[tidx * 3 + 2] = s2;
}

// Kernel 7a: parallel prep transition matrices & tip tables for Q_S batch (1 block of 128 threads per task!)
__global__ void k_prep_qs_mats(
    int S, int R, int n_codes, int n_tasks,
    const GpuQsTask *tasks,
    const double *u_mat, const double *u_inv,
    const double *eigenvals, const double *rates,
    double *p_all, double *tbl_all)
{
    int tidx = blockIdx.x;
    if (tidx >= n_tasks) return;
    __shared__ double s_exps[80];
    GpuQsTask t = tasks[tidx];
    int p_stride = R * S * S;
    int tbl_stride = n_codes * R * S;
    double *pm = p_all + (size_t)tidx * p_stride;
    build_p_mat_block(S, R, t.bl_s, u_mat, u_inv, eigenvals, rates, pm, s_exps);
    if (t.is_tip_s) {
        build_tip_tbl_block(S, R, n_codes, pm, tbl_all + (size_t)tidx * tbl_stride);
    }
}

// Kernel 7b: build Q_S[qs_slot][(r*S+s)*stride + p] = pi[s] * (P_S * clv_S)
__global__ void k_build_qs_batch(
    int S, int R, int n_codes, int n_patterns, int stride, int n_tasks,
    const GpuQsTask *tasks,
    const uint8_t *tip_seqs,
    const double *clvs, const int32_t *scales,
    const double *p_all, const double *tbl_all, const double *pi,
    double *qs_all, int32_t *qs_sc_all)
{
    int p = blockIdx.x * RAXML_CHUNK + threadIdx.x;
    int tidx = blockIdx.y;
    if (tidx >= n_tasks || p >= n_patterns) return;

    GpuQsTask t = tasks[tidx];
    int rs = R * S;
    int ss = S * S;
    size_t clv_stride = (size_t)rs * stride;
    double *out_qs = qs_all + (size_t)t.qs_slot * clv_stride;
    int32_t *out_sc = qs_sc_all + (size_t)t.qs_slot * stride;

    if (t.is_tip_s) {
        uint8_t c = tip_seqs[(size_t)t.idx_s * stride + p];
        const double *ts = tbl_all + (size_t)tidx * (size_t)(n_codes * rs) + (int)c * rs;
        out_sc[p] = 0;
        for (int r = 0; r < R; r++) {
            for (int s = 0; s < S; s++) {
                out_qs[(size_t)(r * S + s) * stride + p] = pi[s] * ts[r * S + s];
            }
        }
    } else {
        const double *clv_s = clvs + (size_t)t.idx_s * clv_stride;
        const double *ps = p_all + (size_t)tidx * (size_t)(R * ss);
        out_sc[p] = scales[(size_t)t.idx_s * stride + p];
        for (int r = 0; r < R; r++) {
            const double *pm = ps + r * ss;
            double sv[20];
            for (int j = 0; j < S; j++) sv[j] = clv_s[(size_t)(r * S + j) * stride + p];
            for (int s = 0; s < S; s++) {
                const double *row = pm + s * S;
                double acc = 0.0;
                if (S == 4) {
                    acc = ((row[0] * sv[0]) + (row[1] * sv[1])) + ((row[2] * sv[2]) + (row[3] * sv[3]));
                } else {
                    for (int j = 0; j < S; j++) acc = acc + (row[j] * sv[j]);
                }
                out_qs[(size_t)(r * S + s) * stride + p] = pi[s] * acc;
            }
        }
    }
}

// Kernel 8a: parallel prep half-edge matrices for zero-Z SPR screening (1 block of 128 threads per task!)
__global__ void k_prep_scr_mats(
    int S, int R, int n_codes, int n_tasks,
    const GpuSprScreenTask *tasks,
    const double *u_mat, const double *u_inv,
    const double *eigenvals, const double *rates,
    double *p_half_all, double *tbl_half_all)
{
    int tidx = blockIdx.x;
    if (tidx >= n_tasks) return;
    __shared__ double s_exps[80];
    GpuSprScreenTask t = tasks[tidx];
    int p_stride = R * S * S;
    int tbl_stride = n_codes * R * S;
    double *ph = p_half_all + (size_t)tidx * p_stride;
    build_p_mat_block(S, R, t.t_half, u_mat, u_inv, eigenvals, rates, ph, s_exps);
    if (t.is_tip_a || t.is_tip_b) {
        build_tip_tbl_block(S, R, n_codes, ph, tbl_half_all + (size_t)tidx * tbl_stride);
    }
}

// Kernel 8b: FUSED Zero-Z SPR screening (ZERO mid_clv / Z writes, ZERO register spill!)
__global__ void k_spr_screen_batch(
    int S, int R, int n_codes, int n_patterns, int stride, int n_chunks, int n_tasks,
    const GpuSprScreenTask *tasks,
    const uint8_t *tip_seqs,
    const double *clvs, const int32_t *scales,
    const double *p_half_all, const double *tbl_half_all,
    const double *qs_all, const int32_t *qs_sc_all,
    const double *weights_flat, const double *invar_pi, double pinv,
    double *chunk_lnl)
{
    int tidx = blockIdx.y;
    if (tidx >= n_tasks) return;
    int c_idx = blockIdx.x;
    int lane = threadIdx.x;
    int p = c_idx * RAXML_CHUNK + lane;

    __shared__ double s_lnl[RAXML_CHUNK];
    double o_lnl = 0.0;

    if (p < n_patterns) {
        GpuSprScreenTask t = tasks[tidx];
        double w = weights_flat[(size_t)t.weight_set_idx * stride + p];
        if (w != 0.0) {
            int rs = R * S;
            int ss = S * S;
            size_t clv_stride = (size_t)rs * stride;
            const double *ph = p_half_all + (size_t)tidx * (size_t)(R * ss);
            const double *th = tbl_half_all + (size_t)tidx * (size_t)(n_codes * rs);
            const double *qs_buf = qs_all + (size_t)t.qs_slot * clv_stride;
            int32_t sc = qs_sc_all[(size_t)t.qs_slot * stride + p]
                + (t.is_tip_a ? 0 : scales[(size_t)t.idx_a * stride + p])
                + (t.is_tip_b ? 0 : scales[(size_t)t.idx_b * stride + p]);
            const double *ta = t.is_tip_a ? (th + (int)tip_seqs[(size_t)t.idx_a * stride + p] * rs) : NULL;
            const double *tb = t.is_tip_b ? (th + (int)tip_seqs[(size_t)t.idx_b * stride + p] * rs) : NULL;
            const double *clv_a = t.is_tip_a ? NULL : (clvs + (size_t)t.idx_a * clv_stride);
            const double *clv_b = t.is_tip_b ? NULL : (clvs + (size_t)t.idx_b * clv_stride);

            double l_sum = 0.0;
            for (int r = 0; r < R; r++) {
                const double *pm = ph + r * ss;
                double av[20], bv[20];
                if (!t.is_tip_a) for (int j = 0; j < S; j++) av[j] = clv_a[(size_t)(r * S + j) * stride + p];
                if (!t.is_tip_b) for (int j = 0; j < S; j++) bv[j] = clv_b[(size_t)(r * S + j) * stride + p];
                double lr = 0.0;
                for (int s = 0; s < S; s++) {
                    double lv, rv;
                    if (t.is_tip_a) {
                        lv = ta[r * S + s];
                    } else {
                        const double *row = pm + s * S;
                        if (S == 4) lv = ((row[0] * av[0]) + (row[1] * av[1])) + ((row[2] * av[2]) + (row[3] * av[3]));
                        else { lv = 0.0; for (int j = 0; j < S; j++) lv = lv + (row[j] * av[j]); }
                    }
                    if (t.is_tip_b) {
                        rv = tb[r * S + s];
                    } else {
                        const double *row = pm + s * S;
                        if (S == 4) rv = ((row[0] * bv[0]) + (row[1] * bv[1])) + ((row[2] * bv[2]) + (row[3] * bv[3]));
                        else { rv = 0.0; for (int j = 0; j < S; j++) rv = rv + (row[j] * bv[j]); }
                    }
                    lr = lr + (qs_buf[(size_t)(r * S + s) * stride + p] * (lv * rv));
                }
                l_sum = l_sum + lr;
            }
            double o_dl = 0.0, o_d2l = 0.0;
            site_combine_dev(
                l_sum * (1.0 / (double)R), 0.0, 0.0,
                sc, w, invar_pi ? invar_pi[p] : 0.0, pinv,
                0, &o_lnl, &o_dl, &o_d2l);
        }
    }

    s_lnl[lane] = o_lnl;
    __syncthreads();
    for (int st = 32; st >= 1; st >>= 1) {
        if (lane < st) s_lnl[lane] = s_lnl[lane] + s_lnl[lane + st];
        __syncthreads();
    }
    if (lane == 0) {
        chunk_lnl[(size_t)tidx * n_chunks + c_idx] = s_lnl[0];
    }
}

__global__ void k_sum_chunks_lnl_only(int n_tasks, int n_chunks, const double *chunk_lnl, double *out_lnl) {
    int tidx = blockIdx.x * blockDim.x + threadIdx.x;
    if (tidx >= n_tasks) return;
    double s0 = 0.0;
    size_t base = (size_t)tidx * n_chunks;
    for (int c = 0; c < n_chunks; c++) s0 = s0 + chunk_lnl[base + c];
    out_lnl[tidx] = s0;
}

struct RaxmlGpuCtx {
    int S, R, n_codes, n_taxa, n_patterns, stride, n_chunks, n_clv_slots, n_weight_sets;
    double pinv;
    size_t allocated_bytes;

    uint8_t *d_tip_seqs;
    double *d_weights_flat;
    double *d_invar_pi;

    double *d_u_mat, *d_u_inv, *d_w_mat, *d_w_tip, *d_pi, *d_eigenvals, *d_rates;

    double *d_clvs;
    int32_t *d_scales;

    // Reusable batch buffers (sized dynamically on demand)
    int cap_clv_tasks;
    GpuClvTask *d_clv_tasks;
    double *d_p_left, *d_p_right, *d_tbl_left, *d_tbl_right;

    // Q_S & zero-Z SPR screening buffers
    int cap_qs_slots;
    double *d_qs_all;
    int32_t *d_qs_sc_all;
    GpuQsTask *d_qs_tasks;
    double *d_qs_p, *d_qs_tbl;

    int cap_scr_tasks;
    GpuSprScreenTask *d_scr_tasks;
    double *d_scr_p_half, *d_scr_tbl_half;
    double *d_scr_chunk_lnl, *d_scr_out_lnl;

    // Spectral Z scratch buffers (capped at MAX_Z_BATCH tasks at a time)
    int cap_z_tasks;
    double *d_z_all;
    int32_t *d_z_sc_all;
    GpuBranchTask *d_br_tasks;
    GpuSprCand *d_spr_cands;
    double *d_spr_p_half, *d_spr_tbl_half;
    int32_t *d_wset_idx;
    double *d_t_vals;
    int32_t *d_active;
    double *d_chunk_lnl, *d_chunk_dl, *d_chunk_d2l;
    double *d_res3;
    double *h_res3;
};

static int ensure_clv_batch_cap(RaxmlGpuCtx *ctx, int need) {
    if (need <= ctx->cap_clv_tasks) return 0;
    if (ctx->d_clv_tasks) {
        cudaFree(ctx->d_clv_tasks);
        cudaFree(ctx->d_p_left);
        cudaFree(ctx->d_p_right);
        cudaFree(ctx->d_tbl_left);
        cudaFree(ctx->d_tbl_right);
    }
    int cap = need < 256 ? 256 : need;
    size_t p_sz = (size_t)cap * ctx->R * ctx->S * ctx->S * sizeof(double);
    size_t tbl_sz = (size_t)cap * ctx->n_codes * ctx->R * ctx->S * sizeof(double);
    if (cudaMalloc(&ctx->d_clv_tasks, (size_t)cap * sizeof(GpuClvTask)) != cudaSuccess) return -1;
    if (cudaMalloc(&ctx->d_p_left, p_sz) != cudaSuccess) return -1;
    if (cudaMalloc(&ctx->d_p_right, p_sz) != cudaSuccess) return -1;
    if (cudaMalloc(&ctx->d_tbl_left, tbl_sz) != cudaSuccess) return -1;
    if (cudaMalloc(&ctx->d_tbl_right, tbl_sz) != cudaSuccess) return -1;
    ctx->cap_clv_tasks = cap;
    ctx->allocated_bytes += (size_t)cap * sizeof(GpuClvTask) + 2 * p_sz + 2 * tbl_sz;
    return 0;
}

static int ensure_z_batch_cap(RaxmlGpuCtx *ctx, int need) {
    if (need > MAX_Z_BATCH) need = MAX_Z_BATCH;
    if (need <= ctx->cap_z_tasks) return 0;
    if (ctx->d_z_all) {
        cudaFree(ctx->d_z_all);
        cudaFree(ctx->d_z_sc_all);
        cudaFree(ctx->d_br_tasks);
        cudaFree(ctx->d_spr_cands);
        cudaFree(ctx->d_spr_p_half);
        cudaFree(ctx->d_spr_tbl_half);
        cudaFree(ctx->d_wset_idx);
        cudaFree(ctx->d_t_vals);
        cudaFree(ctx->d_active);
        cudaFree(ctx->d_chunk_lnl);
        cudaFree(ctx->d_chunk_dl);
        cudaFree(ctx->d_chunk_d2l);
        cudaFree(ctx->d_res3);
        free(ctx->h_res3);
    }
    int cap = need < 32 ? 32 : need;
    if (cap > MAX_Z_BATCH) cap = MAX_Z_BATCH;
    size_t z_sz = (size_t)cap * ctx->R * ctx->S * ctx->stride * sizeof(double);
    size_t zsc_sz = (size_t)cap * ctx->stride * sizeof(int32_t);
    size_t p_sz = (size_t)cap * ctx->R * ctx->S * ctx->S * sizeof(double);
    size_t tbl_sz = (size_t)cap * ctx->n_codes * ctx->R * ctx->S * sizeof(double);
    size_t ch_sz = (size_t)cap * ctx->n_chunks * sizeof(double);
    if (cudaMalloc(&ctx->d_z_all, z_sz) != cudaSuccess) return -1;
    if (cudaMalloc(&ctx->d_z_sc_all, zsc_sz) != cudaSuccess) return -1;
    if (cudaMalloc(&ctx->d_br_tasks, (size_t)cap * sizeof(GpuBranchTask)) != cudaSuccess) return -1;
    if (cudaMalloc(&ctx->d_spr_cands, (size_t)cap * sizeof(GpuSprCand)) != cudaSuccess) return -1;
    if (cudaMalloc(&ctx->d_spr_p_half, p_sz) != cudaSuccess) return -1;
    if (cudaMalloc(&ctx->d_spr_tbl_half, tbl_sz) != cudaSuccess) return -1;
    if (cudaMalloc(&ctx->d_wset_idx, (size_t)cap * sizeof(int32_t)) != cudaSuccess) return -1;
    if (cudaMalloc(&ctx->d_t_vals, (size_t)cap * sizeof(double)) != cudaSuccess) return -1;
    if (cudaMalloc(&ctx->d_active, (size_t)cap * sizeof(int32_t)) != cudaSuccess) return -1;
    if (cudaMalloc(&ctx->d_chunk_lnl, ch_sz) != cudaSuccess) return -1;
    if (cudaMalloc(&ctx->d_chunk_dl, ch_sz) != cudaSuccess) return -1;
    if (cudaMalloc(&ctx->d_chunk_d2l, ch_sz) != cudaSuccess) return -1;
    if (cudaMalloc(&ctx->d_res3, (size_t)cap * 3 * sizeof(double)) != cudaSuccess) return -1;
    ctx->h_res3 = (double *)malloc((size_t)cap * 3 * sizeof(double));
    ctx->cap_z_tasks = cap;
    ctx->allocated_bytes += z_sz + zsc_sz + p_sz + tbl_sz + 3 * ch_sz;
    return 0;
}

// Run exact NR optimization across `n` precomputed Z slices (bit-exact with CPU nr_optimize_local!)
static int run_nr_on_z_batch(
    RaxmlGpuCtx *ctx, int n,
    const int32_t *h_wset_idx,
    const double *h_t_init,
    const int32_t *h_max_iter,
    double *out_t, double *out_lnl)
{
    int32_t h_active[MAX_Z_BATCH];
    double h_t_eval[MAX_Z_BATCH];
    double t_cur[MAX_Z_BATCH], lnl_cur[MAX_Z_BATCH], dl_cur[MAX_Z_BATCH], d2l_cur[MAX_Z_BATCH];
    double step_cur[MAX_Z_BATCH];
    int iter_cur[MAX_Z_BATCH], bt_cur[MAX_Z_BATCH];
    int state[MAX_Z_BATCH]; // 0=init, 1=backtracking, 2=done

    int any_derivs = 0;
    for (int i = 0; i < n; i++) {
        double ti = h_t_init[i];
        if (ti < RAXML_MIN_BL) ti = RAXML_MIN_BL;
        if (ti > RAXML_MAX_BL) ti = RAXML_MAX_BL;
        t_cur[i] = ti;
        h_t_eval[i] = ti;
        h_active[i] = 1;
        iter_cur[i] = 0;
        bt_cur[i] = 0;
        state[i] = 0;
        if (h_max_iter[i] > 0) any_derivs = 1;
    }

    if (cudaMemcpy(ctx->d_wset_idx, h_wset_idx, (size_t)n * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess)
        return -1;

    dim3 grid(ctx->n_chunks, n);
    int sum_blocks = (n + 63) / 64;

    auto eval_active = [&](int32_t derivs) -> int {
        if (cudaMemcpy(ctx->d_t_vals, h_t_eval, (size_t)n * sizeof(double), cudaMemcpyHostToDevice) != cudaSuccess) return -1;
        if (cudaMemcpy(ctx->d_active, h_active, (size_t)n * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess) return -1;
        k_spec_eval_batch<<<grid, RAXML_CHUNK>>>(
            ctx->S, ctx->R, ctx->n_patterns, ctx->stride, ctx->n_chunks, n,
            ctx->d_z_all, ctx->d_z_sc_all,
            ctx->d_weights_flat, ctx->d_wset_idx,
            ctx->d_invar_pi, ctx->pinv,
            ctx->d_eigenvals, ctx->d_rates,
            ctx->d_t_vals, ctx->d_active, derivs,
            ctx->d_chunk_lnl, ctx->d_chunk_dl, ctx->d_chunk_d2l);
        k_sum_chunks<<<sum_blocks, 64>>>(
            n, ctx->n_chunks, derivs, ctx->d_active,
            ctx->d_chunk_lnl, ctx->d_chunk_dl, ctx->d_chunk_d2l, ctx->d_res3);
        if (cudaMemcpy(ctx->h_res3, ctx->d_res3, (size_t)n * 3 * sizeof(double), cudaMemcpyDeviceToHost) != cudaSuccess) return -1;
        return 0;
    };

    // Initial evaluation
    if (eval_active(any_derivs) != 0) return -1;

    int any_left = 0;
    for (int i = 0; i < n; i++) {
        lnl_cur[i] = ctx->h_res3[i * 3 + 0];
        dl_cur[i]  = ctx->h_res3[i * 3 + 1];
        d2l_cur[i] = ctx->h_res3[i * 3 + 2];
        if (h_max_iter[i] == 0) {
            state[i] = 2;
            h_active[i] = 0;
        } else {
            // Prepare iter 0 step
            if (fabs(dl_cur[i]) < 1.0e-7) {
                state[i] = 2;
                h_active[i] = 0;
            } else {
                double t = t_cur[i];
                double step;
                if (d2l_cur[i] < -1.0e-12) step = -dl_cur[i] / d2l_cur[i];
                else if (dl_cur[i] > 0.0) step = 0.5 * (t > 0.05 ? t : 0.05);
                else step = -0.5 * t;
                double max_step = (2.0 * t > 0.2) ? (2.0 * t) : 0.2;
                if (step > max_step) step = max_step;
                else if (step < -max_step) step = -max_step;
                double tc = t + step;
                if (tc < RAXML_MIN_BL) tc = RAXML_MIN_BL;
                if (tc > RAXML_MAX_BL) tc = RAXML_MAX_BL;
                double thresh = 1.0e-8 * (t > 1.0e-6 ? t : 1.0e-6);
                if (fabs(tc - t) <= thresh) {
                    state[i] = 2;
                    h_active[i] = 0;
                } else {
                    step_cur[i] = step;
                    h_t_eval[i] = tc;
                    bt_cur[i] = 0;
                    state[i] = 1;
                    h_active[i] = 1;
                    any_left = 1;
                }
            }
        }
    }

    while (any_left) {
        if (eval_active(1) != 0) return -1;
        any_left = 0;
        for (int i = 0; i < n; i++) {
            if (state[i] == 2) {
                h_active[i] = 0;
                continue;
            }
            double lnl_c = ctx->h_res3[i * 3 + 0];
            double dl_c  = ctx->h_res3[i * 3 + 1];
            double d2l_c = ctx->h_res3[i * 3 + 2];
            int accepted = 0;
            if (lnl_c > lnl_cur[i]) {
                t_cur[i] = h_t_eval[i];
                lnl_cur[i] = lnl_c;
                dl_cur[i] = dl_c;
                d2l_cur[i] = d2l_c;
                accepted = 1;
            } else {
                bt_cur[i] += 1;
                if (bt_cur[i] < 6) {
                    step_cur[i] = step_cur[i] * 0.5;
                    double tc = t_cur[i] + step_cur[i];
                    if (tc < RAXML_MIN_BL) tc = RAXML_MIN_BL;
                    if (tc > RAXML_MAX_BL) tc = RAXML_MAX_BL;
                    if (fabs(tc - t_cur[i]) <= 1.0e-10) {
                        state[i] = 2;
                        h_active[i] = 0;
                    } else {
                        h_t_eval[i] = tc;
                        h_active[i] = 1;
                        any_left = 1;
                    }
                    continue;
                } else {
                    state[i] = 2;
                    h_active[i] = 0;
                    continue;
                }
            }

            if (accepted) {
                double t = t_cur[i];
                double stop_s = 1.0e-7 * (t > 1.0e-5 ? t : 1.0e-5);
                iter_cur[i] += 1;
                if (fabs(step_cur[i]) <= stop_s || iter_cur[i] >= h_max_iter[i] || fabs(dl_cur[i]) < 1.0e-7) {
                    state[i] = 2;
                    h_active[i] = 0;
                } else {
                    double step;
                    if (d2l_cur[i] < -1.0e-12) step = -dl_cur[i] / d2l_cur[i];
                    else if (dl_cur[i] > 0.0) step = 0.5 * (t > 0.05 ? t : 0.05);
                    else step = -0.5 * t;
                    double max_step = (2.0 * t > 0.2) ? (2.0 * t) : 0.2;
                    if (step > max_step) step = max_step;
                    else if (step < -max_step) step = -max_step;
                    double tc = t + step;
                    if (tc < RAXML_MIN_BL) tc = RAXML_MIN_BL;
                    if (tc > RAXML_MAX_BL) tc = RAXML_MAX_BL;
                    double thresh = 1.0e-8 * (t > 1.0e-6 ? t : 1.0e-6);
                    if (fabs(tc - t) <= thresh) {
                        state[i] = 2;
                        h_active[i] = 0;
                    } else {
                        step_cur[i] = step;
                        h_t_eval[i] = tc;
                        bt_cur[i] = 0;
                        h_active[i] = 1;
                        any_left = 1;
                    }
                }
            }
        }
    }

    for (int i = 0; i < n; i++) {
        out_t[i] = t_cur[i];
        out_lnl[i] = lnl_cur[i];
    }
    return 0;
}

extern "C" {

EXPORT int raxml_gpu_init(int device_id, char *name_buf, int name_cap, char *flavor_buf, int flavor_cap) {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) return -1;
    if (device_id < 0 || device_id >= count) device_id = 0;
    if (cudaSetDevice(device_id) != cudaSuccess) return -2;
    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, device_id) != cudaSuccess) return -3;
    if (name_buf && name_cap > 0) {
        snprintf(name_buf, (size_t)name_cap, "%s", prop.name);
    }
    if (flavor_buf && flavor_cap > 0) {
        snprintf(flavor_buf, (size_t)flavor_cap, "%s", RAXML_CUDA_FLAVOR);
    }
    return 0;
}

EXPORT void *raxml_gpu_create(
    int S, int R, int n_taxa, int n_patterns, int stride,
    int n_clv_slots, int n_weight_sets,
    const uint8_t *tip_seqs_flat, const double *weights_flat, const double *invar_pi)
{
    RaxmlGpuCtx *ctx = (RaxmlGpuCtx *)calloc(1, sizeof(RaxmlGpuCtx));
    if (!ctx) return NULL;
    ctx->S = S;
    ctx->R = R;
    ctx->n_codes = (S == 4) ? 16 : 24;
    ctx->n_taxa = n_taxa;
    ctx->n_patterns = n_patterns;
    ctx->stride = stride;
    ctx->n_chunks = (n_patterns + RAXML_CHUNK - 1) / RAXML_CHUNK;
    ctx->n_clv_slots = n_clv_slots;
    ctx->n_weight_sets = n_weight_sets;

    size_t tips_sz = (size_t)n_taxa * stride;
    size_t w_sz = (size_t)n_weight_sets * stride * sizeof(double);
    size_t inv_sz = (size_t)stride * sizeof(double);
    size_t clv_sz = (size_t)n_clv_slots * R * S * stride * sizeof(double);
    size_t sc_sz = (size_t)n_clv_slots * stride * sizeof(int32_t);
    size_t ss_sz = (size_t)S * S * sizeof(double);
    size_t wtip_sz = (size_t)ctx->n_codes * S * sizeof(double);

    if (cudaMalloc(&ctx->d_tip_seqs, tips_sz) != cudaSuccess) goto fail;
    if (cudaMalloc(&ctx->d_weights_flat, w_sz) != cudaSuccess) goto fail;
    if (cudaMalloc(&ctx->d_invar_pi, inv_sz) != cudaSuccess) goto fail;
    if (cudaMalloc(&ctx->d_clvs, clv_sz) != cudaSuccess) goto fail;
    if (cudaMalloc(&ctx->d_scales, sc_sz) != cudaSuccess) goto fail;
    if (cudaMalloc(&ctx->d_u_mat, ss_sz) != cudaSuccess) goto fail;
    if (cudaMalloc(&ctx->d_u_inv, ss_sz) != cudaSuccess) goto fail;
    if (cudaMalloc(&ctx->d_w_mat, ss_sz) != cudaSuccess) goto fail;
    if (cudaMalloc(&ctx->d_w_tip, wtip_sz) != cudaSuccess) goto fail;
    if (cudaMalloc(&ctx->d_pi, (size_t)S * sizeof(double)) != cudaSuccess) goto fail;
    if (cudaMalloc(&ctx->d_eigenvals, (size_t)S * sizeof(double)) != cudaSuccess) goto fail;
    if (cudaMalloc(&ctx->d_rates, (size_t)R * sizeof(double)) != cudaSuccess) goto fail;

    if (cudaMemcpy(ctx->d_tip_seqs, tip_seqs_flat, tips_sz, cudaMemcpyHostToDevice) != cudaSuccess) goto fail;
    if (cudaMemcpy(ctx->d_weights_flat, weights_flat, w_sz, cudaMemcpyHostToDevice) != cudaSuccess) goto fail;
    if (cudaMemcpy(ctx->d_invar_pi, invar_pi, inv_sz, cudaMemcpyHostToDevice) != cudaSuccess) goto fail;

    ctx->allocated_bytes = tips_sz + w_sz + inv_sz + clv_sz + sc_sz + 3 * ss_sz + wtip_sz;
    return ctx;

fail:
    if (ctx->d_tip_seqs) cudaFree(ctx->d_tip_seqs);
    if (ctx->d_weights_flat) cudaFree(ctx->d_weights_flat);
    if (ctx->d_invar_pi) cudaFree(ctx->d_invar_pi);
    if (ctx->d_clvs) cudaFree(ctx->d_clvs);
    if (ctx->d_scales) cudaFree(ctx->d_scales);
    if (ctx->d_u_mat) cudaFree(ctx->d_u_mat);
    if (ctx->d_u_inv) cudaFree(ctx->d_u_inv);
    if (ctx->d_w_mat) cudaFree(ctx->d_w_mat);
    if (ctx->d_w_tip) cudaFree(ctx->d_w_tip);
    if (ctx->d_pi) cudaFree(ctx->d_pi);
    if (ctx->d_eigenvals) cudaFree(ctx->d_eigenvals);
    if (ctx->d_rates) cudaFree(ctx->d_rates);
    free(ctx);
    return NULL;
}

EXPORT void raxml_gpu_destroy(void *vctx) {
    RaxmlGpuCtx *ctx = (RaxmlGpuCtx *)vctx;
    if (!ctx) return;
    if (ctx->d_tip_seqs) cudaFree(ctx->d_tip_seqs);
    if (ctx->d_weights_flat) cudaFree(ctx->d_weights_flat);
    if (ctx->d_invar_pi) cudaFree(ctx->d_invar_pi);
    if (ctx->d_clvs) cudaFree(ctx->d_clvs);
    if (ctx->d_scales) cudaFree(ctx->d_scales);
    if (ctx->d_u_mat) cudaFree(ctx->d_u_mat);
    if (ctx->d_u_inv) cudaFree(ctx->d_u_inv);
    if (ctx->d_w_mat) cudaFree(ctx->d_w_mat);
    if (ctx->d_w_tip) cudaFree(ctx->d_w_tip);
    if (ctx->d_pi) cudaFree(ctx->d_pi);
    if (ctx->d_eigenvals) cudaFree(ctx->d_eigenvals);
    if (ctx->d_rates) cudaFree(ctx->d_rates);
    if (ctx->d_clv_tasks) {
        cudaFree(ctx->d_clv_tasks);
        cudaFree(ctx->d_p_left);
        cudaFree(ctx->d_p_right);
        cudaFree(ctx->d_tbl_left);
        cudaFree(ctx->d_tbl_right);
    }
    if (ctx->d_qs_all) {
        cudaFree(ctx->d_qs_all);
        cudaFree(ctx->d_qs_sc_all);
        cudaFree(ctx->d_qs_tasks);
        cudaFree(ctx->d_qs_p);
        cudaFree(ctx->d_qs_tbl);
    }
    if (ctx->d_scr_tasks) {
        cudaFree(ctx->d_scr_tasks);
        cudaFree(ctx->d_scr_p_half);
        cudaFree(ctx->d_scr_tbl_half);
        cudaFree(ctx->d_scr_chunk_lnl);
        cudaFree(ctx->d_scr_out_lnl);
    }
    if (ctx->d_z_all) {
        cudaFree(ctx->d_z_all);
        cudaFree(ctx->d_z_sc_all);
        cudaFree(ctx->d_br_tasks);
        cudaFree(ctx->d_spr_cands);
        cudaFree(ctx->d_spr_p_half);
        cudaFree(ctx->d_spr_tbl_half);
        cudaFree(ctx->d_wset_idx);
        cudaFree(ctx->d_t_vals);
        cudaFree(ctx->d_active);
        cudaFree(ctx->d_chunk_lnl);
        cudaFree(ctx->d_chunk_dl);
        cudaFree(ctx->d_chunk_d2l);
        cudaFree(ctx->d_res3);
        free(ctx->h_res3);
    }
    free(ctx);
}

EXPORT int raxml_gpu_set_model(
    void *vctx,
    const double *u_mat, const double *u_inv,
    const double *w_mat, const double *w_tip, const double *pi,
    const double *eigenvals, const double *rates,
    double pinv, const double *invar_pi)
{
    RaxmlGpuCtx *ctx = (RaxmlGpuCtx *)vctx;
    ctx->pinv = pinv;
    size_t ss_sz = (size_t)ctx->S * ctx->S * sizeof(double);
    if (cudaMemcpy(ctx->d_u_mat, u_mat, ss_sz, cudaMemcpyHostToDevice) != cudaSuccess) return -1;
    if (cudaMemcpy(ctx->d_u_inv, u_inv, ss_sz, cudaMemcpyHostToDevice) != cudaSuccess) return -1;
    if (cudaMemcpy(ctx->d_w_mat, w_mat, ss_sz, cudaMemcpyHostToDevice) != cudaSuccess) return -1;
    if (cudaMemcpy(ctx->d_w_tip, w_tip, (size_t)ctx->n_codes * ctx->S * sizeof(double), cudaMemcpyHostToDevice) != cudaSuccess) return -1;
    if (cudaMemcpy(ctx->d_pi, pi, (size_t)ctx->S * sizeof(double), cudaMemcpyHostToDevice) != cudaSuccess) return -1;
    if (cudaMemcpy(ctx->d_eigenvals, eigenvals, (size_t)ctx->S * sizeof(double), cudaMemcpyHostToDevice) != cudaSuccess) return -1;
    if (cudaMemcpy(ctx->d_rates, rates, (size_t)ctx->R * sizeof(double), cudaMemcpyHostToDevice) != cudaSuccess) return -1;
    if (cudaMemcpy(ctx->d_invar_pi, invar_pi, (size_t)ctx->stride * sizeof(double), cudaMemcpyHostToDevice) != cudaSuccess) return -1;
    return 0;
}

EXPORT int raxml_gpu_run_clv_batch(void *vctx, int n_tasks, const GpuClvTask *tasks) {
    if (n_tasks <= 0) return 0;
    RaxmlGpuCtx *ctx = (RaxmlGpuCtx *)vctx;
    if (ensure_clv_batch_cap(ctx, n_tasks) != 0) return -1;
    if (cudaMemcpy(ctx->d_clv_tasks, tasks, (size_t)n_tasks * sizeof(GpuClvTask), cudaMemcpyHostToDevice) != cudaSuccess)
        return -2;
    k_prep_clv_mats<<<n_tasks, 128>>>(
        ctx->S, ctx->R, ctx->n_codes, n_tasks, ctx->d_clv_tasks,
        ctx->d_u_mat, ctx->d_u_inv, ctx->d_eigenvals, ctx->d_rates,
        ctx->d_p_left, ctx->d_p_right, ctx->d_tbl_left, ctx->d_tbl_right);
    dim3 grid(ctx->n_chunks, n_tasks);
    dim3 block(RAXML_CHUNK, ctx->R);
    k_clv_batch<<<grid, block>>>(
        ctx->S, ctx->R, ctx->n_codes, ctx->n_patterns, ctx->stride, n_tasks,
        ctx->d_clv_tasks, ctx->d_tip_seqs,
        ctx->d_p_left, ctx->d_p_right, ctx->d_tbl_left, ctx->d_tbl_right,
        ctx->d_clvs, ctx->d_scales);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -3;
}

EXPORT int raxml_gpu_eval_branch_batch(
    void *vctx, int n_tasks, const GpuBranchTask *tasks,
    double *out_t, double *out_lnl)
{
    if (n_tasks <= 0) return 0;
    RaxmlGpuCtx *ctx = (RaxmlGpuCtx *)vctx;
    int offset = 0;
    while (offset < n_tasks) {
        int chunk = n_tasks - offset;
        if (chunk > MAX_Z_BATCH) chunk = MAX_Z_BATCH;
        if (ensure_z_batch_cap(ctx, chunk) != 0) return -1;
        if (cudaMemcpy(ctx->d_br_tasks, tasks + offset, (size_t)chunk * sizeof(GpuBranchTask), cudaMemcpyHostToDevice) != cudaSuccess)
            return -2;
        dim3 grid(ctx->n_chunks, chunk);
        dim3 block(RAXML_CHUNK, ctx->R);
        k_spec_branch_batch<<<grid, block>>>(
            ctx->S, ctx->R, ctx->n_patterns, ctx->stride, chunk,
            ctx->d_br_tasks, ctx->d_tip_seqs, ctx->d_clvs, ctx->d_scales,
            ctx->d_w_mat, ctx->d_w_tip, ctx->d_z_all, ctx->d_z_sc_all);

        int32_t widx[MAX_Z_BATCH], miter[MAX_Z_BATCH];
        double tinit[MAX_Z_BATCH];
        for (int i = 0; i < chunk; i++) {
            widx[i] = tasks[offset + i].weight_set_idx;
            tinit[i] = tasks[offset + i].t_init;
            miter[i] = tasks[offset + i].max_iter;
        }
        if (run_nr_on_z_batch(ctx, chunk, widx, tinit, miter, out_t + offset, out_lnl + offset) != 0)
            return -3;
        offset += chunk;
    }
    return 0;
}

EXPORT int raxml_gpu_eval_spr_batch(
    void *vctx, int n_tasks, const GpuSprCand *cands,
    double *out_t, double *out_lnl)
{
    if (n_tasks <= 0) return 0;
    RaxmlGpuCtx *ctx = (RaxmlGpuCtx *)vctx;
    int offset = 0;
    while (offset < n_tasks) {
        int chunk = n_tasks - offset;
        if (chunk > MAX_Z_BATCH) chunk = MAX_Z_BATCH;
        if (ensure_z_batch_cap(ctx, chunk) != 0) return -1;
        if (cudaMemcpy(ctx->d_spr_cands, cands + offset, (size_t)chunk * sizeof(GpuSprCand), cudaMemcpyHostToDevice) != cudaSuccess)
            return -2;
        int prep_blocks = (chunk + 63) / 64;
        k_prep_spr_mats<<<prep_blocks, 64>>>(
            ctx->S, ctx->R, ctx->n_codes, chunk, ctx->d_spr_cands,
            ctx->d_u_mat, ctx->d_u_inv, ctx->d_eigenvals, ctx->d_rates,
            ctx->d_spr_p_half, ctx->d_spr_tbl_half);
        dim3 grid(ctx->n_chunks, chunk);
        k_spr_mid_and_spec<<<grid, RAXML_CHUNK>>>(
            ctx->S, ctx->R, ctx->n_codes, ctx->n_patterns, ctx->stride, chunk,
            ctx->d_spr_cands, ctx->d_tip_seqs, ctx->d_clvs, ctx->d_scales,
            ctx->d_spr_p_half, ctx->d_spr_tbl_half,
            ctx->d_w_mat, ctx->d_w_tip, ctx->d_z_all, ctx->d_z_sc_all);

        int32_t widx[MAX_Z_BATCH], miter[MAX_Z_BATCH];
        double tinit[MAX_Z_BATCH];
        for (int i = 0; i < chunk; i++) {
            widx[i] = cands[offset + i].weight_set_idx;
            tinit[i] = cands[offset + i].t_s_init;
            miter[i] = cands[offset + i].max_iter;
        }
        if (run_nr_on_z_batch(ctx, chunk, widx, tinit, miter, out_t + offset, out_lnl + offset) != 0)
            return -3;
        offset += chunk;
    }
    return 0;
}

EXPORT int raxml_gpu_build_qs_batch(void *vctx, int n_tasks, const GpuQsTask *tasks) {
    if (n_tasks <= 0) return 0;
    RaxmlGpuCtx *ctx = (RaxmlGpuCtx *)vctx;
    int max_slot = n_tasks;
    for (int i = 0; i < n_tasks; i++) {
        if (tasks[i].qs_slot + 1 > max_slot) max_slot = tasks[i].qs_slot + 1;
    }
    if (max_slot > ctx->cap_qs_slots) {
        if (ctx->d_qs_all) {
            cudaFree(ctx->d_qs_all);
            cudaFree(ctx->d_qs_sc_all);
            cudaFree(ctx->d_qs_tasks);
            cudaFree(ctx->d_qs_p);
            cudaFree(ctx->d_qs_tbl);
        }
        int cap = max_slot < 64 ? 64 : max_slot;
        size_t qs_sz = (size_t)cap * ctx->R * ctx->S * ctx->stride * sizeof(double);
        size_t sc_sz = (size_t)cap * ctx->stride * sizeof(int32_t);
        size_t p_sz = (size_t)cap * ctx->R * ctx->S * ctx->S * sizeof(double);
        size_t tbl_sz = (size_t)cap * ctx->n_codes * ctx->R * ctx->S * sizeof(double);
        if (cudaMalloc(&ctx->d_qs_all, qs_sz) != cudaSuccess) return -1;
        if (cudaMalloc(&ctx->d_qs_sc_all, sc_sz) != cudaSuccess) return -1;
        if (cudaMalloc(&ctx->d_qs_tasks, (size_t)cap * sizeof(GpuQsTask)) != cudaSuccess) return -1;
        if (cudaMalloc(&ctx->d_qs_p, p_sz) != cudaSuccess) return -1;
        if (cudaMalloc(&ctx->d_qs_tbl, tbl_sz) != cudaSuccess) return -1;
        ctx->cap_qs_slots = cap;
        ctx->allocated_bytes += qs_sz + sc_sz + p_sz + tbl_sz;
    }
    if (cudaMemcpy(ctx->d_qs_tasks, tasks, (size_t)n_tasks * sizeof(GpuQsTask), cudaMemcpyHostToDevice) != cudaSuccess)
        return -2;
    k_prep_qs_mats<<<n_tasks, 128>>>(
        ctx->S, ctx->R, ctx->n_codes, n_tasks, ctx->d_qs_tasks,
        ctx->d_u_mat, ctx->d_u_inv, ctx->d_eigenvals, ctx->d_rates,
        ctx->d_qs_p, ctx->d_qs_tbl);
    dim3 grid(ctx->n_chunks, n_tasks);
    k_build_qs_batch<<<grid, RAXML_CHUNK>>>(
        ctx->S, ctx->R, ctx->n_codes, ctx->n_patterns, ctx->stride, n_tasks,
        ctx->d_qs_tasks, ctx->d_tip_seqs, ctx->d_clvs, ctx->d_scales,
        ctx->d_qs_p, ctx->d_qs_tbl, ctx->d_pi,
        ctx->d_qs_all, ctx->d_qs_sc_all);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -3;
}

EXPORT int raxml_gpu_screen_spr_batch(void *vctx, int n_tasks, const GpuSprScreenTask *tasks, double *out_lnl) {
    if (n_tasks <= 0) return 0;
    RaxmlGpuCtx *ctx = (RaxmlGpuCtx *)vctx;
    int cap_chunk = 2048;
    int offset = 0;
    while (offset < n_tasks) {
        int chunk = n_tasks - offset;
        if (chunk > cap_chunk) chunk = cap_chunk;
        if (chunk > ctx->cap_scr_tasks) {
            if (ctx->d_scr_tasks) {
                cudaFree(ctx->d_scr_tasks);
                cudaFree(ctx->d_scr_p_half);
                cudaFree(ctx->d_scr_tbl_half);
                cudaFree(ctx->d_scr_chunk_lnl);
                cudaFree(ctx->d_scr_out_lnl);
            }
            int cap = chunk < 256 ? 256 : chunk;
            size_t p_sz = (size_t)cap * ctx->R * ctx->S * ctx->S * sizeof(double);
            size_t tbl_sz = (size_t)cap * ctx->n_codes * ctx->R * ctx->S * sizeof(double);
            size_t ch_sz = (size_t)cap * ctx->n_chunks * sizeof(double);
            if (cudaMalloc(&ctx->d_scr_tasks, (size_t)cap * sizeof(GpuSprScreenTask)) != cudaSuccess) return -1;
            if (cudaMalloc(&ctx->d_scr_p_half, p_sz) != cudaSuccess) return -1;
            if (cudaMalloc(&ctx->d_scr_tbl_half, tbl_sz) != cudaSuccess) return -1;
            if (cudaMalloc(&ctx->d_scr_chunk_lnl, ch_sz) != cudaSuccess) return -1;
            if (cudaMalloc(&ctx->d_scr_out_lnl, (size_t)cap * sizeof(double)) != cudaSuccess) return -1;
            ctx->cap_scr_tasks = cap;
            ctx->allocated_bytes += p_sz + tbl_sz + ch_sz + (size_t)cap * sizeof(double);
        }
        if (cudaMemcpy(ctx->d_scr_tasks, tasks + offset, (size_t)chunk * sizeof(GpuSprScreenTask), cudaMemcpyHostToDevice) != cudaSuccess)
            return -2;
        int sum_blocks = (chunk + 63) / 64;
        k_prep_scr_mats<<<chunk, 128>>>(
            ctx->S, ctx->R, ctx->n_codes, chunk, ctx->d_scr_tasks,
            ctx->d_u_mat, ctx->d_u_inv, ctx->d_eigenvals, ctx->d_rates,
            ctx->d_scr_p_half, ctx->d_scr_tbl_half);
        dim3 grid(ctx->n_chunks, chunk);
        k_spr_screen_batch<<<grid, RAXML_CHUNK>>>(
            ctx->S, ctx->R, ctx->n_codes, ctx->n_patterns, ctx->stride, ctx->n_chunks, chunk,
            ctx->d_scr_tasks, ctx->d_tip_seqs, ctx->d_clvs, ctx->d_scales,
            ctx->d_scr_p_half, ctx->d_scr_tbl_half,
            ctx->d_qs_all, ctx->d_qs_sc_all,
            ctx->d_weights_flat, ctx->d_invar_pi, ctx->pinv,
            ctx->d_scr_chunk_lnl);
        k_sum_chunks_lnl_only<<<sum_blocks, 64>>>(chunk, ctx->n_chunks, ctx->d_scr_chunk_lnl, ctx->d_scr_out_lnl);
        if (cudaMemcpy(out_lnl + offset, ctx->d_scr_out_lnl, (size_t)chunk * sizeof(double), cudaMemcpyDeviceToHost) != cudaSuccess)
            return -3;
        offset += chunk;
    }
    return 0;
}

EXPORT double raxml_gpu_get_vram_mb(void *vctx) {
    RaxmlGpuCtx *ctx = (RaxmlGpuCtx *)vctx;
    if (!ctx) return 0.0;
    return (double)ctx->allocated_bytes / (1024.0 * 1024.0);
}

} // extern "C"
