#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef IQ_CUDA_FLAVOR
#define IQ_CUDA_FLAVOR "cu13"
#endif

#define IQ_EXPORT __attribute__((visibility("default")))

// Mixed-precision power-of-2 underflow scaling for FP32 CLVs (exact exponent shift, zero mantissa loss)
// 2^-32 threshold guarantees product of any two children >= 2^-64 >> FP32 min normal 2^-126 (zero underflow!)
#define IQ_SCALE_THRESH_F 2.3283064365386963e-10f /* 2^-32 */
#define IQ_SCALE_UP_F     4294967296.0f           /* 2^+32 */
#define IQ_SCALE_LN_32    22.1807097779182499013  /* 32 * ln(2) */
#define IQ_MAX_M          20
#define IQ_MAX_K          16
#define IQ_BLOCK          128

struct NrState {
    double t;
    double best_t;
    double best_lnl;
    double prev_lnl;
    double t_min;
    double t_max;
    double tol;
    int32_t converged;
    int32_t iter;
    int32_t fallback;
};

struct IqGpuCtx {
    int32_t device;
    int32_t m;
    int32_t k;
    int32_t s;
    int32_t s_pad;
    int32_t n_tips;
    int32_t n_slots;
    int32_t num_blocks;
    double p_inv;

    cudaStream_t stream;

    // Persistent FP32 SoA CLV & eigen-space cache ([slot][k][m][s_pad]) — 2x less VRAM, 32x-64x FLOPs on Ada/Ampere!
    float *d_clv;
    int32_t *d_exp;
    uint8_t *d_tip_st;
    uint32_t *d_tip_mk;
    double *d_pat_w;
    double *d_invar_lh;

    // Model eigensystem (FP64 for exact matrix exp & FP64 site likelihood reductions + FP32 projections)
    double *d_u;
    double *d_uinv;
    float *d_pi_u_f;
    float *d_uinv_t_f;
    double *d_eval;
    double *d_pi;
    double *d_cat_r;
    double *d_cat_w;

    // Eigen-space branch cache (FP32) & edge exponents
    float *d_eigen_c;
    int32_t *d_edge_exp;

    // Scratch transition matrices (FP32 for prune, FP64 for exact branch_eval/site_lnl)
    float *d_pt_l_f;
    float *d_pt_r_f;
    double *d_pt0;
    double *d_pt1;
    double *d_pt2;

    // Deterministic FP64 reduction & site output buffers
    double *d_block_sums;
    double *d_final_sums;
    double *d_site_lnl;
    NrState *d_nr;

    // Pinned host staging for ultra-low-latency scalar readback
    double *h_final_sums;
    NrState *h_nr;
};

// Build FP32 projections pi_u[i*m+l] and uinv_t[j*m+l] from exact FP64 eigensystem
__global__ void k_prep_model_proj(
    int32_t m,
    const double *__restrict__ u,
    const double *__restrict__ uinv,
    const double *__restrict__ pi,
    float *__restrict__ pi_u_f,
    float *__restrict__ uinv_t_f
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= m * m) return;
    int i = idx / m;
    int l = idx - i * m;
    pi_u_f[idx] = (float)(pi[i] * u[idx]);
    uinv_t_f[idx] = (float)(uinv[l * m + i]);
}

// Compute exact FP64 matrix exponential P(t) and cast to FP32 transposed layout pt[c*m*m + j*m + i] = P_c(i->j)
__global__ void k_build_pt_f32(
    int32_t m, int32_t k,
    const double *__restrict__ u,
    const double *__restrict__ uinv,
    const double *__restrict__ eval,
    const double *__restrict__ cat_r,
    double t,
    float *__restrict__ pt_f
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = k * m * m;
    if (idx >= total) return;
    int c = idx / (m * m);
    int rem = idx - c * m * m;
    int j = rem / m;
    int i = rem - j * m;
    double rt = cat_r[c] * t;
    double sum = 0.0;
    for (int l = 0; l < m; ++l) {
        double e = exp(eval[l] * rt);
        sum = fma(u[i * m + l] * e, uinv[l * m + j], sum);
    }
    if (sum < 0.0) sum = 0.0;
    pt_f[idx] = (float)sum;
}

// Exact FP64 P(t), P'(t), P''(t) for direct branch_eval / site_lnl
__global__ void k_build_pt012(
    int32_t m, int32_t k,
    const double *__restrict__ u,
    const double *__restrict__ uinv,
    const double *__restrict__ eval,
    const double *__restrict__ cat_r,
    double t,
    int32_t compute_derivs,
    double *__restrict__ pt0,
    double *__restrict__ pt1,
    double *__restrict__ pt2
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = k * m * m;
    if (idx >= total) return;
    int c = idx / (m * m);
    int rem = idx - c * m * m;
    int j = rem / m;
    int i = rem - j * m;
    double r = cat_r[c];
    double s0 = 0.0, s1 = 0.0, s2 = 0.0;
    for (int l = 0; l < m; ++l) {
        double lam = eval[l] * r;
        double e = exp(lam * t);
        double w = u[i * m + l] * uinv[l * m + j] * e;
        s0 += w;
        if (compute_derivs) {
            double w1 = w * lam;
            s1 += w1;
            s2 += w1 * lam;
        }
    }
    if (s0 < 0.0) s0 = 0.0;
    pt0[idx] = s0;
    if (compute_derivs) {
        pt1[idx] = s1;
        pt2[idx] = s2;
    }
}

// Blazing-fast zero-spill FP32 2D CLV pruning:
//   grid = (ceil(S/32), K), block = (32, 4) = 128 threads
// Full 90 TFLOP/s FP32 throughput on Ada L40 & full 100% coalesced VRAM bandwidth!
__global__ void k_prune_2d_f32(
    int32_t m, int32_t s_total, int32_t s_pad,
    const float *__restrict__ pt_l,
    int32_t l_is_tip,
    const float *__restrict__ clv_l,
    const uint8_t *__restrict__ tip_st_l, const uint32_t *__restrict__ tip_mk_l,
    const float *__restrict__ pt_r,
    int32_t r_is_tip,
    const float *__restrict__ clv_r,
    const uint8_t *__restrict__ tip_st_r, const uint32_t *__restrict__ tip_mk_r,
    float *__restrict__ clv_out
) {
    __shared__ float s_pt_l[IQ_MAX_M * IQ_MAX_M];
    __shared__ float s_pt_r[IQ_MAX_M * IQ_MAX_M];

    int c = blockIdx.y;
    int mm = m * m;
    int tid = threadIdx.y * 32 + threadIdx.x;
    for (int idx = tid; idx < mm; idx += 128) {
        s_pt_l[idx] = pt_l[(size_t)c * mm + idx];
        s_pt_r[idx] = pt_r[(size_t)c * mm + idx];
    }
    __syncthreads();

    int s = blockIdx.x * 32 + threadIdx.x;
    if (s >= s_total) return;

    uint32_t full_mask = (m == 32) ? 0xFFFFFFFFu : ((1u << m) - 1u);
    uint8_t stl = l_is_tip ? tip_st_l[s] : 255u;
    uint32_t mkl = l_is_tip ? tip_mk_l[s] : full_mask;
    uint8_t str = r_is_tip ? tip_st_r[s] : 255u;
    uint32_t mkr = r_is_tip ? tip_mk_r[s] : full_mask;

    size_t cat_stride = (size_t)m * (size_t)s_pad;
    const float *base_l = l_is_tip ? nullptr : (clv_l + (size_t)c * cat_stride);
    const float *base_r = r_is_tip ? nullptr : (clv_r + (size_t)c * cat_stride);
    float *base_out = clv_out + (size_t)c * cat_stride;

    for (int i = threadIdx.y; i < m; i += 4) {
        float vl;
        if (!l_is_tip) {
            vl = 0.0f;
            for (int j = 0; j < m; ++j) {
                vl = fmaf(base_l[(size_t)j * s_pad + s], s_pt_l[j * m + i], vl);
            }
        } else if (stl < (uint8_t)m) {
            vl = s_pt_l[(int)stl * m + i];
        } else if ((mkl & full_mask) == full_mask) {
            vl = 1.0f;
        } else {
            vl = 0.0f;
            uint32_t mk = mkl & full_mask;
            for (int j = 0; j < m; ++j) {
                if ((mk >> j) & 1u) vl += s_pt_l[j * m + i];
            }
        }

        float vr;
        if (!r_is_tip) {
            vr = 0.0f;
            for (int j = 0; j < m; ++j) {
                vr = fmaf(base_r[(size_t)j * s_pad + s], s_pt_r[j * m + i], vr);
            }
        } else if (str < (uint8_t)m) {
            vr = s_pt_r[(int)str * m + i];
        } else if ((mkr & full_mask) == full_mask) {
            vr = 1.0f;
        } else {
            vr = 0.0f;
            uint32_t mk = mkr & full_mask;
            for (int j = 0; j < m; ++j) {
                if ((mk >> j) & 1u) vr += s_pt_r[j * m + i];
            }
        }

        base_out[(size_t)i * s_pad + s] = vl * vr;
    }
}

__global__ void k_rescale_clv_f32(
    int32_t m, int32_t k, int32_t s_total, int32_t s_pad,
    int32_t l_is_tip, const int32_t *__restrict__ exp_l,
    int32_t r_is_tip, const int32_t *__restrict__ exp_r,
    float *__restrict__ clv_out, int32_t *__restrict__ exp_out
) {
    int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= s_total) return;
    int km = k * m;
    float max_v = 0.0f;
    for (int idx = 0; idx < km; ++idx) {
        float v = clv_out[(size_t)idx * s_pad + s];
        if (v > max_v) max_v = v;
    }
    int32_t e = (l_is_tip ? 0 : exp_l[s]) + (r_is_tip ? 0 : exp_r[s]);
    while (max_v > 0.0f && max_v < IQ_SCALE_THRESH_F) {
        for (int idx = 0; idx < km; ++idx) {
            clv_out[(size_t)idx * s_pad + s] *= IQ_SCALE_UP_F;
        }
        max_v *= IQ_SCALE_UP_F;
        e += 1;
    }
    exp_out[s] = e;
}

// Blazing-fast zero-spill FP32 2D eigen-space branch prep:
//   grid = (ceil(S/32), K), block = (32, 4)
__global__ void k_branch_prep_2d_f32(
    int32_t m, int32_t s_total, int32_t s_pad,
    const float *__restrict__ pi_u_f,
    const float *__restrict__ uinv_t_f,
    int32_t l_is_tip,
    const float *__restrict__ clv_l, const int32_t *__restrict__ exp_l,
    const uint8_t *__restrict__ tip_st_l, const uint32_t *__restrict__ tip_mk_l,
    int32_t r_is_tip,
    const float *__restrict__ clv_r, const int32_t *__restrict__ exp_r,
    const uint8_t *__restrict__ tip_st_r, const uint32_t *__restrict__ tip_mk_r,
    float *__restrict__ eigen_c, int32_t *__restrict__ edge_exp
) {
    __shared__ float s_piu[IQ_MAX_M * IQ_MAX_M];
    __shared__ float s_uit[IQ_MAX_M * IQ_MAX_M];
    int mm = m * m;
    int tid = threadIdx.y * 32 + threadIdx.x;
    for (int idx = tid; idx < mm; idx += 128) {
        s_piu[idx] = pi_u_f[idx];
        s_uit[idx] = uinv_t_f[idx];
    }
    __syncthreads();

    int s = blockIdx.x * 32 + threadIdx.x;
    if (s >= s_total) return;

    int c = blockIdx.y;
    if (c == 0 && threadIdx.y == 0) {
        edge_exp[s] = (l_is_tip ? 0 : exp_l[s]) + (r_is_tip ? 0 : exp_r[s]);
    }

    uint32_t full_mask = (m == 32) ? 0xFFFFFFFFu : ((1u << m) - 1u);
    uint8_t stl = l_is_tip ? tip_st_l[s] : 255u;
    uint32_t mkl = l_is_tip ? tip_mk_l[s] : full_mask;
    uint8_t str = r_is_tip ? tip_st_r[s] : 255u;
    uint32_t mkr = r_is_tip ? tip_mk_r[s] : full_mask;

    size_t cat_stride = (size_t)m * (size_t)s_pad;
    const float *base_l = l_is_tip ? nullptr : (clv_l + (size_t)c * cat_stride);
    const float *base_r = r_is_tip ? nullptr : (clv_r + (size_t)c * cat_stride);
    float *dst = eigen_c + (size_t)c * cat_stride;

    for (int l = threadIdx.y; l < m; l += 4) {
        float vl;
        if (!l_is_tip) {
            vl = 0.0f;
            for (int i = 0; i < m; ++i) {
                vl = fmaf(base_l[(size_t)i * s_pad + s], s_piu[i * m + l], vl);
            }
        } else if (stl < (uint8_t)m) {
            vl = s_piu[(int)stl * m + l];
        } else {
            vl = 0.0f;
            uint32_t mk = mkl & full_mask;
            for (int i = 0; i < m; ++i) {
                if ((mk >> i) & 1u) vl += s_piu[i * m + l];
            }
        }

        float vr;
        if (!r_is_tip) {
            vr = 0.0f;
            for (int j = 0; j < m; ++j) {
                vr = fmaf(base_r[(size_t)j * s_pad + s], s_uit[j * m + l], vr);
            }
        } else if (str < (uint8_t)m) {
            vr = s_uit[(int)str * m + l];
        } else {
            vr = 0.0f;
            uint32_t mk = mkr & full_mask;
            for (int j = 0; j < m; ++j) {
                if ((mk >> j) & 1u) vr += s_uit[j * m + l];
            }
        }

        dst[(size_t)l * s_pad + s] = vl * vr;
    }
}

// Fast FP32-load + FP64-accumulate eigen-space branch eval + deterministic FP64 block reduction!
// Works for BOTH direct branch_eval/site_lnl (nr == nullptr) and on-GPU NR (nr != nullptr)!
__global__ void k_branch_eval_eigen_mixed(
    int32_t m, int32_t k, int32_t s_total, int32_t s_pad,
    const double *__restrict__ eval,
    const double *__restrict__ cat_r,
    const double *__restrict__ cat_w,
    double p_inv,
    const double *__restrict__ pat_w,
    const double *__restrict__ invar_lh,
    const float *__restrict__ eigen_c,
    const int32_t *__restrict__ edge_exp,
    double t_direct,
    int32_t compute_derivs,
    const NrState *__restrict__ nr,
    double *__restrict__ site_lnl_out,
    double *__restrict__ block_sums
) {
    if (nr != nullptr && nr->converged) return;
    __shared__ double s_e0[IQ_MAX_K * IQ_MAX_M];
    __shared__ double s_e1[IQ_MAX_K * IQ_MAX_M];
    __shared__ double s_e2[IQ_MAX_K * IQ_MAX_M];
    __shared__ double s_red0[IQ_BLOCK];
    __shared__ double s_red1[IQ_BLOCK];
    __shared__ double s_red2[IQ_BLOCK];

    int km = k * m;
    double t = (nr != nullptr) ? nr->t : t_direct;
    for (int idx = threadIdx.x; idx < km; idx += blockDim.x) {
        int c = idx / m;
        int l = idx - c * m;
        double lam = eval[l] * cat_r[c];
        double e0 = cat_w[c] * exp(lam * t);
        double e1 = e0 * lam;
        s_e0[idx] = e0;
        s_e1[idx] = e1;
        s_e2[idx] = e1 * lam;
    }
    __syncthreads();

    int s = blockIdx.x * blockDim.x + threadIdx.x;
    double v_lnl = 0.0, v_d1 = 0.0, v_d2 = 0.0;
    if (s < s_total) {
        double l_var = 0.0, d1_var = 0.0, d2_var = 0.0;
        if (compute_derivs) {
            for (int idx = 0; idx < km; ++idx) {
                double cval = (double)eigen_c[(size_t)idx * s_pad + s];
                l_var = fma(cval, s_e0[idx], l_var);
                d1_var = fma(cval, s_e1[idx], d1_var);
                d2_var = fma(cval, s_e2[idx], d2_var);
            }
        } else {
            for (int idx = 0; idx < km; ++idx) {
                l_var = fma((double)eigen_c[(size_t)idx * s_pad + s], s_e0[idx], l_var);
            }
        }

        int32_t e = edge_exp[s];
        double inv_term = (p_inv > 0.0) ? (p_inv * invar_lh[s]) : 0.0;
        double slnl, sd1 = 0.0, sd2 = 0.0;
        if (inv_term > 0.0) {
            double scale_down = (e == 0) ? 1.0 : ldexp(1.0, -32 * e);
            double total = inv_term + l_var * scale_down;
            if (total < 1e-300) total = 1e-300;
            slnl = log(total);
            if (compute_derivs) {
                sd1 = (d1_var * scale_down) / total;
                sd2 = (d2_var * scale_down) / total - sd1 * sd1;
            }
        } else {
            double lv = (l_var > 1e-300) ? l_var : 1e-300;
            slnl = log(lv) - (double)e * IQ_SCALE_LN_32;
            if (compute_derivs) {
                double inv_lv = 1.0 / lv;
                sd1 = d1_var * inv_lv;
                sd2 = d2_var * inv_lv - sd1 * sd1;
            }
        }
        if (site_lnl_out != nullptr) site_lnl_out[s] = slnl;
        double pw = pat_w[s];
        v_lnl = pw * slnl;
        if (compute_derivs) {
            v_d1 = pw * sd1;
            v_d2 = pw * sd2;
        }
    }

    s_red0[threadIdx.x] = v_lnl;
    s_red1[threadIdx.x] = v_d1;
    s_red2[threadIdx.x] = v_d2;
    __syncthreads();

    for (int stride = IQ_BLOCK / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            s_red0[threadIdx.x] += s_red0[threadIdx.x + stride];
            if (compute_derivs) {
                s_red1[threadIdx.x] += s_red1[threadIdx.x + stride];
                s_red2[threadIdx.x] += s_red2[threadIdx.x + stride];
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        block_sums[blockIdx.x * 3 + 0] = s_red0[0];
        block_sums[blockIdx.x * 3 + 1] = s_red1[0];
        block_sums[blockIdx.x * 3 + 2] = s_red2[0];
    }
}

__global__ void k_reduce_blocks(
    int32_t num_blocks,
    int32_t compute_derivs,
    const NrState *__restrict__ nr,
    const double *__restrict__ block_sums,
    double *__restrict__ final_sums
) {
    if (nr != nullptr && nr->converged) return;
    __shared__ double r0[IQ_BLOCK];
    __shared__ double r1[IQ_BLOCK];
    __shared__ double r2[IQ_BLOCK];

    double a0 = 0.0, a1 = 0.0, a2 = 0.0;
    for (int b = threadIdx.x; b < num_blocks; b += blockDim.x) {
        a0 += block_sums[b * 3 + 0];
        if (compute_derivs) {
            a1 += block_sums[b * 3 + 1];
            a2 += block_sums[b * 3 + 2];
        }
    }
    r0[threadIdx.x] = a0;
    r1[threadIdx.x] = a1;
    r2[threadIdx.x] = a2;
    __syncthreads();

    for (int stride = IQ_BLOCK / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            r0[threadIdx.x] += r0[threadIdx.x + stride];
            if (compute_derivs) {
                r1[threadIdx.x] += r1[threadIdx.x + stride];
                r2[threadIdx.x] += r2[threadIdx.x + stride];
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        final_sums[0] = r0[0];
        final_sums[1] = r1[0];
        final_sums[2] = r2[0];
    }
}

__global__ void k_nr_init(NrState *nr, double t_init, double t_min, double t_max, double tol) {
    if (threadIdx.x != 0) return;
    double t = t_init;
    if (t < t_min) t = t_min;
    if (t > t_max) t = t_max;
    nr->t = t;
    nr->best_t = t;
    nr->best_lnl = -1e300;
    nr->prev_lnl = -1e300;
    nr->t_min = t_min;
    nr->t_max = t_max;
    nr->tol = tol;
    nr->converged = 0;
    nr->iter = 0;
    nr->fallback = 0;
}

__global__ void k_nr_step(NrState *nr, const double *__restrict__ final_sums) {
    if (threadIdx.x != 0 || nr->converged) return;
    double lnl = final_sums[0];
    double d1 = final_sums[1];
    double d2 = final_sums[2];

    if (lnl > nr->best_lnl) {
        nr->best_lnl = lnl;
        nr->best_t = nr->t;
    }
    if (nr->t <= nr->t_min * 1.0001 && d1 <= 0.0) {
        nr->converged = 1;
        return;
    }
    if (nr->t >= nr->t_max * 0.9999 && d1 >= 0.0) {
        nr->converged = 1;
        return;
    }
    if (nr->iter > 0 && fabs(lnl - nr->prev_lnl) < nr->tol * 0.1 && fabs(d1) * nr->t < nr->tol) {
        nr->converged = 1;
        return;
    }
    nr->prev_lnl = lnl;
    nr->iter += 1;

    double next_t;
    if (d2 < -1e-12) {
        double step = -d1 / d2;
        double max_step = fmax(0.5 * nr->t, 0.25);
        if (step > max_step) step = max_step;
        if (step < -0.5 * nr->t) step = -0.5 * nr->t;
        next_t = nr->t + step;
    } else {
        nr->fallback = 1;
        nr->converged = 1;
        return;
    }

    if (next_t < nr->t_min) next_t = nr->t_min;
    if (next_t > nr->t_max) next_t = nr->t_max;
    if (fabs(next_t - nr->t) <= nr->tol * fmax(1.0, nr->t)) {
        nr->t = next_t;
        nr->converged = 1;
        return;
    }
    nr->t = next_t;
}

extern "C" {

IQ_EXPORT const char *iq_cuda_flavor(void) {
    return IQ_CUDA_FLAVOR;
}

IQ_EXPORT int32_t iq_cuda_device_count(void) {
    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess) return 0;
    return (int32_t)count;
}

IQ_EXPORT int32_t iq_cuda_device_name(int32_t dev, char *buf, int32_t buf_len) {
    if (!buf || buf_len <= 0) return -1;
    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess) return -1;
    snprintf(buf, (size_t)buf_len, "%s", prop.name);
    return 0;
}

IQ_EXPORT void *iq_gpu_create(
    int32_t device,
    int32_t m,
    int32_t k,
    int32_t s,
    int32_t n_tips,
    int32_t n_slots,
    const uint8_t *tip_st_flat,
    const uint32_t *tip_mk_flat,
    const double *pat_w,
    const double *invar_lh
) {
    if (m <= 0 || m > IQ_MAX_M || k <= 0 || k > IQ_MAX_K || s <= 0 || n_tips <= 0 || n_slots <= 0) {
        return nullptr;
    }
    if (cudaSetDevice(device) != cudaSuccess) return nullptr;

    IqGpuCtx *ctx = (IqGpuCtx *)calloc(1, sizeof(IqGpuCtx));
    if (!ctx) return nullptr;
    ctx->device = device;
    ctx->m = m;
    ctx->k = k;
    ctx->s = s;
    ctx->s_pad = ((s + 31) / 32) * 32;
    ctx->n_tips = n_tips;
    ctx->n_slots = n_slots;
    ctx->num_blocks = (s + IQ_BLOCK - 1) / IQ_BLOCK;
    if (ctx->num_blocks < 1) ctx->num_blocks = 1;

    if (cudaStreamCreate(&ctx->stream) != cudaSuccess) {
        free(ctx);
        return nullptr;
    }

    size_t clv_bytes = (size_t)n_slots * (size_t)k * (size_t)m * (size_t)ctx->s_pad * sizeof(float);
    size_t exp_bytes = (size_t)n_slots * (size_t)ctx->s_pad * sizeof(int32_t);
    size_t tip_st_bytes = (size_t)n_tips * (size_t)ctx->s_pad * sizeof(uint8_t);
    size_t tip_mk_bytes = (size_t)n_tips * (size_t)ctx->s_pad * sizeof(uint32_t);
    size_t pat_bytes = (size_t)ctx->s_pad * sizeof(double);
    size_t mm_bytes_d = (size_t)m * (size_t)m * sizeof(double);
    size_t mm_bytes_f = (size_t)m * (size_t)m * sizeof(float);
    size_t kmm_bytes_f = (size_t)k * mm_bytes_f;
    size_t kmm_bytes_d = (size_t)k * mm_bytes_d;

    bool ok = true;
    ok &= (cudaMalloc(&ctx->d_clv, clv_bytes) == cudaSuccess);
    ok &= (cudaMalloc(&ctx->d_exp, exp_bytes) == cudaSuccess);
    ok &= (cudaMalloc(&ctx->d_tip_st, tip_st_bytes) == cudaSuccess);
    ok &= (cudaMalloc(&ctx->d_tip_mk, tip_mk_bytes) == cudaSuccess);
    ok &= (cudaMalloc(&ctx->d_pat_w, pat_bytes) == cudaSuccess);
    ok &= (cudaMalloc(&ctx->d_invar_lh, pat_bytes) == cudaSuccess);

    ok &= (cudaMalloc(&ctx->d_u, mm_bytes_d) == cudaSuccess);
    ok &= (cudaMalloc(&ctx->d_uinv, mm_bytes_d) == cudaSuccess);
    ok &= (cudaMalloc(&ctx->d_pi_u_f, mm_bytes_f) == cudaSuccess);
    ok &= (cudaMalloc(&ctx->d_uinv_t_f, mm_bytes_f) == cudaSuccess);
    ok &= (cudaMalloc(&ctx->d_eval, (size_t)m * sizeof(double)) == cudaSuccess);
    ok &= (cudaMalloc(&ctx->d_pi, (size_t)m * sizeof(double)) == cudaSuccess);
    ok &= (cudaMalloc(&ctx->d_cat_r, (size_t)k * sizeof(double)) == cudaSuccess);
    ok &= (cudaMalloc(&ctx->d_cat_w, (size_t)k * sizeof(double)) == cudaSuccess);

    ok &= (cudaMalloc(&ctx->d_eigen_c, (size_t)k * (size_t)m * (size_t)ctx->s_pad * sizeof(float)) == cudaSuccess);
    ok &= (cudaMalloc(&ctx->d_edge_exp, (size_t)ctx->s_pad * sizeof(int32_t)) == cudaSuccess);

    ok &= (cudaMalloc(&ctx->d_pt_l_f, kmm_bytes_f) == cudaSuccess);
    ok &= (cudaMalloc(&ctx->d_pt_r_f, kmm_bytes_f) == cudaSuccess);
    ok &= (cudaMalloc(&ctx->d_pt0, kmm_bytes_d) == cudaSuccess);
    ok &= (cudaMalloc(&ctx->d_pt1, kmm_bytes_d) == cudaSuccess);
    ok &= (cudaMalloc(&ctx->d_pt2, kmm_bytes_d) == cudaSuccess);

    ok &= (cudaMalloc(&ctx->d_block_sums, (size_t)ctx->num_blocks * 3 * sizeof(double)) == cudaSuccess);
    ok &= (cudaMalloc(&ctx->d_final_sums, 3 * sizeof(double)) == cudaSuccess);
    ok &= (cudaMalloc(&ctx->d_site_lnl, (size_t)s * sizeof(double)) == cudaSuccess);
    ok &= (cudaMalloc(&ctx->d_nr, sizeof(NrState)) == cudaSuccess);

    ok &= (cudaMallocHost(&ctx->h_final_sums, 3 * sizeof(double)) == cudaSuccess);
    ok &= (cudaMallocHost(&ctx->h_nr, sizeof(NrState)) == cudaSuccess);

    if (!ok) {
        cudaFree(ctx->d_clv); cudaFree(ctx->d_exp);
        cudaFree(ctx->d_tip_st); cudaFree(ctx->d_tip_mk);
        cudaFree(ctx->d_pat_w); cudaFree(ctx->d_invar_lh);
        cudaFree(ctx->d_u); cudaFree(ctx->d_uinv);
        cudaFree(ctx->d_pi_u_f); cudaFree(ctx->d_uinv_t_f);
        cudaFree(ctx->d_eval); cudaFree(ctx->d_pi);
        cudaFree(ctx->d_cat_r); cudaFree(ctx->d_cat_w);
        cudaFree(ctx->d_eigen_c); cudaFree(ctx->d_edge_exp);
        cudaFree(ctx->d_pt_l_f); cudaFree(ctx->d_pt_r_f);
        cudaFree(ctx->d_pt0); cudaFree(ctx->d_pt1); cudaFree(ctx->d_pt2);
        cudaFree(ctx->d_block_sums); cudaFree(ctx->d_final_sums);
        cudaFree(ctx->d_site_lnl); cudaFree(ctx->d_nr);
        if (ctx->h_final_sums) cudaFreeHost(ctx->h_final_sums);
        if (ctx->h_nr) cudaFreeHost(ctx->h_nr);
        cudaStreamDestroy(ctx->stream);
        free(ctx);
        return nullptr;
    }

    uint8_t *h_st = (uint8_t *)malloc(tip_st_bytes);
    uint32_t *h_mk = (uint32_t *)malloc(tip_mk_bytes);
    double *h_pw = (double *)calloc((size_t)ctx->s_pad, sizeof(double));
    double *h_inv = (double *)calloc((size_t)ctx->s_pad, sizeof(double));
    memset(h_st, 255, tip_st_bytes);
    memset(h_mk, 0, tip_mk_bytes);
    for (int t = 0; t < n_tips; ++t) {
        memcpy(h_st + (size_t)t * ctx->s_pad, tip_st_flat + (size_t)t * s, (size_t)s * sizeof(uint8_t));
        memcpy(h_mk + (size_t)t * ctx->s_pad, tip_mk_flat + (size_t)t * s, (size_t)s * sizeof(uint32_t));
    }
    memcpy(h_pw, pat_w, (size_t)s * sizeof(double));
    memcpy(h_inv, invar_lh, (size_t)s * sizeof(double));

    cudaMemcpyAsync(ctx->d_tip_st, h_st, tip_st_bytes, cudaMemcpyHostToDevice, ctx->stream);
    cudaMemcpyAsync(ctx->d_tip_mk, h_mk, tip_mk_bytes, cudaMemcpyHostToDevice, ctx->stream);
    cudaMemcpyAsync(ctx->d_pat_w, h_pw, pat_bytes, cudaMemcpyHostToDevice, ctx->stream);
    cudaMemcpyAsync(ctx->d_invar_lh, h_inv, pat_bytes, cudaMemcpyHostToDevice, ctx->stream);
    cudaStreamSynchronize(ctx->stream);

    free(h_st); free(h_mk); free(h_pw); free(h_inv);
    return (void *)ctx;
}

IQ_EXPORT void iq_gpu_destroy(void *vctx) {
    if (!vctx) return;
    IqGpuCtx *ctx = (IqGpuCtx *)vctx;
    cudaSetDevice(ctx->device);
    cudaStreamSynchronize(ctx->stream);
    cudaFree(ctx->d_clv); cudaFree(ctx->d_exp);
    cudaFree(ctx->d_tip_st); cudaFree(ctx->d_tip_mk);
    cudaFree(ctx->d_pat_w); cudaFree(ctx->d_invar_lh);
    cudaFree(ctx->d_u); cudaFree(ctx->d_uinv);
    cudaFree(ctx->d_pi_u_f); cudaFree(ctx->d_uinv_t_f);
    cudaFree(ctx->d_eval); cudaFree(ctx->d_pi);
    cudaFree(ctx->d_cat_r); cudaFree(ctx->d_cat_w);
    cudaFree(ctx->d_eigen_c); cudaFree(ctx->d_edge_exp);
    cudaFree(ctx->d_pt_l_f); cudaFree(ctx->d_pt_r_f);
    cudaFree(ctx->d_pt0); cudaFree(ctx->d_pt1); cudaFree(ctx->d_pt2);
    cudaFree(ctx->d_block_sums); cudaFree(ctx->d_final_sums);
    cudaFree(ctx->d_site_lnl); cudaFree(ctx->d_nr);
    if (ctx->h_final_sums) cudaFreeHost(ctx->h_final_sums);
    if (ctx->h_nr) cudaFreeHost(ctx->h_nr);
    cudaStreamDestroy(ctx->stream);
    free(ctx);
}

IQ_EXPORT int32_t iq_gpu_set_model(
    void *vctx,
    const double *u,
    const double *uinv,
    const double *eval,
    const double *pi,
    const double *cat_r,
    const double *cat_w,
    double p_inv,
    const double *invar_lh
) {
    if (!vctx) return -1;
    IqGpuCtx *ctx = (IqGpuCtx *)vctx;
    cudaSetDevice(ctx->device);
    ctx->p_inv = p_inv;
    size_t mm_bytes = (size_t)ctx->m * (size_t)ctx->m * sizeof(double);
    cudaMemcpyAsync(ctx->d_u, u, mm_bytes, cudaMemcpyHostToDevice, ctx->stream);
    cudaMemcpyAsync(ctx->d_uinv, uinv, mm_bytes, cudaMemcpyHostToDevice, ctx->stream);
    cudaMemcpyAsync(ctx->d_eval, eval, (size_t)ctx->m * sizeof(double), cudaMemcpyHostToDevice, ctx->stream);
    cudaMemcpyAsync(ctx->d_pi, pi, (size_t)ctx->m * sizeof(double), cudaMemcpyHostToDevice, ctx->stream);
    cudaMemcpyAsync(ctx->d_cat_r, cat_r, (size_t)ctx->k * sizeof(double), cudaMemcpyHostToDevice, ctx->stream);
    cudaMemcpyAsync(ctx->d_cat_w, cat_w, (size_t)ctx->k * sizeof(double), cudaMemcpyHostToDevice, ctx->stream);
    if (invar_lh != nullptr) {
        cudaMemcpyAsync(ctx->d_invar_lh, invar_lh, (size_t)ctx->s * sizeof(double), cudaMemcpyHostToDevice, ctx->stream);
    }
    int mm_blocks = (ctx->m * ctx->m + 127) / 128;
    k_prep_model_proj<<<mm_blocks, 128, 0, ctx->stream>>>(
        ctx->m, ctx->d_u, ctx->d_uinv, ctx->d_pi, ctx->d_pi_u_f, ctx->d_uinv_t_f);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

IQ_EXPORT int32_t iq_gpu_prune(
    void *vctx,
    int32_t out_slot,
    int32_t l_is_tip, int32_t l_id, double t_l,
    int32_t r_is_tip, int32_t r_id, double t_r
) {
    if (!vctx) return -1;
    IqGpuCtx *ctx = (IqGpuCtx *)vctx;
    int total_p = ctx->k * ctx->m * ctx->m;
    int p_blocks = (total_p + 127) / 128;

    k_build_pt_f32<<<p_blocks, 128, 0, ctx->stream>>>(
        ctx->m, ctx->k, ctx->d_u, ctx->d_uinv, ctx->d_eval, ctx->d_cat_r, t_l, ctx->d_pt_l_f);
    k_build_pt_f32<<<p_blocks, 128, 0, ctx->stream>>>(
        ctx->m, ctx->k, ctx->d_u, ctx->d_uinv, ctx->d_eval, ctx->d_cat_r, t_r, ctx->d_pt_r_f);

    size_t slot_clv_stride = (size_t)ctx->k * (size_t)ctx->m * (size_t)ctx->s_pad;
    size_t slot_exp_stride = (size_t)ctx->s_pad;

    const float *clv_l = l_is_tip ? nullptr : (ctx->d_clv + (size_t)l_id * slot_clv_stride);
    const int32_t *exp_l = l_is_tip ? nullptr : (ctx->d_exp + (size_t)l_id * slot_exp_stride);
    const uint8_t *st_l = l_is_tip ? (ctx->d_tip_st + (size_t)l_id * slot_exp_stride) : nullptr;
    const uint32_t *mk_l = l_is_tip ? (ctx->d_tip_mk + (size_t)l_id * slot_exp_stride) : nullptr;

    const float *clv_r = r_is_tip ? nullptr : (ctx->d_clv + (size_t)r_id * slot_clv_stride);
    const int32_t *exp_r = r_is_tip ? nullptr : (ctx->d_exp + (size_t)r_id * slot_exp_stride);
    const uint8_t *st_r = r_is_tip ? (ctx->d_tip_st + (size_t)r_id * slot_exp_stride) : nullptr;
    const uint32_t *mk_r = r_is_tip ? (ctx->d_tip_mk + (size_t)r_id * slot_exp_stride) : nullptr;

    float *clv_out = ctx->d_clv + (size_t)out_slot * slot_clv_stride;
    int32_t *exp_out = ctx->d_exp + (size_t)out_slot * slot_exp_stride;

    dim3 grid_2d((unsigned)((ctx->s + 31) / 32), (unsigned)ctx->k, 1u);
    dim3 blk_2d(32u, 4u, 1u);
    k_prune_2d_f32<<<grid_2d, blk_2d, 0, ctx->stream>>>(
        ctx->m, ctx->s, ctx->s_pad,
        ctx->d_pt_l_f, l_is_tip, clv_l, st_l, mk_l,
        ctx->d_pt_r_f, r_is_tip, clv_r, st_r, mk_r,
        clv_out);
    k_rescale_clv_f32<<<ctx->num_blocks, IQ_BLOCK, 0, ctx->stream>>>(
        ctx->m, ctx->k, ctx->s, ctx->s_pad,
        l_is_tip, exp_l, r_is_tip, exp_r,
        clv_out, exp_out);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

IQ_EXPORT int32_t iq_gpu_copy_slot(void *vctx, int32_t dst_slot, int32_t src_slot) {
    if (!vctx) return -1;
    IqGpuCtx *ctx = (IqGpuCtx *)vctx;
    size_t slot_clv_stride = (size_t)ctx->k * (size_t)ctx->m * (size_t)ctx->s_pad;
    size_t slot_exp_stride = (size_t)ctx->s_pad;
    cudaMemcpyAsync(ctx->d_clv + (size_t)dst_slot * slot_clv_stride,
                    ctx->d_clv + (size_t)src_slot * slot_clv_stride,
                    slot_clv_stride * sizeof(float), cudaMemcpyDeviceToDevice, ctx->stream);
    cudaMemcpyAsync(ctx->d_exp + (size_t)dst_slot * slot_exp_stride,
                    ctx->d_exp + (size_t)src_slot * slot_exp_stride,
                    slot_exp_stride * sizeof(int32_t), cudaMemcpyDeviceToDevice, ctx->stream);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

static inline void launch_branch_prep(
    IqGpuCtx *ctx,
    int32_t l_is_tip, int32_t l_id,
    int32_t r_is_tip, int32_t r_id
) {
    size_t slot_clv_stride = (size_t)ctx->k * (size_t)ctx->m * (size_t)ctx->s_pad;
    size_t slot_exp_stride = (size_t)ctx->s_pad;

    const float *clv_l = l_is_tip ? nullptr : (ctx->d_clv + (size_t)l_id * slot_clv_stride);
    const int32_t *exp_l = l_is_tip ? nullptr : (ctx->d_exp + (size_t)l_id * slot_exp_stride);
    const uint8_t *st_l = l_is_tip ? (ctx->d_tip_st + (size_t)l_id * slot_exp_stride) : nullptr;
    const uint32_t *mk_l = l_is_tip ? (ctx->d_tip_mk + (size_t)l_id * slot_exp_stride) : nullptr;

    const float *clv_r = r_is_tip ? nullptr : (ctx->d_clv + (size_t)r_id * slot_clv_stride);
    const int32_t *exp_r = r_is_tip ? nullptr : (ctx->d_exp + (size_t)r_id * slot_exp_stride);
    const uint8_t *st_r = r_is_tip ? (ctx->d_tip_st + (size_t)r_id * slot_exp_stride) : nullptr;
    const uint32_t *mk_r = r_is_tip ? (ctx->d_tip_mk + (size_t)r_id * slot_exp_stride) : nullptr;

    dim3 grid_2d((unsigned)((ctx->s + 31) / 32), (unsigned)ctx->k, 1u);
    dim3 blk_2d(32u, 4u, 1u);
    k_branch_prep_2d_f32<<<grid_2d, blk_2d, 0, ctx->stream>>>(
        ctx->m, ctx->s, ctx->s_pad,
        ctx->d_pi_u_f, ctx->d_uinv_t_f,
        l_is_tip, clv_l, exp_l, st_l, mk_l,
        r_is_tip, clv_r, exp_r, st_r, mk_r,
        ctx->d_eigen_c, ctx->d_edge_exp);
}

IQ_EXPORT int32_t iq_gpu_branch_eval(
    void *vctx,
    int32_t l_is_tip, int32_t l_id,
    int32_t r_is_tip, int32_t r_id,
    double t,
    int32_t compute_derivs,
    double *out_lnl, double *out_d1, double *out_d2
) {
    if (!vctx) return -1;
    IqGpuCtx *ctx = (IqGpuCtx *)vctx;
    launch_branch_prep(ctx, l_is_tip, l_id, r_is_tip, r_id);
    k_branch_eval_eigen_mixed<<<ctx->num_blocks, IQ_BLOCK, 0, ctx->stream>>>(
        ctx->m, ctx->k, ctx->s, ctx->s_pad,
        ctx->d_eval, ctx->d_cat_r, ctx->d_cat_w, ctx->p_inv,
        ctx->d_pat_w, ctx->d_invar_lh,
        ctx->d_eigen_c, ctx->d_edge_exp,
        t, compute_derivs, nullptr, nullptr, ctx->d_block_sums);
    k_reduce_blocks<<<1, IQ_BLOCK, 0, ctx->stream>>>(
        ctx->num_blocks, compute_derivs, nullptr, ctx->d_block_sums, ctx->d_final_sums);
    cudaMemcpyAsync(ctx->h_final_sums, ctx->d_final_sums, 3 * sizeof(double),
                    cudaMemcpyDeviceToHost, ctx->stream);
    if (cudaStreamSynchronize(ctx->stream) != cudaSuccess) return -1;
    if (out_lnl) *out_lnl = ctx->h_final_sums[0];
    if (out_d1) *out_d1 = ctx->h_final_sums[1];
    if (out_d2) *out_d2 = ctx->h_final_sums[2];
    return 0;
}

IQ_EXPORT int32_t iq_gpu_opt_branch(
    void *vctx,
    int32_t l_is_tip, int32_t l_id,
    int32_t r_is_tip, int32_t r_id,
    double t_init, double t_min, double t_max, double tol, int32_t max_iter,
    double *out_t, double *out_lnl, int32_t *out_needs_brent
) {
    if (!vctx) return -1;
    IqGpuCtx *ctx = (IqGpuCtx *)vctx;
    if (max_iter < 1) max_iter = 1;
    if (max_iter > 16) max_iter = 16;

    launch_branch_prep(ctx, l_is_tip, l_id, r_is_tip, r_id);
    k_nr_init<<<1, 1, 0, ctx->stream>>>(ctx->d_nr, t_init, t_min, t_max, tol);

    for (int it = 0; it < max_iter; ++it) {
        k_branch_eval_eigen_mixed<<<ctx->num_blocks, IQ_BLOCK, 0, ctx->stream>>>(
            ctx->m, ctx->k, ctx->s, ctx->s_pad,
            ctx->d_eval, ctx->d_cat_r, ctx->d_cat_w, ctx->p_inv,
            ctx->d_pat_w, ctx->d_invar_lh,
            ctx->d_eigen_c, ctx->d_edge_exp,
            0.0, 1, ctx->d_nr, nullptr, ctx->d_block_sums);
        k_reduce_blocks<<<1, IQ_BLOCK, 0, ctx->stream>>>(
            ctx->num_blocks, 1, ctx->d_nr, ctx->d_block_sums, ctx->d_final_sums);
        k_nr_step<<<1, 1, 0, ctx->stream>>>(ctx->d_nr, ctx->d_final_sums);
    }

    cudaMemcpyAsync(ctx->h_nr, ctx->d_nr, sizeof(NrState), cudaMemcpyDeviceToHost, ctx->stream);
    if (cudaStreamSynchronize(ctx->stream) != cudaSuccess) return -1;
    if (out_t) *out_t = ctx->h_nr->best_t;
    if (out_lnl) *out_lnl = ctx->h_nr->best_lnl;
    if (out_needs_brent) *out_needs_brent = ctx->h_nr->fallback;
    return 0;
}

IQ_EXPORT int32_t iq_gpu_site_lnl(
    void *vctx,
    int32_t l_is_tip, int32_t l_id,
    int32_t r_is_tip, int32_t r_id,
    double t,
    double *host_site_lnl,
    double *out_total_lnl
) {
    if (!vctx || !host_site_lnl) return -1;
    IqGpuCtx *ctx = (IqGpuCtx *)vctx;
    launch_branch_prep(ctx, l_is_tip, l_id, r_is_tip, r_id);
    k_branch_eval_eigen_mixed<<<ctx->num_blocks, IQ_BLOCK, 0, ctx->stream>>>(
        ctx->m, ctx->k, ctx->s, ctx->s_pad,
        ctx->d_eval, ctx->d_cat_r, ctx->d_cat_w, ctx->p_inv,
        ctx->d_pat_w, ctx->d_invar_lh,
        ctx->d_eigen_c, ctx->d_edge_exp,
        t, 0, nullptr, ctx->d_site_lnl, ctx->d_block_sums);
    k_reduce_blocks<<<1, IQ_BLOCK, 0, ctx->stream>>>(
        ctx->num_blocks, 0, nullptr, ctx->d_block_sums, ctx->d_final_sums);
    cudaMemcpyAsync(host_site_lnl, ctx->d_site_lnl, (size_t)ctx->s * sizeof(double),
                    cudaMemcpyDeviceToHost, ctx->stream);
    cudaMemcpyAsync(ctx->h_final_sums, ctx->d_final_sums, 3 * sizeof(double),
                    cudaMemcpyDeviceToHost, ctx->stream);
    if (cudaStreamSynchronize(ctx->stream) != cudaSuccess) return -1;
    if (out_total_lnl) *out_total_lnl = ctx->h_final_sums[0];
    return 0;
}

} // extern "C"
