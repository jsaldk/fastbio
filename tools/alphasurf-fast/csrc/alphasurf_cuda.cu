/* Dual-CUDA (13 & 12) GPU engine for alphasurf-fast (sm_75..sm_120):
 * 1. Single-kernel Fused Batched GPU FP64 Thick-Restart Lanczos (b=1, m_max=128):
 *    - 1 block of 128 threads per structure (zero host-device syncs during Lanczos!)
 *    - 32-lane warp-parallel CSC LDL^T triangular solve (zero race conditions!)
 *    - Analytic connected-component null-space deflation
 *    - 4-warp coalesced column-major Kahan-Parlett DGKS reorthogonalization
 *    - Direct tridiagonal TQL2 on Cycle 1 (zero Householder TRED2), dense fallback on Cycle >= 2
 *    - Writes final evals & evecs directly into GPU encoder tensors (zero PCIe round-trip!)
 * 2. Fused Packed AlphaSurfCleanroomEncoder with cuBLASLt Tensor Cores
 *    (FP16 / BF16 / TF32 / FP32), fused spectral projection+decay, fused spectral diffusion,
 *    atomic-free CSR edge_gradient+concat, fused residual+LayerNorm, and GPU 2048-d pooling.
 */
#include "alphasurf_cuda.h"

#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK_CUDA(call, err_buf, err_len)                                          \
    do {                                                                            \
        cudaError_t _e = (call);                                                    \
        if (_e != cudaSuccess) {                                                    \
            if ((err_buf) && (err_len) > 0)                                         \
                snprintf((err_buf), (err_len), "CUDA error %s at line %d",          \
                         cudaGetErrorString(_e), __LINE__);                         \
            return -1;                                                              \
        }                                                                           \
    } while (0)

#define CHECK_CUDA_PTR(call, err_buf, err_len)                                      \
    do {                                                                            \
        cudaError_t _e = (call);                                                    \
        if (_e != cudaSuccess) {                                                    \
            if ((err_buf) && (err_len) > 0)                                         \
                snprintf((err_buf), (err_len), "CUDA error %s at line %d",          \
                         cudaGetErrorString(_e), __LINE__);                         \
            return NULL;                                                            \
        }                                                                           \
    } while (0)

/* ============================================================================
 * Encoder & Pooling Kernels (Zero Atomics, 100% Deterministic)
 * ============================================================================ */

__global__ void k_f32_to_fp16(const float *__restrict__ src, __half *__restrict__ dst, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half_rn(src[i]);
}

__global__ void k_f32_to_bf16(const float *__restrict__ src, __nv_bfloat16 *__restrict__ dst, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2bfloat16_rn(src[i]);
}

__global__ void k_add_bias_gelu(
    float *__restrict__ x,
    const float *__restrict__ bias,
    int rows,
    int cols,
    int apply_gelu
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)rows * (size_t)cols;
    if (idx >= total) return;
    int c = (int)(idx % (size_t)cols);
    float v = x[idx] + bias[c];
    if (apply_gelu) {
        v = 0.5f * v * (1.0f + erff(v * 0.70710678118654752440f));
    }
    x[idx] = v;
}

__global__ void k_build_struct_of_vertex(
    int B,
    const int32_t *__restrict__ struct_v_off,
    int32_t *__restrict__ struct_of
) {
    int s = blockIdx.x;
    if (s >= B) return;
    int v0 = struct_v_off[s];
    int v1 = struct_v_off[s + 1];
    for (int v = v0 + threadIdx.x; v < v1; v += blockDim.x) {
        struct_of[v] = s;
    }
}

__global__ void k_scale_phi_mass(
    int total_v,
    int max_modes,
    const float *__restrict__ evecs,
    const float *__restrict__ mass,
    float *__restrict__ phi_m
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)total_v * (size_t)max_modes;
    if (idx >= total) return;
    int v = (int)(idx / (size_t)max_modes);
    phi_m[idx] = evecs[idx] * mass[v];
}

__global__ void k_spectral_proj_decay(
    int B,
    int max_modes,
    int dim,
    const int32_t *__restrict__ struct_v_off,
    const int32_t *__restrict__ struct_k,
    const float *__restrict__ phi_m,
    const float *__restrict__ x,
    const float *__restrict__ evals,
    const float *__restrict__ time_vec,
    float *__restrict__ coeff
) {
    int s = blockIdx.x;
    int m = blockIdx.y;
    int c = threadIdx.x;
    if (s >= B || m >= max_modes || c >= dim) return;
    int k_s = struct_k[s];
    size_t out_idx = ((size_t)s * max_modes + m) * dim + c;
    if (m >= k_s) {
        coeff[out_idx] = 0.0f;
        return;
    }
    int v0 = struct_v_off[s];
    int v1 = struct_v_off[s + 1];
    float acc = 0.0f;
    for (int v = v0; v < v1; v++) {
        float pm = phi_m[(size_t)v * max_modes + m];
        acc = fmaf(pm, x[(size_t)v * dim + c], acc);
    }
    float ev = evals[(size_t)s * max_modes + m];
    coeff[out_idx] = acc * expf(-ev * time_vec[c]);
}

__global__ void k_spectral_diffuse(
    int total_v,
    int max_modes,
    int dim,
    const int32_t *__restrict__ struct_of,
    const int32_t *__restrict__ struct_k,
    const float *__restrict__ evecs,
    const float *__restrict__ coeff,
    float *__restrict__ diffused
) {
    int v = blockIdx.x;
    int c = threadIdx.x;
    if (v >= total_v || c >= dim) return;

    __shared__ float s_phi[64];
    int s = struct_of[v];
    int k_s = struct_k[s];
    if (c < k_s) s_phi[c] = evecs[(size_t)v * max_modes + c];
    __syncthreads();

    const float *cs = coeff + ((size_t)s * max_modes) * dim + c;
    float acc = 0.0f;
    for (int m = 0; m < k_s; m++) {
        acc = fmaf(s_phi[m], cs[(size_t)m * dim], acc);
    }
    diffused[(size_t)v * dim + c] = acc;
}

__global__ void k_edge_grad_concat(
    int total_v,
    int dim,
    const float *__restrict__ features,
    const float *__restrict__ diffused,
    const int32_t *__restrict__ grad_ptr,
    const int32_t *__restrict__ grad_nbr,
    const float *__restrict__ grad_inv_deg,
    float *__restrict__ cat_out
) {
    int v = blockIdx.x;
    int c = threadIdx.x;
    if (v >= total_v || c >= dim) return;

    float fv = features[(size_t)v * dim + c];
    float dv = diffused[(size_t)v * dim + c];
    int p0 = grad_ptr[v];
    int p1 = grad_ptr[v + 1];
    float g = 0.0f;
    if (p0 < p1) {
        float acc = 0.0f;
        for (int p = p0; p < p1; p++) {
            int u = grad_nbr[p];
            float diff = dv - diffused[(size_t)u * dim + c];
            acc = fmaf(diff, diff, acc);
        }
        g = sqrtf(acc * grad_inv_deg[v] + 1e-8f);
    }

    float *out = cat_out + (size_t)v * (3 * dim);
    out[c] = fv;
    out[dim + c] = dv;
    out[2 * dim + c] = g;
}

__global__ void k_res_layernorm(
    int total_v,
    int dim,
    const float *__restrict__ x,
    const float *__restrict__ delta,
    const float *__restrict__ weight,
    const float *__restrict__ bias,
    float *__restrict__ out
) {
    int v = blockIdx.x;
    int c = threadIdx.x;
    if (v >= total_v || c >= dim) return;

    double val = (double)x[(size_t)v * dim + c];
    if (delta != NULL) val += (double)delta[(size_t)v * dim + c];

    double sum = val;
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, off);
    __shared__ double s_red[4];
    int lane = c & 31, wid = c >> 5;
    if (lane == 0) s_red[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        double tot = (lane < (dim >> 5)) ? s_red[lane] : 0.0;
        for (int off = 16; off > 0; off >>= 1) tot += __shfl_down_sync(0xffffffffu, tot, off);
        if (lane == 0) s_red[0] = tot / (double)dim;
    }
    __syncthreads();
    double mu = s_red[0];

    double diff = val - mu;
    double sq = diff * diff;
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xffffffffu, sq, off);
    if (lane == 0) s_red[wid] = sq;
    __syncthreads();
    if (wid == 0) {
        double tot = (lane < (dim >> 5)) ? s_red[lane] : 0.0;
        for (int off = 16; off > 0; off >>= 1) tot += __shfl_down_sync(0xffffffffu, tot, off);
        if (lane == 0) s_red[0] = 1.0 / sqrt(tot / (double)dim + 1e-5);
    }
    __syncthreads();
    out[(size_t)v * dim + c] = (float)(diff * s_red[0]) * weight[c] + bias[c];
}

__global__ void k_pool_protein(
    int B,
    int out_dim,
    const int32_t *__restrict__ struct_v_off,
    const float *__restrict__ vert_emb,
    float *__restrict__ pooled_out
) {
    int s = blockIdx.x;
    if (s >= B) return;
    int v0 = struct_v_off[s];
    int v1 = struct_v_off[s + 1];
    int n = v1 - v0;
    if (n <= 0) return;
    double inv_n = 1.0 / (double)n;
    float *dst = pooled_out + (size_t)s * (4 * out_dim);

    for (int c = threadIdx.x; c < out_dim; c += blockDim.x) {
        double sum = 0.0;
        float mn = 3.402823466e+38f;
        float mx = -3.402823466e+38f;
        for (int v = v0; v < v1; v++) {
            float val = vert_emb[(size_t)v * out_dim + c];
            sum += (double)val;
            if (val < mn) mn = val;
            if (val > mx) mx = val;
        }
        double mu = sum * inv_n;
        double var = 0.0;
        for (int v = v0; v < v1; v++) {
            double d = (double)vert_emb[(size_t)v * out_dim + c] - mu;
            var += d * d;
        }
        dst[c] = (float)mu;
        dst[out_dim + c] = (float)sqrt(var * inv_n);
        dst[2 * out_dim + c] = mn;
        dst[3 * out_dim + c] = mx;
    }
}

/* ============================================================================
 * Single-Kernel Fused Batched GPU FP64 Thick-Restart Lanczos (b=1, m_max=128)
 * ============================================================================ */

struct GpuLanczosStructMeta {
    int32_t v0;
    int32_t n;
    int32_t k;
    int32_t n_comp;
    int32_t k_rem;
    int32_t m_max;
    int32_t ldt;
    int32_t lp_off;
    int32_t li_off;
    int32_t comp_off;
    int32_t active;
    double sigma_pos;
    size_t V_off;
    size_t T_off;
};

__device__ __forceinline__ double dev_splitmix64(uint64_t *state) {
    *state += 0x9e3779b97f4a7c15ULL;
    uint64_t z = *state;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    z = z ^ (z >> 31);
    return ((double)(z >> 11) * (1.0 / 9007199254740992.0)) * 2.0 - 1.0;
}

__device__ __forceinline__ double dev_hypot(double a, double b) {
    double aa = fabs(a), bb = fabs(b);
    if (aa > bb) {
        double r = bb / aa;
        return aa * sqrt(1.0 + r * r);
    } else if (bb > 0.0) {
        double r = aa / bb;
        return bb * sqrt(1.0 + r * r);
    }
    return 0.0;
}

/* Block-wide sum reduction (blockDim.x == 128 = 4 warps) */
__device__ __forceinline__ double dev_block_sum128(double val, double *s_red) {
    int tid = threadIdx.x;
    int lane = tid & 31, wid = tid >> 5;
    for (int off = 16; off > 0; off >>= 1) val += __shfl_down_sync(0xffffffffu, val, off);
    if (lane == 0) s_red[wid] = val;
    __syncthreads();
    if (wid == 0) {
        double tot = (lane < 4) ? s_red[lane] : 0.0;
        for (int off = 16; off > 0; off >>= 1) tot += __shfl_down_sync(0xffffffffu, tot, off);
        if (lane == 0) s_red[0] = tot;
    }
    __syncthreads();
    return s_red[0];
}

__device__ void dev_deflate_vec1(
    int32_t n,
    int32_t nc,
    const int32_t *__restrict__ comp_id,
    const double *__restrict__ comp_norm,
    const double *__restrict__ inv_sqrt_m,
    double *__restrict__ w,
    double *__restrict__ s_red
) {
    int tid = threadIdx.x;
    for (int c = 0; c < nc; c++) {
        double local = 0.0;
        for (int i = tid; i < n; i += 128) {
            if (comp_id[i] == c) local = fma(1.0 / inv_sqrt_m[i], w[i], local);
        }
        double tot = dev_block_sum128(local, s_red);
        double cn = comp_norm[c];
        double coeff = tot / (cn * cn);
        for (int i = tid; i < n; i += 128) {
            if (comp_id[i] == c) w[i] = fma(-(1.0 / inv_sqrt_m[i]), coeff, w[i]);
        }
        __syncthreads();
    }
}

/* Direct tridiagonal QL (TQL2) run by thread 0 on small m <= 144 (~0.1ms!) */
__device__ void dev_tql2_tridiag(int m, double *d, double *e, double *Z) {
    for (int i = 0; i < m * m; i++) Z[i] = 0.0;
    for (int i = 0; i < m; i++) Z[(size_t)i * m + i] = 1.0;
    e[m - 1] = 0.0;

    for (int l = 0; l < m; l++) {
        int iter = 0;
        int mm;
        do {
            for (mm = l; mm < m - 1; mm++) {
                double dd = fabs(d[mm]) + fabs(d[mm + 1]);
                if (fabs(e[mm]) + dd == dd) break;
            }
            if (mm != l) {
                if (++iter > 64) break;
                double g = (d[l + 1] - d[l]) / (2.0 * e[l]);
                double r = dev_hypot(g, 1.0);
                g = d[mm] - d[l] + e[l] / (g + ((g >= 0.0) ? fabs(r) : -fabs(r)));
                double cs = 1.0, cc = 1.0, p = 0.0;
                int i;
                for (i = mm - 1; i >= l; i--) {
                    double f = cs * e[i];
                    double bb = cc * e[i];
                    r = dev_hypot(f, g);
                    e[i + 1] = r;
                    if (r == 0.0) { d[i + 1] -= p; e[mm] = 0.0; break; }
                    cs = f / r;
                    cc = g / r;
                    g = d[i + 1] - p;
                    r = (d[i] - g) * cs + 2.0 * cc * bb;
                    p = cs * r;
                    d[i + 1] = g + p;
                    g = cc * r - bb;
                    for (int jj = 0; jj < m; jj++) {
                        double z1 = Z[(size_t)jj * m + (i + 1)];
                        double z0 = Z[(size_t)jj * m + i];
                        Z[(size_t)jj * m + (i + 1)] = cs * z0 + cc * z1;
                        Z[(size_t)jj * m + i] = cc * z0 - cs * z1;
                    }
                }
                if (r == 0.0 && i >= l) continue;
                d[l] -= p;
                e[l] = g;
                e[mm] = 0.0;
            }
        } while (mm != l);
    }

    for (int i = 0; i < m - 1; i++) {
        int kk = i;
        double pv = d[i];
        for (int j = i + 1; j < m; j++) {
            if (d[j] < pv) { kk = j; pv = d[j]; }
        }
        if (kk != i) {
            d[kk] = d[i];
            d[i] = pv;
            for (int r = 0; r < m; r++) {
                double tmp = Z[(size_t)r * m + i];
                Z[(size_t)r * m + i] = Z[(size_t)r * m + kk];
                Z[(size_t)r * m + kk] = tmp;
            }
        }
    }
}

/* Dense symmetric Householder + QL (only called if Cycle >= 2 Thick Restart triggers!) */
__device__ void dev_tred2_tql2(int mc, double *Z, double *evals, double *e) {
    for (int i = mc - 1; i > 0; i--) {
        int l = i - 1;
        double h = 0.0, scale = 0.0;
        if (l > 0) {
            for (int jj = 0; jj <= l; jj++) scale += fabs(Z[(size_t)i * mc + jj]);
            if (scale == 0.0) {
                e[i] = Z[(size_t)i * mc + l];
            } else {
                for (int jj = 0; jj <= l; jj++) {
                    Z[(size_t)i * mc + jj] /= scale;
                    h += Z[(size_t)i * mc + jj] * Z[(size_t)i * mc + jj];
                }
                double f = Z[(size_t)i * mc + l];
                double g = (f >= 0.0) ? -sqrt(h) : sqrt(h);
                e[i] = scale * g;
                h -= f * g;
                Z[(size_t)i * mc + l] = f - g;
                f = 0.0;
                for (int j = 0; j <= l; j++) {
                    Z[(size_t)j * mc + i] = Z[(size_t)i * mc + j] / h;
                    g = 0.0;
                    for (int jj = 0; jj <= j; jj++) g += Z[(size_t)j * mc + jj] * Z[(size_t)i * mc + jj];
                    for (int jj = j + 1; jj <= l; jj++) g += Z[(size_t)jj * mc + j] * Z[(size_t)i * mc + jj];
                    e[j] = g / h;
                    f += e[j] * Z[(size_t)i * mc + j];
                }
                double hh = f / (h + h);
                for (int j = 0; j <= l; j++) {
                    f = Z[(size_t)i * mc + j];
                    g = e[j] - hh * f;
                    e[j] = g;
                    for (int jj = 0; jj <= j; jj++) {
                        Z[(size_t)j * mc + jj] -= (f * e[jj] + g * Z[(size_t)i * mc + jj]);
                    }
                }
            }
        } else {
            e[i] = Z[(size_t)i * mc + l];
        }
        evals[i] = h;
    }
    evals[0] = 0.0;
    e[0] = 0.0;
    for (int i = 0; i < mc; i++) {
        int l = i - 1;
        if (evals[i] != 0.0) {
            for (int j = 0; j <= l; j++) {
                double g = 0.0;
                for (int jj = 0; jj <= l; jj++) g += Z[(size_t)i * mc + jj] * Z[(size_t)jj * mc + j];
                for (int jj = 0; jj <= l; jj++) Z[(size_t)jj * mc + j] -= g * Z[(size_t)jj * mc + i];
            }
        }
        evals[i] = Z[(size_t)i * mc + i];
        Z[(size_t)i * mc + i] = 1.0;
        for (int j = 0; j <= l; j++) {
            Z[(size_t)j * mc + i] = 0.0;
            Z[(size_t)i * mc + j] = 0.0;
        }
    }
    for (int i = 1; i < mc; i++) e[i - 1] = e[i];
    e[mc - 1] = 0.0;
    for (int l = 0; l < mc; l++) {
        int iter = 0;
        int mm;
        do {
            for (mm = l; mm < mc - 1; mm++) {
                double dd = fabs(evals[mm]) + fabs(evals[mm + 1]);
                if (fabs(e[mm]) + dd == dd) break;
            }
            if (mm != l) {
                if (++iter > 64) break;
                double g = (evals[l + 1] - evals[l]) / (2.0 * e[l]);
                double r = dev_hypot(g, 1.0);
                g = evals[mm] - evals[l] + e[l] / (g + ((g >= 0.0) ? fabs(r) : -fabs(r)));
                double cs = 1.0, cc = 1.0, p = 0.0;
                int i;
                for (i = mm - 1; i >= l; i--) {
                    double f = cs * e[i];
                    double bb = cc * e[i];
                    r = dev_hypot(f, g);
                    e[i + 1] = r;
                    if (r == 0.0) { evals[i + 1] -= p; e[mm] = 0.0; break; }
                    cs = f / r;
                    cc = g / r;
                    g = evals[i + 1] - p;
                    r = (evals[i] - g) * cs + 2.0 * cc * bb;
                    p = cs * r;
                    evals[i + 1] = g + p;
                    g = cc * r - bb;
                    for (int jj = 0; jj < mc; jj++) {
                        double z1 = Z[(size_t)jj * mc + (i + 1)];
                        double z0 = Z[(size_t)jj * mc + i];
                        Z[(size_t)jj * mc + (i + 1)] = cs * z0 + cc * z1;
                        Z[(size_t)jj * mc + i] = cc * z0 - cs * z1;
                    }
                }
                if (r == 0.0 && i >= l) continue;
                evals[l] -= p;
                e[l] = g;
                e[mm] = 0.0;
            }
        } while (mm != l);
    }
    for (int i = 0; i < mc - 1; i++) {
        int kk = i;
        double pv = evals[i];
        for (int j = i + 1; j < mc; j++) {
            if (evals[j] < pv) { kk = j; pv = evals[j]; }
        }
        if (kk != i) {
            evals[kk] = evals[i];
            evals[i] = pv;
            for (int r = 0; r < mc; r++) {
                double tmp = Z[(size_t)r * mc + i];
                Z[(size_t)r * mc + i] = Z[(size_t)r * mc + kk];
                Z[(size_t)r * mc + kk] = tmp;
            }
        }
    }
}

/* Single fused kernel: executes ALL Lanczos cycles + tridiagonal TQL2 + recovery per structure.
 * Grid = B blocks, blockDim = 128 (4 warps). Zero host syncs! */
__global__ void k_lanczos_solve_all(
    int B,
    int max_modes,
    const GpuLanczosStructMeta *metas,
    const int32_t *__restrict__ ldl_lp,
    const int32_t *__restrict__ ldl_li,
    const double *__restrict__ ldl_lx,
    const double *__restrict__ ldl_d_inv,
    const int32_t *__restrict__ ldl_perm,
    const double *__restrict__ ldl_inv_sqrt_m,
    const int32_t *__restrict__ ldl_comp_id,
    const double *__restrict__ ldl_comp_norm,
    double *__restrict__ d_V,
    double *__restrict__ d_V_tmp,
    double *__restrict__ d_W,
    double *__restrict__ d_X_perm,
    double *__restrict__ d_T,
    double *__restrict__ d_Z,
    float *__restrict__ d_evals_out,
    float *__restrict__ d_evecs_out
) {
    int s = blockIdx.x;
    if (s >= B) return;
    const GpuLanczosStructMeta m = metas[s];
    if (!m.active) return;

    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5; /* 0..3 */
    int n = m.n;
    int k = m.k;
    int k_rem = m.k_rem;
    int n_defl = m.n_comp;
    int m_max = m.m_max;
    int ldt = m.ldt;

    const int32_t *Lp = ldl_lp + m.lp_off;
    const int32_t *Li = ldl_li + m.li_off;
    const double *Lx = ldl_lx + m.li_off;
    const double *D_inv = ldl_d_inv + m.v0;
    const int32_t *perm = ldl_perm + m.v0;
    const double *inv_sm = ldl_inv_sqrt_m + m.v0;
    const int32_t *comp_id = ldl_comp_id + m.v0;
    const double *comp_norm = ldl_comp_norm + m.comp_off;

    double *V = d_V + m.V_off;
    double *V_tmp = d_V_tmp + m.V_off;
    double *w = d_W + m.v0;
    double *X = d_X_perm + m.v0;
    double *T = d_T + m.T_off;
    double *Z = d_Z + m.T_off;

    __shared__ double s_h[160];
    __shared__ double s_alpha[160];
    __shared__ double s_beta[160];
    __shared__ double s_evals[160];
    __shared__ double s_e[160];
    __shared__ double s_red[8];
    __shared__ double s_all_ev[64];
    __shared__ int32_t s_order[64];
    __shared__ uint64_t s_rng;
    __shared__ int s_done;
    __shared__ double s_beta_last;

    if (tid == 0) {
        uint64_t rng = 0x243f6a8885a308d3ULL ^ ((uint64_t)n * 0x9e3779b97f4a7c15ULL);
        for (int i = 0; i < n; i++) w[i] = dev_splitmix64(&rng);
        s_rng = rng;
        s_done = 0;
    }
    __syncthreads();

    dev_deflate_vec1(n, n_defl, comp_id, comp_norm, inv_sm, w, s_red);
    {
        double local = 0.0;
        for (int i = tid; i < n; i += 128) local = fma(w[i], w[i], local);
        double inv = 1.0 / sqrt(dev_block_sum128(local, s_red));
        for (int i = tid; i < n; i += 128) V[i] = w[i] * inv;
    }
    __syncthreads();

    int start_j = 0;
    const int max_restarts = 15;
    const double tol = 5e-7;

    for (int cycle = 0; cycle < max_restarts; cycle++) {
        for (int j = start_j; j < m_max; j++) {
            const double *vj = V + (size_t)j * n;

            /* 1. Permute vj -> X (128 threads) */
            for (int pi = tid; pi < n; pi += 128) X[pi] = vj[perm[pi]];
            __syncthreads();

            /* 2. 32-lane warp-parallel CSC LDL^T triangular solve (race-free!) */
            if (wid == 0) {
                for (int col = 0; col < n; col++) {
                    double yj = X[col];
                    int p0 = Lp[col], p1 = Lp[col + 1];
                    for (int p = p0 + lane; p < p1; p += 32) {
                        X[Li[p]] = fma(-Lx[p], yj, X[Li[p]]);
                    }
                    __syncwarp();
                }
                for (int col = lane; col < n; col += 32) X[col] *= D_inv[col];
                __syncwarp();
                for (int col = n - 1; col >= 0; col--) {
                    int p0 = Lp[col], p1 = Lp[col + 1];
                    double acc = 0.0;
                    for (int p = p0 + lane; p < p1; p += 32) {
                        acc = fma(-Lx[p], X[Li[p]], acc);
                    }
                    for (int off = 16; off > 0; off >>= 1) {
                        acc += __shfl_down_sync(0xffffffffu, acc, off);
                    }
                    if (lane == 0) X[col] += acc;
                    __syncwarp();
                }
            }
            __syncthreads();

            /* 3. Unpermute X -> w + Deflate U_0 */
            for (int pi = tid; pi < n; pi += 128) w[perm[pi]] = X[pi];
            __syncthreads();
            dev_deflate_vec1(n, n_defl, comp_id, comp_norm, inv_sm, w, s_red);

            /* 4. Kahan-Parlett selective DGKS (4 warps compute 4 rows r of V*w simultaneously!) */
            double local_n2 = 0.0;
            for (int i = tid; i < n; i += 128) local_n2 = fma(w[i], w[i], local_n2);
            double w_norm2_before = dev_block_sum128(local_n2, s_red);

            int m_orth = j + 1;
            for (int r = wid; r < m_orth; r += 4) {
                const double *vr = V + (size_t)r * n;
                double d = 0.0;
                for (int i = lane; i < n; i += 32) d = fma(vr[i], w[i], d);
                for (int off = 16; off > 0; off >>= 1) d += __shfl_down_sync(0xffffffffu, d, off);
                if (lane == 0) s_h[r] = d;
            }
            __syncthreads();

            for (int i = tid; i < n; i += 128) {
                double wi = w[i];
                for (int r = 0; r < m_orth; r++) wi = fma(-s_h[r], V[(size_t)r * n + i], wi);
                w[i] = wi;
            }
            if (cycle > 0) {
                for (int r = tid; r < m_orth; r += 128) {
                    T[(size_t)r * ldt + j] = s_h[r];
                    if (r < j) T[(size_t)j * ldt + r] = s_h[r];
                }
            }
            if (tid == 0) s_alpha[j] = s_h[j];
            __syncthreads();

            local_n2 = 0.0;
            for (int i = tid; i < n; i += 128) local_n2 = fma(w[i], w[i], local_n2);
            double nrm2 = dev_block_sum128(local_n2, s_red);

            if (nrm2 < 0.5 * w_norm2_before) {
                for (int r = wid; r < m_orth; r += 4) {
                    const double *vr = V + (size_t)r * n;
                    double d = 0.0;
                    for (int i = lane; i < n; i += 32) d = fma(vr[i], w[i], d);
                    for (int off = 16; off > 0; off >>= 1) d += __shfl_down_sync(0xffffffffu, d, off);
                    if (lane == 0) s_h[r] = d;
                }
                __syncthreads();
                for (int i = tid; i < n; i += 128) {
                    double wi = w[i];
                    for (int r = 0; r < m_orth; r++) wi = fma(-s_h[r], V[(size_t)r * n + i], wi);
                    w[i] = wi;
                }
                if (cycle > 0) {
                    for (int r = tid; r < m_orth; r += 128) {
                        T[(size_t)r * ldt + j] += s_h[r];
                        if (r < j) T[(size_t)j * ldt + r] += s_h[r];
                    }
                }
                if (tid == 0) s_alpha[j] += s_h[j];
                __syncthreads();
                dev_deflate_vec1(n, n_defl, comp_id, comp_norm, inv_sm, w, s_red);
                local_n2 = 0.0;
                for (int i = tid; i < n; i += 128) local_n2 = fma(w[i], w[i], local_n2);
                nrm2 = dev_block_sum128(local_n2, s_red);
            }

            /* 5. Normalize next vector V[j+1, :] */
            double bn = sqrt(nrm2);
            double *vnext = V + (size_t)(j + 1) * n;
            if (bn < 1e-12) {
                if (tid == 0) {
                    uint64_t rng = s_rng;
                    for (int i = 0; i < n; i++) w[i] = dev_splitmix64(&rng);
                    s_rng = rng;
                }
                __syncthreads();
                for (int pass = 0; pass < 2; pass++) {
                    dev_deflate_vec1(n, n_defl, comp_id, comp_norm, inv_sm, w, s_red);
                    for (int r = wid; r < m_orth; r += 4) {
                        const double *vr = V + (size_t)r * n;
                        double d = 0.0;
                        for (int i = lane; i < n; i += 32) d = fma(vr[i], w[i], d);
                        for (int off = 16; off > 0; off >>= 1) d += __shfl_down_sync(0xffffffffu, d, off);
                        if (lane == 0) s_h[r] = d;
                    }
                    __syncthreads();
                    for (int i = tid; i < n; i += 128) {
                        double wi = w[i];
                        for (int r = 0; r < m_orth; r++) wi = fma(-s_h[r], V[(size_t)r * n + i], wi);
                        w[i] = wi;
                    }
                    __syncthreads();
                }
                local_n2 = 0.0;
                for (int i = tid; i < n; i += 128) local_n2 = fma(w[i], w[i], local_n2);
                double inv = 1.0 / sqrt(dev_block_sum128(local_n2, s_red));
                for (int i = tid; i < n; i += 128) vnext[i] = w[i] * inv;
                bn = 0.0;
            } else {
                double inv = 1.0 / bn;
                for (int i = tid; i < n; i += 128) vnext[i] = w[i] * inv;
            }
            if (tid == 0) {
                s_beta[j] = bn;
                s_beta_last = bn;
                if (cycle > 0 && j + 1 < m_max) {
                    T[(size_t)(j + 1) * ldt + j] = bn;
                    T[(size_t)j * ldt + (j + 1)] = bn;
                }
            }
            __syncthreads();
        }

        /* Solve Rayleigh eigensystem: direct tridiagonal TQL2 on Cycle 1, TRED2+TQL2 on Cycle >= 2 */
        if (cycle == 0) {
            for (int i = tid; i < m_max; i += 128) {
                s_evals[i] = s_alpha[i];
                s_e[i] = s_beta[i];
            }
            __syncthreads();
            if (tid == 0) dev_tql2_tridiag(m_max, s_evals, s_e, Z);
        } else {
            for (int idx = tid; idx < m_max * m_max; idx += 128) {
                int r = idx / m_max, c = idx % m_max;
                Z[idx] = 0.5 * (T[(size_t)r * ldt + c] + T[(size_t)c * ldt + r]);
            }
            __syncthreads();
            if (tid == 0) dev_tred2_tql2(m_max, Z, s_evals, s_e);
        }
        __syncthreads();

        /* Convergence check */
        if (tid == 0) {
            double max_rel = 0.0;
            for (int j = 0; j < k_rem; j++) {
                int eidx = m_max - 1 - j;
                double mu = s_evals[eidx];
                double res = fabs(s_beta_last * Z[(size_t)(m_max - 1) * m_max + eidx]);
                double rel = res / (fabs(mu) > 1e-12 ? fabs(mu) : 1e-12);
                if (rel > max_rel) max_rel = rel;
            }
            s_done = (max_rel <= tol || cycle + 1 == max_restarts || m_max >= n - n_defl) ? 1 : 0;
        }
        __syncthreads();

        if (s_done) {
            /* Sort combined [n_defl zero-modes] + [k_rem positive modes] and emit evals + evecs */
            if (tid == 0) {
                for (int c = 0; c < n_defl; c++) { s_all_ev[c] = 0.0; s_order[c] = c; }
                for (int j = 0; j < k_rem; j++) {
                    double mu = s_evals[m_max - 1 - j];
                    double lam = (mu > 1e-15) ? (1.0 / mu - m.sigma_pos) : 0.0;
                    if (lam < 0.0) lam = 0.0;
                    s_all_ev[n_defl + j] = lam;
                    s_order[n_defl + j] = n_defl + j;
                }
                for (int a = 1; a < k; a++) {
                    int key = s_order[a];
                    double kv = s_all_ev[key];
                    int j = a - 1;
                    while (j >= 0 && s_all_ev[s_order[j]] > kv) { s_order[j + 1] = s_order[j]; j--; }
                    s_order[j + 1] = key;
                }
                for (int oj = 0; oj < max_modes; oj++) {
                    d_evals_out[(size_t)s * max_modes + oj] = (oj < k) ? (float)s_all_ev[s_order[oj]] : 0.0f;
                }
            }
            __syncthreads();

            /* Compute V_tmp[j, i] = sum_r Z[r, m_max-1-j] * V[r, i] (coalesced along i!) */
            for (int j = 0; j < k_rem; j++) {
                int eidx = m_max - 1 - j;
                double *dst = V_tmp + (size_t)j * n;
                for (int i = tid; i < n; i += 128) {
                    double acc = 0.0;
                    for (int r = 0; r < m_max; r++) {
                        acc = fma(Z[(size_t)r * m_max + eidx], V[(size_t)r * n + i], acc);
                    }
                    dst[i] = acc;
                }
            }
            __syncthreads();

            /* Write final row-major d_evecs_out[(v0 + i) * max_modes + oj] */
            for (int i = tid; i < n; i += 128) {
                double ism = inv_sm[i];
                int cid = comp_id[i];
                float *out_row = d_evecs_out + (size_t)(m.v0 + i) * max_modes;
                for (int oj = 0; oj < max_modes; oj++) {
                    float val = 0.0f;
                    if (oj < k) {
                        int src = s_order[oj];
                        if (src < n_defl) {
                            val = (cid == src) ? (float)(1.0 / comp_norm[cid]) : 0.0f;
                        } else {
                            val = (float)(V_tmp[(size_t)(src - n_defl) * n + i] * ism);
                        }
                    }
                    out_row[oj] = val;
                }
            }
            return;
        }

        /* Thick Restart: keep n_keep = min(m_max - 24, k_rem + 12) Ritz vectors + v_m */
        int n_keep = k_rem + 12;
        if (n_keep > m_max - 24) n_keep = m_max - 24;
        if (n_keep < k_rem) n_keep = k_rem;

        for (int j = 0; j < n_keep; j++) {
            int eidx = m_max - 1 - j;
            double *dst = V_tmp + (size_t)j * n;
            for (int i = tid; i < n; i += 128) {
                double acc = 0.0;
                for (int r = 0; r < m_max; r++) {
                    acc = fma(Z[(size_t)r * m_max + eidx], V[(size_t)r * n + i], acc);
                }
                dst[i] = acc;
            }
        }
        __syncthreads();
        for (int i = tid; i < n; i += 128) {
            V_tmp[(size_t)n_keep * n + i] = V[(size_t)m_max * n + i];
        }
        __syncthreads();
        for (size_t idx = tid; idx < (size_t)(n_keep + 1) * n; idx += 128) {
            V[idx] = V_tmp[idx];
        }
        for (size_t idx = tid; idx < (size_t)ldt * ldt; idx += 128) T[idx] = 0.0;
        __syncthreads();
        for (int j = tid; j < n_keep; j += 128) {
            int eidx = m_max - 1 - j;
            T[(size_t)j * ldt + j] = s_evals[eidx];
            double fv = s_beta_last * Z[(size_t)(m_max - 1) * m_max + eidx];
            T[(size_t)n_keep * ldt + j] = fv;
            T[(size_t)j * ldt + n_keep] = fv;
        }
        __syncthreads();
        start_j = n_keep;
    }
}

/* ============================================================================
 * CudaHandle state & cuBLASLt GEMM wrapper
 * ============================================================================ */

struct CudaHandle {
    int device_id;
    int sm_version;
    int eff_prec;
    char device_name[256];
    size_t vram_bytes;

    int dim;
    int depth;
    int stem_in_dim;
    int output_dim;
    int max_modes;

    cudaStream_t stream;
    cublasLtHandle_t lt;
    void *d_lt_ws;
    size_t lt_ws_bytes;

    float *d_stem0_w, *d_stem0_b;
    float *d_stem2_w, *d_stem2_b;
    void  *d_stem2_w_low;

    float **d_blk_time;
    float **d_blk_u0_w, **d_blk_u0_b;
    void  **d_blk_u0_w_low;
    float **d_blk_u2_w, **d_blk_u2_b;
    void  **d_blk_u2_w_low;
    float **d_blk_nw, **d_blk_nb;

    float *d_out_nw, *d_out_nb;
    float *d_out_w, *d_out_b;
    void  *d_out_w_low;

    int cap_B, cap_V, cap_E, cap_nnz, cap_comps;
    size_t cap_V_lanczos, cap_T_lanczos;
    int32_t *d_struct_v_off, *d_struct_k, *d_struct_of;
    float *d_enc_in, *d_mass, *d_grad_inv_deg;
    int32_t *d_grad_ptr, *d_grad_nbr;
    float *d_evals, *d_evecs, *d_phi_m, *d_coeff;
    float *d_x, *d_x_next, *d_h, *d_diffused, *d_cat, *d_mlp_hid, *d_out_vert, *d_out_pool;
    void *d_act_low;

    GpuLanczosStructMeta *d_metas;
    int32_t *d_ldl_lp, *d_ldl_li, *d_ldl_perm, *d_ldl_comp_id;
    double *d_ldl_lx, *d_ldl_d_inv, *d_ldl_inv_sm, *d_ldl_comp_norm;
    double *d_lan_V, *d_lan_V_tmp, *d_lan_W, *d_lan_X_perm, *d_lan_T, *d_lan_Z;
};

static int upload_weight_pair(
    CudaHandle *h,
    const float *host_w,
    size_t count,
    float **d_f32,
    void **d_low
) {
    if (cudaMalloc(d_f32, count * sizeof(float)) != cudaSuccess) return -1;
    if (cudaMemcpy(*d_f32, host_w, count * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) return -1;
    if (d_low) {
        if (h->eff_prec == ASURF_CUDA_PREC_FP16) {
            if (cudaMalloc(d_low, count * sizeof(__half)) != cudaSuccess) return -1;
            int blk = 256, grd = (int)((count + blk - 1) / blk);
            k_f32_to_fp16<<<grd, blk, 0, h->stream>>>(*d_f32, (__half *)(*d_low), count);
        } else if (h->eff_prec == ASURF_CUDA_PREC_BF16) {
            if (cudaMalloc(d_low, count * sizeof(__nv_bfloat16)) != cudaSuccess) return -1;
            int blk = 256, grd = (int)((count + blk - 1) / blk);
            k_f32_to_bf16<<<grd, blk, 0, h->stream>>>(*d_f32, (__nv_bfloat16 *)(*d_low), count);
        } else {
            *d_low = NULL;
        }
    }
    return 0;
}

static int lt_gemm_nt(
    CudaHandle *h,
    int M, int N, int K,
    const float *d_A_f32,
    const float *d_B_f32,
    const void *d_B_low,
    float *d_C_f32,
    int force_fp32
) {
    int prec = force_fp32 ? ASURF_CUDA_PREC_FP32 : h->eff_prec;
    const void *A_ptr = d_A_f32;
    const void *B_ptr = d_B_f32;
    cudaDataType_t ab_type = CUDA_R_32F;
    cublasComputeType_t comp_type = CUBLAS_COMPUTE_32F;

    if (prec == ASURF_CUDA_PREC_FP16 && d_B_low != NULL) {
        size_t cnt = (size_t)M * (size_t)K;
        int blk = 256, grd = (int)((cnt + blk - 1) / blk);
        k_f32_to_fp16<<<grd, blk, 0, h->stream>>>(d_A_f32, (__half *)h->d_act_low, cnt);
        A_ptr = h->d_act_low;
        B_ptr = d_B_low;
        ab_type = CUDA_R_16F;
        comp_type = CUBLAS_COMPUTE_32F;
    } else if (prec == ASURF_CUDA_PREC_BF16 && d_B_low != NULL) {
        size_t cnt = (size_t)M * (size_t)K;
        int blk = 256, grd = (int)((cnt + blk - 1) / blk);
        k_f32_to_bf16<<<grd, blk, 0, h->stream>>>(d_A_f32, (__nv_bfloat16 *)h->d_act_low, cnt);
        A_ptr = h->d_act_low;
        B_ptr = d_B_low;
        ab_type = CUDA_R_16BF;
        comp_type = CUBLAS_COMPUTE_32F;
    } else if (prec == ASURF_CUDA_PREC_TF32) {
        comp_type = CUBLAS_COMPUTE_32F_FAST_TF32;
    }

    cublasLtMatmulDesc_t op = NULL;
    cublasLtMatrixLayout_t B_desc = NULL, A_desc = NULL, C_desc = NULL;
    cublasLtMatmulPreference_t pref = NULL;

    cublasOperation_t op_t = CUBLAS_OP_T;
    cublasOperation_t op_n = CUBLAS_OP_N;
    cublasStatus_t st = cublasLtMatmulDescCreate(&op, comp_type, CUDA_R_32F);
    if (st != CUBLAS_STATUS_SUCCESS) return -1;
    cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &op_t, sizeof(op_t));
    cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &op_n, sizeof(op_n));

    cublasLtMatrixLayoutCreate(&B_desc, ab_type, K, N, K);
    cublasLtMatrixLayoutCreate(&A_desc, ab_type, K, M, K);
    cublasLtMatrixLayoutCreate(&C_desc, CUDA_R_32F, N, M, N);

    cublasLtMatmulPreferenceCreate(&pref);
    cublasLtMatmulPreferenceSetAttribute(
        pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &h->lt_ws_bytes, sizeof(h->lt_ws_bytes)
    );

    cublasLtMatmulHeuristicResult_t heur;
    int returned = 0;
    st = cublasLtMatmulAlgoGetHeuristic(
        h->lt, op, B_desc, A_desc, C_desc, C_desc, pref, 1, &heur, &returned
    );

    float alpha = 1.0f, beta = 0.0f;
    if (st == CUBLAS_STATUS_SUCCESS && returned > 0) {
        st = cublasLtMatmul(
            h->lt, op, &alpha, B_ptr, B_desc, A_ptr, A_desc, &beta,
            d_C_f32, C_desc, d_C_f32, C_desc, &heur.algo, h->d_lt_ws, h->lt_ws_bytes, h->stream
        );
    } else if (!force_fp32) {
        cublasLtMatmulPreferenceDestroy(pref);
        cublasLtMatrixLayoutDestroy(B_desc);
        cublasLtMatrixLayoutDestroy(A_desc);
        cublasLtMatrixLayoutDestroy(C_desc);
        cublasLtMatmulDescDestroy(op);
        return lt_gemm_nt(h, M, N, K, d_A_f32, d_B_f32, NULL, d_C_f32, 1);
    }

    cublasLtMatmulPreferenceDestroy(pref);
    cublasLtMatrixLayoutDestroy(B_desc);
    cublasLtMatrixLayoutDestroy(A_desc);
    cublasLtMatrixLayoutDestroy(C_desc);
    cublasLtMatmulDescDestroy(op);
    return (st == CUBLAS_STATUS_SUCCESS) ? 0 : -2;
}

static int ensure_batch_buffers(
    CudaHandle *h,
    int B, int V, int E, int nnz, int comps,
    size_t lan_V_elems, size_t lan_T_elems
) {
    if (B > h->cap_B) {
        int nb = (B > 64) ? B : 64;
        cudaFree(h->d_struct_v_off);
        cudaFree(h->d_struct_k);
        cudaFree(h->d_evals);
        cudaFree(h->d_coeff);
        cudaFree(h->d_out_pool);
        cudaFree(h->d_metas);
        if (cudaMalloc(&h->d_struct_v_off, (size_t)(nb + 1) * sizeof(int32_t)) != cudaSuccess) return -1;
        if (cudaMalloc(&h->d_struct_k, (size_t)nb * sizeof(int32_t)) != cudaSuccess) return -1;
        if (cudaMalloc(&h->d_evals, (size_t)nb * h->max_modes * sizeof(float)) != cudaSuccess) return -1;
        if (cudaMalloc(&h->d_coeff, (size_t)nb * h->max_modes * h->dim * sizeof(float)) != cudaSuccess) return -1;
        if (cudaMalloc(&h->d_out_pool, (size_t)nb * 4 * h->output_dim * sizeof(float)) != cudaSuccess) return -1;
        if (cudaMalloc(&h->d_metas, (size_t)nb * sizeof(GpuLanczosStructMeta)) != cudaSuccess) return -1;
        h->cap_B = nb;
    }
    if (V > h->cap_V) {
        int nv = (V > 8192) ? V : 8192;
        cudaFree(h->d_struct_of);
        cudaFree(h->d_enc_in);
        cudaFree(h->d_mass);
        cudaFree(h->d_grad_inv_deg);
        cudaFree(h->d_grad_ptr);
        cudaFree(h->d_evecs);
        cudaFree(h->d_phi_m);
        cudaFree(h->d_x);
        cudaFree(h->d_x_next);
        cudaFree(h->d_h);
        cudaFree(h->d_diffused);
        cudaFree(h->d_cat);
        cudaFree(h->d_mlp_hid);
        cudaFree(h->d_out_vert);
        cudaFree(h->d_act_low);
        cudaFree(h->d_ldl_lp);
        cudaFree(h->d_ldl_d_inv);
        cudaFree(h->d_ldl_perm);
        cudaFree(h->d_ldl_inv_sm);
        cudaFree(h->d_ldl_comp_id);
        cudaFree(h->d_lan_W);
        cudaFree(h->d_lan_X_perm);

        if (cudaMalloc(&h->d_struct_of, (size_t)nv * sizeof(int32_t)) != cudaSuccess) return -1;
        if (cudaMalloc(&h->d_enc_in, (size_t)nv * h->stem_in_dim * sizeof(float)) != cudaSuccess) return -1;
        if (cudaMalloc(&h->d_mass, (size_t)nv * sizeof(float)) != cudaSuccess) return -1;
        if (cudaMalloc(&h->d_grad_inv_deg, (size_t)nv * sizeof(float)) != cudaSuccess) return -1;
        if (cudaMalloc(&h->d_grad_ptr, (size_t)(nv + 1) * sizeof(int32_t)) != cudaSuccess) return -1;
        if (cudaMalloc(&h->d_evecs, (size_t)nv * h->max_modes * sizeof(float)) != cudaSuccess) return -1;
        if (cudaMalloc(&h->d_phi_m, (size_t)nv * h->max_modes * sizeof(float)) != cudaSuccess) return -1;
        if (cudaMalloc(&h->d_x, (size_t)nv * h->dim * sizeof(float)) != cudaSuccess) return -1;
        if (cudaMalloc(&h->d_x_next, (size_t)nv * h->dim * sizeof(float)) != cudaSuccess) return -1;
        if (cudaMalloc(&h->d_h, (size_t)nv * h->dim * sizeof(float)) != cudaSuccess) return -1;
        if (cudaMalloc(&h->d_diffused, (size_t)nv * h->dim * sizeof(float)) != cudaSuccess) return -1;
        if (cudaMalloc(&h->d_cat, (size_t)nv * 3 * h->dim * sizeof(float)) != cudaSuccess) return -1;
        if (cudaMalloc(&h->d_mlp_hid, (size_t)nv * 2 * h->dim * sizeof(float)) != cudaSuccess) return -1;
        if (cudaMalloc(&h->d_out_vert, (size_t)nv * h->output_dim * sizeof(float)) != cudaSuccess) return -1;
        if (cudaMalloc(&h->d_act_low, (size_t)nv * 3 * h->dim * 2) != cudaSuccess) return -1;
        if (cudaMalloc(&h->d_ldl_lp, (size_t)(nv + B + 64) * sizeof(int32_t)) != cudaSuccess) return -1;
        if (cudaMalloc(&h->d_ldl_d_inv, (size_t)nv * sizeof(double)) != cudaSuccess) return -1;
        if (cudaMalloc(&h->d_ldl_perm, (size_t)nv * sizeof(int32_t)) != cudaSuccess) return -1;
        if (cudaMalloc(&h->d_ldl_inv_sm, (size_t)nv * sizeof(double)) != cudaSuccess) return -1;
        if (cudaMalloc(&h->d_ldl_comp_id, (size_t)nv * sizeof(int32_t)) != cudaSuccess) return -1;
        if (cudaMalloc(&h->d_lan_W, (size_t)nv * sizeof(double)) != cudaSuccess) return -1;
        if (cudaMalloc(&h->d_lan_X_perm, (size_t)nv * sizeof(double)) != cudaSuccess) return -1;
        h->cap_V = nv;
    }
    if (E > h->cap_E) {
        int ne = (E > 32768) ? E : 32768;
        cudaFree(h->d_grad_nbr);
        if (cudaMalloc(&h->d_grad_nbr, (size_t)ne * sizeof(int32_t)) != cudaSuccess) return -1;
        h->cap_E = ne;
    }
    if (nnz > h->cap_nnz) {
        int nn = (nnz > 65536) ? nnz : 65536;
        cudaFree(h->d_ldl_li);
        cudaFree(h->d_ldl_lx);
        if (cudaMalloc(&h->d_ldl_li, (size_t)nn * sizeof(int32_t)) != cudaSuccess) return -1;
        if (cudaMalloc(&h->d_ldl_lx, (size_t)nn * sizeof(double)) != cudaSuccess) return -1;
        h->cap_nnz = nn;
    }
    if (comps > h->cap_comps) {
        int nc = (comps > 1024) ? comps : 1024;
        cudaFree(h->d_ldl_comp_norm);
        if (cudaMalloc(&h->d_ldl_comp_norm, (size_t)nc * sizeof(double)) != cudaSuccess) return -1;
        h->cap_comps = nc;
    }
    if (lan_V_elems > h->cap_V_lanczos) {
        cudaFree(h->d_lan_V);
        cudaFree(h->d_lan_V_tmp);
        if (cudaMalloc(&h->d_lan_V, lan_V_elems * sizeof(double)) != cudaSuccess) return -1;
        if (cudaMalloc(&h->d_lan_V_tmp, lan_V_elems * sizeof(double)) != cudaSuccess) return -1;
        h->cap_V_lanczos = lan_V_elems;
    }
    if (lan_T_elems > h->cap_T_lanczos) {
        cudaFree(h->d_lan_T);
        cudaFree(h->d_lan_Z);
        if (cudaMalloc(&h->d_lan_T, lan_T_elems * sizeof(double)) != cudaSuccess) return -1;
        if (cudaMalloc(&h->d_lan_Z, lan_T_elems * sizeof(double)) != cudaSuccess) return -1;
        h->cap_T_lanczos = lan_T_elems;
    }
    return 0;
}

extern "C" {

void *alphasurf_cuda_create(
    int device_id,
    int precision,
    const AsurfCudaWeightsDesc *w,
    char *err_buf,
    size_t err_buf_len
) {
    int count = 0;
    cudaError_t ce = cudaGetDeviceCount(&count);
    if (ce != cudaSuccess || count <= 0) {
        if (err_buf && err_buf_len > 0)
            snprintf(err_buf, err_buf_len, "no CUDA devices available (%s)", cudaGetErrorString(ce));
        return NULL;
    }
    if (device_id < 0 || device_id >= count) device_id = 0;
    CHECK_CUDA_PTR(cudaSetDevice(device_id), err_buf, err_buf_len);

    cudaDeviceProp prop;
    CHECK_CUDA_PTR(cudaGetDeviceProperties(&prop, device_id), err_buf, err_buf_len);
    int sm = prop.major * 10 + prop.minor;

    int eff_prec = precision;
    if (sm < 80) {
        if (eff_prec == ASURF_CUDA_PREC_BF16) eff_prec = ASURF_CUDA_PREC_FP16;
        if (eff_prec == ASURF_CUDA_PREC_TF32) eff_prec = ASURF_CUDA_PREC_FP32;
    }

    CudaHandle *h = (CudaHandle *)calloc(1, sizeof(CudaHandle));
    if (!h) return NULL;
    h->device_id = device_id;
    h->sm_version = sm;
    h->eff_prec = eff_prec;
    snprintf(h->device_name, sizeof(h->device_name), "%s", prop.name);
    h->vram_bytes = prop.totalGlobalMem;
    h->dim = w->dim;
    h->depth = w->depth;
    h->stem_in_dim = w->stem_in_dim;
    h->output_dim = w->output_dim;
    h->max_modes = w->max_modes;

    CHECK_CUDA_PTR(cudaStreamCreate(&h->stream), err_buf, err_buf_len);
    if (cublasLtCreate(&h->lt) != CUBLAS_STATUS_SUCCESS) {
        if (err_buf && err_buf_len > 0) snprintf(err_buf, err_buf_len, "cublasLtCreate failed");
        alphasurf_cuda_destroy(h);
        return NULL;
    }
    h->lt_ws_bytes = 4 * 1024 * 1024;
    CHECK_CUDA_PTR(cudaMalloc(&h->d_lt_ws, h->lt_ws_bytes), err_buf, err_buf_len);

    int d = h->dim;
    if (upload_weight_pair(h, w->stem_0_w, (size_t)d * h->stem_in_dim, &h->d_stem0_w, NULL) != 0 ||
        upload_weight_pair(h, w->stem_0_b, (size_t)d, &h->d_stem0_b, NULL) != 0 ||
        upload_weight_pair(h, w->stem_2_w, (size_t)d * d, &h->d_stem2_w, &h->d_stem2_w_low) != 0 ||
        upload_weight_pair(h, w->stem_2_b, (size_t)d, &h->d_stem2_b, NULL) != 0 ||
        upload_weight_pair(h, w->out_norm_w, (size_t)d, &h->d_out_nw, NULL) != 0 ||
        upload_weight_pair(h, w->out_norm_b, (size_t)d, &h->d_out_nb, NULL) != 0 ||
        upload_weight_pair(h, w->out_w, (size_t)h->output_dim * d, &h->d_out_w, &h->d_out_w_low) != 0 ||
        upload_weight_pair(h, w->out_b, (size_t)h->output_dim, &h->d_out_b, NULL) != 0) {
        if (err_buf && err_buf_len > 0) snprintf(err_buf, err_buf_len, "weight upload failed");
        alphasurf_cuda_destroy(h);
        return NULL;
    }

    h->d_blk_time = (float **)calloc((size_t)h->depth, sizeof(float *));
    h->d_blk_u0_w = (float **)calloc((size_t)h->depth, sizeof(float *));
    h->d_blk_u0_b = (float **)calloc((size_t)h->depth, sizeof(float *));
    h->d_blk_u0_w_low = (void **)calloc((size_t)h->depth, sizeof(void *));
    h->d_blk_u2_w = (float **)calloc((size_t)h->depth, sizeof(float *));
    h->d_blk_u2_b = (float **)calloc((size_t)h->depth, sizeof(float *));
    h->d_blk_u2_w_low = (void **)calloc((size_t)h->depth, sizeof(void *));
    h->d_blk_nw = (float **)calloc((size_t)h->depth, sizeof(float *));
    h->d_blk_nb = (float **)calloc((size_t)h->depth, sizeof(float *));

    for (int b = 0; b < h->depth; b++) {
        if (upload_weight_pair(h, w->block_time[b], (size_t)d, &h->d_blk_time[b], NULL) != 0 ||
            upload_weight_pair(h, w->block_update_0_w[b], (size_t)(2 * d) * (3 * d), &h->d_blk_u0_w[b], &h->d_blk_u0_w_low[b]) != 0 ||
            upload_weight_pair(h, w->block_update_0_b[b], (size_t)(2 * d), &h->d_blk_u0_b[b], NULL) != 0 ||
            upload_weight_pair(h, w->block_update_2_w[b], (size_t)d * (2 * d), &h->d_blk_u2_w[b], &h->d_blk_u2_w_low[b]) != 0 ||
            upload_weight_pair(h, w->block_update_2_b[b], (size_t)d, &h->d_blk_u2_b[b], NULL) != 0 ||
            upload_weight_pair(h, w->block_norm_w[b], (size_t)d, &h->d_blk_nw[b], NULL) != 0 ||
            upload_weight_pair(h, w->block_norm_b[b], (size_t)d, &h->d_blk_nb[b], NULL) != 0) {
            if (err_buf && err_buf_len > 0) snprintf(err_buf, err_buf_len, "block weight upload failed");
            alphasurf_cuda_destroy(h);
            return NULL;
        }
    }

    CHECK_CUDA_PTR(cudaStreamSynchronize(h->stream), err_buf, err_buf_len);
    return h;
}

void alphasurf_cuda_destroy(void *handle) {
    if (!handle) return;
    CudaHandle *h = (CudaHandle *)handle;
    cudaSetDevice(h->device_id);
    if (h->stream) cudaStreamSynchronize(h->stream);

    cudaFree(h->d_stem0_w); cudaFree(h->d_stem0_b);
    cudaFree(h->d_stem2_w); cudaFree(h->d_stem2_b); cudaFree(h->d_stem2_w_low);
    cudaFree(h->d_out_nw);  cudaFree(h->d_out_nb);
    cudaFree(h->d_out_w);   cudaFree(h->d_out_b);   cudaFree(h->d_out_w_low);
    if (h->d_blk_time) {
        for (int b = 0; b < h->depth; b++) {
            cudaFree(h->d_blk_time[b]);
            cudaFree(h->d_blk_u0_w[b]); cudaFree(h->d_blk_u0_b[b]); cudaFree(h->d_blk_u0_w_low[b]);
            cudaFree(h->d_blk_u2_w[b]); cudaFree(h->d_blk_u2_b[b]); cudaFree(h->d_blk_u2_w_low[b]);
            cudaFree(h->d_blk_nw[b]);   cudaFree(h->d_blk_nb[b]);
        }
        free(h->d_blk_time);
        free(h->d_blk_u0_w); free(h->d_blk_u0_b); free(h->d_blk_u0_w_low);
        free(h->d_blk_u2_w); free(h->d_blk_u2_b); free(h->d_blk_u2_w_low);
        free(h->d_blk_nw);   free(h->d_blk_nb);
    }

    cudaFree(h->d_struct_v_off); cudaFree(h->d_struct_k); cudaFree(h->d_struct_of);
    cudaFree(h->d_enc_in); cudaFree(h->d_mass); cudaFree(h->d_grad_inv_deg);
    cudaFree(h->d_grad_ptr); cudaFree(h->d_grad_nbr);
    cudaFree(h->d_evals); cudaFree(h->d_evecs); cudaFree(h->d_phi_m); cudaFree(h->d_coeff);
    cudaFree(h->d_x); cudaFree(h->d_x_next); cudaFree(h->d_h); cudaFree(h->d_diffused);
    cudaFree(h->d_cat); cudaFree(h->d_mlp_hid); cudaFree(h->d_out_vert); cudaFree(h->d_out_pool);
    cudaFree(h->d_act_low);
    cudaFree(h->d_metas);
    cudaFree(h->d_ldl_lp); cudaFree(h->d_ldl_li); cudaFree(h->d_ldl_lx);
    cudaFree(h->d_ldl_d_inv); cudaFree(h->d_ldl_perm); cudaFree(h->d_ldl_inv_sm);
    cudaFree(h->d_ldl_comp_id); cudaFree(h->d_ldl_comp_norm);
    cudaFree(h->d_lan_V); cudaFree(h->d_lan_V_tmp); cudaFree(h->d_lan_W); cudaFree(h->d_lan_X_perm);
    cudaFree(h->d_lan_T); cudaFree(h->d_lan_Z);
    cudaFree(h->d_lt_ws);

    if (h->lt) cublasLtDestroy(h->lt);
    if (h->stream) cudaStreamDestroy(h->stream);
    free(h);
}

const char *alphasurf_cuda_device_name(const void *handle) {
    return handle ? ((const CudaHandle *)handle)->device_name : "";
}
int alphasurf_cuda_sm_version(const void *handle) {
    return handle ? ((const CudaHandle *)handle)->sm_version : 0;
}
int alphasurf_cuda_effective_precision(const void *handle) {
    return handle ? ((const CudaHandle *)handle)->eff_prec : 0;
}
size_t alphasurf_cuda_vram_bytes(const void *handle) {
    return handle ? ((const CudaHandle *)handle)->vram_bytes : 0;
}

int alphasurf_cuda_run_batch(
    void *handle,
    const AsurfCudaBatchDesc *b,
    char *err_buf,
    size_t err_buf_len
) {
    if (!handle || !b || b->batch_size <= 0) return -1;
    CudaHandle *h = (CudaHandle *)handle;
    CHECK_CUDA(cudaSetDevice(h->device_id), err_buf, err_buf_len);

    int B = b->batch_size;
    int V = b->total_vertices;
    int E = b->total_grad_edges;
    int nnz = b->total_ldl_nnz;
    int comps = b->total_comps;

    GpuLanczosStructMeta *h_metas = (GpuLanczosStructMeta *)calloc((size_t)B, sizeof(GpuLanczosStructMeta));
    size_t lan_V_off = 0, lan_T_off = 0;
    int any_gpu_sp = 0;
    int any_host_sp = 0;

    for (int s = 0; s < B; s++) {
        int v0 = b->struct_v_off[s];
        int n = b->struct_v_off[s + 1] - v0;
        int k = b->struct_k[s];
        int nc = b->struct_comp_off[s + 1] - b->struct_comp_off[s];
        h_metas[s].v0 = v0;
        h_metas[s].n = n;
        h_metas[s].k = k;
        h_metas[s].n_comp = nc;
        h_metas[s].lp_off = b->struct_lp_off[s];
        h_metas[s].li_off = b->struct_li_off[s];
        h_metas[s].comp_off = b->struct_comp_off[s];
        h_metas[s].sigma_pos = b->struct_sigma_pos[s];
        if (b->struct_use_gpu_sp[s] != 0) {
            any_gpu_sp = 1;
            int k_rem = k - nc;
            int avail = n - nc;
            int m_max = k_rem + 80;
            if (m_max < 128) m_max = 128;
            if (m_max > 152) m_max = 152;
            if (m_max > avail) m_max = avail;
            int ldt = m_max + 2;
            h_metas[s].active = 1;
            h_metas[s].k_rem = k_rem;
            h_metas[s].m_max = m_max;
            h_metas[s].ldt = ldt;
            h_metas[s].V_off = lan_V_off;
            h_metas[s].T_off = lan_T_off;
            lan_V_off += (size_t)(m_max + 1) * (size_t)n;
            lan_T_off += (size_t)ldt * (size_t)ldt;
        } else {
            any_host_sp = 1;
            h_metas[s].active = 0;
        }
    }

    if (ensure_batch_buffers(
            h, B, V, E, nnz, comps,
            lan_V_off > 0 ? lan_V_off : 64,
            lan_T_off > 0 ? lan_T_off : 64
        ) != 0) {
        free(h_metas);
        if (err_buf && err_buf_len > 0) snprintf(err_buf, err_buf_len, "GPU buffer allocation failed");
        return -2;
    }

    CHECK_CUDA(cudaMemcpyAsync(h->d_struct_v_off, b->struct_v_off, (size_t)(B + 1) * sizeof(int32_t), cudaMemcpyHostToDevice, h->stream), err_buf, err_buf_len);
    CHECK_CUDA(cudaMemcpyAsync(h->d_struct_k, b->struct_k, (size_t)B * sizeof(int32_t), cudaMemcpyHostToDevice, h->stream), err_buf, err_buf_len);
    CHECK_CUDA(cudaMemcpyAsync(h->d_enc_in, b->encoder_inputs, (size_t)V * h->stem_in_dim * sizeof(float), cudaMemcpyHostToDevice, h->stream), err_buf, err_buf_len);
    CHECK_CUDA(cudaMemcpyAsync(h->d_mass, b->mass_f32, (size_t)V * sizeof(float), cudaMemcpyHostToDevice, h->stream), err_buf, err_buf_len);
    CHECK_CUDA(cudaMemcpyAsync(h->d_grad_ptr, b->grad_ptr, (size_t)(V + 1) * sizeof(int32_t), cudaMemcpyHostToDevice, h->stream), err_buf, err_buf_len);
    if (E > 0) {
        CHECK_CUDA(cudaMemcpyAsync(h->d_grad_nbr, b->grad_nbr, (size_t)E * sizeof(int32_t), cudaMemcpyHostToDevice, h->stream), err_buf, err_buf_len);
    }
    CHECK_CUDA(cudaMemcpyAsync(h->d_grad_inv_deg, b->grad_inv_deg, (size_t)V * sizeof(float), cudaMemcpyHostToDevice, h->stream), err_buf, err_buf_len);

    if (any_host_sp) {
        CHECK_CUDA(cudaMemcpyAsync(h->d_evals, b->host_evals, (size_t)B * h->max_modes * sizeof(float), cudaMemcpyHostToDevice, h->stream), err_buf, err_buf_len);
        CHECK_CUDA(cudaMemcpyAsync(h->d_evecs, b->host_evecs, (size_t)V * h->max_modes * sizeof(float), cudaMemcpyHostToDevice, h->stream), err_buf, err_buf_len);
    }

    /* 1. Single-Kernel Fused Batched GPU FP64 Thick-Restart Lanczos */
    if (any_gpu_sp) {
        int lp_total = b->struct_lp_off[B];
        CHECK_CUDA(cudaMemcpyAsync(h->d_metas, h_metas, (size_t)B * sizeof(GpuLanczosStructMeta), cudaMemcpyHostToDevice, h->stream), err_buf, err_buf_len);
        CHECK_CUDA(cudaMemcpyAsync(h->d_ldl_lp, b->ldl_lp, (size_t)lp_total * sizeof(int32_t), cudaMemcpyHostToDevice, h->stream), err_buf, err_buf_len);
        CHECK_CUDA(cudaMemcpyAsync(h->d_ldl_li, b->ldl_li, (size_t)nnz * sizeof(int32_t), cudaMemcpyHostToDevice, h->stream), err_buf, err_buf_len);
        CHECK_CUDA(cudaMemcpyAsync(h->d_ldl_lx, b->ldl_lx, (size_t)nnz * sizeof(double), cudaMemcpyHostToDevice, h->stream), err_buf, err_buf_len);
        CHECK_CUDA(cudaMemcpyAsync(h->d_ldl_d_inv, b->ldl_d_inv, (size_t)V * sizeof(double), cudaMemcpyHostToDevice, h->stream), err_buf, err_buf_len);
        CHECK_CUDA(cudaMemcpyAsync(h->d_ldl_perm, b->ldl_perm, (size_t)V * sizeof(int32_t), cudaMemcpyHostToDevice, h->stream), err_buf, err_buf_len);
        CHECK_CUDA(cudaMemcpyAsync(h->d_ldl_inv_sm, b->ldl_inv_sqrt_m, (size_t)V * sizeof(double), cudaMemcpyHostToDevice, h->stream), err_buf, err_buf_len);
        CHECK_CUDA(cudaMemcpyAsync(h->d_ldl_comp_id, b->ldl_comp_id, (size_t)V * sizeof(int32_t), cudaMemcpyHostToDevice, h->stream), err_buf, err_buf_len);
        CHECK_CUDA(cudaMemcpyAsync(h->d_ldl_comp_norm, b->ldl_comp_norm, (size_t)comps * sizeof(double), cudaMemcpyHostToDevice, h->stream), err_buf, err_buf_len);

        k_lanczos_solve_all<<<B, 128, 0, h->stream>>>(
            B, h->max_modes, h->d_metas,
            h->d_ldl_lp, h->d_ldl_li, h->d_ldl_lx, h->d_ldl_d_inv, h->d_ldl_perm,
            h->d_ldl_inv_sm, h->d_ldl_comp_id, h->d_ldl_comp_norm,
            h->d_lan_V, h->d_lan_V_tmp, h->d_lan_W, h->d_lan_X_perm, h->d_lan_T, h->d_lan_Z,
            h->d_evals, h->d_evecs
        );
    }
    free(h_metas);

    /* 2. Fused Packed AlphaSurfCleanroomEncoder */
    int d = h->dim;
    k_build_struct_of_vertex<<<B, 128, 0, h->stream>>>(B, h->d_struct_v_off, h->d_struct_of);
    {
        size_t cnt = (size_t)V * (size_t)h->max_modes;
        k_scale_phi_mass<<<(int)((cnt + 255) / 256), 256, 0, h->stream>>>(
            V, h->max_modes, h->d_evecs, h->d_mass, h->d_phi_m
        );
    }

    if (lt_gemm_nt(h, V, d, h->stem_in_dim, h->d_enc_in, h->d_stem0_w, NULL, h->d_h, 1) != 0) {
        if (err_buf && err_buf_len > 0) snprintf(err_buf, err_buf_len, "stem.0 GEMM failed");
        return -3;
    }
    {
        size_t cnt = (size_t)V * d;
        k_add_bias_gelu<<<(int)((cnt + 255) / 256), 256, 0, h->stream>>>(h->d_h, h->d_stem0_b, V, d, 1);
    }
    if (lt_gemm_nt(h, V, d, d, h->d_h, h->d_stem2_w, h->d_stem2_w_low, h->d_x, 0) != 0) {
        if (err_buf && err_buf_len > 0) snprintf(err_buf, err_buf_len, "stem.2 GEMM failed");
        return -3;
    }
    {
        size_t cnt = (size_t)V * d;
        k_add_bias_gelu<<<(int)((cnt + 255) / 256), 256, 0, h->stream>>>(h->d_x, h->d_stem2_b, V, d, 0);
    }

    float *cur_x = h->d_x;
    float *nxt_x = h->d_x_next;
    for (int bi = 0; bi < h->depth; bi++) {
        dim3 proj_grid(B, h->max_modes);
        k_spectral_proj_decay<<<proj_grid, d, 0, h->stream>>>(
            B, h->max_modes, d, h->d_struct_v_off, h->d_struct_k,
            h->d_phi_m, cur_x, h->d_evals, h->d_blk_time[bi], h->d_coeff
        );
        k_spectral_diffuse<<<V, d, 0, h->stream>>>(
            V, h->max_modes, d, h->d_struct_of, h->d_struct_k,
            h->d_evecs, h->d_coeff, h->d_diffused
        );
        k_edge_grad_concat<<<V, d, 0, h->stream>>>(
            V, d, cur_x, h->d_diffused, h->d_grad_ptr, h->d_grad_nbr, h->d_grad_inv_deg, h->d_cat
        );

        if (lt_gemm_nt(h, V, 2 * d, 3 * d, h->d_cat, h->d_blk_u0_w[bi], h->d_blk_u0_w_low[bi], h->d_mlp_hid, 0) != 0) {
            if (err_buf && err_buf_len > 0) snprintf(err_buf, err_buf_len, "block update.0 GEMM failed");
            return -4;
        }
        {
            size_t cnt = (size_t)V * (2 * d);
            k_add_bias_gelu<<<(int)((cnt + 255) / 256), 256, 0, h->stream>>>(
                h->d_mlp_hid, h->d_blk_u0_b[bi], V, 2 * d, 1
            );
        }
        if (lt_gemm_nt(h, V, d, 2 * d, h->d_mlp_hid, h->d_blk_u2_w[bi], h->d_blk_u2_w_low[bi], h->d_h, 0) != 0) {
            if (err_buf && err_buf_len > 0) snprintf(err_buf, err_buf_len, "block update.2 GEMM failed");
            return -4;
        }
        {
            size_t cnt = (size_t)V * d;
            k_add_bias_gelu<<<(int)((cnt + 255) / 256), 256, 0, h->stream>>>(
                h->d_h, h->d_blk_u2_b[bi], V, d, 0
            );
        }
        k_res_layernorm<<<V, d, 0, h->stream>>>(
            V, d, cur_x, h->d_h, h->d_blk_nw[bi], h->d_blk_nb[bi], nxt_x
        );
        float *tmp = cur_x; cur_x = nxt_x; nxt_x = tmp;
    }

    k_res_layernorm<<<V, d, 0, h->stream>>>(
        V, d, cur_x, NULL, h->d_out_nw, h->d_out_nb, h->d_h
    );
    if (lt_gemm_nt(h, V, h->output_dim, d, h->d_h, h->d_out_w, h->d_out_w_low, h->d_out_vert, 0) != 0) {
        if (err_buf && err_buf_len > 0) snprintf(err_buf, err_buf_len, "output GEMM failed");
        return -5;
    }
    {
        size_t cnt = (size_t)V * h->output_dim;
        k_add_bias_gelu<<<(int)((cnt + 255) / 256), 256, 0, h->stream>>>(
            h->d_out_vert, h->d_out_b, V, h->output_dim, 0
        );
    }

    if (b->out_pooled_emb != NULL) {
        k_pool_protein<<<B, 256, 0, h->stream>>>(
            B, h->output_dim, h->d_struct_v_off, h->d_out_vert, h->d_out_pool
        );
        CHECK_CUDA(
            cudaMemcpyAsync(
                b->out_pooled_emb, h->d_out_pool, (size_t)B * 4 * h->output_dim * sizeof(float),
                cudaMemcpyDeviceToHost, h->stream
            ),
            err_buf, err_buf_len
        );
    }
    if (b->out_vertex_emb != NULL) {
        CHECK_CUDA(
            cudaMemcpyAsync(
                b->out_vertex_emb, h->d_out_vert, (size_t)V * h->output_dim * sizeof(float),
                cudaMemcpyDeviceToHost, h->stream
            ),
            err_buf, err_buf_len
        );
    }

    CHECK_CUDA(cudaStreamSynchronize(h->stream), err_buf, err_buf_len);
    return 0;
}

} /* extern "C" */
