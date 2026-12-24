/*
 * ccm_cuda.cu — Clean-room, 100% GPU-resident CUDA backend for ccmpred-fast.
 *
 * Compiled twice with strict IEEE-754 flags (--fmad=false -prec-div=true
 * -prec-sqrt=true -ftz=false) for dual CUDA 13 + CUDA 12 dlopen support:
 *   - libccmpred_fast_cuda.so      (CUDA 13: sm_75,80,86,89,90,120 + compute_120 PTX)
 *   - libccmpred_fast_cuda_cu12.so (CUDA 12: sm_75,80,86,89,90 + compute_90 PTX)
 *
 * Zero non-deterministic floating-point atomics; fixed-order warp/block reductions
 * guarantee 100% bit-exact agreement across CUDA 13, CUDA 12, and GPU architectures.
 */

#include "ccm_cuda.h"
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CCMC_EXPORT __attribute__((visibility("default")))

static void set_msg(char *buf, int32_t cap, const char *msg) {
    if (buf && cap > 0) {
        snprintf(buf, (size_t)cap, "%s", msg);
    }
}

static bool check_cuda(cudaError_t err, const char *ctx, char *err_buf, int32_t err_cap) {
    if (err == cudaSuccess) {
        return true;
    }
    if (err_buf && err_cap > 0) {
        snprintf(err_buf, (size_t)err_cap, "%s: %s", ctx, cudaGetErrorString(err));
    }
    return false;
}

/* ---------- Device Helpers & Kernels ---------- */

__device__ __host__ static inline size_t d_pair_index(int32_t i, int32_t j, int32_t L) {
    return (size_t)i * (size_t)L - ((size_t)i * (size_t)(i + 1)) / 2u + (size_t)(j - i - 1);
}

/* 1. Borrow-free SWAR 4-byte packed sequence reweighting (exact integer atomicAdd -> deterministic). */
__global__ void k_reweight_upper(
    const uint32_t *__restrict__ seqs_u32,
    int32_t  nrow,
    int32_t  l_words,
    int32_t  tail_zeros,
    int32_t  min_id,
    uint32_t *__restrict__ counts
) {
    int32_t m = blockIdx.y * 16 + threadIdx.y;
    int32_t n = blockIdx.x * 16 + threadIdx.x;
    if (m >= nrow || n >= nrow || n < m) {
        return;
    }
    if (m == n) {
        atomicAdd(&counts[m], 1u);
        return;
    }
    const uint32_t *rm = seqs_u32 + (size_t)m * (size_t)l_words;
    const uint32_t *rn = seqs_u32 + (size_t)n * (size_t)l_words;
    int32_t eq = 0;
    for (int32_t w = 0; w < l_words; ++w) {
        uint32_t diff = rm[w] ^ rn[w];
        /* Borrow-free SWAR non-zero byte detector: MSB of each byte is 1 iff byte != 0. */
        uint32_t nz = (diff | ((diff & 0x7F7F7F7Fu) + 0x7F7F7F7Fu)) & 0x80808080u;
        eq += 4 - __popc(nz);
    }
    if (eq - tail_zeros >= min_id) {
        atomicAdd(&counts[m], 1u);
        atomicAdd(&counts[n], 1u);
    }
}

/* 2. Unpack symmetric upper-triangular e_u into padded e_t[L][L][21][24]. */
__global__ void k_unpack_e(
    int32_t L,
    const float *__restrict__ e_u,
    float       *__restrict__ e_t
) {
    int32_t i = blockIdx.y;
    int32_t j = blockIdx.x;
    int32_t tid = threadIdx.x;
    if (i >= L || j >= L) return;

    float *dst = e_t + ((size_t)i * (size_t)L + (size_t)j) * (21u * 24u);
    if (i == j) {
        for (int idx = tid; idx < 21 * 24; idx += blockDim.x) {
            dst[idx] = 0.0f;
        }
        return;
    }
    if (i < j) {
        const float *src = e_u + d_pair_index(i, j, L) * 441u;
        for (int idx = tid; idx < 21 * 24; idx += blockDim.x) {
            int b = idx / 24;
            int a = idx % 24;
            dst[idx] = (a < 21) ? src[a * 21 + b] : 0.0f;
        }
    } else {
        const float *src = e_u + d_pair_index(j, i, L) * 441u;
        for (int idx = tid; idx < 21 * 24; idx += blockDim.x) {
            int b = idx / 24;
            int a = idx % 24;
            dst[idx] = (a < 21) ? src[b * 21 + a] : 0.0f;
        }
    }
}

/* Deterministic warp-level double sum using fixed shuffle tree. */
__device__ static inline double warp_sum_double(double val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFFu, val, offset);
    }
    return val;
}

/* 3. Forward pass + Softmax + NLL + warp-reduced gv partial sums + AoS diff[i][n][24].
 * Grid: (L, nb_n) where nb_n = ceil(N / 128); Block: 128 threads (4 warps). */
#define CCM_FWD_BLK 128

__global__ void k_forward_softmax(
    int32_t N,
    int32_t L,
    int32_t nb_n,
    const uint8_t *__restrict__ x_col,
    const float   *__restrict__ weights,
    const float   *__restrict__ v,
    const float   *__restrict__ e_t,
    float         *__restrict__ diff_out,
    double        *__restrict__ nll_part,
    double        *__restrict__ gv_part
) {
    int32_t site = blockIdx.x;
    int32_t b_n  = blockIdx.y;
    int32_t tid  = threadIdx.x;
    int32_t warp_id = tid >> 5;
    int32_t lane    = tid & 31;
    int32_t n    = b_n * CCM_FWD_BLK + tid;

    /* Stride 23 is coprime to 32 shared-memory banks -> bank-conflict free! */
    __shared__ float  sh_e[21][23];
    __shared__ float  sh_v[21];
    __shared__ double sh_warp_nll[4];
    __shared__ double sh_warp_gv[4][20];

    if (tid < 20) {
        sh_v[tid] = v[(size_t)site * 20u + (size_t)tid];
    } else if (tid == 20) {
        sh_v[20] = 0.0f;
    }
    __syncthreads();

    float z[21];
    #pragma unroll
    for (int a = 0; a < 21; ++a) {
        z[a] = sh_v[a];
    }

    size_t site_base = (size_t)site * (size_t)L * (21u * 24u);
    for (int32_t j = 0; j < L; ++j) {
        if (j == site) continue;
        const float *eij = e_t + site_base + (size_t)j * (21u * 24u);
        for (int idx = tid; idx < 441; idx += CCM_FWD_BLK) {
            int b = idx / 21;
            int a = idx % 21;
            sh_e[b][a] = eij[b * 24 + a];
        }
        __syncthreads();

        if (n < N) {
            uint8_t b = x_col[(size_t)j * (size_t)N + (size_t)n];
            #pragma unroll
            for (int a = 0; a < 21; ++a) {
                z[a] += sh_e[b][a];
            }
        }
        __syncthreads();
    }

    double nll_val = 0.0;
    double gv_local[20];
    #pragma unroll
    for (int a = 0; a < 20; ++a) {
        gv_local[a] = 0.0;
    }

    if (n < N) {
        float mx = z[0];
        #pragma unroll
        for (int a = 1; a < 21; ++a) {
            if (z[a] > mx) mx = z[a];
        }
        double ex[21];
        double Z = 0.0;
        double dmx = (double)mx;
        #pragma unroll
        for (int a = 0; a < 21; ++a) {
            double ev = exp((double)z[a] - dmx);
            ex[a] = ev;
            Z += ev;
        }
        uint8_t xi = x_col[(size_t)site * (size_t)N + (size_t)n];
        double wk = (double)weights[n];
        double lse = dmx + log(Z);
        nll_val = wk * (lse - (double)z[xi]);

        double invZ = 1.0 / Z;
        float *dout = diff_out + ((size_t)site * (size_t)N + (size_t)n) * 24u;
        #pragma unroll
        for (int a = 0; a < 21; ++a) {
            double p = ex[a] * invZ;
            double d = wk * (p - (a == (int)xi ? 1.0 : 0.0));
            if (a < 20) {
                gv_local[a] = d;
            }
            dout[a] = (float)d;
        }
        dout[21] = 0.0f;
        dout[22] = 0.0f;
        dout[23] = 0.0f;
    }

    /* Fast deterministic warp-shuffle reduction (only ONE __syncthreads() total!). */
    double wn = warp_sum_double(nll_val);
    if (lane == 0) {
        sh_warp_nll[warp_id] = wn;
    }
    #pragma unroll
    for (int a = 0; a < 20; ++a) {
        double wg = warp_sum_double(gv_local[a]);
        if (lane == 0) {
            sh_warp_gv[warp_id][a] = wg;
        }
    }
    __syncthreads();

    if (tid == 0) {
        nll_part[(size_t)site * (size_t)nb_n + (size_t)b_n] =
            (sh_warp_nll[0] + sh_warp_nll[1]) + (sh_warp_nll[2] + sh_warp_nll[3]);
    }
    if (tid < 20) {
        size_t gv_base = ((size_t)site * (size_t)nb_n + (size_t)b_n) * 20u;
        gv_part[gv_base + (size_t)tid] =
            (sh_warp_gv[0][tid] + sh_warp_gv[1][tid]) + (sh_warp_gv[2][tid] + sh_warp_gv[3][tid]);
    }
}

/* 3b. Deterministic finalize for gv[L * 20] + lambda_v * v + per-site nll & v2. */
__global__ void k_finalize_v(
    int32_t L,
    int32_t nb_n,
    double  lambda_v,
    const float  *__restrict__ v,
    const double *__restrict__ nll_part,
    const double *__restrict__ gv_part,
    float        *__restrict__ gv_out,
    double       *__restrict__ site_nll_out,
    double       *__restrict__ site_v2_out
) {
    int32_t site = blockIdx.x * blockDim.x + threadIdx.x;
    if (site >= L) return;

    double nll = 0.0;
    for (int32_t b = 0; b < nb_n; ++b) {
        nll += nll_part[(size_t)site * (size_t)nb_n + (size_t)b];
    }
    site_nll_out[site] = nll;

    double v2 = 0.0;
    float lvf = (float)lambda_v;
    for (int a = 0; a < 20; ++a) {
        double gsum = 0.0;
        for (int32_t b = 0; b < nb_n; ++b) {
            gsum += gv_part[((size_t)site * (size_t)nb_n + (size_t)b) * 20u + (size_t)a];
        }
        float va = v[(size_t)site * 20u + (size_t)a];
        v2 += (double)va * (double)va;
        gv_out[(size_t)site * 20u + (size_t)a] = (float)gsum + lvf * va;
    }
    site_v2_out[site] = v2;
}

/* 4a. Barrier-free 1-warp-per-(i,j) CSR backward kernel!
 * Grid: (ceil(L / 4), L) with 4 warps = 128 threads/block:
 * each warp independently computes ge_raw_t[i][j] for one j in exact n=0..N-1 order!
 * Zero __syncthreads(), zero shared-memory reduction, 100% coalesced L2-hot diff_i reads! */
__global__ void k_backward_csr(
    int32_t N,
    int32_t L,
    const int32_t *__restrict__ col_off,
    const int32_t *__restrict__ col_idx,
    const float   *__restrict__ diff_buf,
    float         *__restrict__ ge_raw_t
) {
    int32_t warp_id = threadIdx.x >> 5;
    int32_t lane    = threadIdx.x & 31;
    int32_t j       = blockIdx.x * 4 + warp_id;
    int32_t i       = blockIdx.y;
    if (i >= L || j >= L || i == j || lane >= 21) return;

    const int32_t *off_j = col_off + (size_t)j * 22u;
    const int32_t *idx_j = col_idx + (size_t)j * (size_t)N;
    const float *diff_i  = diff_buf + (size_t)i * (size_t)N * 24u;
    float *ge_ij         = ge_raw_t + ((size_t)i * (size_t)L + (size_t)j) * (21u * 24u);

    for (int b = 0; b < 21; ++b) {
        int32_t p0 = off_j[b];
        int32_t p1 = off_j[b + 1];
        float acc = 0.0f;
        for (int32_t p = p0; p < p1; ++p) {
            int32_t n = idx_j[p];
            acc += diff_i[(size_t)n * 24u + (size_t)lane];
        }
        ge_ij[b * 24 + lane] = acc;
    }
}

/* 4b. Symmetrize ge_raw_t + add 2*lambda_e*e_u + deterministic per-pair ||e_u||^2.
 * Grid: n_pairs blocks; Block: 256 threads. */
__global__ void k_sym_grad(
    int32_t L,
    int32_t n_pairs,
    float   two_lam_e,
    const int32_t *__restrict__ pair_i,
    const int32_t *__restrict__ pair_j,
    const float   *__restrict__ e_u,
    const float   *__restrict__ ge_raw_t,
    float         *__restrict__ g_eu,
    double        *__restrict__ pair_e2
) {
    int32_t pidx = blockIdx.x;
    if (pidx >= n_pairs) return;
    int32_t tid = threadIdx.x;
    int32_t warp_id = tid >> 5;
    int32_t lane    = tid & 31;

    int32_t i = pair_i[pidx];
    int32_t j = pair_j[pidx];
    const float *eu_p = e_u + (size_t)pidx * 441u;
    float *gu_p = g_eu + (size_t)pidx * 441u;
    const float *g_ij_t = ge_raw_t + ((size_t)i * (size_t)L + (size_t)j) * (21u * 24u);
    const float *g_ji_t = ge_raw_t + ((size_t)j * (size_t)L + (size_t)i) * (21u * 24u);

    __shared__ double sh_w[8];
    double s2 = 0.0;
    for (int idx = tid; idx < 441; idx += 256) {
        int a = idx / 21;
        int b = idx % 21;
        float ev = eu_p[idx];
        s2 += (double)ev * (double)ev;
        gu_p[idx] = g_ij_t[b * 24 + a] + g_ji_t[a * 24 + b] + two_lam_e * ev;
    }
    double ws = warp_sum_double(s2);
    if (lane == 0) sh_w[warp_id] = ws;
    __syncthreads();
    if (tid == 0) {
        pair_e2[pidx] = ((sh_w[0] + sh_w[1]) + (sh_w[2] + sh_w[3])) +
                        ((sh_w[4] + sh_w[5]) + (sh_w[6] + sh_w[7]));
    }
}

/* 5. Deterministic GPU Vector Ops (fused single-pass full_dot!). */
__global__ void k_axpy(
    size_t n,
    float alpha,
    const float *__restrict__ x,
    const float *__restrict__ d,
    float       *__restrict__ dst
) {
    size_t k = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (k < n) {
        dst[k] = x[k] + alpha * d[k];
    }
}

__global__ void k_cg_dir(
    size_t n,
    float beta,
    const float *__restrict__ g,
    float       *__restrict__ d
) {
    size_t k = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (k < n) {
        d[k] = (beta == 0.0f) ? (-g[k]) : (-g[k] + beta * d[k]);
    }
}

#define CCM_DOT_BLK 256

/* Fused weighted full_dot: weight 1.0 on [0, n_v) and weight 2.0 on [n_v, n_total). */
__global__ void k_full_dot_blocks(
    size_t n_v,
    size_t n_total,
    const float *__restrict__ a,
    const float *__restrict__ b,
    double      *__restrict__ out_blk
) {
    __shared__ double sh_w[8];
    size_t idx = (size_t)blockIdx.x * CCM_DOT_BLK + threadIdx.x;
    double val = 0.0;
    if (idx < n_total) {
        double p = (double)a[idx] * (double)b[idx];
        val = (idx < n_v) ? p : (2.0 * p);
    }
    int warp_id = threadIdx.x >> 5;
    int lane    = threadIdx.x & 31;
    double ws = warp_sum_double(val);
    if (lane == 0) sh_w[warp_id] = ws;
    __syncthreads();
    if (threadIdx.x == 0) {
        out_blk[blockIdx.x] = ((sh_w[0] + sh_w[1]) + (sh_w[2] + sh_w[3])) +
                              ((sh_w[4] + sh_w[5]) + (sh_w[6] + sh_w[7]));
    }
}

__global__ void k_reduce_sum_double(
    size_t n,
    const double *__restrict__ in,
    double       *__restrict__ out_blk
) {
    __shared__ double sh_w[8];
    size_t idx = (size_t)blockIdx.x * CCM_DOT_BLK + threadIdx.x;
    double val = (idx < n) ? in[idx] : 0.0;
    int warp_id = threadIdx.x >> 5;
    int lane    = threadIdx.x & 31;
    double ws = warp_sum_double(val);
    if (lane == 0) sh_w[warp_id] = ws;
    __syncthreads();
    if (threadIdx.x == 0) {
        out_blk[blockIdx.x] = ((sh_w[0] + sh_w[1]) + (sh_w[2] + sh_w[3])) +
                              ((sh_w[4] + sh_w[5]) + (sh_w[6] + sh_w[7]));
    }
}

/* Host helper: deterministic multi-pass double reduction on GPU -> writes final scalar to d_scalar_out. */
static bool gpu_reduce_to_dev(
    const double *d_in,
    size_t        n,
    double       *d_tmp_a,
    double       *d_tmp_b,
    double       *d_scalar_out,
    char         *err_buf,
    int32_t       err_cap
) {
    if (n == 0) {
        return check_cuda(cudaMemset(d_scalar_out, 0, sizeof(double)), "memset 0", err_buf, err_cap);
    }
    const double *cur_in = d_in;
    double *cur_out = d_tmp_a;
    size_t cur_n = n;
    while (cur_n > 1) {
        size_t nb = (cur_n + CCM_DOT_BLK - 1u) / CCM_DOT_BLK;
        double *target = (nb == 1) ? d_scalar_out : cur_out;
        k_reduce_sum_double<<<(unsigned)nb, CCM_DOT_BLK>>>(cur_n, cur_in, target);
        if (!check_cuda(cudaGetLastError(), "k_reduce_sum_double", err_buf, err_cap)) {
            return false;
        }
        cur_in = target;
        cur_out = (cur_out == d_tmp_a) ? d_tmp_b : d_tmp_a;
        cur_n = nb;
    }
    if (cur_in != d_scalar_out) {
        return check_cuda(cudaMemcpy(d_scalar_out, cur_in, sizeof(double), cudaMemcpyDeviceToDevice),
                          "D2D scalar", err_buf, err_cap);
    }
    return true;
}

static bool gpu_full_dot(
    const float *d_a,
    const float *d_b,
    size_t       n_v,
    size_t       n_total,
    double      *d_blk,
    double      *d_tmp_a,
    double      *d_tmp_b,
    double      *d_scalar,
    double      *out_val,
    char        *err_buf,
    int32_t      err_cap
) {
    if (n_total == 0) {
        *out_val = 0.0;
        return true;
    }
    size_t nb = (n_total + CCM_DOT_BLK - 1u) / CCM_DOT_BLK;
    k_full_dot_blocks<<<(unsigned)nb, CCM_DOT_BLK>>>(n_v, n_total, d_a, d_b, d_blk);
    if (!check_cuda(cudaGetLastError(), "k_full_dot_blocks", err_buf, err_cap)) {
        return false;
    }
    if (!gpu_reduce_to_dev(d_blk, nb, d_tmp_a, d_tmp_b, d_scalar, err_buf, err_cap)) {
        return false;
    }
    return check_cuda(cudaMemcpy(out_val, d_scalar, sizeof(double), cudaMemcpyDeviceToHost),
                      "D2H full_dot", err_buf, err_cap);
}

/* Host scoring identical to ccm_core.c ccm_compute_scores. */
static void host_compute_scores(
    int32_t      L,
    const float *e_u,
    int32_t      no_apc,
    int32_t      renorm,
    double      *mat_out,
    double      *x_norm_out
) {
    memset(mat_out, 0, (size_t)L * (size_t)L * sizeof(double));
    double total_e2 = 0.0;
    for (int32_t i = 0; i < L; ++i) {
        for (int32_t j = i + 1; j < L; ++j) {
            const float *blk = e_u + d_pair_index(i, j, L) * 441u;
            double s20 = 0.0, s21 = 0.0;
            for (int a = 0; a < 21; ++a) {
                for (int b = 0; b < 21; ++b) {
                    double v = (double)blk[a * 21 + b];
                    double v2 = v * v;
                    s21 += v2;
                    if (a < 20 && b < 20) s20 += v2;
                }
            }
            total_e2 += s21;
            double f = sqrt(s20);
            mat_out[(size_t)i * (size_t)L + (size_t)j] = f;
            mat_out[(size_t)j * (size_t)L + (size_t)i] = f;
        }
    }
    if (x_norm_out) *x_norm_out = sqrt(total_e2);

    if (!no_apc) {
        double *rm = (double *)calloc((size_t)L, sizeof(double));
        double tot = 0.0;
        for (int32_t i = 0; i < L; ++i) {
            double s = 0.0;
            for (int32_t j = 0; j < L; ++j) s += mat_out[(size_t)i * (size_t)L + (size_t)j];
            rm[i] = s / (double)L;
            tot += s;
        }
        tot /= (double)L * (double)L;
        if (tot > 0.0) {
            double min_off = INFINITY;
            for (int32_t i = 0; i < L; ++i) {
                for (int32_t j = 0; j < L; ++j) {
                    if (i == j) {
                        mat_out[(size_t)i * (size_t)L + (size_t)j] = 0.0;
                        continue;
                    }
                    double val = mat_out[(size_t)i * (size_t)L + (size_t)j] - (rm[i] * rm[j]) / tot;
                    mat_out[(size_t)i * (size_t)L + (size_t)j] = val;
                    if (val < min_off) min_off = val;
                }
            }
            for (int32_t i = 0; i < L; ++i) {
                for (int32_t j = 0; j < L; ++j) {
                    if (i != j) {
                        double val = mat_out[(size_t)i * (size_t)L + (size_t)j] - min_off;
                        mat_out[(size_t)i * (size_t)L + (size_t)j] = (val < 0.0 && val > -1e-15) ? 0.0 : val;
                    }
                }
            }
        }
        free(rm);
    }

    if (renorm) {
        double mn = INFINITY, mx = -INFINITY;
        for (int32_t i = 0; i < L; ++i) {
            for (int32_t j = 0; j < L; ++j) {
                if (i == j) continue;
                double v = mat_out[(size_t)i * (size_t)L + (size_t)j];
                if (v < mn) mn = v;
                if (v > mx) mx = v;
            }
        }
        double span = mx - mn;
        for (int32_t i = 0; i < L; ++i) {
            for (int32_t j = 0; j < L; ++j) {
                if (i == j) {
                    mat_out[(size_t)i * (size_t)L + (size_t)j] = 0.0;
                } else if (span > 0.0) {
                    mat_out[(size_t)i * (size_t)L + (size_t)j] =
                        (mat_out[(size_t)i * (size_t)L + (size_t)j] - mn) / span;
                } else {
                    mat_out[(size_t)i * (size_t)L + (size_t)j] = 0.0;
                }
            }
        }
    }
}

/* ---------- Public Exported C ABI ---------- */

extern "C" CCMC_EXPORT int32_t ccmc_probe(int32_t device_id, char *desc_buf, int32_t desc_cap) {
    int count = 0;
    cudaError_t e = cudaGetDeviceCount(&count);
    if (e != cudaSuccess || count <= 0) {
        set_msg(desc_buf, desc_cap, (e != cudaSuccess) ? cudaGetErrorString(e) : "no CUDA devices");
        return -1;
    }
    int dev = (device_id < 0) ? 0 : device_id;
    if (dev >= count) {
        if (desc_buf && desc_cap > 0) {
            snprintf(desc_buf, (size_t)desc_cap, "device %d out of range (count=%d)", dev, count);
        }
        return -1;
    }
    cudaDeviceProp prop;
    e = cudaGetDeviceProperties(&prop, dev);
    if (e != cudaSuccess) {
        set_msg(desc_buf, desc_cap, cudaGetErrorString(e));
        return -1;
    }
    if (desc_buf && desc_cap > 0) {
        snprintf(desc_buf, (size_t)desc_cap, "%s (sm_%d%d, %.1f GiB)",
                 prop.name, prop.major, prop.minor,
                 (double)prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0));
    }
    return 0;
}

extern "C" CCMC_EXPORT int32_t ccmc_run(
    const uint8_t       *seqs,
    const CcmCudaParams *params,
    float               *v_io,
    float               *e_u_io,
    double              *mat_out,
    CcmCudaStats        *stats,
    char                *err_buf,
    int32_t              err_cap
) {
    if (!seqs || !params || !v_io || !e_u_io || !mat_out || !stats) {
        set_msg(err_buf, err_cap, "Null pointer argument to ccmc_run");
        return -1;
    }
    int32_t N = params->nrow;
    int32_t L = params->ncol;
    if (N < 1 || L < 2) {
        set_msg(err_buf, err_cap, "Invalid MSA dimensions");
        return -1;
    }

    int dev = (params->device_id < 0) ? 0 : params->device_id;
    if (!check_cuda(cudaSetDevice(dev), "cudaSetDevice", err_buf, err_cap)) {
        return -1;
    }

    /* 1. Host prep: packed u32 MSA for GPU reweighting, col-major X_col, CSR buckets, pair maps. */
    int32_t l_words = (L + 3) / 4;
    int32_t tail_zeros = l_words * 4 - L;
    size_t n_pairs = ((size_t)L * (size_t)(L - 1)) / 2u;
    size_t n_v = (size_t)L * 20u;
    size_t n_e = n_pairs * 441u;
    size_t n_total = n_v + n_e;
    int32_t nb_n = (N + CCM_FWD_BLK - 1) / CCM_FWD_BLK;

    uint32_t *h_seqs_u32 = (uint32_t *)calloc((size_t)N * (size_t)l_words, sizeof(uint32_t));
    uint8_t  *h_x_col    = (uint8_t  *)malloc((size_t)L * (size_t)N);
    int32_t  *h_col_off  = (int32_t  *)malloc((size_t)L * 22u * sizeof(int32_t));
    int32_t  *h_col_idx  = (int32_t  *)malloc((size_t)L * (size_t)N * sizeof(int32_t));
    int32_t  *h_pair_i   = (int32_t  *)malloc(n_pairs * sizeof(int32_t));
    int32_t  *h_pair_j   = (int32_t  *)malloc(n_pairs * sizeof(int32_t));
    uint32_t *h_counts   = (uint32_t *)malloc((size_t)N * sizeof(uint32_t));
    float    *h_weights  = (float    *)malloc((size_t)N * sizeof(float));
    float    *h_x0       = (float    *)calloc(n_total, sizeof(float));
    double   *f_hist     = (double   *)calloc((size_t)(params->max_iter + 2), sizeof(double));

    if (!h_seqs_u32 || !h_x_col || !h_col_off || !h_col_idx ||
        !h_pair_i || !h_pair_j || !h_counts || !h_weights || !h_x0 || !f_hist) {
        free(h_seqs_u32); free(h_x_col); free(h_col_off); free(h_col_idx);
        free(h_pair_i); free(h_pair_j); free(h_counts); free(h_weights);
        free(h_x0); free(f_hist);
        set_msg(err_buf, err_cap, "Host out of memory in ccmc_run");
        return -1;
    }

    for (int32_t n = 0; n < N; ++n) {
        const uint8_t *src = seqs + (size_t)n * (size_t)L;
        uint8_t *dst_b = (uint8_t *)(h_seqs_u32 + (size_t)n * (size_t)l_words);
        memcpy(dst_b, src, (size_t)L);
        for (int32_t j = 0; j < L; ++j) {
            h_x_col[(size_t)j * (size_t)N + (size_t)n] = src[j];
        }
    }
    for (int32_t j = 0; j < L; ++j) {
        const uint8_t *xj = h_x_col + (size_t)j * (size_t)N;
        int32_t *off_j = h_col_off + (size_t)j * 22u;
        int32_t *idx_j = h_col_idx + (size_t)j * (size_t)N;
        int32_t cnt[21];
        memset(cnt, 0, sizeof(cnt));
        for (int32_t n = 0; n < N; ++n) cnt[xj[n]] += 1;
        int32_t cur = 0;
        for (int b = 0; b < 21; ++b) {
            off_j[b] = cur;
            cur += cnt[b];
        }
        off_j[21] = cur;
        int32_t pos[21];
        memcpy(pos, off_j, 21u * sizeof(int32_t));
        for (int32_t n = 0; n < N; ++n) {
            uint8_t b = xj[n];
            idx_j[pos[b]++] = n;
        }
    }
    size_t pk = 0;
    for (int32_t i = 0; i < L; ++i) {
        for (int32_t j = i + 1; j < L; ++j) {
            h_pair_i[pk] = i;
            h_pair_j[pk] = j;
            pk += 1;
        }
    }
    if (params->has_init) {
        memcpy(h_x0, v_io, n_v * sizeof(float));
        memcpy(h_x0 + n_v, e_u_io, n_e * sizeof(float));
    } else {
        for (int32_t i = 0; i < L; ++i) {
            const int32_t *off_i = h_col_off + (size_t)i * 22u;
            double denom = (double)(off_i[21] - off_i[20] + 1);
            for (int a = 0; a < 20; ++a) {
                double ca = (double)(off_i[a + 1] - off_i[a] + 1);
                h_x0[(size_t)i * 20u + (size_t)a] = (float)log(ca / denom);
            }
        }
    }

    /* 2. Allocate GPU buffers (tracking exact allocated VRAM bytes). */
    uint32_t *d_seqs_u32 = NULL, *d_counts = NULL;
    uint8_t  *d_x_col = NULL;
    int32_t  *d_col_off = NULL, *d_col_idx = NULL, *d_pair_i = NULL, *d_pair_j = NULL;
    float    *d_weights = NULL, *d_x = NULL, *d_x_try = NULL, *d_g = NULL, *d_g_prev = NULL, *d_d = NULL;
    float    *d_e_t = NULL, *d_ge_raw_t = NULL, *d_diff = NULL;
    double   *d_nll_part = NULL, *d_gv_part = NULL, *d_site_nll = NULL, *d_site_v2 = NULL;
    double   *d_pair_e2 = NULL, *d_dot_blk = NULL, *d_red_a = NULL, *d_red_b = NULL, *d_scalars = NULL;

    size_t max_dot_blks = (n_total + CCM_DOT_BLK - 1u) / CCM_DOT_BLK;
    size_t max_red_len = max_dot_blks;
    if (n_pairs > max_red_len) max_red_len = n_pairs;
    if ((size_t)L > max_red_len) max_red_len = (size_t)L;
    size_t red_scratch = (max_red_len + CCM_DOT_BLK - 1u) / CCM_DOT_BLK + 1u;

    size_t alloc_bytes = 0;
    auto dev_alloc = [&](auto **ptr, size_t bytes, const char *tag) -> bool {
        alloc_bytes += bytes;
        return check_cuda(cudaMalloc(ptr, bytes), tag, err_buf, err_cap);
    };

    bool ok = true;
    ok = ok && dev_alloc(&d_seqs_u32, (size_t)N * (size_t)l_words * sizeof(uint32_t), "malloc seqs");
    ok = ok && dev_alloc(&d_counts,   (size_t)N * sizeof(uint32_t), "malloc counts");
    ok = ok && dev_alloc(&d_x_col,    (size_t)L * (size_t)N, "malloc x_col");
    ok = ok && dev_alloc(&d_col_off,  (size_t)L * 22u * sizeof(int32_t), "malloc col_off");
    ok = ok && dev_alloc(&d_col_idx,  (size_t)L * (size_t)N * sizeof(int32_t), "malloc col_idx");
    ok = ok && dev_alloc(&d_pair_i,   n_pairs * sizeof(int32_t), "malloc pair_i");
    ok = ok && dev_alloc(&d_pair_j,   n_pairs * sizeof(int32_t), "malloc pair_j");
    ok = ok && dev_alloc(&d_weights,  (size_t)N * sizeof(float), "malloc weights");
    ok = ok && dev_alloc(&d_x,        n_total * sizeof(float), "malloc x");
    ok = ok && dev_alloc(&d_x_try,    n_total * sizeof(float), "malloc x_try");
    ok = ok && dev_alloc(&d_g,        n_total * sizeof(float), "malloc g");
    ok = ok && dev_alloc(&d_g_prev,   n_total * sizeof(float), "malloc g_prev");
    ok = ok && dev_alloc(&d_d,        n_total * sizeof(float), "malloc d");
    ok = ok && dev_alloc(&d_e_t,      (size_t)L * (size_t)L * 21u * 24u * sizeof(float), "malloc e_t");
    ok = ok && dev_alloc(&d_ge_raw_t, (size_t)L * (size_t)L * 21u * 24u * sizeof(float), "malloc ge_raw_t");
    ok = ok && dev_alloc(&d_diff,     (size_t)L * (size_t)N * 24u * sizeof(float), "malloc diff");
    ok = ok && dev_alloc(&d_nll_part, (size_t)L * (size_t)nb_n * sizeof(double), "malloc nll_part");
    ok = ok && dev_alloc(&d_gv_part,  (size_t)L * (size_t)nb_n * 20u * sizeof(double), "malloc gv_part");
    ok = ok && dev_alloc(&d_site_nll, (size_t)L * sizeof(double), "malloc site_nll");
    ok = ok && dev_alloc(&d_site_v2,  (size_t)L * sizeof(double), "malloc site_v2");
    ok = ok && dev_alloc(&d_pair_e2,  n_pairs * sizeof(double), "malloc pair_e2");
    ok = ok && dev_alloc(&d_dot_blk,  max_dot_blks * sizeof(double), "malloc dot_blk");
    ok = ok && dev_alloc(&d_red_a,    red_scratch * sizeof(double), "malloc red_a");
    ok = ok && dev_alloc(&d_red_b,    red_scratch * sizeof(double), "malloc red_b");
    ok = ok && dev_alloc(&d_scalars,  4u * sizeof(double), "malloc scalars");

    /* 3. Upload inputs & run GPU reweighting. */
    ok = ok && check_cuda(cudaMemcpy(d_seqs_u32, h_seqs_u32, (size_t)N * (size_t)l_words * sizeof(uint32_t), cudaMemcpyHostToDevice), "H2D seqs", err_buf, err_cap);
    ok = ok && check_cuda(cudaMemset(d_counts, 0, (size_t)N * sizeof(uint32_t)), "memset counts", err_buf, err_cap);
    ok = ok && check_cuda(cudaMemcpy(d_x_col, h_x_col, (size_t)L * (size_t)N, cudaMemcpyHostToDevice), "H2D x_col", err_buf, err_cap);
    ok = ok && check_cuda(cudaMemcpy(d_col_off, h_col_off, (size_t)L * 22u * sizeof(int32_t), cudaMemcpyHostToDevice), "H2D col_off", err_buf, err_cap);
    ok = ok && check_cuda(cudaMemcpy(d_col_idx, h_col_idx, (size_t)L * (size_t)N * sizeof(int32_t), cudaMemcpyHostToDevice), "H2D col_idx", err_buf, err_cap);
    ok = ok && check_cuda(cudaMemcpy(d_pair_i, h_pair_i, n_pairs * sizeof(int32_t), cudaMemcpyHostToDevice), "H2D pair_i", err_buf, err_cap);
    ok = ok && check_cuda(cudaMemcpy(d_pair_j, h_pair_j, n_pairs * sizeof(int32_t), cudaMemcpyHostToDevice), "H2D pair_j", err_buf, err_cap);
    ok = ok && check_cuda(cudaMemcpy(d_x, h_x0, n_total * sizeof(float), cudaMemcpyHostToDevice), "H2D x0", err_buf, err_cap);

    if (ok) {
        int32_t min_id = (int32_t)ceil(params->id_thresh * (double)L) + 1;
        dim3 rw_blk(16, 16);
        dim3 rw_grd((unsigned)((N + 15) / 16), (unsigned)((N + 15) / 16));
        k_reweight_upper<<<rw_grd, rw_blk>>>(d_seqs_u32, N, l_words, tail_zeros, min_id, d_counts);
        ok = check_cuda(cudaGetLastError(), "k_reweight_upper", err_buf, err_cap) &&
             check_cuda(cudaMemcpy(h_counts, d_counts, (size_t)N * sizeof(uint32_t), cudaMemcpyDeviceToHost), "D2H counts", err_buf, err_cap);
    }

    double b_eff = 0.0, w_min = INFINITY, w_max = 0.0;
    if (ok) {
        for (int32_t n = 0; n < N; ++n) {
            uint32_t c = h_counts[n] < 1u ? 1u : h_counts[n];
            double wn = 1.0 / (double)c;
            h_weights[n] = (float)wn;
            b_eff += wn;
            if (wn < w_min) w_min = wn;
            if (wn > w_max) w_max = wn;
        }
        ok = check_cuda(cudaMemcpy(d_weights, h_weights, (size_t)N * sizeof(float), cudaMemcpyHostToDevice), "H2D weights", err_buf, err_cap);
    }

    double lambda_v = params->lambda_v;
    double lambda_e = params->lfactor * (double)(L - 1);
    int32_t eval_count = 0;

    auto eval_gpu_fg = [&](const float *x_dev, float *g_dev, double *fx_out) -> bool {
        eval_count += 1;
        dim3 grd_ll((unsigned)L, (unsigned)L);
        k_unpack_e<<<grd_ll, 128>>>(L, x_dev + n_v, d_e_t);
        if (!check_cuda(cudaGetLastError(), "k_unpack_e", err_buf, err_cap)) return false;

        dim3 grd_fwd((unsigned)L, (unsigned)nb_n);
        k_forward_softmax<<<grd_fwd, CCM_FWD_BLK>>>(
            N, L, nb_n, d_x_col, d_weights, x_dev, d_e_t,
            d_diff, d_nll_part, d_gv_part
        );
        if (!check_cuda(cudaGetLastError(), "k_forward_softmax", err_buf, err_cap)) return false;

        unsigned fin_blk = (unsigned)((L + 63) / 64);
        k_finalize_v<<<fin_blk, 64>>>(
            L, nb_n, lambda_v, x_dev, d_nll_part, d_gv_part,
            g_dev, d_site_nll, d_site_v2
        );
        if (!check_cuda(cudaGetLastError(), "k_finalize_v", err_buf, err_cap)) return false;

        dim3 grd_bwd((unsigned)((L + 3) / 4), (unsigned)L);
        k_backward_csr<<<grd_bwd, 128>>>(N, L, d_col_off, d_col_idx, d_diff, d_ge_raw_t);
        if (!check_cuda(cudaGetLastError(), "k_backward_csr", err_buf, err_cap)) return false;

        k_sym_grad<<<(unsigned)n_pairs, 256>>>(
            L, (int32_t)n_pairs, (float)(2.0 * lambda_e),
            d_pair_i, d_pair_j, x_dev + n_v, d_ge_raw_t, g_dev + n_v, d_pair_e2
        );
        if (!check_cuda(cudaGetLastError(), "k_sym_grad", err_buf, err_cap)) return false;

        /* Batch all 3 scalar reductions into a SINGLE 24-byte D2H copy! */
        if (!gpu_reduce_to_dev(d_site_nll, (size_t)L, d_red_a, d_red_b, d_scalars + 0, err_buf, err_cap)) return false;
        if (!gpu_reduce_to_dev(d_site_v2,  (size_t)L, d_red_a, d_red_b, d_scalars + 1, err_buf, err_cap)) return false;
        if (!gpu_reduce_to_dev(d_pair_e2,  n_pairs,   d_red_a, d_red_b, d_scalars + 2, err_buf, err_cap)) return false;
        double h_sc[3] = {0.0, 0.0, 0.0};
        if (!check_cuda(cudaMemcpy(h_sc, d_scalars, 3u * sizeof(double), cudaMemcpyDeviceToHost),
                        "D2H fx scalars", err_buf, err_cap)) return false;
        *fx_out = h_sc[0] + 0.5 * lambda_v * h_sc[1] + lambda_e * h_sc[2];
        return true;
    };

    /* 4. Full GPU-resident Fletcher-Reeves CG optimization loop. */
    double fx = 0.0;
    int32_t iters_done = 0;
    int32_t status = 0;
    unsigned vec_grd = (unsigned)((n_total + 255u) / 256u);

    if (ok) {
        ok = eval_gpu_fg(d_x, d_g, &fx);
        f_hist[0] = fx;
    }

    if (ok && params->max_iter > 0) {
        k_cg_dir<<<vec_grd, 256>>>(n_total, 0.0f, d_g, d_d);
        ok = check_cuda(cudaGetLastError(), "k_cg_dir init", err_buf, err_cap);
        double dnorm2 = 0.0;
        ok = ok && gpu_full_dot(d_d, d_d, n_v, n_total, d_dot_blk, d_red_a, d_red_b, d_scalars, &dnorm2, err_buf, err_cap);
        double step = (dnorm2 > 0.0) ? (1.0 / sqrt(dnorm2)) : 1e-4;
        const double c1 = 1e-4;

        for (int32_t it = 1; ok && it <= params->max_iter; ++it) {
            double dg0 = 0.0;
            ok = gpu_full_dot(d_d, d_g, n_v, n_total, d_dot_blk, d_red_a, d_red_b, d_scalars, &dg0, err_buf, err_cap);
            if (!ok) break;
            if (dg0 >= 0.0) {
                k_cg_dir<<<vec_grd, 256>>>(n_total, 0.0f, d_g, d_d);
                ok = check_cuda(cudaGetLastError(), "k_cg_dir restart", err_buf, err_cap) &&
                     gpu_full_dot(d_d, d_g, n_v, n_total, d_dot_blk, d_red_a, d_red_b, d_scalars, &dg0, err_buf, err_cap);
                if (!ok || dg0 >= 0.0) break;
                ok = gpu_full_dot(d_d, d_d, n_v, n_total, d_dot_blk, d_red_a, d_red_b, d_scalars, &dnorm2, err_buf, err_cap);
                if (!ok) break;
                step = (dnorm2 > 0.0) ? (1.0 / sqrt(dnorm2)) : 1e-4;
            }

            double f0 = fx;
            double alpha = step;
            int accepted = 0;
            for (int ls = 0; ls < 12; ++ls) {
                k_axpy<<<vec_grd, 256>>>(n_total, (float)alpha, d_x, d_d, d_x_try);
                ok = check_cuda(cudaGetLastError(), "k_axpy", err_buf, err_cap);
                double fn = 0.0, dgn = 0.0;
                ok = ok && eval_gpu_fg(d_x_try, d_g_prev, &fn);
                ok = ok && gpu_full_dot(d_d, d_g_prev, n_v, n_total, d_dot_blk, d_red_a, d_red_b, d_scalars, &dgn, err_buf, err_cap);
                if (!ok) break;
                if (fn <= f0 + c1 * alpha * dg0 && (dgn <= 0.20 * dg0 || ls >= 10)) {
                    accepted = 1;
                    fx = fn;
                    break;
                }
                alpha *= 0.5;
            }
            if (!ok) break;
            if (!accepted) {
                status = 1;
                break;
            }

            /* Zero-copy device pointer swap x <- x_try */
            float *x_old = d_x;
            d_x = d_x_try;
            d_x_try = x_old;

            double g_old_sq = 0.0, g_new_sq = 0.0;
            ok = gpu_full_dot(d_g, d_g, n_v, n_total, d_dot_blk, d_red_a, d_red_b, d_scalars, &g_old_sq, err_buf, err_cap) &&
                 gpu_full_dot(d_g_prev, d_g_prev, n_v, n_total, d_dot_blk, d_red_a, d_red_b, d_scalars, &g_new_sq, err_buf, err_cap);
            if (!ok) break;

            double beta = (g_old_sq > 0.0) ? (g_new_sq / g_old_sq) : 0.0;
            float *g_tmp = d_g;
            d_g = d_g_prev;
            d_g_prev = g_tmp;

            k_cg_dir<<<vec_grd, 256>>>(n_total, (float)beta, d_g, d_d);
            ok = check_cuda(cudaGetLastError(), "k_cg_dir", err_buf, err_cap);
            double dg_new = 0.0;
            ok = ok && gpu_full_dot(d_d, d_g, n_v, n_total, d_dot_blk, d_red_a, d_red_b, d_scalars, &dg_new, err_buf, err_cap);
            if (!ok) break;
            if (dg_new >= 0.0) {
                k_cg_dir<<<vec_grd, 256>>>(n_total, 0.0f, d_g, d_d);
                ok = check_cuda(cudaGetLastError(), "k_cg_dir reset2", err_buf, err_cap) &&
                     gpu_full_dot(d_d, d_g, n_v, n_total, d_dot_blk, d_red_a, d_red_b, d_scalars, &dg_new, err_buf, err_cap);
                if (!ok) break;
            }

            if (dg_new < 0.0) {
                step = alpha * (dg0 / dg_new);
                if (step < 1e-10) step = 1e-10;
            } else {
                step = alpha;
            }

            iters_done = it;
            f_hist[it] = fx;

            double xnorm2 = 0.0;
            ok = gpu_full_dot(d_x, d_x, n_v, n_total, d_dot_blk, d_red_a, d_red_b, d_scalars, &xnorm2, err_buf, err_cap);
            if (!ok) break;
            if (sqrt(g_new_sq) <= 1e-5 * fmax(1.0, sqrt(xnorm2))) {
                break;
            }
            if (params->last_k > 0 && it >= params->last_k && params->epsilon > 0.0) {
                double prev_f = f_hist[it - params->last_k];
                double delta = (prev_f - fx) / fmax(1.0, fabs(fx));
                if (delta < params->epsilon) {
                    break;
                }
            }
        }
    }

    /* 5. Single D2H copy of final parameters + host scoring. */
    if (ok) {
        ok = check_cuda(cudaMemcpy(v_io, d_x, n_v * sizeof(float), cudaMemcpyDeviceToHost), "D2H v", err_buf, err_cap) &&
             check_cuda(cudaMemcpy(e_u_io, d_x + n_v, n_e * sizeof(float), cudaMemcpyDeviceToHost), "D2H e_u", err_buf, err_cap);
    }

    double x_norm = 0.0;
    if (ok) {
        host_compute_scores(L, e_u_io, params->no_apc, params->renorm, mat_out, &x_norm);
        stats->b_eff = b_eff;
        stats->w_mean = b_eff / (double)N;
        stats->w_min = w_min;
        stats->w_max = w_max;
        stats->final_fx = fx;
        stats->x_norm = x_norm;
        stats->iters = iters_done;
        stats->evals = eval_count;
        stats->status = status;
        if (!params->quiet) {
            fprintf(stderr, "GPU workspace allocated: %.1f MiB VRAM\n",
                    (double)alloc_bytes / (1024.0 * 1024.0));
        }
    }

    cudaFree(d_seqs_u32); cudaFree(d_counts); cudaFree(d_x_col);
    cudaFree(d_col_off); cudaFree(d_col_idx); cudaFree(d_pair_i); cudaFree(d_pair_j);
    cudaFree(d_weights); cudaFree(d_x); cudaFree(d_x_try); cudaFree(d_g);
    cudaFree(d_g_prev); cudaFree(d_d); cudaFree(d_e_t); cudaFree(d_ge_raw_t);
    cudaFree(d_diff); cudaFree(d_nll_part); cudaFree(d_gv_part);
    cudaFree(d_site_nll); cudaFree(d_site_v2); cudaFree(d_pair_e2);
    cudaFree(d_dot_blk); cudaFree(d_red_a); cudaFree(d_red_b); cudaFree(d_scalars);

    free(h_seqs_u32); free(h_x_col); free(h_col_off); free(h_col_idx);
    free(h_pair_i); free(h_pair_j); free(h_counts); free(h_weights);
    free(h_x0); free(f_hist);
    return ok ? 0 : -1;
}
