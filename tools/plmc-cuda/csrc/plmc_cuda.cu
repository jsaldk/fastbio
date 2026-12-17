#include "plmc_cuda.h"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vector>

#define REGULARIZATION_GROUP_EPS 0.001

static void set_err(char *buf, size_t len, const char *msg) {
    if (buf && len > 0) {
        snprintf(buf, len, "%s", msg ? msg : "unknown CUDA error");
    }
}

#define CHECK_CUDA_ERR(call, err_buf, err_len, ret_val) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        char _tmp[384]; \
        snprintf(_tmp, sizeof(_tmp), "%s failed: %s", #call, cudaGetErrorString(_e)); \
        set_err((err_buf), (err_len), _tmp); \
        return (ret_val); \
    } \
} while (0)

#define CHECK_CUDA_RC(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) return (int)_e; \
} while (0)

#define CHECK_CUBLAS_RC(call) do { \
    cublasStatus_t _s = (call); \
    if (_s != CUBLAS_STATUS_SUCCESS) return 1000 + (int)_s; \
} while (0)

static inline size_t align256(size_t n) {
    return (n + 255ULL) & ~255ULL;
}

__device__ __forceinline__ void atomic_add_f64(double *addr, double val) {
    atomicAdd(addr, val);
}

__device__ __forceinline__ void atomic_add_f64_sh(double *addr, double val) {
    unsigned long long int *addr_ull = (unsigned long long int *)addr;
    unsigned long long int old = *addr_ull;
    unsigned long long int assumed;
    do {
        assumed = old;
        double sum = __longlong_as_double((long long)assumed) + val;
        old = atomicCAS(addr_ull, assumed, (unsigned long long int)__double_as_longlong(sum));
    } while (assumed != old);
}

template <typename T>
__device__ __forceinline__ void atomic_add_real(T *addr, T val);

template <>
__device__ __forceinline__ void atomic_add_real<float>(float *addr, float val) {
    atomicAdd(addr, val);
}

template <>
__device__ __forceinline__ void atomic_add_real<double>(double *addr, double val) {
    atomicAdd(addr, val);
}

/* ============================================================================
 * 1. Probe
 * ============================================================================ */

extern "C" int plmc_cuda_probe(
    int device_id,
    char *name_buf,
    size_t name_len,
    int *sm_major,
    int *sm_minor,
    size_t *vram_bytes
) {
    int count = 0;
    cudaError_t e = cudaGetDeviceCount(&count);
    if (e != cudaSuccess || count <= 0 || device_id < 0 || device_id >= count) {
        return -1;
    }
    cudaDeviceProp prop;
    e = cudaGetDeviceProperties(&prop, device_id);
    if (e != cudaSuccess) {
        return -2;
    }
    if (name_buf && name_len > 0) {
        snprintf(name_buf, name_len, "%s", prop.name);
    }
    if (sm_major) *sm_major = prop.major;
    if (sm_minor) *sm_minor = prop.minor;
    if (vram_bytes) *vram_bytes = prop.totalGlobalMem;
    return 0;
}

/* ============================================================================
 * 2. Sequence Reweighting Kernel (Exact deterministic, __vcmpeq4 + __dp4a)
 * ============================================================================ */

__global__ void reweight_u32_kernel(
    const uint32_t * __restrict__ seq_u32,
    int n_seqs,
    int n_words,
    uint32_t last_mask,
    int cutoff_int,
    uint32_t * __restrict__ counts
) {
    const int TILE = 32;
    const int K_WORDS = 32;
    int bx = blockIdx.x;
    int by = blockIdx.y;
    if (bx < by) return;

    int s0 = by * TILE;
    int t0 = bx * TILE;

    __shared__ uint32_t sh_a[TILE][K_WORDS + 1];
    __shared__ uint32_t sh_b[TILE][K_WORDS + 1];

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int tid = ty * 16 + tx;

    int r0 = ty * 2;
    int r1 = r0 + 1;
    int c0 = tx * 2;
    int c1 = c0 + 1;

    uint32_t id00 = 0u, id01 = 0u, id10 = 0u, id11 = 0u;

    for (int w0 = 0; w0 < n_words; w0 += K_WORDS) {
        int w_cnt = n_words - w0;
        if (w_cnt > K_WORDS) w_cnt = K_WORDS;

        for (int idx = tid; idx < TILE * K_WORDS; idx += 256) {
            int row = idx >> 5;
            int col = idx & 31;
            int gs = s0 + row;
            int gt = t0 + row;
            int gw = w0 + col;
            sh_a[row][col] = (gs < n_seqs && gw < n_words) ? seq_u32[(size_t)gs * n_words + gw] : 0u;
            sh_b[row][col] = (gt < n_seqs && gw < n_words) ? seq_u32[(size_t)gt * n_words + gw] : 0u;
        }
        __syncthreads();

        uint32_t acc00 = 0u, acc01 = 0u, acc10 = 0u, acc11 = 0u;
        for (int k = 0; k < w_cnt; ++k) {
            uint32_t mask = (w0 + k == n_words - 1) ? last_mask : 0x01010101u;
            uint32_t a0 = sh_a[r0][k];
            uint32_t a1 = sh_a[r1][k];
            uint32_t b0 = sh_b[c0][k];
            uint32_t b1 = sh_b[c1][k];
            acc00 += (__vcmpeq4(a0, b0) & mask);
            acc01 += (__vcmpeq4(a0, b1) & mask);
            acc10 += (__vcmpeq4(a1, b0) & mask);
            acc11 += (__vcmpeq4(a1, b1) & mask);
        }
        id00 = __dp4a(acc00, 0x01010101u, id00);
        id01 = __dp4a(acc01, 0x01010101u, id01);
        id10 = __dp4a(acc10, 0x01010101u, id10);
        id11 = __dp4a(acc11, 0x01010101u, id11);
        __syncthreads();
    }

    int gs0 = s0 + r0, gs1 = s0 + r1;
    int gt0 = t0 + c0, gt1 = t0 + c1;

    uint32_t cut_u = (cutoff_int > 0) ? (uint32_t)cutoff_int : 0u;
    uint32_t row_add0 = 0, row_add1 = 0, col_add0 = 0, col_add1 = 0;
    if (gs0 < gt0 && gt0 < n_seqs && id00 >= cut_u) { row_add0++; col_add0++; }
    if (gs0 < gt1 && gt1 < n_seqs && id01 >= cut_u) { row_add0++; col_add1++; }
    if (gs1 < gt0 && gt0 < n_seqs && id10 >= cut_u) { row_add1++; col_add0++; }
    if (gs1 < gt1 && gt1 < n_seqs && id11 >= cut_u) { row_add1++; col_add1++; }

    __shared__ uint32_t sh_row[TILE];
    __shared__ uint32_t sh_col[TILE];
    if (tid < TILE) {
        sh_row[tid] = 0;
        sh_col[tid] = 0;
    }
    __syncthreads();

    if (row_add0) atomicAdd(&sh_row[r0], row_add0);
    if (row_add1) atomicAdd(&sh_row[r1], row_add1);
    if (col_add0) atomicAdd(&sh_col[c0], col_add0);
    if (col_add1) atomicAdd(&sh_col[c1], col_add1);
    __syncthreads();

    if (tid < TILE) {
        if (s0 + tid < n_seqs && sh_row[tid] > 0) atomicAdd(&counts[s0 + tid], sh_row[tid]);
        if (t0 + tid < n_seqs && sh_col[tid] > 0) atomicAdd(&counts[t0 + tid], sh_col[tid]);
    }
}

extern "C" int plmc_cuda_reweight(
    int device_id,
    const uint8_t *seq_row_major,
    int n_seqs,
    int n_sites,
    int cutoff_int,
    uint32_t *out_counts,
    char *err_buf,
    size_t err_len
) {
    CHECK_CUDA_ERR(cudaSetDevice(device_id), err_buf, err_len, -1);
    if (n_seqs <= 0) return 0;

    int n_words = (n_sites + 3) / 4;
    int rem = n_sites % 4;
    uint32_t last_mask = (rem == 0) ? 0x01010101u : ((rem == 1) ? 0x00000001u : ((rem == 2) ? 0x00000101u : 0x00010101u));

    std::vector<uint32_t> h_u32((size_t)n_seqs * (size_t)n_words, 0u);
    for (int s = 0; s < n_seqs; ++s) {
        memcpy((uint8_t *)(h_u32.data() + (size_t)s * (size_t)n_words),
               seq_row_major + (size_t)s * (size_t)n_sites,
               (size_t)n_sites);
    }

    size_t u32_bytes = align256(h_u32.size() * sizeof(uint32_t));
    size_t cnt_bytes = align256((size_t)n_seqs * sizeof(uint32_t));
    uint8_t *d_slab = nullptr;
    cudaError_t e = cudaMalloc(&d_slab, u32_bytes + cnt_bytes);
    if (e != cudaSuccess) {
        set_err(err_buf, err_len, cudaGetErrorString(e));
        return -2;
    }
    uint32_t *d_u32 = (uint32_t *)d_slab;
    uint32_t *d_counts = (uint32_t *)(d_slab + u32_bytes);

    std::vector<uint32_t> ones((size_t)n_seqs, 1u);
    e = cudaMemcpy(d_u32, h_u32.data(), h_u32.size() * sizeof(uint32_t), cudaMemcpyHostToDevice);
    if (e == cudaSuccess) e = cudaMemcpy(d_counts, ones.data(), (size_t)n_seqs * sizeof(uint32_t), cudaMemcpyHostToDevice);
    if (e == cudaSuccess) {
        int tiles = (n_seqs + 31) / 32;
        reweight_u32_kernel<<<dim3(tiles, tiles), dim3(16, 16)>>>(
            d_u32, n_seqs, n_words, last_mask, cutoff_int, d_counts);
        e = cudaGetLastError();
        if (e == cudaSuccess) e = cudaDeviceSynchronize();
        if (e == cudaSuccess) e = cudaMemcpy(out_counts, d_counts, (size_t)n_seqs * sizeof(uint32_t), cudaMemcpyDeviceToHost);
    }

    cudaFree(d_slab);
    if (e != cudaSuccess) {
        set_err(err_buf, err_len, cudaGetErrorString(e));
        return -5;
    }
    return 0;
}

/* ============================================================================
 * 3. Pairwise Marginals fij Kernel
 * ============================================================================ */

__device__ __forceinline__ void pair_idx_to_ij(int p, int L, int &i_out, int &j_out) {
    double b = (double)(2 * L - 1);
    double disc = b * b - 8.0 * (double)p;
    int i = (int)floor((b - sqrt(fmax(disc, 0.0))) * 0.5);
    while (i > 0 && ((long long)i * (2LL * L - i - 1) / 2) > (long long)p) --i;
    while (i + 1 < L && ((long long)(i + 1) * (2LL * L - i - 2) / 2) <= (long long)p) ++i;
    int row_start = (int)((long long)i * (2LL * L - i - 1) / 2);
    i_out = i;
    j_out = i + 1 + (p - row_start);
}

__global__ void marginals_fij_kernel(
    const uint8_t * __restrict__ seq_t,
    const double * __restrict__ weights,
    double n_eff,
    int L,
    int N,
    int q,
    int gap_reduce,
    float * __restrict__ out_fij
) {
    int p = blockIdx.x;
    int n_pairs = L * (L - 1) / 2;
    if (p >= n_pairs) return;

    int i, j;
    pair_idx_to_ij(p, L, i, j);

    extern __shared__ double sh_fij[];
    int qq = q * q;
    for (int idx = threadIdx.x; idx < qq; idx += blockDim.x) sh_fij[idx] = 0.0;
    __syncthreads();

    const uint8_t *seq_i = seq_t + (size_t)i * (size_t)N;
    const uint8_t *seq_j = seq_t + (size_t)j * (size_t)N;
    for (int s = threadIdx.x; s < N; s += blockDim.x) {
        uint8_t ai = seq_i[s];
        uint8_t aj = seq_j[s];
        if (ai < (uint8_t)q && aj < (uint8_t)q) {
            atomic_add_f64_sh(&sh_fij[(int)ai * q + (int)aj], weights[s]);
        }
    }
    __syncthreads();

    double norm = n_eff;
    if (gap_reduce) {
        __shared__ double sh_sum;
        if (threadIdx.x == 0) {
            double sm = 0.0;
            for (int k = 0; k < qq; ++k) sm += sh_fij[k];
            sh_sum = sm;
        }
        __syncthreads();
        norm = sh_sum;
    }

    float *dst = out_fij + (size_t)p * (size_t)qq;
    if (norm != 0.0) {
        double inv = 1.0 / norm;
        for (int idx = threadIdx.x; idx < qq; idx += blockDim.x) dst[idx] = (float)(sh_fij[idx] * inv);
    } else {
        float flat = (float)(1.0 / (double)qq);
        for (int idx = threadIdx.x; idx < qq; idx += blockDim.x) dst[idx] = flat;
    }
}

extern "C" int plmc_cuda_marginals_fij(
    int device_id,
    const uint8_t *seq_t,
    const double *weights,
    double n_eff,
    int n_sites,
    int n_seqs,
    int q,
    int gap_reduce,
    float *out_fij,
    char *err_buf,
    size_t err_len
) {
    CHECK_CUDA_ERR(cudaSetDevice(device_id), err_buf, err_len, -1);
    int n_pairs = n_sites * (n_sites - 1) / 2;
    if (n_pairs <= 0) return 0;

    size_t seq_bytes = align256((size_t)n_sites * (size_t)n_seqs);
    size_t w_bytes = align256((size_t)n_seqs * sizeof(double));
    size_t fij_bytes = align256((size_t)n_pairs * (size_t)q * (size_t)q * sizeof(float));
    size_t smem_bytes = (size_t)q * (size_t)q * sizeof(double);
    if (smem_bytes > 48000) {
        set_err(err_buf, err_len, "q too large for shared-memory fij kernel");
        return -2;
    }

    uint8_t *d_slab = nullptr;
    cudaError_t e = cudaMalloc(&d_slab, seq_bytes + w_bytes + fij_bytes);
    if (e != cudaSuccess) {
        set_err(err_buf, err_len, cudaGetErrorString(e));
        return -3;
    }
    uint8_t *d_seq = d_slab;
    double *d_w = (double *)(d_slab + seq_bytes);
    float *d_fij = (float *)(d_slab + seq_bytes + w_bytes);

    e = cudaMemcpy(d_seq, seq_t, (size_t)n_sites * (size_t)n_seqs, cudaMemcpyHostToDevice);
    if (e == cudaSuccess) e = cudaMemcpy(d_w, weights, (size_t)n_seqs * sizeof(double), cudaMemcpyHostToDevice);
    if (e == cudaSuccess) {
        marginals_fij_kernel<<<n_pairs, 256, smem_bytes>>>(
            d_seq, d_w, n_eff, n_sites, n_seqs, q, gap_reduce, d_fij);
        e = cudaGetLastError();
        if (e == cudaSuccess) e = cudaDeviceSynchronize();
        if (e == cudaSuccess)
            e = cudaMemcpy(out_fij, d_fij, (size_t)n_pairs * (size_t)q * (size_t)q * sizeof(float), cudaMemcpyDeviceToHost);
    }
    cudaFree(d_slab);
    if (e != cudaSuccess) {
        set_err(err_buf, err_len, cudaGetErrorString(e));
        return -4;
    }
    return 0;
}

/* ============================================================================
 * 4. Warp Reduction Helpers
 * ============================================================================ */

__device__ __forceinline__ float warp_max_f32(float v) {
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

__device__ __forceinline__ double warp_max_f64(double v) {
    for (int off = 16; off > 0; off >>= 1) v = fmax(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

__device__ __forceinline__ float warp_sum_f32(float v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ double warp_sum_f64(double v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

/* ============================================================================
 * 5. cuBLAS Tensor-Core GEMM Kernels (H = X * W, G = X^T * D)
 *    - FP64: exact DMMA Tensor Core on sm_80/sm_90
 *    - FP32: Exact-X + 2xFP16-split FP32-accum (~22-bit mantissa, sm_75..sm_120)
 *    - TF32: Exact-X + TF32 Tensor Core (sm_80+)
 *    - FP16: Exact-X + 1xFP16 FP32-accum with dynamic scaling (sm_75..sm_120)
 * ============================================================================ */

/* Scatter one-hot binary matrix X[s_loc, j*q + b] = 1.0 (zeroed before launch) */
template <typename TX>
__global__ void build_X_chunk_kernel(
    const uint8_t * __restrict__ seq_t, /* [L, N_pad] */
    TX * __restrict__ X,                /* [s_len, M] where M = L*q */
    int L,
    int N_pad,
    int s_off,
    int s_len,
    int q
) {
    size_t M = (size_t)L * (size_t)q;
    size_t total = (size_t)s_len * (size_t)L;
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += (size_t)gridDim.x * blockDim.x) {
        int s_loc = (int)(idx / (size_t)L);
        int j = (int)(idx - (size_t)s_loc * (size_t)L);
        uint8_t b = seq_t[(size_t)j * (size_t)N_pad + (s_off + s_loc)];
        if (b < (uint8_t)q) {
            if constexpr (sizeof(TX) == 2) {
                X[(size_t)s_loc * M + (size_t)j * q + b] = __float2half_rn(1.0f);
            } else {
                X[(size_t)s_loc * M + (size_t)j * q + b] = (TX)1.0;
            }
        }
    }
}

/* Compute max(|v[offset..offset+len)|) into *d_amax_u32 (zeroed before launch) */
__global__ void amax_f32_kernel(
    const float * __restrict__ v,
    size_t n,
    unsigned int * __restrict__ d_amax_u32
) {
    float mx = 0.0f;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        float a = fabsf(v[i]);
        if (a > mx) mx = a;
    }
    int lane = threadIdx.x & 31;
    int warp_id = threadIdx.x >> 5;
    float wm = warp_max_f32(mx);
    __shared__ float sh[8];
    if (lane == 0) sh[warp_id] = wm;
    __syncthreads();
    if (threadIdx.x == 0) {
        float bm = 0.0f;
        int nw = (blockDim.x + 31) >> 5;
        for (int w = 0; w < nw; ++w) bm = fmaxf(bm, sh[w]);
        if (bm > 0.0f) atomicMax(d_amax_u32, __float_as_uint(bm));
    }
}

/* Convert amax_u32 -> device alpha_hi, alpha_lo, inv_scale (single thread, zero host sync) */
__global__ void finalize_scale_kernel(
    const unsigned int * __restrict__ d_amax_u32,
    float * __restrict__ d_scale_params /* [0]=inv_scale, [1]=alpha_hi, [2]=alpha_lo, [3]=0.0f, [4]=1.0f */
) {
    float amax = __uint_as_float(*d_amax_u32);
    if (amax > 0.0f) {
        d_scale_params[0] = 1.0f / amax;
        d_scale_params[1] = amax;
        d_scale_params[2] = amax * (1.0f / 2048.0f);
    } else {
        d_scale_params[0] = 0.0f;
        d_scale_params[1] = 0.0f;
        d_scale_params[2] = 0.0f;
    }
    d_scale_params[3] = 0.0f;
    d_scale_params[4] = 1.0f;
}

/* Unpack x -> symmetric M x M matrix W_full (for FP64 or TF32 GEMM) */
template <typename T>
__global__ void unpack_x_to_W_gemm_kernel(
    const T * __restrict__ x,
    T * __restrict__ W, /* [M, M] row-major, M = L*q */
    int L,
    int q
) {
    int n_pairs = L * (L - 1) / 2;
    int total_blocks = n_pairs + L;
    int qq = q * q;
    size_t M = (size_t)L * (size_t)q;

    for (int p = blockIdx.x; p < total_blocks; p += gridDim.x) {
        if (p < n_pairs) {
            int i, j;
            pair_idx_to_ij(p, L, i, j);
            const T *x_pair = x + (size_t)L * q + (size_t)p * qq;
            size_t row_i_base = (size_t)i * q;
            size_t row_j_base = (size_t)j * q;
            for (int idx = threadIdx.x; idx < qq; idx += blockDim.x) {
                int ai = idx / q;
                int aj = idx - ai * q;
                T v = x_pair[idx];
                W[(row_i_base + ai) * M + (row_j_base + aj)] = v;
                W[(row_j_base + aj) * M + (row_i_base + ai)] = v;
            }
        } else {
            int i = p - n_pairs;
            size_t base = (size_t)i * q;
            for (int idx = threadIdx.x; idx < qq; idx += blockDim.x) {
                int a = idx / q;
                int b = idx - a * q;
                W[(base + a) * M + (base + b)] = (T)0;
            }
        }
    }
}

/* Unpack FP32 x -> symmetric M x M FP16 W_hi (and optional W_lo) using device inv_scale */
__global__ void unpack_x_to_W_split16_kernel(
    const float * __restrict__ x,
    const float * __restrict__ d_scale_params, /* [0] = inv_scale */
    __half * __restrict__ W_hi,
    __half * __restrict__ W_lo, /* nullable for 1xFP16 mode */
    int L,
    int q
) {
    int n_pairs = L * (L - 1) / 2;
    int total_blocks = n_pairs + L;
    int qq = q * q;
    size_t M = (size_t)L * (size_t)q;
    float inv_scale = d_scale_params[0];
    __half zero_h = __float2half_rn(0.0f);

    for (int p = blockIdx.x; p < total_blocks; p += gridDim.x) {
        if (p < n_pairs) {
            int i, j;
            pair_idx_to_ij(p, L, i, j);
            const float *x_pair = x + (size_t)L * q + (size_t)p * qq;
            size_t row_i_base = (size_t)i * q;
            size_t row_j_base = (size_t)j * q;
            for (int idx = threadIdx.x; idx < qq; idx += blockDim.x) {
                int ai = idx / q;
                int aj = idx - ai * q;
                float norm = x_pair[idx] * inv_scale;
                __half hi = __float2half_rn(norm);
                size_t pos1 = (row_i_base + ai) * M + (row_j_base + aj);
                size_t pos2 = (row_j_base + aj) * M + (row_i_base + ai);
                W_hi[pos1] = hi;
                W_hi[pos2] = hi;
                if (W_lo) {
                    float rem = (norm - __half2float(hi)) * 2048.0f;
                    __half lo = __float2half_rn(rem);
                    W_lo[pos1] = lo;
                    W_lo[pos2] = lo;
                }
            }
        } else {
            int i = p - n_pairs;
            size_t base = (size_t)i * q;
            for (int idx = threadIdx.x; idx < qq; idx += blockDim.x) {
                int a = idx / q;
                int b = idx - a * q;
                size_t pos = (base + a) * M + (base + b);
                W_hi[pos] = zero_h;
                if (W_lo) W_lo[pos] = zero_h;
            }
        }
    }
}

/* Fused Softmax + Loss (FP64) + dH + D (in-place on H[s_len, L, q] -> D[s_len, L, q]) + max(|D|)
 * Grid-stride over (s_loc, site_i) with 1 warp per (s_loc, site_i) for q <= 32.
 */
template <typename T>
__global__ void softmax_gemm_q32_kernel(
    const uint8_t * __restrict__ seq_t,   /* [L, N_pad] */
    const double * __restrict__ weights,  /* [N] */
    const T * __restrict__ h,             /* [L, q] */
    T * __restrict__ HD,                  /* [s_len, L*q] in-place H -> D */
    T * __restrict__ gH,                  /* [L, q] */
    double * __restrict__ d_neg_log_lk,
    unsigned int * __restrict__ d_amax_d_u32, /* nullable */
    int L,
    int N_pad,
    int s_off,
    int s_len,
    int q,
    int gap_reduce
) {
    /* Each block handles one site_i across a stride of sequences s_loc -> zero atomic contention on gH! */
    int site_i = blockIdx.x;
    if (site_i >= L) return;

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int nwarps = blockDim.x >> 5;
    size_t M = (size_t)L * (size_t)q;

    T h_val = (lane < q) ? h[(size_t)site_i * q + lane] : (T)0;
    const uint8_t *seq_i = seq_t + (size_t)site_i * (size_t)N_pad;

    double warp_fx = 0.0;
    T dh_acc = (T)0;
    float warp_amax = 0.0f;

    int s_stride = gridDim.y * nwarps;
    int s_init = blockIdx.y * nwarps + warp_id;

    for (int s_loc = s_init; s_loc < s_len; s_loc += s_stride) {
        int s_glob = s_off + s_loc;
        uint8_t si = seq_i[s_glob];
        T *row = HD + (size_t)s_loc * M + (size_t)site_i * q;

        if (gap_reduce && si >= (uint8_t)q) {
            if (lane < q) row[lane] = (T)0;
            continue;
        }

        double w_s = weights[s_glob];
        if constexpr (sizeof(T) == 4) {
            float hv = (lane < q) ? ((float)row[lane] + (float)h_val) : -1e38f;
            float mx = warp_max_f32(hv);
            float ev = (lane < q) ? expf(hv - mx) : 0.0f;
            float z = warp_sum_f32(ev);
            float h_si = __shfl_sync(0xffffffffu, hv, (int)si);
            if (lane == 0) {
                warp_fx += w_s * (log((double)z) - ((double)h_si - (double)mx));
            }
            if (lane < q) {
                float wf = (float)w_s;
                float dval = wf * (ev / z) - ((lane == (int)si) ? wf : 0.0f);
                row[lane] = (T)dval;
                dh_acc += (T)dval;
                float ad = fabsf(dval);
                if (ad > warp_amax) warp_amax = ad;
            }
        } else {
            double hv = (lane < q) ? ((double)row[lane] + (double)h_val) : -1e300;
            double mx = warp_max_f64(hv);
            double ev = (lane < q) ? exp(hv - mx) : 0.0;
            double z = warp_sum_f64(ev);
            double h_si = __shfl_sync(0xffffffffu, hv, (int)si);
            if (lane == 0) {
                warp_fx += w_s * (log(z) - (h_si - mx));
            }
            if (lane < q) {
                double dval = w_s * (ev / z) - ((lane == (int)si) ? w_s : 0.0);
                row[lane] = (T)dval;
                dh_acc += (T)dval;
            }
        }
    }

    __shared__ double sh_fx[8];
    __shared__ T sh_dh[8][32];
    __shared__ float sh_amax[8];
    if (lane == 0) sh_fx[warp_id] = warp_fx;
    sh_dh[warp_id][lane] = dh_acc;
    if (d_amax_d_u32) {
        float wm = warp_max_f32(warp_amax);
        if (lane == 0) sh_amax[warp_id] = wm;
    }
    __syncthreads();

    if (tid == 0) {
        double bfx = 0.0;
        for (int w = 0; w < nwarps; ++w) bfx += sh_fx[w];
        if (bfx != 0.0) atomic_add_f64(d_neg_log_lk, bfx);
        if (d_amax_d_u32) {
            float bm = 0.0f;
            for (int w = 0; w < nwarps; ++w) bm = fmaxf(bm, sh_amax[w]);
            if (bm > 0.0f) atomicMax(d_amax_d_u32, __float_as_uint(bm));
        }
    }
    if (tid < q) {
        T bdh = (T)0;
        for (int w = 0; w < nwarps; ++w) bdh += sh_dh[w][tid];
        if (bdh != (T)0) atomic_add_real(&gH[(size_t)site_i * q + tid], bdh);
    }
}

/* Generic fallback softmax on HD[s_len, L*q] for q > 32 */
template <typename T>
__global__ void softmax_gemm_generic_kernel(
    const uint8_t * __restrict__ seq_t,
    const double * __restrict__ weights,
    const T * __restrict__ h,
    T * __restrict__ HD,
    T * __restrict__ gH,
    double * __restrict__ d_neg_log_lk,
    unsigned int * __restrict__ d_amax_d_u32,
    int L,
    int N_pad,
    int s_off,
    int s_len,
    int q,
    int gap_reduce
) {
    int site_i = blockIdx.x;
    int s_loc = blockIdx.y;
    if (site_i >= L || s_loc >= s_len) return;
    int s_glob = s_off + s_loc;
    size_t M = (size_t)L * (size_t)q;
    uint8_t si = seq_t[(size_t)site_i * (size_t)N_pad + s_glob];
    T *row = HD + (size_t)s_loc * M + (size_t)site_i * q;
    if (gap_reduce && si >= (uint8_t)q) {
        for (int a = threadIdx.x; a < q; a += blockDim.x) row[a] = (T)0;
        return;
    }

    for (int a = threadIdx.x; a < q; a += blockDim.x) {
        row[a] += h[(size_t)site_i * q + a];
    }
    __syncthreads();

    __shared__ double sh_max;
    __shared__ double sh_z;
    if (threadIdx.x == 0) {
        double mx = (double)row[0];
        for (int a = 1; a < q; ++a) mx = fmax(mx, (double)row[a]);
        sh_max = mx;
        double z = 0.0;
        for (int a = 0; a < q; ++a) z += exp((double)row[a] - mx);
        sh_z = z;
        double w_s = weights[s_glob];
        atomic_add_f64(d_neg_log_lk, w_s * (log(z) - ((double)row[si] - mx)));
    }
    __syncthreads();

    double mx = sh_max;
    double z = sh_z;
    double w_s = weights[s_glob];
    float local_amax = 0.0f;
    for (int a = threadIdx.x; a < q; a += blockDim.x) {
        double p = exp((double)row[a] - mx) / z;
        T dval = (T)(w_s * p - ((a == (int)si) ? w_s : 0.0));
        row[a] = dval;
        atomic_add_real(&gH[(size_t)site_i * q + a], dval);
        float ad = fabsf((float)dval);
        if (ad > local_amax) local_amax = ad;
    }
    if (d_amax_d_u32 && local_amax > 0.0f) {
        atomicMax(d_amax_d_u32, __float_as_uint(local_amax));
    }
}

/* Split FP32 D[s_len * M] -> FP16 D_hi (and optional D_lo) using device inv_scale */
__global__ void split_D_f16_kernel(
    const float * __restrict__ D,
    const float * __restrict__ d_scale_params,
    __half * __restrict__ D_hi,
    __half * __restrict__ D_lo, /* nullable */
    size_t n
) {
    float inv_scale = d_scale_params[0];
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        float norm = D[i] * inv_scale;
        __half hi = __float2half_rn(norm);
        D_hi[i] = hi;
        if (D_lo) {
            float rem = (norm - __half2float(hi)) * 2048.0f;
            D_lo[i] = __float2half_rn(rem);
        }
    }
}

/* Zero-contention grid-stride Symmetrize + Regularization for GEMM G[M, M] */
template <typename T>
__global__ void pairs_sym_reg_gemm_kernel(
    const T * __restrict__ x,
    const T * __restrict__ G, /* [M, M] row-major, G = X^T D */
    const double * __restrict__ lambda_e,
    double lambda_group,
    T * __restrict__ g,
    double * __restrict__ d_reg_fx,
    int L,
    int q
) {
    int n_pairs = L * (L - 1) / 2;
    int qq = q * q;
    size_t M = (size_t)L * (size_t)q;
    double block_reg_fx = 0.0;

    int lane = threadIdx.x & 31;
    int warp_id = threadIdx.x >> 5;
    int nw = (blockDim.x + 31) >> 5;
    __shared__ double sh[8];
    __shared__ double sh_l1;

    for (int p = blockIdx.x; p < n_pairs; p += gridDim.x) {
        int i, j;
        pair_idx_to_ij(p, L, i, j);
        size_t pair_off = (size_t)L * q + (size_t)p * qq;
        const T *x_pair = x + pair_off;
        T *g_pair = g + pair_off;
        double lam = lambda_e[p];

        double local_e2 = 0.0;
        for (int idx = threadIdx.x; idx < qq; idx += blockDim.x) {
            double e = (double)x_pair[idx];
            local_e2 += e * e;
        }
        double ws = warp_sum_f64(local_e2);
        if (lane == 0) sh[warp_id] = ws;
        __syncthreads();

        if (threadIdx.x == 0) {
            double e2 = 0.0;
            for (int w = 0; w < nw; ++w) e2 += sh[w];
            block_reg_fx += lam * e2;
            if (lambda_group > 0.0) {
                double l1 = sqrt(REGULARIZATION_GROUP_EPS + e2);
                sh_l1 = l1;
                block_reg_fx += lambda_group * l1;
            } else {
                sh_l1 = 1.0;
            }
        }
        __syncthreads();

        double grp_coeff = (lambda_group > 0.0) ? (lambda_group / sh_l1) : 0.0;
        double lin_coeff = 2.0 * lam + grp_coeff;
        size_t row_i_base = (size_t)i * q;
        size_t row_j_base = (size_t)j * q;

        for (int idx = threadIdx.x; idx < qq; idx += blockDim.x) {
            int ai = idx / q;
            int aj = idx - ai * q;
            double g1 = (double)G[(row_j_base + aj) * M + (row_i_base + ai)];
            double g2 = (double)G[(row_i_base + ai) * M + (row_j_base + aj)];
            double e = (double)x_pair[idx];
            g_pair[idx] = (T)(g1 + g2 + lin_coeff * e);
        }
        __syncthreads();
    }

    if (threadIdx.x == 0 && block_reg_fx != 0.0) {
        atomic_add_f64(d_reg_fx, block_reg_fx);
    }
}

/* ============================================================================
 * 6. Sparse FP64 Fallback Kernels (for non-DMMA GPUs sm_75/86/89/120 in fp64 mode)
 * ============================================================================ */

template <typename T>
__global__ void unpack_x_to_W_sparse_kernel(
    const T * __restrict__ x,
    T * __restrict__ W,
    int L,
    int q
) {
    int n_pairs = L * (L - 1) / 2;
    int total_blocks = n_pairs + L;
    int qq = q * q;
    for (int p = blockIdx.x; p < total_blocks; p += gridDim.x) {
        if (p < n_pairs) {
            int i, j;
            pair_idx_to_ij(p, L, i, j);
            const T *x_pair = x + (size_t)L * q + (size_t)p * qq;
            T *w_ij = W + ((size_t)i * L + j) * qq;
            T *w_ji = W + ((size_t)j * L + i) * qq;
            for (int idx = threadIdx.x; idx < qq; idx += blockDim.x) {
                int ai = idx / q;
                int aj = idx - ai * q;
                T v = x_pair[idx];
                w_ij[aj * q + ai] = v;
                w_ji[ai * q + aj] = v;
            }
        } else {
            int i = p - n_pairs;
            T *w_ii = W + ((size_t)i * L + i) * qq;
            for (int idx = threadIdx.x; idx < qq; idx += blockDim.x) w_ii[idx] = (T)0;
        }
    }
}

template <typename T, int R>
__global__ void forward_plm_q32_kernel(
    const uint8_t * __restrict__ seq_t,
    const double * __restrict__ weights,
    const T * __restrict__ h,
    const T * __restrict__ W,
    T * __restrict__ D,
    T * __restrict__ gH,
    double * __restrict__ d_neg_log_lk,
    int L, int N, int N_pad, int s_off, int s_len, int q, int gap_reduce, int j_tile
) {
    const int NWARPS = 8;
    const int S_BLK = NWARPS * R;
    int site_i = blockIdx.x;
    int s_blk_off = blockIdx.y * S_BLK;
    if (site_i >= L || s_blk_off >= s_len) return;

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;

    extern __shared__ unsigned char smem_raw[];
    T *W_sh = reinterpret_cast<T *>(smem_raw);
    uint8_t *seq_sh = reinterpret_cast<uint8_t *>(W_sh + (size_t)j_tile * (size_t)q * (size_t)q);

    T h_val = (lane < q) ? h[(size_t)site_i * q + lane] : (T)0;
    T acc[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = h_val;

    int qq = q * q;
    const T *W_site = W + (size_t)site_i * (size_t)L * (size_t)qq;
    int s_glob_blk = s_off + s_blk_off;

    for (int j0 = 0; j0 < L; j0 += j_tile) {
        int j_cnt = L - j0;
        if (j_cnt > j_tile) j_cnt = j_tile;
        int total_w = j_cnt * qq;
        const T *W_src = W_site + (size_t)j0 * (size_t)qq;
        for (int idx = tid; idx < total_w; idx += 256) W_sh[idx] = W_src[idx];
        int total_seq = j_cnt * S_BLK;
        for (int idx = tid; idx < total_seq; idx += 256) {
            int jl = idx / S_BLK;
            int sl = idx - jl * S_BLK;
            int sg = s_glob_blk + sl;
            seq_sh[idx] = (sg < N) ? seq_t[(size_t)(j0 + jl) * (size_t)N_pad + sg] : (uint8_t)255;
        }
        __syncthreads();
        if (lane < q) {
            for (int jl = 0; jl < j_cnt; ++jl) {
                const T *w_j = W_sh + (size_t)jl * (size_t)qq;
                const uint8_t *s_row = seq_sh + jl * S_BLK + warp_id * R;
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    uint8_t b = s_row[r];
                    if (b < (uint8_t)q) acc[r] += w_j[(int)b * q + lane];
                }
            }
        }
        __syncthreads();
    }

    double warp_fx = 0.0;
    T dh_acc = (T)0;
    const uint8_t *seq_i_ptr = seq_t + (size_t)site_i * (size_t)N_pad;
    T *D_site = D + (size_t)site_i * (size_t)s_len * (size_t)q;

    for (int r = 0; r < R; ++r) {
        int s_loc = s_blk_off + warp_id * R + r;
        if (s_loc >= s_len) break;
        int s_glob = s_off + s_loc;
        if (s_glob >= N) break;
        uint8_t si = seq_i_ptr[s_glob];
        if (gap_reduce && si >= (uint8_t)q) {
            if (lane < q) D_site[(size_t)s_loc * q + lane] = (T)0;
            continue;
        }
        double w_s = weights[s_glob];
        double v = (lane < q) ? (double)acc[r] : -1e300;
        double mx = warp_max_f64(v);
        double ev = (lane < q) ? exp((double)acc[r] - mx) : 0.0;
        double z = warp_sum_f64(ev);
        double h_si = __shfl_sync(0xffffffffu, (double)acc[r], (int)si);
        if (lane == 0) warp_fx += w_s * (log(z) - (h_si - mx));
        if (lane < q) {
            double dval = w_s * (ev / z) - ((lane == (int)si) ? w_s : 0.0);
            D_site[(size_t)s_loc * q + lane] = (T)dval;
            dh_acc += (T)dval;
        }
    }

    __shared__ double sh_fx[8];
    __shared__ T sh_dh[8][32];
    if (lane == 0) sh_fx[warp_id] = warp_fx;
    sh_dh[warp_id][lane] = dh_acc;
    __syncthreads();

    if (tid == 0) {
        double sum_fx = 0.0;
        for (int w = 0; w < 8; ++w) sum_fx += sh_fx[w];
        if (sum_fx != 0.0) atomic_add_f64(d_neg_log_lk, sum_fx);
    }
    if (tid < q) {
        T sum_dh = (T)0;
        for (int w = 0; w < 8; ++w) sum_dh += sh_dh[w][tid];
        if (sum_dh != (T)0) atomic_add_real(&gH[(size_t)site_i * q + tid], sum_dh);
    }
}

template <typename T, int S_BUF>
__global__ void backward_plm_q32_kernel(
    const uint8_t * __restrict__ seq_t,
    const T * __restrict__ D,
    T * __restrict__ G,
    int L, int N_pad, int s_off, int s_len, int q, int j_tile, int s_splits, int accumulate_global
) {
    int site_i = blockIdx.x;
    int j0 = blockIdx.y * j_tile;
    int split_id = blockIdx.z;
    if (site_i >= L || j0 >= L) return;

    int tid = threadIdx.x;
    int nthreads = blockDim.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int j_cnt = L - j0;
    if (j_cnt > j_tile) j_cnt = j_tile;

    int qq = q * q;
    extern __shared__ unsigned char smem_raw[];
    T *G_sh = reinterpret_cast<T *>(smem_raw);
    T *D_sh = G_sh + (size_t)j_tile * (size_t)qq;
    uint8_t *seq_sh = reinterpret_cast<uint8_t *>(D_sh + (size_t)S_BUF * (size_t)q);

    int total_g = j_cnt * qq;
    for (int idx = tid; idx < total_g; idx += nthreads) G_sh[idx] = (T)0;
    __syncthreads();

    int s_per_split = (s_len + s_splits - 1) / s_splits;
    int u_start = split_id * s_per_split;
    int u_end = u_start + s_per_split;
    if (u_end > s_len) u_end = s_len;

    const T *D_site = D + (size_t)site_i * (size_t)s_len * (size_t)q;
    int my_j = j0 + warp_id;
    bool active_warp = (warp_id < j_cnt && my_j != site_i && lane < q);
    T *g_w = G_sh + (size_t)warp_id * (size_t)qq;

    for (int u0 = u_start; u0 < u_end; u0 += S_BUF) {
        int u_cnt = u_end - u0;
        if (u_cnt > S_BUF) u_cnt = S_BUF;
        int total_d = u_cnt * q;
        const T *D_src = D_site + (size_t)u0 * (size_t)q;
        for (int idx = tid; idx < total_d; idx += nthreads) D_sh[idx] = D_src[idx];
        int total_seq = j_cnt * u_cnt;
        for (int idx = tid; idx < total_seq; idx += nthreads) {
            int jl = idx / u_cnt;
            int u = idx - jl * u_cnt;
            seq_sh[jl * S_BUF + u] = seq_t[(size_t)(j0 + jl) * (size_t)N_pad + (s_off + u0 + u)];
        }
        __syncthreads();

        if (active_warp && u_cnt > 0) {
            const uint8_t *s_row = seq_sh + warp_id * S_BUF;
            uint8_t prev_b = s_row[0];
            T acc = (prev_b < (uint8_t)q) ? D_sh[lane] : (T)0;
            for (int u = 1; u < u_cnt; ++u) {
                uint8_t b = s_row[u];
                if (b == prev_b) {
                    if (b < (uint8_t)q) acc += D_sh[u * q + lane];
                } else {
                    if (prev_b < (uint8_t)q) g_w[(int)prev_b * q + lane] += acc;
                    prev_b = b;
                    acc = (b < (uint8_t)q) ? D_sh[u * q + lane] : (T)0;
                }
            }
            if (prev_b < (uint8_t)q) g_w[(int)prev_b * q + lane] += acc;
        }
        __syncthreads();
    }

    T *G_dst = G + ((size_t)site_i * (size_t)L + (size_t)j0) * (size_t)qq;
    if (accumulate_global) {
        for (int idx = tid; idx < total_g; idx += nthreads) {
            T v = G_sh[idx];
            if (v != (T)0) atomic_add_real(&G_dst[idx], v);
        }
    } else {
        for (int idx = tid; idx < total_g; idx += nthreads) G_dst[idx] = G_sh[idx];
    }
}

template <typename T>
__global__ void pairs_sym_reg_sparse_kernel(
    const T * __restrict__ x,
    const T * __restrict__ G,
    const double * __restrict__ lambda_e,
    double lambda_group,
    T * __restrict__ g,
    double * __restrict__ d_reg_fx,
    int L,
    int q
) {
    int n_pairs = L * (L - 1) / 2;
    int qq = q * q;
    double block_reg_fx = 0.0;
    int lane = threadIdx.x & 31;
    int warp_id = threadIdx.x >> 5;
    int nw = (blockDim.x + 31) >> 5;
    __shared__ double sh[8];
    __shared__ double sh_l1;

    for (int p = blockIdx.x; p < n_pairs; p += gridDim.x) {
        int i, j;
        pair_idx_to_ij(p, L, i, j);
        size_t pair_off = (size_t)L * q + (size_t)p * qq;
        const T *x_pair = x + pair_off;
        T *g_pair = g + pair_off;
        const T *g_ij = G + ((size_t)i * L + j) * qq;
        const T *g_ji = G + ((size_t)j * L + i) * qq;
        double lam = lambda_e[p];

        double local_e2 = 0.0;
        for (int idx = threadIdx.x; idx < qq; idx += blockDim.x) {
            double e = (double)x_pair[idx];
            local_e2 += e * e;
        }
        double ws = warp_sum_f64(local_e2);
        if (lane == 0) sh[warp_id] = ws;
        __syncthreads();
        if (threadIdx.x == 0) {
            double e2 = 0.0;
            for (int w = 0; w < nw; ++w) e2 += sh[w];
            block_reg_fx += lam * e2;
            if (lambda_group > 0.0) {
                double l1 = sqrt(REGULARIZATION_GROUP_EPS + e2);
                sh_l1 = l1;
                block_reg_fx += lambda_group * l1;
            } else {
                sh_l1 = 1.0;
            }
        }
        __syncthreads();
        double grp_coeff = (lambda_group > 0.0) ? (lambda_group / sh_l1) : 0.0;
        double lin_coeff = 2.0 * lam + grp_coeff;
        for (int idx = threadIdx.x; idx < qq; idx += blockDim.x) {
            int ai = idx / q;
            int aj = idx - ai * q;
            double sym_g = (double)g_ij[aj * q + ai] + (double)g_ji[ai * q + aj];
            double e = (double)x_pair[idx];
            g_pair[idx] = (T)(sym_g + lin_coeff * e);
        }
        __syncthreads();
    }
    if (threadIdx.x == 0 && block_reg_fx != 0.0) atomic_add_f64(d_reg_fx, block_reg_fx);
}

/* Field regularization + gradient assembly */
template <typename T>
__global__ void fields_reg_kernel(
    const T * __restrict__ x,
    const T * __restrict__ gH,
    const double * __restrict__ lambda_h,
    T * __restrict__ g,
    double * __restrict__ d_reg_fx,
    int L,
    int q,
    int zero_apc_pass
) {
    int total = L * q;
    double local_fx = 0.0;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += gridDim.x * blockDim.x) {
        int i = idx / q;
        double lam = lambda_h[i];
        double xv = (double)x[idx];
        local_fx += lam * xv * xv;
        if (zero_apc_pass == 1) {
            g[idx] = (T)0;
        } else {
            g[idx] = (T)((double)gH[idx] + 2.0 * lam * xv);
        }
    }
    int lane = threadIdx.x & 31;
    int warp_id = threadIdx.x >> 5;
    double ws = warp_sum_f64(local_fx);
    __shared__ double sh[8];
    if (lane == 0) sh[warp_id] = ws;
    __syncthreads();
    if (threadIdx.x == 0) {
        double bs = 0.0;
        int nw = (blockDim.x + 31) >> 5;
        for (int w = 0; w < nw; ++w) bs += sh[w];
        if (bs != 0.0) atomic_add_f64(d_reg_fx, bs);
    }
}

/* ============================================================================
 * 7. GPU L-BFGS Vector Kernels
 * ============================================================================ */

template <typename T>
__global__ void vec_ncopy_kernel(T *dst, const T *src, size_t n) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        dst[i] = -src[i];
    }
}

template <typename T>
__global__ void vec_scale_kernel(T *v, double alpha, size_t n) {
    T a = (T)alpha;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        v[i] *= a;
    }
}

template <typename T>
__global__ void vec_axpy_kernel(T *y, const T *x, double alpha, size_t n) {
    T a = (T)alpha;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        y[i] += a * x[i];
    }
}

template <typename T>
__global__ void vec_copy_axpy_kernel(T *dst, const T *xp, const T *d, double step, size_t n) {
    T s = (T)step;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        dst[i] = xp[i] + s * d[i];
    }
}

template <typename T>
__global__ void vec_dot_kernel(const T *a, const T *b, double *out, size_t n) {
    double acc = 0.0;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        acc += (double)a[i] * (double)b[i];
    }
    int lane = threadIdx.x & 31;
    int warp_id = threadIdx.x >> 5;
    double ws = warp_sum_f64(acc);
    __shared__ double sh[8];
    if (lane == 0) sh[warp_id] = ws;
    __syncthreads();
    if (threadIdx.x == 0) {
        double bs = 0.0;
        int nw = (blockDim.x + 31) >> 5;
        for (int w = 0; w < nw; ++w) bs += sh[w];
        if (bs != 0.0) atomic_add_f64(out, bs);
    }
}

template <typename T>
__global__ void vec_diff_dots_kernel(
    T *s, const T *x, const T *xp,
    T *y, const T *g, const T *gp,
    double *out_pair, size_t n
) {
    double ys = 0.0, yy = 0.0;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        T sv = x[i] - xp[i];
        T yv = g[i] - gp[i];
        s[i] = sv;
        y[i] = yv;
        ys += (double)yv * (double)sv;
        yy += (double)yv * (double)yv;
    }
    int lane = threadIdx.x & 31;
    int warp_id = threadIdx.x >> 5;
    double wys = warp_sum_f64(ys);
    double wyy = warp_sum_f64(yy);
    __shared__ double sh_ys[8];
    __shared__ double sh_yy[8];
    if (lane == 0) {
        sh_ys[warp_id] = wys;
        sh_yy[warp_id] = wyy;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        double bys = 0.0, byy = 0.0;
        int nw = (blockDim.x + 31) >> 5;
        for (int w = 0; w < nw; ++w) {
            bys += sh_ys[w];
            byy += sh_yy[w];
        }
        if (bys != 0.0) atomic_add_f64(&out_pair[0], bys);
        if (byy != 0.0) atomic_add_f64(&out_pair[1], byy);
    }
}

template <typename T>
__global__ void h_e_norms_kernel(
    const T *x, const T *g, size_t n_h, size_t n_total, double *out_quad
) {
    double h2 = 0.0, e2 = 0.0, g2 = 0.0;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n_total; i += (size_t)gridDim.x * blockDim.x) {
        double xv = (double)x[i];
        double gv = (double)g[i];
        if (i < n_h) h2 += xv * xv;
        else e2 += xv * xv;
        g2 += gv * gv;
    }
    int lane = threadIdx.x & 31;
    int warp_id = threadIdx.x >> 5;
    double wh = warp_sum_f64(h2);
    double we = warp_sum_f64(e2);
    double wg = warp_sum_f64(g2);
    __shared__ double sh_h[8], sh_e[8], sh_g[8];
    if (lane == 0) {
        sh_h[warp_id] = wh;
        sh_e[warp_id] = we;
        sh_g[warp_id] = wg;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        double bh = 0.0, be = 0.0, bg = 0.0;
        int nw = (blockDim.x + 31) >> 5;
        for (int w = 0; w < nw; ++w) {
            bh += sh_h[w];
            be += sh_e[w];
            bg += sh_g[w];
        }
        if (bh != 0.0) atomic_add_f64(&out_quad[0], bh);
        if (be != 0.0) atomic_add_f64(&out_quad[1], be);
        if (bg != 0.0) atomic_add_f64(&out_quad[2], bg);
    }
}

/* ============================================================================
 * 8. Context Structure (Single-Slab Allocator + cuBLAS Tensor Cores)
 * ============================================================================ */

enum EvalStrategy {
    STRAT_GEMM_FP64 = 0,     /* cublasDgemm DMMA Tensor Cores (sm_80/90) */
    STRAT_SPARSE_FP64 = 1,   /* exact sparse FP64 (sm_75/86/89/120 without DMMA) */
    STRAT_GEMM_SPLIT16 = 2,  /* 2xFP16-split FP32-accum (~22-bit exact FP32, sm_75..sm_120) */
    STRAT_GEMM_TF32 = 3,     /* TF32 Tensor Cores (sm_80+) */
    STRAT_GEMM_FP16 = 4,     /* 1xFP16 FP32-accum with dynamic scaling (sm_75..sm_120) */
};

struct PlmcCudaCtx {
    int device_id;
    char device_name[256];
    int sm_major;
    int sm_minor;
    size_t vram_bytes;
    size_t workspace_bytes;
    int sm_count;

    int L;
    int N;
    int N_pad;
    int q;
    size_t M;
    int gap_reduce;
    int precision;   /* PLMC_PREC_* */
    int strategy;    /* EvalStrategy */
    int vec_is_f64;  /* 1 for FP64, 0 for FP32/TF32/FP16 */
    size_t n_h;
    size_t n_pairs;
    size_t n_params;
    int s_chunk;
    int x_prebuilt;  /* 1 when s_chunk == N so X is built ONCE at creation */

    double lambda_group;
    int zero_apc_pass;

    cudaStream_t stream;
    cublasHandle_t cublas;

    uint8_t *d_slab;

    uint8_t *d_seq_t;
    double *d_weights;
    double *d_lambda_h;
    double *d_lambda_e;

    void *d_X;          /* [s_chunk, M] (half / float / double) */
    void *d_W;          /* [M, M] (double / float / half W_hi) */
    void *d_W_lo;       /* [M, M] (half W_lo, only for STRAT_GEMM_SPLIT16) */
    void *d_G;          /* [M, M] (double / float) */
    void *d_HD;         /* [s_chunk, M] (double / float) */
    void *d_D_hi;       /* [s_chunk, M] (half, for SPLIT16/FP16) */
    void *d_D_lo;       /* [s_chunk, M] (half, for SPLIT16) */
    void *d_gH;         /* [L, q] */
    void *d_slots[PLMC_NUM_SLOTS];

    double *d_scalars;       /* 8 doubles */
    unsigned int *d_amax_u32;/* 2 uints ([0]=W, [1]=D) */
    float *d_scale_w;        /* 5 floats */
    float *d_scale_d;        /* 5 floats */
    double *d_f64_consts;    /* [0]=1.0, [1]=0.0 */
    float *d_f32_consts;     /* [0]=1.0f, [1]=0.0f */
    double *h_scalars;       /* 8 pinned host doubles */

    int profile;
    int prof_evals;
    double prof_unpack_ms;
    double prof_fwd_ms;
    double prof_bwd_ms;
    double prof_sym_ms;
    cudaEvent_t ev0, ev1, ev2, ev3, ev4;
};

static inline size_t vec_elem_size(const PlmcCudaCtx *c) {
    return c->vec_is_f64 ? sizeof(double) : sizeof(float);
}

static inline int grid_for_vec(size_t n, int sm_count) {
    int max_blocks = sm_count * 8;
    int need = (int)((n + 255) / 256);
    return (need < max_blocks) ? ((need > 0) ? need : 1) : max_blocks;
}

extern "C" void *plmc_cuda_create(
    int device_id,
    int n_sites,
    int n_seqs,
    int q,
    int gap_reduce,
    int precision,
    const uint8_t *seq_t,
    const double *weights,
    const double *lambda_h,
    const double *lambda_e,
    double lambda_group,
    int zero_apc_pass,
    char *err_buf,
    size_t err_len
) {
    cudaError_t e = cudaSetDevice(device_id);
    if (e != cudaSuccess) {
        set_err(err_buf, err_len, cudaGetErrorString(e));
        return nullptr;
    }

    cudaDeviceProp prop;
    e = cudaGetDeviceProperties(&prop, device_id);
    if (e != cudaSuccess) {
        set_err(err_buf, err_len, cudaGetErrorString(e));
        return nullptr;
    }

    PlmcCudaCtx *ctx = (PlmcCudaCtx *)calloc(1, sizeof(PlmcCudaCtx));
    if (!ctx) {
        set_err(err_buf, err_len, "host OOM allocating PlmcCudaCtx");
        return nullptr;
    }

    ctx->device_id = device_id;
    snprintf(ctx->device_name, sizeof(ctx->device_name), "%s", prop.name);
    ctx->sm_major = prop.major;
    ctx->sm_minor = prop.minor;
    ctx->vram_bytes = prop.totalGlobalMem;
    ctx->sm_count = prop.multiProcessorCount;
    ctx->L = n_sites;
    ctx->N = n_seqs;
    ctx->N_pad = ((n_seqs + 255) / 256) * 256;
    if (ctx->N_pad < 256) ctx->N_pad = 256;
    ctx->q = q;
    ctx->M = (size_t)n_sites * (size_t)q;
    ctx->gap_reduce = gap_reduce;
    ctx->precision = precision;
    ctx->n_h = ctx->M;
    ctx->n_pairs = (size_t)n_sites * (size_t)(n_sites - 1) / 2;
    ctx->n_params = ctx->n_h + ctx->n_pairs * (size_t)q * (size_t)q;
    ctx->lambda_group = lambda_group;
    ctx->zero_apc_pass = zero_apc_pass;

    /* Choose optimal execution strategy for (precision, GPU SM architecture) */
    bool has_dmma = (prop.major == 8 && prop.minor == 0) || (prop.major == 9 && prop.minor == 0);
    if (precision == PLMC_PREC_FP64) {
        ctx->vec_is_f64 = 1;
        /* DMMA FP64 Tensor Cores win on sm_80/90 for M >= 256; sparse wins on consumer/A40/Turing */
        ctx->strategy = (has_dmma && q <= 32) ? STRAT_GEMM_FP64 : (q <= 32 ? STRAT_SPARSE_FP64 : STRAT_GEMM_FP64);
    } else if (precision == PLMC_PREC_FP16) {
        ctx->vec_is_f64 = 0;
        ctx->strategy = STRAT_GEMM_FP16;
    } else if (precision == PLMC_PREC_TF32) {
        ctx->vec_is_f64 = 0;
        ctx->strategy = (prop.major >= 8) ? STRAT_GEMM_TF32 : STRAT_GEMM_SPLIT16;
    } else {
        /* PLMC_PREC_FP32: Exact-X + 2xFP16-split FP32-accum Tensor Cores across sm_75..sm_120 */
        ctx->vec_is_f64 = 0;
        ctx->strategy = STRAT_GEMM_SPLIT16;
    }

    size_t ves = vec_elem_size(ctx);
    size_t M = ctx->M;

    /* Determine s_chunk so per-chunk buffers stay <= 512 MiB */
    size_t bytes_per_seq = 0;
    if (ctx->strategy == STRAT_GEMM_FP64) {
        bytes_per_seq = M * sizeof(double) * 2; /* X + HD */
    } else if (ctx->strategy == STRAT_SPARSE_FP64) {
        bytes_per_seq = M * sizeof(double);     /* D */
    } else if (ctx->strategy == STRAT_GEMM_SPLIT16) {
        bytes_per_seq = M * (sizeof(__half) * 3 + sizeof(float)); /* X + D_hi + D_lo + HD */
    } else if (ctx->strategy == STRAT_GEMM_FP16) {
        bytes_per_seq = M * (sizeof(__half) * 2 + sizeof(float)); /* X + D_hi + HD */
    } else { /* TF32 */
        bytes_per_seq = M * (sizeof(float) * 2); /* X + HD */
    }
    /* Determine s_chunk dynamically from free VRAM (up to 2 GiB so large MSAs pre-build X once) */
    size_t free_vram = 0, total_vram = 0;
    size_t max_chunk_bytes = 512ULL * 1024ULL * 1024ULL;
    if (cudaMemGetInfo(&free_vram, &total_vram) == cudaSuccess) {
        size_t cap = free_vram / 8ULL;
        if (cap > 2048ULL * 1024ULL * 1024ULL) cap = 2048ULL * 1024ULL * 1024ULL;
        if (cap > max_chunk_bytes) max_chunk_bytes = cap;
    }
    int s_chunk = n_seqs;
    if (bytes_per_seq > 0 && (size_t)n_seqs * bytes_per_seq > max_chunk_bytes) {
        s_chunk = (int)(max_chunk_bytes / bytes_per_seq);
        s_chunk = (s_chunk / 256) * 256;
        if (s_chunk < 256) s_chunk = 256;
        if (s_chunk > n_seqs) s_chunk = n_seqs;
    }
    ctx->s_chunk = (s_chunk > 0) ? s_chunk : 1;
    ctx->x_prebuilt = (ctx->s_chunk == n_seqs && ctx->strategy != STRAT_SPARSE_FP64) ? 1 : 0;

    e = cudaStreamCreate(&ctx->stream);
    if (e != cudaSuccess) {
        set_err(err_buf, err_len, cudaGetErrorString(e));
        plmc_cuda_destroy(ctx);
        return nullptr;
    }

    if (ctx->strategy != STRAT_SPARSE_FP64) {
        cublasStatus_t cs = cublasCreate(&ctx->cublas);
        if (cs != CUBLAS_STATUS_SUCCESS) {
            set_err(err_buf, err_len, "cublasCreate failed");
            plmc_cuda_destroy(ctx);
            return nullptr;
        }
        cublasSetStream(ctx->cublas, ctx->stream);
        cublasSetPointerMode(ctx->cublas, CUBLAS_POINTER_MODE_DEVICE);
    }

    const char *prof_env = getenv("PLMC_PROFILE");
    if (prof_env && strcmp(prof_env, "1") == 0) {
        ctx->profile = 1;
        cudaEventCreate(&ctx->ev0);
        cudaEventCreate(&ctx->ev1);
        cudaEventCreate(&ctx->ev2);
        cudaEventCreate(&ctx->ev3);
        cudaEventCreate(&ctx->ev4);
    }

    /* Plan single contiguous device slab */
    size_t off = 0;
    auto reserve = [&](size_t bytes) -> size_t {
        size_t cur = off;
        off += align256(bytes > 0 ? bytes : 16);
        return cur;
    };

    size_t seq_pad_bytes = (size_t)n_sites * (size_t)ctx->N_pad;
    size_t off_seq = reserve(seq_pad_bytes);
    size_t off_weights = reserve((size_t)n_seqs * sizeof(double));
    size_t off_lh = reserve((size_t)n_sites * sizeof(double));
    size_t off_le = reserve((ctx->n_pairs > 0 ? ctx->n_pairs : 1) * sizeof(double));

    size_t x_bytes = 0, w_bytes = 0, wlo_bytes = 0, g_bytes = 0, hd_bytes = 0, dhi_bytes = 0, dlo_bytes = 0;
    if (ctx->strategy == STRAT_GEMM_FP64) {
        x_bytes = (size_t)ctx->s_chunk * M * sizeof(double);
        w_bytes = M * M * sizeof(double);
        g_bytes = M * M * sizeof(double);
        hd_bytes = (size_t)ctx->s_chunk * M * sizeof(double);
    } else if (ctx->strategy == STRAT_SPARSE_FP64) {
        w_bytes = M * M * sizeof(double);
        g_bytes = M * M * sizeof(double);
        hd_bytes = (size_t)ctx->s_chunk * M * sizeof(double);
    } else if (ctx->strategy == STRAT_GEMM_SPLIT16) {
        x_bytes = (size_t)ctx->s_chunk * M * sizeof(__half);
        w_bytes = M * M * sizeof(__half);
        wlo_bytes = M * M * sizeof(__half);
        g_bytes = M * M * sizeof(float);
        hd_bytes = (size_t)ctx->s_chunk * M * sizeof(float);
        dhi_bytes = (size_t)ctx->s_chunk * M * sizeof(__half);
        dlo_bytes = (size_t)ctx->s_chunk * M * sizeof(__half);
    } else if (ctx->strategy == STRAT_GEMM_FP16) {
        x_bytes = (size_t)ctx->s_chunk * M * sizeof(__half);
        w_bytes = M * M * sizeof(__half);
        g_bytes = M * M * sizeof(float);
        hd_bytes = (size_t)ctx->s_chunk * M * sizeof(float);
        dhi_bytes = (size_t)ctx->s_chunk * M * sizeof(__half);
    } else { /* TF32 */
        x_bytes = (size_t)ctx->s_chunk * M * sizeof(float);
        w_bytes = M * M * sizeof(float);
        g_bytes = M * M * sizeof(float);
        hd_bytes = (size_t)ctx->s_chunk * M * sizeof(float);
    }

    size_t off_X = x_bytes ? reserve(x_bytes) : 0;
    size_t off_W = reserve(w_bytes);
    size_t off_W_lo = wlo_bytes ? reserve(wlo_bytes) : 0;
    size_t off_G = reserve(g_bytes);
    size_t off_HD = reserve(hd_bytes);
    size_t off_D_hi = dhi_bytes ? reserve(dhi_bytes) : 0;
    size_t off_D_lo = dlo_bytes ? reserve(dlo_bytes) : 0;
    size_t off_gH = reserve(ctx->n_h * ves);

    size_t off_slots[PLMC_NUM_SLOTS];
    size_t slot_bytes = ctx->n_params * ves;
    for (int i = 0; i < PLMC_NUM_SLOTS; ++i) {
        off_slots[i] = reserve(slot_bytes);
    }

    size_t off_scalars = reserve(8 * sizeof(double));
    size_t off_amax = reserve(2 * sizeof(unsigned int));
    size_t off_scale_w = reserve(5 * sizeof(float));
    size_t off_scale_d = reserve(5 * sizeof(float));
    size_t off_f64_c = reserve(2 * sizeof(double));
    size_t off_f32_c = reserve(2 * sizeof(float));

    e = cudaMalloc(&ctx->d_slab, off);
    if (e != cudaSuccess) {
        char msg[256];
        snprintf(msg, sizeof(msg), "cudaMalloc slab (%zu bytes) failed: %s", off, cudaGetErrorString(e));
        set_err(err_buf, err_len, msg);
        plmc_cuda_destroy(ctx);
        return nullptr;
    }
    ctx->workspace_bytes = off;

    uint8_t *base = ctx->d_slab;
    ctx->d_seq_t = base + off_seq;
    ctx->d_weights = (double *)(base + off_weights);
    ctx->d_lambda_h = (double *)(base + off_lh);
    ctx->d_lambda_e = (double *)(base + off_le);
    ctx->d_X = x_bytes ? (void *)(base + off_X) : nullptr;
    ctx->d_W = (void *)(base + off_W);
    ctx->d_W_lo = wlo_bytes ? (void *)(base + off_W_lo) : nullptr;
    ctx->d_G = (void *)(base + off_G);
    ctx->d_HD = (void *)(base + off_HD);
    ctx->d_D_hi = dhi_bytes ? (void *)(base + off_D_hi) : nullptr;
    ctx->d_D_lo = dlo_bytes ? (void *)(base + off_D_lo) : nullptr;
    ctx->d_gH = (void *)(base + off_gH);
    for (int i = 0; i < PLMC_NUM_SLOTS; ++i) ctx->d_slots[i] = (void *)(base + off_slots[i]);
    ctx->d_scalars = (double *)(base + off_scalars);
    ctx->d_amax_u32 = (unsigned int *)(base + off_amax);
    ctx->d_scale_w = (float *)(base + off_scale_w);
    ctx->d_scale_d = (float *)(base + off_scale_d);
    ctx->d_f64_consts = (double *)(base + off_f64_c);
    ctx->d_f32_consts = (float *)(base + off_f32_c);

    e = cudaHostAlloc(&ctx->h_scalars, 8 * sizeof(double), cudaHostAllocDefault);
    if (e != cudaSuccess) {
        set_err(err_buf, err_len, cudaGetErrorString(e));
        plmc_cuda_destroy(ctx);
        return nullptr;
    }

    std::vector<uint8_t> seq_pad(seq_pad_bytes, (uint8_t)255);
    for (int i = 0; i < n_sites; ++i) {
        memcpy(seq_pad.data() + (size_t)i * (size_t)ctx->N_pad,
               seq_t + (size_t)i * (size_t)n_seqs,
               (size_t)n_seqs);
    }

    double f64_c[2] = {1.0, 0.0};
    float f32_c[2] = {1.0f, 0.0f};
    e = cudaMemcpyAsync(ctx->d_seq_t, seq_pad.data(), seq_pad_bytes, cudaMemcpyHostToDevice, ctx->stream);
    if (e == cudaSuccess)
        e = cudaMemcpyAsync(ctx->d_weights, weights, (size_t)n_seqs * sizeof(double), cudaMemcpyHostToDevice, ctx->stream);
    if (e == cudaSuccess)
        e = cudaMemcpyAsync(ctx->d_lambda_h, lambda_h, (size_t)n_sites * sizeof(double), cudaMemcpyHostToDevice, ctx->stream);
    if (e == cudaSuccess && ctx->n_pairs > 0)
        e = cudaMemcpyAsync(ctx->d_lambda_e, lambda_e, ctx->n_pairs * sizeof(double), cudaMemcpyHostToDevice, ctx->stream);
    if (e == cudaSuccess)
        e = cudaMemcpyAsync(ctx->d_f64_consts, f64_c, sizeof(f64_c), cudaMemcpyHostToDevice, ctx->stream);
    if (e == cudaSuccess)
        e = cudaMemcpyAsync(ctx->d_f32_consts, f32_c, sizeof(f32_c), cudaMemcpyHostToDevice, ctx->stream);

    /* If all N sequences fit in a single chunk, pre-build binary one-hot X ONCE! */
    if (e == cudaSuccess && ctx->x_prebuilt) {
        int nb = grid_for_vec((size_t)n_seqs * (size_t)n_sites, ctx->sm_count);
        e = cudaMemsetAsync(ctx->d_X, 0, x_bytes, ctx->stream);
        if (e == cudaSuccess) {
            if (ctx->strategy == STRAT_GEMM_FP64) {
                build_X_chunk_kernel<double><<<nb, 256, 0, ctx->stream>>>(
                    ctx->d_seq_t, (double *)ctx->d_X, n_sites, ctx->N_pad, 0, n_seqs, q);
            } else if (ctx->strategy == STRAT_GEMM_TF32) {
                build_X_chunk_kernel<float><<<nb, 256, 0, ctx->stream>>>(
                    ctx->d_seq_t, (float *)ctx->d_X, n_sites, ctx->N_pad, 0, n_seqs, q);
            } else {
                build_X_chunk_kernel<__half><<<nb, 256, 0, ctx->stream>>>(
                    ctx->d_seq_t, (__half *)ctx->d_X, n_sites, ctx->N_pad, 0, n_seqs, q);
            }
            e = cudaGetLastError();
        }
    }

    if (e == cudaSuccess) e = cudaStreamSynchronize(ctx->stream);
    if (e != cudaSuccess) {
        set_err(err_buf, err_len, cudaGetErrorString(e));
        plmc_cuda_destroy(ctx);
        return nullptr;
    }
    return ctx;
}

extern "C" void plmc_cuda_destroy(void *handle) {
    if (!handle) return;
    PlmcCudaCtx *ctx = (PlmcCudaCtx *)handle;
    cudaSetDevice(ctx->device_id);
    if (ctx->stream) cudaStreamSynchronize(ctx->stream);
    if (ctx->profile && ctx->prof_evals > 0) {
        double n = (double)ctx->prof_evals;
        fprintf(stderr,
            "CUDA_KERNEL_PROFILE strat=%d evals=%d | unpack=%.3fms fwd=%.3fms bwd=%.3fms sym_reg=%.3fms | sum=%.3fms/eval\n",
            ctx->strategy,
            ctx->prof_evals,
            ctx->prof_unpack_ms / n,
            ctx->prof_fwd_ms / n,
            ctx->prof_bwd_ms / n,
            ctx->prof_sym_ms / n,
            (ctx->prof_unpack_ms + ctx->prof_fwd_ms + ctx->prof_bwd_ms + ctx->prof_sym_ms) / n);
        cudaEventDestroy(ctx->ev0);
        cudaEventDestroy(ctx->ev1);
        cudaEventDestroy(ctx->ev2);
        cudaEventDestroy(ctx->ev3);
        cudaEventDestroy(ctx->ev4);
    }
    if (ctx->cublas) cublasDestroy(ctx->cublas);
    if (ctx->d_slab) cudaFree(ctx->d_slab);
    if (ctx->h_scalars) cudaFreeHost(ctx->h_scalars);
    if (ctx->stream) cudaStreamDestroy(ctx->stream);
    free(ctx);
}

extern "C" const char *plmc_cuda_device_name(const void *handle) {
    return handle ? ((const PlmcCudaCtx *)handle)->device_name : "";
}

extern "C" size_t plmc_cuda_vram_bytes(const void *handle) {
    return handle ? ((const PlmcCudaCtx *)handle)->vram_bytes : 0;
}

extern "C" size_t plmc_cuda_workspace_bytes(const void *handle) {
    return handle ? ((const PlmcCudaCtx *)handle)->workspace_bytes : 0;
}

extern "C" int plmc_cuda_upload_x(void *handle, const double *x_host) {
    PlmcCudaCtx *ctx = (PlmcCudaCtx *)handle;
    CHECK_CUDA_RC(cudaSetDevice(ctx->device_id));
    if (ctx->vec_is_f64) {
        CHECK_CUDA_RC(cudaMemcpyAsync(
            ctx->d_slots[PLMC_SLOT_X], x_host, ctx->n_params * sizeof(double),
            cudaMemcpyHostToDevice, ctx->stream));
        return (int)cudaStreamSynchronize(ctx->stream);
    } else {
        std::vector<float> tmp(ctx->n_params);
        for (size_t i = 0; i < ctx->n_params; ++i) tmp[i] = (float)x_host[i];
        CHECK_CUDA_RC(cudaMemcpyAsync(
            ctx->d_slots[PLMC_SLOT_X], tmp.data(), ctx->n_params * sizeof(float),
            cudaMemcpyHostToDevice, ctx->stream));
        return (int)cudaStreamSynchronize(ctx->stream);
    }
}

extern "C" int plmc_cuda_download_x(void *handle, double *x_host) {
    PlmcCudaCtx *ctx = (PlmcCudaCtx *)handle;
    CHECK_CUDA_RC(cudaSetDevice(ctx->device_id));
    if (ctx->vec_is_f64) {
        CHECK_CUDA_RC(cudaMemcpyAsync(
            x_host, ctx->d_slots[PLMC_SLOT_X], ctx->n_params * sizeof(double),
            cudaMemcpyDeviceToHost, ctx->stream));
        return (int)cudaStreamSynchronize(ctx->stream);
    } else {
        std::vector<float> tmp(ctx->n_params);
        CHECK_CUDA_RC(cudaMemcpyAsync(
            tmp.data(), ctx->d_slots[PLMC_SLOT_X], ctx->n_params * sizeof(float),
            cudaMemcpyDeviceToHost, ctx->stream));
        CHECK_CUDA_RC(cudaStreamSynchronize(ctx->stream));
        for (size_t i = 0; i < ctx->n_params; ++i) x_host[i] = (double)tmp[i];
        return 0;
    }
}

extern "C" int plmc_cuda_update_lambdas(
    void *handle,
    const double *lambda_h,
    const double *lambda_e,
    int zero_apc_pass
) {
    PlmcCudaCtx *ctx = (PlmcCudaCtx *)handle;
    CHECK_CUDA_RC(cudaSetDevice(ctx->device_id));
    ctx->zero_apc_pass = zero_apc_pass;
    CHECK_CUDA_RC(cudaMemcpyAsync(
        ctx->d_lambda_h, lambda_h, (size_t)ctx->L * sizeof(double),
        cudaMemcpyHostToDevice, ctx->stream));
    if (ctx->n_pairs > 0) {
        CHECK_CUDA_RC(cudaMemcpyAsync(
            ctx->d_lambda_e, lambda_e, ctx->n_pairs * sizeof(double),
            cudaMemcpyHostToDevice, ctx->stream));
    }
    return (int)cudaStreamSynchronize(ctx->stream);
}

/* ============================================================================
 * 9. Objective + Gradient Evaluation Dispatch
 * ============================================================================ */

static int eval_gemm_fp64(
    PlmcCudaCtx *ctx, int x_slot, int g_slot, double *out_fx, double *out_neg_log_lk
) {
    const double *d_x = (const double *)ctx->d_slots[x_slot];
    double *d_g = (double *)ctx->d_slots[g_slot];
    double *d_X = (double *)ctx->d_X;
    double *d_W = (double *)ctx->d_W;
    double *d_G = (double *)ctx->d_G;
    double *d_HD = (double *)ctx->d_HD;
    double *d_gH = (double *)ctx->d_gH;
    int L = ctx->L, N = ctx->N, q = ctx->q;
    int M = (int)ctx->M;
    int qq = q * q;

    CHECK_CUDA_RC(cudaMemsetAsync(ctx->d_scalars, 0, 2 * sizeof(double), ctx->stream));
    CHECK_CUDA_RC(cudaMemsetAsync(d_gH, 0, ctx->n_h * sizeof(double), ctx->stream));

    if (ctx->profile) cudaEventRecord(ctx->ev0, ctx->stream);
    int unpack_blocks = (int)ctx->n_pairs + L;
    if (unpack_blocks > ctx->sm_count * 16) unpack_blocks = ctx->sm_count * 16;
    int unpack_threads = (qq < 256) ? ((qq + 31) & ~31) : 256;
    if (unpack_threads < 32) unpack_threads = 32;
    unpack_x_to_W_gemm_kernel<double><<<unpack_blocks, unpack_threads, 0, ctx->stream>>>(d_x, d_W, L, q);
    if (ctx->profile) cudaEventRecord(ctx->ev1, ctx->stream);

    const double *d_one = &ctx->d_f64_consts[0];
    const double *d_zero = &ctx->d_f64_consts[1];

    for (int s_off = 0; s_off < N; s_off += ctx->s_chunk) {
        int s_len = N - s_off;
        if (s_len > ctx->s_chunk) s_len = ctx->s_chunk;
        if (!ctx->x_prebuilt) {
            CHECK_CUDA_RC(cudaMemsetAsync(d_X, 0, (size_t)s_len * ctx->M * sizeof(double), ctx->stream));
            int nb = grid_for_vec((size_t)s_len * (size_t)L, ctx->sm_count);
            build_X_chunk_kernel<double><<<nb, 256, 0, ctx->stream>>>(
                ctx->d_seq_t, d_X, L, ctx->N_pad, s_off, s_len, q);
        }

        /* Forward GEMM: H = X * W (col-major: H^T = W * X^T) */
        CHECK_CUBLAS_RC(cublasDgemm(
            ctx->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
            M, s_len, M,
            d_one, d_W, M, d_X, M, d_zero, d_HD, M));

        /* Softmax + loss + dH + D (in-place on d_HD) */
        if (q <= 32) {
            int gy = (s_len + 8 * 16 - 1) / (8 * 16);
            if (gy < 1) gy = 1;
            if (gy > 32) gy = 32;
            softmax_gemm_q32_kernel<double><<<dim3(L, gy), 256, 0, ctx->stream>>>(
                ctx->d_seq_t, ctx->d_weights, d_x, d_HD, d_gH, &ctx->d_scalars[0],
                nullptr, L, ctx->N_pad, s_off, s_len, q, ctx->gap_reduce);
        } else {
            softmax_gemm_generic_kernel<double><<<dim3(L, s_len), 256, 0, ctx->stream>>>(
                ctx->d_seq_t, ctx->d_weights, d_x, d_HD, d_gH, &ctx->d_scalars[0],
                nullptr, L, ctx->N_pad, s_off, s_len, q, ctx->gap_reduce);
        }
        if (ctx->profile && s_off == 0) cudaEventRecord(ctx->ev2, ctx->stream);

        /* Backward GEMM: G += X^T * D (col-major: G^T += D^T * X) */
        const double *beta_ptr = (s_off == 0) ? d_zero : d_one;
        CHECK_CUBLAS_RC(cublasDgemm(
            ctx->cublas, CUBLAS_OP_N, CUBLAS_OP_T,
            M, M, s_len,
            d_one, d_HD, M, d_X, M, beta_ptr, d_G, M));
        if (ctx->profile) cudaEventRecord(ctx->ev3, ctx->stream);
    }

    int fh_blocks = grid_for_vec(ctx->n_h, ctx->sm_count);
    fields_reg_kernel<double><<<fh_blocks, 256, 0, ctx->stream>>>(
        d_x, d_gH, ctx->d_lambda_h, d_g, &ctx->d_scalars[1], L, q, ctx->zero_apc_pass);
    if (ctx->n_pairs > 0) {
        int pblocks = (int)ctx->n_pairs;
        if (pblocks > ctx->sm_count * 8) pblocks = ctx->sm_count * 8;
        int pthreads = (qq < 256) ? ((qq + 31) & ~31) : 256;
        if (pthreads < 32) pthreads = 32;
        pairs_sym_reg_gemm_kernel<double><<<pblocks, pthreads, 0, ctx->stream>>>(
            d_x, d_G, ctx->d_lambda_e, ctx->lambda_group, d_g, &ctx->d_scalars[1], L, q);
    }
    if (ctx->profile) cudaEventRecord(ctx->ev4, ctx->stream);

    CHECK_CUDA_RC(cudaMemcpyAsync(ctx->h_scalars, ctx->d_scalars, 2 * sizeof(double), cudaMemcpyDeviceToHost, ctx->stream));
    CHECK_CUDA_RC(cudaStreamSynchronize(ctx->stream));

    if (ctx->profile) {
        float t01 = 0, t12 = 0, t23 = 0, t34 = 0;
        cudaEventElapsedTime(&t01, ctx->ev0, ctx->ev1);
        cudaEventElapsedTime(&t12, ctx->ev1, ctx->ev2);
        cudaEventElapsedTime(&t23, ctx->ev2, ctx->ev3);
        cudaEventElapsedTime(&t34, ctx->ev3, ctx->ev4);
        ctx->prof_evals++;
        ctx->prof_unpack_ms += t01;
        ctx->prof_fwd_ms += t12;
        ctx->prof_bwd_ms += t23;
        ctx->prof_sym_ms += t34;
    }

    if (out_neg_log_lk) *out_neg_log_lk = ctx->h_scalars[0];
    if (out_fx) *out_fx = ctx->h_scalars[0] + ctx->h_scalars[1];
    return 0;
}

static int eval_gemm_f16_or_split(
    PlmcCudaCtx *ctx, int x_slot, int g_slot, double *out_fx, double *out_neg_log_lk
) {
    const float *d_x = (const float *)ctx->d_slots[x_slot];
    float *d_g = (float *)ctx->d_slots[g_slot];
    __half *d_X = (__half *)ctx->d_X;
    __half *d_W_hi = (__half *)ctx->d_W;
    __half *d_W_lo = (__half *)ctx->d_W_lo; /* nullptr in 1xFP16 mode */
    float *d_G = (float *)ctx->d_G;
    float *d_HD = (float *)ctx->d_HD;
    __half *d_D_hi = (__half *)ctx->d_D_hi;
    __half *d_D_lo = (__half *)ctx->d_D_lo; /* nullptr in 1xFP16 mode */
    float *d_gH = (float *)ctx->d_gH;
    int L = ctx->L, N = ctx->N, q = ctx->q;
    int M = (int)ctx->M;
    int qq = q * q;
    bool split = (ctx->strategy == STRAT_GEMM_SPLIT16);

    CHECK_CUDA_RC(cudaMemsetAsync(ctx->d_scalars, 0, 2 * sizeof(double), ctx->stream));
    CHECK_CUDA_RC(cudaMemsetAsync(d_gH, 0, ctx->n_h * sizeof(float), ctx->stream));
    CHECK_CUDA_RC(cudaMemsetAsync(&ctx->d_amax_u32[0], 0, sizeof(unsigned int), ctx->stream));

    if (ctx->profile) cudaEventRecord(ctx->ev0, ctx->stream);

    /* 1. Compute amax(|xEij|) -> d_scale_w -> unpack W_hi (+ W_lo) */
    size_t n_e = ctx->n_params - ctx->n_h;
    if (n_e > 0) {
        int nb = grid_for_vec(n_e, ctx->sm_count);
        amax_f32_kernel<<<nb, 256, 0, ctx->stream>>>(d_x + ctx->n_h, n_e, &ctx->d_amax_u32[0]);
    }
    finalize_scale_kernel<<<1, 1, 0, ctx->stream>>>(&ctx->d_amax_u32[0], ctx->d_scale_w);

    int unpack_blocks = (int)ctx->n_pairs + L;
    if (unpack_blocks > ctx->sm_count * 16) unpack_blocks = ctx->sm_count * 16;
    int unpack_threads = (qq < 256) ? ((qq + 31) & ~31) : 256;
    if (unpack_threads < 32) unpack_threads = 32;
    unpack_x_to_W_split16_kernel<<<unpack_blocks, unpack_threads, 0, ctx->stream>>>(
        d_x, ctx->d_scale_w, d_W_hi, d_W_lo, L, q);
    if (ctx->profile) cudaEventRecord(ctx->ev1, ctx->stream);

    const float *w_alpha_hi = &ctx->d_scale_w[1];
    const float *w_alpha_lo = &ctx->d_scale_w[2];
    const float *f_zero = &ctx->d_f32_consts[1];
    const float *f_one = &ctx->d_f32_consts[0];

    for (int s_off = 0; s_off < N; s_off += ctx->s_chunk) {
        int s_len = N - s_off;
        if (s_len > ctx->s_chunk) s_len = ctx->s_chunk;
        if (!ctx->x_prebuilt) {
            CHECK_CUDA_RC(cudaMemsetAsync(d_X, 0, (size_t)s_len * ctx->M * sizeof(__half), ctx->stream));
            int nb = grid_for_vec((size_t)s_len * (size_t)L, ctx->sm_count);
            build_X_chunk_kernel<__half><<<nb, 256, 0, ctx->stream>>>(
                ctx->d_seq_t, d_X, L, ctx->N_pad, s_off, s_len, q);
        }

        /* Forward GEMM: H = alpha_hi*(X*W_hi) + alpha_lo*(X*W_lo) (FP16 TC -> FP32 accum) */
        CHECK_CUBLAS_RC(cublasGemmEx(
            ctx->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
            M, s_len, M,
            w_alpha_hi,
            d_W_hi, CUDA_R_16F, M,
            d_X, CUDA_R_16F, M,
            f_zero,
            d_HD, CUDA_R_32F, M,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        if (split) {
            CHECK_CUBLAS_RC(cublasGemmEx(
                ctx->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                M, s_len, M,
                w_alpha_lo,
                d_W_lo, CUDA_R_16F, M,
                d_X, CUDA_R_16F, M,
                f_one,
                d_HD, CUDA_R_32F, M,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        }

        /* Softmax + loss + dH + D (in-place on d_HD) + amax(|D|) */
        CHECK_CUDA_RC(cudaMemsetAsync(&ctx->d_amax_u32[1], 0, sizeof(unsigned int), ctx->stream));
        if (q <= 32) {
            int gy = (s_len + 8 * 16 - 1) / (8 * 16);
            if (gy < 1) gy = 1;
            if (gy > 32) gy = 32;
            softmax_gemm_q32_kernel<float><<<dim3(L, gy), 256, 0, ctx->stream>>>(
                ctx->d_seq_t, ctx->d_weights, d_x, d_HD, d_gH, &ctx->d_scalars[0],
                &ctx->d_amax_u32[1], L, ctx->N_pad, s_off, s_len, q, ctx->gap_reduce);
        } else {
            softmax_gemm_generic_kernel<float><<<dim3(L, s_len), 256, 0, ctx->stream>>>(
                ctx->d_seq_t, ctx->d_weights, d_x, d_HD, d_gH, &ctx->d_scalars[0],
                &ctx->d_amax_u32[1], L, ctx->N_pad, s_off, s_len, q, ctx->gap_reduce);
        }
        if (ctx->profile && s_off == 0) cudaEventRecord(ctx->ev2, ctx->stream);

        /* Split D -> D_hi (+ D_lo) using device amax_D */
        finalize_scale_kernel<<<1, 1, 0, ctx->stream>>>(&ctx->d_amax_u32[1], ctx->d_scale_d);
        size_t d_elems = (size_t)s_len * ctx->M;
        int nb_d = grid_for_vec(d_elems, ctx->sm_count);
        split_D_f16_kernel<<<nb_d, 256, 0, ctx->stream>>>(
            d_HD, ctx->d_scale_d, d_D_hi, d_D_lo, d_elems);

        const float *d_alpha_hi = &ctx->d_scale_d[1];
        const float *d_alpha_lo = &ctx->d_scale_d[2];
        const float *beta_first = (s_off == 0) ? f_zero : f_one;

        /* Backward GEMM: G += alpha_d_hi*(X^T*D_hi) + alpha_d_lo*(X^T*D_lo) */
        CHECK_CUBLAS_RC(cublasGemmEx(
            ctx->cublas, CUBLAS_OP_N, CUBLAS_OP_T,
            M, M, s_len,
            d_alpha_hi,
            d_D_hi, CUDA_R_16F, M,
            d_X, CUDA_R_16F, M,
            beta_first,
            d_G, CUDA_R_32F, M,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        if (split) {
            CHECK_CUBLAS_RC(cublasGemmEx(
                ctx->cublas, CUBLAS_OP_N, CUBLAS_OP_T,
                M, M, s_len,
                d_alpha_lo,
                d_D_lo, CUDA_R_16F, M,
                d_X, CUDA_R_16F, M,
                f_one,
                d_G, CUDA_R_32F, M,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        }
        if (ctx->profile) cudaEventRecord(ctx->ev3, ctx->stream);
    }

    int fh_blocks = grid_for_vec(ctx->n_h, ctx->sm_count);
    fields_reg_kernel<float><<<fh_blocks, 256, 0, ctx->stream>>>(
        d_x, d_gH, ctx->d_lambda_h, d_g, &ctx->d_scalars[1], L, q, ctx->zero_apc_pass);
    if (ctx->n_pairs > 0) {
        int pblocks = (int)ctx->n_pairs;
        if (pblocks > ctx->sm_count * 8) pblocks = ctx->sm_count * 8;
        int pthreads = (qq < 256) ? ((qq + 31) & ~31) : 256;
        if (pthreads < 32) pthreads = 32;
        pairs_sym_reg_gemm_kernel<float><<<pblocks, pthreads, 0, ctx->stream>>>(
            d_x, d_G, ctx->d_lambda_e, ctx->lambda_group, d_g, &ctx->d_scalars[1], L, q);
    }
    if (ctx->profile) cudaEventRecord(ctx->ev4, ctx->stream);

    CHECK_CUDA_RC(cudaMemcpyAsync(ctx->h_scalars, ctx->d_scalars, 2 * sizeof(double), cudaMemcpyDeviceToHost, ctx->stream));
    CHECK_CUDA_RC(cudaStreamSynchronize(ctx->stream));

    if (ctx->profile) {
        float t01 = 0, t12 = 0, t23 = 0, t34 = 0;
        cudaEventElapsedTime(&t01, ctx->ev0, ctx->ev1);
        cudaEventElapsedTime(&t12, ctx->ev1, ctx->ev2);
        cudaEventElapsedTime(&t23, ctx->ev2, ctx->ev3);
        cudaEventElapsedTime(&t34, ctx->ev3, ctx->ev4);
        ctx->prof_evals++;
        ctx->prof_unpack_ms += t01;
        ctx->prof_fwd_ms += t12;
        ctx->prof_bwd_ms += t23;
        ctx->prof_sym_ms += t34;
    }

    if (out_neg_log_lk) *out_neg_log_lk = ctx->h_scalars[0];
    if (out_fx) *out_fx = ctx->h_scalars[0] + ctx->h_scalars[1];
    return 0;
}

static int eval_gemm_tf32(
    PlmcCudaCtx *ctx, int x_slot, int g_slot, double *out_fx, double *out_neg_log_lk
) {
    const float *d_x = (const float *)ctx->d_slots[x_slot];
    float *d_g = (float *)ctx->d_slots[g_slot];
    float *d_X = (float *)ctx->d_X;
    float *d_W = (float *)ctx->d_W;
    float *d_G = (float *)ctx->d_G;
    float *d_HD = (float *)ctx->d_HD;
    float *d_gH = (float *)ctx->d_gH;
    int L = ctx->L, N = ctx->N, q = ctx->q;
    int M = (int)ctx->M;
    int qq = q * q;

    CHECK_CUDA_RC(cudaMemsetAsync(ctx->d_scalars, 0, 2 * sizeof(double), ctx->stream));
    CHECK_CUDA_RC(cudaMemsetAsync(d_gH, 0, ctx->n_h * sizeof(float), ctx->stream));

    if (ctx->profile) cudaEventRecord(ctx->ev0, ctx->stream);
    int unpack_blocks = (int)ctx->n_pairs + L;
    if (unpack_blocks > ctx->sm_count * 16) unpack_blocks = ctx->sm_count * 16;
    int unpack_threads = (qq < 256) ? ((qq + 31) & ~31) : 256;
    if (unpack_threads < 32) unpack_threads = 32;
    unpack_x_to_W_gemm_kernel<float><<<unpack_blocks, unpack_threads, 0, ctx->stream>>>(d_x, d_W, L, q);
    if (ctx->profile) cudaEventRecord(ctx->ev1, ctx->stream);

    const float *f_one = &ctx->d_f32_consts[0];
    const float *f_zero = &ctx->d_f32_consts[1];

    for (int s_off = 0; s_off < N; s_off += ctx->s_chunk) {
        int s_len = N - s_off;
        if (s_len > ctx->s_chunk) s_len = ctx->s_chunk;
        if (!ctx->x_prebuilt) {
            CHECK_CUDA_RC(cudaMemsetAsync(d_X, 0, (size_t)s_len * ctx->M * sizeof(float), ctx->stream));
            int nb = grid_for_vec((size_t)s_len * (size_t)L, ctx->sm_count);
            build_X_chunk_kernel<float><<<nb, 256, 0, ctx->stream>>>(
                ctx->d_seq_t, d_X, L, ctx->N_pad, s_off, s_len, q);
        }

        CHECK_CUBLAS_RC(cublasGemmEx(
            ctx->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
            M, s_len, M,
            f_one, d_W, CUDA_R_32F, M, d_X, CUDA_R_32F, M,
            f_zero, d_HD, CUDA_R_32F, M,
            CUBLAS_COMPUTE_32F_FAST_TF32, CUBLAS_GEMM_DEFAULT_TENSOR_OP));

        if (q <= 32) {
            int gy = (s_len + 8 * 16 - 1) / (8 * 16);
            if (gy < 1) gy = 1;
            if (gy > 32) gy = 32;
            softmax_gemm_q32_kernel<float><<<dim3(L, gy), 256, 0, ctx->stream>>>(
                ctx->d_seq_t, ctx->d_weights, d_x, d_HD, d_gH, &ctx->d_scalars[0],
                nullptr, L, ctx->N_pad, s_off, s_len, q, ctx->gap_reduce);
        } else {
            softmax_gemm_generic_kernel<float><<<dim3(L, s_len), 256, 0, ctx->stream>>>(
                ctx->d_seq_t, ctx->d_weights, d_x, d_HD, d_gH, &ctx->d_scalars[0],
                nullptr, L, ctx->N_pad, s_off, s_len, q, ctx->gap_reduce);
        }
        if (ctx->profile && s_off == 0) cudaEventRecord(ctx->ev2, ctx->stream);

        const float *beta_ptr = (s_off == 0) ? f_zero : f_one;
        CHECK_CUBLAS_RC(cublasGemmEx(
            ctx->cublas, CUBLAS_OP_N, CUBLAS_OP_T,
            M, M, s_len,
            f_one, d_HD, CUDA_R_32F, M, d_X, CUDA_R_32F, M,
            beta_ptr, d_G, CUDA_R_32F, M,
            CUBLAS_COMPUTE_32F_FAST_TF32, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        if (ctx->profile) cudaEventRecord(ctx->ev3, ctx->stream);
    }

    int fh_blocks = grid_for_vec(ctx->n_h, ctx->sm_count);
    fields_reg_kernel<float><<<fh_blocks, 256, 0, ctx->stream>>>(
        d_x, d_gH, ctx->d_lambda_h, d_g, &ctx->d_scalars[1], L, q, ctx->zero_apc_pass);
    if (ctx->n_pairs > 0) {
        int pblocks = (int)ctx->n_pairs;
        if (pblocks > ctx->sm_count * 8) pblocks = ctx->sm_count * 8;
        int pthreads = (qq < 256) ? ((qq + 31) & ~31) : 256;
        if (pthreads < 32) pthreads = 32;
        pairs_sym_reg_gemm_kernel<float><<<pblocks, pthreads, 0, ctx->stream>>>(
            d_x, d_G, ctx->d_lambda_e, ctx->lambda_group, d_g, &ctx->d_scalars[1], L, q);
    }
    if (ctx->profile) cudaEventRecord(ctx->ev4, ctx->stream);

    CHECK_CUDA_RC(cudaMemcpyAsync(ctx->h_scalars, ctx->d_scalars, 2 * sizeof(double), cudaMemcpyDeviceToHost, ctx->stream));
    CHECK_CUDA_RC(cudaStreamSynchronize(ctx->stream));

    if (ctx->profile) {
        float t01 = 0, t12 = 0, t23 = 0, t34 = 0;
        cudaEventElapsedTime(&t01, ctx->ev0, ctx->ev1);
        cudaEventElapsedTime(&t12, ctx->ev1, ctx->ev2);
        cudaEventElapsedTime(&t23, ctx->ev2, ctx->ev3);
        cudaEventElapsedTime(&t34, ctx->ev3, ctx->ev4);
        ctx->prof_evals++;
        ctx->prof_unpack_ms += t01;
        ctx->prof_fwd_ms += t12;
        ctx->prof_bwd_ms += t23;
        ctx->prof_sym_ms += t34;
    }

    if (out_neg_log_lk) *out_neg_log_lk = ctx->h_scalars[0];
    if (out_fx) *out_fx = ctx->h_scalars[0] + ctx->h_scalars[1];
    return 0;
}

static int eval_sparse_fp64(
    PlmcCudaCtx *ctx, int x_slot, int g_slot, double *out_fx, double *out_neg_log_lk
) {
    const double *d_x = (const double *)ctx->d_slots[x_slot];
    double *d_g = (double *)ctx->d_slots[g_slot];
    double *d_W = (double *)ctx->d_W;
    double *d_G = (double *)ctx->d_G;
    double *d_D = (double *)ctx->d_HD;
    double *d_gH = (double *)ctx->d_gH;
    int L = ctx->L, N = ctx->N, q = ctx->q;
    int qq = q * q;

    CHECK_CUDA_RC(cudaMemsetAsync(ctx->d_scalars, 0, 2 * sizeof(double), ctx->stream));
    CHECK_CUDA_RC(cudaMemsetAsync(d_gH, 0, ctx->n_h * sizeof(double), ctx->stream));

    if (ctx->profile) cudaEventRecord(ctx->ev0, ctx->stream);
    int unpack_blocks = (int)ctx->n_pairs + L;
    if (unpack_blocks > ctx->sm_count * 16) unpack_blocks = ctx->sm_count * 16;
    int unpack_threads = (qq < 256) ? ((qq + 31) & ~31) : 256;
    if (unpack_threads < 32) unpack_threads = 32;
    unpack_x_to_W_sparse_kernel<double><<<unpack_blocks, unpack_threads, 0, ctx->stream>>>(d_x, d_W, L, q);
    if (ctx->profile) cudaEventRecord(ctx->ev1, ctx->stream);

    const int FWD_R = 16;
    const int BWD_SBUF = 32;
    int fwd_s_blk = 8 * FWD_R;
    size_t smem_budget = 36864;
    int fwd_j_tile = (int)(smem_budget / ((size_t)qq * sizeof(double) + (size_t)fwd_s_blk));
    if (fwd_j_tile < 1) fwd_j_tile = 1;
    if (fwd_j_tile > 16) fwd_j_tile = 16;
    if (fwd_j_tile > L) fwd_j_tile = L;

    size_t bwd_fixed = (size_t)BWD_SBUF * (size_t)q * sizeof(double);
    int bwd_j_tile = (int)((smem_budget - bwd_fixed) / ((size_t)qq * sizeof(double) + (size_t)BWD_SBUF));
    if (bwd_j_tile < 1) bwd_j_tile = 1;
    if (bwd_j_tile > 8) bwd_j_tile = 8;
    if (bwd_j_tile > L) bwd_j_tile = L;

    int j_blocks = (L + bwd_j_tile - 1) / bwd_j_tile;
    int base_bwd_blocks = L * j_blocks;
    int s_splits = 1;
    if (base_bwd_blocks < ctx->sm_count * 2 && ctx->s_chunk >= 1024) {
        s_splits = (ctx->sm_count * 2 + base_bwd_blocks - 1) / base_bwd_blocks;
        int max_splits = ctx->s_chunk / 256;
        if (max_splits < 1) max_splits = 1;
        if (s_splits > max_splits) s_splits = max_splits;
        if (s_splits > 8) s_splits = 8;
    }
    if (ctx->s_chunk < N || s_splits > 1) {
        CHECK_CUDA_RC(cudaMemsetAsync(d_G, 0, ctx->M * ctx->M * sizeof(double), ctx->stream));
    }

    for (int s_off = 0; s_off < N; s_off += ctx->s_chunk) {
        int s_len = N - s_off;
        if (s_len > ctx->s_chunk) s_len = ctx->s_chunk;
        dim3 fgrid(L, (s_len + fwd_s_blk - 1) / fwd_s_blk);
        size_t fwd_smem = (size_t)fwd_j_tile * (size_t)qq * sizeof(double) + (size_t)fwd_j_tile * (size_t)fwd_s_blk;
        forward_plm_q32_kernel<double, FWD_R><<<fgrid, 256, fwd_smem, ctx->stream>>>(
            ctx->d_seq_t, ctx->d_weights, d_x, d_W, d_D, d_gH, &ctx->d_scalars[0],
            L, N, ctx->N_pad, s_off, s_len, q, ctx->gap_reduce, fwd_j_tile);
        if (ctx->profile && s_off == 0) cudaEventRecord(ctx->ev2, ctx->stream);

        dim3 bgrid(L, j_blocks, s_splits);
        size_t bwd_smem = (size_t)bwd_j_tile * (size_t)qq * sizeof(double)
                        + (size_t)BWD_SBUF * (size_t)q * sizeof(double)
                        + (size_t)bwd_j_tile * (size_t)BWD_SBUF;
        backward_plm_q32_kernel<double, BWD_SBUF><<<bgrid, bwd_j_tile * 32, bwd_smem, ctx->stream>>>(
            ctx->d_seq_t, d_D, d_G, L, ctx->N_pad, s_off, s_len, q, bwd_j_tile, s_splits,
            (s_splits > 1 || s_off > 0) ? 1 : 0);
        if (ctx->profile) cudaEventRecord(ctx->ev3, ctx->stream);
    }

    int fh_blocks = grid_for_vec(ctx->n_h, ctx->sm_count);
    fields_reg_kernel<double><<<fh_blocks, 256, 0, ctx->stream>>>(
        d_x, d_gH, ctx->d_lambda_h, d_g, &ctx->d_scalars[1], L, q, ctx->zero_apc_pass);
    if (ctx->n_pairs > 0) {
        int pblocks = (int)ctx->n_pairs;
        if (pblocks > ctx->sm_count * 8) pblocks = ctx->sm_count * 8;
        int pthreads = (qq < 256) ? ((qq + 31) & ~31) : 256;
        if (pthreads < 32) pthreads = 32;
        pairs_sym_reg_sparse_kernel<double><<<pblocks, pthreads, 0, ctx->stream>>>(
            d_x, d_G, ctx->d_lambda_e, ctx->lambda_group, d_g, &ctx->d_scalars[1], L, q);
    }
    if (ctx->profile) cudaEventRecord(ctx->ev4, ctx->stream);

    CHECK_CUDA_RC(cudaMemcpyAsync(ctx->h_scalars, ctx->d_scalars, 2 * sizeof(double), cudaMemcpyDeviceToHost, ctx->stream));
    CHECK_CUDA_RC(cudaStreamSynchronize(ctx->stream));

    if (ctx->profile) {
        float t01 = 0, t12 = 0, t23 = 0, t34 = 0;
        cudaEventElapsedTime(&t01, ctx->ev0, ctx->ev1);
        cudaEventElapsedTime(&t12, ctx->ev1, ctx->ev2);
        cudaEventElapsedTime(&t23, ctx->ev2, ctx->ev3);
        cudaEventElapsedTime(&t34, ctx->ev3, ctx->ev4);
        ctx->prof_evals++;
        ctx->prof_unpack_ms += t01;
        ctx->prof_fwd_ms += t12;
        ctx->prof_bwd_ms += t23;
        ctx->prof_sym_ms += t34;
    }

    if (out_neg_log_lk) *out_neg_log_lk = ctx->h_scalars[0];
    if (out_fx) *out_fx = ctx->h_scalars[0] + ctx->h_scalars[1];
    return 0;
}

extern "C" int plmc_cuda_eval_obj_grad(
    void *handle,
    int x_slot,
    int g_slot,
    double *out_fx,
    double *out_neg_log_lk
) {
    PlmcCudaCtx *ctx = (PlmcCudaCtx *)handle;
    CHECK_CUDA_RC(cudaSetDevice(ctx->device_id));
    switch (ctx->strategy) {
        case STRAT_GEMM_FP64:
            return eval_gemm_fp64(ctx, x_slot, g_slot, out_fx, out_neg_log_lk);
        case STRAT_SPARSE_FP64:
            return eval_sparse_fp64(ctx, x_slot, g_slot, out_fx, out_neg_log_lk);
        case STRAT_GEMM_TF32:
            return eval_gemm_tf32(ctx, x_slot, g_slot, out_fx, out_neg_log_lk);
        case STRAT_GEMM_SPLIT16:
        case STRAT_GEMM_FP16:
        default:
            return eval_gemm_f16_or_split(ctx, x_slot, g_slot, out_fx, out_neg_log_lk);
    }
}

/* ============================================================================
 * 10. GPU L-BFGS Vector API
 * ============================================================================ */

extern "C" int plmc_cuda_vec_copy(void *handle, int dst_slot, int src_slot) {
    PlmcCudaCtx *ctx = (PlmcCudaCtx *)handle;
    CHECK_CUDA_RC(cudaSetDevice(ctx->device_id));
    return (int)cudaMemcpyAsync(
        ctx->d_slots[dst_slot], ctx->d_slots[src_slot],
        ctx->n_params * vec_elem_size(ctx), cudaMemcpyDeviceToDevice, ctx->stream);
}

extern "C" int plmc_cuda_vec_ncopy(void *handle, int dst_slot, int src_slot) {
    PlmcCudaCtx *ctx = (PlmcCudaCtx *)handle;
    CHECK_CUDA_RC(cudaSetDevice(ctx->device_id));
    int nb = grid_for_vec(ctx->n_params, ctx->sm_count);
    if (ctx->vec_is_f64) {
        vec_ncopy_kernel<double><<<nb, 256, 0, ctx->stream>>>(
            (double *)ctx->d_slots[dst_slot], (const double *)ctx->d_slots[src_slot], ctx->n_params);
    } else {
        vec_ncopy_kernel<float><<<nb, 256, 0, ctx->stream>>>(
            (float *)ctx->d_slots[dst_slot], (const float *)ctx->d_slots[src_slot], ctx->n_params);
    }
    return (int)cudaGetLastError();
}

extern "C" int plmc_cuda_vec_scale(void *handle, int slot, double alpha) {
    PlmcCudaCtx *ctx = (PlmcCudaCtx *)handle;
    CHECK_CUDA_RC(cudaSetDevice(ctx->device_id));
    int nb = grid_for_vec(ctx->n_params, ctx->sm_count);
    if (ctx->vec_is_f64) {
        vec_scale_kernel<double><<<nb, 256, 0, ctx->stream>>>(
            (double *)ctx->d_slots[slot], alpha, ctx->n_params);
    } else {
        vec_scale_kernel<float><<<nb, 256, 0, ctx->stream>>>(
            (float *)ctx->d_slots[slot], alpha, ctx->n_params);
    }
    return (int)cudaGetLastError();
}

extern "C" int plmc_cuda_vec_axpy(void *handle, int y_slot, int x_slot, double alpha) {
    PlmcCudaCtx *ctx = (PlmcCudaCtx *)handle;
    CHECK_CUDA_RC(cudaSetDevice(ctx->device_id));
    int nb = grid_for_vec(ctx->n_params, ctx->sm_count);
    if (ctx->vec_is_f64) {
        vec_axpy_kernel<double><<<nb, 256, 0, ctx->stream>>>(
            (double *)ctx->d_slots[y_slot], (const double *)ctx->d_slots[x_slot], alpha, ctx->n_params);
    } else {
        vec_axpy_kernel<float><<<nb, 256, 0, ctx->stream>>>(
            (float *)ctx->d_slots[y_slot], (const float *)ctx->d_slots[x_slot], alpha, ctx->n_params);
    }
    return (int)cudaGetLastError();
}

extern "C" int plmc_cuda_vec_copy_axpy(void *handle, int dst_slot, int xp_slot, int d_slot, double step) {
    PlmcCudaCtx *ctx = (PlmcCudaCtx *)handle;
    CHECK_CUDA_RC(cudaSetDevice(ctx->device_id));
    int nb = grid_for_vec(ctx->n_params, ctx->sm_count);
    if (ctx->vec_is_f64) {
        vec_copy_axpy_kernel<double><<<nb, 256, 0, ctx->stream>>>(
            (double *)ctx->d_slots[dst_slot], (const double *)ctx->d_slots[xp_slot],
            (const double *)ctx->d_slots[d_slot], step, ctx->n_params);
    } else {
        vec_copy_axpy_kernel<float><<<nb, 256, 0, ctx->stream>>>(
            (float *)ctx->d_slots[dst_slot], (const float *)ctx->d_slots[xp_slot],
            (const float *)ctx->d_slots[d_slot], step, ctx->n_params);
    }
    return (int)cudaGetLastError();
}

extern "C" int plmc_cuda_vec_dot(void *handle, int a_slot, int b_slot, double *out_dot) {
    PlmcCudaCtx *ctx = (PlmcCudaCtx *)handle;
    CHECK_CUDA_RC(cudaSetDevice(ctx->device_id));
    CHECK_CUDA_RC(cudaMemsetAsync(ctx->d_scalars, 0, sizeof(double), ctx->stream));
    int nb = grid_for_vec(ctx->n_params, ctx->sm_count);
    if (ctx->vec_is_f64) {
        vec_dot_kernel<double><<<nb, 256, 0, ctx->stream>>>(
            (const double *)ctx->d_slots[a_slot], (const double *)ctx->d_slots[b_slot],
            ctx->d_scalars, ctx->n_params);
    } else {
        vec_dot_kernel<float><<<nb, 256, 0, ctx->stream>>>(
            (const float *)ctx->d_slots[a_slot], (const float *)ctx->d_slots[b_slot],
            ctx->d_scalars, ctx->n_params);
    }
    CHECK_CUDA_RC(cudaMemcpyAsync(ctx->h_scalars, ctx->d_scalars, sizeof(double), cudaMemcpyDeviceToHost, ctx->stream));
    CHECK_CUDA_RC(cudaStreamSynchronize(ctx->stream));
    *out_dot = ctx->h_scalars[0];
    return 0;
}

extern "C" int plmc_cuda_vec_diff_dots(
    void *handle,
    int s_slot, int x_slot, int xp_slot,
    int y_slot, int g_slot, int gp_slot,
    double *out_ys, double *out_yy
) {
    PlmcCudaCtx *ctx = (PlmcCudaCtx *)handle;
    CHECK_CUDA_RC(cudaSetDevice(ctx->device_id));
    CHECK_CUDA_RC(cudaMemsetAsync(ctx->d_scalars, 0, 2 * sizeof(double), ctx->stream));
    int nb = grid_for_vec(ctx->n_params, ctx->sm_count);
    if (ctx->vec_is_f64) {
        vec_diff_dots_kernel<double><<<nb, 256, 0, ctx->stream>>>(
            (double *)ctx->d_slots[s_slot], (const double *)ctx->d_slots[x_slot], (const double *)ctx->d_slots[xp_slot],
            (double *)ctx->d_slots[y_slot], (const double *)ctx->d_slots[g_slot], (const double *)ctx->d_slots[gp_slot],
            ctx->d_scalars, ctx->n_params);
    } else {
        vec_diff_dots_kernel<float><<<nb, 256, 0, ctx->stream>>>(
            (float *)ctx->d_slots[s_slot], (const float *)ctx->d_slots[x_slot], (const float *)ctx->d_slots[xp_slot],
            (float *)ctx->d_slots[y_slot], (const float *)ctx->d_slots[g_slot], (const float *)ctx->d_slots[gp_slot],
            ctx->d_scalars, ctx->n_params);
    }
    CHECK_CUDA_RC(cudaMemcpyAsync(ctx->h_scalars, ctx->d_scalars, 2 * sizeof(double), cudaMemcpyDeviceToHost, ctx->stream));
    CHECK_CUDA_RC(cudaStreamSynchronize(ctx->stream));
    *out_ys = ctx->h_scalars[0];
    *out_yy = ctx->h_scalars[1];
    return 0;
}

extern "C" int plmc_cuda_h_e_norms(
    void *handle,
    int x_slot, int g_slot,
    double *out_h_norm, double *out_e_norm,
    double *out_x_norm, double *out_g_norm
) {
    PlmcCudaCtx *ctx = (PlmcCudaCtx *)handle;
    CHECK_CUDA_RC(cudaSetDevice(ctx->device_id));
    CHECK_CUDA_RC(cudaMemsetAsync(ctx->d_scalars, 0, 3 * sizeof(double), ctx->stream));
    int nb = grid_for_vec(ctx->n_params, ctx->sm_count);
    if (ctx->vec_is_f64) {
        h_e_norms_kernel<double><<<nb, 256, 0, ctx->stream>>>(
            (const double *)ctx->d_slots[x_slot], (const double *)ctx->d_slots[g_slot],
            ctx->n_h, ctx->n_params, ctx->d_scalars);
    } else {
        h_e_norms_kernel<float><<<nb, 256, 0, ctx->stream>>>(
            (const float *)ctx->d_slots[x_slot], (const float *)ctx->d_slots[g_slot],
            ctx->n_h, ctx->n_params, ctx->d_scalars);
    }
    CHECK_CUDA_RC(cudaMemcpyAsync(ctx->h_scalars, ctx->d_scalars, 3 * sizeof(double), cudaMemcpyDeviceToHost, ctx->stream));
    CHECK_CUDA_RC(cudaStreamSynchronize(ctx->stream));
    double h2 = ctx->h_scalars[0];
    double e2 = ctx->h_scalars[1];
    double g2 = ctx->h_scalars[2];
    if (out_h_norm) *out_h_norm = sqrt(h2);
    if (out_e_norm) *out_e_norm = sqrt(e2);
    if (out_x_norm) *out_x_norm = sqrt(h2 + e2);
    if (out_g_norm) *out_g_norm = sqrt(g2);
    return 0;
}
