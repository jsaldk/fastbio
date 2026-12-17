#include "slae_cuda.h"

#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static constexpr int TILE_E_MAX = 32768;
static constexpr int TILE_N_MAX = 4096;
static constexpr int TILE_POS_MAX = 8192;
static constexpr int NUM_BUCKETS = 5;
static constexpr int BUCKET_E[NUM_BUCKETS] = {4096, 8192, 16384, 24576, 32768};
static constexpr size_t CUBLAS_WORKSPACE_BYTES = 32ull * 1024ull * 1024ull;
static constexpr float FP8_E4M3_MAX = 448.0f;

static constexpr float SQRT_3 = 1.7320508075688772f;
static constexpr float SQRT_5_HALF = 1.118033988749895f;
static constexpr float SQRT_15 = 3.872983346207417f;
static constexpr float SQRT_15_HALF = 1.9364916731037085f;

#define CUDA_CHECK(call)                                                                     \
    do {                                                                                     \
        cudaError_t _e = (call);                                                             \
        if (_e != cudaSuccess) {                                                             \
            if (err_buf && err_cap > 0) {                                                    \
                snprintf(err_buf, err_cap, "CUDA error at %s:%d: %s", __FILE__, __LINE__,    \
                         cudaGetErrorString(_e));                                            \
            }                                                                                \
            return nullptr;                                                                  \
        }                                                                                    \
    } while (0)

#define CUDA_CHECK_INT(call)                                                                 \
    do {                                                                                     \
        cudaError_t _e = (call);                                                             \
        if (_e != cudaSuccess) {                                                             \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,                 \
                    cudaGetErrorString(_e));                                                 \
            return (int)_e;                                                                  \
        }                                                                                    \
    } while (0)

#define CUBLAS_CHECK(call)                                                                   \
    do {                                                                                     \
        cublasStatus_t _s = (call);                                                          \
        if (_s != CUBLAS_STATUS_SUCCESS) {                                                   \
            if (err_buf && err_cap > 0) {                                                    \
                snprintf(err_buf, err_cap, "cuBLASLt error %d at %s:%d", (int)_s, __FILE__,  \
                         __LINE__);                                                          \
            }                                                                                \
            return nullptr;                                                                  \
        }                                                                                    \
    } while (0)

struct DeviceConstants {
    float r_max;
    float inv_rmax;
    float poly_p;
    float bessel_prefactor;
    float per_layer_cutoffs[3];
    float res_old[2];
    float res_new[2];
    float bessel_weights[8];
    float rb_mean[8];
    float rb_inv_std[8];
    float w3j1_diag[3];
};

__constant__ DeviceConstants c_meta;

template <typename T>
__device__ __forceinline__ float to_f32(T v);
template <>
__device__ __forceinline__ float to_f32<float>(float v) { return v; }
template <>
__device__ __forceinline__ float to_f32<__nv_bfloat16>(__nv_bfloat16 v) { return __bfloat162float(v); }
template <>
__device__ __forceinline__ float to_f32<__half>(__half v) { return __half2float(v); }

template <typename T>
__device__ __forceinline__ T from_f32(float v);
template <>
__device__ __forceinline__ float from_f32<float>(float v) { return v; }
template <>
__device__ __forceinline__ __nv_bfloat16 from_f32<__nv_bfloat16>(float v) { return __float2bfloat16_rn(v); }
template <>
__device__ __forceinline__ __half from_f32<__half>(float v) { return __float2half_rn(v); }

__device__ __forceinline__ float silu_exact(float v) {
    return v / (1.0f + expf(-v));
}

__device__ __forceinline__ float silu_fast(float v) {
    return __fdividef(v, 1.0f + __expf(-v));
}

__device__ __forceinline__ float poly_cutoff_dev(float u, float p) {
    if (u >= 1.0f) return 0.0f;
    if (p == 6.0f) {
        float u2 = u * u;
        float u4 = u2 * u2;
        float u6 = u4 * u2;
        return 1.0f - 28.0f * u6 + 48.0f * (u6 * u) - 21.0f * (u6 * u2);
    }
    float up = powf(u, p);
    return 1.0f - ((p + 1.0f) * (p + 2.0f) * 0.5f) * up +
           (p * (p + 2.0f)) * (up * u) - (p * (p + 1.0f) * 0.5f) * (up * u * u);
}

/* -------------------------------------------------------------------------- */
/* Kernel 1A: 1 thread per edge (100% warp occupancy) for geometry, SH, RB    */
/* -------------------------------------------------------------------------- */
__global__ void k_edge_geom(
    const int *__restrict__ d_meta,
    const float *__restrict__ pos_xyz,
    const uint32_t *__restrict__ edge_c,
    const uint32_t *__restrict__ edge_n,
    float *__restrict__ sh_out,       /* [E_bucket, 9] */
    float *__restrict__ cut0_out,     /* [E_bucket] */
    float *__restrict__ cut1_out,     /* [E_bucket] */
    float *__restrict__ cut2_out,     /* [E_bucket] */
    float *__restrict__ emb_out,      /* [E_bucket, 8] */
    int E_bucket
) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= E_bucket) return;

    if (e >= d_meta[1]) {
        cut0_out[e] = 0.0f;
        cut1_out[e] = 0.0f;
        cut2_out[e] = 0.0f;
        float *sh = sh_out + (size_t)e * 9;
        #pragma unroll
        for (int i = 0; i < 9; ++i) sh[i] = 0.0f;
        float *em = emb_out + (size_t)e * 8;
        #pragma unroll
        for (int b = 0; b < 8; ++b) em[b] = 0.0f;
        return;
    }

    uint32_t c = edge_c[e];
    uint32_t n = edge_n[e];
    float dx = pos_xyz[c * 3 + 0] - pos_xyz[n * 3 + 0];
    float dy = pos_xyz[c * 3 + 1] - pos_xyz[n * 3 + 1];
    float dz = pos_xyz[c * 3 + 2] - pos_xyz[n * 3 + 2];
    float d_raw = sqrtf(dx * dx + dy * dy + dz * dz);
    float d = fmaxf(d_raw, 1e-6f);

    float ux = 0.0f, uy = 0.0f, uz = 0.0f;
    if (d_raw > 0.0f) {
        float inv = 1.0f / d_raw;
        ux = dx * inv;
        uy = dy * inv;
        uz = dz * inv;
    }
    float *sh = sh_out + (size_t)e * 9;
    sh[0] = 1.0f;
    sh[1] = SQRT_3 * ux;
    sh[2] = SQRT_3 * uy;
    sh[3] = SQRT_3 * uz;
    sh[4] = SQRT_15 * ux * uz;
    sh[5] = SQRT_15 * ux * uy;
    sh[6] = SQRT_5_HALF * (3.0f * uy * uy - 1.0f);
    sh[7] = SQRT_15 * uy * uz;
    sh[8] = SQRT_15_HALF * (uz * uz - ux * ux);

    float cut_rb = poly_cutoff_dev(d * c_meta.inv_rmax, c_meta.poly_p);
    if (c_meta.per_layer_cutoffs[0] == c_meta.r_max &&
        c_meta.per_layer_cutoffs[1] == c_meta.r_max &&
        c_meta.per_layer_cutoffs[2] == c_meta.r_max) {
        cut0_out[e] = cut_rb;
        cut1_out[e] = cut_rb;
        cut2_out[e] = cut_rb;
    } else {
        cut0_out[e] = poly_cutoff_dev(d / c_meta.per_layer_cutoffs[0], c_meta.poly_p);
        cut1_out[e] = poly_cutoff_dev(d / c_meta.per_layer_cutoffs[1], c_meta.poly_p);
        cut2_out[e] = poly_cutoff_dev(d / c_meta.per_layer_cutoffs[2], c_meta.poly_p);
    }

    float inv_d = c_meta.bessel_prefactor / d;
    float d_norm = d * c_meta.inv_rmax;
    float *em = emb_out + (size_t)e * 8;
    #pragma unroll
    for (int b = 0; b < 8; ++b) {
        float raw = sinf(c_meta.bessel_weights[b] * d_norm) * inv_d;
        em[b] = (raw - c_meta.rb_mean[b]) * c_meta.rb_inv_std[b] * cut_rb;
    }
}

/* Kernel 1B: Fused lat0_0 + SiLU (2 edges per 256-thread block, 128 threads/edge) */
template <typename T>
__global__ void k_lat0_0(
    const int *__restrict__ d_meta,
    const uint8_t *__restrict__ atom_type,
    const uint32_t *__restrict__ edge_c,
    const uint32_t *__restrict__ edge_n,
    const float *__restrict__ emb,        /* [E_bucket, 8] */
    const float *__restrict__ w_center,   /* [37, 128] */
    const float *__restrict__ w_neighbor, /* [37, 128] */
    const float *__restrict__ w_rad,      /* [8, 128] */
    T *__restrict__ h0_out,               /* [E_bucket, 128] */
    int E_bucket
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int e = tid >> 7;
    int j = tid & 127;
    if (e >= E_bucket) return;

    if (e >= d_meta[1]) {
        h0_out[(size_t)e * 128 + j] = from_f32<T>(0.0f);
        return;
    }
    int tc = (int)atom_type[edge_c[e]];
    int tn = (int)atom_type[edge_n[e]];
    const float *em = emb + (size_t)e * 8;
    float acc = w_center[tc * 128 + j] + w_neighbor[tn * 128 + j];
    #pragma unroll
    for (int b = 0; b < 8; ++b) {
        acc = fmaf(em[b], w_rad[b * 128 + j], acc);
    }
    float out_v = std::is_same_v<T, float> ? silu_exact(acc) : silu_fast(acc);
    h0_out[(size_t)e * 128 + j] = from_f32<T>(out_v);
}

/* -------------------------------------------------------------------------- */
/* Kernel 2: Vectorized SiLU (and fused SiLU + amax / BF16->FP8 helpers)      */
/* -------------------------------------------------------------------------- */
__global__ void k_silu_f32_vec(float *__restrict__ x, size_t n4) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n4) return;
    float4 v = reinterpret_cast<float4 *>(x)[idx];
    v.x = silu_exact(v.x);
    v.y = silu_exact(v.y);
    v.z = silu_exact(v.z);
    v.w = silu_exact(v.w);
    reinterpret_cast<float4 *>(x)[idx] = v;
}

__global__ void k_silu_bf16_vec(__nv_bfloat16 *__restrict__ x, size_t n8) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n8) return;
    uint4 raw = reinterpret_cast<uint4 *>(x)[idx];
    __nv_bfloat16 *p = reinterpret_cast<__nv_bfloat16 *>(&raw);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        p[i] = __float2bfloat16_rn(silu_fast(__bfloat162float(p[i])));
    }
    reinterpret_cast<uint4 *>(x)[idx] = raw;
}

__global__ void k_silu_fp16_vec(__half *__restrict__ x, size_t n8) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n8) return;
    uint4 raw = reinterpret_cast<uint4 *>(x)[idx];
    __half *p = reinterpret_cast<__half *>(&raw);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        p[i] = __float2half_rn(silu_fast(__half2float(p[i])));
    }
    reinterpret_cast<uint4 *>(x)[idx] = raw;
}

/* Read-only BF16 SiLU absmax reduction into d_amax_u32 (zero global memory writes). */
__global__ void k_bf16_silu_amax_ro(const __nv_bfloat16 *__restrict__ x, size_t n8, uint32_t *__restrict__ d_amax_u32) {
    float local_max = 0.0f;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n8) {
        uint4 raw = reinterpret_cast<const uint4 *>(x)[idx];
        const __nv_bfloat16 *p = reinterpret_cast<const __nv_bfloat16 *>(&raw);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float v = silu_fast(__bfloat162float(p[i]));
            local_max = fmaxf(local_max, fabsf(v));
        }
    }
    /* Warp reduction */
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_max = fmaxf(local_max, __shfl_down_sync(0xffffffffu, local_max, off));
    }
    __shared__ float s_max[8];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    if (lane == 0) s_max[warp] = local_max;
    __syncthreads();
    if (threadIdx.x == 0) {
        float bmax = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) bmax = fmaxf(bmax, s_max[w]);
        uint32_t bits = __float_as_uint(bmax);
        if (bits > *d_amax_u32) atomicMax(d_amax_u32, bits);
    }
}

/* Fused BF16 -> SiLU -> FP8 E4M3 quantization (reads BF16 hot from L2, writes FP8 only). */
__global__ void k_bf16_silu_to_fp8_vec(
    const __nv_bfloat16 *__restrict__ src,
    __nv_fp8_e4m3 *__restrict__ dst,
    const float *__restrict__ d_inv_scale,
    size_t n8
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n8) return;
    float inv_s = *d_inv_scale;
    uint4 raw = reinterpret_cast<const uint4 *>(src)[idx];
    const __nv_bfloat16 *p = reinterpret_cast<const __nv_bfloat16 *>(&raw);
    uint2 out_pack;
    __nv_fp8_e4m3 *q = reinterpret_cast<__nv_fp8_e4m3 *>(&out_pack);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float v = silu_fast(__bfloat162float(p[i])) * inv_s;
        q[i] = __nv_fp8_e4m3(v);
    }
    reinterpret_cast<uint2 *>(dst)[idx] = out_pack;
}

/* Pure absmax reduction on BF16 buffer (for buf_in [E, 1216] before FP8 GEMM). */
__global__ void k_bf16_amax(const __nv_bfloat16 *__restrict__ x, size_t n8, uint32_t *__restrict__ d_amax_u32) {
    float local_max = 0.0f;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n8) {
        uint4 raw = reinterpret_cast<const uint4 *>(x)[idx];
        const __nv_bfloat16 *p = reinterpret_cast<const __nv_bfloat16 *>(&raw);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            local_max = fmaxf(local_max, fabsf(__bfloat162float(p[i])));
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_max = fmaxf(local_max, __shfl_down_sync(0xffffffffu, local_max, off));
    }
    __shared__ float s_max[8];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    if (lane == 0) s_max[warp] = local_max;
    __syncthreads();
    if (threadIdx.x == 0) {
        float bmax = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) bmax = fmaxf(bmax, s_max[w]);
        uint32_t bits = __float_as_uint(bmax);
        if (bits > *d_amax_u32) atomicMax(d_amax_u32, bits);
    }
}

__global__ void k_finalize_fp8_scale(uint32_t *d_amax_u32, float *d_scale, float *d_inv_scale) {
    float amax = __uint_as_float(*d_amax_u32);
    float s = fmaxf(amax, 1e-6f) / FP8_E4M3_MAX;
    *d_scale = s;
    *d_inv_scale = 1.0f / s;
    *d_amax_u32 = 0u;
}

__global__ void k_bf16_to_fp8_vec(
    const __nv_bfloat16 *__restrict__ src,
    __nv_fp8_e4m3 *__restrict__ dst,
    const float *__restrict__ d_inv_scale,
    size_t n8
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n8) return;
    float inv_s = *d_inv_scale;
    uint4 raw = reinterpret_cast<const uint4 *>(src)[idx];
    const __nv_bfloat16 *p = reinterpret_cast<const __nv_bfloat16 *>(&raw);
    uint2 out_pack;
    __nv_fp8_e4m3 *q = reinterpret_cast<__nv_fp8_e4m3 *>(&out_pack);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float v = __bfloat162float(p[i]) * inv_s;
        q[i] = __nv_fp8_e4m3(v);
    }
    reinterpret_cast<uint2 *>(dst)[idx] = out_pack;
}

/* -------------------------------------------------------------------------- */
/* Kernel 3: Vectorized scale lat0 * cut0 -> lat_fp32[E, 1024] + buf_in       */
/* -------------------------------------------------------------------------- */
template <typename T>
__global__ void k_scale_cut_copy_lat0(
    const T *__restrict__ lat_raw,
    const float *__restrict__ cut0,
    float *__restrict__ lat_fp32,
    T *__restrict__ buf_in,
    int E
) {
    int e = blockIdx.x;
    if (e >= E) return;
    float c = cut0[e];
    int tid = threadIdx.x; /* 128 threads, 8 elems each = 1024 */
    int j0 = tid * 8;
    float *dst_f = lat_fp32 + (size_t)e * 1024 + j0;
    if constexpr (std::is_same_v<T, __nv_bfloat16> || std::is_same_v<T, __half>) {
        uint4 raw = *reinterpret_cast<const uint4 *>(lat_raw + (size_t)e * 1024 + j0);
        T *p = reinterpret_cast<T *>(&raw);
        float4 f0, f1;
        f0.x = to_f32<T>(p[0]) * c; f0.y = to_f32<T>(p[1]) * c;
        f0.z = to_f32<T>(p[2]) * c; f0.w = to_f32<T>(p[3]) * c;
        f1.x = to_f32<T>(p[4]) * c; f1.y = to_f32<T>(p[5]) * c;
        f1.z = to_f32<T>(p[6]) * c; f1.w = to_f32<T>(p[7]) * c;
        *reinterpret_cast<float4 *>(dst_f) = f0;
        *reinterpret_cast<float4 *>(dst_f + 4) = f1;
        p[0] = from_f32<T>(f0.x); p[1] = from_f32<T>(f0.y);
        p[2] = from_f32<T>(f0.z); p[3] = from_f32<T>(f0.w);
        p[4] = from_f32<T>(f1.x); p[5] = from_f32<T>(f1.y);
        p[6] = from_f32<T>(f1.z); p[7] = from_f32<T>(f1.w);
        *reinterpret_cast<uint4 *>(buf_in + (size_t)e * 1216 + j0) = raw;
    } else {
        float4 f0 = *reinterpret_cast<const float4 *>(lat_raw + (size_t)e * 1024 + j0);
        float4 f1 = *reinterpret_cast<const float4 *>(lat_raw + (size_t)e * 1024 + j0 + 4);
        f0.x *= c; f0.y *= c; f0.z *= c; f0.w *= c;
        f1.x *= c; f1.y *= c; f1.z *= c; f1.w *= c;
        *reinterpret_cast<float4 *>(dst_f) = f0;
        *reinterpret_cast<float4 *>(dst_f + 4) = f1;
        *reinterpret_cast<float4 *>(buf_in + (size_t)e * 1216 + j0) = f0;
        *reinterpret_cast<float4 *>(buf_in + (size_t)e * 1216 + j0 + 4) = f1;
    }
}

/* -------------------------------------------------------------------------- */
/* Kernel 4: Zero-atomic CSR environment reduction -> env[N_tile, 9, 64]      */
/* -------------------------------------------------------------------------- */
template <typename T>
__global__ void k_csr_env_reduce(
    const int *__restrict__ d_meta,
    const uint32_t *__restrict__ row_ptr,
    const float *__restrict__ node_norm,
    const float *__restrict__ sh,
    const T *__restrict__ w_all,
    int w_stride,
    int w_col_off,
    float *__restrict__ env_out
) {
    int a = blockIdx.x;
    int u = threadIdx.x;
    if (a >= d_meta[0]) return;

    uint32_t e0 = row_ptr[a];
    uint32_t e1 = row_ptr[a + 1];

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f, acc8 = 0.0f;

    for (uint32_t e = e0; e < e1; ++e) {
        const float *se = sh + (size_t)e * 9;
        const T *we = w_all + (size_t)e * w_stride + w_col_off;
        float wl0 = to_f32(we[0 * 64 + u]);
        float wl1 = to_f32(we[1 * 64 + u]);
        float wl2 = to_f32(we[2 * 64 + u]);
        acc0 = fmaf(se[0], wl0, acc0);
        acc1 = fmaf(se[1], wl1, acc1);
        acc2 = fmaf(se[2], wl1, acc2);
        acc3 = fmaf(se[3], wl1, acc3);
        acc4 = fmaf(se[4], wl2, acc4);
        acc5 = fmaf(se[5], wl2, acc5);
        acc6 = fmaf(se[6], wl2, acc6);
        acc7 = fmaf(se[7], wl2, acc7);
        acc8 = fmaf(se[8], wl2, acc8);
    }

    float norm = node_norm[a];
    float *dst = env_out + (size_t)a * 576;
    dst[0 * 64 + u] = acc0 * norm;
    dst[1 * 64 + u] = acc1 * norm;
    dst[2 * 64 + u] = acc2 * norm;
    dst[3 * 64 + u] = acc3 * norm;
    dst[4 * 64 + u] = acc4 * norm;
    dst[5 * 64 + u] = acc5 * norm;
    dst[6 * 64 + u] = acc6 * norm;
    dst[7 * 64 + u] = acc7 * norm;
    dst[8 * 64 + u] = acc8 * norm;
}

/* -------------------------------------------------------------------------- */
/* Kernel 5: Sparse unrolled 83-FMA TP0 (outputs in T: BF16 or FP32)          */
/* -------------------------------------------------------------------------- */
template <typename T>
__global__ void k_tp0_sparse(
    const int *__restrict__ d_meta,
    const float *__restrict__ sh,
    const T *__restrict__ w0_all,
    const float *__restrict__ env0,
    const uint32_t *__restrict__ edge_c,
    T *__restrict__ tp0_g0,
    T *__restrict__ tp0_g1,
    T *__restrict__ tp0_g2,
    T *__restrict__ buf_in,
    int E_bucket
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int e = tid >> 6;
    int u = tid & 63;
    if (e >= E_bucket) return;

    int n_edges = d_meta[1];
    if (e >= n_edges) {
        buf_in[(size_t)e * 1216 + 1024 + 0 * 64 + u] = from_f32<T>(0.0f);
        buf_in[(size_t)e * 1216 + 1024 + 1 * 64 + u] = from_f32<T>(0.0f);
        buf_in[(size_t)e * 1216 + 1024 + 2 * 64 + u] = from_f32<T>(0.0f);
        return;
    }

    const float *se = sh + (size_t)e * 9;
    const T *we = w0_all + (size_t)e * 384;
    float wl0 = to_f32(we[0 * 64 + u]);
    float wl1 = to_f32(we[1 * 64 + u]);
    float wl2 = to_f32(we[2 * 64 + u]);

    float a0 = se[0] * wl0;
    float a1 = se[1] * wl1, a2 = se[2] * wl1, a3 = se[3] * wl1;
    float a4 = se[4] * wl2, a5 = se[5] * wl2, a6 = se[6] * wl2, a7 = se[7] * wl2, a8 = se[8] * wl2;

    uint32_t c = edge_c[e];
    const float *ev = env0 + (size_t)c * 576;
    float b0 = ev[0 * 64 + u];
    float b1 = ev[1 * 64 + u], b2 = ev[2 * 64 + u], b3 = ev[3 * 64 + u];
    float b4 = ev[4 * 64 + u], b5 = ev[5 * 64 + u], b6 = ev[6 * 64 + u], b7 = ev[7 * 64 + u], b8 = ev[8 * 64 + u];

    const float C_INV_SQRT3 = 0.5773502588f;
    const float C_INV_SQRT5 = 0.4472135901f;
    const float C_0316 = 0.3162277639f;
    const float C_0547 = 0.5477225184f;
    const float C_0632 = 0.6324555278f;
    const float C_0707 = 0.7071067691f;
    const float C_0408 = 0.4082482755f;
    const float C_0816 = 0.8164965510f;
    const float C_0534 = 0.5345224738f;
    const float C_0462 = 0.4629100561f;
    const float C_0267 = 0.2672612369f;

    float o0 = a0 * b0;
    float o1 = C_INV_SQRT3 * (a1 * b1 + a2 * b2 + a3 * b3);
    float o2 = C_INV_SQRT5 * (a4 * b4 + a5 * b5 + a6 * b6 + a7 * b7 + a8 * b8);

    T *g0 = tp0_g0 + (size_t)e * 192;
    T to0 = from_f32<T>(o0), to1 = from_f32<T>(o1), to2 = from_f32<T>(o2);
    g0[0 * 64 + u] = to0; g0[1 * 64 + u] = to1; g0[2 * 64 + u] = to2;

    T *sca = buf_in + (size_t)e * 1216 + 1024;
    sca[0 * 64 + u] = to0; sca[1 * 64 + u] = to1; sca[2 * 64 + u] = to2;

    T *g1 = tp0_g1 + (size_t)e * 3 * 256;
    g1[0 * 256 + 0 * 64 + u] = from_f32<T>(a0 * b1);
    g1[1 * 256 + 0 * 64 + u] = from_f32<T>(a0 * b2);
    g1[2 * 256 + 0 * 64 + u] = from_f32<T>(a0 * b3);
    g1[0 * 256 + 1 * 64 + u] = from_f32<T>(a1 * b0);
    g1[1 * 256 + 1 * 64 + u] = from_f32<T>(a2 * b0);
    g1[2 * 256 + 1 * 64 + u] = from_f32<T>(a3 * b0);
    g1[0 * 256 + 2 * 64 + u] = from_f32<T>(-C_0316 * a1 * b6 - C_0547 * a1 * b8 + C_0547 * a2 * b5 + C_0547 * a3 * b4);
    g1[1 * 256 + 2 * 64 + u] = from_f32<T>( C_0547 * a1 * b5 + C_0632 * a2 * b6 + C_0547 * a3 * b7);
    g1[2 * 256 + 2 * 64 + u] = from_f32<T>( C_0547 * a1 * b4 + C_0547 * a2 * b7 - C_0316 * a3 * b6 + C_0547 * a3 * b8);
    g1[0 * 256 + 3 * 64 + u] = from_f32<T>( C_0547 * a4 * b3 + C_0547 * a5 * b2 - C_0316 * a6 * b1 - C_0547 * a8 * b1);
    g1[1 * 256 + 3 * 64 + u] = from_f32<T>( C_0547 * a5 * b1 + C_0632 * a6 * b2 + C_0547 * a7 * b3);
    g1[2 * 256 + 3 * 64 + u] = from_f32<T>( C_0547 * a4 * b1 - C_0316 * a6 * b3 + C_0547 * a7 * b2 + C_0547 * a8 * b3);

    T *g2 = tp0_g2 + (size_t)e * 5 * 256;
    g2[0 * 256 + 0 * 64 + u] = from_f32<T>(a0 * b4);
    g2[1 * 256 + 0 * 64 + u] = from_f32<T>(a0 * b5);
    g2[2 * 256 + 0 * 64 + u] = from_f32<T>(a0 * b6);
    g2[3 * 256 + 0 * 64 + u] = from_f32<T>(a0 * b7);
    g2[4 * 256 + 0 * 64 + u] = from_f32<T>(a0 * b8);
    g2[0 * 256 + 1 * 64 + u] = from_f32<T>( C_0707 * (a1 * b3 + a3 * b1));
    g2[1 * 256 + 1 * 64 + u] = from_f32<T>( C_0707 * (a1 * b2 + a2 * b1));
    g2[2 * 256 + 1 * 64 + u] = from_f32<T>(-C_0408 * a1 * b1 + C_0816 * a2 * b2 - C_0408 * a3 * b3);
    g2[3 * 256 + 1 * 64 + u] = from_f32<T>( C_0707 * (a2 * b3 + a3 * b2));
    g2[4 * 256 + 1 * 64 + u] = from_f32<T>( C_0707 * (a3 * b3 - a1 * b1));
    g2[0 * 256 + 2 * 64 + u] = from_f32<T>(a4 * b0);
    g2[1 * 256 + 2 * 64 + u] = from_f32<T>(a5 * b0);
    g2[2 * 256 + 2 * 64 + u] = from_f32<T>(a6 * b0);
    g2[3 * 256 + 2 * 64 + u] = from_f32<T>(a7 * b0);
    g2[4 * 256 + 2 * 64 + u] = from_f32<T>(a8 * b0);
    g2[0 * 256 + 3 * 64 + u] = from_f32<T>(-C_0534 * (a4 * b6 + a6 * b4) + C_0462 * (a5 * b7 + a7 * b5));
    g2[1 * 256 + 3 * 64 + u] = from_f32<T>( C_0462 * (a4 * b7 + a7 * b4 - a5 * b8 - a8 * b5) + C_0267 * (a5 * b6 + a6 * b5));
    g2[2 * 256 + 3 * 64 + u] = from_f32<T>(-C_0534 * (a4 * b4 + a8 * b8) + C_0267 * (a5 * b5 + a7 * b7) + C_0534 * a6 * b6);
    g2[3 * 256 + 3 * 64 + u] = from_f32<T>( C_0462 * (a4 * b5 + a5 * b4 + a7 * b8 + a8 * b7) + C_0267 * (a6 * b7 + a7 * b6));
    g2[4 * 256 + 3 * 64 + u] = from_f32<T>(-C_0462 * a5 * b5 - C_0534 * (a6 * b8 + a8 * b6) + C_0462 * a7 * b7);
}

/* -------------------------------------------------------------------------- */
/* Kernel 6: Vectorized ResNet update + copy to compute dtype                 */
/* -------------------------------------------------------------------------- */
template <typename T>
__global__ void k_resnet_copy(
    float *__restrict__ lat_fp32,
    const T *__restrict__ new_lat,
    const float *__restrict__ cut,
    T *__restrict__ dst_out,
    int dst_stride,
    int layer_idx,
    int E
) {
    int e = blockIdx.x;
    if (e >= E) return;
    float ro = c_meta.res_old[layer_idx];
    float rn = c_meta.res_new[layer_idx] * cut[e];
    int j0 = threadIdx.x * 8; /* 128 threads x 8 = 1024 */
    float *lp = lat_fp32 + (size_t)e * 1024 + j0;

    if constexpr (std::is_same_v<T, __nv_bfloat16> || std::is_same_v<T, __half>) {
        float4 l0 = *reinterpret_cast<const float4 *>(lp);
        float4 l1 = *reinterpret_cast<const float4 *>(lp + 4);
        uint4 nraw = *reinterpret_cast<const uint4 *>(new_lat + (size_t)e * 1024 + j0);
        T *np = reinterpret_cast<T *>(&nraw);
        l0.x = fmaf(ro, l0.x, rn * to_f32<T>(np[0]));
        l0.y = fmaf(ro, l0.y, rn * to_f32<T>(np[1]));
        l0.z = fmaf(ro, l0.z, rn * to_f32<T>(np[2]));
        l0.w = fmaf(ro, l0.w, rn * to_f32<T>(np[3]));
        l1.x = fmaf(ro, l1.x, rn * to_f32<T>(np[4]));
        l1.y = fmaf(ro, l1.y, rn * to_f32<T>(np[5]));
        l1.z = fmaf(ro, l1.z, rn * to_f32<T>(np[6]));
        l1.w = fmaf(ro, l1.w, rn * to_f32<T>(np[7]));
        *reinterpret_cast<float4 *>(lp) = l0;
        *reinterpret_cast<float4 *>(lp + 4) = l1;
        np[0] = from_f32<T>(l0.x); np[1] = from_f32<T>(l0.y);
        np[2] = from_f32<T>(l0.z); np[3] = from_f32<T>(l0.w);
        np[4] = from_f32<T>(l1.x); np[5] = from_f32<T>(l1.y);
        np[6] = from_f32<T>(l1.z); np[7] = from_f32<T>(l1.w);
        *reinterpret_cast<uint4 *>(dst_out + (size_t)e * dst_stride + j0) = nraw;
    } else {
        float4 l0 = *reinterpret_cast<const float4 *>(lp);
        float4 l1 = *reinterpret_cast<const float4 *>(lp + 4);
        float4 n0 = *reinterpret_cast<const float4 *>(new_lat + (size_t)e * 1024 + j0);
        float4 n1 = *reinterpret_cast<const float4 *>(new_lat + (size_t)e * 1024 + j0 + 4);
        l0.x = fmaf(ro, l0.x, rn * n0.x); l0.y = fmaf(ro, l0.y, rn * n0.y);
        l0.z = fmaf(ro, l0.z, rn * n0.z); l0.w = fmaf(ro, l0.w, rn * n0.w);
        l1.x = fmaf(ro, l1.x, rn * n1.x); l1.y = fmaf(ro, l1.y, rn * n1.y);
        l1.z = fmaf(ro, l1.z, rn * n1.z); l1.w = fmaf(ro, l1.w, rn * n1.w);
        *reinterpret_cast<float4 *>(lp) = l0;
        *reinterpret_cast<float4 *>(lp + 4) = l1;
        *reinterpret_cast<float4 *>(dst_out + (size_t)e * dst_stride + j0) = l0;
        *reinterpret_cast<float4 *>(dst_out + (size_t)e * dst_stride + j0 + 4) = l1;
    }
}

/* -------------------------------------------------------------------------- */
/* Kernel 7: Diagonal TP1                                                     */
/* -------------------------------------------------------------------------- */
template <typename T>
__global__ void k_tp1_diag(
    const int *__restrict__ d_meta,
    const T *__restrict__ f0,
    const T *__restrict__ f1,
    const T *__restrict__ f2,
    const float *__restrict__ env1,
    const uint32_t *__restrict__ edge_c,
    T *__restrict__ buf_in,
    int E_bucket
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int e = tid >> 6;
    int u = tid & 63;
    if (e >= E_bucket) return;

    T *sca = buf_in + (size_t)e * 1216 + 1024;
    if (e >= d_meta[1]) {
        sca[0 * 64 + u] = from_f32<T>(0.0f);
        sca[1 * 64 + u] = from_f32<T>(0.0f);
        sca[2 * 64 + u] = from_f32<T>(0.0f);
        return;
    }

    uint32_t c = edge_c[e];
    const float *ev = env1 + (size_t)c * 576;
    const T *p0 = f0 + (size_t)e * 64;
    const T *p1 = f1 + (size_t)e * 192;
    const T *p2 = f2 + (size_t)e * 320;

    float s0 = to_f32(p0[u]) * ev[0 * 64 + u] * c_meta.w3j1_diag[0];
    float s1 = (to_f32(p1[0 * 64 + u]) * ev[1 * 64 + u] +
                to_f32(p1[1 * 64 + u]) * ev[2 * 64 + u] +
                to_f32(p1[2 * 64 + u]) * ev[3 * 64 + u]) * c_meta.w3j1_diag[1];
    float s2 = (to_f32(p2[0 * 64 + u]) * ev[4 * 64 + u] +
                to_f32(p2[1 * 64 + u]) * ev[5 * 64 + u] +
                to_f32(p2[2 * 64 + u]) * ev[6 * 64 + u] +
                to_f32(p2[3 * 64 + u]) * ev[7 * 64 + u] +
                to_f32(p2[4 * 64 + u]) * ev[8 * 64 + u]) * c_meta.w3j1_diag[2];

    sca[0 * 64 + u] = from_f32<T>(s0);
    sca[1 * 64 + u] = from_f32<T>(s1);
    sca[2 * 64 + u] = from_f32<T>(s2);
}

/* -------------------------------------------------------------------------- */
/* Kernel 8: Zero-atomic CSR edge -> atom sum + node_norm                     */
/* -------------------------------------------------------------------------- */
template <typename T>
__global__ void k_csr_atom_sum(
    const int *__restrict__ d_meta,
    const uint32_t *__restrict__ row_ptr,
    const float *__restrict__ node_norm,
    const T *__restrict__ edge_eng,
    float *__restrict__ atom_out
) {
    int a = blockIdx.x;
    int j = threadIdx.x;
    if (a >= d_meta[0]) return;
    uint32_t e0 = row_ptr[a];
    uint32_t e1 = row_ptr[a + 1];
    float acc = 0.0f;
    for (uint32_t e = e0; e < e1; ++e) {
        acc += to_f32(edge_eng[(size_t)e * 128 + j]);
    }
    atom_out[(size_t)a * 128 + j] = acc * node_norm[a];
}

/* -------------------------------------------------------------------------- */
/* cuBLASLt GEMM Plan with top-8 heuristic autotuning & optional FP8 scales   */
/* -------------------------------------------------------------------------- */
struct GemmPlan {
    cublasLtMatmulDesc_t desc = nullptr;
    cublasLtMatrixLayout_t a_layout = nullptr;
    cublasLtMatrixLayout_t b_layout = nullptr;
    cublasLtMatrixLayout_t c_layout = nullptr;
    cublasLtMatmulAlgo_t algo{};
    bool has_algo = false;

    void destroy() {
        if (desc) cublasLtMatmulDescDestroy(desc);
        if (a_layout) cublasLtMatrixLayoutDestroy(a_layout);
        if (b_layout) cublasLtMatrixLayoutDestroy(b_layout);
        if (c_layout) cublasLtMatrixLayoutDestroy(c_layout);
        desc = nullptr;
        a_layout = b_layout = c_layout = nullptr;
        has_algo = false;
    }

    cublasStatus_t init(
        cublasLtHandle_t handle,
        cublasComputeType_t compute_type,
        cudaDataType_t dtype_ab,
        cudaDataType_t dtype_c,
        int M, int N, int K,
        int lda_row,
        int ldb_row,
        int ldc_row,
        const float *d_scale_a_ptr = nullptr, /* weight scale (B_nk) */
        const float *d_scale_b_ptr = nullptr, /* activation scale (A_mk) */
        bool fast_accum = false,
        const void *tune_B = nullptr,
        const void *tune_A = nullptr,
        void *tune_C = nullptr,
        void *workspace = nullptr,
        cudaStream_t stream = nullptr
    ) {
        cublasStatus_t s = cublasLtMatmulDescCreate(&desc, compute_type, CUDA_R_32F);
        if (s != CUBLAS_STATUS_SUCCESS) return s;
        cublasOperation_t op_t = CUBLAS_OP_T;
        cublasOperation_t op_n = CUBLAS_OP_N;
        s = cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_t, sizeof(op_t));
        if (s != CUBLAS_STATUS_SUCCESS) return s;
        s = cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_n, sizeof(op_n));
        if (s != CUBLAS_STATUS_SUCCESS) return s;
        if (d_scale_a_ptr) {
            s = cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &d_scale_a_ptr, sizeof(d_scale_a_ptr));
            if (s != CUBLAS_STATUS_SUCCESS) return s;
        }
        if (d_scale_b_ptr) {
            s = cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &d_scale_b_ptr, sizeof(d_scale_b_ptr));
            if (s != CUBLAS_STATUS_SUCCESS) return s;
        }
        if (fast_accum) {
            int8_t fa = 1;
            cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fa, sizeof(fa));
        }

        s = cublasLtMatrixLayoutCreate(&a_layout, dtype_ab, K, N, ldb_row);
        if (s != CUBLAS_STATUS_SUCCESS) return s;
        s = cublasLtMatrixLayoutCreate(&b_layout, dtype_ab, K, M, lda_row);
        if (s != CUBLAS_STATUS_SUCCESS) return s;
        s = cublasLtMatrixLayoutCreate(&c_layout, dtype_c, N, M, ldc_row);
        if (s != CUBLAS_STATUS_SUCCESS) return s;

        cublasLtMatmulPreference_t pref = nullptr;
        s = cublasLtMatmulPreferenceCreate(&pref);
        if (s != CUBLAS_STATUS_SUCCESS) return s;
        size_t ws = CUBLAS_WORKSPACE_BYTES;
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws));

        constexpr int MAX_ALGOS = 8;
        cublasLtMatmulHeuristicResult_t results[MAX_ALGOS]{};
        int returned = 0;
        s = cublasLtMatmulAlgoGetHeuristic(handle, desc, a_layout, b_layout, c_layout, c_layout, pref, MAX_ALGOS, results, &returned);
        cublasLtMatmulPreferenceDestroy(pref);
        if (s != CUBLAS_STATUS_SUCCESS || returned == 0) {
            has_algo = false;
            return s == CUBLAS_STATUS_SUCCESS ? CUBLAS_STATUS_NOT_SUPPORTED : s;
        }

        algo = results[0].algo;
        has_algo = true;

        /* Quick autotune over returned heuristics when buffers are provided */
        if (returned > 1 && tune_B && tune_A && tune_C && workspace) {
            float alpha = 1.0f, beta = 0.0f;
            float best_ms = 1e30f;
            cudaEvent_t ev0, ev1;
            cudaEventCreate(&ev0);
            cudaEventCreate(&ev1);
            for (int i = 0; i < returned; ++i) {
                if (results[i].state != CUBLAS_STATUS_SUCCESS) continue;
                /* Warmup 1 */
                cublasStatus_t rs = cublasLtMatmul(
                    handle, desc, &alpha, tune_B, a_layout, tune_A, b_layout,
                    &beta, tune_C, c_layout, tune_C, c_layout, &results[i].algo,
                    workspace, CUBLAS_WORKSPACE_BYTES, stream
                );
                if (rs != CUBLAS_STATUS_SUCCESS) continue;
                cudaEventRecord(ev0, stream);
                for (int r = 0; r < 2; ++r) {
                    cublasLtMatmul(
                        handle, desc, &alpha, tune_B, a_layout, tune_A, b_layout,
                        &beta, tune_C, c_layout, tune_C, c_layout, &results[i].algo,
                        workspace, CUBLAS_WORKSPACE_BYTES, stream
                    );
                }
                cudaEventRecord(ev1, stream);
                cudaEventSynchronize(ev1);
                float ms = 0.0f;
                cudaEventElapsedTime(&ms, ev0, ev1);
                if (ms < best_ms) {
                    best_ms = ms;
                    algo = results[i].algo;
                }
            }
            cudaEventDestroy(ev0);
            cudaEventDestroy(ev1);
        }
        return CUBLAS_STATUS_SUCCESS;
    }

    cublasStatus_t run(
        cublasLtHandle_t handle,
        const void *B_nk,
        const void *A_mk,
        void *C_mn,
        void *workspace,
        cudaStream_t stream
    ) const {
        float alpha = 1.0f, beta = 0.0f;
        return cublasLtMatmul(
            handle, desc, &alpha,
            B_nk, a_layout,
            A_mk, b_layout,
            &beta,
            C_mn, c_layout,
            C_mn, c_layout,
            has_algo ? &algo : nullptr,
            workspace, CUBLAS_WORKSPACE_BYTES,
            stream
        );
    }
};

struct SlotBuffers {
    int *h_meta = nullptr;
    float *h_pos = nullptr;
    uint8_t *h_type = nullptr;
    uint32_t *h_row_ptr = nullptr;
    uint32_t *h_col_idx = nullptr;
    uint32_t *h_center = nullptr;
    float *h_norm = nullptr;
    float *h_out = nullptr;

    int *d_meta = nullptr;
    float *d_pos = nullptr;
    uint8_t *d_type = nullptr;
    uint32_t *d_row_ptr = nullptr;
    uint32_t *d_col_idx = nullptr;
    uint32_t *d_center = nullptr;
    float *d_norm = nullptr;
    float *d_out = nullptr;

    cudaEvent_t ev_h2d_done = nullptr;
    cudaEvent_t ev_compute_done = nullptr;
    cudaEvent_t ev_d2h_done = nullptr;
    bool in_flight = false;
};

struct BucketPlans {
    GemmPlan lat0_1, lat0_2, lat0_3;
    GemmPlan env0;
    GemmPlan lin0_g0, lin0_g1, lin0_g2;
    GemmPlan lat1_0, lat1_1, lat1_2, lat1_3;
    GemmPlan env1;
    GemmPlan final_0, final_1, final_2, final_3;
    GemmPlan edge_0, edge_1;
    cudaGraphExec_t graph_exec[2] = {nullptr, nullptr};

    void destroy() {
        lat0_1.destroy(); lat0_2.destroy(); lat0_3.destroy();
        env0.destroy();
        lin0_g0.destroy(); lin0_g1.destroy(); lin0_g2.destroy();
        lat1_0.destroy(); lat1_1.destroy(); lat1_2.destroy(); lat1_3.destroy();
        env1.destroy();
        final_0.destroy(); final_1.destroy(); final_2.destroy(); final_3.destroy();
        edge_0.destroy(); edge_1.destroy();
        for (int s = 0; s < 2; ++s) {
            if (graph_exec[s]) {
                cudaGraphExecDestroy(graph_exec[s]);
                graph_exec[s] = nullptr;
            }
        }
    }
};

struct SlaeCudaEngine {
    int device_id = 0;
    int precision = SLAE_PREC_BF16;
    int active_max_tile_e = 32768;
    char device_name[256]{};
    size_t vram_bytes = 0;

    cublasLtHandle_t lt = nullptr;
    cudaStream_t stream_compute = nullptr;
    cudaStream_t stream_h2d = nullptr;
    cudaStream_t stream_d2h = nullptr;
    void *d_cublas_ws = nullptr;

    void *d_w[21]{};
    /* FP8 weight copies + per-tensor scales for the 10 large hidden GEMMs */
    __nv_fp8_e4m3 *d_w_fp8[21]{};
    float *d_scale_w = nullptr;     /* [21] */
    uint32_t *d_amax_u32 = nullptr; /* [1] */
    float *d_scale_a = nullptr;     /* [1] */
    float *d_inv_scale_a = nullptr; /* [1] */
    __nv_fp8_e4m3 *d_act_fp8 = nullptr; /* [TILE_E_MAX, 1216] */

    float *d_sh = nullptr;
    float *d_emb = nullptr;      /* [TILE_E_MAX, 8] */
    float *d_cut0 = nullptr;
    float *d_cut1 = nullptr;
    float *d_cut2 = nullptr;
    float *d_lat_fp32 = nullptr;
    float *d_env = nullptr;

    void *d_tp0_g0 = nullptr;    /* [TILE_E_MAX, 192] (BF16 in BF16/FP8, FP32 in FP32/TF32) */
    void *d_tp0_g1 = nullptr;    /* [TILE_E_MAX * 3, 256] */
    void *d_tp0_g2 = nullptr;    /* [TILE_E_MAX * 5, 256] */
    void *d_f0 = nullptr;        /* [TILE_E_MAX, 64] */
    void *d_f1 = nullptr;        /* [TILE_E_MAX * 3, 64] */
    void *d_f2 = nullptr;        /* [TILE_E_MAX * 5, 64] */

    void *d_buf_in = nullptr;    /* [TILE_E_MAX, 1216] */
    void *d_t0 = nullptr;        /* [TILE_E_MAX, 1024] */
    void *d_t1 = nullptr;        /* [TILE_E_MAX, 1024] */
    void *d_w0 = nullptr;        /* [TILE_E_MAX, 384] */
    void *d_w1 = nullptr;        /* [TILE_E_MAX, 192] */

    SlotBuffers slots[2];
    BucketPlans buckets[NUM_BUCKETS];
};

static const int TENSOR_SHAPES[21][2] = {
    {37, 128}, {37, 128}, {8, 128},
    {256, 128}, {512, 256}, {1024, 512},
    {384, 1024},
    {64, 192}, {64, 256}, {64, 256},
    {1024, 1216}, {1024, 1024}, {1024, 1024}, {1024, 1024},
    {192, 1024},
    {1024, 1216}, {1024, 1024}, {1024, 1024}, {1024, 1024},
    {1024, 1024}, {128, 1024}
};

static bool is_fp8_tensor(int idx) {
    /* 10 large hidden MLP layers = ~88% of total FLOPs */
    return idx == 4 || idx == 5 ||
           (idx >= 10 && idx <= 13) ||
           (idx >= 15 && idx <= 19);
}

template <typename T, bool UseFp8>
static cublasStatus_t enqueue_pass_typed(
    SlaeCudaEngine *eng,
    int slot,
    int b_idx,
    cudaStream_t stream
) {
    int E = BUCKET_E[b_idx];
    const SlotBuffers &sb = eng->slots[slot];
    const BucketPlans &bp = eng->buckets[b_idx];
    cublasLtHandle_t lt = eng->lt;
    void *ws = eng->d_cublas_ws;

    T *buf_in = reinterpret_cast<T *>(eng->d_buf_in);
    T *t0 = reinterpret_cast<T *>(eng->d_t0);
    T *t1 = reinterpret_cast<T *>(eng->d_t1);
    T *w0 = reinterpret_cast<T *>(eng->d_w0);
    T *w1 = reinterpret_cast<T *>(eng->d_w1);
    T *tp0_g0 = reinterpret_cast<T *>(eng->d_tp0_g0);
    T *tp0_g1 = reinterpret_cast<T *>(eng->d_tp0_g1);
    T *tp0_g2 = reinterpret_cast<T *>(eng->d_tp0_g2);
    T *f0 = reinterpret_cast<T *>(eng->d_f0);
    T *f1 = reinterpret_cast<T *>(eng->d_f1);
    T *f2 = reinterpret_cast<T *>(eng->d_f2);

    /* 1. Geometry (1 thread/edge) + lat0_0 (128 threads/edge) -> t0[E, 128] */
    k_edge_geom<<<(E + 255) / 256, 256, 0, stream>>>(
        sb.d_meta, sb.d_pos, sb.d_center, sb.d_col_idx,
        eng->d_sh, eng->d_cut0, eng->d_cut1, eng->d_cut2, eng->d_emb, E
    );
    k_lat0_0<T><<<(E * 128 + 255) / 256, 256, 0, stream>>>(
        sb.d_meta, sb.d_type, sb.d_center, sb.d_col_idx, eng->d_emb,
        (const float *)eng->d_w[0], (const float *)eng->d_w[1], (const float *)eng->d_w[2],
        t0, E
    );

    auto launch_silu = [&](T *ptr, size_t count) {
        if constexpr (std::is_same_v<T, float>) {
            size_t n4 = count / 4;
            k_silu_f32_vec<<<(int)((n4 + 255) / 256), 256, 0, stream>>>(ptr, n4);
        } else if constexpr (std::is_same_v<T, __half>) {
            size_t n8 = count / 8;
            k_silu_fp16_vec<<<(int)((n8 + 255) / 256), 256, 0, stream>>>(ptr, n8);
        } else {
            size_t n8 = count / 8;
            k_silu_bf16_vec<<<(int)((n8 + 255) / 256), 256, 0, stream>>>(ptr, n8);
        }
    };

    auto launch_silu_fp8 = [&](const __nv_bfloat16 *ptr, size_t count) {
        size_t n8 = count / 8;
        int blocks = (int)((n8 + 255) / 256);
        k_bf16_silu_amax_ro<<<blocks, 256, 0, stream>>>(ptr, n8, eng->d_amax_u32);
        k_finalize_fp8_scale<<<1, 1, 0, stream>>>(eng->d_amax_u32, eng->d_scale_a, eng->d_inv_scale_a);
        k_bf16_silu_to_fp8_vec<<<blocks, 256, 0, stream>>>(ptr, eng->d_act_fp8, eng->d_inv_scale_a, n8);
    };

    auto launch_bf16_to_fp8 = [&](const __nv_bfloat16 *ptr, size_t count) {
        size_t n8 = count / 8;
        int blocks = (int)((n8 + 255) / 256);
        k_bf16_amax<<<blocks, 256, 0, stream>>>(ptr, n8, eng->d_amax_u32);
        k_finalize_fp8_scale<<<1, 1, 0, stream>>>(eng->d_amax_u32, eng->d_scale_a, eng->d_inv_scale_a);
        k_bf16_to_fp8_vec<<<blocks, 256, 0, stream>>>(ptr, eng->d_act_fp8, eng->d_inv_scale_a, n8);
    };

    cublasStatus_t s;
    /* 2. Pass 1 MLPs */
    if ((s = bp.lat0_1.run(lt, eng->d_w[3], t0, t1, ws, stream)) != CUBLAS_STATUS_SUCCESS) return s;
    if constexpr (UseFp8) {
        launch_silu_fp8(t1, (size_t)E * 256);
        if ((s = bp.lat0_2.run(lt, eng->d_w_fp8[4], eng->d_act_fp8, t0, ws, stream)) != CUBLAS_STATUS_SUCCESS) return s;
        launch_silu_fp8(t0, (size_t)E * 512);
        if ((s = bp.lat0_3.run(lt, eng->d_w_fp8[5], eng->d_act_fp8, t1, ws, stream)) != CUBLAS_STATUS_SUCCESS) return s;
    } else {
        launch_silu(t1, (size_t)E * 256);
        if ((s = bp.lat0_2.run(lt, eng->d_w[4], t1, t0, ws, stream)) != CUBLAS_STATUS_SUCCESS) return s;
        launch_silu(t0, (size_t)E * 512);
        if ((s = bp.lat0_3.run(lt, eng->d_w[5], t0, t1, ws, stream)) != CUBLAS_STATUS_SUCCESS) return s;
    }

    k_scale_cut_copy_lat0<T><<<E, 128, 0, stream>>>(t1, eng->d_cut0, eng->d_lat_fp32, buf_in, E);
    if ((s = bp.env0.run(lt, eng->d_w[6], buf_in, w0, ws, stream)) != CUBLAS_STATUS_SUCCESS) return s;

    /* 3. CSR env0 reduction */
    k_csr_env_reduce<T><<<TILE_N_MAX, 64, 0, stream>>>(
        sb.d_meta, sb.d_row_ptr, sb.d_norm, eng->d_sh, w0, 384, 192, eng->d_env
    );

    /* 4. Pass 2: Sparse TP0 + Linear0 */
    k_tp0_sparse<T><<<(E * 64 + 255) / 256, 256, 0, stream>>>(
        sb.d_meta, eng->d_sh, w0, eng->d_env, sb.d_center,
        tp0_g0, tp0_g1, tp0_g2, buf_in, E
    );
    if ((s = bp.lin0_g0.run(lt, eng->d_w[7], tp0_g0, f0, ws, stream)) != CUBLAS_STATUS_SUCCESS) return s;
    if ((s = bp.lin0_g1.run(lt, eng->d_w[8], tp0_g1, f1, ws, stream)) != CUBLAS_STATUS_SUCCESS) return s;
    if ((s = bp.lin0_g2.run(lt, eng->d_w[9], tp0_g2, f2, ws, stream)) != CUBLAS_STATUS_SUCCESS) return s;

    /* Latent1 MLP */
    if constexpr (UseFp8) {
        launch_bf16_to_fp8(buf_in, (size_t)E * 1216);
        if ((s = bp.lat1_0.run(lt, eng->d_w_fp8[10], eng->d_act_fp8, t0, ws, stream)) != CUBLAS_STATUS_SUCCESS) return s;
        launch_silu_fp8(t0, (size_t)E * 1024);
        if ((s = bp.lat1_1.run(lt, eng->d_w_fp8[11], eng->d_act_fp8, t1, ws, stream)) != CUBLAS_STATUS_SUCCESS) return s;
        launch_silu_fp8(t1, (size_t)E * 1024);
        if ((s = bp.lat1_2.run(lt, eng->d_w_fp8[12], eng->d_act_fp8, t0, ws, stream)) != CUBLAS_STATUS_SUCCESS) return s;
        launch_silu_fp8(t0, (size_t)E * 1024);
        if ((s = bp.lat1_3.run(lt, eng->d_w_fp8[13], eng->d_act_fp8, t1, ws, stream)) != CUBLAS_STATUS_SUCCESS) return s;
    } else {
        if ((s = bp.lat1_0.run(lt, eng->d_w[10], buf_in, t0, ws, stream)) != CUBLAS_STATUS_SUCCESS) return s;
        launch_silu(t0, (size_t)E * 1024);
        if ((s = bp.lat1_1.run(lt, eng->d_w[11], t0, t1, ws, stream)) != CUBLAS_STATUS_SUCCESS) return s;
        launch_silu(t1, (size_t)E * 1024);
        if ((s = bp.lat1_2.run(lt, eng->d_w[12], t1, t0, ws, stream)) != CUBLAS_STATUS_SUCCESS) return s;
        launch_silu(t0, (size_t)E * 1024);
        if ((s = bp.lat1_3.run(lt, eng->d_w[13], t0, t1, ws, stream)) != CUBLAS_STATUS_SUCCESS) return s;
    }

    k_resnet_copy<T><<<E, 128, 0, stream>>>(eng->d_lat_fp32, t1, eng->d_cut1, buf_in, 1216, 0, E);
    if ((s = bp.env1.run(lt, eng->d_w[14], buf_in, w1, ws, stream)) != CUBLAS_STATUS_SUCCESS) return s;

    /* 5. CSR env1 reduction */
    k_csr_env_reduce<T><<<TILE_N_MAX, 64, 0, stream>>>(
        sb.d_meta, sb.d_row_ptr, sb.d_norm, eng->d_sh, w1, 192, 0, eng->d_env
    );

    /* 6. Pass 3: Diagonal TP1 + Final MLP + ResNet2 + Edge MLP */
    k_tp1_diag<T><<<(E * 64 + 255) / 256, 256, 0, stream>>>(
        sb.d_meta, f0, f1, f2, eng->d_env, sb.d_center, buf_in, E
    );
    if constexpr (UseFp8) {
        launch_bf16_to_fp8(buf_in, (size_t)E * 1216);
        if ((s = bp.final_0.run(lt, eng->d_w_fp8[15], eng->d_act_fp8, t0, ws, stream)) != CUBLAS_STATUS_SUCCESS) return s;
        launch_silu_fp8(t0, (size_t)E * 1024);
        if ((s = bp.final_1.run(lt, eng->d_w_fp8[16], eng->d_act_fp8, t1, ws, stream)) != CUBLAS_STATUS_SUCCESS) return s;
        launch_silu_fp8(t1, (size_t)E * 1024);
        if ((s = bp.final_2.run(lt, eng->d_w_fp8[17], eng->d_act_fp8, t0, ws, stream)) != CUBLAS_STATUS_SUCCESS) return s;
        launch_silu_fp8(t0, (size_t)E * 1024);
        if ((s = bp.final_3.run(lt, eng->d_w_fp8[18], eng->d_act_fp8, t1, ws, stream)) != CUBLAS_STATUS_SUCCESS) return s;

        k_resnet_copy<T><<<E, 128, 0, stream>>>(eng->d_lat_fp32, t1, eng->d_cut2, t0, 1024, 1, E);
        launch_bf16_to_fp8(t0, (size_t)E * 1024);
        if ((s = bp.edge_0.run(lt, eng->d_w_fp8[19], eng->d_act_fp8, t1, ws, stream)) != CUBLAS_STATUS_SUCCESS) return s;
        launch_silu(t1, (size_t)E * 1024);
        if ((s = bp.edge_1.run(lt, eng->d_w[20], t1, t0, ws, stream)) != CUBLAS_STATUS_SUCCESS) return s;
    } else {
        if ((s = bp.final_0.run(lt, eng->d_w[15], buf_in, t0, ws, stream)) != CUBLAS_STATUS_SUCCESS) return s;
        launch_silu(t0, (size_t)E * 1024);
        if ((s = bp.final_1.run(lt, eng->d_w[16], t0, t1, ws, stream)) != CUBLAS_STATUS_SUCCESS) return s;
        launch_silu(t1, (size_t)E * 1024);
        if ((s = bp.final_2.run(lt, eng->d_w[17], t1, t0, ws, stream)) != CUBLAS_STATUS_SUCCESS) return s;
        launch_silu(t0, (size_t)E * 1024);
        if ((s = bp.final_3.run(lt, eng->d_w[18], t0, t1, ws, stream)) != CUBLAS_STATUS_SUCCESS) return s;

        k_resnet_copy<T><<<E, 128, 0, stream>>>(eng->d_lat_fp32, t1, eng->d_cut2, t0, 1024, 1, E);
        if ((s = bp.edge_0.run(lt, eng->d_w[19], t0, t1, ws, stream)) != CUBLAS_STATUS_SUCCESS) return s;
        launch_silu(t1, (size_t)E * 1024);
        if ((s = bp.edge_1.run(lt, eng->d_w[20], t1, t0, ws, stream)) != CUBLAS_STATUS_SUCCESS) return s;
    }

    /* 7. Zero-atomic CSR edge -> atom sum */
    k_csr_atom_sum<T><<<TILE_N_MAX, 128, 0, stream>>>(
        sb.d_meta, sb.d_row_ptr, sb.d_norm, t0, sb.d_out
    );
    return CUBLAS_STATUS_SUCCESS;
}

extern "C" {

SlaeCudaEngine *slae_cuda_create(
    int device_id,
    int precision,
    const SlaeCudaWeightsDesc *weights,
    char *err_buf,
    size_t err_cap
) {
    int dev_count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&dev_count));
    if (dev_count <= 0 || device_id < 0 || device_id >= dev_count) {
        if (err_buf && err_cap > 0) {
            snprintf(err_buf, err_cap, "invalid CUDA device %d (count=%d)", device_id, dev_count);
        }
        return nullptr;
    }
    CUDA_CHECK(cudaSetDevice(device_id));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device_id));

    auto *eng = new SlaeCudaEngine();
    eng->device_id = device_id;
    int sm_num = prop.major * 10 + prop.minor;
    if (precision == SLAE_PREC_FP8 && sm_num < 89) {
        precision = (sm_num >= 80) ? SLAE_PREC_BF16 : ((sm_num >= 75) ? SLAE_PREC_FP16 : SLAE_PREC_FP32);
    }
    if (precision == SLAE_PREC_BF16 && sm_num < 80) {
        precision = (sm_num >= 75) ? SLAE_PREC_FP16 : SLAE_PREC_FP32;
    }
    if (precision == SLAE_PREC_TF32 && sm_num < 80) {
        precision = SLAE_PREC_FP32;
    }
    if (precision == SLAE_PREC_FP16 && sm_num < 70) {
        precision = SLAE_PREC_FP32;
    }
    eng->precision = precision;
    int max_te = 32768;
    if (const char *env_te = getenv("SLAE_CUDA_MAX_TILE_E")) {
        int parsed = atoi(env_te);
        if (parsed >= 4096 && parsed <= TILE_E_MAX) {
            max_te = parsed;
        }
    }
    eng->active_max_tile_e = max_te;
    snprintf(eng->device_name, sizeof(eng->device_name), "%s (sm_%d%d)", prop.name, prop.major, prop.minor);

    CUBLAS_CHECK(cublasLtCreate(&eng->lt));
    CUDA_CHECK(cudaStreamCreateWithFlags(&eng->stream_compute, cudaStreamNonBlocking));
    CUDA_CHECK(cudaStreamCreateWithFlags(&eng->stream_h2d, cudaStreamNonBlocking));
    CUDA_CHECK(cudaStreamCreateWithFlags(&eng->stream_d2h, cudaStreamNonBlocking));

    DeviceConstants dc{};
    dc.r_max = weights->r_max;
    dc.inv_rmax = 1.0f / weights->r_max;
    dc.poly_p = weights->poly_p;
    dc.bessel_prefactor = weights->bessel_prefactor;
    memcpy(dc.per_layer_cutoffs, weights->per_layer_cutoffs, sizeof(dc.per_layer_cutoffs));
    memcpy(dc.res_old, weights->res_old, sizeof(dc.res_old));
    memcpy(dc.res_new, weights->res_new, sizeof(dc.res_new));
    memcpy(dc.bessel_weights, weights->bessel_weights, sizeof(dc.bessel_weights));
    memcpy(dc.rb_mean, weights->rb_mean, sizeof(dc.rb_mean));
    memcpy(dc.rb_inv_std, weights->rb_inv_std, sizeof(dc.rb_inv_std));
    memcpy(dc.w3j1_diag, weights->w3j1_diag, sizeof(dc.w3j1_diag));
    CUDA_CHECK(cudaMemcpyToSymbol(c_meta, &dc, sizeof(dc)));

    bool use_bf16 = (eng->precision == SLAE_PREC_BF16 || eng->precision == SLAE_PREC_FP8);
    bool use_fp16 = (eng->precision == SLAE_PREC_FP16);
    bool use_fp8 = (eng->precision == SLAE_PREC_FP8);
    size_t elem_sz = (use_bf16 || use_fp16) ? 2 : sizeof(float);
    size_t vram = 0;

    auto alloc_dev = [&](void **ptr, size_t bytes) -> cudaError_t {
        vram += bytes;
        return cudaMalloc(ptr, bytes);
    };

    CUDA_CHECK(alloc_dev(&eng->d_cublas_ws, CUBLAS_WORKSPACE_BYTES));

    /* Upload weights */
    float h_scale_w[21]{};
    for (int i = 0; i < 21; ++i) {
        size_t n = (size_t)TENSOR_SHAPES[i][0] * (size_t)TENSOR_SHAPES[i][1];
        bool keep_f32 = (i <= 2) || (!use_bf16 && !use_fp16);
        if (keep_f32) {
            CUDA_CHECK(alloc_dev(&eng->d_w[i], n * sizeof(float)));
            CUDA_CHECK(cudaMemcpy(eng->d_w[i], weights->tensors[i], n * sizeof(float), cudaMemcpyHostToDevice));
        } else if (use_fp16) {
            std::vector<__half> tmp(n);
            for (size_t k = 0; k < n; ++k) tmp[k] = __float2half_rn(weights->tensors[i][k]);
            CUDA_CHECK(alloc_dev(&eng->d_w[i], n * sizeof(__half)));
            CUDA_CHECK(cudaMemcpy(eng->d_w[i], tmp.data(), n * sizeof(__half), cudaMemcpyHostToDevice));
        } else {
            std::vector<__nv_bfloat16> tmp(n);
            for (size_t k = 0; k < n; ++k) tmp[k] = __float2bfloat16_rn(weights->tensors[i][k]);
            CUDA_CHECK(alloc_dev(&eng->d_w[i], n * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMemcpy(eng->d_w[i], tmp.data(), n * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        }
        if (use_fp8 && is_fp8_tensor(i)) {
            float amax = 0.0f;
            for (size_t k = 0; k < n; ++k) amax = std::max(amax, std::fabs(weights->tensors[i][k]));
            float s = std::max(amax, 1e-6f) / FP8_E4M3_MAX;
            float inv_s = 1.0f / s;
            h_scale_w[i] = s;
            std::vector<__nv_fp8_e4m3> q(n);
            for (size_t k = 0; k < n; ++k) q[k] = __nv_fp8_e4m3(weights->tensors[i][k] * inv_s);
            CUDA_CHECK(alloc_dev((void **)&eng->d_w_fp8[i], n * sizeof(__nv_fp8_e4m3)));
            CUDA_CHECK(cudaMemcpy(eng->d_w_fp8[i], q.data(), n * sizeof(__nv_fp8_e4m3), cudaMemcpyHostToDevice));
        }
    }
    if (use_fp8) {
        CUDA_CHECK(alloc_dev((void **)&eng->d_scale_w, 21 * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(eng->d_scale_w, h_scale_w, 21 * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(alloc_dev((void **)&eng->d_amax_u32, sizeof(uint32_t)));
        CUDA_CHECK(cudaMemset(eng->d_amax_u32, 0, sizeof(uint32_t)));
        CUDA_CHECK(alloc_dev((void **)&eng->d_scale_a, sizeof(float)));
        CUDA_CHECK(alloc_dev((void **)&eng->d_inv_scale_a, sizeof(float)));
        float one = 1.0f;
        CUDA_CHECK(cudaMemcpy(eng->d_scale_a, &one, sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(eng->d_inv_scale_a, &one, sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(alloc_dev((void **)&eng->d_act_fp8, (size_t)TILE_E_MAX * 1216 * sizeof(__nv_fp8_e4m3)));
    }

    /* Shared compute buffers */
    CUDA_CHECK(alloc_dev((void **)&eng->d_sh, (size_t)TILE_E_MAX * 9 * sizeof(float)));
    CUDA_CHECK(alloc_dev((void **)&eng->d_emb, (size_t)TILE_E_MAX * 8 * sizeof(float)));
    CUDA_CHECK(alloc_dev((void **)&eng->d_cut0, (size_t)TILE_E_MAX * sizeof(float)));
    CUDA_CHECK(alloc_dev((void **)&eng->d_cut1, (size_t)TILE_E_MAX * sizeof(float)));
    CUDA_CHECK(alloc_dev((void **)&eng->d_cut2, (size_t)TILE_E_MAX * sizeof(float)));
    CUDA_CHECK(alloc_dev((void **)&eng->d_lat_fp32, (size_t)TILE_E_MAX * 1024 * sizeof(float)));
    CUDA_CHECK(alloc_dev((void **)&eng->d_env, (size_t)TILE_N_MAX * 9 * 64 * sizeof(float)));

    CUDA_CHECK(alloc_dev(&eng->d_tp0_g0, (size_t)TILE_E_MAX * 192 * elem_sz));
    CUDA_CHECK(alloc_dev(&eng->d_tp0_g1, (size_t)TILE_E_MAX * 3 * 256 * elem_sz));
    CUDA_CHECK(alloc_dev(&eng->d_tp0_g2, (size_t)TILE_E_MAX * 5 * 256 * elem_sz));
    CUDA_CHECK(alloc_dev(&eng->d_f0, (size_t)TILE_E_MAX * 64 * elem_sz));
    CUDA_CHECK(alloc_dev(&eng->d_f1, (size_t)TILE_E_MAX * 3 * 64 * elem_sz));
    CUDA_CHECK(alloc_dev(&eng->d_f2, (size_t)TILE_E_MAX * 5 * 64 * elem_sz));

    CUDA_CHECK(alloc_dev(&eng->d_buf_in, (size_t)TILE_E_MAX * 1216 * elem_sz));
    CUDA_CHECK(alloc_dev(&eng->d_t0, (size_t)TILE_E_MAX * 1024 * elem_sz));
    CUDA_CHECK(alloc_dev(&eng->d_t1, (size_t)TILE_E_MAX * 1024 * elem_sz));
    CUDA_CHECK(alloc_dev(&eng->d_w0, (size_t)TILE_E_MAX * 384 * elem_sz));
    CUDA_CHECK(alloc_dev(&eng->d_w1, (size_t)TILE_E_MAX * 192 * elem_sz));

    /* Double-buffered pinned host + device staging slots */
    for (int s = 0; s < 2; ++s) {
        SlotBuffers &sb = eng->slots[s];
        CUDA_CHECK(cudaHostAlloc(&sb.h_meta, 2 * sizeof(int), cudaHostAllocDefault));
        CUDA_CHECK(cudaHostAlloc(&sb.h_pos, (size_t)TILE_POS_MAX * 3 * sizeof(float), cudaHostAllocDefault));
        CUDA_CHECK(cudaHostAlloc(&sb.h_type, (size_t)TILE_POS_MAX * sizeof(uint8_t), cudaHostAllocDefault));
        CUDA_CHECK(cudaHostAlloc(&sb.h_row_ptr, (size_t)(TILE_N_MAX + 1) * sizeof(uint32_t), cudaHostAllocDefault));
        CUDA_CHECK(cudaHostAlloc(&sb.h_col_idx, (size_t)TILE_E_MAX * sizeof(uint32_t), cudaHostAllocDefault));
        CUDA_CHECK(cudaHostAlloc(&sb.h_center, (size_t)TILE_E_MAX * sizeof(uint32_t), cudaHostAllocDefault));
        CUDA_CHECK(cudaHostAlloc(&sb.h_norm, (size_t)TILE_N_MAX * sizeof(float), cudaHostAllocDefault));
        CUDA_CHECK(cudaHostAlloc(&sb.h_out, (size_t)TILE_N_MAX * 128 * sizeof(float), cudaHostAllocDefault));

        CUDA_CHECK(alloc_dev((void **)&sb.d_meta, 2 * sizeof(int)));
        CUDA_CHECK(alloc_dev((void **)&sb.d_pos, (size_t)TILE_POS_MAX * 3 * sizeof(float)));
        CUDA_CHECK(alloc_dev((void **)&sb.d_type, (size_t)TILE_POS_MAX * sizeof(uint8_t)));
        CUDA_CHECK(alloc_dev((void **)&sb.d_row_ptr, (size_t)(TILE_N_MAX + 1) * sizeof(uint32_t)));
        CUDA_CHECK(alloc_dev((void **)&sb.d_col_idx, (size_t)TILE_E_MAX * sizeof(uint32_t)));
        CUDA_CHECK(alloc_dev((void **)&sb.d_center, (size_t)TILE_E_MAX * sizeof(uint32_t)));
        CUDA_CHECK(alloc_dev((void **)&sb.d_norm, (size_t)TILE_N_MAX * sizeof(float)));
        CUDA_CHECK(alloc_dev((void **)&sb.d_out, (size_t)TILE_N_MAX * 128 * sizeof(float)));

        CUDA_CHECK(cudaEventCreateWithFlags(&sb.ev_h2d_done, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&sb.ev_compute_done, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&sb.ev_d2h_done, cudaEventDisableTiming));
    }

    eng->vram_bytes = vram;

    cudaDataType_t mlp_dt = use_fp16 ? CUDA_R_16F : (use_bf16 ? CUDA_R_16BF : CUDA_R_32F);
    cublasComputeType_t mlp_ct = (eng->precision == SLAE_PREC_TF32)
                                     ? CUBLAS_COMPUTE_32F_FAST_TF32
                                     : CUBLAS_COMPUTE_32F;

    for (int bi = 0; bi < NUM_BUCKETS; ++bi) {
        int E = BUCKET_E[bi];
        bool tune = (E == 16384 || E == 32768); /* Autotune primary L2 & max buckets */
        void *ws = tune ? eng->d_cublas_ws : nullptr;
        BucketPlans &bp = eng->buckets[bi];

        CUBLAS_CHECK(bp.lat0_1.init(eng->lt, mlp_ct, mlp_dt, mlp_dt, E, 256, 128, 128, 128, 256, nullptr, nullptr, false, eng->d_w[3], eng->d_t0, eng->d_t1, ws, eng->stream_compute));
        if (use_fp8) {
            CUBLAS_CHECK(bp.lat0_2.init(eng->lt, CUBLAS_COMPUTE_32F, CUDA_R_8F_E4M3, CUDA_R_16BF, E, 512, 256, 256, 256, 512, eng->d_scale_w + 4, eng->d_scale_a, true, eng->d_w_fp8[4], eng->d_act_fp8, eng->d_t0, ws, eng->stream_compute));
            CUBLAS_CHECK(bp.lat0_3.init(eng->lt, CUBLAS_COMPUTE_32F, CUDA_R_8F_E4M3, CUDA_R_16BF, E, 1024, 512, 512, 512, 1024, eng->d_scale_w + 5, eng->d_scale_a, true, eng->d_w_fp8[5], eng->d_act_fp8, eng->d_t1, ws, eng->stream_compute));
        } else {
            CUBLAS_CHECK(bp.lat0_2.init(eng->lt, mlp_ct, mlp_dt, mlp_dt, E, 512, 256, 256, 256, 512, nullptr, nullptr, false, eng->d_w[4], eng->d_t1, eng->d_t0, ws, eng->stream_compute));
            CUBLAS_CHECK(bp.lat0_3.init(eng->lt, mlp_ct, mlp_dt, mlp_dt, E, 1024, 512, 512, 512, 1024, nullptr, nullptr, false, eng->d_w[5], eng->d_t0, eng->d_t1, ws, eng->stream_compute));
        }
        CUBLAS_CHECK(bp.env0.init(eng->lt, mlp_ct, mlp_dt, mlp_dt, E, 384, 1024, 1216, 1024, 384, nullptr, nullptr, false, eng->d_w[6], eng->d_buf_in, eng->d_w0, ws, eng->stream_compute));

        CUBLAS_CHECK(bp.lin0_g0.init(eng->lt, mlp_ct, mlp_dt, mlp_dt, E, 64, 192, 192, 192, 64, nullptr, nullptr, false, eng->d_w[7], eng->d_tp0_g0, eng->d_f0, ws, eng->stream_compute));
        CUBLAS_CHECK(bp.lin0_g1.init(eng->lt, mlp_ct, mlp_dt, mlp_dt, E * 3, 64, 256, 256, 256, 64, nullptr, nullptr, false, eng->d_w[8], eng->d_tp0_g1, eng->d_f1, ws, eng->stream_compute));
        CUBLAS_CHECK(bp.lin0_g2.init(eng->lt, mlp_ct, mlp_dt, mlp_dt, E * 5, 64, 256, 256, 256, 64, nullptr, nullptr, false, eng->d_w[9], eng->d_tp0_g2, eng->d_f2, ws, eng->stream_compute));

        if (use_fp8) {
            CUBLAS_CHECK(bp.lat1_0.init(eng->lt, CUBLAS_COMPUTE_32F, CUDA_R_8F_E4M3, CUDA_R_16BF, E, 1024, 1216, 1216, 1216, 1024, eng->d_scale_w + 10, eng->d_scale_a, true, eng->d_w_fp8[10], eng->d_act_fp8, eng->d_t0, ws, eng->stream_compute));
            CUBLAS_CHECK(bp.lat1_1.init(eng->lt, CUBLAS_COMPUTE_32F, CUDA_R_8F_E4M3, CUDA_R_16BF, E, 1024, 1024, 1024, 1024, 1024, eng->d_scale_w + 11, eng->d_scale_a, true, eng->d_w_fp8[11], eng->d_act_fp8, eng->d_t1, ws, eng->stream_compute));
            CUBLAS_CHECK(bp.lat1_2.init(eng->lt, CUBLAS_COMPUTE_32F, CUDA_R_8F_E4M3, CUDA_R_16BF, E, 1024, 1024, 1024, 1024, 1024, eng->d_scale_w + 12, eng->d_scale_a, true, eng->d_w_fp8[12], eng->d_act_fp8, eng->d_t0, nullptr, eng->stream_compute));
            CUBLAS_CHECK(bp.lat1_3.init(eng->lt, CUBLAS_COMPUTE_32F, CUDA_R_8F_E4M3, CUDA_R_16BF, E, 1024, 1024, 1024, 1024, 1024, eng->d_scale_w + 13, eng->d_scale_a, true, eng->d_w_fp8[13], eng->d_act_fp8, eng->d_t1, nullptr, eng->stream_compute));
            if (tune) {
                bp.lat1_2.algo = bp.lat1_1.algo;
                bp.lat1_3.algo = bp.lat1_1.algo;
            }
        } else {
            CUBLAS_CHECK(bp.lat1_0.init(eng->lt, mlp_ct, mlp_dt, mlp_dt, E, 1024, 1216, 1216, 1216, 1024, nullptr, nullptr, false, eng->d_w[10], eng->d_buf_in, eng->d_t0, ws, eng->stream_compute));
            CUBLAS_CHECK(bp.lat1_1.init(eng->lt, mlp_ct, mlp_dt, mlp_dt, E, 1024, 1024, 1024, 1024, 1024, nullptr, nullptr, false, eng->d_w[11], eng->d_t0, eng->d_t1, ws, eng->stream_compute));
            CUBLAS_CHECK(bp.lat1_2.init(eng->lt, mlp_ct, mlp_dt, mlp_dt, E, 1024, 1024, 1024, 1024, 1024));
            CUBLAS_CHECK(bp.lat1_3.init(eng->lt, mlp_ct, mlp_dt, mlp_dt, E, 1024, 1024, 1024, 1024, 1024));
            if (tune) {
                bp.lat1_2.algo = bp.lat1_1.algo;
                bp.lat1_3.algo = bp.lat1_1.algo;
            }
        }
        CUBLAS_CHECK(bp.env1.init(eng->lt, mlp_ct, mlp_dt, mlp_dt, E, 192, 1024, 1216, 1024, 192, nullptr, nullptr, false, eng->d_w[14], eng->d_buf_in, eng->d_w1, ws, eng->stream_compute));

        if (use_fp8) {
            CUBLAS_CHECK(bp.final_0.init(eng->lt, CUBLAS_COMPUTE_32F, CUDA_R_8F_E4M3, CUDA_R_16BF, E, 1024, 1216, 1216, 1216, 1024, eng->d_scale_w + 15, eng->d_scale_a, true));
            CUBLAS_CHECK(bp.final_1.init(eng->lt, CUBLAS_COMPUTE_32F, CUDA_R_8F_E4M3, CUDA_R_16BF, E, 1024, 1024, 1024, 1024, 1024, eng->d_scale_w + 16, eng->d_scale_a, true));
            CUBLAS_CHECK(bp.final_2.init(eng->lt, CUBLAS_COMPUTE_32F, CUDA_R_8F_E4M3, CUDA_R_16BF, E, 1024, 1024, 1024, 1024, 1024, eng->d_scale_w + 17, eng->d_scale_a, true));
            CUBLAS_CHECK(bp.final_3.init(eng->lt, CUBLAS_COMPUTE_32F, CUDA_R_8F_E4M3, CUDA_R_16BF, E, 1024, 1024, 1024, 1024, 1024, eng->d_scale_w + 18, eng->d_scale_a, true));
            CUBLAS_CHECK(bp.edge_0.init(eng->lt, CUBLAS_COMPUTE_32F, CUDA_R_8F_E4M3, CUDA_R_16BF, E, 1024, 1024, 1024, 1024, 1024, eng->d_scale_w + 19, eng->d_scale_a, true));
            if (tune) {
                bp.final_0.algo = bp.lat1_0.algo;
                bp.final_1.algo = bp.lat1_1.algo;
                bp.final_2.algo = bp.lat1_1.algo;
                bp.final_3.algo = bp.lat1_1.algo;
                bp.edge_0.algo = bp.lat1_1.algo;
            }
        } else {
            CUBLAS_CHECK(bp.final_0.init(eng->lt, mlp_ct, mlp_dt, mlp_dt, E, 1024, 1216, 1216, 1216, 1024));
            CUBLAS_CHECK(bp.final_1.init(eng->lt, mlp_ct, mlp_dt, mlp_dt, E, 1024, 1024, 1024, 1024, 1024));
            CUBLAS_CHECK(bp.final_2.init(eng->lt, mlp_ct, mlp_dt, mlp_dt, E, 1024, 1024, 1024, 1024, 1024));
            CUBLAS_CHECK(bp.final_3.init(eng->lt, mlp_ct, mlp_dt, mlp_dt, E, 1024, 1024, 1024, 1024, 1024));
            CUBLAS_CHECK(bp.edge_0.init(eng->lt, mlp_ct, mlp_dt, mlp_dt, E, 1024, 1024, 1024, 1024, 1024));
            if (tune) {
                bp.final_0.algo = bp.lat1_0.algo;
                bp.final_1.algo = bp.lat1_1.algo;
                bp.final_2.algo = bp.lat1_1.algo;
                bp.final_3.algo = bp.lat1_1.algo;
                bp.edge_0.algo = bp.lat1_1.algo;
            }
        }
        CUBLAS_CHECK(bp.edge_1.init(eng->lt, mlp_ct, mlp_dt, mlp_dt, E, 128, 1024, 1024, 1024, 128, nullptr, nullptr, false, eng->d_w[20], eng->d_t1, eng->d_t0, ws, eng->stream_compute));

        for (int s = 0; s < 2; ++s) {
            cudaGraph_t graph = nullptr;
            CUDA_CHECK(cudaStreamBeginCapture(eng->stream_compute, cudaStreamCaptureModeRelaxed));
            cublasStatus_t cs = use_fp8
                ? enqueue_pass_typed<__nv_bfloat16, true>(eng, s, bi, eng->stream_compute)
                : (use_fp16
                    ? enqueue_pass_typed<__half, false>(eng, s, bi, eng->stream_compute)
                    : (use_bf16
                        ? enqueue_pass_typed<__nv_bfloat16, false>(eng, s, bi, eng->stream_compute)
                        : enqueue_pass_typed<float, false>(eng, s, bi, eng->stream_compute)));
            cudaError_t ce = cudaStreamEndCapture(eng->stream_compute, &graph);
            if (cs == CUBLAS_STATUS_SUCCESS && ce == cudaSuccess && graph != nullptr) {
                cudaError_t ie = cudaGraphInstantiate(&bp.graph_exec[s], graph, 0);
                cudaGraphDestroy(graph);
                if (ie != cudaSuccess) bp.graph_exec[s] = nullptr;
            } else {
                if (graph) cudaGraphDestroy(graph);
                bp.graph_exec[s] = nullptr;
            }
        }
    }

    if (const char *prof = getenv("SLAE_CUDA_PROFILE"); prof && strcmp(prof, "1") == 0) {
        int p_bi = NUM_BUCKETS - 1;
        for (int bi = 0; bi < NUM_BUCKETS; ++bi) {
            if (eng->active_max_tile_e <= BUCKET_E[bi]) { p_bi = bi; break; }
        }
        fprintf(stderr, "[SLAE_CUDA_PROFILE] dev=%s prec=%d active_max_tile_e=%d vram=%.1fMB graphs=[",
                eng->device_name, eng->precision, eng->active_max_tile_e, eng->vram_bytes / 1e6);
        for (int bi = 0; bi < NUM_BUCKETS; ++bi) {
            fprintf(stderr, "%s%d:%d", bi ? " " : "", BUCKET_E[bi], eng->buckets[bi].graph_exec[0] != nullptr ? 1 : 0);
        }
        fprintf(stderr, "]\n");
        /* Time 5 launches of the active max bucket graph */
        int E = BUCKET_E[p_bi];
        int h_m[2] = {512, E};
        cudaMemcpy(eng->slots[0].d_meta, h_m, sizeof(h_m), cudaMemcpyHostToDevice);
        cudaMemset(eng->slots[0].d_row_ptr, 0, (size_t)(TILE_N_MAX + 1) * sizeof(uint32_t));
        cudaMemset(eng->slots[0].d_col_idx, 0, (size_t)E * sizeof(uint32_t));
        cudaMemset(eng->slots[0].d_center, 0, (size_t)E * sizeof(uint32_t));
        cudaEvent_t ev0, ev1;
        cudaEventCreate(&ev0);
        cudaEventCreate(&ev1);
        for (int w = 0; w < 2; ++w) {
            if (eng->buckets[p_bi].graph_exec[0]) {
                cudaGraphLaunch(eng->buckets[p_bi].graph_exec[0], eng->stream_compute);
            }
        }
        cudaStreamSynchronize(eng->stream_compute);
        cudaEventRecord(ev0, eng->stream_compute);
        constexpr int NREP = 10;
        for (int r = 0; r < NREP; ++r) {
            if (eng->buckets[p_bi].graph_exec[0]) {
                cudaGraphLaunch(eng->buckets[p_bi].graph_exec[0], eng->stream_compute);
            } else {
                use_fp8 ? enqueue_pass_typed<__nv_bfloat16, true>(eng, 0, p_bi, eng->stream_compute)
                        : (use_fp16 ? enqueue_pass_typed<__half, false>(eng, 0, p_bi, eng->stream_compute)
                                    : (use_bf16 ? enqueue_pass_typed<__nv_bfloat16, false>(eng, 0, p_bi, eng->stream_compute)
                                                : enqueue_pass_typed<float, false>(eng, 0, p_bi, eng->stream_compute)));
            }
        }
        cudaEventRecord(ev1, eng->stream_compute);
        cudaEventSynchronize(ev1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ev0, ev1);
        float per_tile_ms = ms / NREP;
        double eff_tflops = ((double)E * 22.8e6) / (per_tile_ms * 1e-3 * 1e12);
        fprintf(stderr, "[SLAE_CUDA_PROFILE] bucket E=%d: %.3f ms/tile -> %.1f eff TFLOPs (graph_only)\n",
                E, per_tile_ms, eff_tflops);
        cudaEventDestroy(ev0);
        cudaEventDestroy(ev1);
    }

    return eng;
}

void slae_cuda_destroy(SlaeCudaEngine *eng) {
    if (!eng) return;
    cudaSetDevice(eng->device_id);
    cudaDeviceSynchronize();
    for (int bi = 0; bi < NUM_BUCKETS; ++bi) eng->buckets[bi].destroy();
    for (int s = 0; s < 2; ++s) {
        SlotBuffers &sb = eng->slots[s];
        if (sb.h_meta) cudaFreeHost(sb.h_meta);
        if (sb.h_pos) cudaFreeHost(sb.h_pos);
        if (sb.h_type) cudaFreeHost(sb.h_type);
        if (sb.h_row_ptr) cudaFreeHost(sb.h_row_ptr);
        if (sb.h_col_idx) cudaFreeHost(sb.h_col_idx);
        if (sb.h_center) cudaFreeHost(sb.h_center);
        if (sb.h_norm) cudaFreeHost(sb.h_norm);
        if (sb.h_out) cudaFreeHost(sb.h_out);
        if (sb.d_meta) cudaFree(sb.d_meta);
        if (sb.d_pos) cudaFree(sb.d_pos);
        if (sb.d_type) cudaFree(sb.d_type);
        if (sb.d_row_ptr) cudaFree(sb.d_row_ptr);
        if (sb.d_col_idx) cudaFree(sb.d_col_idx);
        if (sb.d_center) cudaFree(sb.d_center);
        if (sb.d_norm) cudaFree(sb.d_norm);
        if (sb.d_out) cudaFree(sb.d_out);
        if (sb.ev_h2d_done) cudaEventDestroy(sb.ev_h2d_done);
        if (sb.ev_compute_done) cudaEventDestroy(sb.ev_compute_done);
        if (sb.ev_d2h_done) cudaEventDestroy(sb.ev_d2h_done);
    }
    for (int i = 0; i < 21; ++i) {
        if (eng->d_w[i]) cudaFree(eng->d_w[i]);
        if (eng->d_w_fp8[i]) cudaFree(eng->d_w_fp8[i]);
    }
    if (eng->d_scale_w) cudaFree(eng->d_scale_w);
    if (eng->d_amax_u32) cudaFree(eng->d_amax_u32);
    if (eng->d_scale_a) cudaFree(eng->d_scale_a);
    if (eng->d_inv_scale_a) cudaFree(eng->d_inv_scale_a);
    if (eng->d_act_fp8) cudaFree(eng->d_act_fp8);
    if (eng->d_sh) cudaFree(eng->d_sh);
    if (eng->d_emb) cudaFree(eng->d_emb);
    if (eng->d_cut0) cudaFree(eng->d_cut0);
    if (eng->d_cut1) cudaFree(eng->d_cut1);
    if (eng->d_cut2) cudaFree(eng->d_cut2);
    if (eng->d_lat_fp32) cudaFree(eng->d_lat_fp32);
    if (eng->d_env) cudaFree(eng->d_env);
    if (eng->d_tp0_g0) cudaFree(eng->d_tp0_g0);
    if (eng->d_tp0_g1) cudaFree(eng->d_tp0_g1);
    if (eng->d_tp0_g2) cudaFree(eng->d_tp0_g2);
    if (eng->d_f0) cudaFree(eng->d_f0);
    if (eng->d_f1) cudaFree(eng->d_f1);
    if (eng->d_f2) cudaFree(eng->d_f2);
    if (eng->d_buf_in) cudaFree(eng->d_buf_in);
    if (eng->d_t0) cudaFree(eng->d_t0);
    if (eng->d_t1) cudaFree(eng->d_t1);
    if (eng->d_w0) cudaFree(eng->d_w0);
    if (eng->d_w1) cudaFree(eng->d_w1);
    if (eng->d_cublas_ws) cudaFree(eng->d_cublas_ws);
    if (eng->stream_compute) cudaStreamDestroy(eng->stream_compute);
    if (eng->stream_h2d) cudaStreamDestroy(eng->stream_h2d);
    if (eng->stream_d2h) cudaStreamDestroy(eng->stream_d2h);
    if (eng->lt) cublasLtDestroy(eng->lt);
    delete eng;
}

const char *slae_cuda_device_name(const SlaeCudaEngine *eng) { return eng ? eng->device_name : ""; }
int slae_cuda_resolved_precision(const SlaeCudaEngine *eng) { return eng ? eng->precision : SLAE_PREC_FP32; }
int slae_cuda_max_tile_edges(const SlaeCudaEngine *eng) { return eng ? eng->active_max_tile_e : 32768; }
int slae_cuda_max_tile_atoms(const SlaeCudaEngine *) { return TILE_N_MAX; }
size_t slae_cuda_vram_bytes(const SlaeCudaEngine *eng) { return eng ? eng->vram_bytes : 0; }

int slae_cuda_submit_tile(
    SlaeCudaEngine *eng,
    int slot,
    int n_atoms,
    int n_edges,
    const float *pos_xyz,
    const uint8_t *atom_type,
    const uint32_t *row_ptr,
    const uint32_t *col_idx,
    const uint32_t *edge_center,
    const float *node_norm,
    int n_pos_total
) {
    if (!eng || slot < 0 || slot > 1 || n_atoms <= 0 || n_atoms > TILE_N_MAX ||
        n_edges <= 0 || n_edges > TILE_E_MAX || n_pos_total > TILE_POS_MAX) {
        return -1;
    }
    CUDA_CHECK_INT(cudaSetDevice(eng->device_id));

    int b_idx = NUM_BUCKETS - 1;
    for (int i = 0; i < NUM_BUCKETS; ++i) {
        if (n_edges <= BUCKET_E[i]) {
            b_idx = i;
            break;
        }
    }

    SlotBuffers &sb = eng->slots[slot];
    if (sb.in_flight) {
        CUDA_CHECK_INT(cudaEventSynchronize(sb.ev_d2h_done));
        sb.in_flight = false;
    }

    sb.h_meta[0] = n_atoms;
    sb.h_meta[1] = n_edges;
    memcpy(sb.h_pos, pos_xyz, (size_t)n_pos_total * 3 * sizeof(float));
    memcpy(sb.h_type, atom_type, (size_t)n_pos_total * sizeof(uint8_t));
    memcpy(sb.h_row_ptr, row_ptr, (size_t)(n_atoms + 1) * sizeof(uint32_t));
    memcpy(sb.h_col_idx, col_idx, (size_t)n_edges * sizeof(uint32_t));
    memcpy(sb.h_center, edge_center, (size_t)n_edges * sizeof(uint32_t));
    memcpy(sb.h_norm, node_norm, (size_t)n_atoms * sizeof(float));

    CUDA_CHECK_INT(cudaMemcpyAsync(sb.d_meta, sb.h_meta, 2 * sizeof(int), cudaMemcpyHostToDevice, eng->stream_h2d));
    CUDA_CHECK_INT(cudaMemcpyAsync(sb.d_pos, sb.h_pos, (size_t)n_pos_total * 3 * sizeof(float), cudaMemcpyHostToDevice, eng->stream_h2d));
    CUDA_CHECK_INT(cudaMemcpyAsync(sb.d_type, sb.h_type, (size_t)n_pos_total * sizeof(uint8_t), cudaMemcpyHostToDevice, eng->stream_h2d));
    CUDA_CHECK_INT(cudaMemcpyAsync(sb.d_row_ptr, sb.h_row_ptr, (size_t)(n_atoms + 1) * sizeof(uint32_t), cudaMemcpyHostToDevice, eng->stream_h2d));
    CUDA_CHECK_INT(cudaMemcpyAsync(sb.d_col_idx, sb.h_col_idx, (size_t)n_edges * sizeof(uint32_t), cudaMemcpyHostToDevice, eng->stream_h2d));
    CUDA_CHECK_INT(cudaMemcpyAsync(sb.d_center, sb.h_center, (size_t)n_edges * sizeof(uint32_t), cudaMemcpyHostToDevice, eng->stream_h2d));
    CUDA_CHECK_INT(cudaMemcpyAsync(sb.d_norm, sb.h_norm, (size_t)n_atoms * sizeof(float), cudaMemcpyHostToDevice, eng->stream_h2d));
    CUDA_CHECK_INT(cudaEventRecord(sb.ev_h2d_done, eng->stream_h2d));

    CUDA_CHECK_INT(cudaStreamWaitEvent(eng->stream_compute, sb.ev_h2d_done, 0));
    BucketPlans &bp = eng->buckets[b_idx];
    if (bp.graph_exec[slot]) {
        CUDA_CHECK_INT(cudaGraphLaunch(bp.graph_exec[slot], eng->stream_compute));
    } else {
        bool use_fp8 = (eng->precision == SLAE_PREC_FP8);
        bool use_fp16 = (eng->precision == SLAE_PREC_FP16);
        bool use_bf16 = (eng->precision == SLAE_PREC_BF16);
        cublasStatus_t cs = use_fp8
            ? enqueue_pass_typed<__nv_bfloat16, true>(eng, slot, b_idx, eng->stream_compute)
            : (use_fp16
                ? enqueue_pass_typed<__half, false>(eng, slot, b_idx, eng->stream_compute)
                : (use_bf16
                    ? enqueue_pass_typed<__nv_bfloat16, false>(eng, slot, b_idx, eng->stream_compute)
                    : enqueue_pass_typed<float, false>(eng, slot, b_idx, eng->stream_compute)));
        if (cs != CUBLAS_STATUS_SUCCESS) return (int)cs;
    }
    CUDA_CHECK_INT(cudaEventRecord(sb.ev_compute_done, eng->stream_compute));

    CUDA_CHECK_INT(cudaStreamWaitEvent(eng->stream_d2h, sb.ev_compute_done, 0));
    CUDA_CHECK_INT(cudaMemcpyAsync(sb.h_out, sb.d_out, (size_t)n_atoms * 128 * sizeof(float), cudaMemcpyDeviceToHost, eng->stream_d2h));
    CUDA_CHECK_INT(cudaEventRecord(sb.ev_d2h_done, eng->stream_d2h));
    sb.in_flight = true;
    return 0;
}

int slae_cuda_finish_tile(
    SlaeCudaEngine *eng,
    int slot,
    int n_atoms,
    float *atom_emb_out
) {
    if (!eng || slot < 0 || slot > 1) return -1;
    SlotBuffers &sb = eng->slots[slot];
    if (sb.in_flight) {
        CUDA_CHECK_INT(cudaEventSynchronize(sb.ev_d2h_done));
        sb.in_flight = false;
    }
    memcpy(atom_emb_out, sb.h_out, (size_t)n_atoms * 128 * sizeof(float));
    return 0;
}

int slae_cuda_test_gemm(
    int device_id,
    int precision,
    int M, int N, int K,
    const float *A_mk,
    const float *B_nk,
    float *C_mn
) {
    CUDA_CHECK_INT(cudaSetDevice(device_id));
    cublasLtHandle_t lt = nullptr;
    if (cublasLtCreate(&lt) != CUBLAS_STATUS_SUCCESS) return -2;
    bool use_bf16 = (precision == SLAE_PREC_BF16);
    bool use_fp16 = (precision == SLAE_PREC_FP16);
    cudaDataType_t dt = use_fp16 ? CUDA_R_16F : (use_bf16 ? CUDA_R_16BF : CUDA_R_32F);
    cublasComputeType_t ct = (precision == SLAE_PREC_TF32) ? CUBLAS_COMPUTE_32F_FAST_TF32 : CUBLAS_COMPUTE_32F;

    void *dA = nullptr, *dB = nullptr, *dC = nullptr, *ws = nullptr;
    CUDA_CHECK_INT(cudaMalloc(&ws, CUBLAS_WORKSPACE_BYTES));
    if (use_fp16) {
        std::vector<__half> hA((size_t)M * K), hB((size_t)N * K), hC((size_t)M * N);
        for (size_t i = 0; i < hA.size(); ++i) hA[i] = __float2half_rn(A_mk[i]);
        for (size_t i = 0; i < hB.size(); ++i) hB[i] = __float2half_rn(B_nk[i]);
        CUDA_CHECK_INT(cudaMalloc(&dA, hA.size() * 2));
        CUDA_CHECK_INT(cudaMalloc(&dB, hB.size() * 2));
        CUDA_CHECK_INT(cudaMalloc(&dC, hC.size() * 2));
        CUDA_CHECK_INT(cudaMemcpy(dA, hA.data(), hA.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK_INT(cudaMemcpy(dB, hB.data(), hB.size() * 2, cudaMemcpyHostToDevice));
        GemmPlan p;
        cublasStatus_t s = p.init(lt, ct, dt, dt, M, N, K, K, K, N);
        if (s == CUBLAS_STATUS_SUCCESS) s = p.run(lt, dB, dA, dC, ws, 0);
        CUDA_CHECK_INT(cudaDeviceSynchronize());
        CUDA_CHECK_INT(cudaMemcpy(hC.data(), dC, hC.size() * 2, cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < hC.size(); ++i) C_mn[i] = __half2float(hC[i]);
        p.destroy();
    } else if (use_bf16) {
        std::vector<__nv_bfloat16> hA((size_t)M * K), hB((size_t)N * K), hC((size_t)M * N);
        for (size_t i = 0; i < hA.size(); ++i) hA[i] = __float2bfloat16_rn(A_mk[i]);
        for (size_t i = 0; i < hB.size(); ++i) hB[i] = __float2bfloat16_rn(B_nk[i]);
        CUDA_CHECK_INT(cudaMalloc(&dA, hA.size() * 2));
        CUDA_CHECK_INT(cudaMalloc(&dB, hB.size() * 2));
        CUDA_CHECK_INT(cudaMalloc(&dC, hC.size() * 2));
        CUDA_CHECK_INT(cudaMemcpy(dA, hA.data(), hA.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK_INT(cudaMemcpy(dB, hB.data(), hB.size() * 2, cudaMemcpyHostToDevice));
        GemmPlan p;
        cublasStatus_t s = p.init(lt, ct, dt, dt, M, N, K, K, K, N);
        if (s == CUBLAS_STATUS_SUCCESS) s = p.run(lt, dB, dA, dC, ws, 0);
        CUDA_CHECK_INT(cudaDeviceSynchronize());
        CUDA_CHECK_INT(cudaMemcpy(hC.data(), dC, hC.size() * 2, cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < hC.size(); ++i) C_mn[i] = __bfloat162float(hC[i]);
        p.destroy();
    } else {
        CUDA_CHECK_INT(cudaMalloc(&dA, (size_t)M * K * 4));
        CUDA_CHECK_INT(cudaMalloc(&dB, (size_t)N * K * 4));
        CUDA_CHECK_INT(cudaMalloc(&dC, (size_t)M * N * 4));
        CUDA_CHECK_INT(cudaMemcpy(dA, A_mk, (size_t)M * K * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK_INT(cudaMemcpy(dB, B_nk, (size_t)N * K * 4, cudaMemcpyHostToDevice));
        GemmPlan p;
        cublasStatus_t s = p.init(lt, ct, dt, dt, M, N, K, K, K, N);
        if (s == CUBLAS_STATUS_SUCCESS) s = p.run(lt, dB, dA, dC, ws, 0);
        CUDA_CHECK_INT(cudaDeviceSynchronize());
        CUDA_CHECK_INT(cudaMemcpy(C_mn, dC, (size_t)M * N * 4, cudaMemcpyDeviceToHost));
        p.destroy();
    }
    cudaFree(dA); cudaFree(dB); cudaFree(dC); cudaFree(ws);
    cublasLtDestroy(lt);
    return 0;
}

} /* extern "C" */
