#include "esm2_cuda.h"

#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#ifdef FASTBIO_EXACT_TUNE
#include <fastbio_probe.cuh>
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>
#include <vector>

using namespace nvcuda;

static constexpr size_t ESM2_CUBLAS_WS_BYTES = 32ull * 1024ull * 1024ull;
static constexpr int ESM2_MAX_SEQS = 256;
static constexpr int ESM2_MAX_ROPE_POS = 8192;
static constexpr int ESM2_MASK_IDX = 32;

#define ESM2_CUDA_RET_NULL(call)                                                               \
    do {                                                                                       \
        cudaError_t _e = (call);                                                               \
        if (_e != cudaSuccess) {                                                               \
            if (err_buf && err_cap > 0) {                                                      \
                snprintf(err_buf, err_cap, "CUDA error at %s:%d: %s", __FILE__, __LINE__,      \
                         cudaGetErrorString(_e));                                              \
            }                                                                                  \
            return nullptr;                                                                    \
        }                                                                                      \
    } while (0)

#define ESM2_CUBLAS_RET_NULL(call)                                                             \
    do {                                                                                       \
        cublasStatus_t _s = (call);                                                            \
        if (_s != CUBLAS_STATUS_SUCCESS) {                                                     \
            if (err_buf && err_cap > 0) {                                                      \
                snprintf(err_buf, err_cap, "cuBLASLt error %d at %s:%d", (int)_s, __FILE__,    \
                         __LINE__);                                                            \
            }                                                                                  \
            return nullptr;                                                                    \
        }                                                                                      \
    } while (0)

#define ESM2_CUDA_RET_INT(call)                                                                \
    do {                                                                                       \
        cudaError_t _e = (call);                                                               \
        if (_e != cudaSuccess) {                                                               \
            fprintf(stderr, "ESM2 CUDA error at %s:%d: %s\n", __FILE__, __LINE__,              \
                    cudaGetErrorString(_e));                                                   \
            return (int)_e;                                                                    \
        }                                                                                      \
    } while (0)

template <typename T>
__device__ __forceinline__ float d_to_f32(T v);
template <>
__device__ __forceinline__ float d_to_f32<float>(float v) { return v; }
template <>
__device__ __forceinline__ float d_to_f32<__half>(__half v) { return __half2float(v); }
template <>
__device__ __forceinline__ float d_to_f32<__nv_bfloat16>(__nv_bfloat16 v) { return __bfloat162float(v); }

template <typename T>
__device__ __forceinline__ T d_from_f32(float v);
template <>
__device__ __forceinline__ float d_from_f32<float>(float v) { return v; }
template <>
__device__ __forceinline__ __half d_from_f32<__half>(float v) { return __float2half_rn(v); }
template <>
__device__ __forceinline__ __nv_bfloat16 d_from_f32<__nv_bfloat16>(float v) { return __float2bfloat16_rn(v); }

static inline float host_u16_f16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x03ffu;
    uint32_t u;
    if (exp == 0) {
        if (mant == 0) {
            u = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x03ffu;
            u = sign | ((exp + 127 - 15) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        u = sign | 0x7f800000u | (mant << 13);
    } else {
        u = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

__device__ __forceinline__ float block_reduce_sum_256(float val, float *s_warp) {
    int tid = threadIdx.x;
    for (int off = 16; off > 0; off >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, off);
    }
    int wid = tid >> 5;
    int lane = tid & 31;
    if (lane == 0) s_warp[wid] = val;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? s_warp[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) {
            v += __shfl_down_sync(0xffffffffu, v, off);
        }
        if (lane == 0) s_warp[0] = v;
    }
    __syncthreads();
    return s_warp[0];
}

/* -------------------------------------------------------------------------- */
/* Kernels: Embed+LN0, Residual+Bias+LN, QKV Bias+Scale+RoPE, Bias+GELU(erf)  */
/* -------------------------------------------------------------------------- */

template <typename T>
__global__ void k_esm2_embed_and_ln0(
    const int *__restrict__ d_meta,
    const int32_t *__restrict__ tok_ids,
    const float *__restrict__ tok_scale,
    const float *__restrict__ embed_f32,
    const float *__restrict__ ln0_w,
    const float *__restrict__ ln0_b,
    float *__restrict__ x_f32,
    T *__restrict__ norm_out,
    int D,
    float eps,
    int token_dropout
) {
    int t = blockIdx.x;
    int tid = threadIdx.x;
    int T_real = d_meta[0];

    float *xo = x_f32 + (size_t)t * D;
    T *no = norm_out + (size_t)t * D;

    if (t >= T_real) {
        for (int j = tid; j < D; j += blockDim.x) {
            xo[j] = 0.0f;
            no[j] = d_from_f32<T>(0.0f);
        }
        return;
    }

    int id = tok_ids[t];
    float sc = (token_dropout && id == ESM2_MASK_IDX) ? 0.0f : tok_scale[t];
    const float *emb = embed_f32 + (size_t)id * D;

    __shared__ float s_warp[8];
    float sum = 0.0f;
    for (int j = tid; j < D; j += blockDim.x) {
        float v = emb[j] * sc;
        xo[j] = v;
        sum += v;
    }
    float mean = block_reduce_sum_256(sum, s_warp) / (float)D;

    float var_acc = 0.0f;
    for (int j = tid; j < D; j += blockDim.x) {
        float diff = xo[j] - mean;
        var_acc += diff * diff;
    }
    float inv_std = rsqrtf(block_reduce_sum_256(var_acc, s_warp) / (float)D + eps);

    for (int j = tid; j < D; j += blockDim.x) {
        float y = (xo[j] - mean) * inv_std * ln0_w[j] + ln0_b[j];
        no[j] = d_from_f32<T>(y);
    }
}

template <typename T>
__global__ void k_esm2_add_bias_ln(
    const int *__restrict__ d_meta,
    float *__restrict__ x_f32,
    const T *__restrict__ delta,
    const float *__restrict__ proj_bias,
    const float *__restrict__ ln_w,
    const float *__restrict__ ln_b,
    T *__restrict__ norm_out_t,
    float *__restrict__ norm_out_f32,
    int D,
    float eps
) {
    int t = blockIdx.x;
    int tid = threadIdx.x;
    int T_real = d_meta[0];

    float *xo = x_f32 + (size_t)t * D;
    if (t >= T_real) {
        if (norm_out_t) {
            T *no = norm_out_t + (size_t)t * D;
            for (int j = tid; j < D; j += blockDim.x) no[j] = d_from_f32<T>(0.0f);
        }
        return;
    }

    const T *dl = delta + (size_t)t * D;
    __shared__ float s_warp[8];
    float sum = 0.0f;
    for (int j = tid; j < D; j += blockDim.x) {
        float v = xo[j] + d_to_f32(dl[j]) + proj_bias[j];
        xo[j] = v;
        sum += v;
    }
    float mean = block_reduce_sum_256(sum, s_warp) / (float)D;

    float var_acc = 0.0f;
    for (int j = tid; j < D; j += blockDim.x) {
        float diff = xo[j] - mean;
        var_acc += diff * diff;
    }
    float inv_std = rsqrtf(block_reduce_sum_256(var_acc, s_warp) / (float)D + eps);

    if (norm_out_t) {
        T *no = norm_out_t + (size_t)t * D;
        for (int j = tid; j < D; j += blockDim.x) {
            no[j] = d_from_f32<T>((xo[j] - mean) * inv_std * ln_w[j] + ln_b[j]);
        }
    }
    if (norm_out_f32) {
        float *no = norm_out_f32 + (size_t)t * D;
        for (int j = tid; j < D; j += blockDim.x) {
            no[j] = (xo[j] - mean) * inv_std * ln_w[j] + ln_b[j];
        }
    }
}

/* Fused QKV bias + Q scaling (1/sqrt(head_dim)) + exact ESM2 half-split RoPE on Q and K */
template <typename T>
__global__ void k_esm2_qkv_bias_rope(
    const int *__restrict__ d_meta,
    const int32_t *__restrict__ tok_pos,
    const float *__restrict__ rope_cos, /* [max_pos, head_dim/2] */
    const float *__restrict__ rope_sin, /* [max_pos, head_dim/2] */
    const float *__restrict__ qkv_bias, /* [3 * D] */
    T *__restrict__ qkv,                /* [T_bucket, 3 * D] */
    int H,
    int head_dim,
    float q_scale
) {
    int t = blockIdx.x;
    if (t >= d_meta[0]) return;

    int D = H * head_dim;
    int half_d = head_dim >> 1;
    int pos = tok_pos[t];
    if (pos >= ESM2_MAX_ROPE_POS) pos = ESM2_MAX_ROPE_POS - 1;

    const float *c_row = rope_cos + (size_t)pos * half_d;
    const float *s_row = rope_sin + (size_t)pos * half_d;

    T *q_ptr = qkv + (size_t)t * (3 * D);
    T *k_ptr = q_ptr + D;
    T *v_ptr = q_ptr + 2 * D;

    const float *bq = qkv_bias;
    const float *bk = qkv_bias + D;
    const float *bv = qkv_bias + 2 * D;

    int total_pairs = H * half_d;
    for (int idx = threadIdx.x; idx < total_pairs; idx += blockDim.x) {
        int h = idx / half_d;
        int d = idx - h * half_d;
        int i0 = h * head_dim + d;
        int i1 = i0 + half_d;

        float cos_v = c_row[d];
        float sin_v = s_row[d];

        float q0 = (d_to_f32(q_ptr[i0]) + bq[i0]) * q_scale;
        float q1 = (d_to_f32(q_ptr[i1]) + bq[i1]) * q_scale;
        q_ptr[i0] = d_from_f32<T>(q0 * cos_v - q1 * sin_v);
        q_ptr[i1] = d_from_f32<T>(q1 * cos_v + q0 * sin_v);

        float k0 = d_to_f32(k_ptr[i0]) + bk[i0];
        float k1 = d_to_f32(k_ptr[i1]) + bk[i1];
        k_ptr[i0] = d_from_f32<T>(k0 * cos_v - k1 * sin_v);
        k_ptr[i1] = d_from_f32<T>(k1 * cos_v + k0 * sin_v);

        v_ptr[i0] = d_from_f32<T>(d_to_f32(v_ptr[i0]) + bv[i0]);
        v_ptr[i1] = d_from_f32<T>(d_to_f32(v_ptr[i1]) + bv[i1]);
    }
}

/* Fused FC1 bias + exact ESM2 erf GELU */
template <typename T>
__global__ void k_esm2_bias_gelu_inplace(
    const int *__restrict__ d_meta,
    T *__restrict__ x,
    const float *__restrict__ bias,
    int d_ff
) {
    int t = blockIdx.x;
    int T_real = d_meta[0];
    T *row = x + (size_t)t * d_ff;
    if (t >= T_real) {
        for (int j = threadIdx.x; j < d_ff; j += blockDim.x) row[j] = d_from_f32<T>(0.0f);
        return;
    }
    const float inv_sqrt2 = 0.7071067811865475f;
    for (int j = threadIdx.x; j < d_ff; j += blockDim.x) {
        float v = d_to_f32(row[j]) + bias[j];
        float g = 0.5f * v * (1.0f + erff(v * inv_sqrt2));
        row[j] = d_from_f32<T>(g);
    }
}

/* -------------------------------------------------------------------------- */
/* Fused VarLen FlashAttention-2 (WMMA Tensor Core FP16/BF16 + Exact FP32)    */
/* -------------------------------------------------------------------------- */

#if defined(FASTBIO_MMA_EXPERIMENT) && defined(FASTBIO_MMA_PRAGMA)
#pragma nv_mma_throughput
#endif
template <typename T, int HEAD_DIM>
__global__ void k_esm2_flash_attn_wmma(
    const int *__restrict__ d_meta,
    const int32_t *__restrict__ cu_seqlens,
    const int32_t *__restrict__ q_tile_seq,
    const int32_t *__restrict__ q_tile_pos,
    const T *__restrict__ qkv,
    T *__restrict__ out,
    int H
) {
    int q_tile = blockIdx.x;
    if (q_tile >= d_meta[1]) return;

    int h = blockIdx.y;
    int seq_id = q_tile_seq[q_tile];
    int q0 = q_tile_pos[q_tile];
    int seq_start = cu_seqlens[seq_id];
    int seq_len = cu_seqlens[seq_id + 1] - seq_start;
    int q_rows = seq_len - q0;
    if (q_rows > 32) q_rows = 32;
    if (q_rows <= 0) return;

    constexpr int D_PAD = HEAD_DIM + 8;
    constexpr int BC = 32;
    constexpr int BC_PAD = 40;

    __shared__ __align__(16) T s_Q[32 * D_PAD];
    __shared__ __align__(16) T s_KV[32 * D_PAD];
    __shared__ __align__(16) float s_S[32 * 32];
    __shared__ __align__(16) T s_P[32 * BC_PAD];
    __shared__ __align__(16) float s_O[32 * HEAD_DIM];
    __shared__ float s_alpha[32];
    __shared__ float s_l[32];

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;

    const size_t hd = (size_t)H * HEAD_DIM;
    const size_t qkv_stride = 3 * hd;
    const size_t h_off = (size_t)h * HEAD_DIM;

    constexpr int VEC_PER_ROW = HEAD_DIM / 8;
    const uint4 zero_u4 = make_uint4(0, 0, 0, 0);
    for (int v = tid; v < 32 * VEC_PER_ROW; v += 128) {
        int r = v / VEC_PER_ROW;
        int d8 = (v - r * VEC_PER_ROW) * 8;
        uint4 val = zero_u4;
        if (r < q_rows) {
            size_t tok = (size_t)(seq_start + q0 + r);
            val = *reinterpret_cast<const uint4 *>(qkv + tok * qkv_stride + h_off + d8);
        }
        *reinterpret_cast<uint4 *>(s_Q + r * D_PAD + d8) = val;
    }

    const float4 zero_f4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 *s_O_f4 = reinterpret_cast<float4 *>(s_O);
    for (int v = tid; v < (32 * HEAD_DIM) / 4; v += 128) {
        s_O_f4[v] = zero_f4;
    }

    float m_reg[8];
    float l_reg[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        m_reg[k] = -1e30f;
        l_reg[k] = 0.0f;
    }
    __syncthreads();

    for (int k0 = 0; k0 < seq_len; k0 += BC) {
        int k_cols = seq_len - k0;
        if (k_cols > BC) k_cols = BC;

        for (int v = tid; v < BC * VEC_PER_ROW; v += 128) {
            int c = v / VEC_PER_ROW;
            int d8 = (v - c * VEC_PER_ROW) * 8;
            uint4 val = zero_u4;
            if (c < k_cols) {
                size_t tok = (size_t)(seq_start + k0 + c);
                val = *reinterpret_cast<const uint4 *>(qkv + tok * qkv_stride + hd + h_off + d8);
            }
            *reinterpret_cast<uint4 *>(s_KV + c * D_PAD + d8) = val;
        }
        __syncthreads();

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
        constexpr bool can_wmma =
            (std::is_same<T, __half>::value) ||
            (std::is_same<T, __nv_bfloat16>::value && __CUDA_ARCH__ >= 800);
        if constexpr (can_wmma) {
            int wm = (wid >> 1) * 16;
            int wn = (wid & 1) * 16;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
            wmma::fill_fragment(c_frag, 0.0f);
            for (int d0 = 0; d0 < HEAD_DIM; d0 += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, T, wmma::row_major> a_frag;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, T, wmma::col_major> b_frag;
                wmma::load_matrix_sync(a_frag, s_Q + wm * D_PAD + d0, D_PAD);
                wmma::load_matrix_sync(b_frag, s_KV + wn * D_PAD + d0, D_PAD);
                wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
            }
            wmma::store_matrix_sync(s_S + wm * 32 + wn, c_frag, 32, wmma::mem_row_major);
        } else
#endif
        {
            for (int idx = tid; idx < 32 * 32; idx += 128) {
                int r = idx >> 5;
                int c = idx & 31;
                float acc = 0.0f;
                for (int d = 0; d < HEAD_DIM; ++d) {
                    acc += d_to_f32(s_Q[r * D_PAD + d]) * d_to_f32(s_KV[c * D_PAD + d]);
                }
                s_S[r * 32 + c] = acc;
            }
        }
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            int r = wid * 8 + k;
            float val = (r < q_rows && lane < k_cols) ? s_S[r * 32 + lane] : -1e30f;
            float rmax = val;
            for (int off = 16; off > 0; off >>= 1) {
                rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, off));
            }
            float m_old = m_reg[k];
            float m_new = fmaxf(m_old, rmax);
            float alpha = (m_old > -1e29f) ? expf(m_old - m_new) : 0.0f;
            float p = (r < q_rows && lane < k_cols) ? expf(val - m_new) : 0.0f;

            float rsum = p;
            for (int off = 16; off > 0; off >>= 1) {
                rsum += __shfl_xor_sync(0xffffffffu, rsum, off);
            }
            m_reg[k] = m_new;
            l_reg[k] = l_reg[k] * alpha + rsum;
            s_P[r * BC_PAD + lane] = d_from_f32<T>(p);
            if (lane == 0) s_alpha[r] = alpha;
        }
        __syncthreads();

        for (int v = tid; v < BC * VEC_PER_ROW; v += 128) {
            int c = v / VEC_PER_ROW;
            int d8 = (v - c * VEC_PER_ROW) * 8;
            uint4 val = zero_u4;
            if (c < k_cols) {
                size_t tok = (size_t)(seq_start + k0 + c);
                val = *reinterpret_cast<const uint4 *>(qkv + tok * qkv_stride + 2 * hd + h_off + d8);
            }
            *reinterpret_cast<uint4 *>(s_KV + c * D_PAD + d8) = val;
        }

        constexpr int F4_PER_ROW = HEAD_DIM / 4;
        for (int v = tid; v < 32 * F4_PER_ROW; v += 128) {
            int r = v / F4_PER_ROW;
            float a = s_alpha[r];
            float4 cur = s_O_f4[v];
            cur.x *= a; cur.y *= a; cur.z *= a; cur.w *= a;
            s_O_f4[v] = cur;
        }
        __syncthreads();

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
        if constexpr (can_wmma) {
            constexpr int N_TILES = HEAD_DIM / 16;
            constexpr int TOTAL_TILES = 2 * N_TILES;
            float *warp_pv = s_S + wid * 256;
            for (int ti = wid; ti < TOTAL_TILES; ti += 4) {
                int rm = (ti / N_TILES) * 16;
                int cn = (ti % N_TILES) * 16;
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> o_frag;
                wmma::fill_fragment(o_frag, 0.0f);
                for (int kk = 0; kk < 32; kk += 16) {
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, T, wmma::row_major> p_frag;
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, T, wmma::row_major> v_frag;
                    wmma::load_matrix_sync(p_frag, s_P + rm * BC_PAD + kk, BC_PAD);
                    wmma::load_matrix_sync(v_frag, s_KV + kk * D_PAD + cn, D_PAD);
                    wmma::mma_sync(o_frag, p_frag, v_frag, o_frag);
                }
                wmma::store_matrix_sync(warp_pv, o_frag, 16, wmma::mem_row_major);
                __syncwarp();
                for (int e = lane; e < 256; e += 32) {
                    int dr = e >> 4;
                    int dc = e & 15;
                    s_O[(rm + dr) * HEAD_DIM + (cn + dc)] += warp_pv[e];
                }
            }
        } else
#endif
        {
            for (int idx = tid; idx < 32 * HEAD_DIM; idx += 128) {
                int r = idx / HEAD_DIM;
                int d = idx - r * HEAD_DIM;
                float acc = 0.0f;
                for (int c = 0; c < k_cols; ++c) {
                    acc += d_to_f32(s_P[r * BC_PAD + c]) * d_to_f32(s_KV[c * D_PAD + d]);
                }
                s_O[idx] += acc;
            }
        }
        __syncthreads();
    }

    if (lane == 0) {
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            s_l[wid * 8 + k] = (l_reg[k] > 0.0f) ? (1.0f / l_reg[k]) : 0.0f;
        }
    }
    __syncthreads();

    for (int idx = tid; idx < q_rows * HEAD_DIM; idx += 128) {
        int r = idx / HEAD_DIM;
        int d = idx - r * HEAD_DIM;
        size_t tok = (size_t)(seq_start + q0 + r);
        out[tok * hd + h_off + d] = d_from_f32<T>(s_O[idx] * s_l[r]);
    }
}

template <int HEAD_DIM>
__global__ void k_esm2_flash_attn_f32(
    const int *__restrict__ d_meta,
    const int32_t *__restrict__ cu_seqlens,
    const int32_t *__restrict__ q_tile_seq,
    const int32_t *__restrict__ q_tile_pos,
    const float *__restrict__ qkv,
    float *__restrict__ out,
    int H
) {
    int q_tile = blockIdx.x;
    if (q_tile >= d_meta[1]) return;

    int h = blockIdx.y;
    int seq_id = q_tile_seq[q_tile];
    int q0 = q_tile_pos[q_tile];
    int seq_start = cu_seqlens[seq_id];
    int seq_len = cu_seqlens[seq_id + 1] - seq_start;
    int q_rows = seq_len - q0;
    if (q_rows > 16) q_rows = 16;
    if (q_rows <= 0) return;

    constexpr int BR = 16;
    constexpr int BC = 32;

    __shared__ float s_Q[BR * HEAD_DIM];
    __shared__ float s_KV[BC * HEAD_DIM];
    __shared__ float s_P[BR * BC];
    __shared__ float s_O[BR * HEAD_DIM];
    __shared__ float s_alpha[BR];
    __shared__ float s_l[BR];

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;

    const size_t hd = (size_t)H * HEAD_DIM;
    const size_t qkv_stride = 3 * hd;
    const size_t h_off = (size_t)h * HEAD_DIM;

    for (int idx = tid; idx < BR * HEAD_DIM; idx += 128) {
        int r = idx / HEAD_DIM;
        int d = idx - r * HEAD_DIM;
        s_Q[idx] = (r < q_rows) ? qkv[(size_t)(seq_start + q0 + r) * qkv_stride + h_off + d] : 0.0f;
        s_O[idx] = 0.0f;
    }

    float m_reg[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
    float l_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    __syncthreads();

    for (int k0 = 0; k0 < seq_len; k0 += BC) {
        int k_cols = seq_len - k0;
        if (k_cols > BC) k_cols = BC;

        for (int idx = tid; idx < BC * HEAD_DIM; idx += 128) {
            int c = idx / HEAD_DIM;
            int d = idx - c * HEAD_DIM;
            s_KV[idx] = (c < k_cols) ? qkv[(size_t)(seq_start + k0 + c) * qkv_stride + hd + h_off + d] : 0.0f;
        }
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int r = wid * 4 + k;
            float val = -1e30f;
            if (r < q_rows && lane < k_cols) {
                float dot = 0.0f;
                const float *qr = s_Q + r * HEAD_DIM;
                const float *kc = s_KV + lane * HEAD_DIM;
                for (int d = 0; d < HEAD_DIM; ++d) dot += qr[d] * kc[d];
                val = dot;
            }
            float rmax = val;
            for (int off = 16; off > 0; off >>= 1) rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, off));
            float m_old = m_reg[k];
            float m_new = fmaxf(m_old, rmax);
            float alpha = (m_old > -1e29f) ? expf(m_old - m_new) : 0.0f;
            float p = (r < q_rows && lane < k_cols) ? expf(val - m_new) : 0.0f;
            float rsum = p;
            for (int off = 16; off > 0; off >>= 1) rsum += __shfl_xor_sync(0xffffffffu, rsum, off);
            m_reg[k] = m_new;
            l_reg[k] = l_reg[k] * alpha + rsum;
            s_P[r * BC + lane] = p;
            if (lane == 0) s_alpha[r] = alpha;
        }
        __syncthreads();

        for (int idx = tid; idx < BC * HEAD_DIM; idx += 128) {
            int c = idx / HEAD_DIM;
            int d = idx - c * HEAD_DIM;
            s_KV[idx] = (c < k_cols) ? qkv[(size_t)(seq_start + k0 + c) * qkv_stride + 2 * hd + h_off + d] : 0.0f;
        }
        __syncthreads();

        for (int idx = tid; idx < q_rows * HEAD_DIM; idx += 128) {
            int r = idx / HEAD_DIM;
            int d = idx - r * HEAD_DIM;
            float acc = s_O[idx] * s_alpha[r];
            for (int c = 0; c < k_cols; ++c) {
                acc += s_P[r * BC + c] * s_KV[c * HEAD_DIM + d];
            }
            s_O[idx] = acc;
        }
        __syncthreads();
    }

    if (lane == 0) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            s_l[wid * 4 + k] = (l_reg[k] > 0.0f) ? (1.0f / l_reg[k]) : 0.0f;
        }
    }
    __syncthreads();

    for (int idx = tid; idx < q_rows * HEAD_DIM; idx += 128) {
        int r = idx / HEAD_DIM;
        int d = idx - r * HEAD_DIM;
        out[(size_t)(seq_start + q0 + r) * hd + h_off + d] = s_O[idx] * s_l[r];
    }
}

/* -------------------------------------------------------------------------- */
/* cuBLASLt GEMM Plan                                                         */
/* -------------------------------------------------------------------------- */

struct Esm2GemmPlan {
    cublasLtMatmulDesc_t desc = nullptr;
    cublasLtMatrixLayout_t a_layout = nullptr;
    cublasLtMatrixLayout_t b_layout = nullptr;
    cublasLtMatrixLayout_t c_layout = nullptr;
    cublasLtMatmulAlgo_t algo{};
    bool has_algo = false;
#ifdef FASTBIO_EXACT_TUNE
    mutable fb_probe::Plan probe;
#endif

    void destroy() {
        if (desc) cublasLtMatmulDescDestroy(desc);
        if (a_layout) cublasLtMatrixLayoutDestroy(a_layout);
        if (b_layout) cublasLtMatrixLayoutDestroy(b_layout);
        if (c_layout) cublasLtMatrixLayoutDestroy(c_layout);
        desc = nullptr;
        a_layout = b_layout = c_layout = nullptr;
        has_algo = false;
    }

    /* Row-major C[M, N] = A[M, K] @ B[N, K]^T */
    cublasStatus_t init(
        cublasLtHandle_t handle,
        cublasComputeType_t compute_type,
        cudaDataType_t dtype,
        int M, int N, int K,
        const void *tune_B = nullptr,
        const void *tune_A = nullptr,
        void *tune_C = nullptr,
        void *workspace = nullptr,
        cudaStream_t stream = nullptr
    ) {
        destroy();
        cublasStatus_t s = cublasLtMatmulDescCreate(&desc, compute_type, CUDA_R_32F);
        if (s != CUBLAS_STATUS_SUCCESS) return s;
        cublasOperation_t op_t = CUBLAS_OP_T;
        cublasOperation_t op_n = CUBLAS_OP_N;
        s = cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_t, sizeof(op_t));
        if (s != CUBLAS_STATUS_SUCCESS) return s;
        s = cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_n, sizeof(op_n));
        if (s != CUBLAS_STATUS_SUCCESS) return s;
        s = cublasLtMatrixLayoutCreate(&a_layout, dtype, K, N, K);
        if (s != CUBLAS_STATUS_SUCCESS) return s;
        s = cublasLtMatrixLayoutCreate(&b_layout, dtype, K, M, K);
        if (s != CUBLAS_STATUS_SUCCESS) return s;
        s = cublasLtMatrixLayoutCreate(&c_layout, dtype, N, M, N);
        if (s != CUBLAS_STATUS_SUCCESS) return s;

        cublasLtMatmulPreference_t pref = nullptr;
        s = cublasLtMatmulPreferenceCreate(&pref);
        if (s != CUBLAS_STATUS_SUCCESS) return s;
        size_t ws = ESM2_CUBLAS_WS_BYTES;
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws));

        constexpr int MAX_ALGOS = 8;
        cublasLtMatmulHeuristicResult_t results[MAX_ALGOS]{};
        int returned = 0;
        s = cublasLtMatmulAlgoGetHeuristic(handle, desc, a_layout, b_layout, c_layout, c_layout, pref, MAX_ALGOS, results, &returned);
        cublasLtMatmulPreferenceDestroy(pref);
        if (s != CUBLAS_STATUS_SUCCESS || returned == 0) {
            return (s == CUBLAS_STATUS_SUCCESS) ? CUBLAS_STATUS_NOT_SUPPORTED : s;
        }
        algo = results[0].algo;
#ifdef FASTBIO_EXACT_TUNE
        int natural = 0;
#endif
        has_algo = true;

        if (returned > 1 && tune_B && tune_A && tune_C && workspace) {
            float alpha = 1.0f, beta = 0.0f;
            float best_ms = 1e30f;
            cudaEvent_t ev0, ev1;
            cudaEventCreate(&ev0);
            cudaEventCreate(&ev1);
            for (int i = 0; i < returned; ++i) {
                if (results[i].state != CUBLAS_STATUS_SUCCESS) continue;
                cublasStatus_t rs = cublasLtMatmul(
                    handle, desc, &alpha, tune_B, a_layout, tune_A, b_layout,
                    &beta, tune_C, c_layout, tune_C, c_layout, &results[i].algo,
                    workspace, ESM2_CUBLAS_WS_BYTES, stream
                );
                if (rs != CUBLAS_STATUS_SUCCESS) continue;
                cudaEventRecord(ev0, stream);
                for (int r = 0; r < 2; ++r) {
                    cublasLtMatmul(
                        handle, desc, &alpha, tune_B, a_layout, tune_A, b_layout,
                        &beta, tune_C, c_layout, tune_C, c_layout, &results[i].algo,
                        workspace, ESM2_CUBLAS_WS_BYTES, stream
                    );
                }
                cudaEventRecord(ev1, stream);
                cudaEventSynchronize(ev1);
                float ms = 0.0f;
                cudaEventElapsedTime(&ms, ev0, ev1);
                if (ms < best_ms) {
                    best_ms = ms;
                    algo = results[i].algo;
#ifdef FASTBIO_EXACT_TUNE
                    natural = i;
#endif
                }
            }
            cudaEventDestroy(ev0);
            cudaEventDestroy(ev1);
        }
#ifdef FASTBIO_EXACT_TUNE
        const bool fixed = fb_probe::flag("FASTBIO_EXACT_FIXED_FIRST");
        if (fixed) algo = results[0].algo;
        if (!fb_probe::report_incumbent(algo, natural, M, N, K, fixed))
            return CUBLAS_STATUS_INTERNAL_ERROR;
#endif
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
#ifdef FASTBIO_EXACT_TUNE
        if (probe.pending && !probe.select(*this, handle, B_nk, A_mk, C_mn,
                                            workspace, ESM2_CUBLAS_WS_BYTES, stream))
            return CUBLAS_STATUS_EXECUTION_FAILED;
#endif
        float alpha = 1.0f, beta = 0.0f;
        return cublasLtMatmul(
            handle, desc, &alpha,
            B_nk, a_layout,
            A_mk, b_layout,
            &beta,
            C_mn, c_layout,
            C_mn, c_layout,
#ifdef FASTBIO_EXACT_TUNE
            probe.use_winner ? &probe.winner :
#endif
            has_algo ? &algo : nullptr,
            workspace, ESM2_CUBLAS_WS_BYTES,
            stream
        );
    }
};

struct Esm2LayerDev {
    float *d_attn_ln_w = nullptr;
    float *d_attn_ln_b = nullptr;
    void  *d_qkv_w = nullptr;
    float *d_qkv_b = nullptr;
    void  *d_o_w = nullptr;
    float *d_o_b = nullptr;
    float *d_ffn_ln_w = nullptr;
    float *d_ffn_ln_b = nullptr;
    void  *d_fc1_w = nullptr;
    float *d_fc1_b = nullptr;
    void  *d_fc2_w = nullptr;
    float *d_fc2_b = nullptr;
};

struct Esm2BucketPlan {
    int T_bucket = 0;
    int max_q_tiles = 0;
    bool initialized = false;
    Esm2GemmPlan qkv;
    Esm2GemmPlan o_proj;
    Esm2GemmPlan fc1;
    Esm2GemmPlan fc2;
    cudaGraphExec_t graph_exec = nullptr;
#if defined(FASTBIO_EXACT_TUNE) && defined(FASTBIO_MMA_EXPERIMENT)
    mutable fb_probe::Dispatch dispatch;
#endif

    void destroy() {
        qkv.destroy();
        o_proj.destroy();
        fc1.destroy();
        fc2.destroy();
        if (graph_exec) {
            cudaGraphExecDestroy(graph_exec);
            graph_exec = nullptr;
        }
        initialized = false;
    }
};

struct Esm2CudaEngine {
    int device_id = 0;
    int precision = ESM2_PREC_FP16;
    char device_name[320]{};
    size_t vram_bytes = 0;

    int vocab_size = 0;
    int d_model = 0;
    int num_heads = 0;
    int head_dim = 64;
    int d_ff = 0;
    int num_layers = 0;
    int token_dropout = 1;
    float ln_eps = 1e-5f;
    int max_tokens = 4096;
    int q_tile_rows = 32;
    bool use_graphs = true;

    cublasLtHandle_t lt = nullptr;
    cudaStream_t stream = nullptr;
    void *d_cublas_ws = nullptr;

    float *d_embed_f32 = nullptr;
    float *d_final_ln_w = nullptr;
    float *d_final_ln_b = nullptr;
    float *d_rope_cos = nullptr;
    float *d_rope_sin = nullptr;
    std::vector<Esm2LayerDev> layers;

    int *d_meta = nullptr;
    int32_t *d_tok_ids = nullptr;
    int32_t *d_tok_pos = nullptr;
    float *d_tok_scale = nullptr;
    int32_t *d_cu_seqlens = nullptr;
    int32_t *d_q_tile_seq = nullptr;
    int32_t *d_q_tile_pos = nullptr;

    float *d_x_f32 = nullptr;
    float *d_final_f32 = nullptr;
    void *d_norm = nullptr;
    void *d_qkv = nullptr;
    void *d_attn_out = nullptr;
    void *d_delta = nullptr;
    void *d_ffn = nullptr;

    int *h_meta = nullptr;
    int32_t *h_tok_ids = nullptr;
    int32_t *h_tok_pos = nullptr;
    float *h_tok_scale = nullptr;
    int32_t *h_cu_seqlens = nullptr;
    int32_t *h_q_tile_seq = nullptr;
    int32_t *h_q_tile_pos = nullptr;

    std::vector<Esm2BucketPlan> buckets;
};

template <typename T>
static cublasStatus_t record_esm2_body(Esm2CudaEngine *eng, const Esm2BucketPlan &bp, cudaStream_t stream) {
#if defined(FASTBIO_EXACT_TUNE) && defined(FASTBIO_MMA_EXPERIMENT)
    bp.dispatch.issued = 0;
#endif
    const int T_b = bp.T_bucket;
    const int D = eng->d_model;
    const int H = eng->num_heads;
    const int hd = eng->head_dim;
    const int d_ff = eng->d_ff;
    const float eps = eng->ln_eps;
    const float q_scale = 1.0f / std::sqrt((float)hd);

    k_esm2_embed_and_ln0<T><<<T_b, 256, 0, stream>>>(
        eng->d_meta, eng->d_tok_ids, eng->d_tok_scale, eng->d_embed_f32,
        eng->layers[0].d_attn_ln_w, eng->layers[0].d_attn_ln_b,
        eng->d_x_f32, (T *)eng->d_norm, D, eps, eng->token_dropout
    );

    for (int l = 0; l < eng->num_layers; ++l) {
        const Esm2LayerDev &lw = eng->layers[l];
        cublasStatus_t s;

        s = bp.qkv.run(eng->lt, lw.d_qkv_w, eng->d_norm, eng->d_qkv, eng->d_cublas_ws, stream);
        if (s != CUBLAS_STATUS_SUCCESS) return s;

        k_esm2_qkv_bias_rope<T><<<T_b, 256, 0, stream>>>(
            eng->d_meta, eng->d_tok_pos, eng->d_rope_cos, eng->d_rope_sin,
            lw.d_qkv_b, (T *)eng->d_qkv, H, hd, q_scale
        );

        dim3 attn_grid(bp.max_q_tiles, H);
        if constexpr (std::is_same<T, float>::value) {
            k_esm2_flash_attn_f32<64><<<attn_grid, 128, 0, stream>>>(
                eng->d_meta, eng->d_cu_seqlens, eng->d_q_tile_seq, eng->d_q_tile_pos,
                (const float *)eng->d_qkv, (float *)eng->d_attn_out, H
            );
        } else {
            k_esm2_flash_attn_wmma<T, 64><<<attn_grid, 128, 0, stream>>>(
                eng->d_meta, eng->d_cu_seqlens, eng->d_q_tile_seq, eng->d_q_tile_pos,
                (const T *)eng->d_qkv, (T *)eng->d_attn_out, H
            );
#if defined(FASTBIO_EXACT_TUNE) && defined(FASTBIO_MMA_EXPERIMENT)
            ++bp.dispatch.issued;
#endif
        }

        s = bp.o_proj.run(eng->lt, lw.d_o_w, eng->d_attn_out, eng->d_delta, eng->d_cublas_ws, stream);
        if (s != CUBLAS_STATUS_SUCCESS) return s;

        k_esm2_add_bias_ln<T><<<T_b, 256, 0, stream>>>(
            eng->d_meta, eng->d_x_f32, (const T *)eng->d_delta, lw.d_o_b,
            lw.d_ffn_ln_w, lw.d_ffn_ln_b, (T *)eng->d_norm, nullptr, D, eps
        );

        s = bp.fc1.run(eng->lt, lw.d_fc1_w, eng->d_norm, eng->d_ffn, eng->d_cublas_ws, stream);
        if (s != CUBLAS_STATUS_SUCCESS) return s;

        k_esm2_bias_gelu_inplace<T><<<T_b, 256, 0, stream>>>(
            eng->d_meta, (T *)eng->d_ffn, lw.d_fc1_b, d_ff
        );

        s = bp.fc2.run(eng->lt, lw.d_fc2_w, eng->d_ffn, eng->d_delta, eng->d_cublas_ws, stream);
        if (s != CUBLAS_STATUS_SUCCESS) return s;

        if (l + 1 < eng->num_layers) {
            k_esm2_add_bias_ln<T><<<T_b, 256, 0, stream>>>(
                eng->d_meta, eng->d_x_f32, (const T *)eng->d_delta, lw.d_fc2_b,
                eng->layers[l + 1].d_attn_ln_w, eng->layers[l + 1].d_attn_ln_b,
                (T *)eng->d_norm, nullptr, D, eps
            );
        } else {
            k_esm2_add_bias_ln<T><<<T_b, 256, 0, stream>>>(
                eng->d_meta, eng->d_x_f32, (const T *)eng->d_delta, lw.d_fc2_b,
                eng->d_final_ln_w, eng->d_final_ln_b,
                nullptr, eng->d_final_f32, D, eps
            );
        }
    }
    return CUBLAS_STATUS_SUCCESS;
}

static cudaError_t upload_esm2_mat(
    const void *src,
    int src_dtype,
    size_t n_elems,
    int target_prec,
    void **dst_out,
    size_t &vram_acc
) {
    if (target_prec == ESM2_PREC_FP16) {
        size_t bytes = n_elems * sizeof(__half);
        vram_acc += bytes;
        cudaError_t e = cudaMalloc(dst_out, bytes);
        if (e != cudaSuccess) return e;
        if (src_dtype == 1) {
            return cudaMemcpy(*dst_out, src, bytes, cudaMemcpyHostToDevice);
        }
        const float *fp = (const float *)src;
        std::vector<__half> tmp(n_elems);
        for (size_t i = 0; i < n_elems; ++i) tmp[i] = __float2half_rn(fp[i]);
        return cudaMemcpy(*dst_out, tmp.data(), bytes, cudaMemcpyHostToDevice);
    } else if (target_prec == ESM2_PREC_BF16) {
        size_t bytes = n_elems * sizeof(__nv_bfloat16);
        vram_acc += bytes;
        cudaError_t e = cudaMalloc(dst_out, bytes);
        if (e != cudaSuccess) return e;
        std::vector<__nv_bfloat16> tmp(n_elems);
        if (src_dtype == 1) {
            const uint16_t *hp = (const uint16_t *)src;
            for (size_t i = 0; i < n_elems; ++i) tmp[i] = __float2bfloat16_rn(host_u16_f16_to_f32(hp[i]));
        } else {
            const float *fp = (const float *)src;
            for (size_t i = 0; i < n_elems; ++i) tmp[i] = __float2bfloat16_rn(fp[i]);
        }
        return cudaMemcpy(*dst_out, tmp.data(), bytes, cudaMemcpyHostToDevice);
    } else {
        size_t bytes = n_elems * sizeof(float);
        vram_acc += bytes;
        cudaError_t e = cudaMalloc(dst_out, bytes);
        if (e != cudaSuccess) return e;
        if (src_dtype == 0) {
            return cudaMemcpy(*dst_out, src, bytes, cudaMemcpyHostToDevice);
        }
        const uint16_t *hp = (const uint16_t *)src;
        std::vector<float> tmp(n_elems);
        for (size_t i = 0; i < n_elems; ++i) tmp[i] = host_u16_f16_to_f32(hp[i]);
        return cudaMemcpy(*dst_out, tmp.data(), bytes, cudaMemcpyHostToDevice);
    }
}

extern "C" {

int esm2_cuda_probe(int device_id, char *name_buf, size_t name_cap, int *sm_out) {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0 || device_id < 0 || device_id >= count) {
        return 0;
    }
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, device_id) != cudaSuccess) {
        return 0;
    }
    if (name_buf && name_cap > 0) {
        snprintf(name_buf, name_cap, "%s (sm_%d%d)", prop.name, prop.major, prop.minor);
    }
    if (sm_out) {
        *sm_out = prop.major * 10 + prop.minor;
    }
    return count;
}

Esm2CudaEngine *esm2_cuda_create(
    int device_id,
    int precision,
    int max_tokens,
    const Esm2WeightsDesc *w,
    char *err_buf,
    size_t err_cap
) {
    if (!w || w->head_dim != 64) {
        if (err_buf && err_cap > 0) snprintf(err_buf, err_cap, "unsupported head_dim=%d (expected 64)", w ? w->head_dim : -1);
        return nullptr;
    }

    int count = 0;
    ESM2_CUDA_RET_NULL(cudaGetDeviceCount(&count));
    if (count <= 0 || device_id < 0 || device_id >= count) {
        if (err_buf && err_cap > 0) snprintf(err_buf, err_cap, "invalid CUDA device %d (count=%d)", device_id, count);
        return nullptr;
    }
    ESM2_CUDA_RET_NULL(cudaSetDevice(device_id));
    cudaDeviceProp prop{};
    ESM2_CUDA_RET_NULL(cudaGetDeviceProperties(&prop, device_id));
#ifdef FASTBIO_EXACT_TUNE
    if (!fb_probe::report_device(prop, device_id)) return nullptr;
#endif

    int sm_num = prop.major * 10 + prop.minor;
    if (precision == ESM2_PREC_BF16 && sm_num < 80) {
        precision = (sm_num >= 75) ? ESM2_PREC_FP16 : ESM2_PREC_FP32;
    }
    if (precision == ESM2_PREC_TF32 && sm_num < 80) {
        precision = ESM2_PREC_FP32;
    }
    if (precision == ESM2_PREC_FP16 && sm_num < 70) {
        precision = ESM2_PREC_FP32;
    }

#ifdef FASTBIO_MMA_EXPERIMENT
    if (sm_num < 80 || (precision != ESM2_PREC_FP16 && precision != ESM2_PREC_BF16))
        return nullptr;
    std::fprintf(stderr, "fastbio_mma arm=%d precision=%s\n", FASTBIO_MMA_EXPERIMENT,
                 precision == ESM2_PREC_FP16 ? "fp16" : "bf16");
#endif
    if (max_tokens < 256) max_tokens = 256;
    if (max_tokens > 8192) max_tokens = 8192;

    auto *eng = new Esm2CudaEngine();
    eng->device_id = device_id;
    eng->precision = precision;
    snprintf(eng->device_name, sizeof(eng->device_name), "%s (sm_%d%d)", prop.name, prop.major, prop.minor);
    eng->vocab_size = w->vocab_size;
    eng->d_model = w->d_model;
    eng->num_heads = w->num_heads;
    eng->head_dim = w->head_dim;
    eng->d_ff = w->d_ff;
    eng->num_layers = w->num_layers;
    eng->token_dropout = w->token_dropout;
    eng->ln_eps = w->ln_eps;
    eng->max_tokens = max_tokens;
    bool use_f16 = (precision == ESM2_PREC_FP16);
    bool use_bf16 = (precision == ESM2_PREC_BF16);
    eng->q_tile_rows = (use_f16 || use_bf16) ? 32 : 16;

    ESM2_CUBLAS_RET_NULL(cublasLtCreate(&eng->lt));
    ESM2_CUDA_RET_NULL(cudaStreamCreateWithFlags(&eng->stream, cudaStreamNonBlocking));

    size_t vram = 0;
    auto alloc_dev = [&](void **ptr, size_t bytes) -> cudaError_t {
        vram += bytes;
        return cudaMalloc(ptr, bytes);
    };

    ESM2_CUDA_RET_NULL(alloc_dev(&eng->d_cublas_ws, ESM2_CUBLAS_WS_BYTES));

    /* Precompute exact ESM2 RoPE cos/sin tables [ESM2_MAX_ROPE_POS, head_dim/2] */
    {
        int half_d = w->head_dim / 2;
        std::vector<float> h_cos((size_t)ESM2_MAX_ROPE_POS * half_d);
        std::vector<float> h_sin((size_t)ESM2_MAX_ROPE_POS * half_d);
        std::vector<double> inv_freq(half_d);
        for (int i = 0; i < half_d; ++i) {
            inv_freq[i] = 1.0 / std::pow(10000.0, (double)(2 * i) / (double)w->head_dim);
        }
        for (int pos = 0; pos < ESM2_MAX_ROPE_POS; ++pos) {
            for (int i = 0; i < half_d; ++i) {
                double ang = (double)pos * inv_freq[i];
                h_cos[(size_t)pos * half_d + i] = (float)std::cos(ang);
                h_sin[(size_t)pos * half_d + i] = (float)std::sin(ang);
            }
        }
        size_t rbytes = (size_t)ESM2_MAX_ROPE_POS * half_d * sizeof(float);
        ESM2_CUDA_RET_NULL(alloc_dev((void **)&eng->d_rope_cos, rbytes));
        ESM2_CUDA_RET_NULL(alloc_dev((void **)&eng->d_rope_sin, rbytes));
        ESM2_CUDA_RET_NULL(cudaMemcpy(eng->d_rope_cos, h_cos.data(), rbytes, cudaMemcpyHostToDevice));
        ESM2_CUDA_RET_NULL(cudaMemcpy(eng->d_rope_sin, h_sin.data(), rbytes, cudaMemcpyHostToDevice));
    }

    size_t d_bytes = (size_t)w->d_model * sizeof(float);
    ESM2_CUDA_RET_NULL(alloc_dev((void **)&eng->d_embed_f32, (size_t)w->vocab_size * d_bytes));
    ESM2_CUDA_RET_NULL(cudaMemcpy(eng->d_embed_f32, w->embed_tokens, (size_t)w->vocab_size * d_bytes, cudaMemcpyHostToDevice));

    ESM2_CUDA_RET_NULL(alloc_dev((void **)&eng->d_final_ln_w, d_bytes));
    ESM2_CUDA_RET_NULL(cudaMemcpy(eng->d_final_ln_w, w->final_ln_w, d_bytes, cudaMemcpyHostToDevice));
    ESM2_CUDA_RET_NULL(alloc_dev((void **)&eng->d_final_ln_b, d_bytes));
    ESM2_CUDA_RET_NULL(cudaMemcpy(eng->d_final_ln_b, w->final_ln_b, d_bytes, cudaMemcpyHostToDevice));

    eng->layers.resize(w->num_layers);
    for (int l = 0; l < w->num_layers; ++l) {
        Esm2LayerDev &lw = eng->layers[l];
        ESM2_CUDA_RET_NULL(alloc_dev((void **)&lw.d_attn_ln_w, d_bytes));
        ESM2_CUDA_RET_NULL(cudaMemcpy(lw.d_attn_ln_w, w->attn_ln_w[l], d_bytes, cudaMemcpyHostToDevice));
        ESM2_CUDA_RET_NULL(alloc_dev((void **)&lw.d_attn_ln_b, d_bytes));
        ESM2_CUDA_RET_NULL(cudaMemcpy(lw.d_attn_ln_b, w->attn_ln_b[l], d_bytes, cudaMemcpyHostToDevice));

        ESM2_CUDA_RET_NULL(upload_esm2_mat(w->qkv_w[l], w->weight_dtype, (size_t)3 * w->d_model * w->d_model, precision, &lw.d_qkv_w, vram));
        ESM2_CUDA_RET_NULL(alloc_dev((void **)&lw.d_qkv_b, 3 * d_bytes));
        ESM2_CUDA_RET_NULL(cudaMemcpy(lw.d_qkv_b, w->qkv_b[l], 3 * d_bytes, cudaMemcpyHostToDevice));

        ESM2_CUDA_RET_NULL(upload_esm2_mat(w->o_w[l], w->weight_dtype, (size_t)w->d_model * w->d_model, precision, &lw.d_o_w, vram));
        ESM2_CUDA_RET_NULL(alloc_dev((void **)&lw.d_o_b, d_bytes));
        ESM2_CUDA_RET_NULL(cudaMemcpy(lw.d_o_b, w->o_b[l], d_bytes, cudaMemcpyHostToDevice));

        ESM2_CUDA_RET_NULL(alloc_dev((void **)&lw.d_ffn_ln_w, d_bytes));
        ESM2_CUDA_RET_NULL(cudaMemcpy(lw.d_ffn_ln_w, w->ffn_ln_w[l], d_bytes, cudaMemcpyHostToDevice));
        ESM2_CUDA_RET_NULL(alloc_dev((void **)&lw.d_ffn_ln_b, d_bytes));
        ESM2_CUDA_RET_NULL(cudaMemcpy(lw.d_ffn_ln_b, w->ffn_ln_b[l], d_bytes, cudaMemcpyHostToDevice));

        ESM2_CUDA_RET_NULL(upload_esm2_mat(w->fc1_w[l], w->weight_dtype, (size_t)w->d_ff * w->d_model, precision, &lw.d_fc1_w, vram));
        ESM2_CUDA_RET_NULL(alloc_dev((void **)&lw.d_fc1_b, (size_t)w->d_ff * sizeof(float)));
        ESM2_CUDA_RET_NULL(cudaMemcpy(lw.d_fc1_b, w->fc1_b[l], (size_t)w->d_ff * sizeof(float), cudaMemcpyHostToDevice));

        ESM2_CUDA_RET_NULL(upload_esm2_mat(w->fc2_w[l], w->weight_dtype, (size_t)w->d_model * w->d_ff, precision, &lw.d_fc2_w, vram));
        ESM2_CUDA_RET_NULL(alloc_dev((void **)&lw.d_fc2_b, d_bytes));
        ESM2_CUDA_RET_NULL(cudaMemcpy(lw.d_fc2_b, w->fc2_b[l], d_bytes, cudaMemcpyHostToDevice));
    }

    size_t elem_sz = (use_f16 || use_bf16) ? 2 : sizeof(float);
    int max_q_tiles_total = (max_tokens + eng->q_tile_rows - 1) / eng->q_tile_rows + ESM2_MAX_SEQS;

    ESM2_CUDA_RET_NULL(alloc_dev((void **)&eng->d_meta, 4 * sizeof(int)));
    ESM2_CUDA_RET_NULL(alloc_dev((void **)&eng->d_tok_ids, (size_t)max_tokens * sizeof(int32_t)));
    ESM2_CUDA_RET_NULL(alloc_dev((void **)&eng->d_tok_pos, (size_t)max_tokens * sizeof(int32_t)));
    ESM2_CUDA_RET_NULL(alloc_dev((void **)&eng->d_tok_scale, (size_t)max_tokens * sizeof(float)));
    ESM2_CUDA_RET_NULL(alloc_dev((void **)&eng->d_cu_seqlens, (size_t)(ESM2_MAX_SEQS + 1) * sizeof(int32_t)));
    ESM2_CUDA_RET_NULL(alloc_dev((void **)&eng->d_q_tile_seq, (size_t)max_q_tiles_total * sizeof(int32_t)));
    ESM2_CUDA_RET_NULL(alloc_dev((void **)&eng->d_q_tile_pos, (size_t)max_q_tiles_total * sizeof(int32_t)));

    ESM2_CUDA_RET_NULL(alloc_dev((void **)&eng->d_x_f32, (size_t)max_tokens * w->d_model * sizeof(float)));
    ESM2_CUDA_RET_NULL(alloc_dev((void **)&eng->d_final_f32, (size_t)max_tokens * w->d_model * sizeof(float)));
    ESM2_CUDA_RET_NULL(alloc_dev(&eng->d_norm, (size_t)max_tokens * w->d_model * elem_sz));
    ESM2_CUDA_RET_NULL(alloc_dev(&eng->d_qkv, (size_t)max_tokens * 3 * w->d_model * elem_sz));
    ESM2_CUDA_RET_NULL(alloc_dev(&eng->d_attn_out, (size_t)max_tokens * w->d_model * elem_sz));
    ESM2_CUDA_RET_NULL(alloc_dev(&eng->d_delta, (size_t)max_tokens * w->d_model * elem_sz));
    ESM2_CUDA_RET_NULL(alloc_dev(&eng->d_ffn, (size_t)max_tokens * w->d_ff * elem_sz));

    ESM2_CUDA_RET_NULL(cudaHostAlloc(&eng->h_meta, 4 * sizeof(int), cudaHostAllocDefault));
    ESM2_CUDA_RET_NULL(cudaHostAlloc(&eng->h_tok_ids, (size_t)max_tokens * sizeof(int32_t), cudaHostAllocDefault));
    ESM2_CUDA_RET_NULL(cudaHostAlloc(&eng->h_tok_pos, (size_t)max_tokens * sizeof(int32_t), cudaHostAllocDefault));
    ESM2_CUDA_RET_NULL(cudaHostAlloc(&eng->h_tok_scale, (size_t)max_tokens * sizeof(float), cudaHostAllocDefault));
    ESM2_CUDA_RET_NULL(cudaHostAlloc(&eng->h_cu_seqlens, (size_t)(ESM2_MAX_SEQS + 1) * sizeof(int32_t), cudaHostAllocDefault));
    ESM2_CUDA_RET_NULL(cudaHostAlloc(&eng->h_q_tile_seq, (size_t)max_q_tiles_total * sizeof(int32_t), cudaHostAllocDefault));
    ESM2_CUDA_RET_NULL(cudaHostAlloc(&eng->h_q_tile_pos, (size_t)max_q_tiles_total * sizeof(int32_t), cudaHostAllocDefault));

    eng->vram_bytes = vram;
    eng->use_graphs = (getenv("SQUIDLY_DISABLE_GRAPHS") == nullptr);

    const int cand_buckets[] = {128, 256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096, 6144, 8192};
    std::vector<int> active_buckets;
    for (int b : cand_buckets) {
        if (b <= max_tokens) active_buckets.push_back(b);
    }
    if (active_buckets.empty() || active_buckets.back() != max_tokens) {
        active_buckets.push_back(max_tokens);
    }

    ESM2_CUDA_RET_NULL(cudaMemsetAsync(eng->d_meta, 0, 4 * sizeof(int), eng->stream));
    ESM2_CUDA_RET_NULL(cudaMemsetAsync(eng->d_tok_ids, 0, (size_t)max_tokens * sizeof(int32_t), eng->stream));
    ESM2_CUDA_RET_NULL(cudaMemsetAsync(eng->d_tok_pos, 0, (size_t)max_tokens * sizeof(int32_t), eng->stream));
    ESM2_CUDA_RET_NULL(cudaMemsetAsync(eng->d_cu_seqlens, 0, (size_t)(ESM2_MAX_SEQS + 1) * sizeof(int32_t), eng->stream));
    ESM2_CUDA_RET_NULL(cudaMemsetAsync(eng->d_norm, 0, (size_t)max_tokens * w->d_model * elem_sz, eng->stream));
    ESM2_CUDA_RET_NULL(cudaMemsetAsync(eng->d_attn_out, 0, (size_t)max_tokens * w->d_model * elem_sz, eng->stream));
    ESM2_CUDA_RET_NULL(cudaMemsetAsync(eng->d_ffn, 0, (size_t)max_tokens * w->d_ff * elem_sz, eng->stream));

    eng->buckets.resize(active_buckets.size());
    for (size_t bi = 0; bi < active_buckets.size(); ++bi) {
        int T_b = active_buckets[bi];
        Esm2BucketPlan &bp = eng->buckets[bi];
        bp.T_bucket = T_b;
        bp.max_q_tiles = (T_b + eng->q_tile_rows - 1) / eng->q_tile_rows + ESM2_MAX_SEQS;
        if (bp.max_q_tiles > max_q_tiles_total) bp.max_q_tiles = max_q_tiles_total;
        bp.initialized = false;
    }

    ESM2_CUDA_RET_NULL(cudaStreamSynchronize(eng->stream));
    return eng;
}

#ifdef FASTBIO_EXACT_TUNE
static cublasStatus_t probe_body(Esm2CudaEngine *eng, const Esm2BucketPlan &bp) {
    if (eng->precision == ESM2_PREC_FP16)
        return record_esm2_body<__half>(eng, bp, eng->stream);
    if (eng->precision == ESM2_PREC_BF16)
        return record_esm2_body<__nv_bfloat16>(eng, bp, eng->stream);
    return record_esm2_body<float>(eng, bp, eng->stream);
}
#endif

static int ensure_esm2_bucket(Esm2CudaEngine *eng, Esm2BucketPlan &bp) {
    if (bp.initialized) return 0;
    const int T_b = bp.T_bucket;
    bool use_f16 = (eng->precision == ESM2_PREC_FP16);
    bool use_bf16 = (eng->precision == ESM2_PREC_BF16);
    cudaDataType_t dt = use_f16 ? CUDA_R_16F : (use_bf16 ? CUDA_R_16BF : CUDA_R_32F);
    cublasComputeType_t ct = (eng->precision == ESM2_PREC_TF32) ? CUBLAS_COMPUTE_32F_FAST_TF32 : CUBLAS_COMPUTE_32F;

    bool tune = (T_b >= 1024);
    void *ws = tune ? eng->d_cublas_ws : nullptr;

    cublasStatus_t s;
    s = bp.qkv.init(eng->lt, ct, dt, T_b, 3 * eng->d_model, eng->d_model,
                    eng->layers[0].d_qkv_w, eng->d_norm, eng->d_qkv, ws, eng->stream);
    if (s != CUBLAS_STATUS_SUCCESS) return (int)s;
    s = bp.o_proj.init(eng->lt, ct, dt, T_b, eng->d_model, eng->d_model,
                       eng->layers[0].d_o_w, eng->d_attn_out, eng->d_delta, ws, eng->stream);
    if (s != CUBLAS_STATUS_SUCCESS) return (int)s;
    s = bp.fc1.init(eng->lt, ct, dt, T_b, eng->d_ff, eng->d_model,
                    eng->layers[0].d_fc1_w, eng->d_norm, eng->d_ffn, ws, eng->stream);
    if (s != CUBLAS_STATUS_SUCCESS) return (int)s;
    s = bp.fc2.init(eng->lt, ct, dt, T_b, eng->d_model, eng->d_ff,
                    eng->layers[0].d_fc2_w, eng->d_ffn, eng->d_delta, ws, eng->stream);
    if (s != CUBLAS_STATUS_SUCCESS) return (int)s;

#ifdef FASTBIO_EXACT_TUNE
    // Metadata and real inputs have already been submitted on this stream.
    // The first layer tunes each plan once, before any graph is captured.
    if (!fb_probe::flag("FASTBIO_EXACT_CONTROL")) {
        bp.qkv.probe.arm("squidly_qkv", T_b, 3 * eng->d_model, eng->d_model, dt, false);
        bp.o_proj.probe.arm("squidly_o", T_b, eng->d_model, eng->d_model, dt, false);
        bp.fc1.probe.arm("squidly_fc1", T_b, eng->d_ff, eng->d_model, dt, false);
        bp.fc2.probe.arm("squidly_fc2", T_b, eng->d_model, eng->d_ff, dt, false);
        if (probe_body(eng, bp) != CUBLAS_STATUS_SUCCESS ||
            cudaStreamSynchronize(eng->stream) != cudaSuccess) return -71;
    }
#endif

    if (eng->use_graphs) {
        cudaStreamSynchronize(eng->stream);
        cudaGraph_t graph = nullptr;
        if (cudaStreamBeginCapture(eng->stream, cudaStreamCaptureModeRelaxed) == cudaSuccess) {
            cublasStatus_t rs;
            if (use_f16) rs = record_esm2_body<__half>(eng, bp, eng->stream);
            else if (use_bf16) rs = record_esm2_body<__nv_bfloat16>(eng, bp, eng->stream);
            else rs = record_esm2_body<float>(eng, bp, eng->stream);

            if (cudaStreamEndCapture(eng->stream, &graph) == cudaSuccess && rs == CUBLAS_STATUS_SUCCESS && graph) {
#if defined(FASTBIO_EXACT_TUNE) && defined(FASTBIO_MMA_EXPERIMENT)
                bp.dispatch.captured = bp.dispatch.issued;
#endif
                if (cudaGraphInstantiate(&bp.graph_exec, graph, nullptr, nullptr, 0) != cudaSuccess) {
                    bp.graph_exec = nullptr;
                }
            }
            if (graph) cudaGraphDestroy(graph);
        }
    }
    bp.initialized = true;
    return 0;
}

void esm2_cuda_destroy(Esm2CudaEngine *eng) {
    if (!eng) return;
    cudaSetDevice(eng->device_id);
    if (eng->stream) cudaStreamSynchronize(eng->stream);
    for (auto &bp : eng->buckets) bp.destroy();
    for (auto &lw : eng->layers) {
        if (lw.d_attn_ln_w) cudaFree(lw.d_attn_ln_w);
        if (lw.d_attn_ln_b) cudaFree(lw.d_attn_ln_b);
        if (lw.d_qkv_w) cudaFree(lw.d_qkv_w);
        if (lw.d_qkv_b) cudaFree(lw.d_qkv_b);
        if (lw.d_o_w) cudaFree(lw.d_o_w);
        if (lw.d_o_b) cudaFree(lw.d_o_b);
        if (lw.d_ffn_ln_w) cudaFree(lw.d_ffn_ln_w);
        if (lw.d_ffn_ln_b) cudaFree(lw.d_ffn_ln_b);
        if (lw.d_fc1_w) cudaFree(lw.d_fc1_w);
        if (lw.d_fc1_b) cudaFree(lw.d_fc1_b);
        if (lw.d_fc2_w) cudaFree(lw.d_fc2_w);
        if (lw.d_fc2_b) cudaFree(lw.d_fc2_b);
    }
    if (eng->d_embed_f32) cudaFree(eng->d_embed_f32);
    if (eng->d_final_ln_w) cudaFree(eng->d_final_ln_w);
    if (eng->d_final_ln_b) cudaFree(eng->d_final_ln_b);
    if (eng->d_rope_cos) cudaFree(eng->d_rope_cos);
    if (eng->d_rope_sin) cudaFree(eng->d_rope_sin);
    if (eng->d_cublas_ws) cudaFree(eng->d_cublas_ws);

    if (eng->d_meta) cudaFree(eng->d_meta);
    if (eng->d_tok_ids) cudaFree(eng->d_tok_ids);
    if (eng->d_tok_pos) cudaFree(eng->d_tok_pos);
    if (eng->d_tok_scale) cudaFree(eng->d_tok_scale);
    if (eng->d_cu_seqlens) cudaFree(eng->d_cu_seqlens);
    if (eng->d_q_tile_seq) cudaFree(eng->d_q_tile_seq);
    if (eng->d_q_tile_pos) cudaFree(eng->d_q_tile_pos);

    if (eng->d_x_f32) cudaFree(eng->d_x_f32);
    if (eng->d_final_f32) cudaFree(eng->d_final_f32);
    if (eng->d_norm) cudaFree(eng->d_norm);
    if (eng->d_qkv) cudaFree(eng->d_qkv);
    if (eng->d_attn_out) cudaFree(eng->d_attn_out);
    if (eng->d_delta) cudaFree(eng->d_delta);
    if (eng->d_ffn) cudaFree(eng->d_ffn);

    if (eng->h_meta) cudaFreeHost(eng->h_meta);
    if (eng->h_tok_ids) cudaFreeHost(eng->h_tok_ids);
    if (eng->h_tok_pos) cudaFreeHost(eng->h_tok_pos);
    if (eng->h_tok_scale) cudaFreeHost(eng->h_tok_scale);
    if (eng->h_cu_seqlens) cudaFreeHost(eng->h_cu_seqlens);
    if (eng->h_q_tile_seq) cudaFreeHost(eng->h_q_tile_seq);
    if (eng->h_q_tile_pos) cudaFreeHost(eng->h_q_tile_pos);

    if (eng->stream) cudaStreamDestroy(eng->stream);
    if (eng->lt) cublasLtDestroy(eng->lt);
    delete eng;
}

const char *esm2_cuda_device_name(const Esm2CudaEngine *eng) { return eng ? eng->device_name : ""; }
int esm2_cuda_resolved_precision(const Esm2CudaEngine *eng) { return eng ? eng->precision : -1; }
int esm2_cuda_max_tokens(const Esm2CudaEngine *eng) { return eng ? eng->max_tokens : 0; }
int esm2_cuda_max_seqs(const Esm2CudaEngine *eng) { return eng ? ESM2_MAX_SEQS : 0; }
size_t esm2_cuda_vram_bytes(const Esm2CudaEngine *eng) { return eng ? eng->vram_bytes : 0; }

int esm2_cuda_encode_varlen(
    Esm2CudaEngine *eng,
    int n_seqs,
    int total_tokens,
    const int32_t *token_ids,
    const int32_t *cu_seqlens,
    float *per_tok_out
) {
    if (!eng || !per_tok_out || n_seqs <= 0 || n_seqs > ESM2_MAX_SEQS ||
        total_tokens <= 0 || total_tokens > eng->max_tokens) {
        return -1;
    }
    ESM2_CUDA_RET_INT(cudaSetDevice(eng->device_id));

    int qr = eng->q_tile_rows;
    int total_q_tiles = 0;
    for (int b = 0; b < n_seqs; ++b) {
        int s0 = cu_seqlens[b];
        int s1 = cu_seqlens[b + 1];
        int len = s1 - s0;
        int mask_cnt = 0;
        for (int p = 0; p < len; ++p) {
            eng->h_tok_pos[s0 + p] = p;
            if (token_ids[s0 + p] == ESM2_MASK_IDX) mask_cnt++;
        }
        float sc = 1.0f;
        if (eng->token_dropout && len > 0) {
            float mask_ratio_obs = (float)mask_cnt / (float)len;
            sc = (1.0f - 0.15f * 0.8f) / (1.0f - mask_ratio_obs);
        }
        for (int p = 0; p < len; ++p) {
            eng->h_tok_scale[s0 + p] = sc;
        }
        for (int p = 0; p < len; p += qr) {
            eng->h_q_tile_seq[total_q_tiles] = b;
            eng->h_q_tile_pos[total_q_tiles] = p;
            total_q_tiles++;
        }
    }

    Esm2BucketPlan *chosen = nullptr;
    for (auto &bp : eng->buckets) {
        if (bp.T_bucket >= total_tokens && bp.max_q_tiles >= total_q_tiles) {
            chosen = &bp;
            break;
        }
    }
    if (!chosen) return -2;
#ifndef FASTBIO_EXACT_TUNE
    int rc = ensure_esm2_bucket(eng, *chosen);
    if (rc != 0) return rc;
#endif

    eng->h_meta[0] = total_tokens;
    eng->h_meta[1] = total_q_tiles;
    eng->h_meta[2] = n_seqs;
    eng->h_meta[3] = 0;
    memcpy(eng->h_tok_ids, token_ids, (size_t)total_tokens * sizeof(int32_t));
    memcpy(eng->h_cu_seqlens, cu_seqlens, (size_t)(n_seqs + 1) * sizeof(int32_t));

    ESM2_CUDA_RET_INT(cudaMemcpyAsync(eng->d_meta, eng->h_meta, 4 * sizeof(int), cudaMemcpyHostToDevice, eng->stream));
    ESM2_CUDA_RET_INT(cudaMemcpyAsync(eng->d_tok_ids, eng->h_tok_ids, (size_t)total_tokens * sizeof(int32_t), cudaMemcpyHostToDevice, eng->stream));
    ESM2_CUDA_RET_INT(cudaMemcpyAsync(eng->d_tok_pos, eng->h_tok_pos, (size_t)total_tokens * sizeof(int32_t), cudaMemcpyHostToDevice, eng->stream));
    ESM2_CUDA_RET_INT(cudaMemcpyAsync(eng->d_tok_scale, eng->h_tok_scale, (size_t)total_tokens * sizeof(float), cudaMemcpyHostToDevice, eng->stream));
    ESM2_CUDA_RET_INT(cudaMemcpyAsync(eng->d_cu_seqlens, eng->h_cu_seqlens, (size_t)(n_seqs + 1) * sizeof(int32_t), cudaMemcpyHostToDevice, eng->stream));
    ESM2_CUDA_RET_INT(cudaMemcpyAsync(eng->d_q_tile_seq, eng->h_q_tile_seq, (size_t)total_q_tiles * sizeof(int32_t), cudaMemcpyHostToDevice, eng->stream));
    ESM2_CUDA_RET_INT(cudaMemcpyAsync(eng->d_q_tile_pos, eng->h_q_tile_pos, (size_t)total_q_tiles * sizeof(int32_t), cudaMemcpyHostToDevice, eng->stream));

#ifdef FASTBIO_EXACT_TUNE
    int rc = ensure_esm2_bucket(eng, *chosen);
    if (rc != 0) return rc;
    const bool audit = !fb_probe::flag("FASTBIO_EXACT_CONTROL");
    fb_probe::Audit verification;
    if (eng->use_graphs && !chosen->graph_exec) return -72;
    if (!verification.reference(
            {&chosen->qkv.probe, &chosen->o_proj.probe,
             &chosen->fc1.probe, &chosen->fc2.probe}, audit,
            [&]() { return probe_body(eng, *chosen); }, eng->stream,
            eng->d_final_f32, size_t(total_tokens) * eng->d_model)) return -73;
#ifdef FASTBIO_MMA_EXPERIMENT
    if (chosen->dispatch.issued != eng->num_layers) return -76;
    chosen->dispatch.issued = 0;
#endif
    if (!verification.begin(eng->stream)) return -75;
#endif

    if (chosen->graph_exec) {
        ESM2_CUDA_RET_INT(cudaGraphLaunch(chosen->graph_exec, eng->stream));
    } else {
        cublasStatus_t rs;
        if (eng->precision == ESM2_PREC_FP16) rs = record_esm2_body<__half>(eng, *chosen, eng->stream);
        else if (eng->precision == ESM2_PREC_BF16) rs = record_esm2_body<__nv_bfloat16>(eng, *chosen, eng->stream);
        else rs = record_esm2_body<float>(eng, *chosen, eng->stream);
        if (rs != CUBLAS_STATUS_SUCCESS) return (int)rs;
    }

#ifdef FASTBIO_EXACT_TUNE
    if (!verification.check(eng->stream, chosen->graph_exec != nullptr, audit,
            eng->d_final_f32, size_t(total_tokens) * eng->d_model)) return -74;
#ifdef FASTBIO_MMA_EXPERIMENT
    if (!chosen->dispatch.report(chosen->graph_exec != nullptr, eng->num_layers,
                                 eng->head_dim, total_tokens, chosen->T_bucket)) return -76;
#endif
#endif

    ESM2_CUDA_RET_INT(cudaMemcpyAsync(per_tok_out, eng->d_final_f32, (size_t)total_tokens * eng->d_model * sizeof(float), cudaMemcpyDeviceToHost, eng->stream));
    ESM2_CUDA_RET_INT(cudaStreamSynchronize(eng->stream));
    return 0;
}

} /* extern "C" */
