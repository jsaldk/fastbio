#include "catapro_cuda.h"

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
#include <vector>

using namespace nvcuda;

static constexpr size_t CUBLAS_WS_BYTES = 32ull * 1024ull * 1024ull;
static constexpr int MAX_SEQS_PER_BATCH = 256;
static constexpr int MAX_REL_DIST = 128;
static constexpr int REL_LUT_LEN = 2 * MAX_REL_DIST + 1; /* 257 */

/* Relative bucket LUT in constant memory (257 bytes -> single L1/const broadcast) */
__constant__ uint8_t c_rel_bucket[REL_LUT_LEN];

#define CUDA_RET_NULL(call)                                                                  \
    do {                                                                                     \
        cudaError_t _e = (call);                                                             \
        if (_e != cudaSuccess) {                                                             \
            if (err_buf && err_cap > 0) {                                                    \
                snprintf(err_buf, err_cap, "CUDA error at %s:%d: %s", "catapro_cuda.cu", __LINE__, \
                         cudaGetErrorString(_e));                                            \
            }                                                                                \
            return nullptr;                                                                  \
        }                                                                                    \
    } while (0)

#define CUBLAS_RET_NULL(call)                                                                \
    do {                                                                                     \
        cublasStatus_t _s = (call);                                                          \
        if (_s != CUBLAS_STATUS_SUCCESS) {                                                   \
            if (err_buf && err_cap > 0) {                                                    \
                snprintf(err_buf, err_cap, "cuBLASLt error %d at %s:%d", (int)_s, "catapro_cuda.cu", \
                         __LINE__);                                                          \
            }                                                                                \
            return nullptr;                                                                  \
        }                                                                                    \
    } while (0)

#define CUDA_RET_INT(call)                                                                   \
    do {                                                                                     \
        cudaError_t _e = (call);                                                             \
        if (_e != cudaSuccess) {                                                             \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", "catapro_cuda.cu", __LINE__,          \
                    cudaGetErrorString(_e));                                                 \
            return (int)_e;                                                                  \
        }                                                                                    \
    } while (0)

template <typename T>
__device__ __forceinline__ float to_f32(T v);
template <>
__device__ __forceinline__ float to_f32<float>(float v) { return v; }
template <>
__device__ __forceinline__ float to_f32<__half>(__half v) { return __half2float(v); }
template <>
__device__ __forceinline__ float to_f32<__nv_bfloat16>(__nv_bfloat16 v) { return __bfloat162float(v); }

template <typename T>
__device__ __forceinline__ T from_f32(float v);
template <>
__device__ __forceinline__ float from_f32<float>(float v) { return v; }
template <>
__device__ __forceinline__ __half from_f32<__half>(float v) { return __float2half_rn(v); }
template <>
__device__ __forceinline__ __nv_bfloat16 from_f32<__nv_bfloat16>(float v) { return __float2bfloat16_rn(v); }

static inline float host_f16_to_f32(uint16_t h) {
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

static void build_rel_bucket_lut(int num_buckets, int max_distance, uint8_t lut[REL_LUT_LEN]) {
    int half_b = num_buckets / 2;
    int max_exact = half_b / 2;
    double log_denom = std::log((double)max_distance / (double)max_exact);
    for (int rel = -MAX_REL_DIST; rel <= MAX_REL_DIST; ++rel) {
        int b = (rel > 0) ? half_b : 0;
        int n = std::abs(rel);
        if (n < max_exact) {
            b += n;
        } else {
            int val = max_exact + (int)(std::log((double)n / (double)max_exact) / log_denom * (half_b - max_exact));
            if (val > half_b - 1) val = half_b - 1;
            b += val;
        }
        lut[rel + MAX_REL_DIST] = (uint8_t)b;
    }
}

/* -------------------------------------------------------------------------- */
/* Kernels: Embed lookup, Fused Residual+RMSNorm, ReLU, Gated-GELU, MeanPool  */
/* -------------------------------------------------------------------------- */

/* Embed lookup -> FP32 residual stream d_x[T_bucket, D] + first RMSNorm -> d_norm[T_bucket, D] (T) */
template <typename T>
__global__ void k_embed_and_rmsnorm(
    const int *__restrict__ d_meta,       /* [0]=total_tokens */
    const int32_t *__restrict__ tok_ids,
    const float *__restrict__ embed_f32,  /* [vocab_size, D] */
    const float *__restrict__ ln0_w,      /* [D] */
    float *__restrict__ x_f32,            /* [T_bucket, D] */
    T *__restrict__ norm_out,             /* [T_bucket, D] */
    int D,
    float eps
) {
    int t = blockIdx.x;
    int tid = threadIdx.x;
    int T_real = d_meta[0];

    float *xo = x_f32 + (size_t)t * D;
    T *no = norm_out + (size_t)t * D;

    if (t >= T_real) {
        for (int j = tid; j < D; j += blockDim.x) {
            xo[j] = 0.0f;
            no[j] = from_f32<T>(0.0f);
        }
        return;
    }

    int id = tok_ids[t];
    const float *emb = embed_f32 + (size_t)id * D;

    float ss = 0.0f;
    for (int j = tid; j < D; j += blockDim.x) {
        float v = emb[j];
        xo[j] = v;
        ss += v * v;
    }

    /* Warp + block reduction */
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
    __shared__ float s_warp[8];
    int wid = tid >> 5;
    int lane = tid & 31;
    if (lane == 0) s_warp[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        int nwarps = blockDim.x >> 5;
        float v = (lane < nwarps) ? s_warp[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
        if (lane == 0) s_warp[0] = rsqrtf(v / (float)D + eps);
    }
    __syncthreads();
    float inv_rms = s_warp[0];

    for (int j = tid; j < D; j += blockDim.x) {
        float v = xo[j] * inv_rms * ln0_w[j];
        no[j] = from_f32<T>(v);
    }
}

/* Fused residual add + RMSNorm: x_f32 += delta; norm_out = rmsnorm(x_f32, ln_w)
 * If norm_out_f32 != nullptr (final layer norm), writes FP32 output instead of T. */
template <typename T>
__global__ void k_add_rmsnorm(
    const int *__restrict__ d_meta,
    float *__restrict__ x_f32,
    const T *__restrict__ delta,
    const float *__restrict__ ln_w,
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
            for (int j = tid; j < D; j += blockDim.x) no[j] = from_f32<T>(0.0f);
        }
        return;
    }

    const T *dl = delta + (size_t)t * D;
    float ss = 0.0f;
    for (int j = tid; j < D; j += blockDim.x) {
        float v = xo[j] + to_f32(dl[j]);
        xo[j] = v;
        ss += v * v;
    }

    for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
    __shared__ float s_warp[8];
    int wid = tid >> 5;
    int lane = tid & 31;
    if (lane == 0) s_warp[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        int nwarps = blockDim.x >> 5;
        float v = (lane < nwarps) ? s_warp[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
        if (lane == 0) s_warp[0] = rsqrtf(v / (float)D + eps);
    }
    __syncthreads();
    float inv_rms = s_warp[0];

    if (norm_out_t) {
        T *no = norm_out_t + (size_t)t * D;
        for (int j = tid; j < D; j += blockDim.x) {
            no[j] = from_f32<T>(xo[j] * inv_rms * ln_w[j]);
        }
    }
    if (norm_out_f32) {
        float *no = norm_out_f32 + (size_t)t * D;
        for (int j = tid; j < D; j += blockDim.x) {
            no[j] = xo[j] * inv_rms * ln_w[j];
        }
    }
}

template <typename T>
__global__ void k_relu_inplace(T *__restrict__ x, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = to_f32(x[i]);
        if (v < 0.0f) x[i] = from_f32<T>(0.0f);
    }
}

/* Fused T5 v1.1 Gated-GELU (gelu_new):
 * Input: in_2d[T_bucket, 2 * d_ff], Output: out[T_bucket, d_ff] */
template <typename T>
__global__ void k_gated_gelu_new(
    const int *__restrict__ d_meta,
    const T *__restrict__ in_2d,
    T *__restrict__ out,
    int d_ff
) {
    int t = blockIdx.x;
    int T_real = d_meta[0];
    T *o = out + (size_t)t * d_ff;
    if (t >= T_real) {
        for (int j = threadIdx.x; j < d_ff; j += blockDim.x) o[j] = from_f32<T>(0.0f);
        return;
    }
    const T *a = in_2d + (size_t)t * (2 * d_ff);
    const T *b = a + d_ff;
    const float c0 = 0.7978845608028654f; /* sqrt(2/pi) */
    const float c1 = 0.044715f;
    for (int j = threadIdx.x; j < d_ff; j += blockDim.x) {
        float x = to_f32(a[j]);
        float u = to_f32(b[j]);
        float inner = c0 * (x + c1 * x * x * x);
        float g = 0.5f * x * (1.0f + tanhf(inner));
        o[j] = from_f32<T>(g * u);
    }
}

/* VarLen mean pooling excluding final EOS token (CataPro: embedding[:seq_len - 1].mean(axis=0)) */
__global__ void k_varlen_mean_pool(
    const int *__restrict__ d_meta,        /* [2] = n_seqs */
    const int32_t *__restrict__ cu_seqlens,
    const float *__restrict__ h_final,     /* [T_bucket, D] */
    float *__restrict__ mean_out,          /* [n_seqs, D] */
    int D
) {
    int b = blockIdx.x;
    int n_seqs = d_meta[2];
    if (b >= n_seqs) return;
    int s0 = cu_seqlens[b];
    int s1 = cu_seqlens[b + 1];
    int len = s1 - s0 - 1; /* drop final EOS token */
    if (len < 1) len = s1 - s0;
    double inv_len = (len > 0) ? (1.0 / (double)len) : 0.0;
    for (int j = threadIdx.x; j < D; j += blockDim.x) {
        double acc = 0.0;
        for (int t = s0; t < s0 + len; ++t) {
            acc += (double)h_final[(size_t)t * D + j];
        }
        mean_out[(size_t)b * D + j] = (float)(acc * inv_len);
    }
}

/* -------------------------------------------------------------------------- */
/* Fused VarLen FlashAttention-2 with T5 Relative Position Bias               */
/* -------------------------------------------------------------------------- */

/* WMMA Tensor-Core path for __half (sm_75+) and __nv_bfloat16 (sm_80+).
 * Block = 128 threads (4 warps), tile BR=32 queries x BC=32 keys, HEAD_DIM in {64, 128}.
 * Static shared memory <= 42 KB (fits all sm_75..sm_120 without dynamic smem carveout). */
#if defined(FASTBIO_MMA_EXPERIMENT) && defined(FASTBIO_MMA_PRAGMA)
#pragma nv_mma_throughput
#endif
template <typename T, int HEAD_DIM>
__global__ void k_t5_flash_attn_wmma(
    const int *__restrict__ d_meta,         /* [1] = total_q_tiles */
    const int32_t *__restrict__ cu_seqlens,
    const int32_t *__restrict__ q_tile_seq,
    const int32_t *__restrict__ q_tile_pos,
    const T *__restrict__ qkv,              /* [T_bucket, 3 * H * HEAD_DIM] */
    const float *__restrict__ rel_bias_hb,  /* [H, 32] */
    T *__restrict__ out,                    /* [T_bucket, H * HEAD_DIM] */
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

    constexpr int D_PAD = HEAD_DIM + 8; /* multiple of 8 for WMMA + bank-conflict avoidance */
    constexpr int BC = 32;
    constexpr int BC_PAD = 40;

    __shared__ __align__(16) T s_Q[32 * D_PAD];
    __shared__ __align__(16) T s_KV[32 * D_PAD];
    __shared__ __align__(16) float s_S[32 * 32]; /* reused as 4 x (16x16) staging buffer for PV */
    __shared__ __align__(16) T s_P[32 * BC_PAD];
    __shared__ __align__(16) float s_O[32 * HEAD_DIM];
    __shared__ float s_bias[32];
    __shared__ float s_alpha[32];
    __shared__ float s_l[32];

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;

    if (tid < 32) {
        s_bias[tid] = rel_bias_hb[h * 32 + tid];
    }

    const size_t hd = (size_t)H * HEAD_DIM;
    const size_t qkv_stride = 3 * hd;
    const size_t h_off = (size_t)h * HEAD_DIM;

    /* Vectorized 128-bit load of Q tile [32, HEAD_DIM] (8 half/bf16 per uint4) + float4 zero s_O */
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

    /* Online softmax running stats per warp (each warp owns 8 query rows: wid*8 + 0..7) */
    float m_reg[8];
    float l_reg[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        m_reg[k] = -1e30f;
        l_reg[k] = 0.0f;
    }
    __syncthreads();

    /* Iterate over K/V blocks of BC = 32 */
    for (int k0 = 0; k0 < seq_len; k0 += BC) {
        int k_cols = seq_len - k0;
        if (k_cols > BC) k_cols = BC;

        /* 1. Vectorized 128-bit load of K tile [32, HEAD_DIM] into s_KV */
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

        /* 2. S[32, 32] = Q[32, D] @ K[32, D]^T (no 1/sqrt(d) scaling in T5!) */
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
        constexpr bool can_wmma =
            (std::is_same<T, __half>::value) ||
            (std::is_same<T, __nv_bfloat16>::value && __CUDA_ARCH__ >= 800);
        if constexpr (can_wmma) {
            int wm = (wid >> 1) * 16; /* 0 or 16 */
            int wn = (wid & 1) * 16;  /* 0 or 16 */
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
                    acc += to_f32(s_Q[r * D_PAD + d]) * to_f32(s_KV[c * D_PAD + d]);
                }
                s_S[r * 32 + c] = acc;
            }
        }
        __syncthreads();

        /* 3. Fused T5 relative position bias + online softmax (each warp handles 8 rows, 32 lanes = 32 keys) */
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            int r = wid * 8 + k;
            float val = -1e30f;
            if (r < q_rows && lane < k_cols) {
                int rel = (k0 + lane) - (q0 + r);
                if (rel < -MAX_REL_DIST) rel = -MAX_REL_DIST;
                if (rel > MAX_REL_DIST) rel = MAX_REL_DIST;
                uint8_t bkt = c_rel_bucket[rel + MAX_REL_DIST];
                val = s_S[r * 32 + lane] + s_bias[bkt];
            }
            /* Warp-wide max */
            float rmax = val;
            for (int off = 16; off > 0; off >>= 1) {
                rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, off));
            }
            float m_old = m_reg[k];
            float m_new = fmaxf(m_old, rmax);
            float alpha = (m_old > -1e29f) ? expf(m_old - m_new) : 0.0f;
            float p = (r < q_rows && lane < k_cols) ? expf(val - m_new) : 0.0f;

            /* Warp-wide sum */
            float rsum = p;
            for (int off = 16; off > 0; off >>= 1) {
                rsum += __shfl_xor_sync(0xffffffffu, rsum, off);
            }
            m_reg[k] = m_new;
            l_reg[k] = l_reg[k] * alpha + rsum;
            s_P[r * BC_PAD + lane] = from_f32<T>(p);
            if (lane == 0) {
                s_alpha[r] = alpha;
            }
        }

        /* 4. Vectorized 128-bit load of V tile [32, HEAD_DIM] into s_KV (after sync so K read finished) */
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
        /* Vectorized float4 rescale of existing s_O by s_alpha[r] while V loads */
        constexpr int F4_PER_ROW = HEAD_DIM / 4;
        for (int v = tid; v < 32 * F4_PER_ROW; v += 128) {
            int r = v / F4_PER_ROW;
            float a = s_alpha[r];
            float4 cur = s_O_f4[v];
            cur.x *= a; cur.y *= a; cur.z *= a; cur.w *= a;
            s_O_f4[v] = cur;
        }
        __syncthreads();

        /* 5. s_O[32, HEAD_DIM] += s_P[32, 32] @ s_KV[32, HEAD_DIM] */
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
        if constexpr (can_wmma) {
            constexpr int N_TILES = HEAD_DIM / 16; /* 4 for D=64, 8 for D=128 */
            constexpr int TOTAL_TILES = 2 * N_TILES;
            float *warp_pv = s_S + wid * 256; /* 16x16 float staging per warp */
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
                    acc += to_f32(s_P[r * BC_PAD + c]) * to_f32(s_KV[c * D_PAD + d]);
                }
                s_O[idx] += acc;
            }
        }
        __syncthreads();
    }

    /* Save final normalizer l_reg into s_l */
    if (lane == 0) {
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            s_l[wid * 8 + k] = (l_reg[k] > 0.0f) ? (1.0f / l_reg[k]) : 0.0f;
        }
    }
    __syncthreads();

    /* Normalize and write O[q_rows, HEAD_DIM] */
    for (int idx = tid; idx < q_rows * HEAD_DIM; idx += 128) {
        int r = idx / HEAD_DIM;
        int d = idx - r * HEAD_DIM;
        size_t tok = (size_t)(seq_start + q0 + r);
        out[tok * hd + h_off + d] = from_f32<T>(s_O[idx] * s_l[r]);
    }
}

/* Exact FP32 VarLen FlashAttention-2 (used for FP32 / TF32 precision) */
template <int HEAD_DIM>
__global__ void k_t5_flash_attn_f32(
    const int *__restrict__ d_meta,
    const int32_t *__restrict__ cu_seqlens,
    const int32_t *__restrict__ q_tile_seq,
    const int32_t *__restrict__ q_tile_pos,
    const float *__restrict__ qkv,
    const float *__restrict__ rel_bias_hb,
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

    /* 16 rows x 32 keys tile; 128 threads = 4 warps, each warp handles 4 query rows */
    constexpr int BR = 16;
    constexpr int BC = 32;

    __shared__ float s_Q[BR * HEAD_DIM];
    __shared__ float s_KV[BC * HEAD_DIM];
    __shared__ float s_P[BR * BC];
    __shared__ float s_O[BR * HEAD_DIM];
    __shared__ float s_bias[32];
    __shared__ float s_alpha[BR];
    __shared__ float s_l[BR];

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;

    if (tid < 32) s_bias[tid] = rel_bias_hb[h * 32 + tid];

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

        /* Each warp handles 4 rows, 32 lanes = 32 keys */
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int r = wid * 4 + k;
            float val = -1e30f;
            if (r < q_rows && lane < k_cols) {
                float dot = 0.0f;
                const float *qr = s_Q + r * HEAD_DIM;
                const float *kc = s_KV + lane * HEAD_DIM;
                for (int d = 0; d < HEAD_DIM; ++d) dot += qr[d] * kc[d];
                int rel = (k0 + lane) - (q0 + r);
                if (rel < -MAX_REL_DIST) rel = -MAX_REL_DIST;
                if (rel > MAX_REL_DIST) rel = MAX_REL_DIST;
                val = dot + s_bias[c_rel_bucket[rel + MAX_REL_DIST]];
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
/* cuBLASLt GEMM Plan with optional ReLU epilogue & heuristic autotuning      */
/* -------------------------------------------------------------------------- */

struct GemmPlan {
    cublasLtMatmulDesc_t desc = nullptr;
    cublasLtMatrixLayout_t a_layout = nullptr;
    cublasLtMatrixLayout_t b_layout = nullptr;
    cublasLtMatrixLayout_t c_layout = nullptr;
    cublasLtMatmulAlgo_t algo{};
    bool has_algo = false;
#ifdef FASTBIO_EXACT_TUNE
    mutable fb_probe::Plan probe;
#endif
    bool epilogue_relu = false;

    void destroy() {
        if (desc) cublasLtMatmulDescDestroy(desc);
        if (a_layout) cublasLtMatrixLayoutDestroy(a_layout);
        if (b_layout) cublasLtMatrixLayoutDestroy(b_layout);
        if (c_layout) cublasLtMatrixLayoutDestroy(c_layout);
        desc = nullptr;
        a_layout = b_layout = c_layout = nullptr;
        has_algo = false;
        epilogue_relu = false;
    }

    /* Computes row-major C[M, N] = A[M, K] @ B[N, K]^T */
    cublasStatus_t init(
        cublasLtHandle_t handle,
        cublasComputeType_t compute_type,
        cudaDataType_t dtype,
        int M, int N, int K,
        bool want_relu,
        const void *tune_B = nullptr,
        const void *tune_A = nullptr,
        void *tune_C = nullptr,
        void *workspace = nullptr,
        cudaStream_t stream = nullptr
    ) {
        auto try_setup = [&](bool with_relu) -> cublasStatus_t {
            destroy();
            cublasStatus_t s = cublasLtMatmulDescCreate(&desc, compute_type, CUDA_R_32F);
            if (s != CUBLAS_STATUS_SUCCESS) return s;
            cublasOperation_t op_t = CUBLAS_OP_T;
            cublasOperation_t op_n = CUBLAS_OP_N;
            s = cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_t, sizeof(op_t));
            if (s != CUBLAS_STATUS_SUCCESS) return s;
            s = cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_n, sizeof(op_n));
            if (s != CUBLAS_STATUS_SUCCESS) return s;
            if (with_relu) {
                cublasLtEpilogue_t ep = CUBLASLT_EPILOGUE_RELU;
                s = cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &ep, sizeof(ep));
                if (s != CUBLAS_STATUS_SUCCESS) return s;
            }
            s = cublasLtMatrixLayoutCreate(&a_layout, dtype, K, N, K);
            if (s != CUBLAS_STATUS_SUCCESS) return s;
            s = cublasLtMatrixLayoutCreate(&b_layout, dtype, K, M, K);
            if (s != CUBLAS_STATUS_SUCCESS) return s;
            s = cublasLtMatrixLayoutCreate(&c_layout, dtype, N, M, N);
            if (s != CUBLAS_STATUS_SUCCESS) return s;

            cublasLtMatmulPreference_t pref = nullptr;
            s = cublasLtMatmulPreferenceCreate(&pref);
            if (s != CUBLAS_STATUS_SUCCESS) return s;
            size_t ws = CUBLAS_WS_BYTES;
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
            epilogue_relu = with_relu;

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
                        workspace, CUBLAS_WS_BYTES, stream
                    );
                    if (rs != CUBLAS_STATUS_SUCCESS) continue;
                    cudaEventRecord(ev0, stream);
                    for (int r = 0; r < 2; ++r) {
                        cublasLtMatmul(
                            handle, desc, &alpha, tune_B, a_layout, tune_A, b_layout,
                            &beta, tune_C, c_layout, tune_C, c_layout, &results[i].algo,
                            workspace, CUBLAS_WS_BYTES, stream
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
        };

        if (want_relu) {
            cublasStatus_t s = try_setup(true);
            if (s == CUBLAS_STATUS_SUCCESS) return s;
        }
        return try_setup(false);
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
                                            workspace, CUBLAS_WS_BYTES, stream))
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
            workspace, CUBLAS_WS_BYTES,
            stream
        );
    }
};

struct LayerDeviceWeights {
    float *d_attn_ln = nullptr;
    void *d_qkv = nullptr;
    void *d_o = nullptr;
    float *d_ffn_ln = nullptr;
    void *d_wi = nullptr;
    void *d_wo = nullptr;
};

struct BucketPlan {
    int T_bucket = 0;
    int max_q_tiles = 0;
    bool initialized = false;
    GemmPlan qkv;
    GemmPlan o_proj;
    GemmPlan wi;
    GemmPlan wo;
    cudaGraphExec_t graph_exec = nullptr;
#if defined(FASTBIO_EXACT_TUNE) && defined(FASTBIO_MMA_EXPERIMENT)
    mutable fb_probe::Dispatch dispatch;
#endif

    void destroy() {
        qkv.destroy();
        o_proj.destroy();
        wi.destroy();
        wo.destroy();
        if (graph_exec) {
            cudaGraphExecDestroy(graph_exec);
            graph_exec = nullptr;
        }
        initialized = false;
    }
};

struct CataproT5CudaEngine {
    int device_id = 0;
    int precision = CATAPRO_PREC_FP16;
    char device_name[320]{};
    size_t vram_bytes = 0;

    int vocab_size = 0;
    int d_model = 0;
    int d_kv = 0;
    int num_heads = 0;
    int d_ff = 0;
    int num_layers = 0;
    int ffn_type = 0;
    float rms_eps = 1e-6f;
    int max_tokens = 8192;
    int q_tile_rows = 32;
    bool use_graphs = true;

    cublasLtHandle_t lt = nullptr;
    cudaStream_t stream = nullptr;
    void *d_cublas_ws = nullptr;

    /* Weights */
    float *d_embed_f32 = nullptr;
    float *d_rel_bias = nullptr;
    float *d_final_ln = nullptr;
    std::vector<LayerDeviceWeights> layers;

    /* Scratch buffers */
    int *d_meta = nullptr;         /* [0]=total_tokens, [1]=total_q_tiles, [2]=n_seqs */
    int32_t *d_tok_ids = nullptr;
    int32_t *d_cu_seqlens = nullptr;
    int32_t *d_q_tile_seq = nullptr;
    int32_t *d_q_tile_pos = nullptr;

    float *d_x_f32 = nullptr;       /* [max_tokens, d_model] */
    float *d_final_f32 = nullptr;   /* [max_tokens, d_model] */
    float *d_mean_out = nullptr;    /* [MAX_SEQS_PER_BATCH, d_model] */
    void *d_norm = nullptr;         /* [max_tokens, d_model] (T) */
    void *d_qkv = nullptr;          /* [max_tokens, 3*H*D] (T) */
    void *d_attn_out = nullptr;     /* [max_tokens, H*D] (T) */
    void *d_delta = nullptr;        /* [max_tokens, d_model] (T) */
    void *d_ffn_in = nullptr;       /* [max_tokens, wi_rows] (T) */
    void *d_ffn_act = nullptr;      /* [max_tokens, d_ff] (T, only needed if ffn_type==1) */

    /* Pinned host staging */
    int *h_meta = nullptr;
    int32_t *h_tok_ids = nullptr;
    int32_t *h_cu_seqlens = nullptr;
    int32_t *h_q_tile_seq = nullptr;
    int32_t *h_q_tile_pos = nullptr;
    float *h_mean_out = nullptr;

    std::vector<BucketPlan> buckets;
};

template <typename T>
static cublasStatus_t record_t5_body(CataproT5CudaEngine *eng, const BucketPlan &bp, cudaStream_t stream) {
#if defined(FASTBIO_EXACT_TUNE) && defined(FASTBIO_MMA_EXPERIMENT)
    bp.dispatch.issued = 0;
#endif
    const int T_b = bp.T_bucket;
    const int D = eng->d_model;
    const int H = eng->num_heads;
    const int HD = H * eng->d_kv;
    const int d_ff = eng->d_ff;
    const float eps = eng->rms_eps;
    const bool is_f32 = std::is_same<T, float>::value;

    /* 1. Embedding lookup + layer 0 RMSNorm */
    k_embed_and_rmsnorm<T><<<T_b, 256, 0, stream>>>(
        eng->d_meta, eng->d_tok_ids, eng->d_embed_f32, eng->layers[0].d_attn_ln,
        eng->d_x_f32, (T *)eng->d_norm, D, eps
    );

    for (int l = 0; l < eng->num_layers; ++l) {
        const LayerDeviceWeights &lw = eng->layers[l];
        cublasStatus_t s;

        /* 2. Fused QKV GEMM */
        s = bp.qkv.run(eng->lt, lw.d_qkv, eng->d_norm, eng->d_qkv, eng->d_cublas_ws, stream);
        if (s != CUBLAS_STATUS_SUCCESS) return s;

        /* 3. Fused VarLen FlashAttention-2 with T5 relative position bias */
        dim3 attn_grid(bp.max_q_tiles, H);
        if constexpr (std::is_same<T, float>::value) {
            if (eng->d_kv == 128) {
                k_t5_flash_attn_f32<128><<<attn_grid, 128, 0, stream>>>(
                    eng->d_meta, eng->d_cu_seqlens, eng->d_q_tile_seq, eng->d_q_tile_pos,
                    (const float *)eng->d_qkv, eng->d_rel_bias, (float *)eng->d_attn_out, H
                );
            } else {
                k_t5_flash_attn_f32<64><<<attn_grid, 128, 0, stream>>>(
                    eng->d_meta, eng->d_cu_seqlens, eng->d_q_tile_seq, eng->d_q_tile_pos,
                    (const float *)eng->d_qkv, eng->d_rel_bias, (float *)eng->d_attn_out, H
                );
            }
        } else {
            if (eng->d_kv == 128) {
                k_t5_flash_attn_wmma<T, 128><<<attn_grid, 128, 0, stream>>>(
                    eng->d_meta, eng->d_cu_seqlens, eng->d_q_tile_seq, eng->d_q_tile_pos,
                    (const T *)eng->d_qkv, eng->d_rel_bias, (T *)eng->d_attn_out, H
                );
            } else {
                k_t5_flash_attn_wmma<T, 64><<<attn_grid, 128, 0, stream>>>(
                    eng->d_meta, eng->d_cu_seqlens, eng->d_q_tile_seq, eng->d_q_tile_pos,
                    (const T *)eng->d_qkv, eng->d_rel_bias, (T *)eng->d_attn_out, H
                );
            }
#if defined(FASTBIO_EXACT_TUNE) && defined(FASTBIO_MMA_EXPERIMENT)
            ++bp.dispatch.issued;
#endif
        }

        /* 4. O projection */
        s = bp.o_proj.run(eng->lt, lw.d_o, eng->d_attn_out, eng->d_delta, eng->d_cublas_ws, stream);
        if (s != CUBLAS_STATUS_SUCCESS) return s;

        /* 5. Fused residual add + FFN RMSNorm */
        k_add_rmsnorm<T><<<T_b, 256, 0, stream>>>(
            eng->d_meta, eng->d_x_f32, (const T *)eng->d_delta, lw.d_ffn_ln,
            (T *)eng->d_norm, nullptr, D, eps
        );

        /* 6. FFN */
        if (eng->ffn_type == 0) {
            /* ProtT5 ReLU FFN */
            s = bp.wi.run(eng->lt, lw.d_wi, eng->d_norm, eng->d_ffn_in, eng->d_cublas_ws, stream);
            if (s != CUBLAS_STATUS_SUCCESS) return s;
            if (!bp.wi.epilogue_relu) {
                size_t n_el = (size_t)T_b * d_ff;
                k_relu_inplace<T><<<(n_el + 255) / 256, 256, 0, stream>>>((T *)eng->d_ffn_in, n_el);
            }
            s = bp.wo.run(eng->lt, lw.d_wo, eng->d_ffn_in, eng->d_delta, eng->d_cublas_ws, stream);
            if (s != CUBLAS_STATUS_SUCCESS) return s;
        } else {
            /* MolT5 Gated-GELU FFN */
            s = bp.wi.run(eng->lt, lw.d_wi, eng->d_norm, eng->d_ffn_in, eng->d_cublas_ws, stream);
            if (s != CUBLAS_STATUS_SUCCESS) return s;
            k_gated_gelu_new<T><<<T_b, 256, 0, stream>>>(
                eng->d_meta, (const T *)eng->d_ffn_in, (T *)eng->d_ffn_act, d_ff
            );
            s = bp.wo.run(eng->lt, lw.d_wo, eng->d_ffn_act, eng->d_delta, eng->d_cublas_ws, stream);
            if (s != CUBLAS_STATUS_SUCCESS) return s;
        }

        /* 7. Fused residual add + next layer attn RMSNorm (or final RMSNorm on last layer) */
        if (l + 1 < eng->num_layers) {
            k_add_rmsnorm<T><<<T_b, 256, 0, stream>>>(
                eng->d_meta, eng->d_x_f32, (const T *)eng->d_delta, eng->layers[l + 1].d_attn_ln,
                (T *)eng->d_norm, nullptr, D, eps
            );
        } else {
            k_add_rmsnorm<T><<<T_b, 256, 0, stream>>>(
                eng->d_meta, eng->d_x_f32, (const T *)eng->d_delta, eng->d_final_ln,
                nullptr, eng->d_final_f32, D, eps
            );
        }
    }

    /* 8. Fused VarLen mean pooling (excluding final EOS) */
    k_varlen_mean_pool<<<MAX_SEQS_PER_BATCH, 256, 0, stream>>>(
        eng->d_meta, eng->d_cu_seqlens, eng->d_final_f32, eng->d_mean_out, D
    );
    (void)is_f32;
    (void)HD;
    return CUBLAS_STATUS_SUCCESS;
}

static cudaError_t upload_weight_matrix(
    const void *src,
    int src_dtype, /* 0 = FP32, 1 = FP16 */
    size_t n_elems,
    int target_prec,
    void **dst_out,
    size_t &vram_acc
) {
    bool dst_fp16 = (target_prec == CATAPRO_PREC_FP16);
    bool dst_bf16 = (target_prec == CATAPRO_PREC_BF16);

    if (dst_fp16) {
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
    } else if (dst_bf16) {
        size_t bytes = n_elems * sizeof(__nv_bfloat16);
        vram_acc += bytes;
        cudaError_t e = cudaMalloc(dst_out, bytes);
        if (e != cudaSuccess) return e;
        std::vector<__nv_bfloat16> tmp(n_elems);
        if (src_dtype == 1) {
            const uint16_t *hp = (const uint16_t *)src;
            for (size_t i = 0; i < n_elems; ++i) tmp[i] = __float2bfloat16_rn(host_f16_to_f32(hp[i]));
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
        for (size_t i = 0; i < n_elems; ++i) tmp[i] = host_f16_to_f32(hp[i]);
        return cudaMemcpy(*dst_out, tmp.data(), bytes, cudaMemcpyHostToDevice);
    }
}

extern "C" {

int catapro_cuda_probe(int device_id, char *name_buf, size_t name_cap, int *sm_out) {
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

CataproT5CudaEngine *catapro_t5_cuda_create(
    int device_id,
    int precision,
    int max_tokens,
    const CataproT5WeightsDesc *w,
    char *err_buf,
    size_t err_cap
) {
    if (!w || (w->d_kv != 64 && w->d_kv != 128)) {
        if (err_buf && err_cap > 0) snprintf(err_buf, err_cap, "unsupported d_kv=%d (expected 64 or 128)", w ? w->d_kv : -1);
        return nullptr;
    }

    int count = 0;
    CUDA_RET_NULL(cudaGetDeviceCount(&count));
    if (count <= 0 || device_id < 0 || device_id >= count) {
        if (err_buf && err_cap > 0) snprintf(err_buf, err_cap, "invalid CUDA device %d (count=%d)", device_id, count);
        return nullptr;
    }
    CUDA_RET_NULL(cudaSetDevice(device_id));
    cudaDeviceProp prop{};
    CUDA_RET_NULL(cudaGetDeviceProperties(&prop, device_id));
#ifdef FASTBIO_EXACT_TUNE
    if (!fb_probe::report_device(prop, device_id)) return nullptr;
#endif

    int sm_num = prop.major * 10 + prop.minor;
    if (precision == CATAPRO_PREC_BF16 && sm_num < 80) {
        /* Gated-GELU T5 v1.1 (MolT5) overflows FP16, so degrade BF16 -> FP32 on sm < 80 */
        precision = (w->ffn_type == 1) ? CATAPRO_PREC_FP32 : ((sm_num >= 75) ? CATAPRO_PREC_FP16 : CATAPRO_PREC_FP32);
    }
    if (precision == CATAPRO_PREC_TF32 && sm_num < 80) {
        precision = CATAPRO_PREC_FP32;
    }
    if (precision == CATAPRO_PREC_FP16 && sm_num < 70) {
        precision = CATAPRO_PREC_FP32;
    }

#ifdef FASTBIO_MMA_EXPERIMENT
    if (sm_num < 80 || (precision != CATAPRO_PREC_FP16 && precision != CATAPRO_PREC_BF16))
        return nullptr;
    std::fprintf(stderr, "fastbio_mma arm=%d precision=%s\n", FASTBIO_MMA_EXPERIMENT,
                 precision == CATAPRO_PREC_FP16 ? "fp16" : "bf16");
#endif
    if (max_tokens < 256) max_tokens = 256;
    if (max_tokens > 16384) max_tokens = 16384;
    if (const char *env_mt = getenv("CATAPRO_CUDA_MAX_TOKENS")) {
        int parsed = atoi(env_mt);
        if (parsed >= 512 && parsed <= 16384) max_tokens = parsed;
    }

    auto *eng = new CataproT5CudaEngine();
    eng->device_id = device_id;
    eng->precision = precision;
    snprintf(eng->device_name, sizeof(eng->device_name), "%s (sm_%d%d)", prop.name, prop.major, prop.minor);
    eng->vocab_size = w->vocab_size;
    eng->d_model = w->d_model;
    eng->d_kv = w->d_kv;
    eng->num_heads = w->num_heads;
    eng->d_ff = w->d_ff;
    eng->num_layers = w->num_layers;
    eng->ffn_type = w->ffn_type;
    eng->rms_eps = w->rms_eps;
    eng->max_tokens = max_tokens;
    bool use_f16 = (precision == CATAPRO_PREC_FP16);
    bool use_bf16 = (precision == CATAPRO_PREC_BF16);
    eng->q_tile_rows = (use_f16 || use_bf16) ? 32 : 16;

    CUBLAS_RET_NULL(cublasLtCreate(&eng->lt));
    CUDA_RET_NULL(cudaStreamCreateWithFlags(&eng->stream, cudaStreamNonBlocking));

    /* Upload relative position bucket LUT to constant memory */
    uint8_t h_lut[REL_LUT_LEN];
    build_rel_bucket_lut(w->num_buckets, w->max_distance, h_lut);
    CUDA_RET_NULL(cudaMemcpyToSymbol(c_rel_bucket, h_lut, sizeof(h_lut)));

    size_t vram = 0;
    auto alloc_dev = [&](void **ptr, size_t bytes) -> cudaError_t {
        vram += bytes;
        return cudaMalloc(ptr, bytes);
    };

    CUDA_RET_NULL(alloc_dev(&eng->d_cublas_ws, CUBLAS_WS_BYTES));

    /* Upload embed_tokens in FP32 for exact embedding lookup */
    {
        size_t n_emb = (size_t)w->vocab_size * w->d_model;
        CUDA_RET_NULL(alloc_dev((void **)&eng->d_embed_f32, n_emb * sizeof(float)));
        if (w->weight_dtype == 0) {
            CUDA_RET_NULL(cudaMemcpy(eng->d_embed_f32, w->embed_tokens, n_emb * sizeof(float), cudaMemcpyHostToDevice));
        } else {
            const uint16_t *hp = (const uint16_t *)w->embed_tokens;
            std::vector<float> tmp(n_emb);
            for (size_t i = 0; i < n_emb; ++i) tmp[i] = host_f16_to_f32(hp[i]);
            CUDA_RET_NULL(cudaMemcpy(eng->d_embed_f32, tmp.data(), n_emb * sizeof(float), cudaMemcpyHostToDevice));
        }
    }

    CUDA_RET_NULL(alloc_dev((void **)&eng->d_rel_bias, (size_t)w->num_heads * w->num_buckets * sizeof(float)));
    CUDA_RET_NULL(cudaMemcpy(eng->d_rel_bias, w->rel_attn_bias, (size_t)w->num_heads * w->num_buckets * sizeof(float), cudaMemcpyHostToDevice));

    CUDA_RET_NULL(alloc_dev((void **)&eng->d_final_ln, (size_t)w->d_model * sizeof(float)));
    CUDA_RET_NULL(cudaMemcpy(eng->d_final_ln, w->final_ln, (size_t)w->d_model * sizeof(float), cudaMemcpyHostToDevice));

    const size_t hd = (size_t)w->num_heads * w->d_kv;
    const size_t wi_rows = (w->ffn_type == 1) ? (size_t)(2 * w->d_ff) : (size_t)w->d_ff;

    eng->layers.resize(w->num_layers);
    for (int l = 0; l < w->num_layers; ++l) {
        LayerDeviceWeights &lw = eng->layers[l];
        CUDA_RET_NULL(alloc_dev((void **)&lw.d_attn_ln, (size_t)w->d_model * sizeof(float)));
        CUDA_RET_NULL(cudaMemcpy(lw.d_attn_ln, w->attn_ln[l], (size_t)w->d_model * sizeof(float), cudaMemcpyHostToDevice));

        CUDA_RET_NULL(upload_weight_matrix(w->qkv[l], w->weight_dtype, 3 * hd * w->d_model, precision, &lw.d_qkv, vram));
        CUDA_RET_NULL(upload_weight_matrix(w->o_proj[l], w->weight_dtype, (size_t)w->d_model * hd, precision, &lw.d_o, vram));

        CUDA_RET_NULL(alloc_dev((void **)&lw.d_ffn_ln, (size_t)w->d_model * sizeof(float)));
        CUDA_RET_NULL(cudaMemcpy(lw.d_ffn_ln, w->ffn_ln[l], (size_t)w->d_model * sizeof(float), cudaMemcpyHostToDevice));

        CUDA_RET_NULL(upload_weight_matrix(w->wi[l], w->weight_dtype, wi_rows * w->d_model, precision, &lw.d_wi, vram));
        CUDA_RET_NULL(upload_weight_matrix(w->wo[l], w->weight_dtype, (size_t)w->d_model * w->d_ff, precision, &lw.d_wo, vram));
    }

    /* Activation & metadata buffers */
    size_t elem_sz = (use_f16 || use_bf16) ? 2 : sizeof(float);
    int max_q_tiles_total = (max_tokens + eng->q_tile_rows - 1) / eng->q_tile_rows + MAX_SEQS_PER_BATCH;

    CUDA_RET_NULL(alloc_dev((void **)&eng->d_meta, 4 * sizeof(int)));
    CUDA_RET_NULL(alloc_dev((void **)&eng->d_tok_ids, (size_t)max_tokens * sizeof(int32_t)));
    CUDA_RET_NULL(alloc_dev((void **)&eng->d_cu_seqlens, (size_t)(MAX_SEQS_PER_BATCH + 1) * sizeof(int32_t)));
    CUDA_RET_NULL(alloc_dev((void **)&eng->d_q_tile_seq, (size_t)max_q_tiles_total * sizeof(int32_t)));
    CUDA_RET_NULL(alloc_dev((void **)&eng->d_q_tile_pos, (size_t)max_q_tiles_total * sizeof(int32_t)));

    CUDA_RET_NULL(alloc_dev((void **)&eng->d_x_f32, (size_t)max_tokens * w->d_model * sizeof(float)));
    CUDA_RET_NULL(alloc_dev((void **)&eng->d_final_f32, (size_t)max_tokens * w->d_model * sizeof(float)));
    CUDA_RET_NULL(alloc_dev((void **)&eng->d_mean_out, (size_t)MAX_SEQS_PER_BATCH * w->d_model * sizeof(float)));

    CUDA_RET_NULL(alloc_dev(&eng->d_norm, (size_t)max_tokens * w->d_model * elem_sz));
    CUDA_RET_NULL(alloc_dev(&eng->d_qkv, (size_t)max_tokens * 3 * hd * elem_sz));
    CUDA_RET_NULL(alloc_dev(&eng->d_attn_out, (size_t)max_tokens * hd * elem_sz));
    CUDA_RET_NULL(alloc_dev(&eng->d_delta, (size_t)max_tokens * w->d_model * elem_sz));
    CUDA_RET_NULL(alloc_dev(&eng->d_ffn_in, (size_t)max_tokens * wi_rows * elem_sz));
    if (w->ffn_type == 1) {
        CUDA_RET_NULL(alloc_dev(&eng->d_ffn_act, (size_t)max_tokens * w->d_ff * elem_sz));
    }

    CUDA_RET_NULL(cudaHostAlloc(&eng->h_meta, 4 * sizeof(int), cudaHostAllocDefault));
    CUDA_RET_NULL(cudaHostAlloc(&eng->h_tok_ids, (size_t)max_tokens * sizeof(int32_t), cudaHostAllocDefault));
    CUDA_RET_NULL(cudaHostAlloc(&eng->h_cu_seqlens, (size_t)(MAX_SEQS_PER_BATCH + 1) * sizeof(int32_t), cudaHostAllocDefault));
    CUDA_RET_NULL(cudaHostAlloc(&eng->h_q_tile_seq, (size_t)max_q_tiles_total * sizeof(int32_t), cudaHostAllocDefault));
    CUDA_RET_NULL(cudaHostAlloc(&eng->h_q_tile_pos, (size_t)max_q_tiles_total * sizeof(int32_t), cudaHostAllocDefault));
    CUDA_RET_NULL(cudaHostAlloc(&eng->h_mean_out, (size_t)MAX_SEQS_PER_BATCH * w->d_model * sizeof(float), cudaHostAllocDefault));

    eng->vram_bytes = vram;
    eng->use_graphs = (getenv("CATAPRO_DISABLE_GRAPHS") == nullptr);

    /* Define fine-grained token buckets (lazily initialized & CUDA-graph captured on first use!) */
    const int cand_buckets[] = {128, 256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096, 6144, 8192, 12288, 16384};
    std::vector<int> active_buckets;
    for (int b : cand_buckets) {
        if (b <= max_tokens) active_buckets.push_back(b);
    }
    if (active_buckets.empty() || active_buckets.back() != max_tokens) {
        active_buckets.push_back(max_tokens);
    }

    /* Zero device inputs once for safe lazy autotune/graph capture */
    CUDA_RET_NULL(cudaMemsetAsync(eng->d_meta, 0, 4 * sizeof(int), eng->stream));
    CUDA_RET_NULL(cudaMemsetAsync(eng->d_tok_ids, 0, (size_t)max_tokens * sizeof(int32_t), eng->stream));
    CUDA_RET_NULL(cudaMemsetAsync(eng->d_cu_seqlens, 0, (size_t)(MAX_SEQS_PER_BATCH + 1) * sizeof(int32_t), eng->stream));
    CUDA_RET_NULL(cudaMemsetAsync(eng->d_norm, 0, (size_t)max_tokens * w->d_model * elem_sz, eng->stream));
    CUDA_RET_NULL(cudaMemsetAsync(eng->d_attn_out, 0, (size_t)max_tokens * hd * elem_sz, eng->stream));
    CUDA_RET_NULL(cudaMemsetAsync(eng->d_ffn_in, 0, (size_t)max_tokens * wi_rows * elem_sz, eng->stream));
    if (eng->d_ffn_act) {
        CUDA_RET_NULL(cudaMemsetAsync(eng->d_ffn_act, 0, (size_t)max_tokens * w->d_ff * elem_sz, eng->stream));
    }

    eng->buckets.resize(active_buckets.size());
    for (size_t bi = 0; bi < active_buckets.size(); ++bi) {
        int T_b = active_buckets[bi];
        BucketPlan &bp = eng->buckets[bi];
        bp.T_bucket = T_b;
        bp.max_q_tiles = (T_b + eng->q_tile_rows - 1) / eng->q_tile_rows + MAX_SEQS_PER_BATCH;
        if (bp.max_q_tiles > max_q_tiles_total) bp.max_q_tiles = max_q_tiles_total;
        bp.initialized = false;
    }

    CUDA_RET_NULL(cudaStreamSynchronize(eng->stream));
    return eng;
}

#ifdef FASTBIO_EXACT_TUNE
static cublasStatus_t probe_body(CataproT5CudaEngine *eng, const BucketPlan &bp) {
    if (eng->precision == CATAPRO_PREC_FP16)
        return record_t5_body<__half>(eng, bp, eng->stream);
    if (eng->precision == CATAPRO_PREC_BF16)
        return record_t5_body<__nv_bfloat16>(eng, bp, eng->stream);
    return record_t5_body<float>(eng, bp, eng->stream);
}
#endif

static int ensure_bucket_initialized(CataproT5CudaEngine *eng, BucketPlan &bp) {
    if (bp.initialized) return 0;
    const int T_b = bp.T_bucket;
    const size_t hd = (size_t)eng->num_heads * eng->d_kv;
    const size_t wi_rows = (eng->ffn_type == 1) ? (size_t)(2 * eng->d_ff) : (size_t)eng->d_ff;
    bool use_f16 = (eng->precision == CATAPRO_PREC_FP16);
    bool use_bf16 = (eng->precision == CATAPRO_PREC_BF16);
    cudaDataType_t dt = use_f16 ? CUDA_R_16F : (use_bf16 ? CUDA_R_16BF : CUDA_R_32F);
    cublasComputeType_t ct = (eng->precision == CATAPRO_PREC_TF32) ? CUBLAS_COMPUTE_32F_FAST_TF32 : CUBLAS_COMPUTE_32F;

    bool tune = (T_b >= 1024);
    void *ws = tune ? eng->d_cublas_ws : nullptr;

    cublasStatus_t s;
    s = bp.qkv.init(eng->lt, ct, dt, T_b, (int)(3 * hd), eng->d_model, false,
                    eng->layers[0].d_qkv, eng->d_norm, eng->d_qkv, ws, eng->stream);
    if (s != CUBLAS_STATUS_SUCCESS) return (int)s;
    s = bp.o_proj.init(eng->lt, ct, dt, T_b, eng->d_model, (int)hd, false,
                       eng->layers[0].d_o, eng->d_attn_out, eng->d_delta, ws, eng->stream);
    if (s != CUBLAS_STATUS_SUCCESS) return (int)s;
    s = bp.wi.init(eng->lt, ct, dt, T_b, (int)wi_rows, eng->d_model, (eng->ffn_type == 0),
                   eng->layers[0].d_wi, eng->d_norm, eng->d_ffn_in, ws, eng->stream);
    if (s != CUBLAS_STATUS_SUCCESS) return (int)s;
    void *wo_in = (eng->ffn_type == 1) ? eng->d_ffn_act : eng->d_ffn_in;
    s = bp.wo.init(eng->lt, ct, dt, T_b, eng->d_model, eng->d_ff, false,
                   eng->layers[0].d_wo, wo_in, eng->d_delta, ws, eng->stream);
    if (s != CUBLAS_STATUS_SUCCESS) return (int)s;

#ifdef FASTBIO_EXACT_TUNE
    // Metadata and real inputs have already been submitted on this stream.
    // The first layer tunes each plan once, before any graph is captured.
    if (!fb_probe::flag("FASTBIO_EXACT_CONTROL")) {
        bp.qkv.probe.arm("catapro_qkv", T_b, int(3 * hd), eng->d_model, dt, false);
        bp.o_proj.probe.arm("catapro_o", T_b, eng->d_model, int(hd), dt, false);
        bp.wi.probe.arm("catapro_wi", T_b, int(wi_rows), eng->d_model, dt, bp.wi.epilogue_relu);
        bp.wo.probe.arm("catapro_wo", T_b, eng->d_model, eng->d_ff, dt, false);
        if (probe_body(eng, bp) != CUBLAS_STATUS_SUCCESS ||
            cudaStreamSynchronize(eng->stream) != cudaSuccess) return -71;
    }
#endif

    if (eng->use_graphs) {
        cudaStreamSynchronize(eng->stream);
        cudaGraph_t graph = nullptr;
        if (cudaStreamBeginCapture(eng->stream, cudaStreamCaptureModeRelaxed) == cudaSuccess) {
            cublasStatus_t rs;
            if (use_f16) rs = record_t5_body<__half>(eng, bp, eng->stream);
            else if (use_bf16) rs = record_t5_body<__nv_bfloat16>(eng, bp, eng->stream);
            else rs = record_t5_body<float>(eng, bp, eng->stream);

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

void catapro_t5_cuda_destroy(CataproT5CudaEngine *eng) {
    if (!eng) return;
    cudaSetDevice(eng->device_id);
    if (eng->stream) cudaStreamSynchronize(eng->stream);
    for (auto &bp : eng->buckets) bp.destroy();
    for (auto &lw : eng->layers) {
        if (lw.d_attn_ln) cudaFree(lw.d_attn_ln);
        if (lw.d_qkv) cudaFree(lw.d_qkv);
        if (lw.d_o) cudaFree(lw.d_o);
        if (lw.d_ffn_ln) cudaFree(lw.d_ffn_ln);
        if (lw.d_wi) cudaFree(lw.d_wi);
        if (lw.d_wo) cudaFree(lw.d_wo);
    }
    if (eng->d_embed_f32) cudaFree(eng->d_embed_f32);
    if (eng->d_rel_bias) cudaFree(eng->d_rel_bias);
    if (eng->d_final_ln) cudaFree(eng->d_final_ln);
    if (eng->d_cublas_ws) cudaFree(eng->d_cublas_ws);

    if (eng->d_meta) cudaFree(eng->d_meta);
    if (eng->d_tok_ids) cudaFree(eng->d_tok_ids);
    if (eng->d_cu_seqlens) cudaFree(eng->d_cu_seqlens);
    if (eng->d_q_tile_seq) cudaFree(eng->d_q_tile_seq);
    if (eng->d_q_tile_pos) cudaFree(eng->d_q_tile_pos);
    if (eng->d_x_f32) cudaFree(eng->d_x_f32);
    if (eng->d_final_f32) cudaFree(eng->d_final_f32);
    if (eng->d_mean_out) cudaFree(eng->d_mean_out);
    if (eng->d_norm) cudaFree(eng->d_norm);
    if (eng->d_qkv) cudaFree(eng->d_qkv);
    if (eng->d_attn_out) cudaFree(eng->d_attn_out);
    if (eng->d_delta) cudaFree(eng->d_delta);
    if (eng->d_ffn_in) cudaFree(eng->d_ffn_in);
    if (eng->d_ffn_act) cudaFree(eng->d_ffn_act);

    if (eng->h_meta) cudaFreeHost(eng->h_meta);
    if (eng->h_tok_ids) cudaFreeHost(eng->h_tok_ids);
    if (eng->h_cu_seqlens) cudaFreeHost(eng->h_cu_seqlens);
    if (eng->h_q_tile_seq) cudaFreeHost(eng->h_q_tile_seq);
    if (eng->h_q_tile_pos) cudaFreeHost(eng->h_q_tile_pos);
    if (eng->h_mean_out) cudaFreeHost(eng->h_mean_out);

    if (eng->stream) cudaStreamDestroy(eng->stream);
    if (eng->lt) cublasLtDestroy(eng->lt);
    delete eng;
}

const char *catapro_t5_cuda_device_name(const CataproT5CudaEngine *eng) {
    return eng ? eng->device_name : "";
}
int catapro_t5_cuda_resolved_precision(const CataproT5CudaEngine *eng) {
    return eng ? eng->precision : -1;
}
int catapro_t5_cuda_max_tokens(const CataproT5CudaEngine *eng) {
    return eng ? eng->max_tokens : 0;
}
int catapro_t5_cuda_max_seqs(const CataproT5CudaEngine *eng) {
    return eng ? MAX_SEQS_PER_BATCH : 0;
}
size_t catapro_t5_cuda_vram_bytes(const CataproT5CudaEngine *eng) {
    return eng ? eng->vram_bytes : 0;
}

int catapro_t5_cuda_encode_varlen(
    CataproT5CudaEngine *eng,
    int n_seqs,
    int total_tokens,
    const int32_t *token_ids,
    const int32_t *cu_seqlens,
    float *mean_out,
    float *per_tok_out
) {
    if (!eng || n_seqs <= 0 || n_seqs > MAX_SEQS_PER_BATCH || total_tokens <= 0 || total_tokens > eng->max_tokens) {
        return -1;
    }
    CUDA_RET_INT(cudaSetDevice(eng->device_id));

    /* Build VarLen Q-tile schedule on host */
    int qr = eng->q_tile_rows;
    int total_q_tiles = 0;
    for (int b = 0; b < n_seqs; ++b) {
        int len = cu_seqlens[b + 1] - cu_seqlens[b];
        for (int p = 0; p < len; p += qr) {
            eng->h_q_tile_seq[total_q_tiles] = b;
            eng->h_q_tile_pos[total_q_tiles] = p;
            total_q_tiles++;
        }
    }

    /* Pick smallest bucket with T_bucket >= total_tokens and max_q_tiles >= total_q_tiles */
    BucketPlan *chosen = nullptr;
    for (auto &bp : eng->buckets) {
        if (bp.T_bucket >= total_tokens && bp.max_q_tiles >= total_q_tiles) {
            chosen = &bp;
            break;
        }
    }
    if (!chosen) return -2;
#ifndef FASTBIO_EXACT_TUNE
    int init_rc = ensure_bucket_initialized(eng, *chosen);
    if (init_rc != 0) return init_rc;
#endif

    eng->h_meta[0] = total_tokens;
    eng->h_meta[1] = total_q_tiles;
    eng->h_meta[2] = n_seqs;
    eng->h_meta[3] = 0;
    memcpy(eng->h_tok_ids, token_ids, (size_t)total_tokens * sizeof(int32_t));
    memcpy(eng->h_cu_seqlens, cu_seqlens, (size_t)(n_seqs + 1) * sizeof(int32_t));

    CUDA_RET_INT(cudaMemcpyAsync(eng->d_meta, eng->h_meta, 4 * sizeof(int), cudaMemcpyHostToDevice, eng->stream));
    CUDA_RET_INT(cudaMemcpyAsync(eng->d_tok_ids, eng->h_tok_ids, (size_t)total_tokens * sizeof(int32_t), cudaMemcpyHostToDevice, eng->stream));
    CUDA_RET_INT(cudaMemcpyAsync(eng->d_cu_seqlens, eng->h_cu_seqlens, (size_t)(n_seqs + 1) * sizeof(int32_t), cudaMemcpyHostToDevice, eng->stream));
    CUDA_RET_INT(cudaMemcpyAsync(eng->d_q_tile_seq, eng->h_q_tile_seq, (size_t)total_q_tiles * sizeof(int32_t), cudaMemcpyHostToDevice, eng->stream));
    CUDA_RET_INT(cudaMemcpyAsync(eng->d_q_tile_pos, eng->h_q_tile_pos, (size_t)total_q_tiles * sizeof(int32_t), cudaMemcpyHostToDevice, eng->stream));

#ifdef FASTBIO_EXACT_TUNE
    int init_rc = ensure_bucket_initialized(eng, *chosen);
    if (init_rc != 0) return init_rc;
    const bool audit = !fb_probe::flag("FASTBIO_EXACT_CONTROL");
    fb_probe::Audit verification;
    if (eng->use_graphs && !chosen->graph_exec) return -72;
    if (!verification.reference(
            {&chosen->qkv.probe, &chosen->o_proj.probe,
             &chosen->wi.probe, &chosen->wo.probe}, audit,
            [&]() { return probe_body(eng, *chosen); }, eng->stream,
            eng->d_final_f32, size_t(total_tokens) * eng->d_model,
            eng->d_mean_out, size_t(n_seqs) * eng->d_model)) return -73;
#ifdef FASTBIO_MMA_EXPERIMENT
    if (chosen->dispatch.issued != eng->num_layers) return -76;
    chosen->dispatch.issued = 0;
#endif
    if (!verification.begin(eng->stream)) return -75;
#endif

    if (chosen->graph_exec) {
        CUDA_RET_INT(cudaGraphLaunch(chosen->graph_exec, eng->stream));
    } else {
        cublasStatus_t rs;
        if (eng->precision == CATAPRO_PREC_FP16) rs = record_t5_body<__half>(eng, *chosen, eng->stream);
        else if (eng->precision == CATAPRO_PREC_BF16) rs = record_t5_body<__nv_bfloat16>(eng, *chosen, eng->stream);
        else rs = record_t5_body<float>(eng, *chosen, eng->stream);
        if (rs != CUBLAS_STATUS_SUCCESS) return (int)rs;
    }

#ifdef FASTBIO_EXACT_TUNE
    if (!verification.check(eng->stream, chosen->graph_exec != nullptr, audit,
            eng->d_final_f32, size_t(total_tokens) * eng->d_model,
            eng->d_mean_out, size_t(n_seqs) * eng->d_model)) return -74;
#ifdef FASTBIO_MMA_EXPERIMENT
    if (!chosen->dispatch.report(chosen->graph_exec != nullptr, eng->num_layers,
                                 eng->d_kv, total_tokens, chosen->T_bucket)) return -76;
#endif
#endif

    if (mean_out) {
        CUDA_RET_INT(cudaMemcpyAsync(eng->h_mean_out, eng->d_mean_out, (size_t)n_seqs * eng->d_model * sizeof(float), cudaMemcpyDeviceToHost, eng->stream));
    }
    if (per_tok_out) {
        CUDA_RET_INT(cudaMemcpyAsync(per_tok_out, eng->d_final_f32, (size_t)total_tokens * eng->d_model * sizeof(float), cudaMemcpyDeviceToHost, eng->stream));
    }
    CUDA_RET_INT(cudaStreamSynchronize(eng->stream));
    if (mean_out) {
        memcpy(mean_out, eng->h_mean_out, (size_t)n_seqs * eng->d_model * sizeof(float));
    }
    return 0;
}

} /* extern "C" */
