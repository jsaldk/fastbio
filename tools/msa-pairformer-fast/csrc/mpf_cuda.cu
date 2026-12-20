#include "mpf_cuda.h"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static constexpr int DIM_MSA = 464;
static constexpr int DIM_PAIR = 256;
static constexpr int DIM_MSA_IN = 28;
static constexpr int DIM_LOGITS = 26;
static constexpr int DIM_OPM = 16;
static constexpr int DIM_QK = 128;
static constexpr int HEADS = 8;
static constexpr int HEAD_DIM = 32;
static constexpr int DIM_INNER = HEADS * HEAD_DIM; /* 256 */
static constexpr int MSA_TRANS_INNER = DIM_MSA * 4; /* 1856 */
static constexpr int PAIR_TRANS_INNER = DIM_PAIR * 4; /* 1024 */
static constexpr int RPE_IN = 139;
static constexpr int PAD_TOK = 26;
static constexpr int MASK_TOK = 27;
static constexpr float LN_EPS = 1e-5f;
static constexpr float OPM_EPS = 1e-32f;

static void set_err(char *buf, size_t cap, const char *msg) {
    if (buf && cap > 0) {
        std::snprintf(buf, cap, "%s", msg ? msg : "unknown error");
    }
}

static inline size_t align_up(size_t n, size_t a = 256) {
    return (n + a - 1) & ~(a - 1);
}

static inline float bf16_bits_to_f32(uint16_t h) {
    uint32_t u = ((uint32_t)h) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

static inline uint16_t f32_to_bf16_bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    /* round to nearest even */
    uint32_t lsb = (u >> 16) & 1u;
    uint32_t bias = 0x7fffu + lsb;
    return (uint16_t)((u + bias) >> 16);
}

__device__ __forceinline__ float to_f32(float x) { return x; }
__device__ __forceinline__ float to_f32(__nv_bfloat16 x) { return __bfloat162float(x); }

template <typename T>
__device__ __forceinline__ T from_f32(float x);
template <>
__device__ __forceinline__ float from_f32<float>(float x) { return x; }
template <>
__device__ __forceinline__ __nv_bfloat16 from_f32<__nv_bfloat16>(float x) { return __float2bfloat16(x); }

template <typename T>
__device__ __forceinline__ float dev_exp(float x);
template <>
__device__ __forceinline__ float dev_exp<float>(float x) { return expf(x); }
template <>
__device__ __forceinline__ float dev_exp<__nv_bfloat16>(float x) { return __expf(x); }

template <typename T>
__device__ __forceinline__ float dev_sigmoid(float x) {
    return 1.0f / (1.0f + dev_exp<T>(-x));
}
template <typename T>
__device__ __forceinline__ float dev_silu(float x) {
    return x * dev_sigmoid<T>(x);
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, offset);
    }
    return val;
}

__device__ __forceinline__ float warp_reduce_max(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_down_sync(0xffffffffu, val, offset));
    }
    return val;
}

/* ==================== Kernels ==================== */

/* Compute masks from base_tokens [S, L] (same for all batch items since mask_tok != pad_tok). */
__global__ void mpf_build_masks_kernel(
    const int32_t *__restrict__ base_tokens,
    uint8_t *__restrict__ col_mask,      /* [L] */
    uint8_t *__restrict__ row_mask,      /* [S] */
    uint8_t *__restrict__ full_mask,     /* [S, L] */
    int S, int L
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < S * L) {
        full_mask[idx] = (base_tokens[idx] != PAD_TOK) ? 1u : 0u;
    }
    if (idx < L) {
        uint8_t any = 0u;
        for (int s = 0; s < S; ++s) {
            if (base_tokens[s * L + idx] != PAD_TOK) { any = 1u; break; }
        }
        col_mask[idx] = any;
    }
    if (idx < S) {
        uint8_t any = 0u;
        const int32_t *row = base_tokens + idx * L;
        for (int i = 0; i < L; ++i) {
            if (row[i] != PAD_TOK) { any = 1u; break; }
        }
        row_mask[idx] = any;
    }
}

/* Initialize msa [B, S, L, 464] from base_tokens [S, L] with optional per-batch query mask patch.
 * msa_init_w is [464, 28] row-major -> lookup column tok.
 * Pre-transposed msa_init_wt [28, 464] makes coalesced reads!
 */
template <typename T>
__global__ void mpf_init_msa_kernel(
    const int32_t *__restrict__ base_tokens,
    const int32_t *__restrict__ mask_pos, /* [B], -1 for unmasked */
    const T *__restrict__ msa_init_wt,    /* [28, 464] */
    T *__restrict__ msa_out,              /* [B, S, L, 464] */
    int B, int S, int L
) {
    int64_t row = blockIdx.x;
    int64_t total_rows = (int64_t)B * S * L;
    if (row >= total_rows) return;
    int i = (int)(row % L);
    int64_t bs = row / L;
    int s = (int)(bs % S);
    int b = (int)(bs / S);

    int tok = base_tokens[s * L + i];
    if (s == 0 && i == mask_pos[b]) {
        tok = MASK_TOK;
    }
    if (tok < 0 || tok >= DIM_MSA_IN) tok = 20; /* X fallback */
    const T *src = msa_init_wt + (int64_t)tok * DIM_MSA;
    T *dst = msa_out + row * DIM_MSA;
    for (int d = threadIdx.x; d < DIM_MSA; d += blockDim.x) {
        dst[d] = src[d];
    }
}

/* Initialize pair [B, L, L, 256] from precomputed rpe_wt [139, 256] + token_bond_w [256].
 * Single-chain exact formula matching RelativePositionEncoding:
 *   a_rel_pos:   d_res = 32 -> idx 32
 *   a_rel_token: d_token = clip(i - j + 32, 0, 64) -> idx 66 + d_token
 *   same_entity: 1.0 -> idx 132
 *   a_rel_chain: d_chain = 5 -> idx 133 + 5 = 138
 *   token_bond:  (|i - j| == 1) -> add token_bond_w[d]
 */
template <typename T>
__global__ void mpf_init_pair_kernel(
    const T *__restrict__ rpe_wt,       /* [139, 256] */
    const T *__restrict__ token_bond_w, /* [256] */
    T *__restrict__ pair_out,           /* [B, L, L, 256] */
    int B, int L
) {
    int64_t ij = blockIdx.x;
    int64_t LL = (int64_t)L * L;
    if (ij >= LL) return;
    int j = (int)(ij % L);
    int i = (int)(ij / L);
    int diff = i - j;
    int d_tok = diff + 32;
    if (d_tok < 0) d_tok = 0;
    if (d_tok > 64) d_tok = 64;
    bool is_bond = (diff == 1 || diff == -1);

    int d = threadIdx.x;
    if (d >= DIM_PAIR) return;
    float v = to_f32(rpe_wt[32 * DIM_PAIR + d])
            + to_f32(rpe_wt[(66 + d_tok) * DIM_PAIR + d])
            + to_f32(rpe_wt[132 * DIM_PAIR + d])
            + to_f32(rpe_wt[138 * DIM_PAIR + d]);
    if (is_bond) v += to_f32(token_bond_w[d]);
    T tv = from_f32<T>(v);
    for (int b = 0; b < B; ++b) {
        pair_out[((int64_t)b * LL + ij) * DIM_PAIR + d] = tv;
    }
}

/* LayerNorm kernel: one block per row of width D <= 512 (blockDim.x=128, up to 4 elems/thread).
 * Register-cached single-pass read of xr[d] + exact fp32 accumulation.
 */
template <typename T>
__global__ void mpf_layernorm_kernel(
    const T *__restrict__ x,
    const T *__restrict__ w,
    const T *__restrict__ b,
    T *__restrict__ y,
    int64_t rows, int D, float eps
) {
    int64_t r = blockIdx.x;
    if (r >= rows) return;
    const T *xr = x + r * D;
    T *yr = y + r * D;

    __shared__ float smem[32];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    int nwarps = blockDim.x >> 5;

    float regs[4];
    float sum = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int d = threadIdx.x + k * blockDim.x;
        if (d < D) {
            float v = to_f32(xr[d]);
            regs[k] = v;
            sum += v;
        } else {
            regs[k] = 0.0f;
        }
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0) smem[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < nwarps) ? smem[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) smem[0] = v / (float)D;
    }
    __syncthreads();
    float mean = smem[0];
    __syncthreads();

    float var = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int d = threadIdx.x + k * blockDim.x;
        if (d < D) {
            float diff = regs[k] - mean;
            var += diff * diff;
        }
    }
    var = warp_reduce_sum(var);
    if (lane == 0) smem[wid] = var;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < nwarps) ? smem[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) smem[0] = rsqrtf(v / (float)D + eps);
    }
    __syncthreads();
    float inv_std = smem[0];
    __syncthreads();

    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int d = threadIdx.x + k * blockDim.x;
        if (d < D) {
            float val = (regs[k] - mean) * inv_std * to_f32(w[d]) + to_f32(b[d]);
            yr[d] = from_f32<T>(val);
        }
    }
}

/* Softmax over dim j of b_raw [B, L, L, HEADS] -> attn_w [B, HEADS, L, L]. */
template <typename T>
__global__ void mpf_pwa_softmax_kernel(
    const T *__restrict__ b_raw,        /* [B, L, L, H] */
    const uint8_t *__restrict__ col_mask, /* [L] */
    T *__restrict__ attn_w,             /* [B, H, L, L] */
    int B, int L
) {
    int64_t row = blockIdx.x; /* (b, h, i) */
    int i = (int)(row % L);
    int64_t bh = row / L;
    int h = (int)(bh % HEADS);
    int b = (int)(bh / HEADS);
    if (b >= B) return;

    __shared__ float smem[32];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    int nwarps = blockDim.x >> 5;

    const float neg_inf = -3.402823466e+38f;
    const T *b_base = b_raw + ((int64_t)b * L * L + (int64_t)i * L) * HEADS + h;
    float mx = neg_inf;
    for (int j = threadIdx.x; j < L; j += blockDim.x) {
        if (col_mask[j]) {
            float v = to_f32(b_base[(int64_t)j * HEADS]);
            mx = fmaxf(mx, v);
        }
    }
    mx = warp_reduce_max(mx);
    if (lane == 0) smem[wid] = mx;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < nwarps) ? smem[lane] : neg_inf;
        v = warp_reduce_max(v);
        if (lane == 0) smem[0] = v;
    }
    __syncthreads();
    mx = smem[0];
    __syncthreads();

    float sum = 0.0f;
    for (int j = threadIdx.x; j < L; j += blockDim.x) {
        if (col_mask[j]) {
            sum += dev_exp<T>(to_f32(b_base[(int64_t)j * HEADS]) - mx);
        }
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0) smem[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < nwarps) ? smem[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) smem[0] = (v > 0.0f) ? (1.0f / v) : 0.0f;
    }
    __syncthreads();
    float inv_sum = smem[0];

    T *out = attn_w + ((int64_t)b * HEADS + h) * (int64_t)L * L + (int64_t)i * L;
    for (int j = threadIdx.x; j < L; j += blockDim.x) {
        float w = col_mask[j] ? (dev_exp<T>(to_f32(b_base[(int64_t)j * HEADS]) - mx) * inv_sum) : 0.0f;
        out[j] = from_f32<T>(w);
    }
}

/* Pack values from vg [B, S, L, 512] (values in 0..256) to v_packed [B, H, L, S, 32]. */
template <typename T>
__global__ void mpf_pwa_pack_v_kernel(
    const T *__restrict__ vg,
    T *__restrict__ v_packed,
    int B, int S, int L
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)B * S * L * DIM_INNER;
    if (idx >= total) return;
    int d = (int)(idx % HEAD_DIM);
    int64_t t = idx / HEAD_DIM;
    int h = (int)(t % HEADS);
    t /= HEADS;
    int i = (int)(t % L);
    t /= L;
    int s = (int)(t % S);
    int b = (int)(t / S);

    int64_t src_idx = (((int64_t)b * S + s) * L + i) * (DIM_INNER * 2) + h * HEAD_DIM + d;
    int64_t dst_idx = ((((int64_t)b * HEADS + h) * L + i) * S + s) * HEAD_DIM + d;
    v_packed[dst_idx] = vg[src_idx];
}

/* Unpack out_packed [B, H, L, S, 32], multiply by sigmoid(gate) from vg [B, S, L, 512] (256..512),
 * write out_final [B, S, L, 256].
 */
template <typename T>
__global__ void mpf_pwa_gate_unpack_kernel(
    const T *__restrict__ out_packed,
    const T *__restrict__ vg,
    T *__restrict__ out_final,
    int B, int S, int L
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)B * S * L * DIM_INNER;
    if (idx >= total) return;
    int d = (int)(idx % HEAD_DIM);
    int64_t t = idx / HEAD_DIM;
    int h = (int)(t % HEADS);
    t /= HEADS;
    int i = (int)(t % L);
    t /= L;
    int s = (int)(t % S);
    int b = (int)(t / S);

    int64_t pk_idx = ((((int64_t)b * HEADS + h) * L + i) * S + s) * HEAD_DIM + d;
    int64_t g_idx = (((int64_t)b * S + s) * L + i) * (DIM_INNER * 2) + DIM_INNER + h * HEAD_DIM + d;
    float val = to_f32(out_packed[pk_idx]) * dev_sigmoid<T>(to_f32(vg[g_idx]));
    out_final[idx] = from_f32<T>(val);
}

/* In-place SwiGLU on rows of stride 2*H: h[row, k] = silu(h[row, H + k]) * h[row, k].
 * Matches MSA_Pairformer/core.py: x, gates = x.chunk(2, dim=-1); return F.silu(gates) * x.
 */
template <typename T>
__global__ void mpf_swiglu_inplace_kernel(T *__restrict__ h, int64_t rows, int H) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = rows * H;
    if (idx >= total) return;
    int k = (int)(idx % H);
    int64_t r = idx / H;
    T *row = h + r * (2 * H);
    float x = to_f32(row[k]);
    float g = to_f32(row[H + k]);
    row[k] = from_f32<T>(dev_silu<T>(g) * x);
}

/* Out-of-place bias add + SwiGLU for OPM & LMHead:
 * out[row, k] = silu((h[row, H+k] + bias[H+k])) * (h[row, k] + bias[k])
 */
template <typename T>
__global__ void mpf_bias_swiglu_kernel(
    const T *__restrict__ h,
    const T *__restrict__ bias,
    T *__restrict__ out,
    int64_t rows, int H
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = rows * H;
    if (idx >= total) return;
    int k = (int)(idx % H);
    int64_t r = idx / H;
    const T *hr = h + r * (2 * H);
    float x = to_f32(hr[k]) + (bias ? to_f32(bias[k]) : 0.0f);
    float g = to_f32(hr[H + k]) + (bias ? to_f32(bias[H + k]) : 0.0f);
    out[idx] = from_f32<T>(dev_silu<T>(g) * x);
}

/* OPM sequence attention logits pooled over residues:
 * q: [B, L, 2, 128], k: [B, S, L, 2, 128] (post q_norm / k_norm)
 * diff_logits[b, s] = pooled[0] - lam * pooled[1]
 */
template <typename T>
__global__ void mpf_opm_seq_logits_kernel(
    const T *__restrict__ q,
    const T *__restrict__ k,
    const uint8_t *__restrict__ full_mask, /* [S, L] */
    const uint8_t *__restrict__ row_mask,  /* [S] */
    float *__restrict__ diff_logits,       /* [B, S] */
    float lam, int B, int S, int L
) {
    int64_t bs = blockIdx.x;
    if (bs >= (int64_t)B * S) return;
    int s = (int)(bs % S);
    int b = (int)(bs / S);
    if (!row_mask[s]) {
        if (threadIdx.x == 0) diff_logits[bs] = -1e9f;
        return;
    }

    const float scale = 0.08838834764831845f; /* 128**-0.5 */
    __shared__ float smem0[32];
    __shared__ float smem1[32];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    int nwarps = blockDim.x >> 5;

    float sum0 = 0.0f;
    float sum1 = 0.0f;
    float cnt = 0.0f;

    const T *qb = q + (int64_t)b * L * (2 * DIM_QK);
    const T *kb = k + ((int64_t)b * S + s) * L * (2 * DIM_QK);
    const uint8_t *fm = full_mask + (int64_t)s * L;

    for (int i = threadIdx.x; i < L; i += blockDim.x) {
        if (!fm[i]) continue;
        cnt += 1.0f;
        const T *qi0 = qb + i * (2 * DIM_QK);
        const T *qi1 = qi0 + DIM_QK;
        const T *ki0 = kb + i * (2 * DIM_QK);
        const T *ki1 = ki0 + DIM_QK;
        float d0 = 0.0f, d1 = 0.0f;
        for (int d = 0; d < DIM_QK; ++d) {
            d0 += to_f32(qi0[d]) * to_f32(ki0[d]);
            d1 += to_f32(qi1[d]) * to_f32(ki1[d]);
        }
        sum0 += d0 * scale;
        sum1 += d1 * scale;
    }
    sum0 = warp_reduce_sum(sum0);
    sum1 = warp_reduce_sum(sum1);
    cnt = warp_reduce_sum(cnt);
    if (lane == 0) {
        smem0[wid] = sum0;
        smem1[wid] = sum1;
    }
    __shared__ float scnt[32];
    if (lane == 0) scnt[wid] = cnt;
    __syncthreads();
    if (wid == 0) {
        float v0 = (lane < nwarps) ? smem0[lane] : 0.0f;
        float v1 = (lane < nwarps) ? smem1[lane] : 0.0f;
        float vc = (lane < nwarps) ? scnt[lane] : 0.0f;
        v0 = warp_reduce_sum(v0);
        v1 = warp_reduce_sum(v1);
        vc = warp_reduce_sum(vc);
        if (lane == 0) {
            float inv = 1.0f / (vc + OPM_EPS);
            diff_logits[bs] = (v0 * inv) - lam * (v1 * inv);
        }
    }
}

/* Softmax over S for each batch item -> sqrt(sw + 1e-32) */
__global__ void mpf_opm_seq_softmax_sqrt_kernel(
    const float *__restrict__ diff_logits, /* [B, S] */
    float *__restrict__ ssw,               /* [B, S] */
    int B, int S
) {
    int b = blockIdx.x;
    if (b >= B) return;
    __shared__ float smem[32];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    int nwarps = blockDim.x >> 5;
    const float *lr = diff_logits + (int64_t)b * S;
    float *orow = ssw + (int64_t)b * S;

    float mx = -3.402823466e+38f;
    for (int s = threadIdx.x; s < S; s += blockDim.x) mx = fmaxf(mx, lr[s]);
    mx = warp_reduce_max(mx);
    if (lane == 0) smem[wid] = mx;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < nwarps) ? smem[lane] : -3.402823466e+38f;
        v = warp_reduce_max(v);
        if (lane == 0) smem[0] = v;
    }
    __syncthreads();
    mx = smem[0];
    __syncthreads();

    float sum = 0.0f;
    for (int s = threadIdx.x; s < S; s += blockDim.x) sum += expf(lr[s] - mx);
    sum = warp_reduce_sum(sum);
    if (lane == 0) smem[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < nwarps) ? smem[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) smem[0] = 1.0f / v;
    }
    __syncthreads();
    float inv = smem[0];

    for (int s = threadIdx.x; s < S; s += blockDim.x) {
        float w = expf(lr[s] - mx) * inv;
        orow[s] = sqrtf(w + OPM_EPS);
    }
}

/* Scale a_opm and b_opm [B, S, L, 16] in-place by full_mask[s, i] * ssw[b, s]. */
template <typename T>
__global__ void mpf_opm_scale_ab_kernel(
    T *__restrict__ a,
    T *__restrict__ b,
    const uint8_t *__restrict__ full_mask, /* [S, L] */
    const float *__restrict__ ssw,         /* [B, S] */
    int B, int S, int L
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)B * S * L * DIM_OPM;
    if (idx >= total) return;
    int64_t sli = idx / DIM_OPM;
    int i = (int)(sli % L);
    int64_t bs = sli / L;
    int s = (int)(bs % S);
    int bi = (int)(bs / S);
    float m = full_mask[s * L + i] ? ssw[bi * S + s] : 0.0f;
    a[idx] = from_f32<T>(to_f32(a[idx]) * m);
    b[idx] = from_f32<T>(to_f32(b[idx]) * m);
}

/* Rearrange outer_raw [B, L*16, L*16] -> outer_256 [B, L, L, 256]:
 *   outer_256[b, i, j, c*16 + e] = outer_raw[b, i*16 + c, j*16 + e]
 */
template <typename T>
__global__ void mpf_opm_rearrange_outer_kernel(
    const T *__restrict__ outer_raw,
    T *__restrict__ outer_256,
    int B, int L
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)B * L * L * (DIM_OPM * DIM_OPM);
    if (idx >= total) return;
    int e = (int)(idx % DIM_OPM);
    int64_t t = idx / DIM_OPM;
    int c = (int)(t % DIM_OPM);
    t /= DIM_OPM;
    int j = (int)(t % L);
    t /= L;
    int i = (int)(t % L);
    int b = (int)(t / L);

    int64_t L16 = (int64_t)L * DIM_OPM;
    int64_t src_idx = ((int64_t)b * L16 + (int64_t)i * DIM_OPM + c) * L16 + (int64_t)j * DIM_OPM + e;
    outer_256[idx] = outer_raw[src_idx];
}

/* Mask pairwise_mask[i, j] and add to pair [B, L, L, 256] (in-place residual add). */
template <typename T>
__global__ void mpf_opm_masked_add_pair_kernel(
    const T *__restrict__ update,
    const uint8_t *__restrict__ col_mask,
    T *__restrict__ pair,
    int B, int L
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)B * L * L * DIM_PAIR;
    if (idx >= total) return;
    int64_t ij = (idx / DIM_PAIR) % ((int64_t)L * L);
    int j = (int)(ij % L);
    int i = (int)(ij / L);
    if (col_mask[i] && col_mask[j]) {
        pair[idx] = from_f32<T>(to_f32(pair[idx]) + to_f32(update[idx]));
    }
}

/* Coalesced 32x32 shared-memory tiled GLU + pairwise_mask + transpose:
 *   lr: [B, L*L, 1024] -> left_t, right_t: [B, 256, L*L]
 * Grid: (ceil(LL / 32), 256 / 32, B), Block: (32, 8)
 */
template <typename T>
__global__ void mpf_tri_glu_mask_transpose_kernel(
    const T *__restrict__ lr,
    const uint8_t *__restrict__ col_mask,
    T *__restrict__ left_t,
    T *__restrict__ right_t,
    int B, int L
) {
    __shared__ T tile_l[32][33];
    __shared__ T tile_r[32][33];

    int64_t LL = (int64_t)L * L;
    int64_t ij_base = (int64_t)blockIdx.x * 32;
    int d_base = (int)blockIdx.y * 32;
    int b = (int)blockIdx.z;
    int tx = threadIdx.x;
    int ty = threadIdx.y;

    /* Load [ij_base + row, d_base + tx] coalesced over d */
    #pragma unroll
    for (int k = 0; k < 32; k += 8) {
        int64_t ij = ij_base + ty + k;
        int d = d_base + tx;
        if (ij < LL && d < DIM_PAIR) {
            int i = (int)(ij / L);
            int j = (int)(ij % L);
            float lv = 0.0f, rv = 0.0f;
            if (col_mask[i] && col_mask[j]) {
                const T *p = lr + ((int64_t)b * LL + ij) * (4 * DIM_PAIR);
                lv = to_f32(p[d]) * dev_sigmoid<T>(to_f32(p[2 * DIM_PAIR + d]));
                rv = to_f32(p[DIM_PAIR + d]) * dev_sigmoid<T>(to_f32(p[3 * DIM_PAIR + d]));
            }
            tile_l[ty + k][tx] = from_f32<T>(lv);
            tile_r[ty + k][tx] = from_f32<T>(rv);
        }
    }
    __syncthreads();

    /* Store [d_base + row, ij_base + tx] coalesced over ij */
    #pragma unroll
    for (int k = 0; k < 32; k += 8) {
        int64_t ij = ij_base + tx;
        int d = d_base + ty + k;
        if (ij < LL && d < DIM_PAIR) {
            int64_t dst = ((int64_t)b * DIM_PAIR + d) * LL + ij;
            left_t[dst] = tile_l[tx][ty + k];
            right_t[dst] = tile_r[tx][ty + k];
        }
    }
}

/* Coalesced 32x32 shared-memory tiled transpose: ot [B, 256, L*L] -> out [B, L*L, 256].
 * Grid: (ceil(LL / 32), 256 / 32, B), Block: (32, 8)
 */
template <typename T>
__global__ void mpf_tri_unpack_kernel(
    const T *__restrict__ ot,
    T *__restrict__ out,
    int B, int L
) {
    __shared__ T tile[32][33];

    int64_t LL = (int64_t)L * L;
    int64_t ij_base = (int64_t)blockIdx.x * 32;
    int d_base = (int)blockIdx.y * 32;
    int b = (int)blockIdx.z;
    int tx = threadIdx.x;
    int ty = threadIdx.y;

    /* Load [d_base + row, ij_base + tx] coalesced over ij */
    #pragma unroll
    for (int k = 0; k < 32; k += 8) {
        int64_t ij = ij_base + tx;
        int d = d_base + ty + k;
        if (ij < LL && d < DIM_PAIR) {
            tile[ty + k][tx] = ot[((int64_t)b * DIM_PAIR + d) * LL + ij];
        }
    }
    __syncthreads();

    /* Store [ij_base + row, d_base + tx] coalesced over d */
    #pragma unroll
    for (int k = 0; k < 32; k += 8) {
        int64_t ij = ij_base + ty + k;
        int d = d_base + tx;
        if (ij < LL && d < DIM_PAIR) {
            out[((int64_t)b * LL + ij) * DIM_PAIR + d] = tile[tx][ty + k];
        }
    }
}

/* pair += to_out * sigmoid(gate) */
template <typename T>
__global__ void mpf_tri_gate_add_pair_kernel(
    const T *__restrict__ to_out,
    const T *__restrict__ gate,
    T *__restrict__ pair,
    int64_t n
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float v = to_f32(pair[idx]) + to_f32(to_out[idx]) * dev_sigmoid<T>(to_f32(gate[idx]));
    pair[idx] = from_f32<T>(v);
}

/* Add bias [N] to matrix [M, N] in-place (for LMHead final logits). */
__global__ void mpf_add_bias_f32_kernel(float *x, const float *b, int M, int N) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)M * N;
    if (idx >= total) return;
    x[idx] += b[idx % N];
}

/* Convert T [n] -> f32 [n] with optional bias [N]. */
template <typename T>
__global__ void mpf_copy_to_f32_bias_kernel(
    const T *__restrict__ src,
    const T *__restrict__ bias,
    float *__restrict__ dst,
    int M, int N
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)M * N;
    if (idx >= total) return;
    float v = to_f32(src[idx]);
    if (bias) v += to_f32(bias[idx % N]);
    dst[idx] = v;
}

/* Contact head (always IEEE f32): LN(256) -> dot(w, x) + bias -> sigmoid -> raw_c [B, L, L]. */
template <typename T>
__global__ void mpf_contact_head_kernel(
    const T *__restrict__ pair,
    const float *__restrict__ ln_w,
    const float *__restrict__ ln_b,
    const float *__restrict__ w,
    float bias,
    float *__restrict__ raw_c,
    int B, int L
) {
    int64_t row = blockIdx.x;
    int64_t total_rows = (int64_t)B * L * L;
    if (row >= total_rows) return;
    const T *pr = pair + row * DIM_PAIR;

    __shared__ float smem[32];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    int nwarps = blockDim.x >> 5;

    float sum = 0.0f;
    for (int d = threadIdx.x; d < DIM_PAIR; d += blockDim.x) sum += to_f32(pr[d]);
    sum = warp_reduce_sum(sum);
    if (lane == 0) smem[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < nwarps) ? smem[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) smem[0] = v / (float)DIM_PAIR;
    }
    __syncthreads();
    float mean = smem[0];
    __syncthreads();

    float var = 0.0f;
    for (int d = threadIdx.x; d < DIM_PAIR; d += blockDim.x) {
        float diff = to_f32(pr[d]) - mean;
        var += diff * diff;
    }
    var = warp_reduce_sum(var);
    if (lane == 0) smem[wid] = var;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < nwarps) ? smem[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) smem[0] = rsqrtf(v / (float)DIM_PAIR + LN_EPS);
    }
    __syncthreads();
    float inv_std = smem[0];
    __syncthreads();

    float dot = 0.0f;
    for (int d = threadIdx.x; d < DIM_PAIR; d += blockDim.x) {
        float xn = (to_f32(pr[d]) - mean) * inv_std * ln_w[d] + ln_b[d];
        dot += xn * w[d];
    }
    dot = warp_reduce_sum(dot);
    if (lane == 0) smem[wid] = dot;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < nwarps) ? smem[lane] : 0.0f;
        v = warp_reduce_sum(v) + bias;
        if (lane == 0) raw_c[row] = 1.0f / (1.0f + expf(-v));
    }
}

__global__ void mpf_symmetrize_kernel(
    const float *__restrict__ raw_c,
    float *__restrict__ out_c,
    int B, int L
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t LL = (int64_t)L * L;
    int64_t total = (int64_t)B * LL;
    if (idx >= total) return;
    int64_t ij = idx % LL;
    int b = (int)(idx / LL);
    int i = (int)(ij / L);
    int j = (int)(ij % L);
    int64_t base = (int64_t)b * LL;
    out_c[idx] = 0.5f * (raw_c[base + (int64_t)i * L + j] + raw_c[base + (int64_t)j * L + i]);
}

/* ==================== Engine Structs ==================== */

struct DevPwa {
    void *msa_ln_w, *msa_ln_b, *msa_vg_w;
    void *pair_ln_w, *pair_ln_b, *pair_attn_w;
    void *to_out_w;
};
struct DevTrans {
    void *norm_w, *norm_b, *w0, *w2;
};
struct DevOpm {
    void *norm_w, *norm_b, *left_w, *right_w, *to_pair_w, *to_pair_b;
    void *q_proj_w, *k_proj_w, *q_norm_w, *q_norm_b, *k_norm_w, *k_norm_b;
    float lambda_full;
};
struct DevTri {
    void *norm_w, *norm_b, *lr_proj_w, *out_gate_w, *out_norm_w, *out_norm_b, *to_out_w;
};
struct DevLayer {
    DevPwa pwa;
    DevTrans msa_trans;
    DevOpm opm;
    DevTri tri_out;
    DevTri tri_in;
    DevTrans pair_trans;
};
struct DevContact {
    float *norm_w, *norm_b, *weight;
    float bias;
};

struct MpfCudaEngine {
    int device_id;
    int precision;
    int max_batch;
    int num_seqs;
    int seq_len;
    int depth;
    int contact_layer;
    int confind_layer;
    int msa_trans_chunk;
    int pair_trans_chunk;
    char device_name[256];

    cudaStream_t stream;
    cublasHandle_t cublas;

    void *weights_buf;
    size_t weights_bytes;
    void *rpe_wt;          /* [139, 256] */
    void *token_bond_w;    /* [256] */
    void *msa_init_wt;     /* [28, 464] */
    std::vector<DevLayer> layers;
    DevPwa final_pwa;
    DevTrans final_trans;
    void *lm_init_ln_w, *lm_init_ln_b, *lm_dense_w, *lm_dense_b;
    void *lm_pre_ln_w, *lm_pre_ln_b, *lm_w, *lm_b;
    DevContact cb_head, confind_head;

    /* Fixed-budget activation slab */
    void *slab_buf;
    size_t slab_bytes;
    int32_t *d_tokens;     /* [S, L] */
    int32_t *d_mask_pos;   /* [B] */
    uint8_t *d_col_mask;   /* [L] */
    uint8_t *d_row_mask;   /* [S] */
    uint8_t *d_full_mask;  /* [S, L] */
    void *d_msa;           /* [B, S, L, 464] */
    void *d_pair;          /* [B, L, L, 256] */
    void *d_ws;            /* shared aliased workspace */
    size_t ws_bytes;
    float *d_logits;       /* [B, L, 26] f32 */
    float *d_contact_raw;  /* [B, L, L] f32 (only if allocated or inside ws) */
    float *d_contact_out;  /* [B, L, L] f32 */
};

static size_t elem_size_of(int prec) { return prec == MPF_PREC_BF16 ? 2 : 4; }

static void compute_workspace_bytes(
    int prec, int B, int S, int L,
    size_t *ws_bytes_out, int *msa_chunk_out, int *pair_chunk_out
) {
    size_t es = elem_size_of(prec);
    int64_t LL = (int64_t)L * L;

    int s_chunk = std::min(S, 64);
    int i_chunk = std::min(L, 64);
    if (msa_chunk_out) *msa_chunk_out = s_chunk;
    if (pair_chunk_out) *pair_chunk_out = i_chunk;

    /* 1. PWA */
    size_t pwa_attn = align_up((size_t)B * HEADS * LL * es);
    size_t pwa_prep = align_up((size_t)B * LL * DIM_PAIR * es) + align_up((size_t)B * LL * HEADS * es);
    size_t pwa_main = align_up((size_t)B * S * L * DIM_MSA * es)
                    + align_up((size_t)B * S * L * (DIM_INNER * 2) * es)
                    + align_up((size_t)B * S * L * DIM_INNER * es);
    size_t ws_pwa = pwa_attn + std::max(pwa_prep, pwa_main);

    /* 2. MSA transition (chunked S) */
    size_t ws_mtrans = align_up((size_t)B * s_chunk * L * DIM_MSA * es)
                     + align_up((size_t)B * s_chunk * L * (MSA_TRANS_INNER * 2) * es);

    /* 3. OPM */
    size_t opm_ssw = align_up((size_t)B * S * sizeof(float)) + align_up((size_t)B * S * sizeof(float));
    size_t opm_ab = align_up((size_t)B * S * L * DIM_OPM * es) * 2;
    size_t opm_seq = align_up((size_t)B * S * L * DIM_MSA * es)
                   + align_up((size_t)B * L * (2 * DIM_QK) * es)
                   + align_up((size_t)B * S * L * (2 * DIM_QK) * es);
    int64_t L16 = (int64_t)L * DIM_OPM;
    size_t opm_out = align_up((size_t)B * L16 * L16 * es)
                   + align_up((size_t)B * LL * DIM_PAIR * es)
                   + align_up((size_t)B * LL * (DIM_PAIR * 2) * es);
    size_t ws_opm = opm_ssw + opm_ab + std::max(opm_seq, opm_out);

    /* 4. Triangle mult: z + max(lr + lt + rt, lt + rt + ot + out + gate) */
    size_t tri_z = align_up((size_t)B * LL * DIM_PAIR * es);
    size_t tri_lr = align_up((size_t)B * LL * (4 * DIM_PAIR) * es);
    size_t tri_lt = align_up((size_t)B * DIM_PAIR * LL * es);
    size_t tri_rt = tri_lt;
    size_t tri_tail = align_up((size_t)B * DIM_PAIR * LL * es)
                    + align_up((size_t)B * LL * DIM_PAIR * es)
                    + align_up((size_t)B * LL * DIM_PAIR * es);
    size_t ws_tri = tri_z + tri_lt + tri_rt + std::max(tri_lr, tri_tail);

    /* 5. Pair transition (chunked i) */
    size_t ws_ptrans = align_up((size_t)B * i_chunk * L * DIM_PAIR * es)
                     + align_up((size_t)B * i_chunk * L * (PAIR_TRANS_INNER * 2) * es);

    /* 6. LMHead (tiny) */
    size_t ws_lm = align_up((size_t)B * L * DIM_MSA * es) * 3
                 + align_up((size_t)B * L * (DIM_MSA * 2) * es)
                 + align_up((size_t)B * L * DIM_LOGITS * es);

    size_t ws = std::max({ws_pwa, ws_mtrans, opm_ssw + ws_opm, ws_tri, ws_ptrans, ws_lm});
    /* Guarantee room for contact head scratch inside ws? Separate tiny alloc below. */
    *ws_bytes_out = align_up(ws);
}

extern "C" size_t mpf_cuda_estimate_slab_bytes(int precision, int batch, int num_seqs, int seq_len) {
    if (batch < 1 || num_seqs < 1 || seq_len < 1) return 0;
    size_t es = elem_size_of(precision);
    int64_t LL = (int64_t)seq_len * seq_len;
    size_t msa = align_up((size_t)batch * num_seqs * seq_len * DIM_MSA * es);
    size_t pair = align_up((size_t)batch * LL * DIM_PAIR * es);
    size_t ws = 0;
    compute_workspace_bytes(precision, batch, num_seqs, seq_len, &ws, nullptr, nullptr);
    size_t misc = align_up((size_t)num_seqs * seq_len * sizeof(int32_t))
                + align_up((size_t)batch * sizeof(int32_t))
                + align_up((size_t)seq_len)
                + align_up((size_t)num_seqs)
                + align_up((size_t)num_seqs * seq_len)
                + align_up((size_t)batch * seq_len * DIM_LOGITS * sizeof(float))
                + align_up((size_t)batch * LL * sizeof(float)) * 2;
    return msa + pair + ws + misc;
}

extern "C" int mpf_cuda_probe(
    int device_id, char *name_buf, size_t name_cap, int *sm_out, size_t *free_mem, size_t *total_mem
) {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) return 0;
    int dev = (device_id >= 0 && device_id < count) ? device_id : 0;
    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess) return 0;
    if (name_buf && name_cap > 0) std::snprintf(name_buf, name_cap, "%s", prop.name);
    if (sm_out) *sm_out = prop.major * 10 + prop.minor;
    if (free_mem || total_mem) {
        size_t f = 0, t = 0;
        cudaSetDevice(dev);
        cudaMemGetInfo(&f, &t);
        if (free_mem) *free_mem = f;
        if (total_mem) *total_mem = t;
    }
    return count;
}

/* Helper to stage a bf16 tensor (optionally transposed [rows, cols] -> [cols, rows]) into host buffer. */
static void stage_tensor_bf16(
    std::vector<uint8_t> &host_buf,
    size_t &off_out,
    const uint16_t *src,
    size_t n,
    int prec,
    int transpose_rows = 0,
    int transpose_cols = 0
) {
    size_t es = elem_size_of(prec);
    size_t off = align_up(host_buf.size(), 256);
    host_buf.resize(off + n * es);
    off_out = off;
    if (transpose_rows > 0 && transpose_cols > 0) {
        if (prec == MPF_PREC_BF16) {
            uint16_t *dst = (uint16_t *)(host_buf.data() + off);
            for (int r = 0; r < transpose_rows; ++r)
                for (int c = 0; c < transpose_cols; ++c)
                    dst[(size_t)c * transpose_rows + r] = src[(size_t)r * transpose_cols + c];
        } else {
            float *dst = (float *)(host_buf.data() + off);
            for (int r = 0; r < transpose_rows; ++r)
                for (int c = 0; c < transpose_cols; ++c)
                    dst[(size_t)c * transpose_rows + r] = bf16_bits_to_f32(src[(size_t)r * transpose_cols + c]);
        }
        return;
    }
    if (prec == MPF_PREC_BF16) {
        std::memcpy(host_buf.data() + off, src, n * 2);
    } else {
        float *dst = (float *)(host_buf.data() + off);
        for (size_t i = 0; i < n; ++i) dst[i] = bf16_bits_to_f32(src[i]);
    }
}

static void stage_tensor_f32(std::vector<uint8_t> &host_buf, size_t &off_out, const float *src, size_t n) {
    size_t off = align_up(host_buf.size(), 256);
    host_buf.resize(off + n * sizeof(float));
    off_out = off;
    std::memcpy(host_buf.data() + off, src, n * sizeof(float));
}

static float compute_opm_lambda(const MpfOpmWeights &opm, int prec) {
    double d1 = 0.0, d2 = 0.0;
    for (int i = 0; i < DIM_QK; ++i) {
        d1 += (double)bf16_bits_to_f32(opm.lambda_q1[i]) * (double)bf16_bits_to_f32(opm.lambda_k1[i]);
        d2 += (double)bf16_bits_to_f32(opm.lambda_q2[i]) * (double)bf16_bits_to_f32(opm.lambda_k2[i]);
    }
    float l1 = std::exp((float)d1);
    float l2 = std::exp((float)d2);
    if (prec == MPF_PREC_BF16) {
        l1 = bf16_bits_to_f32(f32_to_bf16_bits(l1));
        l2 = bf16_bits_to_f32(f32_to_bf16_bits(l2));
    }
    return l1 - l2 + opm.lambda_init_bf16;
}

extern "C" MpfCudaEngine *mpf_cuda_create(
    int device_id, int precision, int max_batch, int num_seqs, int seq_len,
    const MpfWeightsDesc *w, char *err_buf, size_t err_cap
) {
    if (!w || max_batch < 1 || num_seqs < 1 || seq_len < 1) {
        set_err(err_buf, err_cap, "invalid engine dimensions");
        return nullptr;
    }
    if (precision != MPF_PREC_BF16 && precision != MPF_PREC_FP32) {
        set_err(err_buf, err_cap, "invalid precision");
        return nullptr;
    }
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
        set_err(err_buf, err_cap, "no CUDA devices found");
        return nullptr;
    }
    int dev = (device_id >= 0 && device_id < count) ? device_id : 0;
    if (cudaSetDevice(dev) != cudaSuccess) {
        set_err(err_buf, err_cap, "cudaSetDevice failed");
        return nullptr;
    }
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, dev);

    auto *eng = new MpfCudaEngine();
    std::memset(eng->device_name, 0, sizeof(eng->device_name));
    std::snprintf(eng->device_name, sizeof(eng->device_name), "%s", prop.name);
    eng->device_id = dev;
    eng->precision = precision;
    eng->max_batch = max_batch;
    eng->num_seqs = num_seqs;
    eng->seq_len = seq_len;
    eng->depth = w->depth;
    eng->contact_layer = w->contact_layer;
    eng->confind_layer = w->confind_layer;
    eng->weights_buf = nullptr;
    eng->slab_buf = nullptr;
    eng->stream = nullptr;
    eng->cublas = nullptr;

    if (cudaStreamCreate(&eng->stream) != cudaSuccess) {
        set_err(err_buf, err_cap, "cudaStreamCreate failed");
        delete eng;
        return nullptr;
    }
    if (cublasCreate(&eng->cublas) != CUBLAS_STATUS_SUCCESS) {
        set_err(err_buf, err_cap, "cublasCreate failed");
        cudaStreamDestroy(eng->stream);
        delete eng;
        return nullptr;
    }
    cublasSetStream(eng->cublas, eng->stream);
    if (precision == MPF_PREC_FP32) {
        cublasSetMathMode(eng->cublas, CUBLAS_PEDANTIC_MATH);
    } else {
        cublasSetMathMode(eng->cublas, CUBLAS_DEFAULT_MATH);
    }

    /* Stage all weights into one contiguous aligned buffer */
    std::vector<uint8_t> hbuf;
    hbuf.reserve(precision == MPF_PREC_BF16 ? 230 * 1024 * 1024 : 450 * 1024 * 1024);

    size_t o_rpe, o_tb, o_minit;
    stage_tensor_bf16(hbuf, o_rpe, w->rpe_w, (size_t)DIM_PAIR * RPE_IN, precision, DIM_PAIR, RPE_IN);
    stage_tensor_bf16(hbuf, o_tb, w->token_bond_w, DIM_PAIR, precision);
    stage_tensor_bf16(hbuf, o_minit, w->msa_init_w, (size_t)DIM_MSA * DIM_MSA_IN, precision, DIM_MSA, DIM_MSA_IN);

    struct OffPwa { size_t mlnw, mlnb, mvg, plnw, plnb, pa, out; };
    struct OffTrans { size_t nw, nb, w0, w2; };
    struct OffOpm { size_t nw, nb, lw, rw, tpw, tpb, qw, kw, qnw, qnb, knw, knb; float lam; };
    struct OffTri { size_t nw, nb, lr, og, onw, onb, out; };
    struct OffLayer { OffPwa pwa; OffTrans mt; OffOpm opm; OffTri tout, tin; OffTrans pt; };
    struct OffContact { size_t nw, nb, w; float b; };

    auto stage_pwa = [&](const MpfPwaWeights &pw) {
        OffPwa o;
        stage_tensor_bf16(hbuf, o.mlnw, pw.msa_ln_w, DIM_MSA, precision);
        stage_tensor_bf16(hbuf, o.mlnb, pw.msa_ln_b, DIM_MSA, precision);
        stage_tensor_bf16(hbuf, o.mvg, pw.msa_vg_w, (size_t)(DIM_INNER * 2) * DIM_MSA, precision);
        stage_tensor_bf16(hbuf, o.plnw, pw.pair_ln_w, DIM_PAIR, precision);
        stage_tensor_bf16(hbuf, o.plnb, pw.pair_ln_b, DIM_PAIR, precision);
        stage_tensor_bf16(hbuf, o.pa, pw.pair_attn_w, (size_t)HEADS * DIM_PAIR, precision);
        stage_tensor_bf16(hbuf, o.out, pw.to_out_w, (size_t)DIM_MSA * DIM_INNER, precision);
        return o;
    };
    auto stage_trans = [&](const MpfTransWeights &tw, int dim, int dim_in) {
        OffTrans o;
        stage_tensor_bf16(hbuf, o.nw, tw.norm_w, dim, precision);
        stage_tensor_bf16(hbuf, o.nb, tw.norm_b, dim, precision);
        stage_tensor_bf16(hbuf, o.w0, tw.w0, (size_t)(dim_in * 2) * dim, precision);
        stage_tensor_bf16(hbuf, o.w2, tw.w2, (size_t)dim * dim_in, precision);
        return o;
    };
    auto stage_tri = [&](const MpfTriMultWeights &tw) {
        OffTri o;
        stage_tensor_bf16(hbuf, o.nw, tw.norm_w, DIM_PAIR, precision);
        stage_tensor_bf16(hbuf, o.nb, tw.norm_b, DIM_PAIR, precision);
        stage_tensor_bf16(hbuf, o.lr, tw.lr_proj_w, (size_t)(DIM_PAIR * 4) * DIM_PAIR, precision);
        stage_tensor_bf16(hbuf, o.og, tw.out_gate_w, (size_t)DIM_PAIR * DIM_PAIR, precision);
        stage_tensor_bf16(hbuf, o.onw, tw.out_norm_w, DIM_PAIR, precision);
        stage_tensor_bf16(hbuf, o.onb, tw.out_norm_b, DIM_PAIR, precision);
        stage_tensor_bf16(hbuf, o.out, tw.to_out_w, (size_t)DIM_PAIR * DIM_PAIR, precision);
        return o;
    };

    std::vector<OffLayer> ol(w->depth);
    for (int l = 0; l < w->depth; ++l) {
        const MpfLayerWeights &lw = w->layers[l];
        ol[l].pwa = stage_pwa(lw.pwa);
        ol[l].mt = stage_trans(lw.msa_trans, DIM_MSA, MSA_TRANS_INNER);
        OffOpm oo;
        stage_tensor_bf16(hbuf, oo.nw, lw.opm.norm_w, DIM_MSA, precision);
        stage_tensor_bf16(hbuf, oo.nb, lw.opm.norm_b, DIM_MSA, precision);
        stage_tensor_bf16(hbuf, oo.lw, lw.opm.left_w, (size_t)DIM_OPM * DIM_MSA, precision);
        stage_tensor_bf16(hbuf, oo.rw, lw.opm.right_w, (size_t)DIM_OPM * DIM_MSA, precision);
        stage_tensor_bf16(hbuf, oo.tpw, lw.opm.to_pair_w, (size_t)(DIM_PAIR * 2) * (DIM_OPM * DIM_OPM), precision);
        stage_tensor_bf16(hbuf, oo.tpb, lw.opm.to_pair_b, DIM_PAIR * 2, precision);
        stage_tensor_bf16(hbuf, oo.qw, lw.opm.q_proj_w, (size_t)(DIM_QK * 2) * DIM_MSA, precision);
        stage_tensor_bf16(hbuf, oo.kw, lw.opm.k_proj_w, (size_t)(DIM_QK * 2) * DIM_MSA, precision);
        stage_tensor_bf16(hbuf, oo.qnw, lw.opm.q_norm_w, DIM_QK, precision);
        stage_tensor_bf16(hbuf, oo.qnb, lw.opm.q_norm_b, DIM_QK, precision);
        stage_tensor_bf16(hbuf, oo.knw, lw.opm.k_norm_w, DIM_QK, precision);
        stage_tensor_bf16(hbuf, oo.knb, lw.opm.k_norm_b, DIM_QK, precision);
        oo.lam = compute_opm_lambda(lw.opm, precision);
        ol[l].opm = oo;
        ol[l].tout = stage_tri(lw.tri_out);
        ol[l].tin = stage_tri(lw.tri_in);
        ol[l].pt = stage_trans(lw.pair_trans, DIM_PAIR, PAIR_TRANS_INNER);
    }
    OffPwa ofpwa = stage_pwa(w->final_pwa);
    OffTrans oftr = stage_trans(w->final_trans, DIM_MSA, MSA_TRANS_INNER);

    size_t o_lminw, o_lminb, o_lmdw, o_lmdb, o_lmpnw, o_lmpnb, o_lmw, o_lmb;
    stage_tensor_bf16(hbuf, o_lminw, w->lm_init_ln_w, DIM_MSA, precision);
    stage_tensor_bf16(hbuf, o_lminb, w->lm_init_ln_b, DIM_MSA, precision);
    stage_tensor_bf16(hbuf, o_lmdw, w->lm_dense_w, (size_t)(DIM_MSA * 2) * DIM_MSA, precision);
    stage_tensor_bf16(hbuf, o_lmdb, w->lm_dense_b, DIM_MSA * 2, precision);
    stage_tensor_bf16(hbuf, o_lmpnw, w->lm_pre_ln_w, DIM_MSA, precision);
    stage_tensor_bf16(hbuf, o_lmpnb, w->lm_pre_ln_b, DIM_MSA, precision);
    stage_tensor_bf16(hbuf, o_lmw, w->lm_w, (size_t)DIM_LOGITS * DIM_MSA, precision);
    stage_tensor_bf16(hbuf, o_lmb, w->lm_b, DIM_LOGITS, precision);

    OffContact ocb, ocf;
    stage_tensor_f32(hbuf, ocb.nw, w->cb_head.norm_w, DIM_PAIR);
    stage_tensor_f32(hbuf, ocb.nb, w->cb_head.norm_b, DIM_PAIR);
    stage_tensor_f32(hbuf, ocb.w, w->cb_head.weight, DIM_PAIR);
    ocb.b = w->cb_head.bias;
    stage_tensor_f32(hbuf, ocf.nw, w->confind_head.norm_w, DIM_PAIR);
    stage_tensor_f32(hbuf, ocf.nb, w->confind_head.norm_b, DIM_PAIR);
    stage_tensor_f32(hbuf, ocf.w, w->confind_head.weight, DIM_PAIR);
    ocf.b = w->confind_head.bias;

    eng->weights_bytes = align_up(hbuf.size(), 256);
    if (cudaMalloc(&eng->weights_buf, eng->weights_bytes) != cudaSuccess) {
        set_err(err_buf, err_cap, "cudaMalloc weights failed");
        mpf_cuda_destroy(eng);
        return nullptr;
    }
    if (cudaMemcpy(eng->weights_buf, hbuf.data(), hbuf.size(), cudaMemcpyHostToDevice) != cudaSuccess) {
        set_err(err_buf, err_cap, "cudaMemcpy weights failed");
        mpf_cuda_destroy(eng);
        return nullptr;
    }
    auto *wb = (uint8_t *)eng->weights_buf;
    eng->rpe_wt = wb + o_rpe;
    eng->token_bond_w = wb + o_tb;
    eng->msa_init_wt = wb + o_minit;
    auto bind_pwa = [&](const OffPwa &o) {
        return DevPwa{wb + o.mlnw, wb + o.mlnb, wb + o.mvg, wb + o.plnw, wb + o.plnb, wb + o.pa, wb + o.out};
    };
    auto bind_trans = [&](const OffTrans &o) {
        return DevTrans{wb + o.nw, wb + o.nb, wb + o.w0, wb + o.w2};
    };
    auto bind_tri = [&](const OffTri &o) {
        return DevTri{wb + o.nw, wb + o.nb, wb + o.lr, wb + o.og, wb + o.onw, wb + o.onb, wb + o.out};
    };
    eng->layers.resize(w->depth);
    for (int l = 0; l < w->depth; ++l) {
        const auto &o = ol[l];
        eng->layers[l].pwa = bind_pwa(o.pwa);
        eng->layers[l].msa_trans = bind_trans(o.mt);
        eng->layers[l].opm = DevOpm{
            wb + o.opm.nw, wb + o.opm.nb, wb + o.opm.lw, wb + o.opm.rw,
            wb + o.opm.tpw, wb + o.opm.tpb, wb + o.opm.qw, wb + o.opm.kw,
            wb + o.opm.qnw, wb + o.opm.qnb, wb + o.opm.knw, wb + o.opm.knb,
            o.opm.lam
        };
        eng->layers[l].tri_out = bind_tri(o.tout);
        eng->layers[l].tri_in = bind_tri(o.tin);
        eng->layers[l].pair_trans = bind_trans(o.pt);
    }
    eng->final_pwa = bind_pwa(ofpwa);
    eng->final_trans = bind_trans(oftr);
    eng->lm_init_ln_w = wb + o_lminw;
    eng->lm_init_ln_b = wb + o_lminb;
    eng->lm_dense_w = wb + o_lmdw;
    eng->lm_dense_b = wb + o_lmdb;
    eng->lm_pre_ln_w = wb + o_lmpnw;
    eng->lm_pre_ln_b = wb + o_lmpnb;
    eng->lm_w = wb + o_lmw;
    eng->lm_b = wb + o_lmb;
    eng->cb_head = DevContact{(float *)(wb + ocb.nw), (float *)(wb + ocb.nb), (float *)(wb + ocb.w), ocb.b};
    eng->confind_head = DevContact{(float *)(wb + ocf.nw), (float *)(wb + ocf.nb), (float *)(wb + ocf.w), ocf.b};

    /* Allocate single fixed-budget activation slab */
    size_t ws_bytes = 0;
    compute_workspace_bytes(
        precision, max_batch, num_seqs, seq_len,
        &ws_bytes, &eng->msa_trans_chunk, &eng->pair_trans_chunk
    );
    eng->ws_bytes = ws_bytes;
    size_t es = elem_size_of(precision);
    int64_t LL = (int64_t)seq_len * seq_len;
    size_t sz_tokens = align_up((size_t)num_seqs * seq_len * sizeof(int32_t));
    size_t sz_mpos = align_up((size_t)max_batch * sizeof(int32_t));
    size_t sz_cmask = align_up((size_t)seq_len);
    size_t sz_rmask = align_up((size_t)num_seqs);
    size_t sz_fmask = align_up((size_t)num_seqs * seq_len);
    size_t sz_msa = align_up((size_t)max_batch * num_seqs * seq_len * DIM_MSA * es);
    size_t sz_pair = align_up((size_t)max_batch * LL * DIM_PAIR * es);
    size_t sz_logits = align_up((size_t)max_batch * seq_len * DIM_LOGITS * sizeof(float));
    size_t sz_c = align_up(std::max((size_t)max_batch * LL, (size_t)max_batch * DIM_LOGITS) * sizeof(float));

    eng->slab_bytes = sz_tokens + sz_mpos + sz_cmask + sz_rmask + sz_fmask
                    + sz_msa + sz_pair + ws_bytes + sz_logits + sz_c * 2;
    if (cudaMalloc(&eng->slab_buf, eng->slab_bytes) != cudaSuccess) {
        char tmp[160];
        std::snprintf(tmp, sizeof(tmp), "cudaMalloc slab failed (%zu bytes)", eng->slab_bytes);
        set_err(err_buf, err_cap, tmp);
        mpf_cuda_destroy(eng);
        return nullptr;
    }
    uint8_t *sp = (uint8_t *)eng->slab_buf;
    eng->d_tokens = (int32_t *)sp; sp += sz_tokens;
    eng->d_mask_pos = (int32_t *)sp; sp += sz_mpos;
    eng->d_col_mask = sp; sp += sz_cmask;
    eng->d_row_mask = sp; sp += sz_rmask;
    eng->d_full_mask = sp; sp += sz_fmask;
    eng->d_msa = sp; sp += sz_msa;
    eng->d_pair = sp; sp += sz_pair;
    eng->d_ws = sp; sp += ws_bytes;
    eng->d_logits = (float *)sp; sp += sz_logits;
    eng->d_contact_raw = (float *)sp; sp += sz_c;
    eng->d_contact_out = (float *)sp; sp += sz_c;

    return eng;
}

extern "C" void mpf_cuda_destroy(MpfCudaEngine *eng) {
    if (!eng) return;
    if (eng->slab_buf) cudaFree(eng->slab_buf);
    if (eng->weights_buf) cudaFree(eng->weights_buf);
    if (eng->cublas) cublasDestroy(eng->cublas);
    if (eng->stream) cudaStreamDestroy(eng->stream);
    delete eng;
}

extern "C" const char *mpf_cuda_device_name(const MpfCudaEngine *eng) { return eng ? eng->device_name : ""; }
extern "C" int mpf_cuda_resolved_precision(const MpfCudaEngine *eng) { return eng ? eng->precision : -1; }
extern "C" int mpf_cuda_max_batch(const MpfCudaEngine *eng) { return eng ? eng->max_batch : 0; }
extern "C" size_t mpf_cuda_vram_weights_bytes(const MpfCudaEngine *eng) { return eng ? eng->weights_bytes : 0; }
extern "C" size_t mpf_cuda_vram_slab_bytes(const MpfCudaEngine *eng) { return eng ? eng->slab_bytes : 0; }

extern "C" int mpf_cuda_upload_tokens(MpfCudaEngine *eng, const int32_t *tokens, int num_seqs, int seq_len) {
    if (!eng || !tokens || num_seqs != eng->num_seqs || seq_len != eng->seq_len) return -1;
    size_t n = (size_t)num_seqs * seq_len;
    if (cudaMemcpyAsync(eng->d_tokens, tokens, n * sizeof(int32_t), cudaMemcpyHostToDevice, eng->stream) != cudaSuccess)
        return -2;
    int threads = 256;
    int blocks = (int)((std::max({n, (size_t)num_seqs, (size_t)seq_len}) + threads - 1) / threads);
    mpf_build_masks_kernel<<<blocks, threads, 0, eng->stream>>>(
        eng->d_tokens, eng->d_col_mask, eng->d_row_mask, eng->d_full_mask, num_seqs, seq_len
    );
    return cudaStreamSynchronize(eng->stream) == cudaSuccess ? 0 : -3;
}

/* ==================== GEMM Helpers ==================== */

/* Row-major C[M, N] = A[M, K] * B[N, K]^T + beta * C[M, N] */
static inline int gemm_nt(
    cublasHandle_t handle, int prec, int M, int N, int K,
    const void *A, int lda, const void *B, int ldb, float beta, void *C, int ldc
) {
    float alpha = 1.0f;
    cudaDataType_t dt = (prec == MPF_PREC_BF16) ? CUDA_R_16BF : CUDA_R_32F;
    cublasComputeType_t ct = (prec == MPF_PREC_BF16) ? CUBLAS_COMPUTE_32F : CUBLAS_COMPUTE_32F_PEDANTIC;
    cublasStatus_t st = cublasGemmEx(
        handle, CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K, &alpha,
        B, dt, ldb,
        A, dt, lda,
        &beta,
        C, dt, ldc,
        ct, CUBLAS_GEMM_DEFAULT
    );
    return st == CUBLAS_STATUS_SUCCESS ? 0 : (int)st;
}

template <typename T>
static int run_pwa(MpfCudaEngine *eng, const DevPwa &pw, int B, int S, int L, bool query_only) {
    size_t es = sizeof(T);
    int64_t LL = (int64_t)L * L;
    int S_eff = query_only ? 1 : S;
    uint8_t *ws = (uint8_t *)eng->d_ws;
    T *attn_w = (T *)ws;
    size_t off_after_attn = align_up((size_t)B * HEADS * LL * es);

    /* Step 1: pairwise_repr -> attn_w [B, H, L, L] */
    T *zn = (T *)(ws + off_after_attn);
    T *b_raw = (T *)(ws + off_after_attn + align_up((size_t)B * LL * DIM_PAIR * es));
    mpf_layernorm_kernel<T><<<(unsigned)((int64_t)B * LL), 128, 0, eng->stream>>>(
        (const T *)eng->d_pair, (const T *)pw.pair_ln_w, (const T *)pw.pair_ln_b,
        zn, (int64_t)B * LL, DIM_PAIR, LN_EPS
    );
    if (gemm_nt(eng->cublas, eng->precision, B * (int)LL, HEADS, DIM_PAIR,
                zn, DIM_PAIR, pw.pair_attn_w, DIM_PAIR, 0.0f, b_raw, HEADS) != 0) return -10;
    mpf_pwa_softmax_kernel<T><<<(unsigned)((int64_t)B * HEADS * L), 128, 0, eng->stream>>>(
        b_raw, eng->d_col_mask, attn_w, B, L
    );

    /* Step 2: msa -> mn [B, S_eff, L, 464] -> vg [B, S_eff, L, 512] */
    T *mn = (T *)(ws + off_after_attn);
    T *vg = (T *)(ws + off_after_attn + align_up((size_t)B * S_eff * L * DIM_MSA * es));
    T *v_packed = (T *)(ws + off_after_attn + align_up((size_t)B * S_eff * L * DIM_MSA * es)
                                             + align_up((size_t)B * S_eff * L * (DIM_INNER * 2) * es));
    if (!query_only) {
        int64_t rows = (int64_t)B * S * L;
        mpf_layernorm_kernel<T><<<(unsigned)rows, 128, 0, eng->stream>>>(
            (const T *)eng->d_msa, (const T *)pw.msa_ln_w, (const T *)pw.msa_ln_b,
            mn, rows, DIM_MSA, LN_EPS
        );
        if (gemm_nt(eng->cublas, eng->precision, (int)rows, DIM_INNER * 2, DIM_MSA,
                    mn, DIM_MSA, pw.msa_vg_w, DIM_MSA, 0.0f, vg, DIM_INNER * 2) != 0) return -11;
    } else {
        /* Copy/LN only query row s=0 for each batch item */
        for (int b = 0; b < B; ++b) {
            const T *src_q = (const T *)eng->d_msa + (int64_t)b * S * L * DIM_MSA;
            T *dst_q = mn + (int64_t)b * L * DIM_MSA;
            mpf_layernorm_kernel<T><<<(unsigned)L, 128, 0, eng->stream>>>(
                src_q, (const T *)pw.msa_ln_w, (const T *)pw.msa_ln_b, dst_q, L, DIM_MSA, LN_EPS
            );
        }
        if (gemm_nt(eng->cublas, eng->precision, B * L, DIM_INNER * 2, DIM_MSA,
                    mn, DIM_MSA, pw.msa_vg_w, DIM_MSA, 0.0f, vg, DIM_INNER * 2) != 0) return -11;
    }

    int64_t total_v = (int64_t)B * S_eff * L * DIM_INNER;
    int threads = 256;
    mpf_pwa_pack_v_kernel<T><<<(unsigned)((total_v + threads - 1) / threads), threads, 0, eng->stream>>>(
        vg, v_packed, B, S_eff, L
    );

    /* Step 3: out_packed[b, h] = attn_w[b, h] @ v_packed[b, h]  ([L, L] @ [L, S_eff*32] -> [L, S_eff*32]) */
    T *out_packed = mn; /* 464 >= 256 */
    {
        float alpha = 1.0f, beta = 0.0f;
        cudaDataType_t dt = (eng->precision == MPF_PREC_BF16) ? CUDA_R_16BF : CUDA_R_32F;
        cublasComputeType_t ct = (eng->precision == MPF_PREC_BF16) ? CUBLAS_COMPUTE_32F : CUBLAS_COMPUTE_32F_PEDANTIC;
        int N_sd = S_eff * HEAD_DIM;
        cublasStatus_t st = cublasGemmStridedBatchedEx(
            eng->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
            N_sd, L, L, &alpha,
            v_packed, dt, N_sd, (int64_t)L * N_sd,
            attn_w, dt, L, LL,
            &beta,
            out_packed, dt, N_sd, (int64_t)L * N_sd,
            B * HEADS, ct, CUBLAS_GEMM_DEFAULT
        );
        if (st != CUBLAS_STATUS_SUCCESS) return -12;
    }

    /* Step 4: gate & unpack into v_packed buffer */
    T *out_final = v_packed;
    mpf_pwa_gate_unpack_kernel<T><<<(unsigned)((total_v + threads - 1) / threads), threads, 0, eng->stream>>>(
        out_packed, vg, out_final, B, S_eff, L
    );

    /* Step 5: msa += out_final @ to_out_w^T */
    if (!query_only) {
        if (gemm_nt(eng->cublas, eng->precision, B * S * L, DIM_MSA, DIM_INNER,
                    out_final, DIM_INNER, pw.to_out_w, DIM_INNER, 1.0f, eng->d_msa, DIM_MSA) != 0) return -13;
    } else {
        for (int b = 0; b < B; ++b) {
            T *dst_q = (T *)eng->d_msa + (int64_t)b * S * L * DIM_MSA;
            const T *of_q = out_final + (int64_t)b * L * DIM_INNER;
            if (gemm_nt(eng->cublas, eng->precision, L, DIM_MSA, DIM_INNER,
                        of_q, DIM_INNER, pw.to_out_w, DIM_INNER, 1.0f, dst_q, DIM_MSA) != 0) return -13;
        }
    }
    return 0;
}

template <typename T>
static int run_msa_trans(MpfCudaEngine *eng, const DevTrans &tw, int B, int S, int L, bool query_only) {
    size_t es = sizeof(T);
    uint8_t *ws = (uint8_t *)eng->d_ws;
    int threads = 256;

    if (query_only) {
        T *mn = (T *)ws;
        T *h = (T *)(ws + align_up((size_t)B * L * DIM_MSA * es));
        for (int b = 0; b < B; ++b) {
            const T *src_q = (const T *)eng->d_msa + (int64_t)b * S * L * DIM_MSA;
            mpf_layernorm_kernel<T><<<(unsigned)L, 128, 0, eng->stream>>>(
                src_q, (const T *)tw.norm_w, (const T *)tw.norm_b, mn + (int64_t)b * L * DIM_MSA, L, DIM_MSA, LN_EPS
            );
        }
        int64_t rows = (int64_t)B * L;
        if (gemm_nt(eng->cublas, eng->precision, (int)rows, MSA_TRANS_INNER * 2, DIM_MSA,
                    mn, DIM_MSA, tw.w0, DIM_MSA, 0.0f, h, MSA_TRANS_INNER * 2) != 0) return -20;
        int64_t total_act = rows * MSA_TRANS_INNER;
        mpf_swiglu_inplace_kernel<T><<<(unsigned)((total_act + threads - 1) / threads), threads, 0, eng->stream>>>(
            h, rows, MSA_TRANS_INNER
        );
        for (int b = 0; b < B; ++b) {
            T *dst_q = (T *)eng->d_msa + (int64_t)b * S * L * DIM_MSA;
            const T *hb = h + (int64_t)b * L * (MSA_TRANS_INNER * 2);
            if (gemm_nt(eng->cublas, eng->precision, L, DIM_MSA, MSA_TRANS_INNER,
                        hb, MSA_TRANS_INNER * 2, tw.w2, MSA_TRANS_INNER, 1.0f, dst_q, DIM_MSA) != 0) return -21;
        }
        return 0;
    }

    int s_chunk = eng->msa_trans_chunk;
    T *mn = (T *)ws;
    T *h = (T *)(ws + align_up((size_t)B * s_chunk * L * DIM_MSA * es));
    for (int s0 = 0; s0 < S; s0 += s_chunk) {
        int sc = std::min(s_chunk, S - s0);
        int64_t rows = (int64_t)B * sc * L;
        for (int b = 0; b < B; ++b) {
            const T *src = (const T *)eng->d_msa + ((int64_t)b * S + s0) * L * DIM_MSA;
            T *dst = mn + (int64_t)b * sc * L * DIM_MSA;
            mpf_layernorm_kernel<T><<<(unsigned)(sc * L), 128, 0, eng->stream>>>(
                src, (const T *)tw.norm_w, (const T *)tw.norm_b, dst, sc * L, DIM_MSA, LN_EPS
            );
        }
        if (gemm_nt(eng->cublas, eng->precision, (int)rows, MSA_TRANS_INNER * 2, DIM_MSA,
                    mn, DIM_MSA, tw.w0, DIM_MSA, 0.0f, h, MSA_TRANS_INNER * 2) != 0) return -22;
        int64_t total_act = rows * MSA_TRANS_INNER;
        mpf_swiglu_inplace_kernel<T><<<(unsigned)((total_act + threads - 1) / threads), threads, 0, eng->stream>>>(
            h, rows, MSA_TRANS_INNER
        );
        for (int b = 0; b < B; ++b) {
            T *dst = (T *)eng->d_msa + ((int64_t)b * S + s0) * L * DIM_MSA;
            const T *hb = h + (int64_t)b * sc * L * (MSA_TRANS_INNER * 2);
            if (gemm_nt(eng->cublas, eng->precision, sc * L, DIM_MSA, MSA_TRANS_INNER,
                        hb, MSA_TRANS_INNER * 2, tw.w2, MSA_TRANS_INNER, 1.0f, dst, DIM_MSA) != 0) return -23;
        }
    }
    return 0;
}

template <typename T>
static int run_opm(MpfCudaEngine *eng, const DevOpm &opm, int B, int S, int L) {
    size_t es = sizeof(T);
    int64_t LL = (int64_t)L * L;
    int64_t L16 = (int64_t)L * DIM_OPM;
    uint8_t *ws = (uint8_t *)eng->d_ws;
    int threads = 256;

    size_t off = 0;
    float *diff_logits = (float *)(ws + off); off += align_up((size_t)B * S * sizeof(float));
    float *ssw = (float *)(ws + off); off += align_up((size_t)B * S * sizeof(float));
    T *a_opm = (T *)(ws + off); off += align_up((size_t)B * S * L * DIM_OPM * es);
    T *b_opm = (T *)(ws + off); off += align_up((size_t)B * S * L * DIM_OPM * es);

    /* Phase 1: norm_msa, q, k, seq attn weights */
    size_t off_p1 = off;
    T *mn = (T *)(ws + off_p1); off_p1 += align_up((size_t)B * S * L * DIM_MSA * es);
    T *q = (T *)(ws + off_p1); off_p1 += align_up((size_t)B * L * (2 * DIM_QK) * es);
    T *k = (T *)(ws + off_p1);

    int64_t bsl = (int64_t)B * S * L;
    mpf_layernorm_kernel<T><<<(unsigned)bsl, 128, 0, eng->stream>>>(
        (const T *)eng->d_msa, (const T *)opm.norm_w, (const T *)opm.norm_b, mn, bsl, DIM_MSA, LN_EPS
    );
    /* Project a_opm and b_opm while mn is live */
    if (gemm_nt(eng->cublas, eng->precision, (int)bsl, DIM_OPM, DIM_MSA,
                mn, DIM_MSA, opm.left_w, DIM_MSA, 0.0f, a_opm, DIM_OPM) != 0) return -30;
    if (gemm_nt(eng->cublas, eng->precision, (int)bsl, DIM_OPM, DIM_MSA,
                mn, DIM_MSA, opm.right_w, DIM_MSA, 0.0f, b_opm, DIM_OPM) != 0) return -31;

    /* Project q from query rows mn[:, 0, :, :] */
    for (int b = 0; b < B; ++b) {
        const T *mn_q = mn + (int64_t)b * S * L * DIM_MSA;
        T *qb = q + (int64_t)b * L * (2 * DIM_QK);
        if (gemm_nt(eng->cublas, eng->precision, L, 2 * DIM_QK, DIM_MSA,
                    mn_q, DIM_MSA, opm.q_proj_w, DIM_MSA, 0.0f, qb, 2 * DIM_QK) != 0) return -32;
    }
    if (gemm_nt(eng->cublas, eng->precision, (int)bsl, 2 * DIM_QK, DIM_MSA,
                mn, DIM_MSA, opm.k_proj_w, DIM_MSA, 0.0f, k, 2 * DIM_QK) != 0) return -33;

    /* Normalize q and k per half-head (dim=128) */
    mpf_layernorm_kernel<T><<<(unsigned)((int64_t)B * L * 2), 128, 0, eng->stream>>>(
        q, (const T *)opm.q_norm_w, (const T *)opm.q_norm_b, q, (int64_t)B * L * 2, DIM_QK, LN_EPS
    );
    mpf_layernorm_kernel<T><<<(unsigned)(bsl * 2), 128, 0, eng->stream>>>(
        k, (const T *)opm.k_norm_w, (const T *)opm.k_norm_b, k, bsl * 2, DIM_QK, LN_EPS
    );

    mpf_opm_seq_logits_kernel<T><<<(unsigned)((int64_t)B * S), 128, 0, eng->stream>>>(
        q, k, eng->d_full_mask, eng->d_row_mask, diff_logits, opm.lambda_full, B, S, L
    );
    mpf_opm_seq_softmax_sqrt_kernel<<<(unsigned)B, 128, 0, eng->stream>>>(diff_logits, ssw, B, S);

    /* Scale a_opm and b_opm by full_mask * sqrt(sw + 1e-32) */
    int64_t total_ab = bsl * DIM_OPM;
    mpf_opm_scale_ab_kernel<T><<<(unsigned)((total_ab + threads - 1) / threads), threads, 0, eng->stream>>>(
        a_opm, b_opm, eng->d_full_mask, ssw, B, S, L
    );

    /* Phase 2: outer_raw = a^T @ b ([L*16, S] @ [S, L*16]) -> rearrange -> Linear+bias -> SwiGLU -> pair += */
    size_t off_p2 = off;
    T *outer_raw = (T *)(ws + off_p2); off_p2 += align_up((size_t)B * L16 * L16 * es);
    T *outer_256 = (T *)(ws + off_p2); off_p2 += align_up((size_t)B * LL * DIM_PAIR * es);
    T *opm_h = (T *)(ws + off_p2);

    {
        float alpha = 1.0f, beta = 0.0f;
        cudaDataType_t dt = (eng->precision == MPF_PREC_BF16) ? CUDA_R_16BF : CUDA_R_32F;
        cublasComputeType_t ct = (eng->precision == MPF_PREC_BF16) ? CUBLAS_COMPUTE_32F : CUBLAS_COMPUTE_32F_PEDANTIC;
        cublasStatus_t st = cublasGemmStridedBatchedEx(
            eng->cublas, CUBLAS_OP_N, CUBLAS_OP_T,
            (int)L16, (int)L16, S, &alpha,
            b_opm, dt, (int)L16, (int64_t)S * L16,
            a_opm, dt, (int)L16, (int64_t)S * L16,
            &beta,
            outer_raw, dt, (int)L16, L16 * L16,
            B, ct, CUBLAS_GEMM_DEFAULT
        );
        if (st != CUBLAS_STATUS_SUCCESS) return -34;
    }

    int64_t total_o256 = (int64_t)B * LL * DIM_PAIR;
    mpf_opm_rearrange_outer_kernel<T><<<(unsigned)((total_o256 + threads - 1) / threads), threads, 0, eng->stream>>>(
        outer_raw, outer_256, B, L
    );

    if (gemm_nt(eng->cublas, eng->precision, (int)((int64_t)B * LL), DIM_PAIR * 2, DIM_PAIR,
                outer_256, DIM_PAIR, opm.to_pair_w, DIM_PAIR, 0.0f, opm_h, DIM_PAIR * 2) != 0) return -35;

    T *update = outer_256; /* reuse */
    mpf_bias_swiglu_kernel<T><<<(unsigned)((total_o256 + threads - 1) / threads), threads, 0, eng->stream>>>(
        opm_h, (const T *)opm.to_pair_b, update, (int64_t)B * LL, DIM_PAIR
    );
    mpf_opm_masked_add_pair_kernel<T><<<(unsigned)((total_o256 + threads - 1) / threads), threads, 0, eng->stream>>>(
        update, eng->d_col_mask, (T *)eng->d_pair, B, L
    );
    return 0;
}

template <typename T>
static int run_tri_mult(MpfCudaEngine *eng, const DevTri &tri, int B, int L, bool incoming) {
    size_t es = sizeof(T);
    int64_t LL = (int64_t)L * L;
    int64_t total_pair = (int64_t)B * LL * DIM_PAIR;
    uint8_t *ws = (uint8_t *)eng->d_ws;
    int threads = 256;

    size_t sz_p = align_up((size_t)B * LL * DIM_PAIR * es);
    size_t sz_t = align_up((size_t)B * DIM_PAIR * LL * es);
    T *z = (T *)ws;
    T *lt = (T *)(ws + sz_p);
    T *rt = (T *)(ws + sz_p + sz_t);
    T *lr = (T *)(ws + sz_p + sz_t * 2);

    mpf_layernorm_kernel<T><<<(unsigned)((int64_t)B * LL), 128, 0, eng->stream>>>(
        (const T *)eng->d_pair, (const T *)tri.norm_w, (const T *)tri.norm_b,
        z, (int64_t)B * LL, DIM_PAIR, LN_EPS
    );
    if (gemm_nt(eng->cublas, eng->precision, (int)((int64_t)B * LL), DIM_PAIR * 4, DIM_PAIR,
                z, DIM_PAIR, tri.lr_proj_w, DIM_PAIR, 0.0f, lr, DIM_PAIR * 4) != 0) return -40;

    dim3 tri_grid((unsigned)((LL + 31) / 32), (unsigned)(DIM_PAIR / 32), (unsigned)B);
    dim3 tri_block(32, 8);
    mpf_tri_glu_mask_transpose_kernel<T><<<tri_grid, tri_block, 0, eng->stream>>>(
        lr, eng->d_col_mask, lt, rt, B, L
    );

    /* Reuse lr buffer for ot, out, gate */
    T *ot = lr;
    T *out = (T *)((uint8_t *)ot + sz_t);
    T *gate = (T *)((uint8_t *)out + sz_p);
    {
        float alpha = 1.0f, beta = 0.0f;
        cudaDataType_t dt = (eng->precision == MPF_PREC_BF16) ? CUDA_R_16BF : CUDA_R_32F;
        cublasComputeType_t ct = (eng->precision == MPF_PREC_BF16) ? CUBLAS_COMPUTE_32F : CUBLAS_COMPUTE_32F_PEDANTIC;
        cublasStatus_t st;
        if (!incoming) {
            /* out_t = lt @ rt^T -> col-major rt_cm^T @ lt_cm */
            st = cublasGemmStridedBatchedEx(
                eng->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                L, L, L, &alpha,
                rt, dt, L, LL,
                lt, dt, L, LL,
                &beta,
                ot, dt, L, LL,
                B * DIM_PAIR, ct, CUBLAS_GEMM_DEFAULT
            );
        } else {
            /* out_t = rt^T @ lt -> col-major lt_cm @ rt_cm^T */
            st = cublasGemmStridedBatchedEx(
                eng->cublas, CUBLAS_OP_N, CUBLAS_OP_T,
                L, L, L, &alpha,
                lt, dt, L, LL,
                rt, dt, L, LL,
                &beta,
                ot, dt, L, LL,
                B * DIM_PAIR, ct, CUBLAS_GEMM_DEFAULT
            );
        }
        if (st != CUBLAS_STATUS_SUCCESS) return -41;
    }

    mpf_tri_unpack_kernel<T><<<tri_grid, tri_block, 0, eng->stream>>>(
        ot, out, B, L
    );
    mpf_layernorm_kernel<T><<<(unsigned)((int64_t)B * LL), 128, 0, eng->stream>>>(
        out, (const T *)tri.out_norm_w, (const T *)tri.out_norm_b, out, (int64_t)B * LL, DIM_PAIR, LN_EPS
    );
    if (gemm_nt(eng->cublas, eng->precision, (int)((int64_t)B * LL), DIM_PAIR, DIM_PAIR,
                z, DIM_PAIR, tri.out_gate_w, DIM_PAIR, 0.0f, gate, DIM_PAIR) != 0) return -42;
    /* Reuse lt for to_out(out) */
    T *to_out = lt;
    if (gemm_nt(eng->cublas, eng->precision, (int)((int64_t)B * LL), DIM_PAIR, DIM_PAIR,
                out, DIM_PAIR, tri.to_out_w, DIM_PAIR, 0.0f, to_out, DIM_PAIR) != 0) return -43;
    mpf_tri_gate_add_pair_kernel<T><<<(unsigned)((total_pair + threads - 1) / threads), threads, 0, eng->stream>>>(
        to_out, gate, (T *)eng->d_pair, total_pair
    );
    return 0;
}

template <typename T>
static int run_pair_trans(MpfCudaEngine *eng, const DevTrans &tw, int B, int L) {
    size_t es = sizeof(T);
    int64_t LL = (int64_t)L * L;
    int i_chunk = eng->pair_trans_chunk;
    uint8_t *ws = (uint8_t *)eng->d_ws;
    int threads = 256;
    T *zn = (T *)ws;
    T *h = (T *)(ws + align_up((size_t)B * i_chunk * L * DIM_PAIR * es));

    for (int i0 = 0; i0 < L; i0 += i_chunk) {
        int ic = std::min(i_chunk, L - i0);
        int64_t rows = (int64_t)B * ic * L;
        for (int b = 0; b < B; ++b) {
            const T *src = (const T *)eng->d_pair + ((int64_t)b * LL + (int64_t)i0 * L) * DIM_PAIR;
            T *dst = zn + (int64_t)b * ic * L * DIM_PAIR;
            mpf_layernorm_kernel<T><<<(unsigned)(ic * L), 128, 0, eng->stream>>>(
                src, (const T *)tw.norm_w, (const T *)tw.norm_b, dst, ic * L, DIM_PAIR, LN_EPS
            );
        }
        if (gemm_nt(eng->cublas, eng->precision, (int)rows, PAIR_TRANS_INNER * 2, DIM_PAIR,
                    zn, DIM_PAIR, tw.w0, DIM_PAIR, 0.0f, h, PAIR_TRANS_INNER * 2) != 0) return -50;
        int64_t total_act = rows * PAIR_TRANS_INNER;
        mpf_swiglu_inplace_kernel<T><<<(unsigned)((total_act + threads - 1) / threads), threads, 0, eng->stream>>>(
            h, rows, PAIR_TRANS_INNER
        );
        for (int b = 0; b < B; ++b) {
            T *dst = (T *)eng->d_pair + ((int64_t)b * LL + (int64_t)i0 * L) * DIM_PAIR;
            const T *hb = h + (int64_t)b * ic * L * (PAIR_TRANS_INNER * 2);
            if (gemm_nt(eng->cublas, eng->precision, ic * L, DIM_PAIR, PAIR_TRANS_INNER,
                        hb, PAIR_TRANS_INNER * 2, tw.w2, PAIR_TRANS_INNER, 1.0f, dst, DIM_PAIR) != 0) return -51;
        }
    }
    return 0;
}

template <typename T>
static int run_lm_head(MpfCudaEngine *eng, int B, int S, int L) {
    size_t es = sizeof(T);
    uint8_t *ws = (uint8_t *)eng->d_ws;
    int threads = 256;
    size_t sz_q = align_up((size_t)B * L * DIM_MSA * es);
    size_t sz_d = align_up((size_t)B * L * (DIM_MSA * 2) * es);
    T *q0 = (T *)ws;
    T *dense = (T *)(ws + sz_q);
    T *act = (T *)(ws + sz_q + sz_d);
    T *logits_t = (T *)(ws + sz_q * 2 + sz_d);

    for (int b = 0; b < B; ++b) {
        const T *src_q = (const T *)eng->d_msa + (int64_t)b * S * L * DIM_MSA;
        mpf_layernorm_kernel<T><<<(unsigned)L, 128, 0, eng->stream>>>(
            src_q, (const T *)eng->lm_init_ln_w, (const T *)eng->lm_init_ln_b,
            q0 + (int64_t)b * L * DIM_MSA, L, DIM_MSA, LN_EPS
        );
    }
    int64_t rows = (int64_t)B * L;
    if (gemm_nt(eng->cublas, eng->precision, (int)rows, DIM_MSA * 2, DIM_MSA,
                q0, DIM_MSA, eng->lm_dense_w, DIM_MSA, 0.0f, dense, DIM_MSA * 2) != 0) return -60;
    int64_t total_act = rows * DIM_MSA;
    mpf_bias_swiglu_kernel<T><<<(unsigned)((total_act + threads - 1) / threads), threads, 0, eng->stream>>>(
        dense, (const T *)eng->lm_dense_b, act, rows, DIM_MSA
    );
    mpf_layernorm_kernel<T><<<(unsigned)rows, 128, 0, eng->stream>>>(
        act, (const T *)eng->lm_pre_ln_w, (const T *)eng->lm_pre_ln_b, act, rows, DIM_MSA, LN_EPS
    );
    if (gemm_nt(eng->cublas, eng->precision, (int)rows, DIM_LOGITS, DIM_MSA,
                act, DIM_MSA, eng->lm_w, DIM_MSA, 0.0f, logits_t, DIM_LOGITS) != 0) return -61;
    int64_t total_l = rows * DIM_LOGITS;
    mpf_copy_to_f32_bias_kernel<T><<<(unsigned)((total_l + threads - 1) / threads), threads, 0, eng->stream>>>(
        logits_t, (const T *)eng->lm_b, eng->d_logits, (int)rows, DIM_LOGITS
    );
    return 0;
}

template <typename T>
static int run_contact_head(MpfCudaEngine *eng, const DevContact &ch, int B, int L, float *out_host) {
    int64_t LL = (int64_t)L * L;
    int64_t total = (int64_t)B * LL;
    mpf_contact_head_kernel<T><<<(unsigned)total, 128, 0, eng->stream>>>(
        (const T *)eng->d_pair, ch.norm_w, ch.norm_b, ch.weight, ch.bias, eng->d_contact_raw, B, L
    );
    int threads = 256;
    mpf_symmetrize_kernel<<<(unsigned)((total + threads - 1) / threads), threads, 0, eng->stream>>>(
        eng->d_contact_raw, eng->d_contact_out, B, L
    );
    if (cudaMemcpyAsync(out_host, eng->d_contact_out, (size_t)total * sizeof(float),
                        cudaMemcpyDeviceToHost, eng->stream) != cudaSuccess) return -70;
    return 0;
}

template <typename T>
__global__ void mpf_copy_query_emb_f32_kernel(
    const T *__restrict__ msa,    /* [B, S, L, 464] */
    float *__restrict__ dst,      /* [B, L, 464] */
    int B, int S, int L
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t ld = (int64_t)L * DIM_MSA;
    int64_t total = (int64_t)B * ld;
    if (idx >= total) return;
    int b = (int)(idx / ld);
    int64_t rem = idx - (int64_t)b * ld;
    dst[idx] = to_f32(msa[(int64_t)b * S * ld + rem]);
}

template <typename T>
static int run_forward_impl(
    MpfCudaEngine *eng, int B, const int32_t *mask_positions, int want_contacts,
    float *logits_out, float *cb_out, float *confind_out, float *query_emb_out
) {
    int S = eng->num_seqs;
    int L = eng->seq_len;
    int64_t LL = (int64_t)L * L;

    if (cudaMemcpyAsync(eng->d_mask_pos, mask_positions, (size_t)B * sizeof(int32_t),
                        cudaMemcpyHostToDevice, eng->stream) != cudaSuccess) return -2;

    /* Init representations on device (zero H2D MSA copy!) */
    mpf_init_msa_kernel<T><<<(unsigned)((int64_t)B * S * L), 128, 0, eng->stream>>>(
        eng->d_tokens, eng->d_mask_pos, (const T *)eng->msa_init_wt, (T *)eng->d_msa, B, S, L
    );
    mpf_init_pair_kernel<T><<<(unsigned)LL, DIM_PAIR, 0, eng->stream>>>(
        (const T *)eng->rpe_wt, (const T *)eng->token_bond_w, (T *)eng->d_pair, B, L
    );

    for (int l = 0; l < eng->depth; ++l) {
        const DevLayer &lw = eng->layers[l];
        int rc = 0;
        if ((rc = run_pwa<T>(eng, lw.pwa, B, S, L, false)) != 0) return rc;
        if ((rc = run_msa_trans<T>(eng, lw.msa_trans, B, S, L, false)) != 0) return rc;
        if ((rc = run_opm<T>(eng, lw.opm, B, S, L)) != 0) return rc;
        if ((rc = run_tri_mult<T>(eng, lw.tri_out, B, L, false)) != 0) return rc;
        if ((rc = run_tri_mult<T>(eng, lw.tri_in, B, L, true)) != 0) return rc;
        if ((rc = run_pair_trans<T>(eng, lw.pair_trans, B, L)) != 0) return rc;

        if (want_contacts) {
            if (l == eng->contact_layer && cb_out) {
                if ((rc = run_contact_head<T>(eng, eng->cb_head, B, L, cb_out)) != 0) return rc;
            }
            if (l == eng->confind_layer && confind_out) {
                if ((rc = run_contact_head<T>(eng, eng->confind_head, B, L, confind_out)) != 0) return rc;
            }
        }
    }

    /* Final MSA PWA + transition (query row s=0 ONLY — mathematically identical for query_only=True!) */
    int rc = 0;
    if ((rc = run_pwa<T>(eng, eng->final_pwa, B, S, L, true)) != 0) return rc;
    if ((rc = run_msa_trans<T>(eng, eng->final_trans, B, S, L, true)) != 0) return rc;
    if ((rc = run_lm_head<T>(eng, B, S, L)) != 0) return rc;

    if (query_emb_out) {
        /* d_msa[b, 0, :, :] is untouched by run_lm_head and holds final_msa_transition output;
         * reuse eng->d_ws (guaranteed >= B * L * 464 * sizeof(float) by ws_lm) as f32 staging. */
        int64_t emb_elems = (int64_t)B * L * DIM_MSA;
        size_t emb_bytes = (size_t)emb_elems * sizeof(float);
        if (eng->ws_bytes < emb_bytes) return -84;
        int threads = 256;
        mpf_copy_query_emb_f32_kernel<T><<<(unsigned)((emb_elems + threads - 1) / threads), threads, 0, eng->stream>>>(
            (const T *)eng->d_msa, (float *)eng->d_ws, B, S, L
        );
        if (cudaMemcpyAsync(query_emb_out, eng->d_ws, emb_bytes,
                            cudaMemcpyDeviceToHost, eng->stream) != cudaSuccess) return -85;
    }

    if (logits_out) {
        if (cudaMemcpyAsync(logits_out, eng->d_logits, (size_t)B * L * DIM_LOGITS * sizeof(float),
                            cudaMemcpyDeviceToHost, eng->stream) != cudaSuccess) return -80;
    }
    return cudaStreamSynchronize(eng->stream) == cudaSuccess ? 0 : -81;
}

extern "C" int mpf_cuda_forward_batch_ex(
    MpfCudaEngine *eng, int batch_size, const int32_t *mask_positions,
    int want_contacts, float *logits_out, float *cb_out, float *confind_out,
    float *query_emb_out
) {
    if (!eng || !mask_positions || batch_size < 1 || batch_size > eng->max_batch) return -1;
    if (eng->precision == MPF_PREC_BF16) {
        return run_forward_impl<__nv_bfloat16>(
            eng, batch_size, mask_positions, want_contacts, logits_out, cb_out, confind_out, query_emb_out
        );
    }
    return run_forward_impl<float>(
        eng, batch_size, mask_positions, want_contacts, logits_out, cb_out, confind_out, query_emb_out
    );
}

extern "C" int mpf_cuda_forward_batch(
    MpfCudaEngine *eng, int batch_size, const int32_t *mask_positions,
    int want_contacts, float *logits_out, float *cb_out, float *confind_out
) {
    return mpf_cuda_forward_batch_ex(
        eng, batch_size, mask_positions, want_contacts, logits_out, cb_out, confind_out, nullptr
    );
}

__global__ void mpf_gather_masked_logits_kernel(
    const float *__restrict__ all_logits,  /* [B, L, 26] */
    const int32_t *__restrict__ mask_pos,  /* [B] */
    float *__restrict__ out_logits,        /* [B, 26] */
    int B, int L
) {
    int b = blockIdx.x;
    int d = threadIdx.x;
    if (b >= B || d >= DIM_LOGITS) return;
    int p = mask_pos[b];
    if (p < 0 || p >= L) p = 0;
    out_logits[b * DIM_LOGITS + d] = all_logits[((int64_t)b * L + p) * DIM_LOGITS + d];
}

extern "C" int mpf_cuda_score_batch(
    MpfCudaEngine *eng, int batch_size, const int32_t *mask_positions, float *masked_logits_out
) {
    if (!eng || !mask_positions || !masked_logits_out || batch_size < 1 || batch_size > eng->max_batch) return -1;
    int rc = mpf_cuda_forward_batch(eng, batch_size, mask_positions, 0, nullptr, nullptr, nullptr);
    if (rc != 0) return rc;
    int L = eng->seq_len;
    float *d_out = eng->d_contact_out; /* reuse contact_out [B, L, L] >= [B, 26] */
    mpf_gather_masked_logits_kernel<<<(unsigned)batch_size, DIM_LOGITS, 0, eng->stream>>>(
        eng->d_logits, eng->d_mask_pos, d_out, batch_size, L
    );
    if (cudaMemcpyAsync(masked_logits_out, d_out, (size_t)batch_size * DIM_LOGITS * sizeof(float),
                        cudaMemcpyDeviceToHost, eng->stream) != cudaSuccess) return -82;
    return cudaStreamSynchronize(eng->stream) == cudaSuccess ? 0 : -83;
}
