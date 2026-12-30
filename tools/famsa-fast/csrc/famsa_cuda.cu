#include "famsa_cuda.h"
#include "famsa_prim_cuda.cuh"
#include <cuda_runtime.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <float.h>
#include <vector>
#include <algorithm>

struct FamsaCudaCtx {
    int gpu_id;
    int cc_major;
    int cc_minor;
    int sm_count;
    // Persistent scratch slab for Stage 2 GPU DP (zero per-wave cudaMalloc)
    void*  dp_slab;
    size_t dp_slab_bytes;
};

static void write_diag(char* dst, size_t cap, const char* msg) {
    if (dst && cap > 0) {
        snprintf(dst, cap, "%s", msg ? msg : "");
    }
}

static const char* prim_rc_reason(int rc) {
    switch (rc) {
        case famsa_prim::kRcUnsupported: return "prim_unsupported_shape";
        case famsa_prim::kRcOom:         return "prim_vram_oom";
        case famsa_prim::kRcInvariant:   return "prim_invariant_violation";
        case famsa_prim::kRcRuntime:     return "prim_cuda_runtime_error";
        default:                         return "prim_error";
    }
}

static void* ensure_dp_slab(FamsaCudaCtx* ctx, size_t need) {
    if (need <= ctx->dp_slab_bytes && ctx->dp_slab) return ctx->dp_slab;
    if (ctx->dp_slab) {
        cudaFree(ctx->dp_slab);
        ctx->dp_slab = nullptr;
        ctx->dp_slab_bytes = 0;
    }
    size_t alloc_sz = (need + (16ULL << 20) - 1ULL) & ~((16ULL << 20) - 1ULL);
    if (cudaMalloc(&ctx->dp_slab, alloc_sz) != cudaSuccess) {
        return nullptr;
    }
    ctx->dp_slab_bytes = alloc_sz;
    return ctx->dp_slab;
}

// ============================================================================
// PTX 3-instruction LOP3 + hardware carry-chain bit-parallel LCS helpers
// ============================================================================

__device__ __forceinline__ void lcs_step_1(uint32_t& v0, uint32_t u0) {
    uint32_t t0, v2;
    asm("and.b32 %0, %1, %3;\n\t"
        "add.u32 %2, %1, %0;\n\t"
        "lop3.b32 %1, %2, %3, %1, 0xF2;"
        : "=&r"(t0), "+r"(v0), "=&r"(v2)
        : "r"(u0));
}

__device__ __forceinline__ void lcs_step_2(uint32_t& v0, uint32_t& v1, uint32_t u0, uint32_t u1) {
    uint32_t t0, t1, s0, s1;
    asm("and.b32 %0, %4, %6;\n\t"
        "and.b32 %1, %5, %7;\n\t"
        "add.cc.u32 %2, %4, %0;\n\t"
        "addc.u32   %3, %5, %1;\n\t"
        "lop3.b32 %4, %2, %6, %4, 0xF2;\n\t"
        "lop3.b32 %5, %3, %7, %5, 0xF2;"
        : "=&r"(t0), "=&r"(t1), "=&r"(s0), "=&r"(s1), "+r"(v0), "+r"(v1)
        : "r"(u0), "r"(u1));
}

__device__ __forceinline__ void lcs_step_3(
    uint32_t& v0, uint32_t& v1, uint32_t& v2,
    uint32_t u0, uint32_t u1, uint32_t u2)
{
    uint32_t t0, t1, t2, s0, s1, s2;
    asm("and.b32 %0, %6, %9;\n\t"
        "and.b32 %1, %7, %10;\n\t"
        "and.b32 %2, %8, %11;\n\t"
        "add.cc.u32  %3, %6, %0;\n\t"
        "addc.cc.u32 %4, %7, %1;\n\t"
        "addc.u32    %5, %8, %2;\n\t"
        "lop3.b32 %6, %3, %9,  %6, 0xF2;\n\t"
        "lop3.b32 %7, %4, %10, %7, 0xF2;\n\t"
        "lop3.b32 %8, %5, %11, %8, 0xF2;"
        : "=&r"(t0), "=&r"(t1), "=&r"(t2),
          "=&r"(s0), "=&r"(s1), "=&r"(s2),
          "+r"(v0), "+r"(v1), "+r"(v2)
        : "r"(u0), "r"(u1), "r"(u2));
}

__device__ __forceinline__ void lcs_step_4_first(
    uint32_t& v0, uint32_t& v1, uint32_t& v2, uint32_t& v3,
    uint32_t u0, uint32_t u1, uint32_t u2, uint32_t u3,
    uint32_t& carry)
{
    uint32_t t0, t1, t2, t3, s0, s1, s2, s3;
    asm("and.b32 %0, %8,  %13;\n\t"
        "and.b32 %1, %9,  %14;\n\t"
        "and.b32 %2, %10, %15;\n\t"
        "and.b32 %3, %11, %16;\n\t"
        "add.cc.u32  %4, %8,  %0;\n\t"
        "addc.cc.u32 %5, %9,  %1;\n\t"
        "addc.cc.u32 %6, %10, %2;\n\t"
        "addc.cc.u32 %7, %11, %3;\n\t"
        "addc.u32    %12, 0, 0;\n\t"
        "lop3.b32 %8,  %4, %13, %8,  0xF2;\n\t"
        "lop3.b32 %9,  %5, %14, %9,  0xF2;\n\t"
        "lop3.b32 %10, %6, %15, %10, 0xF2;\n\t"
        "lop3.b32 %11, %7, %16, %11, 0xF2;"
        : "=&r"(t0), "=&r"(t1), "=&r"(t2), "=&r"(t3),
          "=&r"(s0), "=&r"(s1), "=&r"(s2), "=&r"(s3),
          "+r"(v0), "+r"(v1), "+r"(v2), "+r"(v3),
          "=r"(carry)
        : "r"(u0), "r"(u1), "r"(u2), "r"(u3));
}

__device__ __forceinline__ void lcs_step_4_carry(
    uint32_t& v0, uint32_t& v1, uint32_t& v2, uint32_t& v3,
    uint32_t u0, uint32_t u1, uint32_t u2, uint32_t u3,
    uint32_t& carry)
{
    uint32_t t0, t1, t2, t3, s0, s1, s2, s3, dummy;
    asm("and.b32 %0, %8,  %14;\n\t"
        "and.b32 %1, %9,  %15;\n\t"
        "and.b32 %2, %10, %16;\n\t"
        "and.b32 %3, %11, %17;\n\t"
        "add.cc.u32  %12, %13, 0xFFFFFFFF;\n\t"
        "addc.cc.u32 %4, %8,  %0;\n\t"
        "addc.cc.u32 %5, %9,  %1;\n\t"
        "addc.cc.u32 %6, %10, %2;\n\t"
        "addc.cc.u32 %7, %11, %3;\n\t"
        "addc.u32    %13, 0, 0;\n\t"
        "lop3.b32 %8,  %4, %14, %8,  0xF2;\n\t"
        "lop3.b32 %9,  %5, %15, %9,  0xF2;\n\t"
        "lop3.b32 %10, %6, %16, %10, 0xF2;\n\t"
        "lop3.b32 %11, %7, %17, %11, 0xF2;"
        : "=&r"(t0), "=&r"(t1), "=&r"(t2), "=&r"(t3),
          "=&r"(s0), "=&r"(s1), "=&r"(s2), "=&r"(s3),
          "+r"(v0), "+r"(v1), "+r"(v2), "+r"(v3),
          "=&r"(dummy), "+r"(carry)
        : "r"(u0), "r"(u1), "r"(u2), "r"(u3));
}

__device__ __forceinline__ void lcs_step_1_carry(uint32_t& v0, uint32_t u0, uint32_t& carry) {
    uint32_t t0, s0, dummy;
    asm("and.b32 %0, %2, %5;\n\t"
        "add.cc.u32  %3, %4, 0xFFFFFFFF;\n\t"
        "addc.cc.u32 %1, %2, %0;\n\t"
        "addc.u32    %4, 0, 0;\n\t"
        "lop3.b32 %2, %1, %5, %2, 0xF2;"
        : "=&r"(t0), "=&r"(s0), "+r"(v0), "=&r"(dummy), "+r"(carry)
        : "r"(u0));
}

template <int W>
__device__ __forceinline__ void lcs_apply_char_fixed(uint32_t V[W], const uint32_t* __restrict__ u_row) {
    if constexpr (W == 1) {
        lcs_step_1(V[0], u_row[0]);
    } else if constexpr (W == 2) {
        lcs_step_2(V[0], V[1], u_row[0], u_row[1]);
    } else if constexpr (W == 3) {
        lcs_step_3(V[0], V[1], V[2], u_row[0], u_row[1], u_row[2]);
    } else {
        uint32_t carry = 0;
        lcs_step_4_first(V[0], V[1], V[2], V[3], u_row[0], u_row[1], u_row[2], u_row[3], carry);
        #pragma unroll
        for (int w = 4; w + 4 <= W; w += 4) {
            lcs_step_4_carry(V[w], V[w+1], V[w+2], V[w+3],
                             u_row[w], u_row[w+1], u_row[w+2], u_row[w+3], carry);
        }
        #pragma unroll
        for (int w = (W & ~3); w < W; ++w) {
            lcs_step_1_carry(V[w], u_row[w], carry);
        }
    }
}

template <int W>
__device__ __forceinline__ uint32_t lcs_eval_fixed(
    const uint32_t* __restrict__ s_U,
    uint32_t target_j,
    uint32_t target_len,
    const uint32_t* __restrict__ packed_T,
    uint32_t N_pad)
{
    uint32_t V[W];
    #pragma unroll
    for (int w = 0; w < W; ++w) V[w] = 0xFFFFFFFFu;

    uint32_t n_packs = (target_len + 3u) >> 2;
    for (uint32_t p = 0; p < n_packs; ++p) {
        uint32_t pack = packed_T[(size_t)p * N_pad + target_j];
        lcs_apply_char_fixed<W>(V, s_U + (pack & 0xFFu) * W);
        lcs_apply_char_fixed<W>(V, s_U + ((pack >> 8) & 0xFFu) * W);
        lcs_apply_char_fixed<W>(V, s_U + ((pack >> 16) & 0xFFu) * W);
        lcs_apply_char_fixed<W>(V, s_U + (pack >> 24) * W);
    }

    uint32_t lcs = 0;
    #pragma unroll
    for (int w = 0; w < W; ++w) lcs += __popc(~V[w]);
    return lcs;
}

// 4-query register-tiled LCS for small W (W <= 4): shares ONE coalesced packed_T load across 4 queries!
template <int W>
__device__ __forceinline__ void lcs_eval_fixed_q4(
    const uint32_t* __restrict__ s_U0,
    const uint32_t* __restrict__ s_U1,
    const uint32_t* __restrict__ s_U2,
    const uint32_t* __restrict__ s_U3,
    uint32_t target_j,
    uint32_t target_len,
    const uint32_t* __restrict__ packed_T,
    uint32_t N_pad,
    uint32_t out4[4])
{
    uint32_t V0[W], V1[W], V2[W], V3[W];
    #pragma unroll
    for (int w = 0; w < W; ++w) {
        V0[w] = 0xFFFFFFFFu; V1[w] = 0xFFFFFFFFu;
        V2[w] = 0xFFFFFFFFu; V3[w] = 0xFFFFFFFFu;
    }

    uint32_t n_packs = (target_len + 3u) >> 2;
    for (uint32_t p = 0; p < n_packs; ++p) {
        uint32_t pack = packed_T[(size_t)p * N_pad + target_j];
        uint32_t c0 = pack & 0xFFu;
        uint32_t c1 = (pack >> 8) & 0xFFu;
        uint32_t c2 = (pack >> 16) & 0xFFu;
        uint32_t c3 = pack >> 24;

        lcs_apply_char_fixed<W>(V0, s_U0 + c0 * W);
        lcs_apply_char_fixed<W>(V1, s_U1 + c0 * W);
        lcs_apply_char_fixed<W>(V2, s_U2 + c0 * W);
        lcs_apply_char_fixed<W>(V3, s_U3 + c0 * W);

        lcs_apply_char_fixed<W>(V0, s_U0 + c1 * W);
        lcs_apply_char_fixed<W>(V1, s_U1 + c1 * W);
        lcs_apply_char_fixed<W>(V2, s_U2 + c1 * W);
        lcs_apply_char_fixed<W>(V3, s_U3 + c1 * W);

        lcs_apply_char_fixed<W>(V0, s_U0 + c2 * W);
        lcs_apply_char_fixed<W>(V1, s_U1 + c2 * W);
        lcs_apply_char_fixed<W>(V2, s_U2 + c2 * W);
        lcs_apply_char_fixed<W>(V3, s_U3 + c2 * W);

        lcs_apply_char_fixed<W>(V0, s_U0 + c3 * W);
        lcs_apply_char_fixed<W>(V1, s_U1 + c3 * W);
        lcs_apply_char_fixed<W>(V2, s_U2 + c3 * W);
        lcs_apply_char_fixed<W>(V3, s_U3 + c3 * W);
    }

    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    #pragma unroll
    for (int w = 0; w < W; ++w) {
        a0 += __popc(~V0[w]); a1 += __popc(~V1[w]);
        a2 += __popc(~V2[w]); a3 += __popc(~V3[w]);
    }
    out4[0] = a0; out4[1] = a1; out4[2] = a2; out4[3] = a3;
}

__device__ uint32_t lcs_eval_dynamic(
    const uint32_t* __restrict__ U_query,
    uint32_t W,
    uint32_t target_j,
    uint32_t target_len,
    const uint32_t* __restrict__ packed_T,
    uint32_t N_pad,
    uint32_t* V_buf)
{
    for (uint32_t w = 0; w < W; ++w) V_buf[w] = 0xFFFFFFFFu;
    uint32_t n_packs = (target_len + 3u) >> 2;
    for (uint32_t p = 0; p < n_packs; ++p) {
        uint32_t pack = packed_T[(size_t)p * N_pad + target_j];
        for (int b = 0; b < 4; ++b) {
            uint32_t c = (pack >> (b * 8)) & 0xFFu;
            if (c >= 20u) continue;
            const uint32_t* u_row = U_query + (size_t)c * W;
            uint32_t carry = 0;
            for (uint32_t w = 0; w < W; ++w) {
                lcs_step_1_carry(V_buf[w], u_row[w], carry);
            }
        }
    }
    uint32_t lcs = 0;
    for (uint32_t w = 0; w < W; ++w) lcs += __popc(~V_buf[w]);
    return lcs;
}

// ============================================================================
// LUT-accelerated exact distance helpers (ZERO libdevice pow() calls!)
// ============================================================================

__device__ __forceinline__ double calc_dist_lut_f64(
    uint32_t lcs, uint32_t len1, uint32_t len2, int dist_mode,
    const double* __restrict__ pow075_f64)
{
    if (lcs == 0u) return nextafter(DBL_MAX, 0.0);
    uint32_t indel = len1 + len2 - 2u * lcs;
    if (dist_mode == FAMSA_DIST_INDEL075_DIV_LCS) {
        return pow075_f64[indel] / (double)lcs;
    } else {
        return (double)indel / (double)lcs;
    }
}

__device__ __forceinline__ float calc_dist_lut_f32_fast(
    uint32_t lcs, uint32_t len1, uint32_t len2, int dist_mode,
    const float* __restrict__ pow075_f32,
    const float* __restrict__ inv_lcs_f32)
{
    if (lcs == 0u) return FLT_MAX;
    uint32_t indel = len1 + len2 - 2u * lcs;
    if (dist_mode == FAMSA_DIST_INDEL075_DIV_LCS) {
        return pow075_f32[indel] * inv_lcs_f32[lcs];
    } else {
        return (float)indel * inv_lcs_f32[lcs];
    }
}

__device__ __forceinline__ double min_possible_dist_lut_f64(
    uint32_t len1, uint32_t len2, int dist_mode,
    const double* __restrict__ pow075_f64)
{
    uint32_t min_l = (len1 < len2) ? len1 : len2;
    uint32_t max_l = (len1 > len2) ? len1 : len2;
    if (min_l == 0u) return nextafter(DBL_MAX, 0.0);
    uint32_t diff = max_l - min_l;
    if (dist_mode == FAMSA_DIST_INDEL075_DIV_LCS) {
        return pow075_f64[diff] / (double)min_l;
    } else {
        return (double)diff / (double)min_l;
    }
}

__host__ __device__ __forceinline__ uint64_t pack_pair_key(uint32_t u, uint32_t v) {
    uint32_t a = (u < v) ? u : v;
    uint32_t b = (u < v) ? v : u;
    // Larger canonical IDs win distance ties, matching the Rust tree builder.
    return ~(((uint64_t)a << 32) | (uint64_t)b);
}

// ============================================================================
// Turbo Boruvka MST Kernels:
// 1. Q_TILE=4 register-tiled kernel for W <= 4 (4x less packed_T memory traffic!)
// 2. LUT-accelerated single-query kernel for W = 5..32 (zero pow() calls + FP32 pre-filter!)
// ============================================================================

template <int W>
__global__ void kernel_boruvka_q4(
    const uint32_t* __restrict__ active_queries,
    uint32_t n_active,
    uint32_t n_seqs,
    uint32_t N_pad,
    const uint32_t* __restrict__ packed_T,
    const uint32_t* __restrict__ lens,
    const uint32_t* __restrict__ comp,
    int dist_mode,
    const double* __restrict__ pow075_f64,
    const float*  __restrict__ pow075_f32,
    const float*  __restrict__ inv_lcs_f32,
    double* __restrict__ out_best_dist,
    uint32_t* __restrict__ out_best_v)
{
    uint32_t base_q = blockIdx.x * 4u;
    if (base_q >= n_active) return;

    uint32_t q_cnt = (base_q + 4u <= n_active) ? 4u : (n_active - base_q);
    uint32_t qis[4], qlens[4], qcomps[4];
    for (int k = 0; k < 4; ++k) {
        uint32_t idx = (k < (int)q_cnt) ? (base_q + k) : (n_active - 1u);
        qis[k] = active_queries[idx];
        qlens[k] = lens[qis[k]];
        qcomps[k] = comp[qis[k]];
    }

    __shared__ uint32_t s_U[4 * 25 * W];
    for (uint32_t idx = threadIdx.x; idx < 4u * 25u * W; idx += blockDim.x) {
        s_U[idx] = 0u;
    }
    __syncthreads();

    for (int k = 0; k < 4; ++k) {
        uint32_t qi = qis[k];
        uint32_t ql = qlens[k];
        uint32_t qp = (ql + 3u) >> 2;
        uint32_t* U_k = s_U + k * 25 * W;
        for (uint32_t p = threadIdx.x; p < qp; p += blockDim.x) {
            uint32_t pack = packed_T[(size_t)p * N_pad + qi];
            for (int b = 0; b < 4; ++b) {
                uint32_t pos = p * 4u + (uint32_t)b;
                if (pos < ql) {
                    uint32_t c = (pack >> (b * 8)) & 0xFFu;
                    if (c < 20u) atomicOr(&U_k[c * W + (pos >> 5)], 1u << (pos & 31u));
                }
            }
        }
    }
    __syncthreads();

    double   best_d[4]   = {DBL_MAX, DBL_MAX, DBL_MAX, DBL_MAX};
    float    best_df[4]  = {FLT_MAX, FLT_MAX, FLT_MAX, FLT_MAX};
    uint32_t best_j[4]   = {0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu};
    uint64_t best_key[4] = {~0ULL, ~0ULL, ~0ULL, ~0ULL};

    __shared__ uint64_t s_prune[4];
    if (threadIdx.x < 4) s_prune[threadIdx.x] = __double_as_longlong(DBL_MAX);
    __syncthreads();

    const uint32_t* U0 = s_U + 0 * 25 * W;
    const uint32_t* U1 = s_U + 1 * 25 * W;
    const uint32_t* U2 = s_U + 2 * 25 * W;
    const uint32_t* U3 = s_U + 3 * 25 * W;

    // Outward scan from qis[0] (sorted descending by length, so all 4 queries have very close lengths!)
    uint32_t q_anchor = qis[0];
    uint32_t q_max_len = qlens[0];
    uint32_t q_min_len = qlens[3];

    // Forward: j >= q_anchor
    uint32_t prev_t_len = 0xFFFFFFFFu;
    for (uint32_t step = threadIdx.x; ; step += blockDim.x) {
        uint32_t j = q_anchor + step;
        if (j >= n_seqs) break;
        uint32_t t_len = lens[j];
        if (t_len != prev_t_len) {
            prev_t_len = t_len;
            if (t_len < q_min_len) {
                double max_b = __longlong_as_double(s_prune[0]);
                for (int k = 1; k < 4; ++k) {
                    double bk = __longlong_as_double(s_prune[k]);
                    if (bk > max_b) max_b = bk;
                }
                if (min_possible_dist_lut_f64(q_min_len, t_len, dist_mode, pow075_f64) > max_b) break;
            }
        }
        uint32_t tc = comp[j];
        if (tc == qcomps[0] && tc == qcomps[1] && tc == qcomps[2] && tc == qcomps[3]) continue;

        uint32_t lcs4[4];
        lcs_eval_fixed_q4<W>(U0, U1, U2, U3, j, t_len, packed_T, N_pad, lcs4);

        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            if (tc == qcomps[k]) continue;
            float df = calc_dist_lut_f32_fast(lcs4[k], qlens[k], t_len, dist_mode, pow075_f32, inv_lcs_f32);
            if (df <= best_df[k] * 1.00001f) {
                double d = calc_dist_lut_f64(lcs4[k], qlens[k], t_len, dist_mode, pow075_f64);
                uint64_t key = pack_pair_key(qis[k], j);
                if (d < best_d[k] || (d == best_d[k] && key < best_key[k])) {
                    best_d[k] = d; best_df[k] = (float)d; best_j[k] = j; best_key[k] = key;
                    uint64_t db = __double_as_longlong(d);
                    if (db < s_prune[k]) atomicMin((unsigned long long*)&s_prune[k], (unsigned long long)db);
                }
            }
        }
    }

    // Backward: j < q_anchor
    prev_t_len = 0xFFFFFFFFu;
    for (uint32_t step = threadIdx.x + 1u; step <= q_anchor; step += blockDim.x) {
        uint32_t j = q_anchor - step;
        uint32_t t_len = lens[j];
        if (t_len != prev_t_len) {
            prev_t_len = t_len;
            if (t_len > q_max_len) {
                double max_b = __longlong_as_double(s_prune[0]);
                for (int k = 1; k < 4; ++k) {
                    double bk = __longlong_as_double(s_prune[k]);
                    if (bk > max_b) max_b = bk;
                }
                if (min_possible_dist_lut_f64(q_max_len, t_len, dist_mode, pow075_f64) > max_b) break;
            }
        }
        uint32_t tc = comp[j];
        if (tc == qcomps[0] && tc == qcomps[1] && tc == qcomps[2] && tc == qcomps[3]) continue;

        uint32_t lcs4[4];
        lcs_eval_fixed_q4<W>(U0, U1, U2, U3, j, t_len, packed_T, N_pad, lcs4);

        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            if (tc == qcomps[k]) continue;
            float df = calc_dist_lut_f32_fast(lcs4[k], qlens[k], t_len, dist_mode, pow075_f32, inv_lcs_f32);
            if (df <= best_df[k] * 1.00001f) {
                double d = calc_dist_lut_f64(lcs4[k], qlens[k], t_len, dist_mode, pow075_f64);
                uint64_t key = pack_pair_key(qis[k], j);
                if (d < best_d[k] || (d == best_d[k] && key < best_key[k])) {
                    best_d[k] = d; best_df[k] = (float)d; best_j[k] = j; best_key[k] = key;
                    uint64_t db = __double_as_longlong(d);
                    if (db < s_prune[k]) atomicMin((unsigned long long*)&s_prune[k], (unsigned long long)db);
                }
            }
        }
    }

    // Block reduction for each of the 4 queries
    __shared__ double   s_d[128];
    __shared__ uint32_t s_j[128];
    __shared__ uint64_t s_k[128];

    for (uint32_t k = 0; k < q_cnt; ++k) {
        s_d[threadIdx.x] = best_d[k];
        s_j[threadIdx.x] = best_j[k];
        s_k[threadIdx.x] = best_key[k];
        __syncthreads();
        for (uint32_t s = 64; s > 0; s >>= 1) {
            if (threadIdx.x < s) {
                double d2 = s_d[threadIdx.x + s];
                uint64_t k2 = s_k[threadIdx.x + s];
                if (d2 < s_d[threadIdx.x] || (d2 == s_d[threadIdx.x] && k2 < s_k[threadIdx.x])) {
                    s_d[threadIdx.x] = d2;
                    s_j[threadIdx.x] = s_j[threadIdx.x + s];
                    s_k[threadIdx.x] = k2;
                }
            }
            __syncthreads();
        }
        if (threadIdx.x == 0) {
            out_best_dist[base_q + k] = s_d[0];
            out_best_v[base_q + k]    = s_j[0];
        }
        __syncthreads();
    }
}

template <int W>
__global__ __launch_bounds__(128, 4) void kernel_boruvka_fixed(
    const uint32_t* __restrict__ active_queries,
    uint32_t n_active,
    uint32_t n_seqs,
    uint32_t N_pad,
    const uint32_t* __restrict__ packed_T,
    const uint32_t* __restrict__ lens,
    const uint32_t* __restrict__ comp,
    int dist_mode,
    const double* __restrict__ pow075_f64,
    const float*  __restrict__ pow075_f32,
    const float*  __restrict__ inv_lcs_f32,
    double* __restrict__ out_best_dist,
    uint32_t* __restrict__ out_best_v)
{
    uint32_t q_idx = blockIdx.x;
    if (q_idx >= n_active) return;

    uint32_t qi = active_queries[q_idx];
    uint32_t q_len = lens[qi];
    uint32_t q_comp = comp[qi];

    __shared__ uint32_t s_U[25 * W];
    for (uint32_t idx = threadIdx.x; idx < 25 * W; idx += blockDim.x) s_U[idx] = 0u;
    __syncthreads();

    uint32_t q_packs = (q_len + 3u) >> 2;
    for (uint32_t p = threadIdx.x; p < q_packs; p += blockDim.x) {
        uint32_t pack = packed_T[(size_t)p * N_pad + qi];
        for (int b = 0; b < 4; ++b) {
            uint32_t pos = p * 4u + (uint32_t)b;
            if (pos < q_len) {
                uint32_t c = (pack >> (b * 8)) & 0xFFu;
                if (c < 20u) atomicOr(&s_U[c * W + (pos >> 5)], 1u << (pos & 31u));
            }
        }
    }
    __syncthreads();

    double   best_d = DBL_MAX;
    float    best_df = FLT_MAX;
    uint32_t best_j = 0xFFFFFFFFu;
    uint64_t best_key = ~0ULL;

    __shared__ uint64_t s_prune_bits;
    if (threadIdx.x == 0) s_prune_bits = __double_as_longlong(DBL_MAX);
    __syncthreads();

    uint32_t prev_t_len = 0xFFFFFFFFu;
    for (uint32_t step = threadIdx.x + 1u; ; step += blockDim.x) {
        uint32_t j = qi + step;
        if (j >= n_seqs) break;
        uint32_t t_len = lens[j];
        if (t_len != prev_t_len) {
            prev_t_len = t_len;
            if (min_possible_dist_lut_f64(q_len, t_len, dist_mode, pow075_f64) > __longlong_as_double(s_prune_bits)) break;
        }
        if (comp[j] == q_comp) continue;
        uint32_t lcs = lcs_eval_fixed<W>(s_U, j, t_len, packed_T, N_pad);
        float df = calc_dist_lut_f32_fast(lcs, q_len, t_len, dist_mode, pow075_f32, inv_lcs_f32);
        if (df <= best_df * 1.00001f) {
            double d = calc_dist_lut_f64(lcs, q_len, t_len, dist_mode, pow075_f64);
            uint64_t k = pack_pair_key(qi, j);
            if (d < best_d || (d == best_d && k < best_key)) {
                best_d = d; best_df = (float)d; best_j = j; best_key = k;
                uint64_t db = __double_as_longlong(d);
                if (db < s_prune_bits) atomicMin((unsigned long long*)&s_prune_bits, (unsigned long long)db);
            }
        }
    }

    prev_t_len = 0xFFFFFFFFu;
    for (uint32_t step = threadIdx.x + 1u; step <= qi; step += blockDim.x) {
        uint32_t j = qi - step;
        uint32_t t_len = lens[j];
        if (t_len != prev_t_len) {
            prev_t_len = t_len;
            if (min_possible_dist_lut_f64(q_len, t_len, dist_mode, pow075_f64) > __longlong_as_double(s_prune_bits)) break;
        }
        if (comp[j] == q_comp) continue;
        uint32_t lcs = lcs_eval_fixed<W>(s_U, j, t_len, packed_T, N_pad);
        float df = calc_dist_lut_f32_fast(lcs, q_len, t_len, dist_mode, pow075_f32, inv_lcs_f32);
        if (df <= best_df * 1.00001f) {
            double d = calc_dist_lut_f64(lcs, q_len, t_len, dist_mode, pow075_f64);
            uint64_t k = pack_pair_key(qi, j);
            if (d < best_d || (d == best_d && k < best_key)) {
                best_d = d; best_df = (float)d; best_j = j; best_key = k;
                uint64_t db = __double_as_longlong(d);
                if (db < s_prune_bits) atomicMin((unsigned long long*)&s_prune_bits, (unsigned long long)db);
            }
        }
    }

    __shared__ double   s_d[128];
    __shared__ uint32_t s_j[128];
    __shared__ uint64_t s_k[128];
    s_d[threadIdx.x] = best_d;
    s_j[threadIdx.x] = best_j;
    s_k[threadIdx.x] = best_key;
    __syncthreads();

    for (uint32_t s = 64; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            double d2 = s_d[threadIdx.x + s];
            uint64_t k2 = s_k[threadIdx.x + s];
            if (d2 < s_d[threadIdx.x] || (d2 == s_d[threadIdx.x] && k2 < s_k[threadIdx.x])) {
                s_d[threadIdx.x] = d2;
                s_j[threadIdx.x] = s_j[threadIdx.x + s];
                s_k[threadIdx.x] = k2;
            }
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        out_best_dist[q_idx] = s_d[0];
        out_best_v[q_idx]    = s_j[0];
    }
}

__global__ void kernel_boruvka_dynamic(
    const uint32_t* __restrict__ active_queries,
    uint32_t n_active,
    uint32_t n_seqs,
    uint32_t N_pad,
    uint32_t W_max,
    const uint32_t* __restrict__ packed_T,
    const uint32_t* __restrict__ lens,
    const uint32_t* __restrict__ comp,
    int dist_mode,
    const double* __restrict__ pow075_f64,
    uint32_t* __restrict__ g_U_scratch,
    uint32_t* __restrict__ g_V_scratch,
    double* __restrict__ out_best_dist,
    uint32_t* __restrict__ out_best_v)
{
    uint32_t q_idx = blockIdx.x;
    if (q_idx >= n_active) return;
    uint32_t qi = active_queries[q_idx];
    uint32_t q_len = lens[qi];
    uint32_t q_comp = comp[qi];
    uint32_t W = (q_len + 31u) >> 5;
    if (W == 0) W = 1;

    uint32_t* U_q = g_U_scratch + (size_t)blockIdx.x * 25u * W_max;
    uint32_t* V_t = g_V_scratch + ((size_t)blockIdx.x * blockDim.x + threadIdx.x) * W_max;

    for (uint32_t idx = threadIdx.x; idx < 25u * W; idx += blockDim.x) U_q[idx] = 0u;
    __syncthreads();

    uint32_t q_packs = (q_len + 3u) >> 2;
    for (uint32_t p = threadIdx.x; p < q_packs; p += blockDim.x) {
        uint32_t pack = packed_T[(size_t)p * N_pad + qi];
        for (int b = 0; b < 4; ++b) {
            uint32_t pos = p * 4u + (uint32_t)b;
            if (pos < q_len) {
                uint32_t c = (pack >> (b * 8)) & 0xFFu;
                if (c < 20u) atomicOr(&U_q[(size_t)c * W + (pos >> 5)], 1u << (pos & 31u));
            }
        }
    }
    __syncthreads();

    double best_d = DBL_MAX;
    uint32_t best_j = 0xFFFFFFFFu;
    uint64_t best_key = ~0ULL;

    __shared__ uint64_t s_prune_bits;
    if (threadIdx.x == 0) s_prune_bits = __double_as_longlong(DBL_MAX);
    __syncthreads();

    for (uint32_t step = threadIdx.x + 1u; ; step += blockDim.x) {
        uint32_t j = qi + step;
        if (j >= n_seqs) break;
        uint32_t t_len = lens[j];
        if (min_possible_dist_lut_f64(q_len, t_len, dist_mode, pow075_f64) > __longlong_as_double(s_prune_bits)) break;
        if (comp[j] == q_comp) continue;
        uint32_t lcs = lcs_eval_dynamic(U_q, W, j, t_len, packed_T, N_pad, V_t);
        double d = calc_dist_lut_f64(lcs, q_len, t_len, dist_mode, pow075_f64);
        uint64_t k = pack_pair_key(qi, j);
        if (d < best_d || (d == best_d && k < best_key)) {
            best_d = d; best_j = j; best_key = k;
            uint64_t db = __double_as_longlong(d);
            if (db < s_prune_bits) atomicMin((unsigned long long*)&s_prune_bits, (unsigned long long)db);
        }
    }
    for (uint32_t step = threadIdx.x + 1u; step <= qi; step += blockDim.x) {
        uint32_t j = qi - step;
        uint32_t t_len = lens[j];
        if (min_possible_dist_lut_f64(q_len, t_len, dist_mode, pow075_f64) > __longlong_as_double(s_prune_bits)) break;
        if (comp[j] == q_comp) continue;
        uint32_t lcs = lcs_eval_dynamic(U_q, W, j, t_len, packed_T, N_pad, V_t);
        double d = calc_dist_lut_f64(lcs, q_len, t_len, dist_mode, pow075_f64);
        uint64_t k = pack_pair_key(qi, j);
        if (d < best_d || (d == best_d && k < best_key)) {
            best_d = d; best_j = j; best_key = k;
            uint64_t db = __double_as_longlong(d);
            if (db < s_prune_bits) atomicMin((unsigned long long*)&s_prune_bits, (unsigned long long)db);
        }
    }

    __shared__ double   s_d[128];
    __shared__ uint32_t s_j[128];
    __shared__ uint64_t s_k[128];
    s_d[threadIdx.x] = best_d; s_j[threadIdx.x] = best_j; s_k[threadIdx.x] = best_key;
    __syncthreads();
    for (uint32_t s = 64; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            double d2 = s_d[threadIdx.x + s];
            uint64_t k2 = s_k[threadIdx.x + s];
            if (d2 < s_d[threadIdx.x] || (d2 == s_d[threadIdx.x] && k2 < s_k[threadIdx.x])) {
                s_d[threadIdx.x] = d2; s_j[threadIdx.x] = s_j[threadIdx.x + s]; s_k[threadIdx.x] = k2;
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        out_best_dist[q_idx] = s_d[0];
        out_best_v[q_idx]    = s_j[0];
    }
}

// ============================================================================
// Distance Matrix & Batched Query LCS Kernels (LUT-accelerated)
// ============================================================================

template <int W>
__global__ void kernel_dist_matrix_fixed(
    uint32_t n_seqs,
    uint32_t N_pad,
    const uint32_t* __restrict__ packed_T,
    const uint32_t* __restrict__ lens,
    int dist_mode,
    int square,
    const double* __restrict__ pow075_f64,
    float* __restrict__ out_mat)
{
    uint32_t i = blockIdx.x;
    if (i >= n_seqs) return;
    uint32_t q_len = lens[i];

    __shared__ uint32_t s_U[25 * W];
    for (uint32_t idx = threadIdx.x; idx < 25 * W; idx += blockDim.x) s_U[idx] = 0u;
    __syncthreads();

    uint32_t q_packs = (q_len + 3u) >> 2;
    for (uint32_t p = threadIdx.x; p < q_packs; p += blockDim.x) {
        uint32_t pack = packed_T[(size_t)p * N_pad + i];
        for (int b = 0; b < 4; ++b) {
            uint32_t pos = p * 4u + (uint32_t)b;
            if (pos < q_len) {
                uint32_t c = (pack >> (b * 8)) & 0xFFu;
                if (c < 20u) atomicOr(&s_U[c * W + (pos >> 5)], 1u << (pos & 31u));
            }
        }
    }
    __syncthreads();

    uint32_t j_limit = square ? n_seqs : i;
    for (uint32_t j = threadIdx.x; j < j_limit; j += blockDim.x) {
        uint32_t t_len = lens[j];
        uint32_t lcs = lcs_eval_fixed<W>(s_U, j, t_len, packed_T, N_pad);
        float val;
        if (dist_mode == FAMSA_DIST_PID) {
            uint32_t min_l = (q_len < t_len) ? q_len : t_len;
            val = (min_l > 0) ? ((float)lcs / (float)min_l) : 0.0f;
        } else {
            val = (float)calc_dist_lut_f64(lcs, q_len, t_len, dist_mode, pow075_f64);
        }
        if (square) {
            out_mat[(size_t)i * n_seqs + j] = val;
        } else {
            out_mat[((size_t)i * (i - 1u)) / 2u + j] = val;
        }
    }
}

template <int W>
__global__ void kernel_lcs_queries_fixed(
    const uint32_t* __restrict__ query_ids,
    uint32_t n_queries,
    uint32_t n_seqs,
    uint32_t N_pad,
    const uint32_t* __restrict__ packed_T,
    const uint32_t* __restrict__ lens,
    uint32_t* __restrict__ out_lcs)
{
    uint32_t q_idx = blockIdx.x;
    if (q_idx >= n_queries) return;
    uint32_t qi = query_ids[q_idx];
    uint32_t q_len = lens[qi];

    __shared__ uint32_t s_U[25 * W];
    for (uint32_t idx = threadIdx.x; idx < 25 * W; idx += blockDim.x) s_U[idx] = 0u;
    __syncthreads();

    uint32_t q_packs = (q_len + 3u) >> 2;
    for (uint32_t p = threadIdx.x; p < q_packs; p += blockDim.x) {
        uint32_t pack = packed_T[(size_t)p * N_pad + qi];
        for (int b = 0; b < 4; ++b) {
            uint32_t pos = p * 4u + (uint32_t)b;
            if (pos < q_len) {
                uint32_t c = (pack >> (b * 8)) & 0xFFu;
                if (c < 20u) atomicOr(&s_U[c * W + (pos >> 5)], 1u << (pos & 31u));
            }
        }
    }
    __syncthreads();

    for (uint32_t j = threadIdx.x; j < n_seqs; j += blockDim.x) {
        out_lcs[(size_t)q_idx * n_seqs + j] = lcs_eval_fixed<W>(s_U, j, lens[j], packed_T, N_pad);
    }
}

// ============================================================================
// Stage 2 GPU Wave-Batched & Wide-Profile Anti-Diagonal Affine-Gap DP Kernel
// ============================================================================

static constexpr int64_t DP_SCORE_INF = (1LL << 62);
static constexpr int DP_GAP_OPEN      = 25;
static constexpr int DP_GAP_EXT       = 26;
static constexpr int DP_GAP_TERM_EXT  = 27;
static constexpr int DP_GAP_TERM_OPEN = 28;
static constexpr int DP_NO_AA         = 24;
static constexpr int DP_NO_AA_GAPS    = 30;
static constexpr uint8_t DP_DIR_D     = 0;
static constexpr uint8_t DP_DIR_H     = 1;
static constexpr uint8_t DP_DIR_V     = 2;

struct GpuDpState {
    int64_t d;
    int64_t h;
    int64_t v;
};

__global__ void kernel_align_wave_antidiag(
    uint32_t n_tasks,
    const FamsaDpTaskDesc* __restrict__ tasks,
    const int32_t* __restrict__ c1_all,
    const int64_t* __restrict__ s1_all,
    const int32_t* __restrict__ c2_all,
    const int64_t* __restrict__ s2_all,
    const uint64_t* __restrict__ dp_mat_offs,
    const uint64_t* __restrict__ aux_offs,
    uint8_t* __restrict__ dp_mat_pool,
    int64_t* __restrict__ aux_pool,
    int64_t gap_open,
    int64_t gap_ext,
    int64_t gap_term_open,
    int64_t gap_term_ext,
    uint8_t* __restrict__ out_paths,
    uint32_t* __restrict__ out_path_lens,
    int64_t* __restrict__ out_scores)
{
    uint32_t tid = blockIdx.x;
    if (tid >= n_tasks) return;

    const FamsaDpTaskDesc td = tasks[tid];
    const uint32_t w1 = td.w1;
    const uint32_t w2 = td.w2;
    const int64_t card1 = (int64_t)td.card1;
    const int64_t card2 = (int64_t)td.card2;

    const int32_t* c1 = c1_all + td.c1_off * 32ULL;
    const int64_t* s1 = s1_all + td.s1_off * 32ULL;
    const int32_t* c2 = c2_all + td.c2_off * 32ULL;
    const int64_t* s2 = s2_all + td.s2_off * 32ULL;

    const uint32_t stride = w2 + 1u;
    uint8_t* dp_mat = dp_mat_pool + dp_mat_offs[tid];

    // Layout inside aux_pool[aux_offs[tid]..]:
    // - 3 rolling diagonals of GpuDpState (3 * 3 * (w1 + 1) int64_t)
    // - row0_h[w2 + 1] (int64_t)
    // - col0_v[w1 + 1] (int64_t)
    // - p1_meta[(w1 + 1) * 9]: so, se, sto, ste, ce, cte, n_chg1, n_tchg1, n_nongaps1
    // - p2_meta[(w2 + 1) * 7]: so, se, sto, ste, ce, cte, gaps_p2_change
    int64_t* aux = aux_pool + aux_offs[tid];
    GpuDpState* diag0 = (GpuDpState*)aux;
    GpuDpState* diag1 = diag0 + (w1 + 1u);
    GpuDpState* diag2 = diag1 + (w1 + 1u);
    int64_t* row0_h = (int64_t*)(diag2 + (w1 + 1u));
    int64_t* col0_v = row0_h + (w2 + 1u);
    int64_t* p1_meta = col0_v + (w1 + 1u);
    int64_t* p2_meta = p1_meta + (size_t)(w1 + 1u) * 9u;

    // 1. Precompute p1_meta (parallel across i = 1..w1)
    for (uint32_t i = threadIdx.x + 1u; i <= w1; i += blockDim.x) {
        const int32_t* ci = c1 + (size_t)i * 32u;
        int64_t so, se, sto, ste, ce, cte;
        if (i >= w1) {
            int64_t cnt = (int64_t)(ci[DP_GAP_TERM_OPEN] + ci[DP_GAP_TERM_EXT]);
            so = 0; se = 0; sto = card1 - cnt; ste = cnt;
            ce = 0; cte = card1;
        } else {
            int64_t next_to = (int64_t)c1[(size_t)(i + 1u) * 32u + DP_GAP_TERM_OPEN];
            sto = next_to;
            ste = (int64_t)(ci[DP_GAP_TERM_OPEN] + ci[DP_GAP_TERM_EXT]);
            se  = (int64_t)(ci[DP_GAP_OPEN] + ci[DP_GAP_EXT]);
            so  = card1 - se - sto - ste;
            cte = next_to + ste;
            ce  = card1 - cte;
        }
        int64_t n_ng = 0;
        for (int k = 0; k < DP_NO_AA; ++k) n_ng += (int64_t)ci[k];
        int64_t* m = p1_meta + (size_t)i * 9u;
        m[0] = so; m[1] = se; m[2] = sto; m[3] = ste;
        m[4] = ce; m[5] = cte;
        m[6] = (int64_t)ci[DP_GAP_OPEN];
        m[7] = (int64_t)ci[DP_GAP_TERM_OPEN];
        m[8] = n_ng;
    }

    // 2. Precompute p2_meta (parallel across j = 1..w2)
    for (uint32_t j = threadIdx.x + 1u; j <= w2; j += blockDim.x) {
        const int32_t* cj = c2 + (size_t)j * 32u;
        int64_t so, se, sto, ste, ce, cte;
        if (j >= w2) {
            int64_t cnt = (int64_t)(cj[DP_GAP_TERM_OPEN] + cj[DP_GAP_TERM_EXT]);
            so = 0; se = 0; sto = card2 - cnt; ste = cnt;
            ce = 0; cte = card2;
        } else {
            int64_t next_to = (int64_t)c2[(size_t)(j + 1u) * 32u + DP_GAP_TERM_OPEN];
            sto = next_to;
            ste = (int64_t)(cj[DP_GAP_TERM_OPEN] + cj[DP_GAP_TERM_EXT]);
            se  = (int64_t)(cj[DP_GAP_OPEN] + cj[DP_GAP_EXT]);
            so  = card2 - se - sto - ste;
            cte = next_to + ste;
            ce  = card2 - cte;
        }
        int64_t n_chg  = (int64_t)cj[DP_GAP_OPEN];
        int64_t n_tchg = (int64_t)cj[DP_GAP_TERM_OPEN];
        int64_t* m = p2_meta + (size_t)j * 7u;
        m[0] = so; m[1] = se; m[2] = sto; m[3] = ste;
        m[4] = ce; m[5] = cte;
        m[6] = n_chg * (gap_ext - gap_open) + n_tchg * (gap_term_ext - gap_term_open);
    }

    // 3. Boundary row0_h & col0_v (thread 0, tiny O(w1+w2) prefix sum)
    if (threadIdx.x == 0) {
        dp_mat[0] = 0;
        row0_h[0] = -DP_SCORE_INF;
        if (w2 >= 1u) {
            row0_h[1] = s2[1u * 32u + DP_GAP_TERM_OPEN] * card1;
            dp_mat[1] = DP_DIR_H | (DP_DIR_H << 2) | (DP_DIR_H << 4);
        }
        for (uint32_t j = 2u; j <= w2; ++j) {
            row0_h[j] = row0_h[j - 1u] + s2[(size_t)j * 32u + DP_GAP_TERM_EXT] * card1;
            dp_mat[j] = DP_DIR_H | (DP_DIR_H << 2) | (DP_DIR_H << 4);
        }
        if (w2 >= 1u) row0_h[w2] = -DP_SCORE_INF;

        col0_v[0] = -DP_SCORE_INF;
        for (uint32_t i = 1u; i <= w1; ++i) {
            dp_mat[(size_t)i * stride] = DP_DIR_V | (DP_DIR_V << 2) | (DP_DIR_V << 4);
            if (i < w1) {
                int64_t prev0 = (i == 1u) ? 0LL : col0_v[i - 1u];
                int64_t g = (i == 1u) ? s1[(size_t)i * 32u + DP_GAP_TERM_OPEN]
                                      : s1[(size_t)i * 32u + DP_GAP_TERM_EXT];
                col0_v[i] = prev0 + g * card2;
            } else {
                col0_v[i] = -DP_SCORE_INF;
            }
        }
    }
    __syncthreads();

    // 4. Anti-diagonal DP sweep: d = i + j from 2 to w1 + w2
    // Rolling pointers: d_m2 holds diagonal d-2, d_m1 holds diagonal d-1, d_cur holds diagonal d
    GpuDpState* d_m2  = diag0;
    GpuDpState* d_m1  = diag1;
    GpuDpState* d_cur = diag2;

    if (threadIdx.x == 0) {
        // Initialize d=0 at index i=0
        d_m2[0] = {0LL, -DP_SCORE_INF, -DP_SCORE_INF};
        // Initialize d=1: (i=0,j=1) and (i=1,j=0)
        d_m1[0] = {-DP_SCORE_INF, (w2 >= 1u) ? row0_h[1] : -DP_SCORE_INF, -DP_SCORE_INF};
        if (w1 >= 1u) {
            d_m1[1] = {-DP_SCORE_INF, -DP_SCORE_INF, col0_v[1]};
        }
    }
    __syncthreads();

    for (uint32_t d = 2u; d <= w1 + w2; ++d) {
        if (threadIdx.x == 0) {
            if (d <= w2) d_cur[0] = {-DP_SCORE_INF, row0_h[d], -DP_SCORE_INF};
            if (d <= w1) d_cur[d] = {-DP_SCORE_INF, -DP_SCORE_INF, col0_v[d]};
        }
        __syncthreads();

        uint32_t i_min = (d > w2) ? (d - w2) : 1u;
        uint32_t i_max = (d - 1u < w1) ? (d - 1u) : w1;

        for (uint32_t i = i_min + threadIdx.x; i <= i_max; i += blockDim.x) {
            uint32_t j = d - i;
            const int32_t* ci = c1 + (size_t)i * 32u;
            const int64_t* s1i = s1 + (size_t)i * 32u;
            const int64_t* s2j = s2 + (size_t)j * 32u;
            const int64_t* m1 = p1_meta + (size_t)i * 9u;
            const int64_t* m2 = p2_meta + (size_t)j * 7u;

            // Dot product t = sum_{k=0..29} ci[k] * s2j[k]
            int64_t t = 0;
            #pragma unroll 6
            for (int k = 0; k < DP_NO_AA_GAPS; ++k) {
                int32_t cnt = ci[k];
                if (cnt) t += (int64_t)cnt * s2j[k];
            }

            // D state from (i-1, j-1) = d_m2[i-1]
            GpuDpState pv = d_m2[i - 1u];
            int64_t td = pv.d + t;
            int64_t n_chg1 = m1[6], n_tchg1 = m1[7];
            int64_t th = pv.h + t;
            if (n_chg1 | n_tchg1) {
                th += n_chg1 * (s2j[DP_GAP_EXT] - s2j[DP_GAP_OPEN])
                    + n_tchg1 * (s2j[DP_GAP_TERM_EXT] - s2j[DP_GAP_TERM_OPEN]);
            }
            int64_t tv = pv.v + t + m2[6] * m1[8];

            int64_t best_d; uint8_t dir_d;
            if (td > th && td > tv) { best_d = td; dir_d = DP_DIR_D; }
            else if (th > tv)       { best_d = th; dir_d = DP_DIR_H; }
            else                    { best_d = tv; dir_d = DP_DIR_V; }

            // H state from (i, j-1) = d_m1[i]
            GpuDpState left = d_m1[i];
            int64_t gap_corr_h = s2j[DP_GAP_OPEN] * m1[0]
                               + s2j[DP_GAP_EXT] * m1[1]
                               + s2j[DP_GAP_TERM_OPEN] * m1[2]
                               + s2j[DP_GAP_TERM_EXT] * m1[3];
            int64_t hd = left.d + gap_corr_h;
            int64_t hh = left.h + s2j[DP_GAP_EXT] * m1[4] + s2j[DP_GAP_TERM_EXT] * m1[5];
            int64_t best_h; uint8_t dir_h;
            if (i > 1u && j > 1u) {
                int64_t hv = left.v + gap_corr_h;
                if (hd > hh && hd > hv) { best_h = hd; dir_h = DP_DIR_D; }
                else if (hv > hh)       { best_h = hv; dir_h = DP_DIR_V; }
                else                    { best_h = hh; dir_h = DP_DIR_H; }
            } else {
                if (hd > hh) { best_h = hd; dir_h = DP_DIR_D; }
                else         { best_h = hh; dir_h = DP_DIR_H; }
            }

            // V state from (i-1, j) = d_m1[i-1]
            GpuDpState up = d_m1[i - 1u];
            int64_t gap_corr_v = s1i[DP_GAP_OPEN] * m2[0]
                               + s1i[DP_GAP_EXT] * m2[1]
                               + s1i[DP_GAP_TERM_OPEN] * m2[2]
                               + s1i[DP_GAP_TERM_EXT] * m2[3];
            int64_t vd = up.d + gap_corr_v;
            int64_t vv = up.v + s1i[DP_GAP_EXT] * m2[4] + s1i[DP_GAP_TERM_EXT] * m2[5];
            int64_t best_v; uint8_t dir_v;
            if (i > 1u && j > 1u) {
                int64_t vh = up.h + gap_corr_v;
                if (vd > vh && vd > vv) { best_v = vd; dir_v = DP_DIR_D; }
                else if (vh > vv)       { best_v = vh; dir_v = DP_DIR_H; }
                else                    { best_v = vv; dir_v = DP_DIR_V; }
            } else {
                if (vd > vv) { best_v = vd; dir_v = DP_DIR_D; }
                else         { best_v = vv; dir_v = DP_DIR_V; }
            }

            d_cur[i] = {best_d, best_h, best_v};
            dp_mat[(size_t)i * stride + j] = dir_d | (dir_h << 2) | (dir_v << 4);
        }
        __syncthreads();

        // Rotate rolling diagonal pointers
        GpuDpState* tmp = d_m2;
        d_m2 = d_m1;
        d_m1 = d_cur;
        d_cur = tmp;
    }

    // 5. Device-side traceback on thread 0 -> writes forward path directly to out_paths
    if (threadIdx.x == 0) {
        GpuDpState last = d_m1[w1]; // diagonal w1 + w2 is now in d_m1
        uint8_t dir;
        int64_t best_score;
        if (last.d >= last.h && last.d >= last.v) { dir = DP_DIR_D; best_score = last.d; }
        else if (last.h > last.v)                 { dir = DP_DIR_H; best_score = last.h; }
        else                                      { dir = DP_DIR_V; best_score = last.v; }

        uint8_t* dst = out_paths + td.path_off;
        uint32_t plen = 0;
        uint32_t ii = w1, jj = w2;
        while (ii > 0u || jj > 0u) {
            dst[plen++] = dir;
            uint8_t cell = dp_mat[(size_t)ii * stride + jj];
            if (dir == DP_DIR_D)      { dir = cell & 0x03u;        --ii; --jj; }
            else if (dir == DP_DIR_H) { dir = (cell >> 2) & 0x03u; --jj; }
            else                      { dir = (cell >> 4) & 0x03u; --ii; }
        }
        // Reverse in place to forward order
        for (uint32_t l = 0, r = plen - 1u; l < r; ++l, --r) {
            uint8_t tmp = dst[l]; dst[l] = dst[r]; dst[r] = tmp;
        }
        out_path_lens[tid] = plen;
        out_scores[tid]    = best_score;
    }
}

// ============================================================================
// Host helpers
// ============================================================================

static void pack_transposed_host(
    uint32_t n_seqs,
    const uint8_t* seqs_flat,
    const uint64_t* offsets,
    const uint32_t* lens,
    uint32_t& out_N_pad,
    uint32_t& out_P,
    uint32_t& out_max_len,
    std::vector<uint32_t>& out_packed)
{
    uint32_t max_len = 0;
    for (uint32_t i = 0; i < n_seqs; ++i) {
        if (lens[i] > max_len) max_len = lens[i];
    }
    uint32_t N_pad = (n_seqs + 31u) & ~31u;
    uint32_t P = (max_len + 3u) >> 2;
    if (P == 0) P = 1;
    out_N_pad = N_pad;
    out_P = P;
    out_max_len = max_len;
    out_packed.assign((size_t)P * N_pad, 0x16161616u);

    for (uint32_t i = 0; i < n_seqs; ++i) {
        const uint8_t* s = seqs_flat + offsets[i];
        uint32_t L = lens[i];
        uint32_t full_p = L >> 2;
        for (uint32_t p = 0; p < full_p; ++p) {
            uint32_t w = (uint32_t)s[p*4+0]
                       | ((uint32_t)s[p*4+1] << 8)
                       | ((uint32_t)s[p*4+2] << 16)
                       | ((uint32_t)s[p*4+3] << 24);
            out_packed[(size_t)p * N_pad + i] = w;
        }
        uint32_t rem = L & 3u;
        if (rem > 0) {
            uint32_t w = 0x16161616u;
            uint32_t base = full_p * 4u;
            if (rem >= 1) w = (w & ~0x000000FFu) | (uint32_t)s[base + 0];
            if (rem >= 2) w = (w & ~0x0000FF00u) | ((uint32_t)s[base + 1] << 8);
            if (rem >= 3) w = (w & ~0x00FF0000u) | ((uint32_t)s[base + 2] << 16);
            out_packed[(size_t)full_p * N_pad + i] = w;
        }
    }
}

static void build_luts_host(
    uint32_t max_len,
    std::vector<double>& pow075_f64,
    std::vector<float>&  pow075_f32,
    std::vector<float>&  inv_lcs_f32)
{
    uint32_t indel_n = 2u * max_len + 2u;
    pow075_f64.resize(indel_n);
    pow075_f32.resize(indel_n);
    for (uint32_t k = 0; k < indel_n; ++k) {
        double v = pow((double)k, 0.75);
        pow075_f64[k] = v;
        pow075_f32[k] = (float)v;
    }
    inv_lcs_f32.resize(max_len + 2u);
    inv_lcs_f32[0] = FLT_MAX;
    for (uint32_t k = 1u; k <= max_len + 1u; ++k) {
        inv_lcs_f32[k] = 1.0f / (float)k;
    }
}

#define DISPATCH_BORUVKA_Q4(W_VAL) \
    kernel_boruvka_q4<W_VAL><<<(n_active + 3u) / 4u, 128>>>( \
        d_active, n_active, n_seqs, N_pad, d_packed, d_lens, d_comp, dist_mode, \
        d_pow075_f64, d_pow075_f32, d_inv_lcs_f32, d_best_dist, d_best_v)

#define DISPATCH_BORUVKA(W_VAL) \
    kernel_boruvka_fixed<W_VAL><<<n_active, 128>>>( \
        d_active, n_active, n_seqs, N_pad, d_packed, d_lens, d_comp, dist_mode, \
        d_pow075_f64, d_pow075_f32, d_inv_lcs_f32, d_best_dist, d_best_v)

static int launch_boruvka_round(
    uint32_t W,
    uint32_t n_active,
    uint32_t n_seqs,
    uint32_t N_pad,
    const uint32_t* d_active,
    const uint32_t* d_packed,
    const uint32_t* d_lens,
    const uint32_t* d_comp,
    int dist_mode,
    const double* d_pow075_f64,
    const float*  d_pow075_f32,
    const float*  d_inv_lcs_f32,
    double* d_best_dist,
    uint32_t* d_best_v)
{
    // Use 4-query register-tiled kernel when W <= 4 and enough active queries to saturate SMs
    if (W <= 4 && n_active >= 256u) {
        switch (W) {
            case 1: DISPATCH_BORUVKA_Q4(1); break;
            case 2: DISPATCH_BORUVKA_Q4(2); break;
            case 3: DISPATCH_BORUVKA_Q4(3); break;
            case 4: DISPATCH_BORUVKA_Q4(4); break;
        }
        return (cudaGetLastError() == cudaSuccess) ? 0 : -3;
    }

    switch (W) {
        case  1: DISPATCH_BORUVKA( 1); break;
        case  2: DISPATCH_BORUVKA( 2); break;
        case  3: DISPATCH_BORUVKA( 3); break;
        case  4: DISPATCH_BORUVKA( 4); break;
        case  5: DISPATCH_BORUVKA( 5); break;
        case  6: DISPATCH_BORUVKA( 6); break;
        case  7: DISPATCH_BORUVKA( 7); break;
        case  8: DISPATCH_BORUVKA( 8); break;
        case  9: DISPATCH_BORUVKA( 9); break;
        case 10: DISPATCH_BORUVKA(10); break;
        case 11: DISPATCH_BORUVKA(11); break;
        case 12: DISPATCH_BORUVKA(12); break;
        case 13: DISPATCH_BORUVKA(13); break;
        case 14: DISPATCH_BORUVKA(14); break;
        case 15: DISPATCH_BORUVKA(15); break;
        case 16: DISPATCH_BORUVKA(16); break;
        case 17: DISPATCH_BORUVKA(17); break;
        case 18: DISPATCH_BORUVKA(18); break;
        case 19: case 20: DISPATCH_BORUVKA(20); break;
        case 21: case 22: case 23: case 24: DISPATCH_BORUVKA(24); break;
        case 25: case 26: case 27: case 28: DISPATCH_BORUVKA(28); break;
        case 29: case 30: case 31: case 32: DISPATCH_BORUVKA(32); break;
        default: {
            uint32_t chunk = 256u;
            uint32_t* d_U_scr = nullptr;
            uint32_t* d_V_scr = nullptr;
            if (cudaMalloc(&d_U_scr, (size_t)chunk * 25u * W * sizeof(uint32_t)) != cudaSuccess) return -2;
            if (cudaMalloc(&d_V_scr, (size_t)chunk * 128u * W * sizeof(uint32_t)) != cudaSuccess) {
                cudaFree(d_U_scr); return -2;
            }
            for (uint32_t off = 0; off < n_active; off += chunk) {
                uint32_t cnt = (off + chunk <= n_active) ? chunk : (n_active - off);
                kernel_boruvka_dynamic<<<cnt, 128>>>(
                    d_active + off, cnt, n_seqs, N_pad, W, d_packed, d_lens, d_comp, dist_mode,
                    d_pow075_f64, d_U_scr, d_V_scr, d_best_dist + off, d_best_v + off);
            }
            cudaFree(d_U_scr);
            cudaFree(d_V_scr);
            break;
        }
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -3;
}

struct DSU {
    std::vector<uint32_t> parent;
    std::vector<uint32_t> sz;
    DSU(uint32_t n) : parent(n), sz(n, 1) {
        for (uint32_t i = 0; i < n; ++i) parent[i] = i;
    }
    uint32_t find(uint32_t x) {
        while (parent[x] != x) {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        return x;
    }
    bool unite(uint32_t a, uint32_t b) {
        a = find(a); b = find(b);
        if (a == b) return false;
        if (sz[a] < sz[b]) std::swap(a, b);
        parent[b] = a;
        sz[a] += sz[b];
        return true;
    }
};

// ============================================================================
// Public C ABI
// ============================================================================

extern "C" FamsaCudaCtx* famsa_cuda_init(
    int gpu_id,
    char* name_buf,
    size_t name_buf_len,
    int* out_cc_major,
    int* out_cc_minor)
{
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) return nullptr;
    if (gpu_id < 0 || gpu_id >= count) return nullptr;
    if (cudaSetDevice(gpu_id) != cudaSuccess) return nullptr;

    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, gpu_id) != cudaSuccess) return nullptr;

    void* probe = nullptr;
    if (cudaMalloc(&probe, 64) != cudaSuccess) return nullptr;
    cudaFree(probe);

    if (name_buf && name_buf_len > 0) snprintf(name_buf, name_buf_len, "%s", prop.name);
    if (out_cc_major) *out_cc_major = prop.major;
    if (out_cc_minor) *out_cc_minor = prop.minor;

    FamsaCudaCtx* ctx = new FamsaCudaCtx();
    ctx->gpu_id = gpu_id;
    ctx->cc_major = prop.major;
    ctx->cc_minor = prop.minor;
    ctx->sm_count = prop.multiProcessorCount;
    ctx->dp_slab = nullptr;
    ctx->dp_slab_bytes = 0;
    return ctx;
}

extern "C" void famsa_cuda_destroy(FamsaCudaCtx* ctx) {
    if (!ctx) return;
    if (ctx->dp_slab) cudaFree(ctx->dp_slab);
    delete ctx;
}

extern "C" int famsa_cuda_mst_ex(
    FamsaCudaCtx* ctx,
    uint32_t n_seqs,
    const uint8_t* seqs_flat,
    const uint64_t* offsets,
    const uint32_t* lens,
    int dist_mode,
    uint32_t* out_u,
    uint32_t* out_v,
    double* out_dist,
    char* out_backend,
    size_t out_backend_cap,
    char* out_reason,
    size_t out_reason_cap)
{
    write_diag(out_backend, out_backend_cap, "none");
    write_diag(out_reason, out_reason_cap, "");
    if (!ctx || n_seqs < 2) return -1;
    if (cudaSetDevice(ctx->gpu_id) != cudaSuccess) {
        write_diag(out_reason, out_reason_cap, "cuda_set_device_failed");
        return -1;
    }

    // Parse FAMSA_CUDA_MST: unset/empty/"auto" (try Prim, fall back to Boruvka only on
    // unsupported shape or VRAM pressure), "prim" (fail closed), or "boruvka" (fail closed).
    const char* mst_env = std::getenv("FAMSA_CUDA_MST");
    int mode = 0; // 0 = auto, 1 = forced prim, 2 = forced boruvka
    if (mst_env && mst_env[0] != '\0') {
        if (std::strcmp(mst_env, "auto") == 0) {
            mode = 0;
        } else if (std::strcmp(mst_env, "prim") == 0) {
            mode = 1;
        } else if (std::strcmp(mst_env, "boruvka") == 0) {
            mode = 2;
        } else {
            write_diag(out_reason, out_reason_cap, "invalid_FAMSA_CUDA_MST");
            return -23;
        }
    }

    const char* boruvka_reason = (mode == 2) ? "forced_boruvka" : "";
    if (mode != 2) {
        int prc = famsa_prim::run_prim_mst(
            ctx->gpu_id, n_seqs, seqs_flat, offsets, lens, dist_mode, out_u, out_v, out_dist);
        if (prc == famsa_prim::kRcOk) {
            write_diag(out_backend, out_backend_cap, "cuda_prim");
            write_diag(out_reason, out_reason_cap, "");
            return 0;
        }
        const char* preason = prim_rc_reason(prc);
        if (mode == 1) {
            // Forced Prim: fail closed, never silently switch to Boruvka.
            write_diag(out_reason, out_reason_cap, preason);
            return prc;
        }
        if (prc == famsa_prim::kRcInvariant) {
            // Invariant violation in Prim kernel: fail closed, never mask with fallback.
            write_diag(out_reason, out_reason_cap, preason);
            return prc;
        }
        boruvka_reason = preason;
    }

    uint32_t N_pad = 0, P = 0, max_len = 0;
    std::vector<uint32_t> h_packed;
    pack_transposed_host(n_seqs, seqs_flat, offsets, lens, N_pad, P, max_len, h_packed);
    uint32_t W = (max_len + 31u) >> 5;
    if (W == 0) W = 1;

    std::vector<double> h_pow075_f64;
    std::vector<float>  h_pow075_f32;
    std::vector<float>  h_inv_lcs_f32;
    build_luts_host(max_len, h_pow075_f64, h_pow075_f32, h_inv_lcs_f32);

    uint32_t* d_packed = nullptr;
    uint32_t* d_lens   = nullptr;
    uint32_t* d_comp   = nullptr;
    uint32_t* d_active = nullptr;
    double*   d_best_d = nullptr;
    uint32_t* d_best_v = nullptr;
    double*   d_pow64  = nullptr;
    float*    d_pow32  = nullptr;
    float*    d_inv32  = nullptr;

    auto cleanup = [&]() {
        if (d_packed) cudaFree(d_packed);
        if (d_lens)   cudaFree(d_lens);
        if (d_comp)   cudaFree(d_comp);
        if (d_active) cudaFree(d_active);
        if (d_best_d) cudaFree(d_best_d);
        if (d_best_v) cudaFree(d_best_v);
        if (d_pow64)  cudaFree(d_pow64);
        if (d_pow32)  cudaFree(d_pow32);
        if (d_inv32)  cudaFree(d_inv32);
    };

    if (cudaMalloc(&d_packed, h_packed.size() * sizeof(uint32_t)) != cudaSuccess ||
        cudaMalloc(&d_lens,   n_seqs * sizeof(uint32_t)) != cudaSuccess ||
        cudaMalloc(&d_comp,   n_seqs * sizeof(uint32_t)) != cudaSuccess ||
        cudaMalloc(&d_active, n_seqs * sizeof(uint32_t)) != cudaSuccess ||
        cudaMalloc(&d_best_d, n_seqs * sizeof(double))   != cudaSuccess ||
        cudaMalloc(&d_best_v, n_seqs * sizeof(uint32_t)) != cudaSuccess ||
        cudaMalloc(&d_pow64,  h_pow075_f64.size() * sizeof(double)) != cudaSuccess ||
        cudaMalloc(&d_pow32,  h_pow075_f32.size() * sizeof(float))  != cudaSuccess ||
        cudaMalloc(&d_inv32,  h_inv_lcs_f32.size() * sizeof(float)) != cudaSuccess) {
        cleanup();
        return -2;
    }

    if (cudaMemcpy(d_packed, h_packed.data(), h_packed.size() * sizeof(uint32_t), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_lens,   lens, n_seqs * sizeof(uint32_t), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_pow64,  h_pow075_f64.data(), h_pow075_f64.size() * sizeof(double), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_pow32,  h_pow075_f32.data(), h_pow075_f32.size() * sizeof(float),  cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_inv32,  h_inv_lcs_f32.data(), h_inv_lcs_f32.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
        cleanup();
        return -3;
    }

    DSU dsu(n_seqs);
    std::vector<uint32_t> h_comp(n_seqs);
    std::vector<uint32_t> h_active;
    h_active.reserve(n_seqs);
    std::vector<double>   h_best_d(n_seqs);
    std::vector<uint32_t> h_best_v(n_seqs);

    struct CompEdge { double d; uint32_t u; uint32_t v; uint64_t key; };
    std::vector<CompEdge> comp_best(n_seqs);

    uint32_t n_edges = 0;
    uint32_t round = 0;

    while (n_edges < n_seqs - 1u) {
        uint32_t largest_comp = 0xFFFFFFFFu;
        uint32_t largest_sz = 0;
        for (uint32_t i = 0; i < n_seqs; ++i) {
            uint32_t r = dsu.find(i);
            h_comp[i] = r;
            if (dsu.sz[r] > largest_sz) { largest_sz = dsu.sz[r]; largest_comp = r; }
        }

        h_active.clear();
        for (uint32_t i = 0; i < n_seqs; ++i) {
            if (round == 0 || h_comp[i] != largest_comp) h_active.push_back(i);
        }
        uint32_t n_active = (uint32_t)h_active.size();
        if (n_active == 0) break;

        if (cudaMemcpy(d_comp,   h_comp.data(),   n_seqs   * sizeof(uint32_t), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(d_active, h_active.data(), n_active * sizeof(uint32_t), cudaMemcpyHostToDevice) != cudaSuccess) {
            cleanup(); return -3;
        }

        // Group contiguous sorted active_queries by actual per-query word count W_q
        // so short queries (e.g. 99% of LRR 50k with W_q=1) don't pay max_len's W=15!
        auto bucket_w = [](uint32_t len) -> uint32_t {
            uint32_t wq = (len + 31u) >> 5;
            if (wq <= 1u) return 1u;
            if (wq <= 4u) return wq;
            if (wq <= 8u) return 8u;
            if (wq <= 12u) return 12u;
            if (wq <= 16u) return 16u;
            if (wq <= 18u) return wq;
            if (wq <= 20u) return 20u;
            if (wq <= 24u) return 24u;
            if (wq <= 28u) return 28u;
            if (wq <= 32u) return 32u;
            return wq;
        };

        uint32_t b_start = 0;
        while (b_start < n_active) {
            uint32_t bw = bucket_w(lens[h_active[b_start]]);
            uint32_t b_end = b_start + 1u;
            while (b_end < n_active && bucket_w(lens[h_active[b_end]]) == bw) {
                ++b_end;
            }
            uint32_t b_cnt = b_end - b_start;
            int rc = launch_boruvka_round(
                bw, b_cnt, n_seqs, N_pad, d_active + b_start, d_packed, d_lens, d_comp, dist_mode,
                d_pow64, d_pow32, d_inv32, d_best_d + b_start, d_best_v + b_start);
            if (rc != 0) {
                cleanup(); return -4;
            }
            b_start = b_end;
        }
        if (cudaDeviceSynchronize() != cudaSuccess) {
            cleanup(); return -4;
        }

        if (cudaMemcpy(h_best_d.data(), d_best_d, n_active * sizeof(double),   cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpy(h_best_v.data(), d_best_v, n_active * sizeof(uint32_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
            cleanup(); return -5;
        }

        for (uint32_t idx = 0; idx < n_active; ++idx) {
            uint32_t c = h_comp[h_active[idx]];
            comp_best[c] = {DBL_MAX, 0xFFFFFFFFu, 0xFFFFFFFFu, ~0ULL};
        }
        for (uint32_t idx = 0; idx < n_active; ++idx) {
            uint32_t u = h_active[idx];
            uint32_t v = h_best_v[idx];
            if (v == 0xFFFFFFFFu) continue;
            double d = h_best_d[idx];
            uint32_t c = h_comp[u];
            uint32_t a = (u < v) ? u : v;
            uint32_t b = (u < v) ? v : u;
            uint64_t key = pack_pair_key(a, b);
            if (d < comp_best[c].d || (d == comp_best[c].d && key < comp_best[c].key)) {
                comp_best[c] = {d, a, b, key};
            }
        }

        uint32_t added = 0;
        for (uint32_t idx = 0; idx < n_active; ++idx) {
            uint32_t c = h_comp[h_active[idx]];
            if (comp_best[c].u == 0xFFFFFFFFu) continue;
            uint32_t u = comp_best[c].u, v = comp_best[c].v;
            double d = comp_best[c].d;
            comp_best[c].u = 0xFFFFFFFFu;
            if (dsu.unite(u, v)) {
                out_u[n_edges] = u; out_v[n_edges] = v; out_dist[n_edges] = d;
                ++n_edges; ++added;
            }
        }
        if (added == 0) {
            cleanup();
            write_diag(out_reason, out_reason_cap, "boruvka_no_progress");
            return -6;
        }
        ++round;
    }

    cleanup();
    write_diag(out_backend, out_backend_cap, "cuda_boruvka");
    write_diag(out_reason, out_reason_cap, boruvka_reason);
    return 0;
}

extern "C" int famsa_cuda_boruvka_mst(
    FamsaCudaCtx* ctx,
    uint32_t n_seqs,
    const uint8_t* seqs_flat,
    const uint64_t* offsets,
    const uint32_t* lens,
    int dist_mode,
    uint32_t* out_u,
    uint32_t* out_v,
    double* out_dist)
{
    return famsa_cuda_mst_ex(
        ctx, n_seqs, seqs_flat, offsets, lens, dist_mode, out_u, out_v, out_dist,
        nullptr, 0, nullptr, 0);
}

#define DISPATCH_DISTMAT(W_VAL) \
    kernel_dist_matrix_fixed<W_VAL><<<n_seqs, 128>>>( \
        n_seqs, N_pad, d_packed, d_lens, dist_mode, square, d_pow64, d_out)

extern "C" int famsa_cuda_dist_matrix_f32(
    FamsaCudaCtx* ctx,
    uint32_t n_seqs,
    const uint8_t* seqs_flat,
    const uint64_t* offsets,
    const uint32_t* lens,
    int dist_mode,
    int square,
    float* out_matrix)
{
    if (!ctx || n_seqs == 0) return -1;
    if (cudaSetDevice(ctx->gpu_id) != cudaSuccess) return -1;

    uint32_t N_pad = 0, P = 0, max_len = 0;
    std::vector<uint32_t> h_packed;
    pack_transposed_host(n_seqs, seqs_flat, offsets, lens, N_pad, P, max_len, h_packed);
    uint32_t W = (max_len + 31u) >> 5;
    if (W == 0) W = 1;
    if (W > 32) return -10;

    std::vector<double> h_pow64;
    std::vector<float>  h_pow32, h_inv32;
    build_luts_host(max_len, h_pow64, h_pow32, h_inv32);

    size_t out_elems = square ? ((size_t)n_seqs * n_seqs) : (((size_t)n_seqs * (n_seqs - 1u)) / 2u);
    if (out_elems == 0) return 0;

    uint32_t* d_packed = nullptr;
    uint32_t* d_lens = nullptr;
    double* d_pow64 = nullptr;
    float* d_out = nullptr;
    auto cleanup = [&]() {
        if (d_packed) cudaFree(d_packed);
        if (d_lens)   cudaFree(d_lens);
        if (d_pow64)  cudaFree(d_pow64);
        if (d_out)    cudaFree(d_out);
    };

    if (cudaMalloc(&d_packed, h_packed.size() * sizeof(uint32_t)) != cudaSuccess ||
        cudaMalloc(&d_lens, n_seqs * sizeof(uint32_t)) != cudaSuccess ||
        cudaMalloc(&d_pow64, h_pow64.size() * sizeof(double)) != cudaSuccess ||
        cudaMalloc(&d_out, out_elems * sizeof(float)) != cudaSuccess) {
        cleanup(); return -2;
    }

    if (cudaMemcpy(d_packed, h_packed.data(), h_packed.size() * sizeof(uint32_t), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_lens, lens, n_seqs * sizeof(uint32_t), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_pow64, h_pow64.data(), h_pow64.size() * sizeof(double), cudaMemcpyHostToDevice) != cudaSuccess) {
        cleanup(); return -3;
    }

    switch (W) {
        case  1: DISPATCH_DISTMAT( 1); break; case  2: DISPATCH_DISTMAT( 2); break;
        case  3: DISPATCH_DISTMAT( 3); break; case  4: DISPATCH_DISTMAT( 4); break;
        case  5: DISPATCH_DISTMAT( 5); break; case  6: DISPATCH_DISTMAT( 6); break;
        case  7: DISPATCH_DISTMAT( 7); break; case  8: DISPATCH_DISTMAT( 8); break;
        case  9: DISPATCH_DISTMAT( 9); break; case 10: DISPATCH_DISTMAT(10); break;
        case 11: DISPATCH_DISTMAT(11); break; case 12: DISPATCH_DISTMAT(12); break;
        case 13: DISPATCH_DISTMAT(13); break; case 14: DISPATCH_DISTMAT(14); break;
        case 15: DISPATCH_DISTMAT(15); break; case 16: DISPATCH_DISTMAT(16); break;
        case 17: case 18: case 19: case 20: DISPATCH_DISTMAT(20); break;
        case 21: case 22: case 23: case 24: DISPATCH_DISTMAT(24); break;
        case 25: case 26: case 27: case 28: DISPATCH_DISTMAT(28); break;
        case 29: case 30: case 31: case 32: DISPATCH_DISTMAT(32); break;
        default: cleanup(); return -10;
    }

    if (cudaDeviceSynchronize() != cudaSuccess ||
        cudaMemcpy(out_matrix, d_out, out_elems * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
        cleanup(); return -4;
    }

    cleanup();
    return 0;
}

#define DISPATCH_QUERIES(W_VAL) \
    kernel_lcs_queries_fixed<W_VAL><<<n_queries, 128>>>( \
        d_qids, n_queries, n_seqs, N_pad, d_packed, d_lens, d_out)

extern "C" int famsa_cuda_lcs_queries_vs_all(
    FamsaCudaCtx* ctx,
    uint32_t n_seqs,
    const uint8_t* seqs_flat,
    const uint64_t* offsets,
    const uint32_t* lens,
    const uint32_t* query_ids,
    uint32_t n_queries,
    uint32_t* out_lcs)
{
    if (!ctx || n_seqs == 0 || n_queries == 0) return -1;
    if (cudaSetDevice(ctx->gpu_id) != cudaSuccess) return -1;

    uint32_t N_pad = 0, P = 0, max_len = 0;
    std::vector<uint32_t> h_packed;
    pack_transposed_host(n_seqs, seqs_flat, offsets, lens, N_pad, P, max_len, h_packed);
    uint32_t W = (max_len + 31u) >> 5;
    if (W == 0) W = 1;
    if (W > 32) return -10;

    uint32_t* d_packed = nullptr;
    uint32_t* d_lens   = nullptr;
    uint32_t* d_qids   = nullptr;
    uint32_t* d_out    = nullptr;
    auto cleanup = [&]() {
        if (d_packed) cudaFree(d_packed);
        if (d_lens)   cudaFree(d_lens);
        if (d_qids)   cudaFree(d_qids);
        if (d_out)    cudaFree(d_out);
    };

    if (cudaMalloc(&d_packed, h_packed.size() * sizeof(uint32_t)) != cudaSuccess ||
        cudaMalloc(&d_lens,   n_seqs * sizeof(uint32_t)) != cudaSuccess ||
        cudaMalloc(&d_qids,   n_queries * sizeof(uint32_t)) != cudaSuccess ||
        cudaMalloc(&d_out,    (size_t)n_queries * n_seqs * sizeof(uint32_t)) != cudaSuccess) {
        cleanup(); return -2;
    }

    if (cudaMemcpy(d_packed, h_packed.data(), h_packed.size() * sizeof(uint32_t), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_lens,   lens, n_seqs * sizeof(uint32_t), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_qids,   query_ids, n_queries * sizeof(uint32_t), cudaMemcpyHostToDevice) != cudaSuccess) {
        cleanup(); return -3;
    }

    switch (W) {
        case  1: DISPATCH_QUERIES( 1); break; case  2: DISPATCH_QUERIES( 2); break;
        case  3: DISPATCH_QUERIES( 3); break; case  4: DISPATCH_QUERIES( 4); break;
        case  5: DISPATCH_QUERIES( 5); break; case  6: DISPATCH_QUERIES( 6); break;
        case  7: DISPATCH_QUERIES( 7); break; case  8: DISPATCH_QUERIES( 8); break;
        case  9: DISPATCH_QUERIES( 9); break; case 10: DISPATCH_QUERIES(10); break;
        case 11: DISPATCH_QUERIES(11); break; case 12: DISPATCH_QUERIES(12); break;
        case 13: DISPATCH_QUERIES(13); break; case 14: DISPATCH_QUERIES(14); break;
        case 15: DISPATCH_QUERIES(15); break; case 16: DISPATCH_QUERIES(16); break;
        case 17: case 18: case 19: case 20: DISPATCH_QUERIES(20); break;
        case 21: case 22: case 23: case 24: DISPATCH_QUERIES(24); break;
        case 25: case 26: case 27: case 28: DISPATCH_QUERIES(28); break;
        case 29: case 30: case 31: case 32: DISPATCH_QUERIES(32); break;
        default: cleanup(); return -10;
    }

    if (cudaDeviceSynchronize() != cudaSuccess ||
        cudaMemcpy(out_lcs, d_out, (size_t)n_queries * n_seqs * sizeof(uint32_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
        cleanup(); return -4;
    }

    cleanup();
    return 0;
}

extern "C" int famsa_cuda_align_wave_batch(
    FamsaCudaCtx* ctx,
    uint32_t n_tasks,
    const FamsaDpTaskDesc* tasks,
    const int32_t* c1_buf, uint64_t c1_cols_total,
    const int64_t* s1_buf, uint64_t s1_cols_total,
    const int32_t* c2_buf, uint64_t c2_cols_total,
    const int64_t* s2_buf, uint64_t s2_cols_total,
    int64_t gap_open,
    int64_t gap_ext,
    int64_t gap_term_open,
    int64_t gap_term_ext,
    uint8_t* out_paths,
    uint64_t out_paths_cap,
    uint32_t* out_path_lens,
    int64_t* out_scores)
{
    if (!ctx || n_tasks == 0) return -1;
    if (cudaSetDevice(ctx->gpu_id) != cudaSuccess) return -1;

    std::vector<uint64_t> dp_mat_offs(n_tasks);
    std::vector<uint64_t> aux_offs(n_tasks);
    uint64_t total_dp_bytes = 0;
    uint64_t total_aux_i64  = 0;
    uint32_t max_min_w = 0;

    for (uint32_t k = 0; k < n_tasks; ++k) {
        uint64_t w1 = tasks[k].w1, w2 = tasks[k].w2;
        dp_mat_offs[k] = total_dp_bytes;
        total_dp_bytes += (w1 + 1ULL) * (w2 + 1ULL);
        // Align to 16 bytes
        total_dp_bytes = (total_dp_bytes + 15ULL) & ~15ULL;

        aux_offs[k] = total_aux_i64;
        uint64_t aux_cnt = 9ULL * (w1 + 1ULL) + (w2 + 1ULL) + (w1 + 1ULL)
                         + 9ULL * (w1 + 1ULL) + 7ULL * (w2 + 1ULL);
        total_aux_i64 += (aux_cnt + 7ULL) & ~7ULL;

        uint32_t mw = (w1 < w2) ? (uint32_t)w1 : (uint32_t)w2;
        if (mw > max_min_w) max_min_w = mw;
    }

    auto align16 = [](size_t x) -> size_t { return (x + 15ULL) & ~15ULL; };
    size_t sz_tasks = align16((size_t)n_tasks * sizeof(FamsaDpTaskDesc));
    size_t sz_c1    = align16((size_t)c1_cols_total * 32ULL * sizeof(int32_t));
    size_t sz_s1    = align16((size_t)s1_cols_total * 32ULL * sizeof(int64_t));
    size_t sz_c2    = align16((size_t)c2_cols_total * 32ULL * sizeof(int32_t));
    size_t sz_s2    = align16((size_t)s2_cols_total * 32ULL * sizeof(int64_t));
    size_t sz_dpoff = align16((size_t)n_tasks * sizeof(uint64_t));
    size_t sz_axoff = align16((size_t)n_tasks * sizeof(uint64_t));
    size_t sz_dpmat = align16((size_t)total_dp_bytes);
    size_t sz_aux   = align16((size_t)total_aux_i64 * sizeof(int64_t));
    size_t sz_paths = align16((size_t)out_paths_cap);
    size_t sz_plens = align16((size_t)n_tasks * sizeof(uint32_t));
    size_t sz_score = align16((size_t)n_tasks * sizeof(int64_t));

    size_t total_slab = sz_tasks + sz_c1 + sz_s1 + sz_c2 + sz_s2 + sz_dpoff + sz_axoff
                      + sz_dpmat + sz_aux + sz_paths + sz_plens + sz_score;
    uint8_t* base = (uint8_t*)ensure_dp_slab(ctx, total_slab);
    if (!base) return -2;

    size_t cur = 0;
    auto take = [&](size_t sz) -> void* { void* p = base + cur; cur += sz; return p; };

    FamsaDpTaskDesc* d_tasks  = (FamsaDpTaskDesc*)take(sz_tasks);
    int32_t*         d_c1     = (int32_t*)take(sz_c1);
    int64_t*         d_s1     = (int64_t*)take(sz_s1);
    int32_t*         d_c2     = (int32_t*)take(sz_c2);
    int64_t*         d_s2     = (int64_t*)take(sz_s2);
    uint64_t*        d_dpoffs = (uint64_t*)take(sz_dpoff);
    uint64_t*        d_axoffs = (uint64_t*)take(sz_axoff);
    uint8_t*         d_dpmat  = (uint8_t*)take(sz_dpmat);
    int64_t*         d_aux    = (int64_t*)take(sz_aux);
    uint8_t*         d_paths  = (uint8_t*)take(sz_paths);
    uint32_t*        d_plens  = (uint32_t*)take(sz_plens);
    int64_t*         d_scores = (int64_t*)take(sz_score);

    if (cudaMemcpy(d_tasks,  tasks, (size_t)n_tasks * sizeof(FamsaDpTaskDesc), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_c1,     c1_buf, (size_t)c1_cols_total * 32ULL * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_s1,     s1_buf, (size_t)s1_cols_total * 32ULL * sizeof(int64_t), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_c2,     c2_buf, (size_t)c2_cols_total * 32ULL * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_s2,     s2_buf, (size_t)s2_cols_total * 32ULL * sizeof(int64_t), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_dpoffs, dp_mat_offs.data(), (size_t)n_tasks * sizeof(uint64_t), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_axoffs, aux_offs.data(), (size_t)n_tasks * sizeof(uint64_t), cudaMemcpyHostToDevice) != cudaSuccess) {
        return -3;
    }

    uint32_t threads = (max_min_w >= 512u && n_tasks <= 8u) ? 512u
                     : (max_min_w >= 256u) ? 256u
                     : 128u;

    kernel_align_wave_antidiag<<<n_tasks, threads>>>(
        n_tasks, d_tasks, d_c1, d_s1, d_c2, d_s2, d_dpoffs, d_axoffs, d_dpmat, d_aux,
        gap_open, gap_ext, gap_term_open, gap_term_ext, d_paths, d_plens, d_scores);

    if (cudaGetLastError() != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess) {
        return -4;
    }

    if (cudaMemcpy(out_paths, d_paths, (size_t)out_paths_cap, cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(out_path_lens, d_plens, (size_t)n_tasks * sizeof(uint32_t), cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(out_scores, d_scores, (size_t)n_tasks * sizeof(int64_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
        return -5;
    }
    return 0;
}
