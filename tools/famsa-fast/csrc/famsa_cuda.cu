#include "famsa_cuda.h"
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
};

// ============================================================================
// PTX 3-instruction LOP3 + hardware carry-chain bit-parallel LCS helpers
// ============================================================================

// Single-word step (W == 1)
__device__ __forceinline__ void lcs_step_1(uint32_t& v0, uint32_t u0) {
    uint32_t t0, v2;
    asm("and.b32 %0, %1, %3;\n\t"
        "add.u32 %2, %1, %0;\n\t"
        "lop3.b32 %1, %2, %3, %1, 0xF2;"
        : "=&r"(t0), "+r"(v0), "=&r"(v2)
        : "r"(u0));
}

// 2-word step (W == 2)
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

// 3-word step (W == 3)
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

// 4-word step with carry_in (0 or 1) and carry_out (0 or 1)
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

// 4-word step starting at word 0 (no carry_in), outputting carry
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

// 1-word step with carry_in and carry_out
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
        uint32_t c0 = pack & 0xFFu;
        uint32_t c1 = (pack >> 8) & 0xFFu;
        uint32_t c2 = (pack >> 16) & 0xFFu;
        uint32_t c3 = pack >> 24;
        lcs_apply_char_fixed<W>(V, s_U + c0 * W);
        lcs_apply_char_fixed<W>(V, s_U + c1 * W);
        lcs_apply_char_fixed<W>(V, s_U + c2 * W);
        lcs_apply_char_fixed<W>(V, s_U + c3 * W);
    }

    uint32_t lcs = 0;
    #pragma unroll
    for (int w = 0; w < W; ++w) {
        lcs += __popc(~V[w]);
    }
    return lcs;
}

// General fallback for arbitrary W (L > 1024, or W up to 256 -> L <= 8192)
// Uses global-memory U for query when W > 32 (s_U not big enough)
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
    for (uint32_t w = 0; w < W; ++w) {
        lcs += __popc(~V_buf[w]);
    }
    return lcs;
}

// Exact distance transform matching FAMSA 2.5.2 (double precision)
__device__ __forceinline__ double calc_dist_f64(uint32_t lcs, uint32_t len1, uint32_t len2, int dist_mode) {
    if (lcs == 0) {
        return nextafter(DBL_MAX, 0.0);
    }
    double indel = (double)(len1 + len2 - 2u * lcs);
    if (dist_mode == FAMSA_DIST_INDEL075_DIV_LCS) {
        return pow(indel, 0.75) / (double)lcs;
    } else {
        return indel / (double)lcs;
    }
}

__device__ __forceinline__ double min_possible_dist_f64(uint32_t len1, uint32_t len2, int dist_mode) {
    uint32_t min_l = (len1 < len2) ? len1 : len2;
    uint32_t max_l = (len1 > len2) ? len1 : len2;
    if (min_l == 0) return nextafter(DBL_MAX, 0.0);
    double diff = (double)(max_l - min_l);
    if (dist_mode == FAMSA_DIST_INDEL075_DIV_LCS) {
        return pow(diff, 0.75) / (double)min_l;
    } else {
        return diff / (double)min_l;
    }
}

__device__ __forceinline__ uint64_t pack_pair_key(uint32_t u, uint32_t v) {
    uint32_t a = (u < v) ? u : v;
    uint32_t b = (u < v) ? v : u;
    return ((uint64_t)a << 32) | (uint64_t)b;
}

// ============================================================================
// Boruvka MST Kernel (1 block of 128 threads per active query vertex)
// ============================================================================

template <int W>
__global__ void kernel_boruvka_fixed(
    const uint32_t* __restrict__ active_queries,
    uint32_t n_active,
    uint32_t n_seqs,
    uint32_t N_pad,
    const uint32_t* __restrict__ packed_T,
    const uint32_t* __restrict__ lens,
    const uint32_t* __restrict__ comp,
    int dist_mode,
    double* __restrict__ out_best_dist,
    uint32_t* __restrict__ out_best_v)
{
    uint32_t q_idx = blockIdx.x;
    if (q_idx >= n_active) return;

    uint32_t qi = active_queries[q_idx];
    uint32_t q_len = lens[qi];
    uint32_t q_comp = comp[qi];

    __shared__ uint32_t s_U[25 * W];
    for (uint32_t idx = threadIdx.x; idx < 25 * W; idx += blockDim.x) {
        s_U[idx] = 0u;
    }
    __syncthreads();

    // Build U[25][W] directly from packed_T for query qi
    uint32_t q_packs = (q_len + 3u) >> 2;
    for (uint32_t p = threadIdx.x; p < q_packs; p += blockDim.x) {
        uint32_t pack = packed_T[(size_t)p * N_pad + qi];
        for (int b = 0; b < 4; ++b) {
            uint32_t pos = p * 4u + (uint32_t)b;
            if (pos < q_len) {
                uint32_t c = (pack >> (b * 8)) & 0xFFu;
                if (c < 20u) {
                    atomicOr(&s_U[c * W + (pos >> 5)], 1u << (pos & 31u));
                }
            }
        }
    }
    __syncthreads();

    double best_d = DBL_MAX;
    uint32_t best_j = 0xFFFFFFFFu;
    uint64_t best_key = 0xFFFFFFFFFFFFFFFFULL;

    // Shared best_d for cross-thread length-bound pruning (updated periodically)
    __shared__ uint64_t s_prune_bits;
    if (threadIdx.x == 0) s_prune_bits = __double_as_longlong(DBL_MAX);
    __syncthreads();

    // Scan outward from qi: first j > qi (monotonically decreasing length), then j < qi (monotonically increasing length)
    // Outward scan finds close matches immediately, tightening the length-bound pruning!
    for (uint32_t step = threadIdx.x + 1u; ; step += blockDim.x) {
        uint32_t j = qi + step;
        if (j >= n_seqs) break;
        uint32_t t_len = lens[j];
        double cur_bound = __longlong_as_double(s_prune_bits);
        if (min_possible_dist_f64(q_len, t_len, dist_mode) > cur_bound) {
            break; // All further j > qi have even smaller length -> larger min_possible_dist!
        }
        if (comp[j] == q_comp) continue;
        uint32_t lcs = lcs_eval_fixed<W>(s_U, j, t_len, packed_T, N_pad);
        double d = calc_dist_f64(lcs, q_len, t_len, dist_mode);
        uint64_t k = pack_pair_key(qi, j);
        if (d < best_d || (d == best_d && k < best_key)) {
            best_d = d;
            best_j = j;
            best_key = k;
            uint64_t db = __double_as_longlong(d);
            if (db < s_prune_bits) atomicMin((unsigned long long*)&s_prune_bits, (unsigned long long)db);
        }
    }

    for (uint32_t step = threadIdx.x + 1u; step <= qi; step += blockDim.x) {
        uint32_t j = qi - step;
        uint32_t t_len = lens[j];
        double cur_bound = __longlong_as_double(s_prune_bits);
        if (min_possible_dist_f64(q_len, t_len, dist_mode) > cur_bound) {
            break; // All smaller j < qi have even larger length -> larger min_possible_dist!
        }
        if (comp[j] == q_comp) continue;
        uint32_t lcs = lcs_eval_fixed<W>(s_U, j, t_len, packed_T, N_pad);
        double d = calc_dist_f64(lcs, q_len, t_len, dist_mode);
        uint64_t k = pack_pair_key(qi, j);
        if (d < best_d || (d == best_d && k < best_key)) {
            best_d = d;
            best_j = j;
            best_key = k;
            uint64_t db = __double_as_longlong(d);
            if (db < s_prune_bits) atomicMin((unsigned long long*)&s_prune_bits, (unsigned long long)db);
        }
    }

    // Block reduction across 128 threads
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

// General dynamic-W Boruvka kernel for L > 1024 (uses global scratch U and V)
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
    uint32_t* __restrict__ g_U_scratch, // gridDim.x * 25 * W_max
    uint32_t* __restrict__ g_V_scratch, // gridDim.x * blockDim.x * W_max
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

    for (uint32_t idx = threadIdx.x; idx < 25u * W; idx += blockDim.x) {
        U_q[idx] = 0u;
    }
    __syncthreads();

    uint32_t q_packs = (q_len + 3u) >> 2;
    for (uint32_t p = threadIdx.x; p < q_packs; p += blockDim.x) {
        uint32_t pack = packed_T[(size_t)p * N_pad + qi];
        for (int b = 0; b < 4; ++b) {
            uint32_t pos = p * 4u + (uint32_t)b;
            if (pos < q_len) {
                uint32_t c = (pack >> (b * 8)) & 0xFFu;
                if (c < 20u) {
                    atomicOr(&U_q[(size_t)c * W + (pos >> 5)], 1u << (pos & 31u));
                }
            }
        }
    }
    __syncthreads();

    double best_d = DBL_MAX;
    uint32_t best_j = 0xFFFFFFFFu;
    uint64_t best_key = 0xFFFFFFFFFFFFFFFFULL;

    __shared__ uint64_t s_prune_bits;
    if (threadIdx.x == 0) s_prune_bits = __double_as_longlong(DBL_MAX);
    __syncthreads();

    for (uint32_t step = threadIdx.x + 1u; ; step += blockDim.x) {
        uint32_t j = qi + step;
        if (j >= n_seqs) break;
        uint32_t t_len = lens[j];
        if (min_possible_dist_f64(q_len, t_len, dist_mode) > __longlong_as_double(s_prune_bits)) break;
        if (comp[j] == q_comp) continue;
        uint32_t lcs = lcs_eval_dynamic(U_q, W, j, t_len, packed_T, N_pad, V_t);
        double d = calc_dist_f64(lcs, q_len, t_len, dist_mode);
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
        if (min_possible_dist_f64(q_len, t_len, dist_mode) > __longlong_as_double(s_prune_bits)) break;
        if (comp[j] == q_comp) continue;
        uint32_t lcs = lcs_eval_dynamic(U_q, W, j, t_len, packed_T, N_pad, V_t);
        double d = calc_dist_f64(lcs, q_len, t_len, dist_mode);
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

// ============================================================================
// Distance Matrix & Batched Query LCS Kernels
// ============================================================================

template <int W>
__global__ void kernel_dist_matrix_fixed(
    uint32_t n_seqs,
    uint32_t N_pad,
    const uint32_t* __restrict__ packed_T,
    const uint32_t* __restrict__ lens,
    int dist_mode,
    int square,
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
            val = (float)calc_dist_f64(lcs, q_len, t_len, dist_mode);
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
        uint32_t lcs = lcs_eval_fixed<W>(s_U, j, lens[j], packed_T, N_pad);
        out_lcs[(size_t)q_idx * n_seqs + j] = lcs;
    }
}

// ============================================================================
// Host helper: pack sequences into transposed 4-AA uint32_t layout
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
    out_packed.assign((size_t)P * N_pad, 0x16161616u); // 22 = UNKNOWN_SYMBOL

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

// Dispatch macro for W = 1..32
#define DISPATCH_BORUVKA(W_VAL) \
    kernel_boruvka_fixed<W_VAL><<<n_active, 128>>>( \
        d_active, n_active, n_seqs, N_pad, d_packed, d_lens, d_comp, dist_mode, d_best_dist, d_best_v)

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
    double* d_best_dist,
    uint32_t* d_best_v)
{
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
        case 19: DISPATCH_BORUVKA(19); break;
        case 20: DISPATCH_BORUVKA(20); break;
        case 21: DISPATCH_BORUVKA(21); break;
        case 22: DISPATCH_BORUVKA(22); break;
        case 23: DISPATCH_BORUVKA(23); break;
        case 24: DISPATCH_BORUVKA(24); break;
        case 25: DISPATCH_BORUVKA(25); break;
        case 26: DISPATCH_BORUVKA(26); break;
        case 27: DISPATCH_BORUVKA(27); break;
        case 28: DISPATCH_BORUVKA(28); break;
        case 29: DISPATCH_BORUVKA(29); break;
        case 30: DISPATCH_BORUVKA(30); break;
        case 31: DISPATCH_BORUVKA(31); break;
        case 32: DISPATCH_BORUVKA(32); break;
        default: {
            // Dynamic fallback for L > 1024: process in chunks of 256 queries to bound scratch VRAM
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
                    d_U_scr, d_V_scr, d_best_dist + off, d_best_v + off);
            }
            cudaFree(d_U_scr);
            cudaFree(d_V_scr);
            break;
        }
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -3;
}

// Disjoint-set union helper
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

    // Verify runtime actually works with a tiny allocation
    void* probe = nullptr;
    if (cudaMalloc(&probe, 64) != cudaSuccess) return nullptr;
    cudaFree(probe);

    if (name_buf && name_buf_len > 0) {
        snprintf(name_buf, name_buf_len, "%s", prop.name);
    }
    if (out_cc_major) *out_cc_major = prop.major;
    if (out_cc_minor) *out_cc_minor = prop.minor;

    FamsaCudaCtx* ctx = new FamsaCudaCtx();
    ctx->gpu_id = gpu_id;
    ctx->cc_major = prop.major;
    ctx->cc_minor = prop.minor;
    ctx->sm_count = prop.multiProcessorCount;
    return ctx;
}

extern "C" void famsa_cuda_destroy(FamsaCudaCtx* ctx) {
    delete ctx;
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
    if (!ctx || n_seqs < 2) return -1;
    if (cudaSetDevice(ctx->gpu_id) != cudaSuccess) return -1;

    uint32_t N_pad = 0, P = 0, max_len = 0;
    std::vector<uint32_t> h_packed;
    pack_transposed_host(n_seqs, seqs_flat, offsets, lens, N_pad, P, max_len, h_packed);
    uint32_t W = (max_len + 31u) >> 5;
    if (W == 0) W = 1;

    uint32_t* d_packed = nullptr;
    uint32_t* d_lens   = nullptr;
    uint32_t* d_comp   = nullptr;
    uint32_t* d_active = nullptr;
    double*   d_best_d = nullptr;
    uint32_t* d_best_v = nullptr;

    auto cleanup = [&]() {
        if (d_packed) cudaFree(d_packed);
        if (d_lens)   cudaFree(d_lens);
        if (d_comp)   cudaFree(d_comp);
        if (d_active) cudaFree(d_active);
        if (d_best_d) cudaFree(d_best_d);
        if (d_best_v) cudaFree(d_best_v);
    };

    if (cudaMalloc(&d_packed, h_packed.size() * sizeof(uint32_t)) != cudaSuccess ||
        cudaMalloc(&d_lens,   n_seqs * sizeof(uint32_t)) != cudaSuccess ||
        cudaMalloc(&d_comp,   n_seqs * sizeof(uint32_t)) != cudaSuccess ||
        cudaMalloc(&d_active, n_seqs * sizeof(uint32_t)) != cudaSuccess ||
        cudaMalloc(&d_best_d, n_seqs * sizeof(double))   != cudaSuccess ||
        cudaMalloc(&d_best_v, n_seqs * sizeof(uint32_t)) != cudaSuccess) {
        cleanup();
        return -2;
    }

    if (cudaMemcpy(d_packed, h_packed.data(), h_packed.size() * sizeof(uint32_t), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_lens,   lens, n_seqs * sizeof(uint32_t), cudaMemcpyHostToDevice) != cudaSuccess) {
        cleanup();
        return -3;
    }

    DSU dsu(n_seqs);
    std::vector<uint32_t> h_comp(n_seqs);
    std::vector<uint32_t> h_active;
    h_active.reserve(n_seqs);
    std::vector<double>   h_best_d(n_seqs);
    std::vector<uint32_t> h_best_v(n_seqs);

    struct CompEdge {
        double d;
        uint32_t u;
        uint32_t v;
        uint64_t key;
    };
    std::vector<CompEdge> comp_best(n_seqs);

    uint32_t n_edges = 0;
    uint32_t round = 0;

    while (n_edges < n_seqs - 1u) {
        // Compute current component IDs and find largest component (skip it in rounds >= 1 by Cut Property!)
        uint32_t largest_comp = 0xFFFFFFFFu;
        uint32_t largest_sz = 0;
        for (uint32_t i = 0; i < n_seqs; ++i) {
            uint32_t r = dsu.find(i);
            h_comp[i] = r;
            if (dsu.sz[r] > largest_sz) {
                largest_sz = dsu.sz[r];
                largest_comp = r;
            }
        }

        h_active.clear();
        for (uint32_t i = 0; i < n_seqs; ++i) {
            if (round == 0 || h_comp[i] != largest_comp) {
                h_active.push_back(i);
            }
        }
        uint32_t n_active = (uint32_t)h_active.size();
        if (n_active == 0) break;

        if (cudaMemcpy(d_comp,   h_comp.data(),   n_seqs   * sizeof(uint32_t), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(d_active, h_active.data(), n_active * sizeof(uint32_t), cudaMemcpyHostToDevice) != cudaSuccess) {
            cleanup();
            return -3;
        }

        int rc = launch_boruvka_round(W, n_active, n_seqs, N_pad, d_active, d_packed, d_lens, d_comp, dist_mode, d_best_d, d_best_v);
        if (rc != 0 || cudaDeviceSynchronize() != cudaSuccess) {
            cleanup();
            return -4;
        }

        if (cudaMemcpy(h_best_d.data(), d_best_d, n_active * sizeof(double),   cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpy(h_best_v.data(), d_best_v, n_active * sizeof(uint32_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
            cleanup();
            return -5;
        }

        // Reduce per-vertex best edges to per-component best edges
        for (uint32_t idx = 0; idx < n_active; ++idx) {
            uint32_t c = h_comp[h_active[idx]];
            comp_best[c].d = DBL_MAX;
            comp_best[c].u = 0xFFFFFFFFu;
            comp_best[c].v = 0xFFFFFFFFu;
            comp_best[c].key = 0xFFFFFFFFFFFFFFFFULL;
        }
        for (uint32_t idx = 0; idx < n_active; ++idx) {
            uint32_t u = h_active[idx];
            uint32_t v = h_best_v[idx];
            if (v == 0xFFFFFFFFu) continue;
            double d = h_best_d[idx];
            uint32_t c = h_comp[u];
            uint32_t a = (u < v) ? u : v;
            uint32_t b = (u < v) ? v : u;
            uint64_t key = ((uint64_t)a << 32) | (uint64_t)b;
            if (d < comp_best[c].d || (d == comp_best[c].d && key < comp_best[c].key)) {
                comp_best[c] = {d, a, b, key};
            }
        }

        // Merge components using exact minimum outgoing edges
        uint32_t added = 0;
        for (uint32_t idx = 0; idx < n_active; ++idx) {
            uint32_t c = h_comp[h_active[idx]];
            if (comp_best[c].u == 0xFFFFFFFFu) continue;
            uint32_t u = comp_best[c].u;
            uint32_t v = comp_best[c].v;
            double d   = comp_best[c].d;
            comp_best[c].u = 0xFFFFFFFFu; // mark processed
            if (dsu.unite(u, v)) {
                out_u[n_edges] = u;
                out_v[n_edges] = v;
                out_dist[n_edges] = d;
                ++n_edges;
                ++added;
            }
        }
        if (added == 0) {
            cleanup();
            return -6;
        }
        ++round;
    }

    cleanup();
    return 0;
}

#define DISPATCH_DISTMAT(W_VAL) \
    kernel_dist_matrix_fixed<W_VAL><<<n_seqs, 128>>>( \
        n_seqs, N_pad, d_packed, d_lens, dist_mode, square, d_out)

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
    if (W > 32) return -10; // let CPU handle ultra-long >1024 aa matrices seamlessly

    size_t out_elems = square ? ((size_t)n_seqs * n_seqs) : (((size_t)n_seqs * (n_seqs - 1u)) / 2u);
    if (out_elems == 0) return 0;

    uint32_t* d_packed = nullptr;
    uint32_t* d_lens = nullptr;
    float* d_out = nullptr;
    auto cleanup = [&]() {
        if (d_packed) cudaFree(d_packed);
        if (d_lens)   cudaFree(d_lens);
        if (d_out)    cudaFree(d_out);
    };

    if (cudaMalloc(&d_packed, h_packed.size() * sizeof(uint32_t)) != cudaSuccess ||
        cudaMalloc(&d_lens, n_seqs * sizeof(uint32_t)) != cudaSuccess ||
        cudaMalloc(&d_out, out_elems * sizeof(float)) != cudaSuccess) {
        cleanup();
        return -2;
    }

    if (cudaMemcpy(d_packed, h_packed.data(), h_packed.size() * sizeof(uint32_t), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_lens, lens, n_seqs * sizeof(uint32_t), cudaMemcpyHostToDevice) != cudaSuccess) {
        cleanup();
        return -3;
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
        case 17: DISPATCH_DISTMAT(17); break; case 18: DISPATCH_DISTMAT(18); break;
        case 19: DISPATCH_DISTMAT(19); break; case 20: DISPATCH_DISTMAT(20); break;
        case 21: DISPATCH_DISTMAT(21); break; case 22: DISPATCH_DISTMAT(22); break;
        case 23: DISPATCH_DISTMAT(23); break; case 24: DISPATCH_DISTMAT(24); break;
        case 25: DISPATCH_DISTMAT(25); break; case 26: DISPATCH_DISTMAT(26); break;
        case 27: DISPATCH_DISTMAT(27); break; case 28: DISPATCH_DISTMAT(28); break;
        case 29: DISPATCH_DISTMAT(29); break; case 30: DISPATCH_DISTMAT(30); break;
        case 31: DISPATCH_DISTMAT(31); break; case 32: DISPATCH_DISTMAT(32); break;
        default: cleanup(); return -10;
    }

    if (cudaDeviceSynchronize() != cudaSuccess ||
        cudaMemcpy(out_matrix, d_out, out_elems * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
        cleanup();
        return -4;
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
        cleanup();
        return -2;
    }

    if (cudaMemcpy(d_packed, h_packed.data(), h_packed.size() * sizeof(uint32_t), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_lens,   lens, n_seqs * sizeof(uint32_t), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_qids,   query_ids, n_queries * sizeof(uint32_t), cudaMemcpyHostToDevice) != cudaSuccess) {
        cleanup();
        return -3;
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
        case 17: DISPATCH_QUERIES(17); break; case 18: DISPATCH_QUERIES(18); break;
        case 19: DISPATCH_QUERIES(19); break; case 20: DISPATCH_QUERIES(20); break;
        case 21: DISPATCH_QUERIES(21); break; case 22: DISPATCH_QUERIES(22); break;
        case 23: DISPATCH_QUERIES(23); break; case 24: DISPATCH_QUERIES(24); break;
        case 25: DISPATCH_QUERIES(25); break; case 26: DISPATCH_QUERIES(26); break;
        case 27: DISPATCH_QUERIES(27); break; case 28: DISPATCH_QUERIES(28); break;
        case 29: DISPATCH_QUERIES(29); break; case 30: DISPATCH_QUERIES(30); break;
        case 31: DISPATCH_QUERIES(31); break; case 32: DISPATCH_QUERIES(32); break;
        default: cleanup(); return -10;
    }

    if (cudaDeviceSynchronize() != cudaSuccess ||
        cudaMemcpy(out_lcs, d_out, (size_t)n_queries * n_seqs * sizeof(uint32_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
        cleanup();
        return -4;
    }

    cleanup();
    return 0;
}
