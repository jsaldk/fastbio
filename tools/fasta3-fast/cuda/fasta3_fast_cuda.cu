#include "../include/fasta3_fast_cuda.h"

#include <cuda_runtime.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

#define EXPORT __attribute__((visibility("default")))
#define NEG_INF (-1000000000)

struct Fasta3CudaCtx {
    int dev_id;
    int sm_count;
    int32_t alpha_size;
    int8_t h_mat_padded[1024]; /* 32 x 32 */
    int8_t *d_mat_padded;

    uint8_t *d_t_concat;
    uint64_t d_t_concat_cap;
    uint64_t *d_t_offsets;
    uint32_t *d_t_lens;
    uint32_t n_targets;
    uint32_t d_targets_cap;
    uint32_t max_tlen;
    uint32_t split_short;     /* count of prefix targets with tlen <= 2048 (if sorted) */
    uint32_t max_tlen_short;  /* max tlen in [0, split_short) */
    uint32_t targets_sorted;

    uint8_t *d_q_concat;
    uint64_t d_q_concat_cap;
    uint64_t *d_q_offsets;
    uint32_t *d_q_lens;
    uint32_t d_q_meta_cap;

    int32_t *d_scores;
    uint64_t d_scores_cap;

    int2 *d_strip;
    uint64_t d_strip_cap;

    Fasta3CudaBandedTask *d_btasks;
    uint32_t d_btasks_cap;
};

static inline int ensure_buf(void **ptr, uint64_t *cap, uint64_t need) {
    if (need == 0) need = 1;
    if (*cap >= need && *ptr != nullptr) return 0;
    if (*ptr != nullptr) {
        cudaFree(*ptr);
        *ptr = nullptr;
        *cap = 0;
    }
    if (cudaMalloc(ptr, (size_t)need) != cudaSuccess) return -1;
    *cap = need;
    return 0;
}

/* Single-pass warp-cooperative exact affine-gap SW for one query (qlen <= 32 * K)
 * against all targets [0, n_targets). Zero scratch memory traffic. */
template <int K>
__global__ void sw_warp_single_pass_kernel(
    const int8_t *__restrict__ g_mat_padded,
    const uint8_t *__restrict__ q_ptr,
    uint32_t qlen,
    const uint8_t *__restrict__ t_concat,
    const uint64_t *__restrict__ t_offsets,
    const uint32_t *__restrict__ t_lens,
    uint32_t n_targets,
    int32_t gap_first,
    int32_t gap_ext,
    int32_t *__restrict__ out_row)
{
    __shared__ int8_t s_mat[1024];
    for (int idx = threadIdx.x; idx < 1024; idx += blockDim.x) {
        s_mat[idx] = g_mat_padded[idx];
    }
    __syncthreads();

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp_in_block = threadIdx.x >> 5;
    const uint32_t warps_per_block = blockDim.x >> 5;
    const uint32_t t_idx = blockIdx.x * warps_per_block + warp_in_block;
    if (t_idx >= n_targets) return;

    const uint32_t tlen = t_lens[t_idx];
    if (qlen == 0 || tlen == 0) {
        if (lane == 0) out_row[t_idx] = 0;
        return;
    }

    const uint8_t *t_ptr = t_concat + t_offsets[t_idx];

    const uint32_t active_lanes = (qlen + K - 1u) / K;
    const uint32_t r0 = lane * K;
    uint8_t q_sym[K];
    int32_t h_prev[K];
    int32_t e_cur[K];
    int32_t n_valid = 0;

    #pragma unroll
    for (int k = 0; k < K; ++k) {
        uint32_t r = r0 + (uint32_t)k;
        if (r < qlen) {
            q_sym[k] = q_ptr[r];
            n_valid++;
        } else {
            q_sym[k] = 0;
        }
        h_prev[k] = 0;
        e_cur[k] = NEG_INF;
    }

    int32_t h_diag_top = 0;
    int32_t send_h = 0;
    int32_t send_f = NEG_INF;
    uint32_t prev_t = 0;
    int32_t best = 0;

    const uint32_t total_steps = tlen + active_lanes - 1u;
    for (uint32_t step = 0; step < total_steps; ++step) {
        int32_t recv_h = __shfl_up_sync(0xffffffffu, send_h, 1);
        int32_t recv_f = __shfl_up_sync(0xffffffffu, send_f, 1);
        uint32_t my_t = __shfl_up_sync(0xffffffffu, prev_t, 1);

        if (lane == 0) {
            recv_h = 0;
            recv_f = NEG_INF;
            my_t = (step < tlen) ? (uint32_t)t_ptr[step] : 0u;
        }

        const bool valid_col = (step >= lane) && ((step - lane) < tlen) && (n_valid > 0);
        if (valid_col) {
            const int8_t *row_mat = s_mat + (my_t << 5);
            int32_t h_up = recv_h;
            int32_t f_up = recv_f;
            int32_t h_diag = h_diag_top;

            if (n_valid == K) {
                #pragma unroll
                for (int k = 0; k < K; ++k) {
                    int32_t f_k = max(h_up - gap_first, f_up - gap_ext);
                    int32_t e_k = e_cur[k];
                    int32_t h_sub = h_diag + (int32_t)row_mat[q_sym[k]];
                    int32_t h_k = max(0, max(h_sub, max(e_k, f_k)));
                    best = max(best, h_k);

                    h_diag = h_prev[k];
                    h_prev[k] = h_k;
                    e_cur[k] = max(h_k - gap_first, e_k - gap_ext);
                    h_up = h_k;
                    f_up = f_k;
                }
            } else {
                #pragma unroll
                for (int k = 0; k < K; ++k) {
                    if (k < n_valid) {
                        int32_t f_k = max(h_up - gap_first, f_up - gap_ext);
                        int32_t e_k = e_cur[k];
                        int32_t h_sub = h_diag + (int32_t)row_mat[q_sym[k]];
                        int32_t h_k = max(0, max(h_sub, max(e_k, f_k)));
                        best = max(best, h_k);

                        h_diag = h_prev[k];
                        h_prev[k] = h_k;
                        e_cur[k] = max(h_k - gap_first, e_k - gap_ext);
                        h_up = h_k;
                        f_up = f_k;
                    }
                }
            }
            h_diag_top = recv_h;
            send_h = h_up;
            send_f = f_up;
        }
        prev_t = my_t;
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        best = max(best, __shfl_down_sync(0xffffffffu, best, offset));
    }
    if (lane == 0) {
        out_row[t_idx] = best;
    }
}

/* Multi-pass warp-cooperative exact affine-gap SW for one query (qlen > 512)
 * over target range [t_start, t_end). Uses bounded persistent-grid strip buffer. */
template <int K>
__global__ void sw_warp_multi_pass_kernel(
    const int8_t *__restrict__ g_mat_padded,
    const uint8_t *__restrict__ q_ptr,
    uint32_t qlen,
    const uint8_t *__restrict__ t_concat,
    const uint64_t *__restrict__ t_offsets,
    const uint32_t *__restrict__ t_lens,
    uint32_t t_start,
    uint32_t t_end,
    int32_t gap_first,
    int32_t gap_ext,
    int2 *__restrict__ g_strip,
    uint32_t strip_stride,
    int32_t *__restrict__ out_row)
{
    __shared__ int8_t s_mat[1024];
    for (int idx = threadIdx.x; idx < 1024; idx += blockDim.x) {
        s_mat[idx] = g_mat_padded[idx];
    }
    __syncthreads();

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp_in_block = threadIdx.x >> 5;
    const uint32_t warps_per_block = blockDim.x >> 5;
    const uint32_t grid_warp_id = blockIdx.x * warps_per_block + warp_in_block;
    const uint32_t num_grid_warps = gridDim.x * warps_per_block;

    int2 *my_strip = g_strip + (uint64_t)grid_warp_id * (uint64_t)strip_stride;

    for (uint32_t t_idx = t_start + grid_warp_id; t_idx < t_end; t_idx += num_grid_warps) {
        const uint32_t tlen = t_lens[t_idx];
        if (qlen == 0 || tlen == 0) {
            if (lane == 0) out_row[t_idx] = 0;
            continue;
        }

        const uint8_t *t_ptr = t_concat + t_offsets[t_idx];
        const uint32_t band_rows = 32u * (uint32_t)K;
        int32_t best = 0;

        for (uint32_t q_start = 0; q_start < qlen; q_start += band_rows) {
            const uint32_t rem = qlen - q_start;
            const uint32_t this_rows = (rem < band_rows) ? rem : band_rows;
            const bool has_next_pass = (q_start + band_rows) < qlen;
            const uint32_t active_lanes = (this_rows + K - 1u) / K;

            const uint32_t r0 = q_start + lane * K;
            uint8_t q_sym[K];
            int32_t h_prev[K];
            int32_t e_cur[K];
            int32_t n_valid = 0;

            #pragma unroll
            for (int k = 0; k < K; ++k) {
                uint32_t r = r0 + (uint32_t)k;
                if (r < qlen) {
                    q_sym[k] = q_ptr[r];
                    n_valid++;
                } else {
                    q_sym[k] = 0;
                }
                h_prev[k] = 0;
                e_cur[k] = NEG_INF;
            }

            int32_t h_diag_top = 0;
            int32_t send_h = 0;
            int32_t send_f = NEG_INF;
            uint32_t prev_t = 0;

            const uint32_t total_steps = tlen + active_lanes - 1u;
            for (uint32_t step = 0; step < total_steps; ++step) {
                int32_t recv_h = __shfl_up_sync(0xffffffffu, send_h, 1);
                int32_t recv_f = __shfl_up_sync(0xffffffffu, send_f, 1);
                uint32_t my_t = __shfl_up_sync(0xffffffffu, prev_t, 1);

                if (lane == 0) {
                    if (step < tlen) {
                        my_t = (uint32_t)t_ptr[step];
                        if (q_start == 0) {
                            recv_h = 0;
                            recv_f = NEG_INF;
                        } else {
                            int2 top = my_strip[step];
                            recv_h = top.x;
                            recv_f = top.y;
                        }
                    } else {
                        my_t = 0u;
                        recv_h = 0;
                        recv_f = NEG_INF;
                    }
                }

                const bool valid_col = (step >= lane) && ((step - lane) < tlen) && (n_valid > 0);
                if (valid_col) {
                    const uint32_t col_j = step - lane;
                    const int8_t *row_mat = s_mat + (my_t << 5);
                    int32_t h_up = recv_h;
                    int32_t f_up = recv_f;
                    int32_t h_diag = h_diag_top;

                    if (n_valid == K) {
                        #pragma unroll
                        for (int k = 0; k < K; ++k) {
                            int32_t f_k = max(h_up - gap_first, f_up - gap_ext);
                            int32_t e_k = e_cur[k];
                            int32_t h_sub = h_diag + (int32_t)row_mat[q_sym[k]];
                            int32_t h_k = max(0, max(h_sub, max(e_k, f_k)));
                            best = max(best, h_k);

                            h_diag = h_prev[k];
                            h_prev[k] = h_k;
                            e_cur[k] = max(h_k - gap_first, e_k - gap_ext);
                            h_up = h_k;
                            f_up = f_k;
                        }
                    } else {
                        #pragma unroll
                        for (int k = 0; k < K; ++k) {
                            if (k < n_valid) {
                                int32_t f_k = max(h_up - gap_first, f_up - gap_ext);
                                int32_t e_k = e_cur[k];
                                int32_t h_sub = h_diag + (int32_t)row_mat[q_sym[k]];
                                int32_t h_k = max(0, max(h_sub, max(e_k, f_k)));
                                best = max(best, h_k);

                                h_diag = h_prev[k];
                                h_prev[k] = h_k;
                                e_cur[k] = max(h_k - gap_first, e_k - gap_ext);
                                h_up = h_k;
                                f_up = f_k;
                            }
                        }
                    }
                    h_diag_top = recv_h;
                    send_h = h_up;
                    send_f = f_up;

                    if (has_next_pass && lane == 31u) {
                        my_strip[col_j] = make_int2(h_up, f_up);
                    }
                }
                prev_t = my_t;
            }
            __syncwarp();
        }

        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            best = max(best, __shfl_down_sync(0xffffffffu, best, offset));
        }
        if (lane == 0) {
            out_row[t_idx] = best;
        }
    }
}

/* Banded exact SW kernel for FASTA heuristic mode (1 thread per task, band <= 65). */
__global__ void sw_banded_kernel(
    const int8_t *__restrict__ g_mat_padded,
    const uint8_t *__restrict__ q_ptr,
    int32_t qlen,
    const uint8_t *__restrict__ t_concat,
    const uint64_t *__restrict__ t_offsets,
    const uint32_t *__restrict__ t_lens,
    const Fasta3CudaBandedTask *__restrict__ tasks,
    uint32_t n_tasks,
    int32_t gap_first,
    int32_t gap_ext,
    int32_t *__restrict__ out_scores)
{
    __shared__ int8_t s_mat[1024];
    for (int idx = threadIdx.x; idx < 1024; idx += blockDim.x) {
        s_mat[idx] = g_mat_padded[idx];
    }
    __syncthreads();

    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_tasks) return;

    Fasta3CudaBandedTask tk = tasks[tid];
    int32_t tlen = (int32_t)t_lens[tk.target_idx];
    if (qlen <= 0 || tlen <= 0) {
        out_scores[tid] = 0;
        return;
    }
    const uint8_t *t_ptr = t_concat + t_offsets[tk.target_idx];
    int32_t band_half = tk.band_half;
    if (band_half < 0) band_half = 0;
    if (band_half > 32) band_half = 32;
    const int32_t width = 2 * band_half + 1; /* <= 65 */

    int32_t d_low = tk.d_center - band_half;
    int32_t d_high = tk.d_center + band_half;

    int32_t j_start = (d_low > 0) ? d_low : 0;
    int32_t j_end = (qlen - 1) + d_high;
    if (j_end >= tlen) j_end = tlen - 1;
    if (j_start > j_end) {
        out_scores[tid] = 0;
        return;
    }

    /* Ring buffer indexed by d = j - i in [d_low, d_high] -> slot = d - d_low in [0, width-1].
     * For column j and row i:
     *   diagonal (i-1, j-1) has SAME d = j - i -> same slot!
     *   left     (i, j-1)   has d' = d - 1     -> slot - 1 (from col j-1)!
     *   up       (i-1, j)   has d' = d + 1     -> computed in-register during row loop!
     * Wait: iterate i from i_lo to i_hi (so d = j - i DECREASES from d_hi_cur down to d_lo_cur).
     * When computing slot s (at row i, col j), we need:
     *   H(i-1, j-1) = H_buf[s]        (still holds col j-1!)
     *   E(i, j)     = E_buf[s-1]      (holds E(i, j) written at col j-1 at slot (j-1)-i = s-1!)
     * Wait: if we overwrite H_buf[s] and E_buf[s] while decreasing s from s_hi down to s_lo,
     * slot s-1 is NOT overwritten yet when we read E_buf[s-1]!!
     * That means a tiny 65-element register/local array handles ANY qlen/tlen with 0 global scratch! */
    int32_t H_buf[66];
    int32_t E_buf[66];
    for (int s = 0; s <= width; ++s) {
        H_buf[s] = 0;
        E_buf[s] = NEG_INF;
    }

    int32_t best = 0;
    for (int32_t j = j_start; j <= j_end; ++j) {
        const int8_t *row_mat = s_mat + ((uint32_t)t_ptr[j] << 5);
        int32_t i_lo = j - d_high;
        if (i_lo < 0) i_lo = 0;
        int32_t i_hi = j - d_low;
        if (i_hi >= qlen) i_hi = qlen - 1;
        if (i_lo > i_hi) continue;

        int32_t h_up = 0;
        int32_t f_cur = NEG_INF;

        for (int32_t i = i_lo; i <= i_hi; ++i) {
            int32_t s = (j - i) - d_low; /* decreases from <= width-1 down to >= 0 */
            int32_t h_diag = (i > 0 && j > j_start) ? H_buf[s] : 0;
            int32_t e_cur = (s > 0 && j > j_start) ? E_buf[s - 1] : NEG_INF;

            f_cur = max(h_up - gap_first, f_cur - gap_ext);
            int32_t h_sub = h_diag + (int32_t)row_mat[q_ptr[i]];
            int32_t h_cur = max(0, max(h_sub, max(e_cur, f_cur)));
            if (h_cur > best) best = h_cur;

            H_buf[s] = h_cur;
            E_buf[s] = max(h_cur - gap_first, e_cur - gap_ext);
            h_up = h_cur;
        }
        /* Clear slot above i_lo if i_lo == 0 leaves unused high slots? No, when i_lo > 0,
         * slot (width-1) was just updated for row i_lo. When i_hi == qlen - 1, low slots aren't reached. */
    }
    out_scores[tid] = best;
}

extern "C" {

EXPORT int32_t fasta3_cuda_abi_version(void) {
    return FASTA3_CUDA_ABI_VERSION;
}

EXPORT int32_t fasta3_cuda_device_count(void) {
    int cnt = 0;
    if (cudaGetDeviceCount(&cnt) != cudaSuccess) return 0;
    return cnt;
}

EXPORT int32_t fasta3_cuda_device_info(
    int32_t dev_id,
    char *name_buf,
    int32_t name_buf_len,
    int32_t *cc_major,
    int32_t *cc_minor,
    uint64_t *vram_bytes)
{
    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, dev_id) != cudaSuccess) return -1;
    if (name_buf && name_buf_len > 0) {
        snprintf(name_buf, (size_t)name_buf_len, "%s", prop.name);
    }
    if (cc_major) *cc_major = prop.major;
    if (cc_minor) *cc_minor = prop.minor;
    if (vram_bytes) *vram_bytes = (uint64_t)prop.totalGlobalMem;
    return 0;
}

EXPORT void *fasta3_cuda_create(int32_t dev_id) {
    if (cudaSetDevice(dev_id) != cudaSuccess) return nullptr;
    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, dev_id) != cudaSuccess) return nullptr;

    Fasta3CudaCtx *ctx = (Fasta3CudaCtx *)calloc(1, sizeof(Fasta3CudaCtx));
    if (!ctx) return nullptr;
    ctx->dev_id = dev_id;
    ctx->sm_count = prop.multiProcessorCount;
    if (cudaMalloc(&ctx->d_mat_padded, 1024) != cudaSuccess) {
        free(ctx);
        return nullptr;
    }
    return ctx;
}

EXPORT void fasta3_cuda_destroy(void *vctx) {
    Fasta3CudaCtx *ctx = (Fasta3CudaCtx *)vctx;
    if (!ctx) return;
    cudaSetDevice(ctx->dev_id);
    if (ctx->d_mat_padded) cudaFree(ctx->d_mat_padded);
    if (ctx->d_t_concat) cudaFree(ctx->d_t_concat);
    if (ctx->d_t_offsets) cudaFree(ctx->d_t_offsets);
    if (ctx->d_t_lens) cudaFree(ctx->d_t_lens);
    if (ctx->d_q_concat) cudaFree(ctx->d_q_concat);
    if (ctx->d_q_offsets) cudaFree(ctx->d_q_offsets);
    if (ctx->d_q_lens) cudaFree(ctx->d_q_lens);
    if (ctx->d_scores) cudaFree(ctx->d_scores);
    if (ctx->d_strip) cudaFree(ctx->d_strip);
    if (ctx->d_btasks) cudaFree(ctx->d_btasks);
    free(ctx);
}

EXPORT int32_t fasta3_cuda_set_matrix(void *vctx, const int8_t *mat, int32_t alpha_size) {
    Fasta3CudaCtx *ctx = (Fasta3CudaCtx *)vctx;
    if (!ctx || !mat || alpha_size <= 0 || alpha_size > 32) return -1;
    cudaSetDevice(ctx->dev_id);
    ctx->alpha_size = alpha_size;
    memset(ctx->h_mat_padded, 0, sizeof(ctx->h_mat_padded));
    for (int i = 0; i < alpha_size; ++i) {
        for (int j = 0; j < alpha_size; ++j) {
            ctx->h_mat_padded[i * 32 + j] = mat[i * alpha_size + j];
        }
    }
    if (cudaMemcpy(ctx->d_mat_padded, ctx->h_mat_padded, 1024, cudaMemcpyHostToDevice) != cudaSuccess) {
        return -1;
    }
    return 0;
}

EXPORT int32_t fasta3_cuda_upload_targets(
    void *vctx,
    const uint8_t *t_concat,
    uint64_t t_concat_len,
    const uint64_t *t_offsets,
    const uint32_t *t_lens,
    uint32_t n_targets)
{
    Fasta3CudaCtx *ctx = (Fasta3CudaCtx *)vctx;
    if (!ctx) return -1;
    cudaSetDevice(ctx->dev_id);

    ctx->n_targets = n_targets;
    ctx->max_tlen = 0;
    ctx->split_short = 0;
    ctx->max_tlen_short = 0;
    ctx->targets_sorted = 1;
    uint32_t prev_len = 0;
    for (uint32_t i = 0; i < n_targets; ++i) {
        uint32_t tl = t_lens[i];
        if (tl < prev_len) ctx->targets_sorted = 0;
        prev_len = tl;
        if (tl > ctx->max_tlen) ctx->max_tlen = tl;
    }
    if (ctx->targets_sorted) {
        for (uint32_t i = 0; i < n_targets; ++i) {
            if (t_lens[i] <= 2048u) {
                ctx->split_short = i + 1u;
                ctx->max_tlen_short = t_lens[i];
            } else {
                break;
            }
        }
    }
    if (n_targets == 0) return 0;

    if (ensure_buf((void **)&ctx->d_t_concat, &ctx->d_t_concat_cap, t_concat_len) != 0) return -1;
    if (n_targets > ctx->d_targets_cap) {
        if (ctx->d_t_offsets) cudaFree(ctx->d_t_offsets);
        if (ctx->d_t_lens) cudaFree(ctx->d_t_lens);
        ctx->d_t_offsets = nullptr;
        ctx->d_t_lens = nullptr;
        ctx->d_targets_cap = 0;
        if (cudaMalloc(&ctx->d_t_offsets, (size_t)n_targets * sizeof(uint64_t)) != cudaSuccess) return -1;
        if (cudaMalloc(&ctx->d_t_lens, (size_t)n_targets * sizeof(uint32_t)) != cudaSuccess) return -1;
        ctx->d_targets_cap = n_targets;
    }

    if (t_concat_len > 0) {
        if (cudaMemcpy(ctx->d_t_concat, t_concat, (size_t)t_concat_len, cudaMemcpyHostToDevice) != cudaSuccess) return -1;
    }
    if (cudaMemcpy(ctx->d_t_offsets, t_offsets, (size_t)n_targets * sizeof(uint64_t), cudaMemcpyHostToDevice) != cudaSuccess) return -1;
    if (cudaMemcpy(ctx->d_t_lens, t_lens, (size_t)n_targets * sizeof(uint32_t), cudaMemcpyHostToDevice) != cudaSuccess) return -1;
    return 0;
}

EXPORT int32_t fasta3_cuda_score_queries(
    void *vctx,
    const uint8_t *q_concat,
    uint64_t q_concat_len,
    const uint64_t *q_offsets,
    const uint32_t *q_lens,
    uint32_t n_queries,
    int32_t gap_first,
    int32_t gap_ext,
    int32_t *out_scores)
{
    Fasta3CudaCtx *ctx = (Fasta3CudaCtx *)vctx;
    if (!ctx) return -1;
    if (n_queries == 0 || ctx->n_targets == 0) return 0;
    cudaSetDevice(ctx->dev_id);

    if (ensure_buf((void **)&ctx->d_q_concat, &ctx->d_q_concat_cap, q_concat_len) != 0) return -1;
    uint64_t total_pairs = (uint64_t)n_queries * (uint64_t)ctx->n_targets;
    if (ensure_buf((void **)&ctx->d_scores, &ctx->d_scores_cap, total_pairs * sizeof(int32_t)) != 0) return -1;

    if (q_concat_len > 0) {
        if (cudaMemcpy(ctx->d_q_concat, q_concat, (size_t)q_concat_len, cudaMemcpyHostToDevice) != cudaSuccess) return -1;
    }

    const uint32_t warps_per_block = 4u;
    const uint32_t threads_per_block = warps_per_block * 32u;

    /* Helper to launch multi-pass over a target slice [t_start, t_end) with bounded strip VRAM. */
    auto launch_multi = [&](const uint8_t *d_q, uint32_t qlen, uint32_t t_start, uint32_t t_end,
                            uint32_t slice_max_tlen, int32_t *d_out_row) -> int {
        if (t_start >= t_end) return 0;
        uint32_t count = t_end - t_start;
        uint32_t stride = (slice_max_tlen > 0) ? slice_max_tlen : 1u;
        uint64_t budget_bytes = 96ull * 1024ull * 1024ull;
        uint64_t max_warps = budget_bytes / ((uint64_t)stride * sizeof(int2));
        if (max_warps < warps_per_block) max_warps = warps_per_block;
        uint64_t target_warps = (uint64_t)ctx->sm_count * 48ull;
        if (target_warps > max_warps) target_warps = max_warps;
        if (target_warps > count) target_warps = count;
        uint32_t blocks = (uint32_t)((target_warps + warps_per_block - 1u) / warps_per_block);
        if (blocks == 0) blocks = 1;
        uint64_t num_warps = (uint64_t)blocks * warps_per_block;
        uint64_t need_strip_bytes = num_warps * (uint64_t)stride * sizeof(int2);
        if (ensure_buf((void **)&ctx->d_strip, &ctx->d_strip_cap, need_strip_bytes) != 0) return -1;

        sw_warp_multi_pass_kernel<16><<<blocks, threads_per_block>>>(
            ctx->d_mat_padded, d_q, qlen,
            ctx->d_t_concat, ctx->d_t_offsets, ctx->d_t_lens,
            t_start, t_end,
            gap_first, gap_ext, ctx->d_strip, stride, d_out_row);
        return 0;
    };

    for (uint32_t qi = 0; qi < n_queries; ++qi) {
        const uint32_t qlen = q_lens[qi];
        const uint8_t *d_q = ctx->d_q_concat + q_offsets[qi];
        int32_t *d_out_row = ctx->d_scores + (uint64_t)qi * (uint64_t)ctx->n_targets;

        if (qlen <= 256u) {
            uint32_t blocks = (ctx->n_targets + warps_per_block - 1u) / warps_per_block;
            sw_warp_single_pass_kernel<8><<<blocks, threads_per_block>>>(
                ctx->d_mat_padded, d_q, qlen,
                ctx->d_t_concat, ctx->d_t_offsets, ctx->d_t_lens, ctx->n_targets,
                gap_first, gap_ext, d_out_row);
        } else if (qlen <= 512u) {
            uint32_t blocks = (ctx->n_targets + warps_per_block - 1u) / warps_per_block;
            sw_warp_single_pass_kernel<16><<<blocks, threads_per_block>>>(
                ctx->d_mat_padded, d_q, qlen,
                ctx->d_t_concat, ctx->d_t_offsets, ctx->d_t_lens, ctx->n_targets,
                gap_first, gap_ext, d_out_row);
        } else if (ctx->targets_sorted && ctx->split_short > 0 && ctx->split_short < ctx->n_targets) {
            if (launch_multi(d_q, qlen, 0u, ctx->split_short, ctx->max_tlen_short, d_out_row) != 0) return -1;
            if (launch_multi(d_q, qlen, ctx->split_short, ctx->n_targets, ctx->max_tlen, d_out_row) != 0) return -1;
        } else {
            if (launch_multi(d_q, qlen, 0u, ctx->n_targets, ctx->max_tlen, d_out_row) != 0) return -1;
        }
    }

    if (cudaGetLastError() != cudaSuccess) return -1;
    if (cudaDeviceSynchronize() != cudaSuccess) return -1;
    if (cudaMemcpy(out_scores, ctx->d_scores, (size_t)total_pairs * sizeof(int32_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
        return -1;
    }
    return 0;
}

EXPORT int32_t fasta3_cuda_score_banded(
    void *vctx,
    const uint8_t *q,
    uint32_t qlen,
    const Fasta3CudaBandedTask *tasks,
    uint32_t n_tasks,
    int32_t gap_first,
    int32_t gap_ext,
    int32_t *out_scores)
{
    Fasta3CudaCtx *ctx = (Fasta3CudaCtx *)vctx;
    if (!ctx) return -1;
    if (n_tasks == 0) return 0;
    cudaSetDevice(ctx->dev_id);

    if (ensure_buf((void **)&ctx->d_q_concat, &ctx->d_q_concat_cap, (uint64_t)qlen) != 0) return -1;
    if (n_tasks > ctx->d_btasks_cap) {
        if (ctx->d_btasks) cudaFree(ctx->d_btasks);
        ctx->d_btasks = nullptr;
        ctx->d_btasks_cap = 0;
        if (cudaMalloc(&ctx->d_btasks, (size_t)n_tasks * sizeof(Fasta3CudaBandedTask)) != cudaSuccess) return -1;
        ctx->d_btasks_cap = n_tasks;
    }
    if (ensure_buf((void **)&ctx->d_scores, &ctx->d_scores_cap, (uint64_t)n_tasks * sizeof(int32_t)) != 0) return -1;

    if (qlen > 0) {
        if (cudaMemcpy(ctx->d_q_concat, q, (size_t)qlen, cudaMemcpyHostToDevice) != cudaSuccess) return -1;
    }
    if (cudaMemcpy(ctx->d_btasks, tasks, (size_t)n_tasks * sizeof(Fasta3CudaBandedTask), cudaMemcpyHostToDevice) != cudaSuccess) return -1;

    uint32_t threads = 128u;
    uint32_t blocks = (n_tasks + threads - 1u) / threads;
    sw_banded_kernel<<<blocks, threads>>>(
        ctx->d_mat_padded,
        ctx->d_q_concat, (int32_t)qlen,
        ctx->d_t_concat, ctx->d_t_offsets, ctx->d_t_lens,
        ctx->d_btasks, n_tasks,
        gap_first, gap_ext, ctx->d_scores);

    if (cudaGetLastError() != cudaSuccess) return -1;
    if (cudaDeviceSynchronize() != cudaSuccess) return -1;
    if (cudaMemcpy(out_scores, ctx->d_scores, (size_t)n_tasks * sizeof(int32_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
        return -1;
    }
    return 0;
}

} /* extern "C" */
