#include "../include/pear_fast_cuda.h"

#include <cuda_runtime.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define EXPORT __attribute__((visibility("default")))

#define PEAR_LUT_SIZE (PEAR_LUT_DIM * PEAR_LUT_DIM)
#define WARPS_PER_BLOCK 8
#define THREADS_PER_BLOCK (WARPS_PER_BLOCK * 32)
#define SHMEM_MAX_LEN 512

struct PearCudaCtx {
    int32_t device_id;
    cudaStream_t stream;

    int32_t *d_score_match_lut;
    int32_t *d_score_mismatch_lut;
    int32_t *d_oes_match_lut;
    int32_t *d_oes_mismatch_lut;
    int64_t *d_oes_crit;
    int32_t crit_cap;
    int32_t score_n_val;
    int32_t oes_n_val;

    uint8_t *d_r1_seq;
    uint8_t *d_r1_qual;
    size_t r1_byte_cap;

    uint8_t *d_r2_seq;
    uint8_t *d_r2_qual;
    size_t r2_byte_cap;

    uint32_t *d_r1_off;
    uint32_t *d_r1_len;
    uint32_t *d_r2_off;
    uint32_t *d_r2_len;
    PearCudaPairOut *d_out;
    size_t pair_cap;
};

static inline __device__ int64_t gpu_eval_exact_score(
    const uint8_t *a, const uint8_t *qa,
    const uint8_t *b, const uint8_t *qb,
    uint32_t ovl,
    const int32_t * __restrict__ match_lut,
    const int32_t * __restrict__ mismatch_lut,
    int32_t n_val)
{
    int64_t acc = 0;
    for (uint32_t k = 0; k < ovl; ++k) {
        uint8_t ca = a[k];
        uint8_t cb = b[k];
        if ((ca | cb) & 0x80u) {
            acc += (int64_t)n_val;
        } else {
            uint32_t idx = (uint32_t)qa[k] * PEAR_LUT_DIM + (uint32_t)qb[k];
            acc += (ca == cb) ? (int64_t)match_lut[idx] : (int64_t)mismatch_lut[idx];
        }
    }
    return acc;
}

static inline __device__ void gpu_count_match_n(
    const uint8_t *a, const uint8_t *b, uint32_t ovl,
    uint32_t *out_matches, uint32_t *out_n)
{
    uint32_t m = 0;
    uint32_t n = 0;
    uint32_t k = 0;
    /* 4-byte SWAR loop (unaligned-safe via byte loads merged or aligned when possible) */
    for (; k + 4u <= ovl; k += 4u) {
        uint32_t wa = (uint32_t)a[k] | ((uint32_t)a[k + 1] << 8) |
                      ((uint32_t)a[k + 2] << 16) | ((uint32_t)a[k + 3] << 24);
        uint32_t wb = (uint32_t)b[k] | ((uint32_t)b[k + 1] << 8) |
                      ((uint32_t)b[k + 2] << 16) | ((uint32_t)b[k + 3] << 24);
        uint32_t nmask = (wa | wb) & 0x80808080u;
        if (nmask) {
            n += (uint32_t)__popc(nmask);
        }
        uint32_t x = wa ^ wb;
        uint32_t neq = (x | (x >> 1)) & 0x01010101u;
        uint32_t not_match = neq | (nmask >> 7);
        m += 4u - (uint32_t)__popc(not_match);
    }
    for (; k < ovl; ++k) {
        uint8_t ca = a[k];
        uint8_t cb = b[k];
        if ((ca | cb) & 0x80u) {
            n++;
        } else if (ca == cb) {
            m++;
        }
    }
    *out_matches = m;
    *out_n = n;
}

/* 1 warp (32 lanes) per read pair: fast shared-memory cache for <= 512 bp reads,
 * exact fallback to global memory for > 512 bp reads.
 * Canonical tie-breaking (identical to CPU scalar/AVX2/AVX-512):
 *   highest exact fixed-point i64 score, then smallest canonical offset index. */
__global__ void pear_align_warp_kernel(
    int32_t n_pairs,
    const uint8_t * __restrict__ r1_seq_all,
    const uint8_t * __restrict__ r1_qual_all,
    const uint32_t * __restrict__ r1_off,
    const uint32_t * __restrict__ r1_len,
    const uint8_t * __restrict__ r2_seq_all,
    const uint8_t * __restrict__ r2_qual_all,
    const uint32_t * __restrict__ r2_off,
    const uint32_t * __restrict__ r2_len,
    const int32_t * __restrict__ score_match_lut,
    const int32_t * __restrict__ score_mismatch_lut,
    const int32_t * __restrict__ oes_match_lut,
    const int32_t * __restrict__ oes_mismatch_lut,
    int32_t score_n_val,
    int32_t oes_n_val,
    const int64_t * __restrict__ oes_crit_scaled,
    PearCudaParams params,
    PearCudaPairOut * __restrict__ out_pairs)
{
    int32_t warp_in_block = threadIdx.x >> 5;
    int32_t lane = threadIdx.x & 31;
    int32_t pair_idx = (int32_t)(blockIdx.x * WARPS_PER_BLOCK + warp_in_block);
    if (pair_idx >= n_pairs) return;

    __shared__ uint8_t s_r1_seq[WARPS_PER_BLOCK][SHMEM_MAX_LEN];
    __shared__ uint8_t s_r1_qual[WARPS_PER_BLOCK][SHMEM_MAX_LEN];
    __shared__ uint8_t s_r2_seq[WARPS_PER_BLOCK][SHMEM_MAX_LEN];
    __shared__ uint8_t s_r2_qual[WARPS_PER_BLOCK][SHMEM_MAX_LEN];

    uint32_t n = r1_len[pair_idx];
    uint32_t m = r2_len[pair_idx];
    uint32_t off1 = r1_off[pair_idx];
    uint32_t off2 = r2_off[pair_idx];

    uint32_t min_ovl = (params.min_overlap > 1) ? (uint32_t)params.min_overlap : 1u;
    if (n < min_ovl || m < min_ovl) {
        if (lane == 0) {
            out_pairs[pair_idx] = {0, 0, 0, 0};
        }
        return;
    }

    const uint8_t *r1s = r1_seq_all + off1;
    const uint8_t *r1q = r1_qual_all + off1;
    const uint8_t *r2s = r2_seq_all + off2;
    const uint8_t *r2q = r2_qual_all + off2;

    if (n <= SHMEM_MAX_LEN && m <= SHMEM_MAX_LEN) {
        for (uint32_t i = lane; i < n; i += 32) {
            s_r1_seq[warp_in_block][i] = r1s[i];
            s_r1_qual[warp_in_block][i] = r1q[i];
        }
        for (uint32_t i = lane; i < m; i += 32) {
            s_r2_seq[warp_in_block][i] = r2s[i];
            s_r2_qual[warp_in_block][i] = r2q[i];
        }
        __syncwarp();
        r1s = s_r1_seq[warp_in_block];
        r1q = s_r1_qual[warp_in_block];
        r2s = s_r2_seq[warp_in_block];
        r2q = s_r2_qual[warp_in_block];
    }

    uint32_t max_normal = (n < m) ? n : m;
    uint32_t n_normal = max_normal - min_ovl + 1u;
    uint32_t n_rt = (m > min_ovl) ? (m - min_ovl) : 0u;
    uint32_t total_offs = n_normal + n_rt;

    uint32_t min_asm = (params.min_asm_len > 0) ? (uint32_t)params.min_asm_len : 0u;
    uint32_t max_asm = (params.max_asm_len > 0) ? (uint32_t)params.max_asm_len : 0u;

    /* Count low-Q (<15) bases across warp for provably exact upper bound */
    uint32_t low_q_cnt = 0;
    if (params.score_method != 3) {
        uint32_t local_lq = 0;
        for (uint32_t i = lane; i < n; i += 32) local_lq += (r1q[i] < 15u);
        for (uint32_t i = lane; i < m; i += 32) local_lq += (r2q[i] < 15u);
        for (int mask = 16; mask > 0; mask >>= 1) {
            local_lq += __shfl_xor_sync(0xFFFFFFFFu, local_lq, mask);
        }
        low_q_cnt = local_lq;
    }

    const int64_t SCALE = 1000000000LL;
    const int64_t HIGH_MM_PEN = 930000000LL;
    const int64_t n_val64 = (int64_t)score_n_val;

    /* Pass 1: find a strong warp-wide seed score from the highest-UB offset */
    int64_t lane_max_ub = INT64_MIN;
    uint32_t lane_seed_idx = 0xFFFFFFFFu;

    for (uint32_t idx = lane; idx < total_offs; idx += 32) {
        uint32_t pos1, pos2, ovl, alen;
        if (idx < n_normal) {
            ovl = min_ovl + idx;
            pos1 = n - ovl;
            pos2 = 0;
            alen = n + m - ovl;
        } else {
            uint32_t shift = (idx - n_normal) + 1u;
            uint32_t rem = m - shift;
            ovl = (n < rem) ? n : rem;
            pos1 = 0;
            pos2 = shift;
            alen = ovl;
        }
        if ((min_asm && alen < min_asm) || (max_asm && alen > max_asm)) {
            continue;
        }
        uint32_t matches = 0, n_cols = 0;
        gpu_count_match_n(r1s + pos1, r2s + pos2, ovl, &matches, &n_cols);
        uint32_t mm = ovl - matches - n_cols;
        int64_t ub;
        if (params.score_method == 3) {
            ub = ((int64_t)matches - (int64_t)mm) * SCALE + (int64_t)n_cols * n_val64;
        } else {
            uint32_t high_mm = (mm > low_q_cnt) ? (mm - low_q_cnt) : 0u;
            ub = (int64_t)matches * SCALE + (int64_t)n_cols * n_val64 - (int64_t)high_mm * HIGH_MM_PEN;
        }
        if (ub > lane_max_ub || (ub == lane_max_ub && idx < lane_seed_idx)) {
            lane_max_ub = ub;
            lane_seed_idx = idx;
        }
    }

    /* Warp reduction for global seed_idx */
    int64_t best_ub = lane_max_ub;
    uint32_t seed_idx = lane_seed_idx;
    for (int offset = 16; offset > 0; offset >>= 1) {
        int64_t other_ub = __shfl_down_sync(0xFFFFFFFFu, best_ub, offset);
        uint32_t other_idx = __shfl_down_sync(0xFFFFFFFFu, seed_idx, offset);
        if (other_idx != 0xFFFFFFFFu) {
            if (seed_idx == 0xFFFFFFFFu || other_ub > best_ub ||
                (other_ub == best_ub && other_idx < seed_idx)) {
                best_ub = other_ub;
                seed_idx = other_idx;
            }
        }
    }
    seed_idx = __shfl_sync(0xFFFFFFFFu, seed_idx, 0);
    best_ub = __shfl_sync(0xFFFFFFFFu, best_ub, 0);

    if (seed_idx == 0xFFFFFFFFu) {
        if (lane == 0) {
            out_pairs[pair_idx] = {0, 0, 0, 0};
        }
        return;
    }

    uint32_t win_idx = seed_idx;
    int64_t win_score = best_ub;

    if (params.score_method != 3) {
        /* Compute exact score of seed_idx on lane 0 and broadcast */
        int64_t seed_score = INT64_MIN;
        if (lane == 0) {
            uint32_t pos1, pos2, ovl;
            if (seed_idx < n_normal) {
                ovl = min_ovl + seed_idx;
                pos1 = n - ovl;
                pos2 = 0;
            } else {
                uint32_t shift = (seed_idx - n_normal) + 1u;
                uint32_t rem = m - shift;
                ovl = (n < rem) ? n : rem;
                pos1 = 0;
                pos2 = shift;
            }
            seed_score = gpu_eval_exact_score(r1s + pos1, r1q + pos1,
                                              r2s + pos2, r2q + pos2,
                                              ovl,
                                              score_match_lut, score_mismatch_lut,
                                              score_n_val);
        }
        seed_score = __shfl_sync(0xFFFFFFFFu, seed_score, 0);

        /* Pass 2: each lane checks only offsets whose UB >= seed_score */
        int64_t lane_best = seed_score;
        uint32_t lane_idx = seed_idx;
        for (uint32_t idx = lane; idx < total_offs; idx += 32) {
            if (idx == seed_idx) continue;
            uint32_t pos1, pos2, ovl, alen;
            if (idx < n_normal) {
                ovl = min_ovl + idx;
                pos1 = n - ovl;
                pos2 = 0;
                alen = n + m - ovl;
            } else {
                uint32_t shift = (idx - n_normal) + 1u;
                uint32_t rem = m - shift;
                ovl = (n < rem) ? n : rem;
                pos1 = 0;
                pos2 = shift;
                alen = ovl;
            }
            if ((min_asm && alen < min_asm) || (max_asm && alen > max_asm)) {
                continue;
            }
            uint32_t matches = 0, n_cols = 0;
            gpu_count_match_n(r1s + pos1, r2s + pos2, ovl, &matches, &n_cols);
            uint32_t mm = ovl - matches - n_cols;
            uint32_t high_mm = (mm > low_q_cnt) ? (mm - low_q_cnt) : 0u;
            int64_t ub = (int64_t)matches * SCALE + (int64_t)n_cols * n_val64 - (int64_t)high_mm * HIGH_MM_PEN;
            if (ub < lane_best || (ub == lane_best && idx > lane_idx)) {
                continue;
            }
            int64_t s = gpu_eval_exact_score(r1s + pos1, r1q + pos1,
                                             r2s + pos2, r2q + pos2,
                                             ovl,
                                             score_match_lut, score_mismatch_lut,
                                             score_n_val);
            if (s > lane_best || (s == lane_best && idx < lane_idx)) {
                lane_best = s;
                lane_idx = idx;
            }
        }

        /* Warp reduction for exact winner */
        win_score = lane_best;
        win_idx = lane_idx;
        for (int offset = 16; offset > 0; offset >>= 1) {
            int64_t other_s = __shfl_down_sync(0xFFFFFFFFu, win_score, offset);
            uint32_t other_i = __shfl_down_sync(0xFFFFFFFFu, win_idx, offset);
            if (other_s > win_score || (other_s == win_score && other_i < win_idx)) {
                win_score = other_s;
                win_idx = other_i;
            }
        }
    }

    if (lane == 0) {
        uint32_t pos1, pos2, ovl;
        if (win_idx < n_normal) {
            ovl = min_ovl + win_idx;
            pos1 = n - ovl;
            pos2 = 0;
        } else {
            uint32_t shift = (win_idx - n_normal) + 1u;
            uint32_t rem = m - shift;
            ovl = (n < rem) ? n : rem;
            pos1 = 0;
            pos2 = shift;
        }

        int32_t passed = (win_score > 0) ? 1 : 0;
        if (params.p_test_enabled) {
            int64_t best_oes = (params.score_method == 1)
                ? win_score
                : gpu_eval_exact_score(r1s + pos1, r1q + pos1,
                                       r2s + pos2, r2q + pos2,
                                       ovl,
                                       oes_match_lut, oes_mismatch_lut,
                                       oes_n_val);
            uint32_t l_min = (params.test_method == 2) ? ovl : min_ovl;
            if ((int32_t)l_min >= params.crit_len) {
                l_min = (uint32_t)(params.crit_len - 1);
            }
            passed = (best_oes > oes_crit_scaled[l_min]) ? 1 : 0;
        }

        out_pairs[pair_idx].best_pos1 = (int32_t)pos1;
        out_pairs[pair_idx].best_pos2 = (int32_t)pos2;
        out_pairs[pair_idx].best_ovl = (int32_t)ovl;
        out_pairs[pair_idx].assembled = passed;
    }
}

extern "C" {

EXPORT int32_t pear_cuda_abi_version(void) {
    return PEAR_CUDA_ABI_VERSION;
}

EXPORT int32_t pear_cuda_device_count(void) {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess) {
        return 0;
    }
    return count;
}

EXPORT int32_t pear_cuda_device_info(int32_t device_id,
                                     char *name_out,
                                     int32_t name_cap,
                                     int32_t *cc_major,
                                     int32_t *cc_minor,
                                     uint64_t *vram_bytes) {
    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, device_id) != cudaSuccess) {
        return -1;
    }
    if (name_out && name_cap > 0) {
        strncpy(name_out, prop.name, (size_t)name_cap - 1);
        name_out[name_cap - 1] = '\0';
    }
    if (cc_major) *cc_major = prop.major;
    if (cc_minor) *cc_minor = prop.minor;
    if (vram_bytes) *vram_bytes = (uint64_t)prop.totalGlobalMem;
    return 0;
}

EXPORT void *pear_cuda_create(int32_t device_id) {
    if (cudaSetDevice(device_id) != cudaSuccess) {
        return nullptr;
    }
    PearCudaCtx *ctx = (PearCudaCtx *)calloc(1, sizeof(PearCudaCtx));
    if (!ctx) return nullptr;
    ctx->device_id = device_id;
    if (cudaStreamCreateWithFlags(&ctx->stream, cudaStreamNonBlocking) != cudaSuccess) {
        free(ctx);
        return nullptr;
    }
    size_t lut_bytes = PEAR_LUT_SIZE * sizeof(int32_t);
    if (cudaMalloc(&ctx->d_score_match_lut, lut_bytes) != cudaSuccess ||
        cudaMalloc(&ctx->d_score_mismatch_lut, lut_bytes) != cudaSuccess ||
        cudaMalloc(&ctx->d_oes_match_lut, lut_bytes) != cudaSuccess ||
        cudaMalloc(&ctx->d_oes_mismatch_lut, lut_bytes) != cudaSuccess) {
        pear_cuda_destroy(ctx);
        return nullptr;
    }
    return ctx;
}

EXPORT void pear_cuda_destroy(void *vctx) {
    if (!vctx) return;
    PearCudaCtx *ctx = (PearCudaCtx *)vctx;
    cudaSetDevice(ctx->device_id);
    if (ctx->d_score_match_lut) cudaFree(ctx->d_score_match_lut);
    if (ctx->d_score_mismatch_lut) cudaFree(ctx->d_score_mismatch_lut);
    if (ctx->d_oes_match_lut) cudaFree(ctx->d_oes_match_lut);
    if (ctx->d_oes_mismatch_lut) cudaFree(ctx->d_oes_mismatch_lut);
    if (ctx->d_oes_crit) cudaFree(ctx->d_oes_crit);
    if (ctx->d_r1_seq) cudaFree(ctx->d_r1_seq);
    if (ctx->d_r1_qual) cudaFree(ctx->d_r1_qual);
    if (ctx->d_r2_seq) cudaFree(ctx->d_r2_seq);
    if (ctx->d_r2_qual) cudaFree(ctx->d_r2_qual);
    if (ctx->d_r1_off) cudaFree(ctx->d_r1_off);
    if (ctx->d_r1_len) cudaFree(ctx->d_r1_len);
    if (ctx->d_r2_off) cudaFree(ctx->d_r2_off);
    if (ctx->d_r2_len) cudaFree(ctx->d_r2_len);
    if (ctx->d_out) cudaFree(ctx->d_out);
    if (ctx->stream) cudaStreamDestroy(ctx->stream);
    free(ctx);
}

EXPORT int32_t pear_cuda_set_tables(void *vctx,
                                    const int32_t *score_match_lut,
                                    const int32_t *score_mismatch_lut,
                                    const int32_t *oes_match_lut,
                                    const int32_t *oes_mismatch_lut,
                                    int32_t score_n_val,
                                    int32_t oes_n_val,
                                    const int64_t *oes_crit_scaled,
                                    int32_t crit_len) {
    if (!vctx || crit_len <= 0) return -1;
    PearCudaCtx *ctx = (PearCudaCtx *)vctx;
    if (cudaSetDevice(ctx->device_id) != cudaSuccess) return -2;

    size_t lut_bytes = PEAR_LUT_SIZE * sizeof(int32_t);
    if (cudaMemcpyAsync(ctx->d_score_match_lut, score_match_lut, lut_bytes, cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess ||
        cudaMemcpyAsync(ctx->d_score_mismatch_lut, score_mismatch_lut, lut_bytes, cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess ||
        cudaMemcpyAsync(ctx->d_oes_match_lut, oes_match_lut, lut_bytes, cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess ||
        cudaMemcpyAsync(ctx->d_oes_mismatch_lut, oes_mismatch_lut, lut_bytes, cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess) {
        return -3;
    }

    if (crit_len > ctx->crit_cap) {
        if (ctx->d_oes_crit) cudaFree(ctx->d_oes_crit);
        ctx->d_oes_crit = nullptr;
        ctx->crit_cap = 0;
        if (cudaMalloc(&ctx->d_oes_crit, (size_t)crit_len * sizeof(int64_t)) != cudaSuccess) {
            return -4;
        }
        ctx->crit_cap = crit_len;
    }
    if (cudaMemcpyAsync(ctx->d_oes_crit, oes_crit_scaled, (size_t)crit_len * sizeof(int64_t), cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess) {
        return -5;
    }
    ctx->score_n_val = score_n_val;
    ctx->oes_n_val = oes_n_val;
    if (cudaStreamSynchronize(ctx->stream) != cudaSuccess) return -6;
    return 0;
}

EXPORT int32_t pear_cuda_align_batch(void *vctx,
                                     int32_t n_pairs,
                                     const uint8_t *r1_seq,
                                     const uint8_t *r1_qual,
                                     const uint32_t *r1_off,
                                     const uint32_t *r1_len,
                                     uint64_t r1_total_bytes,
                                     const uint8_t *r2_seq,
                                     const uint8_t *r2_qual,
                                     const uint32_t *r2_off,
                                     const uint32_t *r2_len,
                                     uint64_t r2_total_bytes,
                                     const PearCudaParams *params,
                                     PearCudaPairOut *out_pairs) {
    if (!vctx || !params || n_pairs < 0) return -1;
    if (n_pairs == 0) return 0;

    PearCudaCtx *ctx = (PearCudaCtx *)vctx;
    if (cudaSetDevice(ctx->device_id) != cudaSuccess) return -2;

    size_t r1_need = (r1_total_bytes > 0) ? (size_t)r1_total_bytes : 1;
    size_t r2_need = (r2_total_bytes > 0) ? (size_t)r2_total_bytes : 1;
    size_t p_need = (size_t)n_pairs;

    if (r1_need > ctx->r1_byte_cap) {
        if (ctx->d_r1_seq) cudaFree(ctx->d_r1_seq);
        if (ctx->d_r1_qual) cudaFree(ctx->d_r1_qual);
        ctx->d_r1_seq = nullptr;
        ctx->d_r1_qual = nullptr;
        ctx->r1_byte_cap = 0;
        size_t alloc = r1_need + (r1_need >> 2) + 4096;
        if (cudaMalloc(&ctx->d_r1_seq, alloc) != cudaSuccess ||
            cudaMalloc(&ctx->d_r1_qual, alloc) != cudaSuccess) {
            return -3;
        }
        ctx->r1_byte_cap = alloc;
    }

    if (r2_need > ctx->r2_byte_cap) {
        if (ctx->d_r2_seq) cudaFree(ctx->d_r2_seq);
        if (ctx->d_r2_qual) cudaFree(ctx->d_r2_qual);
        ctx->d_r2_seq = nullptr;
        ctx->d_r2_qual = nullptr;
        ctx->r2_byte_cap = 0;
        size_t alloc = r2_need + (r2_need >> 2) + 4096;
        if (cudaMalloc(&ctx->d_r2_seq, alloc) != cudaSuccess ||
            cudaMalloc(&ctx->d_r2_qual, alloc) != cudaSuccess) {
            return -4;
        }
        ctx->r2_byte_cap = alloc;
    }

    if (p_need > ctx->pair_cap) {
        if (ctx->d_r1_off) cudaFree(ctx->d_r1_off);
        if (ctx->d_r1_len) cudaFree(ctx->d_r1_len);
        if (ctx->d_r2_off) cudaFree(ctx->d_r2_off);
        if (ctx->d_r2_len) cudaFree(ctx->d_r2_len);
        if (ctx->d_out) cudaFree(ctx->d_out);
        ctx->d_r1_off = nullptr;
        ctx->d_r1_len = nullptr;
        ctx->d_r2_off = nullptr;
        ctx->d_r2_len = nullptr;
        ctx->d_out = nullptr;
        ctx->pair_cap = 0;
        size_t alloc = p_need + (p_need >> 2) + 1024;
        if (cudaMalloc(&ctx->d_r1_off, alloc * sizeof(uint32_t)) != cudaSuccess ||
            cudaMalloc(&ctx->d_r1_len, alloc * sizeof(uint32_t)) != cudaSuccess ||
            cudaMalloc(&ctx->d_r2_off, alloc * sizeof(uint32_t)) != cudaSuccess ||
            cudaMalloc(&ctx->d_r2_len, alloc * sizeof(uint32_t)) != cudaSuccess ||
            cudaMalloc(&ctx->d_out, alloc * sizeof(PearCudaPairOut)) != cudaSuccess) {
            return -5;
        }
        ctx->pair_cap = alloc;
    }

    if (r1_total_bytes > 0) {
        if (cudaMemcpyAsync(ctx->d_r1_seq, r1_seq, (size_t)r1_total_bytes, cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess ||
            cudaMemcpyAsync(ctx->d_r1_qual, r1_qual, (size_t)r1_total_bytes, cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess) {
            return -6;
        }
    }
    if (r2_total_bytes > 0) {
        if (cudaMemcpyAsync(ctx->d_r2_seq, r2_seq, (size_t)r2_total_bytes, cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess ||
            cudaMemcpyAsync(ctx->d_r2_qual, r2_qual, (size_t)r2_total_bytes, cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess) {
            return -7;
        }
    }
    if (cudaMemcpyAsync(ctx->d_r1_off, r1_off, p_need * sizeof(uint32_t), cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess ||
        cudaMemcpyAsync(ctx->d_r1_len, r1_len, p_need * sizeof(uint32_t), cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess ||
        cudaMemcpyAsync(ctx->d_r2_off, r2_off, p_need * sizeof(uint32_t), cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess ||
        cudaMemcpyAsync(ctx->d_r2_len, r2_len, p_need * sizeof(uint32_t), cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess) {
        return -8;
    }

    int32_t blocks = (n_pairs + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
    pear_align_warp_kernel<<<blocks, THREADS_PER_BLOCK, 0, ctx->stream>>>(
        n_pairs,
        ctx->d_r1_seq, ctx->d_r1_qual, ctx->d_r1_off, ctx->d_r1_len,
        ctx->d_r2_seq, ctx->d_r2_qual, ctx->d_r2_off, ctx->d_r2_len,
        ctx->d_score_match_lut, ctx->d_score_mismatch_lut,
        ctx->d_oes_match_lut, ctx->d_oes_mismatch_lut,
        ctx->score_n_val, ctx->oes_n_val,
        ctx->d_oes_crit,
        *params,
        ctx->d_out);

    if (cudaGetLastError() != cudaSuccess) {
        return -9;
    }
    if (cudaMemcpyAsync(out_pairs, ctx->d_out, p_need * sizeof(PearCudaPairOut), cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess) {
        return -10;
    }
    if (cudaStreamSynchronize(ctx->stream) != cudaSuccess) {
        return -11;
    }
    return 0;
}

} /* extern "C" */
