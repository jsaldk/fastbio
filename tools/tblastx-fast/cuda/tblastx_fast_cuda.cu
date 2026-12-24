#include "../include/tblastx_fast_cuda.h"
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define EXPORT __attribute__((visibility("default")))

/* 2 warps * 8192 uint16_t = 32 KB shared memory per block -> high occupancy on sm_75..sm_120 */
#define WARPS_PER_BLOCK 2
#define THREADS_PER_BLOCK (WARPS_PER_BLOCK * 32)
#define DIAG_MASK (TBLASTX_DIAG_SIZE - 1u)

__constant__ int8_t d_mat[26 * 26];

struct CudaCtx {
    int dev_id;
    cudaStream_t stream;

    uint8_t *d_q_concat;
    size_t   cap_q_concat;
    uint32_t q_concat_len;

    TblastxQueryBlockMeta *d_blocks;
    size_t   cap_blocks;
    uint32_t num_blocks;

    uint32_t *d_offsets;
    size_t    cap_offsets;

    uint16_t *d_entries;
    size_t    cap_entries;

    uint32_t *d_bitsets;
    size_t    cap_bitsets;

    uint32_t word_size;
    uint32_t table_size;
    uint32_t bitset_words;

    uint8_t *d_s_concat;
    size_t   cap_s_concat;

    TblastxSubjTileMeta *d_s_tiles;
    size_t   cap_s_tiles;

    TblastxRawHsp *d_out_hsps;
    size_t   cap_out_hsps;

    uint32_t *d_counters; /* [0] = count, [1] = overflow */
};

static int ensure_buf(void **ptr, size_t *cap, size_t need) {
    if (need == 0) need = 16;
    if (*cap >= need) return 0;
    if (*ptr) {
        cudaFree(*ptr);
        *ptr = nullptr;
        *cap = 0;
    }
    size_t alloc = need + (need >> 2);
    if (cudaMalloc(ptr, alloc) != cudaSuccess) return -1;
    *cap = alloc;
    return 0;
}

__device__ __forceinline__ int extend_ungapped_dev(
    const uint8_t * __restrict__ q_concat,
    int32_t q_concat_len,
    const uint8_t * __restrict__ s_seq,
    int32_t s_len,
    int32_t q_pos,
    int32_t s_pos,
    int32_t word_size,
    int32_t prev_s_hit,
    int32_t xdrop_raw,
    int32_t min_score,
    uint32_t s_frame_idx,
    int32_t *out_ext_end_s,
    TblastxRawHsp * __restrict__ out_hsps,
    uint32_t max_hsps,
    uint32_t * __restrict__ d_counters) {
    int32_t w_run = 0;
    int32_t w_best = -1000000;
    int32_t anchor_off = word_size;
    for (int32_t k = 0; k < word_size; ++k) {
        int32_t sc = (int32_t)d_mat[(uint32_t)q_concat[q_pos + k] * 26u + (uint32_t)s_seq[s_pos + k]];
        w_run += sc;
        if (w_run > w_best) {
            w_best = w_run;
            anchor_off = k + 1;
        }
    }
    int32_t q_anchor = q_pos + anchor_off;
    int32_t s_anchor = s_pos + anchor_off;

    int32_t score = 0;
    int32_t best_left = 0;
    int32_t best_q_start = q_anchor;
    int32_t best_s_start = s_anchor;
    int32_t q = q_anchor - 1;
    int32_t s = s_anchor - 1;
    int32_t s_left_reached = s_anchor;
    while (q >= 0 && s >= 0) {
        int32_t sc = (int32_t)d_mat[(uint32_t)q_concat[q] * 26u + (uint32_t)s_seq[s]];
        if (sc == -128) break;
        s_left_reached = s;
        score += sc;
        if (score > best_left) {
            best_left = score;
            best_q_start = q;
            best_s_start = s;
        } else if (best_left - score >= xdrop_raw) {
            break;
        }
        --q;
        --s;
    }

    if (prev_s_hit >= 0 && s_left_reached > prev_s_hit + word_size - 1) {
        return 0;
    }

    int32_t best_total = best_left;
    int32_t best_q_end = q_anchor;
    int32_t best_s_end = s_anchor;
    score = best_left;
    q = q_anchor;
    s = s_anchor;
    int32_t s_right_reached = s_anchor;
    while (q < q_concat_len && s < s_len) {
        int32_t sc = (int32_t)d_mat[(uint32_t)q_concat[q] * 26u + (uint32_t)s_seq[s]];
        if (sc == -128) break;
        s_right_reached = s + 1;
        score += sc;
        if (score > best_total) {
            best_total = score;
            best_q_end = q + 1;
            best_s_end = s + 1;
        } else if (best_total - score >= xdrop_raw) {
            break;
        }
        ++q;
        ++s;
    }

    *out_ext_end_s = (s_right_reached > s_pos) ? (s_right_reached - 1) : s_pos;

    if (best_total >= min_score && best_q_end > best_q_start) {
        uint32_t idx = atomicAdd(&d_counters[0], 1u);
        if (idx < max_hsps) {
            out_hsps[idx].q_start = (uint32_t)best_q_start;
            out_hsps[idx].q_end = (uint32_t)best_q_end;
            out_hsps[idx].s_frame_idx = s_frame_idx;
            out_hsps[idx].s_start = (uint32_t)best_s_start;
            out_hsps[idx].s_end = (uint32_t)best_s_end;
            out_hsps[idx].score = best_total;
        } else {
            atomicAdd(&d_counters[1], 1u);
        }
    }
    return 1;
}

__global__ void tblastx_scan_warp_kernel(
    const uint8_t * __restrict__ q_concat,
    uint32_t q_concat_len,
    const TblastxQueryBlockMeta * __restrict__ blocks,
    uint32_t num_blocks,
    const uint32_t * __restrict__ all_offsets,
    const uint16_t * __restrict__ all_entries,
    const uint32_t * __restrict__ all_bitsets,
    const uint8_t * __restrict__ s_concat,
    const TblastxSubjTileMeta * __restrict__ s_tiles,
    uint32_t num_s_tiles,
    uint32_t word_size,
    int32_t window_size,
    int32_t xdrop_raw,
    int32_t min_score,
    TblastxRawHsp * __restrict__ out_hsps,
    uint32_t max_hsps,
    uint32_t * __restrict__ d_counters) {
    /* 2 warps * 8192 * 2 bytes = 32 KB shared memory per block */
    __shared__ uint16_t smem_diag[WARPS_PER_BLOCK][TBLASTX_DIAG_SIZE];

    const uint32_t warp_in_block = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint64_t total_warps = (uint64_t)gridDim.x * (uint64_t)WARPS_PER_BLOCK;
    const uint64_t total_tasks = (uint64_t)num_blocks * (uint64_t)num_s_tiles;

    uint16_t *diag = smem_diag[warp_in_block];
    uint32_t *diag32 = (uint32_t *)diag;

    const uint32_t base = (uint32_t)(window_size > 0 ? window_size : 0) + 16u;
    const uint32_t wsize_u = word_size;
    const uint32_t win_u = (uint32_t)(window_size > 0 ? window_size : 0);

    for (uint64_t task = (uint64_t)blockIdx.x * WARPS_PER_BLOCK + warp_in_block;
         task < total_tasks;
         task += total_warps) {
        uint32_t tile_idx = (uint32_t)(task / num_blocks);
        uint32_t b_idx    = (uint32_t)(task - (uint64_t)tile_idx * num_blocks);

        TblastxSubjTileMeta st = s_tiles[tile_idx];
        if (st.scan_end <= st.scan_start) continue;

        TblastxQueryBlockMeta blk = blocks[b_idx];
        const uint32_t *offsets = all_offsets + blk.off_base;
        const uint16_t *entries = all_entries + blk.ent_base;
        const uint32_t *bitset  = all_bitsets + blk.bitset_base;
        const uint8_t  *s_seq   = s_concat + st.s_off;

        /* Zero 8192 uint16_t entries (4096 uint32_t writes, 128 per lane) */
        for (uint32_t i = lane; i < (TBLASTX_DIAG_SIZE >> 1); i += 32u) {
            diag32[i] = 0u;
        }
        __syncwarp();

        uint32_t epoch = st.scan_start;

        for (uint32_t s_chunk = st.scan_start; s_chunk < st.scan_end; s_chunk += 32u) {
            if ((s_chunk + base) - epoch >= 16384u) {
                epoch += 8192u;
                for (uint32_t i = lane; i < TBLASTX_DIAG_SIZE; i += 32u) {
                    uint16_t v = diag[i];
                    uint32_t p = (uint32_t)(v >> 1);
                    if (p > 8192u) {
                        diag[i] = (uint16_t)(((p - 8192u) << 1) | (v & 1u));
                    } else {
                        diag[i] = 0u;
                    }
                }
                __syncwarp();
            }

            uint32_t my_s = s_chunk + lane;
            uint32_t my_w = 0xFFFFu;
            int active = 0;
            if (my_s < st.scan_end) {
                if (word_size == 3u) {
                    uint8_t a = s_seq[my_s];
                    uint8_t b = s_seq[my_s + 1u];
                    uint8_t c = s_seq[my_s + 2u];
                    if (a < 20u && b < 20u && c < 20u) {
                        my_w = (uint32_t)a * 400u + (uint32_t)b * 20u + (uint32_t)c;
                        active = (int)((bitset[my_w >> 5] >> (my_w & 31u)) & 1u);
                    }
                } else if (word_size == 2u) {
                    uint8_t a = s_seq[my_s];
                    uint8_t b = s_seq[my_s + 1u];
                    if (a < 20u && b < 20u) {
                        my_w = (uint32_t)a * 20u + (uint32_t)b;
                        active = (int)((bitset[my_w >> 5] >> (my_w & 31u)) & 1u);
                    }
                }
            }

            uint32_t mask = __ballot_sync(0xFFFFFFFFu, active);
            while (mask) {
                int bit = __ffs(mask) - 1;
                mask &= mask - 1u;
                uint32_t s_pos = s_chunk + (uint32_t)bit;
                uint32_t w = __shfl_sync(0xFFFFFFFFu, my_w, bit);
                uint32_t off_s = offsets[w];
                uint32_t off_e = offsets[w + 1u];

                uint32_t bs_rel = (s_pos + base) - epoch;
                uint16_t bs_sh  = (uint16_t)(bs_rel << 1);

                for (uint32_t k = off_s + lane; k < off_e; k += 32u) {
                    uint32_t q_local = (uint32_t)entries[k];
                    uint32_t d = (s_pos - q_local) & DIAG_MASK;
                    uint16_t prev = diag[d];
                    uint32_t prev_pos = (uint32_t)(prev >> 1);
                    uint32_t prev_flag = (uint32_t)(prev & 1u);

                    if (window_size > 0) {
                        if (prev_flag) {
                            if (bs_rel <= prev_pos) continue;
                            diag[d] = bs_sh;
                        } else {
                            uint32_t dist = bs_rel - prev_pos;
                            if (dist <= win_u) {
                                if (dist >= wsize_u) {
                                    int32_t ext_end_s = (int32_t)s_pos;
                                    int32_t prev_s = (int32_t)((prev_pos + epoch) - base);
                                    int connected = extend_ungapped_dev(
                                        q_concat, (int32_t)q_concat_len,
                                        s_seq, (int32_t)st.s_len,
                                        (int32_t)(blk.q_base + q_local), (int32_t)s_pos,
                                        (int32_t)word_size, prev_s, xdrop_raw, min_score,
                                        st.s_frame_idx, &ext_end_s, out_hsps, max_hsps, d_counters);
                                    if (connected) {
                                        uint32_t rel_end = ((uint32_t)ext_end_s + base) - epoch;
                                        if (rel_end > 32767u) rel_end = 32767u;
                                        diag[d] = (uint16_t)((rel_end << 1) | 1u);
                                    } else {
                                        diag[d] = bs_sh;
                                    }
                                }
                            } else {
                                diag[d] = bs_sh;
                            }
                        }
                    } else {
                        if (prev_flag && bs_rel <= prev_pos) continue;
                        int32_t ext_end_s = (int32_t)s_pos;
                        extend_ungapped_dev(
                            q_concat, (int32_t)q_concat_len,
                            s_seq, (int32_t)st.s_len,
                            (int32_t)(blk.q_base + q_local), (int32_t)s_pos,
                            (int32_t)word_size, -1, xdrop_raw, min_score,
                            st.s_frame_idx, &ext_end_s, out_hsps, max_hsps, d_counters);
                        uint32_t rel_end = ((uint32_t)ext_end_s + base) - epoch;
                        if (rel_end > 32767u) rel_end = 32767u;
                        diag[d] = (uint16_t)((rel_end << 1) | 1u);
                    }
                }
                __syncwarp();
            }
        }
    }
}

extern "C" {

EXPORT int tblastx_cuda_abi_version(void) {
    return TBLASTX_CUDA_ABI_VERSION;
}

EXPORT int tblastx_cuda_device_count(void) {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess) return 0;
    return n;
}

EXPORT int tblastx_cuda_device_info(int dev_id, char *name_buf, int name_cap,
                                    int *cc_major, int *cc_minor, uint64_t *vram_bytes) {
    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, dev_id) != cudaSuccess) return -1;
    if (name_buf && name_cap > 0) {
        strncpy(name_buf, prop.name, (size_t)(name_cap - 1));
        name_buf[name_cap - 1] = '\0';
    }
    if (cc_major) *cc_major = prop.major;
    if (cc_minor) *cc_minor = prop.minor;
    if (vram_bytes) *vram_bytes = (uint64_t)prop.totalGlobalMem;
    return 0;
}

EXPORT void *tblastx_cuda_create(int dev_id) {
    if (cudaSetDevice(dev_id) != cudaSuccess) return nullptr;
    CudaCtx *ctx = (CudaCtx *)calloc(1, sizeof(CudaCtx));
    if (!ctx) return nullptr;
    ctx->dev_id = dev_id;
    if (cudaStreamCreate(&ctx->stream) != cudaSuccess) {
        free(ctx);
        return nullptr;
    }
    if (cudaMalloc(&ctx->d_counters, 2 * sizeof(uint32_t)) != cudaSuccess) {
        cudaStreamDestroy(ctx->stream);
        free(ctx);
        return nullptr;
    }
    return ctx;
}

EXPORT void tblastx_cuda_destroy(void *p) {
    if (!p) return;
    CudaCtx *ctx = (CudaCtx *)p;
    cudaSetDevice(ctx->dev_id);
    if (ctx->d_q_concat) cudaFree(ctx->d_q_concat);
    if (ctx->d_blocks) cudaFree(ctx->d_blocks);
    if (ctx->d_offsets) cudaFree(ctx->d_offsets);
    if (ctx->d_entries) cudaFree(ctx->d_entries);
    if (ctx->d_bitsets) cudaFree(ctx->d_bitsets);
    if (ctx->d_s_concat) cudaFree(ctx->d_s_concat);
    if (ctx->d_s_tiles) cudaFree(ctx->d_s_tiles);
    if (ctx->d_out_hsps) cudaFree(ctx->d_out_hsps);
    if (ctx->d_counters) cudaFree(ctx->d_counters);
    if (ctx->stream) cudaStreamDestroy(ctx->stream);
    free(ctx);
}

EXPORT int tblastx_cuda_set_matrix(void *p, const int8_t *mat26x26) {
    if (!p || !mat26x26) return -1;
    CudaCtx *ctx = (CudaCtx *)p;
    if (cudaSetDevice(ctx->dev_id) != cudaSuccess) return -1;
    if (cudaMemcpyToSymbolAsync(d_mat, mat26x26, 26 * 26, 0, cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess) {
        return -1;
    }
    return 0;
}

EXPORT int tblastx_cuda_upload_queries(
    void *p,
    const uint8_t *q_concat, uint32_t q_concat_len,
    const TblastxQueryBlockMeta *blocks, uint32_t num_blocks,
    const uint32_t *all_offsets, uint32_t total_offsets,
    const uint16_t *all_entries, uint32_t total_entries,
    const uint32_t *all_bitsets, uint32_t total_bitset_words,
    uint32_t word_size, uint32_t table_size, uint32_t bitset_words) {
    if (!p) return -1;
    CudaCtx *ctx = (CudaCtx *)p;
    if (cudaSetDevice(ctx->dev_id) != cudaSuccess) return -1;

    if (ensure_buf((void **)&ctx->d_q_concat, &ctx->cap_q_concat, q_concat_len) != 0) return -1;
    if (ensure_buf((void **)&ctx->d_blocks, &ctx->cap_blocks, (size_t)num_blocks * sizeof(TblastxQueryBlockMeta)) != 0) return -1;
    if (ensure_buf((void **)&ctx->d_offsets, &ctx->cap_offsets, (size_t)total_offsets * sizeof(uint32_t)) != 0) return -1;
    if (ensure_buf((void **)&ctx->d_entries, &ctx->cap_entries, (size_t)total_entries * sizeof(uint16_t)) != 0) return -1;
    if (ensure_buf((void **)&ctx->d_bitsets, &ctx->cap_bitsets, (size_t)total_bitset_words * sizeof(uint32_t)) != 0) return -1;

    if (q_concat_len > 0 &&
        cudaMemcpyAsync(ctx->d_q_concat, q_concat, q_concat_len, cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess) return -1;
    if (num_blocks > 0 &&
        cudaMemcpyAsync(ctx->d_blocks, blocks, (size_t)num_blocks * sizeof(TblastxQueryBlockMeta), cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess) return -1;
    if (total_offsets > 0 &&
        cudaMemcpyAsync(ctx->d_offsets, all_offsets, (size_t)total_offsets * sizeof(uint32_t), cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess) return -1;
    if (total_entries > 0 &&
        cudaMemcpyAsync(ctx->d_entries, all_entries, (size_t)total_entries * sizeof(uint16_t), cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess) return -1;
    if (total_bitset_words > 0 &&
        cudaMemcpyAsync(ctx->d_bitsets, all_bitsets, (size_t)total_bitset_words * sizeof(uint32_t), cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess) return -1;

    ctx->q_concat_len = q_concat_len;
    ctx->num_blocks = num_blocks;
    ctx->word_size = word_size;
    ctx->table_size = table_size;
    ctx->bitset_words = bitset_words;
    return cudaStreamSynchronize(ctx->stream) == cudaSuccess ? 0 : -1;
}

EXPORT int tblastx_cuda_scan_batch(
    void *p,
    const uint8_t *s_concat, uint32_t s_concat_len,
    const TblastxSubjTileMeta *s_tiles, uint32_t num_s_tiles,
    int32_t window_size, int32_t xdrop_raw, int32_t min_score,
    TblastxRawHsp *out_hsps, uint32_t max_hsps,
    uint32_t *out_count, uint32_t *out_overflow) {
    if (!p || !out_count || !out_overflow) return -1;
    CudaCtx *ctx = (CudaCtx *)p;
    if (ctx->num_blocks == 0 || num_s_tiles == 0) {
        *out_count = 0;
        *out_overflow = 0;
        return 0;
    }
    if (cudaSetDevice(ctx->dev_id) != cudaSuccess) return -1;

    if (ensure_buf((void **)&ctx->d_s_concat, &ctx->cap_s_concat, s_concat_len) != 0) return -1;
    if (ensure_buf((void **)&ctx->d_s_tiles, &ctx->cap_s_tiles, (size_t)num_s_tiles * sizeof(TblastxSubjTileMeta)) != 0) return -1;
    if (ensure_buf((void **)&ctx->d_out_hsps, &ctx->cap_out_hsps, (size_t)max_hsps * sizeof(TblastxRawHsp)) != 0) return -1;

    if (s_concat_len > 0 &&
        cudaMemcpyAsync(ctx->d_s_concat, s_concat, s_concat_len, cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess) return -1;
    if (cudaMemcpyAsync(ctx->d_s_tiles, s_tiles, (size_t)num_s_tiles * sizeof(TblastxSubjTileMeta), cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess) return -1;
    if (cudaMemsetAsync(ctx->d_counters, 0, 2 * sizeof(uint32_t), ctx->stream) != cudaSuccess) return -1;

    uint64_t total_tasks = (uint64_t)ctx->num_blocks * (uint64_t)num_s_tiles;
    uint64_t needed_blocks = (total_tasks + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
    uint32_t grid = needed_blocks > 65535 ? 65535u : (uint32_t)needed_blocks;
    if (grid == 0) grid = 1;

    tblastx_scan_warp_kernel<<<grid, THREADS_PER_BLOCK, 0, ctx->stream>>>(
        ctx->d_q_concat, ctx->q_concat_len,
        ctx->d_blocks, ctx->num_blocks,
        ctx->d_offsets, ctx->d_entries, ctx->d_bitsets,
        ctx->d_s_concat, ctx->d_s_tiles, num_s_tiles,
        ctx->word_size, window_size, xdrop_raw, min_score,
        ctx->d_out_hsps, max_hsps, ctx->d_counters);

    uint32_t h_counters[2] = {0, 0};
    if (cudaMemcpyAsync(h_counters, ctx->d_counters, 2 * sizeof(uint32_t), cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess) return -1;
    if (cudaStreamSynchronize(ctx->stream) != cudaSuccess) return -1;

    uint32_t n_copy = h_counters[0] < max_hsps ? h_counters[0] : max_hsps;
    if (n_copy > 0) {
        if (cudaMemcpyAsync(out_hsps, ctx->d_out_hsps, (size_t)n_copy * sizeof(TblastxRawHsp), cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess) return -1;
        if (cudaStreamSynchronize(ctx->stream) != cudaSuccess) return -1;
    }

    *out_count = n_copy;
    *out_overflow = h_counters[1];
    return 0;
}

} /* extern "C" */
