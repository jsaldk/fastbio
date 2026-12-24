#include "../include/trnascan_fast_cuda.h"

#include <cuda_runtime.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define EXPORT __attribute__((visibility("default")))

/* Exact mirror of TRNA_B_FWD, TRNA_B_REV, TRNA_A_FWD, TRNA_A_REV, TRNA_PAIR_SCORE */
__constant__ static const int8_t D_B_FWD[11][5] = {
    {  2,  0,  3,  0, -4 },
    { -3, -5, 10, -5, -8 },
    {  1, -4, -5, 10, -8 },
    { -5, -3, -6, 11, -8 },
    { -6, 11, -6, -2, -8 },
    {  7, -5,  8, -5, -8 },
    { 10, -4, -2, -4, -8 },
    {  3,  0,  2,  2, -4 },
    { -2,  5, -4,  7, -6 },
    { -5, 10, -5, -2, -8 },
    {  0,  3,  0,  2, -4 },
};

__constant__ static const int8_t D_B_REV[11][5] = {
    {  2,  0,  3,  0, -4 },
    { -2, -5, 10, -5, -8 },
    {  7, -4,  5, -2, -6 },
    {  2,  2,  0,  3, -4 },
    { -4, -2, -4, 10, -8 },
    { -5,  8, -5,  7, -8 },
    { -2, -6, 11, -6, -8 },
    { 11, -6, -3, -5, -8 },
    { 10, -5, -4,  1, -8 },
    { -5, 10, -5, -3, -8 },
    {  0,  3,  0,  2, -4 },
};

__constant__ static const int8_t D_A_FWD[7][5] = {
    { -2, -2, -3,  8, -4 },
    {  4, -1,  4, -1, -4 },
    {  0, -3,  8, -2, -4 },
    { -2,  5, -2,  4, -4 },
    {  1,  2,  2,  2, -2 },
    {  1,  3,  1,  3, -2 },
    {  8, -3,  0, -3, -4 },
};

__constant__ static const int8_t D_A_REV[7][5] = {
    { -3,  0, -3,  8, -4 },
    {  3,  1,  3,  1, -2 },
    {  2,  2,  2,  1, -2 },
    {  4, -2,  5, -2, -4 },
    { -2,  8, -3,  0, -4 },
    { -1,  4, -1,  4, -4 },
    {  8, -3, -2, -2, -4 },
};

__constant__ static const int8_t D_PAIR[5][5] = {
    { -4, -4, -4,  5, -4 },
    { -4, -4,  6, -4, -4 },
    { -4,  6, -4,  3, -4 },
    {  5, -4,  3, -4, -4 },
    { -4, -4, -4, -4, -4 },
};

__device__ __forceinline__ int32_t d_eval_t_stem(
    const uint8_t * __restrict__ enc,
    uint64_t seq_len,
    uint64_t p)
{
    if (p < 3 || p + 13 >= seq_len) return -20;
    int32_t s = 0;
    #pragma unroll
    for (int i = 0; i < 5; ++i) {
        uint8_t b1 = __ldg(enc + p - 3 + i);
        uint8_t b2 = __ldg(enc + p + 13 - i);
        if (b1 > 4) b1 = 4;
        if (b2 > 4) b2 = 4;
        s += (int32_t)D_PAIR[b1][b2];
    }
    return s;
}

__device__ __forceinline__ int32_t d_has_a_box_fwd(
    const uint8_t * __restrict__ enc,
    uint64_t seq_len,
    uint64_t p,
    uint32_t max_ba_dist,
    int32_t a_thresh)
{
    if (p < 27) return 0;
    uint64_t t_pos = p - 3;
    uint64_t lo = (t_pos > (uint64_t)max_ba_dist) ? (t_pos - (uint64_t)max_ba_dist) : 0ULL;
    uint64_t hi = (t_pos >= 24) ? (t_pos - 24) : 0ULL;
    if (seq_len < 14) return 0;
    if (hi + 14 > seq_len) hi = seq_len - 14;
    if (lo > hi) return 0;

    for (uint64_t a = lo; a <= hi; ++a) {
        int32_t sc = 0;
        #pragma unroll
        for (int k = 0; k < 7; ++k) {
            uint8_t b = __ldg(enc + a + k);
            if (b > 4) b = 4;
            sc += (int32_t)D_A_FWD[k][b];
        }
        if (sc + 10 < a_thresh) continue;
        int32_t gg_bonus = -4;
        for (uint64_t g = a + 8; g <= a + 12 && g + 1 < seq_len; ++g) {
            uint8_t b0 = __ldg(enc + g);
            if (b0 == 2) {
                if (__ldg(enc + g + 1) == 2) {
                    gg_bonus = 10;
                    break;
                }
                if (gg_bonus < 3) gg_bonus = 3;
            }
        }
        if (sc + gg_bonus >= a_thresh) return 1;
    }
    return 0;
}

__device__ __forceinline__ int32_t d_has_a_box_rev(
    const uint8_t * __restrict__ enc,
    uint64_t seq_len,
    uint64_t p,
    uint32_t max_ba_dist,
    int32_t a_thresh)
{
    uint64_t t_end_g = p + 13;
    uint64_t lo = t_end_g + 18;
    uint64_t hi = t_end_g + (uint64_t)max_ba_dist;
    if (hi >= 6) hi -= 6;
    if (seq_len < 7 || lo + 7 > seq_len) return 0;
    if (hi + 7 > seq_len) hi = seq_len - 7;
    if (lo > hi) return 0;

    for (uint64_t a = lo; a <= hi; ++a) {
        int32_t sc = 0;
        #pragma unroll
        for (int k = 0; k < 7; ++k) {
            uint8_t b = __ldg(enc + a + k);
            if (b > 4) b = 4;
            sc += (int32_t)D_A_REV[k][b];
        }
        if (sc + 10 < a_thresh) continue;
        int32_t cc_bonus = -4;
        if (a >= 3) {
            uint64_t g_lo = (a >= 7) ? (a - 7) : 0ULL;
            uint64_t g_hi = a - 3;
            for (uint64_t g = g_lo; g <= g_hi && g + 1 < seq_len; ++g) {
                uint8_t b0 = __ldg(enc + g);
                if (b0 == 1) {
                    if (__ldg(enc + g + 1) == 1) {
                        cc_bonus = 10;
                        break;
                    }
                    if (cc_bonus < 3) cc_bonus = 3;
                }
            }
        }
        if (sc + cc_bonus >= a_thresh) return 1;
    }
    return 0;
}

/*
 * 256 threads per CTA = 4 x 64-bp blocks per CTA!
 * Each thread checks 1 genomic position p (both + and - strands), then
 * two warps (64 threads) reduce into 1 byte out_flags[blk] via shared memory.
 */
__global__ void trnascan_stage1_kernel(
    const uint8_t * __restrict__ enc,
    uint64_t seq_len,
    uint64_t n_blocks,
    uint32_t max_ba_dist,
    int32_t b_prefilter,
    int32_t t_arm_thresh,
    int32_t t_arm_strong,
    int32_t a_thresh,
    uint8_t * __restrict__ out_flags)
{
    __shared__ uint8_t s_tile[256 + 16];
    __shared__ uint32_t s_half[8]; /* 2 warps per 64-bp block x 4 blocks per CTA */

    uint64_t cta_base = (uint64_t)blockIdx.x * 256ULL;
    uint32_t tid = threadIdx.x;
    uint64_t p = cta_base + (uint64_t)tid;

    /* Load 256 + 10 bytes into shared memory for fast B-box scoring */
    uint8_t v = (p < seq_len) ? __ldg(enc + p) : 4;
    s_tile[tid] = (v > 4) ? 4 : v;
    if (tid < 16) {
        uint64_t p2 = cta_base + 256ULL + (uint64_t)tid;
        uint8_t v2 = (p2 < seq_len) ? __ldg(enc + p2) : 4;
        s_tile[256 + tid] = (v2 > 4) ? 4 : v2;
    }
    __syncthreads();

    uint32_t local_flag = 0;
    if (seq_len >= 11 && p <= seq_len - 11) {
        int32_t bf = 0;
        int32_t br = 0;
        #pragma unroll
        for (int k = 0; k < 11; ++k) {
            uint8_t b = s_tile[tid + k];
            bf += (int32_t)D_B_FWD[k][b];
            br += (int32_t)D_B_REV[k][b];
        }
        if (bf >= b_prefilter) {
            int32_t t_arm = bf + d_eval_t_stem(enc, seq_len, p);
            if (t_arm >= t_arm_thresh) {
                if (t_arm >= t_arm_strong ||
                    d_has_a_box_fwd(enc, seq_len, p, max_ba_dist, a_thresh)) {
                    local_flag |= 1u;
                }
            }
        }
        if (br >= b_prefilter) {
            int32_t t_arm = br + d_eval_t_stem(enc, seq_len, p);
            if (t_arm >= t_arm_thresh) {
                if (t_arm >= t_arm_strong ||
                    d_has_a_box_rev(enc, seq_len, p, max_ba_dist, a_thresh)) {
                    local_flag |= 2u;
                }
            }
        }
    }

    /* Warp-level OR reduction over 32 lanes */
    unsigned mask = 0xFFFFFFFFu;
    uint32_t wf = (__ballot_sync(mask, (local_flag & 1u) != 0) != 0) ? 1u : 0u;
    uint32_t wr = (__ballot_sync(mask, (local_flag & 2u) != 0) != 0) ? 2u : 0u;
    uint32_t warp_id = tid >> 5;
    uint32_t lane = tid & 31u;
    if (lane == 0) {
        s_half[warp_id] = wf | wr;
    }
    __syncthreads();

    if (tid < 4) {
        uint64_t blk = (uint64_t)blockIdx.x * 4ULL + (uint64_t)tid;
        if (blk < n_blocks) {
            out_flags[blk] = (uint8_t)(s_half[tid * 2] | s_half[tid * 2 + 1]);
        }
    }
}

struct trnascan_cuda_ctx {
    int32_t device_id;
    cudaStream_t stream;
    uint8_t *d_seq;
    size_t d_seq_cap;
    uint8_t *d_flags;
    size_t d_flags_cap;
};

extern "C" {

EXPORT int32_t trnascan_cuda_abi_version(void) {
    return TRNASCAN_CUDA_ABI_VERSION;
}

EXPORT int32_t trnascan_cuda_device_count(void) {
    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess) return 0;
    return (int32_t)count;
}

EXPORT int32_t trnascan_cuda_device_info(
    int32_t device_id,
    char *name_buf,
    int32_t name_buf_len,
    int32_t *cc_major,
    int32_t *cc_minor,
    uint64_t *vram_bytes)
{
    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, device_id) != cudaSuccess) {
        return -1;
    }
    if (name_buf && name_buf_len > 0) {
        strncpy(name_buf, prop.name, (size_t)(name_buf_len - 1));
        name_buf[name_buf_len - 1] = '\0';
    }
    if (cc_major) *cc_major = prop.major;
    if (cc_minor) *cc_minor = prop.minor;
    if (vram_bytes) *vram_bytes = (uint64_t)prop.totalGlobalMem;
    return 0;
}

EXPORT trnascan_cuda_ctx_t *trnascan_cuda_create(int32_t device_id) {
    if (cudaSetDevice(device_id) != cudaSuccess) {
        return NULL;
    }
    trnascan_cuda_ctx_t *ctx = (trnascan_cuda_ctx_t *)calloc(1, sizeof(*ctx));
    if (!ctx) return NULL;
    ctx->device_id = device_id;
    if (cudaStreamCreate(&ctx->stream) != cudaSuccess) {
        free(ctx);
        return NULL;
    }
    return ctx;
}

EXPORT void trnascan_cuda_destroy(trnascan_cuda_ctx_t *ctx) {
    if (!ctx) return;
    cudaSetDevice(ctx->device_id);
    if (ctx->d_seq) cudaFree(ctx->d_seq);
    if (ctx->d_flags) cudaFree(ctx->d_flags);
    if (ctx->stream) cudaStreamDestroy(ctx->stream);
    free(ctx);
}

EXPORT int32_t trnascan_cuda_scan_blocks(
    trnascan_cuda_ctx_t *ctx,
    const uint8_t *enc_seq,
    uint64_t seq_len,
    uint64_t n_blocks,
    uint32_t max_ba_dist,
    int32_t b_prefilter,
    int32_t t_arm_thresh,
    int32_t t_arm_strong,
    int32_t a_thresh,
    uint8_t *out_flags)
{
    if (!ctx || !enc_seq || !out_flags) return -1;
    if (n_blocks == 0) return 0;

    if (cudaSetDevice(ctx->device_id) != cudaSuccess) return -2;

    size_t need_seq = (size_t)seq_len;
    if (need_seq == 0) need_seq = 1;
    if (need_seq > ctx->d_seq_cap) {
        if (ctx->d_seq) cudaFree(ctx->d_seq);
        ctx->d_seq = NULL;
        ctx->d_seq_cap = 0;
        if (cudaMalloc((void **)&ctx->d_seq, need_seq) != cudaSuccess) return -3;
        ctx->d_seq_cap = need_seq;
    }

    size_t need_flags = (size_t)n_blocks;
    if (need_flags > ctx->d_flags_cap) {
        if (ctx->d_flags) cudaFree(ctx->d_flags);
        ctx->d_flags = NULL;
        ctx->d_flags_cap = 0;
        if (cudaMalloc((void **)&ctx->d_flags, need_flags) != cudaSuccess) return -4;
        ctx->d_flags_cap = need_flags;
    }

    if (cudaMemcpyAsync(ctx->d_seq, enc_seq, (size_t)seq_len, cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess) {
        return -5;
    }

    uint64_t grid_x = (n_blocks + 3ULL) / 4ULL;
    trnascan_stage1_kernel<<<(unsigned int)grid_x, 256, 0, ctx->stream>>>(
        ctx->d_seq,
        seq_len,
        n_blocks,
        max_ba_dist,
        b_prefilter,
        t_arm_thresh,
        t_arm_strong,
        a_thresh,
        ctx->d_flags);

    if (cudaGetLastError() != cudaSuccess) return -6;
    if (cudaMemcpyAsync(out_flags, ctx->d_flags, need_flags, cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess) {
        return -7;
    }
    if (cudaStreamSynchronize(ctx->stream) != cudaSuccess) return -8;
    return 0;
}

} /* extern "C" */
