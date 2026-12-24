#include "../include/dialignt_fast_cuda.h"
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define DIALIGNT_CORR_LUT_LEN 2305
#define DIALIGNT_CORR_MIN_Y   (-524288)
#define DIALIGNT_CORR_MAX_Y   (655360)
#define SHMEM_SEQ_MAX         4096
#define MAX_FRAG_CAP          128

__constant__ int32_t c_corr_lut[DIALIGNT_CORR_LUT_LEN];
__constant__ uint8_t c_score_mat[1024];

__device__ __forceinline__ int32_t dev_weight_q16(int32_t neg_ln_p_q16, int32_t log_f_q16) {
    int32_t y = neg_ln_p_q16 - log_f_q16;
    if (y <= DIALIGNT_CORR_MIN_Y) return 0;
    if (y >= DIALIGNT_CORR_MAX_Y) return y;
    int32_t shifted = y - DIALIGNT_CORR_MIN_Y;
    int32_t idx = shifted >> 9;
    int32_t frac = shifted & 511;
    int32_t v0 = c_corr_lut[idx];
    int32_t v1 = c_corr_lut[idx + 1];
    return v0 + (((v1 - v0) * frac) >> 9);
}

__device__ __forceinline__ uint8_t dev_pair_score(uint8_t ca, uint8_t cb, int32_t is_dna_id) {
    if (is_dna_id) {
        return (ca == cb && ca < 4) ? 1u : 0u;
    }
    return c_score_mat[((uint32_t)ca << 5) | (uint32_t)cb];
}

__global__ void dialignt_scan_pairs_kernel(
    const uint8_t *__restrict__ seq_concat,
    const uint64_t *__restrict__ seq_offsets,
    const uint32_t *__restrict__ seq_lens,
    const int32_t *__restrict__ neg_ln_p,
    const DialigntPairJob *__restrict__ jobs,
    uint32_t n_jobs,
    DialigntScanParams params,
    uint32_t max_frags_per_pair,
    DialigntRawFrag *__restrict__ out_frags,
    uint32_t *__restrict__ out_counts,
    uint8_t *__restrict__ out_overflow)
{
    const uint32_t job_idx = blockIdx.x;
    if (job_idx >= n_jobs) return;

    const DialigntPairJob job = jobs[job_idx];
    const uint32_t la = seq_lens[job.seq_i];
    const uint32_t lb = seq_lens[job.seq_j];
    const uint64_t off_a = seq_offsets[job.seq_i];
    const uint64_t off_b = seq_offsets[job.seq_j];

    __shared__ uint8_t s_a[SHMEM_SEQ_MAX];
    __shared__ uint8_t s_b[SHMEM_SEQ_MAX];
    __shared__ int32_t s_min_score[MAX_FRAG_CAP + 1];
    __shared__ uint32_t s_pair_count;
    __shared__ uint32_t s_overflow;

    const bool use_smem_a = (la <= SHMEM_SEQ_MAX);
    const bool use_smem_b = (lb <= SHMEM_SEQ_MAX);

    if (threadIdx.x == 0) {
        s_pair_count = 0;
        s_overflow = 0;
    }

    if (use_smem_a) {
        for (uint32_t i = threadIdx.x; i < la; i += blockDim.x) {
            s_a[i] = seq_concat[off_a + i];
        }
    }
    if (use_smem_b) {
        for (uint32_t i = threadIdx.x; i < lb; i += blockDim.x) {
            s_b[i] = seq_concat[off_b + i];
        }
    }

    const int32_t max_frag = (params.max_frag_len <= MAX_FRAG_CAP) ? params.max_frag_len : MAX_FRAG_CAP;
    if (threadIdx.x <= (uint32_t)max_frag) {
        int32_t l = (int32_t)threadIdx.x;
        if (l < params.min_len || l == 0) {
            s_min_score[l] = 0x3fffffff;
        } else {
            int32_t max_s = l * params.max_single_score;
            if (max_s >= params.score_stride) max_s = params.score_stride - 1;
            const int32_t *row = neg_ln_p + (size_t)l * (size_t)params.score_stride;
            int32_t lo = 0, hi = max_s + 1;
            while (lo < hi) {
                int32_t mid = (lo + hi) >> 1;
                int32_t w = dev_weight_q16(row[mid], job.log_f_q16);
                if (w > params.r_thresh_q16) {
                    hi = mid;
                } else {
                    lo = mid + 1;
                }
            }
            s_min_score[l] = (lo <= max_s) ? lo : 0x3fffffff;
        }
    }
    __syncthreads();

    if (la == 0 || lb == 0) {
        if (threadIdx.x == 0) {
            out_counts[job_idx] = 0;
            out_overflow[job_idx] = 0;
        }
        return;
    }

    const uint8_t *pa_base = use_smem_a ? s_a : (seq_concat + off_a);
    const uint8_t *pb_base = use_smem_b ? s_b : (seq_concat + off_b);

    const int32_t n_diags = (int32_t)la + (int32_t)lb - 1;
    const int32_t d_min = -((int32_t)la - 1);
    const int32_t min_len = params.min_len;
    const int32_t score_stride = params.score_stride;
    const int32_t r_thresh = params.r_thresh_q16;
    const int32_t low_win = params.low_win_max;
    const int32_t min_wsum = params.min_win_sum;
    const bool use_bad = (low_win > 1 && min_wsum > 0);
    const int32_t is_dna_id = params.is_dna_id;

    DialigntRawFrag *pair_out = out_frags + (size_t)job_idx * (size_t)max_frags_per_pair;

    for (int32_t d_idx = (int32_t)threadIdx.x; d_idx < n_diags; d_idx += (int32_t)blockDim.x) {
        int32_t d = d_min + d_idx;
        int32_t a0 = (d < 0) ? -d : 0;
        int32_t b0 = (d > 0) ? d : 0;
        int32_t rem_a = (int32_t)la - a0;
        int32_t rem_b = (int32_t)lb - b0;
        int32_t dlen = (rem_a < rem_b) ? rem_a : rem_b;
        if (dlen < min_len) continue;

        const uint8_t *pa = pa_base + a0;
        const uint8_t *pb = pb_base + b0;

        int32_t prev_end = -1;
        int32_t prev_w = -1;

        for (int32_t k = 0; k < dlen; ++k) {
            uint8_t sc0 = dev_pair_score(pa[k], pb[k], is_dna_id);
            if (sc0 == 0) continue;

            int32_t l_hi = max_frag;
            if (dlen - k < l_hi) l_hi = dlen - k;
            if (l_hi < min_len) break;

            int32_t sum = 0;
            int32_t win_sum = 0;
            int32_t best_w = 0;
            int32_t best_l = 0;
            int32_t best_s = 0;

            for (int32_t l = 1; l <= l_hi; ++l) {
                int32_t p = k + l - 1;
                uint8_t sc_cur = (l == 1) ? sc0 : dev_pair_score(pa[p], pb[p], is_dna_id);
                sum += (int32_t)sc_cur;
                if (use_bad) {
                    win_sum += (int32_t)sc_cur;
                    if (l > low_win) {
                        int32_t p_old = p - low_win;
                        win_sum -= (int32_t)dev_pair_score(pa[p_old], pb[p_old], is_dna_id);
                    }
                    if (l >= low_win && win_sum < min_wsum) {
                        break;
                    }
                }
                if (l >= min_len && sc_cur > 0 && sum >= s_min_score[l]) {
                    int32_t sc_idx = (sum < score_stride) ? sum : (score_stride - 1);
                    int32_t nlp = neg_ln_p[(size_t)l * (size_t)score_stride + (size_t)sc_idx];
                    int32_t w = dev_weight_q16(nlp, job.log_f_q16);
                    if (w > r_thresh) {
                        if (w > best_w || (w == best_w && l > best_l)) {
                            best_w = w;
                            best_l = l;
                            best_s = sum;
                        }
                    }
                }
            }

            if (best_w > r_thresh && best_l > 0) {
                int32_t end = k + best_l;
                if (end <= prev_end && best_w <= prev_w) continue;
                uint32_t slot = atomicAdd(&s_pair_count, 1u);
                if (slot < max_frags_per_pair) {
                    DialigntRawFrag f;
                    f.pos_a = (uint16_t)(a0 + k);
                    f.pos_b = (uint16_t)(b0 + k);
                    f.len = (uint16_t)best_l;
                    f.raw_score = (uint16_t)best_s;
                    f.weight_q16 = best_w;
                    pair_out[slot] = f;
                } else {
                    atomicExch(&s_overflow, 1u);
                }
                if (end > prev_end || best_w > prev_w) {
                    prev_end = end;
                    prev_w = best_w;
                }
            }
        }
    }

    __syncthreads();
    if (threadIdx.x == 0) {
        uint32_t cnt = s_pair_count;
        out_counts[job_idx] = (cnt < max_frags_per_pair) ? cnt : max_frags_per_pair;
        out_overflow[job_idx] = (uint8_t)(s_overflow != 0 ? 1 : 0);
    }
}

struct DialigntCudaCtx {
    int32_t device_id;
    cudaStream_t stream;

    int32_t *d_neg_ln_p;
    size_t   cap_neg_ln_p;

    uint8_t  *d_seq_concat;
    size_t    cap_seq_concat;
    uint64_t *d_seq_offsets;
    uint32_t *d_seq_lens;
    size_t    cap_seqs;

    DialigntPairJob *d_jobs;
    size_t           cap_jobs;
    DialigntRawFrag *d_out_frags;
    size_t           cap_out_frags;
    uint32_t        *d_out_counts;
    uint8_t         *d_out_overflow;
    size_t           cap_counts;
};

#define EXPORT __attribute__((visibility("default")))

extern "C" {

EXPORT int32_t dialignt_cuda_abi_version(void) {
    return DIALIGNT_CUDA_ABI_VERSION;
}

EXPORT int32_t dialignt_cuda_device_count(void) {
    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess) return 0;
    return (int32_t)count;
}

EXPORT int32_t dialignt_cuda_device_info(
    int32_t device_id,
    char *name_out,
    int32_t name_cap,
    int32_t *cc_major,
    int32_t *cc_minor,
    uint64_t *vram_bytes)
{
    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, device_id) != cudaSuccess) return -1;
    if (name_out && name_cap > 0) {
        strncpy(name_out, prop.name, (size_t)name_cap - 1);
        name_out[name_cap - 1] = '\0';
    }
    if (cc_major) *cc_major = prop.major;
    if (cc_minor) *cc_minor = prop.minor;
    if (vram_bytes) *vram_bytes = (uint64_t)prop.totalGlobalMem;
    return 0;
}

EXPORT void *dialignt_cuda_create(int32_t device_id) {
    if (cudaSetDevice(device_id) != cudaSuccess) return NULL;
    DialigntCudaCtx *ctx = (DialigntCudaCtx *)calloc(1, sizeof(DialigntCudaCtx));
    if (!ctx) return NULL;
    ctx->device_id = device_id;
    if (cudaStreamCreate(&ctx->stream) != cudaSuccess) {
        free(ctx);
        return NULL;
    }
    return ctx;
}

EXPORT void dialignt_cuda_destroy(void *vctx) {
    if (!vctx) return;
    DialigntCudaCtx *ctx = (DialigntCudaCtx *)vctx;
    cudaSetDevice(ctx->device_id);
    if (ctx->d_neg_ln_p) cudaFree(ctx->d_neg_ln_p);
    if (ctx->d_seq_concat) cudaFree(ctx->d_seq_concat);
    if (ctx->d_seq_offsets) cudaFree(ctx->d_seq_offsets);
    if (ctx->d_seq_lens) cudaFree(ctx->d_seq_lens);
    if (ctx->d_jobs) cudaFree(ctx->d_jobs);
    if (ctx->d_out_frags) cudaFree(ctx->d_out_frags);
    if (ctx->d_out_counts) cudaFree(ctx->d_out_counts);
    if (ctx->d_out_overflow) cudaFree(ctx->d_out_overflow);
    if (ctx->stream) cudaStreamDestroy(ctx->stream);
    free(ctx);
}

EXPORT int32_t dialignt_cuda_upload_tables(
    void *vctx,
    const uint8_t *score_mat_1024,
    const int32_t *neg_ln_p,
    int32_t neg_ln_p_len,
    const int32_t *corr_lut,
    int32_t corr_lut_len)
{
    if (!vctx || !score_mat_1024 || !neg_ln_p || !corr_lut) return -1;
    if (corr_lut_len != DIALIGNT_CORR_LUT_LEN || neg_ln_p_len <= 0) return -1;
    DialigntCudaCtx *ctx = (DialigntCudaCtx *)vctx;
    if (cudaSetDevice(ctx->device_id) != cudaSuccess) return -1;

    if (cudaMemcpyToSymbolAsync(c_score_mat, score_mat_1024, 1024, 0,
                                cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess) {
        return -1;
    }
    if (cudaMemcpyToSymbolAsync(c_corr_lut, corr_lut,
                                (size_t)corr_lut_len * sizeof(int32_t), 0,
                                cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess) {
        return -1;
    }
    size_t need = (size_t)neg_ln_p_len;
    if (need > ctx->cap_neg_ln_p) {
        if (ctx->d_neg_ln_p) cudaFree(ctx->d_neg_ln_p);
        ctx->d_neg_ln_p = NULL;
        ctx->cap_neg_ln_p = 0;
        if (cudaMalloc(&ctx->d_neg_ln_p, need * sizeof(int32_t)) != cudaSuccess) return -1;
        ctx->cap_neg_ln_p = need;
    }
    if (cudaMemcpyAsync(ctx->d_neg_ln_p, neg_ln_p, need * sizeof(int32_t),
                        cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess) {
        return -1;
    }
    return 0;
}

EXPORT int32_t dialignt_cuda_upload_seqs(
    void *vctx,
    const uint8_t *seq_concat,
    uint64_t total_len,
    const uint64_t *seq_offsets,
    const uint32_t *seq_lens,
    uint32_t n_seqs)
{
    if (!vctx || !seq_offsets || !seq_lens || n_seqs == 0) return -1;
    DialigntCudaCtx *ctx = (DialigntCudaCtx *)vctx;
    if (cudaSetDevice(ctx->device_id) != cudaSuccess) return -1;

    size_t need_bytes = (total_len > 0) ? (size_t)total_len : 1;
    if (need_bytes > ctx->cap_seq_concat) {
        if (ctx->d_seq_concat) cudaFree(ctx->d_seq_concat);
        ctx->d_seq_concat = NULL;
        ctx->cap_seq_concat = 0;
        if (cudaMalloc(&ctx->d_seq_concat, need_bytes) != cudaSuccess) return -1;
        ctx->cap_seq_concat = need_bytes;
    }
    if ((size_t)n_seqs > ctx->cap_seqs) {
        if (ctx->d_seq_offsets) cudaFree(ctx->d_seq_offsets);
        if (ctx->d_seq_lens) cudaFree(ctx->d_seq_lens);
        ctx->d_seq_offsets = NULL;
        ctx->d_seq_lens = NULL;
        ctx->cap_seqs = 0;
        if (cudaMalloc(&ctx->d_seq_offsets, (size_t)n_seqs * sizeof(uint64_t)) != cudaSuccess) return -1;
        if (cudaMalloc(&ctx->d_seq_lens, (size_t)n_seqs * sizeof(uint32_t)) != cudaSuccess) return -1;
        ctx->cap_seqs = (size_t)n_seqs;
    }
    if (total_len > 0 && seq_concat) {
        if (cudaMemcpyAsync(ctx->d_seq_concat, seq_concat, (size_t)total_len,
                            cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess) return -1;
    }
    if (cudaMemcpyAsync(ctx->d_seq_offsets, seq_offsets, (size_t)n_seqs * sizeof(uint64_t),
                        cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess) return -1;
    if (cudaMemcpyAsync(ctx->d_seq_lens, seq_lens, (size_t)n_seqs * sizeof(uint32_t),
                        cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess) return -1;
    return 0;
}

EXPORT int32_t dialignt_cuda_scan_pairs(
    void *vctx,
    const DialigntPairJob *jobs,
    uint32_t n_jobs,
    const DialigntScanParams *params,
    uint32_t max_frags_per_pair,
    DialigntRawFrag *out_frags,
    uint32_t *out_counts,
    uint8_t *out_overflow)
{
    if (!vctx || !jobs || !params || !out_frags || !out_counts || !out_overflow) return -1;
    if (n_jobs == 0) return 0;
    DialigntCudaCtx *ctx = (DialigntCudaCtx *)vctx;
    if (cudaSetDevice(ctx->device_id) != cudaSuccess) return -1;

    if ((size_t)n_jobs > ctx->cap_jobs) {
        if (ctx->d_jobs) cudaFree(ctx->d_jobs);
        ctx->d_jobs = NULL;
        ctx->cap_jobs = 0;
        if (cudaMalloc(&ctx->d_jobs, (size_t)n_jobs * sizeof(DialigntPairJob)) != cudaSuccess) return -1;
        ctx->cap_jobs = (size_t)n_jobs;
    }
    if ((size_t)n_jobs > ctx->cap_counts) {
        if (ctx->d_out_counts) cudaFree(ctx->d_out_counts);
        if (ctx->d_out_overflow) cudaFree(ctx->d_out_overflow);
        ctx->d_out_counts = NULL;
        ctx->d_out_overflow = NULL;
        ctx->cap_counts = 0;
        if (cudaMalloc(&ctx->d_out_counts, (size_t)n_jobs * sizeof(uint32_t)) != cudaSuccess) return -1;
        if (cudaMalloc(&ctx->d_out_overflow, (size_t)n_jobs * sizeof(uint8_t)) != cudaSuccess) return -1;
        ctx->cap_counts = (size_t)n_jobs;
    }
    size_t need_frags = (size_t)n_jobs * (size_t)max_frags_per_pair;
    if (need_frags > ctx->cap_out_frags) {
        if (ctx->d_out_frags) cudaFree(ctx->d_out_frags);
        ctx->d_out_frags = NULL;
        ctx->cap_out_frags = 0;
        if (cudaMalloc(&ctx->d_out_frags, need_frags * sizeof(DialigntRawFrag)) != cudaSuccess) return -1;
        ctx->cap_out_frags = need_frags;
    }

    if (cudaMemcpyAsync(ctx->d_jobs, jobs, (size_t)n_jobs * sizeof(DialigntPairJob),
                        cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess) return -1;

    dialignt_scan_pairs_kernel<<<n_jobs, 256, 0, ctx->stream>>>(
        ctx->d_seq_concat,
        ctx->d_seq_offsets,
        ctx->d_seq_lens,
        ctx->d_neg_ln_p,
        ctx->d_jobs,
        n_jobs,
        *params,
        max_frags_per_pair,
        ctx->d_out_frags,
        ctx->d_out_counts,
        ctx->d_out_overflow);

    if (cudaGetLastError() != cudaSuccess) return -1;

    if (cudaMemcpyAsync(out_counts, ctx->d_out_counts, (size_t)n_jobs * sizeof(uint32_t),
                        cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess) return -1;
    if (cudaMemcpyAsync(out_overflow, ctx->d_out_overflow, (size_t)n_jobs * sizeof(uint8_t),
                        cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess) return -1;
    if (cudaMemcpyAsync(out_frags, ctx->d_out_frags, need_frags * sizeof(DialigntRawFrag),
                        cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess) return -1;
    if (cudaStreamSynchronize(ctx->stream) != cudaSuccess) return -1;
    return 0;
}

} /* extern "C" */
