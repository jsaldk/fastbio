#include "../include/tblastn_fast_cuda.h"
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define EXPORT __attribute__((visibility("default")))

#define ALPHA_SIZE      26
#define SENTINEL_AA     25
#define AA_X_CODE       20
#define A10_INVALID     10
#define NEG_INF         (-1000000000)

#define GAP_T1_RING     64
#define GAP_T1_MASK     63
#define GAP_T1_BLK      64
#define GAP_T2_RING     2048
#define GAP_T2_MASK     2047
#define GAP_T2_THREADS  4096

__constant__ int8_t  c_matrix[ALPHA_SIZE * ALPHA_SIZE];
__constant__ uint8_t c_gcode[64];
__constant__ uint8_t c_a10_lut[32] = {
    0, 7, 7, 2, 1, 7, 2, 4, 5, 6, 6, 7, 6, 3, 8, 9,
    9, 3, 3, 6, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10
};

struct GpuSeedSlot {
    uint8_t   mask[6];
    uint32_t  span;
    uint32_t *d_bitset;
    size_t    cap_bitset;
    uint32_t *d_offsets;
    size_t    cap_offsets;
    uint32_t *d_entries;
    size_t    cap_entries;
};

struct TblastnCudaCtx {
    int device_id;
    cudaStream_t stream;

    /* Persistent query pool */
    uint8_t  *d_q_concat;
    size_t    cap_q_concat;
    uint32_t *d_q_pos_to_unit;
    size_t    cap_q_pos_to_unit;
    int32_t  *d_q_unit_cutoffs;
    size_t    cap_q_unit_cutoffs;

    /* Persistent spaced-seed slots */
    GpuSeedSlot seeds[TBLASTN_CUDA_MAX_SEEDS];

    /* Current subject chunk */
    uint8_t  *d_subj_concat;
    size_t    cap_subj_concat;
    uint8_t  *d_subj_a10;
    size_t    cap_subj_a10;
    uint32_t  cur_subj_len;

    /* Stage 1 output */
    TblastnRawHit *d_hits;
    size_t         cap_hits;
    uint32_t      *d_hit_count;

    /* Stage 2 gapped DP */
    TblastnGapTask *d_gap_tasks;
    size_t          cap_gap_tasks;
    int32_t        *d_gap_scores;
    size_t          cap_gap_scores;
    uint32_t       *d_overflow_idx;
    size_t          cap_overflow_idx;
    uint32_t       *d_overflow_cnt;
    int32_t        *d_gap_scratch;

    /* Translate scratch */
    uint8_t  *d_nt_concat;
    size_t    cap_nt_concat;
    uint32_t *d_nt_offsets;
    size_t    cap_nt_offsets;
    uint32_t *d_nt_lens;
    size_t    cap_nt_lens;
    int8_t   *d_frames;
    uint32_t *d_aa_offsets;
    size_t    cap_aa_offsets;
};

static int ensure_buf(void **ptr, size_t *cap, size_t need) {
    if (need <= *cap && *ptr != nullptr) return 0;
    if (*ptr != nullptr) {
        cudaFree(*ptr);
        *ptr = nullptr;
        *cap = 0;
    }
    size_t alloc = need < 4096 ? 4096 : need;
    if (cudaMalloc(ptr, alloc) != cudaSuccess) return -1;
    *cap = alloc;
    return 0;
}

__global__ void k_translate_batch(
    const uint8_t  * __restrict__ nt_concat,
    const uint32_t * __restrict__ nt_offsets,
    const uint32_t * __restrict__ nt_lens,
    uint32_t                      num_nt_seqs,
    const int8_t   * __restrict__ frames,
    uint32_t                      num_frames,
    uint8_t        * __restrict__ out_aa_concat,
    const uint32_t * __restrict__ out_aa_offsets
) {
    uint32_t task_id = blockIdx.y;
    uint32_t total_tasks = num_nt_seqs * num_frames;
    if (task_id >= total_tasks) return;

    uint32_t seq_i = task_id / num_frames;
    uint32_t fr_i  = task_id % num_frames;
    int8_t   frame = frames[fr_i];
    uint32_t nt_len = nt_lens[seq_i];
    uint32_t phase = (uint32_t)(frame > 0 ? frame - 1 : (-frame) - 1);
    if (nt_len < phase + 3) return;
    uint32_t n_codons = (nt_len - phase) / 3;

    const uint8_t *nt = nt_concat + nt_offsets[seq_i];
    uint8_t *out = out_aa_concat + out_aa_offsets[task_id];

    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t stride = gridDim.x * blockDim.x;
    if (frame > 0) {
        for (uint32_t c = tid; c < n_codons; c += stride) {
            uint32_t p = phase + 3 * c;
            uint8_t b0 = nt[p], b1 = nt[p + 1], b2 = nt[p + 2];
            out[c] = ((b0 | b1 | b2) < 4) ? c_gcode[(b0 << 4) | (b1 << 2) | b2] : AA_X_CODE;
        }
    } else {
        for (uint32_t c = tid; c < n_codons; c += stride) {
            uint32_t p = nt_len - 1 - phase - 3 * c;
            uint8_t b0 = nt[p], b1 = nt[p - 1], b2 = nt[p - 2];
            if ((b0 | b1 | b2) < 4) {
                uint32_t idx = ((uint32_t)(3 - b0) << 4) |
                               ((uint32_t)(3 - b1) << 2) |
                               (uint32_t)(3 - b2);
                out[c] = c_gcode[idx];
            } else {
                out[c] = AA_X_CODE;
            }
        }
    }
}

__global__ void k_convert_a10(
    const uint8_t * __restrict__ src_aa,
    uint8_t       * __restrict__ dst_a10,
    uint32_t                     len
) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = tid; i < len; i += stride) {
        uint8_t b = src_aa[i];
        dst_a10[i] = (b < 26) ? c_a10_lut[b] : A10_INVALID;
    }
}

__device__ __forceinline__ void gpu_ungapped_extend_spaced(
    const uint8_t * __restrict__ q_concat,
    uint32_t                     q_pos,
    const uint8_t * __restrict__ s_concat,
    uint32_t                     s_pos,
    int32_t                      x_drop,
    int32_t                     *out_score,
    uint32_t                    *out_q_start,
    uint32_t                    *out_q_end,
    uint32_t                    *out_s_start,
    uint32_t                    *out_s_end
) {
    int32_t score = (int32_t)c_matrix[(int)q_concat[q_pos] * ALPHA_SIZE + (int)s_concat[s_pos]];
    int32_t best = score;
    int32_t best_left = 0;

    {
        int32_t cur = score;
        int32_t k = 1;
        for (;;) {
            uint8_t qa = q_concat[(int32_t)q_pos - k];
            uint8_t sa = s_concat[(int32_t)s_pos - k];
            if (qa == SENTINEL_AA || sa == SENTINEL_AA) break;
            cur += (int32_t)c_matrix[(int)qa * ALPHA_SIZE + (int)sa];
            if (cur > best) {
                best = cur;
                best_left = k;
            } else if (best - cur > x_drop) {
                break;
            }
            ++k;
        }
    }

    int32_t best_right = 1;
    {
        int32_t cur = best;
        int32_t r = 1;
        for (;;) {
            uint8_t qa = q_concat[q_pos + (uint32_t)r];
            uint8_t sa = s_concat[s_pos + (uint32_t)r];
            if (qa == SENTINEL_AA || sa == SENTINEL_AA) break;
            cur += (int32_t)c_matrix[(int)qa * ALPHA_SIZE + (int)sa];
            if (cur > best) {
                best = cur;
                best_right = r + 1;
            } else if (best - cur > x_drop) {
                break;
            }
            ++r;
        }
    }

    *out_score   = best;
    *out_q_start = q_pos - (uint32_t)best_left;
    *out_q_end   = q_pos + (uint32_t)best_right;
    *out_s_start = s_pos - (uint32_t)best_left;
    *out_s_end   = s_pos + (uint32_t)best_right;
}

/* Stateless, zero-SMEM, 100%-occupancy spaced-seed scan kernel!
   Each thread processes coalesced subject positions; bitset skips ~80% in L2;
   6-position BLOSUM62 pre-filter skips ~75% of remaining random pairs! */
__global__ void k_scan_spaced_seed(
    const uint8_t  * __restrict__ subj_concat,
    const uint8_t  * __restrict__ subj_a10,
    uint32_t                      pos_end,
    uint32_t m0, uint32_t m1, uint32_t m2,
    uint32_t m3, uint32_t m4, uint32_t m5,
    const uint8_t  * __restrict__ q_concat,
    const uint32_t * __restrict__ q_pos_to_unit,
    const int32_t  * __restrict__ q_unit_cutoffs,
    const uint32_t * __restrict__ seed_bitset,
    const uint32_t * __restrict__ seed_offsets,
    const uint32_t * __restrict__ seed_entries,
    int32_t                       seed_score_min,
    int32_t                       x_drop_ungap,
    TblastnRawHit  * __restrict__ out_hits,
    uint32_t                      max_hits,
    uint32_t       * __restrict__ d_hit_count
) {
    uint32_t tid    = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t stride = gridDim.x * blockDim.x;

    for (uint32_t s_pos = tid; s_pos < pos_end; s_pos += stride) {
        uint8_t a0 = subj_a10[s_pos + m0];
        uint8_t a1 = subj_a10[s_pos + m1];
        uint8_t a2 = subj_a10[s_pos + m2];
        uint8_t a3 = subj_a10[s_pos + m3];
        uint8_t a4 = subj_a10[s_pos + m4];
        uint8_t a5 = subj_a10[s_pos + m5];
        if (a0 >= 10 || a1 >= 10 || a2 >= 10 || a3 >= 10 || a4 >= 10 || a5 >= 10) continue;

        uint32_t k = (((((uint32_t)a0 * 10u + a1) * 10u + a2) * 10u + a3) * 10u + a4) * 10u + a5;
        if (((__ldg(&seed_bitset[k >> 5]) >> (k & 31u)) & 1u) == 0u) continue;

        uint32_t beg = __ldg(&seed_offsets[k]);
        uint32_t end = __ldg(&seed_offsets[k + 1u]);
        int s0 = (int)subj_concat[s_pos + m0];
        int s1 = (int)subj_concat[s_pos + m1];
        int s2 = (int)subj_concat[s_pos + m2];
        int s3 = (int)subj_concat[s_pos + m3];
        int s4 = (int)subj_concat[s_pos + m4];
        int s5 = (int)subj_concat[s_pos + m5];

        for (uint32_t idx = beg; idx < end; ++idx) {
            uint32_t q_pos = __ldg(&seed_entries[idx]);
            int32_t s6 = (int32_t)c_matrix[(int)q_concat[q_pos + m0] * ALPHA_SIZE + s0]
                       + (int32_t)c_matrix[(int)q_concat[q_pos + m1] * ALPHA_SIZE + s1]
                       + (int32_t)c_matrix[(int)q_concat[q_pos + m2] * ALPHA_SIZE + s2]
                       + (int32_t)c_matrix[(int)q_concat[q_pos + m3] * ALPHA_SIZE + s3]
                       + (int32_t)c_matrix[(int)q_concat[q_pos + m4] * ALPHA_SIZE + s4]
                       + (int32_t)c_matrix[(int)q_concat[q_pos + m5] * ALPHA_SIZE + s5];
            if (s6 < seed_score_min) continue;

            int32_t u_score;
            uint32_t qs, qe, ss, se;
            gpu_ungapped_extend_spaced(
                q_concat, q_pos, subj_concat, s_pos, x_drop_ungap,
                &u_score, &qs, &qe, &ss, &se);
            uint32_t qu = __ldg(&q_pos_to_unit[q_pos]);
            if (u_score >= __ldg(&q_unit_cutoffs[qu])) {
                uint32_t slot = atomicAdd(d_hit_count, 1u);
                if (slot < max_hits) {
                    TblastnRawHit h;
                    h.q_pos   = q_pos;
                    h.s_pos   = s_pos;
                    h.q_start = qs;
                    h.q_end   = qe;
                    h.s_start = ss;
                    h.s_end   = se;
                    h.score   = u_score;
                    h._pad    = 0;
                    out_hits[slot] = h;
                }
            }
        }
    }
}

template <int RING_CAP>
__device__ __forceinline__ int32_t gpu_gapped_half_score_t(
    const uint8_t *q_base,
    int32_t        q_len,
    const uint8_t *s_base,
    int32_t        s_len,
    int32_t        dir,
    int32_t        gap_open,
    int32_t        gap_extend,
    int32_t        x_drop_gap,
    int32_t       *H,
    int32_t       *E
) {
    if (q_len <= 0 || s_len <= 0) return 0;
    constexpr int32_t MASK = RING_CAP - 1;
    int32_t g_oe = gap_open + gap_extend;
    int32_t best = 0;
    int32_t j_lo = 0;
    int32_t j_hi = 0;

    H[0] = 0;
    E[0] = NEG_INF;
    for (int32_t j = 1; j <= s_len; ++j) {
        int32_t sc = -(gap_open + j * gap_extend);
        if (sc < -x_drop_gap) break;
        if (j + 2 >= RING_CAP) return INT32_MIN;
        H[j & MASK] = sc;
        E[j & MASK] = NEG_INF;
        j_hi = j;
    }

    for (int32_t i = 1; i <= q_len; ++i) {
        uint8_t qa = (dir > 0) ? q_base[i - 1] : q_base[-i];
        const int8_t *mrow = c_matrix + (int)qa * ALPHA_SIZE;

        int32_t diag_h = (j_lo == 0) ? H[0] : NEG_INF;
        int32_t f = NEG_INF;
        int32_t first_ok = s_len + 1;
        int32_t last_ok = -1;

        if (j_lo == 0) {
            int32_t sc = -(gap_open + i * gap_extend);
            if (sc >= best - x_drop_gap) {
                H[0] = sc;
                E[0] = sc;
                f = sc - g_oe;
                first_ok = 0;
                last_ok = 0;
            } else {
                H[0] = NEG_INF;
                E[0] = NEG_INF;
                f = NEG_INF;
            }
        }

        int32_t j_start = (j_lo == 0) ? 1 : j_lo;
        for (int32_t j = j_start; j <= j_hi; ++j) {
            int32_t slot = j & MASK;
            int32_t old_h = H[slot];
            int32_t old_e = E[slot];
            int32_t e_val = old_h - g_oe;
            if (old_e - gap_extend > e_val) e_val = old_e - gap_extend;

            uint8_t sa = (dir > 0) ? s_base[j - 1] : s_base[-j];
            int32_t h_val = diag_h + (int32_t)mrow[sa];
            if (e_val > h_val) h_val = e_val;
            if (f > h_val) h_val = f;

            diag_h = old_h;
            if (h_val > best) best = h_val;

            if (h_val >= best - x_drop_gap) {
                H[slot] = h_val;
                E[slot] = e_val;
                int32_t nf = h_val - g_oe;
                f = (f - gap_extend > nf) ? (f - gap_extend) : nf;
                if (first_ok > j) first_ok = j;
                last_ok = j;
            } else {
                H[slot] = NEG_INF;
                E[slot] = NEG_INF;
                f = NEG_INF;
            }
        }

        int32_t next_j_hi = last_ok;
        for (int32_t j = j_hi + 1; j <= s_len; ++j) {
            int32_t h_val = f;
            if (j == j_hi + 1) {
                uint8_t sa = (dir > 0) ? s_base[j - 1] : s_base[-j];
                int32_t d_val = diag_h + (int32_t)mrow[sa];
                if (d_val > h_val) h_val = d_val;
            }
            if (h_val > best) best = h_val;
            if (h_val < best - x_drop_gap) break;
            if (first_ok <= j && (j - first_ok + 2 >= RING_CAP)) return INT32_MIN;
            int32_t slot = j & MASK;
            H[slot] = h_val;
            E[slot] = NEG_INF;
            int32_t nf = h_val - g_oe;
            f = (f - gap_extend > nf) ? (f - gap_extend) : nf;
            if (first_ok > j) first_ok = j;
            next_j_hi = j;
        }

        if (first_ok > next_j_hi) break;
        if (next_j_hi - first_ok + 2 >= RING_CAP) return INT32_MIN;
        j_lo = first_ok;
        j_hi = next_j_hi;
    }

    return best;
}

__global__ void k_gapped_tier1_smem(
    const uint8_t        * __restrict__ q_pool,
    const uint8_t        * __restrict__ subj_concat,
    const TblastnGapTask * __restrict__ tasks,
    uint32_t                            num_tasks,
    int32_t                             gap_open,
    int32_t                             gap_extend,
    int32_t                             x_drop_gap,
    int32_t              * __restrict__ out_scores,
    uint32_t             * __restrict__ overflow_idx,
    uint32_t             * __restrict__ overflow_cnt
) {
    __shared__ int32_t s_H[GAP_T1_BLK][GAP_T1_RING];
    __shared__ int32_t s_E[GAP_T1_BLK][GAP_T1_RING];

    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_tasks) return;

    int32_t *H = s_H[threadIdx.x];
    int32_t *E = s_E[threadIdx.x];

    TblastnGapTask t = tasks[idx];
    const uint8_t *q_seq = q_pool + t.q_off;
    const uint8_t *s_seq = subj_concat + t.s_off;

    int32_t left = gpu_gapped_half_score_t<GAP_T1_RING>(
        q_seq + t.seed_q, (int32_t)t.seed_q,
        s_seq + t.seed_s, (int32_t)t.seed_s,
        -1, gap_open, gap_extend, x_drop_gap, H, E);
    int32_t right = (left != INT32_MIN)
        ? gpu_gapped_half_score_t<GAP_T1_RING>(
              q_seq + t.seed_q, (int32_t)(t.q_len - t.seed_q),
              s_seq + t.seed_s, (int32_t)(t.s_len - t.seed_s),
              +1, gap_open, gap_extend, x_drop_gap, H, E)
        : INT32_MIN;

    if (left == INT32_MIN || right == INT32_MIN) {
        out_scores[idx] = INT32_MIN;
        uint32_t slot = atomicAdd(overflow_cnt, 1u);
        overflow_idx[slot] = idx;
    } else {
        out_scores[idx] = left + right;
    }
}

__global__ void k_gapped_tier2_global(
    const uint8_t        * __restrict__ q_pool,
    const uint8_t        * __restrict__ subj_concat,
    const TblastnGapTask * __restrict__ tasks,
    const uint32_t       * __restrict__ overflow_idx,
    uint32_t                            num_overflow,
    int32_t                             gap_open,
    int32_t                             gap_extend,
    int32_t                             x_drop_gap,
    int32_t              * __restrict__ scratch,
    int32_t              * __restrict__ out_scores
) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t stride = gridDim.x * blockDim.x;
    if (tid >= GAP_T2_THREADS) return;

    int32_t *H = scratch + (size_t)tid * (2 * GAP_T2_RING);
    int32_t *E = H + GAP_T2_RING;

    for (uint32_t oi = tid; oi < num_overflow; oi += stride) {
        uint32_t idx = overflow_idx[oi];
        TblastnGapTask t = tasks[idx];
        const uint8_t *q_seq = q_pool + t.q_off;
        const uint8_t *s_seq = subj_concat + t.s_off;

        int32_t left = gpu_gapped_half_score_t<GAP_T2_RING>(
            q_seq + t.seed_q, (int32_t)t.seed_q,
            s_seq + t.seed_s, (int32_t)t.seed_s,
            -1, gap_open, gap_extend, x_drop_gap, H, E);
        if (left == INT32_MIN) {
            out_scores[idx] = INT32_MIN;
            continue;
        }
        int32_t right = gpu_gapped_half_score_t<GAP_T2_RING>(
            q_seq + t.seed_q, (int32_t)(t.q_len - t.seed_q),
            s_seq + t.seed_s, (int32_t)(t.s_len - t.seed_s),
            +1, gap_open, gap_extend, x_drop_gap, H, E);
        if (right == INT32_MIN) {
            out_scores[idx] = INT32_MIN;
            continue;
        }
        out_scores[idx] = left + right;
    }
}

extern "C" {

EXPORT int tblastn_cuda_abi_version(void) { return TBLASTN_CUDA_ABI_VERSION; }

EXPORT int tblastn_cuda_device_count(void) {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess) return 0;
    return count;
}

EXPORT int tblastn_cuda_device_info(int device_id, char *name_buf, int name_len,
                                    int *cc_major, int *cc_minor, uint64_t *vram_bytes) {
    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, device_id) != cudaSuccess) return -1;
    if (name_buf && name_len > 0) {
        strncpy(name_buf, prop.name, (size_t)(name_len - 1));
        name_buf[name_len - 1] = '\0';
    }
    if (cc_major) *cc_major = prop.major;
    if (cc_minor) *cc_minor = prop.minor;
    if (vram_bytes) *vram_bytes = (uint64_t)prop.totalGlobalMem;
    return 0;
}

EXPORT TblastnCudaCtx *tblastn_cuda_create(int device_id) {
    if (cudaSetDevice(device_id) != cudaSuccess) return nullptr;
    TblastnCudaCtx *ctx = (TblastnCudaCtx *)calloc(1, sizeof(TblastnCudaCtx));
    if (!ctx) return nullptr;
    ctx->device_id = device_id;
    cudaFuncSetAttribute(k_gapped_tier1_smem, cudaFuncAttributePreferredSharedMemoryCarveout,
                         cudaSharedmemCarveoutMaxShared);
    if (cudaStreamCreate(&ctx->stream) != cudaSuccess) {
        free(ctx);
        return nullptr;
    }
    if (cudaMalloc(&ctx->d_hit_count, sizeof(uint32_t)) != cudaSuccess ||
        cudaMalloc(&ctx->d_overflow_cnt, sizeof(uint32_t)) != cudaSuccess ||
        cudaMalloc(&ctx->d_frames, 8 * sizeof(int8_t)) != cudaSuccess) {
        tblastn_cuda_destroy(ctx);
        return nullptr;
    }
    return ctx;
}

EXPORT void tblastn_cuda_destroy(TblastnCudaCtx *ctx) {
    if (!ctx) return;
    cudaSetDevice(ctx->device_id);
    if (ctx->stream) cudaStreamDestroy(ctx->stream);
    cudaFree(ctx->d_q_concat);
    cudaFree(ctx->d_q_pos_to_unit);
    cudaFree(ctx->d_q_unit_cutoffs);
    for (int i = 0; i < TBLASTN_CUDA_MAX_SEEDS; ++i) {
        cudaFree(ctx->seeds[i].d_bitset);
        cudaFree(ctx->seeds[i].d_offsets);
        cudaFree(ctx->seeds[i].d_entries);
    }
    cudaFree(ctx->d_subj_concat);
    cudaFree(ctx->d_subj_a10);
    cudaFree(ctx->d_hits);
    cudaFree(ctx->d_hit_count);
    cudaFree(ctx->d_gap_tasks);
    cudaFree(ctx->d_gap_scores);
    cudaFree(ctx->d_overflow_idx);
    cudaFree(ctx->d_overflow_cnt);
    cudaFree(ctx->d_gap_scratch);
    cudaFree(ctx->d_nt_concat);
    cudaFree(ctx->d_nt_offsets);
    cudaFree(ctx->d_nt_lens);
    cudaFree(ctx->d_frames);
    cudaFree(ctx->d_aa_offsets);
    free(ctx);
}

EXPORT int tblastn_cuda_set_matrix(TblastnCudaCtx *ctx, const int8_t *matrix_26x26) {
    if (!ctx || !matrix_26x26) return -1;
    if (cudaSetDevice(ctx->device_id) != cudaSuccess) return -1;
    return (cudaMemcpyToSymbol(c_matrix, matrix_26x26, ALPHA_SIZE * ALPHA_SIZE) == cudaSuccess) ? 0 : -1;
}

EXPORT int tblastn_cuda_upload_queries(
    TblastnCudaCtx *ctx,
    const uint8_t  *q_concat,
    uint32_t        q_concat_len,
    const uint32_t *q_pos_to_unit,
    const int32_t  *q_unit_cutoffs,
    uint32_t        num_q_units
) {
    if (!ctx) return -1;
    if (cudaSetDevice(ctx->device_id) != cudaSuccess) return -1;
    if (ensure_buf((void **)&ctx->d_q_concat, &ctx->cap_q_concat, q_concat_len) != 0 ||
        ensure_buf((void **)&ctx->d_q_pos_to_unit, &ctx->cap_q_pos_to_unit, (size_t)q_concat_len * sizeof(uint32_t)) != 0 ||
        ensure_buf((void **)&ctx->d_q_unit_cutoffs, &ctx->cap_q_unit_cutoffs, (size_t)(num_q_units + 1) * sizeof(int32_t)) != 0)
        return -1;
    cudaMemcpyAsync(ctx->d_q_concat, q_concat, q_concat_len, cudaMemcpyHostToDevice, ctx->stream);
    cudaMemcpyAsync(ctx->d_q_pos_to_unit, q_pos_to_unit, (size_t)q_concat_len * sizeof(uint32_t), cudaMemcpyHostToDevice, ctx->stream);
    cudaMemcpyAsync(ctx->d_q_unit_cutoffs, q_unit_cutoffs, (size_t)num_q_units * sizeof(int32_t), cudaMemcpyHostToDevice, ctx->stream);
    return (cudaStreamSynchronize(ctx->stream) == cudaSuccess) ? 0 : -1;
}

EXPORT int tblastn_cuda_upload_seed(
    TblastnCudaCtx *ctx,
    uint32_t        seed_idx,
    const uint8_t   mask[6],
    const uint32_t *bitset,
    uint32_t        bitset_words,
    const uint32_t *offsets,
    uint32_t        offsets_len,
    const uint32_t *entries,
    uint32_t        entries_len
) {
    if (!ctx || seed_idx >= TBLASTN_CUDA_MAX_SEEDS) return -1;
    if (cudaSetDevice(ctx->device_id) != cudaSuccess) return -1;
    GpuSeedSlot *s = &ctx->seeds[seed_idx];
    memcpy(s->mask, mask, 6);
    s->span = (uint32_t)mask[5] + 1u;
    if (ensure_buf((void **)&s->d_bitset, &s->cap_bitset, (size_t)bitset_words * sizeof(uint32_t)) != 0 ||
        ensure_buf((void **)&s->d_offsets, &s->cap_offsets, (size_t)offsets_len * sizeof(uint32_t)) != 0 ||
        ensure_buf((void **)&s->d_entries, &s->cap_entries, (size_t)(entries_len + 1) * sizeof(uint32_t)) != 0)
        return -1;
    cudaMemcpyAsync(s->d_bitset, bitset, (size_t)bitset_words * sizeof(uint32_t), cudaMemcpyHostToDevice, ctx->stream);
    cudaMemcpyAsync(s->d_offsets, offsets, (size_t)offsets_len * sizeof(uint32_t), cudaMemcpyHostToDevice, ctx->stream);
    if (entries_len > 0) {
        cudaMemcpyAsync(s->d_entries, entries, (size_t)entries_len * sizeof(uint32_t), cudaMemcpyHostToDevice, ctx->stream);
    }
    return (cudaStreamSynchronize(ctx->stream) == cudaSuccess) ? 0 : -1;
}

EXPORT int tblastn_cuda_translate_subjects(
    TblastnCudaCtx *ctx,
    const uint8_t  *nt_concat,
    uint32_t        nt_total_len,
    const uint32_t *nt_offsets,
    const uint32_t *nt_lens,
    uint32_t        num_nt_seqs,
    const int8_t   *frames,
    uint32_t        num_frames,
    const uint8_t  *gcode_64,
    uint8_t        *out_aa_concat,
    const uint32_t *out_aa_offsets,
    uint32_t        out_aa_total_len
) {
    if (!ctx || num_nt_seqs == 0 || num_frames == 0 || num_frames > 6) return -1;
    if (cudaSetDevice(ctx->device_id) != cudaSuccess) return -1;
    uint32_t total_tasks = num_nt_seqs * num_frames;
    if (total_tasks > 65535) return -2;

    if (cudaMemcpyToSymbolAsync(c_gcode, gcode_64, 64, 0, cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess)
        return -1;
    if (ensure_buf((void **)&ctx->d_nt_concat, &ctx->cap_nt_concat, nt_total_len) != 0 ||
        ensure_buf((void **)&ctx->d_nt_offsets, &ctx->cap_nt_offsets, num_nt_seqs * sizeof(uint32_t)) != 0 ||
        ensure_buf((void **)&ctx->d_nt_lens, &ctx->cap_nt_lens, num_nt_seqs * sizeof(uint32_t)) != 0 ||
        ensure_buf((void **)&ctx->d_aa_offsets, &ctx->cap_aa_offsets, total_tasks * sizeof(uint32_t)) != 0 ||
        ensure_buf((void **)&ctx->d_subj_concat, &ctx->cap_subj_concat, out_aa_total_len) != 0 ||
        ensure_buf((void **)&ctx->d_subj_a10, &ctx->cap_subj_a10, out_aa_total_len) != 0)
        return -1;

    cudaMemcpyAsync(ctx->d_nt_concat, nt_concat, nt_total_len, cudaMemcpyHostToDevice, ctx->stream);
    cudaMemcpyAsync(ctx->d_nt_offsets, nt_offsets, num_nt_seqs * sizeof(uint32_t), cudaMemcpyHostToDevice, ctx->stream);
    cudaMemcpyAsync(ctx->d_nt_lens, nt_lens, num_nt_seqs * sizeof(uint32_t), cudaMemcpyHostToDevice, ctx->stream);
    cudaMemcpyAsync(ctx->d_frames, frames, num_frames * sizeof(int8_t), cudaMemcpyHostToDevice, ctx->stream);
    cudaMemcpyAsync(ctx->d_aa_offsets, out_aa_offsets, total_tasks * sizeof(uint32_t), cudaMemcpyHostToDevice, ctx->stream);
    cudaMemsetAsync(ctx->d_subj_concat, SENTINEL_AA, out_aa_total_len, ctx->stream);

    uint32_t blocks_x = (total_tasks < 128) ? 64u : 4u;
    dim3 grid(blocks_x, total_tasks, 1);
    k_translate_batch<<<grid, 256, 0, ctx->stream>>>(
        ctx->d_nt_concat, ctx->d_nt_offsets, ctx->d_nt_lens,
        num_nt_seqs, ctx->d_frames, num_frames,
        ctx->d_subj_concat, ctx->d_aa_offsets);

    uint32_t conv_blocks = (out_aa_total_len + 255u) / 256u;
    if (conv_blocks > 4096u) conv_blocks = 4096u;
    k_convert_a10<<<conv_blocks, 256, 0, ctx->stream>>>(
        ctx->d_subj_concat, ctx->d_subj_a10, out_aa_total_len);

    ctx->cur_subj_len = out_aa_total_len;
    cudaMemcpyAsync(out_aa_concat, ctx->d_subj_concat, out_aa_total_len, cudaMemcpyDeviceToHost, ctx->stream);
    return (cudaStreamSynchronize(ctx->stream) == cudaSuccess) ? 0 : -1;
}

EXPORT int tblastn_cuda_upload_subjects(
    TblastnCudaCtx *ctx,
    const uint8_t  *subj_concat,
    uint32_t        subj_concat_len
) {
    if (!ctx) return -1;
    if (cudaSetDevice(ctx->device_id) != cudaSuccess) return -1;
    if (ensure_buf((void **)&ctx->d_subj_concat, &ctx->cap_subj_concat, subj_concat_len) != 0 ||
        ensure_buf((void **)&ctx->d_subj_a10, &ctx->cap_subj_a10, subj_concat_len) != 0)
        return -1;
    cudaMemcpyAsync(ctx->d_subj_concat, subj_concat, subj_concat_len, cudaMemcpyHostToDevice, ctx->stream);
    uint32_t conv_blocks = (subj_concat_len + 255u) / 256u;
    if (conv_blocks > 4096u) conv_blocks = 4096u;
    if (conv_blocks == 0u) conv_blocks = 1u;
    k_convert_a10<<<conv_blocks, 256, 0, ctx->stream>>>(
        ctx->d_subj_concat, ctx->d_subj_a10, subj_concat_len);
    ctx->cur_subj_len = subj_concat_len;
    return (cudaStreamSynchronize(ctx->stream) == cudaSuccess) ? 0 : -1;
}

EXPORT int tblastn_cuda_scan_all_seeds(
    TblastnCudaCtx *ctx,
    uint32_t        num_seeds,
    int32_t         seed_score_min,
    int32_t         x_drop_ungap,
    TblastnRawHit  *out_hits,
    uint32_t        max_hits,
    uint32_t       *out_num_hits
) {
    if (!ctx || !out_num_hits || num_seeds > TBLASTN_CUDA_MAX_SEEDS) return -1;
    if (cudaSetDevice(ctx->device_id) != cudaSuccess) return -1;
    if (ctx->cur_subj_len < 6 || num_seeds == 0) {
        *out_num_hits = 0;
        return 0;
    }

    if (ensure_buf((void **)&ctx->d_hits, &ctx->cap_hits, (size_t)max_hits * sizeof(TblastnRawHit)) != 0)
        return -1;
    cudaMemsetAsync(ctx->d_hit_count, 0, sizeof(uint32_t), ctx->stream);

    for (uint32_t si = 0; si < num_seeds; ++si) {
        GpuSeedSlot *s = &ctx->seeds[si];
        if (ctx->cur_subj_len < s->span) continue;
        uint32_t pos_end = ctx->cur_subj_len - s->span + 1u;
        uint32_t blocks = (pos_end + 255u) / 256u;
        if (blocks > 8192u) blocks = 8192u;
        if (blocks == 0u) blocks = 1u;

        k_scan_spaced_seed<<<blocks, 256, 0, ctx->stream>>>(
            ctx->d_subj_concat, ctx->d_subj_a10, pos_end,
            s->mask[0], s->mask[1], s->mask[2], s->mask[3], s->mask[4], s->mask[5],
            ctx->d_q_concat, ctx->d_q_pos_to_unit, ctx->d_q_unit_cutoffs,
            s->d_bitset, s->d_offsets, s->d_entries,
            seed_score_min, x_drop_ungap,
            ctx->d_hits, max_hits, ctx->d_hit_count);
    }

    uint32_t count = 0;
    cudaMemcpyAsync(&count, ctx->d_hit_count, sizeof(uint32_t), cudaMemcpyDeviceToHost, ctx->stream);
    if (cudaStreamSynchronize(ctx->stream) != cudaSuccess) return -1;

    uint32_t to_copy = (count < max_hits) ? count : max_hits;
    if (to_copy > 0) {
        cudaMemcpyAsync(out_hits, ctx->d_hits, (size_t)to_copy * sizeof(TblastnRawHit), cudaMemcpyDeviceToHost, ctx->stream);
        if (cudaStreamSynchronize(ctx->stream) != cudaSuccess) return -1;
    }
    *out_num_hits = count;
    return 0;
}

EXPORT int tblastn_cuda_gapped_score_batch(
    TblastnCudaCtx       *ctx,
    const TblastnGapTask *tasks,
    uint32_t              num_tasks,
    int32_t               gap_open,
    int32_t               gap_extend,
    int32_t               x_drop_gap,
    int32_t              *out_scores
) {
    if (!ctx || num_tasks == 0) return 0;
    if (cudaSetDevice(ctx->device_id) != cudaSuccess) return -1;

    if (ensure_buf((void **)&ctx->d_gap_tasks, &ctx->cap_gap_tasks, (size_t)num_tasks * sizeof(TblastnGapTask)) != 0 ||
        ensure_buf((void **)&ctx->d_gap_scores, &ctx->cap_gap_scores, (size_t)num_tasks * sizeof(int32_t)) != 0 ||
        ensure_buf((void **)&ctx->d_overflow_idx, &ctx->cap_overflow_idx, (size_t)num_tasks * sizeof(uint32_t)) != 0)
        return -1;

    cudaMemcpyAsync(ctx->d_gap_tasks, tasks, (size_t)num_tasks * sizeof(TblastnGapTask), cudaMemcpyHostToDevice, ctx->stream);
    cudaMemsetAsync(ctx->d_overflow_cnt, 0, sizeof(uint32_t), ctx->stream);

    uint32_t t1_blocks = (num_tasks + GAP_T1_BLK - 1u) / GAP_T1_BLK;
    k_gapped_tier1_smem<<<t1_blocks, GAP_T1_BLK, 0, ctx->stream>>>(
        ctx->d_q_concat, ctx->d_subj_concat, ctx->d_gap_tasks, num_tasks,
        gap_open, gap_extend, x_drop_gap,
        ctx->d_gap_scores, ctx->d_overflow_idx, ctx->d_overflow_cnt);

    uint32_t n_overflow = 0;
    cudaMemcpyAsync(&n_overflow, ctx->d_overflow_cnt, sizeof(uint32_t), cudaMemcpyDeviceToHost, ctx->stream);
    if (cudaStreamSynchronize(ctx->stream) != cudaSuccess) return -1;

    if (n_overflow > 0) {
        if (!ctx->d_gap_scratch) {
            size_t sz = (size_t)GAP_T2_THREADS * (2 * GAP_T2_RING) * sizeof(int32_t);
            if (cudaMalloc(&ctx->d_gap_scratch, sz) != cudaSuccess) return -1;
        }
        uint32_t t2_threads = 128;
        uint32_t t2_blocks = (n_overflow + t2_threads - 1u) / t2_threads;
        uint32_t max_b = GAP_T2_THREADS / t2_threads;
        if (t2_blocks > max_b) t2_blocks = max_b;
        k_gapped_tier2_global<<<t2_blocks, t2_threads, 0, ctx->stream>>>(
            ctx->d_q_concat, ctx->d_subj_concat, ctx->d_gap_tasks,
            ctx->d_overflow_idx, n_overflow,
            gap_open, gap_extend, x_drop_gap,
            ctx->d_gap_scratch, ctx->d_gap_scores);
    }

    cudaMemcpyAsync(out_scores, ctx->d_gap_scores, (size_t)num_tasks * sizeof(int32_t), cudaMemcpyDeviceToHost, ctx->stream);
    return (cudaStreamSynchronize(ctx->stream) == cudaSuccess) ? 0 : -1;
}

} /* extern "C" */
