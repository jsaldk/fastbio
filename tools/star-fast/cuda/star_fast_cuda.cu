#include "../include/star_fast_cuda.h"
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define STAR_API __attribute__((visibility("default")))
#define NEG_INF (-100000000)

struct StarCudaCtx {
    int32_t   device_id;
    uint8_t  *d_genome;
    uint64_t  genome_len;
    uint32_t *d_sa;
    uint64_t  sa_len;
    uint32_t *d_sa_index;
    uint64_t  sa_index_len;
    uint32_t  k_bases;

    /* Persistent scratch buffers resized on demand to avoid per-batch cudaMalloc */
    uint8_t      *d_reads_fwd;
    uint8_t      *d_reads_rc;
    uint64_t      cap_read_bases;
    uint32_t     *d_read_offsets;
    uint16_t     *d_read_lens;
    uint16_t     *d_seed_counts;
    uint32_t      cap_reads;
    StarCudaSeed *d_seeds;
    uint64_t      cap_seeds;

    uint8_t          *d_sw_reads;
    uint64_t          cap_sw_reads;
    StarCudaSwTask   *d_sw_tasks;
    StarCudaSwResult *d_sw_results;
    uint32_t          cap_sw_tasks;
};

static inline int ensure_buf(void **ptr, uint64_t *cap, uint64_t need_bytes) {
    if (need_bytes <= *cap) return 0;
    if (*ptr) {
        cudaFree(*ptr);
        *ptr = nullptr;
        *cap = 0;
    }
    uint64_t alloc = need_bytes < 4096 ? 4096 : need_bytes;
    if (cudaMalloc(ptr, (size_t)alloc) != cudaSuccess) return -1;
    *cap = alloc;
    return 0;
}

__device__ __forceinline__ int cmp_suffix_at_depth(
    const uint8_t * __restrict__ genome,
    uint64_t genome_len,
    uint32_t suf,
    const uint8_t * __restrict__ q,
    uint32_t q_rem,
    uint32_t start_d,
    uint32_t *out_lcp
) {
    uint32_t d = start_d;
    uint32_t max_d = q_rem;
    if ((uint64_t)suf + max_d > genome_len) {
        max_d = (uint32_t)(genome_len - suf);
    }
    while (d < max_d) {
        uint8_t gb = genome[suf + d];
        uint8_t qb = q[d];
        if (gb != qb || gb >= 4u) {
            *out_lcp = d;
            return (gb < qb) ? -1 : 1;
        }
        ++d;
    }
    *out_lcp = d;
    if (d == q_rem) return 0;
    return -1;
}

/* Exact deterministic MMP lookup identical to CPU index::find_mmp */
__device__ void gpu_find_mmp(
    const uint8_t  * __restrict__ genome,
    uint64_t                      genome_len,
    const uint32_t * __restrict__ sa,
    const uint32_t * __restrict__ sa_index,
    uint32_t                      k_bases,
    const uint8_t  * __restrict__ q,
    uint32_t                      q_rem,
    uint32_t                     *out_len,
    uint32_t                     *out_lo,
    uint32_t                     *out_hi
) {
    *out_len = 0;
    *out_lo = 0;
    *out_hi = 0;
    if (q_rem < k_bases) return;

    uint32_t code = 0;
    for (uint32_t i = 0; i < k_bases; ++i) {
        uint8_t b = q[i];
        if (b >= 4u) return;
        code = (code << 2) | (uint32_t)b;
    }

    uint32_t lo = sa_index[code];
    uint32_t hi = sa_index[code + 1u];
    if (lo >= hi) return;

    /* Fast path: unique k-mer bucket (matches CPU exactly) */
    if (hi - lo == 1u) {
        uint32_t suf = sa[lo];
        uint32_t d = k_bases;
        uint32_t max_d = q_rem;
        if ((uint64_t)suf + max_d > genome_len) max_d = (uint32_t)(genome_len - suf);
        while (d < max_d) {
            uint8_t gb = genome[suf + d];
            uint8_t qb = q[d];
            if (gb != qb || gb >= 4u) break;
            ++d;
        }
        *out_len = d;
        *out_lo = lo;
        *out_hi = hi;
        return;
    }

    /* Find the maximum exact match length within [lo, hi) using binary search */
    uint32_t cur_lo = lo;
    uint32_t cur_hi = hi;
    uint32_t best_len = k_bases;
    uint32_t best_lo = lo;
    uint32_t best_hi = hi;

    /* First binary search for the lower bound of the full query q[0..q_rem] */
    uint32_t l = lo, r = hi;
    while (l < r) {
        uint32_t mid = l + ((r - l) >> 1);
        uint32_t lcp = 0;
        int c = cmp_suffix_at_depth(genome, genome_len, sa[mid], q, q_rem, k_bases, &lcp);
        if (c < 0) {
            l = mid + 1u;
        } else {
            r = mid;
        }
    }

    /* Check LCP at l and l-1 (the closest suffixes lexicographically!) */
    uint32_t lcp_r = 0, lcp_l = 0;
    if (l < hi) {
        uint32_t d = k_bases;
        uint32_t suf = sa[l];
        uint32_t max_d = q_rem;
        if ((uint64_t)suf + max_d > genome_len) max_d = (uint32_t)(genome_len - suf);
        while (d < max_d) {
            uint8_t gb = genome[suf + d];
            uint8_t qb = q[d];
            if (gb != qb || gb >= 4u) break;
            ++d;
        }
        lcp_r = d;
    }
    if (l > lo) {
        uint32_t d = k_bases;
        uint32_t suf = sa[l - 1u];
        uint32_t max_d = q_rem;
        if ((uint64_t)suf + max_d > genome_len) max_d = (uint32_t)(genome_len - suf);
        while (d < max_d) {
            uint8_t gb = genome[suf + d];
            uint8_t qb = q[d];
            if (gb != qb || gb >= 4u) break;
            ++d;
        }
        lcp_l = d;
    }

    best_len = (lcp_r >= lcp_l) ? lcp_r : lcp_l;
    if (best_len < k_bases) {
        best_len = k_bases;
    }

    /* Narrow exact SA range [best_lo, best_hi) matching q[0..best_len] */
    if (best_len == k_bases) {
        best_lo = cur_lo;
        best_hi = cur_hi;
    } else {
        /* Lower bound for q[0..best_len] */
        uint32_t a = lo, b = hi;
        while (a < b) {
            uint32_t mid = a + ((b - a) >> 1);
            uint32_t lcp = 0;
            int c = cmp_suffix_at_depth(genome, genome_len, sa[mid], q, best_len, k_bases, &lcp);
            if (c < 0) a = mid + 1u;
            else b = mid;
        }
        best_lo = a;
        /* Upper bound for q[0..best_len] */
        a = best_lo;
        b = hi;
        while (a < b) {
            uint32_t mid = a + ((b - a) >> 1);
            uint32_t lcp = 0;
            int c = cmp_suffix_at_depth(genome, genome_len, sa[mid], q, best_len, k_bases, &lcp);
            if (c <= 0) a = mid + 1u;
            else b = mid;
        }
        best_hi = a;
    }

    *out_len = best_len;
    *out_lo = best_lo;
    *out_hi = best_hi;
}

__global__ void kernel_seed_batch(
    const uint8_t  * __restrict__ genome,
    uint64_t                      genome_len,
    const uint32_t * __restrict__ sa,
    const uint32_t * __restrict__ sa_index,
    uint32_t                      k_bases,
    const uint8_t  * __restrict__ reads_fwd,
    const uint8_t  * __restrict__ reads_rc,
    const uint32_t * __restrict__ read_offsets,
    const uint16_t * __restrict__ read_lens,
    uint32_t                      n_reads,
    uint32_t                      seed_split_min,
    uint32_t                      seed_multimap_nmax,
    uint32_t                      seed_search_start_lmax,
    uint32_t                      max_seeds_per_read,
    StarCudaSeed   * __restrict__ out_seeds,
    uint16_t       * __restrict__ out_seed_counts
) {
    uint32_t rid = blockIdx.x * blockDim.x + threadIdx.x;
    if (rid >= n_reads) return;

    uint32_t roff = read_offsets[rid];
    uint32_t rlen = (uint32_t)read_lens[rid];
    uint32_t base_out = rid * max_seeds_per_read;
    uint32_t n_out = 0;

    uint32_t min_seed = seed_split_min > k_bases ? seed_split_min : k_bases;
    uint32_t step_max = seed_search_start_lmax > 0 ? seed_search_start_lmax : 50u;

    /* Fast probe at pos=0 on both strands first (identical to CPU collect_mmp_seeds) */
    uint32_t mlen0 = 0, slo0 = 0, shi0 = 0;
    uint32_t mlen1 = 0, slo1 = 0, shi1 = 0;
    const uint8_t *q_fwd = reads_fwd + roff;
    const uint8_t *q_rc  = reads_rc + roff;
    if (rlen >= k_bases && q_fwd[0] < 4u) {
        gpu_find_mmp(genome, genome_len, sa, sa_index, k_bases, q_fwd, rlen, &mlen0, &slo0, &shi0);
    }
    if (rlen >= k_bases && q_rc[0] < 4u) {
        gpu_find_mmp(genome, genome_len, sa, sa_index, k_bases, q_rc, rlen, &mlen1, &slo1, &shi1);
    }
    uint32_t cnt0 = shi0 - slo0;
    uint32_t cnt1 = shi1 - slo1;
    bool exact0 = (mlen0 == rlen && cnt0 > 0 && cnt0 <= seed_multimap_nmax);
    bool exact1 = (mlen1 == rlen && cnt1 > 0 && cnt1 <= seed_multimap_nmax);
    if (exact0 || exact1) {
        if (exact0 && n_out < max_seeds_per_read) {
            StarCudaSeed s = { slo0, shi0, 0, (uint16_t)mlen0, 0, 0, 0 };
            out_seeds[base_out + n_out++] = s;
        }
        if (exact1 && n_out < max_seeds_per_read) {
            StarCudaSeed s = { slo1, shi1, 0, (uint16_t)mlen1, 1, 0, 0 };
            out_seeds[base_out + n_out++] = s;
        }
        out_seed_counts[rid] = (uint16_t)n_out;
        return;
    }

    for (uint8_t strand = 0; strand < 2; ++strand) {
        const uint8_t *q = (strand == 0) ? q_fwd : q_rc;
        uint32_t pos = 0;
        while (pos + k_bases <= rlen && n_out < max_seeds_per_read) {
            if (q[pos] >= 4u) {
                ++pos;
                continue;
            }
            uint32_t mlen = 0, slo = 0, shi = 0;
            if (pos == 0) {
                if (strand == 0) { mlen = mlen0; slo = slo0; shi = shi0; }
                else             { mlen = mlen1; slo = slo1; shi = shi1; }
            } else {
                gpu_find_mmp(genome, genome_len, sa, sa_index, k_bases,
                             q + pos, rlen - pos, &mlen, &slo, &shi);
            }
            uint32_t cnt = shi - slo;
            if (mlen >= min_seed && cnt > 0 && cnt <= seed_multimap_nmax) {
                StarCudaSeed s;
                s.sa_lo = slo;
                s.sa_hi = shi;
                s.q_pos = (uint16_t)pos;
                s.mmp_len = (uint16_t)mlen;
                s.strand = strand;
                s._pad0 = 0;
                s._pad1 = 0;
                out_seeds[base_out + n_out] = s;
                ++n_out;
            }
            uint32_t adv = mlen;
            if (adv == 0) adv = 1;
            else if (adv > step_max) adv = step_max;
            if (pos + mlen == rlen && pos > 0) {
                break;
            }
            pos += adv;
        }
    }
    out_seed_counts[rid] = (uint16_t)n_out;
}

__global__ void kernel_banded_sw_batch(
    const uint8_t        * __restrict__ genome,
    const uint8_t        * __restrict__ read_buf,
    const StarCudaSwTask * __restrict__ tasks,
    uint32_t                            n_tasks,
    StarCudaSwResult     * __restrict__ out_results
) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_tasks) return;

    StarCudaSwTask t = tasks[tid];
    const uint8_t *q = read_buf + t.q_off;
    const uint8_t *r = genome + t.g_off;
    uint32_t q_len = t.q_len;
    uint32_t r_len = t.g_len;
    int32_t band = t.band < 1 ? 1 : t.band;

    if (q_len == 0 || r_len == 0 || r_len > 511) {
        out_results[tid].best_score = 0;
        out_results[tid].best_q_end = 0;
        out_results[tid].best_g_end = 0;
        return;
    }

    int32_t h_prev[512];
    int32_t h_curr[512];
    int32_t e_prev[512];
    int32_t e_curr[512];

    for (uint32_t j = 0; j <= r_len; ++j) {
        h_prev[j] = NEG_INF;
        e_prev[j] = NEG_INF;
    }
    h_prev[0] = 0;
    uint32_t j_init = (uint32_t)band < r_len ? (uint32_t)band : r_len;
    for (uint32_t j = 1; j <= j_init; ++j) {
        h_prev[j] = t.del_open + (int32_t)j * t.del_base;
    }

    int32_t best_score = 0;
    uint16_t best_q = 0;
    uint16_t best_r = 0;

    for (uint32_t i = 1; i <= q_len; ++i) {
        int32_t j_lo = (int32_t)i - band;
        int32_t j_hi = (int32_t)i + band;
        if (j_lo < 1) j_lo = 1;
        if (j_hi > (int32_t)r_len) j_hi = (int32_t)r_len;

        if ((int32_t)i <= band) {
            h_curr[0] = t.ins_open + (int32_t)i * t.ins_base;
            e_curr[0] = h_curr[0];
        } else {
            h_curr[0] = NEG_INF;
            e_curr[0] = NEG_INF;
        }
        if (j_lo > 1) {
            h_curr[j_lo - 1] = NEG_INF;
            e_curr[j_lo - 1] = NEG_INF;
        }
        if (j_hi < (int32_t)r_len) {
            h_prev[j_hi + 1] = NEG_INF;
            e_prev[j_hi + 1] = NEG_INF;
        }

        uint8_t qb = q[i - 1u];
        int32_t f_val = NEG_INF;
        for (int32_t j = j_lo; j <= j_hi; ++j) {
            uint8_t rb = r[j - 1];
            int32_t sub = (qb >= 4u || rb >= 4u) ? 0 : (qb == rb ? 1 : -1);
            int32_t diag = h_prev[j - 1] + sub;

            int32_t e_val = e_prev[j] + t.ins_base;
            int32_t e_op = h_prev[j] + t.ins_open + t.ins_base;
            if (e_op > e_val) e_val = e_op;
            e_curr[j] = e_val;

            int32_t f_ext = f_val + t.del_base;
            int32_t f_op = h_curr[j - 1] + t.del_open + t.del_base;
            f_val = f_ext > f_op ? f_ext : f_op;

            int32_t h = diag > e_val ? diag : e_val;
            if (f_val > h) h = f_val;
            h_curr[j] = h;

            if (h > best_score) {
                best_score = h;
                best_q = (uint16_t)i;
                best_r = (uint16_t)j;
            }
        }
        for (int32_t j = j_lo > 1 ? j_lo - 1 : 0; j <= j_hi; ++j) {
            h_prev[j] = h_curr[j];
            e_prev[j] = e_curr[j];
        }
    }

    out_results[tid].best_score = best_score;
    out_results[tid].best_q_end = best_q;
    out_results[tid].best_g_end = best_r;
}

extern "C" {

STAR_API int32_t star_cuda_abi_version(void) {
    return STAR_CUDA_ABI_VERSION;
}

STAR_API int32_t star_cuda_device_count(void) {
    int cnt = 0;
    if (cudaGetDeviceCount(&cnt) != cudaSuccess) return 0;
    return (int32_t)cnt;
}

STAR_API int32_t star_cuda_device_info(
    int32_t device_id,
    char *name_buf,
    int32_t name_buf_len,
    int32_t *cc_major,
    int32_t *cc_minor,
    uint64_t *vram_bytes
) {
    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, device_id) != cudaSuccess) return -1;
    if (name_buf && name_buf_len > 0) {
        strncpy(name_buf, prop.name, (size_t)(name_buf_len - 1));
        name_buf[name_buf_len - 1] = '\0';
    }
    if (cc_major) *cc_major = prop.major;
    if (cc_minor) *cc_minor = prop.minor;
    if (vram_bytes) *vram_bytes = (uint64_t)prop.totalGlobalMem;
    return 0;
}

STAR_API void *star_cuda_create(int32_t device_id) {
    if (cudaSetDevice(device_id) != cudaSuccess) return nullptr;
    if (cudaFree(nullptr) != cudaSuccess) return nullptr;
    StarCudaCtx *ctx = (StarCudaCtx *)calloc(1, sizeof(StarCudaCtx));
    if (!ctx) return nullptr;
    ctx->device_id = device_id;
    return ctx;
}

STAR_API void star_cuda_destroy(void *vctx) {
    if (!vctx) return;
    StarCudaCtx *ctx = (StarCudaCtx *)vctx;
    cudaSetDevice(ctx->device_id);
    if (ctx->d_genome) cudaFree(ctx->d_genome);
    if (ctx->d_sa) cudaFree(ctx->d_sa);
    if (ctx->d_sa_index) cudaFree(ctx->d_sa_index);
    if (ctx->d_reads_fwd) cudaFree(ctx->d_reads_fwd);
    if (ctx->d_reads_rc) cudaFree(ctx->d_reads_rc);
    if (ctx->d_read_offsets) cudaFree(ctx->d_read_offsets);
    if (ctx->d_read_lens) cudaFree(ctx->d_read_lens);
    if (ctx->d_seed_counts) cudaFree(ctx->d_seed_counts);
    if (ctx->d_seeds) cudaFree(ctx->d_seeds);
    if (ctx->d_sw_reads) cudaFree(ctx->d_sw_reads);
    if (ctx->d_sw_tasks) cudaFree(ctx->d_sw_tasks);
    if (ctx->d_sw_results) cudaFree(ctx->d_sw_results);
    free(ctx);
}

STAR_API int32_t star_cuda_upload_index(
    void *vctx,
    const uint8_t *genome,
    uint64_t genome_len,
    const uint32_t *sa,
    uint64_t sa_len,
    const uint32_t *sa_index,
    uint64_t sa_index_len,
    uint32_t k_bases
) {
    if (!vctx) return -1;
    StarCudaCtx *ctx = (StarCudaCtx *)vctx;
    if (cudaSetDevice(ctx->device_id) != cudaSuccess) return -2;

    if (ctx->d_genome) { cudaFree(ctx->d_genome); ctx->d_genome = nullptr; }
    if (ctx->d_sa) { cudaFree(ctx->d_sa); ctx->d_sa = nullptr; }
    if (ctx->d_sa_index) { cudaFree(ctx->d_sa_index); ctx->d_sa_index = nullptr; }

    if (cudaMalloc(&ctx->d_genome, (size_t)genome_len) != cudaSuccess) return -3;
    if (cudaMalloc(&ctx->d_sa, (size_t)(sa_len * sizeof(uint32_t))) != cudaSuccess) return -4;
    if (cudaMalloc(&ctx->d_sa_index, (size_t)(sa_index_len * sizeof(uint32_t))) != cudaSuccess) return -5;

    if (cudaMemcpy(ctx->d_genome, genome, (size_t)genome_len, cudaMemcpyHostToDevice) != cudaSuccess) return -6;
    if (cudaMemcpy(ctx->d_sa, sa, (size_t)(sa_len * sizeof(uint32_t)), cudaMemcpyHostToDevice) != cudaSuccess) return -7;
    if (cudaMemcpy(ctx->d_sa_index, sa_index, (size_t)(sa_index_len * sizeof(uint32_t)), cudaMemcpyHostToDevice) != cudaSuccess) return -8;

    ctx->genome_len = genome_len;
    ctx->sa_len = sa_len;
    ctx->sa_index_len = sa_index_len;
    ctx->k_bases = k_bases;
    return 0;
}

STAR_API int32_t star_cuda_seed_batch(
    void *vctx,
    const uint8_t *reads_fwd,
    const uint8_t *reads_rc,
    uint64_t total_bases,
    const uint32_t *read_offsets,
    const uint16_t *read_lens,
    uint32_t n_reads,
    uint32_t seed_split_min,
    uint32_t seed_multimap_nmax,
    uint32_t seed_search_start_lmax,
    uint32_t max_seeds_per_read,
    StarCudaSeed *out_seeds,
    uint16_t *out_seed_counts
) {
    if (!vctx || n_reads == 0) return 0;
    StarCudaCtx *ctx = (StarCudaCtx *)vctx;
    if (cudaSetDevice(ctx->device_id) != cudaSuccess) return -1;

    uint64_t need_bases = total_bases > 0 ? total_bases : 1;
    if (need_bases > ctx->cap_read_bases) {
        if (ctx->d_reads_fwd) cudaFree(ctx->d_reads_fwd);
        if (ctx->d_reads_rc) cudaFree(ctx->d_reads_rc);
        if (cudaMalloc(&ctx->d_reads_fwd, (size_t)need_bases) != cudaSuccess) return -2;
        if (cudaMalloc(&ctx->d_reads_rc, (size_t)need_bases) != cudaSuccess) return -2;
        ctx->cap_read_bases = need_bases;
    }
    if (n_reads > ctx->cap_reads) {
        if (ctx->d_read_offsets) cudaFree(ctx->d_read_offsets);
        if (ctx->d_read_lens) cudaFree(ctx->d_read_lens);
        if (ctx->d_seed_counts) cudaFree(ctx->d_seed_counts);
        if (cudaMalloc(&ctx->d_read_offsets, (size_t)n_reads * sizeof(uint32_t)) != cudaSuccess) return -3;
        if (cudaMalloc(&ctx->d_read_lens, (size_t)n_reads * sizeof(uint16_t)) != cudaSuccess) return -3;
        if (cudaMalloc(&ctx->d_seed_counts, (size_t)n_reads * sizeof(uint16_t)) != cudaSuccess) return -3;
        ctx->cap_reads = n_reads;
    }
    uint64_t need_seeds = (uint64_t)n_reads * (uint64_t)max_seeds_per_read;
    if (need_seeds > ctx->cap_seeds) {
        if (ctx->d_seeds) cudaFree(ctx->d_seeds);
        if (cudaMalloc(&ctx->d_seeds, (size_t)(need_seeds * sizeof(StarCudaSeed))) != cudaSuccess) return -4;
        ctx->cap_seeds = need_seeds;
    }

    if (cudaMemcpy(ctx->d_reads_fwd, reads_fwd, (size_t)total_bases, cudaMemcpyHostToDevice) != cudaSuccess) return -5;
    if (cudaMemcpy(ctx->d_reads_rc, reads_rc, (size_t)total_bases, cudaMemcpyHostToDevice) != cudaSuccess) return -5;
    if (cudaMemcpy(ctx->d_read_offsets, read_offsets, (size_t)n_reads * sizeof(uint32_t), cudaMemcpyHostToDevice) != cudaSuccess) return -5;
    if (cudaMemcpy(ctx->d_read_lens, read_lens, (size_t)n_reads * sizeof(uint16_t), cudaMemcpyHostToDevice) != cudaSuccess) return -5;

    uint32_t threads = 256;
    uint32_t blocks = (n_reads + threads - 1u) / threads;
    kernel_seed_batch<<<blocks, threads>>>(
        ctx->d_genome, ctx->genome_len,
        ctx->d_sa, ctx->d_sa_index, ctx->k_bases,
        ctx->d_reads_fwd, ctx->d_reads_rc,
        ctx->d_read_offsets, ctx->d_read_lens,
        n_reads, seed_split_min, seed_multimap_nmax,
        seed_search_start_lmax, max_seeds_per_read,
        ctx->d_seeds, ctx->d_seed_counts
    );
    if (cudaGetLastError() != cudaSuccess) return -6;
    if (cudaDeviceSynchronize() != cudaSuccess) return -7;

    if (cudaMemcpy(out_seed_counts, ctx->d_seed_counts, (size_t)n_reads * sizeof(uint16_t), cudaMemcpyDeviceToHost) != cudaSuccess) return -8;
    if (cudaMemcpy(out_seeds, ctx->d_seeds, (size_t)(need_seeds * sizeof(StarCudaSeed)), cudaMemcpyDeviceToHost) != cudaSuccess) return -9;
    return 0;
}

STAR_API int32_t star_cuda_banded_sw_batch(
    void *vctx,
    const uint8_t *read_buf,
    uint64_t read_buf_len,
    const StarCudaSwTask *tasks,
    uint32_t n_tasks,
    StarCudaSwResult *out_results
) {
    if (!vctx || n_tasks == 0) return 0;
    StarCudaCtx *ctx = (StarCudaCtx *)vctx;
    if (cudaSetDevice(ctx->device_id) != cudaSuccess) return -1;

    uint64_t need_r = read_buf_len > 0 ? read_buf_len : 1;
    if (ensure_buf((void **)&ctx->d_sw_reads, &ctx->cap_sw_reads, need_r) != 0) return -2;
    if (n_tasks > ctx->cap_sw_tasks) {
        if (ctx->d_sw_tasks) cudaFree(ctx->d_sw_tasks);
        if (ctx->d_sw_results) cudaFree(ctx->d_sw_results);
        if (cudaMalloc(&ctx->d_sw_tasks, (size_t)n_tasks * sizeof(StarCudaSwTask)) != cudaSuccess) return -3;
        if (cudaMalloc(&ctx->d_sw_results, (size_t)n_tasks * sizeof(StarCudaSwResult)) != cudaSuccess) return -3;
        ctx->cap_sw_tasks = n_tasks;
    }

    if (cudaMemcpy(ctx->d_sw_reads, read_buf, (size_t)read_buf_len, cudaMemcpyHostToDevice) != cudaSuccess) return -4;
    if (cudaMemcpy(ctx->d_sw_tasks, tasks, (size_t)n_tasks * sizeof(StarCudaSwTask), cudaMemcpyHostToDevice) != cudaSuccess) return -4;

    uint32_t threads = 128;
    uint32_t blocks = (n_tasks + threads - 1u) / threads;
    kernel_banded_sw_batch<<<blocks, threads>>>(
        ctx->d_genome, ctx->d_sw_reads, ctx->d_sw_tasks, n_tasks, ctx->d_sw_results
    );
    if (cudaGetLastError() != cudaSuccess) return -5;
    if (cudaDeviceSynchronize() != cudaSuccess) return -6;

    if (cudaMemcpy(out_results, ctx->d_sw_results, (size_t)n_tasks * sizeof(StarCudaSwResult), cudaMemcpyDeviceToHost) != cudaSuccess) return -7;
    return 0;
}

} /* extern "C" */
