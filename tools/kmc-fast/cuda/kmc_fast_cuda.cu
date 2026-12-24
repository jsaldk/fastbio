#include "kmc_fast_cuda.h"

#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#ifndef KMC_CUDA_FLAVOR
#define KMC_CUDA_FLAVOR "cuda13"
#endif

#define KMC_EXPORT __attribute__((visibility("default")))

static constexpr uint64_t KMC_EMPTY_KEY = 0xFFFFFFFFFFFFFFFFULL;
static constexpr uint32_t KMC_TILE_BASES = 256u;
static constexpr uint32_t KMC_MAX_PROBES = 4096u;
static constexpr size_t KMC_STAGE_BYTES = 64u * 1024u * 1024u;

static thread_local char g_last_err[256] = "ok";

static void set_err(const char *msg) {
    if (!msg) msg = "unknown error";
    snprintf(g_last_err, sizeof(g_last_err), "%s", msg);
}

static void set_cuda_err(const char *ctx, cudaError_t e) {
    snprintf(g_last_err, sizeof(g_last_err), "%s: %s", ctx, cudaGetErrorString(e));
}

struct KmcCudaHandle {
    int k;
    int canonical;
    uint64_t table_slots;
    uint64_t table_mask;
    uint64_t vram_bytes;

    uint64_t *d_keys;
    uint32_t *d_counts;
    uint8_t *d_seq;
    size_t stage_cap;

    unsigned long long *d_distinct;
    uint32_t *d_overflow;
    /* [0]=compact_n, [1]=below_min, [2]=above_max, [3]=total_kmers */
    unsigned long long *d_stats;
    uint64_t *d_out_keys;
    uint32_t *d_out_counts;
    size_t out_cap;
};

__device__ __forceinline__ uint64_t kmc_mix64(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}

__device__ __forceinline__ uint8_t kmc_base_code(uint8_t b) {
    uint8_t u = b & 0xDFu;
    if (u == 'A') return 0u;
    if (u == 'C') return 1u;
    if (u == 'G') return 2u;
    if (u == 'T') return 3u;
    return 0xFFu;
}

__device__ __forceinline__ void kmc_table_insert(uint64_t * __restrict__ keys,
                                                 uint32_t * __restrict__ counts,
                                                 uint64_t mask,
                                                 unsigned long long * __restrict__ d_distinct,
                                                 uint32_t * __restrict__ d_overflow,
                                                 uint64_t kmer,
                                                 uint32_t cnt) {
    uint64_t slot = kmc_mix64(kmer) & mask;
    for (uint32_t probe = 0; probe < KMC_MAX_PROBES; ++probe) {
        uint64_t cur = keys[slot];
        if (cur == kmer) {
            atomicAdd(&counts[slot], cnt);
            return;
        }
        if (cur == KMC_EMPTY_KEY) {
            unsigned long long old = atomicCAS(
                reinterpret_cast<unsigned long long *>(&keys[slot]),
                static_cast<unsigned long long>(KMC_EMPTY_KEY),
                static_cast<unsigned long long>(kmer));
            if (old == static_cast<unsigned long long>(KMC_EMPTY_KEY)) {
                atomicAdd(d_distinct, 1ULL);
                atomicAdd(&counts[slot], cnt);
                return;
            }
            if (old == static_cast<unsigned long long>(kmer)) {
                atomicAdd(&counts[slot], cnt);
                return;
            }
        }
        slot = (slot + 1ULL) & mask;
    }
    atomicExch(d_overflow, 1u);
}

__global__ void kmc_count_kernel(const uint8_t * __restrict__ seq,
                                 size_t len,
                                 int k,
                                 int canonical,
                                 uint64_t * __restrict__ keys,
                                 uint32_t * __restrict__ counts,
                                 uint64_t table_mask,
                                 unsigned long long * __restrict__ d_distinct,
                                 uint32_t * __restrict__ d_overflow) {
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t start = tid * static_cast<size_t>(KMC_TILE_BASES);
    if (start >= len) return;
    size_t end = start + static_cast<size_t>(KMC_TILE_BASES);
    if (end > len) end = len;

    size_t k_minus_1 = static_cast<size_t>(k - 1);
    size_t scan_start = (start >= k_minus_1) ? (start - k_minus_1) : 0u;

    const uint64_t kmer_mask = (1ULL << (2 * k)) - 1ULL;
    const unsigned int rev_shift = static_cast<unsigned int>(2 * (k - 1));
    const uint32_t uk = static_cast<uint32_t>(k);

    uint64_t fwd = 0ULL;
    uint64_t rev = 0ULL;
    uint32_t run = 0u;

    uint64_t pending_kmer = KMC_EMPTY_KEY;
    uint32_t pending_cnt = 0u;

    for (size_t pos = scan_start; pos < end; ++pos) {
        uint8_t c = kmc_base_code(seq[pos]);
        if (c > 3u) {
            run = 0u;
            fwd = 0ULL;
            rev = 0ULL;
            continue;
        }
        fwd = ((fwd << 2) | static_cast<uint64_t>(c)) & kmer_mask;
        if (canonical) {
            rev = (rev >> 2) | (static_cast<uint64_t>(c ^ 3u) << rev_shift);
        }
        ++run;
        if (pos >= start && run >= uk) {
            uint64_t km = (canonical && rev < fwd) ? rev : fwd;
            if (km == pending_kmer) {
                ++pending_cnt;
            } else {
                if (pending_cnt > 0u) {
                    kmc_table_insert(keys, counts, table_mask,
                                     d_distinct, d_overflow, pending_kmer, pending_cnt);
                }
                pending_kmer = km;
                pending_cnt = 1u;
            }
        }
    }

    if (pending_cnt > 0u) {
        kmc_table_insert(keys, counts, table_mask,
                         d_distinct, d_overflow, pending_kmer, pending_cnt);
    }
}

__global__ void kmc_compact_filtered_kernel(const uint64_t * __restrict__ keys,
                                            const uint32_t * __restrict__ counts,
                                            uint64_t table_slots,
                                            uint64_t min_cnt,
                                            uint64_t max_cnt,
                                            uint64_t max_counter,
                                            uint64_t * __restrict__ out_keys,
                                            uint32_t * __restrict__ out_counts,
                                            size_t out_cap,
                                            unsigned long long * __restrict__ d_stats) {
    __shared__ uint32_t s_cnt[256];
    __shared__ unsigned long long s_block_base;
    __shared__ unsigned long long s_below[256];
    __shared__ unsigned long long s_above[256];
    __shared__ unsigned long long s_total[256];

    uint32_t lid = threadIdx.x;
    uint64_t base_idx = (static_cast<uint64_t>(blockIdx.x) * 256ULL + lid) * 4ULL;

    uint64_t lk[4];
    uint32_t lc[4];
    uint32_t n_local = 0u;
    unsigned long long l_below = 0ULL;
    unsigned long long l_above = 0ULL;
    unsigned long long l_total = 0ULL;

    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint64_t idx = base_idx + static_cast<uint64_t>(j);
        if (idx < table_slots) {
            uint64_t k = keys[idx];
            if (k != KMC_EMPTY_KEY) {
                uint64_t c = static_cast<uint64_t>(counts[idx]);
                l_total += c;
                if (c < min_cnt) {
                    l_below += 1ULL;
                } else if (c > max_cnt) {
                    l_above += 1ULL;
                } else {
                    uint64_t capped = (c > max_counter) ? max_counter : c;
                    lk[n_local] = k;
                    lc[n_local] = static_cast<uint32_t>(capped);
                    ++n_local;
                }
            }
        }
    }

    s_cnt[lid] = n_local;
    s_below[lid] = l_below;
    s_above[lid] = l_above;
    s_total[lid] = l_total;
    __syncthreads();

    /* Inclusive prefix sum for kept counts */
    for (uint32_t stride = 1u; stride < 256u; stride <<= 1) {
        uint32_t val = (lid >= stride) ? s_cnt[lid - stride] : 0u;
        __syncthreads();
        s_cnt[lid] += val;
        __syncthreads();
    }

    /* Block reduction for stats */
    for (uint32_t stride = 128u; stride > 0u; stride >>= 1) {
        if (lid < stride) {
            s_below[lid] += s_below[lid + stride];
            s_above[lid] += s_above[lid + stride];
            s_total[lid] += s_total[lid + stride];
        }
        __syncthreads();
    }

    if (lid == 0u) {
        if (s_below[0] > 0ULL) atomicAdd(&d_stats[1], s_below[0]);
        if (s_above[0] > 0ULL) atomicAdd(&d_stats[2], s_above[0]);
        if (s_total[0] > 0ULL) atomicAdd(&d_stats[3], s_total[0]);
    }
    if (lid == 255u) {
        uint32_t total = s_cnt[255];
        s_block_base = (total > 0u) ? atomicAdd(&d_stats[0], static_cast<unsigned long long>(total)) : 0ULL;
    }
    __syncthreads();

    uint32_t local_off = (lid == 0u) ? 0u : s_cnt[lid - 1u];
    unsigned long long dst = s_block_base + static_cast<unsigned long long>(local_off);
    for (uint32_t j = 0u; j < n_local; ++j) {
        if (dst + j < out_cap) {
            out_keys[dst + j] = lk[j];
            out_counts[dst + j] = lc[j];
        }
    }
}

static uint64_t next_pow2_u64(uint64_t v) {
    if (v <= 1ULL) return 1ULL;
    --v;
    v |= v >> 1;
    v |= v >> 2;
    v |= v >> 4;
    v |= v >> 8;
    v |= v >> 16;
    v |= v >> 32;
    return v + 1ULL;
}

static cudaError_t reset_table(KmcCudaHandle *h) {
    cudaError_t e = cudaMemset(h->d_keys, 0xFF, h->table_slots * sizeof(uint64_t));
    if (e != cudaSuccess) return e;
    e = cudaMemset(h->d_counts, 0, h->table_slots * sizeof(uint32_t));
    if (e != cudaSuccess) return e;
    e = cudaMemset(h->d_distinct, 0, sizeof(unsigned long long));
    if (e != cudaSuccess) return e;
    e = cudaMemset(h->d_overflow, 0, sizeof(uint32_t));
    return e;
}

extern "C" {

KMC_EXPORT uint32_t kmc_cuda_abi_version(void) {
    return KMC_CUDA_ABI_VERSION;
}

KMC_EXPORT const char *kmc_cuda_flavor(void) {
    return KMC_CUDA_FLAVOR;
}

KMC_EXPORT const char *kmc_cuda_last_error(void) {
    return g_last_err;
}

KMC_EXPORT int kmc_cuda_probe(int *device_count, char *name_buf, size_t name_cap, int *cc_major, int *cc_minor) {
    int cnt = 0;
    cudaError_t e = cudaGetDeviceCount(&cnt);
    if (e != cudaSuccess || cnt <= 0) {
        set_cuda_err("cudaGetDeviceCount", e);
        if (device_count) *device_count = 0;
        return -1;
    }
    if (device_count) *device_count = cnt;
    cudaDeviceProp prop;
    e = cudaGetDeviceProperties(&prop, 0);
    if (e != cudaSuccess) {
        set_cuda_err("cudaGetDeviceProperties", e);
        return -2;
    }
    if (name_buf && name_cap > 0) {
        snprintf(name_buf, name_cap, "%s", prop.name);
    }
    if (cc_major) *cc_major = prop.major;
    if (cc_minor) *cc_minor = prop.minor;
    return 0;
}

KMC_EXPORT KmcCudaHandle *kmc_cuda_create(int k, int canonical, uint64_t requested_slots) {
    if (k < 1 || k > 31) {
        set_err("invalid k for GPU (must be 1..31)");
        return nullptr;
    }
    int cnt = 0;
    cudaError_t e = cudaGetDeviceCount(&cnt);
    if (e != cudaSuccess || cnt <= 0) {
        set_cuda_err("no CUDA device", e);
        return nullptr;
    }
    e = cudaSetDevice(0);
    if (e != cudaSuccess) {
        set_cuda_err("cudaSetDevice", e);
        return nullptr;
    }

    size_t free_b = 0, total_b = 0;
    e = cudaMemGetInfo(&free_b, &total_b);
    if (e != cudaSuccess) {
        set_cuda_err("cudaMemGetInfo", e);
        return nullptr;
    }

    uint64_t max_budget = (free_b > (512ULL << 20)) ? (free_b * 45ULL / 100ULL) : (free_b / 3ULL);
    if (max_budget > (96ULL << 20)) {
        max_budget -= (96ULL << 20);
    }
    uint64_t max_slots = max_budget / 22ULL;
    if (max_slots < (1ULL << 20)) max_slots = (1ULL << 20);
    if (max_slots > (1ULL << 27)) max_slots = (1ULL << 27);

    uint64_t cap = 1ULL << 20;
    while ((cap << 1) <= max_slots) cap <<= 1;

    uint64_t slots = cap;
    if (requested_slots > 0) {
        uint64_t req = next_pow2_u64(requested_slots);
        if (req < (1ULL << 20)) req = (1ULL << 20);
        slots = (req < cap) ? req : cap;
    }

    KmcCudaHandle *h = new KmcCudaHandle();
    memset(h, 0, sizeof(*h));
    h->k = k;
    h->canonical = canonical ? 1 : 0;
    h->table_slots = slots;
    h->table_mask = slots - 1ULL;
    h->stage_cap = KMC_STAGE_BYTES;

    e = cudaMalloc(&h->d_keys, slots * sizeof(uint64_t));
    if (e != cudaSuccess) { set_cuda_err("cudaMalloc d_keys", e); kmc_cuda_destroy(h); return nullptr; }
    e = cudaMalloc(&h->d_counts, slots * sizeof(uint32_t));
    if (e != cudaSuccess) { set_cuda_err("cudaMalloc d_counts", e); kmc_cuda_destroy(h); return nullptr; }
    e = cudaMalloc(&h->d_seq, h->stage_cap);
    if (e != cudaSuccess) { set_cuda_err("cudaMalloc d_seq", e); kmc_cuda_destroy(h); return nullptr; }
    e = cudaMalloc(&h->d_distinct, sizeof(unsigned long long));
    if (e != cudaSuccess) { set_cuda_err("cudaMalloc d_distinct", e); kmc_cuda_destroy(h); return nullptr; }
    e = cudaMalloc(&h->d_overflow, sizeof(uint32_t));
    if (e != cudaSuccess) { set_cuda_err("cudaMalloc d_overflow", e); kmc_cuda_destroy(h); return nullptr; }
    e = cudaMalloc(&h->d_stats, 4u * sizeof(unsigned long long));
    if (e != cudaSuccess) { set_cuda_err("cudaMalloc d_stats", e); kmc_cuda_destroy(h); return nullptr; }

    h->vram_bytes = slots * (sizeof(uint64_t) + sizeof(uint32_t)) + h->stage_cap;

    e = reset_table(h);
    if (e != cudaSuccess) {
        set_cuda_err("reset_table", e);
        kmc_cuda_destroy(h);
        return nullptr;
    }
    return h;
}

KMC_EXPORT void kmc_cuda_destroy(KmcCudaHandle *h) {
    if (!h) return;
    if (h->d_keys) cudaFree(h->d_keys);
    if (h->d_counts) cudaFree(h->d_counts);
    if (h->d_seq) cudaFree(h->d_seq);
    if (h->d_distinct) cudaFree(h->d_distinct);
    if (h->d_overflow) cudaFree(h->d_overflow);
    if (h->d_stats) cudaFree(h->d_stats);
    if (h->d_out_keys) cudaFree(h->d_out_keys);
    if (h->d_out_counts) cudaFree(h->d_out_counts);
    delete h;
}

KMC_EXPORT void kmc_cuda_mem_info(KmcCudaHandle *h, uint64_t *table_slots, uint64_t *vram_bytes) {
    if (!h) return;
    if (table_slots) *table_slots = h->table_slots;
    if (vram_bytes) *vram_bytes = h->vram_bytes;
}

KMC_EXPORT int kmc_cuda_ingest(KmcCudaHandle *h,
                               const uint8_t *seq,
                               size_t len,
                               uint64_t *out_distinct_est) {
    if (!h || (!seq && len > 0)) { set_err("invalid args"); return -1; }
    if (len == 0) return 0;

    size_t offset = 0;
    const size_t k_minus_1 = static_cast<size_t>(h->k - 1);

    while (offset < len) {
        size_t chunk_len = len - offset;
        if (chunk_len > h->stage_cap) {
            chunk_len = h->stage_cap;
        }

        cudaError_t e = cudaMemcpy(h->d_seq, seq + offset, chunk_len, cudaMemcpyHostToDevice);
        if (e != cudaSuccess) { set_cuda_err("cudaMemcpy d_seq", e); return -1; }

        size_t n_threads = (chunk_len + KMC_TILE_BASES - 1u) / KMC_TILE_BASES;
        dim3 block(256);
        dim3 grid(static_cast<unsigned int>((n_threads + 255u) / 256u));

        kmc_count_kernel<<<grid, block>>>(
            h->d_seq,
            chunk_len,
            h->k,
            h->canonical,
            h->d_keys,
            h->d_counts,
            h->table_mask,
            h->d_distinct,
            h->d_overflow);

        e = cudaGetLastError();
        if (e == cudaSuccess) e = cudaDeviceSynchronize();
        if (e != cudaSuccess) { set_cuda_err("kmc_count_kernel", e); return -1; }

        uint32_t ov = 0;
        e = cudaMemcpy(&ov, h->d_overflow, sizeof(uint32_t), cudaMemcpyDeviceToHost);
        if (e != cudaSuccess) { set_cuda_err("cudaMemcpy d_overflow", e); return -1; }
        if (ov != 0) {
            set_err("GPU hash table probe overflow");
            return -2;
        }

        if (offset + chunk_len >= len) {
            break;
        }
        offset += chunk_len - k_minus_1;
    }

    unsigned long long dist = 0;
    cudaError_t e = cudaMemcpy(&dist, h->d_distinct, sizeof(unsigned long long), cudaMemcpyDeviceToHost);
    if (e != cudaSuccess) { set_cuda_err("cudaMemcpy d_distinct", e); return -1; }
    if (out_distinct_est) *out_distinct_est = static_cast<uint64_t>(dist);

    if (static_cast<uint64_t>(dist) >= (h->table_slots * 65ULL / 100ULL)) {
        return 1;
    }
    return 0;
}

KMC_EXPORT int kmc_cuda_count_occupied(KmcCudaHandle *h, uint64_t *out_n) {
    if (!h || !out_n) { set_err("invalid args"); return -1; }
    unsigned long long dist = 0;
    cudaError_t e = cudaMemcpy(&dist, h->d_distinct, sizeof(unsigned long long), cudaMemcpyDeviceToHost);
    if (e != cudaSuccess) { set_cuda_err("cudaMemcpy d_distinct", e); return -1; }
    *out_n = static_cast<uint64_t>(dist);
    return 0;
}

KMC_EXPORT int kmc_cuda_extract_filtered(KmcCudaHandle *h,
                                         uint64_t min_cnt,
                                         uint64_t max_cnt,
                                         uint64_t max_counter,
                                         uint64_t *out_keys,
                                         uint32_t *out_counts,
                                         size_t cap,
                                         size_t *out_n,
                                         uint64_t *out_below_min,
                                         uint64_t *out_above_max,
                                         uint64_t *out_total_kmers,
                                         int reset_after) {
    if (!h || !out_n) { set_err("invalid args"); return -1; }

    unsigned long long dist = 0;
    cudaError_t e = cudaMemcpy(&dist, h->d_distinct, sizeof(unsigned long long), cudaMemcpyDeviceToHost);
    if (e != cudaSuccess) { set_cuda_err("cudaMemcpy d_distinct", e); return -1; }

    if (dist == 0) {
        *out_n = 0;
        if (out_below_min) *out_below_min = 0;
        if (out_above_max) *out_above_max = 0;
        if (out_total_kmers) *out_total_kmers = 0;
        if (reset_after) {
            e = reset_table(h);
            if (e != cudaSuccess) { set_cuda_err("reset_table", e); return -1; }
        }
        return 0;
    }
    if (dist > cap) {
        set_err("output buffer capacity smaller than distinct count");
        return -3;
    }

    if (h->out_cap < static_cast<size_t>(dist)) {
        if (h->d_out_keys) { cudaFree(h->d_out_keys); h->d_out_keys = nullptr; }
        if (h->d_out_counts) { cudaFree(h->d_out_counts); h->d_out_counts = nullptr; }
        size_t alloc_n = static_cast<size_t>(dist);
        e = cudaMalloc(&h->d_out_keys, alloc_n * sizeof(uint64_t));
        if (e != cudaSuccess) { set_cuda_err("cudaMalloc d_out_keys", e); return -1; }
        e = cudaMalloc(&h->d_out_counts, alloc_n * sizeof(uint32_t));
        if (e != cudaSuccess) { set_cuda_err("cudaMalloc d_out_counts", e); return -1; }
        h->out_cap = alloc_n;
        h->vram_bytes = h->table_slots * (sizeof(uint64_t) + sizeof(uint32_t))
                      + h->stage_cap
                      + h->out_cap * (sizeof(uint64_t) + sizeof(uint32_t));
    }

    e = cudaMemset(h->d_stats, 0, 4u * sizeof(unsigned long long));
    if (e != cudaSuccess) { set_cuda_err("cudaMemset d_stats", e); return -1; }

    uint64_t total_threads = (h->table_slots + 3ULL) / 4ULL;
    dim3 block(256);
    dim3 grid(static_cast<unsigned int>((total_threads + 255ULL) / 256ULL));

    kmc_compact_filtered_kernel<<<grid, block>>>(
        h->d_keys, h->d_counts, h->table_slots,
        min_cnt, max_cnt, max_counter,
        h->d_out_keys, h->d_out_counts, h->out_cap, h->d_stats);
    e = cudaGetLastError();
    if (e == cudaSuccess) e = cudaDeviceSynchronize();
    if (e != cudaSuccess) { set_cuda_err("kmc_compact_filtered_kernel", e); return -1; }

    unsigned long long stats[4] = {0, 0, 0, 0};
    e = cudaMemcpy(stats, h->d_stats, 4u * sizeof(unsigned long long), cudaMemcpyDeviceToHost);
    if (e != cudaSuccess) { set_cuda_err("cudaMemcpy d_stats", e); return -1; }

    size_t n_copy = static_cast<size_t>(stats[0]);
    if (n_copy > cap) {
        set_err("compacted count exceeded cap");
        return -3;
    }

    if (n_copy > 0) {
        e = cudaMemcpy(out_keys, h->d_out_keys, n_copy * sizeof(uint64_t), cudaMemcpyDeviceToHost);
        if (e != cudaSuccess) { set_cuda_err("cudaMemcpy out_keys", e); return -1; }
        e = cudaMemcpy(out_counts, h->d_out_counts, n_copy * sizeof(uint32_t), cudaMemcpyDeviceToHost);
        if (e != cudaSuccess) { set_cuda_err("cudaMemcpy out_counts", e); return -1; }
    }

    *out_n = n_copy;
    if (out_below_min) *out_below_min = static_cast<uint64_t>(stats[1]);
    if (out_above_max) *out_above_max = static_cast<uint64_t>(stats[2]);
    if (out_total_kmers) *out_total_kmers = static_cast<uint64_t>(stats[3]);

    if (reset_after) {
        e = reset_table(h);
        if (e != cudaSuccess) { set_cuda_err("reset_table", e); return -1; }
    }
    return 0;
}

} /* extern "C" */
