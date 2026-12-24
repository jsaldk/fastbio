#include <stdint.h>

#define EMPTY_KEY 0xFFFFFFFFFFFFFFFFULL

__device__ __forceinline__ uint64_t splitmix64_dev(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

__device__ __forceinline__ void sat_add_byte(uint32_t *word, uint32_t byte_idx) {
    uint32_t shift = byte_idx * 8u;
    uint32_t mask = 0xFFu << shift;
    uint32_t old = *word;
    for (;;) {
        uint32_t val = (old & mask) >> shift;
        if (val >= 255u) return;
        uint32_t desired = (old & ~mask) | ((val + 1u) << shift);
        uint32_t prev = atomicCAS(word, old, desired);
        if (prev == old) return;
        old = prev;
    }
}

__device__ __forceinline__ uint64_t ht_insert_or_find(
    unsigned long long *keys,
    uint64_t mask,
    uint64_t key,
    int *overflow_flag
) {
    uint64_t slot = splitmix64_dev(key) & mask;
    uint64_t start = slot;
    for (;;) {
        unsigned long long cur = keys[slot];
        if (cur == (unsigned long long)key) {
            return slot;
        }
        if (cur == EMPTY_KEY) {
            unsigned long long prev = atomicCAS(&keys[slot], EMPTY_KEY, (unsigned long long)key);
            if (prev == EMPTY_KEY || prev == (unsigned long long)key) {
                return slot;
            }
        }
        slot = (slot + 1ULL) & mask;
        if (slot == start) {
            *overflow_flag = 1;
            return mask + 1ULL;
        }
    }
}

extern "C" __global__ void vf_init_table_kernel(
    unsigned long long *keys,
    uint32_t *counts,
    uint32_t *edge_lo,
    uint32_t *edge_hi,
    uint64_t cap
) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < cap) {
        keys[i] = EMPTY_KEY;
        counts[i] = 0u;
        edge_lo[i] = 0u;
        edge_hi[i] = 0u;
    }
}

extern "C" __global__ void vf_extract_kmers_kernel(
    const uint8_t *codes,
    const uint64_t *offsets,
    uint64_t n_reads,
    uint32_t k,
    int strand_spec,
    unsigned long long *keys,
    uint32_t *counts,
    uint32_t *edge_lo,
    uint32_t *edge_hi,
    uint64_t ht_mask,
    int *overflow_flag
) {
    uint64_t ridx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (ridx >= n_reads) return;

    uint64_t s = offsets[ridx];
    uint64_t e = offsets[ridx + 1ULL];
    if (e < s + (uint64_t)k) return;

    uint64_t kmask = (k >= 32u) ? 0xFFFFFFFFFFFFFFFFULL : ((1ULL << (2u * k)) - 1ULL);
    uint32_t shift = 2u * (k - 1u);

    uint64_t fwd = 0ULL;
    uint64_t rc = 0ULL;
    uint32_t valid_run = 0u;
    uint64_t prev_slot = ht_mask + 1ULL;
    int prev_fwd = 1;
    uint32_t prev_first = 0u;

    for (uint64_t pos = s; pos < e; ++pos) {
        uint8_t b = codes[pos];
        if (b > 3u) {
            valid_run = 0u;
            fwd = 0ULL;
            rc = 0ULL;
            prev_slot = ht_mask + 1ULL;
            continue;
        }
        fwd = ((fwd << 2) | (uint64_t)b) & kmask;
        rc = (rc >> 2) | ((uint64_t)(3u - b) << shift);
        valid_run++;
        if (valid_run < k) continue;

        uint64_t key;
        int is_fwd;
        if (strand_spec != 0) {
            key = fwd;
            is_fwd = 1;
        } else if (fwd <= rc) {
            key = fwd;
            is_fwd = 1;
        } else {
            key = rc;
            is_fwd = 0;
        }

        uint64_t slot = ht_insert_or_find(keys, ht_mask, key, overflow_flag);
        if (slot > ht_mask) return;
        atomicAdd(&counts[slot], 1u);

        if (valid_run > k && prev_slot <= ht_mask) {
            if (prev_fwd) {
                sat_add_byte(&edge_lo[prev_slot], (uint32_t)b);
            } else {
                sat_add_byte(&edge_hi[prev_slot], (uint32_t)b);
            }
            uint32_t cb = 3u - (prev_first & 3u);
            if (is_fwd) {
                sat_add_byte(&edge_hi[slot], cb);
            } else {
                sat_add_byte(&edge_lo[slot], cb);
            }
        }

        prev_slot = slot;
        prev_fwd = is_fwd;
        prev_first = (uint32_t)((fwd >> shift) & 3ULL);
    }
}

extern "C" __global__ void vf_count_occupied_kernel(
    const unsigned long long *keys,
    uint64_t cap,
    unsigned long long *out_count
) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long local = (i < cap && keys[i] != EMPTY_KEY) ? 1ULL : 0ULL;
    if (local) atomicAdd(out_count, 1ULL);
}

struct GpuRec {
    uint64_t key;
    uint32_t count;
    uint32_t pad;
    uint8_t  edge_cov[8];
};

extern "C" __global__ void vf_compact_kernel(
    const unsigned long long *keys,
    const uint32_t *counts,
    const uint32_t *edge_lo,
    const uint32_t *edge_hi,
    uint64_t cap,
    GpuRec *out_recs,
    unsigned long long *out_idx,
    uint64_t out_cap
) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= cap) return;
    unsigned long long k = keys[i];
    if (k == EMPTY_KEY) return;
    unsigned long long idx = atomicAdd(out_idx, 1ULL);
    if (idx < out_cap) {
        GpuRec r;
        r.key = (uint64_t)k;
        r.count = counts[i];
        r.pad = 0u;
        uint32_t lo = edge_lo[i];
        uint32_t hi = edge_hi[i];
        r.edge_cov[0] = (uint8_t)(lo & 0xFFu);
        r.edge_cov[1] = (uint8_t)((lo >> 8) & 0xFFu);
        r.edge_cov[2] = (uint8_t)((lo >> 16) & 0xFFu);
        r.edge_cov[3] = (uint8_t)((lo >> 24) & 0xFFu);
        r.edge_cov[4] = (uint8_t)(hi & 0xFFu);
        r.edge_cov[5] = (uint8_t)((hi >> 8) & 0xFFu);
        r.edge_cov[6] = (uint8_t)((hi >> 16) & 0xFFu);
        r.edge_cov[7] = (uint8_t)((hi >> 24) & 0xFFu);
        out_recs[idx] = r;
    }
}
