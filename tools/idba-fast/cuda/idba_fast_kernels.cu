#include <stdint.h>

extern "C" {

/*
 * Kmer layout matches src/kmer.rs:
 *   w[0] LSB holds the rightmost (newest) base of the (k+1)-mer.
 *   w[pos >> 5] holds base at bit offset ((pos & 31) << 1), where pos=0 is rightmost.
 *   Canonical = min(fwd, rc) comparing w[3], w[2], w[1], w[0].
 */

__device__ __forceinline__ void clear_kmer(uint64_t w[4]) {
    w[0] = 0ULL; w[1] = 0ULL; w[2] = 0ULL; w[3] = 0ULL;
}

__device__ __forceinline__ void mask_kmer(uint64_t w[4], int len) {
    int full = len >> 5;
    int rem = len & 31;
    if (full < 4) {
        if (rem == 0) {
            w[full] = 0ULL;
        } else {
            w[full] &= (1ULL << (rem << 1)) - 1ULL;
        }
        for (int i = full + 1; i < 4; ++i) w[i] = 0ULL;
    }
}

__device__ __forceinline__ void push_right(uint64_t w[4], uint64_t b, int len) {
    w[3] = (w[3] << 2) | (w[2] >> 62);
    w[2] = (w[2] << 2) | (w[1] >> 62);
    w[1] = (w[1] << 2) | (w[0] >> 62);
    w[0] = (w[0] << 2) | (b & 3ULL);
    mask_kmer(w, len);
}

__device__ __forceinline__ void push_left(uint64_t w[4], uint64_t b, int len) {
    w[0] = (w[0] >> 2) | (w[1] << 62);
    w[1] = (w[1] >> 2) | (w[2] << 62);
    w[2] = (w[2] >> 2) | (w[3] << 62);
    w[3] >>= 2;
    int pos = len - 1;
    w[pos >> 5] |= (b & 3ULL) << ((pos & 31) << 1);
    mask_kmer(w, len);
}

__device__ __forceinline__ bool kmer_le(const uint64_t a[4], const uint64_t b[4]) {
    if (a[3] != b[3]) return a[3] < b[3];
    if (a[2] != b[2]) return a[2] < b[2];
    if (a[1] != b[1]) return a[1] < b[1];
    return a[0] <= b[0];
}

__device__ __forceinline__ bool kmer_eq4(const uint64_t *a, const uint64_t *b) {
    return (a[0] == b[0]) & (a[1] == b[1]) & (a[2] == b[2]) & (a[3] == b[3]);
}

__device__ __forceinline__ uint32_t extract_byte(const uint64_t *keys, size_t idx, int word, int shift) {
    return (uint32_t)((keys[idx * 4 + word] >> shift) & 0xFFULL);
}

__global__ void idba_count_valid_edges(
    const uint8_t *__restrict__ reads,
    const uint64_t *__restrict__ offsets,
    uint64_t n_reads,
    int ek,
    uint32_t *__restrict__ out_counts
) {
    uint64_t ri = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (ri >= n_reads) return;
    uint64_t s = offsets[ri];
    uint64_t e = offsets[ri + 1];
    uint32_t valid = 0;
    uint32_t cnt = 0;
    for (uint64_t i = s; i < e; ++i) {
        if (reads[i] >= 4) {
            valid = 0;
        } else {
            valid += 1;
            if ((int)valid >= ek) cnt += 1;
        }
    }
    out_counts[ri] = cnt;
}

__global__ void idba_extract_edges(
    const uint8_t *__restrict__ reads,
    const uint64_t *__restrict__ offsets,
    const uint64_t *__restrict__ out_offsets,
    uint64_t n_reads,
    int ek,
    uint64_t *__restrict__ out_keys
) {
    uint64_t ri = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (ri >= n_reads) return;
    uint64_t s = offsets[ri];
    uint64_t e = offsets[ri + 1];
    uint64_t dst = out_offsets[ri];

    uint64_t fwd[4], rc[4];
    clear_kmer(fwd);
    clear_kmer(rc);
    int valid = 0;
    for (uint64_t i = s; i < e; ++i) {
        uint8_t b = reads[i];
        if (b >= 4) {
            clear_kmer(fwd);
            clear_kmer(rc);
            valid = 0;
            continue;
        }
        push_right(fwd, (uint64_t)b, ek);
        push_left(rc, (uint64_t)(3u - b), ek);
        valid += 1;
        if (valid >= ek) {
            const uint64_t *can = kmer_le(fwd, rc) ? fwd : rc;
            uint64_t base = dst * 4;
            out_keys[base + 0] = can[0];
            out_keys[base + 1] = can[1];
            out_keys[base + 2] = can[2];
            out_keys[base + 3] = can[3];
            dst += 1;
        }
    }
}

__global__ void idba_radix_hist(
    const uint64_t *__restrict__ keys,
    uint64_t n,
    int word,
    int shift,
    uint32_t *__restrict__ block_hist
) {
    __shared__ uint32_t smem[256];
    for (int i = threadIdx.x; i < 256; i += blockDim.x) smem[i] = 0;
    __syncthreads();

    uint64_t chunk = (n + (uint64_t)gridDim.x - 1ULL) / (uint64_t)gridDim.x;
    uint64_t start = (uint64_t)blockIdx.x * chunk;
    uint64_t end = start + chunk;
    if (end > n) end = n;

    for (uint64_t i = start + threadIdx.x; i < end; i += blockDim.x) {
        uint32_t bucket = extract_byte(keys, (size_t)i, word, shift);
        atomicAdd(&smem[bucket], 1u);
    }
    __syncthreads();

    for (int i = threadIdx.x; i < 256; i += blockDim.x) {
        block_hist[i * gridDim.x + blockIdx.x] = smem[i];
    }
}

/* Single-thread-per-bucket deterministic scatter preserving relative order. */
__global__ void idba_radix_scatter(
    const uint64_t *__restrict__ in_keys,
    uint64_t *__restrict__ out_keys,
    const uint32_t *__restrict__ block_offsets,
    uint64_t n,
    int word,
    int shift
) {
    uint64_t chunk = (n + (uint64_t)gridDim.x - 1ULL) / (uint64_t)gridDim.x;
    uint64_t start = (uint64_t)blockIdx.x * chunk;
    uint64_t end = start + chunk;
    if (end > n) end = n;

    __shared__ uint32_t smem[256];
    for (int i = threadIdx.x; i < 256; i += blockDim.x) {
        smem[i] = block_offsets[i * gridDim.x + blockIdx.x];
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        for (uint64_t i = start; i < end; ++i) {
            uint32_t bucket = extract_byte(in_keys, (size_t)i, word, shift);
            uint32_t pos = smem[bucket]++;
            uint64_t sbase = i * 4;
            uint64_t dbase = (uint64_t)pos * 4;
            out_keys[dbase + 0] = in_keys[sbase + 0];
            out_keys[dbase + 1] = in_keys[sbase + 1];
            out_keys[dbase + 2] = in_keys[sbase + 2];
            out_keys[dbase + 3] = in_keys[sbase + 3];
        }
    }
}

__global__ void idba_mark_run_starts(
    const uint64_t *__restrict__ keys,
    uint64_t n,
    uint32_t *__restrict__ is_start
) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    if (i == 0) {
        is_start[0] = 1u;
    } else {
        is_start[i] = kmer_eq4(&keys[i * 4], &keys[(i - 1) * 4]) ? 0u : 1u;
    }
}

__global__ void idba_compact_runs(
    const uint64_t *__restrict__ keys,
    const uint32_t *__restrict__ run_start_idx,
    uint64_t n,
    uint64_t n_runs,
    uint32_t min_count,
    uint32_t *__restrict__ out_flag,
    uint32_t *__restrict__ out_count
) {
    uint64_t r = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n_runs) return;
    uint32_t s = run_start_idx[r];
    uint32_t e = (r + 1 < n_runs) ? run_start_idx[r + 1] : (uint32_t)n;
    uint32_t cnt = e - s;
    out_count[r] = cnt;
    out_flag[r] = (cnt >= min_count) ? 1u : 0u;
    (void)keys;
}

} /* extern "C" */
