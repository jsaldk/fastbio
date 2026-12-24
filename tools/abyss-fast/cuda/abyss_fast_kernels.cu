#include <stdint.h>

extern "C" {

__device__ __forceinline__ uint8_t d_enc_base(uint8_t c) {
    uint8_t u = (uint8_t)(c & 0xDFu);
    if (u == 'A') return 0u;
    if (u == 'C') return 1u;
    if (u == 'G') return 2u;
    if (u == 'T' || u == 'U') return 3u;
    return 4u;
}

__global__ void abyss_extract_kmers_kernel(
    const uint8_t *__restrict__ data,
    const uint64_t *__restrict__ offsets,
    uint32_t n_reads,
    uint32_t k,
    uint64_t mask,
    uint32_t shift,
    uint64_t *__restrict__ out_keys,
    uint32_t *__restrict__ out_meta,
    uint32_t *__restrict__ out_count,
    uint32_t max_out
) {
    uint32_t ri = blockIdx.x * blockDim.x + threadIdx.x;
    if (ri >= n_reads) return;

    uint64_t s = offsets[ri];
    uint64_t e = offsets[ri + 1];
    if (e - s < (uint64_t)k) return;

    uint64_t fwd = 0ULL;
    uint64_t rev = 0ULL;
    uint32_t run = 0u;
    uint8_t prev_b = 4u;

    for (uint64_t pos = s; pos < e; ++pos) {
        uint8_t b = d_enc_base(data[pos]);
        if (b >= 4u) {
            run = 0u;
            fwd = 0ULL;
            rev = 0ULL;
            prev_b = 4u;
            continue;
        }
        uint8_t cb = (uint8_t)(b ^ 3u);
        fwd = ((fwd << 2) | (uint64_t)b) & mask;
        rev = (rev >> 2) | ((uint64_t)cb << shift);
        run += 1u;
        if (run < k) continue;

        uint64_t canon;
        uint32_t is_rev;
        if (fwd < rev) {
            canon = fwd;
            is_rev = 0u;
        } else {
            canon = rev;
            is_rev = 1u;
        }

        uint8_t edges = 0u;
        if (run > k && prev_b < 4u) {
            if (!is_rev) {
                edges |= (uint8_t)(1u << (4u + prev_b));
            } else {
                edges |= (uint8_t)(1u << (prev_b ^ 3u));
            }
        }
        if (pos + 1u < e) {
            uint8_t nb = d_enc_base(data[pos + 1u]);
            if (nb < 4u) {
                if (!is_rev) {
                    edges |= (uint8_t)(1u << nb);
                } else {
                    edges |= (uint8_t)(1u << (4u + (nb ^ 3u)));
                }
            }
        }

        uint32_t idx = atomicAdd(out_count, 1u);
        if (idx < max_out) {
            out_keys[idx] = canon;
            out_meta[idx] = (uint32_t)edges | (is_rev << 8);
        }

        prev_b = (uint8_t)((fwd >> shift) & 3ULL);
    }
}

/* Pure CUDA 8-bit stable LSD radix sort: histogram -> exclusive scan -> deterministic scatter. */
__global__ void abyss_radix_hist_kernel(
    const uint64_t *__restrict__ keys,
    uint32_t n,
    uint32_t shift,
    uint32_t *__restrict__ block_hist,
    uint32_t num_blocks
) {
    __shared__ uint32_t s_hist[256];
    uint32_t tid = threadIdx.x;
    if (tid < 256u) s_hist[tid] = 0u;
    __syncthreads();

    uint32_t bid = blockIdx.x;
    uint32_t chunk = (n + num_blocks - 1u) / num_blocks;
    uint32_t start = bid * chunk;
    uint32_t end = start + chunk;
    if (end > n) end = n;

    for (uint32_t i = start + tid; i < end; i += blockDim.x) {
        uint32_t b = (uint32_t)((keys[i] >> shift) & 0xFFULL);
        atomicAdd(&s_hist[b], 1u);
    }
    __syncthreads();

    if (tid < 256u) {
        /* Column-major layout: (bin * num_blocks + bid) for stable global prefix sum. */
        block_hist[tid * num_blocks + bid] = s_hist[tid];
    }
}

__global__ void abyss_radix_scan_kernel(
    uint32_t *__restrict__ hist,
    uint32_t total_bins
) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    uint32_t acc = 0u;
    for (uint32_t i = 0u; i < total_bins; ++i) {
        uint32_t v = hist[i];
        hist[i] = acc;
        acc += v;
    }
}

__global__ void abyss_radix_scatter_kernel(
    const uint64_t *__restrict__ keys_in,
    const uint32_t *__restrict__ meta_in,
    uint64_t *__restrict__ keys_out,
    uint32_t *__restrict__ meta_out,
    uint32_t n,
    uint32_t shift,
    const uint32_t *__restrict__ block_offsets,
    uint32_t num_blocks
) {
    __shared__ uint32_t s_off[256];
    uint32_t tid = threadIdx.x;
    uint32_t bid = blockIdx.x;

    if (tid < 256u) {
        s_off[tid] = block_offsets[tid * num_blocks + bid];
    }
    __syncthreads();

    if (tid == 0u) {
        uint32_t chunk = (n + num_blocks - 1u) / num_blocks;
        uint32_t start = bid * chunk;
        uint32_t end = start + chunk;
        if (end > n) end = n;

        for (uint32_t i = start; i < end; ++i) {
            uint64_t key = keys_in[i];
            uint32_t b = (uint32_t)((key >> shift) & 0xFFULL);
            uint32_t dst = s_off[b]++;
            keys_out[dst] = key;
            meta_out[dst] = meta_in[i];
        }
    }
}

/* Mark unique canonical k-mer run starts after sorting. */
__global__ void abyss_mark_runs_kernel(
    const uint64_t *__restrict__ sorted_keys,
    uint32_t n,
    uint32_t *__restrict__ is_head
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    is_head[i] = (i == 0u || sorted_keys[i] != sorted_keys[i - 1u]) ? 1u : 0u;
}

__global__ void abyss_block_sum_kernel(
    const uint32_t *__restrict__ flags,
    uint32_t n,
    uint32_t *__restrict__ block_sums,
    uint32_t num_blocks
) {
    uint32_t bid = blockIdx.x;
    if (threadIdx.x != 0u) return;
    uint32_t chunk = (n + num_blocks - 1u) / num_blocks;
    uint32_t start = bid * chunk;
    uint32_t end = start + chunk;
    if (end > n) end = n;
    uint32_t sum = 0u;
    for (uint32_t i = start; i < end; ++i) sum += flags[i];
    block_sums[bid] = sum;
}

__global__ void abyss_compact_runs_kernel(
    const uint64_t *__restrict__ sorted_keys,
    const uint32_t *__restrict__ sorted_meta,
    const uint32_t *__restrict__ is_head,
    const uint32_t *__restrict__ block_offsets,
    uint32_t n,
    uint32_t num_blocks,
    uint64_t *__restrict__ out_keys,
    uint32_t *__restrict__ out_cf,
    uint32_t *__restrict__ out_cr,
    uint8_t  *__restrict__ out_edges
) {
    uint32_t bid = blockIdx.x;
    if (threadIdx.x != 0u) return;
    uint32_t chunk = (n + num_blocks - 1u) / num_blocks;
    uint32_t start = bid * chunk;
    uint32_t end = start + chunk;
    if (end > n) end = n;

    uint32_t out_idx = block_offsets[bid];
    for (uint32_t i = start; i < end; ++i) {
        if (!is_head[i]) continue;
        uint64_t key = sorted_keys[i];
        uint32_t cf = 0u;
        uint32_t cr = 0u;
        uint32_t ed = 0u;
        uint32_t j = i;
        while (j < n && sorted_keys[j] == key) {
            uint32_t m = sorted_meta[j];
            if ((m >> 8) & 1u) cr += 1u; else cf += 1u;
            ed |= (m & 0xFFu);
            ++j;
        }
        out_keys[out_idx] = key;
        out_cf[out_idx] = cf;
        out_cr[out_idx] = cr;
        out_edges[out_idx] = (uint8_t)ed;
        ++out_idx;
    }
}

} /* extern "C" */
