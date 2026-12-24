#include <cuda_runtime.h>
#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <string.h>
#include <vector>

#include "soapdenovo2_fast_cuda.h"

#define SD2_API __attribute__((visibility("default")))

namespace {

__device__ __forceinline__ int d_base2bit(uint8_t b) {
    uint8_t c = b | 0x20u;
    if (c == 'a') return 0;
    if (c == 'c') return 1;
    if (c == 'g') return 2;
    if (c == 't' || c == 'u') return 3;
    return -1;
}

__global__ void count_valid_edges_kernel(
    const uint8_t *__restrict__ read_bytes,
    const uint64_t *__restrict__ read_offsets,
    size_t n_reads,
    int edge_len,
    uint32_t *__restrict__ out_counts
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_reads) return;
    uint64_t s = read_offsets[idx];
    uint64_t e = read_offsets[idx + 1];
    uint64_t len = e - s;
    if (len < (uint64_t)edge_len) {
        out_counts[idx] = 0;
        return;
    }
    int run = 0;
    uint32_t cnt = 0;
    for (uint64_t i = s; i < e; ++i) {
        if (d_base2bit(read_bytes[i]) < 0) {
            run = 0;
        } else {
            if (run < edge_len) ++run;
            if (run == edge_len) ++cnt;
        }
    }
    out_counts[idx] = cnt;
}

__global__ void extract_edges_kernel(
    const uint8_t *__restrict__ read_bytes,
    const uint64_t *__restrict__ read_offsets,
    const uint64_t *__restrict__ out_offsets,
    size_t n_reads,
    int edge_len,
    uint64_t mask,
    int rc_shift,
    uint64_t *__restrict__ out_edges
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_reads) return;
    uint64_t s = read_offsets[idx];
    uint64_t e = read_offsets[idx + 1];
    if (e - s < (uint64_t)edge_len) return;

    uint64_t dst = out_offsets[idx];
    uint64_t fwd = 0;
    uint64_t rev = 0;
    int run = 0;
    for (uint64_t i = s; i < e; ++i) {
        int b = d_base2bit(read_bytes[i]);
        if (b < 0) {
            fwd = 0;
            rev = 0;
            run = 0;
            continue;
        }
        fwd = ((fwd << 2) | (uint64_t)b) & mask;
        rev = (rev >> 2) | ((uint64_t)(b ^ 3) << rc_shift);
        if (run < edge_len) ++run;
        if (run == edge_len) {
            out_edges[dst++] = (fwd < rev) ? fwd : rev;
        }
    }
}

/* Simple, deterministic 2-pass radix histogram (col-major: [bin * grid + block]). */
__global__ void radix_hist_kernel(
    const uint64_t *__restrict__ keys,
    size_t n,
    int shift,
    uint32_t grid_blocks,
    uint32_t *__restrict__ hist_col_major
) {
    __shared__ uint32_t s_hist[256];
    uint32_t tid = threadIdx.x;
    s_hist[tid] = 0;
    __syncthreads();

    size_t bid = blockIdx.x;
    size_t block_items = (n + grid_blocks - 1) / grid_blocks;
    size_t start = bid * block_items;
    size_t end = start + block_items;
    if (end > n) end = n;

    for (size_t i = start + tid; i < end; i += blockDim.x) {
        uint32_t bucket = (uint32_t)((keys[i] >> shift) & 0xffu);
        atomicAdd(&s_hist[bucket], 1u);
    }
    __syncthreads();
    hist_col_major[(size_t)tid * grid_blocks + bid] = s_hist[tid];
}

__global__ void radix_scatter_kernel(
    const uint64_t *__restrict__ keys_in,
    uint64_t *__restrict__ keys_out,
    size_t n,
    int shift,
    uint32_t grid_blocks,
    const uint64_t *__restrict__ offsets_col_major
) {
    __shared__ uint64_t s_base[256];
    __shared__ uint32_t s_tile[256];
    __shared__ uint8_t s_bkt[256];
    uint32_t tid = threadIdx.x;
    size_t bid = blockIdx.x;
    s_base[tid] = offsets_col_major[(size_t)tid * grid_blocks + bid];
    __syncthreads();

    size_t block_items = (n + grid_blocks - 1) / grid_blocks;
    size_t start = bid * block_items;
    size_t end = start + block_items;
    if (end > n) end = n;

    // Exact tile-by-tile STABLE scatter (required for LSD radix sort correctness).
    for (size_t base = start; base < end; base += 256) {
        size_t i = base + tid;
        bool valid = (i < end);
        uint64_t key = 0;
        uint32_t my_b = 0;
        if (valid) {
            key = keys_in[i];
            my_b = (uint32_t)((key >> shift) & 0xffu);
            s_bkt[tid] = (uint8_t)my_b;
        }
        s_tile[tid] = 0u;
        __syncthreads();

        if (valid) {
            uint32_t rank = 0u;
            for (uint32_t j = 0; j < tid; ++j) {
                rank += (s_bkt[j] == (uint8_t)my_b);
            }
            keys_out[s_base[my_b] + (uint64_t)rank] = key;
            atomicAdd(&s_tile[my_b], 1u);
        }
        __syncthreads();
        s_base[tid] += (uint64_t)s_tile[tid];
        __syncthreads();
    }
}

static bool gpu_radix_sort_u64(uint64_t *d_a, uint64_t *d_b, size_t n, cudaError_t &err_out) {
    if (n <= 1) return true;
    const uint32_t BLOCK = 256;
    uint32_t grid_blocks = (uint32_t)((n + 4095) / 4096);
    if (grid_blocks == 0) grid_blocks = 1;
    if (grid_blocks > 1024) grid_blocks = 1024;

    size_t hist_len = (size_t)256 * grid_blocks;
    uint32_t *d_hist = nullptr;
    uint64_t *d_off = nullptr;
    err_out = cudaMalloc(&d_hist, hist_len * sizeof(uint32_t));
    if (err_out != cudaSuccess) return false;
    err_out = cudaMalloc(&d_off, hist_len * sizeof(uint64_t));
    if (err_out != cudaSuccess) {
        cudaFree(d_hist);
        return false;
    }

    std::vector<uint32_t> h_hist(hist_len);
    std::vector<uint64_t> h_off(hist_len);

    uint64_t *src = d_a;
    uint64_t *dst = d_b;

    for (int pass = 0; pass < 8; ++pass) {
        int shift = pass * 8;
        radix_hist_kernel<<<grid_blocks, BLOCK>>>(src, n, shift, grid_blocks, d_hist);
        err_out = cudaGetLastError();
        if (err_out != cudaSuccess) break;
        err_out = cudaMemcpy(h_hist.data(), d_hist, hist_len * sizeof(uint32_t), cudaMemcpyDeviceToHost);
        if (err_out != cudaSuccess) break;

        uint64_t sum = 0;
        for (size_t i = 0; i < hist_len; ++i) {
            h_off[i] = sum;
            sum += h_hist[i];
        }
        err_out = cudaMemcpy(d_off, h_off.data(), hist_len * sizeof(uint64_t), cudaMemcpyHostToDevice);
        if (err_out != cudaSuccess) break;

        radix_scatter_kernel<<<grid_blocks, BLOCK>>>(src, dst, n, shift, grid_blocks, d_off);
        err_out = cudaGetLastError();
        if (err_out != cudaSuccess) break;

        uint64_t *tmp = src;
        src = dst;
        dst = tmp;
    }

    cudaFree(d_hist);
    cudaFree(d_off);
    return err_out == cudaSuccess;
}

__global__ void mark_runs_kernel(
    const uint64_t *__restrict__ sorted,
    size_t n,
    uint32_t *__restrict__ block_runs
) {
    __shared__ uint32_t s_cnt;
    if (threadIdx.x == 0) s_cnt = 0;
    __syncthreads();

    size_t bid = blockIdx.x;
    size_t n_blocks = gridDim.x;
    size_t chunk = (n + n_blocks - 1) / n_blocks;
    size_t start = bid * chunk;
    size_t end = start + chunk;
    if (end > n) end = n;

    uint32_t local = 0;
    for (size_t i = start + threadIdx.x; i < end; i += blockDim.x) {
        if (i == 0 || sorted[i] != sorted[i - 1]) {
            ++local;
        }
    }
    atomicAdd(&s_cnt, local);
    __syncthreads();
    if (threadIdx.x == 0) block_runs[bid] = s_cnt;
}

__global__ void compact_runs_kernel(
    const uint64_t *__restrict__ sorted,
    size_t n,
    const uint64_t *__restrict__ block_run_off,
    uint64_t *__restrict__ run_starts,
    uint64_t *__restrict__ run_keys
) {
    __shared__ uint64_t s_base;
    __shared__ uint32_t s_loc;
    if (threadIdx.x == 0) {
        s_base = block_run_off[blockIdx.x];
        s_loc = 0u;
    }
    __syncthreads();

    size_t bid = blockIdx.x;
    size_t n_blocks = gridDim.x;
    size_t chunk = (n + n_blocks - 1) / n_blocks;
    size_t start = bid * chunk;
    size_t end = start + chunk;
    if (end > n) end = n;

    for (size_t i = start + threadIdx.x; i < end; i += blockDim.x) {
        if (i == 0 || sorted[i] != sorted[i - 1]) {
            uint32_t loc = atomicAdd(&s_loc, 1u);
            uint64_t r = s_base + (uint64_t)loc;
            run_starts[r] = (uint64_t)i;
            run_keys[r] = sorted[i];
        }
    }
}

} // namespace

extern "C" {

SD2_API int sd2_cuda_device_count(int *out_count) {
    if (!out_count) return -1;
    int cnt = 0;
    cudaError_t err = cudaGetDeviceCount(&cnt);
    if (err != cudaSuccess) {
        *out_count = 0;
        return (int)err;
    }
    *out_count = cnt;
    return 0;
}

SD2_API int sd2_cuda_device_info(
    int device_id,
    char *name_buf,
    size_t name_cap,
    int *cc_major,
    int *cc_minor
) {
    cudaDeviceProp prop;
    cudaError_t err = cudaGetDeviceProperties(&prop, device_id);
    if (err != cudaSuccess) return (int)err;
    if (name_buf && name_cap > 0) {
        size_t len = strlen(prop.name);
        if (len >= name_cap) len = name_cap - 1;
        memcpy(name_buf, prop.name, len);
        name_buf[len] = '\0';
    }
    if (cc_major) *cc_major = prop.major;
    if (cc_minor) *cc_minor = prop.minor;
    return 0;
}

SD2_API int sd2_cuda_extract_and_count_k31(
    int device_id,
    const uint8_t *read_bytes,
    size_t total_bytes,
    const uint64_t *read_offsets,
    size_t n_reads,
    int k,
    uint32_t min_count,
    Sd2EdgeCount *out_edges,
    size_t out_cap,
    size_t *out_len
) {
    if (!out_len || k < 13 || k > 31 || (k & 1) == 0) return -1;
    if (n_reads == 0 || total_bytes == 0) {
        *out_len = 0;
        return 0;
    }
    if (!read_bytes || !read_offsets) return -1;

    cudaError_t err = cudaSetDevice(device_id);
    if (err != cudaSuccess) return -((int)err + 100);

    int edge_len = k + 1;
    uint64_t mask = (edge_len == 32) ? ~UINT64_C(0) : ((UINT64_C(1) << (2 * edge_len)) - 1);
    int rc_shift = 2 * (edge_len - 1);

    uint8_t *d_bytes = nullptr;
    uint64_t *d_roff = nullptr;
    uint32_t *d_cnt = nullptr;
    uint64_t *d_eoff = nullptr;

    err = cudaMalloc(&d_bytes, total_bytes);
    if (err != cudaSuccess) return -10;
    err = cudaMalloc(&d_roff, (n_reads + 1) * sizeof(uint64_t));
    if (err != cudaSuccess) { cudaFree(d_bytes); return -11; }
    err = cudaMalloc(&d_cnt, n_reads * sizeof(uint32_t));
    if (err != cudaSuccess) { cudaFree(d_bytes); cudaFree(d_roff); return -12; }
    err = cudaMalloc(&d_eoff, n_reads * sizeof(uint64_t));
    if (err != cudaSuccess) { cudaFree(d_bytes); cudaFree(d_roff); cudaFree(d_cnt); return -13; }

    err = cudaMemcpy(d_bytes, read_bytes, total_bytes, cudaMemcpyHostToDevice);
    if (err == cudaSuccess) {
        err = cudaMemcpy(d_roff, read_offsets, (n_reads + 1) * sizeof(uint64_t), cudaMemcpyHostToDevice);
    }
    if (err != cudaSuccess) {
        cudaFree(d_bytes); cudaFree(d_roff); cudaFree(d_cnt); cudaFree(d_eoff);
        return -14;
    }

    const uint32_t BLOCK = 256;
    uint32_t grid = (uint32_t)((n_reads + BLOCK - 1) / BLOCK);
    count_valid_edges_kernel<<<grid, BLOCK>>>(d_bytes, d_roff, n_reads, edge_len, d_cnt);
    err = cudaGetLastError();

    std::vector<uint32_t> h_cnt(n_reads);
    if (err == cudaSuccess) {
        err = cudaMemcpy(h_cnt.data(), d_cnt, n_reads * sizeof(uint32_t), cudaMemcpyDeviceToHost);
    }
    if (err != cudaSuccess) {
        cudaFree(d_bytes); cudaFree(d_roff); cudaFree(d_cnt); cudaFree(d_eoff);
        return -15;
    }

    std::vector<uint64_t> h_eoff(n_reads);
    uint64_t total_edges = 0;
    for (size_t i = 0; i < n_reads; ++i) {
        h_eoff[i] = total_edges;
        total_edges += h_cnt[i];
    }
    cudaFree(d_cnt);
    if (total_edges == 0) {
        cudaFree(d_bytes); cudaFree(d_roff); cudaFree(d_eoff);
        *out_len = 0;
        return 0;
    }

    err = cudaMemcpy(d_eoff, h_eoff.data(), n_reads * sizeof(uint64_t), cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
        cudaFree(d_bytes); cudaFree(d_roff); cudaFree(d_eoff);
        return -16;
    }

    uint64_t *d_a = nullptr;
    uint64_t *d_b = nullptr;
    err = cudaMalloc(&d_a, total_edges * sizeof(uint64_t));
    if (err == cudaSuccess) {
        err = cudaMalloc(&d_b, total_edges * sizeof(uint64_t));
    }
    if (err != cudaSuccess) {
        if (d_a) cudaFree(d_a);
        cudaFree(d_bytes); cudaFree(d_roff); cudaFree(d_eoff);
        return -17;
    }

    extract_edges_kernel<<<grid, BLOCK>>>(d_bytes, d_roff, d_eoff, n_reads, edge_len, mask, rc_shift, d_a);
    err = cudaGetLastError();
    cudaFree(d_bytes);
    cudaFree(d_roff);
    cudaFree(d_eoff);

    if (err != cudaSuccess || !gpu_radix_sort_u64(d_a, d_b, (size_t)total_edges, err)) {
        cudaFree(d_a); cudaFree(d_b);
        return -18;
    }
    cudaFree(d_b);

    // Count & compact runs on GPU, then copy to host and compute exact counts (and sort by key for determinism).
    // Note: intra-block atomicAdd in compact_runs_kernel doesn't preserve intra-block order, so we sort
    // the compact unique (edge, count) pairs on host (fast: unique << raw).
    uint32_t rgrid = 256;
    if ((size_t)total_edges < 256) rgrid = 1;
    uint32_t *d_bruns = nullptr;
    uint64_t *d_broff = nullptr;
    err = cudaMalloc(&d_bruns, rgrid * sizeof(uint32_t));
    if (err == cudaSuccess) err = cudaMalloc(&d_broff, rgrid * sizeof(uint64_t));
    if (err != cudaSuccess) {
        if (d_bruns) cudaFree(d_bruns);
        cudaFree(d_a);
        return -19;
    }
    mark_runs_kernel<<<rgrid, BLOCK>>>(d_a, (size_t)total_edges, d_bruns);
    std::vector<uint32_t> h_bruns(rgrid);
    err = cudaMemcpy(h_bruns.data(), d_bruns, rgrid * sizeof(uint32_t), cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) {
        cudaFree(d_bruns); cudaFree(d_broff); cudaFree(d_a);
        return -20;
    }
    std::vector<uint64_t> h_broff(rgrid);
    uint64_t n_runs = 0;
    for (uint32_t i = 0; i < rgrid; ++i) {
        h_broff[i] = n_runs;
        n_runs += h_bruns[i];
    }
    err = cudaMemcpy(d_broff, h_broff.data(), rgrid * sizeof(uint64_t), cudaMemcpyHostToDevice);

    uint64_t *d_rstarts = nullptr;
    uint64_t *d_rkeys = nullptr;
    if (err == cudaSuccess) err = cudaMalloc(&d_rstarts, n_runs * sizeof(uint64_t));
    if (err == cudaSuccess) err = cudaMalloc(&d_rkeys, n_runs * sizeof(uint64_t));
    if (err != cudaSuccess) {
        if (d_rstarts) cudaFree(d_rstarts);
        cudaFree(d_bruns); cudaFree(d_broff); cudaFree(d_a);
        return -21;
    }
    compact_runs_kernel<<<rgrid, BLOCK>>>(d_a, (size_t)total_edges, d_broff, d_rstarts, d_rkeys);
    err = cudaDeviceSynchronize();

    std::vector<uint64_t> h_rstarts(n_runs);
    std::vector<uint64_t> h_rkeys(n_runs);
    if (err == cudaSuccess) {
        err = cudaMemcpy(h_rstarts.data(), d_rstarts, n_runs * sizeof(uint64_t), cudaMemcpyDeviceToHost);
    }
    if (err == cudaSuccess) {
        err = cudaMemcpy(h_rkeys.data(), d_rkeys, n_runs * sizeof(uint64_t), cudaMemcpyDeviceToHost);
    }
    cudaFree(d_rstarts);
    cudaFree(d_rkeys);
    cudaFree(d_bruns);
    cudaFree(d_broff);
    cudaFree(d_a);
    if (err != cudaSuccess) return -22;

    // Sort runs by start index so run lengths are exact (start[r+1] - start[r])
    std::vector<size_t> order(n_runs);
    for (size_t i = 0; i < n_runs; ++i) order[i] = i;
    auto sift = [&](size_t root, size_t len) {
        while (true) {
            size_t child = 2 * root + 1;
            if (child >= len) break;
            if (child + 1 < len && h_rstarts[order[child]] < h_rstarts[order[child + 1]]) {
                ++child;
            }
            if (h_rstarts[order[root]] >= h_rstarts[order[child]]) break;
            size_t t = order[root]; order[root] = order[child]; order[child] = t;
            root = child;
        }
    };
    if (n_runs > 1) {
        for (size_t i = n_runs / 2; i > 0; --i) sift(i - 1, n_runs);
        for (size_t end = n_runs - 1; end > 0; --end) {
            size_t t = order[0]; order[0] = order[end]; order[end] = t;
            sift(0, end);
        }
    }

    size_t kept = 0;
    for (size_t r = 0; r < n_runs; ++r) {
        if (r > 0 && h_rkeys[order[r]] <= h_rkeys[order[r - 1]]) {
            fprintf(stderr, "sd2_cuda error: unsorted key at run %zu/%llu (prev=0x%llx cur=0x%llx)\n",
                    r, (unsigned long long)n_runs,
                    (unsigned long long)h_rkeys[order[r - 1]],
                    (unsigned long long)h_rkeys[order[r]]);
            return -99;
        }
        uint64_t s = h_rstarts[order[r]];
        uint64_t e = (r + 1 < n_runs) ? h_rstarts[order[r + 1]] : total_edges;
        uint32_t cnt = (uint32_t)(e - s);
        if (cnt >= min_count) {
            if (kept < out_cap && out_edges) {
                out_edges[kept].edge = h_rkeys[order[r]];
                out_edges[kept].count = cnt;
                out_edges[kept]._pad = 0;
            }
            ++kept;
        }
    }
    *out_len = kept;
    return (kept > out_cap) ? 2 : 0;
}

} // extern "C"
