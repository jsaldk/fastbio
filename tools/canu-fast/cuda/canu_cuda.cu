#include "../include/canu_fast_cuda.h"

#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

extern "C" int cf_cuda_probe(void) {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n <= 0) {
        return 0;
    }
    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) {
        return 0;
    }
    return 1;
}

extern "C" int cf_cuda_device_name(char *buf, size_t cap) {
    if (!buf || cap == 0) return -1;
    buf[0] = '\0';
    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) {
        return -1;
    }
    snprintf(buf, cap, "%s", prop.name);
    return 0;
}

extern "C" int cf_cuda_mem_info(size_t *used_mib, size_t *total_mib) {
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
        return -1;
    }
    if (used_mib) *used_mib = (total_b - free_b) / (1024u * 1024u);
    if (total_mib) *total_mib = total_b / (1024u * 1024u);
    return 0;
}

__device__ __forceinline__ uint32_t dev_sorted_intersect(
    const uint64_t *a, uint32_t na,
    const uint64_t *b, uint32_t nb
) {
    uint32_t i = 0, j = 0, c = 0;
    while (i < na && j < nb) {
        uint64_t va = a[i];
        uint64_t vb = b[j];
        if (va == vb) {
            ++c;
            ++i;
            ++j;
        } else if (va < vb) {
            ++i;
        } else {
            ++j;
        }
    }
    return c;
}

/*
 * Each block handles one query read `a`, threads scan partner reads `b > a`.
 * Query read `a`'s sorted sketch is cached in shared memory once per block.
 */
__global__ void k_minhash_all_pairs(
    const uint64_t *__restrict__ sketches,
    const uint32_t *__restrict__ lens,
    uint32_t num_reads,
    uint32_t sketch_len,
    uint32_t min_shared,
    CfCandPair *__restrict__ out_pairs,
    uint32_t max_pairs,
    uint32_t *__restrict__ out_count,
    int32_t *__restrict__ out_overflow
) {
    extern __shared__ uint64_t sh_a[];
    const uint32_t a = blockIdx.x;
    if (a >= num_reads) return;
    const uint32_t na = lens[a];
    const uint64_t *ga = sketches + (size_t)a * sketch_len;
    for (uint32_t t = threadIdx.x; t < na; t += blockDim.x) {
        sh_a[t] = ga[t];
    }
    __syncthreads();

    if (na < min_shared) return;

    for (uint32_t b = a + 1u + threadIdx.x; b < num_reads; b += blockDim.x) {
        const uint32_t nb = lens[b];
        if (nb < min_shared) continue;
        const uint64_t *gb = sketches + (size_t)b * sketch_len;
        uint32_t shared = dev_sorted_intersect(sh_a, na, gb, nb);
        if (shared >= min_shared) {
            uint32_t slot = atomicAdd(out_count, 1u);
            if (slot < max_pairs) {
                CfCandPair p;
                p.a = a;
                p.b = b;
                p.shared = shared;
                p.strand_flag = 0u;
                out_pairs[slot] = p;
            } else {
                atomicExch(out_overflow, 1);
            }
        }
    }
}

extern "C" int cf_cuda_minhash_all_pairs(
    const uint64_t *sketches,
    const uint32_t *lens,
    uint32_t num_reads,
    uint32_t sketch_len,
    uint32_t min_shared,
    CfCandPair *out_pairs,
    uint32_t max_pairs,
    uint32_t *out_count,
    int32_t *out_overflow
) {
    if (!sketches || !lens || !out_pairs || !out_count || !out_overflow) return -1;
    *out_count = 0;
    *out_overflow = 0;
    if (num_reads < 2 || sketch_len == 0) return 0;

    const size_t sk_bytes = (size_t)num_reads * (size_t)sketch_len * sizeof(uint64_t);
    const size_t ln_bytes = (size_t)num_reads * sizeof(uint32_t);
    const size_t out_bytes = (size_t)max_pairs * sizeof(CfCandPair);

    uint64_t *d_sk = nullptr;
    uint32_t *d_ln = nullptr;
    CfCandPair *d_out = nullptr;
    uint32_t *d_cnt = nullptr;
    int32_t *d_ovf = nullptr;

    cudaError_t err = cudaSuccess;
    if ((err = cudaMalloc(&d_sk, sk_bytes)) != cudaSuccess) goto cleanup;
    if ((err = cudaMalloc(&d_ln, ln_bytes)) != cudaSuccess) goto cleanup;
    if ((err = cudaMalloc(&d_out, out_bytes > 0 ? out_bytes : 16)) != cudaSuccess) goto cleanup;
    if ((err = cudaMalloc(&d_cnt, sizeof(uint32_t))) != cudaSuccess) goto cleanup;
    if ((err = cudaMalloc(&d_ovf, sizeof(int32_t))) != cudaSuccess) goto cleanup;

    if ((err = cudaMemcpy(d_sk, sketches, sk_bytes, cudaMemcpyHostToDevice)) != cudaSuccess) goto cleanup;
    if ((err = cudaMemcpy(d_ln, lens, ln_bytes, cudaMemcpyHostToDevice)) != cudaSuccess) goto cleanup;
    if ((err = cudaMemset(d_cnt, 0, sizeof(uint32_t))) != cudaSuccess) goto cleanup;
    if ((err = cudaMemset(d_ovf, 0, sizeof(int32_t))) != cudaSuccess) goto cleanup;

    {
        const uint32_t threads = 128;
        const size_t shmem = (size_t)sketch_len * sizeof(uint64_t);
        k_minhash_all_pairs<<<num_reads, threads, shmem>>>(
            d_sk, d_ln, num_reads, sketch_len, min_shared,
            d_out, max_pairs, d_cnt, d_ovf
        );
        if ((err = cudaGetLastError()) != cudaSuccess) goto cleanup;
        if ((err = cudaDeviceSynchronize()) != cudaSuccess) goto cleanup;
    }

    {
        uint32_t cnt = 0;
        int32_t ovf = 0;
        if ((err = cudaMemcpy(&cnt, d_cnt, sizeof(uint32_t), cudaMemcpyDeviceToHost)) != cudaSuccess) goto cleanup;
        if ((err = cudaMemcpy(&ovf, d_ovf, sizeof(int32_t), cudaMemcpyDeviceToHost)) != cudaSuccess) goto cleanup;
        uint32_t write_n = (cnt < max_pairs) ? cnt : max_pairs;
        if (write_n > 0) {
            if ((err = cudaMemcpy(out_pairs, d_out, (size_t)write_n * sizeof(CfCandPair), cudaMemcpyDeviceToHost)) != cudaSuccess) goto cleanup;
        }
        *out_count = write_n;
        *out_overflow = ovf;
    }

cleanup:
    if (d_sk) cudaFree(d_sk);
    if (d_ln) cudaFree(d_ln);
    if (d_out) cudaFree(d_out);
    if (d_cnt) cudaFree(d_cnt);
    if (d_ovf) cudaFree(d_ovf);
    return (err == cudaSuccess) ? 0 : (int)err;
}

__global__ void k_batch_diag_chain(
    const uint32_t *__restrict__ seed_a,
    const uint32_t *__restrict__ seed_b,
    const uint32_t *__restrict__ seed_offsets,
    uint32_t num_pairs,
    uint32_t bin_shift,
    CfChainResult *__restrict__ out_results
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= num_pairs) return;
    uint32_t lo = seed_offsets[i];
    uint32_t hi = seed_offsets[i + 1u];
    CfChainResult res;
    res.best_diag = 0;
    res.best_count = 0;
    res.a_bgn = 0;
    res.a_end = 0;
    res.b_bgn = 0;
    res.b_end = 0;

    if (hi > lo) {
        const uint32_t n = hi - lo;
        uint32_t best_cnt = 0;
        int32_t best_bin = 0;
        /* Simple exact O(n^2) mode-finding on tiny per-pair seed lists (typically n <= 64). */
        uint32_t cap = (n > 256u) ? 256u : n;
        for (uint32_t x = 0; x < cap; ++x) {
            int32_t d = (int32_t)seed_a[lo + x] - (int32_t)seed_b[lo + x];
            int32_t bin = d >> bin_shift;
            uint32_t cnt = 0;
            for (uint32_t y = 0; y < cap; ++y) {
                int32_t dy = (int32_t)seed_a[lo + y] - (int32_t)seed_b[lo + y];
                int32_t by = dy >> bin_shift;
                if (by >= bin - 1 && by <= bin + 1) {
                    ++cnt;
                }
            }
            if (cnt > best_cnt) {
                best_cnt = cnt;
                best_bin = bin;
            }
        }
        uint32_t ab = UINT32_MAX, ae = 0, bb = UINT32_MAX, be = 0;
        for (uint32_t x = 0; x < n; ++x) {
            int32_t d = (int32_t)seed_a[lo + x] - (int32_t)seed_b[lo + x];
            int32_t by = d >> bin_shift;
            if (by >= best_bin - 2 && by <= best_bin + 2) {
                uint32_t pa = seed_a[lo + x];
                uint32_t pb = seed_b[lo + x];
                if (pa < ab) ab = pa;
                if (pa > ae) ae = pa;
                if (pb < bb) bb = pb;
                if (pb > be) be = pb;
            }
        }
        res.best_diag = best_bin << bin_shift;
        res.best_count = best_cnt;
        if (ab != UINT32_MAX) {
            res.a_bgn = ab;
            res.a_end = ae;
            res.b_bgn = bb;
            res.b_end = be;
        }
    }
    out_results[i] = res;
}

extern "C" int cf_cuda_batch_diag_chain(
    const uint32_t *seed_a,
    const uint32_t *seed_b,
    const uint32_t *seed_offsets,
    uint32_t num_pairs,
    uint32_t bin_shift,
    CfChainResult *out_results
) {
    if (!seed_a || !seed_b || !seed_offsets || !out_results) return -1;
    if (num_pairs == 0) return 0;

    uint32_t total_seeds = seed_offsets[num_pairs];
    uint32_t *d_sa = nullptr, *d_sb = nullptr, *d_off = nullptr;
    CfChainResult *d_res = nullptr;
    cudaError_t err = cudaSuccess;

    size_t sb_bytes = (size_t)(total_seeds > 0 ? total_seeds : 1) * sizeof(uint32_t);
    size_t off_bytes = (size_t)(num_pairs + 1u) * sizeof(uint32_t);
    size_t res_bytes = (size_t)num_pairs * sizeof(CfChainResult);

    if ((err = cudaMalloc(&d_sa, sb_bytes)) != cudaSuccess) goto cleanup;
    if ((err = cudaMalloc(&d_sb, sb_bytes)) != cudaSuccess) goto cleanup;
    if ((err = cudaMalloc(&d_off, off_bytes)) != cudaSuccess) goto cleanup;
    if ((err = cudaMalloc(&d_res, res_bytes)) != cudaSuccess) goto cleanup;

    if (total_seeds > 0) {
        if ((err = cudaMemcpy(d_sa, seed_a, (size_t)total_seeds * sizeof(uint32_t), cudaMemcpyHostToDevice)) != cudaSuccess) goto cleanup;
        if ((err = cudaMemcpy(d_sb, seed_b, (size_t)total_seeds * sizeof(uint32_t), cudaMemcpyHostToDevice)) != cudaSuccess) goto cleanup;
    }
    if ((err = cudaMemcpy(d_off, seed_offsets, off_bytes, cudaMemcpyHostToDevice)) != cudaSuccess) goto cleanup;

    {
        uint32_t threads = 128;
        uint32_t blocks = (num_pairs + threads - 1u) / threads;
        k_batch_diag_chain<<<blocks, threads>>>(d_sa, d_sb, d_off, num_pairs, bin_shift, d_res);
        if ((err = cudaGetLastError()) != cudaSuccess) goto cleanup;
        if ((err = cudaDeviceSynchronize()) != cudaSuccess) goto cleanup;
    }

    if ((err = cudaMemcpy(out_results, d_res, res_bytes, cudaMemcpyDeviceToHost)) != cudaSuccess) goto cleanup;

cleanup:
    if (d_sa) cudaFree(d_sa);
    if (d_sb) cudaFree(d_sb);
    if (d_off) cudaFree(d_off);
    if (d_res) cudaFree(d_res);
    return (err == cudaSuccess) ? 0 : (int)err;
}
