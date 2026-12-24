#include <cuda_runtime.h>
#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <string.h>

static uint8_t *g_dev_genome = NULL;
static size_t g_genome_len = 0;

extern "C" __global__ void kernel_batch_mismatch(
    const uint8_t *__restrict__ genome,
    uint64_t genome_len,
    const uint8_t *__restrict__ queries,
    const uint32_t *__restrict__ q_starts,
    const uint32_t *__restrict__ q_lens,
    const uint32_t *__restrict__ cand_q_idx,
    const uint32_t *__restrict__ cand_offsets,
    uint64_t n_cands,
    uint32_t max_mm,
    uint32_t *__restrict__ out_mm) {
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_cands) return;

    uint32_t qi = cand_q_idx[idx];
    uint32_t q_start = q_starts[qi];
    uint32_t q_len = q_lens[qi];
    uint64_t off = (uint64_t)cand_offsets[idx];
    if (off + (uint64_t)q_len > genome_len) {
        out_mm[idx] = max_mm + 1u;
        return;
    }

    const uint8_t *q = queries + q_start;
    const uint8_t *r = genome + off;
    uint32_t mm = 0;
    for (uint32_t i = 0; i < q_len; i++) {
        uint8_t a = q[i];
        uint8_t b = r[i];
        if (a != b || a == (uint8_t)'N' || b == (uint8_t)'N') {
            mm++;
            if (mm > max_mm) break;
        }
    }
    out_mm[idx] = mm;
}

extern "C" int gmap_cuda_init(
    const uint8_t *genome,
    size_t genome_len,
    char *info_buf,
    size_t info_cap) {
    int dev_count = 0;
    cudaError_t err = cudaGetDeviceCount(&dev_count);
    if (err != cudaSuccess || dev_count <= 0) {
        if (info_buf && info_cap > 0) {
            snprintf(info_buf, info_cap, "no CUDA device: %s", cudaGetErrorString(err));
        }
        return -1;
    }
    cudaDeviceProp prop;
    memset(&prop, 0, sizeof(prop));
    if (cudaGetDeviceProperties(&prop, 0) == cudaSuccess && info_buf && info_cap > 0) {
        snprintf(info_buf, info_cap, "%s (sm_%d%d)", prop.name, prop.major, prop.minor);
    }
    if (g_dev_genome) {
        cudaFree(g_dev_genome);
        g_dev_genome = NULL;
        g_genome_len = 0;
    }
    err = cudaMalloc((void **)&g_dev_genome, genome_len > 0 ? genome_len : 1);
    if (err != cudaSuccess) {
        if (info_buf && info_cap > 0) {
            snprintf(info_buf, info_cap, "cudaMalloc failed: %s", cudaGetErrorString(err));
        }
        return -2;
    }
    if (genome_len > 0) {
        err = cudaMemcpy(g_dev_genome, genome, genome_len, cudaMemcpyHostToDevice);
        if (err != cudaSuccess) {
            cudaFree(g_dev_genome);
            g_dev_genome = NULL;
            if (info_buf && info_cap > 0) {
                snprintf(info_buf, info_cap, "cudaMemcpy H2D failed: %s", cudaGetErrorString(err));
            }
            return -3;
        }
    }
    g_genome_len = genome_len;
    return 0;
}

extern "C" int gmap_cuda_batch_mismatch(
    const uint8_t *queries,
    size_t queries_len,
    const uint32_t *q_starts,
    const uint32_t *q_lens,
    size_t n_queries,
    const uint32_t *cand_q_idx,
    const uint32_t *cand_offsets,
    size_t n_cands,
    uint32_t max_mm,
    uint32_t *out_mm) {
    if (!g_dev_genome || n_cands == 0 || n_queries == 0 || queries_len == 0) {
        return 0;
    }

    uint8_t *d_queries = NULL;
    uint32_t *d_q_starts = NULL;
    uint32_t *d_q_lens = NULL;
    uint32_t *d_cand_q = NULL;
    uint32_t *d_cand_off = NULL;
    uint32_t *d_out = NULL;
    int rc = 0;

    if (cudaMalloc((void **)&d_queries, queries_len) != cudaSuccess) { rc = -1; goto cleanup; }
    if (cudaMalloc((void **)&d_q_starts, n_queries * sizeof(uint32_t)) != cudaSuccess) { rc = -1; goto cleanup; }
    if (cudaMalloc((void **)&d_q_lens, n_queries * sizeof(uint32_t)) != cudaSuccess) { rc = -1; goto cleanup; }
    if (cudaMalloc((void **)&d_cand_q, n_cands * sizeof(uint32_t)) != cudaSuccess) { rc = -1; goto cleanup; }
    if (cudaMalloc((void **)&d_cand_off, n_cands * sizeof(uint32_t)) != cudaSuccess) { rc = -1; goto cleanup; }
    if (cudaMalloc((void **)&d_out, n_cands * sizeof(uint32_t)) != cudaSuccess) { rc = -1; goto cleanup; }

    if (cudaMemcpy(d_queries, queries, queries_len, cudaMemcpyHostToDevice) != cudaSuccess) { rc = -2; goto cleanup; }
    if (cudaMemcpy(d_q_starts, q_starts, n_queries * sizeof(uint32_t), cudaMemcpyHostToDevice) != cudaSuccess) { rc = -2; goto cleanup; }
    if (cudaMemcpy(d_q_lens, q_lens, n_queries * sizeof(uint32_t), cudaMemcpyHostToDevice) != cudaSuccess) { rc = -2; goto cleanup; }
    if (cudaMemcpy(d_cand_q, cand_q_idx, n_cands * sizeof(uint32_t), cudaMemcpyHostToDevice) != cudaSuccess) { rc = -2; goto cleanup; }
    if (cudaMemcpy(d_cand_off, cand_offsets, n_cands * sizeof(uint32_t), cudaMemcpyHostToDevice) != cudaSuccess) { rc = -2; goto cleanup; }

    {
        int threads = 256;
        int blocks = (int)((n_cands + (size_t)threads - 1) / (size_t)threads);
        kernel_batch_mismatch<<<blocks, threads>>>(
            g_dev_genome, (uint64_t)g_genome_len,
            d_queries, d_q_starts, d_q_lens,
            d_cand_q, d_cand_off, (uint64_t)n_cands,
            max_mm, d_out);
        if (cudaGetLastError() != cudaSuccess) { rc = -3; goto cleanup; }
        if (cudaMemcpy(out_mm, d_out, n_cands * sizeof(uint32_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
            rc = -4;
            goto cleanup;
        }
    }

cleanup:
    if (d_queries) cudaFree(d_queries);
    if (d_q_starts) cudaFree(d_q_starts);
    if (d_q_lens) cudaFree(d_q_lens);
    if (d_cand_q) cudaFree(d_cand_q);
    if (d_cand_off) cudaFree(d_cand_off);
    if (d_out) cudaFree(d_out);
    return rc;
}

extern "C" void gmap_cuda_free(void) {
    if (g_dev_genome) {
        cudaFree(g_dev_genome);
        g_dev_genome = NULL;
        g_genome_len = 0;
    }
}
