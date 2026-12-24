#define _GNU_SOURCE
#include <dlfcn.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "sga_fast_fatbin.h"

typedef int CUresult;
typedef int CUdevice;
typedef void *CUcontext;
typedef void *CUmodule;
typedef void *CUfunction;
typedef uint64_t CUdeviceptr;

#define CUDA_SUCCESS 0

typedef struct {
    uint32_t q_idx;
    uint32_t t_idx;
    uint32_t s1;
    uint32_t ori;
    uint32_t len;
    uint32_t _pad;
} GpuOverlapEdge;

typedef CUresult (*fn_cuInit)(unsigned int);
typedef CUresult (*fn_cuDeviceGet)(CUdevice *, int);
typedef CUresult (*fn_cuCtxCreate)(CUcontext *, unsigned int, CUdevice);
typedef CUresult (*fn_cuCtxDestroy)(CUcontext);
typedef CUresult (*fn_cuCtxSynchronize)(void);
typedef CUresult (*fn_cuModuleLoadData)(CUmodule *, const void *);
typedef CUresult (*fn_cuModuleUnload)(CUmodule);
typedef CUresult (*fn_cuModuleGetFunction)(CUfunction *, CUmodule, const char *);
typedef CUresult (*fn_cuMemAlloc)(CUdeviceptr *, size_t);
typedef CUresult (*fn_cuMemFree)(CUdeviceptr);
typedef CUresult (*fn_cuMemsetD32)(CUdeviceptr, unsigned int, size_t);
typedef CUresult (*fn_cuMemcpyHtoD)(CUdeviceptr, const void *, size_t);
typedef CUresult (*fn_cuMemcpyDtoH)(void *, CUdeviceptr, size_t);
typedef CUresult (*fn_cuLaunchKernel)(
    CUfunction,
    unsigned int, unsigned int, unsigned int,
    unsigned int, unsigned int, unsigned int,
    unsigned int, void *, void **, void **
);

static void *g_libcuda = NULL;
static CUcontext g_ctx = NULL;
static CUmodule g_mod = NULL;
static CUfunction k_overlap = NULL;

static fn_cuInit p_cuInit;
static fn_cuDeviceGet p_cuDeviceGet;
static fn_cuCtxCreate p_cuCtxCreate;
static fn_cuCtxDestroy p_cuCtxDestroy;
static fn_cuCtxSynchronize p_cuCtxSynchronize;
static fn_cuModuleLoadData p_cuModuleLoadData;
static fn_cuModuleUnload p_cuModuleUnload;
static fn_cuModuleGetFunction p_cuModuleGetFunction;
static fn_cuMemAlloc p_cuMemAlloc;
static fn_cuMemFree p_cuMemFree;
static fn_cuMemsetD32 p_cuMemsetD32;
static fn_cuMemcpyHtoD p_cuMemcpyHtoD;
static fn_cuMemcpyDtoH p_cuMemcpyDtoH;
static fn_cuLaunchKernel p_cuLaunchKernel;

static int load_sym(void **out, const char *name) {
    *out = dlsym(g_libcuda, name);
    return (*out != NULL) ? 0 : -1;
}

int sga_gpu_init(void) {
    if (g_ctx != NULL) return 0;

    g_libcuda = dlopen("libcuda.so.1", RTLD_NOW | RTLD_GLOBAL);
    if (!g_libcuda) return -1;

    if (load_sym((void **)&p_cuInit, "cuInit") ||
        load_sym((void **)&p_cuDeviceGet, "cuDeviceGet") ||
        load_sym((void **)&p_cuCtxCreate, "cuCtxCreate_v2") ||
        load_sym((void **)&p_cuCtxDestroy, "cuCtxDestroy_v2") ||
        load_sym((void **)&p_cuCtxSynchronize, "cuCtxSynchronize") ||
        load_sym((void **)&p_cuModuleLoadData, "cuModuleLoadData") ||
        load_sym((void **)&p_cuModuleUnload, "cuModuleUnload") ||
        load_sym((void **)&p_cuModuleGetFunction, "cuModuleGetFunction") ||
        load_sym((void **)&p_cuMemAlloc, "cuMemAlloc_v2") ||
        load_sym((void **)&p_cuMemFree, "cuMemFree_v2") ||
        load_sym((void **)&p_cuMemsetD32, "cuMemsetD32_v2") ||
        load_sym((void **)&p_cuMemcpyHtoD, "cuMemcpyHtoD_v2") ||
        load_sym((void **)&p_cuMemcpyDtoH, "cuMemcpyDtoH_v2") ||
        load_sym((void **)&p_cuLaunchKernel, "cuLaunchKernel")) {
        return -2;
    }

    if (p_cuInit(0) != CUDA_SUCCESS) return -3;
    CUdevice dev = 0;
    if (p_cuDeviceGet(&dev, 0) != CUDA_SUCCESS) return -4;
    if (p_cuCtxCreate(&g_ctx, 0, dev) != CUDA_SUCCESS) return -5;
    if (p_cuModuleLoadData(&g_mod, sga_fast_fatbin) != CUDA_SUCCESS) return -6;
    if (p_cuModuleGetFunction(&k_overlap, g_mod, "sga_find_exact_overlaps_kernel") != CUDA_SUCCESS) {
        return -7;
    }
    return 0;
}

void sga_gpu_shutdown(void) {
    if (g_mod && p_cuModuleUnload) {
        p_cuModuleUnload(g_mod);
        g_mod = NULL;
    }
    if (g_ctx && p_cuCtxDestroy) {
        p_cuCtxDestroy(g_ctx);
        g_ctx = NULL;
    }
    if (g_libcuda) {
        dlclose(g_libcuda);
        g_libcuda = NULL;
    }
}

static uint64_t host_roll_pow(uint32_t m) {
    uint64_t p = 1ULL;
    for (uint32_t i = 1; i < m; i++) {
        p *= 131ULL;
    }
    return p;
}

int sga_gpu_find_exact_overlaps(
    const uint8_t *seqs_flat,
    const uint32_t *offsets,
    uint32_t n_reads,
    uint32_t min_overlap,
    const uint64_t *bucket_hashes,
    const uint32_t *bucket_offsets,
    const uint32_t *bucket_targets,
    uint32_t table_mask,
    uint32_t max_edges_per_read,
    uint32_t edge_cap,
    GpuOverlapEdge *out_edges,
    uint32_t *out_count
) {
    (void)max_edges_per_read;
    if (!g_ctx || !k_overlap) return -1;
    if (n_reads == 0) {
        *out_count = 0;
        return 0;
    }

    size_t n2 = (size_t)n_reads * 2u;
    size_t seq_bytes = (size_t)offsets[n2];
    size_t off_bytes = (n2 + 1u) * sizeof(uint32_t);
    size_t cap = (size_t)table_mask + 1u;
    size_t boff_bytes = (cap + 1u) * sizeof(uint32_t);
    size_t total_targets = (size_t)bucket_offsets[cap];
    size_t bh_bytes = (total_targets > 0 ? total_targets : 1u) * sizeof(uint64_t);
    size_t bt_bytes = (total_targets > 0 ? total_targets : 1u) * sizeof(uint32_t);
    size_t out_bytes = (size_t)edge_cap * sizeof(GpuOverlapEdge);

    CUdeviceptr d_seqs = 0, d_off = 0, d_bh = 0, d_boff = 0, d_bt = 0, d_out = 0, d_cnt = 0;
    int rc = -10;

    if (p_cuMemAlloc(&d_seqs, seq_bytes > 0 ? seq_bytes : 1) != CUDA_SUCCESS) goto cleanup;
    if (p_cuMemAlloc(&d_off, off_bytes) != CUDA_SUCCESS) goto cleanup;
    if (p_cuMemAlloc(&d_bh, bh_bytes) != CUDA_SUCCESS) goto cleanup;
    if (p_cuMemAlloc(&d_boff, boff_bytes) != CUDA_SUCCESS) goto cleanup;
    if (p_cuMemAlloc(&d_bt, bt_bytes) != CUDA_SUCCESS) goto cleanup;
    if (p_cuMemAlloc(&d_out, out_bytes > 0 ? out_bytes : sizeof(GpuOverlapEdge)) != CUDA_SUCCESS) goto cleanup;
    if (p_cuMemAlloc(&d_cnt, sizeof(uint32_t)) != CUDA_SUCCESS) goto cleanup;

    if (seq_bytes > 0 && p_cuMemcpyHtoD(d_seqs, seqs_flat, seq_bytes) != CUDA_SUCCESS) goto cleanup;
    if (p_cuMemcpyHtoD(d_off, offsets, off_bytes) != CUDA_SUCCESS) goto cleanup;
    if (total_targets > 0 && p_cuMemcpyHtoD(d_bh, bucket_hashes, bh_bytes) != CUDA_SUCCESS) goto cleanup;
    if (p_cuMemcpyHtoD(d_boff, bucket_offsets, boff_bytes) != CUDA_SUCCESS) goto cleanup;
    if (total_targets > 0 && p_cuMemcpyHtoD(d_bt, bucket_targets, bt_bytes) != CUDA_SUCCESS) goto cleanup;
    if (p_cuMemsetD32(d_cnt, 0u, 1u) != CUDA_SUCCESS) goto cleanup;

    uint64_t pow_m = host_roll_pow(min_overlap);
    void *params[] = {
        &d_seqs, &d_off, &n_reads, &min_overlap, &pow_m,
        &d_bh, &d_boff, &d_bt, &table_mask, &edge_cap,
        &d_out, &d_cnt
    };

    unsigned int block = 128u;
    unsigned int grid = (n_reads + block - 1u) / block;
    if (p_cuLaunchKernel(k_overlap, grid, 1u, 1u, block, 1u, 1u, 0u, NULL, params, NULL) != CUDA_SUCCESS) {
        goto cleanup;
    }
    if (p_cuCtxSynchronize() != CUDA_SUCCESS) goto cleanup;

    uint32_t count = 0;
    if (p_cuMemcpyDtoH(&count, d_cnt, sizeof(uint32_t)) != CUDA_SUCCESS) goto cleanup;
    *out_count = count;

    if (count > edge_cap) {
        rc = 2; /* overflow: caller retries with larger buffer */
        goto cleanup;
    }
    if (count > 0) {
        if (p_cuMemcpyDtoH(out_edges, d_out, (size_t)count * sizeof(GpuOverlapEdge)) != CUDA_SUCCESS) {
            goto cleanup;
        }
    }
    rc = 0;

cleanup:
    if (d_seqs) p_cuMemFree(d_seqs);
    if (d_off) p_cuMemFree(d_off);
    if (d_bh) p_cuMemFree(d_bh);
    if (d_boff) p_cuMemFree(d_boff);
    if (d_bt) p_cuMemFree(d_bt);
    if (d_out) p_cuMemFree(d_out);
    if (d_cnt) p_cuMemFree(d_cnt);
    return rc;
}
