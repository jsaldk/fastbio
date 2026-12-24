#define _GNU_SOURCE
#include <dlfcn.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "gmap_fast_fatbin.h"

/* Minimal CUDA Driver API ABI (zero libcudart, zero libstdc++, libc.so.6 only). */
typedef int CUresult;
typedef int CUdevice;
typedef void *CUcontext;
typedef void *CUmodule;
typedef void *CUfunction;
typedef void *CUstream;
typedef uint64_t CUdeviceptr;

enum {
    CUDA_SUCCESS = 0,
    CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR = 75,
    CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR = 76
};

typedef CUresult (*fn_cuInit)(unsigned int);
typedef CUresult (*fn_cuDeviceGetCount)(int *);
typedef CUresult (*fn_cuDeviceGet)(CUdevice *, int);
typedef CUresult (*fn_cuDeviceGetName)(char *, int, CUdevice);
typedef CUresult (*fn_cuDeviceGetAttribute)(int *, int, CUdevice);
typedef CUresult (*fn_cuCtxCreate_v2)(CUcontext *, unsigned int, CUdevice);
typedef CUresult (*fn_cuCtxDestroy_v2)(CUcontext);
typedef CUresult (*fn_cuCtxSetCurrent)(CUcontext);
typedef CUresult (*fn_cuModuleLoadData)(CUmodule *, const void *);
typedef CUresult (*fn_cuModuleUnload)(CUmodule);
typedef CUresult (*fn_cuModuleGetFunction)(CUfunction *, CUmodule, const char *);
typedef CUresult (*fn_cuMemAlloc_v2)(CUdeviceptr *, size_t);
typedef CUresult (*fn_cuMemFree_v2)(CUdeviceptr);
typedef CUresult (*fn_cuMemcpyHtoD_v2)(CUdeviceptr, const void *, size_t);
typedef CUresult (*fn_cuMemcpyDtoH_v2)(void *, CUdeviceptr, size_t);
typedef CUresult (*fn_cuLaunchKernel)(
    CUfunction,
    unsigned int, unsigned int, unsigned int,
    unsigned int, unsigned int, unsigned int,
    unsigned int, CUstream, void **, void **);
typedef CUresult (*fn_cuCtxSynchronize)(void);

static void *g_lib = NULL;
static CUcontext g_ctx = NULL;
static CUmodule g_mod = NULL;
static CUfunction g_fn = NULL;
static CUdeviceptr g_dev_genome = 0;
static size_t g_genome_len = 0;

static fn_cuInit p_cuInit;
static fn_cuDeviceGetCount p_cuDeviceGetCount;
static fn_cuDeviceGet p_cuDeviceGet;
static fn_cuDeviceGetName p_cuDeviceGetName;
static fn_cuDeviceGetAttribute p_cuDeviceGetAttribute;
static fn_cuCtxCreate_v2 p_cuCtxCreate;
static fn_cuCtxDestroy_v2 p_cuCtxDestroy;
static fn_cuCtxSetCurrent p_cuCtxSetCurrent;
static fn_cuModuleLoadData p_cuModuleLoadData;
static fn_cuModuleUnload p_cuModuleUnload;
static fn_cuModuleGetFunction p_cuModuleGetFunction;
static fn_cuMemAlloc_v2 p_cuMemAlloc;
static fn_cuMemFree_v2 p_cuMemFree;
static fn_cuMemcpyHtoD_v2 p_cuMemcpyHtoD;
static fn_cuMemcpyDtoH_v2 p_cuMemcpyDtoH;
static fn_cuLaunchKernel p_cuLaunchKernel;
static fn_cuCtxSynchronize p_cuCtxSynchronize;

static int load_driver_syms(void) {
    if (g_lib) return 0;
    g_lib = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!g_lib) return -1;

#define LOAD_SYM(var, name) do { \
    (var) = dlsym(g_lib, (name)); \
    if (!(var)) return -2; \
} while (0)

    LOAD_SYM(p_cuInit, "cuInit");
    LOAD_SYM(p_cuDeviceGetCount, "cuDeviceGetCount");
    LOAD_SYM(p_cuDeviceGet, "cuDeviceGet");
    LOAD_SYM(p_cuDeviceGetName, "cuDeviceGetName");
    LOAD_SYM(p_cuDeviceGetAttribute, "cuDeviceGetAttribute");
    LOAD_SYM(p_cuCtxCreate, "cuCtxCreate_v2");
    LOAD_SYM(p_cuCtxDestroy, "cuCtxDestroy_v2");
    LOAD_SYM(p_cuCtxSetCurrent, "cuCtxSetCurrent");
    LOAD_SYM(p_cuModuleLoadData, "cuModuleLoadData");
    LOAD_SYM(p_cuModuleUnload, "cuModuleUnload");
    LOAD_SYM(p_cuModuleGetFunction, "cuModuleGetFunction");
    LOAD_SYM(p_cuMemAlloc, "cuMemAlloc_v2");
    LOAD_SYM(p_cuMemFree, "cuMemFree_v2");
    LOAD_SYM(p_cuMemcpyHtoD, "cuMemcpyHtoD_v2");
    LOAD_SYM(p_cuMemcpyDtoH, "cuMemcpyDtoH_v2");
    LOAD_SYM(p_cuLaunchKernel, "cuLaunchKernel");
    LOAD_SYM(p_cuCtxSynchronize, "cuCtxSynchronize");
#undef LOAD_SYM
    return 0;
}

void gmap_cuda_free(void) {
    if (g_ctx && p_cuCtxSetCurrent) {
        p_cuCtxSetCurrent(g_ctx);
    }
    if (g_dev_genome && p_cuMemFree) {
        p_cuMemFree(g_dev_genome);
        g_dev_genome = 0;
        g_genome_len = 0;
    }
    if (g_mod && p_cuModuleUnload) {
        p_cuModuleUnload(g_mod);
        g_mod = NULL;
        g_fn = NULL;
    }
    if (g_ctx && p_cuCtxDestroy) {
        p_cuCtxDestroy(g_ctx);
        g_ctx = NULL;
    }
}

int gmap_cuda_init(
    const uint8_t *genome,
    size_t genome_len,
    char *info_buf,
    size_t info_cap) {
    if (load_driver_syms() != 0) {
        if (info_buf && info_cap > 0) snprintf(info_buf, info_cap, "libcuda.so.1 missing required symbols");
        return -1;
    }
    CUresult r = p_cuInit(0);
    if (r != CUDA_SUCCESS) {
        if (info_buf && info_cap > 0) snprintf(info_buf, info_cap, "cuInit failed (%d)", r);
        return -1;
    }
    int dev_count = 0;
    r = p_cuDeviceGetCount(&dev_count);
    if (r != CUDA_SUCCESS || dev_count <= 0) {
        if (info_buf && info_cap > 0) snprintf(info_buf, info_cap, "no CUDA device (%d)", r);
        return -1;
    }
    CUdevice dev = 0;
    if ((r = p_cuDeviceGet(&dev, 0)) != CUDA_SUCCESS) {
        if (info_buf && info_cap > 0) snprintf(info_buf, info_cap, "cuDeviceGet failed (%d)", r);
        return -1;
    }
    char name[128] = "CUDA device";
    int maj = 0, min = 0;
    p_cuDeviceGetName(name, (int)sizeof(name), dev);
    p_cuDeviceGetAttribute(&maj, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev);
    p_cuDeviceGetAttribute(&min, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev);
    if (info_buf && info_cap > 0) {
        snprintf(info_buf, info_cap, "%s (sm_%d%d)", name, maj, min);
    }

    gmap_cuda_free();
    if ((r = p_cuCtxCreate(&g_ctx, 0, dev)) != CUDA_SUCCESS) {
        if (info_buf && info_cap > 0) snprintf(info_buf, info_cap, "cuCtxCreate failed (%d)", r);
        return -2;
    }
    if ((r = p_cuModuleLoadData(&g_mod, gmap_fast_fatbin)) != CUDA_SUCCESS) {
        if (info_buf && info_cap > 0) snprintf(info_buf, info_cap, "cuModuleLoadData failed (%d)", r);
        gmap_cuda_free();
        return -2;
    }
    if ((r = p_cuModuleGetFunction(&g_fn, g_mod, "kernel_batch_mismatch")) != CUDA_SUCCESS) {
        if (info_buf && info_cap > 0) snprintf(info_buf, info_cap, "cuModuleGetFunction failed (%d)", r);
        gmap_cuda_free();
        return -2;
    }
    if ((r = p_cuMemAlloc(&g_dev_genome, genome_len > 0 ? genome_len : 1)) != CUDA_SUCCESS) {
        if (info_buf && info_cap > 0) snprintf(info_buf, info_cap, "cuMemAlloc failed (%d)", r);
        gmap_cuda_free();
        return -3;
    }
    if (genome_len > 0 && (r = p_cuMemcpyHtoD(g_dev_genome, genome, genome_len)) != CUDA_SUCCESS) {
        if (info_buf && info_cap > 0) snprintf(info_buf, info_cap, "cuMemcpyHtoD failed (%d)", r);
        gmap_cuda_free();
        return -3;
    }
    g_genome_len = genome_len;
    return 0;
}

int gmap_cuda_batch_mismatch(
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
    if (!g_dev_genome || !g_fn || n_cands == 0 || n_queries == 0 || queries_len == 0) {
        return 0;
    }
    p_cuCtxSetCurrent(g_ctx);

    CUdeviceptr d_queries = 0, d_q_starts = 0, d_q_lens = 0;
    CUdeviceptr d_cand_q = 0, d_cand_off = 0, d_out = 0;
    int rc = 0;

    if (p_cuMemAlloc(&d_queries, queries_len) != CUDA_SUCCESS) { rc = -1; goto cleanup; }
    if (p_cuMemAlloc(&d_q_starts, n_queries * sizeof(uint32_t)) != CUDA_SUCCESS) { rc = -1; goto cleanup; }
    if (p_cuMemAlloc(&d_q_lens, n_queries * sizeof(uint32_t)) != CUDA_SUCCESS) { rc = -1; goto cleanup; }
    if (p_cuMemAlloc(&d_cand_q, n_cands * sizeof(uint32_t)) != CUDA_SUCCESS) { rc = -1; goto cleanup; }
    if (p_cuMemAlloc(&d_cand_off, n_cands * sizeof(uint32_t)) != CUDA_SUCCESS) { rc = -1; goto cleanup; }
    if (p_cuMemAlloc(&d_out, n_cands * sizeof(uint32_t)) != CUDA_SUCCESS) { rc = -1; goto cleanup; }

    if (p_cuMemcpyHtoD(d_queries, queries, queries_len) != CUDA_SUCCESS) { rc = -2; goto cleanup; }
    if (p_cuMemcpyHtoD(d_q_starts, q_starts, n_queries * sizeof(uint32_t)) != CUDA_SUCCESS) { rc = -2; goto cleanup; }
    if (p_cuMemcpyHtoD(d_q_lens, q_lens, n_queries * sizeof(uint32_t)) != CUDA_SUCCESS) { rc = -2; goto cleanup; }
    if (p_cuMemcpyHtoD(d_cand_q, cand_q_idx, n_cands * sizeof(uint32_t)) != CUDA_SUCCESS) { rc = -2; goto cleanup; }
    if (p_cuMemcpyHtoD(d_cand_off, cand_offsets, n_cands * sizeof(uint32_t)) != CUDA_SUCCESS) { rc = -2; goto cleanup; }

    {
        uint64_t glen = (uint64_t)g_genome_len;
        uint64_t nc = (uint64_t)n_cands;
        void *args[] = {
            &g_dev_genome, &glen,
            &d_queries, &d_q_starts, &d_q_lens,
            &d_cand_q, &d_cand_off, &nc,
            &max_mm, &d_out
        };
        unsigned int threads = 256u;
        unsigned int blocks = (unsigned int)((n_cands + (size_t)threads - 1) / (size_t)threads);
        if (p_cuLaunchKernel(g_fn, blocks, 1, 1, threads, 1, 1, 0, NULL, args, NULL) != CUDA_SUCCESS) {
            rc = -3;
            goto cleanup;
        }
        if (p_cuCtxSynchronize() != CUDA_SUCCESS) { rc = -3; goto cleanup; }
        if (p_cuMemcpyDtoH(out_mm, d_out, n_cands * sizeof(uint32_t)) != CUDA_SUCCESS) {
            rc = -4;
            goto cleanup;
        }
    }

cleanup:
    if (d_queries) p_cuMemFree(d_queries);
    if (d_q_starts) p_cuMemFree(d_q_starts);
    if (d_q_lens) p_cuMemFree(d_q_lens);
    if (d_cand_q) p_cuMemFree(d_cand_q);
    if (d_cand_off) p_cuMemFree(d_cand_off);
    if (d_out) p_cuMemFree(d_out);
    return rc;
}
