/*
 * Pure C11 CUDA Driver API host shim for idba-fast.
 * Loads libcuda.so.1 dynamically via dlopen() so ldd reports ONLY libc.so.6.
 */
#define _GNU_SOURCE
#include "idba_fast_fatbin.h"

#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define EXPORT __attribute__((visibility("default")))

typedef int CUresult;
typedef int CUdevice;
typedef void *CUcontext;
typedef void *CUmodule;
typedef void *CUfunction;
typedef unsigned long long CUdeviceptr;
typedef void *CUstream;

#define CUDA_SUCCESS 0

typedef CUresult (*fn_cuInit)(unsigned int);
typedef CUresult (*fn_cuDeviceGetCount)(int *);
typedef CUresult (*fn_cuDeviceGet)(CUdevice *, int);
typedef CUresult (*fn_cuDevicePrimaryCtxRetain)(CUcontext *, CUdevice);
typedef CUresult (*fn_cuCtxSetCurrent)(CUcontext);
typedef CUresult (*fn_cuModuleLoadData)(CUmodule *, const void *);
typedef CUresult (*fn_cuModuleGetFunction)(CUfunction *, CUmodule, const char *);
typedef CUresult (*fn_cuMemAlloc_v2)(CUdeviceptr *, size_t);
typedef CUresult (*fn_cuMemFree_v2)(CUdeviceptr);
typedef CUresult (*fn_cuMemcpyHtoD_v2)(CUdeviceptr, const void *, size_t);
typedef CUresult (*fn_cuMemcpyDtoH_v2)(void *, CUdeviceptr, size_t);
typedef CUresult (*fn_cuLaunchKernel)(
    CUfunction,
    unsigned int, unsigned int, unsigned int,
    unsigned int, unsigned int, unsigned int,
    unsigned int, CUstream, void **, void **
);
typedef CUresult (*fn_cuCtxSynchronize)(void);

typedef struct {
    int ok;
    void *dl;
    CUdevice dev;
    CUcontext ctx;
    CUmodule mod;
    CUfunction k_count;
    CUfunction k_extract;
    CUfunction k_hist;
    CUfunction k_scatter;

    fn_cuInit cuInit;
    fn_cuDeviceGetCount cuDeviceGetCount;
    fn_cuDeviceGet cuDeviceGet;
    fn_cuDevicePrimaryCtxRetain cuDevicePrimaryCtxRetain;
    fn_cuCtxSetCurrent cuCtxSetCurrent;
    fn_cuModuleLoadData cuModuleLoadData;
    fn_cuModuleGetFunction cuModuleGetFunction;
    fn_cuMemAlloc_v2 cuMemAlloc;
    fn_cuMemFree_v2 cuMemFree;
    fn_cuMemcpyHtoD_v2 cuMemcpyHtoD;
    fn_cuMemcpyDtoH_v2 cuMemcpyDtoH;
    fn_cuLaunchKernel cuLaunchKernel;
    fn_cuCtxSynchronize cuCtxSynchronize;

    CUdeviceptr d_reads;
    CUdeviceptr d_offsets;
    size_t n_reads;
    size_t total_bases;
} IdbaGpuState;

static IdbaGpuState g_gpu;

static void *load_sym(void *dl, const char *name) {
    return dlsym(dl, name);
}

static int cmp_u64_4(const void *a, const void *b) {
    const uint64_t *x = (const uint64_t *)a;
    const uint64_t *y = (const uint64_t *)b;
    if (x[3] != y[3]) return (x[3] < y[3]) ? -1 : 1;
    if (x[2] != y[2]) return (x[2] < y[2]) ? -1 : 1;
    if (x[1] != y[1]) return (x[1] < y[1]) ? -1 : 1;
    if (x[0] != y[0]) return (x[0] < y[0]) ? -1 : 1;
    return 0;
}

EXPORT int idba_gpu_init(void) {
    if (g_gpu.ok) return 0;
    memset(&g_gpu, 0, sizeof(g_gpu));

    g_gpu.dl = dlopen("libcuda.so.1", RTLD_NOW);
    if (!g_gpu.dl) return -1;

    g_gpu.cuInit = (fn_cuInit)load_sym(g_gpu.dl, "cuInit");
    g_gpu.cuDeviceGetCount = (fn_cuDeviceGetCount)load_sym(g_gpu.dl, "cuDeviceGetCount");
    g_gpu.cuDeviceGet = (fn_cuDeviceGet)load_sym(g_gpu.dl, "cuDeviceGet");
    g_gpu.cuDevicePrimaryCtxRetain = (fn_cuDevicePrimaryCtxRetain)load_sym(g_gpu.dl, "cuDevicePrimaryCtxRetain");
    g_gpu.cuCtxSetCurrent = (fn_cuCtxSetCurrent)load_sym(g_gpu.dl, "cuCtxSetCurrent");
    g_gpu.cuModuleLoadData = (fn_cuModuleLoadData)load_sym(g_gpu.dl, "cuModuleLoadData");
    g_gpu.cuModuleGetFunction = (fn_cuModuleGetFunction)load_sym(g_gpu.dl, "cuModuleGetFunction");
    g_gpu.cuMemAlloc = (fn_cuMemAlloc_v2)load_sym(g_gpu.dl, "cuMemAlloc_v2");
    g_gpu.cuMemFree = (fn_cuMemFree_v2)load_sym(g_gpu.dl, "cuMemFree_v2");
    g_gpu.cuMemcpyHtoD = (fn_cuMemcpyHtoD_v2)load_sym(g_gpu.dl, "cuMemcpyHtoD_v2");
    g_gpu.cuMemcpyDtoH = (fn_cuMemcpyDtoH_v2)load_sym(g_gpu.dl, "cuMemcpyDtoH_v2");
    g_gpu.cuLaunchKernel = (fn_cuLaunchKernel)load_sym(g_gpu.dl, "cuLaunchKernel");
    g_gpu.cuCtxSynchronize = (fn_cuCtxSynchronize)load_sym(g_gpu.dl, "cuCtxSynchronize");

    if (!g_gpu.cuInit || !g_gpu.cuDeviceGetCount || !g_gpu.cuDeviceGet ||
        !g_gpu.cuDevicePrimaryCtxRetain || !g_gpu.cuCtxSetCurrent ||
        !g_gpu.cuModuleLoadData || !g_gpu.cuModuleGetFunction ||
        !g_gpu.cuMemAlloc || !g_gpu.cuMemFree || !g_gpu.cuMemcpyHtoD ||
        !g_gpu.cuMemcpyDtoH || !g_gpu.cuLaunchKernel || !g_gpu.cuCtxSynchronize) {
        dlclose(g_gpu.dl);
        g_gpu.dl = NULL;
        return -2;
    }

    if (g_gpu.cuInit(0) != CUDA_SUCCESS) return -3;
    int count = 0;
    if (g_gpu.cuDeviceGetCount(&count) != CUDA_SUCCESS || count <= 0) return -4;
    if (g_gpu.cuDeviceGet(&g_gpu.dev, 0) != CUDA_SUCCESS) return -5;
    if (g_gpu.cuDevicePrimaryCtxRetain(&g_gpu.ctx, g_gpu.dev) != CUDA_SUCCESS) return -6;
    if (g_gpu.cuCtxSetCurrent(g_gpu.ctx) != CUDA_SUCCESS) return -7;
    if (g_gpu.cuModuleLoadData(&g_gpu.mod, idba_fast_fatbin) != CUDA_SUCCESS) return -8;

    if (g_gpu.cuModuleGetFunction(&g_gpu.k_count, g_gpu.mod, "idba_count_valid_edges") != CUDA_SUCCESS) return -9;
    if (g_gpu.cuModuleGetFunction(&g_gpu.k_extract, g_gpu.mod, "idba_extract_edges") != CUDA_SUCCESS) return -10;
    if (g_gpu.cuModuleGetFunction(&g_gpu.k_hist, g_gpu.mod, "idba_radix_hist") != CUDA_SUCCESS) return -11;
    if (g_gpu.cuModuleGetFunction(&g_gpu.k_scatter, g_gpu.mod, "idba_radix_scatter") != CUDA_SUCCESS) return -12;

    g_gpu.ok = 1;
    return 0;
}

EXPORT int idba_gpu_upload_reads(
    const uint8_t *reads,
    size_t total_bases,
    const size_t *offsets,
    size_t n_reads
) {
    if (!g_gpu.ok) return -1;
    if (g_gpu.d_reads) { g_gpu.cuMemFree(g_gpu.d_reads); g_gpu.d_reads = 0; }
    if (g_gpu.d_offsets) { g_gpu.cuMemFree(g_gpu.d_offsets); g_gpu.d_offsets = 0; }

    g_gpu.cuCtxSetCurrent(g_gpu.ctx);
    if (total_bases == 0 || n_reads == 0) {
        g_gpu.n_reads = 0;
        g_gpu.total_bases = 0;
        return 0;
    }

    uint64_t *off64 = (uint64_t *)malloc((n_reads + 1) * sizeof(uint64_t));
    if (!off64) return -2;
    for (size_t i = 0; i <= n_reads; ++i) off64[i] = (uint64_t)offsets[i];

    CUresult r1 = g_gpu.cuMemAlloc(&g_gpu.d_reads, total_bases);
    CUresult r2 = g_gpu.cuMemAlloc(&g_gpu.d_offsets, (n_reads + 1) * sizeof(uint64_t));
    if (r1 != CUDA_SUCCESS || r2 != CUDA_SUCCESS) {
        free(off64);
        return -3;
    }

    r1 = g_gpu.cuMemcpyHtoD(g_gpu.d_reads, reads, total_bases);
    r2 = g_gpu.cuMemcpyHtoD(g_gpu.d_offsets, off64, (n_reads + 1) * sizeof(uint64_t));
    free(off64);
    if (r1 != CUDA_SUCCESS || r2 != CUDA_SUCCESS) return -4;

    g_gpu.n_reads = n_reads;
    g_gpu.total_bases = total_bases;
    return 0;
}

EXPORT int idba_gpu_count_edges(
    size_t k,
    uint32_t min_count,
    uint64_t **out_keys,
    uint32_t **out_counts,
    size_t *out_n
) {
    if (!g_gpu.ok) return -1;
    *out_keys = NULL;
    *out_counts = NULL;
    *out_n = 0;
    if (g_gpu.n_reads == 0) return 0;

    int ek = (int)(k + 1);
    uint64_t n_reads = (uint64_t)g_gpu.n_reads;
    g_gpu.cuCtxSetCurrent(g_gpu.ctx);

    CUdeviceptr d_cnt = 0;
    if (g_gpu.cuMemAlloc(&d_cnt, n_reads * sizeof(uint32_t)) != CUDA_SUCCESS) return -2;

    unsigned int blk = 256;
    unsigned int grid = (unsigned int)((n_reads + blk - 1) / blk);
    void *args1[] = { &g_gpu.d_reads, &g_gpu.d_offsets, &n_reads, &ek, &d_cnt };
    if (g_gpu.cuLaunchKernel(g_gpu.k_count, grid, 1, 1, blk, 1, 1, 0, NULL, args1, NULL) != CUDA_SUCCESS) {
        g_gpu.cuMemFree(d_cnt);
        return -3;
    }

    uint32_t *h_cnt = (uint32_t *)malloc(n_reads * sizeof(uint32_t));
    if (!h_cnt) { g_gpu.cuMemFree(d_cnt); return -4; }
    if (g_gpu.cuMemcpyDtoH(h_cnt, d_cnt, n_reads * sizeof(uint32_t)) != CUDA_SUCCESS) {
        free(h_cnt);
        g_gpu.cuMemFree(d_cnt);
        return -5;
    }
    g_gpu.cuMemFree(d_cnt);

    uint64_t *h_out_off = (uint64_t *)malloc((n_reads + 1) * sizeof(uint64_t));
    if (!h_out_off) { free(h_cnt); return -6; }
    uint64_t total_edges = 0;
    for (uint64_t i = 0; i < n_reads; ++i) {
        h_out_off[i] = total_edges;
        total_edges += (uint64_t)h_cnt[i];
    }
    h_out_off[n_reads] = total_edges;
    free(h_cnt);

    if (total_edges == 0) {
        free(h_out_off);
        return 0;
    }

    CUdeviceptr d_out_off = 0, d_keys_a = 0, d_keys_b = 0;
    size_t keys_bytes = (size_t)total_edges * 4 * sizeof(uint64_t);
    if (g_gpu.cuMemAlloc(&d_out_off, (n_reads + 1) * sizeof(uint64_t)) != CUDA_SUCCESS ||
        g_gpu.cuMemAlloc(&d_keys_a, keys_bytes) != CUDA_SUCCESS ||
        g_gpu.cuMemAlloc(&d_keys_b, keys_bytes) != CUDA_SUCCESS) {
        free(h_out_off);
        if (d_out_off) g_gpu.cuMemFree(d_out_off);
        if (d_keys_a) g_gpu.cuMemFree(d_keys_a);
        if (d_keys_b) g_gpu.cuMemFree(d_keys_b);
        return -7;
    }

    g_gpu.cuMemcpyHtoD(d_out_off, h_out_off, (n_reads + 1) * sizeof(uint64_t));
    free(h_out_off);

    void *args2[] = { &g_gpu.d_reads, &g_gpu.d_offsets, &d_out_off, &n_reads, &ek, &d_keys_a };
    if (g_gpu.cuLaunchKernel(g_gpu.k_extract, grid, 1, 1, blk, 1, 1, 0, NULL, args2, NULL) != CUDA_SUCCESS) {
        g_gpu.cuMemFree(d_out_off);
        g_gpu.cuMemFree(d_keys_a);
        g_gpu.cuMemFree(d_keys_b);
        return -8;
    }
    g_gpu.cuMemFree(d_out_off);

    /* GPU LSD radix sort over active bytes. */
    int n_bytes = (ek * 2 + 7) / 8;
    if (n_bytes > 32) n_bytes = 32;
    unsigned int sgrid = 64;
    if (total_edges < 100000) sgrid = 16;
    CUdeviceptr d_hist = 0;
    size_t hist_elems = (size_t)256 * sgrid;
    uint32_t *h_hist = (uint32_t *)malloc(hist_elems * sizeof(uint32_t));
    if (!h_hist || g_gpu.cuMemAlloc(&d_hist, hist_elems * sizeof(uint32_t)) != CUDA_SUCCESS) {
        if (h_hist) free(h_hist);
        if (d_hist) g_gpu.cuMemFree(d_hist);
        g_gpu.cuMemFree(d_keys_a);
        g_gpu.cuMemFree(d_keys_b);
        return -9;
    }

    CUdeviceptr cur_in = d_keys_a;
    CUdeviceptr cur_out = d_keys_b;
    for (int byte_idx = 0; byte_idx < n_bytes; ++byte_idx) {
        int word = byte_idx / 8;
        int shift = (byte_idx % 8) * 8;
        void *hargs[] = { &cur_in, &total_edges, &word, &shift, &d_hist };
        if (g_gpu.cuLaunchKernel(g_gpu.k_hist, sgrid, 1, 1, 256, 1, 1, 0, NULL, hargs, NULL) != CUDA_SUCCESS) {
            free(h_hist);
            g_gpu.cuMemFree(d_hist);
            g_gpu.cuMemFree(d_keys_a);
            g_gpu.cuMemFree(d_keys_b);
            return -10;
        }
        g_gpu.cuMemcpyDtoH(h_hist, d_hist, hist_elems * sizeof(uint32_t));
        uint32_t sum = 0;
        for (size_t i = 0; i < hist_elems; ++i) {
            uint32_t v = h_hist[i];
            h_hist[i] = sum;
            sum += v;
        }
        g_gpu.cuMemcpyHtoD(d_hist, h_hist, hist_elems * sizeof(uint32_t));

        void *sargs[] = { &cur_in, &cur_out, &d_hist, &total_edges, &word, &shift };
        if (g_gpu.cuLaunchKernel(g_gpu.k_scatter, sgrid, 1, 1, 256, 1, 1, 0, NULL, sargs, NULL) != CUDA_SUCCESS) {
            free(h_hist);
            g_gpu.cuMemFree(d_hist);
            g_gpu.cuMemFree(d_keys_a);
            g_gpu.cuMemFree(d_keys_b);
            return -11;
        }
        CUdeviceptr tmp = cur_in;
        cur_in = cur_out;
        cur_out = tmp;
    }
    free(h_hist);
    g_gpu.cuMemFree(d_hist);
    g_gpu.cuMemFree(cur_out);

    g_gpu.cuCtxSynchronize();

    uint64_t *h_keys = (uint64_t *)malloc(keys_bytes);
    if (!h_keys) {
        g_gpu.cuMemFree(cur_in);
        return -12;
    }
    if (g_gpu.cuMemcpyDtoH(h_keys, cur_in, keys_bytes) != CUDA_SUCCESS) {
        free(h_keys);
        g_gpu.cuMemFree(cur_in);
        return -13;
    }
    g_gpu.cuMemFree(cur_in);

    /* Run-length compact sorted canonical edge keys and filter by min_count. */
    size_t cap = 64;
    size_t out_cnt = 0;
    uint64_t *res_k = (uint64_t *)malloc(cap * 4 * sizeof(uint64_t));
    uint32_t *res_c = (uint32_t *)malloc(cap * sizeof(uint32_t));
    if (!res_k || !res_c) {
        free(h_keys); free(res_k); free(res_c);
        return -14;
    }

    uint64_t i = 0;
    while (i < total_edges) {
        uint64_t j = i + 1;
        const uint64_t *ki = &h_keys[i * 4];
        while (j < total_edges && cmp_u64_4(ki, &h_keys[j * 4]) == 0) {
            j += 1;
        }
        uint64_t run = j - i;
        if (run >= (uint64_t)min_count) {
            if (out_cnt == cap) {
                cap *= 2;
                res_k = (uint64_t *)realloc(res_k, cap * 4 * sizeof(uint64_t));
                res_c = (uint32_t *)realloc(res_c, cap * sizeof(uint32_t));
            }
            res_k[out_cnt * 4 + 0] = ki[0];
            res_k[out_cnt * 4 + 1] = ki[1];
            res_k[out_cnt * 4 + 2] = ki[2];
            res_k[out_cnt * 4 + 3] = ki[3];
            res_c[out_cnt] = (run > UINT32_MAX) ? UINT32_MAX : (uint32_t)run;
            out_cnt += 1;
        }
        i = j;
    }
    free(h_keys);

    *out_keys = res_k;
    *out_counts = res_c;
    *out_n = out_cnt;
    return 0;
}

EXPORT void idba_gpu_free_edges(uint64_t *keys, uint32_t *counts) {
    free(keys);
    free(counts);
}

EXPORT void idba_gpu_shutdown(void) {
    if (g_gpu.ok) {
        if (g_gpu.d_reads) { g_gpu.cuMemFree(g_gpu.d_reads); g_gpu.d_reads = 0; }
        if (g_gpu.d_offsets) { g_gpu.cuMemFree(g_gpu.d_offsets); g_gpu.d_offsets = 0; }
        g_gpu.ok = 0;
    }
}
