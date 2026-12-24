/*
 * Pure-C CUDA Driver API wrapper for gcta-fast.
 * Loads libcuda.so.1 dynamically via dlopen; links ONLY against libc.so.6.
 * Zero libstdc++, zero libcudart dependencies.
 *
 * Expects gcta_cuda_fatbin.h (generated at build time by nvcc -fatbin + bin2c/python)
 * defining:
 *   static const unsigned char gcta_cuda_fatbin[];
 *   static const unsigned int  gcta_cuda_fatbin_len;
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "gcta_cuda_fatbin.h"

/* Minimal CUDA Driver API types and constants */
typedef int CUresult;
typedef int CUdevice;
typedef struct CUctx_st *CUcontext;
typedef struct CUmod_st *CUmodule;
typedef struct CUfunc_st *CUfunction;
typedef struct CUstream_st *CUstream;
typedef unsigned long long CUdeviceptr;

#define CUDA_SUCCESS 0

typedef CUresult (*pfn_cuInit)(unsigned int);
typedef CUresult (*pfn_cuDeviceGet)(CUdevice *, int);
typedef CUresult (*pfn_cuDeviceGetName)(char *, int, CUdevice);
typedef CUresult (*pfn_cuCtxCreate)(CUcontext *, unsigned int, CUdevice);
typedef CUresult (*pfn_cuCtxDestroy)(CUcontext);
typedef CUresult (*pfn_cuCtxSetCurrent)(CUcontext);
typedef CUresult (*pfn_cuModuleLoadData)(CUmodule *, const void *);
typedef CUresult (*pfn_cuModuleUnload)(CUmodule);
typedef CUresult (*pfn_cuModuleGetFunction)(CUfunction *, CUmodule, const char *);
typedef CUresult (*pfn_cuMemAlloc)(CUdeviceptr *, size_t);
typedef CUresult (*pfn_cuMemFree)(CUdeviceptr);
typedef CUresult (*pfn_cuMemsetD8)(CUdeviceptr, unsigned char, size_t);
typedef CUresult (*pfn_cuMemcpyHtoD)(CUdeviceptr, const void *, size_t);
typedef CUresult (*pfn_cuMemcpyDtoH)(void *, CUdeviceptr, size_t);
typedef CUresult (*pfn_cuLaunchKernel)(
    CUfunction,
    unsigned int, unsigned int, unsigned int,
    unsigned int, unsigned int, unsigned int,
    unsigned int, CUstream, void **, void **
);
typedef CUresult (*pfn_cuCtxSynchronize)(void);

static struct {
    void *lib;
    int initialized;
    CUdevice dev;
    CUcontext ctx;
    CUmodule mod;
    CUfunction fn_syrk;
    char dev_name[256];

    pfn_cuInit cuInit;
    pfn_cuDeviceGet cuDeviceGet;
    pfn_cuDeviceGetName cuDeviceGetName;
    pfn_cuCtxCreate cuCtxCreate;
    pfn_cuCtxDestroy cuCtxDestroy;
    pfn_cuCtxSetCurrent cuCtxSetCurrent;
    pfn_cuModuleLoadData cuModuleLoadData;
    pfn_cuModuleUnload cuModuleUnload;
    pfn_cuModuleGetFunction cuModuleGetFunction;
    pfn_cuMemAlloc cuMemAlloc;
    pfn_cuMemFree cuMemFree;
    pfn_cuMemsetD8 cuMemsetD8;
    pfn_cuMemcpyHtoD cuMemcpyHtoD;
    pfn_cuMemcpyDtoH cuMemcpyDtoH;
    pfn_cuLaunchKernel cuLaunchKernel;
    pfn_cuCtxSynchronize cuCtxSynchronize;

    /* Streaming accumulator buffers on GPU */
    CUdeviceptr d_c;
    size_t d_c_n;
    CUdeviceptr d_w;
    size_t d_w_bytes;
} g_cu;

#define LOAD_SYM(name, fallback) do { \
    g_cu.name = (pfn_##name)dlsym(g_cu.lib, #name); \
    if (!g_cu.name && (fallback)) g_cu.name = (pfn_##name)dlsym(g_cu.lib, (fallback)); \
    if (!g_cu.name) { dlclose(g_cu.lib); memset(&g_cu, 0, sizeof(g_cu)); return -2; } \
} while (0)

int gcta_cuda_init(void) {
    if (g_cu.initialized) {
        return 0;
    }
    memset(&g_cu, 0, sizeof(g_cu));
    g_cu.lib = dlopen("libcuda.so.1", RTLD_NOW | RTLD_GLOBAL);
    if (!g_cu.lib) {
        return -1;
    }

    LOAD_SYM(cuInit, NULL);
    LOAD_SYM(cuDeviceGet, NULL);
    LOAD_SYM(cuDeviceGetName, NULL);
    LOAD_SYM(cuCtxCreate, "cuCtxCreate_v2");
    LOAD_SYM(cuCtxDestroy, "cuCtxDestroy_v2");
    LOAD_SYM(cuCtxSetCurrent, NULL);
    LOAD_SYM(cuModuleLoadData, NULL);
    LOAD_SYM(cuModuleUnload, NULL);
    LOAD_SYM(cuModuleGetFunction, NULL);
    LOAD_SYM(cuMemAlloc, "cuMemAlloc_v2");
    LOAD_SYM(cuMemFree, "cuMemFree_v2");
    LOAD_SYM(cuMemsetD8, "cuMemsetD8_v2");
    LOAD_SYM(cuMemcpyHtoD, "cuMemcpyHtoD_v2");
    LOAD_SYM(cuMemcpyDtoH, "cuMemcpyDtoH_v2");
    LOAD_SYM(cuLaunchKernel, NULL);
    LOAD_SYM(cuCtxSynchronize, NULL);

    if (g_cu.cuInit(0) != CUDA_SUCCESS) return -3;
    if (g_cu.cuDeviceGet(&g_cu.dev, 0) != CUDA_SUCCESS) return -4;
    if (g_cu.cuDeviceGetName(g_cu.dev_name, (int)sizeof(g_cu.dev_name), g_cu.dev) != CUDA_SUCCESS) {
        strncpy(g_cu.dev_name, "CUDA GPU", sizeof(g_cu.dev_name) - 1);
    }
    if (g_cu.cuCtxCreate(&g_cu.ctx, 0, g_cu.dev) != CUDA_SUCCESS) return -5;
    if (g_cu.cuModuleLoadData(&g_cu.mod, gcta_cuda_fatbin) != CUDA_SUCCESS) return -6;
    if (g_cu.cuModuleGetFunction(&g_cu.fn_syrk, g_cu.mod, "gcta_syrk_accum_f64_8lane") != CUDA_SUCCESS) {
        return -7;
    }
    g_cu.initialized = 1;
    return 0;
}

void gcta_cuda_syrk_free(void) {
    if (!g_cu.initialized) return;
    g_cu.cuCtxSetCurrent(g_cu.ctx);
    if (g_cu.d_w) {
        g_cu.cuMemFree(g_cu.d_w);
        g_cu.d_w = 0;
        g_cu.d_w_bytes = 0;
    }
    if (g_cu.d_c) {
        g_cu.cuMemFree(g_cu.d_c);
        g_cu.d_c = 0;
        g_cu.d_c_n = 0;
    }
}

void gcta_cuda_shutdown(void) {
    if (!g_cu.initialized) return;
    gcta_cuda_syrk_free();
    if (g_cu.mod) g_cu.cuModuleUnload(g_cu.mod);
    if (g_cu.ctx) g_cu.cuCtxDestroy(g_cu.ctx);
    if (g_cu.lib) dlclose(g_cu.lib);
    memset(&g_cu, 0, sizeof(g_cu));
}

int gcta_cuda_device_name(char *buf, int len) {
    if (!g_cu.initialized || !buf || len <= 0) return -1;
    strncpy(buf, g_cu.dev_name, (size_t)len - 1);
    buf[len - 1] = '\0';
    return 0;
}

int gcta_cuda_syrk_init_acc(size_t n) {
    if (!g_cu.initialized) return -1;
    g_cu.cuCtxSetCurrent(g_cu.ctx);
    if (g_cu.d_c && g_cu.d_c_n != n) {
        g_cu.cuMemFree(g_cu.d_c);
        g_cu.d_c = 0;
        g_cu.d_c_n = 0;
    }
    size_t c_bytes = n * n * sizeof(double);
    if (!g_cu.d_c) {
        if (g_cu.cuMemAlloc(&g_cu.d_c, c_bytes) != CUDA_SUCCESS) return -2;
        g_cu.d_c_n = n;
    }
    if (g_cu.cuMemsetD8(g_cu.d_c, 0, c_bytes) != CUDA_SUCCESS) return -3;
    return 0;
}

int gcta_cuda_syrk_push_chunk(const double *w_host, size_t n, size_t k_padded) {
    if (!g_cu.initialized || !g_cu.d_c || g_cu.d_c_n != n) return -1;
    g_cu.cuCtxSetCurrent(g_cu.ctx);

    size_t w_bytes = n * k_padded * sizeof(double);
    if (w_bytes > g_cu.d_w_bytes) {
        if (g_cu.d_w) {
            g_cu.cuMemFree(g_cu.d_w);
            g_cu.d_w = 0;
            g_cu.d_w_bytes = 0;
        }
        if (g_cu.cuMemAlloc(&g_cu.d_w, w_bytes) != CUDA_SUCCESS) return -2;
        g_cu.d_w_bytes = w_bytes;
    }

    if (g_cu.cuMemcpyHtoD(g_cu.d_w, w_host, w_bytes) != CUDA_SUCCESS) return -3;

    unsigned long long nu = (unsigned long long)n;
    unsigned long long ku = (unsigned long long)k_padded;
    void *args[4] = { &g_cu.d_w, &nu, &ku, &g_cu.d_c };

    unsigned int grid = (unsigned int)((n + 15) / 16);
    CUresult rc = g_cu.cuLaunchKernel(
        g_cu.fn_syrk,
        grid, grid, 1,
        16, 16, 1,
        0, NULL, args, NULL
    );
    if (rc != CUDA_SUCCESS) return -4;
    return 0;
}

int gcta_cuda_syrk_finalize(double *c_host, size_t n) {
    if (!g_cu.initialized || !g_cu.d_c || g_cu.d_c_n != n) return -1;
    g_cu.cuCtxSetCurrent(g_cu.ctx);
    if (g_cu.cuCtxSynchronize() != CUDA_SUCCESS) return -2;
    size_t c_bytes = n * n * sizeof(double);
    if (g_cu.cuMemcpyDtoH(c_host, g_cu.d_c, c_bytes) != CUDA_SUCCESS) return -3;
    return 0;
}

int gcta_cuda_syrk_accum_f64(const double *w_host, size_t n, size_t k_padded, double *c_host) {
    if (!g_cu.initialized) return -1;
    g_cu.cuCtxSetCurrent(g_cu.ctx);

    size_t w_bytes = n * k_padded * sizeof(double);
    size_t c_bytes = n * n * sizeof(double);
    CUdeviceptr d_w = 0, d_c = 0;

    if (g_cu.cuMemAlloc(&d_w, w_bytes) != CUDA_SUCCESS) return -2;
    if (g_cu.cuMemAlloc(&d_c, c_bytes) != CUDA_SUCCESS) { g_cu.cuMemFree(d_w); return -3; }
    if (g_cu.cuMemcpyHtoD(d_w, w_host, w_bytes) != CUDA_SUCCESS) { g_cu.cuMemFree(d_c); g_cu.cuMemFree(d_w); return -4; }
    if (g_cu.cuMemcpyHtoD(d_c, c_host, c_bytes) != CUDA_SUCCESS) { g_cu.cuMemFree(d_c); g_cu.cuMemFree(d_w); return -5; }

    unsigned long long nu = (unsigned long long)n;
    unsigned long long ku = (unsigned long long)k_padded;
    void *args[4] = { &d_w, &nu, &ku, &d_c };
    unsigned int grid = (unsigned int)((n + 15) / 16);
    CUresult rc = g_cu.cuLaunchKernel(
        g_cu.fn_syrk,
        grid, grid, 1,
        16, 16, 1,
        0, NULL, args, NULL
    );
    if (rc != CUDA_SUCCESS) { g_cu.cuMemFree(d_c); g_cu.cuMemFree(d_w); return -6; }
    if (g_cu.cuCtxSynchronize() != CUDA_SUCCESS) { g_cu.cuMemFree(d_c); g_cu.cuMemFree(d_w); return -7; }
    if (g_cu.cuMemcpyDtoH(c_host, d_c, c_bytes) != CUDA_SUCCESS) { g_cu.cuMemFree(d_c); g_cu.cuMemFree(d_w); return -8; }

    g_cu.cuMemFree(d_c);
    g_cu.cuMemFree(d_w);
    return 0;
}
