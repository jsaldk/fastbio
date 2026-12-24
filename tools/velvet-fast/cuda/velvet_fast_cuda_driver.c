/*
 * Pure C11 CUDA Driver API host shim for velvet-fast.
 * Loads libcuda.so.1 dynamically via dlopen() so ldd reports ONLY libc.so.6.
 */
#define _GNU_SOURCE
#include "../include/velvet_fast_cuda.h"
#include "velvet_fast_fatbin.h"

#include <dlfcn.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define EXPORT __attribute__((visibility("default")))

#ifndef VF_CUDA_TOOLKIT_MAJOR
#define VF_CUDA_TOOLKIT_MAJOR 13
#endif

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
typedef CUresult (*fn_cuDeviceGetName)(char *, int, CUdevice);
typedef CUresult (*fn_cuDevicePrimaryCtxRetain)(CUcontext *, CUdevice);
typedef CUresult (*fn_cuCtxSetCurrent)(CUcontext);
typedef CUresult (*fn_cuModuleLoadData)(CUmodule *, const void *);
typedef CUresult (*fn_cuModuleGetFunction)(CUfunction *, CUmodule, const char *);
typedef CUresult (*fn_cuMemAlloc_v2)(CUdeviceptr *, size_t);
typedef CUresult (*fn_cuMemFree_v2)(CUdeviceptr);
typedef CUresult (*fn_cuMemcpyHtoD_v2)(CUdeviceptr, const void *, size_t);
typedef CUresult (*fn_cuMemcpyDtoH_v2)(void *, CUdeviceptr, size_t);
typedef CUresult (*fn_cuMemsetD8_v2)(CUdeviceptr, unsigned char, size_t);
typedef CUresult (*fn_cuMemGetInfo_v2)(size_t *, size_t *);
typedef CUresult (*fn_cuLaunchKernel)(
    CUfunction,
    unsigned int, unsigned int, unsigned int,
    unsigned int, unsigned int, unsigned int,
    unsigned int, CUstream, void **, void **
);
typedef CUresult (*fn_cuCtxSynchronize)(void);

typedef struct {
    int loaded;
    int init_ok;
    void *dl;
    CUdevice dev;
    CUcontext ctx;
    CUmodule mod;
    CUfunction k_init;
    CUfunction k_extract;
    CUfunction k_count;
    CUfunction k_compact;
    fn_cuInit cuInit;
    fn_cuDeviceGetCount cuDeviceGetCount;
    fn_cuDeviceGet cuDeviceGet;
    fn_cuDeviceGetName cuDeviceGetName;
    fn_cuDevicePrimaryCtxRetain cuDevicePrimaryCtxRetain;
    fn_cuCtxSetCurrent cuCtxSetCurrent;
    fn_cuModuleLoadData cuModuleLoadData;
    fn_cuModuleGetFunction cuModuleGetFunction;
    fn_cuMemAlloc_v2 cuMemAlloc;
    fn_cuMemFree_v2 cuMemFree;
    fn_cuMemcpyHtoD_v2 cuMemcpyHtoD;
    fn_cuMemcpyDtoH_v2 cuMemcpyDtoH;
    fn_cuMemsetD8_v2 cuMemsetD8;
    fn_cuMemGetInfo_v2 cuMemGetInfo;
    fn_cuLaunchKernel cuLaunchKernel;
    fn_cuCtxSynchronize cuCtxSynchronize;
} vf_cu_state_t;

static vf_cu_state_t g_cu;

/* Cached result between NULL size-query call and subsequent download call. */
static vf_gpu_kmer_rec_t *g_cached_recs = NULL;
static size_t g_cached_count = 0;

static void set_err(char *buf, size_t cap, const char *fmt, ...) {
    if (!buf || cap == 0) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, cap, fmt, ap);
    va_end(ap);
}

static int load_driver_symbols(char *err, size_t err_cap) {
    if (g_cu.loaded) return 0;
    void *dl = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!dl) {
        set_err(err, err_cap, "dlopen(libcuda.so.1) failed");
        return -1;
    }
#define LOAD_SYM(field, name) do { \
    g_cu.field = (fn_##name)dlsym(dl, #name); \
    if (!g_cu.field) { dlclose(dl); set_err(err, err_cap, "missing %s", #name); return -1; } \
} while (0)
    LOAD_SYM(cuInit, cuInit);
    LOAD_SYM(cuDeviceGetCount, cuDeviceGetCount);
    LOAD_SYM(cuDeviceGet, cuDeviceGet);
    LOAD_SYM(cuDeviceGetName, cuDeviceGetName);
    LOAD_SYM(cuDevicePrimaryCtxRetain, cuDevicePrimaryCtxRetain);
    LOAD_SYM(cuCtxSetCurrent, cuCtxSetCurrent);
    LOAD_SYM(cuModuleLoadData, cuModuleLoadData);
    LOAD_SYM(cuModuleGetFunction, cuModuleGetFunction);
    LOAD_SYM(cuMemAlloc, cuMemAlloc_v2);
    LOAD_SYM(cuMemFree, cuMemFree_v2);
    LOAD_SYM(cuMemcpyHtoD, cuMemcpyHtoD_v2);
    LOAD_SYM(cuMemcpyDtoH, cuMemcpyDtoH_v2);
    LOAD_SYM(cuMemsetD8, cuMemsetD8_v2);
    LOAD_SYM(cuMemGetInfo, cuMemGetInfo_v2);
    LOAD_SYM(cuLaunchKernel, cuLaunchKernel);
    LOAD_SYM(cuCtxSynchronize, cuCtxSynchronize);
#undef LOAD_SYM
    g_cu.dl = dl;
    g_cu.loaded = 1;
    return 0;
}

static int ensure_ctx_and_module(char *err, size_t err_cap) {
    if (g_cu.init_ok) {
        g_cu.cuCtxSetCurrent(g_cu.ctx);
        return 0;
    }
    if (load_driver_symbols(err, err_cap) != 0) return -1;
    CUresult r = g_cu.cuInit(0);
    if (r != CUDA_SUCCESS) { set_err(err, err_cap, "cuInit=%d", r); return -1; }
    int cnt = 0;
    r = g_cu.cuDeviceGetCount(&cnt);
    if (r != CUDA_SUCCESS || cnt < 1) { set_err(err, err_cap, "no CUDA devices (%d)", r); return -1; }
    r = g_cu.cuDeviceGet(&g_cu.dev, 0);
    if (r != CUDA_SUCCESS) { set_err(err, err_cap, "cuDeviceGet=%d", r); return -1; }
    r = g_cu.cuDevicePrimaryCtxRetain(&g_cu.ctx, g_cu.dev);
    if (r != CUDA_SUCCESS) { set_err(err, err_cap, "cuDevicePrimaryCtxRetain=%d", r); return -1; }
    r = g_cu.cuCtxSetCurrent(g_cu.ctx);
    if (r != CUDA_SUCCESS) { set_err(err, err_cap, "cuCtxSetCurrent=%d", r); return -1; }
    r = g_cu.cuModuleLoadData(&g_cu.mod, vf_cuda_fatbin);
    if (r != CUDA_SUCCESS) { set_err(err, err_cap, "cuModuleLoadData=%d", r); return -1; }
    if ((r = g_cu.cuModuleGetFunction(&g_cu.k_init, g_cu.mod, "vf_init_table_kernel")) != CUDA_SUCCESS ||
        (r = g_cu.cuModuleGetFunction(&g_cu.k_extract, g_cu.mod, "vf_extract_kmers_kernel")) != CUDA_SUCCESS ||
        (r = g_cu.cuModuleGetFunction(&g_cu.k_count, g_cu.mod, "vf_count_occupied_kernel")) != CUDA_SUCCESS ||
        (r = g_cu.cuModuleGetFunction(&g_cu.k_compact, g_cu.mod, "vf_compact_kernel")) != CUDA_SUCCESS) {
        set_err(err, err_cap, "cuModuleGetFunction=%d", r);
        return -1;
    }
    g_cu.init_ok = 1;
    return 0;
}

static int cmp_rec(const void *a, const void *b) {
    const vf_gpu_kmer_rec_t *ra = (const vf_gpu_kmer_rec_t *)a;
    const vf_gpu_kmer_rec_t *rb = (const vf_gpu_kmer_rec_t *)b;
    if (ra->key < rb->key) return -1;
    if (ra->key > rb->key) return 1;
    return 0;
}

static uint64_t next_pow2(uint64_t v) {
    uint64_t p = 1024ULL;
    while (p < v && p < (1ULL << 30)) p <<= 1;
    return p;
}

EXPORT int vf_cuda_toolkit_major(void) {
    return VF_CUDA_TOOLKIT_MAJOR;
}

EXPORT int vf_cuda_probe(int *out_device_count, char *out_name, size_t name_cap) {
    char err[128];
    if (load_driver_symbols(err, sizeof(err)) != 0) return 0;
    if (g_cu.cuInit(0) != CUDA_SUCCESS) return 0;
    int cnt = 0;
    if (g_cu.cuDeviceGetCount(&cnt) != CUDA_SUCCESS || cnt < 1) return 0;
    if (out_device_count) *out_device_count = cnt;
    if (out_name && name_cap > 0) {
        CUdevice dev;
        if (g_cu.cuDeviceGet(&dev, 0) == CUDA_SUCCESS) {
            g_cu.cuDeviceGetName(out_name, (int)name_cap, dev);
        } else {
            snprintf(out_name, name_cap, "CUDA device");
        }
    }
    return 1;
}

EXPORT int vf_cuda_extract_kmers(
    const uint8_t *codes,
    size_t codes_len,
    const uint64_t *offsets,
    size_t n_reads,
    uint32_t k,
    int strand_spec,
    vf_gpu_kmer_rec_t *out_recs,
    size_t out_cap,
    size_t *out_count,
    char *err_buf,
    size_t err_cap
) {
    if (!out_count) { set_err(err_buf, err_cap, "out_count is NULL"); return 1; }
    if (out_recs != NULL) {
        if (!g_cached_recs) {
            set_err(err_buf, err_cap, "internal error: download called without prior query");
            return 2;
        }
        size_t n = g_cached_count;
        if (n > out_cap) n = out_cap;
        if (n > 0) memcpy(out_recs, g_cached_recs, n * sizeof(vf_gpu_kmer_rec_t));
        *out_count = n;
        free(g_cached_recs);
        g_cached_recs = NULL;
        g_cached_count = 0;
        return 0;
    }

    if (g_cached_recs) { free(g_cached_recs); g_cached_recs = NULL; g_cached_count = 0; }
    if (n_reads == 0 || codes_len == 0) {
        *out_count = 0;
        return 0;
    }
    if (ensure_ctx_and_module(err_buf, err_cap) != 0) return 3;

    /* Choose hash table capacity safely within free VRAM (20 bytes/slot). */
    size_t free_mem = 0, total_mem = 0;
    g_cu.cuMemGetInfo(&free_mem, &total_mem);
    uint64_t est = (uint64_t)codes_len * 2ULL;
    if (est > (1ULL << 26)) est = (1ULL << 26); /* up to 64M slots (~1.28 GB) */
    uint64_t cap = next_pow2(est);
    while (cap > 1024ULL && (double)cap * 20.0 > (double)free_mem * 0.55) {
        cap >>= 1;
    }
    uint64_t ht_mask = cap - 1ULL;

    CUdeviceptr d_codes = 0, d_offsets = 0, d_keys = 0, d_counts = 0;
    CUdeviceptr d_elo = 0, d_ehi = 0, d_ovf = 0, d_occ = 0, d_idx = 0, d_out = 0;
    int rc = 0;

    if (g_cu.cuMemAlloc(&d_codes, codes_len) != CUDA_SUCCESS ||
        g_cu.cuMemAlloc(&d_offsets, (n_reads + 1) * sizeof(uint64_t)) != CUDA_SUCCESS ||
        g_cu.cuMemAlloc(&d_keys, cap * sizeof(uint64_t)) != CUDA_SUCCESS ||
        g_cu.cuMemAlloc(&d_counts, cap * sizeof(uint32_t)) != CUDA_SUCCESS ||
        g_cu.cuMemAlloc(&d_elo, cap * sizeof(uint32_t)) != CUDA_SUCCESS ||
        g_cu.cuMemAlloc(&d_ehi, cap * sizeof(uint32_t)) != CUDA_SUCCESS ||
        g_cu.cuMemAlloc(&d_ovf, sizeof(int)) != CUDA_SUCCESS ||
        g_cu.cuMemAlloc(&d_occ, sizeof(unsigned long long)) != CUDA_SUCCESS ||
        g_cu.cuMemAlloc(&d_idx, sizeof(unsigned long long)) != CUDA_SUCCESS) {
        set_err(err_buf, err_cap, "cuMemAlloc failed (cap=%llu)", (unsigned long long)cap);
        rc = 4;
        goto cleanup;
    }

    g_cu.cuMemcpyHtoD(d_codes, codes, codes_len);
    g_cu.cuMemcpyHtoD(d_offsets, offsets, (n_reads + 1) * sizeof(uint64_t));
    g_cu.cuMemsetD8(d_ovf, 0, sizeof(int));
    g_cu.cuMemsetD8(d_occ, 0, sizeof(unsigned long long));
    g_cu.cuMemsetD8(d_idx, 0, sizeof(unsigned long long));

    {
        unsigned int block = 256u;
        unsigned int grid_cap = (unsigned int)((cap + block - 1ULL) / block);
        void *init_args[] = { &d_keys, &d_counts, &d_elo, &d_ehi, &cap };
        if (g_cu.cuLaunchKernel(g_cu.k_init, grid_cap, 1, 1, block, 1, 1, 0, NULL, init_args, NULL) != CUDA_SUCCESS) {
            set_err(err_buf, err_cap, "launch vf_init_table_kernel failed");
            rc = 5; goto cleanup;
        }
        unsigned int grid_reads = (unsigned int)(((uint64_t)n_reads + block - 1ULL) / block);
        uint64_t nr64 = (uint64_t)n_reads;
        void *ext_args[] = { &d_codes, &d_offsets, &nr64, &k, &strand_spec, &d_keys, &d_counts, &d_elo, &d_ehi, &ht_mask, &d_ovf };
        if (g_cu.cuLaunchKernel(g_cu.k_extract, grid_reads, 1, 1, block, 1, 1, 0, NULL, ext_args, NULL) != CUDA_SUCCESS) {
            set_err(err_buf, err_cap, "launch vf_extract_kmers_kernel failed");
            rc = 6; goto cleanup;
        }
        g_cu.cuCtxSynchronize();

        int ovf = 0;
        g_cu.cuMemcpyDtoH(&ovf, d_ovf, sizeof(int));
        if (ovf != 0) {
            set_err(err_buf, err_cap, "GPU k-mer hash table overflow (cap=%llu)", (unsigned long long)cap);
            rc = 7; goto cleanup;
        }

        void *cnt_args[] = { &d_keys, &cap, &d_occ };
        if (g_cu.cuLaunchKernel(g_cu.k_count, grid_cap, 1, 1, block, 1, 1, 0, NULL, cnt_args, NULL) != CUDA_SUCCESS) {
            set_err(err_buf, err_cap, "launch vf_count_occupied_kernel failed");
            rc = 8; goto cleanup;
        }
        g_cu.cuCtxSynchronize();

        unsigned long long occ = 0;
        g_cu.cuMemcpyDtoH(&occ, d_occ, sizeof(unsigned long long));
        if (occ > 0) {
            if (g_cu.cuMemAlloc(&d_out, (size_t)occ * sizeof(vf_gpu_kmer_rec_t)) != CUDA_SUCCESS) {
                set_err(err_buf, err_cap, "cuMemAlloc d_out failed (%llu recs)", occ);
                rc = 9; goto cleanup;
            }
            uint64_t out_cap64 = (uint64_t)occ;
            void *cmp_args[] = { &d_keys, &d_counts, &d_elo, &d_ehi, &cap, &d_out, &d_idx, &out_cap64 };
            if (g_cu.cuLaunchKernel(g_cu.k_compact, grid_cap, 1, 1, block, 1, 1, 0, NULL, cmp_args, NULL) != CUDA_SUCCESS) {
                set_err(err_buf, err_cap, "launch vf_compact_kernel failed");
                rc = 10; goto cleanup;
            }
            g_cu.cuCtxSynchronize();

            g_cached_recs = (vf_gpu_kmer_rec_t *)malloc((size_t)occ * sizeof(vf_gpu_kmer_rec_t));
            if (!g_cached_recs) {
                set_err(err_buf, err_cap, "host malloc failed");
                rc = 11; goto cleanup;
            }
            g_cu.cuMemcpyDtoH(g_cached_recs, d_out, (size_t)occ * sizeof(vf_gpu_kmer_rec_t));
            qsort(g_cached_recs, (size_t)occ, sizeof(vf_gpu_kmer_rec_t), cmp_rec);
        }
        g_cached_count = (size_t)occ;
        *out_count = g_cached_count;
    }

cleanup:
    if (d_codes) g_cu.cuMemFree(d_codes);
    if (d_offsets) g_cu.cuMemFree(d_offsets);
    if (d_keys) g_cu.cuMemFree(d_keys);
    if (d_counts) g_cu.cuMemFree(d_counts);
    if (d_elo) g_cu.cuMemFree(d_elo);
    if (d_ehi) g_cu.cuMemFree(d_ehi);
    if (d_ovf) g_cu.cuMemFree(d_ovf);
    if (d_occ) g_cu.cuMemFree(d_occ);
    if (d_idx) g_cu.cuMemFree(d_idx);
    if (d_out) g_cu.cuMemFree(d_out);
    return rc;
}
