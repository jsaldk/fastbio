/*
 * Pure C11 CUDA driver-API runtime plugin for snap-fast.
 * Uses dlopen("libcuda.so.1") and embedded fatbin via cuModuleLoadData.
 * Zero libstdc++, zero libcudart, zero libcuda DT_NEEDED.
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "snap_fatbin.h"

#ifndef SNAP_CU_FLAVOR
#define SNAP_CU_FLAVOR "cu"
#endif

typedef int CUresult;
typedef int CUdevice;
typedef void *CUcontext;
typedef void *CUmodule;
typedef void *CUfunction;
typedef void *CUstream;
typedef uint64_t CUdeviceptr;

typedef CUresult (*fn_cuInit)(unsigned int);
typedef CUresult (*fn_cuDeviceGet)(CUdevice *, int);
typedef CUresult (*fn_cuDeviceGetName)(char *, int, CUdevice);
typedef CUresult (*fn_cuCtxCreate)(CUcontext *, unsigned int, CUdevice);
typedef CUresult (*fn_cuCtxSetCurrent)(CUcontext);
typedef CUresult (*fn_cuCtxDestroy)(CUcontext);
typedef CUresult (*fn_cuModuleLoadData)(CUmodule *, const void *);
typedef CUresult (*fn_cuModuleGetFunction)(CUfunction *, CUmodule, const char *);
typedef CUresult (*fn_cuModuleUnload)(CUmodule);
typedef CUresult (*fn_cuMemAlloc)(CUdeviceptr *, size_t);
typedef CUresult (*fn_cuMemFree)(CUdeviceptr);
typedef CUresult (*fn_cuMemcpyHtoD)(CUdeviceptr, const void *, size_t);
typedef CUresult (*fn_cuMemcpyDtoH)(void *, CUdeviceptr, size_t);
typedef CUresult (*fn_cuLaunchKernel)(CUfunction,
                                      unsigned int, unsigned int, unsigned int,
                                      unsigned int, unsigned int, unsigned int,
                                      unsigned int, CUstream, void **, void **);
typedef CUresult (*fn_cuCtxSynchronize)(void);

static void *g_libcuda = NULL;
static fn_cuInit p_cuInit = NULL;
static fn_cuDeviceGet p_cuDeviceGet = NULL;
static fn_cuDeviceGetName p_cuDeviceGetName = NULL;
static fn_cuCtxCreate p_cuCtxCreate = NULL;
static fn_cuCtxSetCurrent p_cuCtxSetCurrent = NULL;
static fn_cuCtxDestroy p_cuCtxDestroy = NULL;
static fn_cuModuleLoadData p_cuModuleLoadData = NULL;
static fn_cuModuleGetFunction p_cuModuleGetFunction = NULL;
static fn_cuModuleUnload p_cuModuleUnload = NULL;
static fn_cuMemAlloc p_cuMemAlloc = NULL;
static fn_cuMemFree p_cuMemFree = NULL;
static fn_cuMemcpyHtoD p_cuMemcpyHtoD = NULL;
static fn_cuMemcpyDtoH p_cuMemcpyDtoH = NULL;
static fn_cuLaunchKernel p_cuLaunchKernel = NULL;
static fn_cuCtxSynchronize p_cuCtxSynchronize = NULL;

static CUcontext g_ctx = NULL;
static CUmodule g_mod = NULL;
static CUfunction g_fn_eval = NULL;
static CUdeviceptr d_genome = 0;
static uint64_t g_genome_len = 0;
static char g_info[256] = "uninitialized";

static int load_sym(void **dst, const char *name) {
    *dst = dlsym(g_libcuda, name);
    return (*dst != NULL);
}

__attribute__((visibility("default"))) int snap_cu_init(void) {
    if (g_ctx && g_fn_eval) return 0;
    g_libcuda = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!g_libcuda) return -1;

    if (!load_sym((void **)&p_cuInit, "cuInit") ||
        !load_sym((void **)&p_cuDeviceGet, "cuDeviceGet") ||
        !load_sym((void **)&p_cuDeviceGetName, "cuDeviceGetName") ||
        !load_sym((void **)&p_cuCtxCreate, "cuCtxCreate_v2") ||
        !load_sym((void **)&p_cuCtxSetCurrent, "cuCtxSetCurrent") ||
        !load_sym((void **)&p_cuCtxDestroy, "cuCtxDestroy_v2") ||
        !load_sym((void **)&p_cuModuleLoadData, "cuModuleLoadData") ||
        !load_sym((void **)&p_cuModuleGetFunction, "cuModuleGetFunction") ||
        !load_sym((void **)&p_cuModuleUnload, "cuModuleUnload") ||
        !load_sym((void **)&p_cuMemAlloc, "cuMemAlloc_v2") ||
        !load_sym((void **)&p_cuMemFree, "cuMemFree_v2") ||
        !load_sym((void **)&p_cuMemcpyHtoD, "cuMemcpyHtoD_v2") ||
        !load_sym((void **)&p_cuMemcpyDtoH, "cuMemcpyDtoH_v2") ||
        !load_sym((void **)&p_cuLaunchKernel, "cuLaunchKernel") ||
        !load_sym((void **)&p_cuCtxSynchronize, "cuCtxSynchronize")) {
        dlclose(g_libcuda);
        g_libcuda = NULL;
        return -2;
    }

    if (p_cuInit(0) != 0) return -3;
    CUdevice dev = 0;
    if (p_cuDeviceGet(&dev, 0) != 0) return -4;
    char devname[128] = "GPU";
    p_cuDeviceGetName(devname, sizeof(devname), dev);
    if (p_cuCtxCreate(&g_ctx, 0, dev) != 0) return -5;
    if (p_cuModuleLoadData(&g_mod, g_snap_fatbin) != 0) return -6;
    if (p_cuModuleGetFunction(&g_fn_eval, g_mod, "snap_eval_cands_kernel") != 0) return -7;
    snprintf(g_info, sizeof(g_info), "%s (%s)", devname, SNAP_CU_FLAVOR);
    return 0;
}

__attribute__((visibility("default"))) const char *snap_cu_info(void) { return g_info; }

__attribute__((visibility("default"))) int snap_cu_upload_index(const uint8_t *genome, uint64_t genome_len,
                         const uint64_t *slot_keys, const uint64_t *slot_vals,
                         uint64_t table_mask,
                         const uint64_t *overflow, uint64_t overflow_len,
                         uint32_t seed_size) {
    (void)slot_keys; (void)slot_vals; (void)table_mask;
    (void)overflow; (void)overflow_len; (void)seed_size;
    if (!g_ctx) return -1;
    p_cuCtxSetCurrent(g_ctx);
    if (d_genome) {
        p_cuMemFree(d_genome);
        d_genome = 0;
    }
    if (genome_len == 0) return -2;
    if (p_cuMemAlloc(&d_genome, (size_t)genome_len) != 0) return -3;
    if (p_cuMemcpyHtoD(d_genome, genome, (size_t)genome_len) != 0) return -4;
    g_genome_len = genome_len;
    return 0;
}

__attribute__((visibility("default"))) int snap_cu_eval_batch(const uint8_t *reads_fwd, const uint8_t *reads_rc,
                       const uint32_t *read_lens, const uint32_t *read_offs,
                       uint32_t n_reads,
                       const uint64_t *cand_pos, const uint8_t *cand_rc,
                       const uint32_t *cand_offs, const uint32_t *cand_counts,
                       uint32_t total_cands,
                       uint32_t max_dist,
                       uint32_t *out_dists, uint32_t *out_ends) {
    if (!g_ctx || !g_fn_eval || !d_genome) return -1;
    if (n_reads == 0 || total_cands == 0) return 0;
    p_cuCtxSetCurrent(g_ctx);

    uint32_t total_bases = 0;
    for (uint32_t i = 0; i < n_reads; i++) {
        uint32_t e = read_offs[i] + read_lens[i];
        if (e > total_bases) total_bases = e;
    }

    uint32_t *h_cand_ridx = (uint32_t *)malloc((size_t)total_cands * sizeof(uint32_t));
    if (!h_cand_ridx) return -2;
    for (uint32_t r = 0; r < n_reads; r++) {
        uint32_t off = cand_offs[r];
        uint32_t cnt = cand_counts[r];
        for (uint32_t k = 0; k < cnt; k++) {
            h_cand_ridx[off + k] = r;
        }
    }

    CUdeviceptr d_rf = 0, d_rr = 0, d_rl = 0, d_ro = 0;
    CUdeviceptr d_cp = 0, d_cr = 0, d_ci = 0, d_od = 0, d_oe = 0;
    int rc = -3;

    if (p_cuMemAlloc(&d_rf, total_bases) != 0) goto cleanup;
    if (p_cuMemAlloc(&d_rr, total_bases) != 0) goto cleanup;
    if (p_cuMemAlloc(&d_rl, n_reads * sizeof(uint32_t)) != 0) goto cleanup;
    if (p_cuMemAlloc(&d_ro, n_reads * sizeof(uint32_t)) != 0) goto cleanup;
    if (p_cuMemAlloc(&d_cp, total_cands * sizeof(uint64_t)) != 0) goto cleanup;
    if (p_cuMemAlloc(&d_cr, total_cands * sizeof(uint8_t)) != 0) goto cleanup;
    if (p_cuMemAlloc(&d_ci, total_cands * sizeof(uint32_t)) != 0) goto cleanup;
    if (p_cuMemAlloc(&d_od, total_cands * sizeof(uint32_t)) != 0) goto cleanup;
    if (p_cuMemAlloc(&d_oe, total_cands * sizeof(uint32_t)) != 0) goto cleanup;

    if (p_cuMemcpyHtoD(d_rf, reads_fwd, total_bases) != 0) goto cleanup;
    if (p_cuMemcpyHtoD(d_rr, reads_rc, total_bases) != 0) goto cleanup;
    if (p_cuMemcpyHtoD(d_rl, read_lens, n_reads * sizeof(uint32_t)) != 0) goto cleanup;
    if (p_cuMemcpyHtoD(d_ro, read_offs, n_reads * sizeof(uint32_t)) != 0) goto cleanup;
    if (p_cuMemcpyHtoD(d_cp, cand_pos, total_cands * sizeof(uint64_t)) != 0) goto cleanup;
    if (p_cuMemcpyHtoD(d_cr, cand_rc, total_cands * sizeof(uint8_t)) != 0) goto cleanup;
    if (p_cuMemcpyHtoD(d_ci, h_cand_ridx, total_cands * sizeof(uint32_t)) != 0) goto cleanup;

    unsigned int block = 128;
    unsigned int grid = (total_cands + block - 1) / block;
    void *args[] = {
        &d_genome, &g_genome_len,
        &d_rf, &d_rr, &d_rl, &d_ro,
        &d_cp, &d_cr, &d_ci,
        &total_cands, &max_dist,
        &d_od, &d_oe
    };
    if (p_cuLaunchKernel(g_fn_eval, grid, 1, 1, block, 1, 1, 0, NULL, args, NULL) != 0) {
        goto cleanup;
    }
    if (p_cuCtxSynchronize() != 0) goto cleanup;
    if (p_cuMemcpyDtoH(out_dists, d_od, total_cands * sizeof(uint32_t)) != 0) goto cleanup;
    if (p_cuMemcpyDtoH(out_ends, d_oe, total_cands * sizeof(uint32_t)) != 0) goto cleanup;
    rc = 0;

cleanup:
    if (d_rf) p_cuMemFree(d_rf);
    if (d_rr) p_cuMemFree(d_rr);
    if (d_rl) p_cuMemFree(d_rl);
    if (d_ro) p_cuMemFree(d_ro);
    if (d_cp) p_cuMemFree(d_cp);
    if (d_cr) p_cuMemFree(d_cr);
    if (d_ci) p_cuMemFree(d_ci);
    if (d_od) p_cuMemFree(d_od);
    if (d_oe) p_cuMemFree(d_oe);
    free(h_cand_ridx);
    return rc;
}

__attribute__((visibility("default"))) void snap_cu_free(void) {
    if (g_ctx) {
        p_cuCtxSetCurrent(g_ctx);
        if (d_genome) { p_cuMemFree(d_genome); d_genome = 0; }
        if (g_mod) { p_cuModuleUnload(g_mod); g_mod = NULL; }
        p_cuCtxDestroy(g_ctx);
        g_ctx = NULL;
    }
    g_fn_eval = NULL;
    if (g_libcuda) {
        dlclose(g_libcuda);
        g_libcuda = NULL;
    }
}
