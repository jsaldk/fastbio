#define _GNU_SOURCE
#include <dlfcn.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "abyss_fast_fatbin.h"

typedef int CUresult;
typedef int CUdevice;
typedef void *CUcontext;
typedef void *CUmodule;
typedef void *CUfunction;
typedef uint64_t CUdeviceptr;

#define CUDA_SUCCESS 0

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

static CUfunction k_extract = NULL;
static CUfunction k_hist = NULL;
static CUfunction k_scan = NULL;
static CUfunction k_scatter = NULL;
static CUfunction k_mark_runs = NULL;
static CUfunction k_block_sum = NULL;
static CUfunction k_compact = NULL;

static int load_sym(void **out, const char *name) {
    *out = dlsym(g_libcuda, name);
    return (*out != NULL) ? 0 : -1;
}

int abyss_gpu_init(void) {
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
    if (p_cuModuleLoadData(&g_mod, abyss_fast_fatbin) != CUDA_SUCCESS) return -6;

    if (p_cuModuleGetFunction(&k_extract, g_mod, "abyss_extract_kmers_kernel") != CUDA_SUCCESS ||
        p_cuModuleGetFunction(&k_hist, g_mod, "abyss_radix_hist_kernel") != CUDA_SUCCESS ||
        p_cuModuleGetFunction(&k_scan, g_mod, "abyss_radix_scan_kernel") != CUDA_SUCCESS ||
        p_cuModuleGetFunction(&k_scatter, g_mod, "abyss_radix_scatter_kernel") != CUDA_SUCCESS ||
        p_cuModuleGetFunction(&k_mark_runs, g_mod, "abyss_mark_runs_kernel") != CUDA_SUCCESS ||
        p_cuModuleGetFunction(&k_block_sum, g_mod, "abyss_block_sum_kernel") != CUDA_SUCCESS ||
        p_cuModuleGetFunction(&k_compact, g_mod, "abyss_compact_runs_kernel") != CUDA_SUCCESS) {
        return -7;
    }

    return 0;
}

void abyss_gpu_shutdown(void) {
    if (g_mod) {
        p_cuModuleUnload(g_mod);
        g_mod = NULL;
    }
    if (g_ctx) {
        p_cuCtxDestroy(g_ctx);
        g_ctx = NULL;
    }
    if (g_libcuda) {
        dlclose(g_libcuda);
        g_libcuda = NULL;
    }
}

void abyss_gpu_free_result(uint64_t *keys, uint32_t *cf, uint32_t *cr, uint8_t *edges) {
    free(keys);
    free(cf);
    free(cr);
    free(edges);
}

static int grow_host(
    uint64_t **hk, uint32_t **hcf, uint32_t **hcr, uint8_t **hed,
    size_t *cap, size_t need
) {
    if (need <= *cap) return 0;
    size_t ncap = (*cap == 0) ? 65536 : *cap;
    while (ncap < need) ncap *= 2;
    uint64_t *nk = (uint64_t *)realloc(*hk, ncap * sizeof(uint64_t));
    uint32_t *nf = (uint32_t *)realloc(*hcf, ncap * sizeof(uint32_t));
    uint32_t *nr = (uint32_t *)realloc(*hcr, ncap * sizeof(uint32_t));
    uint8_t  *ne = (uint8_t  *)realloc(*hed, ncap * sizeof(uint8_t));
    if (!nk || !nf || !nr || !ne) return -1;
    *hk = nk;
    *hcf = nf;
    *hcr = nr;
    *hed = ne;
    *cap = ncap;
    return 0;
}

int abyss_gpu_count_kmers(
    const uint8_t *read_data,
    size_t data_len,
    const size_t *offsets,
    size_t n_reads,
    size_t k,
    uint64_t **out_keys,
    uint32_t **out_cf,
    uint32_t **out_cr,
    uint8_t  **out_edges,
    size_t *out_n
) {
    *out_keys = NULL;
    *out_cf = NULL;
    *out_cr = NULL;
    *out_edges = NULL;
    *out_n = 0;

    if (!g_ctx) return -10;
    if (n_reads == 0 || data_len == 0) return 0;
    if (k < 13 || k > 31 || (k & 1) == 0) return -11;

    uint64_t mask = (1ULL << (2u * k)) - 1ULL;
    uint32_t shift_k = (uint32_t)(2u * (k - 1u));
    uint32_t k32 = (uint32_t)k;

    const size_t TILE_MAX_OCC = 4u * 1024u * 1024u;
    const uint32_t SORT_BLOCKS = 256u;

    uint64_t *res_keys = NULL;
    uint32_t *res_cf = NULL;
    uint32_t *res_cr = NULL;
    uint8_t  *res_ed = NULL;
    size_t res_len = 0, res_cap = 0;

    CUdeviceptr d_keys_a = 0, d_keys_b = 0;
    CUdeviceptr d_meta_a = 0, d_meta_b = 0;
    CUdeviceptr d_count = 0, d_hist = 0, d_is_head = 0, d_bsum = 0;
    CUdeviceptr d_ukeys = 0, d_ucf = 0, d_ucr = 0, d_ued = 0;

    if (p_cuMemAlloc(&d_keys_a, TILE_MAX_OCC * sizeof(uint64_t)) != CUDA_SUCCESS ||
        p_cuMemAlloc(&d_keys_b, TILE_MAX_OCC * sizeof(uint64_t)) != CUDA_SUCCESS ||
        p_cuMemAlloc(&d_meta_a, TILE_MAX_OCC * sizeof(uint32_t)) != CUDA_SUCCESS ||
        p_cuMemAlloc(&d_meta_b, TILE_MAX_OCC * sizeof(uint32_t)) != CUDA_SUCCESS ||
        p_cuMemAlloc(&d_count, sizeof(uint32_t)) != CUDA_SUCCESS ||
        p_cuMemAlloc(&d_hist, (size_t)256u * SORT_BLOCKS * sizeof(uint32_t)) != CUDA_SUCCESS ||
        p_cuMemAlloc(&d_is_head, TILE_MAX_OCC * sizeof(uint32_t)) != CUDA_SUCCESS ||
        p_cuMemAlloc(&d_bsum, SORT_BLOCKS * sizeof(uint32_t)) != CUDA_SUCCESS ||
        p_cuMemAlloc(&d_ukeys, TILE_MAX_OCC * sizeof(uint64_t)) != CUDA_SUCCESS ||
        p_cuMemAlloc(&d_ucf, TILE_MAX_OCC * sizeof(uint32_t)) != CUDA_SUCCESS ||
        p_cuMemAlloc(&d_ucr, TILE_MAX_OCC * sizeof(uint32_t)) != CUDA_SUCCESS ||
        p_cuMemAlloc(&d_ued, TILE_MAX_OCC * sizeof(uint8_t)) != CUDA_SUCCESS) {
        return -12;
    }

    uint64_t *tile_offsets = (uint64_t *)malloc((n_reads + 1) * sizeof(uint64_t));
    if (!tile_offsets) return -13;

    uint32_t h_bsum[SORT_BLOCKS];
    size_t r_start = 0;
    int rc = 0;
    uint32_t num_passes = (uint32_t)((2u * k + 7u) / 8u);

    while (r_start < n_reads) {
        size_t r_end = r_start;
        size_t occ_est = 0;
        size_t base_off = offsets[r_start];
        while (r_end < n_reads) {
            size_t rlen = offsets[r_end + 1] - offsets[r_end];
            size_t rocc = (rlen >= k) ? (rlen - k + 1) : 0;
            if (r_end > r_start && occ_est + rocc > TILE_MAX_OCC) break;
            occ_est += rocc;
            r_end++;
        }
        size_t tile_n_reads = r_end - r_start;
        size_t tile_bytes = offsets[r_end] - base_off;
        if (occ_est == 0 || tile_n_reads == 0) {
            r_start = r_end;
            continue;
        }

        for (size_t i = 0; i <= tile_n_reads; ++i) {
            tile_offsets[i] = (uint64_t)(offsets[r_start + i] - base_off);
        }

        CUdeviceptr d_data = 0, d_offs = 0;
        if (p_cuMemAlloc(&d_data, tile_bytes) != CUDA_SUCCESS ||
            p_cuMemAlloc(&d_offs, (tile_n_reads + 1) * sizeof(uint64_t)) != CUDA_SUCCESS) {
            rc = -14;
            break;
        }
        if (p_cuMemcpyHtoD(d_data, read_data + base_off, tile_bytes) != CUDA_SUCCESS ||
            p_cuMemcpyHtoD(d_offs, tile_offsets, (tile_n_reads + 1) * sizeof(uint64_t)) != CUDA_SUCCESS ||
            p_cuMemsetD32(d_count, 0u, 1) != CUDA_SUCCESS) {
            p_cuMemFree(d_data);
            p_cuMemFree(d_offs);
            rc = -15;
            break;
        }

        uint32_t tn32 = (uint32_t)tile_n_reads;
        uint32_t max_out = (uint32_t)TILE_MAX_OCC;
        void *ext_args[] = { &d_data, &d_offs, &tn32, &k32, &mask, &shift_k, &d_keys_a, &d_meta_a, &d_count, &max_out };
        uint32_t ext_blocks = (tn32 + 255u) / 256u;
        if (p_cuLaunchKernel(k_extract, ext_blocks, 1, 1, 256, 1, 1, 0, NULL, ext_args, NULL) != CUDA_SUCCESS) {
            p_cuMemFree(d_data);
            p_cuMemFree(d_offs);
            rc = -16;
            break;
        }
        p_cuCtxSynchronize();
        p_cuMemFree(d_data);
        p_cuMemFree(d_offs);

        uint32_t n_occ = 0;
        if (p_cuMemcpyDtoH(&n_occ, d_count, sizeof(uint32_t)) != CUDA_SUCCESS) {
            rc = -17;
            break;
        }
        if (n_occ > (uint32_t)TILE_MAX_OCC) {
            rc = -18;
            break;
        }
        if (n_occ == 0) {
            r_start = r_end;
            continue;
        }

        CUdeviceptr src_k = d_keys_a, dst_k = d_keys_b;
        CUdeviceptr src_m = d_meta_a, dst_m = d_meta_b;
        uint32_t total_bins = 256u * SORT_BLOCKS;
        uint32_t nb = SORT_BLOCKS;

        for (uint32_t pass = 0; pass < num_passes; ++pass) {
            uint32_t sh = pass * 8u;
            void *h_args[] = { &src_k, &n_occ, &sh, &d_hist, &nb };
            void *s_args[] = { &d_hist, &total_bins };
            void *sc_args[] = { &src_k, &src_m, &dst_k, &dst_m, &n_occ, &sh, &d_hist, &nb };
            if (p_cuLaunchKernel(k_hist, nb, 1, 1, 256, 1, 1, 0, NULL, h_args, NULL) != CUDA_SUCCESS ||
                p_cuLaunchKernel(k_scan, 1, 1, 1, 1, 1, 1, 0, NULL, s_args, NULL) != CUDA_SUCCESS ||
                p_cuLaunchKernel(k_scatter, nb, 1, 1, 256, 1, 1, 0, NULL, sc_args, NULL) != CUDA_SUCCESS) {
                rc = -19;
                break;
            }
            CUdeviceptr tk = src_k; src_k = dst_k; dst_k = tk;
            CUdeviceptr tm = src_m; src_m = dst_m; dst_m = tm;
        }
        if (rc != 0) break;

        uint32_t m_blocks = (n_occ + 255u) / 256u;
        void *mr_args[] = { &src_k, &n_occ, &d_is_head };
        void *bs_args[] = { &d_is_head, &n_occ, &d_bsum, &nb };
        if (p_cuLaunchKernel(k_mark_runs, m_blocks, 1, 1, 256, 1, 1, 0, NULL, mr_args, NULL) != CUDA_SUCCESS ||
            p_cuLaunchKernel(k_block_sum, nb, 1, 1, 32, 1, 1, 0, NULL, bs_args, NULL) != CUDA_SUCCESS) {
            rc = -20;
            break;
        }
        p_cuCtxSynchronize();

        if (p_cuMemcpyDtoH(h_bsum, d_bsum, nb * sizeof(uint32_t)) != CUDA_SUCCESS) {
            rc = -21;
            break;
        }
        uint32_t tile_unique = 0;
        for (uint32_t i = 0; i < nb; ++i) {
            uint32_t v = h_bsum[i];
            h_bsum[i] = tile_unique;
            tile_unique += v;
        }
        if (p_cuMemcpyHtoD(d_bsum, h_bsum, nb * sizeof(uint32_t)) != CUDA_SUCCESS) {
            rc = -22;
            break;
        }

        void *cp_args[] = { &src_k, &src_m, &d_is_head, &d_bsum, &n_occ, &nb, &d_ukeys, &d_ucf, &d_ucr, &d_ued };
        if (p_cuLaunchKernel(k_compact, nb, 1, 1, 32, 1, 1, 0, NULL, cp_args, NULL) != CUDA_SUCCESS) {
            rc = -23;
            break;
        }
        p_cuCtxSynchronize();

        if (grow_host(&res_keys, &res_cf, &res_cr, &res_ed, &res_cap, res_len + tile_unique) != 0) {
            rc = -24;
            break;
        }
        if (p_cuMemcpyDtoH(res_keys + res_len, d_ukeys, (size_t)tile_unique * sizeof(uint64_t)) != CUDA_SUCCESS ||
            p_cuMemcpyDtoH(res_cf + res_len, d_ucf, (size_t)tile_unique * sizeof(uint32_t)) != CUDA_SUCCESS ||
            p_cuMemcpyDtoH(res_cr + res_len, d_ucr, (size_t)tile_unique * sizeof(uint32_t)) != CUDA_SUCCESS ||
            p_cuMemcpyDtoH(res_ed + res_len, d_ued, (size_t)tile_unique * sizeof(uint8_t)) != CUDA_SUCCESS) {
            rc = -25;
            break;
        }
        res_len += tile_unique;
        r_start = r_end;
    }

    free(tile_offsets);
    p_cuMemFree(d_keys_a);
    p_cuMemFree(d_keys_b);
    p_cuMemFree(d_meta_a);
    p_cuMemFree(d_meta_b);
    p_cuMemFree(d_count);
    p_cuMemFree(d_hist);
    p_cuMemFree(d_is_head);
    p_cuMemFree(d_bsum);
    p_cuMemFree(d_ukeys);
    p_cuMemFree(d_ucf);
    p_cuMemFree(d_ucr);
    p_cuMemFree(d_ued);

    if (rc != 0) {
        abyss_gpu_free_result(res_keys, res_cf, res_cr, res_ed);
        return rc;
    }

    *out_keys = res_keys;
    *out_cf = res_cf;
    *out_cr = res_cr;
    *out_edges = res_ed;
    *out_n = res_len;
    return 0;
}
