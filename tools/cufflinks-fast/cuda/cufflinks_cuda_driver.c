/* Pure CUDA Driver API host shim for cufflinks-fast.
 * Dynamically loads libcuda.so.1 via dlopen; links ONLY libc.so.6 (zero libcudart/libstdc++).
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "../include/cufflinks_fast_cuda.h"

#define CL_EXPORT __attribute__((visibility("default")))

#ifndef CUFFLINKS_CUDA_FLAVOR
#define CUFFLINKS_CUDA_FLAVOR "cu13"
#endif

__asm__(
    ".section .nv_fatbin,\"a\",@progbits\n"
    ".balign 16\n"
    ".globl cufflinks_embedded_fatbin\n"
    ".hidden cufflinks_embedded_fatbin\n"
    "cufflinks_embedded_fatbin:\n"
    ".incbin \"" CUFFLINKS_FATBIN_FILE "\"\n"
    ".previous\n"
);
extern const unsigned char cufflinks_embedded_fatbin[];

typedef int CUresult;
typedef int CUdevice;
typedef void *CUcontext;
typedef void *CUmodule;
typedef void *CUfunction;
typedef void *CUstream;
typedef uint64_t CUdeviceptr;

#define CUDA_SUCCESS 0
#define CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR 75
#define CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR 76

typedef CUresult (*fn_cuInit)(unsigned int);
typedef CUresult (*fn_cuDeviceGetCount)(int *);
typedef CUresult (*fn_cuDeviceGet)(CUdevice *, int);
typedef CUresult (*fn_cuDeviceGetName)(char *, int, CUdevice);
typedef CUresult (*fn_cuDeviceGetAttribute)(int *, int, CUdevice);
typedef CUresult (*fn_cuDeviceTotalMem)(size_t *, CUdevice);
typedef CUresult (*fn_cuDevicePrimaryCtxRetain)(CUcontext *, CUdevice);
typedef CUresult (*fn_cuDevicePrimaryCtxRelease)(CUdevice);
typedef CUresult (*fn_cuCtxPushCurrent)(CUcontext);
typedef CUresult (*fn_cuCtxPopCurrent)(CUcontext *);
typedef CUresult (*fn_cuCtxSynchronize)(void);
typedef CUresult (*fn_cuModuleLoadData)(CUmodule *, const void *);
typedef CUresult (*fn_cuModuleUnload)(CUmodule);
typedef CUresult (*fn_cuModuleGetFunction)(CUfunction *, CUmodule, const char *);
typedef CUresult (*fn_cuMemAlloc)(CUdeviceptr *, size_t);
typedef CUresult (*fn_cuMemFree)(CUdeviceptr);
typedef CUresult (*fn_cuMemcpyHtoD)(CUdeviceptr, const void *, size_t);
typedef CUresult (*fn_cuMemcpyDtoH)(void *, CUdeviceptr, size_t);
typedef CUresult (*fn_cuLaunchKernel)(
    CUfunction,
    unsigned int, unsigned int, unsigned int,
    unsigned int, unsigned int, unsigned int,
    unsigned int, CUstream, void **, void **
);

typedef struct CudaState {
    void *lib;
    int initialized;
    CUdevice dev;
    CUcontext ctx;
    CUmodule mod;
    CUfunction fn_em_batch;

    fn_cuInit cuInit;
    fn_cuDeviceGetCount cuDeviceGetCount;
    fn_cuDeviceGet cuDeviceGet;
    fn_cuDeviceGetName cuDeviceGetName;
    fn_cuDeviceGetAttribute cuDeviceGetAttribute;
    fn_cuDeviceTotalMem cuDeviceTotalMem;
    fn_cuDevicePrimaryCtxRetain cuDevicePrimaryCtxRetain;
    fn_cuDevicePrimaryCtxRelease cuDevicePrimaryCtxRelease;
    fn_cuCtxPushCurrent cuCtxPushCurrent;
    fn_cuCtxPopCurrent cuCtxPopCurrent;
    fn_cuCtxSynchronize cuCtxSynchronize;
    fn_cuModuleLoadData cuModuleLoadData;
    fn_cuModuleUnload cuModuleUnload;
    fn_cuModuleGetFunction cuModuleGetFunction;
    fn_cuMemAlloc cuMemAlloc;
    fn_cuMemFree cuMemFree;
    fn_cuMemcpyHtoD cuMemcpyHtoD;
    fn_cuMemcpyDtoH cuMemcpyDtoH;
    fn_cuLaunchKernel cuLaunchKernel;
} CudaState;

static CudaState g_state;

#define LOAD_SYM(field, name) \
    do { \
        g_state.field = (fn_##field)dlsym(g_state.lib, name); \
        if (!g_state.field) return -2; \
    } while (0)

CL_EXPORT int32_t cufflinks_cuda_init(int32_t device_index, CufflinksCudaInfo *out_info) {
    if (g_state.initialized) {
        if (out_info) {
            memset(out_info, 0, sizeof(*out_info));
            strncpy(out_info->flavor, CUFFLINKS_CUDA_FLAVOR, sizeof(out_info->flavor) - 1);
            out_info->device_index = g_state.dev;
            g_state.cuDeviceGetName(out_info->device_name, (int)sizeof(out_info->device_name), g_state.dev);
            g_state.cuDeviceGetAttribute(&out_info->cc_major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, g_state.dev);
            g_state.cuDeviceGetAttribute(&out_info->cc_minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, g_state.dev);
            size_t mem = 0;
            g_state.cuDeviceTotalMem(&mem, g_state.dev);
            out_info->total_mem_bytes = (uint64_t)mem;
        }
        return 0;
    }

    memset(&g_state, 0, sizeof(g_state));
    g_state.lib = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!g_state.lib) return -1;

    LOAD_SYM(cuInit, "cuInit");
    LOAD_SYM(cuDeviceGetCount, "cuDeviceGetCount");
    LOAD_SYM(cuDeviceGet, "cuDeviceGet");
    LOAD_SYM(cuDeviceGetName, "cuDeviceGetName");
    LOAD_SYM(cuDeviceGetAttribute, "cuDeviceGetAttribute");
    g_state.cuDeviceTotalMem = (fn_cuDeviceTotalMem)dlsym(g_state.lib, "cuDeviceTotalMem_v2");
    if (!g_state.cuDeviceTotalMem) LOAD_SYM(cuDeviceTotalMem, "cuDeviceTotalMem");
    LOAD_SYM(cuDevicePrimaryCtxRetain, "cuDevicePrimaryCtxRetain");
    LOAD_SYM(cuDevicePrimaryCtxRelease, "cuDevicePrimaryCtxRelease");
    LOAD_SYM(cuCtxPushCurrent, "cuCtxPushCurrent_v2");
    LOAD_SYM(cuCtxPopCurrent, "cuCtxPopCurrent_v2");
    LOAD_SYM(cuCtxSynchronize, "cuCtxSynchronize");
    LOAD_SYM(cuModuleLoadData, "cuModuleLoadData");
    LOAD_SYM(cuModuleUnload, "cuModuleUnload");
    LOAD_SYM(cuModuleGetFunction, "cuModuleGetFunction");
    g_state.cuMemAlloc = (fn_cuMemAlloc)dlsym(g_state.lib, "cuMemAlloc_v2");
    if (!g_state.cuMemAlloc) LOAD_SYM(cuMemAlloc, "cuMemAlloc");
    g_state.cuMemFree = (fn_cuMemFree)dlsym(g_state.lib, "cuMemFree_v2");
    if (!g_state.cuMemFree) LOAD_SYM(cuMemFree, "cuMemFree");
    g_state.cuMemcpyHtoD = (fn_cuMemcpyHtoD)dlsym(g_state.lib, "cuMemcpyHtoD_v2");
    if (!g_state.cuMemcpyHtoD) LOAD_SYM(cuMemcpyHtoD, "cuMemcpyHtoD");
    g_state.cuMemcpyDtoH = (fn_cuMemcpyDtoH)dlsym(g_state.lib, "cuMemcpyDtoH_v2");
    if (!g_state.cuMemcpyDtoH) LOAD_SYM(cuMemcpyDtoH, "cuMemcpyDtoH");
    LOAD_SYM(cuLaunchKernel, "cuLaunchKernel");

    if (g_state.cuInit(0) != CUDA_SUCCESS) return -3;

    int count = 0;
    if (g_state.cuDeviceGetCount(&count) != CUDA_SUCCESS || count <= 0) return -4;
    if (device_index < 0 || device_index >= count) device_index = 0;

    if (g_state.cuDeviceGet(&g_state.dev, device_index) != CUDA_SUCCESS) return -5;
    if (g_state.cuDevicePrimaryCtxRetain(&g_state.ctx, g_state.dev) != CUDA_SUCCESS) return -6;
    if (g_state.cuCtxPushCurrent(g_state.ctx) != CUDA_SUCCESS) return -7;

    CUresult mr = g_state.cuModuleLoadData(&g_state.mod, cufflinks_embedded_fatbin);
    if (mr != CUDA_SUCCESS) {
        CUcontext prev = NULL;
        g_state.cuCtxPopCurrent(&prev);
        g_state.cuDevicePrimaryCtxRelease(g_state.dev);
        return -8;
    }

    if (g_state.cuModuleGetFunction(&g_state.fn_em_batch, g_state.mod, "cufflinks_em_batch_kernel") != CUDA_SUCCESS) {
        g_state.cuModuleUnload(g_state.mod);
        CUcontext prev = NULL;
        g_state.cuCtxPopCurrent(&prev);
        g_state.cuDevicePrimaryCtxRelease(g_state.dev);
        return -9;
    }

    CUcontext prev = NULL;
    g_state.cuCtxPopCurrent(&prev);
    g_state.initialized = 1;

    if (out_info) {
        memset(out_info, 0, sizeof(*out_info));
        strncpy(out_info->flavor, CUFFLINKS_CUDA_FLAVOR, sizeof(out_info->flavor) - 1);
        out_info->device_index = g_state.dev;
        g_state.cuDeviceGetName(out_info->device_name, (int)sizeof(out_info->device_name), g_state.dev);
        g_state.cuDeviceGetAttribute(&out_info->cc_major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, g_state.dev);
        g_state.cuDeviceGetAttribute(&out_info->cc_minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, g_state.dev);
        size_t mem = 0;
        g_state.cuDeviceTotalMem(&mem, g_state.dev);
        out_info->total_mem_bytes = (uint64_t)mem;
    }
    return 0;
}

CL_EXPORT int32_t cufflinks_cuda_em_batch(
    uint32_t n_loci,
    uint32_t total_tx,
    uint32_t total_ec,
    uint32_t total_nnz,
    const uint32_t *locus_tx_off,
    const uint32_t *locus_ec_off,
    const double *eff_len,
    const double *ec_counts,
    const uint32_t *ec_offsets,
    const uint32_t *ec_tx_idx,
    uint32_t max_iter,
    double tol,
    double *out_alpha,
    double *out_counts,
    int32_t *out_iters
) {
    if (!g_state.initialized) return -1;
    if (n_loci == 0 || total_tx == 0) return 0;

    CUcontext prev = NULL;
    if (g_state.cuCtxPushCurrent(g_state.ctx) != CUDA_SUCCESS) return -2;

    CUdeviceptr d_ltx = 0, d_lec = 0, d_elen = 0, d_ecc = 0, d_eco = 0, d_ect = 0;
    CUdeviceptr d_alpha = 0, d_counts = 0, d_iters = 0;
    int32_t rc = 0;

    size_t sz_ltx = (size_t)(n_loci + 1) * sizeof(uint32_t);
    size_t sz_lec = (size_t)(n_loci + 1) * sizeof(uint32_t);
    size_t sz_elen = (size_t)total_tx * sizeof(double);
    size_t sz_ecc = (size_t)(total_ec > 0 ? total_ec : 1) * sizeof(double);
    size_t sz_eco = (size_t)(total_ec + 1) * sizeof(uint32_t);
    size_t sz_ect = (size_t)(total_nnz > 0 ? total_nnz : 1) * sizeof(uint32_t);
    size_t sz_iters = (size_t)n_loci * sizeof(int32_t);

    if (g_state.cuMemAlloc(&d_ltx, sz_ltx) != CUDA_SUCCESS ||
        g_state.cuMemAlloc(&d_lec, sz_lec) != CUDA_SUCCESS ||
        g_state.cuMemAlloc(&d_elen, sz_elen) != CUDA_SUCCESS ||
        g_state.cuMemAlloc(&d_ecc, sz_ecc) != CUDA_SUCCESS ||
        g_state.cuMemAlloc(&d_eco, sz_eco) != CUDA_SUCCESS ||
        g_state.cuMemAlloc(&d_ect, sz_ect) != CUDA_SUCCESS ||
        g_state.cuMemAlloc(&d_alpha, sz_elen) != CUDA_SUCCESS ||
        g_state.cuMemAlloc(&d_counts, sz_elen) != CUDA_SUCCESS ||
        g_state.cuMemAlloc(&d_iters, sz_iters) != CUDA_SUCCESS) {
        rc = -3;
        goto cleanup;
    }

    if (g_state.cuMemcpyHtoD(d_ltx, locus_tx_off, sz_ltx) != CUDA_SUCCESS ||
        g_state.cuMemcpyHtoD(d_lec, locus_ec_off, sz_lec) != CUDA_SUCCESS ||
        g_state.cuMemcpyHtoD(d_elen, eff_len, sz_elen) != CUDA_SUCCESS ||
        (total_ec > 0 && g_state.cuMemcpyHtoD(d_ecc, ec_counts, (size_t)total_ec * sizeof(double)) != CUDA_SUCCESS) ||
        g_state.cuMemcpyHtoD(d_eco, ec_offsets, sz_eco) != CUDA_SUCCESS ||
        (total_nnz > 0 && g_state.cuMemcpyHtoD(d_ect, ec_tx_idx, (size_t)total_nnz * sizeof(uint32_t)) != CUDA_SUCCESS)) {
        rc = -4;
        goto cleanup;
    }

    {
        uint32_t chunk = 65535u;
        for (uint32_t off = 0; off < n_loci; off += chunk) {
            uint32_t grid_x = n_loci - off;
            if (grid_x > chunk) grid_x = chunk;
            void *args[] = {
                &n_loci,
                &off,
                &d_ltx,
                &d_lec,
                &d_elen,
                &d_ecc,
                &d_eco,
                &d_ect,
                &max_iter,
                &tol,
                &d_alpha,
                &d_counts,
                &d_iters
            };
            if (g_state.cuLaunchKernel(
                    g_state.fn_em_batch,
                    grid_x, 1, 1,
                    32, 1, 1,
                    0, NULL, args, NULL) != CUDA_SUCCESS) {
                rc = -5;
                goto cleanup;
            }
        }
        if (g_state.cuCtxSynchronize() != CUDA_SUCCESS) {
            rc = -6;
            goto cleanup;
        }
    }

    if (g_state.cuMemcpyDtoH(out_alpha, d_alpha, sz_elen) != CUDA_SUCCESS ||
        g_state.cuMemcpyDtoH(out_counts, d_counts, sz_elen) != CUDA_SUCCESS ||
        g_state.cuMemcpyDtoH(out_iters, d_iters, sz_iters) != CUDA_SUCCESS) {
        rc = -7;
        goto cleanup;
    }

cleanup:
    if (d_ltx) g_state.cuMemFree(d_ltx);
    if (d_lec) g_state.cuMemFree(d_lec);
    if (d_elen) g_state.cuMemFree(d_elen);
    if (d_ecc) g_state.cuMemFree(d_ecc);
    if (d_eco) g_state.cuMemFree(d_eco);
    if (d_ect) g_state.cuMemFree(d_ect);
    if (d_alpha) g_state.cuMemFree(d_alpha);
    if (d_counts) g_state.cuMemFree(d_counts);
    if (d_iters) g_state.cuMemFree(d_iters);
    g_state.cuCtxPopCurrent(&prev);
    return rc;
}

CL_EXPORT void cufflinks_cuda_shutdown(void) {
    if (!g_state.initialized) return;
    CUcontext prev = NULL;
    if (g_state.cuCtxPushCurrent(g_state.ctx) == CUDA_SUCCESS) {
        if (g_state.mod) g_state.cuModuleUnload(g_state.mod);
        g_state.cuCtxPopCurrent(&prev);
    }
    if (g_state.ctx) g_state.cuDevicePrimaryCtxRelease(g_state.dev);
    if (g_state.lib) dlclose(g_state.lib);
    memset(&g_state, 0, sizeof(g_state));
}
