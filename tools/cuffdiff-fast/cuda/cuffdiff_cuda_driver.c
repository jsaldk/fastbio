/* Pure CUDA Driver API host shim for cuffdiff-fast.
 * Dynamically loads libcuda.so.1 via dlopen; links ONLY libc.so.6 (zero libcudart/libstdc++).
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "../include/cuffdiff_fast_cuda.h"

#define CD_EXPORT __attribute__((visibility("default")))

#ifndef CUFFDIFF_CUDA_FLAVOR
#define CUFFDIFF_CUDA_FLAVOR "cu13"
#endif

__asm__(
    ".section .nv_fatbin,\"a\",@progbits\n"
    ".balign 16\n"
    ".globl cuffdiff_embedded_fatbin\n"
    ".hidden cuffdiff_embedded_fatbin\n"
    "cuffdiff_embedded_fatbin:\n"
    ".incbin \"" CUFFDIFF_FATBIN_FILE "\"\n"
    ".previous\n"
);
extern const unsigned char cuffdiff_embedded_fatbin[];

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

CD_EXPORT int32_t cuffdiff_cuda_init(int32_t device_index, CuffdiffCudaInfo *out_info) {
    if (g_state.initialized) {
        if (out_info) {
            memset(out_info, 0, sizeof(*out_info));
            strncpy(out_info->flavor, CUFFDIFF_CUDA_FLAVOR, sizeof(out_info->flavor) - 1);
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
    LOAD_SYM(cuDeviceTotalMem, "cuDeviceTotalMem_v2");
    LOAD_SYM(cuDevicePrimaryCtxRetain, "cuDevicePrimaryCtxRetain");
    LOAD_SYM(cuDevicePrimaryCtxRelease, "cuDevicePrimaryCtxRelease");
    LOAD_SYM(cuCtxPushCurrent, "cuCtxPushCurrent_v2");
    LOAD_SYM(cuCtxPopCurrent, "cuCtxPopCurrent_v2");
    LOAD_SYM(cuCtxSynchronize, "cuCtxSynchronize");
    LOAD_SYM(cuModuleLoadData, "cuModuleLoadData");
    LOAD_SYM(cuModuleUnload, "cuModuleUnload");
    LOAD_SYM(cuModuleGetFunction, "cuModuleGetFunction");
    LOAD_SYM(cuMemAlloc, "cuMemAlloc_v2");
    LOAD_SYM(cuMemFree, "cuMemFree_v2");
    LOAD_SYM(cuMemcpyHtoD, "cuMemcpyHtoD_v2");
    LOAD_SYM(cuMemcpyDtoH, "cuMemcpyDtoH_v2");
    LOAD_SYM(cuLaunchKernel, "cuLaunchKernel");

    if (g_state.cuInit(0) != CUDA_SUCCESS) return -3;
    int count = 0;
    if (g_state.cuDeviceGetCount(&count) != CUDA_SUCCESS || count <= 0) return -4;
    if (device_index < 0 || device_index >= count) device_index = 0;
    if (g_state.cuDeviceGet(&g_state.dev, device_index) != CUDA_SUCCESS) return -5;
    if (g_state.cuDevicePrimaryCtxRetain(&g_state.ctx, g_state.dev) != CUDA_SUCCESS) return -6;
    if (g_state.cuCtxPushCurrent(g_state.ctx) != CUDA_SUCCESS) return -7;
    if (g_state.cuModuleLoadData(&g_state.mod, cuffdiff_embedded_fatbin) != CUDA_SUCCESS) {
        CUcontext dummy = NULL;
        g_state.cuCtxPopCurrent(&dummy);
        g_state.cuDevicePrimaryCtxRelease(g_state.dev);
        return -8;
    }
    if (g_state.cuModuleGetFunction(&g_state.fn_em_batch, g_state.mod, "cuffdiff_em_batch_kernel") != CUDA_SUCCESS) {
        g_state.cuModuleUnload(g_state.mod);
        CUcontext dummy = NULL;
        g_state.cuCtxPopCurrent(&dummy);
        g_state.cuDevicePrimaryCtxRelease(g_state.dev);
        return -9;
    }

    g_state.initialized = 1;
    if (out_info) {
        memset(out_info, 0, sizeof(*out_info));
        strncpy(out_info->flavor, CUFFDIFF_CUDA_FLAVOR, sizeof(out_info->flavor) - 1);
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

CD_EXPORT void cuffdiff_cuda_shutdown(void) {
    if (!g_state.initialized) return;
    if (g_state.mod) g_state.cuModuleUnload(g_state.mod);
    CUcontext dummy = NULL;
    g_state.cuCtxPopCurrent(&dummy);
    g_state.cuDevicePrimaryCtxRelease(g_state.dev);
    if (g_state.lib) dlclose(g_state.lib);
    memset(&g_state, 0, sizeof(g_state));
}

static size_t align256(size_t x) {
    return (x + 255u) & ~((size_t)255u);
}

CD_EXPORT int32_t cuffdiff_cuda_em_batch(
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
    uint32_t n_boot,
    uint64_t seed,
    double *out_alpha,
    double *out_counts,
    double *out_boot_var
) {
    if (!g_state.initialized) return -1;
    if (n_loci == 0 || total_tx == 0) return 0;

    size_t sz_ltx = (size_t)(n_loci + 1u) * sizeof(uint32_t);
    size_t sz_lec = (size_t)(n_loci + 1u) * sizeof(uint32_t);
    size_t sz_txd = (size_t)total_tx * sizeof(double);
    size_t sz_ecd = (size_t)(total_ec > 0 ? total_ec : 1u) * sizeof(double);
    size_t sz_eco = (size_t)(total_ec + 1u) * sizeof(uint32_t);
    size_t sz_nnz = (size_t)(total_nnz > 0 ? total_nnz : 1u) * sizeof(uint32_t);

    size_t off = 0;
    size_t o_ltx = off; off += align256(sz_ltx);
    size_t o_lec = off; off += align256(sz_lec);
    size_t o_len = off; off += align256(sz_txd);
    size_t o_ecc = off; off += align256(sz_ecd);
    size_t o_eco = off; off += align256(sz_eco);
    size_t o_idx = off; off += align256(sz_nnz);
    size_t o_alp = off; off += align256(sz_txd);
    size_t o_cnt = off; off += align256(sz_txd);
    size_t o_bvr = off; off += align256(sz_txd);
    size_t o_na  = off; off += align256(sz_txd);
    size_t o_il  = off; off += align256(sz_txd);
    size_t o_bs1 = off; off += align256(sz_txd);
    size_t o_bs2 = off; off += align256(sz_txd);
    size_t o_ba  = off; off += align256(sz_txd);
    size_t o_bc  = off; off += align256(sz_txd);

    CUdeviceptr base = 0;
    if (g_state.cuMemAlloc(&base, off) != CUDA_SUCCESS) return -10;

    CUdeviceptr d_ltx = base + o_ltx;
    CUdeviceptr d_lec = base + o_lec;
    CUdeviceptr d_len = base + o_len;
    CUdeviceptr d_ecc = base + o_ecc;
    CUdeviceptr d_eco = base + o_eco;
    CUdeviceptr d_idx = base + o_idx;
    CUdeviceptr d_alp = base + o_alp;
    CUdeviceptr d_cnt = base + o_cnt;
    CUdeviceptr d_bvr = base + o_bvr;
    CUdeviceptr d_na  = base + o_na;
    CUdeviceptr d_il  = base + o_il;
    CUdeviceptr d_bs1 = base + o_bs1;
    CUdeviceptr d_bs2 = base + o_bs2;
    CUdeviceptr d_ba  = base + o_ba;
    CUdeviceptr d_bc  = base + o_bc;

    int rc = 0;
    if (g_state.cuMemcpyHtoD(d_ltx, locus_tx_off, sz_ltx) != CUDA_SUCCESS ||
        g_state.cuMemcpyHtoD(d_lec, locus_ec_off, sz_lec) != CUDA_SUCCESS ||
        g_state.cuMemcpyHtoD(d_len, eff_len, sz_txd) != CUDA_SUCCESS ||
        (total_ec > 0 && g_state.cuMemcpyHtoD(d_ecc, ec_counts, (size_t)total_ec * sizeof(double)) != CUDA_SUCCESS) ||
        g_state.cuMemcpyHtoD(d_eco, ec_offsets, sz_eco) != CUDA_SUCCESS ||
        (total_nnz > 0 && g_state.cuMemcpyHtoD(d_idx, ec_tx_idx, (size_t)total_nnz * sizeof(uint32_t)) != CUDA_SUCCESS)) {
        rc = -11;
        goto cleanup;
    }

    unsigned int block = 128;
    unsigned int grid = (n_loci + block - 1u) / block;
    void *args[] = {
        &n_loci, &d_ltx, &d_lec, &d_len, &d_ecc, &d_eco, &d_idx,
        &max_iter, &tol, &n_boot, &seed,
        &d_alp, &d_cnt, &d_bvr,
        &d_na, &d_il, &d_bs1, &d_bs2, &d_ba, &d_bc
    };

    if (g_state.cuLaunchKernel(g_state.fn_em_batch, grid, 1, 1, block, 1, 1, 0, NULL, args, NULL) != CUDA_SUCCESS) {
        rc = -12;
        goto cleanup;
    }
    if (g_state.cuCtxSynchronize() != CUDA_SUCCESS) {
        rc = -13;
        goto cleanup;
    }
    if (g_state.cuMemcpyDtoH(out_alpha, d_alp, sz_txd) != CUDA_SUCCESS ||
        g_state.cuMemcpyDtoH(out_counts, d_cnt, sz_txd) != CUDA_SUCCESS ||
        (out_boot_var && g_state.cuMemcpyDtoH(out_boot_var, d_bvr, sz_txd) != CUDA_SUCCESS)) {
        rc = -14;
        goto cleanup;
    }

cleanup:
    g_state.cuMemFree(base);
    return rc;
}
