/* Pure CUDA Driver API host shim for varscan-fast.
 * Dynamically loads libcuda.so.1 via dlopen; links ONLY libc.so.6 (zero libcudart/libstdc++).
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "../include/varscan_fast_cuda.h"

#define VS_EXPORT __attribute__((visibility("default")))

#ifndef VARSCAN_CUDA_FLAVOR
#define VARSCAN_CUDA_FLAVOR "cu13"
#endif

/* Embed multi-arch NV fatbin in .nv_fatbin so cuobjdump --list-elf / --list-ptx inspects it natively. */
__asm__(
    ".section .nv_fatbin,\"a\",@progbits\n"
    ".balign 16\n"
    ".globl varscan_embedded_fatbin\n"
    ".hidden varscan_embedded_fatbin\n"
    "varscan_embedded_fatbin:\n"
    ".incbin \"" VARSCAN_FATBIN_FILE "\"\n"
    ".previous\n"
);
extern const unsigned char varscan_embedded_fatbin[];

/* Minimal CUDA Driver API types (zero dependency on cuda.h at compile time). */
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

typedef struct {
    void *lib;
    fn_cuInit cuInit;
    fn_cuDeviceGetCount cuDeviceGetCount;
    fn_cuDeviceGet cuDeviceGet;
    fn_cuDeviceGetName cuDeviceGetName;
    fn_cuDeviceGetAttribute cuDeviceGetAttribute;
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

    int initialized;
    CUdevice dev;
    CUcontext ctx;
    CUmodule mod;
    CUfunction fn_tally;
    CUfunction fn_somatic;

    CUdeviceptr d_log_fact;
    CUdeviceptr d_raw;
    size_t cap_raw;
    CUdeviceptr d_descs;
    size_t cap_descs;
    CUdeviceptr d_outs;
    size_t cap_outs;
    CUdeviceptr d_pairs;
    size_t cap_pairs;
    CUdeviceptr d_pvals;
    size_t cap_pvals;
} VsCudaState;

static VsCudaState g_state;

static int load_driver(VsCudaState *s) {
    s->lib = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (!s->lib) return VS_CUDA_ERR_NODRV;

#define LOAD_SYM(field, name) \
    do { \
        s->field = (fn_##field)dlsym(s->lib, name); \
        if (!s->field) { dlclose(s->lib); s->lib = NULL; return VS_CUDA_ERR_NODRV; } \
    } while (0)

    LOAD_SYM(cuInit, "cuInit");
    LOAD_SYM(cuDeviceGetCount, "cuDeviceGetCount");
    LOAD_SYM(cuDeviceGet, "cuDeviceGet");
    LOAD_SYM(cuDeviceGetName, "cuDeviceGetName");
    LOAD_SYM(cuDeviceGetAttribute, "cuDeviceGetAttribute");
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
#undef LOAD_SYM
    return VS_CUDA_OK;
}

static int ensure_buf(VsCudaState *s, CUdeviceptr *ptr, size_t *cap, size_t need) {
    if (need <= *cap && *ptr != 0) return VS_CUDA_OK;
    if (*ptr != 0) {
        s->cuMemFree(*ptr);
        *ptr = 0;
        *cap = 0;
    }
    size_t alloc_sz = need < 4096u ? 4096u : need;
    if (s->cuMemAlloc(ptr, alloc_sz) != CUDA_SUCCESS) {
        return VS_CUDA_ERR_LAUNCH;
    }
    *cap = alloc_sz;
    return VS_CUDA_OK;
}

VS_EXPORT const char *vs_cuda_flavor(void) {
    return VARSCAN_CUDA_FLAVOR;
}

VS_EXPORT int vs_cuda_init(
    const double *log_fact,
    size_t log_fact_len,
    char *dev_name_out,
    size_t dev_name_cap,
    int *cc_major_out,
    int *cc_minor_out) {
    if (!log_fact || log_fact_len == 0) return VS_CUDA_ERR_INVALID;
    if (g_state.initialized) {
        if (dev_name_out && dev_name_cap > 0) {
            g_state.cuDeviceGetName(dev_name_out, (int)dev_name_cap, g_state.dev);
        }
        if (cc_major_out) {
            g_state.cuDeviceGetAttribute(cc_major_out, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, g_state.dev);
        }
        if (cc_minor_out) {
            g_state.cuDeviceGetAttribute(cc_minor_out, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, g_state.dev);
        }
        return VS_CUDA_OK;
    }

    memset(&g_state, 0, sizeof(g_state));
    int rc = load_driver(&g_state);
    if (rc != VS_CUDA_OK) return rc;

    if (g_state.cuInit(0) != CUDA_SUCCESS) {
        vs_cuda_cleanup();
        return VS_CUDA_ERR_INIT;
    }
    int count = 0;
    if (g_state.cuDeviceGetCount(&count) != CUDA_SUCCESS || count <= 0) {
        vs_cuda_cleanup();
        return VS_CUDA_ERR_NODEV;
    }
    if (g_state.cuDeviceGet(&g_state.dev, 0) != CUDA_SUCCESS) {
        vs_cuda_cleanup();
        return VS_CUDA_ERR_NODEV;
    }
    if (dev_name_out && dev_name_cap > 0) {
        g_state.cuDeviceGetName(dev_name_out, (int)dev_name_cap, g_state.dev);
    }
    if (cc_major_out) {
        g_state.cuDeviceGetAttribute(cc_major_out, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, g_state.dev);
    }
    if (cc_minor_out) {
        g_state.cuDeviceGetAttribute(cc_minor_out, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, g_state.dev);
    }

    if (g_state.cuDevicePrimaryCtxRetain(&g_state.ctx, g_state.dev) != CUDA_SUCCESS) {
        vs_cuda_cleanup();
        return VS_CUDA_ERR_INIT;
    }
    if (g_state.cuCtxPushCurrent(g_state.ctx) != CUDA_SUCCESS) {
        vs_cuda_cleanup();
        return VS_CUDA_ERR_INIT;
    }

    if (g_state.cuModuleLoadData(&g_state.mod, varscan_embedded_fatbin) != CUDA_SUCCESS) {
        CUcontext dummy = NULL;
        g_state.cuCtxPopCurrent(&dummy);
        vs_cuda_cleanup();
        return VS_CUDA_ERR_INIT;
    }
    if (g_state.cuModuleGetFunction(&g_state.fn_tally, g_state.mod, "k_varscan_tally_batch") != CUDA_SUCCESS ||
        g_state.cuModuleGetFunction(&g_state.fn_somatic, g_state.mod, "k_varscan_somatic_fisher_batch") != CUDA_SUCCESS) {
        CUcontext dummy = NULL;
        g_state.cuCtxPopCurrent(&dummy);
        vs_cuda_cleanup();
        return VS_CUDA_ERR_INIT;
    }

    size_t lf_bytes = log_fact_len * sizeof(double);
    if (g_state.cuMemAlloc(&g_state.d_log_fact, lf_bytes) != CUDA_SUCCESS ||
        g_state.cuMemcpyHtoD(g_state.d_log_fact, log_fact, lf_bytes) != CUDA_SUCCESS) {
        CUcontext dummy = NULL;
        g_state.cuCtxPopCurrent(&dummy);
        vs_cuda_cleanup();
        return VS_CUDA_ERR_INIT;
    }

    CUcontext dummy = NULL;
    g_state.cuCtxPopCurrent(&dummy);
    g_state.initialized = 1;
    return VS_CUDA_OK;
}

VS_EXPORT int vs_cuda_tally_batch(
    const uint8_t *raw_buf,
    size_t raw_len,
    const VsGpuSampleDesc *descs,
    uint32_t n_samples,
    VsGpuSampleOut *outs) {
    if (!g_state.initialized) return VS_CUDA_ERR_INIT;
    if (n_samples == 0) return VS_CUDA_OK;
    if (!raw_buf || !descs || !outs) return VS_CUDA_ERR_INVALID;

    if (g_state.cuCtxPushCurrent(g_state.ctx) != CUDA_SUCCESS) return VS_CUDA_ERR_LAUNCH;

    size_t desc_bytes = (size_t)n_samples * sizeof(VsGpuSampleDesc);
    size_t out_bytes = (size_t)n_samples * sizeof(VsGpuSampleOut);
    int rc = ensure_buf(&g_state, &g_state.d_raw, &g_state.cap_raw, raw_len);
    if (rc == VS_CUDA_OK) rc = ensure_buf(&g_state, &g_state.d_descs, &g_state.cap_descs, desc_bytes);
    if (rc == VS_CUDA_OK) rc = ensure_buf(&g_state, &g_state.d_outs, &g_state.cap_outs, out_bytes);
    if (rc != VS_CUDA_OK) {
        CUcontext dummy = NULL;
        g_state.cuCtxPopCurrent(&dummy);
        return rc;
    }

    if ((raw_len > 0 && g_state.cuMemcpyHtoD(g_state.d_raw, raw_buf, raw_len) != CUDA_SUCCESS) ||
        g_state.cuMemcpyHtoD(g_state.d_descs, descs, desc_bytes) != CUDA_SUCCESS) {
        CUcontext dummy = NULL;
        g_state.cuCtxPopCurrent(&dummy);
        return VS_CUDA_ERR_LAUNCH;
    }

    unsigned int block = 256u;
    unsigned int grid = (n_samples + block - 1u) / block;
    void *params[5] = {
        &g_state.d_raw,
        &g_state.d_descs,
        &g_state.d_log_fact,
        &n_samples,
        &g_state.d_outs
    };

    if (g_state.cuLaunchKernel(
            g_state.fn_tally, grid, 1, 1, block, 1, 1, 0, NULL, params, NULL) != CUDA_SUCCESS ||
        g_state.cuCtxSynchronize() != CUDA_SUCCESS ||
        g_state.cuMemcpyDtoH(outs, g_state.d_outs, out_bytes) != CUDA_SUCCESS) {
        CUcontext dummy = NULL;
        g_state.cuCtxPopCurrent(&dummy);
        return VS_CUDA_ERR_LAUNCH;
    }

    CUcontext dummy = NULL;
    g_state.cuCtxPopCurrent(&dummy);
    return VS_CUDA_OK;
}

VS_EXPORT int vs_cuda_somatic_fisher_batch(
    const VsGpuSomaticPair *pairs,
    uint32_t n_pairs,
    VsGpuSomaticPvals *outs) {
    if (!g_state.initialized) return VS_CUDA_ERR_INIT;
    if (n_pairs == 0) return VS_CUDA_OK;
    if (!pairs || !outs) return VS_CUDA_ERR_INVALID;

    if (g_state.cuCtxPushCurrent(g_state.ctx) != CUDA_SUCCESS) return VS_CUDA_ERR_LAUNCH;

    size_t in_bytes = (size_t)n_pairs * sizeof(VsGpuSomaticPair);
    size_t out_bytes = (size_t)n_pairs * sizeof(VsGpuSomaticPvals);
    int rc = ensure_buf(&g_state, &g_state.d_pairs, &g_state.cap_pairs, in_bytes);
    if (rc == VS_CUDA_OK) rc = ensure_buf(&g_state, &g_state.d_pvals, &g_state.cap_pvals, out_bytes);
    if (rc != VS_CUDA_OK) {
        CUcontext dummy = NULL;
        g_state.cuCtxPopCurrent(&dummy);
        return rc;
    }

    if (g_state.cuMemcpyHtoD(g_state.d_pairs, pairs, in_bytes) != CUDA_SUCCESS) {
        CUcontext dummy = NULL;
        g_state.cuCtxPopCurrent(&dummy);
        return VS_CUDA_ERR_LAUNCH;
    }

    unsigned int block = 256u;
    unsigned int grid = (n_pairs + block - 1u) / block;
    void *params[4] = {
        &g_state.d_pairs,
        &g_state.d_log_fact,
        &n_pairs,
        &g_state.d_pvals
    };

    if (g_state.cuLaunchKernel(
            g_state.fn_somatic, grid, 1, 1, block, 1, 1, 0, NULL, params, NULL) != CUDA_SUCCESS ||
        g_state.cuCtxSynchronize() != CUDA_SUCCESS ||
        g_state.cuMemcpyDtoH(outs, g_state.d_pvals, out_bytes) != CUDA_SUCCESS) {
        CUcontext dummy = NULL;
        g_state.cuCtxPopCurrent(&dummy);
        return VS_CUDA_ERR_LAUNCH;
    }

    CUcontext dummy = NULL;
    g_state.cuCtxPopCurrent(&dummy);
    return VS_CUDA_OK;
}

VS_EXPORT void vs_cuda_cleanup(void) {
    if (g_state.ctx) {
        g_state.cuCtxPushCurrent(g_state.ctx);
        if (g_state.d_log_fact) g_state.cuMemFree(g_state.d_log_fact);
        if (g_state.d_raw) g_state.cuMemFree(g_state.d_raw);
        if (g_state.d_descs) g_state.cuMemFree(g_state.d_descs);
        if (g_state.d_outs) g_state.cuMemFree(g_state.d_outs);
        if (g_state.d_pairs) g_state.cuMemFree(g_state.d_pairs);
        if (g_state.d_pvals) g_state.cuMemFree(g_state.d_pvals);
        if (g_state.mod) g_state.cuModuleUnload(g_state.mod);
        CUcontext dummy = NULL;
        g_state.cuCtxPopCurrent(&dummy);
        g_state.cuDevicePrimaryCtxRelease(g_state.dev);
    }
    if (g_state.lib) {
        dlclose(g_state.lib);
    }
    memset(&g_state, 0, sizeof(g_state));
}
