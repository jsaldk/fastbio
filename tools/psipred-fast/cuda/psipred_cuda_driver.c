/* Pure CUDA Driver API host shim for psipred-fast.
 * Dynamically loads libcuda.so.1 via dlopen; links ONLY libc.so.6 (zero libcudart/libstdc++).
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "../include/psipred_fast_cuda.h"

#define PSIPRED_EXPORT __attribute__((visibility("default")))

/* Embed multi-arch NV fatbin in .nv_fatbin so cuobjdump --list-elf / --list-ptx inspects it natively. */
__asm__(
    ".section .nv_fatbin,\"a\",@progbits\n"
    ".balign 16\n"
    ".globl psipred_embedded_fatbin\n"
    ".hidden psipred_embedded_fatbin\n"
    "psipred_embedded_fatbin:\n"
    ".incbin \"" PSIPRED_FATBIN_FILE "\"\n"
    ".previous\n"
);
extern const unsigned char psipred_embedded_fatbin[];

/* Minimal CUDA Driver API types (zero dependency on cuda.h at compile time). */
typedef int CUresult;
typedef int CUdevice;
typedef void *CUcontext;
typedef void *CUmodule;
typedef void *CUfunction;
typedef void *CUstream;
typedef uint64_t CUdeviceptr;

#define CUDA_SUCCESS 0

typedef CUresult (*fn_cuInit)(unsigned int);
typedef CUresult (*fn_cuDeviceGetCount)(int *);
typedef CUresult (*fn_cuDeviceGet)(CUdevice *, int);
typedef CUresult (*fn_cuDeviceGetName)(char *, int, CUdevice);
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
} CudaDriver;

static int load_driver(CudaDriver *d) {
    memset(d, 0, sizeof(*d));
    d->lib = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (!d->lib) return -1;

#define LOAD_FN(field, name) \
    do { \
        d->field = (fn_##field)dlsym(d->lib, name); \
        if (!d->field) { dlclose(d->lib); d->lib = NULL; return -2; } \
    } while (0)

    LOAD_FN(cuInit, "cuInit");
    LOAD_FN(cuDeviceGetCount, "cuDeviceGetCount");
    LOAD_FN(cuDeviceGet, "cuDeviceGet");
    LOAD_FN(cuDeviceGetName, "cuDeviceGetName");
    LOAD_FN(cuDevicePrimaryCtxRetain, "cuDevicePrimaryCtxRetain");
    LOAD_FN(cuDevicePrimaryCtxRelease, "cuDevicePrimaryCtxRelease_v2");
    LOAD_FN(cuCtxPushCurrent, "cuCtxPushCurrent_v2");
    LOAD_FN(cuCtxPopCurrent, "cuCtxPopCurrent_v2");
    LOAD_FN(cuCtxSynchronize, "cuCtxSynchronize");
    LOAD_FN(cuModuleLoadData, "cuModuleLoadData");
    LOAD_FN(cuModuleUnload, "cuModuleUnload");
    LOAD_FN(cuModuleGetFunction, "cuModuleGetFunction");
    LOAD_FN(cuMemAlloc, "cuMemAlloc_v2");
    LOAD_FN(cuMemFree, "cuMemFree_v2");
    LOAD_FN(cuMemcpyHtoD, "cuMemcpyHtoD_v2");
    LOAD_FN(cuMemcpyDtoH, "cuMemcpyDtoH_v2");
    LOAD_FN(cuLaunchKernel, "cuLaunchKernel");
#undef LOAD_FN
    return 0;
}

static void unload_driver(CudaDriver *d) {
    if (d->lib) {
        dlclose(d->lib);
        d->lib = NULL;
    }
}

typedef struct {
    CudaDriver drv;
    CUdevice dev;
    CUcontext ctx;
    CUmodule mod;
    CUfunction fn_l1_p1;
    CUfunction fn_l1_p2;
    CUfunction fn_l23;
    CUfunction fn_s2;

    int n_models;
    CUdeviceptr d_s1_w1;
    CUdeviceptr d_s1_b1;
    CUdeviceptr d_s1_w2;
    CUdeviceptr d_s1_b2;
    CUdeviceptr d_s1_w3;
    CUdeviceptr d_s1_b3;

    int has_s2;
    CUdeviceptr d_s2_w1;
    CUdeviceptr d_s2_b1;
    CUdeviceptr d_s2_w2;
    CUdeviceptr d_s2_b2;

    /* Reusable batch buffers */
    CUdeviceptr d_feat;
    size_t cap_feat;
    CUdeviceptr d_res_row;
    size_t cap_res_row;
    CUdeviceptr d_h1;
    size_t cap_h1;
    CUdeviceptr d_avout;
    size_t cap_avout;
    CUdeviceptr d_confsum;
    size_t cap_confsum;

    CUdeviceptr d_s2_in;
    size_t cap_s2_in;
    CUdeviceptr d_s2_out;
    size_t cap_s2_out;
    CUdeviceptr d_s2_offs;
    size_t cap_s2_offs;

    uint64_t cur_vram;
    uint64_t peak_vram;
} PsipredCudaHandle;

static int alloc_buf(PsipredCudaHandle *h, CUdeviceptr *ptr, size_t *cap, size_t need) {
    if (need <= *cap && *ptr != 0) return 0;
    if (*ptr != 0) {
        h->drv.cuMemFree(*ptr);
        h->cur_vram -= *cap;
        *ptr = 0;
        *cap = 0;
    }
    if (need == 0) return 0;
    if (h->drv.cuMemAlloc(ptr, need) != CUDA_SUCCESS) return -1;
    *cap = need;
    h->cur_vram += need;
    if (h->cur_vram > h->peak_vram) h->peak_vram = h->cur_vram;
    return 0;
}

static int alloc_and_upload(PsipredCudaHandle *h, CUdeviceptr *ptr, const void *src, size_t bytes) {
    if (bytes == 0 || src == NULL) return 0;
    if (h->drv.cuMemAlloc(ptr, bytes) != CUDA_SUCCESS) return -1;
    h->cur_vram += bytes;
    if (h->cur_vram > h->peak_vram) h->peak_vram = h->cur_vram;
    if (h->drv.cuMemcpyHtoD(*ptr, src, bytes) != CUDA_SUCCESS) return -2;
    return 0;
}

PSIPRED_EXPORT int psipred_cuda_probe(int *out_device_count, char *out_name, int name_cap) {
    if (out_device_count) *out_device_count = 0;
    if (out_name && name_cap > 0) out_name[0] = '\0';

    CudaDriver drv;
    if (load_driver(&drv) != 0) return -1;
    if (drv.cuInit(0) != CUDA_SUCCESS) {
        unload_driver(&drv);
        return -2;
    }
    int count = 0;
    if (drv.cuDeviceGetCount(&count) != CUDA_SUCCESS || count <= 0) {
        unload_driver(&drv);
        return -3;
    }
    CUdevice dev = 0;
    if (drv.cuDeviceGet(&dev, 0) != CUDA_SUCCESS) {
        unload_driver(&drv);
        return -4;
    }
    if (out_name && name_cap > 0) {
        if (drv.cuDeviceGetName(out_name, name_cap, dev) != CUDA_SUCCESS) {
            out_name[0] = '\0';
        }
    }
    unload_driver(&drv);
    if (out_device_count) *out_device_count = count;
    return 0;
}

PSIPRED_EXPORT int psipred_cuda_create(
    int n_models,
    const float *s1_w1_all,
    const float *s1_b1_all,
    const float *s1_w2_all,
    const float *s1_b2_all,
    const float *s1_w3_all,
    const float *s1_b3_all,
    const float *s2_w1,
    const float *s2_b1,
    const float *s2_w2,
    const float *s2_b2,
    void **out_handle
) {
    if (!out_handle) return -1;
    *out_handle = NULL;

    PsipredCudaHandle *h = (PsipredCudaHandle *)calloc(1, sizeof(PsipredCudaHandle));
    if (!h) return -2;

    if (load_driver(&h->drv) != 0) {
        free(h);
        return -3;
    }
    if (h->drv.cuInit(0) != CUDA_SUCCESS) goto fail;
    if (h->drv.cuDeviceGet(&h->dev, 0) != CUDA_SUCCESS) goto fail;
    if (h->drv.cuDevicePrimaryCtxRetain(&h->ctx, h->dev) != CUDA_SUCCESS) goto fail;
    if (h->drv.cuCtxPushCurrent(h->ctx) != CUDA_SUCCESS) goto fail;

    if (h->drv.cuModuleLoadData(&h->mod, psipred_embedded_fatbin) != CUDA_SUCCESS) goto fail_pop;
    if (h->drv.cuModuleGetFunction(&h->fn_l1_p1, h->mod, "psipred_s1_layer1_part1") != CUDA_SUCCESS) goto fail_pop;
    if (h->drv.cuModuleGetFunction(&h->fn_l1_p2, h->mod, "psipred_s1_layer1_part2") != CUDA_SUCCESS) goto fail_pop;
    if (h->drv.cuModuleGetFunction(&h->fn_l23, h->mod, "psipred_s1_layer23_accum") != CUDA_SUCCESS) goto fail_pop;
    if (h->drv.cuModuleGetFunction(&h->fn_s2, h->mod, "psipred_s2_iter_kernel") != CUDA_SUCCESS) goto fail_pop;

    h->n_models = n_models;
    if (n_models > 0) {
        if (alloc_and_upload(h, &h->d_s1_w1, s1_w1_all, (size_t)n_models * PSIPRED_S1_NUM_CONV * PSIPRED_S1_CONV_K * sizeof(float)) != 0) goto fail_pop;
        if (alloc_and_upload(h, &h->d_s1_b1, s1_b1_all, (size_t)n_models * PSIPRED_S1_NUM_CONV * sizeof(float)) != 0) goto fail_pop;
        if (alloc_and_upload(h, &h->d_s1_w2, s1_w2_all, (size_t)n_models * PSIPRED_S1_NUM_HID * PSIPRED_S1_NUM_CONV * sizeof(float)) != 0) goto fail_pop;
        if (alloc_and_upload(h, &h->d_s1_b2, s1_b2_all, (size_t)n_models * PSIPRED_S1_NUM_HID * sizeof(float)) != 0) goto fail_pop;
        if (alloc_and_upload(h, &h->d_s1_w3, s1_w3_all, (size_t)n_models * PSIPRED_S1_NUM_OUT * PSIPRED_S1_NUM_HID * sizeof(float)) != 0) goto fail_pop;
        if (alloc_and_upload(h, &h->d_s1_b3, s1_b3_all, (size_t)n_models * PSIPRED_S1_NUM_OUT * sizeof(float)) != 0) goto fail_pop;
    }

    if (s2_w1 && s2_b1 && s2_w2 && s2_b2) {
        h->has_s2 = 1;
        if (alloc_and_upload(h, &h->d_s2_w1, s2_w1, (size_t)PSIPRED_S2_NUM_HID * PSIPRED_S2_NUM_IN * sizeof(float)) != 0) goto fail_pop;
        if (alloc_and_upload(h, &h->d_s2_b1, s2_b1, (size_t)PSIPRED_S2_NUM_HID * sizeof(float)) != 0) goto fail_pop;
        if (alloc_and_upload(h, &h->d_s2_w2, s2_w2, (size_t)PSIPRED_S2_NUM_OUT * PSIPRED_S2_NUM_HID * sizeof(float)) != 0) goto fail_pop;
        if (alloc_and_upload(h, &h->d_s2_b2, s2_b2, (size_t)PSIPRED_S2_NUM_OUT * sizeof(float)) != 0) goto fail_pop;
    }

    {
        CUcontext popped = NULL;
        h->drv.cuCtxPopCurrent(&popped);
    }
    *out_handle = h;
    return 0;

fail_pop:
    {
        CUcontext popped = NULL;
        h->drv.cuCtxPopCurrent(&popped);
    }
fail:
    psipred_cuda_destroy(h);
    return -4;
}

PSIPRED_EXPORT void psipred_cuda_destroy(void *handle) {
    if (!handle) return;
    PsipredCudaHandle *h = (PsipredCudaHandle *)handle;
    if (h->ctx) {
        h->drv.cuCtxPushCurrent(h->ctx);
        if (h->d_s1_w1) h->drv.cuMemFree(h->d_s1_w1);
        if (h->d_s1_b1) h->drv.cuMemFree(h->d_s1_b1);
        if (h->d_s1_w2) h->drv.cuMemFree(h->d_s1_w2);
        if (h->d_s1_b2) h->drv.cuMemFree(h->d_s1_b2);
        if (h->d_s1_w3) h->drv.cuMemFree(h->d_s1_w3);
        if (h->d_s1_b3) h->drv.cuMemFree(h->d_s1_b3);
        if (h->d_s2_w1) h->drv.cuMemFree(h->d_s2_w1);
        if (h->d_s2_b1) h->drv.cuMemFree(h->d_s2_b1);
        if (h->d_s2_w2) h->drv.cuMemFree(h->d_s2_w2);
        if (h->d_s2_b2) h->drv.cuMemFree(h->d_s2_b2);
        if (h->d_feat) h->drv.cuMemFree(h->d_feat);
        if (h->d_res_row) h->drv.cuMemFree(h->d_res_row);
        if (h->d_h1) h->drv.cuMemFree(h->d_h1);
        if (h->d_avout) h->drv.cuMemFree(h->d_avout);
        if (h->d_confsum) h->drv.cuMemFree(h->d_confsum);
        if (h->d_s2_in) h->drv.cuMemFree(h->d_s2_in);
        if (h->d_s2_out) h->drv.cuMemFree(h->d_s2_out);
        if (h->d_s2_offs) h->drv.cuMemFree(h->d_s2_offs);
        if (h->mod) h->drv.cuModuleUnload(h->mod);
        CUcontext popped = NULL;
        h->drv.cuCtxPopCurrent(&popped);
        h->drv.cuDevicePrimaryCtxRelease(h->dev);
    }
    unload_driver(&h->drv);
    free(h);
}

PSIPRED_EXPORT int psipred_cuda_stage1_batch(
    void *handle,
    const float *feat_slab,
    uint32_t n_feat_rows,
    const uint32_t *res_feat_row,
    uint32_t n_res,
    float *out_probs
) {
    if (!handle || !feat_slab || !res_feat_row || !out_probs) return -1;
    if (n_res == 0) return 0;
    PsipredCudaHandle *h = (PsipredCudaHandle *)handle;
    if (h->n_models <= 0) return -2;

    if (h->drv.cuCtxPushCurrent(h->ctx) != CUDA_SUCCESS) return -3;
    int rc = 0;

    size_t feat_bytes = (size_t)n_feat_rows * PSIPRED_S1_FEAT_DIM * sizeof(float);
    size_t row_bytes = (size_t)n_res * sizeof(uint32_t);
    size_t h1_bytes = (size_t)n_res * PSIPRED_S1_NUM_CONV * sizeof(float);
    size_t av_bytes = (size_t)n_res * 3 * sizeof(float);
    size_t cs_bytes = (size_t)n_res * sizeof(float);

    if (alloc_buf(h, &h->d_feat, &h->cap_feat, feat_bytes) != 0 ||
        alloc_buf(h, &h->d_res_row, &h->cap_res_row, row_bytes) != 0 ||
        alloc_buf(h, &h->d_h1, &h->cap_h1, h1_bytes) != 0 ||
        alloc_buf(h, &h->d_avout, &h->cap_avout, av_bytes) != 0 ||
        alloc_buf(h, &h->d_confsum, &h->cap_confsum, cs_bytes) != 0) {
        rc = -4;
        goto done;
    }

    if (h->drv.cuMemcpyHtoD(h->d_feat, feat_slab, feat_bytes) != CUDA_SUCCESS ||
        h->drv.cuMemcpyHtoD(h->d_res_row, res_feat_row, row_bytes) != CUDA_SUCCESS) {
        rc = -5;
        goto done;
    }

    unsigned int grid_r = (n_res + 63u) / 64u;
    unsigned int grid_k1 = (PSIPRED_S1_SPLIT_K + 63u) / 64u;
    unsigned int grid_k2 = ((PSIPRED_S1_NUM_CONV - PSIPRED_S1_SPLIT_K) + 63u) / 64u;

    for (int m = 0; m < h->n_models; ++m) {
        CUdeviceptr w1_m = h->d_s1_w1 + (uint64_t)m * PSIPRED_S1_NUM_CONV * PSIPRED_S1_CONV_K * sizeof(float);
        CUdeviceptr b1_m = h->d_s1_b1 + (uint64_t)m * PSIPRED_S1_NUM_CONV * sizeof(float);
        CUdeviceptr w2_m = h->d_s1_w2 + (uint64_t)m * PSIPRED_S1_NUM_HID * PSIPRED_S1_NUM_CONV * sizeof(float);
        CUdeviceptr b2_m = h->d_s1_b2 + (uint64_t)m * PSIPRED_S1_NUM_HID * sizeof(float);
        CUdeviceptr w3_m = h->d_s1_w3 + (uint64_t)m * PSIPRED_S1_NUM_OUT * PSIPRED_S1_NUM_HID * sizeof(float);
        CUdeviceptr b3_m = h->d_s1_b3 + (uint64_t)m * PSIPRED_S1_NUM_OUT * sizeof(float);

        void *args1[] = { &h->d_feat, &h->d_res_row, &n_res, &w1_m, &b1_m, &h->d_h1 };
        if (h->drv.cuLaunchKernel(h->fn_l1_p1, grid_r, grid_k1, 1, 256, 1, 1, 0, NULL, args1, NULL) != CUDA_SUCCESS) {
            rc = -6;
            goto done;
        }
        if (h->drv.cuLaunchKernel(h->fn_l1_p2, grid_r, grid_k2, 1, 256, 1, 1, 0, NULL, args1, NULL) != CUDA_SUCCESS) {
            rc = -7;
            goto done;
        }

        int is_first = (m == 0) ? 1 : 0;
        int is_last = (m == h->n_models - 1) ? 1 : 0;
        void *args2[] = {
            &h->d_h1, &n_res, &w2_m, &b2_m, &w3_m, &b3_m,
            &h->d_avout, &h->d_confsum, &is_first, &is_last
        };
        if (h->drv.cuLaunchKernel(h->fn_l23, grid_r, 1, 1, 256, 1, 1, 0, NULL, args2, NULL) != CUDA_SUCCESS) {
            rc = -8;
            goto done;
        }
    }

    if (h->drv.cuCtxSynchronize() != CUDA_SUCCESS) {
        rc = -9;
        goto done;
    }
    if (h->drv.cuMemcpyDtoH(out_probs, h->d_avout, av_bytes) != CUDA_SUCCESS) {
        rc = -10;
        goto done;
    }

done:
    {
        CUcontext popped = NULL;
        h->drv.cuCtxPopCurrent(&popped);
    }
    return rc;
}

PSIPRED_EXPORT int psipred_cuda_stage2_iter(
    void *handle,
    const float *in_probs,
    const uint32_t *seq_offsets,
    uint32_t n_seqs,
    uint32_t n_res,
    float *out_probs
) {
    if (!handle || !in_probs || !seq_offsets || !out_probs) return -1;
    if (n_seqs == 0 || n_res == 0) return 0;
    PsipredCudaHandle *h = (PsipredCudaHandle *)handle;
    if (!h->has_s2) return -2;

    if (h->drv.cuCtxPushCurrent(h->ctx) != CUDA_SUCCESS) return -3;
    int rc = 0;

    size_t p_bytes = (size_t)n_res * 3 * sizeof(float);
    size_t o_bytes = (size_t)(n_seqs + 1) * sizeof(uint32_t);
    if (alloc_buf(h, &h->d_s2_in, &h->cap_s2_in, p_bytes) != 0 ||
        alloc_buf(h, &h->d_s2_out, &h->cap_s2_out, p_bytes) != 0 ||
        alloc_buf(h, &h->d_s2_offs, &h->cap_s2_offs, o_bytes) != 0) {
        rc = -4;
        goto done;
    }

    if (h->drv.cuMemcpyHtoD(h->d_s2_in, in_probs, p_bytes) != CUDA_SUCCESS ||
        h->drv.cuMemcpyHtoD(h->d_s2_offs, seq_offsets, o_bytes) != CUDA_SUCCESS) {
        rc = -5;
        goto done;
    }

    void *args[] = {
        &h->d_s2_in, &h->d_s2_offs, &n_seqs,
        &h->d_s2_w1, &h->d_s2_b1, &h->d_s2_w2, &h->d_s2_b2,
        &h->d_s2_out
    };
    if (h->drv.cuLaunchKernel(h->fn_s2, n_seqs, 1, 1, 128, 1, 1, 0, NULL, args, NULL) != CUDA_SUCCESS) {
        rc = -6;
        goto done;
    }
    if (h->drv.cuCtxSynchronize() != CUDA_SUCCESS) {
        rc = -7;
        goto done;
    }
    if (h->drv.cuMemcpyDtoH(out_probs, h->d_s2_out, p_bytes) != CUDA_SUCCESS) {
        rc = -8;
        goto done;
    }

done:
    {
        CUcontext popped = NULL;
        h->drv.cuCtxPopCurrent(&popped);
    }
    return rc;
}

PSIPRED_EXPORT uint64_t psipred_cuda_peak_vram_bytes(void *handle) {
    if (!handle) return 0;
    return ((PsipredCudaHandle *)handle)->peak_vram;
}
