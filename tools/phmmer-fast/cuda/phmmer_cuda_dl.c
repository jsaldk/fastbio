#include <dlfcn.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "phmmer_fatbin.h"

/* Minimal CUDA Driver API ABI types (zero CUDA header, libcudart, or libstdc++ dependency) */
typedef int CUresult;
typedef int CUdevice;
typedef struct CUctx_st *CUcontext;
typedef struct CUmod_st *CUmodule;
typedef struct CUfunc_st *CUfunction;
typedef uint64_t CUdeviceptr;
typedef struct CUstream_st *CUstream;

#define CUDA_SUCCESS 0

static CUresult (*p_cuInit)(unsigned int) = NULL;
static CUresult (*p_cuDeviceGet)(CUdevice *, int) = NULL;
static CUresult (*p_cuCtxCreate)(CUcontext *, unsigned int, CUdevice) = NULL;
static CUresult (*p_cuModuleLoadData)(CUmodule *, const void *) = NULL;
static CUresult (*p_cuModuleGetFunction)(CUfunction *, CUmodule, const char *) = NULL;
static CUresult (*p_cuMemAlloc)(CUdeviceptr *, size_t) = NULL;
static CUresult (*p_cuMemFree)(CUdeviceptr) = NULL;
static CUresult (*p_cuMemcpyHtoD)(CUdeviceptr, const void *, size_t) = NULL;
static CUresult (*p_cuMemcpyDtoH)(void *, CUdeviceptr, size_t) = NULL;
static CUresult (*p_cuLaunchKernel)(
    CUfunction, unsigned int, unsigned int, unsigned int,
    unsigned int, unsigned int, unsigned int,
    unsigned int, CUstream, void **, void **
) = NULL;
static CUresult (*p_cuCtxSynchronize)(void) = NULL;

static void *g_libcuda = NULL;
static CUcontext g_ctx = NULL;
static CUmodule g_mod = NULL;
static CUfunction g_kern_msv = NULL;
static CUfunction g_kern_vit = NULL;
static int g_initialized = 0;
static char g_err[512] = "";

/* Cached uploaded target DB on device (reused across queries) */
static CUdeviceptr g_d_seqs = 0;
static size_t g_d_seqs_cap = 0;
static CUdeviceptr g_d_offsets = 0;
static size_t g_d_offsets_cap = 0;
static int32_t g_n_targets = 0;
static uint64_t g_db_tag = 0;

static void set_err(const char *msg, int code) {
    if (code != 0) {
        snprintf(g_err, sizeof(g_err), "%s (CUDA error %d)", msg, code);
    } else {
        snprintf(g_err, sizeof(g_err), "%s", msg);
    }
}

const char *phmmer_cuda_last_error(void) {
    return g_err;
}

int phmmer_cuda_init(void) {
    if (g_initialized) {
        return 0;
    }
    g_libcuda = dlopen("libcuda.so.1", RTLD_LAZY);
    if (!g_libcuda) {
        set_err("dlopen(libcuda.so.1) failed", 0);
        return -1;
    }

#define LOAD_SYM(var, name) do { \
    *(void **)(&(var)) = dlsym(g_libcuda, name); \
    if (!(var)) { set_err("dlsym failed for " name, 0); return -1; } \
} while (0)

    LOAD_SYM(p_cuInit, "cuInit");
    LOAD_SYM(p_cuDeviceGet, "cuDeviceGet");
    LOAD_SYM(p_cuCtxCreate, "cuCtxCreate_v2");
    LOAD_SYM(p_cuModuleLoadData, "cuModuleLoadData");
    LOAD_SYM(p_cuModuleGetFunction, "cuModuleGetFunction");
    LOAD_SYM(p_cuMemAlloc, "cuMemAlloc_v2");
    LOAD_SYM(p_cuMemFree, "cuMemFree_v2");
    LOAD_SYM(p_cuMemcpyHtoD, "cuMemcpyHtoD_v2");
    LOAD_SYM(p_cuMemcpyDtoH, "cuMemcpyDtoH_v2");
    LOAD_SYM(p_cuLaunchKernel, "cuLaunchKernel");
    LOAD_SYM(p_cuCtxSynchronize, "cuCtxSynchronize");
#undef LOAD_SYM

    CUresult rc = p_cuInit(0);
    if (rc != CUDA_SUCCESS) { set_err("cuInit failed", rc); return -1; }

    CUdevice dev = 0;
    rc = p_cuDeviceGet(&dev, 0);
    if (rc != CUDA_SUCCESS) { set_err("cuDeviceGet(0) failed", rc); return -1; }

    rc = p_cuCtxCreate(&g_ctx, 0, dev);
    if (rc != CUDA_SUCCESS) { set_err("cuCtxCreate failed", rc); return -1; }

    rc = p_cuModuleLoadData(&g_mod, phmmer_fatbin_data);
    if (rc != CUDA_SUCCESS) { set_err("cuModuleLoadData failed", rc); return -1; }

    rc = p_cuModuleGetFunction(&g_kern_msv, g_mod, "kern_msv_u8_batch");
    if (rc != CUDA_SUCCESS) { set_err("cuModuleGetFunction(kern_msv_u8_batch) failed", rc); return -1; }

    rc = p_cuModuleGetFunction(&g_kern_vit, g_mod, "kern_viterbi_i32_batch");
    if (rc != CUDA_SUCCESS) { set_err("cuModuleGetFunction(kern_viterbi_i32_batch) failed", rc); return -1; }

    g_initialized = 1;
    return 0;
}

int phmmer_cuda_upload_db(
    const uint8_t *seqs_flat,
    size_t seqs_len,
    const uint64_t *offsets,
    int32_t n_targets,
    uint64_t db_tag
) {
    if (!g_initialized && phmmer_cuda_init() != 0) {
        return -1;
    }
    if (db_tag != 0 && g_db_tag == db_tag && g_n_targets == n_targets && g_d_seqs != 0) {
        return 0;
    }
    size_t off_bytes = (size_t)(n_targets + 1) * sizeof(uint64_t);
    size_t seq_bytes = (seqs_len > 0) ? seqs_len : 1;

    if (seq_bytes > g_d_seqs_cap) {
        if (g_d_seqs) { p_cuMemFree(g_d_seqs); g_d_seqs = 0; g_d_seqs_cap = 0; }
        CUresult rc = p_cuMemAlloc(&g_d_seqs, seq_bytes);
        if (rc != CUDA_SUCCESS) { set_err("cuMemAlloc(seqs) failed", rc); return -1; }
        g_d_seqs_cap = seq_bytes;
    }
    if (off_bytes > g_d_offsets_cap) {
        if (g_d_offsets) { p_cuMemFree(g_d_offsets); g_d_offsets = 0; g_d_offsets_cap = 0; }
        CUresult rc = p_cuMemAlloc(&g_d_offsets, off_bytes);
        if (rc != CUDA_SUCCESS) { set_err("cuMemAlloc(offsets) failed", rc); return -1; }
        g_d_offsets_cap = off_bytes;
    }
    if (seqs_len > 0) {
        CUresult rc = p_cuMemcpyHtoD(g_d_seqs, seqs_flat, seqs_len);
        if (rc != CUDA_SUCCESS) { set_err("cuMemcpyHtoD(seqs) failed", rc); return -1; }
    }
    CUresult rc = p_cuMemcpyHtoD(g_d_offsets, offsets, off_bytes);
    if (rc != CUDA_SUCCESS) { set_err("cuMemcpyHtoD(offsets) failed", rc); return -1; }

    g_n_targets = n_targets;
    g_db_tag = db_tag;
    return 0;
}

int phmmer_cuda_msv_batch(
    const uint8_t *emit_u8,
    int32_t m_len,
    int32_t k_alpha,
    uint8_t bias_b,
    uint8_t tbm_b,
    uint8_t tec_b,
    int32_t n_targets,
    uint8_t *out_scores
) {
    if (!g_initialized && phmmer_cuda_init() != 0) {
        return -1;
    }
    if (g_d_seqs == 0 || g_d_offsets == 0 || n_targets <= 0) {
        set_err("DB not uploaded before phmmer_cuda_msv_batch", 0);
        return -1;
    }

    size_t emit_bytes = (size_t)(k_alpha + 1) * (size_t)m_len;
    if (emit_bytes == 0) emit_bytes = 1;
    int32_t block = 128;
    int32_t grid = (n_targets + block - 1) / block;
    if (grid > 128) grid = 128;
    if (grid < 1) grid = 1;
    int32_t n_threads = grid * block;
    int32_t work_stride = 2 * (m_len + 1);
    size_t work_bytes = (size_t)n_threads * (size_t)work_stride;
    size_t out_bytes = (size_t)n_targets;

    CUdeviceptr d_emit = 0, d_work = 0, d_out = 0;
    CUresult rc = CUDA_SUCCESS;

    rc = p_cuMemAlloc(&d_emit, emit_bytes);
    if (rc != CUDA_SUCCESS) { set_err("cuMemAlloc(emit) failed", rc); goto fail; }
    rc = p_cuMemAlloc(&d_work, work_bytes);
    if (rc != CUDA_SUCCESS) { set_err("cuMemAlloc(work) failed", rc); goto fail; }
    rc = p_cuMemAlloc(&d_out, out_bytes);
    if (rc != CUDA_SUCCESS) { set_err("cuMemAlloc(out) failed", rc); goto fail; }

    rc = p_cuMemcpyHtoD(d_emit, emit_u8, (size_t)(k_alpha + 1) * (size_t)m_len);
    if (rc != CUDA_SUCCESS) { set_err("cuMemcpyHtoD(emit) failed", rc); goto fail; }

    void *params[] = {
        &g_d_seqs, &g_d_offsets, &n_targets,
        &d_emit, &m_len, &k_alpha,
        &bias_b, &tbm_b, &tec_b,
        &d_work, &work_stride, &d_out
    };
    rc = p_cuLaunchKernel(
        g_kern_msv,
        (unsigned int)grid, 1, 1,
        (unsigned int)block, 1, 1,
        0, NULL, params, NULL
    );
    if (rc != CUDA_SUCCESS) { set_err("cuLaunchKernel(msv) failed", rc); goto fail; }

    rc = p_cuCtxSynchronize();
    if (rc != CUDA_SUCCESS) { set_err("cuCtxSynchronize(msv) failed", rc); goto fail; }

    rc = p_cuMemcpyDtoH(out_scores, d_out, out_bytes);
    if (rc != CUDA_SUCCESS) { set_err("cuMemcpyDtoH(msv) failed", rc); goto fail; }

    p_cuMemFree(d_emit);
    p_cuMemFree(d_work);
    p_cuMemFree(d_out);
    return 0;

fail:
    if (d_emit) p_cuMemFree(d_emit);
    if (d_work) p_cuMemFree(d_work);
    if (d_out) p_cuMemFree(d_out);
    return -1;
}

int phmmer_cuda_viterbi_batch(
    const int32_t *cand_indices,
    int32_t n_cands,
    const int32_t *emit_i32,
    int32_t m_len,
    int32_t k_alpha,
    int32_t gap_open,
    int32_t gap_ext,
    int32_t *out_scores,
    int32_t *out_end_m,
    int32_t *out_end_t
) {
    if (!g_initialized && phmmer_cuda_init() != 0) {
        return -1;
    }
    if (n_cands <= 0) {
        return 0;
    }
    if (g_d_seqs == 0 || g_d_offsets == 0) {
        set_err("DB not uploaded before phmmer_cuda_viterbi_batch", 0);
        return -1;
    }

    int32_t block = 64;
    int32_t grid = (n_cands + block - 1) / block;
    if (grid > 128) grid = 128;
    if (grid < 1) grid = 1;
    int32_t n_threads = grid * block;
    int32_t work_stride_i32 = 4 * (m_len + 1);
    size_t emit_bytes = (size_t)(k_alpha + 1) * (size_t)m_len * sizeof(int32_t);
    size_t cand_bytes = (size_t)n_cands * sizeof(int32_t);
    size_t work_bytes = (size_t)n_threads * (size_t)work_stride_i32 * sizeof(int32_t);

    CUdeviceptr d_cands = 0, d_emit = 0, d_work = 0, d_sc = 0, d_em = 0, d_et = 0;
    CUresult rc = CUDA_SUCCESS;

    rc = p_cuMemAlloc(&d_cands, cand_bytes);
    if (rc != CUDA_SUCCESS) { set_err("cuMemAlloc(cands) failed", rc); goto fail; }
    rc = p_cuMemAlloc(&d_emit, emit_bytes);
    if (rc != CUDA_SUCCESS) { set_err("cuMemAlloc(emit_vit) failed", rc); goto fail; }
    rc = p_cuMemAlloc(&d_work, work_bytes);
    if (rc != CUDA_SUCCESS) { set_err("cuMemAlloc(work_vit) failed", rc); goto fail; }
    rc = p_cuMemAlloc(&d_sc, cand_bytes);
    if (rc != CUDA_SUCCESS) { set_err("cuMemAlloc(sc) failed", rc); goto fail; }
    rc = p_cuMemAlloc(&d_em, cand_bytes);
    if (rc != CUDA_SUCCESS) { set_err("cuMemAlloc(em) failed", rc); goto fail; }
    rc = p_cuMemAlloc(&d_et, cand_bytes);
    if (rc != CUDA_SUCCESS) { set_err("cuMemAlloc(et) failed", rc); goto fail; }

    rc = p_cuMemcpyHtoD(d_cands, cand_indices, cand_bytes);
    if (rc != CUDA_SUCCESS) { set_err("cuMemcpyHtoD(cands) failed", rc); goto fail; }
    rc = p_cuMemcpyHtoD(d_emit, emit_i32, emit_bytes);
    if (rc != CUDA_SUCCESS) { set_err("cuMemcpyHtoD(emit_vit) failed", rc); goto fail; }

    void *params[] = {
        &g_d_seqs, &g_d_offsets, &d_cands, &n_cands,
        &d_emit, &m_len, &k_alpha, &gap_open, &gap_ext,
        &d_work, &work_stride_i32, &d_sc, &d_em, &d_et
    };
    rc = p_cuLaunchKernel(
        g_kern_vit,
        (unsigned int)grid, 1, 1,
        (unsigned int)block, 1, 1,
        0, NULL, params, NULL
    );
    if (rc != CUDA_SUCCESS) { set_err("cuLaunchKernel(vit) failed", rc); goto fail; }

    rc = p_cuCtxSynchronize();
    if (rc != CUDA_SUCCESS) { set_err("cuCtxSynchronize(vit) failed", rc); goto fail; }

    rc = p_cuMemcpyDtoH(out_scores, d_sc, cand_bytes);
    if (rc != CUDA_SUCCESS) { set_err("cuMemcpyDtoH(sc) failed", rc); goto fail; }
    rc = p_cuMemcpyDtoH(out_end_m, d_em, cand_bytes);
    if (rc != CUDA_SUCCESS) { set_err("cuMemcpyDtoH(em) failed", rc); goto fail; }
    rc = p_cuMemcpyDtoH(out_end_t, d_et, cand_bytes);
    if (rc != CUDA_SUCCESS) { set_err("cuMemcpyDtoH(et) failed", rc); goto fail; }

    p_cuMemFree(d_cands);
    p_cuMemFree(d_emit);
    p_cuMemFree(d_work);
    p_cuMemFree(d_sc);
    p_cuMemFree(d_em);
    p_cuMemFree(d_et);
    return 0;

fail:
    if (d_cands) p_cuMemFree(d_cands);
    if (d_emit) p_cuMemFree(d_emit);
    if (d_work) p_cuMemFree(d_work);
    if (d_sc) p_cuMemFree(d_sc);
    if (d_em) p_cuMemFree(d_em);
    if (d_et) p_cuMemFree(d_et);
    return -1;
}
