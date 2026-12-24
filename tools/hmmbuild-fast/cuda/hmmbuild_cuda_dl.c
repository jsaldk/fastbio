#include <dlfcn.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "hmmbuild_fatbin.h"

/* Minimal CUDA Driver API ABI types (zero CUDA header or libcudart dependency) */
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
static CUfunction g_kern_henikoff = NULL;
static CUfunction g_kern_viterbi = NULL;
static int g_initialized = 0;
static char g_err[512] = "";

static void set_err(const char *msg, int code) {
    if (code != 0) {
        snprintf(g_err, sizeof(g_err), "%s (CUDA error %d)", msg, code);
    } else {
        snprintf(g_err, sizeof(g_err), "%s", msg);
    }
}

const char *hmm_cuda_last_error(void) {
    return g_err;
}

int hmm_cuda_init(void) {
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

    rc = p_cuModuleLoadData(&g_mod, hmmbuild_fatbin_data);
    if (rc != CUDA_SUCCESS) { set_err("cuModuleLoadData failed", rc); return -1; }

    rc = p_cuModuleGetFunction(&g_kern_henikoff, g_mod, "kern_henikoff_weights");
    if (rc != CUDA_SUCCESS) { set_err("cuModuleGetFunction(kern_henikoff_weights) failed", rc); return -1; }

    rc = p_cuModuleGetFunction(&g_kern_viterbi, g_mod, "kern_viterbi_batch");
    if (rc != CUDA_SUCCESS) { set_err("cuModuleGetFunction(kern_viterbi_batch) failed", rc); return -1; }

    g_initialized = 1;
    return 0;
}

int hmm_cuda_henikoff(
    const uint8_t *cols_cm,
    const float *score_luts,
    float *weights_out,
    int32_t n_match_cols,
    int32_t nseq,
    int32_t k_alpha
) {
    if (!g_initialized && hmm_cuda_init() != 0) {
        return -1;
    }
    size_t cols_sz = (size_t)n_match_cols * (size_t)nseq;
    size_t luts_sz = (size_t)n_match_cols * (size_t)(k_alpha + 1) * sizeof(float);
    size_t w_sz = (size_t)nseq * sizeof(float);

    CUdeviceptr d_cols = 0, d_luts = 0, d_w = 0;
    CUresult rc = CUDA_SUCCESS;
    if ((rc = p_cuMemAlloc(&d_cols, cols_sz)) != CUDA_SUCCESS) goto fail;
    if ((rc = p_cuMemAlloc(&d_luts, luts_sz)) != CUDA_SUCCESS) goto fail;
    if ((rc = p_cuMemAlloc(&d_w, w_sz)) != CUDA_SUCCESS) goto fail;

    if ((rc = p_cuMemcpyHtoD(d_cols, cols_cm, cols_sz)) != CUDA_SUCCESS) goto fail;
    if ((rc = p_cuMemcpyHtoD(d_luts, score_luts, luts_sz)) != CUDA_SUCCESS) goto fail;

    {
        unsigned int threads = 256;
        unsigned int blocks = ((unsigned int)nseq + threads - 1) / threads;
        void *args[] = {
            &d_cols, &d_luts, &d_w, &n_match_cols, &nseq, &k_alpha
        };
        if ((rc = p_cuLaunchKernel(g_kern_henikoff, blocks, 1, 1, threads, 1, 1, 0, NULL, args, NULL)) != CUDA_SUCCESS) {
            goto fail;
        }
    }
    if ((rc = p_cuCtxSynchronize()) != CUDA_SUCCESS) goto fail;
    if ((rc = p_cuMemcpyDtoH(weights_out, d_w, w_sz)) != CUDA_SUCCESS) goto fail;

    p_cuMemFree(d_cols);
    p_cuMemFree(d_luts);
    p_cuMemFree(d_w);
    return 0;

fail:
    set_err("CUDA henikoff execution error", rc);
    if (d_cols) p_cuMemFree(d_cols);
    if (d_luts) p_cuMemFree(d_luts);
    if (d_w) p_cuMemFree(d_w);
    return -1;
}

int hmm_cuda_viterbi_batch(
    int32_t m_len,
    int32_t k_alpha,
    int32_t n_seqs,
    const uint8_t *seq_data,
    const int32_t *seq_offsets,
    const int32_t *seq_lengths,
    const float *t_mm,
    const float *t_im,
    const float *t_dm,
    const float *t_mi,
    const float *t_ii,
    const float *t_md,
    const float *t_dd,
    const float *emit_m,
    const float *emit_i,
    float entry_bias,
    float *scores_out,
    int32_t *end_i_out,
    int32_t *end_k_out
) {
    if (!g_initialized && hmm_cuda_init() != 0) {
        return -1;
    }
    if (n_seqs <= 0) {
        return 0;
    }

    int32_t stride = m_len + 1;
    size_t tr_sz = (size_t)stride * sizeof(float);
    size_t em_sz = (size_t)(k_alpha + 1) * (size_t)stride * sizeof(float);

    size_t total_data = 0;
    for (int32_t s = 0; s < n_seqs; ++s) {
        size_t end = (size_t)seq_offsets[s] + (size_t)seq_lengths[s];
        if (end > total_data) total_data = end;
    }
    if (total_data == 0) total_data = 1;

    CUdeviceptr d_t_mm = 0, d_t_im = 0, d_t_dm = 0, d_t_mi = 0, d_t_ii = 0, d_t_md = 0, d_t_dd = 0;
    CUdeviceptr d_em = 0, d_ei = 0;
    CUdeviceptr d_seq = 0, d_off = 0, d_len = 0, d_ws = 0, d_sc = 0, d_endi = 0, d_endk = 0;
    CUresult rc = CUDA_SUCCESS;

    if ((rc = p_cuMemAlloc(&d_t_mm, tr_sz)) != CUDA_SUCCESS) goto fail;
    if ((rc = p_cuMemAlloc(&d_t_im, tr_sz)) != CUDA_SUCCESS) goto fail;
    if ((rc = p_cuMemAlloc(&d_t_dm, tr_sz)) != CUDA_SUCCESS) goto fail;
    if ((rc = p_cuMemAlloc(&d_t_mi, tr_sz)) != CUDA_SUCCESS) goto fail;
    if ((rc = p_cuMemAlloc(&d_t_ii, tr_sz)) != CUDA_SUCCESS) goto fail;
    if ((rc = p_cuMemAlloc(&d_t_md, tr_sz)) != CUDA_SUCCESS) goto fail;
    if ((rc = p_cuMemAlloc(&d_t_dd, tr_sz)) != CUDA_SUCCESS) goto fail;
    if ((rc = p_cuMemAlloc(&d_em, em_sz)) != CUDA_SUCCESS) goto fail;
    if ((rc = p_cuMemAlloc(&d_ei, em_sz)) != CUDA_SUCCESS) goto fail;
    if ((rc = p_cuMemAlloc(&d_seq, total_data)) != CUDA_SUCCESS) goto fail;

    if ((rc = p_cuMemcpyHtoD(d_t_mm, t_mm, tr_sz)) != CUDA_SUCCESS) goto fail;
    if ((rc = p_cuMemcpyHtoD(d_t_im, t_im, tr_sz)) != CUDA_SUCCESS) goto fail;
    if ((rc = p_cuMemcpyHtoD(d_t_dm, t_dm, tr_sz)) != CUDA_SUCCESS) goto fail;
    if ((rc = p_cuMemcpyHtoD(d_t_mi, t_mi, tr_sz)) != CUDA_SUCCESS) goto fail;
    if ((rc = p_cuMemcpyHtoD(d_t_ii, t_ii, tr_sz)) != CUDA_SUCCESS) goto fail;
    if ((rc = p_cuMemcpyHtoD(d_t_md, t_md, tr_sz)) != CUDA_SUCCESS) goto fail;
    if ((rc = p_cuMemcpyHtoD(d_t_dd, t_dd, tr_sz)) != CUDA_SUCCESS) goto fail;
    if ((rc = p_cuMemcpyHtoD(d_em, emit_m, em_sz)) != CUDA_SUCCESS) goto fail;
    if ((rc = p_cuMemcpyHtoD(d_ei, emit_i, em_sz)) != CUDA_SUCCESS) goto fail;
    if ((rc = p_cuMemcpyHtoD(d_seq, seq_data, total_data)) != CUDA_SUCCESS) goto fail;

    /* Chunk batch so workspace stays <= 256 MiB */
    size_t per_seq_ws = 6 * (size_t)stride * sizeof(float);
    int32_t max_chunk = (int32_t)((256ULL * 1024ULL * 1024ULL) / (per_seq_ws ? per_seq_ws : 1));
    if (max_chunk < 64) max_chunk = 64;
    if (max_chunk > n_seqs) max_chunk = n_seqs;

    if ((rc = p_cuMemAlloc(&d_off, (size_t)max_chunk * sizeof(int32_t))) != CUDA_SUCCESS) goto fail;
    if ((rc = p_cuMemAlloc(&d_len, (size_t)max_chunk * sizeof(int32_t))) != CUDA_SUCCESS) goto fail;
    if ((rc = p_cuMemAlloc(&d_ws, (size_t)max_chunk * per_seq_ws)) != CUDA_SUCCESS) goto fail;
    if ((rc = p_cuMemAlloc(&d_sc, (size_t)max_chunk * sizeof(float))) != CUDA_SUCCESS) goto fail;
    if ((rc = p_cuMemAlloc(&d_endi, (size_t)max_chunk * sizeof(int32_t))) != CUDA_SUCCESS) goto fail;
    if ((rc = p_cuMemAlloc(&d_endk, (size_t)max_chunk * sizeof(int32_t))) != CUDA_SUCCESS) goto fail;

    for (int32_t base = 0; base < n_seqs; base += max_chunk) {
        int32_t chunk = n_seqs - base;
        if (chunk > max_chunk) chunk = max_chunk;

        if ((rc = p_cuMemcpyHtoD(d_off, seq_offsets + base, (size_t)chunk * sizeof(int32_t))) != CUDA_SUCCESS) goto fail;
        if ((rc = p_cuMemcpyHtoD(d_len, seq_lengths + base, (size_t)chunk * sizeof(int32_t))) != CUDA_SUCCESS) goto fail;

        unsigned int threads = 128;
        unsigned int blocks = ((unsigned int)chunk + threads - 1) / threads;
        void *args[] = {
            &m_len, &k_alpha, &chunk,
            &d_seq, &d_off, &d_len,
            &d_t_mm, &d_t_im, &d_t_dm, &d_t_mi, &d_t_ii, &d_t_md, &d_t_dd,
            &d_em, &d_ei, &entry_bias,
            &d_ws, &d_sc, &d_endi, &d_endk
        };
        if ((rc = p_cuLaunchKernel(g_kern_viterbi, blocks, 1, 1, threads, 1, 1, 0, NULL, args, NULL)) != CUDA_SUCCESS) goto fail;
        if ((rc = p_cuCtxSynchronize()) != CUDA_SUCCESS) goto fail;

        if ((rc = p_cuMemcpyDtoH(scores_out + base, d_sc, (size_t)chunk * sizeof(float))) != CUDA_SUCCESS) goto fail;
        if ((rc = p_cuMemcpyDtoH(end_i_out + base, d_endi, (size_t)chunk * sizeof(int32_t))) != CUDA_SUCCESS) goto fail;
        if ((rc = p_cuMemcpyDtoH(end_k_out + base, d_endk, (size_t)chunk * sizeof(int32_t))) != CUDA_SUCCESS) goto fail;
    }

    p_cuMemFree(d_t_mm); p_cuMemFree(d_t_im); p_cuMemFree(d_t_dm);
    p_cuMemFree(d_t_mi); p_cuMemFree(d_t_ii); p_cuMemFree(d_t_md); p_cuMemFree(d_t_dd);
    p_cuMemFree(d_em); p_cuMemFree(d_ei);
    p_cuMemFree(d_seq); p_cuMemFree(d_off); p_cuMemFree(d_len);
    p_cuMemFree(d_ws); p_cuMemFree(d_sc); p_cuMemFree(d_endi); p_cuMemFree(d_endk);
    return 0;

fail:
    set_err("CUDA viterbi_batch execution error", rc);
    if (d_t_mm) p_cuMemFree(d_t_mm);
    if (d_t_im) p_cuMemFree(d_t_im);
    if (d_t_dm) p_cuMemFree(d_t_dm);
    if (d_t_mi) p_cuMemFree(d_t_mi);
    if (d_t_ii) p_cuMemFree(d_t_ii);
    if (d_t_md) p_cuMemFree(d_t_md);
    if (d_t_dd) p_cuMemFree(d_t_dd);
    if (d_em) p_cuMemFree(d_em);
    if (d_ei) p_cuMemFree(d_ei);
    if (d_seq) p_cuMemFree(d_seq);
    if (d_off) p_cuMemFree(d_off);
    if (d_len) p_cuMemFree(d_len);
    if (d_ws) p_cuMemFree(d_ws);
    if (d_sc) p_cuMemFree(d_sc);
    if (d_endi) p_cuMemFree(d_endi);
    if (d_endk) p_cuMemFree(d_endk);
    return -1;
}
