#include <cuda_runtime.h>
#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include "mb2_math.h"

#ifndef MB2_CUDA_FLAVOR
#define MB2_CUDA_FLAVOR "cuda"
#endif

#define MB2_API extern "C" __attribute__((visibility("default")))

struct Mb2GpuDeviceInfo {
    char name[128];
    int32_t cc_major;
    int32_t cc_minor;
    int32_t sms;
    int32_t runtime_ver;
    int32_t driver_ver;
    uint64_t total_mem;
    uint64_t free_mem;
};

struct Mb2GpuParams {
    uint32_t n_contigs;
    uint32_t n_samples;
    uint32_t max_edges;
    uint32_t min_score_u32;
    float min_p_tnf_user;
    float min_p_tnf_prefilter;
    float min_cv;
    float w_abd;
};

static constexpr int TNF_U32_WORDS = 68;
static constexpr int TNF_PAD_WORDS = 80;
static constexpr int TILE_J = 64;
static constexpr int BLOCK_THREADS = 128;

__device__ __forceinline__ int32_t dist_sq_packed68(const uint32_t* a, const uint32_t* b) {
    int32_t acc = 0;
#pragma unroll 4
    for (int k = 0; k < TNF_U32_WORDS; ++k) {
        uint32_t va = a[k];
        uint32_t vb = b[k];
        int32_t a0 = (int16_t)(va & 0xFFFFu);
        int32_t a1 = (int16_t)(va >> 16);
        int32_t b0 = (int16_t)(vb & 0xFFFFu);
        int32_t b1 = (int16_t)(vb >> 16);
        int32_t d0 = a0 - b0;
        int32_t d1 = a1 - b1;
        acc += d0 * d0 + d1 * d1;
    }
    return acc;
}

__device__ __forceinline__ float gpu_tighten_prefilter(
    uint32_t heap_min_score,
    uint16_t best_tnf_u16,
    float init_pref_mult,
    float w_abd
) {
    if (best_tnf_u16 < 60000u || heap_min_score == 0u) {
        return init_pref_mult;
    }
    float min_p_comp = (float)heap_min_score * 1.0e-6f;
    float min_p_tnf_heap = (w_abd <= 0.0f)
        ? min_p_comp
        : mb2_exp_rn(mb2_log_rn(min_p_comp) / (1.0f - w_abd));
    float best_p = (float)best_tnf_u16 * (1.0f / 65535.0f);
    float eff_p = (min_p_tnf_heap < best_p) ? min_p_tnf_heap : best_p;
    float m = mb2_tnf_prefilter_mult(eff_p);
    return (m < init_pref_mult) ? m : init_pref_mult;
}

/* Coalesced strided min-heap push: heap[pos * stride + i] gives 100% coalesced warp memory access! */
__device__ __forceinline__ void gpu_topk_push_strided(
    uint32_t* __restrict__ heap_nbr,
    uint32_t* __restrict__ heap_score,
    uint16_t* __restrict__ heap_ptnf,
    size_t stride,
    uint32_t col,
    uint32_t* heap_len,
    uint32_t max_edges,
    uint32_t nbr,
    uint32_t score,
    uint16_t ptnf_u16
) {
    uint32_t len = *heap_len;
    if (max_edges == 0) return;
    if (len < max_edges) {
        uint32_t pos = len;
        *heap_len = len + 1;
        while (pos > 0) {
            uint32_t parent = (pos - 1) >> 1;
            size_t pidx = (size_t)parent * stride + col;
            uint32_t ps = heap_score[pidx];
            uint32_t pn = heap_nbr[pidx];
            if (mb2_edge_worse(score, nbr, ps, pn)) {
                size_t cidx = (size_t)pos * stride + col;
                heap_nbr[cidx] = pn;
                heap_score[cidx] = ps;
                heap_ptnf[cidx] = heap_ptnf[pidx];
                pos = parent;
            } else {
                break;
            }
        }
        size_t widx = (size_t)pos * stride + col;
        heap_nbr[widx] = nbr;
        heap_score[widx] = score;
        heap_ptnf[widx] = ptnf_u16;
    } else {
        uint32_t r_sc = heap_score[col];
        uint32_t r_nb = heap_nbr[col];
        if (mb2_edge_worse(r_sc, r_nb, score, nbr)) {
            uint32_t pos = 0;
            for (;;) {
                uint32_t left = (pos << 1) + 1;
                if (left >= max_edges) break;
                uint32_t right = left + 1;
                uint32_t worst = left;
                size_t lidx = (size_t)left * stride + col;
                uint32_t ws = heap_score[lidx];
                uint32_t wn = heap_nbr[lidx];
                if (right < max_edges) {
                    size_t ridx = (size_t)right * stride + col;
                    uint32_t rs = heap_score[ridx];
                    uint32_t rn = heap_nbr[ridx];
                    if (mb2_edge_worse(rs, rn, ws, wn)) {
                        worst = right;
                        ws = rs;
                        wn = rn;
                    }
                }
                if (mb2_edge_worse(ws, wn, score, nbr)) {
                    size_t cidx = (size_t)pos * stride + col;
                    size_t widx = (size_t)worst * stride + col;
                    heap_nbr[cidx] = wn;
                    heap_score[cidx] = ws;
                    heap_ptnf[cidx] = heap_ptnf[widx];
                    pos = worst;
                } else {
                    break;
                }
            }
            size_t fidx = (size_t)pos * stride + col;
            heap_nbr[fidx] = nbr;
            heap_score[fidx] = score;
            heap_ptnf[fidx] = ptnf_u16;
        }
    }
}

__global__ void kernel_knn_graph(
    const uint32_t* __restrict__ tnf_u32,
    const float* __restrict__ inv_len,
    const float* __restrict__ abd_mean,
    const float* __restrict__ abd_var,
    Mb2GpuParams p,
    float init_pref_mult,
    uint32_t* __restrict__ soa_nbr,
    uint32_t* __restrict__ soa_score,
    uint16_t* __restrict__ soa_ptnf,
    uint32_t* __restrict__ out_deg,
    uint16_t* __restrict__ out_best_tnf
) {
    __shared__ uint32_t s_tnf[TILE_J][TNF_U32_WORDS];
    __shared__ float s_inv[TILE_J];

    const uint32_t tid = threadIdx.x;
    const uint32_t i = blockIdx.x * BLOCK_THREADS + tid;
    const uint32_t n = p.n_contigs;
    const uint32_t max_e = p.max_edges;

    uint32_t my_tnf[TNF_U32_WORDS];
    float ili = 0.0f;
    uint32_t h_len = 0;
    uint16_t best_pt = 0;
    float cur_pref = init_pref_mult;
    uint32_t last_floor = 0;

    if (i < n) {
        const uint32_t* ti = tnf_u32 + (size_t)i * TNF_PAD_WORDS;
        for (int k = 0; k < TNF_U32_WORDS; ++k) {
            my_tnf[k] = ti[k];
        }
        ili = inv_len[i];
    }

    for (uint32_t j_base = 0; j_base < n; j_base += TILE_J) {
        uint32_t tile_cnt = (j_base + TILE_J <= n) ? TILE_J : (n - j_base);

        uint32_t total_words = tile_cnt * TNF_U32_WORDS;
        for (uint32_t idx = tid; idx < total_words; idx += BLOCK_THREADS) {
            uint32_t jj = idx / TNF_U32_WORDS;
            uint32_t ww = idx - jj * TNF_U32_WORDS;
            s_tnf[jj][ww] = tnf_u32[(size_t)(j_base + jj) * TNF_PAD_WORDS + ww];
        }
        if (tid < tile_cnt) {
            s_inv[tid] = inv_len[j_base + tid];
        }
        __syncthreads();

        if (i < n) {
            for (uint32_t jj = 0; jj < tile_cnt; ++jj) {
                uint32_t j = j_base + jj;
                if (j == i) continue;
                int32_t dsq = dist_sq_packed68(my_tnf, s_tnf[jj]);
                float inv_sum = ili + s_inv[jj];
                float base_var = MB2_TNF_BIO_VAR + MB2_TNF_LEN_COEFF * inv_sum;
                if ((float)dsq > cur_pref * base_var) {
                    if (best_pt < 60000u) {
                        float p_tnf = mb2_tnf_prob_from_sq(dsq, inv_sum);
                        uint16_t pt16 = (uint16_t)(p_tnf * 65535.0f + 0.5f);
                        if (pt16 > best_pt) best_pt = pt16;
                    }
                    continue;
                }
                float p_tnf = mb2_tnf_prob_from_sq(dsq, inv_sum);
                uint16_t pt16 = (uint16_t)(p_tnf * 65535.0f + 0.5f);
                if (pt16 > best_pt) best_pt = pt16;
                if (p_tnf < p.min_p_tnf_user) continue;

                float p_abd = 1.0f;
                if (p.n_samples > 0) {
                    size_t off_i = (size_t)i * (size_t)p.n_samples;
                    size_t off_j = (size_t)j * (size_t)p.n_samples;
                    p_abd = mb2_abd_prob(
                        abd_mean + off_i,
                        abd_var + off_i,
                        abd_mean + off_j,
                        abd_var + off_j,
                        p.n_samples,
                        p.min_cv
                    );
                }
                uint32_t score = mb2_composite_score_u32(p_tnf, p_abd, p.w_abd);
                if (score >= p.min_score_u32) {
                    gpu_topk_push_strided(
                        soa_nbr, soa_score, soa_ptnf, (size_t)n, i,
                        &h_len, max_e, j, score, pt16
                    );
                    if (h_len == max_e) {
                        uint32_t floor_sc = soa_score[i];
                        if (floor_sc > last_floor) {
                            last_floor = floor_sc;
                            cur_pref = gpu_tighten_prefilter(floor_sc, best_pt, init_pref_mult, p.w_abd);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    if (i < n) {
        out_deg[i] = h_len;
        out_best_tnf[i] = best_pt;
    }
}

__global__ void kernel_transpose_knn(
    uint32_t n,
    uint32_t max_e,
    const uint32_t* __restrict__ deg,
    const uint32_t* __restrict__ soa_nbr,
    const uint32_t* __restrict__ soa_score,
    const uint16_t* __restrict__ soa_ptnf,
    uint32_t* __restrict__ aos_nbr,
    uint32_t* __restrict__ aos_score,
    uint16_t* __restrict__ aos_ptnf
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint32_t d = deg[i];
    size_t dst_base = (size_t)i * (size_t)max_e;
    for (uint32_t k = 0; k < d; ++k) {
        size_t src = (size_t)k * (size_t)n + i;
        aos_nbr[dst_base + k] = soa_nbr[src];
        aos_score[dst_base + k] = soa_score[src];
        aos_ptnf[dst_base + k] = soa_ptnf[src];
    }
}

MB2_API const char* mb2_cuda_flavor(void) {
    return MB2_CUDA_FLAVOR;
}

MB2_API int32_t mb2_cuda_device_count(int32_t* out_count) {
    int c = 0;
    cudaError_t err = cudaGetDeviceCount(&c);
    if (err != cudaSuccess) {
        *out_count = 0;
        return (int32_t)err;
    }
    *out_count = c;
    return 0;
}

MB2_API int32_t mb2_cuda_device_info(int32_t dev, Mb2GpuDeviceInfo* out_info) {
    if (!out_info) return -1;
    memset(out_info, 0, sizeof(*out_info));
    cudaDeviceProp prop;
    cudaError_t err = cudaGetDeviceProperties(&prop, dev);
    if (err != cudaSuccess) return (int32_t)err;
    strncpy(out_info->name, prop.name, sizeof(out_info->name) - 1);
    out_info->cc_major = prop.major;
    out_info->cc_minor = prop.minor;
    out_info->sms = prop.multiProcessorCount;
    out_info->total_mem = (uint64_t)prop.totalGlobalMem;
    int rt = 0, dr = 0;
    cudaRuntimeGetVersion(&rt);
    cudaDriverGetVersion(&dr);
    out_info->runtime_ver = rt;
    out_info->driver_ver = dr;
    if (cudaSetDevice(dev) == cudaSuccess) {
        size_t fm = 0, tm = 0;
        if (cudaMemGetInfo(&fm, &tm) == cudaSuccess) {
            out_info->free_mem = (uint64_t)fm;
        }
    }
    return 0;
}

MB2_API int32_t mb2_cuda_build_knn(
    int32_t dev,
    const int16_t* h_tnf_q14,
    const float* h_inv_len,
    const float* h_abd_mean,
    const float* h_abd_var,
    const Mb2GpuParams* p,
    uint32_t* h_out_nbr,
    uint32_t* h_out_score,
    uint16_t* h_out_ptnf,
    uint32_t* h_out_deg,
    uint16_t* h_out_best_tnf
) {
    if (!p || p->n_contigs == 0) return 0;
    cudaError_t err = cudaSetDevice(dev);
    if (err != cudaSuccess) return (int32_t)err;

    const size_t n = (size_t)p->n_contigs;
    const size_t m = (size_t)p->n_samples;
    const size_t max_e = (size_t)p->max_edges;

    const size_t bytes_tnf = n * MB2_TNF_PAD * sizeof(int16_t);
    const size_t bytes_inv = n * sizeof(float);
    const size_t bytes_abd = n * m * sizeof(float);
    const size_t bytes_nbr = n * max_e * sizeof(uint32_t);
    const size_t bytes_sc = n * max_e * sizeof(uint32_t);
    const size_t bytes_pt = n * max_e * sizeof(uint16_t);
    const size_t bytes_deg = n * sizeof(uint32_t);
    const size_t bytes_best = n * sizeof(uint16_t);

    uint32_t* d_tnf = nullptr;
    float* d_inv = nullptr;
    float* d_mean = nullptr;
    float* d_var = nullptr;
    uint32_t* d_soa_nbr = nullptr;
    uint32_t* d_soa_sc = nullptr;
    uint16_t* d_soa_pt = nullptr;
    uint32_t* d_aos_nbr = nullptr;
    uint32_t* d_aos_sc = nullptr;
    uint16_t* d_aos_pt = nullptr;
    uint32_t* d_deg = nullptr;
    uint16_t* d_best = nullptr;

    #define CUDA_CHECK_CLEANUP(call) do { err = (call); if (err != cudaSuccess) goto cleanup; } while (0)

    CUDA_CHECK_CLEANUP(cudaMalloc(&d_tnf, bytes_tnf));
    CUDA_CHECK_CLEANUP(cudaMalloc(&d_inv, bytes_inv));
    if (bytes_abd > 0) {
        CUDA_CHECK_CLEANUP(cudaMalloc(&d_mean, bytes_abd));
        CUDA_CHECK_CLEANUP(cudaMalloc(&d_var, bytes_abd));
    }
    CUDA_CHECK_CLEANUP(cudaMalloc(&d_soa_nbr, bytes_nbr > 0 ? bytes_nbr : 4));
    CUDA_CHECK_CLEANUP(cudaMalloc(&d_soa_sc, bytes_sc > 0 ? bytes_sc : 4));
    CUDA_CHECK_CLEANUP(cudaMalloc(&d_soa_pt, bytes_pt > 0 ? bytes_pt : 4));
    CUDA_CHECK_CLEANUP(cudaMalloc(&d_aos_nbr, bytes_nbr > 0 ? bytes_nbr : 4));
    CUDA_CHECK_CLEANUP(cudaMalloc(&d_aos_sc, bytes_sc > 0 ? bytes_sc : 4));
    CUDA_CHECK_CLEANUP(cudaMalloc(&d_aos_pt, bytes_pt > 0 ? bytes_pt : 4));
    CUDA_CHECK_CLEANUP(cudaMalloc(&d_deg, bytes_deg));
    CUDA_CHECK_CLEANUP(cudaMalloc(&d_best, bytes_best));

    CUDA_CHECK_CLEANUP(cudaMemcpy(d_tnf, h_tnf_q14, bytes_tnf, cudaMemcpyHostToDevice));
    CUDA_CHECK_CLEANUP(cudaMemcpy(d_inv, h_inv_len, bytes_inv, cudaMemcpyHostToDevice));
    if (bytes_abd > 0) {
        CUDA_CHECK_CLEANUP(cudaMemcpy(d_mean, h_abd_mean, bytes_abd, cudaMemcpyHostToDevice));
        CUDA_CHECK_CLEANUP(cudaMemcpy(d_var, h_abd_var, bytes_abd, cudaMemcpyHostToDevice));
    }

    {
        float pref_mult = mb2_tnf_prefilter_mult(p->min_p_tnf_prefilter);
        uint32_t blocks = (uint32_t)((n + BLOCK_THREADS - 1) / BLOCK_THREADS);
        kernel_knn_graph<<<blocks, BLOCK_THREADS>>>(
            d_tnf, d_inv, d_mean, d_var, *p, pref_mult,
            d_soa_nbr, d_soa_sc, d_soa_pt, d_deg, d_best
        );
        CUDA_CHECK_CLEANUP(cudaGetLastError());
        kernel_transpose_knn<<<blocks, BLOCK_THREADS>>>(
            (uint32_t)n, (uint32_t)max_e, d_deg,
            d_soa_nbr, d_soa_sc, d_soa_pt,
            d_aos_nbr, d_aos_sc, d_aos_pt
        );
        CUDA_CHECK_CLEANUP(cudaGetLastError());
        CUDA_CHECK_CLEANUP(cudaDeviceSynchronize());
    }

    if (bytes_nbr > 0) {
        CUDA_CHECK_CLEANUP(cudaMemcpy(h_out_nbr, d_aos_nbr, bytes_nbr, cudaMemcpyDeviceToHost));
        CUDA_CHECK_CLEANUP(cudaMemcpy(h_out_score, d_aos_sc, bytes_sc, cudaMemcpyDeviceToHost));
        CUDA_CHECK_CLEANUP(cudaMemcpy(h_out_ptnf, d_aos_pt, bytes_pt, cudaMemcpyDeviceToHost));
    }
    CUDA_CHECK_CLEANUP(cudaMemcpy(h_out_deg, d_deg, bytes_deg, cudaMemcpyDeviceToHost));
    CUDA_CHECK_CLEANUP(cudaMemcpy(h_out_best_tnf, d_best, bytes_best, cudaMemcpyDeviceToHost));

cleanup:
    if (d_tnf) cudaFree(d_tnf);
    if (d_inv) cudaFree(d_inv);
    if (d_mean) cudaFree(d_mean);
    if (d_var) cudaFree(d_var);
    if (d_soa_nbr) cudaFree(d_soa_nbr);
    if (d_soa_sc) cudaFree(d_soa_sc);
    if (d_soa_pt) cudaFree(d_soa_pt);
    if (d_aos_nbr) cudaFree(d_aos_nbr);
    if (d_aos_sc) cudaFree(d_aos_sc);
    if (d_aos_pt) cudaFree(d_aos_pt);
    if (d_deg) cudaFree(d_deg);
    if (d_best) cudaFree(d_best);
    #undef CUDA_CHECK_CLEANUP
    return (int32_t)err;
}
