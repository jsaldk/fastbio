// fasttree-fast CUDA offload: batched sequence-vs-sequence distances for the
// top-hits seed scans. Results are bit-identical to profile::seq_dist (FastTree
// SeqDist): n_use counts positions where neither code is NOCODE, top is summed
// over positions in position order with plain double adds (built with
// -fmad=false; adds only, no contraction possible), dist = top/n_use (IEEE
// division) or 1.0 when n_use == 0.
//
// C ABI (loaded with dlopen by src/gpu.rs):
//   int  ftc_abi_version(void)
//   int  ftc_init(int want_device, char *name_out, int name_len)
//   int  ftc_upload_seqs(const unsigned char *codes, int n_seq, int n_pos,
//                        const double *dist /* 20x20 row-major or NULL */, int n_codes)
//   int  ftc_seq_dist_rows(const int *seeds, int n_seeds, double *out_dist, double *out_weight)
//   int  ftc_seq_dist_block(const int *rows, int n_rows, const int *cols, int n_cols, double *out_dist, double *out_weight)
//   const char *ftc_last_error(void)
//   void ftc_shutdown(void)
// All return 0 on success, <0 on failure (message in ftc_last_error()).
// Licence: GPL-2.0-or-later (derived from FastTree 2.1.8).

#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define FTC_ABI_VERSION 2
#define NOCODE 127
#define MAXCODES 20
#define THREADS 256
#define SPT 8          /* seeds per thread (register blocking) */
#define TILE 2048      /* positions per shared-memory tile (multiple of 4) */

static char g_err[512];
static int g_dev = -1;
static int g_n_seq = 0, g_n_pos4 = 0, g_has_dmat = 0;
static uint32_t *d_codesT = 0;   /* [n_pos4/4][n_seq] words, 4 consecutive positions per word */
static uint8_t *d_codesR = 0;    /* [n_seq][n_pos4] row-major (seed rows) */
static double *d_dmat = 0;       /* MAXCODES*MAXCODES */
static int *d_seeds = 0;
static int d_seeds_cap = 0;
static double *d_out = 0;        /* 2 * cap_rows * n_seq */
static size_t d_out_cap = 0;
static double *h_pin = 0;        /* pinned staging */
static size_t h_pin_cap = 0;
static cudaStream_t g_stream = 0;

namespace {
int *sh_cols, *sh_counts;
double *sh_input;
int sh_np, sh_boot, sh_capacity;

// Always release every allocation, even if an earlier cudaFree failed.
// The caller reports the original error when unwinding a partial begin.
cudaError_t free_sh() {
    cudaError_t first = cudaSuccess;
    auto release = [&first](auto *&p) {
        if (!p) return;
        const cudaError_t rc = cudaFree(p);
        p = nullptr;
        if (first == cudaSuccess) first = rc;
    };
    release(sh_counts);
    release(sh_input);
    release(sh_cols);
    sh_np = sh_boot = sh_capacity = 0;
    return first;
}
}

static int fail(const char *what, cudaError_t e) {
    snprintf(g_err, sizeof g_err, "%s: %s (%s)", what, cudaGetErrorString(e), cudaGetErrorName(e));
    return -2;
}
#define CK(call) do { cudaError_t _e = (call); if (_e != cudaSuccess) return fail(#call, _e); } while (0)

/* out[s][j] = seq_dist(seeds[s], J(j)) for s < n_seeds, j < n_out, where J(j) = j (all sequences,
   read from the word-interleaved transpose, coalesced) or, with GATHER, J(j) = cols[j] (read from the
   row-major copy). Each thread keeps SPT seeds in registers; the seed codes are staged in shared memory. */
template <bool DM, bool GATHER>
__global__ void __launch_bounds__(THREADS)
k_seq_dist(const uint32_t *__restrict__ codesT, const uint8_t *__restrict__ codesR,
           int n_seq, int n_pos4, const int *__restrict__ seeds, int n_seeds,
           const int *__restrict__ cols, int n_out,
           const double *__restrict__ dmat_g, double *__restrict__ out_dist, double *__restrict__ out_w) {
    __shared__ double tab[MAXCODES * MAXCODES];
    __shared__ __align__(16) uint8_t sc[SPT * TILE];
    const int j = blockIdx.x * THREADS + threadIdx.x;
    const int s0 = blockIdx.y * SPT;
    if (DM) {
        for (int t = threadIdx.x; t < MAXCODES * MAXCODES; t += THREADS) tab[t] = dmat_g[t];
    }
    int seed[SPT];
#pragma unroll
    for (int s = 0; s < SPT; s++) seed[s] = seeds[min(s0 + s, n_seeds - 1)];

    double top[SPT];
    int nuse[SPT], ndiff[SPT];
#pragma unroll
    for (int s = 0; s < SPT; s++) { top[s] = 0.0; nuse[s] = 0; ndiff[s] = 0; }

    const bool active = j < n_out;
    const size_t stride = GATHER ? 1 : (size_t)n_seq;
    const uint32_t *colbase = 0;
    if (active) colbase = GATHER ? (const uint32_t *)(codesR + (size_t)cols[j] * n_pos4) : codesT + j;
    for (int p0 = 0; p0 < n_pos4; p0 += TILE) {
        const int len = min(TILE, n_pos4 - p0); /* multiple of 4 */
        __syncthreads();
        const int words = len >> 2;
        for (int t = threadIdx.x; t < SPT * words; t += THREADS) {
            const int s = t / words, w = t - s * words;
            ((uint32_t *)(sc + s * TILE))[w] =
                *(const uint32_t *)(codesR + (size_t)seed[s] * n_pos4 + p0 + 4 * w);
        }
        __syncthreads();
        if (active) {
            const uint32_t *col = colbase + (size_t)(p0 >> 2) * stride;
            for (int w = 0; w < words; w++) {
                const uint32_t cjw = __ldg(col + (size_t)w * stride);
#pragma unroll
                for (int b = 0; b < 4; b++) {
                    const int cj = (cjw >> (8 * b)) & 0xff;
                    if (cj == NOCODE) continue;
#pragma unroll
                    for (int s = 0; s < SPT; s++) {
                        const int cs = sc[s * TILE + 4 * w + b];
                        if (cs != NOCODE) {
                            nuse[s]++;
                            if (DM) top[s] = __dadd_rn(top[s], tab[cs * MAXCODES + cj]);
                            else ndiff[s] += (cs != cj);
                        }
                    }
                }
            }
        }
    }
    if (!active) return;
#pragma unroll
    for (int s = 0; s < SPT; s++) {
        if (s0 + s >= n_seeds) break;
        const double t = DM ? top[s] : (double)ndiff[s];
        const size_t o = (size_t)(s0 + s) * n_out + j;
        out_w[o] = (double)nuse[s];
        out_dist[o] = nuse[s] > 0 ? __ddiv_rn(t, (double)nuse[s]) : 1.0;
    }
}

static void free_seqs(void) {
    if (d_codesT) cudaFree(d_codesT);
    if (d_codesR) cudaFree(d_codesR);
    if (d_dmat) cudaFree(d_dmat);
    d_codesT = 0; d_codesR = 0; d_dmat = 0;
    g_n_seq = g_n_pos4 = 0;
}

extern "C" {

__attribute__((visibility("default"))) int ftc_abi_version(void) { return FTC_ABI_VERSION; }

__attribute__((visibility("default"))) const char *ftc_last_error(void) { return g_err; }

__attribute__((visibility("default"))) int ftc_init(int want_device, char *name_out, int name_len) {
    g_err[0] = 0;
    int n = 0;
    cudaError_t e = cudaGetDeviceCount(&n);
    if (e != cudaSuccess) { fail("cudaGetDeviceCount", e); return -1; }
    if (n <= 0) { snprintf(g_err, sizeof g_err, "no CUDA devices visible"); return -1; }
    int dev = want_device < 0 ? 0 : want_device;
    if (dev >= n) { snprintf(g_err, sizeof g_err, "device %d requested but only %d visible", dev, n); return -1; }
    CK(cudaSetDevice(dev));
    cudaDeviceProp prop;
    CK(cudaGetDeviceProperties(&prop, dev));
    CK(cudaFree(0)); /* create the context now; fails here if the arch has no kernel image */
    CK(cudaStreamCreateWithFlags(&g_stream, cudaStreamNonBlocking));
    /* probe that a kernel image for this arch exists */
    cudaFuncAttributes fa;
    CK(cudaFuncGetAttributes(&fa, k_seq_dist<true, false>));
    g_dev = dev;
    if (name_out && name_len > 0) {
        snprintf(name_out, (size_t)name_len, "%s (sm_%d%d, %.1f GiB, binary sm_%d ptx %d)", prop.name, prop.major,
                 prop.minor, prop.totalGlobalMem / 1073741824.0, fa.binaryVersion, fa.ptxVersion);
    }
    return 0;
}

__attribute__((visibility("default"))) int ftc_upload_seqs(const unsigned char *codes, int n_seq, int n_pos,
                                                           const double *dist, int n_codes) {
    if (g_dev < 0) { snprintf(g_err, sizeof g_err, "ftc_init not called"); return -1; }
    if (n_seq <= 0 || n_pos <= 0 || n_codes <= 0 || n_codes > MAXCODES) {
        snprintf(g_err, sizeof g_err, "bad sizes n_seq=%d n_pos=%d n_codes=%d", n_seq, n_pos, n_codes);
        return -1;
    }
    for (size_t i = 0; i < (size_t)n_seq * n_pos; i++) {
        if (codes[i] != NOCODE && codes[i] >= n_codes) {
            snprintf(g_err, sizeof g_err, "code %d at seq %zu pos %zu out of range (n_codes=%d)", codes[i],
                     i / n_pos, i % n_pos, n_codes);
            return -1;
        }
    }
    free_seqs();
    const int n_pos4 = (n_pos + 3) & ~3;
    const size_t bytes = (size_t)n_seq * n_pos4;
    uint8_t *hR = (uint8_t *)malloc(bytes), *hT = (uint8_t *)malloc(bytes);
    if (!hR || !hT) {
        free(hR);
        free(hT);
        snprintf(g_err, sizeof g_err, "host malloc of %zu bytes failed", bytes);
        return -3;
    }
    for (int i = 0; i < n_seq; i++) {
        memcpy(hR + (size_t)i * n_pos4, codes + (size_t)i * n_pos, n_pos);
        memset(hR + (size_t)i * n_pos4 + n_pos, NOCODE, n_pos4 - n_pos);
    }
    /* word-interleaved transpose: word (g, j) = positions 4g..4g+3 of sequence j */
    for (int g = 0; g < n_pos4 / 4; g++)
        for (int i = 0; i < n_seq; i++)
            memcpy(hT + ((size_t)g * n_seq + i) * 4, hR + (size_t)i * n_pos4 + 4 * g, 4);
    int rc = 0;
    cudaError_t e;
    if ((e = cudaMalloc(&d_codesR, bytes)) != cudaSuccess) rc = fail("cudaMalloc(codesR)", e);
    else if ((e = cudaMalloc(&d_codesT, bytes)) != cudaSuccess) rc = fail("cudaMalloc(codesT)", e);
    else if ((e = cudaMemcpy(d_codesR, hR, bytes, cudaMemcpyHostToDevice)) != cudaSuccess) rc = fail("cudaMemcpy(codesR)", e);
    else if ((e = cudaMemcpy(d_codesT, hT, bytes, cudaMemcpyHostToDevice)) != cudaSuccess) rc = fail("cudaMemcpy(codesT)", e);
    free(hR);
    free(hT);
    if (rc) { free_seqs(); return rc; }
    g_has_dmat = dist != 0;
    if (g_has_dmat) {
        CK(cudaMalloc(&d_dmat, sizeof(double) * MAXCODES * MAXCODES));
        CK(cudaMemcpy(d_dmat, dist, sizeof(double) * MAXCODES * MAXCODES, cudaMemcpyHostToDevice));
    }
    g_n_seq = n_seq;
    g_n_pos4 = n_pos4;
    return 0;
}

static int seq_dist_impl(const int *seeds, int n_seeds, const int *cols, int n_cols, double *out_dist,
                         double *out_weight) {
    if (g_n_seq <= 0) { snprintf(g_err, sizeof g_err, "ftc_upload_seqs not called"); return -1; }
    if (n_seeds <= 0 || n_cols <= 0) return 0;
    for (int i = 0; i < n_seeds; i++)
        if (seeds[i] < 0 || seeds[i] >= g_n_seq) {
            snprintf(g_err, sizeof g_err, "seed %d out of range", seeds[i]);
            return -1;
        }
    if (cols)
        for (int i = 0; i < n_cols; i++)
            if (cols[i] < 0 || cols[i] >= g_n_seq) {
                snprintf(g_err, sizeof g_err, "column %d out of range", cols[i]);
                return -1;
            }
    const int n_idx = n_seeds + (cols ? n_cols : 0);
    if (n_idx > d_seeds_cap) {
        if (d_seeds) cudaFree(d_seeds);
        d_seeds = 0;
        CK(cudaMalloc(&d_seeds, sizeof(int) * n_idx));
        d_seeds_cap = n_idx;
    }
    const size_t per = (size_t)n_seeds * n_cols;
    if (2 * per > d_out_cap) {
        if (d_out) cudaFree(d_out);
        d_out = 0;
        CK(cudaMalloc(&d_out, sizeof(double) * 2 * per));
        d_out_cap = 2 * per;
    }
    if (2 * per > h_pin_cap) {
        if (h_pin) cudaFreeHost(h_pin);
        h_pin = 0;
        CK(cudaMallocHost(&h_pin, sizeof(double) * 2 * per));
        h_pin_cap = 2 * per;
    }
    /* stage indices through the pinned buffer so the H2D copy is truly async */
    int *h_idx = (int *)h_pin;
    if ((size_t)n_idx * sizeof(int) > 2 * per * sizeof(double)) {
        snprintf(g_err, sizeof g_err, "index staging overflow");
        return -1;
    }
    memcpy(h_idx, seeds, sizeof(int) * n_seeds);
    if (cols) memcpy(h_idx + n_seeds, cols, sizeof(int) * n_cols);
    CK(cudaMemcpyAsync(d_seeds, h_idx, sizeof(int) * n_idx, cudaMemcpyHostToDevice, g_stream));
    dim3 grid((n_cols + THREADS - 1) / THREADS, (n_seeds + SPT - 1) / SPT);
    if (grid.y > 65535) { snprintf(g_err, sizeof g_err, "too many seeds per call (%d)", n_seeds); return -1; }
    const int *d_cols = d_seeds + n_seeds;
#define LAUNCH(DM, G) k_seq_dist<DM, G><<<grid, THREADS, 0, g_stream>>>(d_codesT, d_codesR, g_n_seq, g_n_pos4, \
        d_seeds, n_seeds, d_cols, n_cols, DM ? d_dmat : 0, d_out, d_out + per)
    if (g_has_dmat) { if (cols) LAUNCH(true, true); else LAUNCH(true, false); }
    else { if (cols) LAUNCH(false, true); else LAUNCH(false, false); }
#undef LAUNCH
    CK(cudaGetLastError());
    CK(cudaMemcpyAsync(h_pin, d_out, sizeof(double) * 2 * per, cudaMemcpyDeviceToHost, g_stream));
    CK(cudaStreamSynchronize(g_stream));
    memcpy(out_dist, h_pin, sizeof(double) * per);
    memcpy(out_weight, h_pin + per, sizeof(double) * per);
    return 0;
}

/* out[k * n_seq + j] = seq_dist(seeds[k], j) for every uploaded sequence j */
__attribute__((visibility("default"))) int ftc_seq_dist_rows(const int *seeds, int n_seeds, double *out_dist,
                                                             double *out_weight) {
    return seq_dist_impl(seeds, n_seeds, 0, g_n_seq, out_dist, out_weight);
}

/* out[r * n_cols + c] = seq_dist(rows[r], cols[c]) */
__attribute__((visibility("default"))) int ftc_seq_dist_block(const int *rows, int n_rows, const int *cols,
                                                              int n_cols, double *out_dist, double *out_weight) {
    if (!cols) { snprintf(g_err, sizeof g_err, "ftc_seq_dist_block: cols is NULL"); return -1; }
    return seq_dist_impl(rows, n_rows, cols, n_cols, out_dist, out_weight);
}

__attribute__((visibility("default"))) void ftc_shutdown(void) {
    free_sh();
    free_seqs();
    if (d_seeds) cudaFree(d_seeds);
    if (d_out) cudaFree(d_out);
    if (h_pin) cudaFreeHost(h_pin);
    if (g_stream) cudaStreamDestroy(g_stream);
    d_seeds = 0; d_seeds_cap = 0; d_out = 0; d_out_cap = 0; h_pin = 0; h_pin_cap = 0; g_stream = 0;
    g_dev = -1;
}

} /* extern "C" */

// Optional ABI-2 extension for ML split support. The Rust session holds the
// loader mutex from begin to end. Only a single alignment uses this workspace.
#include "ft_sh.cuh"
namespace {
constexpr int SH_THREADS = 128;

__global__ void k_sh_votes(const int *__restrict__ col,
                           const double *__restrict__ input,
                           int *__restrict__ counts, int np, int nboot) {
    const size_t node = blockIdx.y;
    const size_t rep = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const double *ll = input + node * 3 * (size_t(np) + 1);
    const double *sites = ll + 3;
    // At most 24 KiB/CTA. Long alignments fall back to the read-only cache.
    extern __shared__ double tile[];
    if (np <= 1024) {
        for (int i = threadIdx.x; i < 3 * np; i += blockDim.x) tile[i] = sites[i];
        __syncthreads();
        sites = tile;
    }
    // Every thread participates in the barrier, including a partial final CTA.
    const int vote = rep < size_t(nboot) && ft_sh_vote(np, nboot, col + rep, ll, sites);
    const int sum = __syncthreads_count(vote);
    if (!threadIdx.x && sum) atomicAdd(counts + node, sum);
}
}

extern "C" __attribute__((visibility("default")))
int ftc_sh_begin(const int *cols, int np, int nboot, int capacity) {
    if (g_dev < 0 || sh_cols || !cols || np <= 0 || nboot <= 0 ||
        capacity <= 0 || capacity > 65535) {
        snprintf(g_err, sizeof g_err, "invalid SH workspace or dimensions");
        return -1;
    }
    CK(cudaSetDevice(g_dev));
    const size_t nbytes = sizeof(int) * size_t(np) * nboot;
    cudaError_t rc;
    if ((rc = cudaMalloc(&sh_cols, nbytes)) != cudaSuccess ||
        (rc = cudaMalloc(&sh_input, sizeof(double) * 3 * (size_t(np) + 1) * capacity)) != cudaSuccess ||
        (rc = cudaMalloc(&sh_counts, sizeof(int) * capacity)) != cudaSuccess ||
        (rc = cudaMemcpyAsync(sh_cols, cols, nbytes, cudaMemcpyHostToDevice, g_stream)) != cudaSuccess ||
        (rc = cudaStreamSynchronize(g_stream)) != cudaSuccess) {
        free_sh();
        return fail("initializing SH workspace", rc);
    }
    sh_np = np;
    sh_boot = nboot;
    sh_capacity = capacity;
    return 0;
}

extern "C" __attribute__((visibility("default")))
int ftc_sh_run(const double *input, int n, int *counts) {
    if (!input || !counts || n <= 0 || n > sh_capacity) {
        snprintf(g_err, sizeof g_err, "invalid SH batch");
        return -1;
    }
    const size_t bytes = sizeof(double) * 3 * (size_t(sh_np) + 1) * n;
    CK(cudaMemcpyAsync(sh_input, input, bytes, cudaMemcpyHostToDevice, g_stream));
    CK(cudaMemsetAsync(sh_counts, 0, sizeof(int) * n, g_stream));
    const dim3 grid((unsigned(sh_boot) + SH_THREADS - 1) / SH_THREADS, n);
    const size_t smem = sh_np <= 1024 ? sizeof(double) * 3 * sh_np : 0;
    k_sh_votes<<<grid, SH_THREADS, smem, g_stream>>>(sh_cols, sh_input, sh_counts, sh_np, sh_boot);
    CK(cudaGetLastError());
    CK(cudaMemcpyAsync(counts, sh_counts, sizeof(int) * n, cudaMemcpyDeviceToHost, g_stream));
    CK(cudaStreamSynchronize(g_stream));
    return 0;
}

extern "C" __attribute__((visibility("default")))
int ftc_sh_end(void) {
    CK(free_sh());
    return 0;
}
