// gemme-fast CUDA backend: per-column alignment statistics (the only O(n_seqs * npos) part of
// GEMME). Results are bit-identical to the CPU path:
//   * distTrace of each sequence is a serial FP64 sum of trace^2 over its mismatching columns in
//     increasing column order, one thread per sequence -- the CPU summation order. Built with
//     --fmad=false and explicit _rn intrinsics so nvcc cannot fuse or reorder.
//   * counts are integers; the smallest / second smallest distTrace per (column, amino acid) are
//     order-independent (multiset minima), computed with 64-bit atomicMin on the bit patterns of
//     non-negative doubles (their integer order equals their numeric order).
//
// Exported C ABI (see include/gemme_cuda.h), dlopen'ed by the Rust binary.

#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "../include/gemme_cuda.h"

#define GC_API extern "C" __attribute__((visibility("default")))
#define NSYM 21
#define NAA 20
#define COL_THREADS 512
#define INF_BITS 0x7ff0000000000000ull

static char g_err[256];
static int g_device = -1;
static size_t g_dev_bytes = 0;  // device memory allocated by the last call

template <typename T>
static cudaError_t dmalloc(T **p, size_t bytes) {
  cudaError_t e = cudaMalloc((void **)p, bytes);
  if (e == cudaSuccess) g_dev_bytes += bytes;
  return e;
}

static int fail(const char *what, cudaError_t e) {
  snprintf(g_err, sizeof g_err, "%s: %s", what, cudaGetErrorString(e));
  return -1;
}
#define CK(x, what) do { cudaError_t _e = (x); if (_e != cudaSuccess) { rc = fail(what, _e); goto done; } } while (0)

// row-major [n][L] -> column-major [L][n]
__global__ void transpose_kernel(const uint8_t *__restrict__ in, uint8_t *__restrict__ out, int64_t n, int L) {
  __shared__ uint8_t tile[32][33];
  int64_t s0 = (int64_t)blockIdx.y * 32;
  int j0 = blockIdx.x * 32;
  for (int r = threadIdx.y; r < 32; r += blockDim.y) {
    int64_t s = s0 + r;
    int j = j0 + threadIdx.x;
    if (s < n && j < L) tile[r][threadIdx.x] = in[s * L + j];
  }
  __syncthreads();
  for (int r = threadIdx.y; r < 32; r += blockDim.y) {
    int j = j0 + r;
    int64_t s = s0 + threadIdx.x;
    if (s < n && j < L) out[(int64_t)j * n + s] = tile[threadIdx.x][r];
  }
}

// One thread per sequence s >= 1: mismatches vs the query and distTrace, both in column order.
__global__ void pid_kernel(const uint8_t *__restrict__ colmaj, int64_t n, int L, const double *__restrict__ t2,
                           double inv_npos, double *__restrict__ dist, uint8_t *__restrict__ mask,
                           unsigned long long *__restrict__ ncons) {
  int64_t s = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  unsigned c60 = 0, c80 = 0;
  if (s >= 1 && s < n) {
    int mis = 0;
    double d = 0.0;
    for (int j = 0; j < L; j++) {
      const uint8_t *col = colmaj + (int64_t)j * n;
      if (col[s] != col[0]) {
        mis++;
        d = __dadd_rn(d, __ldg(t2 + j));
      }
    }
    double pid = __dsub_rn(1.0, __dmul_rn((double)mis, inv_npos));
    uint8_t m = 0;
    if (pid > 0.6) { m |= 1; c60 = 1; }
    if (pid > 0.8) { m |= 2; c80 = 1; }
    dist[s] = d;
    mask[s] = m;
  }
  unsigned b60 = __ballot_sync(0xffffffffu, c60), b80 = __ballot_sync(0xffffffffu, c80);
  if ((threadIdx.x & 31) == 0) {
    if (b60) atomicAdd(&ncons[0], (unsigned long long)__popc(b60));
    if (b80) atomicAdd(&ncons[1], (unsigned long long)__popc(b80));
  }
}

// One block per column j. Pass 1: symbol counts (all / >60% / >80%), per-amino-acid counts and
// minimum distTrace. Pass 2: how many sequences sit exactly at the minimum, and the minimum of
// the rest -> second smallest = min1 if the minimum occurs twice, else the rest's minimum.
__global__ void column_kernel(const uint8_t *__restrict__ colmaj, int64_t n, const double *__restrict__ dist,
                              const uint8_t *__restrict__ mask, uint32_t *__restrict__ occ_all,
                              uint32_t *__restrict__ occ_cons, uint32_t *__restrict__ occ_vc,
                              uint32_t *__restrict__ cnt_out, double *__restrict__ min1_out,
                              double *__restrict__ min2_out) {
  __shared__ unsigned s_oa[NSYM], s_oc[NSYM], s_ov[NSYM], s_cnt[NAA], s_eq[NAA];
  __shared__ unsigned long long s_m1[NAA], s_m2[NAA];
  int j = blockIdx.x;
  const uint8_t *col = colmaj + (int64_t)j * n;
  for (int i = threadIdx.x; i < NSYM; i += blockDim.x) {
    s_oa[i] = s_oc[i] = s_ov[i] = 0;
    if (i < NAA) { s_cnt[i] = s_eq[i] = 0; s_m1[i] = s_m2[i] = INF_BITS; }
  }
  __syncthreads();
  const unsigned lane = threadIdx.x & 31;
  for (int64_t base = 0; base < n; base += blockDim.x) {
    int64_t s = base + threadIdx.x;
    bool live = s < n;
    unsigned active = __ballot_sync(0xffffffffu, live);
    if (!live) continue;
    int sym = col[s];
    uint8_t m = s == 0 ? 3 : mask[s];
    // warp-aggregated histogram: one atomic per distinct symbol in the warp
    unsigned peers = __match_any_sync(active, sym);
    unsigned p60 = peers & __ballot_sync(active, m & 1);
    unsigned p80 = peers & __ballot_sync(active, m & 2);
    unsigned paa = peers & __ballot_sync(active, s >= 1);
    if (lane == (unsigned)(__ffs(peers) - 1)) {
      atomicAdd(&s_oa[sym], __popc(peers));
      if (p60) atomicAdd(&s_oc[sym], __popc(p60));
      if (p80) atomicAdd(&s_ov[sym], __popc(p80));
      if (sym < NAA && paa) atomicAdd(&s_cnt[sym], __popc(paa));
    }
    if (s >= 1 && sym < NAA) {
      unsigned long long b = (unsigned long long)__double_as_longlong(dist[s]);
      if (b < s_m1[sym]) atomicMin(&s_m1[sym], b);
    }
  }
  __syncthreads();
  for (int64_t s = 1 + threadIdx.x; s < n; s += blockDim.x) {
    int sym = col[s];
    if (sym >= NAA) continue;
    unsigned long long b = (unsigned long long)__double_as_longlong(dist[s]);
    unsigned long long m1 = s_m1[sym];
    if (b == m1) {
      atomicAdd(&s_eq[sym], 1u);
    } else if (b < s_m2[sym]) {
      atomicMin(&s_m2[sym], b);
    }
  }
  __syncthreads();
  for (int i = threadIdx.x; i < NSYM; i += blockDim.x) {
    occ_all[(int64_t)j * NSYM + i] = s_oa[i];
    occ_cons[(int64_t)j * NSYM + i] = s_oc[i];
    occ_vc[(int64_t)j * NSYM + i] = s_ov[i];
    if (i < NAA) {
      cnt_out[(int64_t)j * NAA + i] = s_cnt[i];
      unsigned long long m1 = s_m1[i];
      unsigned long long m2 = s_eq[i] >= 2 ? m1 : s_m2[i];
      min1_out[(int64_t)j * NAA + i] = __longlong_as_double((long long)m1);
      min2_out[(int64_t)j * NAA + i] = __longlong_as_double((long long)m2);
    }
  }
}

GC_API int gc_abi_version(void) { return GEMME_CUDA_ABI; }
GC_API const char *gc_last_error(void) { return g_err; }

GC_API int gc_open(int device, char *name, int name_len, int *sm_count, size_t *total_mem) {
  int rc = 0, n = 0;
  cudaDeviceProp p;
  CK(cudaGetDeviceCount(&n), "cudaGetDeviceCount");
  if (n <= 0) { snprintf(g_err, sizeof g_err, "no CUDA devices"); return -1; }
  if (device < 0 || device >= n) { snprintf(g_err, sizeof g_err, "device %d out of range (%d visible)", device, n); return -1; }
  CK(cudaSetDevice(device), "cudaSetDevice");
  // block (do not spin) while waiting for the GPU, so a waiting host thread never eats a CPU core
  cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync);
  CK(cudaGetDeviceProperties(&p, device), "cudaGetDeviceProperties");
  CK(cudaFree(0), "cudaFree(0)");
  if (name && name_len > 0) { strncpy(name, p.name, name_len - 1); name[name_len - 1] = 0; }
  if (sm_count) *sm_count = p.multiProcessorCount;
  if (total_mem) *total_mem = p.totalGlobalMem;
  g_device = device;
done:
  return rc;
}

GC_API size_t gc_last_device_bytes(void) { return g_dev_bytes; }

GC_API void gc_close(void) { g_device = -1; }

GC_API int gc_column_stats(const uint8_t *ali, int64_t n_seqs, int32_t npos, const double *t2, double inv_npos,
                           uint32_t *occ_all, uint32_t *occ_cons, uint32_t *occ_very_cons, uint32_t *cnt,
                           double *min1, double *min2, int64_t *n_cons, int64_t *n_very_cons, double *kernel_ms) {
  int rc = 0;
  g_dev_bytes = 0;
  if (g_device < 0) { snprintf(g_err, sizeof g_err, "gc_open was not called"); return -1; }
  if (n_seqs < 1 || npos < 1) { snprintf(g_err, sizeof g_err, "empty alignment"); return -1; }
  const size_t cells = (size_t)n_seqs * (size_t)npos;
  uint8_t *d_row = nullptr, *d_col = nullptr, *d_mask = nullptr;
  double *d_t2 = nullptr, *d_dist = nullptr, *d_m1 = nullptr, *d_m2 = nullptr;
  uint32_t *d_oa = nullptr, *d_oc = nullptr, *d_ov = nullptr, *d_cnt = nullptr;
  unsigned long long *d_ncons = nullptr;
  unsigned long long h_ncons[2] = {0, 0};
  cudaEvent_t ev0 = nullptr, ev1 = nullptr;
  CK(cudaSetDevice(g_device), "cudaSetDevice");
  CK(cudaEventCreate(&ev0), "cudaEventCreate");
  CK(cudaEventCreate(&ev1), "cudaEventCreate");
  CK(dmalloc(&d_row, cells), "cudaMalloc(alignment)");
  CK(dmalloc(&d_col, cells), "cudaMalloc(alignment^T)");
  CK(dmalloc(&d_mask, (size_t)n_seqs), "cudaMalloc(mask)");
  CK(dmalloc(&d_dist, (size_t)n_seqs * sizeof(double)), "cudaMalloc(dist)");
  CK(dmalloc(&d_t2, (size_t)npos * sizeof(double)), "cudaMalloc(t2)");
  CK(dmalloc(&d_oa, (size_t)npos * NSYM * sizeof(uint32_t)), "cudaMalloc(occ)");
  CK(dmalloc(&d_oc, (size_t)npos * NSYM * sizeof(uint32_t)), "cudaMalloc(occ)");
  CK(dmalloc(&d_ov, (size_t)npos * NSYM * sizeof(uint32_t)), "cudaMalloc(occ)");
  CK(dmalloc(&d_cnt, (size_t)npos * NAA * sizeof(uint32_t)), "cudaMalloc(cnt)");
  CK(dmalloc(&d_m1, (size_t)npos * NAA * sizeof(double)), "cudaMalloc(min1)");
  CK(dmalloc(&d_m2, (size_t)npos * NAA * sizeof(double)), "cudaMalloc(min2)");
  CK(dmalloc(&d_ncons, 2 * sizeof(unsigned long long)), "cudaMalloc(ncons)");
  CK(cudaMemcpy(d_row, ali, cells, cudaMemcpyHostToDevice), "upload alignment");
  CK(cudaMemcpy(d_t2, t2, (size_t)npos * sizeof(double), cudaMemcpyHostToDevice), "upload t2");
  CK(cudaMemset(d_ncons, 0, 2 * sizeof(unsigned long long)), "cudaMemset");
  CK(cudaEventRecord(ev0), "cudaEventRecord");
  {
    dim3 tb(32, 8), tg((npos + 31) / 32, (unsigned)((n_seqs + 31) / 32));
    transpose_kernel<<<tg, tb>>>(d_row, d_col, n_seqs, npos);
    CK(cudaGetLastError(), "transpose_kernel");
    pid_kernel<<<(unsigned)((n_seqs + 255) / 256), 256>>>(d_col, n_seqs, npos, d_t2, inv_npos, d_dist, d_mask, d_ncons);
    CK(cudaGetLastError(), "pid_kernel");
    column_kernel<<<npos, COL_THREADS>>>(d_col, n_seqs, d_dist, d_mask, d_oa, d_oc, d_ov, d_cnt, d_m1, d_m2);
    CK(cudaGetLastError(), "column_kernel");
  }
  CK(cudaEventRecord(ev1), "cudaEventRecord");
  CK(cudaMemcpy(occ_all, d_oa, (size_t)npos * NSYM * sizeof(uint32_t), cudaMemcpyDeviceToHost), "download occ");
  CK(cudaMemcpy(occ_cons, d_oc, (size_t)npos * NSYM * sizeof(uint32_t), cudaMemcpyDeviceToHost), "download occ");
  CK(cudaMemcpy(occ_very_cons, d_ov, (size_t)npos * NSYM * sizeof(uint32_t), cudaMemcpyDeviceToHost), "download occ");
  CK(cudaMemcpy(cnt, d_cnt, (size_t)npos * NAA * sizeof(uint32_t), cudaMemcpyDeviceToHost), "download cnt");
  CK(cudaMemcpy(min1, d_m1, (size_t)npos * NAA * sizeof(double), cudaMemcpyDeviceToHost), "download min1");
  CK(cudaMemcpy(min2, d_m2, (size_t)npos * NAA * sizeof(double), cudaMemcpyDeviceToHost), "download min2");
  CK(cudaMemcpy(h_ncons, d_ncons, sizeof h_ncons, cudaMemcpyDeviceToHost), "download counts");
  // the query (pId = 1) is in both subsets
  *n_cons = (int64_t)h_ncons[0] + 1;
  *n_very_cons = (int64_t)h_ncons[1] + 1;
  if (kernel_ms) {
    float ms = 0.f;
    cudaEventElapsedTime(&ms, ev0, ev1);
    *kernel_ms = ms;
  }
done:
  cudaFree(d_row); cudaFree(d_col); cudaFree(d_mask); cudaFree(d_dist); cudaFree(d_t2);
  cudaFree(d_oa); cudaFree(d_oc); cudaFree(d_ov); cudaFree(d_cnt); cudaFree(d_m1); cudaFree(d_m2);
  cudaFree(d_ncons);
  if (ev0) cudaEventDestroy(ev0);
  if (ev1) cudaEventDestroy(ev1);
  return rc;
}
