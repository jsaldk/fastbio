// fieldtools-fast CUDA backend: electric field / potential energy sums over MD frames.
//
// Bit-identical to the CPU backends (see src/simd.rs for the summation order):
//   1. terms_kernel: one thread per (frame, run element) computes that atom's term with exactly
//      the CPU's rounding steps -- fused r2/dot for lane atoms, unfused for tail atoms -- using
//      explicit _rn intrinsics (built with --fmad=false, so nothing else is fused).
//   2. sums_kernel: one thread per (frame, run) adds the terms in the CPU's lane order: W serial
//      lane sums (W = 4 for FP64, 8 for FP32), the fixed lane combination, then the tail.
// Frames are processed in chunks sized to free device memory, alternating two streams so the
// upload of one chunk overlaps the kernels of the previous one.

#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include <vector>

#include "../include/fieldtools_cuda.h"

#define FT_API extern "C" __attribute__((visibility("default")))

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

struct Geom { double tx, ty, tz, vx, vy, vz; };

__device__ __forceinline__ void term_fp64(float xf, float yf, float zf, double q, const Geom &g, bool vec,
                                          bool lane, bool energy, double &tf, double &te) {
  double dx = __dsub_rn((double)xf, g.tx);
  double dy = __dsub_rn((double)yf, g.ty);
  double dz = __dsub_rn((double)zf, g.tz);
  double r2 = lane ? __fma_rn(dz, dz, __fma_rn(dy, dy, __dmul_rn(dx, dx)))
                   : __dadd_rn(__dadd_rn(__dmul_rn(dx, dx), __dmul_rn(dy, dy)), __dmul_rn(dz, dz));
  if (vec) {
    double r3 = __dmul_rn(r2, __dsqrt_rn(r2));
    double dot = lane ? __fma_rn(dz, g.vz, __fma_rn(dy, g.vy, __dmul_rn(dx, g.vx)))
                      : __dadd_rn(__dadd_rn(__dmul_rn(dx, g.vx), __dmul_rn(dy, g.vy)), __dmul_rn(dz, g.vz));
    tf = __ddiv_rn(__dmul_rn(q, dot), r3);
    te = 0.0;
  } else {
    tf = __ddiv_rn(q, r2);
    te = energy ? __ddiv_rn(q, __dsqrt_rn(r2)) : 0.0;
  }
}

__device__ __forceinline__ void term_fp32(float xf, float yf, float zf, float q, const Geom &g, bool vec,
                                          bool lane, bool energy, double &tf, double &te) {
  float dx = __fsub_rn(xf, __double2float_rn(g.tx));
  float dy = __fsub_rn(yf, __double2float_rn(g.ty));
  float dz = __fsub_rn(zf, __double2float_rn(g.tz));
  float r2 = lane ? __fmaf_rn(dz, dz, __fmaf_rn(dy, dy, __fmul_rn(dx, dx)))
                  : __fadd_rn(__fadd_rn(__fmul_rn(dx, dx), __fmul_rn(dy, dy)), __fmul_rn(dz, dz));
  if (vec) {
    float vx = __double2float_rn(g.vx), vy = __double2float_rn(g.vy), vz = __double2float_rn(g.vz);
    float r3 = __fmul_rn(r2, __fsqrt_rn(r2));
    float dot = lane ? __fmaf_rn(dz, vz, __fmaf_rn(dy, vy, __fmul_rn(dx, vx)))
                     : __fadd_rn(__fadd_rn(__fmul_rn(dx, vx), __fmul_rn(dy, vy)), __fmul_rn(dz, vz));
    tf = (double)__fdiv_rn(__fmul_rn(q, dot), r3);
    te = 0.0;
  } else {
    tf = (double)__fdiv_rn(q, r2);
    te = energy ? (double)__fdiv_rn(q, __fsqrt_rn(r2)) : 0.0;
  }
}

// coords: [chunk][3][n_atoms]; q64/q32: [chunk or 1][n_atoms] (q_stride = 0 when shared)
__global__ void terms_kernel(int n_atoms, int64_t n_elem, int frame0, int n_targets,
                             const float *__restrict__ coords, const double *__restrict__ q64,
                             const float *__restrict__ q32, int64_t q_stride, const int32_t *__restrict__ elem_run,
                             const int64_t *__restrict__ run_elem_off, const int32_t *__restrict__ run_start,
                             const int32_t *__restrict__ run_len, const int32_t *__restrict__ run_target,
                             const uint8_t *__restrict__ target_vector, const Geom *__restrict__ geoms,
                             int energy, int fp32, double *__restrict__ tF, double *__restrict__ tE) {
  int64_t e = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  int fl = blockIdx.y;
  if (e >= n_elem) return;
  int r = elem_run[e];
  int k = (int)(e - run_elem_off[r]);
  int len = run_len[r];
  int t = run_target[r];
  int W = fp32 ? 8 : 4;
  bool lane = k < len / W * W;
  int atom = run_start[r] + k;
  bool vec = target_vector[t] != 0;
  bool en = energy && !vec;
  const float *c = coords + (int64_t)fl * 3 * n_atoms;
  Geom g = geoms[(int64_t)(frame0 + fl) * n_targets + t];
  double tf, te;
  if (fp32)
    term_fp32(c[atom], c[n_atoms + atom], c[2 * n_atoms + atom], q32[fl * q_stride + atom], g, vec, lane, en, tf, te);
  else
    term_fp64(c[atom], c[n_atoms + atom], c[2 * n_atoms + atom], q64[fl * q_stride + atom], g, vec, lane, en, tf, te);
  tF[(int64_t)fl * n_elem + e] = tf;
  if (energy) tE[(int64_t)fl * n_elem + e] = te;
}

__device__ __forceinline__ double lane_sum(const double *__restrict__ T, int len, int W) {
  double a[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  int nb = len / W * W;
  if (W == 4) {
    for (int k = 0; k < nb; k += 4) {
#pragma unroll
      for (int l = 0; l < 4; l++) a[l] = __dadd_rn(a[l], T[k + l]);
    }
  } else {
    for (int k = 0; k < nb; k += 8) {
#pragma unroll
      for (int l = 0; l < 8; l++) a[l] = __dadd_rn(a[l], T[k + l]);
    }
#pragma unroll
    for (int l = 0; l < 4; l++) a[l] = __dadd_rn(a[l], a[l + 4]);
  }
  double s = __dadd_rn(__dadd_rn(a[0], a[1]), __dadd_rn(a[2], a[3]));
  for (int k = nb; k < len; k++) s = __dadd_rn(s, T[k]);
  return s;
}

__global__ void sums_kernel(int n_runs, int64_t n_elem, int frame0, const int64_t *__restrict__ run_elem_off,
                            const int32_t *__restrict__ run_len, const int32_t *__restrict__ run_target,
                            const uint8_t *__restrict__ target_vector, int energy, int fp32,
                            const double *__restrict__ tF, const double *__restrict__ tE, double *__restrict__ out) {
  int r = blockIdx.x * blockDim.x + threadIdx.x;
  int fl = blockIdx.y;
  if (r >= n_runs) return;
  int W = fp32 ? 8 : 4;
  int64_t base = (int64_t)fl * n_elem + run_elem_off[r];
  int len = run_len[r];
  double sf = lane_sum(tF + base, len, W);
  double se = (energy && !target_vector[run_target[r]]) ? lane_sum(tE + base, len, W) : 0.0;
  int64_t o = ((int64_t)fl * n_runs + r) * 2;
  out[o] = sf;
  out[o + 1] = se;
}

FT_API int ft_abi_version(void) { return FIELDTOOLS_CUDA_ABI; }
FT_API const char *ft_last_error(void) { return g_err; }

FT_API int ft_open(int device, char *name, int name_len, int *sm_count, size_t *total_mem) {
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

FT_API size_t ft_last_device_bytes(void) { return g_dev_bytes; }

FT_API void ft_close(void) { g_device = -1; }

FT_API int ft_run_sums(int32_t n_atoms, int32_t n_frames, const float *const *xs, const float *const *ys,
                       const float *const *zs, const double *const *q64, const float *const *q32,
                       int32_t n_runs, const int32_t *run_start, const int32_t *run_len, const int32_t *run_target,
                       int32_t n_targets, const uint8_t *target_vector, const double *geoms, int32_t calc_energy,
                       int32_t fp32, double *out, double *kernel_ms) {
  int rc = 0;
  g_dev_bytes = 0;
  if (g_device < 0) { snprintf(g_err, sizeof g_err, "ft_open was not called"); return -1; }
  if (n_frames <= 0 || n_runs <= 0) { if (kernel_ms) *kernel_ms = 0; return 0; }

  // static run tables
  std::vector<int64_t> run_off(n_runs);
  int64_t n_elem = 0;
  for (int r = 0; r < n_runs; r++) { run_off[r] = n_elem; n_elem += run_len[r]; }
  std::vector<int32_t> elem_run(n_elem);
  for (int r = 0; r < n_runs; r++)
    for (int k = 0; k < run_len[r]; k++) elem_run[run_off[r] + k] = r;
  bool shared_q = true;
  for (int f = 1; f < n_frames && shared_q; f++) shared_q = q64[f] == q64[0] && q32[f] == q32[0];

  const size_t qsz = fp32 ? sizeof(float) : sizeof(double);
  const size_t per_frame = (size_t)n_atoms * 3 * sizeof(float) + (shared_q ? 0 : (size_t)n_atoms * qsz) +
                           (size_t)n_elem * sizeof(double) * (calc_energy ? 2 : 1) + (size_t)n_runs * 2 * sizeof(double);
  size_t free_b = 0, total_b = 0;
  int chunk = 0;
  float ms_total = 0.f;

  int32_t *d_elem_run = nullptr, *d_run_start = nullptr, *d_run_len = nullptr, *d_run_target = nullptr;
  int64_t *d_run_off = nullptr;
  uint8_t *d_tvec = nullptr;
  Geom *d_geoms = nullptr;
  void *d_qshared = nullptr;
  struct Slot { float *coords = nullptr; void *q = nullptr; double *tF = nullptr, *tE = nullptr, *out = nullptr; };
  Slot slot[2];
  cudaStream_t st[2] = {nullptr, nullptr};
  cudaEvent_t ev0 = nullptr, ev1 = nullptr;

  CK(cudaSetDevice(g_device), "cudaSetDevice");
  CK(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo");
  {
    // per-slot budget: 256 MiB already keeps the GPU busy; two slots + headroom must fit
    size_t budget = free_b / 3;
    if (budget > ((size_t)256 << 20)) budget = (size_t)256 << 20;
    size_t c = budget / (per_frame ? per_frame : 1);
    if (c < 1) c = 1;
    if (c > (size_t)n_frames) c = n_frames;
    if (c > 65535) c = 65535;                         // grid.y limit
    chunk = (int)c;
  }
  CK(cudaStreamCreateWithFlags(&st[0], cudaStreamNonBlocking), "cudaStreamCreate");
  CK(cudaStreamCreateWithFlags(&st[1], cudaStreamNonBlocking), "cudaStreamCreate");
  CK(cudaEventCreate(&ev0), "cudaEventCreate");
  CK(cudaEventCreate(&ev1), "cudaEventCreate");
  CK(dmalloc(&d_elem_run, (size_t)n_elem * sizeof(int32_t) + 4), "cudaMalloc(elem_run)");
  CK(dmalloc(&d_run_off, (size_t)n_runs * sizeof(int64_t)), "cudaMalloc(run_off)");
  CK(dmalloc(&d_run_start, (size_t)n_runs * sizeof(int32_t)), "cudaMalloc(run_start)");
  CK(dmalloc(&d_run_len, (size_t)n_runs * sizeof(int32_t)), "cudaMalloc(run_len)");
  CK(dmalloc(&d_run_target, (size_t)n_runs * sizeof(int32_t)), "cudaMalloc(run_target)");
  CK(dmalloc(&d_tvec, (size_t)n_targets), "cudaMalloc(target_vector)");
  CK(dmalloc(&d_geoms, (size_t)n_frames * n_targets * sizeof(Geom)), "cudaMalloc(geoms)");
  CK(cudaMemcpy(d_elem_run, elem_run.data(), (size_t)n_elem * sizeof(int32_t), cudaMemcpyHostToDevice), "upload");
  CK(cudaMemcpy(d_run_off, run_off.data(), (size_t)n_runs * sizeof(int64_t), cudaMemcpyHostToDevice), "upload");
  CK(cudaMemcpy(d_run_start, run_start, (size_t)n_runs * sizeof(int32_t), cudaMemcpyHostToDevice), "upload");
  CK(cudaMemcpy(d_run_len, run_len, (size_t)n_runs * sizeof(int32_t), cudaMemcpyHostToDevice), "upload");
  CK(cudaMemcpy(d_run_target, run_target, (size_t)n_runs * sizeof(int32_t), cudaMemcpyHostToDevice), "upload");
  CK(cudaMemcpy(d_tvec, target_vector, (size_t)n_targets, cudaMemcpyHostToDevice), "upload");
  CK(cudaMemcpy(d_geoms, geoms, (size_t)n_frames * n_targets * sizeof(Geom), cudaMemcpyHostToDevice), "upload");
  if (shared_q) {
    CK(dmalloc(&d_qshared, (size_t)n_atoms * qsz), "cudaMalloc(charges)");
    CK(cudaMemcpy(d_qshared, fp32 ? (const void *)q32[0] : (const void *)q64[0], (size_t)n_atoms * qsz,
                  cudaMemcpyHostToDevice), "upload charges");
  }
  for (int s = 0; s < 2; s++) {
    CK(dmalloc(&slot[s].coords, (size_t)chunk * 3 * n_atoms * sizeof(float)), "cudaMalloc(coords)");
    if (!shared_q) CK(dmalloc(&slot[s].q, (size_t)chunk * n_atoms * qsz), "cudaMalloc(charges)");
    CK(dmalloc(&slot[s].tF, (size_t)chunk * n_elem * sizeof(double) + 8), "cudaMalloc(terms)");
    if (calc_energy) CK(dmalloc(&slot[s].tE, (size_t)chunk * n_elem * sizeof(double) + 8), "cudaMalloc(terms)");
    CK(dmalloc(&slot[s].out, (size_t)chunk * n_runs * 2 * sizeof(double)), "cudaMalloc(out)");
  }
  CK(cudaEventRecord(ev0, st[0]), "cudaEventRecord");
  for (int f0 = 0, c = 0; f0 < n_frames; f0 += chunk, c++) {
    int nf = n_frames - f0 < chunk ? n_frames - f0 : chunk;
    Slot &S = slot[c & 1];
    cudaStream_t s = st[c & 1];
    for (int i = 0; i < nf; i++) {
      float *dc = S.coords + (size_t)i * 3 * n_atoms;
      CK(cudaMemcpyAsync(dc, xs[f0 + i], (size_t)n_atoms * sizeof(float), cudaMemcpyHostToDevice, s), "upload x");
      CK(cudaMemcpyAsync(dc + n_atoms, ys[f0 + i], (size_t)n_atoms * sizeof(float), cudaMemcpyHostToDevice, s), "upload y");
      CK(cudaMemcpyAsync(dc + 2 * (size_t)n_atoms, zs[f0 + i], (size_t)n_atoms * sizeof(float), cudaMemcpyHostToDevice, s), "upload z");
      if (!shared_q)
        CK(cudaMemcpyAsync((char *)S.q + (size_t)i * n_atoms * qsz, fp32 ? (const void *)q32[f0 + i] : (const void *)q64[f0 + i],
                           (size_t)n_atoms * qsz, cudaMemcpyHostToDevice, s), "upload charges");
    }
    const void *qbase = shared_q ? d_qshared : S.q;
    int64_t q_stride = shared_q ? 0 : n_atoms;
    dim3 g1((unsigned)((n_elem + 255) / 256), nf);
    terms_kernel<<<g1, 256, 0, s>>>(n_atoms, n_elem, f0, n_targets, S.coords, (const double *)qbase, (const float *)qbase,
                                    q_stride, d_elem_run, d_run_off, d_run_start, d_run_len, d_run_target, d_tvec,
                                    d_geoms, calc_energy, fp32, S.tF, S.tE);
    CK(cudaGetLastError(), "terms_kernel");
    dim3 g2((unsigned)((n_runs + 127) / 128), nf);
    sums_kernel<<<g2, 128, 0, s>>>(n_runs, n_elem, f0, d_run_off, d_run_len, d_run_target, d_tvec, calc_energy, fp32,
                                   S.tF, S.tE, S.out);
    CK(cudaGetLastError(), "sums_kernel");
    CK(cudaMemcpyAsync(out + (size_t)f0 * n_runs * 2, S.out, (size_t)nf * n_runs * 2 * sizeof(double),
                       cudaMemcpyDeviceToHost, s), "download sums");
  }
  CK(cudaStreamSynchronize(st[0]), "cudaStreamSynchronize");
  CK(cudaStreamSynchronize(st[1]), "cudaStreamSynchronize");
  CK(cudaEventRecord(ev1, st[0]), "cudaEventRecord");
  CK(cudaEventSynchronize(ev1), "cudaEventSynchronize");
  cudaEventElapsedTime(&ms_total, ev0, ev1);
  if (kernel_ms) *kernel_ms = ms_total;
done:
  for (int s = 0; s < 2; s++) {
    cudaFree(slot[s].coords); cudaFree(slot[s].q); cudaFree(slot[s].tF); cudaFree(slot[s].tE); cudaFree(slot[s].out);
    if (st[s]) cudaStreamDestroy(st[s]);
  }
  cudaFree(d_elem_run); cudaFree(d_run_off); cudaFree(d_run_start); cudaFree(d_run_len); cudaFree(d_run_target);
  cudaFree(d_tvec); cudaFree(d_geoms); cudaFree(d_qshared);
  if (ev0) cudaEventDestroy(ev0);
  if (ev1) cudaEventDestroy(ev1);
  return rc;
}
