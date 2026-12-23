// CUDA backend of hhsuite-fast: first-pass HMM-HMM Viterbi for a batch of templates.
//
// One warp aligns one template against the query. The per-cell arithmetic is a
// literal transcription of HH-suite 3.3.0 Viterbi::AlignWithOutCellOff (one SIMD lane):
// same operation order, separate mul/add (compiled with --fmad=false), `a > b ? a : b`
// for _mm_max_ps, and the same degree-4 log2 polynomial, so scores, end cells and
// backtraces are bit-identical to the CPU code.
#include "hhsf_cuda.h"
#include <cuda_runtime.h>
#include <cfloat>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <vector>

#define HHSF_EXPORT extern "C" __attribute__((visibility("default")))

static char g_err[512];
static uint64_t g_peak = 0;
static uint64_t g_cur = 0;

static int fail(cudaError_t e, const char* what) {
  snprintf(g_err, sizeof(g_err), "%s: %s", what, cudaGetErrorString(e));
  return (int)e;
}

#define CK(call)                                  \
  do {                                            \
    cudaError_t _e = (call);                      \
    if (_e != cudaSuccess) return fail(_e, #call); \
  } while (0)

HHSF_EXPORT int hhsf_cuda_abi(void) { return HHSF_CUDA_ABI; }
HHSF_EXPORT const char* hhsf_cuda_last_error(void) { return g_err; }
HHSF_EXPORT uint64_t hhsf_cuda_peak_bytes(void) { return g_peak; }

HHSF_EXPORT int hhsf_cuda_probe(char* name, int name_len, int* rt, int* drv) {
  *rt = 0;
  *drv = 0;
  cudaRuntimeGetVersion(rt);
  cudaDriverGetVersion(drv);
  int n = 0;
  if (cudaGetDeviceCount(&n) != cudaSuccess || n <= 0) return 0;
  cudaDeviceProp p;
  if (cudaGetDeviceProperties(&p, 0) != cudaSuccess) return 0;
  snprintf(name, name_len, "%s", p.name);
  return n;
}

HHSF_EXPORT int hhsf_cuda_init(int device) {
  CK(cudaSetDevice(device));
  CK(cudaFree(0));
  return 0;
}

// ---- device helpers ---------------------------------------------------------------

__device__ __forceinline__ float vmax(float a, float b) { return a > b ? a : b; }  // _mm_max_ps(a, b)

// log2f4 (hhutil-inl.h, LOG_POLY_DEGREE 4)
__device__ __forceinline__ float log2f4(float x) {
  int i = __float_as_int(x);
  float e = (float)((int)(((unsigned)(i & 0x7F800000)) >> 23) - 127);
  float m = __int_as_float((i & 0x007FFFFF) | 0x3f800000);
  float p = __fadd_rn(__fmul_rn(-0.107254423828329604454f, m), 0.688243882994381274313f);
  p = __fadd_rn(__fmul_rn(p, m), -1.75647175389045657003f);
  p = __fadd_rn(__fmul_rn(p, m), 2.61761038894603480148f);
  p = __fmul_rn(p, __fsub_rn(m, 1.0f));
  return __fadd_rn(p, e);
}

// ScalarProd20Vec lane order. The template row is read as five 16-byte loads (rows are
// 80 bytes and the buffer is 256-byte aligned); the arithmetic order is unchanged.
__device__ __forceinline__ float dot20(const float* __restrict__ q, const float* __restrict__ t) {
  const float4* t4 = reinterpret_cast<const float4*>(t);
  float4 v = __ldg(t4);
  float r0 = __fmul_rn(v.x, q[0]);
  float r1 = __fmul_rn(v.y, q[1]);
  float r2 = __fmul_rn(v.z, q[2]);
  float r3 = __fmul_rn(v.w, q[3]);
#pragma unroll
  for (int k = 1; k < 5; ++k) {
    v = __ldg(t4 + k);
    r0 = __fadd_rn(__fmul_rn(v.x, q[4 * k + 0]), r0);
    r1 = __fadd_rn(__fmul_rn(v.y, q[4 * k + 1]), r1);
    r2 = __fadd_rn(__fmul_rn(v.z, q[4 * k + 2]), r2);
    r3 = __fadd_rn(__fmul_rn(v.w, q[4 * k + 3]), r3);
  }
  r0 = __fadd_rn(r0, r1);
  r2 = __fadd_rn(r2, r3);
  return __fadd_rn(r0, r2);
}

enum { T_I2I = 0, T_M2I = 1, T_M2M = 2, T_M2D = 3, T_D2M = 4, T_D2D = 5, T_I2M = 6 };
enum { S_STOP = 0, S_MM = 2, S_GD = 3, S_IM = 4, S_DG = 5, S_MI = 6 };

struct DevBatch {
  int lq, nt, local;
  float shift, pen_q, pen_t;
  const float* q_p;
  const float* q_tr;
  const float* t_p;
  const float* t_tr;
  const int64_t* t_row_off;
  const int* t_len;
  const int* order;  // template processing order (longest first)
  const int64_t* bt_off;
  const int64_t* path_off;
  float* scratch;  // per template (lt+1)*5 floats: the row above the current 32-row chunk
  unsigned char* bt;
  float* score;
  int* i2;
  int* j2;
  int* nsteps;
  int* matched;
  int* path_i;
  int* path_j;
  unsigned char* path_state;
};

struct Cell {
  float mm, dg, mi, gd, im;
};

__device__ __forceinline__ Cell shfl_up_cell(Cell c) {
  Cell r;
  r.mm = __shfl_up_sync(0xffffffffu, c.mm, 1);
  r.dg = __shfl_up_sync(0xffffffffu, c.dg, 1);
  r.mi = __shfl_up_sync(0xffffffffu, c.mi, 1);
  r.gd = __shfl_up_sync(0xffffffffu, c.gd, 1);
  r.im = __shfl_up_sync(0xffffffffu, c.im, 1);
  return r;
}

// Backtrace byte of cell (i,j): chunk-diagonal layout, written coalesced by the warp.
__device__ __forceinline__ int64_t bt_index(int i, int j, int lt) {
  const int c = (i - 1) >> 5, r = (i - 1) & 31;
  return ((int64_t)c * (lt + 32) + (j + r)) * 32 + r;
}

// One warp aligns one template. Lane r owns query row i = 32*chunk + r + 1 and computes
// column j = s - r at step s (anti-diagonal wavefront); the row above arrives from lane
// r-1 by shuffle (lane 0 reads the previous chunk's last row from global scratch).
// The maximum is the first cell in row-major order that attains the largest value, which
// is exactly what the sequential upstream scan with a strict '>' selects.
__global__ void viterbi_warp_kernel(DevBatch b) {
  const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  if (warp >= b.nt) return;
  const int k = b.order[warp];
  const int lt = b.t_len[k];
  const int lq = b.lq;
  const float* tp = b.t_p + b.t_row_off[k] * 20;
  const float* ttr = b.t_tr + b.t_row_off[k] * 7;
  float* rowbuf = b.scratch + b.t_row_off[k] * 5;
  unsigned char* bt = b.bt + b.bt_off[k];
  const bool local = b.local != 0;
  const float smin = local ? 0.0f : -FLT_MAX;

  for (int j = lane; j <= lt; j += 32) {
    rowbuf[j * 5 + 0] = __fmul_rn((float)(-j), b.pen_t);
    rowbuf[j * 5 + 1] = -FLT_MAX;
    rowbuf[j * 5 + 2] = -FLT_MAX;
    rowbuf[j * 5 + 3] = -FLT_MAX;
    rowbuf[j * 5 + 4] = -FLT_MAX;
  }
  __syncwarp();

  float best = -FLT_MAX;
  int bi = 0x7fffffff, bj = 0x7fffffff;
  const int nchunks = (lq + 31) >> 5;
  for (int c = 0; c < nchunks; ++c) {
    const int i = c * 32 + lane + 1;
    const bool row_ok = i <= lq;
    float qp[20];
    float q_m2m = 0, q_m2d = 0, q_d2m = 0, q_d2d = 0, q_i2m = 0, q_i2i = 0, q_m2i = 0;
    if (row_ok) {
#pragma unroll
      for (int a = 0; a < 20; ++a) qp[a] = b.q_p[i * 20 + a];
      const float* qtr1 = b.q_tr + (i - 1) * 7;
      const float* qtr0 = b.q_tr + i * 7;
      q_m2m = qtr1[T_M2M]; q_m2d = qtr1[T_M2D]; q_d2m = qtr1[T_D2M]; q_d2d = qtr1[T_D2D]; q_i2m = qtr1[T_I2M];
      q_i2i = qtr0[T_I2I]; q_m2i = qtr0[T_M2I];
    } else {
#pragma unroll
      for (int a = 0; a < 20; ++a) qp[a] = 0.0f;
    }
    const bool find_max = local || i == lq;
    // column 0 of this lane's row
    Cell left = {__fmul_rn((float)(-i), b.pen_q), -FLT_MAX, -FLT_MAX, -FLT_MAX, -FLT_MAX};
    Cell up_prev = {__fmul_rn((float)(-(i - 1)), b.pen_q), -FLT_MAX, -FLT_MAX, -FLT_MAX, -FLT_MAX};  // (i-1, 0)
    Cell cur = left;
    const int nsteps = lt + 31;
    for (int s = 1; s <= nsteps; ++s) {
      const int j = s - lane;
      Cell up = shfl_up_cell(cur);  // lane r-1's cell from the previous step = (i-1, j)
      if (lane == 0 && j >= 1 && j <= lt) {
        const float* u = rowbuf + j * 5;
        up.mm = u[0]; up.dg = u[1]; up.mi = u[2]; up.gd = u[3]; up.im = u[4];
      }
      if (row_ok && j >= 1 && j <= lt) {
        const Cell diag = up_prev;  // (i-1, j-1)
        const float* ttr1 = ttr + (j - 1) * 7;
        const float* ttr0 = ttr + j * 7;
        const float t_m2m = ttr1[T_M2M], t_m2d = ttr1[T_M2D], t_d2m = ttr1[T_D2M], t_d2d = ttr1[T_D2D],
                    t_i2m = ttr1[T_I2M];
        const float t_i2i = ttr0[T_I2I], t_m2i = ttr0[T_M2I];

        float v = __fadd_rn(__fadd_rn(diag.mm, q_m2m), t_m2m);
        unsigned int code = (v > smin) ? S_MM : 0;
        float sMM = vmax(smin, v);
        v = __fadd_rn(__fadd_rn(diag.gd, q_m2m), t_d2m);
        if (v > sMM) code |= S_GD;
        sMM = vmax(sMM, v);
        v = __fadd_rn(__fadd_rn(diag.im, q_i2m), t_m2m);
        if (v > sMM) code = code > S_IM ? code : S_IM;
        sMM = vmax(sMM, v);
        v = __fadd_rn(__fadd_rn(diag.dg, q_d2m), t_m2m);
        if (v > sMM) code = code > S_DG ? code : S_DG;
        sMM = vmax(sMM, v);
        v = __fadd_rn(__fadd_rn(diag.mi, q_m2m), t_i2m);
        if (v > sMM) code = code > S_MI ? code : S_MI;
        sMM = vmax(sMM, v);
        float si = log2f4(dot20(qp, tp + j * 20));
        si = __fadd_rn(si, b.shift);
        sMM = __fadd_rn(sMM, si);

        float a = __fadd_rn(left.mm, t_m2d), cc = __fadd_rn(left.gd, t_d2d);
        if (a > cc) code ^= 8;
        const float sGD = vmax(a, cc);
        a = __fadd_rn(__fadd_rn(left.mm, q_m2i), t_m2m);
        cc = __fadd_rn(__fadd_rn(left.im, q_i2i), t_m2m);
        if (a > cc) code ^= 16;
        const float sIM = vmax(a, cc);
        a = __fadd_rn(up.mm, q_m2d);
        cc = __fadd_rn(up.dg, q_d2d);
        if (a > cc) code ^= 32;
        const float sDG = vmax(a, cc);
        a = __fadd_rn(__fadd_rn(up.mm, q_m2m), t_m2i);
        cc = __fadd_rn(__fadd_rn(up.mi, q_m2m), t_i2i);
        if (a > cc) code ^= 64;
        const float sMI = vmax(a, cc);

        cur.mm = sMM; cur.dg = sDG; cur.mi = sMI; cur.gd = sGD; cur.im = sIM;
        left = cur;
        bt[((int64_t)c * (lt + 32) + s) * 32 + lane] = (unsigned char)code;
        if (find_max || (!local && j == lt)) {
          if (sMM > best) {
            best = sMM;
            bi = i;
            bj = j;
          }
        }
        if (lane == 31) {
          float* w = rowbuf + j * 5;
          w[0] = sMM; w[1] = sDG; w[2] = sMI; w[3] = sGD; w[4] = sIM;
        }
      }
      up_prev = up;
    }
    // last lane of a partial chunk must also publish its row for nothing: chunks after the
    // last never run, so only full chunks need lane 31's row (guaranteed when c < nchunks-1)
    __syncwarp();
  }
  // warp reduction: largest value, ties -> smallest (i, j) in row-major order
  for (int off = 16; off > 0; off >>= 1) {
    const float ob = __shfl_down_sync(0xffffffffu, best, off);
    const int oi = __shfl_down_sync(0xffffffffu, bi, off);
    const int oj = __shfl_down_sync(0xffffffffu, bj, off);
    const bool take = (ob > best) || (ob == best && (oi < bi || (oi == bi && oj < bj)));
    if (take) {
      best = ob;
      bi = oi;
      bj = oj;
    }
  }
  if (lane != 0) return;
  if (bi == 0x7fffffff) {  // no cell beat -FLT_MAX (degenerate input)
    bi = 0;
    bj = 0;
  }
  b.score[k] = best;
  b.i2[k] = bi;
  b.j2[k] = bj;

  // Viterbi::Backtrace
  int* pi = b.path_i + b.path_off[k];
  int* pj = b.path_j + b.path_off[k];
  unsigned char* ps = b.path_state + b.path_off[k];
  int step = 0, matched = 0, state = S_MM, i = bi, j = bj;
  while (state != S_STOP) {
    step++;
    ps[step] = (unsigned char)state;
    pi[step] = i;
    pj[step] = j;
    switch (state) {
      case S_MM:
        matched++;
        if (i <= 1 || j <= 1) {
          state = S_STOP;
        } else {
          state = bt[bt_index(i, j, lt)] & 7;
          i--;
          j--;
        }
        break;
      case S_GD:
        if (j <= 1) state = S_STOP;
        else { if (bt[bt_index(i, j, lt)] & 8) state = S_MM; j--; }
        break;
      case S_IM:
        if (j <= 1) state = S_STOP;
        else { if (bt[bt_index(i, j, lt)] & 16) state = S_MM; j--; }
        break;
      case S_DG:
        if (i <= 1) state = S_STOP;
        else { if (bt[bt_index(i, j, lt)] & 32) state = S_MM; i--; }
        break;
      case S_MI:
        if (i <= 1) state = S_STOP;
        else { if (bt[bt_index(i, j, lt)] & 64) state = S_MM; i--; }
        break;
      default:
        state = S_STOP;
        break;
    }
  }
  ps[step] = S_MM;
  b.nsteps[k] = step;
  b.matched[k] = matched;
}

// ---- host side ----------------------------------------------------------------------

// Grow-only device buffers reused across calls (a search issues many chunks).
struct DevBuf {
  void* p = nullptr;
  size_t n = 0;
  cudaError_t alloc(size_t bytes) {
    if (bytes == 0) bytes = 1;
    if (bytes <= n) return cudaSuccess;
    if (p) {
      cudaFree(p);
      g_cur -= n;
      p = nullptr;
      n = 0;
    }
    size_t want = bytes + bytes / 4;  // headroom so slowly growing chunks do not realloc each call
    cudaError_t e = cudaMalloc(&p, want);
    if (e == cudaSuccess) {
      n = want;
      g_cur += n;
      if (g_cur > g_peak) g_peak = g_cur;
    } else {
      p = nullptr;
    }
    return e;
  }
};

static DevBuf dorder, dq_p, dq_tr, dt_p, dt_tr, drow, dlen, dbt_off, dpath_off, dscratch, dbt, dscore, di2, dj2, dns,
    dmc, dpi, dpj, dps;

static bool profile_enabled() {
  static int v = -1;
  if (v < 0) {
    const char* e = getenv("HHSF_CUDA_PROFILE");
    v = (e && e[0] == '1') ? 1 : 0;
  }
  return v == 1;
}

HHSF_EXPORT int hhsf_cuda_viterbi(const HhsfViterbiBatch* h) {
  const int nt = h->ntemplates;
  if (nt <= 0) return 0;
  const bool prof = profile_enabled();
  cudaEvent_t ev[4];
  if (prof) {
    for (int e = 0; e < 4; ++e) CK(cudaEventCreate(&ev[e]));
    CK(cudaEventRecord(ev[0]));
  }
  std::vector<int64_t> bt_off(nt);
  std::vector<int> order(nt);
  for (int k = 0; k < nt; ++k) order[k] = k;
  std::sort(order.begin(), order.end(), [&](int a, int c) { return h->t_len[a] > h->t_len[c]; });
  int64_t bt_total = 0;
  for (int k = 0; k < nt; ++k) {
    bt_off[k] = bt_total;
    bt_total += (int64_t)((h->lq + 31) / 32) * (h->t_len[k] + 32) * 32;
  }
  const size_t qrows = (size_t)h->lq + 1;
  CK(dorder.alloc(nt * sizeof(int)));
  CK(dq_p.alloc(qrows * 20 * sizeof(float)));
  CK(dq_tr.alloc(qrows * 7 * sizeof(float)));
  CK(dt_p.alloc((size_t)h->t_rows_total * 20 * sizeof(float)));
  CK(dt_tr.alloc((size_t)h->t_rows_total * 7 * sizeof(float)));
  CK(drow.alloc(nt * sizeof(int64_t)));
  CK(dlen.alloc(nt * sizeof(int)));
  CK(dbt_off.alloc(nt * sizeof(int64_t)));
  CK(dpath_off.alloc(nt * sizeof(int64_t)));
  CK(dscratch.alloc((size_t)h->t_rows_total * 5 * sizeof(float)));
  CK(dbt.alloc((size_t)bt_total));
  CK(dscore.alloc(nt * sizeof(float)));
  CK(di2.alloc(nt * sizeof(int)));
  CK(dj2.alloc(nt * sizeof(int)));
  CK(dns.alloc(nt * sizeof(int)));
  CK(dmc.alloc(nt * sizeof(int)));
  CK(dpi.alloc((size_t)h->path_total * sizeof(int)));
  CK(dpj.alloc((size_t)h->path_total * sizeof(int)));
  CK(dps.alloc((size_t)h->path_total));
  CK(cudaMemcpy(dorder.p, order.data(), nt * sizeof(int), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dq_p.p, h->q_p, qrows * 20 * sizeof(float), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dq_tr.p, h->q_tr, qrows * 7 * sizeof(float), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dt_p.p, h->t_p, (size_t)h->t_rows_total * 20 * sizeof(float), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dt_tr.p, h->t_tr, (size_t)h->t_rows_total * 7 * sizeof(float), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(drow.p, h->t_row_off, nt * sizeof(int64_t), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dlen.p, h->t_len, nt * sizeof(int), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dbt_off.p, bt_off.data(), nt * sizeof(int64_t), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dpath_off.p, h->path_off, nt * sizeof(int64_t), cudaMemcpyHostToDevice));
  if (prof) CK(cudaEventRecord(ev[1]));

  DevBatch b;
  b.lq = h->lq;
  b.nt = nt;
  b.local = h->local;
  b.shift = h->shift;
  b.pen_q = h->penalty_gap_query;
  b.pen_t = h->penalty_gap_template;
  b.q_p = (const float*)dq_p.p;
  b.q_tr = (const float*)dq_tr.p;
  b.t_p = (const float*)dt_p.p;
  b.t_tr = (const float*)dt_tr.p;
  b.t_row_off = (const int64_t*)drow.p;
  b.t_len = (const int*)dlen.p;
  b.order = (const int*)dorder.p;
  b.bt_off = (const int64_t*)dbt_off.p;
  b.path_off = (const int64_t*)dpath_off.p;
  b.scratch = (float*)dscratch.p;
  b.bt = (unsigned char*)dbt.p;
  b.score = (float*)dscore.p;
  b.i2 = (int*)di2.p;
  b.j2 = (int*)dj2.p;
  b.nsteps = (int*)dns.p;
  b.matched = (int*)dmc.p;
  b.path_i = (int*)dpi.p;
  b.path_j = (int*)dpj.p;
  b.path_state = (unsigned char*)dps.p;
  const int threads = 128;  // 4 warps = 4 templates per block
  const int64_t total_threads = (int64_t)nt * 32;
  viterbi_warp_kernel<<<(unsigned)((total_threads + threads - 1) / threads), threads>>>(b);
  CK(cudaGetLastError());
  if (prof) CK(cudaEventRecord(ev[2]));
  CK(cudaDeviceSynchronize());
  CK(cudaMemcpy(h->score, dscore.p, nt * sizeof(float), cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(h->i2, di2.p, nt * sizeof(int), cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(h->j2, dj2.p, nt * sizeof(int), cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(h->nsteps, dns.p, nt * sizeof(int), cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(h->matched_cols, dmc.p, nt * sizeof(int), cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(h->path_i, dpi.p, (size_t)h->path_total * sizeof(int), cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(h->path_j, dpj.p, (size_t)h->path_total * sizeof(int), cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(h->path_state, dps.p, (size_t)h->path_total, cudaMemcpyDeviceToHost));
  if (prof) {
    CK(cudaEventRecord(ev[3]));
    CK(cudaEventSynchronize(ev[3]));
    float a, b2, c;
    CK(cudaEventElapsedTime(&a, ev[0], ev[1]));
    CK(cudaEventElapsedTime(&b2, ev[1], ev[2]));
    CK(cudaEventElapsedTime(&c, ev[2], ev[3]));
    double cells = 0;
    for (int k = 0; k < nt; ++k) cells += (double)h->lq * h->t_len[k];
    fprintf(stderr, "[cuda] viterbi nt=%d lq=%d cells=%.3g: alloc+H2D %.2f ms, kernel %.2f ms (%.2f Gcell/s), D2H %.2f ms\n", nt,
            h->lq, cells, a, b2, cells / (b2 * 1e6), c);
    for (int e = 0; e < 4; ++e) cudaEventDestroy(ev[e]);
  }
  return 0;
}
