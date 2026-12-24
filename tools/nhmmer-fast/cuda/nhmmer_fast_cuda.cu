// Clean-room CUDA 13 / CUDA 12 backend for nhmmer-fast (ABI v3):
//   1. Warp-cooperative sub-window SSV kernel (`nf_cuda_ssv_segments`):
//      Exact signed-int8 saturating integer DP matching CPU scalar/AVX2/AVX-512 bit-for-bit.
//   2. Warp-cooperative register-resident exact int16 Viterbi filter (`nf_cuda_vit`):
//      1 warp per candidate window, mm/im/dm in registers, transitions & emissions in shared
//      memory, exact 5-shuffle int32-sum D->D prefix scan (zero global DP traffic!), fallback
//      to coalesced global-DP kernel for M > 1024.
//   3. Coalesced GPU-resident fused Forward + Backward + Posterior Decoding + Optimal Accuracy
//      + OA Traceback (`nf_cuda_align_oa`) for `hmmalign`: zero DP matrix PCIe transfers,
//      returning only compact per-sequence trace arrays (100% byte-identical to CPU with --fmad=false).
//
// Compiled with static cudart (-cudart static) and hidden symbols (-fvisibility=hidden);
// the ONLY runtime GPU dependency is the NVIDIA driver (libcuda.so.1).

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vector>

#define NF_ABI_VERSION 3
#define MAX_KP 29
#define MAX_TC 64
#define VIT_OVERFLOW 0x7fffffff
#define FULL 0xffffffffu

// Trace state codes matching src/trace.rs
#define T_BOGUS 0
#define T_M 1
#define T_D 2
#define T_I 3
#define T_S 4
#define T_N 5
#define T_B 6
#define T_E 7
#define T_C 8
#define T_T 9
#define T_J 10

struct VitJob {
  int64_t seq_off;
  int32_t len;
  int32_t move_w;
};

struct SsvSegJob {
  int64_t seq_off;
  int32_t seg_len;
  int32_t sub_step;
  int64_t out_off;
  int32_t n_sub;
  int32_t pad;
};

struct AlignOaJob {
  int64_t seq_off;
  int32_t len;
  int32_t tr_cap;
  int64_t tr_off;
};

struct NfCtx {
  int device = 0;
  int sm_count = 0;
  size_t total_mem = 0;

  // SSV state
  uint8_t *d_tab = nullptr;    size_t tab_cap = 0;
  int64_t *d_moff = nullptr;   size_t moff_cap = 0;
  int32_t *d_mP = nullptr;     size_t mP_cap = 0;
  uint8_t *d_seq = nullptr;    size_t seq_cap = 0;
  SsvSegJob *d_sjobs = nullptr; size_t sjobs_cap = 0;
  uint8_t *d_sout = nullptr;   size_t sout_cap = 0;
  std::vector<int32_t> h_P;
  int nmodels = 0;
  int ssv_kp = 18;

  // Fused hmmalign Forward/Backward/Posterior/OA/Trace state (100% GPU-resident DP!)
  float *d_rfv = nullptr;      size_t rfv_cap = 0;
  float *d_tfv = nullptr;      size_t tfv_cap = 0;
  float *d_nt8 = nullptr;      size_t nt8_cap = 0;
  AlignOaJob *d_ajobs = nullptr; size_t ajobs_cap = 0;
  int64_t *d_wrow_off = nullptr; size_t wrow_cap = 0;
  float *d_pp = nullptr;       size_t pp_cap = 0;
  float *d_oa = nullptr;       size_t oa_cap = 0;
  float *d_xpp = nullptr;      size_t xpp_cap = 0;
  float *d_xoa = nullptr;      size_t xoa_cap = 0;
  float *d_bck = nullptr;      size_t bck_cap = 0;
  uint8_t *d_tst = nullptr;    size_t tst_cap = 0;
  int32_t *d_tk = nullptr;     size_t tk_cap = 0;
  int32_t *d_ti = nullptr;     size_t ti_cap = 0;
  float *d_tpp = nullptr;      size_t tpp_cap = 0;
  int32_t *d_tlen = nullptr;   size_t tlen_cap = 0;
  int32_t *d_flags = nullptr;  size_t flags_cap = 0;
  int fb_m = 0, fb_q = 0, fb_kp = 18;
  float fb_xe_move = 1.0f, fb_xe_loop = 0.0f;

  // Viterbi GPU filter state (exact int16 saturating arithmetic!)
  int16_t *d_vtr = nullptr;    size_t vtr_cap = 0;
  int16_t *d_vem = nullptr;    size_t vem_cap = 0;
  VitJob *d_vjobs = nullptr;   size_t vjobs_cap = 0;
  int16_t *d_vdp = nullptr;    size_t vdp_cap = 0;
  int32_t *d_vout = nullptr;   size_t vout_cap = 0;
  int vit_m = 0, vit_kp = 18;
  int16_t vit_e_loop = 0, vit_e_move = 0;
  bool vit_dd_nonpos = true;

  cudaStream_t stream = nullptr;
  char err[256] = {0};
};

static NfCtx g;

static int fail(const char *what, cudaError_t e) {
  snprintf(g.err, sizeof g.err, "%s: %s", what, cudaGetErrorString(e));
  return -1;
}

#define CK(x, what) do { cudaError_t _e = (x); if (_e != cudaSuccess) return fail(what, _e); } while (0)

template <typename T>
static int grow(T **p, size_t *cap, size_t n, const char *what) {
  if (n <= *cap) return 0;
  if (*p) cudaFree(*p);
  *p = nullptr;
  *cap = 0;
  size_t nc = n + n / 4 + 1024;
  CK(cudaMalloc((void **)p, nc * sizeof(T)), what);
  *cap = nc;
  return 0;
}

// ------------------------------------------------------------------ 1. Sub-window SSV kernel

__device__ __forceinline__ int subs_i8(int a, int b_u8) {
  int b = (int)(int8_t)(uint8_t)b_u8;
  int d = a - b;
  if (d < -128) d = -128;
  if (d > 127) d = 127;
  return d;
}

template <int TC>
__global__ void __launch_bounds__(128) ssv_subwin_kernel(
    const uint8_t *__restrict__ tab,
    int P,
    int kp,
    const uint8_t *__restrict__ seq,
    const SsvSegJob *__restrict__ jobs,
    int njobs,
    uint8_t *__restrict__ out) {
  constexpr int NW = TC / 4;
  extern __shared__ uint32_t sh[];  // [kp][NW][32]

  const int total_words = kp * NW * 32;
  for (int idx = threadIdx.x; idx < total_words; idx += blockDim.x) {
    const int l = idx & 31;
    const int w = (idx >> 5) % NW;
    const int x = idx / (NW * 32);
    uint32_t word = 0;
#pragma unroll
    for (int b = 0; b < 4; b++) {
      const int k = l * TC + 4 * w + b;
      const uint32_t byte = (k < P) ? tab[(size_t)x * P + k] : 127u;
      word |= byte << (8 * b);
    }
    sh[idx] = word;
  }
  __syncthreads();

  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int nwarp = blockDim.x >> 5;
  const int job_idx = blockIdx.x * nwarp + warp;
  if (job_idx >= njobs) return;

  const SsvSegJob jb = jobs[job_idx];
  const uint8_t *S = seq + jb.seq_off;
  const int seg_len = jb.seg_len;
  const int sub_step = jb.sub_step;
  const int n_sub = jb.n_sub;
  uint8_t *dst = out + jb.out_off;

  int v[TC];
#pragma unroll
  for (int c = 0; c < TC; c++) v[c] = -128;

  for (int u = 0; u < n_sub; u++) {
    const int i_start = u * sub_step;
    const int i_end = min(i_start + sub_step, seg_len);
    int xe = -128;
    for (int i0 = i_start; i0 < i_end; i0 += 32) {
      const int nr = min(32, i_end - i0);
      const int xl = (lane < nr) ? (int)S[i0 + lane] : 0;
      for (int j = 0; j < nr; j++) {
        const int x = __shfl_sync(FULL, xl, j);
        int carry = __shfl_up_sync(FULL, v[TC - 1], 1);
        if (lane == 0) carry = -128;
        const uint32_t *row = sh + x * (NW * 32) + lane;
#pragma unroll
        for (int w = NW - 1; w >= 0; w--) {
          const uint32_t sw = row[w * 32];
#pragma unroll
          for (int b = 3; b >= 0; b--) {
            const int c = 4 * w + b;
            const int prev = (c == 0) ? carry : v[c - 1];
            const int sc = (int)((sw >> (8 * b)) & 0xffu);
            const int nv = subs_i8(prev, sc);
            v[c] = nv;
            if (nv > xe) xe = nv;
          }
        }
      }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      int other = __shfl_xor_sync(FULL, xe, off);
      if (other > xe) xe = other;
    }
    if (lane == 0) {
      dst[u] = (xe >= -1) ? 255u : (uint8_t)(int8_t)xe;
    }
  }
}

static const int TCS[] = {4, 8, 12, 16, 20, 24, 32, 40, 48, 64};
static const int NTCS = sizeof(TCS) / sizeof(TCS[0]);

static int bucket_of(int P) {
  const int c = (P + 31) / 32;
  for (int b = 0; b < NTCS; b++)
    if (c <= TCS[b]) return b;
  return -1;
}

template <int TC>
static int launch_ssv_segs(const uint8_t *tab, int P, int kp, int njobs) {
  const int nwarp = 4;
  const int nblocks = (njobs + nwarp - 1) / nwarp;
  const size_t shbytes = (size_t)kp * (TC / 4) * 32 * 4;
  if (shbytes > 48 * 1024) {
    CK(cudaFuncSetAttribute(ssv_subwin_kernel<TC>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)shbytes),
       "set max dynamic shmem");
  }
  ssv_subwin_kernel<TC><<<(unsigned)nblocks, nwarp * 32, shbytes, g.stream>>>(
      tab, P, kp, g.d_seq, g.d_sjobs, njobs, g.d_sout);
  CK(cudaGetLastError(), "launch ssv_subwin_kernel");
  return 0;
}

// ------------------------------------------------------------------ 2. Exact int16 GPU Viterbi filter

__device__ __forceinline__ int16_t sat16(int v) {
  if (v > 32767) return 32767;
  if (v < -32768) return -32768;
  return (int16_t)v;
}

__device__ __forceinline__ int sat16_i(int v) {
  if (v > 32767) return 32767;
  if (v < -32768) return -32768;
  return v;
}

// Warp-cooperative register-resident exact int16 Viterbi (`M <= 1024`, all `dd <= 0`).
// 1 warp per candidate window -> zero global DP traffic, shared-memory trans & emissions,
// exact 5-shuffle int32-sum D->D prefix scan! 100% bit-identical to `vit_reference`.
template <int TC>
__global__ void __launch_bounds__(128) vit_warp_kernel(
    const int16_t *__restrict__ g_tr,
    const int16_t *__restrict__ g_em,
    int M,
    int kp,
    int16_t e_loop,
    int16_t e_move,
    const uint8_t *__restrict__ seq,
    const VitJob *__restrict__ jobs,
    int njobs,
    int32_t *__restrict__ out_xc) {
  extern __shared__ int16_t sh_v[];
  // Layout (bank-conflict-free along lane 0..31):
  //   sh_tr[(c * 8 + field) * 32 + lane]   size = TC * 8 * 32
  //   sh_em[(x * TC + c) * 32 + lane]      size = kp * TC * 32
  int16_t *sh_tr = sh_v;
  int16_t *sh_em = sh_v + TC * 8 * 32;

  const int16_t NEG = -32768;
  const int tr_elems = TC * 8 * 32;
  for (int idx = threadIdx.x; idx < tr_elems; idx += blockDim.x) {
    const int lane_i = idx & 31;
    const int rem = idx >> 5;
    const int field = rem & 7;
    const int c = rem >> 3;
    const int k = lane_i * TC + c + 1;
    sh_tr[idx] = (k <= M) ? g_tr[(size_t)k * 8 + field] : NEG;
  }
  const int em_elems = kp * TC * 32;
  for (int idx = threadIdx.x; idx < em_elems; idx += blockDim.x) {
    const int lane_i = idx & 31;
    const int rem = idx >> 5;
    const int c = rem % TC;
    const int x = rem / TC;
    const int k = lane_i * TC + c + 1;
    sh_em[idx] = (k <= M) ? g_em[(size_t)k * kp + x] : NEG;
  }
  __syncthreads();

  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int nwarp = blockDim.x >> 5;
  const int job_idx = blockIdx.x * nwarp + warp;
  if (job_idx >= njobs) return;

  const VitJob jb = jobs[job_idx];
  const uint8_t *S = seq + jb.seq_off;
  const int L = jb.len;
  const int mv = jb.move_w;

  // Precompute lane's exact D->D attenuation sum (clamped to -65536; always <= 0)
  int lane_dd_sum = 0;
#pragma unroll
  for (int c = 0; c < TC; c++) {
    lane_dd_sum += (int)sh_tr[(c * 8 + 7) * 32 + lane];
    if (lane_dd_sum < -65536) lane_dd_sum = -65536;
  }

  int16_t mm[TC];
  int16_t im[TC];
  int16_t dm[TC];
#pragma unroll
  for (int c = 0; c < TC; c++) {
    mm[c] = NEG;
    im[c] = NEG;
    dm[c] = NEG;
  }

  const int xn = 12000;
  int xb = (int)(int16_t)(xn + mv);
  int xj = NEG;
  int xc = NEG;

  for (int i0 = 0; i0 < L; i0 += 32) {
    const int nr = min(32, L - i0);
    const int xl = (lane < nr) ? (int)S[i0 + lane] : 0;
    for (int j = 0; j < nr; j++) {
      const int x = __shfl_sync(FULL, xl, j);
      int mp = __shfl_up_sync(FULL, (int)mm[TC - 1], 1);
      int ip = __shfl_up_sync(FULL, (int)im[TC - 1], 1);
      int dp = __shfl_up_sync(FULL, (int)dm[TC - 1], 1);
      if (lane == 0) { mp = NEG; ip = NEG; dp = NEG; }

      int dcur = NEG;
      int xe = NEG;
      const int16_t *em_row = sh_em + (x * TC) * 32 + lane;

#pragma unroll
      for (int c = 0; c < TC; c++) {
        const int16_t *tr_c = sh_tr + (c * 8) * 32 + lane;
        const int t_bm = (int)tr_c[0 * 32];
        const int t_mm = (int)tr_c[1 * 32];
        const int t_im = (int)tr_c[2 * 32];
        const int t_dm = (int)tr_c[3 * 32];
        const int t_md = (int)tr_c[4 * 32];
        const int t_mi = (int)tr_c[5 * 32];
        const int t_ii = (int)tr_c[6 * 32];
        const int t_dd = (int)tr_c[7 * 32];

        int sv = sat16_i(xb + t_bm);
        int v1 = sat16_i(mp + t_mm); if (v1 > sv) sv = v1;
        int v2 = sat16_i(ip + t_im); if (v2 > sv) sv = v2;
        int v3 = sat16_i(dp + t_dm); if (v3 > sv) sv = v3;
        sv = sat16_i(sv + (int)em_row[c * 32]);
        if (sv > xe) xe = sv;

        mp = (int)mm[c];
        ip = (int)im[c];
        dp = (int)dm[c];

        int iv = sat16_i(mp + t_mi);
        int iv2 = sat16_i(ip + t_ii);
        if (iv2 > iv) iv = iv2;
        im[c] = (int16_t)iv;
        mm[c] = (int16_t)sv;
        dm[c] = (int16_t)dcur;

        int nd = sat16_i(sv + t_md);
        int nd2 = sat16_i(dcur + t_dd);
        dcur = (nd > nd2) ? nd : nd2;
      }

      // Cross-lane exact D->D prefix scan (only if any lane emits a non-NEG delete!)
      if (__any_sync(FULL, dcur > NEG)) {
        int d_out = dcur;
        int d_sum = lane_dd_sum;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
          int prev_out = __shfl_up_sync(FULL, d_out, off);
          int prev_sum = __shfl_up_sync(FULL, d_sum, off);
          if (lane >= off) {
            int prop = sat16_i(prev_out + d_sum);
            if (prop > d_out) d_out = prop;
            int ns = prev_sum + d_sum;
            d_sum = (ns < -65536) ? -65536 : ns;
          }
        }
        int carry_d = __shfl_up_sync(FULL, d_out, 1);
        if (lane == 0) carry_d = NEG;
        if (carry_d > (int)dm[0]) {
          for (int c = 0; c < TC; c++) {
            if (carry_d <= (int)dm[c]) break;
            dm[c] = (int16_t)carry_d;
            const int t_dd = (int)sh_tr[(c * 8 + 7) * 32 + lane];
            carry_d = sat16_i(carry_d + t_dd);
          }
        }
      }

      // Warp-reduce xe across all 32 lanes (all lanes receive identical max xe)
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        int other = __shfl_xor_sync(FULL, xe, off);
        if (other > xe) xe = other;
      }
      if (xe >= 32767) {
        if (lane == 0) out_xc[job_idx] = VIT_OVERFLOW;
        return;
      }
      int nxc = sat16_i(xe + (int)e_move);
      if (nxc > xc) xc = nxc;
      int nxj = sat16_i(xe + (int)e_loop);
      if (nxj > xj) xj = nxj;
      int nxb = sat16_i(xj + mv);
      int xb0 = sat16_i(xn + mv);
      xb = (nxb > xb0) ? nxb : xb0;
    }
  }
  if (lane == 0) out_xc[job_idx] = xc;
}

// Fallback exact int16 Viterbi for very large models (M > 1024)
__global__ void __launch_bounds__(128) vit_filter_kernel(
    const int16_t *__restrict__ g_tr,
    const int16_t *__restrict__ g_em,
    int M,
    int kp,
    int16_t e_loop,
    int16_t e_move,
    const uint8_t *__restrict__ seq,
    const VitJob *__restrict__ jobs,
    int njobs,
    int16_t *__restrict__ dp_pool,
    int32_t *__restrict__ out_xc) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= njobs) return;

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int stride_k = 32;
  const size_t warp_stride = (size_t)3 * (M + 1) * 32;
  int16_t *mm = dp_pool + (size_t)warp * warp_stride + lane;
  int16_t *im = mm + (size_t)(M + 1) * 32;
  int16_t *dm = im + (size_t)(M + 1) * 32;

  const VitJob jb = jobs[tid];
  const uint8_t *S = seq + jb.seq_off;
  const int L = jb.len;
  const int mv = jb.move_w;

  const int16_t NEG = -32768;
  const int16_t BASE_W = 12000;
  for (int k = 0; k <= M; k++) {
    mm[k * stride_k] = NEG;
    im[k * stride_k] = NEG;
    dm[k * stride_k] = NEG;
  }

  int xn = BASE_W;
  int xb = (int)(int16_t)(xn + mv);
  int xj = NEG;
  int xc = NEG;

  for (int i = 0; i < L; i++) {
    const int x = (int)S[i];
    int mp = NEG, ip = NEG, dp = NEG;
    int dcur = NEG;
    int xe = NEG;
    for (int k = 1; k <= M; k++) {
      const int16_t *t = g_tr + k * 8;
      int sv = sat16_i(xb + (int)t[0]);
      int v1 = sat16_i(mp + (int)t[1]); if (v1 > sv) sv = v1;
      int v2 = sat16_i(ip + (int)t[2]); if (v2 > sv) sv = v2;
      int v3 = sat16_i(dp + (int)t[3]); if (v3 > sv) sv = v3;
      sv = sat16_i(sv + (int)g_em[k * kp + x]);
      if (sv > xe) xe = sv;

      mp = (int)mm[k * stride_k];
      ip = (int)im[k * stride_k];
      dp = (int)dm[k * stride_k];

      int iv = sat16_i(mp + (int)t[5]);
      int iv2 = sat16_i(ip + (int)t[6]);
      if (iv2 > iv) iv = iv2;
      im[k * stride_k] = (int16_t)iv;
      mm[k * stride_k] = (int16_t)sv;
      dm[k * stride_k] = (int16_t)dcur;

      int nd = sat16_i(sv + (int)t[4]);
      int nd2 = sat16_i(dcur + (int)t[7]);
      dcur = (nd > nd2) ? nd : nd2;
    }
    if (xe >= 32767) {
      out_xc[tid] = VIT_OVERFLOW;
      return;
    }
    int nxc = sat16_i(xe + (int)e_move);
    if (nxc > xc) xc = nxc;
    int nxj = sat16_i(xe + (int)e_loop);
    if (nxj > xj) xj = nxj;
    int nxb = sat16_i(xj + mv);
    int xb0 = sat16_i(xn + mv);
    xb = (nxb > xb0) ? nxb : xb0;
  }
  out_xc[tid] = xc;
}

template <int TC>
static int launch_vit_warp(int njobs) {
  const int nwarp = 4;
  const int nblocks = (njobs + nwarp - 1) / nwarp;
  const size_t shbytes = (size_t)(TC * 8 + g.vit_kp * TC) * 32 * sizeof(int16_t);
  if (shbytes > 48 * 1024) {
    CK(cudaFuncSetAttribute(vit_warp_kernel<TC>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)shbytes),
       "set vit_warp shmem");
  }
  vit_warp_kernel<TC><<<(unsigned)nblocks, nwarp * 32, shbytes, g.stream>>>(
      g.d_vtr, g.d_vem, g.vit_m, g.vit_kp, g.vit_e_loop, g.vit_e_move,
      g.d_seq, g.d_vjobs, njobs, g.d_vout);
  CK(cudaGetLastError(), "launch vit_warp_kernel");
  return 0;
}

// ------------------------------------------------------------------ 3. Fused GPU-resident hmmalign (FB + Post + OA + Trace)

__device__ __forceinline__ float4 f4_zero() { return make_float4(0.0f, 0.0f, 0.0f, 0.0f); }
__device__ __forceinline__ float4 f4_splat(float v) { return make_float4(v, v, v, v); }
__device__ __forceinline__ float4 f4_add(float4 a, float4 b) {
  return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}
__device__ __forceinline__ float4 f4_mul(float4 a, float4 b) {
  return make_float4(__fmul_rn(a.x, b.x), __fmul_rn(a.y, b.y), __fmul_rn(a.z, b.z), __fmul_rn(a.w, b.w));
}
__device__ __forceinline__ float4 f4_max(float4 a, float4 b) {
  return make_float4(a.x > b.x ? a.x : b.x, a.y > b.y ? a.y : b.y, a.z > b.z ? a.z : b.z, a.w > b.w ? a.w : b.w);
}
__device__ __forceinline__ float4 f4_gt0_and(float4 t, float4 v) {
  return make_float4(t.x > 0.0f ? v.x : 0.0f, t.y > 0.0f ? v.y : 0.0f,
                     t.z > 0.0f ? v.z : 0.0f, t.w > 0.0f ? v.w : 0.0f);
}
__device__ __forceinline__ float4 f4_rshiftz(float4 a) { return make_float4(0.0f, a.x, a.y, a.z); }
__device__ __forceinline__ float4 f4_rshift_ninf(float4 a) { return make_float4(-INFINITY, a.x, a.y, a.z); }
__device__ __forceinline__ float4 f4_lshiftz(float4 a) { return make_float4(a.y, a.z, a.w, 0.0f); }
__device__ __forceinline__ float f4_hsum(float4 a) { return (a.x + a.y) + (a.z + a.w); }
__device__ __forceinline__ float f4_hmax(float4 a) {
  float m0 = a.x > a.y ? a.x : a.y;
  float m1 = a.z > a.w ? a.z : a.w;
  return m0 > m1 ? m0 : m1;
}
__device__ __forceinline__ float f4_lane(float4 a, int r) {
  return r == 0 ? a.x : (r == 1 ? a.y : (r == 2 ? a.z : a.w));
}
__device__ __forceinline__ float fmax_exact(float a, float b) { return a > b ? a : b; }

// Coalesced warp-strided DP indexing:
//   dp_row(base, i, idx, stride32, lane) = base[((size_t)i * stride + idx) * 32 + lane]
//   x_row(base, i, cell, lane)           = base[((size_t)i * 6 + cell) * 32 + lane]
// All 32 threads in a warp access contiguous 128-byte cache lines!
__global__ void __launch_bounds__(64) align_oa_kernel(
    const float4 *__restrict__ g_rfv,
    const float4 *__restrict__ g_tfv,
    const float *__restrict__ g_nt8,
    int M,
    int Q,
    int kp,
    int use_shmem,
    float xe_move,
    float xe_loop,
    const uint8_t *__restrict__ seq,
    const AlignOaJob *__restrict__ jobs,
    const int64_t *__restrict__ warp_row_off,
    int njobs,
    float4 *__restrict__ d_pp_all,
    float4 *__restrict__ d_oa_all,
    float *__restrict__ d_xpp_all,
    float *__restrict__ d_xoa_all,
    float4 *__restrict__ d_bck_all,
    uint8_t *__restrict__ out_st,
    int32_t *__restrict__ out_k,
    int32_t *__restrict__ out_i,
    float *__restrict__ out_pp,
    int32_t *__restrict__ out_len,
    int32_t *__restrict__ flags) {
  extern __shared__ float4 sh_f4[];
  const float4 *rfv = g_rfv;
  const float4 *tfv = g_tfv;
  if (use_shmem) {
    const int n_tfv = 8 * Q;
    const int n_rfv = kp * Q;
    for (int idx = threadIdx.x; idx < n_tfv; idx += blockDim.x) sh_f4[idx] = g_tfv[idx];
    for (int idx = threadIdx.x; idx < n_rfv; idx += blockDim.x) sh_f4[n_tfv + idx] = g_rfv[idx];
    __syncthreads();
    tfv = sh_f4;
    rfv = sh_f4 + n_tfv;
  }

  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= njobs) return;

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const AlignOaJob jb = jobs[tid];
  const int L = jb.len;
  const uint8_t *dsq = seq + jb.seq_off;

  const int stride = 3 * Q;
  const size_t row_base = (size_t)warp_row_off[warp];
  float4 *pp_base = d_pp_all + row_base * stride * 32 + lane;
  float4 *oa_base = d_oa_all + row_base * stride * 32 + lane;
  float *xpp_base = d_xpp_all + row_base * 6 * 32 + lane;
  float *xoa_base = d_xoa_all + row_base * 6 * 32 + lane;
  float4 *bcur = d_bck_all + (size_t)warp * 2 * stride * 32 + lane;
  float4 *bnxt = bcur + (size_t)stride * 32;

#define PP(row, idx)   pp_base[((size_t)(row) * stride + (idx)) * 32]
#define OA(row, idx)   oa_base[((size_t)(row) * stride + (idx)) * 32]
#define XPP(row, cell) xpp_base[((size_t)(row) * 6 + (cell)) * 32]
#define XOA(row, cell) xoa_base[((size_t)(row) * 6 + (cell)) * 32]
#define BCUR(idx)      bcur[(size_t)(idx) * 32]
#define BNXT(idx)      bnxt[(size_t)(idx) * 32]

  // Unihit local length config (nj = 0)
  const float pmove = 2.0f / ((float)L + 2.0f);
  const float ploop = 1.0f - pmove;
  const float x_n_move = pmove, x_n_loop = ploop;
  const float x_c_move = pmove, x_c_loop = ploop;
  const float x_j_move = 0.0f,  x_j_loop = 0.0f;

  // --- 1. Forward pass ---
  for (int q = 0; q < Q; q++) {
    PP(0, q * 3 + 0) = f4_zero();
    PP(0, q * 3 + 1) = f4_zero();
    PP(0, q * 3 + 2) = f4_zero();
  }
  XPP(0, 0) = 0.0f;
  XPP(0, 1) = 1.0f;
  XPP(0, 2) = 0.0f;
  XPP(0, 3) = 0.0f;
  XPP(0, 4) = x_n_move;
  XPP(0, 5) = 1.0f;

  const float4 *dd = tfv + 7 * Q;

  for (int i = 1; i <= L; i++) {
    const int x = (int)dsq[i];
    const float4 *rp = rfv + x * Q;

    float4 dcv = f4_zero();
    float4 xev = f4_zero();
    const float4 xbv = f4_splat(XPP(i - 1, 4));
    float4 mpv = f4_rshiftz(PP(i - 1, (Q - 1) * 3 + 0));
    float4 dpv = f4_rshiftz(PP(i - 1, (Q - 1) * 3 + 1));
    float4 ipv = f4_rshiftz(PP(i - 1, (Q - 1) * 3 + 2));

    for (int q = 0; q < Q; q++) {
      const float4 *t = tfv + 7 * q;
      float4 sv = f4_mul(xbv, t[0]);
      sv = f4_add(sv, f4_mul(mpv, t[1]));
      sv = f4_add(sv, f4_mul(ipv, t[2]));
      sv = f4_add(sv, f4_mul(dpv, t[3]));
      sv = f4_mul(sv, rp[q]);
      xev = f4_add(xev, sv);

      mpv = PP(i - 1, q * 3 + 0);
      dpv = PP(i - 1, q * 3 + 1);
      ipv = PP(i - 1, q * 3 + 2);

      PP(i, q * 3 + 0) = sv;
      PP(i, q * 3 + 1) = dcv;
      dcv = f4_mul(sv, t[4]);

      float4 isv = f4_mul(mpv, t[5]);
      isv = f4_add(isv, f4_mul(ipv, t[6]));
      PP(i, q * 3 + 2) = isv;
    }

    dcv = f4_rshiftz(dcv);
    for (int q = 0; q < Q; q++) {
      float4 v = f4_add(dcv, PP(i, q * 3 + 1));
      PP(i, q * 3 + 1) = v;
      dcv = f4_mul(v, dd[q]);
    }
    for (int j = 1; j < 4; j++) {
      dcv = f4_rshiftz(dcv);
      for (int q = 0; q < Q; q++) {
        PP(i, q * 3 + 1) = f4_add(dcv, PP(i, q * 3 + 1));
        dcv = f4_mul(dcv, dd[q]);
      }
    }
    for (int q = 0; q < Q; q++) xev = f4_add(xev, PP(i, q * 3 + 1));

    const float xe = f4_hsum(xev);
    const float xn = XPP(i - 1, 1) * x_n_loop;
    const float xj = XPP(i - 1, 2) * x_j_loop + xe * xe_loop;
    const float xc = XPP(i - 1, 3) * x_c_loop + xe * xe_move;
    const float xb = xn * x_n_move + xj * x_j_move;
    const float sc = xn + xj + xc;
    if (!(sc > 0.0f && isfinite(sc))) { flags[tid] = 1; return; }
    const float inv = 1.0f / sc;
    const float4 invv = f4_splat(inv);
    for (int q = 0; q < Q; q++) {
      PP(i, q * 3 + 0) = f4_mul(PP(i, q * 3 + 0), invv);
      PP(i, q * 3 + 1) = f4_mul(PP(i, q * 3 + 1), invv);
      PP(i, q * 3 + 2) = f4_mul(PP(i, q * 3 + 2), invv);
    }
    XPP(i, 0) = xe * inv;
    XPP(i, 1) = xn * inv;
    XPP(i, 2) = xj * inv;
    XPP(i, 3) = xc * inv;
    XPP(i, 4) = xb * inv;
    XPP(i, 5) = sc;
  }

  // --- 2. Backward + fused in-place Posterior Decoding ---
  float bx_e = x_c_move * xe_move;
  float bx_c = x_c_move;
  float bx_j = 0.0f, bx_n = 0.0f, bx_b = 0.0f;

  const float scL = XPP(L, 5);
  const float invL = 1.0f / scL;
  bx_e *= invL;
  bx_c *= invL;
  const float4 bxe_v = f4_splat(bx_e);
  for (int q = 0; q < Q; q++) {
    BNXT(q * 3 + 0) = bxe_v;
    BNXT(q * 3 + 1) = bxe_v;
    BNXT(q * 3 + 2) = f4_zero();
  }
  float4 dcvL = f4_zero();
  for (int q = Q - 1; q >= 0; q--) {
    float4 tdd = dd[q];
    float4 tmd = tfv[7 * q + 4];
    float4 cur_d = f4_add(BNXT(q * 3 + 1), f4_mul(dcvL, tdd));
    BNXT(q * 3 + 1) = cur_d;
    BNXT(q * 3 + 0) = f4_add(BNXT(q * 3 + 0), f4_mul(dcvL, tmd));
    dcvL = cur_d;
  }
  for (int j = 1; j < 4; j++) {
    dcvL = f4_lshiftz(dcvL);
    for (int q = Q - 1; q >= 0; q--) {
      float4 tdd = dd[q];
      float4 tmd = tfv[7 * q + 4];
      BNXT(q * 3 + 1) = f4_add(BNXT(q * 3 + 1), f4_mul(dcvL, tdd));
      BNXT(q * 3 + 0) = f4_add(BNXT(q * 3 + 0), f4_mul(dcvL, tmd));
      dcvL = f4_mul(dcvL, tdd);
    }
  }
  {
    const float4 fs = f4_splat(scL);
    for (int q = 0; q < Q; q++) {
      PP(L, q * 3 + 0) = f4_mul(f4_mul(PP(L, q * 3 + 0), BNXT(q * 3 + 0)), fs);
      PP(L, q * 3 + 1) = f4_zero();
      PP(L, q * 3 + 2) = f4_mul(f4_mul(PP(L, q * 3 + 2), BNXT(q * 3 + 2)), fs);
    }
    XPP(L, 0) = 0.0f;
    XPP(L, 1) = XPP(L - 1, 1) * bx_n * x_n_loop;
    XPP(L, 2) = XPP(L - 1, 2) * bx_j * x_j_loop;
    XPP(L, 3) = XPP(L - 1, 3) * bx_c * x_c_loop;
    XPP(L, 4) = 0.0f;
  }

  for (int i = L - 1; i >= 1; i--) {
    const int x_nxt = (int)dsq[i + 1];
    const float4 *rp = rfv + x_nxt * Q;
    float4 xbv = f4_zero();
    for (int q = 0; q < Q; q++) {
      xbv = f4_add(xbv, f4_mul(f4_mul(BNXT(q * 3 + 0), rp[q]), tfv[7 * q + 0]));
    }
    bx_b = f4_hsum(xbv);
    bx_j = bx_j * x_j_loop + bx_b * x_j_move;
    bx_c = bx_c * x_c_loop;
    bx_e = bx_j * xe_loop + bx_c * xe_move;
    bx_n = bx_n * x_n_loop + bx_b * x_n_move;

    float4 m_next_0 = f4_lshiftz(f4_mul(BNXT(0), rp[0]));
    const float4 xev = f4_splat(bx_e);

    for (int q = Q - 1; q >= 0; q--) {
      const float4 *t = tfv + 7 * q;
      const float4 mn = (q == Q - 1) ? m_next_0 : f4_mul(BNXT((q + 1) * 3 + 0), rp[q + 1]);
      const float4 in = BNXT(q * 3 + 2);
      const float4 t_mm_out = (q == Q - 1) ? f4_lshiftz(tfv[1]) : tfv[7 * (q + 1) + 1];
      const float4 t_im_out = (q == Q - 1) ? f4_lshiftz(tfv[2]) : tfv[7 * (q + 1) + 2];
      const float4 t_dm_out = (q == Q - 1) ? f4_lshiftz(tfv[3]) : tfv[7 * (q + 1) + 3];

      float4 mv = f4_add(xev, f4_mul(mn, t_mm_out));
      mv = f4_add(mv, f4_mul(in, t[5]));
      float4 iv = f4_add(f4_mul(mn, t_im_out), f4_mul(in, t[6]));
      float4 dv = f4_add(xev, f4_mul(mn, t_dm_out));

      BCUR(q * 3 + 0) = mv;
      BCUR(q * 3 + 1) = dv;
      BCUR(q * 3 + 2) = iv;
    }

    float4 dcv = f4_zero();
    for (int q = Q - 1; q >= 0; q--) {
      float4 tmd = tfv[7 * q + 4];
      float4 tdd = dd[q];
      float4 cur_d = f4_add(BCUR(q * 3 + 1), f4_mul(dcv, tdd));
      BCUR(q * 3 + 1) = cur_d;
      BCUR(q * 3 + 0) = f4_add(BCUR(q * 3 + 0), f4_mul(dcv, tmd));
      dcv = cur_d;
    }
    for (int j = 1; j < 4; j++) {
      dcv = f4_lshiftz(dcv);
      for (int q = Q - 1; q >= 0; q--) {
        float4 tmd = tfv[7 * q + 4];
        float4 tdd = dd[q];
        BCUR(q * 3 + 1) = f4_add(BCUR(q * 3 + 1), f4_mul(dcv, tdd));
        BCUR(q * 3 + 0) = f4_add(BCUR(q * 3 + 0), f4_mul(dcv, tmd));
        dcv = f4_mul(dcv, tdd);
      }
    }

    const float sc = XPP(i, 5);
    const float inv = 1.0f / sc;
    const float4 invv = f4_splat(inv);
    bx_e *= inv; bx_n *= inv; bx_j *= inv; bx_c *= inv; bx_b *= inv;
    for (int q = 0; q < Q; q++) {
      BCUR(q * 3 + 0) = f4_mul(BCUR(q * 3 + 0), invv);
      BCUR(q * 3 + 1) = f4_mul(BCUR(q * 3 + 1), invv);
      BCUR(q * 3 + 2) = f4_mul(BCUR(q * 3 + 2), invv);
    }

    const float4 fsv = f4_splat(sc);
    for (int q = 0; q < Q; q++) {
      PP(i, q * 3 + 0) = f4_mul(f4_mul(PP(i, q * 3 + 0), BCUR(q * 3 + 0)), fsv);
      PP(i, q * 3 + 1) = f4_zero();
      PP(i, q * 3 + 2) = f4_mul(f4_mul(PP(i, q * 3 + 2), BCUR(q * 3 + 2)), fsv);
    }
    XPP(i, 0) = 0.0f;
    XPP(i, 1) = XPP(i - 1, 1) * bx_n * x_n_loop;
    XPP(i, 2) = XPP(i - 1, 2) * bx_j * x_j_loop;
    XPP(i, 3) = XPP(i - 1, 3) * bx_c * x_c_loop;
    XPP(i, 4) = 0.0f;

    float4 *tmp = bcur; bcur = bnxt; bnxt = tmp;
  }

  const int x1 = (int)dsq[1];
  const float4 *rp1 = rfv + x1 * Q;
  float4 xbv0 = f4_zero();
  for (int q = 0; q < Q; q++) {
    xbv0 = f4_add(xbv0, f4_mul(f4_mul(BNXT(q * 3 + 0), rp1[q]), tfv[7 * q + 0]));
  }
  const float bx0_b = f4_hsum(xbv0);
  const float bx0_n = bx_n * x_n_loop + bx0_b * x_n_move;
  if (!(bx0_n > 0.0f && isfinite(bx0_n))) { flags[tid] = 1; return; }
  const float sp = (float)(1.0 / (double)bx0_n);
  if (!isfinite(sp)) { flags[tid] = 1; return; }

  const float4 spv = f4_splat(sp);
  for (int q = 0; q < Q; q++) {
    PP(0, q * 3 + 0) = f4_zero();
    PP(0, q * 3 + 1) = f4_zero();
    PP(0, q * 3 + 2) = f4_zero();
  }
  XPP(0, 0) = 0.0f; XPP(0, 1) = 0.0f; XPP(0, 2) = 0.0f; XPP(0, 3) = 0.0f; XPP(0, 4) = 0.0f;
  for (int i = 1; i <= L; i++) {
    for (int q = 0; q < Q; q++) {
      PP(i, q * 3 + 0) = f4_mul(PP(i, q * 3 + 0), spv);
      PP(i, q * 3 + 2) = f4_mul(PP(i, q * 3 + 2), spv);
    }
    XPP(i, 1) *= sp;
    XPP(i, 2) *= sp;
    XPP(i, 3) *= sp;
  }

  // --- 3. Optimal Accuracy (matches optacc.rs::optimal_accuracy operation-for-operation!) ---
  const float4 infv = f4_splat(-INFINITY);
  for (int q = 0; q < Q; q++) {
    OA(0, q * 3 + 0) = infv;
    OA(0, q * 3 + 1) = infv;
    OA(0, q * 3 + 2) = infv;
  }
  XOA(0, 0) = -INFINITY; // XE
  XOA(0, 1) = 0.0f;      // XN
  XOA(0, 2) = -INFINITY; // XJ
  XOA(0, 3) = -INFINITY; // XC
  XOA(0, 4) = 0.0f;      // XB

  for (int i = 1; i <= L; i++) {
    float4 dcv = infv;
    float4 xev = infv;
    const float4 xbv = f4_splat(XOA(i - 1, 4));
    float4 mpv = f4_rshift_ninf(OA(i - 1, (Q - 1) * 3 + 0));
    float4 dpv = f4_rshift_ninf(OA(i - 1, (Q - 1) * 3 + 1));
    float4 ipv = f4_rshift_ninf(OA(i - 1, (Q - 1) * 3 + 2));

    for (int q = 0; q < Q; q++) {
      const float4 *t = tfv + 7 * q;
      float4 sv = f4_gt0_and(t[0], xbv);
      sv = f4_max(sv, f4_gt0_and(t[1], mpv));
      sv = f4_max(sv, f4_gt0_and(t[2], ipv));
      sv = f4_max(sv, f4_gt0_and(t[3], dpv));
      sv = f4_add(sv, PP(i, q * 3 + 0));
      xev = f4_max(xev, sv);

      mpv = OA(i - 1, q * 3 + 0);
      dpv = OA(i - 1, q * 3 + 1);
      ipv = OA(i - 1, q * 3 + 2);

      OA(i, q * 3 + 0) = sv;
      OA(i, q * 3 + 1) = dcv;
      dcv = f4_gt0_and(t[4], sv);

      float4 isv = f4_max(f4_gt0_and(t[5], mpv), f4_gt0_and(t[6], ipv));
      OA(i, q * 3 + 2) = f4_add(isv, PP(i, q * 3 + 2));
    }

    dcv = f4_rshift_ninf(dcv);
    for (int q = 0; q < Q; q++) {
      float4 v = f4_max(dcv, OA(i, q * 3 + 1));
      OA(i, q * 3 + 1) = v;
      dcv = f4_gt0_and(dd[q], v);
    }
    for (int j = 1; j < 4; j++) {
      dcv = f4_rshift_ninf(dcv);
      for (int q = 0; q < Q; q++) {
        OA(i, q * 3 + 1) = f4_max(dcv, OA(i, q * 3 + 1));
        dcv = f4_gt0_and(dd[q], dcv);
      }
    }
    for (int q = 0; q < Q; q++) xev = f4_max(xev, OA(i, q * 3 + 1));

    const float xe = f4_hmax(xev);
    XOA(i, 0) = xe;
    // Unihit local: x_j_loop == 0, xe_loop == 0, x_j_move == 0
    const float xj_t1 = (x_j_loop == 0.0f) ? 0.0f : (XOA(i - 1, 2) + XPP(i, 2));
    const float xj_t2 = (xe_loop == 0.0f) ? 0.0f : xe;
    const float xj = fmax_exact(xj_t1, xj_t2);
    XOA(i, 2) = xj;

    const float xc_t1 = (x_c_loop == 0.0f) ? 0.0f : (XOA(i - 1, 3) + XPP(i, 3));
    const float xc_t2 = (xe_move == 0.0f) ? 0.0f : xe;
    XOA(i, 3) = fmax_exact(xc_t1, xc_t2);

    const float xn = (x_n_loop == 0.0f) ? 0.0f : (XOA(i - 1, 1) + XPP(i, 1));
    XOA(i, 1) = xn;

    const float xb_t1 = (x_n_move == 0.0f) ? 0.0f : xn;
    const float xb_t2 = (x_j_move == 0.0f) ? 0.0f : xj;
    XOA(i, 4) = fmax_exact(xb_t1, xb_t2);
  }

  // --- 4. OA Traceback (matches optacc.rs::oa_trace line-for-line!) ---
  const int64_t toff = jb.tr_off;
  const int tcap = jb.tr_cap;
  int tlen = 0;
  auto emit = [&](uint8_t st, int k_v, int i_v, float pp_v) -> bool {
    if (tlen >= tcap) return false;
    out_st[toff + tlen] = st;
    out_k[toff + tlen] = k_v;
    out_i[toff + tlen] = i_v;
    out_pp[toff + tlen] = pp_v;
    tlen++;
    return true;
  };

  int i = L;
  int k = 0, q = 0, r = 0;
  if (!emit(T_T, 0, i, 0.0f) || !emit(T_C, 0, i, 0.0f)) { flags[tid] = 1; return; }
  uint8_t s0 = T_C;
  while (s0 != T_S) {
    uint8_t s1 = T_BOGUS;
    if (s0 == T_M) {
      const float *nt = g_nt8 + k * 8;
      const float xb = XOA(i - 1, 4);
      float mp = 0.0f, dp = 0.0f, ip = 0.0f;
      if (q > 0) {
        mp = f4_lane(OA(i - 1, (q - 1) * 3 + 0), r);
        dp = f4_lane(OA(i - 1, (q - 1) * 3 + 1), r);
        ip = f4_lane(OA(i - 1, (q - 1) * 3 + 2), r);
      } else if (r > 0) {
        mp = f4_lane(OA(i - 1, (Q - 1) * 3 + 0), r - 1);
        dp = f4_lane(OA(i - 1, (Q - 1) * 3 + 1), r - 1);
        ip = f4_lane(OA(i - 1, (Q - 1) * 3 + 2), r - 1);
      }
      float p0 = (nt[1] == 0.0f) ? -INFINITY : mp;
      float p1 = (nt[2] == 0.0f) ? -INFINITY : ip;
      float p2 = (nt[3] == 0.0f) ? -INFINITY : dp;
      float p3 = (nt[0] == 0.0f) ? -INFINITY : xb;
      s1 = T_M; float bv = p0;
      if (p1 > bv) { bv = p1; s1 = T_I; }
      if (p2 > bv) { bv = p2; s1 = T_D; }
      if (p3 > bv) { s1 = T_B; }
      k -= 1;
      if (q == 0) { q = Q - 1; r -= 1; } else { q -= 1; }
      i -= 1;
    } else if (s0 == T_D) {
      const float *nt = g_nt8 + k * 8;
      float mp = 0.0f, dp = 0.0f;
      if (q > 0) {
        mp = f4_lane(OA(i, (q - 1) * 3 + 0), r);
        dp = f4_lane(OA(i, (q - 1) * 3 + 1), r);
      } else if (r > 0) {
        mp = f4_lane(OA(i, (Q - 1) * 3 + 0), r - 1);
        dp = f4_lane(OA(i, (Q - 1) * 3 + 1), r - 1);
      }
      float p0 = (nt[4] == 0.0f) ? -INFINITY : mp;
      float p1 = (nt[5] == 0.0f) ? -INFINITY : dp;
      s1 = (p0 >= p1) ? T_M : T_D;
      k -= 1;
      if (q == 0) { q = Q - 1; r -= 1; } else { q -= 1; }
    } else if (s0 == T_I) {
      const float *nt = g_nt8 + k * 8;
      float mp = f4_lane(OA(i - 1, q * 3 + 0), r);
      float ip = f4_lane(OA(i - 1, q * 3 + 2), r);
      float p0 = (nt[6] == 0.0f) ? -INFINITY : mp;
      float p1 = (nt[7] == 0.0f) ? -INFINITY : ip;
      s1 = (p0 >= p1) ? T_M : T_I;
      i -= 1;
    } else if (s0 == T_N) {
      s1 = (i == 0) ? T_S : T_N;
    } else if (s0 == T_C) {
      float p0 = (x_c_loop == 0.0f) ? -INFINITY : (XOA(i - 1, 3) + XPP(i, 3));
      float p1 = (xe_move == 0.0f) ? -INFINITY : XOA(i, 0);
      s1 = (p0 > p1) ? T_C : T_E;
    } else if (s0 == T_J) {
      float p0 = (x_j_loop == 0.0f) ? -INFINITY : (XOA(i - 1, 2) + XPP(i, 2));
      float p1 = (xe_loop == 0.0f) ? -INFINITY : XOA(i, 0);
      s1 = (p0 > p1) ? T_J : T_E;
    } else if (s0 == T_E) {
      float mx = -INFINITY;
      uint8_t smx = T_BOGUS;
      int kmx = 0;
      for (int qq = 0; qq < Q; qq++) {
        float4 um = OA(i, qq * 3 + 0);
        if (um.x >= mx) { mx = um.x; smx = T_M; kmx = 0 * Q + qq + 1; }
        if (um.y >= mx) { mx = um.y; smx = T_M; kmx = 1 * Q + qq + 1; }
        if (um.z >= mx) { mx = um.z; smx = T_M; kmx = 2 * Q + qq + 1; }
        if (um.w >= mx) { mx = um.w; smx = T_M; kmx = 3 * Q + qq + 1; }
        float4 ud = OA(i, qq * 3 + 1);
        if (ud.x > mx) { mx = ud.x; smx = T_D; kmx = 0 * Q + qq + 1; }
        if (ud.y > mx) { mx = ud.y; smx = T_D; kmx = 1 * Q + qq + 1; }
        if (ud.z > mx) { mx = ud.z; smx = T_D; kmx = 2 * Q + qq + 1; }
        if (ud.w > mx) { mx = ud.w; smx = T_D; kmx = 3 * Q + qq + 1; }
      }
      if (smx == T_BOGUS) { flags[tid] = 1; return; }
      s1 = smx;
      k = kmx;
      q = (k - 1) % Q;
      r = (k - 1) / Q;
    } else if (s0 == T_B) {
      float p0 = (x_n_move == 0.0f) ? -INFINITY : XOA(i, 1);
      float p1 = (x_j_move == 0.0f) ? -INFINITY : XOA(i, 2);
      s1 = (p0 > p1) ? T_N : T_J;
    } else {
      flags[tid] = 1;
      return;
    }

    float postprob = 0.0f;
    if (s1 == T_M) postprob = f4_lane(PP(i, q * 3 + 0), r);
    else if (s1 == T_I) postprob = f4_lane(PP(i, q * 3 + 2), r);
    else if (s1 == s0) {
      if (s1 == T_N) postprob = XPP(i, 1);
      else if (s1 == T_C) postprob = XPP(i, 3);
      else if (s1 == T_J) postprob = XPP(i, 2);
    }
    if (!emit(s1, k, i, postprob)) { flags[tid] = 1; return; }
    if ((s1 == T_N || s1 == T_J || s1 == T_C) && s1 == s0) i -= 1;
    s0 = s1;
  }

  out_len[tid] = tlen;
  flags[tid] = 0;

#undef PP
#undef OA
#undef XPP
#undef XOA
#undef BCUR
#undef BNXT
}

#define NF_API __attribute__((visibility("default")))

extern "C" {

NF_API int nf_cuda_abi_version(void) { return NF_ABI_VERSION; }

NF_API const char *nf_cuda_last_error(void) { return g.err; }

NF_API int nf_cuda_open(int device, char *name, int namelen, int *sm_count, size_t *total_mem) {
  int n = 0;
  CK(cudaGetDeviceCount(&n), "cudaGetDeviceCount");
  if (n <= 0) { snprintf(g.err, sizeof g.err, "no CUDA devices"); return -1; }
  if (device < 0 || device >= n) { snprintf(g.err, sizeof g.err, "device %d out of range (%d)", device, n); return -1; }
  CK(cudaSetDevice(device), "cudaSetDevice");
  cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync);
  cudaDeviceProp p;
  CK(cudaGetDeviceProperties(&p, device), "cudaGetDeviceProperties");
  if (name && namelen > 0) { strncpy(name, p.name, namelen - 1); name[namelen - 1] = 0; }
  if (sm_count) *sm_count = p.multiProcessorCount;
  if (total_mem) *total_mem = p.totalGlobalMem;
  g.device = device;
  g.sm_count = p.multiProcessorCount;
  g.total_mem = p.totalGlobalMem;
  CK(cudaStreamCreateWithFlags(&g.stream, cudaStreamNonBlocking), "cudaStreamCreate");
  CK(cudaFree(0), "cudaFree(0)");
  return 0;
}

NF_API void nf_cuda_close(void) {
  cudaFree(g.d_tab); cudaFree(g.d_moff); cudaFree(g.d_mP);
  cudaFree(g.d_seq); cudaFree(g.d_sjobs); cudaFree(g.d_sout);
  cudaFree(g.d_rfv); cudaFree(g.d_tfv); cudaFree(g.d_nt8);
  cudaFree(g.d_ajobs); cudaFree(g.d_wrow_off);
  cudaFree(g.d_pp); cudaFree(g.d_oa); cudaFree(g.d_xpp); cudaFree(g.d_xoa); cudaFree(g.d_bck);
  cudaFree(g.d_tst); cudaFree(g.d_tk); cudaFree(g.d_ti); cudaFree(g.d_tpp);
  cudaFree(g.d_tlen); cudaFree(g.d_flags);
  cudaFree(g.d_vtr); cudaFree(g.d_vem); cudaFree(g.d_vjobs); cudaFree(g.d_vdp); cudaFree(g.d_vout);
  if (g.stream) cudaStreamDestroy(g.stream);
  g = NfCtx();
}

NF_API int nf_cuda_upload_ssv(const uint8_t *tables, size_t nbytes, const int64_t *moff, const int32_t *P, int nmodels, int kp) {
  if (kp <= 0 || kp > MAX_KP) {
    snprintf(g.err, sizeof g.err, "invalid kp=%d", kp);
    return -1;
  }
  for (int m = 0; m < nmodels; m++) {
    if (P[m] % 32 != 0 || bucket_of(P[m]) < 0) {
      snprintf(g.err, sizeof g.err, "model %d: P=%d unsupported (multiple of 32, <= %d)", m, P[m], 32 * MAX_TC);
      return -1;
    }
  }
  if (grow(&g.d_tab, &g.tab_cap, nbytes, "alloc tab")) return -1;
  if (grow(&g.d_moff, &g.moff_cap, (size_t)nmodels, "alloc moff")) return -1;
  if (grow(&g.d_mP, &g.mP_cap, (size_t)nmodels, "alloc mP")) return -1;
  CK(cudaMemcpyAsync(g.d_tab, tables, nbytes, cudaMemcpyHostToDevice, g.stream), "copy tab");
  CK(cudaMemcpyAsync(g.d_moff, moff, (size_t)nmodels * sizeof(int64_t), cudaMemcpyHostToDevice, g.stream), "copy moff");
  CK(cudaMemcpyAsync(g.d_mP, P, (size_t)nmodels * sizeof(int32_t), cudaMemcpyHostToDevice, g.stream), "copy P");
  CK(cudaStreamSynchronize(g.stream), "sync ssv upload");
  g.h_P.assign(P, P + nmodels);
  g.nmodels = nmodels;
  g.ssv_kp = kp;
  return 0;
}

NF_API int nf_cuda_set_seqs(const uint8_t *seq, size_t seq_bytes) {
  if (grow(&g.d_seq, &g.seq_cap, seq_bytes + 64, "alloc seq")) return -1;
  CK(cudaMemcpyAsync(g.d_seq, seq, seq_bytes, cudaMemcpyHostToDevice, g.stream), "copy seq");
  CK(cudaStreamSynchronize(g.stream), "sync seqs");
  return 0;
}

NF_API int nf_cuda_ssv_segments(int model_idx, const SsvSegJob *jobs, int njobs, uint8_t *out, size_t out_len) {
  if (njobs <= 0 || out_len == 0) return 0;
  if (model_idx < 0 || model_idx >= g.nmodels) {
    snprintf(g.err, sizeof g.err, "model_idx %d out of range", model_idx);
    return -1;
  }
  if (grow(&g.d_sjobs, &g.sjobs_cap, (size_t)njobs, "alloc sjobs")) return -1;
  if (grow(&g.d_sout, &g.sout_cap, out_len, "alloc sout")) return -1;
  CK(cudaMemcpyAsync(g.d_sjobs, jobs, (size_t)njobs * sizeof(SsvSegJob), cudaMemcpyHostToDevice, g.stream), "copy sjobs");

  int64_t moff = 0;
  CK(cudaMemcpyAsync(&moff, g.d_moff + model_idx, sizeof(int64_t), cudaMemcpyDeviceToHost, g.stream), "read moff");
  CK(cudaStreamSynchronize(g.stream), "sync moff");

  const uint8_t *tab = g.d_tab + moff;
  const int P = g.h_P[model_idx];
  const int b = bucket_of(P);
  int r = 0;
  switch (TCS[b]) {
    case 4:  r = launch_ssv_segs<4>(tab, P, g.ssv_kp, njobs); break;
    case 8:  r = launch_ssv_segs<8>(tab, P, g.ssv_kp, njobs); break;
    case 12: r = launch_ssv_segs<12>(tab, P, g.ssv_kp, njobs); break;
    case 16: r = launch_ssv_segs<16>(tab, P, g.ssv_kp, njobs); break;
    case 20: r = launch_ssv_segs<20>(tab, P, g.ssv_kp, njobs); break;
    case 24: r = launch_ssv_segs<24>(tab, P, g.ssv_kp, njobs); break;
    case 32: r = launch_ssv_segs<32>(tab, P, g.ssv_kp, njobs); break;
    case 40: r = launch_ssv_segs<40>(tab, P, g.ssv_kp, njobs); break;
    case 48: r = launch_ssv_segs<48>(tab, P, g.ssv_kp, njobs); break;
    default: r = launch_ssv_segs<64>(tab, P, g.ssv_kp, njobs); break;
  }
  if (r != 0) return r;
  CK(cudaMemcpyAsync(out, g.d_sout, out_len, cudaMemcpyDeviceToHost, g.stream), "copy sout");
  CK(cudaStreamSynchronize(g.stream), "sync ssv segs");
  return 0;
}

NF_API int nf_cuda_upload_vit(int m, int kp, const int16_t *trans8, const int16_t *em, int16_t e_loop, int16_t e_move) {
  const size_t n_tr = (size_t)(m + 1) * 8;
  const size_t n_em = (size_t)(m + 1) * kp;
  bool dd_ok = true;
  for (int k = 1; k <= m; k++) {
    if (trans8[(size_t)k * 8 + 7] > 0) { dd_ok = false; break; }
  }
  if (grow(&g.d_vtr, &g.vtr_cap, n_tr, "alloc vtr")) return -1;
  if (grow(&g.d_vem, &g.vem_cap, n_em, "alloc vem")) return -1;
  CK(cudaMemcpyAsync(g.d_vtr, trans8, n_tr * sizeof(int16_t), cudaMemcpyHostToDevice, g.stream), "copy vtr");
  CK(cudaMemcpyAsync(g.d_vem, em, n_em * sizeof(int16_t), cudaMemcpyHostToDevice, g.stream), "copy vem");
  CK(cudaStreamSynchronize(g.stream), "sync upload_vit");
  g.vit_m = m; g.vit_kp = kp;
  g.vit_e_loop = e_loop; g.vit_e_move = e_move;
  g.vit_dd_nonpos = dd_ok;
  return 0;
}

NF_API int nf_cuda_vit(const VitJob *jobs, int njobs, int32_t *out_xc) {
  if (njobs <= 0) return 0;

  // Fast path: warp-cooperative register-resident Viterbi (zero global DP traffic!)
  if (g.vit_dd_nonpos && g.vit_m <= 1024) {
    if (grow(&g.d_vjobs, &g.vjobs_cap, (size_t)njobs, "alloc vjobs")) return -1;
    if (grow(&g.d_vout, &g.vout_cap, (size_t)njobs, "alloc vout")) return -1;
    CK(cudaMemcpyAsync(g.d_vjobs, jobs, (size_t)njobs * sizeof(VitJob), cudaMemcpyHostToDevice, g.stream), "copy vjobs");
    const int tc_need = (g.vit_m + 31) / 32;
    int r = 0;
    if (tc_need <= 4)       r = launch_vit_warp<4>(njobs);
    else if (tc_need <= 8)  r = launch_vit_warp<8>(njobs);
    else if (tc_need <= 12) r = launch_vit_warp<12>(njobs);
    else if (tc_need <= 16) r = launch_vit_warp<16>(njobs);
    else if (tc_need <= 24) r = launch_vit_warp<24>(njobs);
    else                    r = launch_vit_warp<32>(njobs);
    if (r != 0) return r;
    CK(cudaMemcpyAsync(out_xc, g.d_vout, (size_t)njobs * sizeof(int32_t), cudaMemcpyDeviceToHost, g.stream), "copy vout");
    CK(cudaStreamSynchronize(g.stream), "sync vit_warp");
    return 0;
  }

  // Fallback for M > 1024
  const int CHUNK = 8192;
  const int max_n = njobs < CHUNK ? njobs : CHUNK;
  const int nwarps = (max_n + 31) / 32;
  const size_t dp_elems = (size_t)nwarps * 3 * (g.vit_m + 1) * 32;
  if (grow(&g.d_vjobs, &g.vjobs_cap, (size_t)max_n, "alloc vjobs")) return -1;
  if (grow(&g.d_vdp, &g.vdp_cap, dp_elems, "alloc vdp")) return -1;
  if (grow(&g.d_vout, &g.vout_cap, (size_t)max_n, "alloc vout")) return -1;

  for (int off = 0; off < njobs; off += CHUNK) {
    const int n = (njobs - off) < CHUNK ? (njobs - off) : CHUNK;
    CK(cudaMemcpyAsync(g.d_vjobs, jobs + off, (size_t)n * sizeof(VitJob), cudaMemcpyHostToDevice, g.stream), "copy vjobs");
    const int threads = 128;
    const int blocks = (n + threads - 1) / threads;
    vit_filter_kernel<<<blocks, threads, 0, g.stream>>>(
        g.d_vtr, g.d_vem, g.vit_m, g.vit_kp, g.vit_e_loop, g.vit_e_move,
        g.d_seq, g.d_vjobs, n, g.d_vdp, g.d_vout);
    CK(cudaGetLastError(), "launch vit_filter_kernel");
    CK(cudaMemcpyAsync(out_xc + off, g.d_vout, (size_t)n * sizeof(int32_t), cudaMemcpyDeviceToHost, g.stream), "copy vout");
  }
  CK(cudaStreamSynchronize(g.stream), "sync vit");
  return 0;
}

NF_API int nf_cuda_upload_align(int m, int q, int kp, const float *rfv, const float *tfv, const float *nt8,
                                float xe_move, float xe_loop) {
  const size_t n_rfv = (size_t)kp * q * 4;
  const size_t n_tfv = (size_t)8 * q * 4;
  const size_t n_nt8 = (size_t)(m + 1) * 8;
  if (grow(&g.d_rfv, &g.rfv_cap, n_rfv, "alloc rfv")) return -1;
  if (grow(&g.d_tfv, &g.tfv_cap, n_tfv, "alloc tfv")) return -1;
  if (grow(&g.d_nt8, &g.nt8_cap, n_nt8, "alloc nt8")) return -1;
  CK(cudaMemcpyAsync(g.d_rfv, rfv, n_rfv * sizeof(float), cudaMemcpyHostToDevice, g.stream), "copy rfv");
  CK(cudaMemcpyAsync(g.d_tfv, tfv, n_tfv * sizeof(float), cudaMemcpyHostToDevice, g.stream), "copy tfv");
  CK(cudaMemcpyAsync(g.d_nt8, nt8, n_nt8 * sizeof(float), cudaMemcpyHostToDevice, g.stream), "copy nt8");
  CK(cudaStreamSynchronize(g.stream), "sync upload_align");
  g.fb_m = m; g.fb_q = q; g.fb_kp = kp;
  g.fb_xe_move = xe_move; g.fb_xe_loop = xe_loop;
  return 0;
}

NF_API int nf_cuda_align_oa(const AlignOaJob *jobs, int njobs,
                            uint8_t *out_st, int32_t *out_k, int32_t *out_i, float *out_pp,
                            size_t total_tr, int32_t *out_len, int32_t *flags) {
  if (njobs <= 0) return 0;

  const int nwarps = (njobs + 31) / 32;
  std::vector<int64_t> h_woff(nwarps);
  int64_t total_rows = 0;
  for (int w = 0; w < nwarps; w++) {
    h_woff[w] = total_rows;
    int max_l = 0;
    const int i0 = w * 32;
    const int i1 = (i0 + 32 < njobs) ? (i0 + 32) : njobs;
    for (int j = i0; j < i1; j++) {
      if (jobs[j].len > max_l) max_l = jobs[j].len;
    }
    total_rows += (int64_t)(max_l + 1);
  }

  const size_t stride4 = (size_t)3 * g.fb_q * 4;
  const size_t dp_floats = (size_t)total_rows * stride4 * 32;
  const size_t x_floats = (size_t)total_rows * 6 * 32;
  const size_t bck_floats = (size_t)nwarps * 2 * stride4 * 32;

  if (grow(&g.d_ajobs, &g.ajobs_cap, (size_t)njobs, "alloc ajobs")) return -1;
  if (grow(&g.d_wrow_off, &g.wrow_cap, (size_t)nwarps, "alloc wrow")) return -1;
  if (grow(&g.d_pp, &g.pp_cap, dp_floats, "alloc pp")) return -1;
  if (grow(&g.d_oa, &g.oa_cap, dp_floats, "alloc oa")) return -1;
  if (grow(&g.d_xpp, &g.xpp_cap, x_floats, "alloc xpp")) return -1;
  if (grow(&g.d_xoa, &g.xoa_cap, x_floats, "alloc xoa")) return -1;
  if (grow(&g.d_bck, &g.bck_cap, bck_floats, "alloc bck")) return -1;
  if (grow(&g.d_tst, &g.tst_cap, total_tr, "alloc tst")) return -1;
  if (grow(&g.d_tk, &g.tk_cap, total_tr, "alloc tk")) return -1;
  if (grow(&g.d_ti, &g.ti_cap, total_tr, "alloc ti")) return -1;
  if (grow(&g.d_tpp, &g.tpp_cap, total_tr, "alloc tpp")) return -1;
  if (grow(&g.d_tlen, &g.tlen_cap, (size_t)njobs, "alloc tlen")) return -1;
  if (grow(&g.d_flags, &g.flags_cap, (size_t)njobs, "alloc flags")) return -1;

  CK(cudaMemcpyAsync(g.d_ajobs, jobs, (size_t)njobs * sizeof(AlignOaJob), cudaMemcpyHostToDevice, g.stream), "copy ajobs");
  CK(cudaMemcpyAsync(g.d_wrow_off, h_woff.data(), (size_t)nwarps * sizeof(int64_t), cudaMemcpyHostToDevice, g.stream), "copy woff");

  const size_t sh_need = (size_t)(8 + g.fb_kp) * g.fb_q * sizeof(float4);
  int use_sh = 0;
  size_t shbytes = 0;
  if (sh_need <= 48 * 1024) {
    use_sh = 1;
    shbytes = sh_need;
  } else if (sh_need <= 96 * 1024) {
    if (cudaFuncSetAttribute(align_oa_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sh_need) == cudaSuccess) {
      use_sh = 1;
      shbytes = sh_need;
    }
  }

  const int threads = 64;
  const int blocks = (njobs + threads - 1) / threads;
  align_oa_kernel<<<blocks, threads, shbytes, g.stream>>>(
      (const float4 *)g.d_rfv,
      (const float4 *)g.d_tfv,
      g.d_nt8,
      g.fb_m,
      g.fb_q,
      g.fb_kp,
      use_sh,
      g.fb_xe_move,
      g.fb_xe_loop,
      g.d_seq,
      g.d_ajobs,
      g.d_wrow_off,
      njobs,
      (float4 *)g.d_pp,
      (float4 *)g.d_oa,
      g.d_xpp,
      g.d_xoa,
      (float4 *)g.d_bck,
      g.d_tst,
      g.d_tk,
      g.d_ti,
      g.d_tpp,
      g.d_tlen,
      g.d_flags);
  CK(cudaGetLastError(), "launch align_oa_kernel");

  CK(cudaMemcpyAsync(out_st, g.d_tst, total_tr * sizeof(uint8_t), cudaMemcpyDeviceToHost, g.stream), "copy tst");
  CK(cudaMemcpyAsync(out_k, g.d_tk, total_tr * sizeof(int32_t), cudaMemcpyDeviceToHost, g.stream), "copy tk");
  CK(cudaMemcpyAsync(out_i, g.d_ti, total_tr * sizeof(int32_t), cudaMemcpyDeviceToHost, g.stream), "copy ti");
  CK(cudaMemcpyAsync(out_pp, g.d_tpp, total_tr * sizeof(float), cudaMemcpyDeviceToHost, g.stream), "copy tpp");
  CK(cudaMemcpyAsync(out_len, g.d_tlen, (size_t)njobs * sizeof(int32_t), cudaMemcpyDeviceToHost, g.stream), "copy tlen");
  CK(cudaMemcpyAsync(flags, g.d_flags, (size_t)njobs * sizeof(int32_t), cudaMemcpyDeviceToHost, g.stream), "copy flags");
  CK(cudaStreamSynchronize(g.stream), "sync align_oa");
  return 0;
}

}  // extern "C"
