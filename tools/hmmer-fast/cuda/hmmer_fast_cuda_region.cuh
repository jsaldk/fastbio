// hmmer-fast CUDA backend, part 4: region trace ensembles of domain definition.
// Included by hmmer_fast_cuda_pipe.cuh after the warp kernels.
//
// For a multidomain region dsq[ireg .. ireg+lr-1] the CPU (src/domaindef.rs) runs a full
// multihit Forward over the region, then samples 200 stochastic tracebacks (src/stotrace.rs)
// with an LCG reseeded at the start of every region, and for every sampled domain computes a
// null2 vector (src/null2.rs, null2_by_trace) that it adds into per-residue sums. This file
// does the same on the GPU, operation by operation:
//  * k_regfwd_w<T>: warp-per-region Forward (fwd_warp with full-matrix store, CPU Omx layout);
//  * k_sto: thread-per-region tracebacks; domains are handled on the fly while tracing back.
//    null2 skips cells with zero count, which is exact: they add +0 to a non-negative sum.
// Outputs per region: the 200-trace sums n2[1..lr] (the CPU takes log(sum/200)) and the
// sampled domains (t, i, j, k, m) in the CPU's order; clustering stays on the CPU.

struct HfRegJob {
  int32_t model, seq;  // model in the uploaded block, sequence in the current batch
  int32_t ireg, lr;    // region dsq[ireg .. ireg+lr-1] (1-based)
  float f[4];          // pmove, ploop (multihit, full target length), emove, eloop
  uint32_t x0;         // LCG state after reseeding
  int32_t cap;         // sampled-domain capacity
};
static_assert(sizeof(HfRegJob) == 40, "HfRegJob layout");

#define RG_K 20
#define RG_KP 29
#define RG_NSAMPLES 200
#define RG_NDMAX 96
#define RG_OVERFLOW 4

__constant__ uint32_t c_degmask[RG_KP];  // bit i set: residue i is a member of degenerate code x
__constant__ int32_t c_ndegen[RG_KP];

enum { ST_M = 1, ST_D = 2, ST_I = 3, ST_S = 4, ST_N = 5, ST_B = 6, ST_E = 7, ST_C = 8, ST_T = 9, ST_J = 10 };

__device__ __forceinline__ float fs(float a, float b) { float r; asm("sub.rn.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }

template <int T>
__global__ void __launch_bounds__(128) k_regfwd_w(const HfRegJob *__restrict__ jobs, const int32_t *__restrict__ perm, int n,
                                                  const HfModelDesc *__restrict__ md, const float *__restrict__ prof,
                                                  const uint8_t *__restrict__ seq, const int64_t *__restrict__ soff,
                                                  float *__restrict__ mat, const int64_t *__restrict__ moff,
                                                  float *__restrict__ xmx, const int64_t *__restrict__ xoff,
                                                  int32_t *__restrict__ oflag) {
  const int wi = blockIdx.x * 4 + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (wi >= n) return;
  const int j = perm[wi];
  const HfRegJob rj = jobs[j];
  HfJob jb;
  jb.model = rj.model;
  jb.seq = rj.seq;
  jb.f[0] = rj.f[0];
  jb.f[1] = rj.f[1];
  WCtx w = wctx(md[rj.model], prof, jb, lane);
  w.emove = rj.f[2];
  w.eloop = rj.f[3];
  int flag = 0;
  const uint8_t *dsq = seq + soff[rj.seq] + (rj.ireg - 1);
  fwd_warp<T, true, true>(w, dsq, rj.lr, xmx + xoff[j], flag, mat + moff[j]);
  if (lane == 0) oflag[j] = flag & HF_RANGE;
}

struct RgCtx {
  const float *__restrict__ tf, *__restrict__ rf;  // tfv / rfv as floats (lane z of vector v at [4v + z])
  const float *__restrict__ mf, *__restrict__ x;   // region matrix and special rows
  int Q;
  float pmove, ploop, emove, eloop;
};

#define RG_C(i, q, s, r) __ldg(&c.mf[((size_t)(i) * 3 * c.Q + 3 * (q) + (s)) * 4 + (r)])
#define RG_V(i, q, s) __ldg(&((const float4 *)c.mf)[(size_t)(i) * 3 * c.Q + 3 * (q) + (s)])
#define RG_T(q, t, r) __ldg(&c.tf[(7 * (q) + (t)) * 4 + (r)])
#define RG_DD(q, r) __ldg(&c.tf[(7 * c.Q + (q)) * 4 + (r)])
#define RG_X(i, s) __ldg(&c.x[(size_t)(i) * NXC + (s)])

__device__ __forceinline__ double rg_rnd(uint32_t &x) {
  x = x * 69069u + 1u;
  return (double)x * 0x1p-32;  // exact: same as x / 2^32
}

// esl_vec_FNorm (Kahan sum)
__device__ __forceinline__ void rg_fnorm(float *v, int n) {
  float sum = 0.f, cc = 0.f;
  for (int i = 0; i < n; i++) {
    const float y = fs(v[i], cc);
    const float t = fa(sum, y);
    cc = fs(fs(t, sum), y);
    sum = t;
  }
  if (sum != 0.f) {
    for (int i = 0; i < n; i++) v[i] = fdv(v[i], sum);
  } else {
    const float u = narrow(__ddiv_rn(1.0, (double)(float)n));
    for (int i = 0; i < n; i++) v[i] = u;
  }
}

// esl_rnd_FChoose; -1 if nothing chosen (CPU panics)
__device__ __forceinline__ int rg_fchoose(uint32_t &x, const float *p, int n) {
  double norm = 0.0, sum = 0.0;
  const double roll = rg_rnd(x);
  for (int i = 0; i < n; i++) norm = __dadd_rn(norm, (double)p[i]);
  for (int i = 0; i < n; i++) {
    sum = __dadd_rn(sum, (double)p[i]);
    if (roll < __ddiv_rn(sum, norm)) return i;
  }
  return -1;
}

__device__ int rg_select_m(const RgCtx &c, uint32_t &x, int i, int k) {
  const int q = (k - 1) % c.Q, r = (k - 1) / c.Q;
  const float xb = RG_X(i - 1, X_B);
  float mp, dp, ip;
  if (q > 0) {
    const float4 a = RG_V(i - 1, q - 1, 0), b = RG_V(i - 1, q - 1, 1), d = RG_V(i - 1, q - 1, 2);
    const float av[4] = {a.x, a.y, a.z, a.w}, bv[4] = {b.x, b.y, b.z, b.w}, dv4[4] = {d.x, d.y, d.z, d.w};
    mp = av[r]; dp = bv[r]; ip = dv4[r];
  } else if (r > 0) {
    mp = RG_C(i - 1, c.Q - 1, 0, r - 1); dp = RG_C(i - 1, c.Q - 1, 1, r - 1); ip = RG_C(i - 1, c.Q - 1, 2, r - 1);
  } else {
    mp = 0.f; dp = 0.f; ip = 0.f;
  }
  float p[4] = {fm(xb, RG_T(q, T_BM, r)), fm(mp, RG_T(q, T_MM, r)), fm(ip, RG_T(q, T_IM, r)), fm(dp, RG_T(q, T_DM, r))};
  rg_fnorm(p, 4);
  const int ch = rg_fchoose(x, p, 4);
  const int st[4] = {ST_B, ST_M, ST_I, ST_D};
  return ch < 0 ? -1 : st[ch];
}

__device__ int rg_select_d(const RgCtx &c, uint32_t &x, int i, int k) {
  const int q = (k - 1) % c.Q, r = (k - 1) / c.Q;
  float mp, dp, tmd, tdd;
  if (q > 0) {
    mp = RG_C(i, q - 1, 0, r); dp = RG_C(i, q - 1, 1, r); tmd = RG_T(q - 1, T_MD, r); tdd = RG_DD(q - 1, r);
  } else if (r > 0) {
    mp = RG_C(i, c.Q - 1, 0, r - 1); dp = RG_C(i, c.Q - 1, 1, r - 1); tmd = RG_T(c.Q - 1, T_MD, r - 1); tdd = RG_DD(c.Q - 1, r - 1);
  } else {
    mp = 0.f; dp = 0.f; tmd = 0.f; tdd = 0.f;
  }
  float p[2] = {fm(mp, tmd), fm(dp, tdd)};
  rg_fnorm(p, 2);
  const int ch = rg_fchoose(x, p, 2);
  return ch < 0 ? -1 : (ch == 0 ? ST_M : ST_D);
}

__device__ int rg_select_i(const RgCtx &c, uint32_t &x, int i, int k) {
  const int q = (k - 1) % c.Q, r = (k - 1) / c.Q;
  float p[2] = {fm(RG_C(i - 1, q, 0, r), RG_T(q, T_MI, r)), fm(RG_C(i - 1, q, 2, r), RG_T(q, T_II, r))};
  rg_fnorm(p, 2);
  const int ch = rg_fchoose(x, p, 2);
  return ch < 0 ? -1 : (ch == 0 ? ST_M : ST_I);
}

__device__ int rg_select_2(uint32_t &x, float a, float b, int s0, int s1) {
  float p[2] = {a, b};
  rg_fnorm(p, 2);
  const int ch = rg_fchoose(x, p, 2);
  return ch < 0 ? -1 : (ch == 0 ? s0 : s1);
}

// select_e: linear scan of row i (C order: q, then M lanes, then D lanes)
__device__ int rg_select_e(const RgCtx &c, uint32_t &x, int i, int &k) {
  const double roll = rg_rnd(x);
  const float xev = narrow(__ddiv_rn(1.0, (double)RG_X(i, X_E)));
  double sum = 0.0;
  for (int pass = 0; pass < 4; pass++) {
    float4 mv = RG_V(i, 0, 0), dv = RG_V(i, 0, 1);
    for (int q = 0; q < c.Q; q++) {
      // next cell pair loads while this one is summed
      float4 mn = mv, dn = dv;
      if (q + 1 < c.Q) { mn = RG_V(i, q + 1, 0); dn = RG_V(i, q + 1, 1); }
      const float u[8] = {fm(mv.x, xev), fm(mv.y, xev), fm(mv.z, xev), fm(mv.w, xev),
                          fm(dv.x, xev), fm(dv.y, xev), fm(dv.z, xev), fm(dv.w, xev)};
#pragma unroll
      for (int e = 0; e < 8; e++) {
        sum = __dadd_rn(sum, (double)u[e]);
        if (roll < sum) {
          k = (e & 3) * c.Q + q + 1;
          return e < 4 ? ST_M : ST_D;
        }
      }
      mv = mn;
      dv = dn;
    }
    if (!(sum > 0.0)) break;
  }
  return -1;
}

struct RgDom {
  int sqfrom, sqto, hmmfrom, hmmto;
};

// One thread per region: 200 stochastic traces of the region's Forward matrix.
__global__ void __launch_bounds__(64) k_sto(const HfRegJob *__restrict__ jobs, const int32_t *__restrict__ perm, int n,
                                            const HfModelDesc *__restrict__ md, const float *__restrict__ prof,
                                            const uint8_t *__restrict__ seq, const int64_t *__restrict__ soff,
                                            const float *__restrict__ mat, const int64_t *__restrict__ moff,
                                            const float *__restrict__ xmx, const int64_t *__restrict__ xoff,
                                            float *__restrict__ n2, const int64_t *__restrict__ n2off,
                                            uint16_t *__restrict__ sp, const int64_t *__restrict__ spoff,
                                            int2 *__restrict__ kscr, const int64_t *__restrict__ koff,
                                            int32_t *__restrict__ nsp, int32_t *__restrict__ oflag) {
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= n) return;
  const int j = perm[t];
  const HfRegJob rj = jobs[j];
  if (oflag[j]) { nsp[j] = 0; return; }
  const HfModelDesc &m = md[rj.model];
  RgCtx c;
  c.tf = prof + m.tfv * 4;
  c.rf = prof + m.rfv * 4;
  c.mf = mat + moff[j];
  c.x = xmx + xoff[j];
  c.Q = m.Q;
  c.pmove = rj.f[0];
  c.ploop = rj.f[1];
  c.emove = rj.f[2];
  c.eloop = rj.f[3];
  const int L = rj.lr, Q = m.Q;
  const uint8_t *dsq = seq + soff[rj.seq] + (rj.ireg - 1);  // dsq[1..L]
  float *nn = n2 + n2off[j] - 1;                            // nn[1..L]
  uint16_t *spo = sp + spoff[j] * 5;
  int2 *ent = kscr + koff[j];
  for (int p = 1; p <= L; p++) nn[p] = 0.f;
  uint32_t x = rj.x0;
  int ns = 0, flag = 0;
  RgDom dom[RG_NDMAX];
  float nul[RG_KP];
  const long maxsteps = 4L * ((long)L + 2) * ((long)m.M + 2);
  for (int tr = 0; tr < RG_NSAMPLES && !flag; tr++) {
    int i = L, k = 0, s0 = ST_C, nd = 0;
    bool first_m = false;
    int ld = 0, ne = 0, pend = 0;
    RgDom cur = {0, 0, 0, 0};
    long steps = 0;
    while (s0 != ST_S) {
      if (++steps > maxsteps) { flag = RG_OVERFLOW; break; }
      int s1;
      switch (s0) {
        case ST_M: s1 = rg_select_m(c, x, i, k); k--; i--; break;
        case ST_D: s1 = rg_select_d(c, x, i, k); k--; break;
        case ST_I: s1 = rg_select_i(c, x, i, k); i--; break;
        case ST_N: s1 = i == 0 ? ST_S : ST_N; break;
        case ST_C: s1 = rg_select_2(x, fm(RG_X(i - 1, X_C), c.ploop), fm(fm(RG_X(i, X_E), c.emove), RG_X(i, X_SCALE)), ST_C, ST_E); break;
        case ST_J: s1 = rg_select_2(x, fm(RG_X(i - 1, X_J), c.ploop), fm(fm(RG_X(i, X_E), c.eloop), RG_X(i, X_SCALE)), ST_J, ST_E); break;
        case ST_E: s1 = rg_select_e(c, x, i, k); break;
        case ST_B: s1 = rg_select_2(x, fm(RG_X(i, X_N), c.pmove), fm(RG_X(i, X_J), c.pmove), ST_N, ST_J); break;
        default: s1 = -1; break;
      }
      if (s1 < 0) { flag = RG_OVERFLOW; break; }
      // the CPU appends (s1, k, i) here; domains are handled on the fly (backward order)
      if (s1 == ST_E) {
        first_m = true; ld = 0; ne = 0; pend = 0;
      } else if (s1 == ST_M) {
        ld++;
        if (ne > m.M) { flag = RG_OVERFLOW; break; }
        ent[ne++] = make_int2(k, 1 + pend);
        pend = 0;
        if (first_m) { cur.sqto = i; cur.hmmto = k; first_m = false; }
        cur.sqfrom = i;
        cur.hmmfrom = k;
      } else if (s1 == ST_I) {
        ld++;
        pend++;
      } else if (s1 == ST_B) {
        if (first_m || ld == 0) { flag = RG_OVERFLOW; break; }  // domain without a match state: leave to the CPU
        // null2_by_trace(): state usage of this domain -> null2[x]
        const float norm = narrow(__ddiv_rn(1.0, (double)(float)ld));
        for (int xx = 0; xx < RG_K; xx++) {
          float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
          for (int e = ne - 1; e >= 0; e--) {
            const int kk = ent[e].x;
            const int z = (kk - 1) / Q, q = (kk - 1) % Q;
            const float v = fm(fm((float)ent[e].y, norm), __ldg(&c.rf[((size_t)xx * Q + q) * 4 + z]));
            if (z == 0) a0 = fa(a0, v);
            else if (z == 1) a1 = fa(a1, v);
            else if (z == 2) a2 = fa(a2, v);
            else a3 = fa(a3, v);
          }
          nul[xx] = fa(fa(fa(a0, a1), fa(a2, a3)), 0.f);
        }
        for (int xx = RG_K + 1; xx <= RG_KP - 3; xx++) {
          float res = 0.f;
          for (int ii = 0; ii < RG_K; ii++)
            if (c_degmask[xx] >> ii & 1u) res = fa(res, nul[ii]);
          nul[xx] = fdv(res, (float)c_ndegen[xx]);
        }
        nul[RG_K] = 1.f;
        nul[RG_KP - 2] = 1.f;
        nul[RG_KP - 1] = 1.f;
        for (int p = cur.sqfrom + 1; p <= cur.sqto; p++) nn[p] = fa(nn[p], nul[dsq[p]]);
        if (nd == RG_NDMAX) { flag = RG_OVERFLOW; break; }
        dom[nd++] = cur;
      }
      if ((s1 == ST_N || s1 == ST_J || s1 == ST_C) && s1 == s0) i--;
      s0 = s1;
    }
    if (flag) break;
    // domains in forward order: sampled-domain records, +1 for residues outside (sqfrom, sqto]
    int pos = 1;
    for (int d = nd - 1; d >= 0; d--) {
      if (ns == rj.cap) { flag = RG_OVERFLOW; break; }
      uint16_t *o = spo + (size_t)ns * 5;
      o[0] = (uint16_t)tr; o[1] = (uint16_t)dom[d].sqfrom; o[2] = (uint16_t)dom[d].sqto;
      o[3] = (uint16_t)dom[d].hmmfrom; o[4] = (uint16_t)dom[d].hmmto;
      ns++;
      for (; pos <= dom[d].sqfrom; pos++) nn[pos] = fa(nn[pos], 1.f);
      if (pos <= dom[d].sqto) pos = dom[d].sqto + 1;
    }
    for (; pos <= L; pos++) nn[pos] = fa(nn[pos], 1.f);
  }
  nsp[j] = ns;
  oflag[j] = flag;
}

// pack the sampled domains of a chunk: dst[doff[t] ..] = src[soff[t] .. + nsp]
__global__ void k_spgather(const int32_t *__restrict__ perm, int n, const uint16_t *__restrict__ src, const int64_t *__restrict__ spoff,
                           uint16_t *__restrict__ dst, const int64_t *__restrict__ doff, const int32_t *__restrict__ nsp) {
  for (int t = blockIdx.y; t < n; t += gridDim.y) {
    const int j = perm[t];
    const int64_t cnt = (int64_t)nsp[j] * 5;
    for (int64_t e = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; e < cnt; e += (int64_t)gridDim.x * blockDim.x)
      dst[doff[t] + e] = src[spoff[j] * 5 + e];
  }
}

#undef RG_C
#undef RG_T
#undef RG_DD
#undef RG_X
#undef RG_V

// ------------------------------------------------------------------ host side

static size_t RG_MAT_CAP = (size_t)1 << 30;  // region matrices per chunk (bytes); raised to free VRAM / 2 (max 8 GB)
static const size_t RG_SP_CAP = (size_t)64 << 20;  // sampled-domain scratch per chunk (entries)

struct RgState {
  HfRegJob *d_jobs = nullptr; size_t jobs_cap = 0;
  int32_t *d_perm = nullptr;  size_t perm_cap = 0;
  int64_t *d_off = nullptr;   size_t off_cap = 0;   // moff, xoff, n2off, spoff, koff, doff (6 x n)
  float *d_mat = nullptr;     size_t mat_cap = 0;
  float *d_xmx = nullptr;     size_t xmx_cap = 0;
  float *d_n2 = nullptr;      size_t n2_cap = 0;
  uint16_t *d_sp = nullptr;   size_t sp_cap = 0;
  uint16_t *d_spk = nullptr;  size_t spk_cap = 0;
  int2 *d_k = nullptr;        size_t k_cap = 0;
  int32_t *d_nsp = nullptr;   size_t nsp_cap = 0;
  int32_t *d_flag = nullptr;  size_t flag_cap = 0;
  std::vector<uint16_t> h_sp;      // packed sampled domains, chunk order
  std::vector<int64_t> h_spat;     // per job: offset (entries) in h_sp
  std::vector<int32_t> h_nsp;
};
static RgState rg;

static void rg_free() {
  cudaFree(rg.d_jobs); cudaFree(rg.d_perm); cudaFree(rg.d_off); cudaFree(rg.d_mat); cudaFree(rg.d_xmx);
  cudaFree(rg.d_n2); cudaFree(rg.d_sp); cudaFree(rg.d_spk); cudaFree(rg.d_k); cudaFree(rg.d_nsp); cudaFree(rg.d_flag);
  rg = RgState();
}

// Degenerate residue codes for null2 (esl_abc_FAvgScVec): mask[x] bit i = residue i in code x.
extern "C" HF_API int hf_cuda_set_degen(const uint32_t *mask, const int32_t *ndegen, int kp) {
  if (kp != RG_KP) { snprintf(g.err, sizeof g.err, "degen table: kp=%d, expected %d", kp, RG_KP); return -1; }
  CK(cudaMemcpyToSymbol(c_degmask, mask, sizeof(uint32_t) * RG_KP), "copy degen mask");
  CK(cudaMemcpyToSymbol(c_ndegen, ndegen, sizeof(int32_t) * RG_KP), "copy degen counts");
  return 0;
}

// Region trace ensembles. n2out: concatenation over jobs (job order) of the lr per-residue
// sums; nsp[j]: number of sampled domains; flag[j] != 0: not computed (CPU redoes the region).
// Returns the total number of sampled domains (fetch them with hf_cuda_regions_sp), or -1.
extern "C" HF_API int64_t hf_cuda_regions(const HfRegJob *jobs, int n, float *n2out, int32_t *nsp, int32_t *flag) {
  if (n <= 0) { rg.h_sp.clear(); rg.h_spat.clear(); return 0; }
  {
    static bool sized = false;
    if (!sized) {
      size_t fr = 0, tot = 0;
      if (cudaMemGetInfo(&fr, &tot) == cudaSuccess) RG_MAT_CAP = std::max(RG_MAT_CAP, std::min(fr / 2, (size_t)8 << 30));
      sized = true;
    }
  }
  for (int j = 0; j < n; j++) {
    const HfRegJob &r = jobs[j];
    if (r.model < 0 || r.model >= (int)g.h_M.size() || r.seq < 0 || r.seq >= g.nseq || r.ireg < 1 || r.lr < 1 ||
        r.ireg - 1 + r.lr > g.h_slen[r.seq] || r.cap < 0) {
      snprintf(g.err, sizeof g.err, "region job %d out of range", j);
      return -1;
    }
  }
  auto matf = [&](int j) -> size_t { return (size_t)(jobs[j].lr + 1) * 3 * g.h_Q[jobs[j].model] * 4; };
  auto xmxf = [&](int j) -> size_t { return (size_t)(jobs[j].lr + 1) * NXC; };
  // n2 offsets in job order
  std::vector<int64_t> off((size_t)6 * n, 0);
  int64_t *moff = off.data(), *xoff = moff + n, *n2off = xoff + n, *spoff = n2off + n, *koff = spoff + n, *doff = koff + n;
  size_t n2tot = 0;
  for (int j = 0; j < n; j++) { n2off[j] = (int64_t)n2tot; n2tot += jobs[j].lr; }
  std::vector<int> var(n);
  for (int j = 0; j < n; j++) var[j] = bucket(FB_T, NFB, g.h_tw[jobs[j].model]);
  std::vector<int32_t> perm(n);
  for (int j = 0; j < n; j++) perm[j] = j;
  std::sort(perm.begin(), perm.end(), [&](int a, int b) {
    if (jobs[a].lr != jobs[b].lr) return jobs[a].lr > jobs[b].lr;
    return a < b;
  });
  if (grow(&rg.d_jobs, &rg.jobs_cap, (size_t)n, "alloc region jobs")) return -1;
  if (grow(&rg.d_perm, &rg.perm_cap, (size_t)n, "alloc region perm")) return -1;
  if (grow(&rg.d_off, &rg.off_cap, (size_t)6 * n, "alloc region offsets")) return -1;
  if (grow(&rg.d_n2, &rg.n2_cap, n2tot + 1, "alloc region n2")) return -1;
  if (grow(&rg.d_nsp, &rg.nsp_cap, (size_t)n, "alloc region nsp")) return -1;
  if (grow(&rg.d_flag, &rg.flag_cap, (size_t)n, "alloc region flags")) return -1;
  CK(cudaMemcpyAsync(rg.d_jobs, jobs, n * sizeof(HfRegJob), cudaMemcpyHostToDevice, g.stream), "copy region jobs");
  std::vector<int32_t> fl(n, 0);
  for (int j = 0; j < n; j++)
    if (var[j] < 0 || matf(j) * 4 > RG_MAT_CAP || (size_t)jobs[j].cap > RG_SP_CAP) fl[j] = RG_OVERFLOW;  // not for the GPU
  CK(cudaMemcpyAsync(rg.d_flag, fl.data(), n * sizeof(int32_t), cudaMemcpyHostToDevice, g.stream), "copy region flags");
  rg.h_sp.clear();
  rg.h_spat.assign(n, 0);
  rg.h_nsp.assign(n, 0);
  const HfModelDesc *md = (const HfModelDesc *)g.d_desc;
  const float *prof = (const float *)g.d_prof;
  std::vector<int32_t> cperm;
  int c0 = 0;
  while (c0 < n) {
    // chunk (length order) within the matrix and sampled-domain caps
    size_t mat = 0, xm = 0, spn = 0, kn = 0;
    int c1 = c0;
    cperm.clear();
    while (c1 < n) {
      const int j = perm[c1];
      if (fl[j]) { c1++; continue; }
      const size_t mf = matf(j), xf = xmxf(j), sf = (size_t)jobs[j].cap, kf = (size_t)g.h_M[jobs[j].model] + 1;
      if (!cperm.empty() && ((mat + mf) * 4 > RG_MAT_CAP || spn + sf > RG_SP_CAP)) break;
      moff[j] = (int64_t)mat; xoff[j] = (int64_t)xm; spoff[j] = (int64_t)spn; koff[j] = (int64_t)kn;
      mat += mf; xm += xf; spn += sf; kn += kf;
      cperm.push_back(j);
      c1++;
    }
    const int cn = (int)cperm.size();
    if (cn > 0) {
      if (grow(&rg.d_mat, &rg.mat_cap, mat, "alloc region matrices")) return -1;
      if (grow(&rg.d_xmx, &rg.xmx_cap, xm, "alloc region specials")) return -1;
      if (grow(&rg.d_sp, &rg.sp_cap, spn * 5 + 1, "alloc region domains")) return -1;
      if (grow(&rg.d_k, &rg.k_cap, kn, "alloc region scratch")) return -1;
      if (grow(&rg.d_perm, &rg.perm_cap, (size_t)cn, "alloc region perm")) return -1;
      // Forward: warp kernels by bucket (perm sorted by bucket within the chunk)
      std::vector<int32_t> fperm(cperm);
      std::stable_sort(fperm.begin(), fperm.end(), [&](int a, int b) { return var[a] > var[b]; });
      CK(cudaMemcpyAsync(rg.d_off, off.data(), (size_t)6 * n * sizeof(int64_t), cudaMemcpyHostToDevice, g.stream), "copy region offsets");
      CK(cudaMemcpyAsync(rg.d_perm, fperm.data(), cn * sizeof(int32_t), cudaMemcpyHostToDevice, g.stream), "copy region perm");
      const int64_t *dm = rg.d_off, *dx = dm + n, *dn2 = dx + n, *dsp = dn2 + n, *dk = dsp + n, *dd = dk + n;
      CK(cudaEventRecord(g.ev, g.stream), "event record");
      int nst = 0;
      for (int r0 = 0; r0 < cn;) {
        const int v = var[fperm[r0]];
        int r1 = r0;
        while (r1 < cn && var[fperm[r1]] == v) r1++;
        const int rn = r1 - r0;
        cudaStream_t st = g.ws[nst % 8];
        nst++;
        CK(cudaStreamWaitEvent(st, g.ev, 0), "stream wait");
        const unsigned nbw = (unsigned)((rn + 3) / 4);
        const int32_t *pp = rg.d_perm + r0;
#define L_RF(T) case T: k_regfwd_w<T><<<nbw, 128, 0, st>>>(rg.d_jobs, pp, rn, md, prof, g.d_seq, g.d_soff, rg.d_mat, dm, rg.d_xmx, dx, rg.d_flag); break;
        switch (FB_T[v]) { L_RF(2) L_RF(3) L_RF(4) L_RF(5) L_RF(6) L_RF(7) L_RF(8) L_RF(10) L_RF(12) L_RF(16) L_RF(20) L_RF(24) L_RF(32) default: break; }
#undef L_RF
        CK(cudaGetLastError(), "launch region forward");
        r0 = r1;
      }
      for (int i = 0; i < std::min(nst, 8); i++) CK(cudaStreamSynchronize(g.ws[i]), "sync region forward");
      // tracebacks: thread per region, length order
      CK(cudaMemcpyAsync(rg.d_perm, cperm.data(), cn * sizeof(int32_t), cudaMemcpyHostToDevice, g.stream), "copy region perm");
      k_sto<<<(cn + 63) / 64, 64, 0, g.stream>>>(rg.d_jobs, rg.d_perm, cn, md, prof, g.d_seq, g.d_soff, rg.d_mat, dm, rg.d_xmx, dx,
                                                  rg.d_n2, dn2, rg.d_sp, dsp, rg.d_k, dk, rg.d_nsp, rg.d_flag);
      CK(cudaGetLastError(), "launch region traces");
      // pack the sampled domains
      std::vector<int32_t> cnsp(n);
      CK(cudaMemcpyAsync(cnsp.data(), rg.d_nsp, n * sizeof(int32_t), cudaMemcpyDeviceToHost, g.stream), "copy nsp");
      CK(cudaStreamSynchronize(g.stream), "sync region traces");
      size_t tot = 0;
      std::vector<int64_t> dof(cn);
      for (int t = 0; t < cn; t++) { dof[t] = (int64_t)tot * 5; tot += (size_t)cnsp[cperm[t]]; }
      for (int t = 0; t < cn; t++) doff[t] = dof[t];
      if (tot > 0) {
        if (grow(&rg.d_spk, &rg.spk_cap, tot * 5, "alloc packed domains")) return -1;
        CK(cudaMemcpyAsync(rg.d_off + (size_t)5 * n, dof.data(), cn * sizeof(int64_t), cudaMemcpyHostToDevice, g.stream), "copy doff");
        dim3 grid(4, (unsigned)std::min(cn, 65535));
        k_spgather<<<grid, 256, 0, g.stream>>>(rg.d_perm, cn, rg.d_sp, dsp, rg.d_spk, dd, rg.d_nsp);
        CK(cudaGetLastError(), "launch domain gather");
        const size_t base = rg.h_sp.size();
        rg.h_sp.resize(base + tot * 5);
        CK(cudaMemcpyAsync(rg.h_sp.data() + base, rg.d_spk, tot * 5 * sizeof(uint16_t), cudaMemcpyDeviceToHost, g.stream), "copy domains");
        for (int t = 0; t < cn; t++) rg.h_spat[cperm[t]] = (int64_t)(base / 5) + dof[t] / 5;
      }
      for (int t = 0; t < cn; t++) rg.h_nsp[cperm[t]] = cnsp[cperm[t]];
      CK(cudaStreamSynchronize(g.stream), "sync domain copy");
    }
    c0 = c1;
  }
  CK(cudaMemcpyAsync(n2out, rg.d_n2, n2tot * sizeof(float), cudaMemcpyDeviceToHost, g.stream), "copy n2");
  CK(cudaMemcpyAsync(flag, rg.d_flag, n * sizeof(int32_t), cudaMemcpyDeviceToHost, g.stream), "copy region flags");
  CK(cudaStreamSynchronize(g.stream), "sync region outputs");
  int64_t total = 0;
  for (int j = 0; j < n; j++) {
    nsp[j] = flag[j] ? 0 : rg.h_nsp[j];
    total += nsp[j];
  }
  return total;
}

// Copy the sampled domains of the last hf_cuda_regions call, job order: per job nsp[j] records
// of 5 x u16 (trace index, i, j relative to the region, hmm from, hmm to).
extern "C" HF_API int hf_cuda_regions_sp(uint16_t *out, int64_t total) {
  int64_t o = 0;
  for (size_t j = 0; j < rg.h_nsp.size(); j++) {
    const int64_t c = rg.h_nsp[j];
    if (c == 0) continue;
    if (o + c > total) { snprintf(g.err, sizeof g.err, "region domains: buffer too small"); return -1; }
    memcpy(out + o * 5, rg.h_sp.data() + rg.h_spat[j] * 5, (size_t)c * 5 * sizeof(uint16_t));
    o += c;
  }
  return 0;
}
