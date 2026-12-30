/*
 * fasttree-fast C SIMD kernels.
 *
 * Every kernel reproduces the upstream FastTree 2.1.8 (USE_DOUBLE) scalar
 * arithmetic bit-for-bit: SIMD lanes run over *independent outputs* (the 20
 * states of a posterior / rotation), and each lane accumulates its own sum in
 * exactly the upstream order with separate multiply and add (this file must
 * be compiled with -ffp-contract=off; no FMA is ever used).
 *
 * Runtime dispatch: AVX-512F -> AVX2 -> scalar, chosen once via CPUID
 * (__builtin_cpu_supports). The file is compiled for baseline x86-64; the
 * wide paths are enabled per function with target attributes, so the binary
 * never executes an unsupported instruction (no -march=native).
 *
 * GPL-2.0-or-later, derived from FastTree.c by Morgan N. Price.
 */
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#define FT_X86 1
#else
#define FT_X86 0
#endif

#if FT_X86 && defined(__GNUC__) && !defined(__clang__)
/* elementwise code auto-vectorised for AVX2 as well (exact: no FMA, no reassociation) */
#define FT_CLONES __attribute__((target_clones("avx2", "default")))
#else
#define FT_CLONES
#endif

#define NC 20
/* padded row stride for transposed 20x20 matrices (multiple of 8 doubles) */
#define LD 24

/* ------------------------------------------------------------------------ */
/* Scalar reference: identical to FastTree.c PosteriorProfile (20 states)     */
/* ------------------------------------------------------------------------ */
/* cfT[k*LD + j] = codeFreq[j][k];  eiT[k*LD + j] = eigeninv[j][k] */
static int post_aa_scalar(int n, const double *fm1, const double *fm2,
                          const double *cfT, const double *statinv,
                          const double *eiT, double tol, double *fout) {
  for (int p = 0; p < n; p++) {
    const double *a = fm1 + (size_t)p * NC;
    const double *b = fm2 + (size_t)p * NC;
    double fPost[NC];
    for (int j = 0; j < NC; j++) {
      double out1 = 0.0, out2 = 0.0;
      for (int k = 0; k < NC; k++) {
        out1 += a[k] * cfT[k * LD + j];
        out2 += b[k] * cfT[k * LD + j];
      }
      double value = out1 * out2 * statinv[j];
      fPost[j] = value >= 0 ? value : 0;
    }
    double tot = 0.0;
    for (int j = 0; j < NC; j++) tot += fPost[j];
    if (!(tot > tol)) return p + 1;
    double inv = 1.0 / tot;
    for (int j = 0; j < NC; j++) fPost[j] *= inv;
    double *o = fout + (size_t)p * NC;
    for (int j = 0; j < NC; j++) {
      double s = 0.0;
      for (int k = 0; k < NC; k++) s += fPost[k] * eiT[k * LD + j];
      o[j] = s;
    }
  }
  return 0;
}

#if FT_X86
/* ------------------------------------------------------------------------ */
/* AVX2: lanes over j (5 x 4 doubles), spill-free (<=14 YMM live)           */
/* ------------------------------------------------------------------------ */
__attribute__((target("avx2"), always_inline))
static inline void post_aa_cft_one_avx2(const double *fm, const double *cfT, double *out) {
  const __m256d zero = _mm256_setzero_pd();
  __m256d x0 = zero, x1 = zero, x2 = zero, x3 = zero, x4 = zero;
  for (int k = 0; k < NC; k++) {
    const double *row = cfT + k * LD;
    __m256d ak = _mm256_broadcast_sd(fm + k);
    x0 = _mm256_add_pd(x0, _mm256_mul_pd(ak, _mm256_loadu_pd(row + 0)));
    x1 = _mm256_add_pd(x1, _mm256_mul_pd(ak, _mm256_loadu_pd(row + 4)));
    x2 = _mm256_add_pd(x2, _mm256_mul_pd(ak, _mm256_loadu_pd(row + 8)));
    x3 = _mm256_add_pd(x3, _mm256_mul_pd(ak, _mm256_loadu_pd(row + 12)));
    x4 = _mm256_add_pd(x4, _mm256_mul_pd(ak, _mm256_loadu_pd(row + 16)));
  }
  _mm256_store_pd(out + 0, x0);
  _mm256_store_pd(out + 4, x1);
  _mm256_store_pd(out + 8, x2);
  _mm256_store_pd(out + 12, x3);
  _mm256_store_pd(out + 16, x4);
}

__attribute__((target("avx2"), always_inline))
static inline void post_aa_rot1_avx2(const double *fPost, const double *eiT, double *o) {
  const __m256d zero = _mm256_setzero_pd();
  __m256d r0 = zero, r1 = zero, r2 = zero, r3 = zero, r4 = zero;
  for (int k = 0; k < NC; k++) {
    const double *row = eiT + k * LD;
    __m256d fk = _mm256_broadcast_sd(fPost + k);
    r0 = _mm256_add_pd(r0, _mm256_mul_pd(fk, _mm256_loadu_pd(row + 0)));
    r1 = _mm256_add_pd(r1, _mm256_mul_pd(fk, _mm256_loadu_pd(row + 4)));
    r2 = _mm256_add_pd(r2, _mm256_mul_pd(fk, _mm256_loadu_pd(row + 8)));
    r3 = _mm256_add_pd(r3, _mm256_mul_pd(fk, _mm256_loadu_pd(row + 12)));
    r4 = _mm256_add_pd(r4, _mm256_mul_pd(fk, _mm256_loadu_pd(row + 16)));
  }
  _mm256_storeu_pd(o + 0, r0);
  _mm256_storeu_pd(o + 4, r1);
  _mm256_storeu_pd(o + 8, r2);
  _mm256_storeu_pd(o + 12, r3);
  _mm256_storeu_pd(o + 16, r4);
}

__attribute__((target("avx2"), always_inline))
static inline void post_aa_rot2_avx2(const double *fPost0, const double *fPost1,
                                     const double *eiT, double *o0, double *o1) {
  const __m256d zero = _mm256_setzero_pd();
  __m256d r0 = zero, r1 = zero, r2 = zero, r3 = zero, r4 = zero;
  __m256d s0 = zero, s1 = zero, s2 = zero, s3 = zero, s4 = zero;
  for (int k = 0; k < NC; k++) {
    const double *row = eiT + k * LD;
    __m256d f0 = _mm256_broadcast_sd(fPost0 + k);
    __m256d f1 = _mm256_broadcast_sd(fPost1 + k);
    __m256d e;
    e = _mm256_loadu_pd(row + 0);  r0 = _mm256_add_pd(r0, _mm256_mul_pd(f0, e)); s0 = _mm256_add_pd(s0, _mm256_mul_pd(f1, e));
    e = _mm256_loadu_pd(row + 4);  r1 = _mm256_add_pd(r1, _mm256_mul_pd(f0, e)); s1 = _mm256_add_pd(s1, _mm256_mul_pd(f1, e));
    e = _mm256_loadu_pd(row + 8);  r2 = _mm256_add_pd(r2, _mm256_mul_pd(f0, e)); s2 = _mm256_add_pd(s2, _mm256_mul_pd(f1, e));
    e = _mm256_loadu_pd(row + 12); r3 = _mm256_add_pd(r3, _mm256_mul_pd(f0, e)); s3 = _mm256_add_pd(s3, _mm256_mul_pd(f1, e));
    e = _mm256_loadu_pd(row + 16); r4 = _mm256_add_pd(r4, _mm256_mul_pd(f0, e)); s4 = _mm256_add_pd(s4, _mm256_mul_pd(f1, e));
  }
  _mm256_storeu_pd(o0 + 0, r0);
  _mm256_storeu_pd(o0 + 4, r1);
  _mm256_storeu_pd(o0 + 8, r2);
  _mm256_storeu_pd(o0 + 12, r3);
  _mm256_storeu_pd(o0 + 16, r4);
  _mm256_storeu_pd(o1 + 0, s0);
  _mm256_storeu_pd(o1 + 4, s1);
  _mm256_storeu_pd(o1 + 8, s2);
  _mm256_storeu_pd(o1 + 12, s3);
  _mm256_storeu_pd(o1 + 16, s4);
}

__attribute__((target("avx2"), always_inline))
static inline int post_aa_finish_fpost_avx2(__m256d x0, __m256d x1, __m256d x2, __m256d x3, __m256d x4,
                                            __m256d y0, __m256d y1, __m256d y2, __m256d y3, __m256d y4,
                                            const double *statinv, double tol, double *fPost) {
  const __m256d zero = _mm256_setzero_pd();
  __m256d v0 = _mm256_mul_pd(_mm256_mul_pd(x0, y0), _mm256_loadu_pd(statinv + 0));
  __m256d v1 = _mm256_mul_pd(_mm256_mul_pd(x1, y1), _mm256_loadu_pd(statinv + 4));
  __m256d v2 = _mm256_mul_pd(_mm256_mul_pd(x2, y2), _mm256_loadu_pd(statinv + 8));
  __m256d v3 = _mm256_mul_pd(_mm256_mul_pd(x3, y3), _mm256_loadu_pd(statinv + 12));
  __m256d v4 = _mm256_mul_pd(_mm256_mul_pd(x4, y4), _mm256_loadu_pd(statinv + 16));
  /* (value >= 0) ? value : 0 ; NaN -> 0 exactly like the C ternary */
  v0 = _mm256_and_pd(v0, _mm256_cmp_pd(v0, zero, _CMP_GE_OQ));
  v1 = _mm256_and_pd(v1, _mm256_cmp_pd(v1, zero, _CMP_GE_OQ));
  v2 = _mm256_and_pd(v2, _mm256_cmp_pd(v2, zero, _CMP_GE_OQ));
  v3 = _mm256_and_pd(v3, _mm256_cmp_pd(v3, zero, _CMP_GE_OQ));
  v4 = _mm256_and_pd(v4, _mm256_cmp_pd(v4, zero, _CMP_GE_OQ));
  _mm256_store_pd(fPost + 0, v0);
  _mm256_store_pd(fPost + 4, v1);
  _mm256_store_pd(fPost + 8, v2);
  _mm256_store_pd(fPost + 12, v3);
  _mm256_store_pd(fPost + 16, v4);
  /* sequential total, as vector_sum() */
  double tot = 0.0;
  for (int j = 0; j < NC; j++) tot += fPost[j];
  if (!(tot > tol)) return 0;
  __m256d inv = _mm256_set1_pd(1.0 / tot);
  _mm256_store_pd(fPost + 0, _mm256_mul_pd(v0, inv));
  _mm256_store_pd(fPost + 4, _mm256_mul_pd(v1, inv));
  _mm256_store_pd(fPost + 8, _mm256_mul_pd(v2, inv));
  _mm256_store_pd(fPost + 12, _mm256_mul_pd(v3, inv));
  _mm256_store_pd(fPost + 16, _mm256_mul_pd(v4, inv));
  return 1;
}

__attribute__((target("avx2")))
static int post_aa_avx2(int n, const double *fm1, const double *fm2,
                        const double *cfT, const double *statinv,
                        const double *eiT, double tol, double *fout) {
  const __m256d zero = _mm256_setzero_pd();
  double fPostBuf[2][NC] __attribute__((aligned(32)));
  int n_rot = 0;
  double *out_ptr[2];
  for (int p = 0; p < n; p++) {
    const double *a = fm1 + (size_t)p * NC;
    const double *b = fm2 + (size_t)p * NC;
    __m256d x0 = zero, x1 = zero, x2 = zero, x3 = zero, x4 = zero;
    __m256d y0 = zero, y1 = zero, y2 = zero, y3 = zero, y4 = zero;
    for (int k = 0; k < NC; k++) {
      const double *row = cfT + k * LD;
      __m256d ak = _mm256_broadcast_sd(a + k), bk = _mm256_broadcast_sd(b + k);
      __m256d c;
      c = _mm256_loadu_pd(row + 0);  x0 = _mm256_add_pd(x0, _mm256_mul_pd(ak, c)); y0 = _mm256_add_pd(y0, _mm256_mul_pd(bk, c));
      c = _mm256_loadu_pd(row + 4);  x1 = _mm256_add_pd(x1, _mm256_mul_pd(ak, c)); y1 = _mm256_add_pd(y1, _mm256_mul_pd(bk, c));
      c = _mm256_loadu_pd(row + 8);  x2 = _mm256_add_pd(x2, _mm256_mul_pd(ak, c)); y2 = _mm256_add_pd(y2, _mm256_mul_pd(bk, c));
      c = _mm256_loadu_pd(row + 12); x3 = _mm256_add_pd(x3, _mm256_mul_pd(ak, c)); y3 = _mm256_add_pd(y3, _mm256_mul_pd(bk, c));
      c = _mm256_loadu_pd(row + 16); x4 = _mm256_add_pd(x4, _mm256_mul_pd(ak, c)); y4 = _mm256_add_pd(y4, _mm256_mul_pd(bk, c));
    }
    if (!post_aa_finish_fpost_avx2(x0, x1, x2, x3, x4, y0, y1, y2, y3, y4, statinv, tol, fPostBuf[n_rot]))
      return p + 1;
    out_ptr[n_rot] = fout + (size_t)p * NC;
    n_rot++;
    if (n_rot == 2) {
      post_aa_rot2_avx2(fPostBuf[0], fPostBuf[1], eiT, out_ptr[0], out_ptr[1]);
      n_rot = 0;
    }
  }
  if (n_rot == 1) {
    post_aa_rot1_avx2(fPostBuf[0], eiT, out_ptr[0]);
  }
  return 0;
}

/* ------------------------------------------------------------------------ */
/* AVX-512: lanes over j (8 + 8 + 4)                                          */
/* ------------------------------------------------------------------------ */
__attribute__((target("avx512f")))
static int post_aa_avx512(int n, const double *fm1, const double *fm2,
                          const double *cfT, const double *statinv,
                          const double *eiT, double tol, double *fout) {
  const __m512d zero = _mm512_setzero_pd();
  const __m256d zero4 = _mm256_setzero_pd();
  const __m512d si0 = _mm512_loadu_pd(statinv + 0), si1 = _mm512_loadu_pd(statinv + 8);
  const __m256d si2 = _mm256_loadu_pd(statinv + 16);
  for (int p = 0; p < n; p++) {
    const double *a = fm1 + (size_t)p * NC;
    const double *b = fm2 + (size_t)p * NC;
    __m512d x0 = zero, x1 = zero, y0 = zero, y1 = zero;
    __m256d x2 = zero4, y2 = zero4;
    for (int k = 0; k < NC; k++) {
      const double *row = cfT + k * LD;
      __m512d ak = _mm512_set1_pd(a[k]), bk = _mm512_set1_pd(b[k]);
      __m512d c0 = _mm512_loadu_pd(row + 0), c1 = _mm512_loadu_pd(row + 8);
      __m256d c2 = _mm256_loadu_pd(row + 16);
      x0 = _mm512_add_pd(x0, _mm512_mul_pd(ak, c0));
      x1 = _mm512_add_pd(x1, _mm512_mul_pd(ak, c1));
      x2 = _mm256_add_pd(x2, _mm256_mul_pd(_mm512_castpd512_pd256(ak), c2));
      y0 = _mm512_add_pd(y0, _mm512_mul_pd(bk, c0));
      y1 = _mm512_add_pd(y1, _mm512_mul_pd(bk, c1));
      y2 = _mm256_add_pd(y2, _mm256_mul_pd(_mm512_castpd512_pd256(bk), c2));
    }
    __m512d v0 = _mm512_mul_pd(_mm512_mul_pd(x0, y0), si0);
    __m512d v1 = _mm512_mul_pd(_mm512_mul_pd(x1, y1), si1);
    __m256d v2 = _mm256_mul_pd(_mm256_mul_pd(x2, y2), si2);
    v0 = _mm512_maskz_mov_pd(_mm512_cmp_pd_mask(v0, zero, _CMP_GE_OQ), v0);
    v1 = _mm512_maskz_mov_pd(_mm512_cmp_pd_mask(v1, zero, _CMP_GE_OQ), v1);
    v2 = _mm256_and_pd(v2, _mm256_cmp_pd(v2, zero4, _CMP_GE_OQ));
    double fPost[NC + 4] __attribute__((aligned(64)));
    _mm512_storeu_pd(fPost + 0, v0);
    _mm512_storeu_pd(fPost + 8, v1);
    _mm256_storeu_pd(fPost + 16, v2);
    double tot = 0.0;
    for (int j = 0; j < NC; j++) tot += fPost[j];
    if (!(tot > tol)) return p + 1;
    double invs = 1.0 / tot;
    __m512d inv = _mm512_set1_pd(invs);
    _mm512_storeu_pd(fPost + 0, _mm512_mul_pd(v0, inv));
    _mm512_storeu_pd(fPost + 8, _mm512_mul_pd(v1, inv));
    _mm256_storeu_pd(fPost + 16, _mm256_mul_pd(v2, _mm512_castpd512_pd256(inv)));
    __m512d r0 = zero, r1 = zero;
    __m256d r2 = zero4;
    for (int k = 0; k < NC; k++) {
      const double *row = eiT + k * LD;
      __m512d fk = _mm512_set1_pd(fPost[k]);
      r0 = _mm512_add_pd(r0, _mm512_mul_pd(fk, _mm512_loadu_pd(row + 0)));
      r1 = _mm512_add_pd(r1, _mm512_mul_pd(fk, _mm512_loadu_pd(row + 8)));
      r2 = _mm256_add_pd(r2, _mm256_mul_pd(_mm512_castpd512_pd256(fk), _mm256_loadu_pd(row + 16)));
    }
    double *o = fout + (size_t)p * NC;
    _mm512_storeu_pd(o + 0, r0);
    _mm512_storeu_pd(o + 8, r1);
    _mm256_storeu_pd(o + 16, r2);
  }
  return 0;
}
#endif /* FT_X86 */

/* ------------------------------------------------------------------------ */
/* dispatch                                                                   */
/* ------------------------------------------------------------------------ */
static int g_level = -1; /* 0 scalar, 1 avx2, 2 avx512 */
static int g_forced = -1;

int ft_simd_detect(void) {
#if FT_X86
  __builtin_cpu_init();
  if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("popcnt")) return 2;
  if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("popcnt")) return 1;
#endif
  return 0;
}

/* force a level (for testing / --simd); returns the level in effect */
int ft_simd_set(int level) {
  int det = ft_simd_detect();
  if (level < 0 || level > det) level = det;
  g_forced = level;
  g_level = level;
  return level;
}

int ft_simd_level(void) {
  if (g_level < 0) g_level = (g_forced >= 0) ? g_forced : ft_simd_detect();
  return g_level;
}

/*
 * Batch of n protein positions:
 *   fm1/fm2: n x 20 rows (rotated profile * expeigen, i.e. upstream fMult1/fMult2)
 *   cfT, eiT: 20 x LD transposed codeFreq / eigeninv; statinv: 20
 *   fout: n x 20 rows (upstream fOut)
 * Returns 0, or (1 + index) of the first position whose posterior total is
 * <= tol (upstream asserts in that case).
 */
int ft_post_aa_batch(int n, const double *fm1, const double *fm2, const double *cfT,
                     const double *statinv, const double *eiT, double tol, double *fout) {
#if FT_X86
  switch (ft_simd_level()) {
  case 2: return post_aa_avx512(n, fm1, fm2, cfT, statinv, eiT, tol, fout);
  case 1: return post_aa_avx2(n, fm1, fm2, cfT, statinv, eiT, tol, fout);
  default: break;
  }
#endif
  return post_aa_scalar(n, fm1, fm2, cfT, statinv, eiT, tol, fout);
}

int ft_post_aa_batch_level(int level, int n, const double *fm1, const double *fm2, const double *cfT,
                           const double *statinv, const double *eiT, double tol, double *fout) {
#if FT_X86
  if (level == 2 && ft_simd_detect() >= 2) return post_aa_avx512(n, fm1, fm2, cfT, statinv, eiT, tol, fout);
  if (level == 1 && ft_simd_detect() >= 1) return post_aa_avx2(n, fm1, fm2, cfT, statinv, eiT, tol, fout);
#endif
  return post_aa_scalar(n, fm1, fm2, cfT, statinv, eiT, tol, fout);
}

/* ======================================================================== */
/* PairLogLk with a transition matrix (nc = 4 or 20 states)                   */
/* ======================================================================== */
/*
 * Upstream, per position i (not gap-vs-gap):
 *   fA = vector (weight>0 && code==NOCODE) or codeFreq[code]; if 0<wA<1 it is
 *        mixed: fA[j] = wA*fA[j] + (1-wA)*fGap[j]     (same for B)
 *   lk = 0; for j: lk += expeigen[rate][j] * fA[j] * fB[j]
 * We collect row pointers for groups of 4 positions and evaluate the 4 sums
 * in SIMD lanes (one lane per position, j sequential), which keeps each
 * position's summation order exactly.  lk_out[i] = NaN marks a skipped
 * (gap-vs-gap) position; site_lk (if non-NULL) is multiplied by lk.
 */
typedef struct {
  int nc;
  const double *wa, *wb;            /* weights[pos] */
  const unsigned char *ca, *cb;     /* codes[pos] */
  const double *va, *vb;            /* vectors at the first vector of the range */
  const double *code_freq;          /* [128][20] */
  const double *expeigen;           /* [nRateCats][nc] */
  const unsigned int *ratecat;      /* [pos] */
  const uint64_t *act_a, *act_b;    /* optional 64-bit active masks (NULL = dense) */
  const uint64_t *vec_a, *vec_b;    /* optional 64-bit vector masks */
} ft_lk_args;

static inline double lk_scalar(int nc, const double *e, const double *a, const double *b) {
  double s = 0.0;
  for (int j = 0; j < nc; j++) s += e[j] * a[j] * b[j];
  return s;
}

#if FT_X86
__attribute__((target("avx2")))
static inline void transpose4(__m256d *r0, __m256d *r1, __m256d *r2, __m256d *r3) {
  __m256d t0 = _mm256_unpacklo_pd(*r0, *r1); /* a0 b0 a2 b2 */
  __m256d t1 = _mm256_unpackhi_pd(*r0, *r1); /* a1 b1 a3 b3 */
  __m256d t2 = _mm256_unpacklo_pd(*r2, *r3); /* c0 d0 c2 d2 */
  __m256d t3 = _mm256_unpackhi_pd(*r2, *r3); /* c1 d1 c3 d3 */
  *r0 = _mm256_permute2f128_pd(t0, t2, 0x20); /* a0 b0 c0 d0 */
  *r1 = _mm256_permute2f128_pd(t1, t3, 0x20); /* a1 b1 c1 d1 */
  *r2 = _mm256_permute2f128_pd(t0, t2, 0x31); /* a2 b2 c2 d2 */
  *r3 = _mm256_permute2f128_pd(t1, t3, 0x31); /* a3 b3 c3 d3 */
}

__attribute__((target("avx2"), always_inline))
static inline void lk4_avx2_4(const double *const *e, const double *const *a, const double *const *b, double *out) {
  __m256d p0 = _mm256_mul_pd(_mm256_mul_pd(_mm256_loadu_pd(e[0]), _mm256_loadu_pd(a[0])), _mm256_loadu_pd(b[0]));
  __m256d p1 = _mm256_mul_pd(_mm256_mul_pd(_mm256_loadu_pd(e[1]), _mm256_loadu_pd(a[1])), _mm256_loadu_pd(b[1]));
  __m256d p2 = _mm256_mul_pd(_mm256_mul_pd(_mm256_loadu_pd(e[2]), _mm256_loadu_pd(a[2])), _mm256_loadu_pd(b[2]));
  __m256d p3 = _mm256_mul_pd(_mm256_mul_pd(_mm256_loadu_pd(e[3]), _mm256_loadu_pd(a[3])), _mm256_loadu_pd(b[3]));
  transpose4(&p0, &p1, &p2, &p3);
  __m256d acc = _mm256_add_pd(_mm256_add_pd(_mm256_add_pd(p0, p1), p2), p3);
  _mm256_storeu_pd(out, acc);
}

__attribute__((target("avx2"), always_inline))
static inline void lk4_avx2(int nc, const double *const *e, const double *const *a, const double *const *b, double *out) {
  if (nc == 4) {
    lk4_avx2_4(e, a, b, out);
    return;
  }
  __m256d acc = _mm256_setzero_pd();
  for (int j = 0; j < nc; j += 4) {
    __m256d p0 = _mm256_mul_pd(_mm256_mul_pd(_mm256_loadu_pd(e[0] + j), _mm256_loadu_pd(a[0] + j)), _mm256_loadu_pd(b[0] + j));
    __m256d p1 = _mm256_mul_pd(_mm256_mul_pd(_mm256_loadu_pd(e[1] + j), _mm256_loadu_pd(a[1] + j)), _mm256_loadu_pd(b[1] + j));
    __m256d p2 = _mm256_mul_pd(_mm256_mul_pd(_mm256_loadu_pd(e[2] + j), _mm256_loadu_pd(a[2] + j)), _mm256_loadu_pd(b[2] + j));
    __m256d p3 = _mm256_mul_pd(_mm256_mul_pd(_mm256_loadu_pd(e[3] + j), _mm256_loadu_pd(a[3] + j)), _mm256_loadu_pd(b[3] + j));
    transpose4(&p0, &p1, &p2, &p3);
    acc = _mm256_add_pd(acc, p0);
    acc = _mm256_add_pd(acc, p1);
    acc = _mm256_add_pd(acc, p2);
    acc = _mm256_add_pd(acc, p3);
  }
  _mm256_storeu_pd(out, acc);
}

__attribute__((target("avx2,popcnt")))
static long long lk_mat_range_avx2(const ft_lk_args *g, int start, int end, double *lk_out, double *site_lk) {
  const int nc = g->nc;
  const double *fgap = g->code_freq + 127 * 20;
  long long iva = 0, ivb = 0;
  const double *pe[4], *pa[4], *pb[4];
  int pos[4];
  double mixa[4][20], mixb[4][20];
  double res[4];
  int ng = 0;
  if (g->act_a && g->act_b && (start & 63) == 0) {
    int nout = 0;
    const int w0 = start >> 6, w1 = (end + 63) >> 6;
    for (int w = w0; w < w1; w++) {
      const uint64_t end_mask = (w + 1 == w1 && (end & 63)) ? ((1ULL << (end & 63)) - 1ULL) : ~0ULL;
      uint64_t m = (g->act_a[w] | g->act_b[w]) & end_mask;
      if (!m) continue;
      const uint64_t vaw = g->vec_a[w], vbw = g->vec_b[w];
      const int base = w << 6;
      while (m) {
        int bit = __builtin_ctzll(m);
        m &= m - 1;
        int i = base + bit;
        const double wa = g->wa[i], wb = g->wb[i];
        const double *fa = ((vaw >> bit) & 1ULL) ? (g->va + (iva++) * nc) : (g->code_freq + (size_t)g->ca[i] * 20);
        if (wa > 0.0 && wa < 1.0) {
          for (int j = 0; j < nc; j++) mixa[ng][j] = wa * fa[j] + (1.0 - wa) * fgap[j];
          fa = mixa[ng];
        }
        const double *fb = ((vbw >> bit) & 1ULL) ? (g->vb + (ivb++) * nc) : (g->code_freq + (size_t)g->cb[i] * 20);
        if (wb > 0.0 && wb < 1.0) {
          for (int j = 0; j < nc; j++) mixb[ng][j] = wb * fb[j] + (1.0 - wb) * fgap[j];
          fb = mixb[ng];
        }
        pe[ng] = g->expeigen + (size_t)g->ratecat[i] * nc;
        pa[ng] = fa;
        pb[ng] = fb;
        pos[ng] = i;
        ng++;
        if (ng == 4) {
          lk4_avx2(nc, pe, pa, pb, res);
          for (int k = 0; k < 4; k++) {
            lk_out[nout++] = res[k];
            if (site_lk) site_lk[pos[k]] *= res[k];
          }
          ng = 0;
        }
      }
    }
    for (int k = 0; k < ng; k++) {
      double r = lk_scalar(nc, pe[k], pa[k], pb[k]);
      lk_out[nout++] = r;
      if (site_lk) site_lk[pos[k]] *= r;
    }
    return iva | (ivb << 32);
  }
  for (int i = start; i < end; i++) {
    double wa = g->wa[i], wb = g->wb[i];
    unsigned char ca = g->ca[i], cb = g->cb[i];
    if (wa == 0.0 && wb == 0.0 && ca == 127 && cb == 127) {
      lk_out[i] = __builtin_nan("");
      continue;
    }
    const double *fa, *fb;
    if (wa > 0.0 && ca == 127) fa = g->va + (iva++) * nc;
    else fa = g->code_freq + (size_t)ca * 20;
    if (wa > 0.0 && wa < 1.0) {
      for (int j = 0; j < nc; j++) mixa[ng][j] = wa * fa[j] + (1.0 - wa) * fgap[j];
      fa = mixa[ng];
    }
    if (wb > 0.0 && cb == 127) fb = g->vb + (ivb++) * nc;
    else fb = g->code_freq + (size_t)cb * 20;
    if (wb > 0.0 && wb < 1.0) {
      for (int j = 0; j < nc; j++) mixb[ng][j] = wb * fb[j] + (1.0 - wb) * fgap[j];
      fb = mixb[ng];
    }
    pe[ng] = g->expeigen + (size_t)g->ratecat[i] * nc;
    pa[ng] = fa;
    pb[ng] = fb;
    pos[ng] = i;
    ng++;
    if (ng == 4) {
      lk4_avx2(nc, pe, pa, pb, res);
      for (int k = 0; k < 4; k++) {
        lk_out[pos[k]] = res[k];
        if (site_lk) site_lk[pos[k]] *= res[k];
      }
      ng = 0;
    }
  }
  for (int k = 0; k < ng; k++) {
    double r = lk_scalar(nc, pe[k], pa[k], pb[k]);
    lk_out[pos[k]] = r;
    if (site_lk) site_lk[pos[k]] *= r;
  }
  return iva | (ivb << 32);
}

__attribute__((target("avx2,popcnt")))
static double lk_mat_serial_avx2(const ft_lk_args *g, int start, int end, double *site_lk, long long *used_out) {
  const int nc = g->nc;
  const double *fgap = g->code_freq + 127 * 20;
  long long iva = 0, ivb = 0;
  const double *pe[4], *pa[4], *pb[4];
  int pos[4];
  double mixa[4][20], mixb[4][20];
  double lkb[256];
  int nl = 0;
  int ng = 0;
  double lk = 1.0, loglk = 0.0;
  if (g->act_a && g->act_b && (start & 63) == 0) {
    const int w0 = start >> 6, w1 = (end + 63) >> 6;
    for (int w = w0; w < w1; w++) {
      const uint64_t end_mask = (w + 1 == w1 && (end & 63)) ? ((1ULL << (end & 63)) - 1ULL) : ~0ULL;
      uint64_t m = (g->act_a[w] | g->act_b[w]) & end_mask;
      if (!m) continue;
      const uint64_t vaw = g->vec_a[w], vbw = g->vec_b[w];
      const int base = w << 6;
      while (m) {
        int bit = __builtin_ctzll(m);
        m &= m - 1;
        int i = base + bit;
        const double wa = g->wa[i], wb = g->wb[i];
        const double *fa = ((vaw >> bit) & 1ULL) ? (g->va + (iva++) * nc) : (g->code_freq + (size_t)g->ca[i] * 20);
        if (wa > 0.0 && wa < 1.0) {
          for (int j = 0; j < nc; j++) mixa[ng][j] = wa * fa[j] + (1.0 - wa) * fgap[j];
          fa = mixa[ng];
        }
        const double *fb = ((vbw >> bit) & 1ULL) ? (g->vb + (ivb++) * nc) : (g->code_freq + (size_t)g->cb[i] * 20);
        if (wb > 0.0 && wb < 1.0) {
          for (int j = 0; j < nc; j++) mixb[ng][j] = wb * fb[j] + (1.0 - wb) * fgap[j];
          fb = mixb[ng];
        }
        pe[ng] = g->expeigen + (size_t)g->ratecat[i] * nc;
        pa[ng] = fa;
        pb[ng] = fb;
        pos[ng] = i;
        ng++;
        if (ng == 4) {
          lk4_avx2(nc, pe, pa, pb, lkb + nl);
          if (site_lk) {
            for (int k = 0; k < 4; k++) site_lk[pos[k]] *= lkb[nl + k];
          }
          nl += 4;
          ng = 0;
          if (nl == 256) {
            for (int k = 0; k < 256; k++) {
              double l = lkb[k];
              if (!(l > 0.0)) return __builtin_nan("");
              lk *= l;
              while (lk < 1.0e-4) { lk *= 1.0e4; loglk -= 9.21034037197618; }
              while (lk > 1.0e4)  { lk *= 1.0e-4; loglk += 9.21034037197618; }
            }
            nl = 0;
          }
        }
      }
    }
  } else {
    for (int i = start; i < end; i++) {
      double wa = g->wa[i], wb = g->wb[i];
      unsigned char ca = g->ca[i], cb = g->cb[i];
      if (wa == 0.0 && wb == 0.0 && ca == 127 && cb == 127) continue;
      const double *fa, *fb;
      if (wa > 0.0 && ca == 127) fa = g->va + (iva++) * nc;
      else fa = g->code_freq + (size_t)ca * 20;
      if (wa > 0.0 && wa < 1.0) {
        for (int j = 0; j < nc; j++) mixa[ng][j] = wa * fa[j] + (1.0 - wa) * fgap[j];
        fa = mixa[ng];
      }
      if (wb > 0.0 && cb == 127) fb = g->vb + (ivb++) * nc;
      else fb = g->code_freq + (size_t)cb * 20;
      if (wb > 0.0 && wb < 1.0) {
        for (int j = 0; j < nc; j++) mixb[ng][j] = wb * fb[j] + (1.0 - wb) * fgap[j];
        fb = mixb[ng];
      }
      pe[ng] = g->expeigen + (size_t)g->ratecat[i] * nc;
      pa[ng] = fa;
      pb[ng] = fb;
      pos[ng] = i;
      ng++;
      if (ng == 4) {
        lk4_avx2(nc, pe, pa, pb, lkb + nl);
        if (site_lk) {
          for (int k = 0; k < 4; k++) site_lk[pos[k]] *= lkb[nl + k];
        }
        nl += 4;
        ng = 0;
        if (nl == 256) {
          for (int k = 0; k < 256; k++) {
            double l = lkb[k];
            if (!(l > 0.0)) return __builtin_nan("");
            lk *= l;
            while (lk < 1.0e-4) { lk *= 1.0e4; loglk -= 9.21034037197618; }
            while (lk > 1.0e4)  { lk *= 1.0e-4; loglk += 9.21034037197618; }
          }
          nl = 0;
        }
      }
    }
  }
  for (int k = 0; k < ng; k++) {
    double l = lk_scalar(nc, pe[k], pa[k], pb[k]);
    lkb[nl++] = l;
    if (site_lk) site_lk[pos[k]] *= l;
  }
  for (int k = 0; k < nl; k++) {
    double l = lkb[k];
    if (!(l > 0.0)) return __builtin_nan("");
    lk *= l;
    while (lk < 1.0e-4) { lk *= 1.0e4; loglk -= 9.21034037197618; }
    while (lk > 1.0e4)  { lk *= 1.0e-4; loglk += 9.21034037197618; }
  }
  *used_out = iva | (ivb << 32);
  return loglk + __builtin_log(lk);
}
#endif

static long long lk_mat_range_scalar(const ft_lk_args *g, int start, int end, double *lk_out, double *site_lk) {
  const int nc = g->nc;
  const double *fgap = g->code_freq + 127 * 20;
  long long iva = 0, ivb = 0;
  double mixa[20], mixb[20];
  if (g->act_a && g->act_b && (start & 63) == 0) {
    int nout = 0;
    const int w0 = start >> 6, w1 = (end + 63) >> 6;
    for (int w = w0; w < w1; w++) {
      const uint64_t end_mask = (w + 1 == w1 && (end & 63)) ? ((1ULL << (end & 63)) - 1ULL) : ~0ULL;
      uint64_t m = (g->act_a[w] | g->act_b[w]) & end_mask;
      if (!m) continue;
      const uint64_t vaw = g->vec_a[w], vbw = g->vec_b[w];
      const int base = w << 6;
      while (m) {
        int bit = __builtin_ctzll(m);
        m &= m - 1;
        int i = base + bit;
        const double wa = g->wa[i], wb = g->wb[i];
        const double *fa = ((vaw >> bit) & 1ULL) ? (g->va + (iva++) * nc) : (g->code_freq + (size_t)g->ca[i] * 20);
        if (wa > 0.0 && wa < 1.0) {
          for (int j = 0; j < nc; j++) mixa[j] = wa * fa[j] + (1.0 - wa) * fgap[j];
          fa = mixa;
        }
        const double *fb = ((vbw >> bit) & 1ULL) ? (g->vb + (ivb++) * nc) : (g->code_freq + (size_t)g->cb[i] * 20);
        if (wb > 0.0 && wb < 1.0) {
          for (int j = 0; j < nc; j++) mixb[j] = wb * fb[j] + (1.0 - wb) * fgap[j];
          fb = mixb;
        }
        double r = lk_scalar(nc, g->expeigen + (size_t)g->ratecat[i] * nc, fa, fb);
        lk_out[nout++] = r;
        if (site_lk) site_lk[i] *= r;
      }
    }
    return iva | (ivb << 32);
  }
  for (int i = start; i < end; i++) {
    double wa = g->wa[i], wb = g->wb[i];
    unsigned char ca = g->ca[i], cb = g->cb[i];
    if (wa == 0.0 && wb == 0.0 && ca == 127 && cb == 127) {
      lk_out[i] = __builtin_nan("");
      continue;
    }
    const double *fa, *fb;
    if (wa > 0.0 && ca == 127) fa = g->va + (iva++) * nc;
    else fa = g->code_freq + (size_t)ca * 20;
    if (wa > 0.0 && wa < 1.0) {
      for (int j = 0; j < nc; j++) mixa[j] = wa * fa[j] + (1.0 - wa) * fgap[j];
      fa = mixa;
    }
    if (wb > 0.0 && cb == 127) fb = g->vb + (ivb++) * nc;
    else fb = g->code_freq + (size_t)cb * 20;
    if (wb > 0.0 && wb < 1.0) {
      for (int j = 0; j < nc; j++) mixb[j] = wb * fb[j] + (1.0 - wb) * fgap[j];
      fb = mixb;
    }
    double r = lk_scalar(nc, g->expeigen + (size_t)g->ratecat[i] * nc, fa, fb);
    lk_out[i] = r;
    if (site_lk) site_lk[i] *= r;
  }
  return iva | (ivb << 32);
}

static double lk_mat_serial_scalar(const ft_lk_args *g, int start, int end, double *site_lk, long long *used_out) {
  const int nc = g->nc;
  const double *fgap = g->code_freq + 127 * 20;
  long long iva = 0, ivb = 0;
  double mixa[20], mixb[20];
  double lk = 1.0, loglk = 0.0;
  for (int i = start; i < end; i++) {
    double wa = g->wa[i], wb = g->wb[i];
    unsigned char ca = g->ca[i], cb = g->cb[i];
    if (wa == 0.0 && wb == 0.0 && ca == 127 && cb == 127) continue;
    const double *fa, *fb;
    if (wa > 0.0 && ca == 127) fa = g->va + (iva++) * nc;
    else fa = g->code_freq + (size_t)ca * 20;
    if (wa > 0.0 && wa < 1.0) {
      for (int j = 0; j < nc; j++) mixa[j] = wa * fa[j] + (1.0 - wa) * fgap[j];
      fa = mixa;
    }
    if (wb > 0.0 && cb == 127) fb = g->vb + (ivb++) * nc;
    else fb = g->code_freq + (size_t)cb * 20;
    if (wb > 0.0 && wb < 1.0) {
      for (int j = 0; j < nc; j++) mixb[j] = wb * fb[j] + (1.0 - wb) * fgap[j];
      fb = mixb;
    }
    double l = lk_scalar(nc, g->expeigen + (size_t)g->ratecat[i] * nc, fa, fb);
    if (!(l > 0.0)) return __builtin_nan("");
    lk *= l;
    while (lk < 1.0e-4) { lk *= 1.0e4; loglk -= 9.21034037197618; }
    while (lk > 1.0e4)  { lk *= 1.0e-4; loglk += 9.21034037197618; }
    if (site_lk) site_lk[i] *= l;
  }
  *used_out = iva | (ivb << 32);
  return loglk + __builtin_log(lk);
}

/* Process positions [start, end). Returns the number of vectors consumed from
   A (low 32 bits) and B (high 32 bits) so the caller can check them. */
long long ft_lk_mat_range(const ft_lk_args *g, int start, int end, double *lk_out, double *site_lk) {
#if FT_X86
  if (ft_simd_level() >= 1) return lk_mat_range_avx2(g, start, end, lk_out, site_lk);
#endif
  return lk_mat_range_scalar(g, start, end, lk_out, site_lk);
}

double ft_lk_mat_serial(const ft_lk_args *g, int start, int end, double *site_lk, long long *used_out) {
#if FT_X86
  if (ft_simd_level() >= 1) return lk_mat_serial_avx2(g, start, end, site_lk, used_out);
#endif
  return lk_mat_serial_scalar(g, start, end, site_lk, used_out);
}

/* ======================================================================== */
/* PreparedPair: pre-transposed 4-site SoA slab for repeated Brent evals     */
/* ======================================================================== */
typedef struct {
  int nc;
  int nr;
  int n_act;
  uint32_t used_rates_mask;
  int rate_blk_off[21];
  int n_same_blks;
  int n_mix_blks;
  int n_tail;
  double *ab_same;        /* [n_same_blks][nc][8]: per j: a0..a3, b0..b3 */
  int *idx_same;          /* [n_same_blks * 4] */
  double *ab_mix;         /* [n_mix_blks][nc][8] */
  unsigned char *rate_mix;/* [n_mix_blks * 4] */
  int *idx_mix;           /* [n_mix_blks * 4] */
  double tail_a[60];      /* up to 3 * 20 */
  double tail_b[60];
  unsigned char tail_rate[4];
  int tail_idx[4];
  double *lkb;            /* [n_act] scratch for sequential exact fold */
} ft_lk_prep_data;

static inline void pack_block4(int nc, const double *const a[4], const double *const b[4], double *dst) {
  for (int j = 0; j < nc; j++) {
    double *row = dst + (size_t)j * 8;
    row[0] = a[0][j]; row[1] = a[1][j]; row[2] = a[2][j]; row[3] = a[3][j];
    row[4] = b[0][j]; row[5] = b[1][j]; row[6] = b[2][j]; row[7] = b[3][j];
  }
}

/* Build pre-transposed blocks once per optimize_pair_length().
 * Caller pre-sizes scratch buffers for max n_act <= n_pos:
 *   scratch_mix:  2 * n_act * nc doubles
 *   scratch_ptrs: 2 * n_act const double* pointers (a[k], b[k])
 *   scratch_meta: 2 * n_act ints (next_in_rate[k], orig_idx[k] -- actually head/next linked list!)
 */
long long ft_lk_prep_build(const ft_lk_args *g, int n_pos, int nr, ft_lk_prep_data *out,
                           double *scratch_mix, const double **scratch_ptrs, int *scratch_meta) {
  const int nc = g->nc;
  const double *fgap = g->code_freq + 127 * 20;
  long long iva = 0, ivb = 0;
  int n_act = 0;
  int mix_used = 0;
  int rate_cnt[20] = {0};
  int rate_head[20], rate_tail[20];
  for (int r = 0; r < nr; r++) { rate_head[r] = -1; rate_tail[r] = -1; }
  uint32_t used_mask = 0;

  const double **fa_arr = scratch_ptrs;
  const double **fb_arr = scratch_ptrs + (size_t)n_pos;
  int *next_arr = scratch_meta;

  const int nw = (n_pos + 63) >> 6;
  for (int w = 0; w < nw; w++) {
    const uint64_t end_mask = (w + 1 == nw && (n_pos & 63)) ? ((1ULL << (n_pos & 63)) - 1ULL) : ~0ULL;
    uint64_t m = (g->act_a[w] | g->act_b[w]) & end_mask;
    if (!m) continue;
    const uint64_t vaw = g->vec_a[w], vbw = g->vec_b[w];
    const int base = w << 6;
    while (m) {
      int bit = __builtin_ctzll(m);
      m &= m - 1;
      int i = base + bit;
      const double wa = g->wa[i], wb = g->wb[i];
      const double *fa = ((vaw >> bit) & 1ULL) ? (g->va + (iva++) * nc) : (g->code_freq + (size_t)g->ca[i] * 20);
      if (wa > 0.0 && wa < 1.0) {
        double *dst = scratch_mix + (size_t)(mix_used++) * nc;
        const double oma = 1.0 - wa;
        for (int j = 0; j < nc; j++) dst[j] = wa * fa[j] + oma * fgap[j];
        fa = dst;
      }
      const double *fb = ((vbw >> bit) & 1ULL) ? (g->vb + (ivb++) * nc) : (g->code_freq + (size_t)g->cb[i] * 20);
      if (wb > 0.0 && wb < 1.0) {
        double *dst = scratch_mix + (size_t)(mix_used++) * nc;
        const double omb = 1.0 - wb;
        for (int j = 0; j < nc; j++) dst[j] = wb * fb[j] + omb * fgap[j];
        fb = dst;
      }
      const int k = n_act++;
      fa_arr[k] = fa;
      fb_arr[k] = fb;
      next_arr[k] = -1;
      const int r = (int)g->ratecat[i];
      used_mask |= (1u << r);
      rate_cnt[r]++;
      if (rate_head[r] < 0) rate_head[r] = k;
      else next_arr[rate_tail[r]] = k;
      rate_tail[r] = k;
    }
  }

  out->nc = nc;
  out->nr = nr;
  out->n_act = n_act;
  out->used_rates_mask = used_mask;

  int same_blk = 0;
  int rem_k[64];
  unsigned char rem_r[64];
  int n_rem = 0;
  const size_t blk_stride = (size_t)nc * 8;

  for (int r = 0; r < nr; r++) {
    out->rate_blk_off[r] = same_blk;
    int cur = rate_head[r];
    int full = rate_cnt[r] >> 2;
    for (int b = 0; b < full; b++) {
      const double *pa[4], *pb[4];
      int *idx = out->idx_same + (size_t)same_blk * 4;
      for (int q = 0; q < 4; q++) {
        pa[q] = fa_arr[cur];
        pb[q] = fb_arr[cur];
        idx[q] = cur;
        cur = next_arr[cur];
      }
      pack_block4(nc, pa, pb, out->ab_same + (size_t)same_blk * blk_stride);
      same_blk++;
    }
    while (cur >= 0) {
      rem_k[n_rem] = cur;
      rem_r[n_rem] = (unsigned char)r;
      n_rem++;
      cur = next_arr[cur];
    }
  }
  out->rate_blk_off[nr] = same_blk;
  out->n_same_blks = same_blk;

  int n_mix = n_rem >> 2;
  out->n_mix_blks = n_mix;
  for (int b = 0; b < n_mix; b++) {
    const double *pa[4], *pb[4];
    int *idx = out->idx_mix + (size_t)b * 4;
    unsigned char *rm = out->rate_mix + (size_t)b * 4;
    for (int q = 0; q < 4; q++) {
      int k = rem_k[b * 4 + q];
      pa[q] = fa_arr[k];
      pb[q] = fb_arr[k];
      idx[q] = k;
      rm[q] = rem_r[b * 4 + q];
    }
    pack_block4(nc, pa, pb, out->ab_mix + (size_t)b * blk_stride);
  }

  int n_tail = n_rem & 3;
  out->n_tail = n_tail;
  for (int q = 0; q < n_tail; q++) {
    int k = rem_k[n_mix * 4 + q];
    out->tail_idx[q] = k;
    out->tail_rate[q] = rem_r[n_mix * 4 + q];
    memcpy(out->tail_a + (size_t)q * nc, fa_arr[k], (size_t)nc * sizeof(double));
    memcpy(out->tail_b + (size_t)q * nc, fb_arr[k], (size_t)nc * sizeof(double));
  }

  return iva | (ivb << 32);
}

#if FT_X86
__attribute__((target("avx2")))
static double lk_prep_eval_avx2(const ft_lk_prep_data *p, const double *expeigen) {
  const int nc = p->nc;
  const int nr = p->nr;
  const size_t blk_stride = (size_t)nc * 8;
  double *lkb = p->lkb;
  const __m256d zero = _mm256_setzero_pd();
  double v0[4] __attribute__((aligned(32)));
  double v1[4] __attribute__((aligned(32)));

  if (nc == 20) {
    for (int r = 0; r < nr; r++) {
      int b = p->rate_blk_off[r];
      const int bend = p->rate_blk_off[r + 1];
      if (b == bend) continue;
      const double *er = expeigen + (size_t)r * 20;
      for (; b + 1 < bend; b += 2) {
        const double *blk0 = p->ab_same + (size_t)b * 160;
        const double *blk1 = blk0 + 160;
        __m256d acc0 = zero, acc1 = zero;
        for (int j = 0; j < 20; j++) {
          __m256d ej = _mm256_broadcast_sd(er + j);
          const double *p0 = blk0 + j * 8;
          const double *p1 = blk1 + j * 8;
          acc0 = _mm256_add_pd(acc0, _mm256_mul_pd(_mm256_mul_pd(ej, _mm256_loadu_pd(p0)), _mm256_loadu_pd(p0 + 4)));
          acc1 = _mm256_add_pd(acc1, _mm256_mul_pd(_mm256_mul_pd(ej, _mm256_loadu_pd(p1)), _mm256_loadu_pd(p1 + 4)));
        }
        _mm256_store_pd(v0, acc0);
        _mm256_store_pd(v1, acc1);
        const int *i0 = p->idx_same + (size_t)b * 4;
        const int *i1 = i0 + 4;
        lkb[i0[0]] = v0[0]; lkb[i0[1]] = v0[1]; lkb[i0[2]] = v0[2]; lkb[i0[3]] = v0[3];
        lkb[i1[0]] = v1[0]; lkb[i1[1]] = v1[1]; lkb[i1[2]] = v1[2]; lkb[i1[3]] = v1[3];
      }
      if (b < bend) {
        const double *blk0 = p->ab_same + (size_t)b * 160;
        __m256d acc0 = zero;
        for (int j = 0; j < 20; j++) {
          __m256d ej = _mm256_broadcast_sd(er + j);
          const double *p0 = blk0 + j * 8;
          acc0 = _mm256_add_pd(acc0, _mm256_mul_pd(_mm256_mul_pd(ej, _mm256_loadu_pd(p0)), _mm256_loadu_pd(p0 + 4)));
        }
        _mm256_store_pd(v0, acc0);
        const int *i0 = p->idx_same + (size_t)b * 4;
        lkb[i0[0]] = v0[0]; lkb[i0[1]] = v0[1]; lkb[i0[2]] = v0[2]; lkb[i0[3]] = v0[3];
      }
    }
    for (int b = 0; b < p->n_mix_blks; b++) {
      const unsigned char *rm = p->rate_mix + (size_t)b * 4;
      const double *e0 = expeigen + (size_t)rm[0] * 20;
      const double *e1 = expeigen + (size_t)rm[1] * 20;
      const double *e2 = expeigen + (size_t)rm[2] * 20;
      const double *e3 = expeigen + (size_t)rm[3] * 20;
      const double *blkm = p->ab_mix + (size_t)b * 160;
      __m256d acc = zero;
      for (int j = 0; j < 20; j++) {
        __m256d ej = _mm256_set_pd(e3[j], e2[j], e1[j], e0[j]);
        const double *pm = blkm + j * 8;
        acc = _mm256_add_pd(acc, _mm256_mul_pd(_mm256_mul_pd(ej, _mm256_loadu_pd(pm)), _mm256_loadu_pd(pm + 4)));
      }
      _mm256_store_pd(v0, acc);
      const int *im = p->idx_mix + (size_t)b * 4;
      lkb[im[0]] = v0[0]; lkb[im[1]] = v0[1]; lkb[im[2]] = v0[2]; lkb[im[3]] = v0[3];
    }
  } else {
    for (int r = 0; r < nr; r++) {
      int b = p->rate_blk_off[r];
      const int bend = p->rate_blk_off[r + 1];
      if (b == bend) continue;
      const double *er = expeigen + (size_t)r * nc;
      for (; b < bend; b++) {
        const double *blk0 = p->ab_same + (size_t)b * blk_stride;
        __m256d acc0 = zero;
        for (int j = 0; j < nc; j++) {
          __m256d ej = _mm256_broadcast_sd(er + j);
          const double *p0 = blk0 + j * 8;
          acc0 = _mm256_add_pd(acc0, _mm256_mul_pd(_mm256_mul_pd(ej, _mm256_loadu_pd(p0)), _mm256_loadu_pd(p0 + 4)));
        }
        _mm256_store_pd(v0, acc0);
        const int *i0 = p->idx_same + (size_t)b * 4;
        lkb[i0[0]] = v0[0]; lkb[i0[1]] = v0[1]; lkb[i0[2]] = v0[2]; lkb[i0[3]] = v0[3];
      }
    }
    for (int b = 0; b < p->n_mix_blks; b++) {
      const unsigned char *rm = p->rate_mix + (size_t)b * 4;
      const double *e0 = expeigen + (size_t)rm[0] * nc;
      const double *e1 = expeigen + (size_t)rm[1] * nc;
      const double *e2 = expeigen + (size_t)rm[2] * nc;
      const double *e3 = expeigen + (size_t)rm[3] * nc;
      const double *blkm = p->ab_mix + (size_t)b * blk_stride;
      __m256d acc = zero;
      for (int j = 0; j < nc; j++) {
        __m256d ej = _mm256_set_pd(e3[j], e2[j], e1[j], e0[j]);
        const double *pm = blkm + j * 8;
        acc = _mm256_add_pd(acc, _mm256_mul_pd(_mm256_mul_pd(ej, _mm256_loadu_pd(pm)), _mm256_loadu_pd(pm + 4)));
      }
      _mm256_store_pd(v0, acc);
      const int *im = p->idx_mix + (size_t)b * 4;
      lkb[im[0]] = v0[0]; lkb[im[1]] = v0[1]; lkb[im[2]] = v0[2]; lkb[im[3]] = v0[3];
    }
  }

  for (int q = 0; q < p->n_tail; q++) {
    lkb[p->tail_idx[q]] = lk_scalar(nc, expeigen + (size_t)p->tail_rate[q] * nc,
                                    p->tail_a + (size_t)q * nc, p->tail_b + (size_t)q * nc);
  }

  double lk = 1.0, loglk = 0.0;
  for (int k = 0; k < p->n_act; k++) {
    double l = lkb[k];
    if (!(l > 0.0)) return __builtin_nan("");
    lk *= l;
    while (lk < 1.0e-4) { lk *= 1.0e4; loglk -= 9.21034037197618; }
    while (lk > 1.0e4)  { lk *= 1.0e-4; loglk += 9.21034037197618; }
  }
  return loglk + __builtin_log(lk);
}
#endif

static double lk_prep_eval_scalar(const ft_lk_prep_data *p, const double *expeigen) {
  const int nc = p->nc;
  const int nr = p->nr;
  const size_t blk_stride = (size_t)nc * 8;
  double *lkb = p->lkb;
  for (int r = 0; r < nr; r++) {
    const double *er = expeigen + (size_t)r * nc;
    for (int b = p->rate_blk_off[r]; b < p->rate_blk_off[r + 1]; b++) {
      const double *blk = p->ab_same + (size_t)b * blk_stride;
      double s[4] = {0.0, 0.0, 0.0, 0.0};
      for (int j = 0; j < nc; j++) {
        const double ej = er[j];
        const double *row = blk + (size_t)j * 8;
        for (int q = 0; q < 4; q++) s[q] += ej * row[q] * row[q + 4];
      }
      const int *idx = p->idx_same + (size_t)b * 4;
      for (int q = 0; q < 4; q++) lkb[idx[q]] = s[q];
    }
  }
  for (int b = 0; b < p->n_mix_blks; b++) {
    const unsigned char *rm = p->rate_mix + (size_t)b * 4;
    const double *blk = p->ab_mix + (size_t)b * blk_stride;
    double s[4] = {0.0, 0.0, 0.0, 0.0};
    for (int j = 0; j < nc; j++) {
      const double *row = blk + (size_t)j * 8;
      for (int q = 0; q < 4; q++) s[q] += expeigen[(size_t)rm[q] * nc + j] * row[q] * row[q + 4];
    }
    const int *idx = p->idx_mix + (size_t)b * 4;
    for (int q = 0; q < 4; q++) lkb[idx[q]] = s[q];
  }
  for (int q = 0; q < p->n_tail; q++) {
    lkb[p->tail_idx[q]] = lk_scalar(nc, expeigen + (size_t)p->tail_rate[q] * nc,
                                    p->tail_a + (size_t)q * nc, p->tail_b + (size_t)q * nc);
  }
  double lk = 1.0, loglk = 0.0;
  for (int k = 0; k < p->n_act; k++) {
    double l = lkb[k];
    if (!(l > 0.0)) return __builtin_nan("");
    lk *= l;
    while (lk < 1.0e-4) { lk *= 1.0e4; loglk -= 9.21034037197618; }
    while (lk > 1.0e4)  { lk *= 1.0e-4; loglk += 9.21034037197618; }
  }
  return loglk + __builtin_log(lk);
}

double ft_lk_prep_eval(const ft_lk_prep_data *p, const double *expeigen) {
#if FT_X86
  if (ft_simd_level() >= 1) return lk_prep_eval_avx2(p, expeigen);
#endif
  return lk_prep_eval_scalar(p, expeigen);
}

/* ======================================================================== */
/* ProfileDist (minimum-evolution profile distance)                           */
/* ======================================================================== */
/*
 * Upstream per position i with w1>0 && w2>0:
 *   weight = w1*w2; denom += weight; top += weight*piece
 * where piece is ProfileDistPiece().  Vector-vs-vector pieces are dot
 * products; we evaluate them four positions at a time (one SIMD lane per
 * position, terms in upstream order) and fold top/denom strictly in
 * position order afterwards.
 */
typedef struct {
  int nc;
  const double *w1, *w2;
  const unsigned char *c1, *c2;
  const double *v1, *v2;     /* at the first vector of the range */
  const double *cd2;         /* p2 codeDist (index i*nc + code) or NULL */
  const double *dist;        /* [20][20] distances, or NULL (no matrix) */
  const double *code_freq;   /* dmat codeFreq [20][20] */
  const double *eigenval;    /* [20] */
  const uint64_t *act1, *act2;
  const uint64_t *vec1, *vec2;
} ft_pd_args;

/* dmat:   s = 0;   s += (a[k]*b[k])*e[k]
   no mat: s = 1.0; s -= a[k]*b[k]            */
static inline double pd_dot_scalar(int nc, const double *a, const double *b, const double *e) {
  double s;
  if (e) {
    s = 0.0;
    for (int k = 0; k < nc; k++) s += a[k] * b[k] * e[k];
  } else {
    s = 1.0;
    for (int k = 0; k < nc; k++) s -= a[k] * b[k];
  }
  return s;
}

#if FT_X86
__attribute__((target("avx2"), always_inline))
static inline void pd_dot4_avx2(int nc, const double *const *a, const double *const *b, const double *e, double *out) {
  __m256d acc;
  if (e) {
    acc = _mm256_setzero_pd();
    for (int j = 0; j < nc; j += 4) {
      __m256d ev = _mm256_loadu_pd(e + j);
      __m256d p0 = _mm256_mul_pd(_mm256_mul_pd(_mm256_loadu_pd(a[0] + j), _mm256_loadu_pd(b[0] + j)), ev);
      __m256d p1 = _mm256_mul_pd(_mm256_mul_pd(_mm256_loadu_pd(a[1] + j), _mm256_loadu_pd(b[1] + j)), ev);
      __m256d p2 = _mm256_mul_pd(_mm256_mul_pd(_mm256_loadu_pd(a[2] + j), _mm256_loadu_pd(b[2] + j)), ev);
      __m256d p3 = _mm256_mul_pd(_mm256_mul_pd(_mm256_loadu_pd(a[3] + j), _mm256_loadu_pd(b[3] + j)), ev);
      transpose4(&p0, &p1, &p2, &p3);
      acc = _mm256_add_pd(acc, p0);
      acc = _mm256_add_pd(acc, p1);
      acc = _mm256_add_pd(acc, p2);
      acc = _mm256_add_pd(acc, p3);
    }
  } else {
    acc = _mm256_set1_pd(1.0);
    for (int j = 0; j < nc; j += 4) {
      __m256d p0 = _mm256_mul_pd(_mm256_loadu_pd(a[0] + j), _mm256_loadu_pd(b[0] + j));
      __m256d p1 = _mm256_mul_pd(_mm256_loadu_pd(a[1] + j), _mm256_loadu_pd(b[1] + j));
      __m256d p2 = _mm256_mul_pd(_mm256_loadu_pd(a[2] + j), _mm256_loadu_pd(b[2] + j));
      __m256d p3 = _mm256_mul_pd(_mm256_loadu_pd(a[3] + j), _mm256_loadu_pd(b[3] + j));
      transpose4(&p0, &p1, &p2, &p3);
      acc = _mm256_sub_pd(acc, p0);
      acc = _mm256_sub_pd(acc, p1);
      acc = _mm256_sub_pd(acc, p2);
      acc = _mm256_sub_pd(acc, p3);
    }
  }
  _mm256_storeu_pd(out, acc);
}
#endif

#if FT_X86
__attribute__((target("avx2,popcnt")))
static void pd_pieces_avx2(const ft_pd_args *g, int start, int end, double *wout, double *pout, long long *used) {
  const int nc = g->nc;
  const double *e = g->dist ? g->eigenval : NULL;
  long long iv1 = 0, iv2 = 0;
  const double *ga[4], *gb[4];
  int gi[4];
  int ng = 0;
  double res[4];
  if (g->act1 && g->act2 && (start & 63) == 0) {
    memset(wout, 0, (size_t)(end - start) * sizeof(double));
    const int w0 = start >> 6, w1 = (end + 63) >> 6;
    for (int w = w0; w < w1; w++) {
      const uint64_t end_mask = (w + 1 == w1 && (end & 63)) ? ((1ULL << (end & 63)) - 1ULL) : ~0ULL;
      const uint64_t v1w = g->vec1[w] & end_mask, v2w = g->vec2[w] & end_mask;
      uint64_t m = (g->act1[w] & g->act2[w]) & end_mask;
      if (m) {
        const int base = w << 6;
        while (m) {
          int bit = __builtin_ctzll(m);
          m &= m - 1;
          int i = base + bit;
          const double w1v = g->w1[i], w2v = g->w2[i];
          if (!(w1v > 0.0 && w2v > 0.0)) continue;
          const unsigned c1 = g->c1[i], c2 = g->c2[i];
          const uint64_t lo = (1ULL << bit) - 1ULL;
          const double *f1 = ((v1w >> bit) & 1ULL) ? (g->v1 + (iv1 + __builtin_popcountll(v1w & lo)) * nc) : NULL;
          const double *f2 = ((v2w >> bit) & 1ULL) ? (g->v2 + (iv2 + __builtin_popcountll(v2w & lo)) * nc) : NULL;
          const int k = i - start;
          wout[k] = w1v * w2v;
          double piece;
          if (g->dist) {
            if (c1 != 127 && c2 != 127) {
              piece = g->dist[c1 * 20 + c2];
            } else if (g->cd2 && c1 != 127) {
              piece = g->cd2[(size_t)i * nc + c1];
            } else {
              const double *a = f1 ? f1 : g->code_freq + c1 * 20;
              const double *b = f2 ? f2 : g->code_freq + c2 * 20;
              ga[ng] = a; gb[ng] = b; gi[ng] = k; ng++;
              piece = 0.0;
            }
          } else {
            if (c1 != 127) {
              if (c2 != 127) piece = (c1 == c2) ? 0.0 : 1.0;
              else piece = 1.0 - f2[c1];
            } else if (c2 != 127) {
              piece = 1.0 - f1[c2];
            } else {
              ga[ng] = f1; gb[ng] = f2; gi[ng] = k; ng++;
              piece = 0.0;
            }
          }
          pout[k] = piece;
          if (ng == 4) {
            pd_dot4_avx2(nc, ga, gb, e, res);
            for (int q = 0; q < 4; q++) pout[gi[q]] = res[q];
            ng = 0;
          }
        }
      }
      iv1 += __builtin_popcountll(v1w);
      iv2 += __builtin_popcountll(v2w);
    }
    for (int q = 0; q < ng; q++) pout[gi[q]] = pd_dot_scalar(nc, ga[q], gb[q], e);
    used[0] = iv1;
    used[1] = iv2;
    return;
  }
  for (int i = start; i < end; i++) {
    const double w1 = g->w1[i], w2 = g->w2[i];
    const unsigned c1 = g->c1[i], c2 = g->c2[i];
    const double *f1 = NULL, *f2 = NULL;
    if (w1 > 0.0 && c1 == 127) f1 = g->v1 + (iv1++) * nc;
    if (w2 > 0.0 && c2 == 127) f2 = g->v2 + (iv2++) * nc;
    const int k = i - start;
    if (!(w1 > 0.0 && w2 > 0.0)) {
      wout[k] = 0.0;
      continue;
    }
    wout[k] = w1 * w2;
    double piece;
    if (g->dist) {
      if (c1 != 127 && c2 != 127) {
        piece = g->dist[c1 * 20 + c2];
      } else if (g->cd2 && c1 != 127) {
        piece = g->cd2[(size_t)i * nc + c1];
      } else {
        const double *a = f1 ? f1 : g->code_freq + c1 * 20;
        const double *b = f2 ? f2 : g->code_freq + c2 * 20;
        ga[ng] = a; gb[ng] = b; gi[ng] = k; ng++;
        piece = 0.0;
      }
    } else {
      if (c1 != 127) {
        if (c2 != 127) piece = (c1 == c2) ? 0.0 : 1.0;
        else piece = 1.0 - f2[c1];
      } else if (c2 != 127) {
        piece = 1.0 - f1[c2];
      } else {
        ga[ng] = f1; gb[ng] = f2; gi[ng] = k; ng++;
        piece = 0.0;
      }
    }
    pout[k] = piece;
    if (ng == 4) {
      pd_dot4_avx2(nc, ga, gb, e, res);
      for (int q = 0; q < 4; q++) pout[gi[q]] = res[q];
      ng = 0;
    }
  }
  for (int q = 0; q < ng; q++) pout[gi[q]] = pd_dot_scalar(nc, ga[q], gb[q], e);
  used[0] = iv1;
  used[1] = iv2;
}
#endif

static void pd_pieces_scalar(const ft_pd_args *g, int start, int end, double *wout, double *pout, long long *used) {
  const int nc = g->nc;
  const double *e = g->dist ? g->eigenval : NULL;
  long long iv1 = 0, iv2 = 0;
  for (int i = start; i < end; i++) {
    const double w1 = g->w1[i], w2 = g->w2[i];
    const unsigned c1 = g->c1[i], c2 = g->c2[i];
    const double *f1 = NULL, *f2 = NULL;
    if (w1 > 0.0 && c1 == 127) f1 = g->v1 + (iv1++) * nc;
    if (w2 > 0.0 && c2 == 127) f2 = g->v2 + (iv2++) * nc;
    const int k = i - start;
    if (!(w1 > 0.0 && w2 > 0.0)) {
      wout[k] = 0.0;
      continue;
    }
    wout[k] = w1 * w2;
    double piece;
    if (g->dist) {
      if (c1 != 127 && c2 != 127) piece = g->dist[c1 * 20 + c2];
      else if (g->cd2 && c1 != 127) piece = g->cd2[(size_t)i * nc + c1];
      else {
        const double *a = f1 ? f1 : g->code_freq + c1 * 20;
        const double *b = f2 ? f2 : g->code_freq + c2 * 20;
        piece = pd_dot_scalar(nc, a, b, e);
      }
    } else {
      if (c1 != 127) {
        if (c2 != 127) piece = (c1 == c2) ? 0.0 : 1.0;
        else piece = 1.0 - f2[c1];
      } else if (c2 != 127) {
        piece = 1.0 - f1[c2];
      } else {
        piece = pd_dot_scalar(nc, f1, f2, e);
      }
    }
    pout[k] = piece;
  }
  used[0] = iv1;
  used[1] = iv2;
}

/* Pieces for positions [start,end): wout[i-start] = w1*w2 (or 0 if the
   position does not contribute), pout[i-start] = piece.
   used[0..1] = vectors consumed from p1 / p2. */
void ft_pd_pieces(const ft_pd_args *g, int start, int end, double *wout, double *pout, long long *used) {
#if FT_X86
  if (ft_simd_level() >= 1) {
    pd_pieces_avx2(g, start, end, wout, pout, used);
    return;
  }
#endif
  pd_pieces_scalar(g, start, end, wout, pout, used);
}

/* Sequential fold (upstream order). */
void ft_pd_fold(int n, const double *w, const double *p, double *top, double *denom) {
  double t = *top, d = *denom;
  for (int i = 0; i < n; i++) {
    if (w[i] > 0.0) {
      d += w[i];
      t += w[i] * p[i];
    }
  }
  *top = t;
  *denom = d;
}

#if FT_X86
__attribute__((target("avx2,popcnt")))
static void profile_dist_masked_avx2(const ft_pd_args *g, int n, double *top, double *denom, long long *used) {
  const int nc = g->nc;
  const double *e = g->dist ? g->eigenval : NULL;
  double wbuf[256], pbuf[256];
  const double *ga[4], *gb[4];
  int gi[4];
  int ng = 0, na = 0;
  double res[4];
  double t = 0.0, d = 0.0;
  long long iv1 = 0, iv2 = 0;
  const int nw = (n + 63) >> 6;
  for (int w = 0; w < nw; w++) {
    const uint64_t end_mask = (w + 1 == nw && (n & 63)) ? ((1ULL << (n & 63)) - 1ULL) : ~0ULL;
    const uint64_t v1w = g->vec1[w] & end_mask, v2w = g->vec2[w] & end_mask;
    uint64_t m = (g->act1[w] & g->act2[w]) & end_mask;
    if (m) {
      const int base = w << 6;
      while (m) {
        int bit = __builtin_ctzll(m);
        m &= m - 1;
        int i = base + bit;
        const double w1v = g->w1[i], w2v = g->w2[i];
        if (!(w1v > 0.0 && w2v > 0.0)) continue;
        const unsigned c1 = g->c1[i], c2 = g->c2[i];
        const uint64_t lo = (1ULL << bit) - 1ULL;
        const double *f1 = ((v1w >> bit) & 1ULL) ? (g->v1 + (iv1 + __builtin_popcountll(v1w & lo)) * nc) : NULL;
        const double *f2 = ((v2w >> bit) & 1ULL) ? (g->v2 + (iv2 + __builtin_popcountll(v2w & lo)) * nc) : NULL;
        wbuf[na] = w1v * w2v;
        double piece;
        if (g->dist) {
          if (c1 != 127 && c2 != 127) {
            piece = g->dist[c1 * 20 + c2];
          } else if (g->cd2 && c1 != 127) {
            piece = g->cd2[(size_t)i * nc + c1];
          } else {
            const double *a = f1 ? f1 : g->code_freq + c1 * 20;
            const double *b = f2 ? f2 : g->code_freq + c2 * 20;
            ga[ng] = a; gb[ng] = b; gi[ng] = na; ng++;
            piece = 0.0;
          }
        } else {
          if (c1 != 127) {
            if (c2 != 127) piece = (c1 == c2) ? 0.0 : 1.0;
            else piece = 1.0 - f2[c1];
          } else if (c2 != 127) {
            piece = 1.0 - f1[c2];
          } else {
            ga[ng] = f1; gb[ng] = f2; gi[ng] = na; ng++;
            piece = 0.0;
          }
        }
        pbuf[na] = piece;
        na++;
        if (ng == 4) {
          pd_dot4_avx2(nc, ga, gb, e, res);
          for (int q = 0; q < 4; q++) pbuf[gi[q]] = res[q];
          ng = 0;
        }
        if (na == 256) {
          for (int q = 0; q < ng; q++) pbuf[gi[q]] = pd_dot_scalar(nc, ga[q], gb[q], e);
          ng = 0;
          for (int q = 0; q < 256; q++) {
            d += wbuf[q];
            t += wbuf[q] * pbuf[q];
          }
          na = 0;
        }
      }
    }
    iv1 += __builtin_popcountll(v1w);
    iv2 += __builtin_popcountll(v2w);
  }
  for (int q = 0; q < ng; q++) pbuf[gi[q]] = pd_dot_scalar(nc, ga[q], gb[q], e);
  for (int q = 0; q < na; q++) {
    d += wbuf[q];
    t += wbuf[q] * pbuf[q];
  }
  *top = t;
  *denom = d;
  used[0] = iv1;
  used[1] = iv2;
}
#endif

/* Whole-profile serial ProfileDist: returns top/denom and vectors used. */
void ft_profile_dist(const ft_pd_args *g, int n, double *top, double *denom, long long *used) {
#if FT_X86
  if (g->act1 && g->act2 && ft_simd_level() >= 1) {
    profile_dist_masked_avx2(g, n, top, denom, used);
    return;
  }
#endif
  double wbuf[256], pbuf[256];
  ft_pd_args h = *g;
  double t = 0.0, d = 0.0;
  long long u1 = 0, u2 = 0;
  for (int s = 0; s < n; s += 256) {
    int e = s + 256 < n ? s + 256 : n;
    long long u[2];
    h.v1 = g->v1 + u1 * g->nc;
    h.v2 = g->v2 + u2 * g->nc;
    ft_pd_pieces(&h, s, e, wbuf, pbuf, u);
    u1 += u[0];
    u2 += u[1];
    ft_pd_fold(e - s, wbuf, pbuf, &t, &d);
  }
  *top = t;
  *denom = d;
  used[0] = u1;
  used[1] = u2;
}

/* ======================================================================== */
/* AverageProfile: vector part                                                */
/* ======================================================================== */
typedef struct {
  int nc;
  const double *w1, *w2;
  const unsigned char *c1, *c2;
  const double *v1, *v2;       /* at first vector of the range */
  const double *wo;
  const unsigned char *co;
  double *vo;                  /* at first out vector of the range */
  double bw;                   /* bionjWeight */
  const double *code_freq;     /* dmat codeFreq [20][20], or NULL (no matrix) */
  const double *eigentot;      /* NULL if no matrix */
  double tol;                  /* fPostTotalTolerance */
  const uint64_t *vec1, *vec2, *vec_o;
} ft_avg_args;

static inline void add_mult(double *f, const double *a, double w, int nc) {
  for (int k = 0; k < nc; k++) f[k] += a[k] * w;
}

static inline void avg_finish(double *f, double total, const ft_avg_args *g) {
  const int nc = g->nc;
  if (total > g->tol) {
    double inv = 1.0 / total;
    for (int k = 0; k < nc; k++) f[k] *= inv;
  } else if (g->code_freq == NULL) {
    for (int k = 0; k < nc; k++) f[k] = 1.0 / (double)nc;
  } else {
    for (int k = 0; k < nc; k++) f[k] = g->code_freq[k]; /* codeFreq[0] */
  }
}

static inline double avg_total_scalar(const double *f, const double *et, int nc) {
  double t = 0.0;
  if (et) for (int k = 0; k < nc; k++) t += f[k] * et[k];
  else for (int k = 0; k < nc; k++) t += f[k];
  return t;
}

#if FT_X86
__attribute__((target("avx2"), always_inline))
static inline void avg_total4_avx2(int nc, double *const *f, const double *et, double *out) {
  __m256d acc = _mm256_setzero_pd();
  for (int j = 0; j < nc; j += 4) {
    __m256d p0 = _mm256_loadu_pd(f[0] + j), p1 = _mm256_loadu_pd(f[1] + j),
            p2 = _mm256_loadu_pd(f[2] + j), p3 = _mm256_loadu_pd(f[3] + j);
    if (et) {
      __m256d ev = _mm256_loadu_pd(et + j);
      p0 = _mm256_mul_pd(p0, ev); p1 = _mm256_mul_pd(p1, ev);
      p2 = _mm256_mul_pd(p2, ev); p3 = _mm256_mul_pd(p3, ev);
    }
    transpose4(&p0, &p1, &p2, &p3);
    acc = _mm256_add_pd(acc, p0);
    acc = _mm256_add_pd(acc, p1);
    acc = _mm256_add_pd(acc, p2);
    acc = _mm256_add_pd(acc, p3);
  }
  _mm256_storeu_pd(out, acc);
}
#endif

#if FT_X86
__attribute__((target("avx2,popcnt")))
static void avg_vectors_avx2(const ft_avg_args *g, int start, int end, long long *used) {
  const int nc = g->nc;
  long long iv1 = 0, iv2 = 0, ivo = 0;
  const double w1f = g->bw, w2f = 1.0 - g->bw;
  double *grp[4];
  int ng = 0;
  double res[4];
  if (g->vec1 && g->vec2 && g->vec_o && (start & 63) == 0) {
    const int w0 = start >> 6, w1 = (end + 63) >> 6;
    for (int w = w0; w < w1; w++) {
      const uint64_t end_mask = (w + 1 == w1 && (end & 63)) ? ((1ULL << (end & 63)) - 1ULL) : ~0ULL;
      const uint64_t v1w = g->vec1[w] & end_mask, v2w = g->vec2[w] & end_mask;
      uint64_t mo = g->vec_o[w] & end_mask;
      if (mo) {
        const int base = w << 6;
        while (mo) {
          int bit = __builtin_ctzll(mo);
          mo &= mo - 1;
          int i = base + bit;
          const double w1v = g->w1[i], w2v = g->w2[i];
          const unsigned c1 = g->c1[i], c2 = g->c2[i];
          const uint64_t lo = (1ULL << bit) - 1ULL;
          const double *f1 = ((v1w >> bit) & 1ULL) ? (g->v1 + (iv1 + __builtin_popcountll(v1w & lo)) * nc) : NULL;
          const double *f2 = ((v2w >> bit) & 1ULL) ? (g->v2 + (iv2 + __builtin_popcountll(v2w & lo)) * nc) : NULL;
          double *f = g->vo + (ivo++) * nc;
          for (int k = 0; k < nc; k++) f[k] = 0.0;
          if (w1v > 0.0) {
            double wt = w1v * w1f;
            if (f1) add_mult(f, f1, wt, nc);
            else if (g->code_freq) add_mult(f, g->code_freq + c1 * 20, wt, nc);
            else f[c1] += wt;
          }
          if (w2v > 0.0) {
            double wt = w2v * w2f;
            if (f2) add_mult(f, f2, wt, nc);
            else if (g->code_freq) add_mult(f, g->code_freq + c2 * 20, wt, nc);
            else f[c2] += wt;
          }
          grp[ng++] = f;
          if (ng == 4) {
            avg_total4_avx2(nc, grp, g->eigentot, res);
            for (int q = 0; q < 4; q++) avg_finish(grp[q], res[q], g);
            ng = 0;
          }
        }
      }
      iv1 += __builtin_popcountll(v1w);
      iv2 += __builtin_popcountll(v2w);
    }
    for (int q = 0; q < ng; q++) avg_finish(grp[q], avg_total_scalar(grp[q], g->eigentot, nc), g);
    used[0] = iv1;
    used[1] = iv2;
    used[2] = ivo;
    return;
  }
  for (int i = start; i < end; i++) {
    const double w1 = g->w1[i], w2 = g->w2[i];
    const unsigned c1 = g->c1[i], c2 = g->c2[i];
    const double *f1 = NULL, *f2 = NULL;
    if (w1 > 0.0 && c1 == 127) f1 = g->v1 + (iv1++) * nc;
    if (w2 > 0.0 && c2 == 127) f2 = g->v2 + (iv2++) * nc;
    if (!(g->wo[i] > 0.0 && g->co[i] == 127)) continue;
    double *f = g->vo + (ivo++) * nc;
    for (int k = 0; k < nc; k++) f[k] = 0.0;
    if (w1 > 0.0) {
      double w = w1 * w1f;
      if (f1) add_mult(f, f1, w, nc);
      else if (g->code_freq) add_mult(f, g->code_freq + c1 * 20, w, nc);
      else f[c1] += w;
    }
    if (w2 > 0.0) {
      double w = w2 * w2f;
      if (f2) add_mult(f, f2, w, nc);
      else if (g->code_freq) add_mult(f, g->code_freq + c2 * 20, w, nc);
      else f[c2] += w;
    }
    grp[ng++] = f;
    if (ng == 4) {
      avg_total4_avx2(nc, grp, g->eigentot, res);
      for (int q = 0; q < 4; q++) avg_finish(grp[q], res[q], g);
      ng = 0;
    }
  }
  for (int q = 0; q < ng; q++) avg_finish(grp[q], avg_total_scalar(grp[q], g->eigentot, nc), g);
  used[0] = iv1;
  used[1] = iv2;
  used[2] = ivo;
}
#endif

static void avg_vectors_scalar(const ft_avg_args *g, int start, int end, long long *used) {
  const int nc = g->nc;
  long long iv1 = 0, iv2 = 0, ivo = 0;
  const double w1f = g->bw, w2f = 1.0 - g->bw;
  for (int i = start; i < end; i++) {
    const double w1 = g->w1[i], w2 = g->w2[i];
    const unsigned c1 = g->c1[i], c2 = g->c2[i];
    const double *f1 = NULL, *f2 = NULL;
    if (w1 > 0.0 && c1 == 127) f1 = g->v1 + (iv1++) * nc;
    if (w2 > 0.0 && c2 == 127) f2 = g->v2 + (iv2++) * nc;
    if (!(g->wo[i] > 0.0 && g->co[i] == 127)) continue;
    double *f = g->vo + (ivo++) * nc;
    for (int k = 0; k < nc; k++) f[k] = 0.0;
    if (w1 > 0.0) {
      double w = w1 * w1f;
      if (f1) add_mult(f, f1, w, nc);
      else if (g->code_freq) add_mult(f, g->code_freq + c1 * 20, w, nc);
      else f[c1] += w;
    }
    if (w2 > 0.0) {
      double w = w2 * w2f;
      if (f2) add_mult(f, f2, w, nc);
      else if (g->code_freq) add_mult(f, g->code_freq + c2 * 20, w, nc);
      else f[c2] += w;
    }
    avg_finish(f, avg_total_scalar(f, g->eigentot, nc), g);
  }
  used[0] = iv1;
  used[1] = iv2;
  used[2] = ivo;
}

void ft_avg_vectors(const ft_avg_args *g, int start, int end, long long *used) {
#if FT_X86
  if (ft_simd_level() >= 1) {
    avg_vectors_avx2(g, start, end, used);
    return;
  }
#endif
  avg_vectors_scalar(g, start, end, used);
}

/* ======================================================================== */
/* PairLogLk, Jukes-Cantor (4 states, no transition matrix)                   */
/* ======================================================================== */
typedef struct {
  const double *wa, *wb;
  const unsigned char *ca, *cb;
  const double *va, *vb;        /* at the first vector of the range */
  const double *psame, *pdiff;  /* per rate category */
  const unsigned int *ratecat;
} ft_jc_args;

static inline double jc_vv(const double *fa, const double *fb, double ps, double pd) {
  double lk = 0.0;
  for (int j = 0; j < 4; j++) lk += fb[j] * (fa[j] * ps + (1.0 - fa[j]) * pd);
  return lk;
}

#if FT_X86
__attribute__((target("avx2"), always_inline))
static inline void jc_vv4_avx2(const double *const *fa, const double *const *fb, const double *ps,
                               const double *pd, double *out) {
  __m256d a0 = _mm256_loadu_pd(fa[0]), a1 = _mm256_loadu_pd(fa[1]), a2 = _mm256_loadu_pd(fa[2]), a3 = _mm256_loadu_pd(fa[3]);
  __m256d b0 = _mm256_loadu_pd(fb[0]), b1 = _mm256_loadu_pd(fb[1]), b2 = _mm256_loadu_pd(fb[2]), b3 = _mm256_loadu_pd(fb[3]);
  transpose4(&a0, &a1, &a2, &a3);
  transpose4(&b0, &b1, &b2, &b3);
  const __m256d PS = _mm256_loadu_pd(ps), PD = _mm256_loadu_pd(pd), one = _mm256_set1_pd(1.0);
  __m256d acc = _mm256_setzero_pd();
#define JCSTEP(A, B) acc = _mm256_add_pd(acc, _mm256_mul_pd(B, _mm256_add_pd(_mm256_mul_pd(A, PS), _mm256_mul_pd(_mm256_sub_pd(one, A), PD))))
  JCSTEP(a0, b0);
  JCSTEP(a1, b1);
  JCSTEP(a2, b2);
  JCSTEP(a3, b3);
#undef JCSTEP
  _mm256_storeu_pd(out, acc);
}

__attribute__((target("avx2")))
static long long lk_jc_range_avx2(const ft_jc_args *g, int start, int end, double *lk_out, double *site_lk) {
  long long iva = 0, ivb = 0;
  const double *ga[4], *gb[4];
  double gps[4], gpd[4], res[4];
  int gpos[4];
  int ng = 0;
  for (int i = start; i < end; i++) {
    const double wa = g->wa[i], wb = g->wb[i];
    const unsigned ca = g->ca[i], cb = g->cb[i];
    const unsigned r = g->ratecat[i];
    const double ps = g->psame[r], pd = g->pdiff[r];
    const double *fa = NULL, *fb = NULL;
    if (wa > 0.0 && ca == 127) fa = g->va + (iva++) * 4;
    if (wb > 0.0 && cb == 127) fb = g->vb + (ivb++) * 4;
    double lk;
    if (fa && fb) {
      ga[ng] = fa; gb[ng] = fb; gps[ng] = ps; gpd[ng] = pd; gpos[ng] = i; ng++;
      if (ng == 4) {
        jc_vv4_avx2(ga, gb, gps, gpd, res);
        for (int q = 0; q < 4; q++) {
          lk_out[gpos[q]] = res[q];
          if (site_lk) site_lk[gpos[q]] *= res[q];
        }
        ng = 0;
      }
      continue;
    } else if (!fa && !fb) {
      if (ca == 127 || cb == 127) lk = 0.25;
      else if (ca == cb) lk = ps * wa * wb + 0.25 * (1.0 - wa * wb);
      else lk = pd * wa * wb + 0.25 * (1.0 - wa * wb);
    } else if (!fa) {
      lk = (ca == 127) ? 0.25 : wa * (pd + fb[ca] * (ps - pd)) + (1.0 - wa) * 0.25;
    } else {
      lk = (cb == 127) ? 0.25 : wb * (pd + fa[cb] * (ps - pd)) + (1.0 - wb) * 0.25;
    }
    lk_out[i] = lk;
    if (site_lk) site_lk[i] *= lk;
  }
  for (int q = 0; q < ng; q++) {
    double v = jc_vv(ga[q], gb[q], gps[q], gpd[q]);
    lk_out[gpos[q]] = v;
    if (site_lk) site_lk[gpos[q]] *= v;
  }
  return iva | (ivb << 32);
}

__attribute__((target("avx2")))
static double lk_jc_serial_avx2(const ft_jc_args *g, int start, int end, double *site_lk, long long *used_out) {
  long long iva = 0, ivb = 0;
  double lk = 1.0, loglk = 0.0;
  double lkb[256];
  for (int blk = start; blk < end; blk += 256) {
    int bend = blk + 256 < end ? blk + 256 : end;
    int bn = bend - blk;
    const double *ga[4], *gb[4];
    double gps[4], gpd[4], res[4];
    int gpos[4];
    int ng = 0;
    for (int i = blk; i < bend; i++) {
      const double wa = g->wa[i], wb = g->wb[i];
      const unsigned ca = g->ca[i], cb = g->cb[i];
      const unsigned r = g->ratecat[i];
      const double ps = g->psame[r], pd = g->pdiff[r];
      const double *fa = NULL, *fb = NULL;
      if (wa > 0.0 && ca == 127) fa = g->va + (iva++) * 4;
      if (wb > 0.0 && cb == 127) fb = g->vb + (ivb++) * 4;
      double v;
      if (fa && fb) {
        ga[ng] = fa; gb[ng] = fb; gps[ng] = ps; gpd[ng] = pd; gpos[ng] = i - blk; ng++;
        if (ng == 4) {
          jc_vv4_avx2(ga, gb, gps, gpd, res);
          for (int q = 0; q < 4; q++) {
            lkb[gpos[q]] = res[q];
            if (site_lk) site_lk[blk + gpos[q]] *= res[q];
          }
          ng = 0;
        }
        continue;
      } else if (!fa && !fb) {
        if (ca == 127 || cb == 127) v = 0.25;
        else if (ca == cb) v = ps * wa * wb + 0.25 * (1.0 - wa * wb);
        else v = pd * wa * wb + 0.25 * (1.0 - wa * wb);
      } else if (!fa) {
        v = (ca == 127) ? 0.25 : wa * (pd + fb[ca] * (ps - pd)) + (1.0 - wa) * 0.25;
      } else {
        v = (cb == 127) ? 0.25 : wb * (pd + fa[cb] * (ps - pd)) + (1.0 - wb) * 0.25;
      }
      lkb[i - blk] = v;
      if (site_lk) site_lk[i] *= v;
    }
    for (int q = 0; q < ng; q++) {
      double v = jc_vv(ga[q], gb[q], gps[q], gpd[q]);
      lkb[gpos[q]] = v;
      if (site_lk) site_lk[blk + gpos[q]] *= v;
    }
    for (int k = 0; k < bn; k++) {
      double l = lkb[k];
      if (!(l > 0.0)) return __builtin_nan("");
      lk *= l;
      while (lk < 1.0e-4) { lk *= 1.0e4; loglk -= 9.21034037197618; }
    }
  }
  *used_out = iva | (ivb << 32);
  return loglk + __builtin_log(lk);
}
#endif

static long long lk_jc_range_scalar(const ft_jc_args *g, int start, int end, double *lk_out, double *site_lk) {
  long long iva = 0, ivb = 0;
  for (int i = start; i < end; i++) {
    const double wa = g->wa[i], wb = g->wb[i];
    const unsigned ca = g->ca[i], cb = g->cb[i];
    const unsigned r = g->ratecat[i];
    const double ps = g->psame[r], pd = g->pdiff[r];
    const double *fa = NULL, *fb = NULL;
    if (wa > 0.0 && ca == 127) fa = g->va + (iva++) * 4;
    if (wb > 0.0 && cb == 127) fb = g->vb + (ivb++) * 4;
    double lk;
    if (fa && fb) lk = jc_vv(fa, fb, ps, pd);
    else if (!fa && !fb) {
      if (ca == 127 || cb == 127) lk = 0.25;
      else if (ca == cb) lk = ps * wa * wb + 0.25 * (1.0 - wa * wb);
      else lk = pd * wa * wb + 0.25 * (1.0 - wa * wb);
    } else if (!fa) {
      lk = (ca == 127) ? 0.25 : wa * (pd + fb[ca] * (ps - pd)) + (1.0 - wa) * 0.25;
    } else {
      lk = (cb == 127) ? 0.25 : wb * (pd + fa[cb] * (ps - pd)) + (1.0 - wb) * 0.25;
    }
    lk_out[i] = lk;
    if (site_lk) site_lk[i] *= lk;
  }
  return iva | (ivb << 32);
}

static double lk_jc_serial_scalar(const ft_jc_args *g, int start, int end, double *site_lk, long long *used_out) {
  long long iva = 0, ivb = 0;
  double lk = 1.0, loglk = 0.0;
  for (int i = start; i < end; i++) {
    const double wa = g->wa[i], wb = g->wb[i];
    const unsigned ca = g->ca[i], cb = g->cb[i];
    const unsigned r = g->ratecat[i];
    const double ps = g->psame[r], pd = g->pdiff[r];
    const double *fa = NULL, *fb = NULL;
    if (wa > 0.0 && ca == 127) fa = g->va + (iva++) * 4;
    if (wb > 0.0 && cb == 127) fb = g->vb + (ivb++) * 4;
    double l;
    if (fa && fb) l = jc_vv(fa, fb, ps, pd);
    else if (!fa && !fb) {
      if (ca == 127 || cb == 127) l = 0.25;
      else if (ca == cb) l = ps * wa * wb + 0.25 * (1.0 - wa * wb);
      else l = pd * wa * wb + 0.25 * (1.0 - wa * wb);
    } else if (!fa) {
      l = (ca == 127) ? 0.25 : wa * (pd + fb[ca] * (ps - pd)) + (1.0 - wa) * 0.25;
    } else {
      l = (cb == 127) ? 0.25 : wb * (pd + fa[cb] * (ps - pd)) + (1.0 - wb) * 0.25;
    }
    if (!(l > 0.0)) return __builtin_nan("");
    lk *= l;
    while (lk < 1.0e-4) { lk *= 1.0e4; loglk -= 9.21034037197618; }
    if (site_lk) site_lk[i] *= l;
  }
  *used_out = iva | (ivb << 32);
  return loglk + __builtin_log(lk);
}

long long ft_lk_jc_range(const ft_jc_args *g, int start, int end, double *lk_out, double *site_lk) {
#if FT_X86
  if (ft_simd_level() >= 1) return lk_jc_range_avx2(g, start, end, lk_out, site_lk);
#endif
  return lk_jc_range_scalar(g, start, end, lk_out, site_lk);
}

double ft_lk_jc_serial(const ft_jc_args *g, int start, int end, double *site_lk, long long *used_out) {
#if FT_X86
  if (ft_simd_level() >= 1) return lk_jc_serial_avx2(g, start, end, site_lk, used_out);
#endif
  return lk_jc_serial_scalar(g, start, end, site_lk, used_out);
}

/* ======================================================================== */
/* Fused PosteriorProfile kernels (AA exact, NT matrix, JC)                   */
/* ======================================================================== */
typedef struct {
  const double *w1, *w2;
  const unsigned char *c1, *c2;
  const double *v1, *v2;       /* at first vector of the range */
  double *wo;
  unsigned char *co;
  double *vo;                  /* at first output vector of the range */
  const unsigned int *ratecat;
  const double *expeigen1;     /* [nRateCats][nc] */
  const double *expeigen2;     /* [nRateCats][nc] */
  const double *code_freq;     /* [128][20] */
  const double *statinv;       /* [20] */
  const double *eigeninv_t;    /* [4][20] (only NT mat) */
  const double *cf_t;          /* 20xLD (only AA) */
  const double *ei_t;          /* 20xLD (only AA) */
  double tol;
  const uint64_t *act1, *act2;
  const uint64_t *vec1, *vec2;
} ft_post_mat_args;

typedef struct {
  const double *w1, *w2;
  const unsigned char *c1, *c2;
  const double *v1, *v2;
  double *wo;
  unsigned char *co;
  double *vo;
  const unsigned int *ratecat;
  const double *psame1, *pdiff1;
  const double *psame2, *pdiff2;
} ft_post_jc_args;

static int post_aa_range_scalar(const ft_post_mat_args *g, int start, int end, long long *used) {
  const double *fgap = g->code_freq + 127 * 20;
  long long iv1 = 0, iv2 = 0, ivo = 0;
  double f1mix[20], f2mix[20], fm1[20], fm2[20];
  if (g->act1 && g->act2 && (start & 63) == 0) {
    const int w0 = start >> 6, w1 = (end + 63) >> 6;
    for (int w = w0; w < w1; w++) {
      const uint64_t end_mask = (w + 1 == w1 && (end & 63)) ? ((1ULL << (end & 63)) - 1ULL) : ~0ULL;
      uint64_t m = (g->act1[w] | g->act2[w]) & end_mask;
      if (!m) continue;
      const uint64_t v1w = g->vec1[w], v2w = g->vec2[w];
      const int base = w << 6;
      while (m) {
        int bit = __builtin_ctzll(m);
        m &= m - 1;
        int i = base + bit;
        g->wo[i] = 1.0;
        const unsigned int r = g->ratecat[i];
        const double *e1 = g->expeigen1 + (size_t)r * 20;
        const double *e2 = g->expeigen2 + (size_t)r * 20;
        const double *f1, *f2;
        if ((v1w >> bit) & 1ULL) f1 = g->v1 + (iv1++) * 20;
        else {
          double w1v = g->w1[i];
          const double *base1 = g->code_freq + (size_t)g->c1[i] * 20;
          if (w1v > 0.0 && w1v < 1.0) {
            for (int j = 0; j < 20; j++) f1mix[j] = w1v * base1[j] + (1.0 - w1v) * fgap[j];
            f1 = f1mix;
          } else f1 = base1;
        }
        if ((v2w >> bit) & 1ULL) f2 = g->v2 + (iv2++) * 20;
        else {
          double w2v = g->w2[i];
          const double *base2 = g->code_freq + (size_t)g->c2[i] * 20;
          if (w2v > 0.0 && w2v < 1.0) {
            for (int j = 0; j < 20; j++) f2mix[j] = w2v * base2[j] + (1.0 - w2v) * fgap[j];
            f2 = f2mix;
          } else f2 = base2;
        }
        for (int j = 0; j < 20; j++) {
          fm1[j] = f1[j] * e1[j];
          fm2[j] = f2[j] * e2[j];
        }
        int fail = post_aa_scalar(1, fm1, fm2, g->cf_t, g->statinv, g->ei_t, g->tol, g->vo + ivo * 20);
        if (fail) return i + 1;
        ivo++;
      }
    }
    used[0] = iv1;
    used[1] = iv2;
    used[2] = ivo;
    return 0;
  }
  for (int i = start; i < end; i++) {
    double w1 = g->w1[i], w2 = g->w2[i];
    unsigned char c1 = g->c1[i], c2 = g->c2[i];
    if (c1 == 127 && c2 == 127 && w1 == 0.0 && w2 == 0.0) {
      g->wo[i] = 0.0;
      continue;
    }
    const unsigned int r = g->ratecat[i];
    const double *e1 = g->expeigen1 + (size_t)r * 20;
    const double *e2 = g->expeigen2 + (size_t)r * 20;
    const double *f1, *f2;
    if (w1 > 0.0 && c1 == 127) f1 = g->v1 + (iv1++) * 20;
    else {
      const double *base = g->code_freq + (size_t)c1 * 20;
      if (w1 > 0.0 && w1 < 1.0) {
        for (int j = 0; j < 20; j++) f1mix[j] = w1 * base[j] + (1.0 - w1) * fgap[j];
        f1 = f1mix;
      } else f1 = base;
    }
    if (w2 > 0.0 && c2 == 127) f2 = g->v2 + (iv2++) * 20;
    else {
      const double *base = g->code_freq + (size_t)c2 * 20;
      if (w2 > 0.0 && w2 < 1.0) {
        for (int j = 0; j < 20; j++) f2mix[j] = w2 * base[j] + (1.0 - w2) * fgap[j];
        f2 = f2mix;
      } else f2 = base;
    }
    for (int j = 0; j < 20; j++) {
      fm1[j] = f1[j] * e1[j];
      fm2[j] = f2[j] * e2[j];
    }
    int fail = post_aa_scalar(1, fm1, fm2, g->cf_t, g->statinv, g->ei_t, g->tol, g->vo + ivo * 20);
    if (fail) return i + 1;
    ivo++;
  }
  used[0] = iv1;
  used[1] = iv2;
  used[2] = ivo;
  return 0;
}

#if FT_X86
#define POST_AA_BATCH 64

typedef struct {
  uint32_t gen;
  uint32_t tag1[20][21];
  uint32_t tag2[20][21];
  uint16_t slot1[20][21];
  uint16_t slot2[20][21];
  double pool1[420 * NC] __attribute__((aligned(32)));
  double pool2[420 * NC] __attribute__((aligned(32)));
} ft_post_memo;

static _Thread_local ft_post_memo g_post_memo;

__attribute__((target("avx2,popcnt")))
static int post_aa_range_avx2(const ft_post_mat_args *g, int start, int end, long long *used) {
  const double *fgap = g->code_freq + 127 * 20;
  const __m256d zero = _mm256_setzero_pd();
  long long iv1 = 0, iv2 = 0, ivo = 0;
  double f1mix[NC], f2mix[NC];
  double fm1_tmp[NC] __attribute__((aligned(32)));
  double fm2_tmp[NC] __attribute__((aligned(32)));
  double fPostBuf[2][NC] __attribute__((aligned(32)));
  double *out_ptr[2];
  int n_rot = 0;

  if (g->act1 && g->act2 && (start & 63) == 0) {
    ft_post_memo *memo = &g_post_memo;
    uint32_t gen = ++memo->gen;
    if (gen == 0) {
      memset(memo->tag1, 0, sizeof(memo->tag1));
      memset(memo->tag2, 0, sizeof(memo->tag2));
      gen = ++memo->gen;
    }
    uint16_t n_pool1 = 0, n_pool2 = 0;
    const int w0 = start >> 6, w1 = (end + 63) >> 6;
    for (int w = w0; w < w1; w++) {
      const uint64_t end_mask = (w + 1 == w1 && (end & 63)) ? ((1ULL << (end & 63)) - 1ULL) : ~0ULL;
      uint64_t m = (g->act1[w] | g->act2[w]) & end_mask;
      if (!m) continue;
      const uint64_t v1w = g->vec1[w], v2w = g->vec2[w];
      const int base = w << 6;
      while (m) {
        int bit = __builtin_ctzll(m);
        m &= m - 1;
        int i = base + bit;
        g->wo[i] = 1.0;
        const unsigned int r = g->ratecat[i];
        const double *e1 = g->expeigen1 + (size_t)r * NC;
        const double *e2 = g->expeigen2 + (size_t)r * NC;
        const double *x_ptr = NULL;
        const double *y_ptr = NULL;
        const double *f1 = NULL;
        const double *f2 = NULL;

        if ((v1w >> bit) & 1ULL) {
          f1 = g->v1 + (iv1++) * NC;
        } else {
          const double w1v = g->w1[i];
          const unsigned char c1 = g->c1[i];
          const double *base1 = g->code_freq + (size_t)c1 * NC;
          if (w1v > 0.0 && w1v < 1.0) {
            const double om1 = 1.0 - w1v;
            for (int j = 0; j < NC; j++) f1mix[j] = w1v * base1[j] + om1 * fgap[j];
            f1 = f1mix;
          } else if (r < 20 && (c1 < 20 || c1 == 127)) {
            const int key1 = (c1 < 20) ? (int)c1 : 20;
            if (memo->tag1[r][key1] == gen) {
              x_ptr = memo->pool1 + (size_t)memo->slot1[r][key1] * NC;
            } else {
              for (int j = 0; j < NC; j += 4) {
                _mm256_store_pd(fm1_tmp + j, _mm256_mul_pd(_mm256_loadu_pd(base1 + j), _mm256_loadu_pd(e1 + j)));
              }
              double *dst = memo->pool1 + (size_t)n_pool1 * NC;
              post_aa_cft_one_avx2(fm1_tmp, g->cf_t, dst);
              memo->slot1[r][key1] = n_pool1++;
              memo->tag1[r][key1] = gen;
              x_ptr = dst;
            }
          } else {
            f1 = base1;
          }
        }

        if ((v2w >> bit) & 1ULL) {
          f2 = g->v2 + (iv2++) * NC;
        } else {
          const double w2v = g->w2[i];
          const unsigned char c2 = g->c2[i];
          const double *base2 = g->code_freq + (size_t)c2 * NC;
          if (w2v > 0.0 && w2v < 1.0) {
            const double om2 = 1.0 - w2v;
            for (int j = 0; j < NC; j++) f2mix[j] = w2v * base2[j] + om2 * fgap[j];
            f2 = f2mix;
          } else if (r < 20 && (c2 < 20 || c2 == 127)) {
            const int key2 = (c2 < 20) ? (int)c2 : 20;
            if (memo->tag2[r][key2] == gen) {
              y_ptr = memo->pool2 + (size_t)memo->slot2[r][key2] * NC;
            } else {
              for (int j = 0; j < NC; j += 4) {
                _mm256_store_pd(fm2_tmp + j, _mm256_mul_pd(_mm256_loadu_pd(base2 + j), _mm256_loadu_pd(e2 + j)));
              }
              double *dst = memo->pool2 + (size_t)n_pool2 * NC;
              post_aa_cft_one_avx2(fm2_tmp, g->cf_t, dst);
              memo->slot2[r][key2] = n_pool2++;
              memo->tag2[r][key2] = gen;
              y_ptr = dst;
            }
          } else {
            f2 = base2;
          }
        }

        __m256d x0, x1, x2, x3, x4;
        __m256d y0, y1, y2, y3, y4;
        if (x_ptr && y_ptr) {
          x0 = _mm256_load_pd(x_ptr + 0);  x1 = _mm256_load_pd(x_ptr + 4);
          x2 = _mm256_load_pd(x_ptr + 8);  x3 = _mm256_load_pd(x_ptr + 12); x4 = _mm256_load_pd(x_ptr + 16);
          y0 = _mm256_load_pd(y_ptr + 0);  y1 = _mm256_load_pd(y_ptr + 4);
          y2 = _mm256_load_pd(y_ptr + 8);  y3 = _mm256_load_pd(y_ptr + 12); y4 = _mm256_load_pd(y_ptr + 16);
        } else if (y_ptr) {
          for (int j = 0; j < NC; j += 4) {
            _mm256_store_pd(fm1_tmp + j, _mm256_mul_pd(_mm256_loadu_pd(f1 + j), _mm256_loadu_pd(e1 + j)));
          }
          x0 = zero; x1 = zero; x2 = zero; x3 = zero; x4 = zero;
          for (int k = 0; k < NC; k++) {
            const double *row = g->cf_t + k * LD;
            __m256d ak = _mm256_broadcast_sd(fm1_tmp + k);
            x0 = _mm256_add_pd(x0, _mm256_mul_pd(ak, _mm256_loadu_pd(row + 0)));
            x1 = _mm256_add_pd(x1, _mm256_mul_pd(ak, _mm256_loadu_pd(row + 4)));
            x2 = _mm256_add_pd(x2, _mm256_mul_pd(ak, _mm256_loadu_pd(row + 8)));
            x3 = _mm256_add_pd(x3, _mm256_mul_pd(ak, _mm256_loadu_pd(row + 12)));
            x4 = _mm256_add_pd(x4, _mm256_mul_pd(ak, _mm256_loadu_pd(row + 16)));
          }
          y0 = _mm256_load_pd(y_ptr + 0);  y1 = _mm256_load_pd(y_ptr + 4);
          y2 = _mm256_load_pd(y_ptr + 8);  y3 = _mm256_load_pd(y_ptr + 12); y4 = _mm256_load_pd(y_ptr + 16);
        } else if (x_ptr) {
          for (int j = 0; j < NC; j += 4) {
            _mm256_store_pd(fm2_tmp + j, _mm256_mul_pd(_mm256_loadu_pd(f2 + j), _mm256_loadu_pd(e2 + j)));
          }
          y0 = zero; y1 = zero; y2 = zero; y3 = zero; y4 = zero;
          for (int k = 0; k < NC; k++) {
            const double *row = g->cf_t + k * LD;
            __m256d bk = _mm256_broadcast_sd(fm2_tmp + k);
            y0 = _mm256_add_pd(y0, _mm256_mul_pd(bk, _mm256_loadu_pd(row + 0)));
            y1 = _mm256_add_pd(y1, _mm256_mul_pd(bk, _mm256_loadu_pd(row + 4)));
            y2 = _mm256_add_pd(y2, _mm256_mul_pd(bk, _mm256_loadu_pd(row + 8)));
            y3 = _mm256_add_pd(y3, _mm256_mul_pd(bk, _mm256_loadu_pd(row + 12)));
            y4 = _mm256_add_pd(y4, _mm256_mul_pd(bk, _mm256_loadu_pd(row + 16)));
          }
          x0 = _mm256_load_pd(x_ptr + 0);  x1 = _mm256_load_pd(x_ptr + 4);
          x2 = _mm256_load_pd(x_ptr + 8);  x3 = _mm256_load_pd(x_ptr + 12); x4 = _mm256_load_pd(x_ptr + 16);
        } else {
          for (int j = 0; j < NC; j += 4) {
            _mm256_store_pd(fm1_tmp + j, _mm256_mul_pd(_mm256_loadu_pd(f1 + j), _mm256_loadu_pd(e1 + j)));
            _mm256_store_pd(fm2_tmp + j, _mm256_mul_pd(_mm256_loadu_pd(f2 + j), _mm256_loadu_pd(e2 + j)));
          }
          x0 = zero; x1 = zero; x2 = zero; x3 = zero; x4 = zero;
          y0 = zero; y1 = zero; y2 = zero; y3 = zero; y4 = zero;
          for (int k = 0; k < NC; k++) {
            const double *row = g->cf_t + k * LD;
            __m256d ak = _mm256_broadcast_sd(fm1_tmp + k);
            __m256d bk = _mm256_broadcast_sd(fm2_tmp + k);
            __m256d c;
            c = _mm256_loadu_pd(row + 0);  x0 = _mm256_add_pd(x0, _mm256_mul_pd(ak, c)); y0 = _mm256_add_pd(y0, _mm256_mul_pd(bk, c));
            c = _mm256_loadu_pd(row + 4);  x1 = _mm256_add_pd(x1, _mm256_mul_pd(ak, c)); y1 = _mm256_add_pd(y1, _mm256_mul_pd(bk, c));
            c = _mm256_loadu_pd(row + 8);  x2 = _mm256_add_pd(x2, _mm256_mul_pd(ak, c)); y2 = _mm256_add_pd(y2, _mm256_mul_pd(bk, c));
            c = _mm256_loadu_pd(row + 12); x3 = _mm256_add_pd(x3, _mm256_mul_pd(ak, c)); y3 = _mm256_add_pd(y3, _mm256_mul_pd(bk, c));
            c = _mm256_loadu_pd(row + 16); x4 = _mm256_add_pd(x4, _mm256_mul_pd(ak, c)); y4 = _mm256_add_pd(y4, _mm256_mul_pd(bk, c));
          }
        }

        if (!post_aa_finish_fpost_avx2(x0, x1, x2, x3, x4, y0, y1, y2, y3, y4, g->statinv, g->tol, fPostBuf[n_rot]))
          return i + 1;
        out_ptr[n_rot] = g->vo + (ivo++) * NC;
        n_rot++;
        if (n_rot == 2) {
          post_aa_rot2_avx2(fPostBuf[0], fPostBuf[1], g->ei_t, out_ptr[0], out_ptr[1]);
          n_rot = 0;
        }
      }
    }
    if (n_rot == 1) {
      post_aa_rot1_avx2(fPostBuf[0], g->ei_t, out_ptr[0]);
    }
    used[0] = iv1;
    used[1] = iv2;
    used[2] = ivo;
    return 0;
  }
  double fm1[POST_AA_BATCH * NC] __attribute__((aligned(32)));
  double fm2[POST_AA_BATCH * NC] __attribute__((aligned(32)));
  int first_pos[POST_AA_BATCH];
  int nb = 0;
  for (int i = start; i < end; i++) {
    double w1 = g->w1[i], w2 = g->w2[i];
    unsigned char c1 = g->c1[i], c2 = g->c2[i];
    if (c1 == 127 && c2 == 127 && w1 == 0.0 && w2 == 0.0) {
      g->wo[i] = 0.0;
      continue;
    }
    const unsigned int r = g->ratecat[i];
    const double *e1 = g->expeigen1 + (size_t)r * NC;
    const double *e2 = g->expeigen2 + (size_t)r * NC;
    const double *f1, *f2;
    if (w1 > 0.0 && c1 == 127) f1 = g->v1 + (iv1++) * NC;
    else {
      const double *base = g->code_freq + (size_t)c1 * NC;
      if (w1 > 0.0 && w1 < 1.0) {
        for (int j = 0; j < NC; j++) f1mix[j] = w1 * base[j] + (1.0 - w1) * fgap[j];
        f1 = f1mix;
      } else f1 = base;
    }
    if (w2 > 0.0 && c2 == 127) f2 = g->v2 + (iv2++) * NC;
    else {
      const double *base = g->code_freq + (size_t)c2 * NC;
      if (w2 > 0.0 && w2 < 1.0) {
        for (int j = 0; j < NC; j++) f2mix[j] = w2 * base[j] + (1.0 - w2) * fgap[j];
        f2 = f2mix;
      } else f2 = base;
    }
    double *r1 = fm1 + nb * NC;
    double *r2 = fm2 + nb * NC;
    for (int j = 0; j < NC; j += 4) {
      _mm256_store_pd(r1 + j, _mm256_mul_pd(_mm256_loadu_pd(f1 + j), _mm256_loadu_pd(e1 + j)));
      _mm256_store_pd(r2 + j, _mm256_mul_pd(_mm256_loadu_pd(f2 + j), _mm256_loadu_pd(e2 + j)));
    }
    first_pos[nb++] = i;
    if (nb == POST_AA_BATCH) {
      int fail = post_aa_avx2(nb, fm1, fm2, g->cf_t, g->statinv, g->ei_t, g->tol, g->vo + ivo * NC);
      if (fail) return first_pos[fail - 1] + 1;
      ivo += nb;
      nb = 0;
    }
  }
  if (nb > 0) {
    int fail = post_aa_avx2(nb, fm1, fm2, g->cf_t, g->statinv, g->ei_t, g->tol, g->vo + ivo * NC);
    if (fail) return first_pos[fail - 1] + 1;
    ivo += nb;
  }
  used[0] = iv1;
  used[1] = iv2;
  used[2] = ivo;
  return 0;
}

__attribute__((target("avx512f,popcnt")))
static int post_aa_range_avx512(const ft_post_mat_args *g, int start, int end, long long *used) {
  const double *fgap = g->code_freq + 127 * 20;
  long long iv1 = 0, iv2 = 0, ivo = 0;
  double fm1[POST_AA_BATCH * NC + 4] __attribute__((aligned(64)));
  double fm2[POST_AA_BATCH * NC + 4] __attribute__((aligned(64)));
  double f1mix[NC], f2mix[NC];
  int first_pos[POST_AA_BATCH];
  int nb = 0;
  if (g->act1 && g->act2 && (start & 63) == 0) {
    const int w0 = start >> 6, w1 = (end + 63) >> 6;
    for (int w = w0; w < w1; w++) {
      const uint64_t end_mask = (w + 1 == w1 && (end & 63)) ? ((1ULL << (end & 63)) - 1ULL) : ~0ULL;
      uint64_t m = (g->act1[w] | g->act2[w]) & end_mask;
      if (!m) continue;
      const uint64_t v1w = g->vec1[w], v2w = g->vec2[w];
      const int base = w << 6;
      while (m) {
        int bit = __builtin_ctzll(m);
        m &= m - 1;
        int i = base + bit;
        g->wo[i] = 1.0;
        const unsigned int r = g->ratecat[i];
        const double *e1 = g->expeigen1 + (size_t)r * NC;
        const double *e2 = g->expeigen2 + (size_t)r * NC;
        const double *f1, *f2;
        if ((v1w >> bit) & 1ULL) f1 = g->v1 + (iv1++) * NC;
        else {
          double w1v = g->w1[i];
          const double *base1 = g->code_freq + (size_t)g->c1[i] * NC;
          if (w1v > 0.0 && w1v < 1.0) {
            for (int j = 0; j < NC; j++) f1mix[j] = w1v * base1[j] + (1.0 - w1v) * fgap[j];
            f1 = f1mix;
          } else f1 = base1;
        }
        if ((v2w >> bit) & 1ULL) f2 = g->v2 + (iv2++) * NC;
        else {
          double w2v = g->w2[i];
          const double *base2 = g->code_freq + (size_t)g->c2[i] * NC;
          if (w2v > 0.0 && w2v < 1.0) {
            for (int j = 0; j < NC; j++) f2mix[j] = w2v * base2[j] + (1.0 - w2v) * fgap[j];
            f2 = f2mix;
          } else f2 = base2;
        }
        double *r1 = fm1 + nb * NC;
        double *r2 = fm2 + nb * NC;
        _mm512_storeu_pd(r1 + 0, _mm512_mul_pd(_mm512_loadu_pd(f1 + 0), _mm512_loadu_pd(e1 + 0)));
        _mm512_storeu_pd(r1 + 8, _mm512_mul_pd(_mm512_loadu_pd(f1 + 8), _mm512_loadu_pd(e1 + 8)));
        _mm256_storeu_pd(r1 + 16, _mm256_mul_pd(_mm256_loadu_pd(f1 + 16), _mm256_loadu_pd(e1 + 16)));
        _mm512_storeu_pd(r2 + 0, _mm512_mul_pd(_mm512_loadu_pd(f2 + 0), _mm512_loadu_pd(e2 + 0)));
        _mm512_storeu_pd(r2 + 8, _mm512_mul_pd(_mm512_loadu_pd(f2 + 8), _mm512_loadu_pd(e2 + 8)));
        _mm256_storeu_pd(r2 + 16, _mm256_mul_pd(_mm256_loadu_pd(f2 + 16), _mm256_loadu_pd(e2 + 16)));
        first_pos[nb++] = i;
        if (nb == POST_AA_BATCH) {
          int fail = post_aa_avx512(nb, fm1, fm2, g->cf_t, g->statinv, g->ei_t, g->tol, g->vo + ivo * NC);
          if (fail) return first_pos[fail - 1] + 1;
          ivo += nb;
          nb = 0;
        }
      }
    }
    if (nb > 0) {
      int fail = post_aa_avx512(nb, fm1, fm2, g->cf_t, g->statinv, g->ei_t, g->tol, g->vo + ivo * NC);
      if (fail) return first_pos[fail - 1] + 1;
      ivo += nb;
    }
    used[0] = iv1;
    used[1] = iv2;
    used[2] = ivo;
    return 0;
  }
  for (int i = start; i < end; i++) {
    double w1 = g->w1[i], w2 = g->w2[i];
    unsigned char c1 = g->c1[i], c2 = g->c2[i];
    if (c1 == 127 && c2 == 127 && w1 == 0.0 && w2 == 0.0) {
      g->wo[i] = 0.0;
      continue;
    }
    const unsigned int r = g->ratecat[i];
    const double *e1 = g->expeigen1 + (size_t)r * NC;
    const double *e2 = g->expeigen2 + (size_t)r * NC;
    const double *f1, *f2;
    if (w1 > 0.0 && c1 == 127) f1 = g->v1 + (iv1++) * NC;
    else {
      const double *base = g->code_freq + (size_t)c1 * NC;
      if (w1 > 0.0 && w1 < 1.0) {
        for (int j = 0; j < NC; j++) f1mix[j] = w1 * base[j] + (1.0 - w1) * fgap[j];
        f1 = f1mix;
      } else f1 = base;
    }
    if (w2 > 0.0 && c2 == 127) f2 = g->v2 + (iv2++) * NC;
    else {
      const double *base = g->code_freq + (size_t)c2 * NC;
      if (w2 > 0.0 && w2 < 1.0) {
        for (int j = 0; j < NC; j++) f2mix[j] = w2 * base[j] + (1.0 - w2) * fgap[j];
        f2 = f2mix;
      } else f2 = base;
    }
    double *r1 = fm1 + nb * NC;
    double *r2 = fm2 + nb * NC;
    _mm512_storeu_pd(r1 + 0, _mm512_mul_pd(_mm512_loadu_pd(f1 + 0), _mm512_loadu_pd(e1 + 0)));
    _mm512_storeu_pd(r1 + 8, _mm512_mul_pd(_mm512_loadu_pd(f1 + 8), _mm512_loadu_pd(e1 + 8)));
    _mm256_storeu_pd(r1 + 16, _mm256_mul_pd(_mm256_loadu_pd(f1 + 16), _mm256_loadu_pd(e1 + 16)));
    _mm512_storeu_pd(r2 + 0, _mm512_mul_pd(_mm512_loadu_pd(f2 + 0), _mm512_loadu_pd(e2 + 0)));
    _mm512_storeu_pd(r2 + 8, _mm512_mul_pd(_mm512_loadu_pd(f2 + 8), _mm512_loadu_pd(e2 + 8)));
    _mm256_storeu_pd(r2 + 16, _mm256_mul_pd(_mm256_loadu_pd(f2 + 16), _mm256_loadu_pd(e2 + 16)));
    first_pos[nb++] = i;
    if (nb == POST_AA_BATCH) {
      int fail = post_aa_avx512(nb, fm1, fm2, g->cf_t, g->statinv, g->ei_t, g->tol, g->vo + ivo * NC);
      if (fail) return first_pos[fail - 1] + 1;
      ivo += nb;
      nb = 0;
    }
  }
  if (nb > 0) {
    int fail = post_aa_avx512(nb, fm1, fm2, g->cf_t, g->statinv, g->ei_t, g->tol, g->vo + ivo * NC);
    if (fail) return first_pos[fail - 1] + 1;
    ivo += nb;
  }
  used[0] = iv1;
  used[1] = iv2;
  used[2] = ivo;
  return 0;
}
#endif

int ft_post_aa_range(const ft_post_mat_args *g, int start, int end, long long *used) {
#if FT_X86
  switch (ft_simd_level()) {
  case 2: return post_aa_range_avx512(g, start, end, used);
  case 1: return post_aa_range_avx2(g, start, end, used);
  default: break;
  }
#endif
  return post_aa_range_scalar(g, start, end, used);
}

/* ------------------------------------------------------------------------ */
/* NT matrix posterior (4 states, exact upstream order)                       */
/* ------------------------------------------------------------------------ */
static int post_nt_mat_range_scalar(const ft_post_mat_args *g, int start, int end, long long *used) {
  const double *fgap = g->code_freq + 127 * 20;
  long long iv1 = 0, iv2 = 0, ivo = 0;
  double f1mix[4], f2mix[4], fm1[4], fm2[4], fp[4];
  if (g->act1 && g->act2 && (start & 63) == 0) {
    const int w0 = start >> 6, w1 = (end + 63) >> 6;
    for (int w = w0; w < w1; w++) {
      const uint64_t end_mask = (w + 1 == w1 && (end & 63)) ? ((1ULL << (end & 63)) - 1ULL) : ~0ULL;
      uint64_t m = (g->act1[w] | g->act2[w]) & end_mask;
      if (!m) continue;
      const uint64_t v1w = g->vec1[w], v2w = g->vec2[w];
      const int base = w << 6;
      while (m) {
        int bit = __builtin_ctzll(m);
        m &= m - 1;
        int i = base + bit;
        g->wo[i] = 1.0;
        const unsigned int r = g->ratecat[i];
        const double *e1 = g->expeigen1 + (size_t)r * 4;
        const double *e2 = g->expeigen2 + (size_t)r * 4;
        const double *f1, *f2;
        if ((v1w >> bit) & 1ULL) f1 = g->v1 + (iv1++) * 4;
        else {
          double w1v = g->w1[i];
          const double *base1 = g->code_freq + (size_t)g->c1[i] * 20;
          if (w1v > 0.0 && w1v < 1.0) {
            for (int j = 0; j < 4; j++) f1mix[j] = w1v * base1[j] + (1.0 - w1v) * fgap[j];
            f1 = f1mix;
          } else f1 = base1;
        }
        if ((v2w >> bit) & 1ULL) f2 = g->v2 + (iv2++) * 4;
        else {
          double w2v = g->w2[i];
          const double *base2 = g->code_freq + (size_t)g->c2[i] * 20;
          if (w2v > 0.0 && w2v < 1.0) {
            for (int j = 0; j < 4; j++) f2mix[j] = w2v * base2[j] + (1.0 - w2v) * fgap[j];
            f2 = f2mix;
          } else f2 = base2;
        }
        for (int j = 0; j < 4; j++) {
          fm1[j] = f1[j] * e1[j];
          fm2[j] = f2[j] * e2[j];
        }
        for (int j = 0; j < 4; j++) {
          const double *cfj = g->code_freq + j * 20;
          double o1 = 0.0, o2 = 0.0;
          for (int k = 0; k < 4; k++) {
            o1 += fm1[k] * cfj[k];
            o2 += fm2[k] * cfj[k];
          }
          fp[j] = o1 * o2 * g->statinv[j];
        }
        double tot = ((fp[0] + fp[1]) + fp[2]) + fp[3];
        if (!(tot > g->tol)) return i + 1;
        double inv = 1.0 / tot;
        for (int j = 0; j < 4; j++) fp[j] *= inv;
        double *o = g->vo + (ivo++) * 4;
        for (int j = 0; j < 4; j++) {
          double s = 0.0;
          for (int k = 0; k < 4; k++) s += fp[k] * g->eigeninv_t[k * 20 + j];
          o[j] = s;
        }
      }
    }
    used[0] = iv1;
    used[1] = iv2;
    used[2] = ivo;
    return 0;
  }
  for (int i = start; i < end; i++) {
    double w1 = g->w1[i], w2 = g->w2[i];
    unsigned char c1 = g->c1[i], c2 = g->c2[i];
    if (c1 == 127 && c2 == 127 && w1 == 0.0 && w2 == 0.0) {
      g->wo[i] = 0.0;
      continue;
    }
    const unsigned int r = g->ratecat[i];
    const double *e1 = g->expeigen1 + (size_t)r * 4;
    const double *e2 = g->expeigen2 + (size_t)r * 4;
    const double *f1, *f2;
    if (w1 > 0.0 && c1 == 127) f1 = g->v1 + (iv1++) * 4;
    else {
      const double *base = g->code_freq + (size_t)c1 * 20;
      if (w1 > 0.0 && w1 < 1.0) {
        for (int j = 0; j < 4; j++) f1mix[j] = w1 * base[j] + (1.0 - w1) * fgap[j];
        f1 = f1mix;
      } else f1 = base;
    }
    if (w2 > 0.0 && c2 == 127) f2 = g->v2 + (iv2++) * 4;
    else {
      const double *base = g->code_freq + (size_t)c2 * 20;
      if (w2 > 0.0 && w2 < 1.0) {
        for (int j = 0; j < 4; j++) f2mix[j] = w2 * base[j] + (1.0 - w2) * fgap[j];
        f2 = f2mix;
      } else f2 = base;
    }
    for (int j = 0; j < 4; j++) {
      fm1[j] = f1[j] * e1[j];
      fm2[j] = f2[j] * e2[j];
    }
    for (int j = 0; j < 4; j++) {
      const double *cfj = g->code_freq + j * 20;
      double o1 = 0.0, o2 = 0.0;
      for (int k = 0; k < 4; k++) {
        o1 += fm1[k] * cfj[k];
        o2 += fm2[k] * cfj[k];
      }
      fp[j] = o1 * o2 * g->statinv[j];
    }
    double tot = ((fp[0] + fp[1]) + fp[2]) + fp[3];
    if (!(tot > g->tol)) return i + 1;
    double inv = 1.0 / tot;
    for (int j = 0; j < 4; j++) fp[j] *= inv;
    double *o = g->vo + (ivo++) * 4;
    for (int j = 0; j < 4; j++) {
      double s = 0.0;
      for (int k = 0; k < 4; k++) s += fp[k] * g->eigeninv_t[k * 20 + j];
      o[j] = s;
    }
  }
  used[0] = iv1;
  used[1] = iv2;
  used[2] = ivo;
  return 0;
}

#if FT_X86
__attribute__((target("avx2,popcnt")))
static int post_nt_mat_range_avx2(const ft_post_mat_args *g, int start, int end, long long *used) {
  const double *fgap = g->code_freq + 127 * 20;
  const __m256d fg = _mm256_loadu_pd(fgap);
  const __m256d one = _mm256_set1_pd(1.0);
  const __m256d cf0 = _mm256_loadu_pd(g->code_freq + 0 * 20);
  const __m256d cf1 = _mm256_loadu_pd(g->code_freq + 1 * 20);
  const __m256d cf2 = _mm256_loadu_pd(g->code_freq + 2 * 20);
  const __m256d cf3 = _mm256_loadu_pd(g->code_freq + 3 * 20);
  /* Transposed code_freq[j][k]: row k holds [cf[0][k], cf[1][k], cf[2][k], cf[3][k]] */
  __m256d ct0 = cf0, ct1 = cf1, ct2 = cf2, ct3 = cf3;
  transpose4(&ct0, &ct1, &ct2, &ct3);
  const __m256d si = _mm256_loadu_pd(g->statinv);
  const __m256d eit0 = _mm256_loadu_pd(g->eigeninv_t + 0 * 20);
  const __m256d eit1 = _mm256_loadu_pd(g->eigeninv_t + 1 * 20);
  const __m256d eit2 = _mm256_loadu_pd(g->eigeninv_t + 2 * 20);
  const __m256d eit3 = _mm256_loadu_pd(g->eigeninv_t + 3 * 20);
  long long iv1 = 0, iv2 = 0, ivo = 0;
  if (g->act1 && g->act2 && (start & 63) == 0) {
    const int w0 = start >> 6, w1 = (end + 63) >> 6;
    for (int w = w0; w < w1; w++) {
      const uint64_t end_mask = (w + 1 == w1 && (end & 63)) ? ((1ULL << (end & 63)) - 1ULL) : ~0ULL;
      uint64_t m = (g->act1[w] | g->act2[w]) & end_mask;
      if (!m) continue;
      const uint64_t v1w = g->vec1[w], v2w = g->vec2[w];
      const int base = w << 6;
      while (m) {
        int bit = __builtin_ctzll(m);
        m &= m - 1;
        int i = base + bit;
        g->wo[i] = 1.0;
        const unsigned int r = g->ratecat[i];
        __m256d e1 = _mm256_loadu_pd(g->expeigen1 + (size_t)r * 4);
        __m256d e2 = _mm256_loadu_pd(g->expeigen2 + (size_t)r * 4);
        __m256d f1, f2;
        if ((v1w >> bit) & 1ULL) {
          f1 = _mm256_loadu_pd(g->v1 + (iv1++) * 4);
        } else {
          double w1v = g->w1[i];
          f1 = _mm256_loadu_pd(g->code_freq + (size_t)g->c1[i] * 20);
          if (w1v > 0.0 && w1v < 1.0) {
            __m256d vw = _mm256_set1_pd(w1v);
            f1 = _mm256_add_pd(_mm256_mul_pd(vw, f1), _mm256_mul_pd(_mm256_sub_pd(one, vw), fg));
          }
        }
        if ((v2w >> bit) & 1ULL) {
          f2 = _mm256_loadu_pd(g->v2 + (iv2++) * 4);
        } else {
          double w2v = g->w2[i];
          f2 = _mm256_loadu_pd(g->code_freq + (size_t)g->c2[i] * 20);
          if (w2v > 0.0 && w2v < 1.0) {
            __m256d vw = _mm256_set1_pd(w2v);
            f2 = _mm256_add_pd(_mm256_mul_pd(vw, f2), _mm256_mul_pd(_mm256_sub_pd(one, vw), fg));
          }
        }
        __m256d fm1 = _mm256_mul_pd(f1, e1);
        __m256d fm2 = _mm256_mul_pd(f2, e2);
        __m256d o1 = _mm256_mul_pd(_mm256_permute4x64_pd(fm1, 0x00), ct0);
        __m256d o2 = _mm256_mul_pd(_mm256_permute4x64_pd(fm2, 0x00), ct0);
        o1 = _mm256_add_pd(o1, _mm256_mul_pd(_mm256_permute4x64_pd(fm1, 0x55), ct1));
        o2 = _mm256_add_pd(o2, _mm256_mul_pd(_mm256_permute4x64_pd(fm2, 0x55), ct1));
        o1 = _mm256_add_pd(o1, _mm256_mul_pd(_mm256_permute4x64_pd(fm1, 0xAA), ct2));
        o2 = _mm256_add_pd(o2, _mm256_mul_pd(_mm256_permute4x64_pd(fm2, 0xAA), ct2));
        o1 = _mm256_add_pd(o1, _mm256_mul_pd(_mm256_permute4x64_pd(fm1, 0xFF), ct3));
        o2 = _mm256_add_pd(o2, _mm256_mul_pd(_mm256_permute4x64_pd(fm2, 0xFF), ct3));
        __m256d fpv = _mm256_mul_pd(_mm256_mul_pd(o1, o2), si);
        __m256d fp0 = _mm256_permute4x64_pd(fpv, 0x00);
        __m256d fp1 = _mm256_permute4x64_pd(fpv, 0x55);
        __m256d fp2 = _mm256_permute4x64_pd(fpv, 0xAA);
        __m256d fp3 = _mm256_permute4x64_pd(fpv, 0xFF);
        __m256d totv = _mm256_add_pd(_mm256_add_pd(_mm256_add_pd(fp0, fp1), fp2), fp3);
        double tot = _mm256_cvtsd_f64(totv);
        if (!(tot > g->tol)) return i + 1;
        __m256d inv = _mm256_set1_pd(1.0 / tot);
        __m256d fpn = _mm256_mul_pd(fpv, inv);
        __m256d out = _mm256_mul_pd(_mm256_permute4x64_pd(fpn, 0x00), eit0);
        out = _mm256_add_pd(out, _mm256_mul_pd(_mm256_permute4x64_pd(fpn, 0x55), eit1));
        out = _mm256_add_pd(out, _mm256_mul_pd(_mm256_permute4x64_pd(fpn, 0xAA), eit2));
        out = _mm256_add_pd(out, _mm256_mul_pd(_mm256_permute4x64_pd(fpn, 0xFF), eit3));
        _mm256_storeu_pd(g->vo + (ivo++) * 4, out);
      }
    }
    used[0] = iv1;
    used[1] = iv2;
    used[2] = ivo;
    return 0;
  }
  for (int i = start; i < end; i++) {
    double w1 = g->w1[i], w2 = g->w2[i];
    unsigned char c1 = g->c1[i], c2 = g->c2[i];
    if (c1 == 127 && c2 == 127 && w1 == 0.0 && w2 == 0.0) {
      g->wo[i] = 0.0;
      continue;
    }
    const unsigned int r = g->ratecat[i];
    __m256d e1 = _mm256_loadu_pd(g->expeigen1 + (size_t)r * 4);
    __m256d e2 = _mm256_loadu_pd(g->expeigen2 + (size_t)r * 4);
    __m256d f1, f2;
    if (w1 > 0.0 && c1 == 127) {
      f1 = _mm256_loadu_pd(g->v1 + (iv1++) * 4);
    } else {
      f1 = _mm256_loadu_pd(g->code_freq + (size_t)c1 * 20);
      if (w1 > 0.0 && w1 < 1.0) {
        __m256d vw = _mm256_set1_pd(w1);
        f1 = _mm256_add_pd(_mm256_mul_pd(vw, f1), _mm256_mul_pd(_mm256_sub_pd(one, vw), fg));
      }
    }
    if (w2 > 0.0 && c2 == 127) {
      f2 = _mm256_loadu_pd(g->v2 + (iv2++) * 4);
    } else {
      f2 = _mm256_loadu_pd(g->code_freq + (size_t)c2 * 20);
      if (w2 > 0.0 && w2 < 1.0) {
        __m256d vw = _mm256_set1_pd(w2);
        f2 = _mm256_add_pd(_mm256_mul_pd(vw, f2), _mm256_mul_pd(_mm256_sub_pd(one, vw), fg));
      }
    }
    __m256d fm1 = _mm256_mul_pd(f1, e1);
    __m256d fm2 = _mm256_mul_pd(f2, e2);
    __m256d o1 = _mm256_mul_pd(_mm256_permute4x64_pd(fm1, 0x00), ct0);
    __m256d o2 = _mm256_mul_pd(_mm256_permute4x64_pd(fm2, 0x00), ct0);
    o1 = _mm256_add_pd(o1, _mm256_mul_pd(_mm256_permute4x64_pd(fm1, 0x55), ct1));
    o2 = _mm256_add_pd(o2, _mm256_mul_pd(_mm256_permute4x64_pd(fm2, 0x55), ct1));
    o1 = _mm256_add_pd(o1, _mm256_mul_pd(_mm256_permute4x64_pd(fm1, 0xAA), ct2));
    o2 = _mm256_add_pd(o2, _mm256_mul_pd(_mm256_permute4x64_pd(fm2, 0xAA), ct2));
    o1 = _mm256_add_pd(o1, _mm256_mul_pd(_mm256_permute4x64_pd(fm1, 0xFF), ct3));
    o2 = _mm256_add_pd(o2, _mm256_mul_pd(_mm256_permute4x64_pd(fm2, 0xFF), ct3));
    __m256d fpv = _mm256_mul_pd(_mm256_mul_pd(o1, o2), si);
    __m256d fp0 = _mm256_permute4x64_pd(fpv, 0x00);
    __m256d fp1 = _mm256_permute4x64_pd(fpv, 0x55);
    __m256d fp2 = _mm256_permute4x64_pd(fpv, 0xAA);
    __m256d fp3 = _mm256_permute4x64_pd(fpv, 0xFF);
    __m256d totv = _mm256_add_pd(_mm256_add_pd(_mm256_add_pd(fp0, fp1), fp2), fp3);
    double tot = _mm256_cvtsd_f64(totv);
    if (!(tot > g->tol)) return i + 1;
    __m256d inv = _mm256_set1_pd(1.0 / tot);
    __m256d fpn = _mm256_mul_pd(fpv, inv);
    __m256d out = _mm256_mul_pd(_mm256_permute4x64_pd(fpn, 0x00), eit0);
    out = _mm256_add_pd(out, _mm256_mul_pd(_mm256_permute4x64_pd(fpn, 0x55), eit1));
    out = _mm256_add_pd(out, _mm256_mul_pd(_mm256_permute4x64_pd(fpn, 0xAA), eit2));
    out = _mm256_add_pd(out, _mm256_mul_pd(_mm256_permute4x64_pd(fpn, 0xFF), eit3));
    _mm256_storeu_pd(g->vo + (ivo++) * 4, out);
  }
  used[0] = iv1;
  used[1] = iv2;
  used[2] = ivo;
  return 0;
}
#endif

int ft_post_nt_mat_range(const ft_post_mat_args *g, int start, int end, long long *used) {
#if FT_X86
  if (ft_simd_level() >= 1) return post_nt_mat_range_avx2(g, start, end, used);
#endif
  return post_nt_mat_range_scalar(g, start, end, used);
}

/* ------------------------------------------------------------------------ */
/* JC posterior (4 states, exact upstream order)                              */
/* ------------------------------------------------------------------------ */
static inline void jc_post_one(const double *f1, const double *f2, double ps1, double pd1,
                               double ps2, double pd2, double *out) {
  double f[4];
  double lk = 0.0;
  for (int j = 0; j < 4; j++) {
    f[j] = (f1[j] * ps1 + (1.0 - f1[j]) * pd1) * (f2[j] * ps2 + (1.0 - f2[j]) * pd2);
    lk += f[j];
  }
  double inv = 1.0 / lk;
  for (int j = 0; j < 4; j++) out[j] = f[j] * inv;
}

static void post_jc_range_scalar(const ft_post_jc_args *g, int start, int end, long long *used) {
  long long iv1 = 0, iv2 = 0, ivo = 0;
  double mix1[4], mix2[4];
  for (int i = start; i < end; i++) {
    const unsigned int r = g->ratecat[i];
    const double w1 = g->w1[i], w2 = g->w2[i];
    const unsigned char c1 = g->c1[i], c2 = g->c2[i];
    const double *f1 = (w1 > 0.0 && c1 == 127) ? (g->v1 + (iv1++) * 4) : NULL;
    const double *f2 = (w2 > 0.0 && c2 == 127) ? (g->v2 + (iv2++) * 4) : NULL;
    const double ps1 = g->psame1[r], pd1 = g->pdiff1[r];
    const double ps2 = g->psame2[r], pd2 = g->pdiff2[r];
    if (!f1 && !f2) {
      if (c1 == 127 && c2 == 127) {
        g->co[i] = 127;
        g->wo[i] = 0.0;
        continue;
      } else if (c1 == 127) {
        g->co[i] = c2;
        g->wo[i] = w2 * (ps2 - pd2);
        continue;
      } else if (c2 == 127) {
        g->co[i] = c1;
        g->wo[i] = w1 * (ps1 - pd1);
        continue;
      } else if (c1 == c2) {
        double f12c = (w1 * ps1 + (1.0 - w1) * 0.25) * (w2 * ps2 + (1.0 - w2) * 0.25);
        double f12o = (w1 * pd1 + (1.0 - w1) * 0.25) * (w2 * pd2 + (1.0 - w2) * 0.25);
        double pcode = f12c / (f12c + 3.0 * f12o);
        double w = (pcode - 0.25) * 4.0 / 3.0;
        if (w < 1e-6) w = 1e-6;
        g->co[i] = c1;
        g->wo[i] = w;
        continue;
      }
    }
    if (!f1) {
      double b = (1.0 - w1) * 0.25;
      for (int j = 0; j < 4; j++) mix1[j] = b;
      if (c1 != 127) mix1[c1] += w1;
      f1 = mix1;
    }
    if (!f2) {
      double b = (1.0 - w2) * 0.25;
      for (int j = 0; j < 4; j++) mix2[j] = b;
      if (c2 != 127) mix2[c2] += w2;
      f2 = mix2;
    }
    g->co[i] = 127;
    g->wo[i] = 1.0;
    jc_post_one(f1, f2, ps1, pd1, ps2, pd2, g->vo + (ivo++) * 4);
  }
  used[0] = iv1;
  used[1] = iv2;
  used[2] = ivo;
}

#if FT_X86
__attribute__((target("avx2")))
static void post_jc_range_avx2(const ft_post_jc_args *g, int start, int end, long long *used) {
  const __m256d one = _mm256_set1_pd(1.0);
  long long iv1 = 0, iv2 = 0, ivo = 0;
  double mix1[4], mix2[4];
  for (int i = start; i < end; i++) {
    const unsigned int r = g->ratecat[i];
    const double w1 = g->w1[i], w2 = g->w2[i];
    const unsigned char c1 = g->c1[i], c2 = g->c2[i];
    const double *f1 = (w1 > 0.0 && c1 == 127) ? (g->v1 + (iv1++) * 4) : NULL;
    const double *f2 = (w2 > 0.0 && c2 == 127) ? (g->v2 + (iv2++) * 4) : NULL;
    const double ps1 = g->psame1[r], pd1 = g->pdiff1[r];
    const double ps2 = g->psame2[r], pd2 = g->pdiff2[r];
    if (!f1 && !f2) {
      if (c1 == 127 && c2 == 127) {
        g->co[i] = 127;
        g->wo[i] = 0.0;
        continue;
      } else if (c1 == 127) {
        g->co[i] = c2;
        g->wo[i] = w2 * (ps2 - pd2);
        continue;
      } else if (c2 == 127) {
        g->co[i] = c1;
        g->wo[i] = w1 * (ps1 - pd1);
        continue;
      } else if (c1 == c2) {
        double f12c = (w1 * ps1 + (1.0 - w1) * 0.25) * (w2 * ps2 + (1.0 - w2) * 0.25);
        double f12o = (w1 * pd1 + (1.0 - w1) * 0.25) * (w2 * pd2 + (1.0 - w2) * 0.25);
        double pcode = f12c / (f12c + 3.0 * f12o);
        double w = (pcode - 0.25) * 4.0 / 3.0;
        if (w < 1e-6) w = 1e-6;
        g->co[i] = c1;
        g->wo[i] = w;
        continue;
      }
    }
    if (!f1) {
      double b = (1.0 - w1) * 0.25;
      for (int j = 0; j < 4; j++) mix1[j] = b;
      if (c1 != 127) mix1[c1] += w1;
      f1 = mix1;
    }
    if (!f2) {
      double b = (1.0 - w2) * 0.25;
      for (int j = 0; j < 4; j++) mix2[j] = b;
      if (c2 != 127) mix2[c2] += w2;
      f2 = mix2;
    }
    g->co[i] = 127;
    g->wo[i] = 1.0;
    __m256d a = _mm256_loadu_pd(f1), b = _mm256_loadu_pd(f2);
    __m256d vps1 = _mm256_set1_pd(ps1), vpd1 = _mm256_set1_pd(pd1);
    __m256d vps2 = _mm256_set1_pd(ps2), vpd2 = _mm256_set1_pd(pd2);
    __m256d t1 = _mm256_add_pd(_mm256_mul_pd(a, vps1), _mm256_mul_pd(_mm256_sub_pd(one, a), vpd1));
    __m256d t2 = _mm256_add_pd(_mm256_mul_pd(b, vps2), _mm256_mul_pd(_mm256_sub_pd(one, b), vpd2));
    __m256d fv = _mm256_mul_pd(t1, t2);
    __m256d f0 = _mm256_permute4x64_pd(fv, 0x00);
    __m256d f1v = _mm256_permute4x64_pd(fv, 0x55);
    __m256d f2v = _mm256_permute4x64_pd(fv, 0xAA);
    __m256d f3v = _mm256_permute4x64_pd(fv, 0xFF);
    double lk = _mm256_cvtsd_f64(_mm256_add_pd(_mm256_add_pd(_mm256_add_pd(f0, f1v), f2v), f3v));
    __m256d inv = _mm256_set1_pd(1.0 / lk);
    _mm256_storeu_pd(g->vo + (ivo++) * 4, _mm256_mul_pd(fv, inv));
  }
  used[0] = iv1;
  used[1] = iv2;
  used[2] = ivo;
}
#endif

void ft_post_jc_range(const ft_post_jc_args *g, int start, int end, long long *used) {
#if FT_X86
  if (ft_simd_level() >= 1) {
    post_jc_range_avx2(g, start, end, used);
    return;
  }
#endif
  post_jc_range_scalar(g, start, end, used);
}

/* ======================================================================== */
/* OutProfile update + SetCodeDist (20-state AA, exact upstream FP order)   */
/* ======================================================================== */
typedef struct {
  double *ow;
  double *ov;
  double *ocd;
  const double *w1;
  const unsigned char *c1;
  const double *v1;
  const double *w2;
  const unsigned char *c2;
  const double *v2;
  const double *wn;
  const unsigned char *cn;
  const double *vn;
  double n_active_old;
  const double *code_freq;
  const double *eigentot;
  const double *eigeninv;
  const double *eigenval;
  double tol;
} ft_out_upd_args;

#if FT_X86
__attribute__((target("avx2"), always_inline))
static inline void set_cd_one_avx2(const double *f, const double *eigeninv, const double *eigenval, double *cd) {
  const __m256d zero = _mm256_setzero_pd();
  __m256d a0 = zero, a1 = zero, a2 = zero, a3 = zero, a4 = zero;
  for (int j = 0; j < NC; j++) {
    __m256d fj = _mm256_broadcast_sd(f + j);
    __m256d ev = _mm256_broadcast_sd(eigenval + j);
    const double *row = eigeninv + (size_t)j * NC;
    a0 = _mm256_add_pd(a0, _mm256_mul_pd(_mm256_mul_pd(fj, _mm256_loadu_pd(row + 0)), ev));
    a1 = _mm256_add_pd(a1, _mm256_mul_pd(_mm256_mul_pd(fj, _mm256_loadu_pd(row + 4)), ev));
    a2 = _mm256_add_pd(a2, _mm256_mul_pd(_mm256_mul_pd(fj, _mm256_loadu_pd(row + 8)), ev));
    a3 = _mm256_add_pd(a3, _mm256_mul_pd(_mm256_mul_pd(fj, _mm256_loadu_pd(row + 12)), ev));
    a4 = _mm256_add_pd(a4, _mm256_mul_pd(_mm256_mul_pd(fj, _mm256_loadu_pd(row + 16)), ev));
  }
  _mm256_storeu_pd(cd + 0, a0);
  _mm256_storeu_pd(cd + 4, a1);
  _mm256_storeu_pd(cd + 8, a2);
  _mm256_storeu_pd(cd + 12, a3);
  _mm256_storeu_pd(cd + 16, a4);
}

__attribute__((target("avx2")))
static void set_code_dist_aa_avx2(const double *v, const double *eigeninv, const double *eigenval,
                                  double *code_dist, int n) {
  for (int i = 0; i < n; i++) {
    set_cd_one_avx2(v + (size_t)i * NC, eigeninv, eigenval, code_dist + (size_t)i * NC);
  }
}

__attribute__((target("avx2")))
static void update_out_profile_aa_avx2(const ft_out_upd_args *g, int start, int end, long long *used) {
  const double n_old = g->n_active_old;
  const double n_new = n_old - 1.0;
  long long iv1 = 0, iv2 = 0, ivn = 0;
  for (int i = start; i < end; i++) {
    const double w1 = g->w1[i], w2 = g->w2[i], wn = g->wn[i];
    const unsigned char c1 = g->c1[i], c2 = g->c2[i], cn = g->cn[i];
    const double *f1 = (w1 > 0.0 && c1 == 127) ? (g->v1 + (iv1++) * NC) : NULL;
    const double *f2 = (w2 > 0.0 && c2 == 127) ? (g->v2 + (iv2++) * NC) : NULL;
    const double *fn = (wn > 0.0 && cn == 127) ? (g->vn + (ivn++) * NC) : NULL;

    const double orig_mult = g->ow[i] * n_old;
    const double new_mult = orig_mult + wn - w1 - w2;
    double ow_i = new_mult / n_new;
    if (ow_i <= 0.0) ow_i = 1e-20;
    g->ow[i] = ow_i;

    double *fo = g->ov + (size_t)i * NC;
    __m256d om = _mm256_set1_pd(orig_mult);
    __m256d d0 = _mm256_mul_pd(_mm256_loadu_pd(fo + 0), om);
    __m256d d1 = _mm256_mul_pd(_mm256_loadu_pd(fo + 4), om);
    __m256d d2 = _mm256_mul_pd(_mm256_loadu_pd(fo + 8), om);
    __m256d d3 = _mm256_mul_pd(_mm256_loadu_pd(fo + 12), om);
    __m256d d4 = _mm256_mul_pd(_mm256_loadu_pd(fo + 16), om);

    if (w1 > 0.0) {
      const double *src = f1 ? f1 : (g->code_freq + (size_t)c1 * NC);
      __m256d vw = _mm256_set1_pd(-w1);
      d0 = _mm256_add_pd(d0, _mm256_mul_pd(_mm256_loadu_pd(src + 0), vw));
      d1 = _mm256_add_pd(d1, _mm256_mul_pd(_mm256_loadu_pd(src + 4), vw));
      d2 = _mm256_add_pd(d2, _mm256_mul_pd(_mm256_loadu_pd(src + 8), vw));
      d3 = _mm256_add_pd(d3, _mm256_mul_pd(_mm256_loadu_pd(src + 12), vw));
      d4 = _mm256_add_pd(d4, _mm256_mul_pd(_mm256_loadu_pd(src + 16), vw));
    }
    if (w2 > 0.0) {
      const double *src = f2 ? f2 : (g->code_freq + (size_t)c2 * NC);
      __m256d vw = _mm256_set1_pd(-w2);
      d0 = _mm256_add_pd(d0, _mm256_mul_pd(_mm256_loadu_pd(src + 0), vw));
      d1 = _mm256_add_pd(d1, _mm256_mul_pd(_mm256_loadu_pd(src + 4), vw));
      d2 = _mm256_add_pd(d2, _mm256_mul_pd(_mm256_loadu_pd(src + 8), vw));
      d3 = _mm256_add_pd(d3, _mm256_mul_pd(_mm256_loadu_pd(src + 12), vw));
      d4 = _mm256_add_pd(d4, _mm256_mul_pd(_mm256_loadu_pd(src + 16), vw));
    }
    if (wn > 0.0) {
      const double *src = fn ? fn : (g->code_freq + (size_t)cn * NC);
      __m256d vw = _mm256_set1_pd(wn);
      d0 = _mm256_add_pd(d0, _mm256_mul_pd(_mm256_loadu_pd(src + 0), vw));
      d1 = _mm256_add_pd(d1, _mm256_mul_pd(_mm256_loadu_pd(src + 4), vw));
      d2 = _mm256_add_pd(d2, _mm256_mul_pd(_mm256_loadu_pd(src + 8), vw));
      d3 = _mm256_add_pd(d3, _mm256_mul_pd(_mm256_loadu_pd(src + 12), vw));
      d4 = _mm256_add_pd(d4, _mm256_mul_pd(_mm256_loadu_pd(src + 16), vw));
    }
    double ftmp[NC] __attribute__((aligned(32)));
    _mm256_store_pd(ftmp + 0, d0);
    _mm256_store_pd(ftmp + 4, d1);
    _mm256_store_pd(ftmp + 8, d2);
    _mm256_store_pd(ftmp + 12, d3);
    _mm256_store_pd(ftmp + 16, d4);
    double tot = 0.0;
    for (int k = 0; k < NC; k++) tot += ftmp[k] * g->eigentot[k];
    if (tot > g->tol) {
      __m256d inv = _mm256_set1_pd(1.0 / tot);
      d0 = _mm256_mul_pd(d0, inv);
      d1 = _mm256_mul_pd(d1, inv);
      d2 = _mm256_mul_pd(d2, inv);
      d3 = _mm256_mul_pd(d3, inv);
      d4 = _mm256_mul_pd(d4, inv);
      _mm256_storeu_pd(fo + 0, d0);
      _mm256_storeu_pd(fo + 4, d1);
      _mm256_storeu_pd(fo + 8, d2);
      _mm256_storeu_pd(fo + 12, d3);
      _mm256_storeu_pd(fo + 16, d4);
    } else {
      memcpy(fo, g->code_freq, NC * sizeof(double));
    }
    if (g->ocd) {
      set_cd_one_avx2(fo, g->eigeninv, g->eigenval, g->ocd + (size_t)i * NC);
    }
  }
  used[0] = iv1;
  used[1] = iv2;
  used[2] = ivn;
}
#endif

static void set_code_dist_aa_scalar(const double *v, const double *eigeninv, const double *eigenval,
                                    double *code_dist, int n) {
  for (int i = 0; i < n; i++) {
    const double *f = v + (size_t)i * NC;
    double *cd = code_dist + (size_t)i * NC;
    for (int k = 0; k < NC; k++) {
      double s = 0.0;
      for (int j = 0; j < NC; j++) s += f[j] * eigeninv[(size_t)j * NC + k] * eigenval[j];
      cd[k] = s;
    }
  }
}

static void update_out_profile_aa_scalar(const ft_out_upd_args *g, int start, int end, long long *used) {
  const double n_old = g->n_active_old;
  const double n_new = n_old - 1.0;
  long long iv1 = 0, iv2 = 0, ivn = 0;
  for (int i = start; i < end; i++) {
    const double w1 = g->w1[i], w2 = g->w2[i], wn = g->wn[i];
    const unsigned char c1 = g->c1[i], c2 = g->c2[i], cn = g->cn[i];
    const double *f1 = (w1 > 0.0 && c1 == 127) ? (g->v1 + (iv1++) * NC) : NULL;
    const double *f2 = (w2 > 0.0 && c2 == 127) ? (g->v2 + (iv2++) * NC) : NULL;
    const double *fn = (wn > 0.0 && cn == 127) ? (g->vn + (ivn++) * NC) : NULL;

    const double orig_mult = g->ow[i] * n_old;
    const double new_mult = orig_mult + wn - w1 - w2;
    double ow_i = new_mult / n_new;
    if (ow_i <= 0.0) ow_i = 1e-20;
    g->ow[i] = ow_i;

    double *fo = g->ov + (size_t)i * NC;
    for (int k = 0; k < NC; k++) fo[k] *= orig_mult;
    if (w1 > 0.0) {
      const double *src = f1 ? f1 : (g->code_freq + (size_t)c1 * NC);
      for (int k = 0; k < NC; k++) fo[k] += src[k] * (-w1);
    }
    if (w2 > 0.0) {
      const double *src = f2 ? f2 : (g->code_freq + (size_t)c2 * NC);
      for (int k = 0; k < NC; k++) fo[k] += src[k] * (-w2);
    }
    if (wn > 0.0) {
      const double *src = fn ? fn : (g->code_freq + (size_t)cn * NC);
      for (int k = 0; k < NC; k++) fo[k] += src[k] * wn;
    }
    double tot = 0.0;
    for (int k = 0; k < NC; k++) tot += fo[k] * g->eigentot[k];
    if (tot > g->tol) {
      double inv = 1.0 / tot;
      for (int k = 0; k < NC; k++) fo[k] *= inv;
    } else {
      memcpy(fo, g->code_freq, NC * sizeof(double));
    }
    if (g->ocd) {
      double *cd = g->ocd + (size_t)i * NC;
      for (int k = 0; k < NC; k++) {
        double s = 0.0;
        for (int j = 0; j < NC; j++) s += fo[j] * g->eigeninv[(size_t)j * NC + k] * g->eigenval[j];
        cd[k] = s;
      }
    }
  }
  used[0] = iv1;
  used[1] = iv2;
  used[2] = ivn;
}

void ft_set_code_dist_aa(const double *v, const double *eigeninv, const double *eigenval,
                         double *code_dist, int n) {
#if FT_X86
  if (ft_simd_level() >= 1) {
    set_code_dist_aa_avx2(v, eigeninv, eigenval, code_dist, n);
    return;
  }
#endif
  set_code_dist_aa_scalar(v, eigeninv, eigenval, code_dist, n);
}

void ft_update_out_profile_aa(const ft_out_upd_args *g, int start, int end, long long *used) {
#if FT_X86
  if (ft_simd_level() >= 1) {
    update_out_profile_aa_avx2(g, start, end, used);
    return;
  }
#endif
  update_out_profile_aa_scalar(g, start, end, used);
}

/* ======================================================================== */
/* SH-like bootstrap support (AVX2 AoS [f64; 4], exact j-order sum)         */
/* ======================================================================== */
#if FT_X86
__attribute__((target("avx2")))
static int sh_support_avx2(int n_pos, int n_boot, const int *col, const double *loglk,
                           const double *site4, double delta) {
  const __m256d init = _mm256_set_pd(0.0, -loglk[2], -loglk[1], -loglk[0]);
  int n_support = 0;
  double res[4] __attribute__((aligned(32)));
  for (int b = 0; b < n_boot; b++) {
    const int *cb = col + (size_t)b * n_pos;
    __m256d acc = init;
    for (int j = 0; j < n_pos; j++) {
      acc = _mm256_add_pd(acc, _mm256_loadu_pd(site4 + (size_t)cb[j] * 4));
    }
    _mm256_store_pd(res, acc);
    int i_best = 0;
    if (res[1] > res[i_best]) i_best = 1;
    if (res[2] > res[i_best]) i_best = 2;
    double r1 = res[i_best] - res[(i_best + 1) % 3];
    double r2 = res[i_best] - res[(i_best + 2) % 3];
    double rd = r1 < r2 ? r1 : r2;
    if (rd < delta) n_support++;
  }
  return n_support;
}
#endif

int ft_sh_support(int n_pos, int n_boot, const int *col, const double *loglk,
                  const double *site4, double delta) {
#if FT_X86
  if (ft_simd_level() >= 1) return sh_support_avx2(n_pos, n_boot, col, loglk, site4, delta);
#endif
  int n_support = 0;
  for (int b = 0; b < n_boot; b++) {
    const int *cb = col + (size_t)b * n_pos;
    double r0 = -loglk[0], r1 = -loglk[1], r2 = -loglk[2];
    for (int j = 0; j < n_pos; j++) {
      const double *s = site4 + (size_t)cb[j] * 4;
      r0 += s[0]; r1 += s[1]; r2 += s[2];
    }
    double res[3] = {r0, r1, r2};
    int i_best = 0;
    if (res[1] > res[i_best]) i_best = 1;
    if (res[2] > res[i_best]) i_best = 2;
    double d1 = res[i_best] - res[(i_best + 1) % 3];
    double d2 = res[i_best] - res[(i_best + 2) % 3];
    double rd = d1 < d2 ? d1 : d2;
    if (rd < delta) n_support++;
  }
  return n_support;
}
