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
/* AVX2: lanes over j (5 x 4 doubles)                                         */
/* ------------------------------------------------------------------------ */
__attribute__((target("avx2")))
static int post_aa_avx2(int n, const double *fm1, const double *fm2,
                        const double *cfT, const double *statinv,
                        const double *eiT, double tol, double *fout) {
  const __m256d zero = _mm256_setzero_pd();
  const __m256d si0 = _mm256_loadu_pd(statinv + 0), si1 = _mm256_loadu_pd(statinv + 4),
                si2 = _mm256_loadu_pd(statinv + 8), si3 = _mm256_loadu_pd(statinv + 12),
                si4 = _mm256_loadu_pd(statinv + 16);
  for (int p = 0; p < n; p++) {
    const double *a = fm1 + (size_t)p * NC;
    const double *b = fm2 + (size_t)p * NC;
    __m256d x0 = zero, x1 = zero, x2 = zero, x3 = zero, x4 = zero;
    __m256d y0 = zero, y1 = zero, y2 = zero, y3 = zero, y4 = zero;
    for (int k = 0; k < NC; k++) {
      const double *row = cfT + k * LD;
      __m256d ak = _mm256_broadcast_sd(a + k), bk = _mm256_broadcast_sd(b + k);
      __m256d c0 = _mm256_loadu_pd(row + 0), c1 = _mm256_loadu_pd(row + 4),
              c2 = _mm256_loadu_pd(row + 8), c3 = _mm256_loadu_pd(row + 12),
              c4 = _mm256_loadu_pd(row + 16);
      x0 = _mm256_add_pd(x0, _mm256_mul_pd(ak, c0));
      x1 = _mm256_add_pd(x1, _mm256_mul_pd(ak, c1));
      x2 = _mm256_add_pd(x2, _mm256_mul_pd(ak, c2));
      x3 = _mm256_add_pd(x3, _mm256_mul_pd(ak, c3));
      x4 = _mm256_add_pd(x4, _mm256_mul_pd(ak, c4));
      y0 = _mm256_add_pd(y0, _mm256_mul_pd(bk, c0));
      y1 = _mm256_add_pd(y1, _mm256_mul_pd(bk, c1));
      y2 = _mm256_add_pd(y2, _mm256_mul_pd(bk, c2));
      y3 = _mm256_add_pd(y3, _mm256_mul_pd(bk, c3));
      y4 = _mm256_add_pd(y4, _mm256_mul_pd(bk, c4));
    }
    /* value = (out1*out2)*statinv ; fPost = value >= 0 ? value : 0 */
    __m256d v0 = _mm256_mul_pd(_mm256_mul_pd(x0, y0), si0);
    __m256d v1 = _mm256_mul_pd(_mm256_mul_pd(x1, y1), si1);
    __m256d v2 = _mm256_mul_pd(_mm256_mul_pd(x2, y2), si2);
    __m256d v3 = _mm256_mul_pd(_mm256_mul_pd(x3, y3), si3);
    __m256d v4 = _mm256_mul_pd(_mm256_mul_pd(x4, y4), si4);
    /* (value >= 0) ? value : 0 ; NaN -> 0 exactly like the C ternary */
    v0 = _mm256_and_pd(v0, _mm256_cmp_pd(v0, zero, _CMP_GE_OQ));
    v1 = _mm256_and_pd(v1, _mm256_cmp_pd(v1, zero, _CMP_GE_OQ));
    v2 = _mm256_and_pd(v2, _mm256_cmp_pd(v2, zero, _CMP_GE_OQ));
    v3 = _mm256_and_pd(v3, _mm256_cmp_pd(v3, zero, _CMP_GE_OQ));
    v4 = _mm256_and_pd(v4, _mm256_cmp_pd(v4, zero, _CMP_GE_OQ));
    double fPost[NC] __attribute__((aligned(32)));
    _mm256_store_pd(fPost + 0, v0);
    _mm256_store_pd(fPost + 4, v1);
    _mm256_store_pd(fPost + 8, v2);
    _mm256_store_pd(fPost + 12, v3);
    _mm256_store_pd(fPost + 16, v4);
    /* sequential total, as vector_sum() */
    double tot = 0.0;
    for (int j = 0; j < NC; j++) tot += fPost[j];
    if (!(tot > tol)) return p + 1;
    __m256d inv = _mm256_set1_pd(1.0 / tot);
    _mm256_store_pd(fPost + 0, _mm256_mul_pd(v0, inv));
    _mm256_store_pd(fPost + 4, _mm256_mul_pd(v1, inv));
    _mm256_store_pd(fPost + 8, _mm256_mul_pd(v2, inv));
    _mm256_store_pd(fPost + 12, _mm256_mul_pd(v3, inv));
    _mm256_store_pd(fPost + 16, _mm256_mul_pd(v4, inv));
    /* rotation: o[j] = sum_k fPost[k]*eigeninv[j][k] */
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
    double *o = fout + (size_t)p * NC;
    _mm256_storeu_pd(o + 0, r0);
    _mm256_storeu_pd(o + 4, r1);
    _mm256_storeu_pd(o + 8, r2);
    _mm256_storeu_pd(o + 12, r3);
    _mm256_storeu_pd(o + 16, r4);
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
    _mm512_store_pd(fPost + 0, v0);
    _mm512_store_pd(fPost + 8, v1);
    _mm256_store_pd(fPost + 16, v2);
    double tot = 0.0;
    for (int j = 0; j < NC; j++) tot += fPost[j];
    if (!(tot > tol)) return p + 1;
    double invs = 1.0 / tot;
    __m512d inv = _mm512_set1_pd(invs);
    _mm512_store_pd(fPost + 0, _mm512_mul_pd(v0, inv));
    _mm512_store_pd(fPost + 8, _mm512_mul_pd(v1, inv));
    _mm256_store_pd(fPost + 16, _mm256_mul_pd(v2, _mm512_castpd512_pd256(inv)));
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
  if (__builtin_cpu_supports("avx512f")) return 2;
  if (__builtin_cpu_supports("avx2")) return 1;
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

__attribute__((target("avx2")))
static void lk4_avx2(int nc, const double *const *e, const double *const *a, const double *const *b, double *out) {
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
#endif

/* Process positions [start, end). Returns the number of vectors consumed from
   A (low 32 bits) and B (high 32 bits) so the caller can check them. */
FT_CLONES
long long ft_lk_mat_range(const ft_lk_args *g, int start, int end, double *lk_out, double *site_lk) {
  const int nc = g->nc;
  const double *fgap = g->code_freq + 127 * 20;
  long long iva = 0, ivb = 0;
  /* group buffers */
  const double *pe[4], *pa[4], *pb[4];
  int pos[4];
  double mixa[4][20], mixb[4][20];
  double res[4];
  int ng = 0;
#if FT_X86
  const int use_simd = ft_simd_level() >= 1;
#else
  const int use_simd = 0;
#endif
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
#if FT_X86
      if (use_simd) lk4_avx2(nc, pe, pa, pb, res);
      else
#endif
        for (int k = 0; k < 4; k++) res[k] = lk_scalar(nc, pe[k], pa[k], pb[k]);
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
__attribute__((target("avx2")))
static void pd_dot4_avx2(int nc, const double *const *a, const double *const *b, const double *e, double *out) {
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

/* Pieces for positions [start,end): wout[i-start] = w1*w2 (or 0 if the
   position does not contribute), pout[i-start] = piece.
   used[0..1] = vectors consumed from p1 / p2. */
FT_CLONES
void ft_pd_pieces(const ft_pd_args *g, int start, int end, double *wout, double *pout, long long *used) {
  const int nc = g->nc;
  const double *e = g->dist ? g->eigenval : NULL;
  long long iv1 = 0, iv2 = 0;
  const double *ga[4], *gb[4];
  int gi[4];
  int ng = 0;
  double res[4];
#if FT_X86
  const int use_simd = ft_simd_level() >= 1;
#else
  const int use_simd = 0;
#endif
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
        piece = 0.0; /* filled by the group */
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
#if FT_X86
      if (use_simd) pd_dot4_avx2(nc, ga, gb, e, res);
      else
#endif
        for (int q = 0; q < 4; q++) res[q] = pd_dot_scalar(nc, ga[q], gb[q], e);
      for (int q = 0; q < 4; q++) pout[gi[q]] = res[q];
      ng = 0;
    }
  }
  for (int q = 0; q < ng; q++) pout[gi[q]] = pd_dot_scalar(nc, ga[q], gb[q], e);
  used[0] = iv1;
  used[1] = iv2;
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

/* Whole-profile serial ProfileDist: returns top/denom and vectors used. */
void ft_profile_dist(const ft_pd_args *g, int n, double *top, double *denom, long long *used) {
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
__attribute__((target("avx2")))
static void avg_total4_avx2(int nc, double *const *f, const double *et, double *out) {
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

FT_CLONES
void ft_avg_vectors(const ft_avg_args *g, int start, int end, long long *used) {
  const int nc = g->nc;
  long long iv1 = 0, iv2 = 0, ivo = 0;
  const double w1f = g->bw, w2f = 1.0 - g->bw;
  double *grp[4];
  int ng = 0;
  double res[4];
#if FT_X86
  const int use_simd = ft_simd_level() >= 1;
#else
  const int use_simd = 0;
#endif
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
#if FT_X86
      if (use_simd) avg_total4_avx2(nc, grp, g->eigentot, res);
      else
#endif
        for (int q = 0; q < 4; q++) res[q] = avg_total_scalar(grp[q], g->eigentot, nc);
      for (int q = 0; q < 4; q++) avg_finish(grp[q], res[q], g);
      ng = 0;
    }
  }
  for (int q = 0; q < ng; q++) avg_finish(grp[q], avg_total_scalar(grp[q], g->eigentot, nc), g);
  used[0] = iv1;
  used[1] = iv2;
  used[2] = ivo;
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
__attribute__((target("avx2")))
static void jc_vv4_avx2(const double *const *fa, const double *const *fb, const double *ps,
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
#endif

FT_CLONES
long long ft_lk_jc_range(const ft_jc_args *g, int start, int end, double *lk_out, double *site_lk) {
  long long iva = 0, ivb = 0;
  const double *ga[4], *gb[4];
  double gps[4], gpd[4], res[4];
  int gpos[4];
  int ng = 0;
#if FT_X86
  const int use_simd = ft_simd_level() >= 1;
#else
  const int use_simd = 0;
#endif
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
#if FT_X86
        if (use_simd) jc_vv4_avx2(ga, gb, gps, gpd, res);
        else
#endif
          for (int q = 0; q < 4; q++) res[q] = jc_vv(ga[q], gb[q], gps[q], gpd[q]);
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
