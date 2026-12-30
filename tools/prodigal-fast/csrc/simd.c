/* Portable C SIMD kernels with runtime CPUID dispatch (never -march=native). */
#include <stdint.h>
#include <stddef.h>
int pf_simd_level(void) {
#if defined(__x86_64__)
  __builtin_cpu_init();
  if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw")) return 2;
  if (__builtin_cpu_supports("avx2")) return 1;
#endif
  return 0;
}

/* Upstream-composition score of start nodes, 8 nodes per block.
 * Legacy idx layout: [blk][32 terms][8 lanes], each entry = term*4 + base (0..127).
 * Packed idx layout: [blk][32 terms][2 bytes], each byte packs 4 2-bit bases
 * (lane0 in bits 0..1, lane1 in bits 2..3, lane2 in bits 4..5, lane3 in bits 6..7).
 * Each lane accumulates its 32 terms strictly in order starting from 0.0,
 * exactly like upstream's scalar loop, so every lane is bit-identical. */
#if defined(__x86_64__)
#include <immintrin.h>

/* 256-entry compile-time permutation table for AVX2 vpermd: maps 4 packed 2-bit
 * bases (b0,b1,b2,b3) to 8 32-bit lane indices [2*b0, 2*b0+1, ..., 2*b3, 2*b3+1]
 * selecting 4 doubles from wc = _mm256_loadu_pd(w + c*4) in a single vpermd. */
#define PF_P1(x) { \
  2 * ((x) & 3), 2 * ((x) & 3) + 1, \
  2 * (((x) >> 2) & 3), 2 * (((x) >> 2) & 3) + 1, \
  2 * (((x) >> 4) & 3), 2 * (((x) >> 4) & 3) + 1, \
  2 * (((x) >> 6) & 3), 2 * (((x) >> 6) & 3) + 1 \
}
#define PF_P4(x) PF_P1(x), PF_P1((x)+1), PF_P1((x)+2), PF_P1((x)+3)
#define PF_P16(x) PF_P4(x), PF_P4((x)+4), PF_P4((x)+8), PF_P4((x)+12)
#define PF_P64(x) PF_P16(x), PF_P16((x)+16), PF_P16((x)+32), PF_P16((x)+48)
static const int32_t pf_perm4[256][8] __attribute__((aligned(32))) = {
  PF_P64(0), PF_P64(64), PF_P64(128), PF_P64(192)
};
#undef PF_P64
#undef PF_P16
#undef PF_P4
#undef PF_P1

__attribute__((target("avx512f")))
static void ups_avx512(const uint8_t *idx, size_t nblk, const double *w, double *out) {
  for (size_t b = 0; b < nblk; b++) {
    const uint8_t *p = idx + b * 256;
    __m512d acc = _mm512_setzero_pd();
    for (int c = 0; c < 32; c++) {
      __m256i ix = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(p + c * 8)));
      acc = _mm512_add_pd(acc, _mm512_i32gather_pd(ix, w, 8));
    }
    _mm512_storeu_pd(out + b * 8, acc);
  }
}
__attribute__((target("avx2")))
static void ups_avx2(const uint8_t *idx, size_t nblk, const double *w, double *out) {
  for (size_t b = 0; b < nblk; b++) {
    const uint8_t *p = idx + b * 256;
    __m256d a0 = _mm256_setzero_pd(), a1 = _mm256_setzero_pd();
    for (int c = 0; c < 32; c++) {
      const uint8_t *q = p + c * 8;
      a0 = _mm256_add_pd(a0, _mm256_set_pd(w[q[3]], w[q[2]], w[q[1]], w[q[0]]));
      a1 = _mm256_add_pd(a1, _mm256_set_pd(w[q[7]], w[q[6]], w[q[5]], w[q[4]]));
    }
    _mm256_storeu_pd(out + b * 8, a0);
    _mm256_storeu_pd(out + b * 8 + 4, a1);
  }
}

__attribute__((target("avx2")))
static void ups_packed_avx2(const uint8_t *idx, size_t nblk, const double *w, double *out) {
  size_t b = 0;
  /* Unroll 2 blocks (16 nodes) at a time so each wc = w[c*4..c*4+4] is loaded once per 16 nodes. */
  for (; b + 1 < nblk; b += 2) {
    const uint8_t *p0 = idx + b * 64;
    const uint8_t *p1 = p0 + 64;
    __m256d a0 = _mm256_setzero_pd(), a1 = _mm256_setzero_pd();
    __m256d a2 = _mm256_setzero_pd(), a3 = _mm256_setzero_pd();
    for (int c = 0; c < 32; c++) {
      __m256i wc = _mm256_castpd_si256(_mm256_loadu_pd(w + c * 4));
      __m256i i0 = _mm256_load_si256((const __m256i *)pf_perm4[p0[2 * c]]);
      __m256i i1 = _mm256_load_si256((const __m256i *)pf_perm4[p0[2 * c + 1]]);
      __m256i i2 = _mm256_load_si256((const __m256i *)pf_perm4[p1[2 * c]]);
      __m256i i3 = _mm256_load_si256((const __m256i *)pf_perm4[p1[2 * c + 1]]);
      a0 = _mm256_add_pd(a0, _mm256_castsi256_pd(_mm256_permutevar8x32_epi32(wc, i0)));
      a1 = _mm256_add_pd(a1, _mm256_castsi256_pd(_mm256_permutevar8x32_epi32(wc, i1)));
      a2 = _mm256_add_pd(a2, _mm256_castsi256_pd(_mm256_permutevar8x32_epi32(wc, i2)));
      a3 = _mm256_add_pd(a3, _mm256_castsi256_pd(_mm256_permutevar8x32_epi32(wc, i3)));
    }
    _mm256_storeu_pd(out + b * 8, a0);
    _mm256_storeu_pd(out + b * 8 + 4, a1);
    _mm256_storeu_pd(out + b * 8 + 8, a2);
    _mm256_storeu_pd(out + b * 8 + 12, a3);
  }
  for (; b < nblk; b++) {
    const uint8_t *p = idx + b * 64;
    __m256d a0 = _mm256_setzero_pd(), a1 = _mm256_setzero_pd();
    for (int c = 0; c < 32; c++) {
      __m256i wc = _mm256_castpd_si256(_mm256_loadu_pd(w + c * 4));
      __m256i i0 = _mm256_load_si256((const __m256i *)pf_perm4[p[2 * c]]);
      __m256i i1 = _mm256_load_si256((const __m256i *)pf_perm4[p[2 * c + 1]]);
      a0 = _mm256_add_pd(a0, _mm256_castsi256_pd(_mm256_permutevar8x32_epi32(wc, i0)));
      a1 = _mm256_add_pd(a1, _mm256_castsi256_pd(_mm256_permutevar8x32_epi32(wc, i1)));
    }
    _mm256_storeu_pd(out + b * 8, a0);
    _mm256_storeu_pd(out + b * 8 + 4, a1);
  }
}

__attribute__((target("avx512f")))
static void ups_packed_avx512(const uint8_t *idx, size_t nblk, const double *w, double *out) {
  for (size_t b = 0; b < nblk; b++) {
    const uint8_t *p = idx + b * 64;
    __m256d a0 = _mm256_setzero_pd(), a1 = _mm256_setzero_pd();
    for (int c = 0; c < 32; c++) {
      __m256i wc = _mm256_castpd_si256(_mm256_loadu_pd(w + c * 4));
      __m256i i0 = _mm256_load_si256((const __m256i *)pf_perm4[p[2 * c]]);
      __m256i i1 = _mm256_load_si256((const __m256i *)pf_perm4[p[2 * c + 1]]);
      a0 = _mm256_add_pd(a0, _mm256_castsi256_pd(_mm256_permutevar8x32_epi32(wc, i0)));
      a1 = _mm256_add_pd(a1, _mm256_castsi256_pd(_mm256_permutevar8x32_epi32(wc, i1)));
    }
    _mm256_storeu_pd(out + b * 8, a0);
    _mm256_storeu_pd(out + b * 8 + 4, a1);
  }
}
#endif

static void ups_scalar(const uint8_t *idx, size_t nblk, const double *w, double *out) {
  for (size_t b = 0; b < nblk; b++) {
    const uint8_t *p = idx + b * 256;
    double a[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int c = 0; c < 32; c++)
      for (int l = 0; l < 8; l++) a[l] = a[l] + w[p[c * 8 + l]];
    for (int l = 0; l < 8; l++) out[b * 8 + l] = a[l];
  }
}

static void ups_packed_scalar(const uint8_t *idx, size_t nblk, const double *w, double *out) {
  for (size_t b = 0; b < nblk; b++) {
    const uint8_t *p = idx + b * 64;
    double a[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int c = 0; c < 32; c++) {
      const double *wc = w + c * 4;
      uint8_t x0 = p[2 * c];
      uint8_t x1 = p[2 * c + 1];
      a[0] = a[0] + wc[x0 & 3];
      a[1] = a[1] + wc[(x0 >> 2) & 3];
      a[2] = a[2] + wc[(x0 >> 4) & 3];
      a[3] = a[3] + wc[(x0 >> 6) & 3];
      a[4] = a[4] + wc[x1 & 3];
      a[5] = a[5] + wc[(x1 >> 2) & 3];
      a[6] = a[6] + wc[(x1 >> 4) & 3];
      a[7] = a[7] + wc[(x1 >> 6) & 3];
    }
    for (int l = 0; l < 8; l++) out[b * 8 + l] = a[l];
  }
}

void pf_ups_sum(int level, const uint8_t *idx, size_t nblk, const double *w, double *out) {
#if defined(__x86_64__)
  if (level >= 2) { ups_avx512(idx, nblk, w, out); return; }
  if (level >= 1) { ups_avx2(idx, nblk, w, out); return; }
#endif
  ups_scalar(idx, nblk, w, out);
}

void pf_ups_sum_packed(int level, const uint8_t *idx, size_t nblk, const double *w, double *out) {
#if defined(__x86_64__)
  if (level >= 2) { ups_packed_avx512(idx, nblk, w, out); return; }
  if (level >= 1) { ups_packed_avx2(idx, nblk, w, out); return; }
#endif
  ups_packed_scalar(idx, nblk, w, out);
}

/* Coding-score addition chains for up to 8 models at once (lane = model). */
#if defined(__x86_64__)
__attribute__((target("avx512f")))
static void chain_avx512(const uint16_t *terms, const uint32_t *ev, size_t nev, const double *dc, const int32_t *mids, int nm,
                         double *out, size_t nn) {
  int32_t offs[8];
  for (int l = 0; l < 8; l++) offs[l] = mids[l < nm ? l : 0] * 4096;
  __m256i off = _mm256_loadu_si256((const __m256i *)offs);
  __m512d s = _mm512_setzero_pd();
  size_t k = 0;
  double tmp[8];
  for (size_t e = 0; e < nev; e++) {
    size_t end = ev[2 * e];
    uint32_t node = ev[2 * e + 1];
    for (; k < end; k++) {
      __m256i ix = _mm256_add_epi32(off, _mm256_set1_epi32(terms[k]));
      s = _mm512_add_pd(s, _mm512_i32gather_pd(ix, dc, 8));
    }
    if (node == 0xffffffffu) {
      s = _mm512_setzero_pd();
    } else {
      _mm512_storeu_pd(tmp, s);
      for (int l = 0; l < nm; l++) out[(size_t)l * nn + node] = tmp[l];
    }
  }
}
__attribute__((target("avx2")))
static void chain_avx2(const uint16_t *terms, const uint32_t *ev, size_t nev, const double *dc, const int32_t *mids, int nm,
                       double *out, size_t nn) {
  const double *d[8];
  for (int l = 0; l < 8; l++) d[l] = dc + (size_t)mids[l < nm ? l : 0] * 4096;
  __m256d s0 = _mm256_setzero_pd(), s1 = _mm256_setzero_pd();
  size_t k = 0;
  double tmp[8];
  int two = nm > 4;
  for (size_t e = 0; e < nev; e++) {
    size_t end = ev[2 * e];
    uint32_t node = ev[2 * e + 1];
    if (two) {
      for (; k < end; k++) {
        uint16_t t = terms[k];
        s0 = _mm256_add_pd(s0, _mm256_set_pd(d[3][t], d[2][t], d[1][t], d[0][t]));
        s1 = _mm256_add_pd(s1, _mm256_set_pd(d[7][t], d[6][t], d[5][t], d[4][t]));
      }
    } else {
      for (; k < end; k++) {
        uint16_t t = terms[k];
        s0 = _mm256_add_pd(s0, _mm256_set_pd(d[3][t], d[2][t], d[1][t], d[0][t]));
      }
    }
    if (node == 0xffffffffu) {
      s0 = _mm256_setzero_pd();
      s1 = _mm256_setzero_pd();
    } else {
      _mm256_storeu_pd(tmp, s0);
      if (two) _mm256_storeu_pd(tmp + 4, s1);
      for (int l = 0; l < nm; l++) out[(size_t)l * nn + node] = tmp[l];
    }
  }
}

/* Zero-gather contiguous coding-chain kernel over transposed [4096][stride] table.
 * Evaluates nm (1..=16) contiguous columns starting at dc_t + col0 using
 * contiguous vector loads (1-2 cache lines per hexamer instead of 8-16 scattered). */
__attribute__((target("avx512f")))
static void chain_contig_avx512(const uint16_t *terms, const uint32_t *ev, size_t nev, const double *dc_t,
                                size_t stride, size_t col0, int nm, double *out, size_t nn) {
  const double *base = dc_t + col0;
  size_t k = 0;
  double tmp[16];
  if (nm > 8) {
    __m512d s0 = _mm512_setzero_pd(), s1 = _mm512_setzero_pd();
    for (size_t e = 0; e < nev; e++) {
      size_t end = ev[2 * e];
      uint32_t node = ev[2 * e + 1];
      for (; k < end; k++) {
        const double *row = base + (size_t)terms[k] * stride;
        s0 = _mm512_add_pd(s0, _mm512_loadu_pd(row));
        s1 = _mm512_add_pd(s1, _mm512_loadu_pd(row + 8));
      }
      if (node == 0xffffffffu) {
        s0 = _mm512_setzero_pd();
        s1 = _mm512_setzero_pd();
      } else {
        _mm512_storeu_pd(tmp, s0);
        _mm512_storeu_pd(tmp + 8, s1);
        for (int l = 0; l < nm; l++) out[(size_t)l * nn + node] = tmp[l];
      }
    }
  } else {
    __m512d s0 = _mm512_setzero_pd();
    for (size_t e = 0; e < nev; e++) {
      size_t end = ev[2 * e];
      uint32_t node = ev[2 * e + 1];
      for (; k < end; k++) {
        const double *row = base + (size_t)terms[k] * stride;
        s0 = _mm512_add_pd(s0, _mm512_loadu_pd(row));
      }
      if (node == 0xffffffffu) {
        s0 = _mm512_setzero_pd();
      } else {
        _mm512_storeu_pd(tmp, s0);
        for (int l = 0; l < nm; l++) out[(size_t)l * nn + node] = tmp[l];
      }
    }
  }
}

__attribute__((target("avx2")))
static void chain_contig_avx2(const uint16_t *terms, const uint32_t *ev, size_t nev, const double *dc_t,
                              size_t stride, size_t col0, int nm, double *out, size_t nn) {
  const double *base = dc_t + col0;
  size_t k = 0;
  double tmp[16];
  if (nm > 12) {
    __m256d s0 = _mm256_setzero_pd(), s1 = _mm256_setzero_pd();
    __m256d s2 = _mm256_setzero_pd(), s3 = _mm256_setzero_pd();
    for (size_t e = 0; e < nev; e++) {
      size_t end = ev[2 * e];
      uint32_t node = ev[2 * e + 1];
      for (; k < end; k++) {
        const double *row = base + (size_t)terms[k] * stride;
        s0 = _mm256_add_pd(s0, _mm256_loadu_pd(row));
        s1 = _mm256_add_pd(s1, _mm256_loadu_pd(row + 4));
        s2 = _mm256_add_pd(s2, _mm256_loadu_pd(row + 8));
        s3 = _mm256_add_pd(s3, _mm256_loadu_pd(row + 12));
      }
      if (node == 0xffffffffu) {
        s0 = _mm256_setzero_pd(); s1 = _mm256_setzero_pd();
        s2 = _mm256_setzero_pd(); s3 = _mm256_setzero_pd();
      } else {
        _mm256_storeu_pd(tmp, s0); _mm256_storeu_pd(tmp + 4, s1);
        _mm256_storeu_pd(tmp + 8, s2); _mm256_storeu_pd(tmp + 12, s3);
        for (int l = 0; l < nm; l++) out[(size_t)l * nn + node] = tmp[l];
      }
    }
  } else if (nm > 8) {
    __m256d s0 = _mm256_setzero_pd(), s1 = _mm256_setzero_pd(), s2 = _mm256_setzero_pd();
    for (size_t e = 0; e < nev; e++) {
      size_t end = ev[2 * e];
      uint32_t node = ev[2 * e + 1];
      for (; k < end; k++) {
        const double *row = base + (size_t)terms[k] * stride;
        s0 = _mm256_add_pd(s0, _mm256_loadu_pd(row));
        s1 = _mm256_add_pd(s1, _mm256_loadu_pd(row + 4));
        s2 = _mm256_add_pd(s2, _mm256_loadu_pd(row + 8));
      }
      if (node == 0xffffffffu) {
        s0 = _mm256_setzero_pd(); s1 = _mm256_setzero_pd(); s2 = _mm256_setzero_pd();
      } else {
        _mm256_storeu_pd(tmp, s0); _mm256_storeu_pd(tmp + 4, s1); _mm256_storeu_pd(tmp + 8, s2);
        for (int l = 0; l < nm; l++) out[(size_t)l * nn + node] = tmp[l];
      }
    }
  } else if (nm > 4) {
    __m256d s0 = _mm256_setzero_pd(), s1 = _mm256_setzero_pd();
    for (size_t e = 0; e < nev; e++) {
      size_t end = ev[2 * e];
      uint32_t node = ev[2 * e + 1];
      for (; k < end; k++) {
        const double *row = base + (size_t)terms[k] * stride;
        s0 = _mm256_add_pd(s0, _mm256_loadu_pd(row));
        s1 = _mm256_add_pd(s1, _mm256_loadu_pd(row + 4));
      }
      if (node == 0xffffffffu) {
        s0 = _mm256_setzero_pd(); s1 = _mm256_setzero_pd();
      } else {
        _mm256_storeu_pd(tmp, s0); _mm256_storeu_pd(tmp + 4, s1);
        for (int l = 0; l < nm; l++) out[(size_t)l * nn + node] = tmp[l];
      }
    }
  } else {
    __m256d s0 = _mm256_setzero_pd();
    for (size_t e = 0; e < nev; e++) {
      size_t end = ev[2 * e];
      uint32_t node = ev[2 * e + 1];
      for (; k < end; k++) {
        const double *row = base + (size_t)terms[k] * stride;
        s0 = _mm256_add_pd(s0, _mm256_loadu_pd(row));
      }
      if (node == 0xffffffffu) {
        s0 = _mm256_setzero_pd();
      } else {
        _mm256_storeu_pd(tmp, s0);
        for (int l = 0; l < nm; l++) out[(size_t)l * nn + node] = tmp[l];
      }
    }
  }
}
#endif

static void chain_scalar(const uint16_t *terms, const uint32_t *ev, size_t nev, const double *dc, const int32_t *mids, int nm,
                         double *out, size_t nn) {
  double s[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  size_t k = 0;
  for (size_t e = 0; e < nev; e++) {
    size_t end = ev[2 * e];
    uint32_t node = ev[2 * e + 1];
    for (; k < end; k++)
      for (int l = 0; l < nm; l++) s[l] = s[l] + dc[(size_t)mids[l] * 4096 + terms[k]];
    if (node == 0xffffffffu) {
      for (int l = 0; l < 8; l++) s[l] = 0.0;
    } else {
      for (int l = 0; l < nm; l++) out[(size_t)l * nn + node] = s[l];
    }
  }
}

static void chain_contig_scalar(const uint16_t *terms, const uint32_t *ev, size_t nev, const double *dc_t,
                                size_t stride, size_t col0, int nm, double *out, size_t nn) {
  const double *base = dc_t + col0;
  double s[16] = {0};
  size_t k = 0;
  for (size_t e = 0; e < nev; e++) {
    size_t end = ev[2 * e];
    uint32_t node = ev[2 * e + 1];
    for (; k < end; k++) {
      const double *row = base + (size_t)terms[k] * stride;
      for (int l = 0; l < nm; l++) s[l] = s[l] + row[l];
    }
    if (node == 0xffffffffu) {
      for (int l = 0; l < nm; l++) s[l] = 0.0;
    } else {
      for (int l = 0; l < nm; l++) out[(size_t)l * nn + node] = s[l];
    }
  }
}

void pf_chain_multi(int level, const uint16_t *terms, const uint32_t *ev, size_t nev, const double *dc,
                    const int32_t *mids, int nm, double *out, size_t nn) {
#if defined(__x86_64__)
  if (level >= 2) { chain_avx512(terms, ev, nev, dc, mids, nm, out, nn); return; }
  if (level >= 1) { chain_avx2(terms, ev, nev, dc, mids, nm, out, nn); return; }
#endif
  chain_scalar(terms, ev, nev, dc, mids, nm, out, nn);
}

void pf_chain_contig(int level, const uint16_t *terms, const uint32_t *ev, size_t nev, const double *dc_t,
                     size_t stride, size_t col0, int nm, double *out, size_t nn) {
#if defined(__x86_64__)
  if (level >= 2) { chain_contig_avx512(terms, ev, nev, dc_t, stride, col0, nm, out, nn); return; }
  if (level >= 1) { chain_contig_avx2(terms, ev, nev, dc_t, stride, col0, nm, out, nn); return; }
#endif
  chain_contig_scalar(terms, ev, nev, dc_t, stride, col0, nm, out, nn);
}
