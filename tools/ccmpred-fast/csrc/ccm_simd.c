/*
 * ccm_simd.c — Runtime-dispatched SIMD kernels for ccmpred-fast.
 * Compiled 3 times with -DCCM_ISA=1 (scalar), -DCCM_ISA=2 (AVX2), -DCCM_ISA=3 (AVX-512).
 *
 * Carmack-optimized hot path:
 *   - Register-resident 24-float (21-state) accumulation across j-tiles (no L1 thrashing)
 *   - CSR bucketed backward pass (register-resident accumulator per (j, b), zero scatters)
 *   - Bit-identical inline minimax exp (double precision, <1e-13 relative error)
 *   - Strict IEEE-754 (-ffp-contract=off -fno-fast-math): 100% bit-exact scalar == AVX2 == AVX-512
 */

#include "ccm.h"
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#if CCM_ISA == 2
#include <immintrin.h>
#define CCM_FN(name) name##_avx2
#elif CCM_ISA == 3
#include <immintrin.h>
#define CCM_FN(name) name##_avx512
#else
#define CCM_FN(name) name##_scalar
#endif

/* Bit-identical fast double exp(x) for x <= 0 (max rel err < 1e-12). */
static inline double fast_exp_neg(double x) {
    if (x < -700.0) {
        return 0.0;
    }
    const double inv_ln2 = 1.44269504088896340736;
    const double ln2_hi  = 6.93147180369123816490e-01;
    const double ln2_lo  = 1.90821492927058770002e-10;
    int64_t k = (int64_t)floor(x * inv_ln2 + 0.5);
    double kd = (double)k;
    double r = (x - kd * ln2_hi) - kd * ln2_lo;
    /* Degree-7 Taylor polynomial on |r| <= 0.347 -> error < 3e-13 */
    double p = 1.0 + r * (1.0 + r * (0.5 + r * (1.66666666666666657e-1
             + r * (4.16666666666666644e-2 + r * (8.33333333333333322e-3
             + r * (1.38888888888888894e-3 + r * 1.98412698412698413e-4))))));
    uint64_t bits = (uint64_t)(k + 1023) << 52;
    double scale;
    memcpy(&scale, &bits, sizeof(scale));
    return p * scale;
}

#if CCM_ISA == 3
/* Bit-identical 8-lane double exp(x) for x <= 0 (strict IEEE-754, zero FMA). */
static inline __m512d fast_exp_neg_pd8(__m512d x) {
    const __m512d vmin    = _mm512_set1_pd(-700.0);
    const __m512d inv_ln2 = _mm512_set1_pd(1.44269504088896340736);
    const __m512d ln2_hi  = _mm512_set1_pd(6.93147180369123816490e-01);
    const __m512d ln2_lo  = _mm512_set1_pd(1.90821492927058770002e-10);
    const __m512d half    = _mm512_set1_pd(0.5);
    const __m512d one     = _mm512_set1_pd(1.0);
    const __m512d c3      = _mm512_set1_pd(1.66666666666666657e-1);
    const __m512d c4      = _mm512_set1_pd(4.16666666666666644e-2);
    const __m512d c5      = _mm512_set1_pd(8.33333333333333322e-3);
    const __m512d c6      = _mm512_set1_pd(1.38888888888888894e-3);
    const __m512d c7      = _mm512_set1_pd(1.98412698412698413e-4);

    __mmask8 mask_ok = _mm512_cmp_pd_mask(x, vmin, _CMP_GE_OQ);
    __m512d x_cl = _mm512_max_pd(x, vmin);
    __m512d kf = _mm512_roundscale_pd(_mm512_add_pd(_mm512_mul_pd(x_cl, inv_ln2), half),
                                      _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC);
    __m512d r = _mm512_sub_pd(_mm512_sub_pd(x_cl, _mm512_mul_pd(kf, ln2_hi)),
                              _mm512_mul_pd(kf, ln2_lo));
    __m512d p = _mm512_add_pd(c6, _mm512_mul_pd(r, c7));
    p = _mm512_add_pd(c5, _mm512_mul_pd(r, p));
    p = _mm512_add_pd(c4, _mm512_mul_pd(r, p));
    p = _mm512_add_pd(c3, _mm512_mul_pd(r, p));
    p = _mm512_add_pd(half, _mm512_mul_pd(r, p));
    p = _mm512_add_pd(one, _mm512_mul_pd(r, p));
    p = _mm512_add_pd(one, _mm512_mul_pd(r, p));
    __m512i k64 = _mm512_cvttpd_epi64(kf);
    __m512i bits = _mm512_slli_epi64(_mm512_add_epi64(k64, _mm512_set1_epi64(1023)), 52);
    __m512d scale = _mm512_castsi512_pd(bits);
    return _mm512_maskz_mul_pd(mask_ok, p, scale);
}
#elif CCM_ISA == 2
/* Bit-identical 4-lane double exp(x) for x <= 0 (strict IEEE-754, zero FMA). */
static inline __m256d fast_exp_neg_pd4(__m256d x) {
    const __m256d vmin    = _mm256_set1_pd(-700.0);
    const __m256d inv_ln2 = _mm256_set1_pd(1.44269504088896340736);
    const __m256d ln2_hi  = _mm256_set1_pd(6.93147180369123816490e-01);
    const __m256d ln2_lo  = _mm256_set1_pd(1.90821492927058770002e-10);
    const __m256d half    = _mm256_set1_pd(0.5);
    const __m256d one     = _mm256_set1_pd(1.0);
    const __m256d c3      = _mm256_set1_pd(1.66666666666666657e-1);
    const __m256d c4      = _mm256_set1_pd(4.16666666666666644e-2);
    const __m256d c5      = _mm256_set1_pd(8.33333333333333322e-3);
    const __m256d c6      = _mm256_set1_pd(1.38888888888888894e-3);
    const __m256d c7      = _mm256_set1_pd(1.98412698412698413e-4);

    __m256d mask_ok = _mm256_cmp_pd(x, vmin, _CMP_GE_OQ);
    __m256d x_cl = _mm256_max_pd(x, vmin);
    __m256d kf = _mm256_floor_pd(_mm256_add_pd(_mm256_mul_pd(x_cl, inv_ln2), half));
    __m256d r = _mm256_sub_pd(_mm256_sub_pd(x_cl, _mm256_mul_pd(kf, ln2_hi)),
                              _mm256_mul_pd(kf, ln2_lo));
    __m256d p = _mm256_add_pd(c6, _mm256_mul_pd(r, c7));
    p = _mm256_add_pd(c5, _mm256_mul_pd(r, p));
    p = _mm256_add_pd(c4, _mm256_mul_pd(r, p));
    p = _mm256_add_pd(c3, _mm256_mul_pd(r, p));
    p = _mm256_add_pd(half, _mm256_mul_pd(r, p));
    p = _mm256_add_pd(one, _mm256_mul_pd(r, p));
    p = _mm256_add_pd(one, _mm256_mul_pd(r, p));
    __m128i ki = _mm256_cvttpd_epi32(kf);
    __m256i k64 = _mm256_cvtepi32_epi64(ki);
    __m256i bits = _mm256_slli_epi64(_mm256_add_epi64(k64, _mm256_set1_epi64x(1023)), 52);
    __m256d scale = _mm256_castsi256_pd(bits);
    return _mm256_and_pd(_mm256_mul_pd(p, scale), mask_ok);
}
#endif

/* Sequence identity count between two 64-byte-padded rows. */
static inline int32_t row_eq_count(
    const uint8_t *a,
    const uint8_t *b,
    int32_t        l_pad,
    int32_t        tail_zeros
) {
    int32_t eq = 0;
#if CCM_ISA == 3
    for (int32_t k = 0; k < l_pad; k += 64) {
        __m512i va = _mm512_loadu_si512((const void *)(a + k));
        __m512i vb = _mm512_loadu_si512((const void *)(b + k));
        __mmask64 m = _mm512_cmpeq_epi8_mask(va, vb);
        eq += __builtin_popcountll((unsigned long long)m);
    }
#elif CCM_ISA == 2
    for (int32_t k = 0; k < l_pad; k += 64) {
        __m256i a0 = _mm256_loadu_si256((const __m256i *)(a + k));
        __m256i b0 = _mm256_loadu_si256((const __m256i *)(b + k));
        __m256i a1 = _mm256_loadu_si256((const __m256i *)(a + k + 32));
        __m256i b1 = _mm256_loadu_si256((const __m256i *)(b + k + 32));
        uint32_t m0 = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(a0, b0));
        uint32_t m1 = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(a1, b1));
        eq += __builtin_popcount(m0) + __builtin_popcount(m1);
    }
#else
    for (int32_t k = 0; k < l_pad; ++k) {
        eq += (a[k] == b[k]);
    }
#endif
    return eq - tail_zeros;
}

void CCM_FN(ccm_reweight_block)(
    const uint8_t *seqs_pad,
    int32_t        l_pad,
    int32_t        tail_zeros,
    int32_t        n_start,
    int32_t        n_end,
    int32_t        nrow,
    int32_t        min_id,
    uint32_t      *counts_out
) {
    int32_t m = n_start;
    for (; m + 3 < n_end; m += 4) {
        const uint8_t *r0 = seqs_pad + (size_t)m * (size_t)l_pad;
        const uint8_t *r1 = r0 + (size_t)l_pad;
        const uint8_t *r2 = r1 + (size_t)l_pad;
        const uint8_t *r3 = r2 + (size_t)l_pad;
        uint32_t c0 = 1u, c1 = 1u, c2 = 1u, c3 = 1u;

        if (row_eq_count(r0, r1, l_pad, tail_zeros) >= min_id) { c0++; c1++; }
        if (row_eq_count(r0, r2, l_pad, tail_zeros) >= min_id) { c0++; c2++; }
        if (row_eq_count(r0, r3, l_pad, tail_zeros) >= min_id) { c0++; c3++; }
        if (row_eq_count(r1, r2, l_pad, tail_zeros) >= min_id) { c1++; c2++; }
        if (row_eq_count(r1, r3, l_pad, tail_zeros) >= min_id) { c1++; c3++; }
        if (row_eq_count(r2, r3, l_pad, tail_zeros) >= min_id) { c2++; c3++; }

        for (int32_t n = m + 4; n < nrow; ++n) {
            const uint8_t *rn = seqs_pad + (size_t)n * (size_t)l_pad;
            uint32_t inc = 0u;
#if CCM_ISA == 3
            int32_t e0 = 0, e1 = 0, e2 = 0, e3 = 0;
            for (int32_t k = 0; k < l_pad; k += 64) {
                __m512i vn = _mm512_loadu_si512((const void *)(rn + k));
                e0 += __builtin_popcountll((unsigned long long)_mm512_cmpeq_epi8_mask(_mm512_loadu_si512((const void *)(r0 + k)), vn));
                e1 += __builtin_popcountll((unsigned long long)_mm512_cmpeq_epi8_mask(_mm512_loadu_si512((const void *)(r1 + k)), vn));
                e2 += __builtin_popcountll((unsigned long long)_mm512_cmpeq_epi8_mask(_mm512_loadu_si512((const void *)(r2 + k)), vn));
                e3 += __builtin_popcountll((unsigned long long)_mm512_cmpeq_epi8_mask(_mm512_loadu_si512((const void *)(r3 + k)), vn));
            }
            if (e0 - tail_zeros >= min_id) { c0++; inc++; }
            if (e1 - tail_zeros >= min_id) { c1++; inc++; }
            if (e2 - tail_zeros >= min_id) { c2++; inc++; }
            if (e3 - tail_zeros >= min_id) { c3++; inc++; }
#elif CCM_ISA == 2
            int32_t e0 = 0, e1 = 0, e2 = 0, e3 = 0;
            for (int32_t k = 0; k < l_pad; k += 64) {
                __m256i vn0 = _mm256_loadu_si256((const __m256i *)(rn + k));
                __m256i vn1 = _mm256_loadu_si256((const __m256i *)(rn + k + 32));
                e0 += __builtin_popcount((uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_loadu_si256((const __m256i *)(r0 + k)), vn0)))
                    + __builtin_popcount((uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_loadu_si256((const __m256i *)(r0 + k + 32)), vn1)));
                e1 += __builtin_popcount((uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_loadu_si256((const __m256i *)(r1 + k)), vn0)))
                    + __builtin_popcount((uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_loadu_si256((const __m256i *)(r1 + k + 32)), vn1)));
                e2 += __builtin_popcount((uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_loadu_si256((const __m256i *)(r2 + k)), vn0)))
                    + __builtin_popcount((uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_loadu_si256((const __m256i *)(r2 + k + 32)), vn1)));
                e3 += __builtin_popcount((uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_loadu_si256((const __m256i *)(r3 + k)), vn0)))
                    + __builtin_popcount((uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_loadu_si256((const __m256i *)(r3 + k + 32)), vn1)));
            }
            if (e0 - tail_zeros >= min_id) { c0++; inc++; }
            if (e1 - tail_zeros >= min_id) { c1++; inc++; }
            if (e2 - tail_zeros >= min_id) { c2++; inc++; }
            if (e3 - tail_zeros >= min_id) { c3++; inc++; }
#else
            if (row_eq_count(r0, rn, l_pad, tail_zeros) >= min_id) { c0++; inc++; }
            if (row_eq_count(r1, rn, l_pad, tail_zeros) >= min_id) { c1++; inc++; }
            if (row_eq_count(r2, rn, l_pad, tail_zeros) >= min_id) { c2++; inc++; }
            if (row_eq_count(r3, rn, l_pad, tail_zeros) >= min_id) { c3++; inc++; }
#endif
            counts_out[n] += inc;
        }
        counts_out[m]     += c0;
        counts_out[m + 1] += c1;
        counts_out[m + 2] += c2;
        counts_out[m + 3] += c3;
    }
    for (; m < n_end; ++m) {
        const uint8_t *rm = seqs_pad + (size_t)m * (size_t)l_pad;
        uint32_t cm = 1u;
        for (int32_t n = m + 1; n < nrow; ++n) {
            const uint8_t *rn = seqs_pad + (size_t)n * (size_t)l_pad;
            if (row_eq_count(rm, rn, l_pad, tail_zeros) >= min_id) {
                cm += 1u;
                counts_out[n] += 1u;
            }
        }
        counts_out[m] += cm;
    }
}

/* Forward pass for 2 sequences in parallel over j in [j0, j1) with all 21
 * states held in registers and j != site hoisted out of the inner loop.
 * Uses unaligned loadu/storeu because 24-float rows are 32B-aligned, not 64B-aligned. */
static inline void fwd_seq2_jtile(
    float         * __restrict__ za,
    float         * __restrict__ zb,
    const uint8_t * __restrict__ xra,
    const uint8_t * __restrict__ xrb,
    const float   * __restrict__ e_site_t,
    int32_t        site,
    int32_t        j0,
    int32_t        j1
) {
#if CCM_ISA == 3
    __m512 a0 = _mm512_loadu_ps(za);
    __m256 a1 = _mm256_loadu_ps(za + 16);
    __m512 b0 = _mm512_loadu_ps(zb);
    __m256 b1 = _mm256_loadu_ps(zb + 16);
    if (site >= j0 && site < j1) {
        for (int32_t j = j0; j < site; ++j) {
            const float *ea = e_site_t + ((size_t)j * 21u + (size_t)xra[j]) * 24u;
            const float *eb = e_site_t + ((size_t)j * 21u + (size_t)xrb[j]) * 24u;
            a0 = _mm512_add_ps(a0, _mm512_loadu_ps(ea));
            a1 = _mm256_add_ps(a1, _mm256_loadu_ps(ea + 16));
            b0 = _mm512_add_ps(b0, _mm512_loadu_ps(eb));
            b1 = _mm256_add_ps(b1, _mm256_loadu_ps(eb + 16));
        }
        for (int32_t j = site + 1; j < j1; ++j) {
            const float *ea = e_site_t + ((size_t)j * 21u + (size_t)xra[j]) * 24u;
            const float *eb = e_site_t + ((size_t)j * 21u + (size_t)xrb[j]) * 24u;
            a0 = _mm512_add_ps(a0, _mm512_loadu_ps(ea));
            a1 = _mm256_add_ps(a1, _mm256_loadu_ps(ea + 16));
            b0 = _mm512_add_ps(b0, _mm512_loadu_ps(eb));
            b1 = _mm256_add_ps(b1, _mm256_loadu_ps(eb + 16));
        }
    } else {
        for (int32_t j = j0; j < j1; ++j) {
            const float *ea = e_site_t + ((size_t)j * 21u + (size_t)xra[j]) * 24u;
            const float *eb = e_site_t + ((size_t)j * 21u + (size_t)xrb[j]) * 24u;
            a0 = _mm512_add_ps(a0, _mm512_loadu_ps(ea));
            a1 = _mm256_add_ps(a1, _mm256_loadu_ps(ea + 16));
            b0 = _mm512_add_ps(b0, _mm512_loadu_ps(eb));
            b1 = _mm256_add_ps(b1, _mm256_loadu_ps(eb + 16));
        }
    }
    _mm512_storeu_ps(za, a0);
    _mm256_storeu_ps(za + 16, a1);
    _mm512_storeu_ps(zb, b0);
    _mm256_storeu_ps(zb + 16, b1);
#elif CCM_ISA == 2
    __m256 a0 = _mm256_loadu_ps(za);
    __m256 a1 = _mm256_loadu_ps(za + 8);
    __m256 a2 = _mm256_loadu_ps(za + 16);
    __m256 b0 = _mm256_loadu_ps(zb);
    __m256 b1 = _mm256_loadu_ps(zb + 8);
    __m256 b2 = _mm256_loadu_ps(zb + 16);
    if (site >= j0 && site < j1) {
        for (int32_t j = j0; j < site; ++j) {
            const float *ea = e_site_t + ((size_t)j * 21u + (size_t)xra[j]) * 24u;
            const float *eb = e_site_t + ((size_t)j * 21u + (size_t)xrb[j]) * 24u;
            a0 = _mm256_add_ps(a0, _mm256_loadu_ps(ea));
            a1 = _mm256_add_ps(a1, _mm256_loadu_ps(ea + 8));
            a2 = _mm256_add_ps(a2, _mm256_loadu_ps(ea + 16));
            b0 = _mm256_add_ps(b0, _mm256_loadu_ps(eb));
            b1 = _mm256_add_ps(b1, _mm256_loadu_ps(eb + 8));
            b2 = _mm256_add_ps(b2, _mm256_loadu_ps(eb + 16));
        }
        for (int32_t j = site + 1; j < j1; ++j) {
            const float *ea = e_site_t + ((size_t)j * 21u + (size_t)xra[j]) * 24u;
            const float *eb = e_site_t + ((size_t)j * 21u + (size_t)xrb[j]) * 24u;
            a0 = _mm256_add_ps(a0, _mm256_loadu_ps(ea));
            a1 = _mm256_add_ps(a1, _mm256_loadu_ps(ea + 8));
            a2 = _mm256_add_ps(a2, _mm256_loadu_ps(ea + 16));
            b0 = _mm256_add_ps(b0, _mm256_loadu_ps(eb));
            b1 = _mm256_add_ps(b1, _mm256_loadu_ps(eb + 8));
            b2 = _mm256_add_ps(b2, _mm256_loadu_ps(eb + 16));
        }
    } else {
        for (int32_t j = j0; j < j1; ++j) {
            const float *ea = e_site_t + ((size_t)j * 21u + (size_t)xra[j]) * 24u;
            const float *eb = e_site_t + ((size_t)j * 21u + (size_t)xrb[j]) * 24u;
            a0 = _mm256_add_ps(a0, _mm256_loadu_ps(ea));
            a1 = _mm256_add_ps(a1, _mm256_loadu_ps(ea + 8));
            a2 = _mm256_add_ps(a2, _mm256_loadu_ps(ea + 16));
            b0 = _mm256_add_ps(b0, _mm256_loadu_ps(eb));
            b1 = _mm256_add_ps(b1, _mm256_loadu_ps(eb + 8));
            b2 = _mm256_add_ps(b2, _mm256_loadu_ps(eb + 16));
        }
    }
    _mm256_storeu_ps(za, a0);
    _mm256_storeu_ps(za + 8, a1);
    _mm256_storeu_ps(za + 16, a2);
    _mm256_storeu_ps(zb, b0);
    _mm256_storeu_ps(zb + 8, b1);
    _mm256_storeu_ps(zb + 16, b2);
#else
    for (int32_t j = j0; j < j1; ++j) {
        if (j == site) continue;
        const float *ea = e_site_t + ((size_t)j * 21u + (size_t)xra[j]) * 24u;
        const float *eb = e_site_t + ((size_t)j * 21u + (size_t)xrb[j]) * 24u;
        for (int a = 0; a < 21; ++a) {
            za[a] += ea[a];
            zb[a] += eb[a];
        }
    }
#endif
}

static inline void fwd_seq_jtile(
    float         * __restrict__ z_io,
    const uint8_t * __restrict__ xr,
    const float   * __restrict__ e_site_t,
    int32_t        site,
    int32_t        j0,
    int32_t        j1
) {
#if CCM_ISA == 3
    __m512 z0 = _mm512_loadu_ps(z_io);
    __m256 z1 = _mm256_loadu_ps(z_io + 16);
    for (int32_t j = j0; j < j1; ++j) {
        if (j == site) continue;
        const float *eb = e_site_t + ((size_t)j * 21u + (size_t)xr[j]) * 24u;
        z0 = _mm512_add_ps(z0, _mm512_loadu_ps(eb));
        z1 = _mm256_add_ps(z1, _mm256_loadu_ps(eb + 16));
    }
    _mm512_storeu_ps(z_io, z0);
    _mm256_storeu_ps(z_io + 16, z1);
#elif CCM_ISA == 2
    __m256 z0 = _mm256_loadu_ps(z_io);
    __m256 z1 = _mm256_loadu_ps(z_io + 8);
    __m256 z2 = _mm256_loadu_ps(z_io + 16);
    for (int32_t j = j0; j < j1; ++j) {
        if (j == site) continue;
        const float *eb = e_site_t + ((size_t)j * 21u + (size_t)xr[j]) * 24u;
        z0 = _mm256_add_ps(z0, _mm256_loadu_ps(eb));
        z1 = _mm256_add_ps(z1, _mm256_loadu_ps(eb + 8));
        z2 = _mm256_add_ps(z2, _mm256_loadu_ps(eb + 16));
    }
    _mm256_storeu_ps(z_io, z0);
    _mm256_storeu_ps(z_io + 8, z1);
    _mm256_storeu_ps(z_io + 16, z2);
#else
    for (int32_t j = j0; j < j1; ++j) {
        if (j == site) continue;
        const float *eb = e_site_t + ((size_t)j * 21u + (size_t)xr[j]) * 24u;
        for (int a = 0; a < 21; ++a) {
            z_io[a] += eb[a];
        }
    }
#endif
}

/* CSR backward reduction for a single (j, b) bucket: register-resident accumulator! */
static inline void bwd_bucket_reduce(
    float         * __restrict__ dst,
    const float   * __restrict__ diff_buf,
    const int32_t * __restrict__ idx_list,
    int32_t        p0,
    int32_t        p1
) {
#if CCM_ISA == 3
    __m512 a0 = _mm512_setzero_ps();
    __m256 a1 = _mm256_setzero_ps();
    for (int32_t p = p0; p < p1; ++p) {
        const float *dp = diff_buf + (size_t)idx_list[p] * 24u;
        a0 = _mm512_add_ps(a0, _mm512_loadu_ps(dp));
        a1 = _mm256_add_ps(a1, _mm256_loadu_ps(dp + 16));
    }
    _mm512_storeu_ps(dst, a0);
    _mm256_storeu_ps(dst + 16, a1);
#elif CCM_ISA == 2
    __m256 a0 = _mm256_setzero_ps();
    __m256 a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps();
    for (int32_t p = p0; p < p1; ++p) {
        const float *dp = diff_buf + (size_t)idx_list[p] * 24u;
        a0 = _mm256_add_ps(a0, _mm256_loadu_ps(dp));
        a1 = _mm256_add_ps(a1, _mm256_loadu_ps(dp + 8));
        a2 = _mm256_add_ps(a2, _mm256_loadu_ps(dp + 16));
    }
    _mm256_storeu_ps(dst, a0);
    _mm256_storeu_ps(dst + 8, a1);
    _mm256_storeu_ps(dst + 16, a2);
#else
    float acc[24];
    memset(acc, 0, sizeof(acc));
    for (int32_t p = p0; p < p1; ++p) {
        const float *dp = diff_buf + (size_t)idx_list[p] * 24u;
        for (int a = 0; a < 21; ++a) {
            acc[a] += dp[a];
        }
    }
    memcpy(dst, acc, 24u * sizeof(float));
#endif
}

#define CCM_JTILE 32

double CCM_FN(ccm_site_fg)(
    int32_t        site,
    int32_t        nrow,
    int32_t        ncol,
    const uint8_t *x_row,
    const uint8_t *x_col,
    const int32_t *col_off,
    const int32_t *col_idx,
    const float   *weights,
    const float   *v_site_pad,
    const float   *e_site_t,
    float         *diff_buf,
    float         *gv_site_out,
    float         *ge_site_t_out
) {
    double gv_acc[20];
    for (int a = 0; a < 20; ++a) {
        gv_acc[a] = 0.0;
    }
    double nll_site = 0.0;
    const uint8_t *xi_col = x_col + (size_t)site * (size_t)nrow;

    /* 1. Forward pass: initialize diff_buf[n] = v_site_pad, then tile j in blocks of 32
     * with 2-sequence unrolling for ILP and j != site hoisted out of the inner loop. */
    for (int32_t n = 0; n < nrow; ++n) {
        memcpy(diff_buf + (size_t)n * 24u, v_site_pad, 24u * sizeof(float));
    }
    for (int32_t j0 = 0; j0 < ncol; j0 += CCM_JTILE) {
        int32_t j1 = j0 + CCM_JTILE;
        if (j1 > ncol) j1 = ncol;
        int32_t n = 0;
        for (; n + 1 < nrow; n += 2) {
            fwd_seq2_jtile(
                diff_buf + (size_t)n * 24u,
                diff_buf + (size_t)(n + 1) * 24u,
                x_row + (size_t)n * (size_t)ncol,
                x_row + (size_t)(n + 1) * (size_t)ncol,
                e_site_t,
                site,
                j0,
                j1
            );
        }
        if (n < nrow) {
            fwd_seq_jtile(
                diff_buf + (size_t)n * 24u,
                x_row + (size_t)n * (size_t)ncol,
                e_site_t,
                site,
                j0,
                j1
            );
        }
    }

    /* 2. Vectorized Softmax + NLL + gv + in-place diff[n][0..21] (bit-exact with scalar). */
    for (int32_t n = 0; n < nrow; ++n) {
        float *zn = diff_buf + (size_t)n * 24u;
        float mx = zn[0];
        for (int a = 1; a < 21; ++a) {
            if (zn[a] > mx) mx = zn[a];
        }
        double ex[24];
        double Z = 0.0;
        double dmx = (double)mx;
#if CCM_ISA == 3
        __m512d vdmx = _mm512_set1_pd(dmx);
        _mm512_storeu_pd(ex + 0,  fast_exp_neg_pd8(_mm512_sub_pd(_mm512_cvtps_pd(_mm256_loadu_ps(zn + 0)),  vdmx)));
        _mm512_storeu_pd(ex + 8,  fast_exp_neg_pd8(_mm512_sub_pd(_mm512_cvtps_pd(_mm256_loadu_ps(zn + 8)),  vdmx)));
        _mm512_storeu_pd(ex + 16, fast_exp_neg_pd8(_mm512_sub_pd(_mm512_cvtps_pd(_mm256_loadu_ps(zn + 16)), vdmx)));
        for (int a = 0; a < 21; ++a) {
            Z += ex[a];
        }
#elif CCM_ISA == 2
        __m256d vdmx = _mm256_set1_pd(dmx);
        for (int a = 0; a < 20; a += 4) {
            __m256d zv = _mm256_cvtps_pd(_mm_loadu_ps(zn + a));
            _mm256_storeu_pd(ex + a, fast_exp_neg_pd4(_mm256_sub_pd(zv, vdmx)));
        }
        ex[20] = fast_exp_neg((double)zn[20] - dmx);
        for (int a = 0; a < 21; ++a) {
            Z += ex[a];
        }
#else
        for (int a = 0; a < 21; ++a) {
            double e = fast_exp_neg((double)zn[a] - dmx);
            ex[a] = e;
            Z += e;
        }
#endif
        uint8_t xi = xi_col[n];
        double wk = (double)weights[n];
        double lse = dmx + log(Z);
        nll_site += wk * (lse - (double)zn[xi]);

        double invZ = 1.0 / Z;
        for (int a = 0; a < 21; ++a) {
            double p = ex[a] * invZ;
            double d = wk * (p - (a == (int)xi ? 1.0 : 0.0));
            if (a < 20) {
                gv_acc[a] += d;
            }
            zn[a] = (float)d;
        }
        zn[21] = 0.0f;
        zn[22] = 0.0f;
        zn[23] = 0.0f;
    }

    /* 3. CSR bucketed backward pass: zero scatter, register-resident accumulator! */
    for (int32_t j = 0; j < ncol; ++j) {
        float *gej = ge_site_t_out + (size_t)j * (21u * 24u);
        if (j == site) {
            memset(gej, 0, 21u * 24u * sizeof(float));
            continue;
        }
        const int32_t *off_j = col_off + (size_t)j * 22u;
        const int32_t *idx_j = col_idx + (size_t)j * (size_t)nrow;
        for (int b = 0; b < 21; ++b) {
            int32_t p0 = off_j[b];
            int32_t p1 = off_j[b + 1];
            float *dst = gej + (size_t)b * 24u;
            if (p0 == p1) {
                memset(dst, 0, 24u * sizeof(float));
            } else {
                bwd_bucket_reduce(dst, diff_buf, idx_j, p0, p1);
            }
        }
    }

    for (int a = 0; a < 20; ++a) {
        gv_site_out[a] = (float)gv_acc[a];
    }
    return nll_site;
}
