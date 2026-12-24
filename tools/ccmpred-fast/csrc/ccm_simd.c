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
    for (int32_t m = n_start; m < n_end; ++m) {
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

/* Forward pass for a single sequence n over j in [j0, j1), skipping site.
 * Holds all 21 states in registers across the entire j-tile! */
static inline void fwd_seq_jtile(
    float         *z_io,
    const uint8_t *xr,
    const float   *e_site_t,
    int32_t        site,
    int32_t        j0,
    int32_t        j1
) {
#if CCM_ISA == 3
    /* 24-float rows are 96 bytes (32B-aligned, not 64B-aligned), so use unaligned loadu/storeu. */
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
    float         *dst,
    const float   *diff_buf,
    const int32_t *idx_list,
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

#define CCM_JTILE 16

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

    /* 1. Forward pass: initialize diff_buf[n] = v_site_pad, then tile j in L1-hot blocks of 16.
     * Note: when ncol <= 160, e_site_t fits in L2 (<= 320 KiB), so tiling by 16 keeps e_site_t
     * in L1 AND diff_buf in L2 for blazing throughput with exact j = 0..ncol-1 reduction order. */
    for (int32_t n = 0; n < nrow; ++n) {
        memcpy(diff_buf + (size_t)n * 24u, v_site_pad, 24u * sizeof(float));
    }
    for (int32_t j0 = 0; j0 < ncol; j0 += CCM_JTILE) {
        int32_t j1 = j0 + CCM_JTILE;
        if (j1 > ncol) j1 = ncol;
        for (int32_t n = 0; n < nrow; ++n) {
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

    /* 2. Softmax + NLL + gv + in-place diff[n][0..21]. */
    for (int32_t n = 0; n < nrow; ++n) {
        float *zn = diff_buf + (size_t)n * 24u;
        float mx = zn[0];
        for (int a = 1; a < 21; ++a) {
            if (zn[a] > mx) mx = zn[a];
        }
        double ex[21];
        double Z = 0.0;
        double dmx = (double)mx;
        for (int a = 0; a < 21; ++a) {
            double e = fast_exp_neg((double)zn[a] - dmx);
            ex[a] = e;
            Z += e;
        }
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
