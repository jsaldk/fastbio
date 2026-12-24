#ifndef RAXML_SIMD_COMMON_H
#define RAXML_SIMD_COMMON_H

#include <stdint.h>
#include <string.h>

/* Exact IEEE-754 power-of-2 underflow scaling constants:
 * SCALE_THRESH = 2^-128
 * SCALE_UP     = 2^+256
 * LN_SCALE_DOWN = -256 * ln(2)
 */
#define RAXML_SCALE_THRESH   2.9387358770557187699218413430556141945466638919302188037718792657e-39
#define RAXML_SCALE_UP       1.1579208923731619542357098500868790785326998466564056403945758401e+77
#define RAXML_LN2            0.6931471805599453094172321214581765680755001343602552541206800095
#define RAXML_LN_SCALE_DOWN (-256.0 * RAXML_LN2)
#define RAXML_CHUNK          64

static inline uint64_t raxml_f64_to_u64(double x) {
    uint64_t u;
    memcpy(&u, &x, sizeof(u));
    return u;
}

static inline double raxml_u64_to_f64(uint64_t u) {
    double x;
    memcpy(&x, &u, sizeof(x));
    return x;
}

/* Bit-exact IEEE-754 natural logarithm (identical across Rust, C scalar/AVX2/AVX512, CUDA 12/13).
 * Strict non-FMA arithmetic (-ffp-contract=off / --fmad=false).
 */
static inline double raxml_exact_log_inline(double x) {
    if (x <= 0.0) {
        return -1.0e300;
    }
    uint64_t u = raxml_f64_to_u64(x);
    int k = 0;
    if ((u >> 52) == 0) {
        x = x * 18014398509481984.0; /* 2^54 */
        u = raxml_f64_to_u64(x);
        k = -54;
    }
    k += (int)((u >> 52) & 0x7ffu) - 1023;
    uint64_t m_bits = (u & 0x000fffffffffffffull) | 0x3ff0000000000000ull;
    double m = raxml_u64_to_f64(m_bits);
    if (m_bits > 0x3ff6a09e667f3bcdull) { /* > sqrt(2) */
        m = m * 0.5;
        k += 1;
    }
    double s = (m - 1.0) / (m + 1.0);
    double w = s * s;
    /* Horner evaluation of 1 + w/3 + w^2/5 + ... + w^10/21 */
    double p = 1.0 / 21.0;
    p = p * w + (1.0 / 19.0);
    p = p * w + (1.0 / 17.0);
    p = p * w + (1.0 / 15.0);
    p = p * w + (1.0 / 13.0);
    p = p * w + (1.0 / 11.0);
    p = p * w + (1.0 / 9.0);
    p = p * w + (1.0 / 7.0);
    p = p * w + (1.0 / 5.0);
    p = p * w + (1.0 / 3.0);
    p = p * w + 1.0;
    double ln_m = (2.0 * s) * p;
    return ((double)k) * RAXML_LN2 + ln_m;
}

/* Bit-exact IEEE-754 exponential (identical across Rust, C, CUDA). */
static inline double raxml_exact_exp_inline(double x) {
    if (x < -745.0) return 0.0;
    if (x > 709.78) return 1.0e308;
    const double inv_ln2 = 1.44269504088896340735992468100189213742664595415299;
    const double ln2_hi  = 0.69314718055994528622676398299518041312694549560547;
    const double ln2_lo  = 2.3190468138462995584177710388823537467948086575267e-17;
    double kf = (x >= 0.0) ? (double)((int64_t)(x * inv_ln2 + 0.5))
                           : (double)((int64_t)(x * inv_ln2 - 0.5));
    int64_t ki = (int64_t)kf;
    double r = (x - kf * ln2_hi) - kf * ln2_lo;
    /* Degree-13 Taylor polynomial for exp(r), |r| <= 0.3466, |r|^14/14! < 1.2e-18 */
    double p = 1.0 / 6227020800.0; /* 1/13! */
    p = p * r + (1.0 / 479001600.0);
    p = p * r + (1.0 / 39916800.0);
    p = p * r + (1.0 / 3628800.0);
    p = p * r + (1.0 / 362880.0);
    p = p * r + (1.0 / 40320.0);
    p = p * r + (1.0 / 5040.0);
    p = p * r + (1.0 / 720.0);
    p = p * r + (1.0 / 120.0);
    p = p * r + (1.0 / 24.0);
    p = p * r + (1.0 / 6.0);
    p = p * r + 0.5;
    p = p * r + 1.0;
    p = p * r + 1.0;
    /* Scale by 2^ki cleanly even near subnormals */
    if (ki < -1022) {
        int64_t k1 = ki + 512;
        double s1 = raxml_u64_to_f64((uint64_t)(k1 + 1023) << 52);
        double s2 = raxml_u64_to_f64((uint64_t)(-512 + 1023) << 52);
        return (p * s1) * s2;
    }
    double scale = raxml_u64_to_f64((uint64_t)(ki + 1023) << 52);
    return p * scale;
}

/* Exact 2^(256 * sc) -> used only for +I invariant-site exponent alignment */
static inline double raxml_scale_pow2_neg256(int32_t sc) {
    if (sc <= 0) return 1.0;
    if (sc >= 4) return 0.0; /* 2^-1024 = 5.56e-309 (subnormal/underflow) */
    int64_t exp_bits = (int64_t)(-256 * sc + 1023);
    return raxml_u64_to_f64((uint64_t)exp_bits << 52);
}

/* Deterministic fixed-64 binary tree reduction (bit-exact across CPU & GPU). */
static inline double raxml_reduce64_tree(double a[64]) {
    for (int stride = 32; stride >= 1; stride >>= 1) {
        for (int i = 0; i < stride; i++) {
            a[i] = a[i] + a[i + stride];
        }
    }
    return a[0];
}

/* Evaluate per-pattern (lnL, dL, d2L) from L_var, dL_var, d2L_var (mean over R rates) */
static inline void raxml_site_combine(
    double l_var, double dl_var, double d2l_var,
    int32_t sc, double weight, double inv_pi, double pinv,
    int32_t compute_derivs,
    double *out_lnl, double *out_dl, double *out_d2l)
{
    if (weight == 0.0) {
        *out_lnl = 0.0;
        *out_dl = 0.0;
        *out_d2l = 0.0;
        return;
    }
    double l_clamped = (l_var > 1.0e-300) ? l_var : 1.0e-300;
    if (pinv <= 0.0) {
        double lnl = raxml_exact_log_inline(l_clamped) + ((double)sc) * RAXML_LN_SCALE_DOWN;
        *out_lnl = weight * lnl;
        if (compute_derivs) {
            double inv_l = 1.0 / l_clamped;
            double d1 = dl_var * inv_l;
            double d2 = (d2l_var * inv_l) - (d1 * d1);
            *out_dl = weight * d1;
            *out_d2l = weight * d2;
        } else {
            *out_dl = 0.0;
            *out_d2l = 0.0;
        }
    } else {
        double one_m_p = 1.0 - pinv;
        if (inv_pi <= 0.0) {
            double lnl = raxml_exact_log_inline(one_m_p * l_clamped) + ((double)sc) * RAXML_LN_SCALE_DOWN;
            *out_lnl = weight * lnl;
            if (compute_derivs) {
                double inv_l = 1.0 / l_clamped;
                double d1 = dl_var * inv_l;
                double d2 = (d2l_var * inv_l) - (d1 * d1);
                *out_dl = weight * d1;
                *out_d2l = weight * d2;
            } else {
                *out_dl = 0.0;
                *out_d2l = 0.0;
            }
        } else {
            double inv_term = pinv * inv_pi;
            double var_unscaled = one_m_p * l_clamped;
            if (sc == 0) {
                double l_tot = var_unscaled + inv_term;
                *out_lnl = weight * raxml_exact_log_inline(l_tot);
                if (compute_derivs) {
                    double inv_tot = 1.0 / l_tot;
                    double d1 = (one_m_p * dl_var) * inv_tot;
                    double d2 = ((one_m_p * d2l_var) * inv_tot) - (d1 * d1);
                    *out_dl = weight * d1;
                    *out_d2l = weight * d2;
                } else {
                    *out_dl = 0.0;
                    *out_d2l = 0.0;
                }
            } else {
                /* Stable log-sum-exp when sc > 0 */
                double log_var = raxml_exact_log_inline(var_unscaled) + ((double)sc) * RAXML_LN_SCALE_DOWN;
                double log_inv = raxml_exact_log_inline(inv_term);
                double m = (log_var > log_inv) ? log_var : log_inv;
                double ev = raxml_exact_exp_inline(log_var - m);
                double ei = raxml_exact_exp_inline(log_inv - m);
                double sum_e = ev + ei;
                *out_lnl = weight * (m + raxml_exact_log_inline(sum_e));
                if (compute_derivs) {
                    double frac_v = ev / sum_e;
                    double inv_l = 1.0 / l_clamped;
                    double d1 = frac_v * (dl_var * inv_l);
                    double d2 = (frac_v * (d2l_var * inv_l)) - (d1 * d1);
                    *out_dl = weight * d1;
                    *out_d2l = weight * d2;
                } else {
                    *out_dl = 0.0;
                    *out_d2l = 0.0;
                }
            }
        }
    }
}

#endif /* RAXML_SIMD_COMMON_H */
