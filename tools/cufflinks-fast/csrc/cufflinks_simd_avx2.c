#if defined(__x86_64__) || defined(_M_X64)
#include "cufflinks_simd.h"
#include <immintrin.h>
#include <math.h>

static inline double hsum256(__m256d v) {
    __m128d lo = _mm256_castpd256_pd128(v);
    __m128d hi = _mm256_extractf128_pd(v, 1);
    __m128d sum2 = _mm_add_pd(lo, hi);
    __m128d shuf = _mm_unpackhi_pd(sum2, sum2);
    __m128d sum1 = _mm_add_sd(sum2, shuf);
    return _mm_cvtsd_f64(sum1);
}

int32_t cufflinks_em_avx2(
    uint32_t n_tx,
    uint32_t n_ec,
    const double *eff_len,
    const double *ec_counts,
    const uint32_t *ec_offsets,
    const uint32_t *ec_tx_idx,
    uint32_t max_iter,
    double tol,
    double *out_alpha,
    double *out_counts,
    double *scratch
) {
    if (n_tx == 0 || !eff_len || !out_alpha || !out_counts || !scratch) {
        return -1;
    }

    __m256d vtot = _mm256_setzero_pd();
    uint32_t e = 0;
    for (; e + 4 <= n_ec; e += 4) {
        vtot = _mm256_add_pd(vtot, _mm256_loadu_pd(ec_counts + e));
    }
    double total_ec = hsum256(vtot);
    for (; e < n_ec; ++e) {
        total_ec += ec_counts[e];
    }

    if (total_ec <= 0.0 || n_ec == 0) {
        __m256d vz = _mm256_setzero_pd();
        uint32_t t = 0;
        for (; t + 4 <= n_tx; t += 4) {
            _mm256_storeu_pd(out_alpha + t, vz);
            _mm256_storeu_pd(out_counts + t, vz);
        }
        for (; t < n_tx; ++t) {
            out_alpha[t] = 0.0;
            out_counts[t] = 0.0;
        }
        return 0;
    }

    if (n_tx == 1) {
        out_alpha[0] = 1.0;
        out_counts[0] = total_ec;
        return 1;
    }

    double *inv_len = scratch;
    double *new_alpha = scratch + n_tx;

    double init_a = 1.0 / (double)n_tx;
    __m256d vinit = _mm256_set1_pd(init_a);
    __m256d vone = _mm256_set1_pd(1.0);
    uint32_t t = 0;
    for (; t + 4 <= n_tx; t += 4) {
        __m256d vl = _mm256_max_pd(_mm256_loadu_pd(eff_len + t), vone);
        _mm256_storeu_pd(inv_len + t, _mm256_div_pd(vone, vl));
        _mm256_storeu_pd(out_alpha + t, vinit);
    }
    for (; t < n_tx; ++t) {
        double l = eff_len[t] > 1.0 ? eff_len[t] : 1.0;
        inv_len[t] = 1.0 / l;
        out_alpha[t] = init_a;
    }

    uint32_t iter = 0;
    __m256d vzero = _mm256_setzero_pd();
    __m256d vabs_mask = _mm256_castsi256_pd(_mm256_set1_epi64x(0x7FFFFFFFFFFFFFFFLL));

    for (iter = 1; iter <= max_iter; ++iter) {
        t = 0;
        for (; t + 4 <= n_tx; t += 4) {
            _mm256_storeu_pd(out_counts + t, vzero);
        }
        for (; t < n_tx; ++t) {
            out_counts[t] = 0.0;
        }

        for (e = 0; e < n_ec; ++e) {
            double c = ec_counts[e];
            if (c <= 0.0) continue;
            uint32_t beg = ec_offsets[e];
            uint32_t end = ec_offsets[e + 1];
            uint32_t k = end - beg;
            if (k == 0) continue;
            if (k == 1) {
                out_counts[ec_tx_idx[beg]] += c;
                continue;
            }
            double denom = 0.0;
            for (uint32_t j = beg; j < end; ++j) {
                denom += out_alpha[ec_tx_idx[j]];
            }
            if (denom <= 0.0) continue;
            double scale = c / denom;
            for (uint32_t j = beg; j < end; ++j) {
                uint32_t tx = ec_tx_idx[j];
                out_counts[tx] += out_alpha[tx] * scale;
            }
        }

        __m256d vzsum = vzero;
        t = 0;
        for (; t + 4 <= n_tx; t += 4) {
            __m256d vc = _mm256_loadu_pd(out_counts + t);
            __m256d vi = _mm256_loadu_pd(inv_len + t);
            __m256d vv = _mm256_mul_pd(vc, vi);
            _mm256_storeu_pd(new_alpha + t, vv);
            vzsum = _mm256_add_pd(vzsum, vv);
        }
        double z = hsum256(vzsum);
        for (; t < n_tx; ++t) {
            double v = out_counts[t] * inv_len[t];
            new_alpha[t] = v;
            z += v;
        }
        if (z <= 0.0) {
            t = 0;
            for (; t + 4 <= n_tx; t += 4) {
                _mm256_storeu_pd(out_alpha + t, vzero);
            }
            for (; t < n_tx; ++t) {
                out_alpha[t] = 0.0;
            }
            break;
        }

        double inv_z = 1.0 / z;
        __m256d vinvz = _mm256_set1_pd(inv_z);
        __m256d vmax = vzero;
        t = 0;
        for (; t + 4 <= n_tx; t += 4) {
            __m256d na = _mm256_mul_pd(_mm256_loadu_pd(new_alpha + t), vinvz);
            __m256d oa = _mm256_loadu_pd(out_alpha + t);
            __m256d diff = _mm256_and_pd(_mm256_sub_pd(na, oa), vabs_mask);
            vmax = _mm256_max_pd(vmax, diff);
            _mm256_storeu_pd(out_alpha + t, na);
        }
        double buf[4];
        _mm256_storeu_pd(buf, vmax);
        double max_diff = buf[0];
        if (buf[1] > max_diff) max_diff = buf[1];
        if (buf[2] > max_diff) max_diff = buf[2];
        if (buf[3] > max_diff) max_diff = buf[3];
        for (; t < n_tx; ++t) {
            double na = new_alpha[t] * inv_z;
            double diff = fabs(na - out_alpha[t]);
            if (diff > max_diff) max_diff = diff;
            out_alpha[t] = na;
        }
        if (max_diff <= tol && iter >= 2) {
            break;
        }
    }

    return (int32_t)iter;
}
#endif
