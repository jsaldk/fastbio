#if defined(__x86_64__) || defined(_M_X64)
#include "cufflinks_simd.h"
#include <immintrin.h>
#include <math.h>

int32_t cufflinks_em_avx512(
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

    __m512d vtot = _mm512_setzero_pd();
    uint32_t e = 0;
    for (; e + 8 <= n_ec; e += 8) {
        vtot = _mm512_add_pd(vtot, _mm512_loadu_pd(ec_counts + e));
    }
    double total_ec = _mm512_reduce_add_pd(vtot);
    for (; e < n_ec; ++e) {
        total_ec += ec_counts[e];
    }

    if (total_ec <= 0.0 || n_ec == 0) {
        __m512d vz = _mm512_setzero_pd();
        uint32_t t = 0;
        for (; t + 8 <= n_tx; t += 8) {
            _mm512_storeu_pd(out_alpha + t, vz);
            _mm512_storeu_pd(out_counts + t, vz);
        }
        if (t < n_tx) {
            __mmask8 mask = (uint8_t)((1u << (n_tx - t)) - 1u);
            _mm512_mask_storeu_pd(out_alpha + t, mask, vz);
            _mm512_mask_storeu_pd(out_counts + t, mask, vz);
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
    __m512d vinit = _mm512_set1_pd(init_a);
    __m512d vone = _mm512_set1_pd(1.0);
    uint32_t t = 0;
    for (; t + 8 <= n_tx; t += 8) {
        __m512d vl = _mm512_max_pd(_mm512_loadu_pd(eff_len + t), vone);
        _mm512_storeu_pd(inv_len + t, _mm512_div_pd(vone, vl));
        _mm512_storeu_pd(out_alpha + t, vinit);
    }
    for (; t < n_tx; ++t) {
        double l = eff_len[t] > 1.0 ? eff_len[t] : 1.0;
        inv_len[t] = 1.0 / l;
        out_alpha[t] = init_a;
    }

    uint32_t iter = 0;
    __m512d vzero = _mm512_setzero_pd();

    for (iter = 1; iter <= max_iter; ++iter) {
        t = 0;
        for (; t + 8 <= n_tx; t += 8) {
            _mm512_storeu_pd(out_counts + t, vzero);
        }
        if (t < n_tx) {
            __mmask8 mask = (uint8_t)((1u << (n_tx - t)) - 1u);
            _mm512_mask_storeu_pd(out_counts + t, mask, vzero);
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

        __m512d vzsum = vzero;
        t = 0;
        for (; t + 8 <= n_tx; t += 8) {
            __m512d vc = _mm512_loadu_pd(out_counts + t);
            __m512d vi = _mm512_loadu_pd(inv_len + t);
            __m512d vv = _mm512_mul_pd(vc, vi);
            _mm512_storeu_pd(new_alpha + t, vv);
            vzsum = _mm512_add_pd(vzsum, vv);
        }
        double z = _mm512_reduce_add_pd(vzsum);
        for (; t < n_tx; ++t) {
            double v = out_counts[t] * inv_len[t];
            new_alpha[t] = v;
            z += v;
        }
        if (z <= 0.0) {
            t = 0;
            for (; t + 8 <= n_tx; t += 8) {
                _mm512_storeu_pd(out_alpha + t, vzero);
            }
            if (t < n_tx) {
                __mmask8 mask = (uint8_t)((1u << (n_tx - t)) - 1u);
                _mm512_mask_storeu_pd(out_alpha + t, mask, vzero);
            }
            break;
        }

        double inv_z = 1.0 / z;
        __m512d vinvz = _mm512_set1_pd(inv_z);
        __m512d vmax = vzero;
        t = 0;
        for (; t + 8 <= n_tx; t += 8) {
            __m512d na = _mm512_mul_pd(_mm512_loadu_pd(new_alpha + t), vinvz);
            __m512d oa = _mm512_loadu_pd(out_alpha + t);
            __m512d diff = _mm512_abs_pd(_mm512_sub_pd(na, oa));
            vmax = _mm512_max_pd(vmax, diff);
            _mm512_storeu_pd(out_alpha + t, na);
        }
        double max_diff = _mm512_reduce_max_pd(vmax);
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
