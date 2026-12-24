#include "cufflinks_simd.h"
#include <math.h>

int32_t cufflinks_em_scalar(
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

    double total_ec = 0.0;
    for (uint32_t e = 0; e < n_ec; ++e) {
        total_ec += ec_counts[e];
    }
    if (total_ec <= 0.0 || n_ec == 0) {
        for (uint32_t t = 0; t < n_tx; ++t) {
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
    for (uint32_t t = 0; t < n_tx; ++t) {
        double l = eff_len[t] > 1.0 ? eff_len[t] : 1.0;
        inv_len[t] = 1.0 / l;
        out_alpha[t] = init_a;
    }

    uint32_t iter = 0;
    for (iter = 1; iter <= max_iter; ++iter) {
        for (uint32_t t = 0; t < n_tx; ++t) {
            out_counts[t] = 0.0;
        }

        for (uint32_t e = 0; e < n_ec; ++e) {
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

        double z = 0.0;
        for (uint32_t t = 0; t < n_tx; ++t) {
            double v = out_counts[t] * inv_len[t];
            new_alpha[t] = v;
            z += v;
        }
        if (z <= 0.0) {
            for (uint32_t t = 0; t < n_tx; ++t) {
                out_alpha[t] = 0.0;
            }
            break;
        }
        double inv_z = 1.0 / z;
        double max_diff = 0.0;
        for (uint32_t t = 0; t < n_tx; ++t) {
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
