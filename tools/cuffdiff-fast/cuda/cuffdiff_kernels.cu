#include <stdint.h>
#include <math.h>

__device__ static inline uint64_t splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

__device__ static inline double uniform01(uint64_t *state) {
    return (double)(splitmix64(state) >> 11) * (1.0 / 9007199254740992.0);
}

__device__ static inline double std_normal(uint64_t *state) {
    double u1 = uniform01(state);
    if (u1 < 1e-12) u1 = 1e-12;
    double u2 = uniform01(state);
    return sqrt(-2.0 * log(u1)) * cos(6.28318530717958647692 * u2);
}

/* One CUDA thread per (locus, replicate) job.
 * Runs deterministic FP64 EM matching cuffdiff_em_scalar, followed by optional
 * deterministic bootstrap count-uncertainty estimation.
 */
extern "C" __global__ void cuffdiff_em_batch_kernel(
    uint32_t n_loci,
    const uint32_t *__restrict__ locus_tx_off,
    const uint32_t *__restrict__ locus_ec_off,
    const double *__restrict__ eff_len,
    const double *__restrict__ ec_counts,
    const uint32_t *__restrict__ ec_offsets,
    const uint32_t *__restrict__ ec_tx_idx,
    uint32_t max_iter,
    double tol,
    uint32_t n_boot,
    uint64_t seed,
    double *__restrict__ out_alpha,
    double *__restrict__ out_counts,
    double *__restrict__ out_boot_var,
    double *__restrict__ scratch_new_alpha,
    double *__restrict__ scratch_inv_len,
    double *__restrict__ scratch_boot_sum,
    double *__restrict__ scratch_boot_sum2,
    double *__restrict__ scratch_boot_alpha,
    double *__restrict__ scratch_boot_counts
) {
    uint32_t locus = blockIdx.x * blockDim.x + threadIdx.x;
    if (locus >= n_loci) return;

    uint32_t tx_beg = locus_tx_off[locus];
    uint32_t tx_end = locus_tx_off[locus + 1];
    uint32_t n_tx = tx_end - tx_beg;
    if (n_tx == 0) return;

    uint32_t ec_beg = locus_ec_off[locus];
    uint32_t ec_end = locus_ec_off[locus + 1];
    uint32_t n_ec = ec_end - ec_beg;

    double total_ec = 0.0;
    for (uint32_t e = ec_beg; e < ec_end; ++e) {
        total_ec += ec_counts[e];
    }

    if (total_ec <= 0.0 || n_ec == 0) {
        for (uint32_t t = tx_beg; t < tx_end; ++t) {
            out_alpha[t] = 0.0;
            out_counts[t] = 0.0;
            if (out_boot_var) out_boot_var[t] = 0.0;
        }
        return;
    }

    if (n_tx == 1) {
        out_alpha[tx_beg] = 1.0;
        out_counts[tx_beg] = total_ec;
        if (out_boot_var) out_boot_var[tx_beg] = 0.0;
        return;
    }

    double init_a = 1.0 / (double)n_tx;
    for (uint32_t t = tx_beg; t < tx_end; ++t) {
        double l = eff_len[t] > 1.0 ? eff_len[t] : 1.0;
        scratch_inv_len[t] = 1.0 / l;
        out_alpha[t] = init_a;
    }

    for (uint32_t iter = 1; iter <= max_iter; ++iter) {
        for (uint32_t t = tx_beg; t < tx_end; ++t) {
            out_counts[t] = 0.0;
        }
        for (uint32_t e = ec_beg; e < ec_end; ++e) {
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
        for (uint32_t t = tx_beg; t < tx_end; ++t) {
            double v = out_counts[t] * scratch_inv_len[t];
            scratch_new_alpha[t] = v;
            z += v;
        }
        if (z <= 0.0) {
            for (uint32_t t = tx_beg; t < tx_end; ++t) out_alpha[t] = 0.0;
            break;
        }
        double inv_z = 1.0 / z;
        double max_diff = 0.0;
        for (uint32_t t = tx_beg; t < tx_end; ++t) {
            double na = scratch_new_alpha[t] * inv_z;
            double diff = fabs(na - out_alpha[t]);
            if (diff > max_diff) max_diff = diff;
            out_alpha[t] = na;
        }
        if (max_diff <= tol && iter >= 2) break;
    }

    if (!out_boot_var || n_boot == 0) {
        if (out_boot_var) {
            for (uint32_t t = tx_beg; t < tx_end; ++t) out_boot_var[t] = 0.0;
        }
        return;
    }

    /* Check if any equivalence class is ambiguous (k > 1). */
    int has_ambig = 0;
    for (uint32_t e = ec_beg; e < ec_end; ++e) {
        if (ec_offsets[e + 1] - ec_offsets[e] > 1 && ec_counts[e] > 0.0) {
            has_ambig = 1;
            break;
        }
    }
    if (!has_ambig) {
        for (uint32_t t = tx_beg; t < tx_end; ++t) out_boot_var[t] = 0.0;
        return;
    }

    for (uint32_t t = tx_beg; t < tx_end; ++t) {
        scratch_boot_sum[t] = 0.0;
        scratch_boot_sum2[t] = 0.0;
    }

    uint64_t rng = seed ^ ((uint64_t)locus * 0x9e3779b97f4a7c15ULL + 0x517cc1b727220a95ULL);
    uint32_t boot_iters = (max_iter < 60u) ? max_iter : 60u;

    for (uint32_t b = 0; b < n_boot; ++b) {
        for (uint32_t t = tx_beg; t < tx_end; ++t) {
            scratch_boot_alpha[t] = out_alpha[t];
        }
        /* Single E-step + M-step draws over perturbed equivalence-class counts. */
        for (uint32_t bi = 0; bi < boot_iters; ++bi) {
            for (uint32_t t = tx_beg; t < tx_end; ++t) {
                scratch_boot_counts[t] = 0.0;
            }
            for (uint32_t e = ec_beg; e < ec_end; ++e) {
                double c = ec_counts[e];
                if (c <= 0.0) continue;
                uint32_t beg = ec_offsets[e];
                uint32_t end = ec_offsets[e + 1];
                uint32_t k = end - beg;
                if (k == 0) continue;
                double bc = c;
                if (bi == 0) {
                    bc = c + sqrt(c) * std_normal(&rng);
                    if (bc < 0.0) bc = 0.0;
                }
                if (k == 1) {
                    scratch_boot_counts[ec_tx_idx[beg]] += bc;
                    continue;
                }
                double denom = 0.0;
                for (uint32_t j = beg; j < end; ++j) {
                    denom += scratch_boot_alpha[ec_tx_idx[j]];
                }
                if (denom <= 0.0) continue;
                double scale = bc / denom;
                for (uint32_t j = beg; j < end; ++j) {
                    uint32_t tx = ec_tx_idx[j];
                    scratch_boot_counts[tx] += scratch_boot_alpha[tx] * scale;
                }
            }
            double z = 0.0;
            for (uint32_t t = tx_beg; t < tx_end; ++t) {
                double v = scratch_boot_counts[t] * scratch_inv_len[t];
                scratch_new_alpha[t] = v;
                z += v;
            }
            if (z <= 0.0) break;
            double inv_z = 1.0 / z;
            double max_diff = 0.0;
            for (uint32_t t = tx_beg; t < tx_end; ++t) {
                double na = scratch_new_alpha[t] * inv_z;
                double diff = fabs(na - scratch_boot_alpha[t]);
                if (diff > max_diff) max_diff = diff;
                scratch_boot_alpha[t] = na;
            }
            if (max_diff <= tol * 10.0 && bi >= 1) break;
        }
        /* Final expected count assignment variance relative to point EM (isolating assignment uncertainty). */
        for (uint32_t t = tx_beg; t < tx_end; ++t) {
            double c = scratch_boot_counts[t];
            scratch_boot_sum[t] += c;
            scratch_boot_sum2[t] += c * c;
        }
    }

    double inv_n = 1.0 / (double)n_boot;
    for (uint32_t t = tx_beg; t < tx_end; ++t) {
        double mean = scratch_boot_sum[t] * inv_n;
        double var = (scratch_boot_sum2[t] * inv_n) - (mean * mean);
        /* Subtract pure Poisson count variance to isolate EM assignment uncertainty. */
        double assign_var = var - out_counts[t];
        out_boot_var[t] = assign_var > 0.0 ? assign_var : 0.0;
    }
}
