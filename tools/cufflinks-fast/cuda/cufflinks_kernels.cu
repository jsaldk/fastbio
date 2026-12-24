#include <stdint.h>

#define MAX_SHMEM_TX 128

__device__ __forceinline__ double warp_sum_double(double val) {
    unsigned mask = 0xffffffffu;
    val += __shfl_xor_sync(mask, val, 16);
    val += __shfl_xor_sync(mask, val, 8);
    val += __shfl_xor_sync(mask, val, 4);
    val += __shfl_xor_sync(mask, val, 2);
    val += __shfl_xor_sync(mask, val, 1);
    return val;
}

__device__ __forceinline__ double warp_max_double(double val) {
    unsigned mask = 0xffffffffu;
    double other;
    other = __shfl_xor_sync(mask, val, 16); if (other > val) val = other;
    other = __shfl_xor_sync(mask, val, 8);  if (other > val) val = other;
    other = __shfl_xor_sync(mask, val, 4);  if (other > val) val = other;
    other = __shfl_xor_sync(mask, val, 2);  if (other > val) val = other;
    other = __shfl_xor_sync(mask, val, 1);  if (other > val) val = other;
    return val;
}

extern "C" __global__ void cufflinks_em_batch_kernel(
    uint32_t n_loci,
    uint32_t locus_offset,
    const uint32_t *__restrict__ locus_tx_off,
    const uint32_t *__restrict__ locus_ec_off,
    const double *__restrict__ eff_len,
    const double *__restrict__ ec_counts,
    const uint32_t *__restrict__ ec_offsets,
    const uint32_t *__restrict__ ec_tx_idx,
    uint32_t max_iter,
    double tol,
    double *__restrict__ out_alpha,
    double *__restrict__ out_counts,
    int32_t *__restrict__ out_iters
) {
    uint32_t lid = locus_offset + blockIdx.x;
    if (lid >= n_loci) return;

    uint32_t tx_beg = locus_tx_off[lid];
    uint32_t tx_end = locus_tx_off[lid + 1];
    uint32_t n_tx = tx_end - tx_beg;

    uint32_t ec_beg = locus_ec_off[lid];
    uint32_t ec_end = locus_ec_off[lid + 1];
    uint32_t n_ec = ec_end - ec_beg;

    uint32_t tid = threadIdx.x;

    if (n_tx == 0) {
        if (tid == 0) out_iters[lid] = 0;
        return;
    }

    if (n_tx > MAX_SHMEM_TX) {
        if (tid == 0) out_iters[lid] = -1;
        return;
    }

    __shared__ double s_alpha[MAX_SHMEM_TX];
    __shared__ double s_inv_len[MAX_SHMEM_TX];
    __shared__ double s_counts[MAX_SHMEM_TX];
    __shared__ double s_new_alpha[MAX_SHMEM_TX];

    double local_tot = 0.0;
    for (uint32_t e = tid; e < n_ec; e += 32) {
        local_tot += ec_counts[ec_beg + e];
    }
    double total_ec = warp_sum_double(local_tot);

    if (total_ec <= 0.0 || n_ec == 0) {
        for (uint32_t t = tid; t < n_tx; t += 32) {
            out_alpha[tx_beg + t] = 0.0;
            out_counts[tx_beg + t] = 0.0;
        }
        if (tid == 0) out_iters[lid] = 0;
        return;
    }

    if (n_tx == 1) {
        if (tid == 0) {
            out_alpha[tx_beg] = 1.0;
            out_counts[tx_beg] = total_ec;
            out_iters[lid] = 1;
        }
        return;
    }

    double init_a = 1.0 / (double)n_tx;
    for (uint32_t t = tid; t < n_tx; t += 32) {
        double l = eff_len[tx_beg + t];
        if (l < 1.0) l = 1.0;
        s_inv_len[t] = 1.0 / l;
        s_alpha[t] = init_a;
    }
    __syncwarp();

    uint32_t iter = 0;
    for (iter = 1; iter <= max_iter; ++iter) {
        for (uint32_t t = tid; t < n_tx; t += 32) {
            s_counts[t] = 0.0;
        }
        __syncwarp();

        for (uint32_t e = 0; e < n_ec; ++e) {
            uint32_t ge = ec_beg + e;
            double c = ec_counts[ge];
            if (c <= 0.0) continue;
            uint32_t beg = ec_offsets[ge];
            uint32_t end = ec_offsets[ge + 1];
            uint32_t k = end - beg;
            if (k == 0) continue;
            if (k == 1) {
                if (tid == 0) {
                    s_counts[ec_tx_idx[beg]] += c;
                }
                continue;
            }
            double dsum = 0.0;
            for (uint32_t j = tid; j < k; j += 32) {
                dsum += s_alpha[ec_tx_idx[beg + j]];
            }
            double denom = warp_sum_double(dsum);
            if (denom <= 0.0) continue;
            double scale = c / denom;
            for (uint32_t j = tid; j < k; j += 32) {
                uint32_t tx = ec_tx_idx[beg + j];
                s_counts[tx] += s_alpha[tx] * scale;
            }
        }
        __syncwarp();

        double local_z = 0.0;
        for (uint32_t t = tid; t < n_tx; t += 32) {
            double v = s_counts[t] * s_inv_len[t];
            s_new_alpha[t] = v;
            local_z += v;
        }
        double z = warp_sum_double(local_z);
        if (z <= 0.0) {
            for (uint32_t t = tid; t < n_tx; t += 32) {
                s_alpha[t] = 0.0;
            }
            break;
        }

        double inv_z = 1.0 / z;
        double local_max = 0.0;
        for (uint32_t t = tid; t < n_tx; t += 32) {
            double na = s_new_alpha[t] * inv_z;
            double diff = na - s_alpha[t];
            if (diff < 0.0) diff = -diff;
            if (diff > local_max) local_max = diff;
            s_alpha[t] = na;
        }
        double max_diff = warp_max_double(local_max);
        __syncwarp();
        if (max_diff <= tol && iter >= 2) {
            break;
        }
    }

    for (uint32_t t = tid; t < n_tx; t += 32) {
        out_alpha[tx_beg + t] = s_alpha[t];
        out_counts[tx_beg + t] = s_counts[t];
    }
    if (tid == 0) {
        out_iters[lid] = (int32_t)iter;
    }
}
