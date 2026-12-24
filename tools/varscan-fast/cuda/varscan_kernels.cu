#include <stdint.h>
#include <math.h>
#include "../include/varscan_fast_cuda.h"

#define VS_LOG_FACT_MAX 65536u

__device__ __forceinline__ double dev_log_fact(const double * __restrict__ lf, uint32_t n) {
    if (n <= VS_LOG_FACT_MAX) {
        return lf[n];
    }
    return lgamma((double)n + 1.0);
}

__device__ __forceinline__ double dev_fisher_var_pval(
    const double * __restrict__ lf,
    uint32_t reads1,
    uint32_t reads2) {
    if (reads2 == 0u) return 1.0;
    uint32_t n = reads1 + reads2;
    double lp = dev_log_fact(lf, n) + dev_log_fact(lf, 2u * n - reads2)
              - dev_log_fact(lf, reads1) - dev_log_fact(lf, 2u * n);
    double p = exp(lp);
    return (p > 1.0) ? 1.0 : p;
}

__device__ __forceinline__ double dev_fisher_right_tail(
    const double * __restrict__ lf,
    uint32_t n11,
    uint32_t n12,
    uint32_t n21,
    uint32_t n22) {
    uint32_t r1 = n11 + n12;
    uint32_t r2 = n21 + n22;
    uint32_t c1 = n11 + n21;
    uint32_t c2 = n12 + n22;
    uint32_t N = r1 + r2;
    if (N == 0u) return 1.0;

    uint32_t k_max = (r2 < c2) ? r2 : c2;
    if (n22 > k_max) return 0.0;

    double log_num = dev_log_fact(lf, r1) + dev_log_fact(lf, r2)
                   + dev_log_fact(lf, c1) + dev_log_fact(lf, c2)
                   - dev_log_fact(lf, N);

    uint32_t a = n11;
    uint32_t b = n12;
    uint32_t c = n21;
    uint32_t d = n22;

    double p = exp(log_num - dev_log_fact(lf, a) - dev_log_fact(lf, b)
                           - dev_log_fact(lf, c) - dev_log_fact(lf, d));
    double sum = p;
    while (d < k_max && b > 0u && c > 0u) {
        double next_p = p * ((double)b * (double)c) / ((double)(d + 1u) * (double)(a + 1u));
        a++;
        b--;
        c--;
        d++;
        p = next_p;
        sum += p;
        if (p < 1e-300) break;
    }
    return (sum > 1.0) ? 1.0 : sum;
}

__device__ __forceinline__ double dev_fisher_left_tail(
    const double * __restrict__ lf,
    uint32_t n11,
    uint32_t n12,
    uint32_t n21,
    uint32_t n22) {
    uint32_t r1 = n11 + n12;
    uint32_t r2 = n21 + n22;
    uint32_t c1 = n11 + n21;
    uint32_t c2 = n12 + n22;
    uint32_t N = r1 + r2;
    if (N == 0u) return 1.0;

    uint32_t k_min = (r2 > c1) ? (r2 - c1) : 0u;
    if (n22 < k_min) return 0.0;

    double log_num = dev_log_fact(lf, r1) + dev_log_fact(lf, r2)
                   + dev_log_fact(lf, c1) + dev_log_fact(lf, c2)
                   - dev_log_fact(lf, N);

    uint32_t a = n11;
    uint32_t b = n12;
    uint32_t c = n21;
    uint32_t d = n22;

    double p = exp(log_num - dev_log_fact(lf, a) - dev_log_fact(lf, b)
                           - dev_log_fact(lf, c) - dev_log_fact(lf, d));
    double sum = p;
    while (d > k_min && a > 0u && d > 0u) {
        double next_p = p * ((double)a * (double)d) / ((double)(b + 1u) * (double)(c + 1u));
        a--;
        b++;
        c++;
        d--;
        p = next_p;
        sum += p;
        if (p < 1e-300) break;
    }
    return (sum > 1.0) ? 1.0 : sum;
}

extern "C" __global__ void k_varscan_tally_batch(
    const uint8_t * __restrict__ raw_buf,
    const VsGpuSampleDesc * __restrict__ descs,
    const double * __restrict__ lf,
    uint32_t n_samples,
    VsGpuSampleOut * __restrict__ outs) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_samples) return;

    VsGpuSampleDesc d = descs[idx];
    const uint8_t *bases = raw_buf + d.base_off;
    const uint8_t *quals = raw_buf + d.qual_off;
    uint32_t blen = d.base_len;
    uint32_t qlen = d.qual_len;
    uint8_t min_q = d.min_qual_ascii;

    uint32_t qual_depth = 0u;
    uint32_t ref_fwd = 0u, ref_rev = 0u;
    uint32_t a_fwd = 0u, a_rev = 0u;
    uint32_t c_fwd = 0u, c_rev = 0u;
    uint32_t g_fwd = 0u, g_rev = 0u;
    uint32_t t_fwd = 0u, t_rev = 0u;
    uint32_t star_cnt = 0u, n_cnt = 0u;
    uint32_t ref_qsum = 0u, a_qsum = 0u, c_qsum = 0u, g_qsum = 0u, t_qsum = 0u;
    uint32_t has_indel = 0u;

    uint32_t bi = 0u;
    uint32_t qi = 0u;
    while (bi < blen) {
        uint8_t b = bases[bi];
        if (b == '^') {
            bi += 2u;
            continue;
        }
        if (b == '$') {
            bi += 1u;
            continue;
        }
        if (b == '+' || b == '-') {
            has_indel = 1u;
            break;
        }
        uint8_t q = (qi < qlen) ? quals[qi] : 0u;
        bi += 1u;
        qi += 1u;
        if (q < min_q) continue;
        uint32_t phred = (uint32_t)(q - 33u);

        switch (b) {
            case '.': ref_fwd++; ref_qsum += phred; qual_depth++; break;
            case ',': ref_rev++; ref_qsum += phred; qual_depth++; break;
            case 'A': a_fwd++; a_qsum += phred; qual_depth++; break;
            case 'a': a_rev++; a_qsum += phred; qual_depth++; break;
            case 'C': c_fwd++; c_qsum += phred; qual_depth++; break;
            case 'c': c_rev++; c_qsum += phred; qual_depth++; break;
            case 'G': g_fwd++; g_qsum += phred; qual_depth++; break;
            case 'g': g_rev++; g_qsum += phred; qual_depth++; break;
            case 'T': t_fwd++; t_qsum += phred; qual_depth++; break;
            case 't': t_rev++; t_qsum += phred; qual_depth++; break;
            case '*': star_cnt++; qual_depth++; break;
            case 'N': case 'n': n_cnt++; qual_depth++; break;
            default: break;
        }
    }

    VsGpuSampleOut o;
    o.qual_depth = qual_depth;
    o.ref_fwd = ref_fwd;
    o.ref_rev = ref_rev;
    o.a_fwd = a_fwd;
    o.a_rev = a_rev;
    o.c_fwd = c_fwd;
    o.c_rev = c_rev;
    o.g_fwd = g_fwd;
    o.g_rev = g_rev;
    o.t_fwd = t_fwd;
    o.t_rev = t_rev;
    o.star_cnt = star_cnt;
    o.n_cnt = n_cnt;
    o.ref_qsum = ref_qsum;
    o.a_qsum = a_qsum;
    o.c_qsum = c_qsum;
    o.g_qsum = g_qsum;
    o.t_qsum = t_qsum;
    o.has_indel = has_indel;
    o._pad = 0u;

    if (!has_indel) {
        uint32_t r_cnt = ref_fwd + ref_rev;
        uint32_t acgt[4] = { a_fwd + a_rev, c_fwd + c_rev, g_fwd + g_rev, t_fwd + t_rev };
        if (d.ref_code < 4u) {
            r_cnt += acgt[d.ref_code];
            acgt[d.ref_code] = 0u;
        }
        uint32_t best = acgt[0];
        if (acgt[1] > best) best = acgt[1];
        if (acgt[2] > best) best = acgt[2];
        if (acgt[3] > best) best = acgt[3];
        o.best_var_pval = dev_fisher_var_pval(lf, r_cnt, best);
    } else {
        o.best_var_pval = 1.0;
    }

    outs[idx] = o;
}

extern "C" __global__ void k_varscan_somatic_fisher_batch(
    const VsGpuSomaticPair * __restrict__ pairs,
    const double * __restrict__ lf,
    uint32_t n_pairs,
    VsGpuSomaticPvals * __restrict__ outs) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_pairs) return;

    VsGpuSomaticPair pr = pairs[idx];
    VsGpuSomaticPvals res;
    res.p_right = dev_fisher_right_tail(lf, pr.n_r1, pr.n_r2, pr.t_r1, pr.t_r2);
    res.p_left  = dev_fisher_left_tail(lf, pr.n_r1, pr.n_r2, pr.t_r1, pr.t_r2);
    res.p_combined_var = dev_fisher_var_pval(lf, pr.n_r1 + pr.t_r1, pr.n_r2 + pr.t_r2);
    outs[idx] = res;
}
