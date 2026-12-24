/*
 * Clean-room CUDA kernel for gcta-fast:
 * Lower-triangular symmetric rank-k update (SYRK):
 *   C[i * ldc + j] += sum_{m=0..k-1} W[i * ldw + m] * W[j * ldw + m]
 *
 * Uses exact 8-lane IEEE-754 FP64 reduction (__dmul_rn + __dadd_rn, no FMA contraction)
 * matching the CPU scalar/AVX2/AVX-512 kernels bit-for-bit.
 *
 * k MUST be a multiple of 8 (zero-padded by caller).
 */
extern "C" __global__ void gcta_syrk_accum_f64_8lane(
    const double * __restrict__ w,
    unsigned long long n,
    unsigned long long k,
    double * __restrict__ c
) {
    /* 16x16 thread block computes a 16x16 tile of the lower triangle */
    const unsigned long long j = (unsigned long long)blockIdx.x * 16ULL + (unsigned long long)threadIdx.x;
    const unsigned long long i = (unsigned long long)blockIdx.y * 16ULL + (unsigned long long)threadIdx.y;

    /* Skip tiles strictly above the diagonal */
    if ((unsigned long long)blockIdx.x > (unsigned long long)blockIdx.y) {
        return;
    }

    __shared__ double sa[16][32];
    __shared__ double sb[16][32];

    double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
    double s4 = 0.0, s5 = 0.0, s6 = 0.0, s7 = 0.0;

    const unsigned long long i_base = (unsigned long long)blockIdx.y * 16ULL;
    const unsigned long long j_base = (unsigned long long)blockIdx.x * 16ULL;

    for (unsigned long long k0 = 0; k0 < k; k0 += 32ULL) {
        const unsigned long long klen = (k - k0 < 32ULL) ? (k - k0) : 32ULL;

        /* Cooperatively load 16x32 tile A = W[i_base..+16, k0..+klen] */
        for (unsigned long long idx = threadIdx.y * 16ULL + threadIdx.x; idx < 16ULL * 32ULL; idx += 256ULL) {
            unsigned long long rr = idx >> 5;
            unsigned long long cc = idx & 31ULL;
            unsigned long long gr = i_base + rr;
            double v = (gr < n && cc < klen) ? w[gr * k + k0 + cc] : 0.0;
            sa[rr][cc] = v;
        }
        /* Cooperatively load 16x32 tile B = W[j_base..+16, k0..+klen] */
        for (unsigned long long idx = threadIdx.y * 16ULL + threadIdx.x; idx < 16ULL * 32ULL; idx += 256ULL) {
            unsigned long long rr = idx >> 5;
            unsigned long long cc = idx & 31ULL;
            unsigned long long gr = j_base + rr;
            double v = (gr < n && cc < klen) ? w[gr * k + k0 + cc] : 0.0;
            sb[rr][cc] = v;
        }
        __syncthreads();

        if (i < n && j <= i) {
            const unsigned long long ty = (unsigned long long)threadIdx.y;
            const unsigned long long tx = (unsigned long long)threadIdx.x;
            for (unsigned long long m = 0; m < klen; m += 8ULL) {
                s0 = __dadd_rn(s0, __dmul_rn(sa[ty][m + 0], sb[tx][m + 0]));
                s1 = __dadd_rn(s1, __dmul_rn(sa[ty][m + 1], sb[tx][m + 1]));
                s2 = __dadd_rn(s2, __dmul_rn(sa[ty][m + 2], sb[tx][m + 2]));
                s3 = __dadd_rn(s3, __dmul_rn(sa[ty][m + 3], sb[tx][m + 3]));
                s4 = __dadd_rn(s4, __dmul_rn(sa[ty][m + 4], sb[tx][m + 4]));
                s5 = __dadd_rn(s5, __dmul_rn(sa[ty][m + 5], sb[tx][m + 5]));
                s6 = __dadd_rn(s6, __dmul_rn(sa[ty][m + 6], sb[tx][m + 6]));
                s7 = __dadd_rn(s7, __dmul_rn(sa[ty][m + 7], sb[tx][m + 7]));
            }
        }
        __syncthreads();
    }

    if (i < n && j <= i) {
        double chunk_sum = __dadd_rn(
            __dadd_rn(__dadd_rn(s0, s1), __dadd_rn(s2, s3)),
            __dadd_rn(__dadd_rn(s4, s5), __dadd_rn(s6, s7))
        );
        unsigned long long out_idx = i * n + j;
        c[out_idx] = __dadd_rn(c[out_idx], chunk_sum);
    }
}
