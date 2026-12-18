#ifndef SQUIDLY_CPU_KERNELS_H
#define SQUIDLY_CPU_KERNELS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Initialize CPU backend (optional runtime dlopen of libopenblas, zero hard ldd dependency).
 * Returns 1 if OpenBLAS was loaded, 0 if using built-in C kernels. */
int squidly_cpu_init(void);

/* Row-major FP32 GEMM: C[M, N] = A[M, K] @ B[N, K]^T */
void squidly_cpu_sgemm_nt(
    int M, int N, int K,
    const float *A, int lda,
    const float *B, int ldb,
    float *C, int ldc
);

/* Row-major FP32 GEMM with accumulate: C[M, N] = beta * C[M, N] + A[M, K] @ B[N, K]^T */
void squidly_cpu_sgemm_nt_accum(
    int M, int N, int K,
    const float *A, int lda,
    const float *B, int ldb,
    float beta,
    float *C, int ldc
);

/* Fused matvec + bias + x_gate: out[r] = xg[r] + bias[r] + dot(W[r, 0..K], h[0..K]) */
void squidly_cpu_matvec_add(
    int R, int K,
    const float *W,
    const float *h,
    const float *xg,
    const float *bias,
    float *out
);

/* Internal AVX2+FMA targets (runtime CPUID gated) */
void squidly_cpu_avx2_sgemm_nt(
    int M, int N, int K,
    const float *A, int lda,
    const float *B, int ldb,
    float beta,
    float *C, int ldc
);
void squidly_cpu_avx2_matvec_add(
    int R, int K,
    const float *W,
    const float *h,
    const float *xg,
    const float *bias,
    float *out
);

/* Convert IEEE-754 FP16 (uint16_t) array to FP32 */
void squidly_cpu_f16_to_f32(const uint16_t *src, float *dst, size_t n);

/* Exact ESM2 erf GELU: x[i] = 0.5 * x[i] * (1 + erf(x[i] / sqrt(2))) */
void squidly_cpu_gelu_erf_inplace(float *x, size_t n);

#ifdef __cplusplus
}
#endif

#endif /* SQUIDLY_CPU_KERNELS_H */
