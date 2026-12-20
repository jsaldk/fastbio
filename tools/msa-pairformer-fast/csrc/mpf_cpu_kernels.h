#ifndef MPF_CPU_KERNELS_H
#define MPF_CPU_KERNELS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Initialize CPU dispatch (CPUID + optional dlopen OpenBLAS). Returns 1 if OpenBLAS loaded. */
int mpf_cpu_init(void);
int mpf_cpu_has_avx2(void);
int mpf_cpu_has_openblas(void);

/* Row-major C[M, N] = A[M, K] * B[N, K]^T + beta * C[M, N] */
void mpf_cpu_sgemm_nt(
    int M, int N, int K,
    const float *A, int lda,
    const float *B, int ldb,
    float beta,
    float *C, int ldc
);

/* Row-major C[M, N] = A[M, K] * B[K, N] + beta * C[M, N] */
void mpf_cpu_sgemm_nn(
    int M, int N, int K,
    const float *A, int lda,
    const float *B, int ldb,
    float beta,
    float *C, int ldc
);

/* Row-major C[M, N] = A[K, M]^T * B[K, N] + beta * C[M, N] */
void mpf_cpu_sgemm_tn(
    int M, int N, int K,
    const float *A, int lda,
    const float *B, int ldb,
    float beta,
    float *C, int ldc
);

/* AVX2+FMA isolated kernels (called only when runtime CPUID verifies avx2+fma). */
void mpf_cpu_avx2_sgemm_nt(
    int M, int N, int K,
    const float *A, int lda,
    const float *B, int ldb,
    float beta,
    float *C, int ldc
);

void mpf_cpu_avx2_sgemm_nn(
    int M, int N, int K,
    const float *A, int lda,
    const float *B, int ldb,
    float beta,
    float *C, int ldc
);

void mpf_cpu_avx2_sgemm_tn(
    int M, int N, int K,
    const float *A, int lda,
    const float *B, int ldb,
    float beta,
    float *C, int ldc
);

#ifdef __cplusplus
}
#endif

#endif /* MPF_CPU_KERNELS_H */
