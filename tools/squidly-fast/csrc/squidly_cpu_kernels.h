#ifndef SQUIDLY_CPU_KERNELS_H
#define SQUIDLY_CPU_KERNELS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Initialize CPU backend (thread-safe atomic caps cache + optional dlopen of libopenblas).
 * Returns 1 if OpenBLAS was loaded, 0 if using built-in C kernels. */
int squidly_cpu_init(void);

/* Returns 1 when OpenBLAS is loaded and no SQUIDLY_ISA override is active. */
int squidly_cpu_openblas_active(void);

/* Active ISA dispatch level: 0 = scalar, 1 = avx2+fma, 2 = avx512f */
int squidly_cpu_isa_level(void);

/* Override ISA dispatch level for testing: -1 = auto, 0 = scalar, 1 = avx2, 2 = avx512f */
void squidly_cpu_set_isa_override(int mode);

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

/* Row-major fused FP16-weight GEMM + optional bias for columns n in [n_start, n_end):
 * C[m, n] = (bias ? bias[n] : 0) + sum_k A[m, k] * f16_to_f32(B_f16[n, k]) */
void squidly_cpu_gemm_f16_nt_rows(
    int M, int n_start, int n_end, int K,
    const float *A, int lda,
    const uint16_t *B_f16, int ldb,
    float *C, int ldc,
    const float *bias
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

/* Vector dot product and axpy */
float squidly_cpu_dot_f32(int K, const float *a, const float *b);
void squidly_cpu_axpy_f32(int K, float alpha, const float *x, float *y);

/* Convert IEEE-754 FP16 (uint16_t) array to FP32 */
void squidly_cpu_f16_to_f32(const uint16_t *src, float *dst, size_t n);

/* Exact ESM2 erf GELU: x[i] = 0.5 * x[i] * (1 + erf(x[i] / sqrt(2))) */
void squidly_cpu_gelu_erf_inplace(float *x, size_t n);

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
void squidly_cpu_avx2_f16_to_f32(const uint16_t *src, float *dst, size_t n);
void squidly_cpu_avx2_gemm_f16_nt_rows(
    int M, int n_start, int n_end, int K,
    const float *A, int lda,
    const uint16_t *B_f16, int ldb,
    float *C, int ldc,
    const float *bias
);
float squidly_cpu_avx2_dot_f32(int K, const float *a, const float *b);
void squidly_cpu_avx2_axpy_f32(int K, float alpha, const float *x, float *y);

/* Internal AVX-512F targets (runtime CPUID gated, unaligned ZMM loads/stores only) */
void squidly_cpu_avx512_sgemm_nt(
    int M, int N, int K,
    const float *A, int lda,
    const float *B, int ldb,
    float beta,
    float *C, int ldc
);
void squidly_cpu_avx512_matvec_add(
    int R, int K,
    const float *W,
    const float *h,
    const float *xg,
    const float *bias,
    float *out
);
void squidly_cpu_avx512_f16_to_f32(const uint16_t *src, float *dst, size_t n);
void squidly_cpu_avx512_gemm_f16_nt_rows(
    int M, int n_start, int n_end, int K,
    const float *A, int lda,
    const uint16_t *B_f16, int ldb,
    float *C, int ldc,
    const float *bias
);
float squidly_cpu_avx512_dot_f32(int K, const float *a, const float *b);
void squidly_cpu_avx512_axpy_f32(int K, float alpha, const float *x, float *y);

#ifdef __cplusplus
}
#endif

#endif /* SQUIDLY_CPU_KERNELS_H */
