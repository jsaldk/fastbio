#ifndef CATAPRO_CPU_KERNELS_H
#define CATAPRO_CPU_KERNELS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define CATAPRO_CPU_AVX2        (1u << 0)
#define CATAPRO_CPU_AVX512F     (1u << 1)
#define CATAPRO_CPU_AVX512_BF16 (1u << 2)
#define CATAPRO_CPU_AMX_BF16    (1u << 3)
#define CATAPRO_CPU_OPENBLAS    (1u << 4)
#define CATAPRO_CPU_F16C        (1u << 5)

/* Detect CPU ISA capabilities, enable AMX tile state if present, and dlopen OpenBLAS if present.
 * Thread-safe (pthread_once + atomic publish). */
uint32_t catapro_cpu_init(void);

/* Row-major FP32 GEMM: C[M, N] = A[M, K] @ B[N, K]^T (uses OpenBLAS if available, else SIMD) */
void catapro_cpu_sgemm_nt(
    int M, int N, int K,
    const float *A, int lda,
    const float *B, int ldb,
    float *C, int ldc
);

/* Row-major FP32 GEMM: C[M, N] = A[M, K] @ B[K, N] (uses OpenBLAS if available, else SIMD) */
void catapro_cpu_sgemm_nn(
    int M, int N, int K,
    const float *A, int lda,
    const float *B, int ldb,
    float *C, int ldc
);

/* Row-major FP32 GEMM without OpenBLAS (built-in AVX-512F -> AVX2 -> scalar) */
void catapro_cpu_sgemm_nt_simd(
    int M, int N, int K,
    const float *A, int lda,
    const float *B, int ldb,
    float *C, int ldc
);

/* Row-major FP32 GEMM without OpenBLAS: C[M, N] = A[M, K] @ B[K, N] */
void catapro_cpu_sgemm_nn_simd(
    int M, int N, int K,
    const float *A, int lda,
    const float *B, int ldb,
    float *C, int ldc
);

/* Fused T5 RMSNorm: out[t, j] = x[t, j] * rsqrt(mean(x[t]^2) + eps) * w[j] */
void catapro_cpu_rmsnorm_f32(
    int M, int D, float eps,
    const float *x, const float *w,
    float *out
);

/* Convert f32 -> bf16 (RNE) */
void catapro_cpu_f32_to_bf16(const float *src, uint16_t *dst, size_t n);

/* Convert f16 (IEEE 754 u16) -> f32 */
void catapro_cpu_f16_to_f32(const uint16_t *src, float *dst, size_t n);

/* Pack row-major weight W[N, K] (f32 or f16) into AMX/AVX-512 BF16 VNNI layout
 * Requires N % 16 == 0 and K % 32 == 0. */
void catapro_cpu_amx_pack_b_f32(const float *W_nk, uint16_t *B_packed, int N, int K);
void catapro_cpu_amx_pack_b_f16(const uint16_t *W_nk, uint16_t *B_packed, int N, int K);

/* Activation modes for BF16 GEMM epilogue */
#define CATAPRO_ACT_NONE 0
#define CATAPRO_ACT_RELU 1

/* AMX-BF16 GEMM (M_pad % 32 == 0, N % 32 == 0, K % 32 == 0). Writes C_f32 and/or C_bf16. */
void catapro_cpu_amx_gemm_bf16(
    int M_pad, int N, int K,
    const uint16_t *A_bf16, int lda,
    const uint16_t *B_packed,
    float *C_f32, int ldc_f32,
    uint16_t *C_bf16, int ldc_bf16,
    int act_mode
);

/* AVX-512 BF16 VNNI GEMM (N % 32 == 0, K % 32 == 0). */
void catapro_cpu_avx512_gemm_bf16(
    int M, int N, int K,
    const uint16_t *A_bf16, int lda,
    const uint16_t *B_packed,
    float *C_f32, int ldc_f32,
    uint16_t *C_bf16, int ldc_bf16,
    int act_mode
);

/* Built-in SIMD SGEMM targets */
void catapro_cpu_avx512f_sgemm_nt(
    int M, int N, int K,
    const float *A, int lda,
    const float *B, int ldb,
    float *C, int ldc
);

void catapro_cpu_avx2_sgemm_nt(
    int M, int N, int K,
    const float *A, int lda,
    const float *B, int ldb,
    float *C, int ldc
);

void catapro_cpu_avx512f_sgemm_nn(
    int M, int N, int K,
    const float *A, int lda,
    const float *B, int ldb,
    float *C, int ldc
);

void catapro_cpu_avx2_sgemm_nn(
    int M, int N, int K,
    const float *A, int lda,
    const float *B, int ldb,
    float *C, int ldc
);

void catapro_cpu_avx512f_f16_to_f32(const uint16_t *src, float *dst, size_t n);
void catapro_cpu_avx2_f16_to_f32(const uint16_t *src, float *dst, size_t n);
void catapro_cpu_avx512f_relu_f32(float *x, size_t n);
void catapro_cpu_avx2_relu_f32(float *x, size_t n);

/* Gated GELU (new/tanh): out[t, j] = gelu_new(in[t, j]) * in[t, d_ff + j] for j in 0..d_ff */
void catapro_cpu_gated_gelu_f32(int M, int d_ff, const float *in_2d, float *out);

/* ReLU in-place */
void catapro_cpu_relu_f32(float *x, size_t n);

#ifdef __cplusplus
}
#endif

#endif /* CATAPRO_CPU_KERNELS_H */
