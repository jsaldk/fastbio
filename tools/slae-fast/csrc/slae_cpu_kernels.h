#ifndef SLAE_CPU_KERNELS_H
#define SLAE_CPU_KERNELS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SLAE_CPU_AMX_BF16    (1u << 0)
#define SLAE_CPU_AVX512_BF16 (1u << 1)
#define SLAE_CPU_AVX512F     (1u << 2)
#define SLAE_CPU_AVX2        (1u << 3)
#define SLAE_CPU_OPENBLAS    (1u << 4)

/* Detect CPU ISA capabilities, request AMX XCOMP permission, and dlopen OpenBLAS if present. */
uint32_t slae_cpu_init(void);

/* Row-major FP32 GEMM: C[M, N] = A[M, K] @ B[N, K]^T (OpenBLAS -> AVX512F -> AVX2 -> scalar) */
void slae_cpu_sgemm_nt(
    int M, int N, int K,
    const float *A, int lda,
    const float *B, int ldb,
    float *C, int ldc
);

/* Built-in SIMD FP32 GEMM without OpenBLAS (AVX512F -> AVX2 -> scalar) */
void slae_cpu_sgemm_nt_simd(
    int M, int N, int K,
    const float *A, int lda,
    const float *B, int ldb,
    float *C, int ldc
);

/* Isolated ISA-specific FP32 kernels (runtime CPUID gated) */
void slae_cpu_avx2_sgemm_nt(
    int M, int N, int K,
    const float *A, int lda,
    const float *B, int ldb,
    float *C, int ldc
);
void slae_cpu_avx2_silu_f32(float *x, size_t n);

void slae_cpu_avx512f_sgemm_nt(
    int M, int N, int K,
    const float *A, int lda,
    const float *B, int ldb,
    float *C, int ldc
);
void slae_cpu_avx512f_silu_f32(float *x, size_t n);

/* Vectorized in-place SiLU on FP32 buffer */
void slae_cpu_silu_f32(float *x, size_t n);

/* Round-to-nearest-even FP32 -> BF16 conversion */
void slae_cpu_f32_to_bf16(const float *src, uint16_t *dst, size_t n);

/* Pack row-major W[N, K] (N%32==0, K%32==0) into VNNI 32x16 BF16 tile panels for AMX-BF16. */
void slae_cpu_amx_pack_b_bf16(const float *W_nk, uint16_t *B_packed, int N, int K);

/* AMX-BF16 GEMM: C = A_bf16[M_pad, K] @ B_packed[N, K]^T (FP32 accumulate).
 * M_pad must be a multiple of 32; N and K must be multiples of 32.
 * Writes C_f32 if non-NULL, and/or C_bf16 if non-NULL, applying SiLU if apply_silu != 0.
 * ldc_f32 / ldc_bf16 specify output row strides (>= N). */
void slae_cpu_amx_gemm_bf16(
    int M_pad, int N, int K,
    const uint16_t *A_bf16, int lda,
    const uint16_t *B_packed,
    float *C_f32, int ldc_f32,
    uint16_t *C_bf16, int ldc_bf16,
    int apply_silu
);

/* AVX-512 BF16 fallback GEMM (same packed B layout, no AMX required). */
void slae_cpu_avx512_gemm_bf16(
    int M, int N, int K,
    const uint16_t *A_bf16, int lda,
    const uint16_t *B_packed,
    float *C_f32, int ldc_f32,
    uint16_t *C_bf16, int ldc_bf16,
    int apply_silu
);

/* Unrolled AVX-512 TP0 (4 x __m512 along u=0..63), writes directly to BF16 buffers. */
void slae_cpu_tp0_sparse_avx512_bf16(
    int n_tile,
    int a0,
    int e0,
    const uint32_t *row_ptr,
    const float *sh,
    const float *w0_all,
    const float *env0,
    uint16_t *tp0_g0_bf16,
    uint16_t *tp0_g1_bf16,
    uint16_t *tp0_g2_bf16,
    uint16_t *buf_bf16
);

#ifdef __cplusplus
}
#endif

#endif
