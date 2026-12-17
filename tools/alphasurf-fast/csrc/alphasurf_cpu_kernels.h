#ifndef ALPHASURF_CPU_KERNELS_H
#define ALPHASURF_CPU_KERNELS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define ASURF_CPU_AMX_BF16    (1u << 0)
#define ASURF_CPU_AVX512_BF16 (1u << 1)
#define ASURF_CPU_AVX512F     (1u << 2)
#define ASURF_CPU_AVX2        (1u << 3)
#define ASURF_CPU_OPENBLAS    (1u << 4)

/* Detect CPU ISA capabilities, request AMX XCOMP permission, and optionally dlopen OpenBLAS. */
uint32_t alphasurf_cpu_init(void);

/* Row-major FP32 GEMM: C[M, N] = A[M, K] @ B[N, K]^T */
void alphasurf_cpu_sgemm_nt(
    int M, int N, int K,
    const float *A, int lda,
    const float *B, int ldb,
    float *C, int ldc
);

/* Row-major FP32 GEMM: C[M, N] = A[M, K] @ B[K, N] (+ optional bias[N] if bias != NULL) */
void alphasurf_cpu_sgemm_nn_bias(
    int M, int N, int K,
    const float *A, int lda,
    const float *B, int ldb,
    const float *bias,
    float *C, int ldc
);

/* Row-major FP32 GEMM: C[M, N] = A[M, K] @ B[K, N] */
void alphasurf_cpu_sgemm_nn(
    int M, int N, int K,
    const float *A, int lda,
    const float *B, int ldb,
    float *C, int ldc
);

/* Row-major FP32 GEMM: C[M, N] = A[K, M]^T @ B[K, N] */
void alphasurf_cpu_sgemm_tn(
    int M, int N, int K,
    const float *A, int lda,
    const float *B, int ldb,
    float *C, int ldc
);

/* Row-major FP64 GEMM: C[M, N] = alpha * op(A) @ op(B) + beta * C */
void alphasurf_cpu_dgemm(
    int trans_a, int trans_b,
    int M, int N, int K,
    double alpha,
    const double *A, int lda,
    const double *B, int ldb,
    double beta,
    double *C, int ldc
);

/* Isolated ISA-specific kernels (runtime CPUID gated) */
void alphasurf_cpu_avx2_sgemm_nt(
    int M, int N, int K,
    const float *A, int lda,
    const float *B, int ldb,
    float *C, int ldc
);
void alphasurf_cpu_avx2_sgemm_nn_bias(
    int M, int N, int K,
    const float *A, int lda,
    const float *B, int ldb,
    const float *bias,
    float *C, int ldc
);
void alphasurf_cpu_avx2_sgemm_tn(
    int M, int N, int K,
    const float *A, int lda,
    const float *B, int ldb,
    float *C, int ldc
);
void alphasurf_cpu_avx2_dgemm_nn(
    int M, int N, int K,
    double alpha, const double *A, int lda,
    const double *B, int ldb,
    double beta, double *C, int ldc
);
void alphasurf_cpu_avx2_dgemm_tn(
    int M, int N, int K,
    double alpha, const double *A, int lda,
    const double *B, int ldb,
    double beta, double *C, int ldc
);
void alphasurf_cpu_avx2_dgemv_n(
    int M, int N,
    double alpha, const double *A, int lda,
    const double *x, double beta, double *y
);
void alphasurf_cpu_avx2_dgemv_t(
    int M, int N,
    double alpha, const double *A, int lda,
    const double *x, double beta, double *y
);
void alphasurf_cpu_avx2_gelu_f32(float *x, size_t n);
void alphasurf_cpu_avx2_layernorm_f32(
    int N, int D,
    const float *x, const float *delta,
    const float *weight, const float *bias,
    float *out
);
void alphasurf_cpu_avx2_edge_grad_concat_f32(
    int N, int D,
    const float *features, const float *diffused,
    const int32_t *grad_ptr, const int32_t *grad_nbr,
    const float *grad_inv_deg, float *cat_out
);

void alphasurf_cpu_avx512f_sgemm_nt(
    int M, int N, int K,
    const float *A, int lda,
    const float *B, int ldb,
    float *C, int ldc
);
void alphasurf_cpu_avx512f_sgemm_nn_bias(
    int M, int N, int K,
    const float *A, int lda,
    const float *B, int ldb,
    const float *bias,
    float *C, int ldc
);
void alphasurf_cpu_avx512f_sgemm_tn(
    int M, int N, int K,
    const float *A, int lda,
    const float *B, int ldb,
    float *C, int ldc
);
void alphasurf_cpu_avx512f_dgemm_nn(
    int M, int N, int K,
    double alpha, const double *A, int lda,
    const double *B, int ldb,
    double beta, double *C, int ldc
);
void alphasurf_cpu_avx512f_dgemm_tn(
    int M, int N, int K,
    double alpha, const double *A, int lda,
    const double *B, int ldb,
    double beta, double *C, int ldc
);
void alphasurf_cpu_avx512f_dgemv_n(
    int M, int N,
    double alpha, const double *A, int lda,
    const double *x, double beta, double *y
);
void alphasurf_cpu_avx512f_dgemv_t(
    int M, int N,
    double alpha, const double *A, int lda,
    const double *x, double beta, double *y
);
void alphasurf_cpu_avx512f_gelu_f32(float *x, size_t n);
void alphasurf_cpu_avx512f_layernorm_f32(
    int N, int D,
    const float *x, const float *delta,
    const float *weight, const float *bias,
    float *out
);
void alphasurf_cpu_avx512f_edge_grad_concat_f32(
    int N, int D,
    const float *features, const float *diffused,
    const int32_t *grad_ptr, const int32_t *grad_nbr,
    const float *grad_inv_deg, float *cat_out
);

/* BF16 packing and GEMM (AMX-BF16 / AVX-512 BF16) */
void alphasurf_cpu_f32_to_bf16(const float *src, uint16_t *dst, size_t n);
void alphasurf_cpu_avx512bf16_f32_to_bf16(const float *src, uint16_t *dst, size_t n);
void alphasurf_cpu_amx_pack_b_bf16(const float *W_nk, uint16_t *B_packed, int N, int K);
void alphasurf_cpu_amx_gemm_bf16_bias(
    int M_pad, int N, int K,
    const uint16_t *A_bf16, int lda,
    const uint16_t *B_packed,
    const float *bias,
    float *C_f32, int ldc_f32
);
void alphasurf_cpu_avx512_gemm_bf16_bias(
    int M, int N, int K,
    const uint16_t *A_bf16, int lda,
    const uint16_t *B_packed,
    const float *bias,
    float *C_f32, int ldc_f32
);

/* Sparse LDL^T factor structure returned for GPU batched Lanczos or CPU Lanczos */
typedef struct {
    int32_t n;
    int32_t nnz_l;
    double sigma_pos;       /* actual positive shift used in A = C + sigma_pos * I */
    int32_t n_comp;         /* number of connected components (exact zero-modes) */
    int32_t *perm;          /* [n] permutation: P*A*P^T = L D L^T */
    int32_t *inv_perm;      /* [n] inverse permutation */
    int32_t *Lp;            /* [n+1] CSC column pointers of strict lower L */
    int32_t *Li;            /* [nnz_l] row indices of strict lower L */
    double  *Lx;            /* [nnz_l] values of strict lower L */
    double  *D_inv;         /* [n] 1.0 / D[j] */
    double  *inv_sqrt_m;    /* [n] 1.0 / sqrt(mass[i]) */
    int32_t *comp_id;       /* [n] connected component id 0..n_comp-1 */
    double  *comp_norm;     /* [n_comp] sqrt(sum_{i in c} mass[i]) */
} AsurfLdlFactor;

int alphasurf_ldl_factor(
    int32_t n,
    const int32_t *L_col_ptr,
    const int32_t *L_row_idx,
    const double *L_val,
    const double *mass,
    AsurfLdlFactor *out
);

void alphasurf_ldl_free(AsurfLdlFactor *f);

int alphasurf_spectral_solve_cpu(
    int32_t n,
    int32_t k,
    const int32_t *L_col_ptr,
    const int32_t *L_row_idx,
    const double *L_val,
    const double *mass,
    float *evals_out,
    float *evecs_out
);

int alphasurf_sym_eigen_dense(int m, const double *A, double *evals, double *Z);

/* Exact PyTorch GELU: x * 0.5 * (1 + erf(x * M_SQRT1_2)) */
void alphasurf_cpu_gelu_f32(float *x, size_t n);

void alphasurf_cpu_layernorm_f32(
    int N, int D,
    const float *x,
    const float *weight,
    const float *bias,
    float *out
);

void alphasurf_cpu_res_layernorm_f32(
    int N, int D,
    const float *x,
    const float *delta,
    const float *weight,
    const float *bias,
    float *out
);

void alphasurf_cpu_edge_grad_concat_f32(
    int N, int D,
    const float *features,
    const float *diffused,
    const int32_t *grad_ptr,
    const int32_t *grad_nbr,
    const float *grad_inv_deg,
    float *cat_out
);

#ifdef __cplusplus
}
#endif

#endif
