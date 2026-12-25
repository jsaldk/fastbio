#ifndef GRASP_CPU_KERNELS_H
#define GRASP_CPU_KERNELS_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Runtime CPUID flags
#define GRASP_CPU_AVX2    (1u << 0)
#define GRASP_CPU_AVX512F (1u << 1)

uint32_t grasp_cpu_detect_caps(void);

// Row-major matrix multiply: C[M, N] = A[M, K] @ B[N, K]^T + bias[N] (bias may be NULL)
// If apply_elu != 0, applies ELU(z) = z > 0 ? z : exp(z) - 1 in-place.
void grasp_linear_base(
    const float* A, const float* B, const float* bias,
    float* C, int M, int N, int K, int apply_elu);

void grasp_linear_avx2(
    const float* A, const float* B, const float* bias,
    float* C, int M, int N, int K, int apply_elu);

void grasp_linear_avx512f(
    const float* A, const float* B, const float* bias,
    float* C, int M, int N, int K, int apply_elu);

// Pre-transposed weight matrix multiply for row range [i_start, i_end):
// mode == 0: C = A @ B_T + bias
// mode == 1: C = ELU(A @ B_T + bias)
// mode == 2: C += A @ B_T + bias
// mode == 3: C = ELU(C + A @ B_T + bias)
// B_T has shape [K, N] contiguous row-major.
void grasp_linear_bt_base(
    const float* A, const float* B_T, const float* bias,
    float* C, int i_start, int i_end, int N, int K, int mode);

void grasp_linear_bt_avx2(
    const float* A, const float* B_T, const float* bias,
    float* C, int i_start, int i_end, int N, int K, int mode);

void grasp_linear_bt_avx512f(
    const float* A, const float* B_T, const float* bias,
    float* C, int i_start, int i_end, int N, int K, int mode);

// InstanceNorm(affine=True, eps=1e-5) over M nodes, C channels (in-place or out-of-place).
// If residual != NULL, computes out = ELU(residual + norm(in)).
// Else if apply_elu != 0, computes out = ELU(norm(in)).
void grasp_instance_norm_base(
    const float* in, const float* residual,
    const float* weight, const float* bias,
    float* out, int M, int C, int apply_elu);

void grasp_instance_norm_avx2(
    const float* in, const float* residual,
    const float* weight, const float* bias,
    float* out, int M, int C, int apply_elu);

void grasp_instance_norm_avx512f(
    const float* in, const float* residual,
    const float* weight, const float* bias,
    float* out, int M, int C, int apply_elu);

// Fused GATv2 + MultiAggregation(['mean','sum'], mode='proj') for 4 heads x 16 dims = 64.
// lin_edge_w_T is transposed [7, 64] so each of the 7 edge dims has 64 contiguous floats.
void grasp_gatv2_layer_base(
    int n_nodes,
    const uint32_t* row_ptr,
    const uint32_t* src,
    const float* edge_attr,
    const float* x_l,
    const float* x_r,
    const float* lin_edge_w_T,
    const float* att,
    const float* aggr_w,
    const float* aggr_b,
    float* out);

void grasp_gatv2_layer_avx2(
    int n_nodes,
    const uint32_t* row_ptr,
    const uint32_t* src,
    const float* edge_attr,
    const float* x_l,
    const float* x_r,
    const float* lin_edge_w_T,
    const float* att,
    const float* aggr_w,
    const float* aggr_b,
    float* out);

void grasp_gatv2_layer_avx512f(
    int n_nodes,
    const uint32_t* row_ptr,
    const uint32_t* src,
    const float* edge_attr,
    const float* x_l,
    const float* x_r,
    const float* lin_edge_w_T,
    const float* att,
    const float* aggr_w,
    const float* aggr_b,
    float* out);

// Node-range variants [i_start, i_end) for lock-free intra-graph multithreading.
void grasp_gatv2_layer_range_base(
    int i_start,
    int i_end,
    const uint32_t* row_ptr,
    const uint32_t* src,
    const float* edge_attr,
    const float* x_l,
    const float* x_r,
    const float* lin_edge_w_T,
    const float* att,
    const float* aggr_w,
    const float* aggr_b,
    float* out);

void grasp_gatv2_layer_range_avx2(
    int i_start,
    int i_end,
    const uint32_t* row_ptr,
    const uint32_t* src,
    const float* edge_attr,
    const float* x_l,
    const float* x_r,
    const float* lin_edge_w_T,
    const float* att,
    const float* aggr_w,
    const float* aggr_b,
    float* out);

void grasp_gatv2_layer_range_avx512f(
    int i_start,
    int i_end,
    const uint32_t* row_ptr,
    const uint32_t* src,
    const float* edge_attr,
    const float* x_l,
    const float* x_r,
    const float* lin_edge_w_T,
    const float* att,
    const float* aggr_w,
    const float* aggr_b,
    float* out);

#ifdef __cplusplus
}
#endif

#endif // GRASP_CPU_KERNELS_H
