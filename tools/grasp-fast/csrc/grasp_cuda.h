#ifndef GRASP_CUDA_H
#define GRASP_CUDA_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    const float* pre_norm_w;       // [60]
    const float* pre_norm_b;       // [60]
    const float* enc0_w;           // [64, 60]
    const float* enc1_w;           // [64]
    const float* enc1_b;           // [64]
    const float* enc3_w;           // [64, 64]
    const float* enc4_w;           // [64]
    const float* enc4_b;           // [64]
    // 12 GATv2 layers
    const float* att[12];          // [64]
    const float* aggr_w[12];       // [16, 32]
    const float* aggr_b[12];       // [16]
    const float* lin_l_w[12];      // [64, 64]
    const float* lin_r_w[12];      // [64, 64]
    const float* lin_edge_w_T[12]; // [7, 64]
    const float* norm_w[12];       // [64]
    const float* norm_b[12];       // [64]
    // 6 decoder layers: 832->256->128->64->32->16->2
    const float* dec_w[6];
    const float* dec_b[6];
} GraspCudaWeightsDesc;

void* grasp_cuda_create(
    int device_id,
    const GraspCudaWeightsDesc* w,
    char* err_buf,
    size_t err_buf_len);

void grasp_cuda_destroy(void* ctx);

const char* grasp_cuda_device_name(const void* ctx);

size_t grasp_cuda_peak_vram_bytes(const void* ctx);

// Run full GrASP GATv2 forward pass on GPU.
// Returns 0 on success, non-zero on error.
// Writes logits[n_nodes * 2] and prob_pos[n_nodes] to host buffers.
int grasp_cuda_infer(
    void* ctx,
    int n_nodes,
    int n_edges,
    const float* h_x,          // [n_nodes * 60]
    const uint32_t* h_row_ptr, // [n_nodes + 1]
    const uint32_t* h_src,     // [n_edges]
    const float* h_edge_attr,  // [n_edges * 7]
    float* h_logits_out,       // [n_nodes * 2]
    float* h_probs_out,        // [n_nodes]
    char* err_buf,
    size_t err_buf_len);

#ifdef __cplusplus
}
#endif

#endif // GRASP_CUDA_H
