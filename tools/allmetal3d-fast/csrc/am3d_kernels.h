#ifndef AM3D_KERNELS_H
#define AM3D_KERNELS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    const float* conv1_w; const float* conv1_b; /* (40, 8, 6, 6, 6) */
    const float* conv2_w; const float* conv2_b; /* (80, 40, 6, 6, 6) */
    const float* conv3_w; const float* conv3_b; /* (200, 80, 6, 6, 6) */
    const float* conv4_w; const float* conv4_b; /* (40, 200, 6, 6, 6) */
    const float* conv5_w; const float* conv5_b; /* (32, 40, 32, 32, 32) */
    const float* conv6_w; const float* conv6_b; /* (16, 32, 6, 6, 6) */
    const float* conv7_w; const float* conv7_b; /* (1, 16, 6, 6, 6) */
} Am3dLocationWeights;

typedef struct {
    const float* conv1_w; const float* conv1_b; /* (60, 8, 4, 4, 4) */
    const float* conv2_w; const float* conv2_b; /* (100, 60, 4, 4, 4) */
    const float* conv4_w; const float* conv4_b; /* (80, 100, 4, 4, 4) */
    const float* conv5_w; const float* conv5_b; /* (30, 80, 4, 4, 4) */
    const float* conv6_w; const float* conv6_b; /* (20, 30, 4, 4, 4) */
    const float* fc1_id_w;  const float* fc1_id_b;  /* (250, 1281) */
    const float* fc2_id_w;  const float* fc2_id_b;  /* (100, 250) */
    const float* fc3_id_w;  const float* fc3_id_b;  /* (6, 100) */
    const float* fc1_geo_w; const float* fc1_geo_b; /* (250, 1281) */
    const float* fc2_geo_w; const float* fc2_geo_b; /* (100, 250) */
    const float* fc3_geo_w; const float* fc3_geo_b; /* (7, 100) */
} Am3dIdentityWeights;

/* CPU SIMD dispatch helpers (internal) */
void am3d_sgemm_avx2(int M, int N, int K, const float* A, int lda, const float* B, int ldb, float* C, int ldc, int accumulate);
void am3d_sgemm_avx512(int M, int N, int K, const float* A, int lda, const float* B, int ldb, float* C, int ldc, int accumulate);
void am3d_sgemm_avx2_p(int M, int N, int K, const float* A, int lda, const float* B, int ldb, float* C, int ldc, int accumulate, float* packed_b);
void am3d_sgemm_avx2_multi_kd(
    int M, int N, int K,
    int n_kd,
    const float* const* As, int lda,
    const float* B, int ldb,
    float* const* Cs, int ldc,
    const int* accs,
    float* packed_b
);
void am3d_fft64_x8_avx2(float re[64][8], float im[64][8], const float* tw_re, const float* tw_im, int dir);
void am3d_sgemm_avx512_p(int M, int N, int K, const float* A, int lda, const float* B, int ldb, float* C, int ldc, int accumulate, float* packed_b);
void am3d_cgemv_f_avx2(const float* W_hat, const float* X_hat, float* Y_hat, int F);
void am3d_cgemv_f_avx512(const float* W_hat, const float* X_hat, float* Y_hat, int F);

/* CPU backend public API */
int   am3d_cpu_simd_level(void); /* 0=scalar, 1=avx2, 2=avx512 */
void* am3d_cpu_loc_create(const Am3dLocationWeights* w, int num_threads);
void  am3d_cpu_loc_destroy(void* ctx);
void* am3d_cpu_scratch_create(void);
void  am3d_cpu_scratch_destroy(void* scratch);
void  am3d_cpu_loc_forward_box(const void* ctx, const float* input_box, float* output_box);
void  am3d_cpu_loc_forward_box_scratch(const void* ctx, void* scratch, const float* input_box, float* output_box);
void  am3d_cpu_id_forward_site(const Am3dIdentityWeights* w, const float* input_box, float prob, float* out_id6, float* out_geo7);

/* CUDA backend public API (loaded via dlopen) */
int    am3d_cuda_available(char* dev_name, int name_len, size_t* total_mem_bytes);
void*  am3d_cuda_loc_create(const Am3dLocationWeights* w);
void   am3d_cuda_loc_destroy(void* ctx);
int    am3d_cuda_loc_forward(void* ctx, const float* h_input_boxes, float* h_output_boxes, int n_boxes, int batch_size);
int    am3d_cuda_id_forward(const Am3dIdentityWeights* w, const float* h_input_boxes, const float* h_probs, float* h_out_id, float* h_out_geo, int n_sites);
size_t am3d_cuda_peak_vram_bytes(void* ctx);

#ifdef __cplusplus
}
#endif

#endif /* AM3D_KERNELS_H */
