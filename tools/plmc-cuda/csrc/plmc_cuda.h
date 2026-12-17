#ifndef PLMC_CUDA_H
#define PLMC_CUDA_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define PLMC_PREC_FP64 0
#define PLMC_PREC_FP32 1
#define PLMC_PREC_TF32 2
#define PLMC_PREC_FP16 3

/* L-BFGS vector slot indices inside PlmcCudaCtx */
#define PLMC_SLOT_X   0
#define PLMC_SLOT_XP  1
#define PLMC_SLOT_G   2
#define PLMC_SLOT_GP  3
#define PLMC_SLOT_D   4
#define PLMC_SLOT_S0  5  /* S[0..5] = 5..10 */
#define PLMC_SLOT_Y0  11 /* Y[0..5] = 11..16 */
#define PLMC_NUM_SLOTS 17

/* Probe CUDA GPU availability. Returns 0 on success, non-zero if unavailable. */
int plmc_cuda_probe(
    int device_id,
    char *name_buf,
    size_t name_len,
    int *sm_major,
    int *sm_minor,
    size_t *vram_bytes
);

/* Compute exact deterministic sequence neighbor counts (self included) on GPU.
 * seq_row_major: [n_seqs, n_sites] uint8
 * out_counts:    [n_seqs] uint32 (>= 1)
 */
int plmc_cuda_reweight(
    int device_id,
    const uint8_t *seq_row_major,
    int n_seqs,
    int n_sites,
    int cutoff_int,
    uint32_t *out_counts,
    char *err_buf,
    size_t err_len
);

/* Compute exact pairwise marginals fij on GPU in PLMC output order:
 * [pair_idx(i<j)][ai][aj] as float32.
 * seq_t: [n_sites, n_seqs] uint8 (gap = 255 in gap_reduce mode, else 0..q-1).
 */
int plmc_cuda_marginals_fij(
    int device_id,
    const uint8_t *seq_t,
    const double *weights,
    double n_eff,
    int n_sites,
    int n_seqs,
    int q,
    int gap_reduce,
    float *out_fij,
    char *err_buf,
    size_t err_len
);

/* Create GPU optimization context (holds seq_t, weights, lambdas, work buffers, and 17 L-BFGS vectors). */
void *plmc_cuda_create(
    int device_id,
    int n_sites,
    int n_seqs,
    int q,
    int gap_reduce,
    int precision,
    const uint8_t *seq_t,
    const double *weights,
    const double *lambda_h,
    const double *lambda_e,
    double lambda_group,
    int zero_apc_pass,
    char *err_buf,
    size_t err_len
);

void plmc_cuda_destroy(void *handle);
const char *plmc_cuda_device_name(const void *handle);
size_t plmc_cuda_vram_bytes(const void *handle);
size_t plmc_cuda_workspace_bytes(const void *handle);

/* Upload/download parameter vector (host always double[n_params], converted on device if FP32). */
int plmc_cuda_upload_x(void *handle, const double *x_host);
int plmc_cuda_download_x(void *handle, double *x_host);

/* Update lambdas and zero_apc_pass (used for -ee pass 2). */
int plmc_cuda_update_lambdas(
    void *handle,
    const double *lambda_h,
    const double *lambda_e,
    int zero_apc_pass
);

/* Evaluate objective + gradient on GPU: reads slot x_slot, writes slot g_slot. */
int plmc_cuda_eval_obj_grad(
    void *handle,
    int x_slot,
    int g_slot,
    double *out_fx,
    double *out_neg_log_lk
);

/* GPU-resident L-BFGS vector primitives (zero PCIe parameter traffic). */
int plmc_cuda_vec_copy(void *handle, int dst_slot, int src_slot);
int plmc_cuda_vec_ncopy(void *handle, int dst_slot, int src_slot);
int plmc_cuda_vec_scale(void *handle, int slot, double alpha);
int plmc_cuda_vec_axpy(void *handle, int y_slot, int x_slot, double alpha);
int plmc_cuda_vec_copy_axpy(void *handle, int dst_slot, int xp_slot, int d_slot, double step);
int plmc_cuda_vec_dot(void *handle, int a_slot, int b_slot, double *out_dot);
int plmc_cuda_vec_diff_dots(
    void *handle,
    int s_slot, int x_slot, int xp_slot,
    int y_slot, int g_slot, int gp_slot,
    double *out_ys, double *out_yy
);
int plmc_cuda_h_e_norms(
    void *handle,
    int x_slot, int g_slot,
    double *out_h_norm, double *out_e_norm,
    double *out_x_norm, double *out_g_norm
);

#ifdef __cplusplus
}
#endif

#endif /* PLMC_CUDA_H */
