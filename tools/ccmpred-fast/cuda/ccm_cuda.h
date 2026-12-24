#ifndef CCM_FAST_CUDA_H
#define CCM_FAST_CUDA_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int32_t nrow;
    int32_t ncol;
    int32_t device_id;
    int32_t max_iter;
    int32_t last_k;
    int32_t no_apc;
    int32_t renorm;
    int32_t has_init;
    int32_t quiet;
    double  id_thresh;
    double  lfactor;
    double  epsilon;
    double  lambda_v;
} CcmCudaParams;

typedef struct {
    double  b_eff;
    double  w_mean;
    double  w_min;
    double  w_max;
    double  final_fx;
    double  x_norm;
    int32_t iters;
    int32_t evals;
    int32_t status;
} CcmCudaStats;

/* Probe CUDA availability and return device description for device_id (<0 -> 0). */
int32_t ccmc_probe(int32_t device_id, char *desc_buf, int32_t desc_cap);

/* Execute full GPU-resident sequence reweighting + PLM CG optimization. */
int32_t ccmc_run(
    const uint8_t       *seqs,
    const CcmCudaParams *params,
    float               *v_io,
    float               *e_u_io,
    double              *mat_out,
    CcmCudaStats        *stats,
    char                *err_buf,
    int32_t              err_cap
);

#ifdef __cplusplus
}
#endif

#endif /* CCM_FAST_CUDA_H */
