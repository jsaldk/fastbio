#ifndef CCM_FAST_H
#define CCM_FAST_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* SIMD backend selectors matching --simd auto|scalar|avx2|avx512 */
#define CCM_SIMD_AUTO   0
#define CCM_SIMD_SCALAR 1
#define CCM_SIMD_AVX2   2
#define CCM_SIMD_AVX512 3

typedef struct {
    int32_t nrow;
    int32_t ncol;
    int32_t threads;
    int32_t max_iter;
    int32_t last_k;
    int32_t no_apc;
    int32_t renorm;
    int32_t simd_mode;
    int32_t has_init;
    int32_t quiet;
    double  id_thresh;
    double  lfactor;
    double  epsilon;
    double  lambda_v;
} CcmParams;

typedef struct {
    double  b_eff;
    double  w_mean;
    double  w_min;
    double  w_max;
    double  final_fx;
    double  x_norm;
    int32_t iters;
    int32_t evals;
    int32_t simd_used;
    int32_t status;
} CcmStats;

/* Main CPU entry point. */
int32_t ccm_cpu_run(
    const uint8_t   *seqs,
    const CcmParams *params,
    float           *v_io,
    float           *e_u_io,
    double          *mat_out,
    CcmStats        *stats,
    char            *err_buf,
    int32_t          err_cap
);

/* Post-processing: compute contact score matrix from final upper-triangular e_u. */
void ccm_compute_scores(
    int32_t      ncol,
    const float *e_u,
    int32_t      no_apc,
    int32_t      renorm,
    double      *mat_out,
    double      *x_norm_out
);

/* Runtime-dispatched SIMD kernels (compiled 3x: scalar=1, avx2=2, avx512=3). */
int32_t ccm_detect_simd(void);

void ccm_reweight_block_scalar(const uint8_t *seqs_pad, int32_t l_pad, int32_t tail_zeros,
                               int32_t n_start, int32_t n_end, int32_t nrow,
                               int32_t min_id, uint32_t *counts_out);
void ccm_reweight_block_avx2(const uint8_t *seqs_pad, int32_t l_pad, int32_t tail_zeros,
                             int32_t n_start, int32_t n_end, int32_t nrow,
                             int32_t min_id, uint32_t *counts_out);
void ccm_reweight_block_avx512(const uint8_t *seqs_pad, int32_t l_pad, int32_t tail_zeros,
                               int32_t n_start, int32_t n_end, int32_t nrow,
                               int32_t min_id, uint32_t *counts_out);

double ccm_site_fg_scalar(int32_t site, int32_t nrow, int32_t ncol,
                          const uint8_t *x_row, const uint8_t *x_col,
                          const int32_t *col_off, const int32_t *col_idx,
                          const float *weights, const float *v_site_pad,
                          const float *e_site_t, float *diff_buf,
                          float *gv_site_out, float *ge_site_t_out);
double ccm_site_fg_avx2(int32_t site, int32_t nrow, int32_t ncol,
                        const uint8_t *x_row, const uint8_t *x_col,
                        const int32_t *col_off, const int32_t *col_idx,
                        const float *weights, const float *v_site_pad,
                        const float *e_site_t, float *diff_buf,
                        float *gv_site_out, float *ge_site_t_out);
double ccm_site_fg_avx512(int32_t site, int32_t nrow, int32_t ncol,
                          const uint8_t *x_row, const uint8_t *x_col,
                          const int32_t *col_off, const int32_t *col_idx,
                          const float *weights, const float *v_site_pad,
                          const float *e_site_t, float *diff_buf,
                          float *gv_site_out, float *ge_site_t_out);

#ifdef __cplusplus
}
#endif

#endif /* CCM_FAST_H */
