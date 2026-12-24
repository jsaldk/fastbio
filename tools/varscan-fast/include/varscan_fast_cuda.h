#ifndef VARSCAN_FAST_CUDA_H
#define VARSCAN_FAST_CUDA_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define VS_CUDA_OK           0
#define VS_CUDA_ERR_NODRV   -1
#define VS_CUDA_ERR_NODEV   -2
#define VS_CUDA_ERR_INIT    -3
#define VS_CUDA_ERR_LAUNCH  -4
#define VS_CUDA_ERR_INVALID -5

typedef struct {
    uint64_t base_off;
    uint64_t qual_off;
    uint32_t base_len;
    uint32_t qual_len;
    uint8_t  ref_code;       /* 0=A, 1=C, 2=G, 3=T, 4=other */
    uint8_t  min_qual_ascii; /* e.g., 15 + 33 = 48 */
    uint16_t _pad;
} VsGpuSampleDesc;

typedef struct {
    uint32_t qual_depth;
    uint32_t ref_fwd;
    uint32_t ref_rev;
    uint32_t a_fwd;
    uint32_t a_rev;
    uint32_t c_fwd;
    uint32_t c_rev;
    uint32_t g_fwd;
    uint32_t g_rev;
    uint32_t t_fwd;
    uint32_t t_rev;
    uint32_t star_cnt;
    uint32_t n_cnt;
    uint32_t ref_qsum;
    uint32_t a_qsum;
    uint32_t c_qsum;
    uint32_t g_qsum;
    uint32_t t_qsum;
    uint32_t has_indel;      /* 1 if '+'/'-' encountered -> CPU exact indel parser */
    uint32_t _pad;
    double   best_var_pval;  /* Exact f64 Fisher p-value for (ref, best_alt) */
} VsGpuSampleOut;

typedef struct {
    uint32_t n_r1;
    uint32_t n_r2;
    uint32_t t_r1;
    uint32_t t_r2;
} VsGpuSomaticPair;

typedef struct {
    double p_right;
    double p_left;
    double p_combined_var;
} VsGpuSomaticPvals;

/* Returns static flavor string ("cu13" or "cu12"). */
const char *vs_cuda_flavor(void);

/* Probe and initialize GPU context; uploads host log_fact[0..65536] table. */
int vs_cuda_init(
    const double *log_fact,
    size_t log_fact_len,
    char *dev_name_out,
    size_t dev_name_cap,
    int *cc_major_out,
    int *cc_minor_out);

/* Batch pileup base/qual tally + exact f64 Fisher p-value on GPU. */
int vs_cuda_tally_batch(
    const uint8_t *raw_buf,
    size_t raw_len,
    const VsGpuSampleDesc *descs,
    uint32_t n_samples,
    VsGpuSampleOut *outs);

/* Batch double-precision 2x2 Fisher exact test for somatic pairs on GPU. */
int vs_cuda_somatic_fisher_batch(
    const VsGpuSomaticPair *pairs,
    uint32_t n_pairs,
    VsGpuSomaticPvals *outs);

/* Release all GPU resources and close libcuda.so.1. */
void vs_cuda_cleanup(void);

#ifdef __cplusplus
}
#endif

#endif /* VARSCAN_FAST_CUDA_H */
