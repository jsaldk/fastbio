#ifndef PEAR_FAST_CUDA_H
#define PEAR_FAST_CUDA_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define PEAR_CUDA_ABI_VERSION 1
#define PEAR_LUT_DIM 96

/* Output per read pair from GPU overlap alignment + statistical test */
typedef struct {
    int32_t best_pos1;   /* start index in R1 (0 for read-through, n-ovl for normal) */
    int32_t best_pos2;   /* start index in R2_rc (0 for normal, shift for read-through) */
    int32_t best_ovl;    /* overlap length */
    int32_t assembled;   /* 1 if passes overlap + bounds + statistical test, 0 otherwise */
} PearCudaPairOut;

/* Parameters for a batch launch */
typedef struct {
    int32_t min_overlap;
    int32_t min_asm_len;
    int32_t max_asm_len;     /* 0 = unlimited */
    int32_t score_method;    /* 1=OES, 2=AS, 3=NoQ */
    int32_t test_method;     /* 1=min_overlap, 2=observed_overlap */
    int32_t p_test_enabled;  /* 1 if p < 1.0, 0 if disabled */
    int32_t nbase_match;     /* 1 if -z enabled */
    int32_t crit_len;        /* length of oes_crit table */
} PearCudaParams;

int32_t pear_cuda_abi_version(void);
int32_t pear_cuda_device_count(void);
int32_t pear_cuda_device_info(int32_t device_id,
                              char *name_out,
                              int32_t name_cap,
                              int32_t *cc_major,
                              int32_t *cc_minor,
                              uint64_t *vram_bytes);

void *pear_cuda_create(int32_t device_id);
void pear_cuda_destroy(void *ctx);

/* Upload static lookup tables once per run */
int32_t pear_cuda_set_tables(void *ctx,
                             const int32_t *score_match_lut,    /* 96*96 */
                             const int32_t *score_mismatch_lut, /* 96*96 */
                             const int32_t *oes_match_lut,      /* 96*96 */
                             const int32_t *oes_mismatch_lut,   /* 96*96 */
                             int32_t score_n_val,
                             int32_t oes_n_val,
                             const int64_t *oes_crit_scaled,    /* crit_len entries */
                             int32_t crit_len);

/* Align a packed batch of n_pairs read pairs (R1 and already reverse-complemented R2_rc) */
int32_t pear_cuda_align_batch(void *ctx,
                              int32_t n_pairs,
                              const uint8_t *r1_seq,
                              const uint8_t *r1_qual,
                              const uint32_t *r1_off,
                              const uint32_t *r1_len,
                              uint64_t r1_total_bytes,
                              const uint8_t *r2_seq,
                              const uint8_t *r2_qual,
                              const uint32_t *r2_off,
                              const uint32_t *r2_len,
                              uint64_t r2_total_bytes,
                              const PearCudaParams *params,
                              PearCudaPairOut *out_pairs);

#ifdef __cplusplus
}
#endif

#endif /* PEAR_FAST_CUDA_H */
