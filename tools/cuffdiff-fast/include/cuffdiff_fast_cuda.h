#ifndef CUFFDIFF_FAST_CUDA_H
#define CUFFDIFF_FAST_CUDA_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct CuffdiffCudaInfo {
    char flavor[16];
    char device_name[128];
    int32_t device_index;
    int32_t cc_major;
    int32_t cc_minor;
    uint64_t total_mem_bytes;
} CuffdiffCudaInfo;

/* Initialize CUDA Driver API (dlopen libcuda.so.1). Returns 0 on success. */
int32_t cuffdiff_cuda_init(int32_t device_index, CuffdiffCudaInfo *out_info);

/* Release CUDA context and resources. */
void cuffdiff_cuda_shutdown(void);

/* Run batched EM abundance estimation (+ optional deterministic bootstrap variance)
 * across `n_loci` (locus, replicate) jobs on the GPU.
 *
 * Returns 0 on success, < 0 on error.
 */
int32_t cuffdiff_cuda_em_batch(
    uint32_t n_loci,
    uint32_t total_tx,
    uint32_t total_ec,
    uint32_t total_nnz,
    const uint32_t *locus_tx_off,   /* [n_loci + 1] */
    const uint32_t *locus_ec_off,   /* [n_loci + 1] */
    const double *eff_len,          /* [total_tx] */
    const double *ec_counts,        /* [total_ec] */
    const uint32_t *ec_offsets,     /* [total_ec + n_loci] or flat per-locus [total_ec + 1] */
    const uint32_t *ec_tx_idx,      /* [total_nnz] global tx indices in [tx_beg, tx_end) */
    uint32_t max_iter,
    double tol,
    uint32_t n_boot,
    uint64_t seed,
    double *out_alpha,              /* [total_tx] */
    double *out_counts,             /* [total_tx] */
    double *out_boot_var            /* [total_tx] */
);

#ifdef __cplusplus
}
#endif

#endif
