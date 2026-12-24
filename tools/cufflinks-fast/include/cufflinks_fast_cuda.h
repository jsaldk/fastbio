#ifndef CUFFLINKS_FAST_CUDA_H
#define CUFFLINKS_FAST_CUDA_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct CufflinksCudaInfo {
    char flavor[16];
    char device_name[128];
    int32_t device_index;
    int32_t cc_major;
    int32_t cc_minor;
    uint64_t total_mem_bytes;
} CufflinksCudaInfo;

/* Initialize CUDA driver and load embedded fatbin for the selected device.
 * Returns 0 on success, negative on error.
 */
int32_t cufflinks_cuda_init(int32_t device_index, CufflinksCudaInfo *out_info);

/* Run batched EM abundance estimation on GPU across n_loci loci simultaneously.
 * Flat CSR layout across all loci:
 *   locus_tx_off[n_loci + 1]: transcript offsets into eff_len / out_alpha / out_counts
 *   locus_ec_off[n_loci + 1]: equivalence-class offsets into ec_counts / ec_offsets
 *   eff_len[total_tx]:        effective lengths (> 0)
 *   ec_counts[total_ec]:      fragment counts per equivalence class
 *   ec_offsets[total_ec + 1]: CSR offsets into ec_tx_idx (local to each locus!)
 *   ec_tx_idx[total_nnz]:     local transcript index (0..n_tx-1) per equivalence class
 *   out_alpha[total_tx]:      output molar transcript fractions
 *   out_counts[total_tx]:     output expected fragment counts
 *   out_iters[n_loci]:        iterations per locus (or -1 if locus exceeded max shared tx and needs CPU fallback)
 * Returns 0 on success, negative on CUDA error.
 */
int32_t cufflinks_cuda_em_batch(
    uint32_t n_loci,
    uint32_t total_tx,
    uint32_t total_ec,
    uint32_t total_nnz,
    const uint32_t *locus_tx_off,
    const uint32_t *locus_ec_off,
    const double *eff_len,
    const double *ec_counts,
    const uint32_t *ec_offsets,
    const uint32_t *ec_tx_idx,
    uint32_t max_iter,
    double tol,
    double *out_alpha,
    double *out_counts,
    int32_t *out_iters
);

/* Release CUDA context/module resources. */
void cufflinks_cuda_shutdown(void);

#ifdef __cplusplus
}
#endif

#endif
