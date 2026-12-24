#ifndef KMC_FAST_CUDA_H
#define KMC_FAST_CUDA_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define KMC_CUDA_ABI_VERSION 1u

typedef struct KmcCudaHandle KmcCudaHandle;

uint32_t kmc_cuda_abi_version(void);
const char *kmc_cuda_flavor(void);
const char *kmc_cuda_last_error(void);

int kmc_cuda_probe(int *device_count,
                   char *name_buf,
                   size_t name_cap,
                   int *cc_major,
                   int *cc_minor);

KmcCudaHandle *kmc_cuda_create(int k, int canonical, uint64_t requested_slots);
void kmc_cuda_destroy(KmcCudaHandle *h);
void kmc_cuda_mem_info(KmcCudaHandle *h, uint64_t *table_slots, uint64_t *vram_bytes);

/* Returns:
 *   0  on success
 *   1  on success, table occupancy >= 65% (caller should extract & reset)
 *  -1  CUDA / argument error
 *  -2  probe overflow
 */
int kmc_cuda_ingest(KmcCudaHandle *h,
                    const uint8_t *seq,
                    size_t len,
                    uint64_t *out_distinct_est);

int kmc_cuda_count_occupied(KmcCudaHandle *h, uint64_t *out_n);

/* Extract occupied entries, optionally filtering by [min_cnt, max_cnt] and capping at max_counter.
 * Pass min_cnt=0, max_cnt=UINT64_MAX, max_counter=UINT64_MAX to extract all raw counts (multi-flush).
 * Also returns exact below_min, above_max, total_kmers across all occupied entries in the table.
 */
int kmc_cuda_extract_filtered(KmcCudaHandle *h,
                              uint64_t min_cnt,
                              uint64_t max_cnt,
                              uint64_t max_counter,
                              uint64_t *out_keys,
                              uint32_t *out_counts,
                              size_t cap,
                              size_t *out_n,
                              uint64_t *out_below_min,
                              uint64_t *out_above_max,
                              uint64_t *out_total_kmers,
                              int reset_after);

#ifdef __cplusplus
}
#endif

#endif /* KMC_FAST_CUDA_H */
