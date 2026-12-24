#ifndef JELLYFISH_FAST_CUDA_H
#define JELLYFISH_FAST_CUDA_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define JF_CUDA_ABI_VERSION 1u

typedef struct JfCudaHandle JfCudaHandle;

/* Probe CUDA runtime & device availability. Returns 0 if a usable GPU exists, non-zero otherwise. */
int jf_cuda_probe(int *device_count, char *name_buf, size_t name_cap, int *cc_major, int *cc_minor);

/* Return ABI version (JF_CUDA_ABI_VERSION). */
uint32_t jf_cuda_abi_version(void);

/* Return build flavor string ("cuda13" or "cuda12"). */
const char *jf_cuda_flavor(void);

/* Create a GPU k-mer counting context for k in [1..31].
 * table_slots: requested power-of-2 hash table capacity (0 = auto based on free VRAM).
 * only_existing: non-zero for --if mode (only increment pre-inserted keys).
 */
JfCudaHandle *jf_cuda_create(int k, int canonical, uint64_t table_slots, int only_existing);

/* Destroy context and free all GPU allocations. */
void jf_cuda_destroy(JfCudaHandle *h);

/* Pre-insert keys at count=0 (for --if filter mode). Returns 0 on success. */
int jf_cuda_preinsert_keys(JfCudaHandle *h, const uint64_t *keys, size_t n);

/* Count all k-mers in a flat ASCII DNA buffer.
 * Sequences are separated by any non-ACGT sentinel byte (e.g. 'N' or '\0').
 * If qual != NULL and min_qual > 0, bases with qual[i] < min_qual break k-mers.
 * Returns:
 *   0 = success, table still below load limit
 *   1 = success, caller should flush/extract table before next large batch (or table filled)
 *  <0 = error (e.g. -2 = overflow, caller must split batch or flush first)
 */
int jf_cuda_ingest(JfCudaHandle *h,
                   const uint8_t *seq,
                   const uint8_t *qual,
                   size_t len,
                   uint8_t min_qual,
                   uint64_t *out_distinct_est);

/* Return exact number of occupied entries currently in the GPU hash table. */
int jf_cuda_count_occupied(JfCudaHandle *h, uint64_t *out_n);

/* Extract all occupied (key, count) pairs from the GPU hash table into host arrays
 * of length >= cap, writing actual count into *out_n.
 * If reset_after != 0, clears the GPU hash table for the next wave.
 * Returns 0 on success.
 */
int jf_cuda_extract(JfCudaHandle *h,
                    uint64_t *out_keys,
                    uint32_t *out_counts,
                    size_t cap,
                    size_t *out_n,
                    int reset_after);

/* Query current GPU table capacity (slots) and approximate VRAM usage in bytes. */
void jf_cuda_mem_info(JfCudaHandle *h, uint64_t *table_slots, uint64_t *vram_bytes);

/* Return last error message string (never NULL). */
const char *jf_cuda_last_error(void);

#ifdef __cplusplus
}
#endif

#endif /* JELLYFISH_FAST_CUDA_H */
