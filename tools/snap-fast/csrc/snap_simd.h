#ifndef SNAP_SIMD_H
#define SNAP_SIMD_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    SNAP_SIMD_AUTO   = 0,
    SNAP_SIMD_SCALAR = 1,
    SNAP_SIMD_AVX2   = 2,
    SNAP_SIMD_AVX512 = 3
} SnapSimdMode;

typedef struct {
    const uint8_t *ref;
    uint64_t ref_len;
    const uint8_t *read;
    uint32_t read_len;
    uint32_t max_dist;
} SnapCandJob;

/* Initialize runtime dispatch. Returns effective SnapSimdMode. */
int snap_simd_init(int requested_mode);
int snap_simd_active_mode(void);
const char *snap_simd_mode_name(int mode);

/* Public dispatched entrypoints. */
uint32_t snap_hamming_dist_capped(const uint8_t *ref, const uint8_t *read,
                                  size_t len, uint32_t limit);

uint32_t snap_banded_edit_dist(const uint8_t *ref, size_t ref_len,
                               const uint8_t *read, size_t read_len,
                               uint32_t max_dist, uint32_t *out_end_pos);

/* Batch seed-hash/candidate edit-distance helper for SIMD dispatch. */
void snap_eval_candidates(const uint8_t *genome, uint64_t genome_len,
                          const uint8_t *read_fwd, const uint8_t *read_rc,
                          uint32_t read_len,
                          const uint64_t *cand_pos,
                          const uint8_t *cand_rc,
                          uint32_t n_cands,
                          uint32_t max_dist,
                          uint32_t *out_dists,
                          uint32_t *out_ends);

/* Scalar / AVX2 / AVX-512 implementations */
uint32_t snap_hamming_scalar(const uint8_t *ref, const uint8_t *read,
                             size_t len, uint32_t limit);
uint32_t snap_banded_scalar(const uint8_t *ref, size_t ref_len,
                            const uint8_t *read, size_t read_len,
                            uint32_t max_dist, uint32_t *out_end_pos);

#if defined(__x86_64__) || defined(_M_X64)
uint32_t snap_hamming_avx2(const uint8_t *ref, const uint8_t *read,
                           size_t len, uint32_t limit);
uint32_t snap_banded_avx2(const uint8_t *ref, size_t ref_len,
                          const uint8_t *read, size_t read_len,
                          uint32_t max_dist, uint32_t *out_end_pos);

uint32_t snap_hamming_avx512(const uint8_t *ref, const uint8_t *read,
                             size_t len, uint32_t limit);
uint32_t snap_banded_avx512(const uint8_t *ref, size_t ref_len,
                            const uint8_t *read, size_t read_len,
                            uint32_t max_dist, uint32_t *out_end_pos);
#endif

/* Optional dynamically loaded CUDA driver-API runtime (zero DT_NEEDED). */
int snap_cuda_load(const char *so_dir);
int snap_cuda_is_loaded(void);
const char *snap_cuda_info(void);
int snap_cuda_upload_index(const uint8_t *genome, uint64_t genome_len,
                           const uint64_t *slot_keys, const uint64_t *slot_vals,
                           uint64_t table_mask,
                           const uint64_t *overflow, uint64_t overflow_len,
                           uint32_t seed_size);
int snap_cuda_eval_batch(const uint8_t *reads_fwd, const uint8_t *reads_rc,
                         const uint32_t *read_lens, const uint32_t *read_offs,
                         uint32_t n_reads,
                         const uint64_t *cand_pos, const uint8_t *cand_rc,
                         const uint32_t *cand_offs, const uint32_t *cand_counts,
                         uint32_t total_cands,
                         uint32_t max_dist,
                         uint32_t *out_dists, uint32_t *out_ends);
void snap_cuda_free(void);

/* Zero-copy read-only mmap helpers (pure libc, no external crates). */
const uint8_t *snap_mmap_ro(const char *path, size_t *out_len);
void snap_munmap(const uint8_t *ptr, size_t len);

/* Fast libc AVX2-dispatched memchr wrapper for newline scanning. */
size_t snap_find_byte(const uint8_t *ptr, size_t len, uint8_t needle);

/* Internal shared helper taking precomputed centered Hamming distance. */
uint32_t snap_banded_scalar_with_hd(const uint8_t *ref, size_t ref_len,
                                    const uint8_t *read, size_t read_len,
                                    uint32_t max_dist, uint32_t precomputed_hd,
                                    uint32_t *out_end_pos);

#ifdef __cplusplus
}
#endif

#endif /* SNAP_SIMD_H */
