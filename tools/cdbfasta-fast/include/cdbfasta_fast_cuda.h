#ifndef CDBFASTA_FAST_CUDA_H
#define CDBFASTA_FAST_CUDA_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define CDBFASTA_CUDA_OK           0
#define CDBFASTA_CUDA_ERR_RUNTIME  1
#define CDBFASTA_CUDA_ERR_OVERFLOW 2
#define CDBFASTA_CUDA_ERR_NON4LINE 3

int cdbfasta_cuda_probe(
    int *out_count,
    char *out_name,
    size_t name_cap,
    int *out_cc_major,
    int *out_cc_minor);

const char *cdbfasta_cuda_flavor(void);

int cdbfasta_cuda_scan_fasta_chunk(
    const uint8_t *buf,
    size_t len,
    uint8_t delim,
    int check_zero,
    int extract_mode,
    int case_insensitive,
    size_t cap,
    size_t *out_count,
    uint64_t *out_rec_offs,
    uint32_t *out_key_lens,
    uint32_t *out_hashes,
    uint32_t *out_lower_hashes,
    uint8_t *out_has_upper);

int cdbfasta_cuda_scan_fastq_chunk(
    const uint8_t *buf,
    size_t len,
    int extract_mode,
    int case_insensitive,
    size_t cap,
    size_t *out_count,
    uint64_t *out_rec_offs,
    uint32_t *out_rec_lens,
    uint32_t *out_key_lens,
    uint32_t *out_hashes,
    uint32_t *out_lower_hashes,
    uint8_t *out_has_upper);

int cdbfasta_cuda_yank_probe(
    const uint8_t *cidx_buf,
    size_t cidx_len,
    uint64_t cidx_sig,
    const uint8_t *q_bytes,
    size_t q_bytes_len,
    const uint64_t *q_offs,
    const uint32_t *q_lens,
    uint32_t num_queries,
    int case_insensitive,
    int allow_multi,
    size_t max_hits,
    size_t *out_total_hits,
    uint32_t *out_counts,
    uint32_t *out_hit_offsets,
    uint64_t *out_db_offs,
    uint32_t *out_db_lens);

void cdbfasta_cuda_cleanup(void);

#ifdef __cplusplus
}
#endif

#endif
