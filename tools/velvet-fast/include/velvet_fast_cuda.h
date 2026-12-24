#ifndef VELVET_FAST_CUDA_H
#define VELVET_FAST_CUDA_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Compact canonical k-mer + saturating (k+1)-mer edge record (24 bytes).
 * edge_cov[0..4]: forward outgoing A,C,G,T counts from canonical k-mer.
 * edge_cov[4..8]: reverse outgoing A,C,G,T counts from revcomp(canonical k-mer).
 */
typedef struct {
    uint64_t key;
    uint32_t count;
    uint32_t pad;
    uint8_t  edge_cov[8];
} vf_gpu_kmer_rec_t;

/*
 * Returns 1 if a CUDA device is usable through libcuda.so.1, 0 otherwise.
 * Never links against libcuda.so.1 or libcudart at load time (uses dlopen).
 */
int vf_cuda_probe(int *out_device_count, char *out_name, size_t name_cap);

/*
 * Extracts canonical k-mers and (k+1)-mer edge counts on GPU for packed
 * 2-bit DNA reads (valid bases 0..3, invalid base 4).
 *
 * Parameters:
 *   codes       : flat array of base codes (0=A,1=C,2=G,3=T,4=invalid)
 *   offsets     : length n_reads + 1 byte/base offsets into codes
 *   n_reads     : number of reads
 *   k           : odd k-mer length in [11, 31]
 *   strand_spec : 0 = canonical (both strands), 1 = forward only
 *   out_recs    : caller-allocated output buffer (or NULL to query required cap)
 *   out_cap     : capacity of out_recs in records
 *   out_count   : number of unique records written (sorted by key)
 *   err_buf     : optional error message buffer
 *   err_cap     : capacity of err_buf
 *
 * Returns 0 on success, non-zero on error.
 */
int vf_cuda_extract_kmers(
    const uint8_t *codes,
    size_t codes_len,
    const uint64_t *offsets,
    size_t n_reads,
    uint32_t k,
    int strand_spec,
    vf_gpu_kmer_rec_t *out_recs,
    size_t out_cap,
    size_t *out_count,
    char *err_buf,
    size_t err_cap
);

/*
 * Returns the CUDA major version (12 or 13) this shim was built with.
 */
int vf_cuda_toolkit_major(void);

#ifdef __cplusplus
}
#endif

#endif
