#ifndef MAKEBLASTDB_FAST_CUDA_H
#define MAKEBLASTDB_FAST_CUDA_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define MBDB_CUDA_OK           0
#define MBDB_CUDA_ERR_RUNTIME  1
#define MBDB_CUDA_ERR_INVALID  2
#define MBDB_CUDA_ERR_ALLOC    3

/* Probe device 0: writes device_count, device name, compute capability major/minor. */
int mbdb_cuda_probe(
    int *device_count,
    char *name_buf,
    size_t name_cap,
    int *cc_major,
    int *cc_minor);

/* Returns "cuda13" or "cuda12". */
const char *mbdb_cuda_flavor(void);

/* Bulk GPU protein FASTA -> NCBISTDAA encoding + optional BLAST sequence hash.
 * raw: entire FASTA buffer (or chunk).
 * seq_starts / seq_raw_lens: raw byte range of each sequence body (excluding defline).
 * nseq: number of sequences.
 * psq_out: caller buffer of size >= psq_cap (will hold leading 0 + encoded seqs each terminated by 0).
 * out_psq_len: total bytes written to psq_out.
 * out_seq_offs: caller array of length nseq + 1 (exact .pin seq_offsets, starting at 1).
 * out_res_lens: caller array of length nseq (decoded residue lengths).
 * compute_hash: if != 0, writes BLAST_ComputeSequenceHash to out_hashes[0..nseq].
 * invalid_char_out: if return == MBDB_CUDA_ERR_INVALID, receives offending ASCII byte.
 */
int mbdb_cuda_encode_prot_batch(
    const uint8_t *raw,
    size_t raw_len,
    const uint64_t *seq_starts,
    const uint32_t *seq_raw_lens,
    uint32_t nseq,
    uint8_t *psq_out,
    size_t psq_cap,
    size_t *out_psq_len,
    uint32_t *out_seq_offs,
    uint32_t *out_res_lens,
    int compute_hash,
    uint32_t *out_hashes,
    uint8_t *invalid_char_out);

/* Bulk GPU nucleotide FASTA -> NCBI4NA stripped buffer + per-seq base counts + has_amb flags + optional hashes.
 * Used for parallel GPU nucleotide encoding across both many-contig and few-chromosome inputs.
 * out_4na: caller buffer of size >= raw_len (receives concatenated 4NA bytes per sequence).
 * out_seq_base_offs: caller array of length nseq + 1 (0-based offsets in out_4na).
 * out_has_amb: caller array of length nseq (0 or 1).
 * out_hashes: if compute_hash != 0, length nseq.
 */
int mbdb_cuda_encode_nucl_4na_batch(
    const uint8_t *raw,
    size_t raw_len,
    const uint64_t *seq_starts,
    const uint32_t *seq_raw_lens,
    uint32_t nseq,
    uint8_t *out_4na,
    size_t out_4na_cap,
    uint64_t *out_seq_base_offs,
    uint8_t *out_has_amb,
    int compute_hash,
    uint32_t *out_hashes,
    uint8_t *invalid_char_out);

/* Bulk GPU 4NA -> 2-bit packed BLAST4 sequence bytes (parallel across all bases).
 * Uses identical deterministic position-based ambiguity placeholder as CPU.
 * in_4na: concatenated 4NA bytes (length = seq_base_offs[nseq]).
 * seq_base_offs: length nseq + 1.
 * packed_byte_offs: length nseq + 1 (cumulative (nbases/4 + 1) per sequence).
 * out_2na: length packed_byte_offs[nseq].
 */
int mbdb_cuda_pack_nucl_2na_batch(
    const uint8_t *in_4na,
    size_t total_bases,
    const uint64_t *seq_base_offs,
    const uint64_t *packed_byte_offs,
    uint32_t nseq,
    uint8_t *out_2na,
    size_t out_2na_cap);

/* Bulk GPU NCBISTDAA -> ASCII decoding for blastdbcmd -entry all / -entry_batch.
 * psq: raw .psq bytes (slice covering [0..psq_len)).
 * src_offs / dst_offs / lens: length nitems.
 * out_ascii: flat destination buffer of length out_cap.
 */
int mbdb_cuda_decode_prot_batch(
    const uint8_t *psq,
    size_t psq_len,
    const uint64_t *src_offs,
    const uint64_t *dst_offs,
    const uint32_t *lens,
    uint32_t nitems,
    uint8_t *out_ascii,
    size_t out_cap);

/* Bulk GPU 2-bit packed .nsq -> ASCII 'A','C','G','T' decoding for blastdbcmd.
 * Caller applies sparse ambiguity patches after D2H (or for small amb tables).
 */
int mbdb_cuda_decode_nucl_2na_batch(
    const uint8_t *nsq,
    size_t nsq_len,
    const uint64_t *src_offs,
    const uint64_t *dst_offs,
    const uint32_t *nbases,
    uint32_t nitems,
    uint8_t *out_ascii,
    size_t out_cap);

/* Free any cached device buffers. */
void mbdb_cuda_cleanup(void);

#ifdef __cplusplus
}
#endif

#endif /* MAKEBLASTDB_FAST_CUDA_H */
