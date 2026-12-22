/* C ABI of the dlopen-able CUDA backend (libcdhit_fast_cuda.so / libcdhit_fast_cuda_cu12.so).
 *
 * The cdhit-fast CLI loads one of these libraries at run time; nothing links against them at
 * build time. The interface is internal to cdhit-fast and versioned by cdf_abi_version():
 * a caller must check it equals CDF_ABI_VERSION before calling anything else.
 *
 * Unless stated otherwise, functions return 0 on success and a negative error code on failure
 * (-1: not initialised, -2/-3/-2x: device allocation failed, other negative values: a CUDA call
 * failed at that source line). All calls are synchronous with respect to the host buffers.
 */
#ifndef CDHIT_FAST_CUDA_H
#define CDHIT_FAST_CUDA_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define CDF_ABI_VERSION 5
#define CDF_SLOT_HEADER_U32 16 /* u32 per (query, strand) slot in cdf_filter's hdr */
#define CDF_SURVIVOR_U32 16    /* u32 per survivor record written by cdf_filter */

int cdf_abi_version(void);

/* Select CUDA device `device`; report its name, total memory (bytes) and compute capability
 * (major*10+minor). */
int cdf_init(int device, char* name, int name_len, size_t* total_mem, int* cc);

/* Word index of representatives (two sorted levels on the device). */
int cdf_tab_reset(size_t naan);                      /* naan = number of distinct words */
int cdf_tab_add(const uint32_t* trip, size_t n);     /* n (word, local rep, count) triples */
int cdf_tab_remap(const uint32_t* remap, size_t nloc); /* remap[old] = new id or 0xffffffff */
size_t cdf_tab_size(void);                           /* postings currently stored */

/* Dense short-word table (used for -n 2/3): rows of stride_bytes per representative. */
int cdf_dense_reset(size_t stride_bytes);
int cdf_dense_add(const uint8_t* rows, size_t n);
int cdf_dense_remap(const uint32_t* remap, size_t nloc);

/* All encoded residues of the run (nres bytes) and nseq+1 sequence offsets. */
int cdf_seqs(const uint8_t* res, size_t nres, const uint64_t* off, size_t nseq);

/* Per batch: local id -> sequence id, and class (0 = dead) of every local id. */
int cdf_block(const uint32_t* seqmap, const uint8_t* cls, size_t nloc);

/* Banded-alignment scoring: 23x23 matrix, gap open/extend, global identity flag, DNA flag,
 * and the CD-HIT -U / -uS / -uL limits. */
int cdf_dp_params(const int32_t* mat, int64_t gap, int64_t ext, int global, int est, int unmatch_len,
                  double short_unmatch_per, double long_unmatch_per);

/* Device counters: out[0] diag_test pairs, out[1] survivors aligned on the device. */
void cdf_counters(unsigned long long* out);

/* One batch of nq query slots: word counting (mode 0 sparse, 1 dense) -> diagonal test ->
 * banded alignment. `words` holds (word, qcount, j0) triples; slots with hdr[12] != 0 take
 * their candidates from `extra` (slot, local rep, j0 triples). Writes survivors to `out`
 * (CDF_SURVIVOR_U32 u32 each) and returns their number, or the capacity needed if out_cap
 * is too small, or a negative error code. */
long long cdf_filter(int mode, uint32_t* hdr, int nq, const uint32_t* words, size_t nwords, const uint32_t* extra,
                     size_t nextra, int est, double thd, uint32_t* out, size_t out_cap);

#ifdef __cplusplus
}
#endif
#endif
