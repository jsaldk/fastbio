/* C ABI of the clustalo-fast CUDA backend (libclustalo_cuda.so / libclustalo_cuda_cu12.so).
 * The CLI loads it with dlopen; nothing links against it at build time. */
#ifndef CLUSTALO_CUDA_H
#define CLUSTALO_CUDA_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define CF_ERR_TOO_LONG 100000

/* Create a context on device `dev`; NULL when no usable device/driver. */
void *cf_init(int dev, char *name, size_t name_len, int *cc_major, int *cc_minor);
void cf_destroy(void *ctx);
unsigned long long cf_peak_vram(void *ctx);
int cf_runtime_version(void);
const char *cf_error_string(int code);

/* Upload encoded sequences (1-based residue codes, padded) and their k-tuple occurrence lists
 * (CSR per sequence: occ_start has limit + 2 entries per sequence, offsets into occ_pos). */
int cf_upload_seqs(void *ctx, int n, const int8_t *codes, unsigned long long codes_len, const uint64_t *code_off,
                   const int32_t *lens, int limit, const uint32_t *occ_start, const uint32_t *occ_pos,
                   unsigned long long occ_len, const uint64_t *occ_off);

/* k-tuple (ktup = 1) distances for pairs (a, b) with a as sequence 1; mals = per-pair
 * max_aln_length; out = (100 - score%) / 100, bit-identical to Clustal Omega 1.2.4. */
int cf_ktuple(void *ctx, int npairs, const uint32_t *pairs, const uint32_t *mals, int batch_maxlen, int signif,
              int window, int wind_gap, int max_res_code, double *out);

#ifdef __cplusplus
}
#endif
#endif
