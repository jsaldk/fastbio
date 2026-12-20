/* C ABI of the gemme-fast CUDA backend (libgemme_cuda.so = CUDA 13, libgemme_cuda_cu12.so = CUDA 12).
 * gemme-fast loads it with dlopen at run time; nothing links against it at build time.
 * All functions return 0 on success and -1 on failure (message from gc_last_error()). */
#ifndef GEMME_CUDA_H
#define GEMME_CUDA_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

#define GEMME_CUDA_ABI 1

int gc_abi_version(void);
const char *gc_last_error(void);
/* Select and initialise `device`; writes its name, SM count and total memory. */
int gc_open(int device, char *name, int name_len, int *sm_count, size_t *total_mem);
void gc_close(void);
/* Device memory allocated by the last compute call, bytes (excludes the CUDA context). */
size_t gc_last_device_bytes(void);

/* Column statistics of an alignment (symbols 0..19 = amino acids, 20 = gap), row-major
 * n_seqs x npos, row 0 = query. t2[j] = trace[j]^2, inv_npos = 1.0 / npos.
 * Outputs (row-major per column): occ_* [npos][21], cnt [npos][20], min1/min2 [npos][20]
 * (+inf where absent), and the number of sequences with pId > 0.6 / > 0.8. */
int gc_column_stats(const uint8_t *ali, int64_t n_seqs, int32_t npos, const double *t2, double inv_npos,
                    uint32_t *occ_all, uint32_t *occ_cons, uint32_t *occ_very_cons, uint32_t *cnt,
                    double *min1, double *min2, int64_t *n_cons, int64_t *n_very_cons,
                    double *kernel_ms);

#ifdef __cplusplus
}
#endif
#endif
