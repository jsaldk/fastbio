/* dssp-fast C API (libdssp_fast.so): bit-exact DSSP 2.0.4 secondary
 * structure and accessibility. Thread-safe; links only libc/libm/libgcc_s.
 * The optional CUDA backend (libdssp_fast_cuda*.so) is loaded with dlopen
 * from the directory of the running executable (or DSSP_FAST_CUDA_LIB). */
#ifndef DSSP_FAST_H
#define DSSP_FAST_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

enum { DSSP_FAST_FORMAT_DSSP = 0, DSSP_FAST_FORMAT_MMCIF = 1 };
enum { DSSP_FAST_DEVICE_AUTO = 0, DSSP_FAST_DEVICE_CUDA = 1, DSSP_FAST_DEVICE_CPU = 2 };

/* "dssp-fast <version> (DSSP 2.0.4 compatible)" */
const char *dssp_fast_version(void);

/* Like `mkdssp-fast -i input -o output`: one file, or a directory / .list
 * file in batch mode (output is then a directory). threads <= 0: all CPUs.
 * Returns 0 ok, 1 error (message in err), 2 some batch inputs failed. */
int dssp_fast_run(const char *input, const char *output, int format, int device, int threads, char *err,
                  size_t err_len);

/* In-memory: PDB/mmCIF text (gzip allowed) -> output buffer *out (*out_len
 * bytes, not NUL-terminated), released with dssp_fast_free. name may be NULL
 * (used for format detection and the mmCIF entry id). Returns 0 or 1. */
int dssp_fast_compute(const uint8_t *data, size_t len, const char *name, int format, int device, int threads,
                      uint8_t **out, size_t *out_len, char *err, size_t err_len);

void dssp_fast_free(uint8_t *p, size_t len);

#ifdef __cplusplus
}
#endif
#endif
