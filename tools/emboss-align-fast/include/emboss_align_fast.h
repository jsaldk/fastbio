/* emboss-align-fast C ABI (libemboss_align_fast.so), GPL-2.0-or-later.
 * Exact EMBOSS 6.6.0 needle / water results; same engine as the CLI. */
#ifndef EMBOSS_ALIGN_FAST_H
#define EMBOSS_ALIGN_FAST_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    float score;            /* EMBOSS "Score"                                  */
    int32_t length;         /* "Length" (alignment columns)                    */
    int32_t identity;       /* "Identity" count                                */
    int32_t similarity;     /* "Similarity" count                              */
    int32_t gaps;           /* "Gaps" count                                    */
    int32_t start1, start2; /* 1-based first aligned residue of a and b        */
    char *aln_a, *aln_b;    /* gapped alignment strings, '-' for gaps          */
} eaf_result;

enum { EAF_NEEDLE = 0, EAF_WATER = 1 };
enum { EAF_DEVICE_AUTO = 0, EAF_DEVICE_CUDA = 1, EAF_DEVICE_CPU = 2 };

/* Align a against n sequences. matrix: builtin EMBOSS name (EBLOSUM62,
 * EDNAFULL, EPAM250, ...) or a matrix file path; NULL = EBLOSUM62, or
 * EDNAFULL when every sequence looks nucleic. Penalties as in EMBOSS
 * (gapopen 0..100, gapextend 0..10; endweight/endopen/endextend for needle).
 * threads <= 0 uses every CPU in the affinity mask. Returns 0 on success,
 * -1 on error (eaf_last_error). Free each result with eaf_result_free. */
int eaf_align_batch(int program, const char *a, const char *const *bs, int n, const char *matrix,
                    float gapopen, float gapextend, int endweight, float endopen, float endextend,
                    int threads, int device, eaf_result *out);

/* One pair, CPU, single thread. */
int eaf_align(int program, const char *a, const char *b, const char *matrix, float gapopen,
              float gapextend, int endweight, float endopen, float endextend, eaf_result *out);

void eaf_result_free(eaf_result *r);
const char *eaf_last_error(void); /* message of the last failure on this thread */
const char *eaf_version(void);

#ifdef __cplusplus
}
#endif
#endif
