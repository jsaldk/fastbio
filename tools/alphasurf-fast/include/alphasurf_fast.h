#ifndef ALPHASURF_FAST_H
#define ALPHASURF_FAST_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct AsurfHandle AsurfHandle;

/* device: 0=auto, 1=cuda, 2=cpu
 * precision: 0=auto, 1=fp16, 2=bf16, 3=tf32, 4=fp32 */
AsurfHandle *alphasurf_fast_create(
    const char *weights_path,
    const char *codebook_path,
    int device,
    int precision,
    int device_id
);

void alphasurf_fast_destroy(AsurfHandle *handle);

/* Encode one PDB / .pdb.gz / mmCIF / .cif.gz into pooled 2048-d f32 vector.
 * Returns 0 on success, negative on error. */
int alphasurf_fast_encode_file_pooled(
    const AsurfHandle *handle,
    const char *pdb_path,
    float *out_pooled_2048,
    int32_t *out_n_points
);

#ifdef __cplusplus
}
#endif

#endif
