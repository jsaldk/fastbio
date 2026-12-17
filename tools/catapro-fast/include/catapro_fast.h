#ifndef CATAPRO_FAST_H
#define CATAPRO_FAST_H

#ifdef __cplusplus
extern "C" {
#endif

typedef struct CataproHandle CataproHandle;

/* device_mode: 0 = auto, 1 = cuda, 2 = cpu
 * precision_mode: 0 = auto/fp16, 1 = bf16, 2 = tf32, 3 = fp32 */
CataproHandle *catapro_fast_create(
    const char *weights_dir,
    int device_mode,
    int precision_mode,
    int gpu_id
);

void catapro_fast_destroy(CataproHandle *handle);

/* Predict log10(kcat [s^-1]), log10(Km [mM]), log10(kcat/Km [s^-1 mM^-1]).
 * Returns 0 on success. */
int catapro_fast_predict_pairs(
    CataproHandle *handle,
    int n_pairs,
    const char *const *sequences,
    const char *const *smiles,
    float *out_kcat,
    float *out_km,
    float *out_act
);

#ifdef __cplusplus
}
#endif

#endif /* CATAPRO_FAST_H */
