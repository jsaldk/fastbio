/* C ABI of the fieldtools-fast CUDA backend (libfieldtools_cuda.so = CUDA 13,
 * libfieldtools_cuda_cu12.so = CUDA 12). fieldtools-fast loads it with dlopen at run time.
 * All functions return 0 on success and -1 on failure (message from ft_last_error()). */
#ifndef FIELDTOOLS_CUDA_H
#define FIELDTOOLS_CUDA_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

#define FIELDTOOLS_CUDA_ABI 1

int ft_abi_version(void);
const char *ft_last_error(void);
int ft_open(int device, char *name, int name_len, int *sm_count, size_t *total_mem);
void ft_close(void);
/* Device memory allocated by the last compute call, bytes (excludes the CUDA context). */
size_t ft_last_device_bytes(void);

/* Raw Coulomb sums for every (frame, run). A run is a contiguous atom range
 * [run_start, run_start + run_len) seen from target run_target; target_vector[t] != 0 marks a
 * bond (vector) target. Per frame f: coordinates xs[f], ys[f], zs[f] (n_atoms floats each) and
 * charges q64[f] / q32[f]; geoms[(f * n_targets + t) * 6 ..] = tx, ty, tz, vx, vy, vz.
 * out[(f * n_runs + r) * 2 + {0, 1}] = (field sum, energy sum) in the summation order documented
 * in fieldtools-fast src/simd.rs, i.e. bit-identical to the CPU backends.
 * fp32 != 0 selects the FP32-term / FP64-sum mode. */
int ft_run_sums(int32_t n_atoms, int32_t n_frames, const float *const *xs, const float *const *ys,
                const float *const *zs, const double *const *q64, const float *const *q32,
                int32_t n_runs, const int32_t *run_start, const int32_t *run_len, const int32_t *run_target,
                int32_t n_targets, const uint8_t *target_vector, const double *geoms, int32_t calc_energy,
                int32_t fp32, double *out, double *kernel_ms);

#ifdef __cplusplus
}
#endif
#endif
