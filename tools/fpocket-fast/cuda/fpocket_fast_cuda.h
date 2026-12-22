/* ABI of libfpocket_fast_cuda.so (CUDA 13) / libfpocket_fast_cuda_cu12.so
 * (CUDA 12). The fpocket-fast binary loads one of them with dlopen at run
 * time; the job layout is defined in fpf_mc.h. */
#ifndef FPOCKET_FAST_CUDA_H
#define FPOCKET_FAST_CUDA_H
#include <stdint.h>
#include "fpf_mc.h"
#ifdef __cplusplus
extern "C" {
#endif
/* number of visible devices (0 if none); name/version of device 0 */
int fpf_cuda_probe(char *name, int name_len, int *runtime_version, int *driver_version);
/* select a device and create its context; 0 on success */
int fpf_cuda_init(int device);
/* Monte-Carlo hit counts for njobs pockets into counts[njobs * FPF_MC_REPS] */
int fpf_cuda_mc(const FpfMcJob *jobs, int njobs, const uint32_t *cell_start, uint64_t n_cell_start,
                const float *sx, const float *sy, const float *sz, const float *sr2, uint64_t n_sph,
                uint32_t *counts);
/* device bytes held by the backend's buffer pool */
void fpf_cuda_vram(uint64_t *used_pool_bytes);
#ifdef __cplusplus
}
#endif
#endif
