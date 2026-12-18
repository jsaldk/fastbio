/* muscle_cpu_avx2.c - AVX2+FMA unit (runtime CPUID gated). */
#include <immintrin.h>
#include "muscle_kernels.h"

#define MF_SUFFIX(n) mf_avx2_##n
#include "muscle_dp_impl.h"

#define MF_VEC_AVX2 1
#include "muscle_simd_impl.h"

uint32_t mf_avx2_pair_post(const mf_hmm_t *h, const uint8_t *x, uint32_t lx, const uint8_t *y, uint32_t ly,
                           float *work, uint32_t *offsets, mf_entry_t *entries, float *ea) {
    return mf_avx2_pair_post_scalar(h, x, lx, y, ly, work, offsets, entries, ea);
}
