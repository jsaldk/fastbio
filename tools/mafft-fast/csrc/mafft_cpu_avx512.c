/* AVX-512 instantiation of the lane-interleaved DP (16 x int32). Compiled
 * with -mavx512f -mavx512bw -mavx512vl in its own unit; only called after
 * runtime CPUID confirms AVX-512F/BW/VL. */
#define MF_LANES 16
#define MF_NAME(x) x##_avx512
#include "mafft_dp_template.h"
