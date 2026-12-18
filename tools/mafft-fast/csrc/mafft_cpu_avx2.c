/* AVX2 instantiation of the lane-interleaved DP (8 x int32). Compiled with
 * -mavx2 in its own unit; only called after runtime CPUID confirms AVX2. */
#define MF_LANES 8
#define MF_NAME(x) x##_avx2
#include "mafft_dp_template.h"
