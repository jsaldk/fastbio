/* Portable baseline unit: runtime ISA dispatch (CPUID via libgcc
 * __builtin_cpu_supports, which also checks OS XSAVE state), the generic
 * 8-lane instantiation (plain x86-64 SSE2 codegen) and exact integer
 * helpers. Never compiled with -march=native. */
#include <stdlib.h>
#include <string.h>
#include "mafft_kernels.h"

#define MF_LANES 8
#define MF_NAME(x) x##_base
#include "mafft_dp_template.h"
#undef MF_LANES
#undef MF_NAME

void mafft_local_batch_avx2(int, int, const int32_t *, const int32_t *, const int32_t *,
                            int32_t, int32_t, int32_t, int16_t *, int32_t *, int32_t *,
                            int32_t *, int32_t *);
void mafft_local_batch_avx512(int, int, const int32_t *, const int32_t *, const int32_t *,
                              int32_t, int32_t, int32_t, int16_t *, int32_t *, int32_t *,
                              int32_t *, int32_t *);
void mafft_global_batch_avx2(int, int, const int32_t *, const int32_t *, const int32_t *,
                             int32_t, int32_t, int, int, int16_t *, int32_t *, int32_t *);
void mafft_global_batch_avx512(int, int, const int32_t *, const int32_t *, const int32_t *,
                               int32_t, int32_t, int, int, int16_t *, int32_t *, int32_t *);

static int detect_isa(void) {
#if defined(__x86_64__) || defined(__i386__)
    __builtin_cpu_init();
    int best = MAFFT_ISA_SCALAR;
    if (__builtin_cpu_supports("avx2")) best = MAFFT_ISA_AVX2;
    if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
        __builtin_cpu_supports("avx512vl"))
        best = MAFFT_ISA_AVX512;
    const char *env = getenv("MAFFT_FAST_ISA");
    if (env) {
        int want = best;
        if (!strcmp(env, "scalar") || !strcmp(env, "base")) want = MAFFT_ISA_SCALAR;
        else if (!strcmp(env, "avx2")) want = MAFFT_ISA_AVX2;
        else if (!strcmp(env, "avx512")) want = MAFFT_ISA_AVX512;
        if (want < best) best = want; /* can only lower, never SIGILL */
    }
    return best;
#else
    return MAFFT_ISA_SCALAR;
#endif
}

int mafft_cpu_best_isa(void) {
    static int cached = -1;
    if (cached < 0) cached = detect_isa();
    return cached;
}

int mafft_isa_lanes(int isa) { return isa == MAFFT_ISA_AVX512 ? 16 : 8; }

void mafft_local_batch(int isa, int n, int M, const int32_t *a, const int32_t *sp,
                       const int32_t *mlen, int32_t open, int32_t ext, int32_t thr,
                       int16_t *ijp, int32_t *work, int32_t *out_maxwm,
                       int32_t *out_endi, int32_t *out_endj) {
    if (isa == MAFFT_ISA_AVX512)
        mafft_local_batch_avx512(n, M, a, sp, mlen, open, ext, thr, ijp, work, out_maxwm, out_endi, out_endj);
    else if (isa == MAFFT_ISA_AVX2)
        mafft_local_batch_avx2(n, M, a, sp, mlen, open, ext, thr, ijp, work, out_maxwm, out_endi, out_endj);
    else
        mafft_local_batch_base(n, M, a, sp, mlen, open, ext, thr, ijp, work, out_maxwm, out_endi, out_endj);
}

void mafft_global_batch(int isa, int n, int M, const int32_t *a, const int32_t *sp,
                        const int32_t *mlen, int32_t open, int32_t ext, int head_gap,
                        int tail_gap, int16_t *ijp, int32_t *work, int32_t *out_wm) {
    if (isa == MAFFT_ISA_AVX512)
        mafft_global_batch_avx512(n, M, a, sp, mlen, open, ext, head_gap, tail_gap, ijp, work, out_wm);
    else if (isa == MAFFT_ISA_AVX2)
        mafft_global_batch_avx2(n, M, a, sp, mlen, open, ext, head_gap, tail_gap, ijp, work, out_wm);
    else
        mafft_global_batch_base(n, M, a, sp, mlen, open, ext, head_gap, tail_gap, ijp, work, out_wm);
}

/* Exact port of refinement.rs `pairwise_score` (C intergroup_score) in
 * integer arithmetic: gap-gap columns skipped; a gap in one row charges one
 * `penalty` and consumes that row's whole gap run (looking at that row
 * only); residue columns add mtx[x][y]. */
int64_t mafft_pair_score_i32(const uint8_t *s1, const uint8_t *s2, int len,
                             const int32_t *mtx, int stride, int32_t penalty,
                             uint8_t gapcode) {
    int64_t score = 0;
    int k = 0;
    while (k < len) {
        const uint8_t a = s1[k], b = s2[k];
        if (a == gapcode) {
            k++;
            if (b == gapcode) continue;
            score += penalty;
            while (k < len && s1[k] == gapcode) k++;
            continue;
        }
        if (b == gapcode) {
            score += penalty;
            k++;
            while (k < len && s2[k] == gapcode) k++;
            continue;
        }
        score += mtx[(long)a * stride + b];
        k++;
    }
    return score;
}
