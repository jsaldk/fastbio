#include "simd_kernels.h"
#include <stdatomic.h>

static _Atomic int32_t g_simd_mode = RPS_SIMD_AUTO;
static _Atomic int32_t g_detected_mode = 0;
static _Atomic int32_t g_effective_mode = 0;

int32_t rps_simd_detect(void) {
    int32_t cached = atomic_load_explicit(&g_detected_mode, memory_order_relaxed);
    if (cached != 0) return cached;
    int32_t mode = RPS_SIMD_SCALAR;
#if defined(__x86_64__)
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx512f") &&
        __builtin_cpu_supports("avx512bw") &&
        __builtin_cpu_supports("avx512vl")) {
        mode = RPS_SIMD_AVX512;
    } else if (__builtin_cpu_supports("avx2")) {
        mode = RPS_SIMD_AVX2;
    }
#endif
    atomic_store_explicit(&g_detected_mode, mode, memory_order_relaxed);
    return mode;
}

void rps_simd_set_mode(int32_t mode) {
    int32_t hw = rps_simd_detect();
    if (mode == RPS_SIMD_AUTO) {
        atomic_store_explicit(&g_simd_mode, RPS_SIMD_AUTO, memory_order_relaxed);
        atomic_store_explicit(&g_effective_mode, hw, memory_order_relaxed);
        return;
    }
    if (mode > hw) mode = hw;
    if (mode < RPS_SIMD_SCALAR) mode = RPS_SIMD_SCALAR;
    atomic_store_explicit(&g_simd_mode, mode, memory_order_relaxed);
    atomic_store_explicit(&g_effective_mode, mode, memory_order_relaxed);
}

int32_t rps_simd_get_mode(void) {
    int32_t eff = atomic_load_explicit(&g_effective_mode, memory_order_relaxed);
    if (eff != 0) return eff;
    int32_t m = atomic_load_explicit(&g_simd_mode, memory_order_relaxed);
    eff = (m == RPS_SIMD_AUTO) ? rps_simd_detect() : m;
    atomic_store_explicit(&g_effective_mode, eff, memory_order_relaxed);
    return eff;
}

const char *rps_simd_mode_name(int32_t mode) {
    switch (mode) {
        case RPS_SIMD_AVX512: return "avx512";
        case RPS_SIMD_AVX2:   return "avx2";
        case RPS_SIMD_SCALAR: return "scalar";
        default:              return "auto";
    }
}

void rps_ungapped_xdrop_batch(
    const uint8_t *qseq,
    int32_t qlen,
    const int32_t *pssm,
    const int32_t *q_pos,
    const int32_t *db_pos,
    const int32_t *prof_start,
    const int32_t *prof_end,
    int32_t n,
    int32_t xdrop,
    RpsUngapResult *out
) {
    int32_t mode = rps_simd_get_mode();
#if defined(__x86_64__)
    if (mode == RPS_SIMD_AVX512) {
        rps_ungapped_xdrop_batch_avx512(qseq, qlen, pssm, q_pos, db_pos, prof_start, prof_end, n, xdrop, out);
        return;
    }
    if (mode == RPS_SIMD_AVX2) {
        rps_ungapped_xdrop_batch_avx2(qseq, qlen, pssm, q_pos, db_pos, prof_start, prof_end, n, xdrop, out);
        return;
    }
#else
    (void)mode;
#endif
    rps_ungapped_xdrop_batch_scalar(qseq, qlen, pssm, q_pos, db_pos, prof_start, prof_end, n, xdrop, out);
}

RpsGapResult rps_gapped_pssm_xdrop(
    const uint8_t *qseq,
    int32_t qlen,
    const int32_t *prof_pssm,
    int32_t slen,
    int32_t q_start,
    int32_t s_start,
    int32_t dir,
    int32_t gap_open,
    int32_t gap_extend,
    int32_t xdrop,
    int32_t *prev_h,
    int32_t *curr_h,
    int32_t *prev_e,
    int32_t *curr_e
) {
    int32_t mode = rps_simd_get_mode();
#if defined(__x86_64__)
    if (mode == RPS_SIMD_AVX512) {
        return rps_gapped_pssm_xdrop_avx512(
            qseq, qlen, prof_pssm, slen, q_start, s_start, dir,
            gap_open, gap_extend, xdrop, prev_h, curr_h, prev_e, curr_e);
    }
    if (mode == RPS_SIMD_AVX2) {
        return rps_gapped_pssm_xdrop_avx2(
            qseq, qlen, prof_pssm, slen, q_start, s_start, dir,
            gap_open, gap_extend, xdrop, prev_h, curr_h, prev_e, curr_e);
    }
#else
    (void)mode;
#endif
    return rps_gapped_pssm_xdrop_scalar(
        qseq, qlen, prof_pssm, slen, q_start, s_start, dir,
        gap_open, gap_extend, xdrop, prev_h, curr_h, prev_e, curr_e);
}
