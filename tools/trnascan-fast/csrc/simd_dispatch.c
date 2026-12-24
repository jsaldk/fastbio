#include "simd_kernels.h"

#include <stdlib.h>
#include <string.h>

#if defined(__x86_64__) || defined(_M_X64)
static int32_t detect_x86_simd(void) {
#if defined(__GNUC__) || defined(__clang__)
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx512f") &&
        __builtin_cpu_supports("avx512bw") &&
        __builtin_cpu_supports("avx512vl")) {
        return TRNASCAN_SIMD_AVX512;
    }
    if (__builtin_cpu_supports("avx2")) {
        return TRNASCAN_SIMD_AVX2;
    }
#endif
    return TRNASCAN_SIMD_SCALAR;
}
#endif

int32_t trnascan_simd_detect_best(void) {
#if defined(__x86_64__) || defined(_M_X64)
    return detect_x86_simd();
#else
    return TRNASCAN_SIMD_SCALAR;
#endif
}

const char *trnascan_simd_name(int32_t kind) {
    switch (kind) {
        case TRNASCAN_SIMD_AVX512: return "avx512";
        case TRNASCAN_SIMD_AVX2:   return "avx2";
        case TRNASCAN_SIMD_SCALAR: return "scalar";
        default:                   return "auto";
    }
}

static int32_t resolve_simd_mode(int32_t requested) {
    int32_t best = trnascan_simd_detect_best();
    int32_t mode = requested;
    if (mode == TRNASCAN_SIMD_AUTO) {
        const char *env = getenv("TRNASCAN_FAST_SIMD");
        if (env && env[0] != '\0') {
            if (strcmp(env, "scalar") == 0) mode = TRNASCAN_SIMD_SCALAR;
            else if (strcmp(env, "avx2") == 0) mode = TRNASCAN_SIMD_AVX2;
            else if (strcmp(env, "avx512") == 0) mode = TRNASCAN_SIMD_AVX512;
        }
    }
    if (mode == TRNASCAN_SIMD_AUTO) {
        return best;
    }
    /* Bound by host CPU capability to guarantee zero SIGILL */
    if (mode == TRNASCAN_SIMD_AVX512 && best < TRNASCAN_SIMD_AVX512) {
        return best;
    }
    if (mode == TRNASCAN_SIMD_AVX2 && best < TRNASCAN_SIMD_AVX2) {
        return best;
    }
    return mode;
}

void trnascan_stage1_scan_blocks(
    int32_t simd_mode,
    const uint8_t *enc_seq,
    size_t seq_len,
    size_t n_blocks,
    uint32_t max_ba_dist,
    int32_t b_prefilter,
    int32_t t_arm_thresh,
    int32_t t_arm_strong,
    int32_t a_thresh,
    uint8_t *out_flags)
{
    int32_t chosen = resolve_simd_mode(simd_mode);
#if defined(__x86_64__) || defined(_M_X64)
    if (chosen == TRNASCAN_SIMD_AVX512) {
        trnascan_stage1_scan_avx512(
            enc_seq, seq_len, n_blocks, max_ba_dist,
            b_prefilter, t_arm_thresh, t_arm_strong, a_thresh, out_flags);
        return;
    }
    if (chosen == TRNASCAN_SIMD_AVX2) {
        trnascan_stage1_scan_avx2(
            enc_seq, seq_len, n_blocks, max_ba_dist,
            b_prefilter, t_arm_thresh, t_arm_strong, a_thresh, out_flags);
        return;
    }
#else
    (void)chosen;
#endif
    trnascan_stage1_scan_scalar(
        enc_seq, seq_len, n_blocks, max_ba_dist,
        b_prefilter, t_arm_thresh, t_arm_strong, a_thresh, out_flags);
}
