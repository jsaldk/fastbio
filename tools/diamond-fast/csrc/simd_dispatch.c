#include "simd_kernels.h"
#include <stdlib.h>
#include <string.h>

static int detect_isa_uncached(void) {
    const char* env = getenv("DIAMOND_FAST_SIMD");
    if (env) {
        if (strcmp(env, "scalar") == 0) return 0;
#if defined(__x86_64__)
        if (strcmp(env, "avx2") == 0 && __builtin_cpu_supports("avx2")) return 1;
        if (strcmp(env, "avx512") == 0 &&
            __builtin_cpu_supports("avx512f") &&
            __builtin_cpu_supports("avx512bw") &&
            __builtin_cpu_supports("avx512vl")) {
            return 2;
        }
#endif
    }
#if defined(__x86_64__)
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx512f") &&
        __builtin_cpu_supports("avx512bw") &&
        __builtin_cpu_supports("avx512vl")) {
        return 2;
    }
    if (__builtin_cpu_supports("avx2")) {
        return 1;
    }
#endif
    return 0;
}

static int g_isa = -1;

int df_simd_isa_id(void) {
    int v = __atomic_load_n(&g_isa, __ATOMIC_ACQUIRE);
    if (v < 0) {
        v = detect_isa_uncached();
        __atomic_store_n(&g_isa, v, __ATOMIC_RELEASE);
    }
    return v;
}

const char* df_simd_isa_name(void) {
    switch (df_simd_isa_id()) {
        case 2: return "AVX-512";
        case 1: return "AVX2";
        default: return "scalar";
    }
}

uint64_t df_mask_tantan_periods_dispatch(const uint8_t* red, size_t len, uint32_t max_p) {
    switch (df_simd_isa_id()) {
#if defined(__x86_64__)
        case 2:
            return df_mask_tantan_periods_avx512(red, len, max_p);
        case 1:
            return df_mask_tantan_periods_avx2(red, len, max_p);
#endif
        default:
            return df_mask_tantan_periods_scalar(red, len, max_p);
    }
}

void df_scan_targets_dispatch(
    const DfSeedCtx* ctx,
    const uint8_t*   t_seqs,
    const uint64_t*  t_offsets,
    const uint32_t*  t_lengths,
    uint32_t         t_lo,
    uint32_t         t_hi,
    DfEmitHitFn      emit,
    void*            emit_ctx) {
    switch (df_simd_isa_id()) {
#if defined(__x86_64__)
        case 2:
            df_scan_targets_avx512(ctx, t_seqs, t_offsets, t_lengths, t_lo, t_hi, emit, emit_ctx);
            return;
        case 1:
            df_scan_targets_avx2(ctx, t_seqs, t_offsets, t_lengths, t_lo, t_hi, emit, emit_ctx);
            return;
#endif
        default:
            df_scan_targets_scalar(ctx, t_seqs, t_offsets, t_lengths, t_lo, t_hi, emit, emit_ctx);
            return;
    }
}

void df_banded_sw_batch_dispatch(
    const DfSwTask*  tasks,
    size_t           num_tasks,
    const uint8_t*   q_seqs,
    const int8_t*    q_bias,
    const uint64_t*  q_offsets,
    const uint32_t*  q_lengths,
    const uint8_t*   t_seqs,
    const uint64_t*  t_offsets,
    const uint32_t*  t_lengths,
    const int8_t*    mat32,
    int32_t          gap_open,
    int32_t          gap_extend,
    DfSwScoreResult* out) {
    switch (df_simd_isa_id()) {
#if defined(__x86_64__)
        case 2:
            df_banded_sw_batch_avx512(
                tasks, num_tasks, q_seqs, q_bias, q_offsets, q_lengths,
                t_seqs, t_offsets, t_lengths, mat32, gap_open, gap_extend, out);
            return;
        case 1:
            df_banded_sw_batch_avx2(
                tasks, num_tasks, q_seqs, q_bias, q_offsets, q_lengths,
                t_seqs, t_offsets, t_lengths, mat32, gap_open, gap_extend, out);
            return;
#endif
        default:
            df_banded_sw_batch_scalar(
                tasks, num_tasks, q_seqs, q_bias, q_offsets, q_lengths,
                t_seqs, t_offsets, t_lengths, mat32, gap_open, gap_extend, out);
            return;
    }
}
