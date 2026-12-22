#include "mcl_simd.h"
#include <stdlib.h>
#include <string.h>

static int g_simd_level = -1;

static int detect_simd_level(void) {
    const char *env = getenv("MCL_FAST_SIMD");
    if (env && env[0] != '\0') {
        if (strcmp(env, "scalar") == 0) return MCL_SIMD_SCALAR;
        if (strcmp(env, "avx2") == 0) {
#if defined(__x86_64__) || defined(_M_X64)
            __builtin_cpu_init();
            if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) {
                return MCL_SIMD_AVX2;
            }
#endif
            return MCL_SIMD_SCALAR;
        }
        if (strcmp(env, "avx512") == 0) {
#if defined(__x86_64__) || defined(_M_X64)
            __builtin_cpu_init();
            if (__builtin_cpu_supports("avx512f") &&
                __builtin_cpu_supports("avx512dq") &&
                __builtin_cpu_supports("avx512vl") &&
                __builtin_cpu_supports("fma")) {
                return MCL_SIMD_AVX512;
            }
#endif
            return MCL_SIMD_SCALAR;
        }
    }

#if defined(__x86_64__) || defined(_M_X64)
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx512f") &&
        __builtin_cpu_supports("avx512dq") &&
        __builtin_cpu_supports("avx512vl") &&
        __builtin_cpu_supports("fma")) {
        return MCL_SIMD_AVX512;
    }
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) {
        return MCL_SIMD_AVX2;
    }
#endif
    return MCL_SIMD_SCALAR;
}

int mcl_simd_level(void) {
    int lvl = __atomic_load_n(&g_simd_level, __ATOMIC_ACQUIRE);
    if (lvl < 0) {
        lvl = detect_simd_level();
        __atomic_store_n(&g_simd_level, lvl, __ATOMIC_RELEASE);
    }
    return lvl;
}

const char *mcl_simd_name(int level) {
    switch (level) {
        case MCL_SIMD_AVX512: return "avx512";
        case MCL_SIMD_AVX2:   return "avx2";
        default:              return "scalar";
    }
}

size_t mcl_scatter_init_f32(
    float *acc,
    uint32_t *touched,
    const uint32_t *rows,
    const float *vals,
    size_t len,
    float a)
{
#if defined(__x86_64__) || defined(_M_X64)
    int lvl = mcl_simd_level();
    if (lvl == MCL_SIMD_AVX512) {
        return mcl_scatter_init_f32_avx512(acc, touched, rows, vals, len, a);
    }
    if (lvl == MCL_SIMD_AVX2) {
        return mcl_scatter_init_f32_avx2(acc, touched, rows, vals, len, a);
    }
#endif
    return mcl_scatter_init_f32_scalar(acc, touched, rows, vals, len, a);
}

void mcl_scatter_add_f32(
    float *acc,
    uint32_t *touched,
    size_t *n_touched,
    const uint32_t *rows,
    const float *vals,
    size_t len,
    float a)
{
#if defined(__x86_64__) || defined(_M_X64)
    int lvl = mcl_simd_level();
    if (lvl == MCL_SIMD_AVX512) {
        mcl_scatter_add_f32_avx512(acc, touched, n_touched, rows, vals, len, a);
        return;
    }
    if (lvl == MCL_SIMD_AVX2) {
        mcl_scatter_add_f32_avx2(acc, touched, n_touched, rows, vals, len, a);
        return;
    }
#endif
    mcl_scatter_add_f32_scalar(acc, touched, n_touched, rows, vals, len, a);
}

void mcl_scatter_group8_f32(
    float *acc8,
    uint32_t *touched,
    size_t *n_touched,
    const uint32_t *rows,
    const float *vals,
    size_t len,
    const float *a8)
{
#if defined(__x86_64__) || defined(_M_X64)
    int lvl = mcl_simd_level();
    if (lvl == MCL_SIMD_AVX512 || lvl == MCL_SIMD_AVX2) {
        mcl_scatter_group8_f32_avx2(acc8, touched, n_touched, rows, vals, len, a8);
        return;
    }
#endif
    mcl_scatter_group8_f32_scalar(acc8, touched, n_touched, rows, vals, len, a8);
}

void mcl_scatter_group16_f32(
    float *acc16,
    uint32_t *touched,
    size_t *n_touched,
    const uint32_t *rows,
    const float *vals,
    size_t len,
    const float *a16)
{
#if defined(__x86_64__) || defined(_M_X64)
    int lvl = mcl_simd_level();
    if (lvl == MCL_SIMD_AVX512) {
        mcl_scatter_group16_f32_avx512(acc16, touched, n_touched, rows, vals, len, a16);
        return;
    }
#endif
    mcl_scatter_group16_f32_scalar(acc16, touched, n_touched, rows, vals, len, a16);
}

size_t mcl_extract_zero_partition_f32(
    float *acc,
    const uint32_t *touched,
    size_t m,
    float thresh,
    double pct_frac,
    uint32_t *out_idx,
    float *out_val,
    double *out_kept_mass,
    size_t *out_pruned_len)
{
#if defined(__x86_64__) || defined(_M_X64)
    int lvl = mcl_simd_level();
    if (lvl == MCL_SIMD_AVX512) {
        return mcl_extract_zero_partition_f32_avx512(
            acc, touched, m, thresh, pct_frac, out_idx, out_val, out_kept_mass, out_pruned_len);
    }
    if (lvl == MCL_SIMD_AVX2) {
        return mcl_extract_zero_partition_f32_avx2(
            acc, touched, m, thresh, pct_frac, out_idx, out_val, out_kept_mass, out_pruned_len);
    }
#endif
    return mcl_extract_zero_partition_f32_scalar(
        acc, touched, m, thresh, pct_frac, out_idx, out_val, out_kept_mass, out_pruned_len);
}

void mcl_extract_zero_group8_f32(
    float *acc8,
    const uint32_t *touched,
    size_t m,
    float thresh,
    double pct_frac,
    size_t lane_cap,
    uint32_t *kept_idx,
    float *kept_val,
    size_t *kept_cnt,
    double *kept_mass,
    uint32_t *pruned_idx,
    float *pruned_val,
    size_t *pruned_cnt)
{
#if defined(__x86_64__) || defined(_M_X64)
    int lvl = mcl_simd_level();
    if (lvl == MCL_SIMD_AVX512 || lvl == MCL_SIMD_AVX2) {
        mcl_extract_zero_group8_f32_avx2(
            acc8, touched, m, thresh, pct_frac, lane_cap,
            kept_idx, kept_val, kept_cnt, kept_mass,
            pruned_idx, pruned_val, pruned_cnt);
        return;
    }
#endif
    mcl_extract_zero_group8_f32_scalar(
        acc8, touched, m, thresh, pct_frac, lane_cap,
        kept_idx, kept_val, kept_cnt, kept_mass,
        pruned_idx, pruned_val, pruned_cnt);
}

void mcl_extract_zero_group16_f32(
    float *acc16,
    const uint32_t *touched,
    size_t m,
    float thresh,
    double pct_frac,
    size_t lane_cap,
    uint32_t *kept_idx,
    float *kept_val,
    size_t *kept_cnt,
    double *kept_mass,
    uint32_t *pruned_idx,
    float *pruned_val,
    size_t *pruned_cnt)
{
#if defined(__x86_64__) || defined(_M_X64)
    int lvl = mcl_simd_level();
    if (lvl == MCL_SIMD_AVX512) {
        mcl_extract_zero_group16_f32_avx512(
            acc16, touched, m, thresh, pct_frac, lane_cap,
            kept_idx, kept_val, kept_cnt, kept_mass,
            pruned_idx, pruned_val, pruned_cnt);
        return;
    }
#endif
    mcl_extract_zero_group16_f32_scalar(
        acc16, touched, m, thresh, pct_frac, lane_cap,
        kept_idx, kept_val, kept_cnt, kept_mass,
        pruned_idx, pruned_val, pruned_cnt);
}

void mcl_inflate_norm_f32(
    float *vals,
    size_t n,
    float infl,
    double *out_sum_sq,
    float *out_max)
{
#if defined(__x86_64__) || defined(_M_X64)
    int lvl = mcl_simd_level();
    if (lvl == MCL_SIMD_AVX512) {
        mcl_inflate_norm_f32_avx512(vals, n, infl, out_sum_sq, out_max);
        return;
    }
    if (lvl == MCL_SIMD_AVX2) {
        mcl_inflate_norm_f32_avx2(vals, n, infl, out_sum_sq, out_max);
        return;
    }
#endif
    mcl_inflate_norm_f32_scalar(vals, n, infl, out_sum_sq, out_max);
}
