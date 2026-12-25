#ifndef MCL_SIMD_H
#define MCL_SIMD_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define MCL_SIMD_SCALAR 0
#define MCL_SIMD_AVX2   1
#define MCL_SIMD_AVX512 2

int mcl_simd_level(void);
const char *mcl_simd_name(int level);

size_t mcl_scatter_init_f32(
    float *acc,
    uint32_t *touched,
    const uint32_t *rows,
    const float *vals,
    size_t len,
    float a);

void mcl_scatter_add_f32(
    float *acc,
    uint32_t *touched,
    size_t *n_touched,
    const uint32_t *rows,
    const float *vals,
    size_t len,
    float a);

/* 8-column grouped SpGEMM scatter-FMA: acc8 is cache-line aligned for speed, length n * 8. */
void mcl_scatter_group8_f32(
    float *acc8,
    uint32_t *touched,
    size_t *n_touched,
    const uint32_t *rows,
    const float *vals,
    size_t len,
    const float *a8);

/* 16-column grouped SpGEMM scatter-FMA: acc16 is cache-line aligned for speed, length n * 16. */
void mcl_scatter_group16_f32(
    float *acc16,
    uint32_t *touched,
    size_t *n_touched,
    const uint32_t *rows,
    const float *vals,
    size_t len,
    const float *a16);

size_t mcl_extract_zero_partition_f32(
    float *acc,
    const uint32_t *touched,
    size_t m,
    float thresh,
    double pct_frac,
    uint32_t *out_idx,
    float *out_val,
    double *out_kept_mass,
    size_t *out_pruned_len);

/* Extract and zero 8-column grouped accumulator into per-lane kept (>= thresh)
 * and pruned (0 < v < thresh) buffers. Each lane buffer has stride `lane_cap`. */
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
    size_t *pruned_cnt);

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
    size_t *pruned_cnt);

void mcl_inflate_norm_f32(
    float *vals,
    size_t n,
    float infl,
    double *out_sum_sq,
    float *out_max);

/* Scalar reference implementations */
size_t mcl_scatter_init_f32_scalar(
    float *acc, uint32_t *touched, const uint32_t *rows, const float *vals,
    size_t len, float a);
void mcl_scatter_add_f32_scalar(
    float *acc, uint32_t *touched, size_t *n_touched,
    const uint32_t *rows, const float *vals, size_t len, float a);
void mcl_scatter_group8_f32_scalar(
    float *acc8, uint32_t *touched, size_t *n_touched,
    const uint32_t *rows, const float *vals, size_t len, const float *a8);
void mcl_scatter_group16_f32_scalar(
    float *acc16, uint32_t *touched, size_t *n_touched,
    const uint32_t *rows, const float *vals, size_t len, const float *a16);
size_t mcl_extract_zero_partition_f32_scalar(
    float *acc, const uint32_t *touched, size_t m, float thresh, double pct_frac,
    uint32_t *out_idx, float *out_val, double *out_kept_mass, size_t *out_pruned_len);
void mcl_extract_zero_group8_f32_scalar(
    float *acc8, const uint32_t *touched, size_t m, float thresh, double pct_frac, size_t lane_cap,
    uint32_t *kept_idx, float *kept_val, size_t *kept_cnt, double *kept_mass,
    uint32_t *pruned_idx, float *pruned_val, size_t *pruned_cnt);
void mcl_extract_zero_group16_f32_scalar(
    float *acc16, const uint32_t *touched, size_t m, float thresh, double pct_frac, size_t lane_cap,
    uint32_t *kept_idx, float *kept_val, size_t *kept_cnt, double *kept_mass,
    uint32_t *pruned_idx, float *pruned_val, size_t *pruned_cnt);
void mcl_inflate_norm_f32_scalar(
    float *vals, size_t n, float infl, double *out_sum_sq, float *out_max);

#if defined(__x86_64__) || defined(_M_X64)
size_t mcl_scatter_init_f32_avx2(
    float *acc, uint32_t *touched, const uint32_t *rows, const float *vals,
    size_t len, float a);
void mcl_scatter_add_f32_avx2(
    float *acc, uint32_t *touched, size_t *n_touched,
    const uint32_t *rows, const float *vals, size_t len, float a);
void mcl_scatter_group8_f32_avx2(
    float *acc8, uint32_t *touched, size_t *n_touched,
    const uint32_t *rows, const float *vals, size_t len, const float *a8);
size_t mcl_extract_zero_partition_f32_avx2(
    float *acc, const uint32_t *touched, size_t m, float thresh, double pct_frac,
    uint32_t *out_idx, float *out_val, double *out_kept_mass, size_t *out_pruned_len);
void mcl_extract_zero_group8_f32_avx2(
    float *acc8, const uint32_t *touched, size_t m, float thresh, double pct_frac, size_t lane_cap,
    uint32_t *kept_idx, float *kept_val, size_t *kept_cnt, double *kept_mass,
    uint32_t *pruned_idx, float *pruned_val, size_t *pruned_cnt);
void mcl_inflate_norm_f32_avx2(
    float *vals, size_t n, float infl, double *out_sum_sq, float *out_max);

size_t mcl_scatter_init_f32_avx512(
    float *acc, uint32_t *touched, const uint32_t *rows, const float *vals,
    size_t len, float a);
void mcl_scatter_add_f32_avx512(
    float *acc, uint32_t *touched, size_t *n_touched,
    const uint32_t *rows, const float *vals, size_t len, float a);
void mcl_scatter_group16_f32_avx512(
    float *acc16, uint32_t *touched, size_t *n_touched,
    const uint32_t *rows, const float *vals, size_t len, const float *a16);
size_t mcl_extract_zero_partition_f32_avx512(
    float *acc, const uint32_t *touched, size_t m, float thresh, double pct_frac,
    uint32_t *out_idx, float *out_val, double *out_kept_mass, size_t *out_pruned_len);
void mcl_extract_zero_group16_f32_avx512(
    float *acc16, const uint32_t *touched, size_t m, float thresh, double pct_frac, size_t lane_cap,
    uint32_t *kept_idx, float *kept_val, size_t *kept_cnt, double *kept_mass,
    uint32_t *pruned_idx, float *pruned_val, size_t *pruned_cnt);
void mcl_inflate_norm_f32_avx512(
    float *vals, size_t n, float infl, double *out_sum_sq, float *out_max);
#endif

#ifdef __cplusplus
}
#endif

#endif
