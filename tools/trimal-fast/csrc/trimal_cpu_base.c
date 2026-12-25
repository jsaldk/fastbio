#include "trimal_kernels.h"

#include <stdlib.h>
#include <string.h>

#if defined(__x86_64__) || defined(_M_X64)
static int detect_hw_simd(void) {
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx512f") &&
        __builtin_cpu_supports("avx512bw") &&
        __builtin_cpu_supports("avx512dq") &&
        __builtin_cpu_supports("avx512vl")) {
        return TRIMAL_SIMD_AVX512;
    }
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) {
        return TRIMAL_SIMD_AVX2;
    }
    return TRIMAL_SIMD_SCALAR;
}
#else
static int detect_hw_simd(void) {
    return TRIMAL_SIMD_SCALAR;
}
#endif

int trimal_simd_level(void) {
    static int cached = -1;
    if (cached >= 0) {
        return cached;
    }
    int hw = detect_hw_simd();
    const char *env = getenv("TRIMAL_FAST_SIMD");
    int lvl = hw;
    if (env != NULL && env[0] != '\0') {
        if (strcmp(env, "scalar") == 0) {
            lvl = TRIMAL_SIMD_SCALAR;
        } else if (strcmp(env, "avx2") == 0 && hw >= TRIMAL_SIMD_AVX2) {
            lvl = TRIMAL_SIMD_AVX2;
        } else if (strcmp(env, "avx512") == 0 && hw >= TRIMAL_SIMD_AVX512) {
            lvl = TRIMAL_SIMD_AVX512;
        }
    }
    cached = lvl;
    return lvl;
}

const char *trimal_simd_name(int level) {
    switch (level) {
        case TRIMAL_SIMD_AVX512: return "avx512";
        case TRIMAL_SIMD_AVX2:   return "avx2";
        default:                 return "scalar";
    }
}

static void trimal_identity_row_scalar(
    const uint8_t *enc,
    size_t n_seqs,
    size_t stride,
    size_t row_i,
    float *ident_out,
    float *weight_out)
{
    const uint8_t *a = enc + row_i * stride;
    for (size_t j = row_i + 1; j < n_seqs; j++) {
        const uint8_t *b = enc + j * stride;
        uint64_t hit = 0;
        uint64_t both_zero = 0;
        for (size_t c = 0; c < stride; c++) {
            uint8_t ca = a[c];
            uint8_t cb = b[c];
            uint8_t orv = (uint8_t)(ca | cb);
            if (orv == 0) {
                both_zero++;
            } else if (ca == cb) {
                hit++;
            }
        }
        uint64_t dst = (uint64_t)stride - both_zero;
        float id = (float)hit / (float)dst;
        if (ident_out != NULL) ident_out[j] = id;
        weight_out[j] = 100.0f - id * 100.0f;
    }
}

static void trimal_accum_rows_f64_scalar(
    const float *w_mat,
    size_t n_seqs,
    const uint32_t *row_ids,
    size_t n_rows,
    double *acc_out)
{
    for (size_t r = 0; r < n_rows; r++) {
        const float *row = w_mat + (size_t)row_ids[r] * n_seqs;
        for (size_t k = 0; k < n_seqs; k++) {
            acc_out[k] += (double)row[k];
        }
    }
}

static void trimal_accum_rows_f32_scalar(
    const float *w_mat,
    size_t row_stride,
    size_t col_len,
    const uint32_t *row_ids,
    size_t n_rows,
    float *acc_out,
    int overwrite)
{
    if (n_rows == 0) {
        if (overwrite) {
            memset(acc_out, 0, col_len * sizeof(float));
        }
        return;
    }
    size_t r = 0;
    if (overwrite) {
        const float *row0 = w_mat + (size_t)row_ids[0] * row_stride;
        memcpy(acc_out, row0, col_len * sizeof(float));
        r = 1;
    }
    for (; r < n_rows; r++) {
        const float *row = w_mat + (size_t)row_ids[r] * row_stride;
        for (size_t k = 0; k < col_len; k++) {
            acc_out[k] += row[k];
        }
    }
}

void trimal_identity_row(
    const uint8_t *enc,
    size_t n_seqs,
    size_t stride,
    size_t row_i,
    float *ident_out,
    float *weight_out)
{
    int lvl = trimal_simd_level();
#if defined(__x86_64__) || defined(_M_X64)
    if (lvl == TRIMAL_SIMD_AVX512) {
        trimal_identity_row_avx512(enc, n_seqs, stride, row_i, ident_out, weight_out);
        return;
    }
    if (lvl == TRIMAL_SIMD_AVX2) {
        trimal_identity_row_avx2(enc, n_seqs, stride, row_i, ident_out, weight_out);
        return;
    }
#endif
    (void)lvl;
    trimal_identity_row_scalar(enc, n_seqs, stride, row_i, ident_out, weight_out);
}

void trimal_accum_rows_f64(
    const float *w_mat,
    size_t n_seqs,
    const uint32_t *row_ids,
    size_t n_rows,
    double *acc_out)
{
    int lvl = trimal_simd_level();
#if defined(__x86_64__) || defined(_M_X64)
    if (lvl == TRIMAL_SIMD_AVX512) {
        trimal_accum_rows_f64_avx512(w_mat, n_seqs, row_ids, n_rows, acc_out);
        return;
    }
    if (lvl == TRIMAL_SIMD_AVX2) {
        trimal_accum_rows_f64_avx2(w_mat, n_seqs, row_ids, n_rows, acc_out);
        return;
    }
#endif
    (void)lvl;
    trimal_accum_rows_f64_scalar(w_mat, n_seqs, row_ids, n_rows, acc_out);
}

void trimal_accum_rows_f32(
    const float *w_mat,
    size_t row_stride,
    size_t col_len,
    const uint32_t *row_ids,
    size_t n_rows,
    float *acc_out,
    int overwrite)
{
    int lvl = trimal_simd_level();
#if defined(__x86_64__) || defined(_M_X64)
    if (lvl == TRIMAL_SIMD_AVX512) {
        trimal_accum_rows_f32_avx512(w_mat, row_stride, col_len, row_ids, n_rows, acc_out, overwrite);
        return;
    }
    if (lvl == TRIMAL_SIMD_AVX2) {
        trimal_accum_rows_f32_avx2(w_mat, row_stride, col_len, row_ids, n_rows, acc_out, overwrite);
        return;
    }
#endif
    (void)lvl;
    trimal_accum_rows_f32_scalar(w_mat, row_stride, col_len, row_ids, n_rows, acc_out, overwrite);
}
