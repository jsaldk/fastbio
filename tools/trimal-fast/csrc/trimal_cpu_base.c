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
    int cur = __atomic_load_n(&cached, __ATOMIC_ACQUIRE);
    if (cur >= 0) {
        return cur;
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
    __atomic_store_n(&cached, lvl, __ATOMIC_RELEASE);
    return lvl;
}

const char *trimal_simd_name(int level) {
    switch (level) {
        case TRIMAL_SIMD_AVX512: return "avx512";
        case TRIMAL_SIMD_AVX2:   return "avx2";
        default:                 return "scalar";
    }
}

static void trimal_identity_range_scalar(
    const TrimalEncoded *enc,
    size_t row_i,
    size_t j_begin,
    size_t j_end,
    float *ident_out,
    float *weight_out)
{
    if (j_begin >= j_end) {
        return;
    }
    const uint8_t *dense = enc->dense;
    const size_t stride = enc->dense_stride;
    const uint32_t *nz = enc->nz;
    const uint32_t *sp_off = enc->sparse_offsets;
    const uint32_t *sp_ent = enc->sparse_entries;
    const uint64_t *sp_sig = enc->sparse_sigs;

    const uint8_t *a = dense + row_i * stride;
    const uint64_t nz_a = (uint64_t)nz[row_i];
    const int has_sparse = (sp_off != NULL);
    const uint64_t sig_a = has_sparse ? sp_sig[row_i] : 0ULL;
    const uint32_t *ea = has_sparse ? (sp_ent + sp_off[row_i]) : NULL;
    const size_t na = has_sparse ? (size_t)(sp_off[row_i + 1] - sp_off[row_i]) : 0;

    for (size_t j = j_begin; j < j_end; j++) {
        uint64_t hit = 0;
        uint64_t bnz = 0;
        if (stride > 0) {
            const uint8_t *b = dense + j * stride;
            for (size_t c = 0; c < stride; c++) {
                uint8_t ca = a[c];
                uint8_t cb = b[c];
                if (ca != 0 && cb != 0) {
                    bnz++;
                    if (ca == cb) {
                        hit++;
                    }
                }
            }
        }
        if (sig_a != 0 && (sig_a & sp_sig[j]) != 0) {
            const uint32_t *eb = sp_ent + sp_off[j];
            size_t nb = (size_t)(sp_off[j + 1] - sp_off[j]);
            trimal_sparse_merge(ea, na, eb, nb, &hit, &bnz);
        }
        uint64_t dst = nz_a + (uint64_t)nz[j] - bnz;
        float id = (float)hit / (float)dst;
        size_t out_idx = j - j_begin;
        if (ident_out != NULL) ident_out[out_idx] = id;
        if (weight_out != NULL) weight_out[out_idx] = 100.0f - id * 100.0f;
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

void trimal_identity_range(
    const TrimalEncoded *enc,
    size_t row_i,
    size_t j_begin,
    size_t j_end,
    float *ident_out,
    float *weight_out)
{
    int lvl = trimal_simd_level();
#if defined(__x86_64__) || defined(_M_X64)
    if (lvl == TRIMAL_SIMD_AVX512) {
        trimal_identity_range_avx512(enc, row_i, j_begin, j_end, ident_out, weight_out);
        return;
    }
    if (lvl == TRIMAL_SIMD_AVX2) {
        trimal_identity_range_avx2(enc, row_i, j_begin, j_end, ident_out, weight_out);
        return;
    }
#endif
    (void)lvl;
    trimal_identity_range_scalar(enc, row_i, j_begin, j_end, ident_out, weight_out);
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
