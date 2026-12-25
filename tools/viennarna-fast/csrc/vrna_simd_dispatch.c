#include "vrna_simd.h"
#include <stdlib.h>
#include <string.h>

static int g_backend = -1;

static int detect_backend(void) {
    const char *env = getenv("VIENNARNA_FAST_SIMD");
    if (env != NULL && env[0] != '\0') {
        if (strcmp(env, "scalar") == 0) return 0;
#if defined(__x86_64__) || defined(_M_X64)
        if (strcmp(env, "avx2") == 0) {
            if (__builtin_cpu_supports("avx2")) return 1;
            return 0;
        }
        if (strcmp(env, "avx512") == 0) {
            if (__builtin_cpu_supports("avx512f") &&
                __builtin_cpu_supports("avx512bw") &&
                __builtin_cpu_supports("avx512vl")) {
                return 2;
            }
            if (__builtin_cpu_supports("avx2")) return 1;
            return 0;
        }
#endif
    }
#if defined(__x86_64__) || defined(_M_X64)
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

int vrna_simd_backend(void) {
    int b = __atomic_load_n(&g_backend, __ATOMIC_RELAXED);
    if (b < 0) {
        b = detect_backend();
        __atomic_store_n(&g_backend, b, __ATOMIC_RELAXED);
    }
    return b;
}

void vrna_simd_get_ops(vrna_simd_ops *out) {
    int bkd = vrna_simd_backend();
    out->backend = bkd;
#if defined(__x86_64__) || defined(_M_X64)
    if (bkd == 2) {
        out->min_add_i32 = vrna_min_add_i32_avx512;
        out->min_add4_i32 = vrna_min_add4_i32_avx512;
        out->int_generic_min_i32 = vrna_int_generic_min_i32_avx512;
        out->dot_f64 = vrna_dot_f64_avx512;
        out->dot4_f64 = vrna_dot4_f64_avx512;
        out->int_generic_dot_f64 = vrna_int_generic_dot_f64_avx512;
        return;
    }
    if (bkd == 1) {
        out->min_add_i32 = vrna_min_add_i32_avx2;
        out->min_add4_i32 = vrna_min_add4_i32_avx2;
        out->int_generic_min_i32 = vrna_int_generic_min_i32_avx2;
        out->dot_f64 = vrna_dot_f64_avx2;
        out->dot4_f64 = vrna_dot4_f64_avx2;
        out->int_generic_dot_f64 = vrna_int_generic_dot_f64_avx2;
        return;
    }
#endif
    out->min_add_i32 = vrna_min_add_i32_scalar;
    out->min_add4_i32 = vrna_min_add4_i32_scalar;
    out->int_generic_min_i32 = vrna_int_generic_min_i32_scalar;
    out->dot_f64 = vrna_dot_f64_scalar;
    out->dot4_f64 = vrna_dot4_f64_scalar;
    out->int_generic_dot_f64 = vrna_int_generic_dot_f64_scalar;
}

int32_t vrna_min_add_i32(const int32_t *a, const int32_t *b, int len) {
    int bkd = vrna_simd_backend();
#if defined(__x86_64__) || defined(_M_X64)
    if (bkd == 2) return vrna_min_add_i32_avx512(a, b, len);
    if (bkd == 1) return vrna_min_add_i32_avx2(a, b, len);
#endif
    return vrna_min_add_i32_scalar(a, b, len);
}

void vrna_min_add4_i32(const int32_t *a,
                       const int32_t *b0, const int32_t *b1,
                       const int32_t *b2, const int32_t *b3,
                       int len, int32_t out[4]) {
    int bkd = vrna_simd_backend();
#if defined(__x86_64__) || defined(_M_X64)
    if (bkd == 2) { vrna_min_add4_i32_avx512(a, b0, b1, b2, b3, len, out); return; }
    if (bkd == 1) { vrna_min_add4_i32_avx2(a, b0, b1, b2, b3, len, out); return; }
#endif
    vrna_min_add4_i32_scalar(a, b0, b1, b2, b3, len, out);
}

int32_t vrna_int_generic_min_i32(const int32_t *c_mmi_base,
                                 int stride,
                                 const int32_t *size_ninio_rev,
                                 int i, int j) {
    int bkd = vrna_simd_backend();
#if defined(__x86_64__) || defined(_M_X64)
    if (bkd == 2) return vrna_int_generic_min_i32_avx512(c_mmi_base, stride, size_ninio_rev, i, j);
    if (bkd == 1) return vrna_int_generic_min_i32_avx2(c_mmi_base, stride, size_ninio_rev, i, j);
#endif
    return vrna_int_generic_min_i32_scalar(c_mmi_base, stride, size_ninio_rev, i, j);
}

double vrna_dot_f64(const double *a, const double *b, int len) {
    int bkd = vrna_simd_backend();
#if defined(__x86_64__) || defined(_M_X64)
    if (bkd == 2) return vrna_dot_f64_avx512(a, b, len);
    if (bkd == 1) return vrna_dot_f64_avx2(a, b, len);
#endif
    return vrna_dot_f64_scalar(a, b, len);
}

void vrna_dot4_f64(const double *a,
                   const double *b0, const double *b1,
                   const double *b2, const double *b3,
                   int len, double out[4]) {
    int bkd = vrna_simd_backend();
#if defined(__x86_64__) || defined(_M_X64)
    if (bkd == 2) { vrna_dot4_f64_avx512(a, b0, b1, b2, b3, len, out); return; }
    if (bkd == 1) { vrna_dot4_f64_avx2(a, b0, b1, b2, b3, len, out); return; }
#endif
    vrna_dot4_f64_scalar(a, b0, b1, b2, b3, len, out);
}

double vrna_int_generic_dot_f64(const double *qb_mmi_base,
                                int stride,
                                const double *exp_size_ninio_rev,
                                int i, int j, int max_u) {
    int bkd = vrna_simd_backend();
#if defined(__x86_64__) || defined(_M_X64)
    if (bkd == 2) return vrna_int_generic_dot_f64_avx512(qb_mmi_base, stride, exp_size_ninio_rev, i, j, max_u);
    if (bkd == 1) return vrna_int_generic_dot_f64_avx2(qb_mmi_base, stride, exp_size_ninio_rev, i, j, max_u);
#endif
    return vrna_int_generic_dot_f64_scalar(qb_mmi_base, stride, exp_size_ninio_rev, i, j, max_u);
}
