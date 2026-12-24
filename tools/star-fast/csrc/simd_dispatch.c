#include "simd_kernels.h"
#include <stdlib.h>
#include <string.h>

static int g_isa = -1;

static int detect_isa(void) {
    int has_avx2 = 0;
    int has_avx512 = 0;
#if defined(__x86_64__) || defined(_M_X64)
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx512f") &&
        __builtin_cpu_supports("avx512bw") &&
        __builtin_cpu_supports("avx512vl")) {
        has_avx512 = 1;
    }
    if (__builtin_cpu_supports("avx2")) {
        has_avx2 = 1;
    }
#endif
    const char *env = getenv("STAR_FAST_SIMD");
    if (env != NULL && env[0] != '\0') {
        if (strcmp(env, "scalar") == 0) return 0;
        if (strcmp(env, "avx2") == 0)   return has_avx2 ? 1 : 0;
        if (strcmp(env, "avx512") == 0) return has_avx512 ? 2 : (has_avx2 ? 1 : 0);
    }
    if (has_avx512) return 2;
    if (has_avx2) return 1;
    return 0;
}

int star_simd_active_isa(void) {
    int isa = __atomic_load_n(&g_isa, __ATOMIC_RELAXED);
    if (isa < 0) {
        isa = detect_isa();
        __atomic_store_n(&g_isa, isa, __ATOMIC_RELAXED);
    }
    return isa;
}

const char *star_simd_isa_name(void) {
    int isa = star_simd_active_isa();
    if (isa == 2) return "avx512";
    if (isa == 1) return "avx2";
    return "scalar";
}

uint32_t star_simd_lcp_len(const uint8_t *a, const uint8_t *b, uint32_t max_len) {
#if defined(__x86_64__) || defined(_M_X64)
    int isa = star_simd_active_isa();
    if (isa == 2) return star_avx512_lcp_len(a, b, max_len);
    if (isa == 1) return star_avx2_lcp_len(a, b, max_len);
#endif
    return star_scalar_lcp_len(a, b, max_len);
}

int32_t star_simd_ungapped_score(
    const uint8_t *q,
    const uint8_t *r,
    uint32_t len,
    uint32_t *out_matches,
    uint32_t *out_mismatches,
    uint32_t *out_n_count
) {
#if defined(__x86_64__) || defined(_M_X64)
    int isa = star_simd_active_isa();
    if (isa == 2) return star_avx512_ungapped_score(q, r, len, out_matches, out_mismatches, out_n_count);
    if (isa == 1) return star_avx2_ungapped_score(q, r, len, out_matches, out_mismatches, out_n_count);
#endif
    return star_scalar_ungapped_score(q, r, len, out_matches, out_mismatches, out_n_count);
}

int32_t star_simd_best_local_ext(
    const uint8_t *q,
    const uint8_t *r,
    uint32_t len,
    int32_t dir,
    uint32_t *out_ext_len,
    uint32_t *out_matches,
    uint32_t *out_mismatches
) {
#if defined(__x86_64__) || defined(_M_X64)
    int isa = star_simd_active_isa();
    if (isa == 2) return star_avx512_best_local_ext(q, r, len, dir, out_ext_len, out_matches, out_mismatches);
    if (isa == 1) return star_avx2_best_local_ext(q, r, len, dir, out_ext_len, out_matches, out_mismatches);
#endif
    return star_scalar_best_local_ext(q, r, len, dir, out_ext_len, out_matches, out_mismatches);
}

void star_simd_revcomp_enc(const uint8_t *src, uint32_t len, uint8_t *dst) {
#if defined(__x86_64__) || defined(_M_X64)
    int isa = star_simd_active_isa();
    if (isa == 2) { star_avx512_revcomp_enc(src, len, dst); return; }
    if (isa == 1) { star_avx2_revcomp_enc(src, len, dst); return; }
#endif
    star_scalar_revcomp_enc(src, len, dst);
}

int32_t star_simd_banded_sw(
    const uint8_t *q,
    uint32_t q_len,
    const uint8_t *r,
    uint32_t r_len,
    int32_t band,
    int32_t del_open,
    int32_t del_base,
    int32_t ins_open,
    int32_t ins_base,
    uint16_t *out_q_end,
    uint16_t *out_r_end
) {
#if defined(__x86_64__) || defined(_M_X64)
    int isa = star_simd_active_isa();
    if (isa == 2) {
        return star_avx512_banded_sw(q, q_len, r, r_len, band, del_open, del_base,
                                     ins_open, ins_base, out_q_end, out_r_end);
    }
    if (isa == 1) {
        return star_avx2_banded_sw(q, q_len, r, r_len, band, del_open, del_base,
                                   ins_open, ins_base, out_q_end, out_r_end);
    }
#endif
    return star_scalar_banded_sw(q, q_len, r, r_len, band, del_open, del_base,
                                 ins_open, ins_base, out_q_end, out_r_end);
}
