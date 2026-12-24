#include "simd_kernels.h"
#include <stdlib.h>
#include <string.h>

static int g_isa = -1;

static int detect_isa(void) {
    const char *env = getenv("TBLASTN_FAST_SIMD");
    if (env != NULL && env[0] != '\0') {
        if (strcmp(env, "scalar") == 0) return 0;
        if (strcmp(env, "avx2") == 0) return 1;
        if (strcmp(env, "avx512") == 0) return 2;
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

int tblastn_simd_active_isa(void) {
    int isa = __atomic_load_n(&g_isa, __ATOMIC_RELAXED);
    if (isa < 0) {
        isa = detect_isa();
        __atomic_store_n(&g_isa, isa, __ATOMIC_RELAXED);
    }
    return isa;
}

const char *tblastn_simd_isa_name(void) {
    int isa = tblastn_simd_active_isa();
    if (isa == 2) return "avx512";
    if (isa == 1) return "avx2";
    return "scalar";
}

void tblastn_simd_translate_frame(
    const uint8_t *nt,
    uint32_t       nt_len,
    int8_t         frame,
    const uint8_t *gcode_64,
    uint8_t       *out_aa
) {
#if defined(__x86_64__) || defined(_M_X64)
    int isa = tblastn_simd_active_isa();
    if (isa == 2) {
        tblastn_avx512_translate_frame(nt, nt_len, frame, gcode_64, out_aa);
        return;
    }
    if (isa == 1) {
        tblastn_avx2_translate_frame(nt, nt_len, frame, gcode_64, out_aa);
        return;
    }
#endif
    tblastn_scalar_translate_frame(nt, nt_len, frame, gcode_64, out_aa);
}

void tblastn_simd_convert_a10(
    const uint8_t *src_aa,
    uint32_t       len,
    uint8_t       *dst_a10
) {
#if defined(__x86_64__) || defined(_M_X64)
    int isa = tblastn_simd_active_isa();
    if (isa == 2) {
        tblastn_avx512_convert_a10(src_aa, len, dst_a10);
        return;
    }
    if (isa == 1) {
        tblastn_avx2_convert_a10(src_aa, len, dst_a10);
        return;
    }
#endif
    tblastn_scalar_convert_a10(src_aa, len, dst_a10);
}

uint32_t tblastn_simd_scan_spaced_seed(
    const uint8_t  *subj_concat,
    const uint8_t  *subj_a10,
    uint32_t        pos_begin,
    uint32_t        pos_end,
    const uint8_t   mask[6],
    const uint8_t  *q_concat,
    const uint32_t *q_pos_to_unit,
    const int32_t  *q_unit_cutoffs,
    const uint32_t *seed_bitset,
    const uint32_t *seed_offsets,
    const uint32_t *seed_entries,
    const int8_t   *matrix_26x26,
    int32_t         seed_score_min,
    int32_t         x_drop_ungap,
    SimdRawHit     *out_hits,
    uint32_t        max_hits
) {
#if defined(__x86_64__) || defined(_M_X64)
    int isa = tblastn_simd_active_isa();
    if (isa == 2) {
        return tblastn_avx512_scan_spaced_seed(
            subj_concat, subj_a10, pos_begin, pos_end, mask,
            q_concat, q_pos_to_unit, q_unit_cutoffs,
            seed_bitset, seed_offsets, seed_entries,
            matrix_26x26, seed_score_min, x_drop_ungap, out_hits, max_hits);
    }
    if (isa == 1) {
        return tblastn_avx2_scan_spaced_seed(
            subj_concat, subj_a10, pos_begin, pos_end, mask,
            q_concat, q_pos_to_unit, q_unit_cutoffs,
            seed_bitset, seed_offsets, seed_entries,
            matrix_26x26, seed_score_min, x_drop_ungap, out_hits, max_hits);
    }
#endif
    return tblastn_scalar_scan_spaced_seed(
        subj_concat, subj_a10, pos_begin, pos_end, mask,
        q_concat, q_pos_to_unit, q_unit_cutoffs,
        seed_bitset, seed_offsets, seed_entries,
        matrix_26x26, seed_score_min, x_drop_ungap, out_hits, max_hits);
}

int32_t tblastn_simd_gapped_half_score(
    const uint8_t *q_base,
    int32_t        q_len,
    const uint8_t *s_base,
    int32_t        s_len,
    int32_t        dir,
    const int8_t  *matrix_26x26,
    int32_t        gap_open,
    int32_t        gap_extend,
    int32_t        x_drop_gap,
    int32_t       *scratch_h,
    int32_t       *scratch_e,
    int32_t        scratch_cap
) {
    return tblastn_scalar_gapped_half_score(
        q_base, q_len, s_base, s_len, dir,
        matrix_26x26, gap_open, gap_extend, x_drop_gap,
        scratch_h, scratch_e, scratch_cap);
}
