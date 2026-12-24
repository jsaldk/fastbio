#include "simd_kernels.h"
#include <stdlib.h>
#include <string.h>

static int g_isa = -1;

static int detect_isa(void) {
    const char *env = getenv("PSIBLAST_FAST_SIMD");
    if (env != NULL && env[0] != '\0') {
        if (strcmp(env, "scalar") == 0) return 0;
        if (strcmp(env, "avx2") == 0)   return 1;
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

int psiblast_simd_active_isa(void) {
    int isa = __atomic_load_n(&g_isa, __ATOMIC_RELAXED);
    if (isa < 0) {
        isa = detect_isa();
        __atomic_store_n(&g_isa, isa, __ATOMIC_RELAXED);
    }
    return isa;
}

const char *psiblast_simd_isa_name(void) {
    int isa = psiblast_simd_active_isa();
    if (isa == 2) return "avx512";
    if (isa == 1) return "avx2";
    return "scalar";
}

void psiblast_simd_decode_ncbistdaa(
    const uint8_t *src,
    uint32_t       len,
    uint8_t       *dst
) {
#if defined(__x86_64__) || defined(_M_X64)
    int isa = psiblast_simd_active_isa();
    if (isa == 2) {
        psiblast_avx512_decode_ncbistdaa(src, len, dst);
        return;
    }
    if (isa == 1) {
        psiblast_avx2_decode_ncbistdaa(src, len, dst);
        return;
    }
#endif
    psiblast_scalar_decode_ncbistdaa(src, len, dst);
}

uint32_t psiblast_simd_scan_pssm_chunk(
    const uint8_t  *subj_concat,
    const uint32_t *subj_offsets,
    const uint32_t *subj_lens,
    uint32_t        oid_begin,
    uint32_t        oid_end,
    const int8_t   *pssm_32,
    uint32_t        q_len,
    const uint32_t *pv_250,
    const uint32_t *offsets_8001,
    const uint32_t *entries,
    int32_t         window_size,
    int32_t         x_drop_ungap,
    int32_t         ungapped_cutoff,
    int32_t        *diag_last,
    uint32_t        diag_size,
    SimdRawHit     *out_hits,
    uint32_t        max_hits
) {
#if defined(__x86_64__) || defined(_M_X64)
    int isa = psiblast_simd_active_isa();
    if (isa == 2) {
        return psiblast_avx512_scan_pssm_chunk(
            subj_concat, subj_offsets, subj_lens, oid_begin, oid_end,
            pssm_32, q_len, pv_250, offsets_8001, entries,
            window_size, x_drop_ungap, ungapped_cutoff,
            diag_last, diag_size, out_hits, max_hits);
    }
    if (isa == 1) {
        return psiblast_avx2_scan_pssm_chunk(
            subj_concat, subj_offsets, subj_lens, oid_begin, oid_end,
            pssm_32, q_len, pv_250, offsets_8001, entries,
            window_size, x_drop_ungap, ungapped_cutoff,
            diag_last, diag_size, out_hits, max_hits);
    }
#endif
    return psiblast_scalar_scan_pssm_chunk(
        subj_concat, subj_offsets, subj_lens, oid_begin, oid_end,
        pssm_32, q_len, pv_250, offsets_8001, entries,
        window_size, x_drop_ungap, ungapped_cutoff,
        diag_last, diag_size, out_hits, max_hits);
}

int32_t psiblast_simd_pssm_gapped_half(
    const int8_t  *pssm_32,
    int32_t        q_len,
    int32_t        seed_q,
    const uint8_t *s_seq,
    int32_t        s_len,
    int32_t        seed_s,
    int32_t        dir,
    int32_t        gap_open,
    int32_t        gap_extend,
    int32_t        x_drop_gap,
    int32_t       *scratch_h,
    int32_t       *scratch_e,
    int32_t        scratch_cap
) {
#if defined(__x86_64__) || defined(_M_X64)
    int isa = psiblast_simd_active_isa();
    if (isa == 2) {
        return psiblast_avx512_pssm_gapped_half(
            pssm_32, q_len, seed_q, s_seq, s_len, seed_s,
            dir, gap_open, gap_extend, x_drop_gap,
            scratch_h, scratch_e, scratch_cap);
    }
    if (isa == 1) {
        return psiblast_avx2_pssm_gapped_half(
            pssm_32, q_len, seed_q, s_seq, s_len, seed_s,
            dir, gap_open, gap_extend, x_drop_gap,
            scratch_h, scratch_e, scratch_cap);
    }
#endif
    return psiblast_scalar_pssm_gapped_half(
        pssm_32, q_len, seed_q, s_seq, s_len, seed_s,
        dir, gap_open, gap_extend, x_drop_gap,
        scratch_h, scratch_e, scratch_cap);
}
