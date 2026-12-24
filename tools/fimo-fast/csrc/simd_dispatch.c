#include "simd_kernels.h"
#include <stdlib.h>
#include <string.h>

static int g_isa = -1;

static int detect_isa(void) {
    const char *env = getenv("FIMO_FAST_SIMD");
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

int fimo_simd_active_isa(void) {
    int isa = __atomic_load_n(&g_isa, __ATOMIC_RELAXED);
    if (isa < 0) {
        isa = detect_isa();
        __atomic_store_n(&g_isa, isa, __ATOMIC_RELAXED);
    }
    return isa;
}

const char *fimo_simd_isa_name(void) {
    int isa = fimo_simd_active_isa();
    if (isa == 2) return "avx512";
    if (isa == 1) return "avx2";
    return "scalar";
}

uint32_t fimo_simd_scan_dna_motif(
    const uint8_t  *seq,
    uint32_t        pos_begin,
    uint32_t        pos_end,
    uint32_t        seq_idx,
    uint16_t        motif_idx,
    uint32_t        width,
    int             scan_rc,
    int             allow_ambig,
    int             track_best,
    int             sep_strands,
    const uint8_t  *u8_fwd,
    const uint8_t  *u8_rev,
    uint8_t         u8_thresh,
    uint32_t        u8_div,
    const int16_t  *q_fwd,
    const int16_t  *q_rev,
    int32_t         min_score,
    int32_t        *out_best_fwd,
    int32_t        *out_best_rev,
    FimoRawHit     *out_hits,
    uint32_t        max_hits,
    uint32_t       *overflow
) {
#if defined(__x86_64__) || defined(_M_X64)
    if (width > 0 && width <= 250 && u8_div > 0 && u8_fwd != NULL) {
        int isa = fimo_simd_active_isa();
        if (isa == 2) {
            return fimo_avx512_scan_dna_motif(
                seq, pos_begin, pos_end, seq_idx, motif_idx, width,
                scan_rc, allow_ambig, track_best, sep_strands,
                u8_fwd, u8_rev, u8_thresh, u8_div,
                q_fwd, q_rev, min_score, out_best_fwd, out_best_rev,
                out_hits, max_hits, overflow);
        }
        if (isa == 1) {
            return fimo_avx2_scan_dna_motif(
                seq, pos_begin, pos_end, seq_idx, motif_idx, width,
                scan_rc, allow_ambig, track_best, sep_strands,
                u8_fwd, u8_rev, u8_thresh, u8_div,
                q_fwd, q_rev, min_score, out_best_fwd, out_best_rev,
                out_hits, max_hits, overflow);
        }
    }
#else
    (void)u8_fwd; (void)u8_rev; (void)u8_thresh; (void)u8_div;
#endif
    return fimo_scalar_scan_dna_motif(
        seq, pos_begin, pos_end, seq_idx, motif_idx, width,
        scan_rc, allow_ambig, track_best, sep_strands,
        q_fwd, q_rev, min_score, out_best_fwd, out_best_rev,
        out_hits, max_hits, overflow);
}

uint32_t fimo_simd_scan_prot_motif(
    const uint8_t  *seq_raw,
    const uint8_t  *seq_lo,
    const uint8_t  *seq_hi,
    uint32_t        pos_begin,
    uint32_t        pos_end,
    uint32_t        seq_idx,
    uint16_t        motif_idx,
    uint32_t        width,
    int             allow_ambig,
    int             track_best,
    const uint8_t  *u8_lo,
    const uint8_t  *u8_hi,
    uint8_t         u8_thresh,
    uint32_t        u8_div,
    const int16_t  *q_exact,
    int32_t         min_score,
    int32_t        *out_best,
    FimoRawHit     *out_hits,
    uint32_t        max_hits,
    uint32_t       *overflow
) {
#if defined(__x86_64__) || defined(_M_X64)
    if (width > 0 && width <= 250 && u8_div > 0 && u8_lo != NULL && u8_hi != NULL) {
        int isa = fimo_simd_active_isa();
        if (isa == 2) {
            return fimo_avx512_scan_prot_motif(
                seq_raw, seq_lo, seq_hi, pos_begin, pos_end, seq_idx, motif_idx, width,
                allow_ambig, track_best, u8_lo, u8_hi, u8_thresh, u8_div,
                q_exact, min_score, out_best, out_hits, max_hits, overflow);
        }
        if (isa == 1) {
            return fimo_avx2_scan_prot_motif(
                seq_raw, seq_lo, seq_hi, pos_begin, pos_end, seq_idx, motif_idx, width,
                allow_ambig, track_best, u8_lo, u8_hi, u8_thresh, u8_div,
                q_exact, min_score, out_best, out_hits, max_hits, overflow);
        }
    }
#else
    (void)seq_lo; (void)seq_hi; (void)u8_lo; (void)u8_hi; (void)u8_thresh; (void)u8_div;
#endif
    return fimo_scalar_scan_prot_motif(
        seq_raw, pos_begin, pos_end, seq_idx, motif_idx, width,
        allow_ambig, track_best, q_exact, min_score, out_best,
        out_hits, max_hits, overflow);
}
