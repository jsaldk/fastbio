#include "simd_kernels.h"
#include <stdlib.h>
#include <string.h>

static int32_t g_mode = DELTA_SIMD_AUTO;
static int32_t g_detected = -1;

int32_t delta_simd_detect(void) {
    int32_t d = __atomic_load_n(&g_detected, __ATOMIC_RELAXED);
    if (d > 0) return d;

    int32_t res = DELTA_SIMD_SCALAR;
    const char *env = getenv("DELTABLAST_FAST_SIMD");
    if (env != NULL && env[0] != '\0') {
        if (strcmp(env, "scalar") == 0) {
            res = DELTA_SIMD_SCALAR;
            __atomic_store_n(&g_detected, res, __ATOMIC_RELAXED);
            return res;
        }
        if (strcmp(env, "avx2") == 0) {
            res = DELTA_SIMD_AVX2;
            __atomic_store_n(&g_detected, res, __ATOMIC_RELAXED);
            return res;
        }
        if (strcmp(env, "avx512") == 0) {
            res = DELTA_SIMD_AVX512;
            __atomic_store_n(&g_detected, res, __ATOMIC_RELAXED);
            return res;
        }
    }
#if defined(__x86_64__) || defined(_M_X64)
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx512f") &&
        __builtin_cpu_supports("avx512bw") &&
        __builtin_cpu_supports("avx512vl")) {
        res = DELTA_SIMD_AVX512;
    } else if (__builtin_cpu_supports("avx2")) {
        res = DELTA_SIMD_AVX2;
    }
#endif
    __atomic_store_n(&g_detected, res, __ATOMIC_RELAXED);
    return res;
}

void delta_simd_set_mode(int32_t mode) {
    if (mode == DELTA_SIMD_SCALAR || mode == DELTA_SIMD_AVX2 ||
        mode == DELTA_SIMD_AVX512 || mode == DELTA_SIMD_AUTO) {
        __atomic_store_n(&g_mode, mode, __ATOMIC_RELAXED);
    }
}

int32_t delta_simd_get_mode(void) {
    int32_t m = __atomic_load_n(&g_mode, __ATOMIC_RELAXED);
    if (m == DELTA_SIMD_AUTO) {
        return delta_simd_detect();
    }
    return m;
}

const char *delta_simd_isa_name(void) {
    int32_t m = delta_simd_get_mode();
    if (m == DELTA_SIMD_AVX512) return "avx512";
    if (m == DELTA_SIMD_AVX2)   return "avx2";
    return "scalar";
}

void delta_rps_ungapped_xdrop_batch(
    const uint8_t *qseq, int32_t qlen, const int32_t *pssm,
    const int32_t *q_pos, const int32_t *db_pos,
    const int32_t *prof_start, const int32_t *prof_end,
    int32_t n, int32_t xdrop, DeltaRpsUngapResult *out
) {
#if defined(__x86_64__)
    int32_t m = delta_simd_get_mode();
    if (m == DELTA_SIMD_AVX512) {
        delta_rps_ungapped_xdrop_batch_avx512(
            qseq, qlen, pssm, q_pos, db_pos, prof_start, prof_end, n, xdrop, out);
        return;
    }
    if (m == DELTA_SIMD_AVX2) {
        delta_rps_ungapped_xdrop_batch_avx2(
            qseq, qlen, pssm, q_pos, db_pos, prof_start, prof_end, n, xdrop, out);
        return;
    }
#endif
    delta_rps_ungapped_xdrop_batch_scalar(
        qseq, qlen, pssm, q_pos, db_pos, prof_start, prof_end, n, xdrop, out);
}

DeltaRpsGapResult delta_rps_gapped_pssm_xdrop(
    const uint8_t *qseq, int32_t qlen, const int32_t *prof_pssm, int32_t slen,
    int32_t q_start, int32_t s_start, int32_t dir,
    int32_t gap_open, int32_t gap_extend, int32_t xdrop,
    int32_t *prev_h, int32_t *curr_h, int32_t *prev_e, int32_t *curr_e
) {
#if defined(__x86_64__)
    int32_t m = delta_simd_get_mode();
    if (m == DELTA_SIMD_AVX512) {
        return delta_rps_gapped_pssm_xdrop_avx512(
            qseq, qlen, prof_pssm, slen, q_start, s_start, dir,
            gap_open, gap_extend, xdrop, prev_h, curr_h, prev_e, curr_e);
    }
    if (m == DELTA_SIMD_AVX2) {
        return delta_rps_gapped_pssm_xdrop_avx2(
            qseq, qlen, prof_pssm, slen, q_start, s_start, dir,
            gap_open, gap_extend, xdrop, prev_h, curr_h, prev_e, curr_e);
    }
#endif
    return delta_rps_gapped_pssm_xdrop_scalar(
        qseq, qlen, prof_pssm, slen, q_start, s_start, dir,
        gap_open, gap_extend, xdrop, prev_h, curr_h, prev_e, curr_e);
}

void delta_simd_decode_ncbistdaa(const uint8_t *src, uint32_t len, uint8_t *dst) {
#if defined(__x86_64__)
    int32_t m = delta_simd_get_mode();
    if (m == DELTA_SIMD_AVX512) {
        delta_avx512_decode_ncbistdaa(src, len, dst);
        return;
    }
    if (m == DELTA_SIMD_AVX2) {
        delta_avx2_decode_ncbistdaa(src, len, dst);
        return;
    }
#endif
    delta_scalar_decode_ncbistdaa(src, len, dst);
}

uint32_t delta_simd_scan_pssm_chunk(
    const uint8_t *subj_concat, const uint32_t *subj_offsets, const uint32_t *subj_lens,
    uint32_t oid_begin, uint32_t oid_end, const int8_t *pssm_32, uint32_t q_len,
    const uint32_t *pv_250, const uint32_t *offsets_8001, const uint32_t *entries,
    int32_t window_size, int32_t x_drop_ungap, int32_t ungapped_cutoff,
    int32_t *diag_last, uint32_t diag_size, DeltaRawHit *out_hits, uint32_t max_hits
) {
#if defined(__x86_64__)
    int32_t m = delta_simd_get_mode();
    if (m == DELTA_SIMD_AVX512) {
        return delta_avx512_scan_pssm_chunk(
            subj_concat, subj_offsets, subj_lens, oid_begin, oid_end,
            pssm_32, q_len, pv_250, offsets_8001, entries,
            window_size, x_drop_ungap, ungapped_cutoff,
            diag_last, diag_size, out_hits, max_hits);
    }
    if (m == DELTA_SIMD_AVX2) {
        return delta_avx2_scan_pssm_chunk(
            subj_concat, subj_offsets, subj_lens, oid_begin, oid_end,
            pssm_32, q_len, pv_250, offsets_8001, entries,
            window_size, x_drop_ungap, ungapped_cutoff,
            diag_last, diag_size, out_hits, max_hits);
    }
#endif
    return delta_scalar_scan_pssm_chunk(
        subj_concat, subj_offsets, subj_lens, oid_begin, oid_end,
        pssm_32, q_len, pv_250, offsets_8001, entries,
        window_size, x_drop_ungap, ungapped_cutoff,
        diag_last, diag_size, out_hits, max_hits);
}

int32_t delta_simd_pssm_gapped_half(
    const int8_t *pssm_32, int32_t q_len, int32_t seed_q,
    const uint8_t *s_seq, int32_t s_len, int32_t seed_s,
    int32_t dir, int32_t gap_open, int32_t gap_extend, int32_t x_drop_gap,
    int32_t *scratch_h, int32_t *scratch_e, int32_t scratch_cap
) {
#if defined(__x86_64__)
    int32_t m = delta_simd_get_mode();
    if (m == DELTA_SIMD_AVX512) {
        return delta_avx512_pssm_gapped_half(
            pssm_32, q_len, seed_q, s_seq, s_len, seed_s,
            dir, gap_open, gap_extend, x_drop_gap,
            scratch_h, scratch_e, scratch_cap);
    }
    if (m == DELTA_SIMD_AVX2) {
        return delta_avx2_pssm_gapped_half(
            pssm_32, q_len, seed_q, s_seq, s_len, seed_s,
            dir, gap_open, gap_extend, x_drop_gap,
            scratch_h, scratch_e, scratch_cap);
    }
#endif
    return delta_scalar_pssm_gapped_half(
        pssm_32, q_len, seed_q, s_seq, s_len, seed_s,
        dir, gap_open, gap_extend, x_drop_gap,
        scratch_h, scratch_e, scratch_cap);
}
