#include "clustalw_simd.h"
#include <stdlib.h>
#include <string.h>

#ifdef CW_HAVE_X86_SIMD
#include <cpuid.h>

static uint64_t cw_xgetbv(uint32_t index) {
    uint32_t eax = 0, edx = 0;
    __asm__ __volatile__("xgetbv" : "=a"(eax), "=d"(edx) : "c"(index));
    return ((uint64_t)edx << 32) | eax;
}

static int32_t detect_hw_simd(void) {
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    unsigned int max_leaf = __get_cpuid_max(0, NULL);
    if (max_leaf < 7) {
        return CW_SIMD_SCALAR;
    }
    __cpuid_count(1, 0, eax, ebx, ecx, edx);
    int has_osxsave = (ecx & (1u << 27)) != 0;
    int has_avx = (ecx & (1u << 28)) != 0;
    if (!has_osxsave || !has_avx) {
        return CW_SIMD_SCALAR;
    }
    uint64_t xcr0 = cw_xgetbv(0);
    int avx_os = (xcr0 & 0x6u) == 0x6u;
    if (!avx_os) {
        return CW_SIMD_SCALAR;
    }
    __cpuid_count(7, 0, eax, ebx, ecx, edx);
    int has_avx2 = (ebx & (1u << 5)) != 0;
    int has_avx512f  = (ebx & (1u << 16)) != 0;
    int has_avx512dq = (ebx & (1u << 17)) != 0;
    int has_avx512bw = (ebx & (1u << 30)) != 0;
    int avx512_os = (xcr0 & 0xE6u) == 0xE6u;

    if (has_avx512f && has_avx512dq && has_avx512bw && avx512_os) {
        return CW_SIMD_AVX512;
    }
    if (has_avx2) {
        return CW_SIMD_AVX2;
    }
    return CW_SIMD_SCALAR;
}
#else
static int32_t detect_hw_simd(void) {
    return CW_SIMD_SCALAR;
}
#endif

static int32_t g_cached_level = -1;

int32_t cw_simd_level(void) {
    int32_t lvl = __atomic_load_n(&g_cached_level, __ATOMIC_ACQUIRE);
    if (lvl >= 0) {
        return lvl;
    }
    int32_t hw = detect_hw_simd();
    lvl = hw;
    const char *env = getenv("CLUSTALW_SIMD");
    if (env != NULL && env[0] != '\0') {
        if (strcmp(env, "scalar") == 0) {
            lvl = CW_SIMD_SCALAR;
        } else if (strcmp(env, "avx2") == 0 && hw >= CW_SIMD_AVX2) {
            lvl = CW_SIMD_AVX2;
        } else if (strcmp(env, "avx512") == 0 && hw >= CW_SIMD_AVX512) {
            lvl = CW_SIMD_AVX512;
        }
    }
    __atomic_store_n(&g_cached_level, lvl, __ATOMIC_RELEASE);
    return lvl;
}

int32_t cw_simd_lanes(void) {
    int32_t lvl = cw_simd_level();
    if (lvl == CW_SIMD_AVX512) return 16;
    if (lvl == CW_SIMD_AVX2) return 8;
    return 1;
}

void cw_pw_forward_batch_i16(
    const uint8_t *seq1,
    int32_t n,
    const uint8_t *seq2_packed,
    const int32_t *m_lens,
    int32_t max_m,
    const int16_t *mat_i16,
    const int32_t *gap_open,
    int32_t gap_extend,
    int32_t *hh_buf,
    int32_t *dd_buf,
    int32_t *out_max_score,
    int32_t *out_se1,
    int32_t *out_se2)
{
    int32_t lvl = cw_simd_level();
#ifdef CW_HAVE_X86_SIMD
    if (lvl == CW_SIMD_AVX512) {
        cw_pw_forward_batch_avx512_i16(
            seq1, n, seq2_packed, m_lens, max_m, mat_i16, gap_open, gap_extend,
            hh_buf, dd_buf, out_max_score, out_se1, out_se2);
        return;
    }
    if (lvl == CW_SIMD_AVX2) {
        cw_pw_forward_batch_avx2_i16(
            seq1, n, seq2_packed, m_lens, max_m, mat_i16, gap_open, gap_extend,
            hh_buf, dd_buf, out_max_score, out_se1, out_se2);
        return;
    }
#endif
    (void)lvl;
    cw_pw_forward_batch_scalar_i16(
        seq1, n, seq2_packed, m_lens, max_m, mat_i16, gap_open, gap_extend,
        hh_buf, dd_buf, out_max_score, out_se1, out_se2);
}

void cw_pw_reverse_batch_i16(
    const uint8_t *seq1,
    const int32_t *se1,
    int32_t max_se1,
    const uint8_t *seq2_rev_packed,
    const int32_t *se2,
    int32_t max_se2,
    const int16_t *mat_i16,
    const int32_t *gap_open,
    int32_t gap_extend,
    const int32_t *max_score,
    int32_t *hh_buf,
    int32_t *dd_buf,
    int32_t *out_sb1,
    int32_t *out_sb2)
{
    int32_t lvl = cw_simd_level();
#ifdef CW_HAVE_X86_SIMD
    if (lvl == CW_SIMD_AVX512) {
        cw_pw_reverse_batch_avx512_i16(
            seq1, se1, max_se1, seq2_rev_packed, se2, max_se2, mat_i16,
            gap_open, gap_extend, max_score, hh_buf, dd_buf, out_sb1, out_sb2);
        return;
    }
    if (lvl == CW_SIMD_AVX2) {
        cw_pw_reverse_batch_avx2_i16(
            seq1, se1, max_se1, seq2_rev_packed, se2, max_se2, mat_i16,
            gap_open, gap_extend, max_score, hh_buf, dd_buf, out_sb1, out_sb2);
        return;
    }
#endif
    (void)lvl;
    cw_pw_reverse_batch_scalar_i16(
        seq1, se1, max_se1, seq2_rev_packed, se2, max_se2, mat_i16,
        gap_open, gap_extend, max_score, hh_buf, dd_buf, out_sb1, out_sb2);
}

void cw_pw_diff_mid_batch_i32(
    const uint8_t *seq1_fwd_packed,
    const uint8_t *seq1_rev_packed,
    const uint8_t *seq2_fwd_packed,
    const uint8_t *seq2_rev_packed,
    const int32_t *midi_vec,
    const int32_t *rev_rows_vec,
    const int32_t *n_vec,
    int32_t max_midi,
    int32_t max_rev_rows,
    int32_t max_n,
    const int32_t *tb_vec,
    const int32_t *te_vec,
    const int32_t *go_vec,
    int32_t ge,
    const int32_t *mat_i32,
    int32_t *hh_buf,
    int32_t *dd_buf,
    int32_t *rr_buf,
    int32_t *ss_buf,
    int32_t *out_midj,
    int32_t *out_type)
{
    int32_t lvl = cw_simd_level();
#ifdef CW_HAVE_X86_SIMD
    if (lvl == CW_SIMD_AVX512) {
        cw_pw_diff_mid_batch_avx512_i32(
            seq1_fwd_packed, seq1_rev_packed, seq2_fwd_packed, seq2_rev_packed,
            midi_vec, rev_rows_vec, n_vec, max_midi, max_rev_rows, max_n,
            tb_vec, te_vec, go_vec, ge, mat_i32,
            hh_buf, dd_buf, rr_buf, ss_buf, out_midj, out_type);
        return;
    }
    if (lvl == CW_SIMD_AVX2) {
        cw_pw_diff_mid_batch_avx2_i32(
            seq1_fwd_packed, seq1_rev_packed, seq2_fwd_packed, seq2_rev_packed,
            midi_vec, rev_rows_vec, n_vec, max_midi, max_rev_rows, max_n,
            tb_vec, te_vec, go_vec, ge, mat_i32,
            hh_buf, dd_buf, rr_buf, ss_buf, out_midj, out_type);
        return;
    }
#endif
    (void)lvl;
    cw_pw_diff_mid_batch_scalar_i32(
        seq1_fwd_packed, seq1_rev_packed, seq2_fwd_packed, seq2_rev_packed,
        midi_vec, rev_rows_vec, n_vec, max_midi, max_rev_rows, max_n,
        tb_vec, te_vec, go_vec, ge, mat_i32,
        hh_buf, dd_buf, rr_buf, ss_buf, out_midj, out_type);
}

void cw_prf_score_matrix_i16(
    const int16_t *p1,
    int32_t m,
    const int16_t *p2,
    int32_t n,
    int32_t *out)
{
    int32_t lvl = cw_simd_level();
#ifdef CW_HAVE_X86_SIMD
    if (lvl == CW_SIMD_AVX512) {
        cw_prf_score_matrix_avx512_i16(p1, m, p2, n, out);
        return;
    }
    if (lvl == CW_SIMD_AVX2) {
        cw_prf_score_matrix_avx2_i16(p1, m, p2, n, out);
        return;
    }
#endif
    (void)lvl;
    cw_prf_score_matrix_scalar_i16(p1, m, p2, n, out);
}

void cw_nj_scan_block_f64(
    const double *row,
    const double *rsum,
    int32_t len,
    double fnseqs2,
    double two_sumd,
    double djq,
    double *out_min,
    int32_t *out_idx)
{
    int32_t lvl = cw_simd_level();
#ifdef CW_HAVE_X86_SIMD
    if (lvl == CW_SIMD_AVX512) {
        cw_nj_scan_block_avx512_f64(row, rsum, len, fnseqs2, two_sumd, djq, out_min, out_idx);
        return;
    }
    if (lvl == CW_SIMD_AVX2) {
        cw_nj_scan_block_avx2_f64(row, rsum, len, fnseqs2, two_sumd, djq, out_min, out_idx);
        return;
    }
#endif
    (void)lvl;
    cw_nj_scan_block_scalar_f64(row, rsum, len, fnseqs2, two_sumd, djq, out_min, out_idx);
}
