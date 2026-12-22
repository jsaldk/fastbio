#ifndef AF_SIMD_KERNELS_H
#define AF_SIMD_KERNELS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum {
    AF_SIMD_SCALAR = 0,
    AF_SIMD_AVX2   = 1,
    AF_SIMD_AVX512 = 2
};

#define AF_BASE_A      0
#define AF_BASE_C      1
#define AF_BASE_G      2
#define AF_BASE_T      3
#define AF_BASE_AMBIG  4
#define AF_BASE_NOBASE 5

int af_simd_level(void);
const char *af_simd_name(void);

void af_revcomp(const uint8_t *src, uint8_t *dst, size_t n);

/*
 * Fused SIMD + scalar T-stem finder matching upstream find_tstems() bit-for-bit.
 * Returns count of hits written; returns max_out + 1 on overflow.
 */
size_t af_find_tstems(
    const uint8_t *seq,
    size_t lseq,
    size_t loffset,
    size_t roffset,
    int is_tmrna,
    uint8_t thresh1,
    double thresh2,
    uint32_t *out_pos,
    int32_t *out_stem,
    int32_t *out_loop,
    double *out_energy,
    size_t max_out
);

size_t af_find_astem5(
    const uint8_t *seq,
    size_t start,
    size_t end_incl,
    const uint8_t *astem3,
    int n3,
    uint8_t scan_thresh,
    double energy_thresh,
    uint32_t *out_pos,
    double *out_energy,
    size_t max_out
);

/*
 * Fused SIMD + exact CBEM C-stem finder with early energy pruning (ce >= min_energy).
 * Returns count of hits written; returns max_out + 1 on overflow.
 */
size_t af_find_cstem5_scored(
    const uint8_t *seq,
    size_t start,
    size_t end_excl,
    const uint8_t *cpos,
    size_t sc_c,
    double min_energy,
    uint32_t *out_pos,
    int32_t *out_stem,
    int32_t *out_loop,
    double *out_energy,
    size_t max_out
);

size_t af_find_resume_candidates(
    const uint8_t *seq,
    size_t start,
    size_t end_excl,
    uint8_t thresh,
    uint32_t *out_pos,
    uint8_t *out_c,
    size_t max_out
);

/*
 * Evaluate the 8x5 tmRNA C-stem search window (sb in sa+9..=sa+16, sf in tpos-3..=tpos-7).
 * Returns 1 if max energy >= min_c_energy (writing exact best energy, var, dloop), else 0.
 */
int af_eval_tmrna_cstem(
    const uint8_t *seq,
    size_t sa,
    size_t tpos,
    double min_c_energy,
    double *out_energy,
    int32_t *out_var,
    int32_t *out_dloop
);

/* Per-ISA implementations */
void af_revcomp_scalar(const uint8_t *src, uint8_t *dst, size_t n);
size_t af_find_tstems_scalar(
    const uint8_t *seq, size_t start, size_t sl, size_t ss, int is_tmrna,
    uint8_t thresh1, double thresh2,
    uint32_t *out_pos, int32_t *out_stem, int32_t *out_loop, double *out_energy,
    size_t max_out);
size_t af_find_astem5_scalar(
    const uint8_t *seq, size_t start, size_t end_incl, const uint8_t *astem3,
    int n3, uint8_t scan_thresh, double energy_thresh,
    uint32_t *out_pos, double *out_energy, size_t max_out);
size_t af_find_cstem5_scored_scalar(
    const uint8_t *seq, size_t start, size_t end_excl, const uint8_t *cpos,
    size_t sc_c, double min_energy, uint8_t scan_thresh,
    uint32_t *out_pos, int32_t *out_stem, int32_t *out_loop, double *out_energy,
    size_t max_out);
size_t af_find_resume_candidates_scalar(
    const uint8_t *seq, size_t start, size_t end_excl, uint8_t thresh,
    uint32_t *out_pos, uint8_t *out_c, size_t max_out);
int af_eval_tmrna_cstem_scalar(
    const uint8_t *seq, size_t sa, size_t tpos, double min_c_energy,
    double *out_energy, int32_t *out_var, int32_t *out_dloop);

#ifdef AF_HAVE_X86_SIMD
int af_eval_tmrna_cstem_avx2(
    const uint8_t *seq, size_t sa, size_t tpos, double min_c_energy,
    double *out_energy, int32_t *out_var, int32_t *out_dloop);
void af_revcomp_avx2(const uint8_t *src, uint8_t *dst, size_t n);
size_t af_find_tstems_avx2(
    const uint8_t *seq, size_t start, size_t sl, size_t ss, int is_tmrna,
    uint8_t thresh1, double thresh2,
    uint32_t *out_pos, int32_t *out_stem, int32_t *out_loop, double *out_energy,
    size_t max_out);
size_t af_find_astem5_avx2(
    const uint8_t *seq, size_t start, size_t end_incl, const uint8_t *astem3,
    int n3, uint8_t scan_thresh, double energy_thresh,
    uint32_t *out_pos, double *out_energy, size_t max_out);
size_t af_find_cstem5_scored_avx2(
    const uint8_t *seq, size_t start, size_t end_excl, const uint8_t *cpos,
    size_t sc_c, double min_energy, uint8_t scan_thresh,
    uint32_t *out_pos, int32_t *out_stem, int32_t *out_loop, double *out_energy,
    size_t max_out);
size_t af_find_resume_candidates_avx2(
    const uint8_t *seq, size_t start, size_t end_excl, uint8_t thresh,
    uint32_t *out_pos, uint8_t *out_c, size_t max_out);

void af_revcomp_avx512(const uint8_t *src, uint8_t *dst, size_t n);
size_t af_find_tstems_avx512(
    const uint8_t *seq, size_t start, size_t sl, size_t ss, int is_tmrna,
    uint8_t thresh1, double thresh2,
    uint32_t *out_pos, int32_t *out_stem, int32_t *out_loop, double *out_energy,
    size_t max_out);
size_t af_find_astem5_avx512(
    const uint8_t *seq, size_t start, size_t end_incl, const uint8_t *astem3,
    int n3, uint8_t scan_thresh, double energy_thresh,
    uint32_t *out_pos, double *out_energy, size_t max_out);
size_t af_find_cstem5_scored_avx512(
    const uint8_t *seq, size_t start, size_t end_excl, const uint8_t *cpos,
    size_t sc_c, double min_energy, uint8_t scan_thresh,
    uint32_t *out_pos, int32_t *out_stem, int32_t *out_loop, double *out_energy,
    size_t max_out);
size_t af_find_resume_candidates_avx512(
    const uint8_t *seq, size_t start, size_t end_excl, uint8_t thresh,
    uint32_t *out_pos, uint8_t *out_c, size_t max_out);
#endif

#ifdef __cplusplus
}
#endif

#endif /* AF_SIMD_KERNELS_H */
