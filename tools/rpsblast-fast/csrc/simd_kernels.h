#ifndef RPSBLAST_FAST_SIMD_KERNELS_H
#define RPSBLAST_FAST_SIMD_KERNELS_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define RPS_SIMD_AUTO   0
#define RPS_SIMD_SCALAR 1
#define RPS_SIMD_AVX2   2
#define RPS_SIMD_AVX512 3

#define RPS_AA_SIZE 28
#define RPS_NEG_INF (-1000000000)

typedef struct {
    int32_t score;
    int32_t q_start;
    int32_t q_end;
    int32_t s_start;
    int32_t s_end;
} RpsUngapResult;

typedef struct {
    int32_t score;
    int32_t best_q;
    int32_t best_s;
} RpsGapResult;

int32_t rps_simd_detect(void);
void    rps_simd_set_mode(int32_t mode);
int32_t rps_simd_get_mode(void);
const char *rps_simd_mode_name(int32_t mode);

/* Batch ungapped PSSM X-drop extension over n seeds (q_pos[k], db_pos[k]).
 * Each seed is extended left from (q_pos[k], db_pos[k]) down to (0, prof_start[k])
 * and right from (q_pos[k]+1, db_pos[k]+1) up to (qlen-1, prof_end[k]-1).
 * Outputs inclusive coordinates [q_start..=q_end], [s_start..=s_end] (db_pos coords).
 */
void rps_ungapped_xdrop_batch(
    const uint8_t *qseq,
    int32_t qlen,
    const int32_t *pssm,
    const int32_t *q_pos,
    const int32_t *db_pos,
    const int32_t *prof_start,
    const int32_t *prof_end,
    int32_t n,
    int32_t xdrop,
    RpsUngapResult *out
);

/* Affine-gap PSSM X-drop DP in one direction (forward if dir >= 0, backward if dir < 0)
 * anchored at (q_start, s_start) EXCLUDING the anchor cell itself (score starts at 0 at anchor).
 * Gap penalty for length k >= 1 is (gap_open + gap_extend * k).
 * Caller supplies scratch arrays prev_h, curr_h, prev_e, curr_e of length >= slen + 2.
 */
RpsGapResult rps_gapped_pssm_xdrop(
    const uint8_t *qseq,
    int32_t qlen,
    const int32_t *prof_pssm,
    int32_t slen,
    int32_t q_start,
    int32_t s_start,
    int32_t dir,
    int32_t gap_open,
    int32_t gap_extend,
    int32_t xdrop,
    int32_t *prev_h,
    int32_t *curr_h,
    int32_t *prev_e,
    int32_t *curr_e
);

/* Direct backend entrypoints */
void rps_ungapped_xdrop_batch_scalar(
    const uint8_t *qseq, int32_t qlen, const int32_t *pssm,
    const int32_t *q_pos, const int32_t *db_pos,
    const int32_t *prof_start, const int32_t *prof_end,
    int32_t n, int32_t xdrop, RpsUngapResult *out);

RpsGapResult rps_gapped_pssm_xdrop_scalar(
    const uint8_t *qseq, int32_t qlen, const int32_t *prof_pssm, int32_t slen,
    int32_t q_start, int32_t s_start, int32_t dir,
    int32_t gap_open, int32_t gap_extend, int32_t xdrop,
    int32_t *prev_h, int32_t *curr_h, int32_t *prev_e, int32_t *curr_e);

#if defined(__x86_64__)
void rps_ungapped_xdrop_batch_avx2(
    const uint8_t *qseq, int32_t qlen, const int32_t *pssm,
    const int32_t *q_pos, const int32_t *db_pos,
    const int32_t *prof_start, const int32_t *prof_end,
    int32_t n, int32_t xdrop, RpsUngapResult *out);

RpsGapResult rps_gapped_pssm_xdrop_avx2(
    const uint8_t *qseq, int32_t qlen, const int32_t *prof_pssm, int32_t slen,
    int32_t q_start, int32_t s_start, int32_t dir,
    int32_t gap_open, int32_t gap_extend, int32_t xdrop,
    int32_t *prev_h, int32_t *curr_h, int32_t *prev_e, int32_t *curr_e);

void rps_ungapped_xdrop_batch_avx512(
    const uint8_t *qseq, int32_t qlen, const int32_t *pssm,
    const int32_t *q_pos, const int32_t *db_pos,
    const int32_t *prof_start, const int32_t *prof_end,
    int32_t n, int32_t xdrop, RpsUngapResult *out);

RpsGapResult rps_gapped_pssm_xdrop_avx512(
    const uint8_t *qseq, int32_t qlen, const int32_t *prof_pssm, int32_t slen,
    int32_t q_start, int32_t s_start, int32_t dir,
    int32_t gap_open, int32_t gap_extend, int32_t xdrop,
    int32_t *prev_h, int32_t *curr_h, int32_t *prev_e, int32_t *curr_e);
#endif

#ifdef __cplusplus
}
#endif

#endif /* RPSBLAST_FAST_SIMD_KERNELS_H */
