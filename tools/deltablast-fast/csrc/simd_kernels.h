#ifndef DELTABLAST_FAST_SIMD_KERNELS_H
#define DELTABLAST_FAST_SIMD_KERNELS_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define DELTA_SIMD_AUTO   0
#define DELTA_SIMD_SCALAR 1
#define DELTA_SIMD_AVX2   2
#define DELTA_SIMD_AVX512 3

/* Stage-1 RPS constants (NCBIstdaa 0..27) */
#define DELTA_RPS_AA_SIZE 28
#define DELTA_NEG_INF     (-1000000000)

/* Stage-2 PSI/PSSM constants (compact 0..25) */
#define DELTA_ALPHA_SIZE  26
#define DELTA_PSSM_STRIDE 32
#define DELTA_SENTINEL    25

typedef struct {
    int32_t score;
    int32_t q_start;
    int32_t q_end;
    int32_t s_start;
    int32_t s_end;
} DeltaRpsUngapResult;

typedef struct {
    int32_t score;
    int32_t best_q;
    int32_t best_s;
} DeltaRpsGapResult;

typedef struct {
    uint32_t subj_oid;
    uint32_t q_start;
    uint32_t q_end;
    uint32_t s_start;
    uint32_t s_end;
    uint32_t seed_q;
    uint32_t seed_s;
    int32_t  score;
} DeltaRawHit;

typedef struct {
    uint32_t q_idx;
    uint32_t subj_oid;
    uint32_t q_start;
    uint32_t q_end;
    uint32_t s_start;
    uint32_t s_end;
    uint32_t seed_q;
    uint32_t seed_s;
    int32_t  score;
    uint32_t _pad;
} DeltaGroupHit;

/* Runtime CPUID + explicit mode override: 1 = scalar, 2 = avx2, 3 = avx512 */
int32_t     delta_simd_detect(void);
void        delta_simd_set_mode(int32_t mode);
int32_t     delta_simd_get_mode(void);
const char *delta_simd_isa_name(void);

/* ===== Stage-1 RPS-BLAST SIMD Kernels ===== */
void delta_rps_ungapped_xdrop_batch(
    const uint8_t *qseq,
    int32_t qlen,
    const int32_t *pssm,
    const int32_t *q_pos,
    const int32_t *db_pos,
    const int32_t *prof_start,
    const int32_t *prof_end,
    int32_t n,
    int32_t xdrop,
    DeltaRpsUngapResult *out
);

DeltaRpsGapResult delta_rps_gapped_pssm_xdrop(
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

/* ===== Stage-2 PSSM-to-Protein DB SIMD Kernels ===== */
void delta_simd_decode_ncbistdaa(
    const uint8_t *src,
    uint32_t       len,
    uint8_t       *dst
);

uint32_t delta_simd_scan_pssm_chunk(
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
    DeltaRawHit    *out_hits,
    uint32_t        max_hits
);

uint32_t delta_simd_scan_pssm_group_chunk(
    const uint8_t       *subj_concat,
    const uint32_t      *subj_offsets,
    const uint32_t      *subj_lens,
    uint32_t             oid_begin,
    uint32_t             oid_end,
    uint32_t             num_members,
    const int8_t *const *pssm_ptrs,
    const uint32_t      *q_lens,
    const int32_t       *ungapped_cutoffs,
    const uint32_t      *diag_offsets,
    const uint32_t      *diag_masks,
    const uint32_t      *pv_250,
    const uint32_t      *offsets_8001,
    const uint32_t      *packed_entries,
    int32_t              window_size,
    int32_t              x_drop_ungap,
    int32_t             *diag_pool,
    uint32_t             diag_pool_len,
    DeltaGroupHit       *out_hits,
    uint32_t             max_hits
);

uint32_t delta_fast_scan_pssm_chunk(
    const uint8_t  *subj_concat,
    const uint32_t *subj_offsets,
    const uint32_t *subj_lens,
    uint32_t        oid_begin,
    uint32_t        oid_end,
    const int8_t   *pssm_32,
    uint32_t        q_len,
    const uint32_t *cell_8000,
    const uint16_t *overflow_u16,
    int32_t         window_size,
    int32_t         x_drop_ungap,
    int32_t         ungapped_cutoff,
    uint16_t       *diag16,
    uint32_t        diag_size,
    DeltaRawHit    *out_hits,
    uint32_t        max_hits
);

uint32_t delta_fast_scan_pssm_group_chunk(
    const uint8_t       *subj_concat,
    const uint32_t      *subj_offsets,
    const uint32_t      *subj_lens,
    uint32_t             oid_begin,
    uint32_t             oid_end,
    uint32_t             num_members,
    const int8_t *const *pssm_ptrs,
    const uint32_t      *q_lens,
    const int32_t       *ungapped_cutoffs,
    const uint32_t      *diag_offsets,
    const uint32_t      *diag_masks,
    const uint32_t      *cell_8000,
    const uint16_t      *overflow_u16,
    int32_t              window_size,
    int32_t              x_drop_ungap,
    uint16_t            *diag_pool_u16,
    uint32_t             diag_pool_len,
    DeltaGroupHit       *out_hits,
    uint32_t             max_hits
);

int32_t delta_c_pssm_half_traceback(
    const int8_t  *pssm_32,
    int32_t        q_len,
    int32_t        seed_q,
    const uint8_t *s_seq,
    int32_t        s_len,
    int32_t        seed_s,
    int32_t        dir,
    int32_t        gap_open,
    int32_t        gap_extend,
    int32_t        x_drop_final,
    uint8_t       *out_ops,
    int32_t        out_ops_cap,
    int32_t       *out_ops_len,
    int32_t       *out_best_i,
    int32_t       *out_best_j
);

int32_t delta_simd_pssm_gapped_half(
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
);

/* Direct ISA backends */
void delta_rps_ungapped_xdrop_batch_scalar(
    const uint8_t *qseq, int32_t qlen, const int32_t *pssm,
    const int32_t *q_pos, const int32_t *db_pos,
    const int32_t *prof_start, const int32_t *prof_end,
    int32_t n, int32_t xdrop, DeltaRpsUngapResult *out);
DeltaRpsGapResult delta_rps_gapped_pssm_xdrop_scalar(
    const uint8_t *qseq, int32_t qlen, const int32_t *prof_pssm, int32_t slen,
    int32_t q_start, int32_t s_start, int32_t dir,
    int32_t gap_open, int32_t gap_extend, int32_t xdrop,
    int32_t *prev_h, int32_t *curr_h, int32_t *prev_e, int32_t *curr_e);

void delta_scalar_decode_ncbistdaa(const uint8_t *src, uint32_t len, uint8_t *dst);
uint32_t delta_scalar_scan_pssm_chunk(
    const uint8_t *subj_concat, const uint32_t *subj_offsets, const uint32_t *subj_lens,
    uint32_t oid_begin, uint32_t oid_end, const int8_t *pssm_32, uint32_t q_len,
    const uint32_t *pv_250, const uint32_t *offsets_8001, const uint32_t *entries,
    int32_t window_size, int32_t x_drop_ungap, int32_t ungapped_cutoff,
    int32_t *diag_last, uint32_t diag_size, DeltaRawHit *out_hits, uint32_t max_hits);
int32_t delta_scalar_pssm_gapped_half(
    const int8_t *pssm_32, int32_t q_len, int32_t seed_q,
    const uint8_t *s_seq, int32_t s_len, int32_t seed_s,
    int32_t dir, int32_t gap_open, int32_t gap_extend, int32_t x_drop_gap,
    int32_t *scratch_h, int32_t *scratch_e, int32_t scratch_cap);

#if defined(__x86_64__)
void delta_rps_ungapped_xdrop_batch_avx2(
    const uint8_t *qseq, int32_t qlen, const int32_t *pssm,
    const int32_t *q_pos, const int32_t *db_pos,
    const int32_t *prof_start, const int32_t *prof_end,
    int32_t n, int32_t xdrop, DeltaRpsUngapResult *out);
DeltaRpsGapResult delta_rps_gapped_pssm_xdrop_avx2(
    const uint8_t *qseq, int32_t qlen, const int32_t *prof_pssm, int32_t slen,
    int32_t q_start, int32_t s_start, int32_t dir,
    int32_t gap_open, int32_t gap_extend, int32_t xdrop,
    int32_t *prev_h, int32_t *curr_h, int32_t *prev_e, int32_t *curr_e);
void delta_avx2_decode_ncbistdaa(const uint8_t *src, uint32_t len, uint8_t *dst);
uint32_t delta_avx2_scan_pssm_chunk(
    const uint8_t *subj_concat, const uint32_t *subj_offsets, const uint32_t *subj_lens,
    uint32_t oid_begin, uint32_t oid_end, const int8_t *pssm_32, uint32_t q_len,
    const uint32_t *pv_250, const uint32_t *offsets_8001, const uint32_t *entries,
    int32_t window_size, int32_t x_drop_ungap, int32_t ungapped_cutoff,
    int32_t *diag_last, uint32_t diag_size, DeltaRawHit *out_hits, uint32_t max_hits);
int32_t delta_avx2_pssm_gapped_half(
    const int8_t *pssm_32, int32_t q_len, int32_t seed_q,
    const uint8_t *s_seq, int32_t s_len, int32_t seed_s,
    int32_t dir, int32_t gap_open, int32_t gap_extend, int32_t x_drop_gap,
    int32_t *scratch_h, int32_t *scratch_e, int32_t scratch_cap);

void delta_rps_ungapped_xdrop_batch_avx512(
    const uint8_t *qseq, int32_t qlen, const int32_t *pssm,
    const int32_t *q_pos, const int32_t *db_pos,
    const int32_t *prof_start, const int32_t *prof_end,
    int32_t n, int32_t xdrop, DeltaRpsUngapResult *out);
DeltaRpsGapResult delta_rps_gapped_pssm_xdrop_avx512(
    const uint8_t *qseq, int32_t qlen, const int32_t *prof_pssm, int32_t slen,
    int32_t q_start, int32_t s_start, int32_t dir,
    int32_t gap_open, int32_t gap_extend, int32_t xdrop,
    int32_t *prev_h, int32_t *curr_h, int32_t *prev_e, int32_t *curr_e);
void delta_avx512_decode_ncbistdaa(const uint8_t *src, uint32_t len, uint8_t *dst);
uint32_t delta_avx512_scan_pssm_chunk(
    const uint8_t *subj_concat, const uint32_t *subj_offsets, const uint32_t *subj_lens,
    uint32_t oid_begin, uint32_t oid_end, const int8_t *pssm_32, uint32_t q_len,
    const uint32_t *pv_250, const uint32_t *offsets_8001, const uint32_t *entries,
    int32_t window_size, int32_t x_drop_ungap, int32_t ungapped_cutoff,
    int32_t *diag_last, uint32_t diag_size, DeltaRawHit *out_hits, uint32_t max_hits);
int32_t delta_avx512_pssm_gapped_half(
    const int8_t *pssm_32, int32_t q_len, int32_t seed_q,
    const uint8_t *s_seq, int32_t s_len, int32_t seed_s,
    int32_t dir, int32_t gap_open, int32_t gap_extend, int32_t x_drop_gap,
    int32_t *scratch_h, int32_t *scratch_e, int32_t scratch_cap);
#endif

#ifdef __cplusplus
}
#endif

#endif /* DELTABLAST_FAST_SIMD_KERNELS_H */
