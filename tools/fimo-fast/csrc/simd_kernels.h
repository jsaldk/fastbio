#ifndef FIMO_FAST_SIMD_KERNELS_H
#define FIMO_FAST_SIMD_KERNELS_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    uint32_t seq_idx;
    uint32_t pos;
    uint16_t motif_idx;
    uint8_t  strand;   /* 0 = '+', 1 = '-' */
    uint8_t  _pad;
    int32_t  score;    /* exact integer scaled score */
} FimoRawHit;

int fimo_simd_active_isa(void);
const char *fimo_simd_isa_name(void);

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
);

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
);

/* Backend implementations */
uint32_t fimo_scalar_scan_dna_motif(
    const uint8_t *seq, uint32_t pos_begin, uint32_t pos_end,
    uint32_t seq_idx, uint16_t motif_idx, uint32_t width,
    int scan_rc, int allow_ambig, int track_best, int sep_strands,
    const int16_t *q_fwd, const int16_t *q_rev, int32_t min_score,
    int32_t *out_best_fwd, int32_t *out_best_rev,
    FimoRawHit *out_hits, uint32_t max_hits, uint32_t *overflow
);

uint32_t fimo_scalar_scan_prot_motif(
    const uint8_t *seq_raw, uint32_t pos_begin, uint32_t pos_end,
    uint32_t seq_idx, uint16_t motif_idx, uint32_t width,
    int allow_ambig, int track_best,
    const int16_t *q_exact, int32_t min_score,
    int32_t *out_best,
    FimoRawHit *out_hits, uint32_t max_hits, uint32_t *overflow
);

#if defined(__x86_64__) || defined(_M_X64)
uint32_t fimo_avx2_scan_dna_motif(
    const uint8_t *seq, uint32_t pos_begin, uint32_t pos_end,
    uint32_t seq_idx, uint16_t motif_idx, uint32_t width,
    int scan_rc, int allow_ambig, int track_best, int sep_strands,
    const uint8_t *u8_fwd, const uint8_t *u8_rev, uint8_t u8_thresh, uint32_t u8_div,
    const int16_t *q_fwd, const int16_t *q_rev, int32_t min_score,
    int32_t *out_best_fwd, int32_t *out_best_rev,
    FimoRawHit *out_hits, uint32_t max_hits, uint32_t *overflow
);

uint32_t fimo_avx2_scan_prot_motif(
    const uint8_t *seq_raw, const uint8_t *seq_lo, const uint8_t *seq_hi,
    uint32_t pos_begin, uint32_t pos_end,
    uint32_t seq_idx, uint16_t motif_idx, uint32_t width,
    int allow_ambig, int track_best,
    const uint8_t *u8_lo, const uint8_t *u8_hi, uint8_t u8_thresh, uint32_t u8_div,
    const int16_t *q_exact, int32_t min_score,
    int32_t *out_best,
    FimoRawHit *out_hits, uint32_t max_hits, uint32_t *overflow
);

uint32_t fimo_avx512_scan_dna_motif(
    const uint8_t *seq, uint32_t pos_begin, uint32_t pos_end,
    uint32_t seq_idx, uint16_t motif_idx, uint32_t width,
    int scan_rc, int allow_ambig, int track_best, int sep_strands,
    const uint8_t *u8_fwd, const uint8_t *u8_rev, uint8_t u8_thresh, uint32_t u8_div,
    const int16_t *q_fwd, const int16_t *q_rev, int32_t min_score,
    int32_t *out_best_fwd, int32_t *out_best_rev,
    FimoRawHit *out_hits, uint32_t max_hits, uint32_t *overflow
);

uint32_t fimo_avx512_scan_prot_motif(
    const uint8_t *seq_raw, const uint8_t *seq_lo, const uint8_t *seq_hi,
    uint32_t pos_begin, uint32_t pos_end,
    uint32_t seq_idx, uint16_t motif_idx, uint32_t width,
    int allow_ambig, int track_best,
    const uint8_t *u8_lo, const uint8_t *u8_hi, uint8_t u8_thresh, uint32_t u8_div,
    const int16_t *q_exact, int32_t min_score,
    int32_t *out_best,
    FimoRawHit *out_hits, uint32_t max_hits, uint32_t *overflow
);
#endif

#ifdef __cplusplus
}
#endif

#endif /* FIMO_FAST_SIMD_KERNELS_H */
