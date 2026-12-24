#include "simd_kernels.h"
#include <limits.h>

uint32_t fimo_scalar_scan_dna_motif(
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
    const int16_t  *q_fwd,
    const int16_t  *q_rev,
    int32_t         min_score,
    int32_t        *out_best_fwd,
    int32_t        *out_best_rev,
    FimoRawHit     *out_hits,
    uint32_t        max_hits,
    uint32_t       *overflow
) {
    uint32_t n_hits = 0;
    int32_t best_f = (out_best_fwd != NULL) ? *out_best_fwd : INT32_MIN;
    int32_t best_r = (out_best_rev != NULL) ? *out_best_rev : INT32_MIN;

    if (pos_begin >= pos_end || width == 0) {
        return 0;
    }

    for (uint32_t pos = pos_begin; pos < pos_end; pos++) {
        const uint8_t *p = seq + pos;
        int32_t sf = 0;
        int32_t sr = 0;
        int bad = 0;
        if (scan_rc) {
            for (uint32_t j = 0; j < width; j++) {
                uint8_t c = p[j];
                if (c >= 4) {
                    if (!allow_ambig) { bad = 1; break; }
                    c = 4;
                }
                sf += (int32_t)q_fwd[j * 5 + c];
                sr += (int32_t)q_rev[j * 5 + c];
            }
        } else {
            for (uint32_t j = 0; j < width; j++) {
                uint8_t c = p[j];
                if (c >= 4) {
                    if (!allow_ambig) { bad = 1; break; }
                    c = 4;
                }
                sf += (int32_t)q_fwd[j * 5 + c];
            }
        }
        if (bad) continue;

        if (track_best) {
            if (sf > best_f) best_f = sf;
            if (scan_rc) {
                if (sep_strands) {
                    if (sr > best_r) best_r = sr;
                } else {
                    if (sr > best_f) best_f = sr;
                }
            }
        }
        if (sf >= min_score) {
            if (n_hits < max_hits) {
                out_hits[n_hits].seq_idx = seq_idx;
                out_hits[n_hits].pos = pos;
                out_hits[n_hits].motif_idx = motif_idx;
                out_hits[n_hits].strand = 0;
                out_hits[n_hits]._pad = 0;
                out_hits[n_hits].score = sf;
            } else if (overflow != NULL) {
                *overflow = 1;
            }
            n_hits++;
        }
        if (scan_rc && sr >= min_score) {
            if (n_hits < max_hits) {
                out_hits[n_hits].seq_idx = seq_idx;
                out_hits[n_hits].pos = pos;
                out_hits[n_hits].motif_idx = motif_idx;
                out_hits[n_hits].strand = 1;
                out_hits[n_hits]._pad = 0;
                out_hits[n_hits].score = sr;
            } else if (overflow != NULL) {
                *overflow = 1;
            }
            n_hits++;
        }
    }

    if (out_best_fwd != NULL) *out_best_fwd = best_f;
    if (out_best_rev != NULL) *out_best_rev = best_r;
    return n_hits;
}

uint32_t fimo_scalar_scan_prot_motif(
    const uint8_t  *seq_raw,
    uint32_t        pos_begin,
    uint32_t        pos_end,
    uint32_t        seq_idx,
    uint16_t        motif_idx,
    uint32_t        width,
    int             allow_ambig,
    int             track_best,
    const int16_t  *q_exact,
    int32_t         min_score,
    int32_t        *out_best,
    FimoRawHit     *out_hits,
    uint32_t        max_hits,
    uint32_t       *overflow
) {
    uint32_t n_hits = 0;
    int32_t best = (out_best != NULL) ? *out_best : INT32_MIN;

    if (pos_begin >= pos_end || width == 0) {
        return 0;
    }

    for (uint32_t pos = pos_begin; pos < pos_end; pos++) {
        const uint8_t *p = seq_raw + pos;
        int32_t s = 0;
        int bad = 0;
        for (uint32_t j = 0; j < width; j++) {
            uint8_t c = p[j];
            if (c >= 20) {
                if (!allow_ambig) { bad = 1; break; }
                c = 20;
            }
            s += (int32_t)q_exact[j * 21 + c];
        }
        if (bad) continue;

        if (track_best && s > best) best = s;
        if (s >= min_score) {
            if (n_hits < max_hits) {
                out_hits[n_hits].seq_idx = seq_idx;
                out_hits[n_hits].pos = pos;
                out_hits[n_hits].motif_idx = motif_idx;
                out_hits[n_hits].strand = 0;
                out_hits[n_hits]._pad = 0;
                out_hits[n_hits].score = s;
            } else if (overflow != NULL) {
                *overflow = 1;
            }
            n_hits++;
        }
    }

    if (out_best != NULL) *out_best = best;
    return n_hits;
}
