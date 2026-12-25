#include "simd_kernels.h"
#include <immintrin.h>
#include <limits.h>

static inline uint8_t best_to_u8_floor(int32_t best, uint32_t div) {
    if (best < 0) return 0;
    uint64_t need = (uint64_t)best + 1ULL;
    uint64_t q = (need + (uint64_t)div - 1ULL) / (uint64_t)div;
    return (q > 255ULL) ? 255U : (uint8_t)q;
}

static inline uint8_t min_u8(uint8_t a, uint8_t b) {
    return (a < b) ? a : b;
}

uint32_t fimo_avx512_scan_dna_motif(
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
    if (pos_begin >= pos_end || width == 0 || width > 250 || u8_div == 0) {
        return fimo_scalar_scan_dna_motif(
            seq, pos_begin, pos_end, seq_idx, motif_idx, width,
            scan_rc, allow_ambig, track_best, sep_strands,
            q_fwd, q_rev, min_score, out_best_fwd, out_best_rev,
            out_hits, max_hits, overflow);
    }

    __m512i luts_f[250];
    __m512i luts_r[250];
    for (uint32_t j = 0; j < width; j++) {
        __m128i lf = _mm_loadu_si128((const __m128i *)(u8_fwd + j * 16));
        luts_f[j] = _mm512_broadcast_i32x4(lf);
    }
    if (scan_rc) {
        for (uint32_t j = 0; j < width; j++) {
            __m128i lr = _mm_loadu_si128((const __m128i *)(u8_rev + j * 16));
            luts_r[j] = _mm512_broadcast_i32x4(lr);
        }
    }

    uint32_t n_hits = 0;
    int32_t best_f = (out_best_fwd != NULL) ? *out_best_fwd : INT32_MIN;
    int32_t best_r = (out_best_rev != NULL) ? *out_best_rev : INT32_MIN;

    uint8_t probe_f = track_best ? min_u8(u8_thresh, best_to_u8_floor(best_f, u8_div)) : u8_thresh;
    uint8_t probe_r = (track_best && sep_strands)
        ? min_u8(u8_thresh, best_to_u8_floor(best_r, u8_div))
        : probe_f;
    __m512i v_probe_f = _mm512_set1_epi8((char)probe_f);
    __m512i v_probe_r = _mm512_set1_epi8((char)probe_r);

    uint32_t pos = pos_begin;
    if (scan_rc) {
        for (; pos + 128 <= pos_end; pos += 128) {
            __m512i sum_f0 = _mm512_setzero_si512();
            __m512i sum_r0 = _mm512_setzero_si512();
            __m512i sum_f1 = _mm512_setzero_si512();
            __m512i sum_r1 = _mm512_setzero_si512();
            const uint8_t *base0 = seq + pos;
            const uint8_t *base1 = base0 + 64;
            for (uint32_t j = 0; j < width; j++) {
                __m512i lf = luts_f[j];
                __m512i lr = luts_r[j];
                __m512i v0 = _mm512_loadu_si512((const void *)(base0 + j));
                __m512i v1 = _mm512_loadu_si512((const void *)(base1 + j));
                sum_f0 = _mm512_adds_epu8(sum_f0, _mm512_shuffle_epi8(lf, v0));
                sum_r0 = _mm512_adds_epu8(sum_r0, _mm512_shuffle_epi8(lr, v0));
                sum_f1 = _mm512_adds_epu8(sum_f1, _mm512_shuffle_epi8(lf, v1));
                sum_r1 = _mm512_adds_epu8(sum_r1, _mm512_shuffle_epi8(lr, v1));
            }
            uint64_t mf0 = (uint64_t)_mm512_cmpge_epu8_mask(sum_f0, v_probe_f);
            uint64_t mr0 = (uint64_t)_mm512_cmpge_epu8_mask(sum_r0, v_probe_r);
            uint64_t mf1 = (uint64_t)_mm512_cmpge_epu8_mask(sum_f1, v_probe_f);
            uint64_t mr1 = (uint64_t)_mm512_cmpge_epu8_mask(sum_r1, v_probe_r);
            if (__builtin_expect((mf0 | mr0 | mf1 | mr1) != 0ULL, 0)) {
                int updated_f = 0;
                int updated_r = 0;
                uint64_t masks_f[2] = { mf0, mf1 };
                uint64_t masks_r[2] = { mr0, mr1 };
                for (uint32_t half = 0; half < 2; half++) {
                    uint64_t mf = masks_f[half];
                    uint64_t mr = masks_r[half];
                    uint64_t m_any = mf | mr;
                    uint32_t base_pos = pos + half * 64U;
                    while (m_any != 0ULL) {
                        uint32_t bit = (uint32_t)__builtin_ctzll(m_any);
                        m_any &= (m_any - 1ULL);
                        uint32_t p = base_pos + bit;
                        const uint8_t *sp = seq + p;
                        int do_f = (int)((mf >> bit) & 1ULL);
                        int do_r = (int)((mr >> bit) & 1ULL);
                        int bad = 0;
                        int32_t sf = 0, sr = 0;
                        for (uint32_t j = 0; j < width; j++) {
                            uint8_t c = sp[j];
                            if (c >= 4) {
                                if (!allow_ambig) { bad = 1; break; }
                                c = 4;
                            }
                            if (do_f) sf += (int32_t)q_fwd[j * 5 + c];
                            if (do_r) sr += (int32_t)q_rev[j * 5 + c];
                        }
                        if (bad) continue;
                        if (do_f) {
                            if (track_best && sf > best_f) { best_f = sf; updated_f = 1; }
                            if (sf >= min_score) {
                                if (n_hits < max_hits) {
                                    out_hits[n_hits].seq_idx = seq_idx;
                                    out_hits[n_hits].pos = p;
                                    out_hits[n_hits].motif_idx = motif_idx;
                                    out_hits[n_hits].strand = 0;
                                    out_hits[n_hits]._pad = 0;
                                    out_hits[n_hits].score = sf;
                                } else if (overflow != NULL) {
                                    *overflow = 1;
                                }
                                n_hits++;
                            }
                        }
                        if (do_r) {
                            if (track_best) {
                                if (sep_strands) {
                                    if (sr > best_r) { best_r = sr; updated_r = 1; }
                                } else {
                                    if (sr > best_f) { best_f = sr; updated_f = 1; }
                                }
                            }
                            if (sr >= min_score) {
                                if (n_hits < max_hits) {
                                    out_hits[n_hits].seq_idx = seq_idx;
                                    out_hits[n_hits].pos = p;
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
                    }
                }
                if (updated_f) {
                    probe_f = min_u8(u8_thresh, best_to_u8_floor(best_f, u8_div));
                    v_probe_f = _mm512_set1_epi8((char)probe_f);
                    if (!sep_strands) {
                        probe_r = probe_f;
                        v_probe_r = v_probe_f;
                    }
                }
                if (updated_r && sep_strands) {
                    probe_r = min_u8(u8_thresh, best_to_u8_floor(best_r, u8_div));
                    v_probe_r = _mm512_set1_epi8((char)probe_r);
                }
            }
        }
        for (; pos + 64 <= pos_end; pos += 64) {
            __m512i sum_f = _mm512_setzero_si512();
            __m512i sum_r = _mm512_setzero_si512();
            const uint8_t *base = seq + pos;
            for (uint32_t j = 0; j < width; j++) {
                __m512i v = _mm512_loadu_si512((const void *)(base + j));
                sum_f = _mm512_adds_epu8(sum_f, _mm512_shuffle_epi8(luts_f[j], v));
                sum_r = _mm512_adds_epu8(sum_r, _mm512_shuffle_epi8(luts_r[j], v));
            }
            uint64_t mf = (uint64_t)_mm512_cmpge_epu8_mask(sum_f, v_probe_f);
            uint64_t mr = (uint64_t)_mm512_cmpge_epu8_mask(sum_r, v_probe_r);
            uint64_t m_any = mf | mr;
            if (__builtin_expect(m_any != 0ULL, 0)) {
                int updated_f = 0;
                int updated_r = 0;
                while (m_any != 0ULL) {
                    uint32_t bit = (uint32_t)__builtin_ctzll(m_any);
                    m_any &= (m_any - 1ULL);
                    uint32_t p = pos + bit;
                    const uint8_t *sp = seq + p;
                    int do_f = (int)((mf >> bit) & 1ULL);
                    int do_r = (int)((mr >> bit) & 1ULL);
                    int bad = 0;
                    int32_t sf = 0, sr = 0;
                    for (uint32_t j = 0; j < width; j++) {
                        uint8_t c = sp[j];
                        if (c >= 4) {
                            if (!allow_ambig) { bad = 1; break; }
                            c = 4;
                        }
                        if (do_f) sf += (int32_t)q_fwd[j * 5 + c];
                        if (do_r) sr += (int32_t)q_rev[j * 5 + c];
                    }
                    if (bad) continue;
                    if (do_f) {
                        if (track_best && sf > best_f) { best_f = sf; updated_f = 1; }
                        if (sf >= min_score) {
                            if (n_hits < max_hits) {
                                out_hits[n_hits].seq_idx = seq_idx;
                                out_hits[n_hits].pos = p;
                                out_hits[n_hits].motif_idx = motif_idx;
                                out_hits[n_hits].strand = 0;
                                out_hits[n_hits]._pad = 0;
                                out_hits[n_hits].score = sf;
                            } else if (overflow != NULL) {
                                *overflow = 1;
                            }
                            n_hits++;
                        }
                    }
                    if (do_r) {
                        if (track_best) {
                            if (sep_strands) {
                                if (sr > best_r) { best_r = sr; updated_r = 1; }
                            } else {
                                if (sr > best_f) { best_f = sr; updated_f = 1; }
                            }
                        }
                        if (sr >= min_score) {
                            if (n_hits < max_hits) {
                                out_hits[n_hits].seq_idx = seq_idx;
                                out_hits[n_hits].pos = p;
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
                }
                if (updated_f) {
                    probe_f = min_u8(u8_thresh, best_to_u8_floor(best_f, u8_div));
                    v_probe_f = _mm512_set1_epi8((char)probe_f);
                    if (!sep_strands) {
                        probe_r = probe_f;
                        v_probe_r = v_probe_f;
                    }
                }
                if (updated_r && sep_strands) {
                    probe_r = min_u8(u8_thresh, best_to_u8_floor(best_r, u8_div));
                    v_probe_r = _mm512_set1_epi8((char)probe_r);
                }
            }
        }
    } else {
        for (; pos + 64 <= pos_end; pos += 64) {
            __m512i sum_f = _mm512_setzero_si512();
            const uint8_t *base = seq + pos;
            for (uint32_t j = 0; j < width; j++) {
                __m512i v = _mm512_loadu_si512((const void *)(base + j));
                sum_f = _mm512_adds_epu8(sum_f, _mm512_shuffle_epi8(luts_f[j], v));
            }
            uint64_t mf = (uint64_t)_mm512_cmpge_epu8_mask(sum_f, v_probe_f);
            if (__builtin_expect(mf != 0ULL, 0)) {
                int updated_f = 0;
                while (mf != 0ULL) {
                    uint32_t bit = (uint32_t)__builtin_ctzll(mf);
                    mf &= (mf - 1ULL);
                    uint32_t p = pos + bit;
                    const uint8_t *sp = seq + p;
                    int bad = 0;
                    int32_t sf = 0;
                    for (uint32_t j = 0; j < width; j++) {
                        uint8_t c = sp[j];
                        if (c >= 4) {
                            if (!allow_ambig) { bad = 1; break; }
                            c = 4;
                        }
                        sf += (int32_t)q_fwd[j * 5 + c];
                    }
                    if (bad) continue;
                    if (track_best && sf > best_f) { best_f = sf; updated_f = 1; }
                    if (sf >= min_score) {
                        if (n_hits < max_hits) {
                            out_hits[n_hits].seq_idx = seq_idx;
                            out_hits[n_hits].pos = p;
                            out_hits[n_hits].motif_idx = motif_idx;
                            out_hits[n_hits].strand = 0;
                            out_hits[n_hits]._pad = 0;
                            out_hits[n_hits].score = sf;
                        } else if (overflow != NULL) {
                            *overflow = 1;
                        }
                        n_hits++;
                    }
                }
                if (updated_f) {
                    probe_f = min_u8(u8_thresh, best_to_u8_floor(best_f, u8_div));
                    v_probe_f = _mm512_set1_epi8((char)probe_f);
                }
            }
        }
    }

    if (pos < pos_end) {
        uint32_t rem_cap = (n_hits < max_hits) ? (max_hits - n_hits) : 0;
        FimoRawHit *rem_out = (rem_cap > 0) ? (out_hits + n_hits) : NULL;
        n_hits += fimo_scalar_scan_dna_motif(
            seq, pos, pos_end, seq_idx, motif_idx, width,
            scan_rc, allow_ambig, track_best, sep_strands,
            q_fwd, q_rev, min_score, &best_f, &best_r,
            rem_out, rem_cap, overflow);
    }

    if (out_best_fwd != NULL) *out_best_fwd = best_f;
    if (out_best_rev != NULL) *out_best_rev = best_r;
    return n_hits;
}

uint32_t fimo_avx512_scan_prot_motif(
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
    if (pos_begin >= pos_end || width == 0 || width > 250 || u8_div == 0) {
        return fimo_scalar_scan_prot_motif(
            seq_raw, pos_begin, pos_end, seq_idx, motif_idx, width,
            allow_ambig, track_best, q_exact, min_score, out_best,
            out_hits, max_hits, overflow);
    }

    __m512i luts_lo[250];
    __m512i luts_hi[250];
    for (uint32_t j = 0; j < width; j++) {
        luts_lo[j] = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)(u8_lo + j * 16)));
        luts_hi[j] = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)(u8_hi + j * 16)));
    }

    uint32_t n_hits = 0;
    int32_t best = (out_best != NULL) ? *out_best : INT32_MIN;
    uint8_t probe = track_best ? min_u8(u8_thresh, best_to_u8_floor(best, u8_div)) : u8_thresh;
    __m512i v_probe = _mm512_set1_epi8((char)probe);

    uint32_t pos = pos_begin;
    for (; probe > 0 && !track_best && pos + 128 <= pos_end; pos += 128) {
        __m512i sum0 = _mm512_setzero_si512();
        __m512i sum1 = _mm512_setzero_si512();
        const uint8_t *blo0 = seq_lo + pos;
        const uint8_t *bhi0 = seq_hi + pos;
        const uint8_t *blo1 = blo0 + 64;
        const uint8_t *bhi1 = bhi0 + 64;
        for (uint32_t j = 0; j < width; j++) {
            __m512i llo = luts_lo[j];
            __m512i lhi = luts_hi[j];
            __m512i vlo0 = _mm512_loadu_si512((const void *)(blo0 + j));
            __m512i vhi0 = _mm512_loadu_si512((const void *)(bhi0 + j));
            __m512i vlo1 = _mm512_loadu_si512((const void *)(blo1 + j));
            __m512i vhi1 = _mm512_loadu_si512((const void *)(bhi1 + j));
            sum0 = _mm512_adds_epu8(sum0, _mm512_or_si512(
                _mm512_shuffle_epi8(llo, vlo0),
                _mm512_shuffle_epi8(lhi, vhi0)));
            sum1 = _mm512_adds_epu8(sum1, _mm512_or_si512(
                _mm512_shuffle_epi8(llo, vlo1),
                _mm512_shuffle_epi8(lhi, vhi1)));
        }
        uint64_t m0 = (uint64_t)_mm512_cmpge_epu8_mask(sum0, v_probe);
        uint64_t m1 = (uint64_t)_mm512_cmpge_epu8_mask(sum1, v_probe);
        if (__builtin_expect((m0 | m1) != 0ULL, 0)) {
            int updated = 0;
            uint64_t masks[2] = { m0, m1 };
            for (uint32_t half = 0; half < 2; half++) {
                uint64_t mask = masks[half];
                uint32_t base_pos = pos + half * 64U;
                while (mask != 0ULL) {
                    uint32_t bit = (uint32_t)__builtin_ctzll(mask);
                    mask &= (mask - 1ULL);
                    uint32_t p = base_pos + bit;
                    const uint8_t *sp = seq_raw + p;
                    int bad = 0;
                    int32_t s = 0;
                    for (uint32_t j = 0; j < width; j++) {
                        uint8_t c = sp[j];
                        if (c >= 20) {
                            if (!allow_ambig) { bad = 1; break; }
                            c = 20;
                        }
                        s += (int32_t)q_exact[j * 21 + c];
                    }
                    if (bad) continue;
                    if (track_best && s > best) { best = s; updated = 1; }
                    if (s >= min_score) {
                        if (n_hits < max_hits) {
                            out_hits[n_hits].seq_idx = seq_idx;
                            out_hits[n_hits].pos = p;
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
            }
            if (updated) {
                probe = min_u8(u8_thresh, best_to_u8_floor(best, u8_div));
                v_probe = _mm512_set1_epi8((char)probe);
            }
        }
    }
    for (; pos + 64 <= pos_end; pos += 64) {
        __m512i sum = _mm512_setzero_si512();
        const uint8_t *blo = seq_lo + pos;
        const uint8_t *bhi = seq_hi + pos;
        for (uint32_t j = 0; j < width; j++) {
            __m512i vlo = _mm512_loadu_si512((const void *)(blo + j));
            __m512i vhi = _mm512_loadu_si512((const void *)(bhi + j));
            __m512i slo = _mm512_shuffle_epi8(luts_lo[j], vlo);
            __m512i shi = _mm512_shuffle_epi8(luts_hi[j], vhi);
            sum = _mm512_adds_epu8(sum, _mm512_or_si512(slo, shi));
        }
        uint64_t mask = (uint64_t)_mm512_cmpge_epu8_mask(sum, v_probe);
        if (__builtin_expect(mask != 0ULL, 0)) {
            int updated = 0;
            while (mask != 0ULL) {
                uint32_t bit = (uint32_t)__builtin_ctzll(mask);
                mask &= (mask - 1ULL);
                uint32_t p = pos + bit;
                const uint8_t *sp = seq_raw + p;
                int bad = 0;
                int32_t s = 0;
                for (uint32_t j = 0; j < width; j++) {
                    uint8_t c = sp[j];
                    if (c >= 20) {
                        if (!allow_ambig) { bad = 1; break; }
                        c = 20;
                    }
                    s += (int32_t)q_exact[j * 21 + c];
                }
                if (bad) continue;
                if (track_best && s > best) { best = s; updated = 1; }
                if (s >= min_score) {
                    if (n_hits < max_hits) {
                        out_hits[n_hits].seq_idx = seq_idx;
                        out_hits[n_hits].pos = p;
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
            if (updated) {
                probe = min_u8(u8_thresh, best_to_u8_floor(best, u8_div));
                v_probe = _mm512_set1_epi8((char)probe);
            }
        }
    }

    if (pos < pos_end) {
        uint32_t rem_cap = (n_hits < max_hits) ? (max_hits - n_hits) : 0;
        FimoRawHit *rem_out = (rem_cap > 0) ? (out_hits + n_hits) : NULL;
        n_hits += fimo_scalar_scan_prot_motif(
            seq_raw, pos, pos_end, seq_idx, motif_idx, width,
            allow_ambig, track_best, q_exact, min_score, &best,
            rem_out, rem_cap, overflow);
    }

    if (out_best != NULL) *out_best = best;
    return n_hits;
}
