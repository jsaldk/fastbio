/* Copyright (c) 2026 jsaldk
 * Licensed under GPL-3.0-or-later
 *
 * Shared FM-index hot-loop template included by simd_scalar.c, simd_avx2.c,
 * and simd_avx512.c. Each includer defines:
 *   KAIJU_PREFIX
 *   static inline uint64_t kaiju_eq_mask64(const uint8_t *half, uint8_t c)
 */

#include <string.h>

#define KAIJU_CAT2(a, b) a##b
#define KAIJU_CAT(a, b)  KAIJU_CAT2(a, b)
#define KAIJU_FN(name)   KAIJU_CAT(KAIJU_PREFIX, name)

static inline uint32_t kaiju_popcnt64(uint64_t x) {
    return (uint32_t)__builtin_popcountll(x);
}

static inline uint8_t kaiju_bwt_at_inline(const KaijuFastFmi *f, uint64_t k) {
    const KaijuBlock128 *blk = &f->blocks[k >> 7];
    uint32_t off = (uint32_t)(k & 127U);
    return (off < 64U) ? blk->bwt_lo[off] : blk->bwt_hi[off - 64U];
}

static inline uint64_t kaiju_occ_inline(const KaijuFastFmi *f, uint8_t c, uint64_t k) {
    const uint64_t s = k >> 16;
    const KaijuBlock128 *blk = &f->blocks[k >> 7];
    const uint64_t base = f->super_occ[s * KAIJU_MAX_FAST_ALEN + c] + (uint64_t)blk->occ_mid[c];
    const uint32_t off = (uint32_t)(k & 127U);
    if (off < 64U) {
        const uint64_t mask = kaiju_eq_mask64(blk->bwt_lo, c);
        return base - (uint64_t)kaiju_popcnt64(mask >> off);
    } else {
        const uint32_t rel = off - 64U;
        const uint64_t mask = kaiju_eq_mask64(blk->bwt_hi, c);
        return base + (uint64_t)kaiju_popcnt64(mask & ((1ULL << rel) - 1ULL));
    }
}

static inline void kaiju_occ_all_inline(const KaijuFastFmi *f, uint64_t k, uint64_t *out_occ) {
    const uint32_t alen = f->alen;
    const uint64_t s = k >> 16;
    const KaijuBlock128 *blk = &f->blocks[k >> 7];
    const uint64_t *sup = &f->super_occ[s * KAIJU_MAX_FAST_ALEN];
    for (uint32_t c = 0; c < alen; ++c) {
        out_occ[c] = sup[c] + (uint64_t)blk->occ_mid[c];
    }
    const uint32_t off = (uint32_t)(k & 127U);
    if (off < 64U) {
        for (uint32_t i = off; i < 64U; ++i) {
            uint8_t sym = blk->bwt_lo[i];
            if (sym < alen) out_occ[sym] -= 1ULL;
        }
    } else {
        const uint32_t rel = off - 64U;
        for (uint32_t i = 0; i < rel; ++i) {
            uint8_t sym = blk->bwt_hi[i];
            if (sym < alen) out_occ[sym] += 1ULL;
        }
    }
}

static inline uint64_t kaiju_update_si_inline(const KaijuFastFmi *f, uint8_t c,
                                              uint64_t si0, uint64_t si1,
                                              uint64_t *out0, uint64_t *out1) {
    if (si1 == si0 + 1ULL) {
        if (kaiju_bwt_at_inline(f, si0) != c) {
            return 0ULL;
        }
        uint64_t n0 = kaiju_occ_inline(f, c, si0);
        *out0 = n0;
        *out1 = n0 + 1ULL;
        return 1ULL;
    }

    const uint64_t b0 = si0 >> 7;
    const uint64_t b1 = si1 >> 7;
    if (b0 == b1) {
        const uint32_t off0 = (uint32_t)(si0 & 127U);
        const uint32_t off1 = (uint32_t)(si1 & 127U);
        const KaijuBlock128 *blk = &f->blocks[b0];
        const uint64_t base = f->super_occ[(si0 >> 16) * KAIJU_MAX_FAST_ALEN + c]
                            + (uint64_t)blk->occ_mid[c];
        if (off1 < 64U) {
            const uint64_t mask = kaiju_eq_mask64(blk->bwt_lo, c);
            const uint64_t n0 = base - (uint64_t)kaiju_popcnt64(mask >> off0);
            const uint64_t n1 = base - (uint64_t)kaiju_popcnt64(mask >> off1);
            if (n0 >= n1) return 0ULL;
            *out0 = n0;
            *out1 = n1;
            return n1 - n0;
        } else if (off0 >= 64U) {
            const uint64_t mask = kaiju_eq_mask64(blk->bwt_hi, c);
            const uint64_t n0 = base + (uint64_t)kaiju_popcnt64(mask & ((1ULL << (off0 - 64U)) - 1ULL));
            const uint64_t n1 = base + (uint64_t)kaiju_popcnt64(mask & ((1ULL << (off1 - 64U)) - 1ULL));
            if (n0 >= n1) return 0ULL;
            *out0 = n0;
            *out1 = n1;
            return n1 - n0;
        } else {
            /* Spans bwt_lo -> bwt_hi inside the same 128-byte block: reuse single super_occ/occ_mid lookup */
            const uint64_t mask_lo = kaiju_eq_mask64(blk->bwt_lo, c);
            const uint64_t mask_hi = kaiju_eq_mask64(blk->bwt_hi, c);
            const uint64_t n0 = base - (uint64_t)kaiju_popcnt64(mask_lo >> off0);
            const uint64_t n1 = base + (uint64_t)kaiju_popcnt64(mask_hi & ((1ULL << (off1 - 64U)) - 1ULL));
            if (n0 >= n1) return 0ULL;
            *out0 = n0;
            *out1 = n1;
            return n1 - n0;
        }
    }

    /* Overlap si0 and si1 block fetches at 2x MLP when spanning distinct blocks */
    __builtin_prefetch(&f->blocks[b1].occ_mid[0], 0, 1);
    if ((si1 & 127U) < 64U) {
        __builtin_prefetch(&f->blocks[b1].bwt_lo[0], 0, 1);
    } else {
        __builtin_prefetch(&f->blocks[b1].bwt_hi[0], 0, 1);
    }
    const uint64_t n0 = kaiju_occ_inline(f, c, si0);
    const uint64_t n1 = kaiju_occ_inline(f, c, si1);
    if (n0 >= n1) return 0ULL;
    *out0 = n0;
    *out1 = n1;
    return n1 - n0;
}

static inline int kaiju_bitset6_maybe_present(const KaijuFastFmi *f, const uint8_t *seq, int32_t p) {
    const uint8_t *s2l = f->sym2lut;
    uint8_t v0 = s2l[seq[p]];
    uint8_t v1 = s2l[seq[p - 1]];
    uint8_t v2 = s2l[seq[p - 2]];
    uint8_t v3 = s2l[seq[p - 3]];
    uint8_t v4 = s2l[seq[p - 4]];
    uint8_t v5 = s2l[seq[p - 5]];
    /* Valid sym2lut entries are 0..19 (bit 7 == 0); invalid entries are 0xFF (bit 7 == 1).
     * Never test `>= 20U` on the bitwise OR because e.g. 16 | 4 == 20! */
    if (((v0 | v1 | v2 | v3 | v4 | v5) & 0x80U) != 0U) {
        return 1;
    }
    uint32_t idx = (((((uint32_t)v0 * 20U + v1) * 20U + v2) * 20U + v3) * 20U + v4) * 20U + v5;
    return (int)((f->bitset6[idx >> 3] >> (idx & 7U)) & 1U);
}

static inline void kaiju_bitset6_prefetch(const KaijuFastFmi *f, const uint8_t *seq, int32_t p) {
    if (p < 5) return;
    const uint8_t *s2l = f->sym2lut;
    uint8_t v0 = s2l[seq[p]];
    uint8_t v1 = s2l[seq[p - 1]];
    uint8_t v2 = s2l[seq[p - 2]];
    uint8_t v3 = s2l[seq[p - 3]];
    uint8_t v4 = s2l[seq[p - 4]];
    uint8_t v5 = s2l[seq[p - 5]];
    if (((v0 | v1 | v2 | v3 | v4 | v5) & 0x80U) != 0U) return;
    uint32_t idx = (((((uint32_t)v0 * 20U + v1) * 20U + v2) * 20U + v3) * 20U + v4) * 20U + v5;
    __builtin_prefetch(&f->bitset6[idx >> 3], 0, 1);
}

static inline int kaiju_bitset6_and_lut_at_j(const KaijuFastFmi *f, const uint8_t *seq,
                                             int32_t j, int32_t L,
                                             uint64_t *si0, uint64_t *si1, int *used_lut) {
    const uint8_t *s2l = f->sym2lut;
    uint8_t v0 = s2l[seq[j]];
    uint8_t v1 = s2l[seq[j - 1]];
    uint8_t v2 = s2l[seq[j - 2]];
    uint8_t v3 = s2l[seq[j - 3]];
    uint8_t v4 = s2l[seq[j - 4]];
    uint8_t v5 = s2l[seq[j - 5]];
    if (((v0 | v1 | v2 | v3 | v4 | v5) & 0x80U) != 0U) {
        *used_lut = 0;
        return 1;
    }
    uint32_t idx5 = ((((uint32_t)v0 * 20U + v1) * 20U + v2) * 20U + v3) * 20U + v4;
    uint32_t idx6 = idx5 * 20U + v5;
    if (((f->bitset6[idx6 >> 3] >> (idx6 & 7U)) & 1U) == 0U) {
        return 0;
    }
    const uint32_t lut_k = f->lut_k;
    if (lut_k == 5U && L > 5) {
        if (f->lut32 != NULL) {
            *si0 = (uint64_t)f->lut32[(size_t)idx5 * 2U];
            *si1 = (uint64_t)f->lut32[(size_t)idx5 * 2U + 1U];
            *used_lut = 1;
            return 1;
        }
        if (f->lut64 != NULL) {
            *si0 = f->lut64[(size_t)idx5 * 2U];
            *si1 = f->lut64[(size_t)idx5 * 2U + 1U];
            *used_lut = 1;
            return 1;
        }
    } else if (lut_k == 4U && L > 4) {
        uint32_t idx4 = (((uint32_t)v0 * 20U + v1) * 20U + v2) * 20U + v3;
        if (f->lut32 != NULL) {
            *si0 = (uint64_t)f->lut32[(size_t)idx4 * 2U];
            *si1 = (uint64_t)f->lut32[(size_t)idx4 * 2U + 1U];
            *used_lut = 1;
            return 1;
        }
        if (f->lut64 != NULL) {
            *si0 = f->lut64[(size_t)idx4 * 2U];
            *si1 = f->lut64[(size_t)idx4 * 2U + 1U];
            *used_lut = 1;
            return 1;
        }
    }
    *used_lut = 0;
    return 1;
}

static inline int kaiju_lut_lookup(const KaijuFastFmi *f, const uint8_t *seq, int32_t j,
                                   uint64_t *si0, uint64_t *si1) {
    const uint32_t k = f->lut_k;
    const uint8_t *s2l = f->sym2lut;
    uint32_t idx = 0;
    for (uint32_t d = 0; d < k; ++d) {
        uint8_t v = s2l[seq[j - (int32_t)d]];
        if (v >= 20U) return 0;
        idx = idx * 20U + (uint32_t)v;
    }
    if (f->lut32 != NULL) {
        *si0 = (uint64_t)f->lut32[(size_t)idx * 2U];
        *si1 = (uint64_t)f->lut32[(size_t)idx * 2U + 1U];
    } else {
        *si0 = f->lut64[(size_t)idx * 2U];
        *si1 = f->lut64[(size_t)idx * 2U + 1U];
    }
    return 1;
}

static inline uint32_t kaiju_decode_sa_iseq(const uint8_t *sa, uint32_t chpt_exp, uint32_t nbytes,
                                            uint32_t pbits, uint64_t nseq_bias, uint64_t i) {
    size_t chpt_idx = (size_t)((i >> chpt_exp) - nseq_bias - 1ULL);
    const uint8_t *p = sa + chpt_idx * (size_t)nbytes;
    uint64_t val = 0;
    for (uint32_t b = 0; b < nbytes; ++b) {
        val = (val << 8) | (uint64_t)p[b];
    }
    return (uint32_t)(val >> pbits);
}

uint8_t KAIJU_FN(_fmi_bwt_at)(const KaijuFastFmi *f, uint64_t k) {
    return kaiju_bwt_at_inline(f, k);
}

uint64_t KAIJU_FN(_fmi_occ)(const KaijuFastFmi *f, uint8_t c, uint64_t k) {
    return kaiju_occ_inline(f, c, k);
}

uint64_t KAIJU_FN(_fmi_lf_current)(const KaijuFastFmi *f, uint64_t k, uint8_t *out_c) {
    const uint8_t c = kaiju_bwt_at_inline(f, k);
    *out_c = c;
    return kaiju_occ_inline(f, c, k);
}

void KAIJU_FN(_fmi_occ_all)(const KaijuFastFmi *f, uint64_t k, uint64_t *out_occ) {
    kaiju_occ_all_inline(f, k, out_occ);
}

uint64_t KAIJU_FN(_fmi_update_si)(const KaijuFastFmi *f, uint8_t c,
                                  uint64_t si0, uint64_t si1,
                                  uint64_t *out0, uint64_t *out1) {
    return kaiju_update_si_inline(f, c, si0, si1, out0, out1);
}

uint32_t KAIJU_FN(_fmi_bwt_mask_small)(const KaijuFastFmi *f, uint64_t si0, uint64_t si1) {
    uint32_t mask = 0U;
    for (uint64_t k = si0; k < si1; ++k) {
        uint8_t sym = kaiju_bwt_at_inline(f, k);
        if (sym < KAIJU_MAX_FAST_ALEN) {
            mask |= (1U << sym);
        }
    }
    return mask;
}

/* 8-way software-pipelined batch get_suffix (unlocks 8x MLP on SA checkpoint walks!) */
void KAIJU_FN(_fmi_get_suffix_batch)(const KaijuFastFmi *f,
                                     const uint8_t *sa, uint32_t chpt_exp, uint32_t nbytes,
                                     uint32_t pbits, uint64_t check_mask, uint64_t nseq_bias,
                                     const uint64_t *ks, uint32_t *out_iseq, size_t count) {
    enum { LANES = 8 };
    uint64_t pos[LANES];
    size_t   out_idx[LANES];
    uint8_t  alive[LANES];

    size_t next = 0;
    int active = 0;
    for (int l = 0; l < LANES; ++l) {
        if (next < count) {
            pos[l] = ks[next];
            out_idx[l] = next;
            alive[l] = 1;
            ++next;
            ++active;
            if ((pos[l] & check_mask) != 0ULL) {
                __builtin_prefetch(&f->blocks[pos[l] >> 7], 0, 1);
            }
        } else {
            alive[l] = 0;
        }
    }

    while (active > 0) {
        for (int l = 0; l < LANES; ++l) {
            if (!alive[l]) continue;
            uint64_t cur = pos[l];
            if ((cur & check_mask) == 0ULL) {
                out_iseq[out_idx[l]] = kaiju_decode_sa_iseq(sa, chpt_exp, nbytes, pbits, nseq_bias, cur);
                if (next < count) {
                    pos[l] = ks[next];
                    out_idx[l] = next++;
                    if ((pos[l] & check_mask) != 0ULL) {
                        __builtin_prefetch(&f->blocks[pos[l] >> 7], 0, 1);
                    }
                } else {
                    alive[l] = 0;
                    --active;
                }
            } else {
                uint8_t c = kaiju_bwt_at_inline(f, cur);
                uint64_t npos = kaiju_occ_inline(f, c, cur);
                if (c == 0U) {
                    out_iseq[out_idx[l]] = (uint32_t)npos;
                    if (next < count) {
                        pos[l] = ks[next];
                        out_idx[l] = next++;
                        if ((pos[l] & check_mask) != 0ULL) {
                            __builtin_prefetch(&f->blocks[pos[l] >> 7], 0, 1);
                        }
                    } else {
                        alive[l] = 0;
                        --active;
                    }
                } else {
                    pos[l] = npos;
                    if ((npos & check_mask) != 0ULL) {
                        __builtin_prefetch(&f->blocks[npos >> 7], 0, 1);
                    } else if ((npos >> chpt_exp) > nseq_bias) {
                        size_t chpt_idx = (size_t)((npos >> chpt_exp) - nseq_bias - 1ULL);
                        __builtin_prefetch(sa + chpt_idx * (size_t)nbytes, 0, 1);
                    }
                }
            }
        }
    }
}

void KAIJU_FN(_fmi_build_bitset6_branch)(const KaijuFastFmi *f, const uint8_t *lut2sym,
                                         const uint32_t *lut4_32, const uint64_t *lut4_64,
                                         uint32_t a0, uint8_t *out_branch_400k,
                                         uint32_t *out_lut5_32, uint64_t *out_lut5_64) {
    const uint8_t *s2l = f->sym2lut;
    const uint32_t base4 = a0 * 8000U;
    const int write_lut5 = (out_lut5_32 != NULL || out_lut5_64 != NULL);
    uint64_t occ0[KAIJU_MAX_FAST_ALEN];
    uint64_t occ1[KAIJU_MAX_FAST_ALEN];
    uint64_t o2_0[KAIJU_MAX_FAST_ALEN];
    uint64_t o2_1[KAIJU_MAX_FAST_ALEN];

    for (uint32_t r4 = 0; r4 < 8000U; ++r4) {
        uint32_t idx4 = base4 + r4;
        uint64_t s0, s1;
        if (lut4_32 != NULL) {
            s0 = (uint64_t)lut4_32[(size_t)idx4 * 2U];
            s1 = (uint64_t)lut4_32[(size_t)idx4 * 2U + 1U];
        } else {
            s0 = lut4_64[(size_t)idx4 * 2U];
            s1 = lut4_64[(size_t)idx4 * 2U + 1U];
        }
        if (s0 >= s1) continue;

        uint64_t len4 = s1 - s0;
        if (!write_lut5 && len4 <= 16ULL) {
            for (uint64_t pos = s0; pos < s1; ++pos) {
                uint8_t c5 = kaiju_bwt_at_inline(f, pos);
                uint8_t a4 = s2l[c5];
                if (a4 >= 20U) continue;
                uint64_t next_pos = kaiju_occ_inline(f, c5, pos);
                uint8_t c6 = kaiju_bwt_at_inline(f, next_pos);
                uint8_t a5 = s2l[c6];
                if (a5 >= 20U) continue;
                uint32_t bit_idx = (r4 * 20U + (uint32_t)a4) * 20U + (uint32_t)a5;
                out_branch_400k[bit_idx >> 3] |= (uint8_t)(1U << (bit_idx & 7U));
            }
            continue;
        }

        kaiju_occ_all_inline(f, s0, occ0);
        kaiju_occ_all_inline(f, s1, occ1);
        /* Software-prefetch all non-empty 5-mer BWT blocks before scanning them */
        for (uint32_t a4 = 0; a4 < 20U; ++a4) {
            uint8_t sym4 = lut2sym[a4];
            uint64_t n0 = occ0[sym4];
            uint64_t n1 = occ1[sym4];
            if (n0 < n1) {
                if (out_lut5_32 != NULL) {
                    size_t o5 = ((size_t)r4 * 20U + (size_t)a4) * 2U;
                    out_lut5_32[o5] = (uint32_t)n0;
                    out_lut5_32[o5 + 1U] = (uint32_t)n1;
                } else if (out_lut5_64 != NULL) {
                    size_t o5 = ((size_t)r4 * 20U + (size_t)a4) * 2U;
                    out_lut5_64[o5] = n0;
                    out_lut5_64[o5 + 1U] = n1;
                }
                __builtin_prefetch(&f->blocks[n0 >> 7], 0, 1);
                if (n1 - n0 > 32ULL) {
                    __builtin_prefetch(&f->blocks[n1 >> 7], 0, 1);
                }
            }
        }
        for (uint32_t a4 = 0; a4 < 20U; ++a4) {
            uint8_t sym4 = lut2sym[a4];
            uint64_t n0 = occ0[sym4];
            uint64_t n1 = occ1[sym4];
            if (n0 >= n1) continue;

            uint32_t base_bit = (r4 * 20U + a4) * 20U;
            uint64_t len5 = n1 - n0;
            if (len5 <= 32ULL) {
                for (uint64_t pos = n0; pos < n1; ++pos) {
                    uint8_t c6 = kaiju_bwt_at_inline(f, pos);
                    uint8_t a5 = s2l[c6];
                    if (a5 < 20U) {
                        uint32_t bit_idx = base_bit + (uint32_t)a5;
                        out_branch_400k[bit_idx >> 3] |= (uint8_t)(1U << (bit_idx & 7U));
                    }
                }
            } else {
                kaiju_occ_all_inline(f, n0, o2_0);
                kaiju_occ_all_inline(f, n1, o2_1);
                for (uint32_t a5 = 0; a5 < 20U; ++a5) {
                    uint8_t sym5 = lut2sym[a5];
                    if (o2_1[sym5] > o2_0[sym5]) {
                        uint32_t bit_idx = base_bit + a5;
                        out_branch_400k[bit_idx >> 3] |= (uint8_t)(1U << (bit_idx & 7U));
                    }
                }
            }
        }
    }
}

static inline int32_t kaiju_extend_backward(const KaijuFastFmi *f, const uint8_t *seq,
                                            int32_t i, uint64_t *si0_io, uint64_t *si1_io) {
    uint64_t si0 = *si0_io;
    uint64_t si1 = *si1_io;
    /* Phase 1: interval width > 1 */
    while (i > 0 && si1 > si0 + 1ULL) {
        uint8_t c = seq[i - 1];
        uint64_t n0, n1;
        if (kaiju_update_si_inline(f, c, si0, si1, &n0, &n1) == 0ULL) {
            *si0_io = si0;
            *si1_io = si1;
            return i;
        }
        si0 = n0;
        si1 = n1;
        --i;
    }
    if (si1 > si0 + 1ULL) {
        *si0_io = si0;
        *si1_io = si1;
        return i;
    }
    /* Phase 2: tight singleton loop (si1 == si0 + 1) */
    while (i > 0) {
        uint8_t c = seq[i - 1];
        const KaijuBlock128 *blk = &f->blocks[si0 >> 7];
        uint32_t off = (uint32_t)(si0 & 127U);
        if (off < 64U) {
            if (blk->bwt_lo[off] != c) break;
            const uint64_t base = f->super_occ[(si0 >> 16) * KAIJU_MAX_FAST_ALEN + c]
                                + (uint64_t)blk->occ_mid[c];
            const uint64_t mask = kaiju_eq_mask64(blk->bwt_lo, c);
            si0 = base - (uint64_t)kaiju_popcnt64(mask >> off);
        } else {
            const uint32_t rel = off - 64U;
            if (blk->bwt_hi[rel] != c) break;
            const uint64_t base = f->super_occ[(si0 >> 16) * KAIJU_MAX_FAST_ALEN + c]
                                + (uint64_t)blk->occ_mid[c];
            const uint64_t mask = kaiju_eq_mask64(blk->bwt_hi, c);
            si0 = base + (uint64_t)kaiju_popcnt64(mask & ((1ULL << rel) - 1ULL));
        }
        --i;
    }
    *si0_io = si0;
    *si1_io = si0 + 1ULL;
    return i;
}

size_t KAIJU_FN(_fmi_greedy_exact)(const KaijuFastFmi *f, const uint8_t *seq,
                                   int32_t len, int32_t min_l,
                                   KaijuMatch *out, size_t max_out) {
    int32_t L = min_l;
    size_t count = 0;
    const uint32_t lut_k = f->lut_k;
    const uint8_t *bs6 = f->bitset6;

    if (bs6 != NULL && L >= 7 && len >= L) {
        int32_t step = L - 5;
        int32_t p0 = len - 1 - L + 6;
        kaiju_bitset6_prefetch(f, seq, p0);
        if (p0 - step >= 5) kaiju_bitset6_prefetch(f, seq, p0 - step);
        if (p0 - 2 * step >= 5) kaiju_bitset6_prefetch(f, seq, p0 - 2 * step);
    }

    for (int32_t j = len - 1; j >= L - 1; ) {
        uint64_t si0 = 0, si1 = 0;
        int32_t i;
        int used_lut = 0;

        if (bs6 != NULL && L >= 7) {
            int32_t p = j - L + 6;
            int32_t next_p = p - (L - 5);
            if (next_p >= 5) {
                kaiju_bitset6_prefetch(f, seq, next_p);
            }
            if (!kaiju_bitset6_maybe_present(f, seq, p)) {
                j = p - 1;
                continue;
            }
            if (L >= 17) {
                int32_t pmid = (p + j) >> 1;
                if (!kaiju_bitset6_maybe_present(f, seq, pmid)) {
                    j = pmid - 1;
                    continue;
                }
            }
            if (!kaiju_bitset6_and_lut_at_j(f, seq, j, L, &si0, &si1, &used_lut)) {
                --j;
                continue;
            }
        }

        if (used_lut) {
            if (si0 >= si1) {
                --j;
                continue;
            }
            i = j - (int32_t)lut_k + 1;
        } else if (lut_k > 0U && L > (int32_t)lut_k && kaiju_lut_lookup(f, seq, j, &si0, &si1)) {
            if (si0 >= si1) {
                --j;
                continue;
            }
            i = j - (int32_t)lut_k + 1;
        } else {
            uint8_t c0 = seq[j];
            si0 = f->c_starts[c0];
            si1 = f->c_starts[c0 + 1U];
            i = j;
            if (si0 >= si1) {
                if (i <= 1) break;
                --j;
                continue;
            }
        }

        i = kaiju_extend_backward(f, seq, i, &si0, &si1);

        int32_t l = j - i + 1;
        if (l >= L) {
            if (l > L) {
                count = 0;
                L = l;
            }
            if (count < max_out) {
                out[count].start = si0;
                out[count].len   = (uint32_t)(si1 - si0);
                out[count].qi    = i;
                out[count].ql    = l;
                ++count;
            }
        }
        if (i <= 1) break;
        --j;
    }

    return count;
}

size_t KAIJU_FN(_fmi_max_matches)(const KaijuFastFmi *f, const uint8_t *seq,
                                  int32_t len, int32_t min_l, int32_t max_matches,
                                  int32_t stop_j_if_empty,
                                  KaijuMatch *out, size_t max_out) {
    if (max_matches == 1) {
        return KAIJU_FN(_fmi_greedy_exact)(f, seq, len, min_l, out, max_out);
    }

    int32_t L = min_l;
    int32_t cur_qi = len + 1;
    size_t count = 0;
    const uint32_t lut_k = f->lut_k;
    const uint8_t *bs6 = f->bitset6;

    if (bs6 != NULL && L >= 7 && len >= L) {
        int32_t step = L - 5;
        int32_t p0 = len - 1 - L + 6;
        for (int32_t k = 0; k < 6; ++k) {
            int32_t pk = p0 - k * step;
            if (pk < 5 || pk < stop_j_if_empty - 1) break;
            kaiju_bitset6_prefetch(f, seq, pk);
        }
    }

    for (int32_t j = len - 1; j >= L - 1; ) {
        /* Exact score-bound early exit: if no match has been found at j >= stop_j_if_empty,
         * no match ending at j < stop_j_if_empty can reach max(best_match_score, min_score)
         * either directly or via BLOSUM62 mismatches (since all substitutions reduce score).
         * Guarded on count == 0 to preserve stock Kaiju's samelen linked-list traversal parity.
         */
        if (count == 0 && j < stop_j_if_empty) {
            break;
        }
        uint64_t si0 = 0, si1 = 0;
        int32_t i;
        int used_lut = 0;

        if (bs6 != NULL && L >= 7) {
            int32_t req_left = j - L + 1;
            if (cur_qi - 1 < req_left) {
                req_left = cur_qi - 1;
            }
            if (req_left < 0) {
                break;
            }
            int32_t p = req_left + 5;
            int32_t pf = p - 6 * (L - 5);
            if (pf >= 5) {
                kaiju_bitset6_prefetch(f, seq, pf);
            }
            if (!kaiju_bitset6_maybe_present(f, seq, p)) {
                j = p - 1;
                continue;
            }
            if (!kaiju_bitset6_and_lut_at_j(f, seq, j, L, &si0, &si1, &used_lut)) {
                --j;
                continue;
            }
        }

        if (used_lut) {
            if (si0 >= si1) {
                --j;
                continue;
            }
            i = j - (int32_t)lut_k + 1;
        } else if (lut_k > 0U && L > (int32_t)lut_k && kaiju_lut_lookup(f, seq, j, &si0, &si1)) {
            if (si0 >= si1) {
                --j;
                continue;
            }
            i = j - (int32_t)lut_k + 1;
        } else {
            uint8_t c0 = seq[j];
            si0 = f->c_starts[c0];
            si1 = f->c_starts[c0 + 1U];
            i = j;
            if (si0 >= si1) {
                if (i <= 1) break;
                --j;
                continue;
            }
        }

        i = kaiju_extend_backward(f, seq, i, &si0, &si1);

        int32_t l = j - i + 1;
        if (l >= L) {
            if (i < cur_qi) {
                cur_qi = i;
                if (count < max_out) {
                    out[count].start = si0;
                    out[count].len   = (uint32_t)(si1 - si0);
                    out[count].qi    = i;
                    out[count].ql    = l;
                    ++count;
                }
            }
        }
        if (i <= 1) break;
        --j;
    }

    return count;
}

int32_t KAIJU_FN(_fmi_extend_with_start)(const KaijuFastFmi *f, const uint8_t *seq,
                                         int32_t len, int32_t min_l,
                                         uint64_t si0, uint64_t si1, int32_t offset,
                                         KaijuMatch *out) {
    const int32_t j = len - 1;
    int32_t i = kaiju_extend_backward(f, seq, j - offset + 1, &si0, &si1);
    int32_t l = j - i + 1;
    if (l >= min_l) {
        out->start = si0;
        out->len   = (uint32_t)(si1 - si0);
        out->qi    = i;
        out->ql    = l;
        return 1;
    }
    return 0;
}

#undef KAIJU_FN
#undef KAIJU_CAT
#undef KAIJU_CAT2
