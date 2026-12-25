#ifndef PEAR_SIMD_ALIGN_IMPL_H
#define PEAR_SIMD_ALIGN_IMPL_H

/* Included once per ISA translation unit with PEAR_ALIGN_FN,
 * PEAR_COUNT_MATCH_N_FN, PEAR_COUNT_MATCH_NO_N_FN, PEAR_COUNT_LOWQ_FN,
 * and PEAR_HAS_N_FN defined as static inline (or file-local) functions. */

static inline int64_t pear_eval_exact_score_n(const uint8_t *a, const uint8_t *qa,
                                              const uint8_t *b, const uint8_t *qb,
                                              uint32_t ovl,
                                              const int32_t *match_lut,
                                              const int32_t *mismatch_lut,
                                              int32_t n_val) {
    int64_t acc = 0;
    for (uint32_t k = 0; k < ovl; ++k) {
        uint8_t ca = a[k];
        uint8_t cb = b[k];
        if ((ca | cb) & 0x80u) {
            acc += (int64_t)n_val;
        } else {
            uint32_t idx = (uint32_t)qa[k] * PEAR_LUT_DIM + (uint32_t)qb[k];
            acc += (ca == cb) ? (int64_t)match_lut[idx] : (int64_t)mismatch_lut[idx];
        }
    }
    return acc;
}

static inline int64_t pear_eval_exact_score_no_n(const uint8_t *a, const uint8_t *qa,
                                                 const uint8_t *b, const uint8_t *qb,
                                                 uint32_t ovl,
                                                 const int32_t *match_lut,
                                                 const int32_t *mismatch_lut) {
    int64_t acc = 0;
    for (uint32_t k = 0; k < ovl; ++k) {
        uint32_t idx = (uint32_t)qa[k] * PEAR_LUT_DIM + (uint32_t)qb[k];
        acc += (a[k] == b[k]) ? (int64_t)match_lut[idx] : (int64_t)mismatch_lut[idx];
    }
    return acc;
}

typedef struct {
    uint32_t pos1;
    uint32_t pos2;
    uint32_t ovl;
    int64_t ub;
} PearCandOff;

void PEAR_ALIGN_FN(const uint8_t *r1_seq, const uint8_t *r1_qual, uint32_t n,
                   const uint8_t *r2_seq, const uint8_t *r2_qual, uint32_t m,
                   const PearAlignConfig *cfg,
                   PearAlignResult *out) {
    out->best_pos1 = 0;
    out->best_pos2 = 0;
    out->best_ovl = 0;
    out->assembled = 0;

    uint32_t min_ovl = (cfg->min_overlap > 1) ? (uint32_t)cfg->min_overlap : 1u;
    if (n < min_ovl || m < min_ovl) {
        return;
    }

    uint32_t max_normal = (n < m) ? n : m;
    uint32_t n_normal = (max_normal >= min_ovl) ? (max_normal - min_ovl + 1u) : 0u;
    uint32_t n_rt = (m > min_ovl) ? (m - min_ovl) : 0u;
    uint32_t total_cap = n_normal + n_rt;
    if (total_cap == 0) {
        return;
    }

    int has_n = PEAR_HAS_N_FN(r1_seq, n) || PEAR_HAS_N_FN(r2_seq, m);
    uint32_t low_q_cnt = 0;
    int is_noq = (cfg->score_method == 3);
    if (!is_noq) {
        low_q_cnt = PEAR_COUNT_LOWQ_FN(r1_qual, n) + PEAR_COUNT_LOWQ_FN(r2_qual, m);
    }

    PearCandOff stack_cands[1024];
    PearCandOff *cands = stack_cands;
    if (total_cap > 1024u) {
        cands = (PearCandOff *)malloc((size_t)total_cap * sizeof(PearCandOff));
        if (!cands) {
            return;
        }
    }

    const int64_t SCALE = 1000000000LL;
    const int64_t HIGH_MM_PEN = 930000000LL;
    const int64_t n_val = (int64_t)cfg->score_n_val;
    uint32_t min_asm = (cfg->min_asm_len > 0) ? (uint32_t)cfg->min_asm_len : 0u;
    uint32_t max_asm = (cfg->max_asm_len > 0) ? (uint32_t)cfg->max_asm_len : 0u;

    uint32_t n_cands = 0;
    int64_t max_ub = INT64_MIN;
    uint32_t seed_idx = 0;

    if (!has_n) {
        if (is_noq) {
            for (uint32_t ovl = min_ovl; ovl <= max_normal; ++ovl) {
                uint32_t alen = n + m - ovl;
                if ((min_asm && alen < min_asm) || (max_asm && alen > max_asm)) continue;
                uint32_t pos1 = n - ovl;
                uint32_t matches = PEAR_COUNT_MATCH_NO_N_FN(r1_seq + pos1, r2_seq, ovl);
                int64_t ub = ((int64_t)matches * 2 - (int64_t)ovl) * SCALE;
                cands[n_cands].pos1 = pos1;
                cands[n_cands].pos2 = 0;
                cands[n_cands].ovl = ovl;
                cands[n_cands].ub = ub;
                if (ub > max_ub) { max_ub = ub; seed_idx = n_cands; }
                n_cands++;
            }
            for (uint32_t shift = 1u; shift + min_ovl <= m; ++shift) {
                uint32_t rem = m - shift;
                uint32_t ovl = (n < rem) ? n : rem;
                if ((min_asm && ovl < min_asm) || (max_asm && ovl > max_asm)) continue;
                uint32_t matches = PEAR_COUNT_MATCH_NO_N_FN(r1_seq, r2_seq + shift, ovl);
                int64_t ub = ((int64_t)matches * 2 - (int64_t)ovl) * SCALE;
                cands[n_cands].pos1 = 0;
                cands[n_cands].pos2 = shift;
                cands[n_cands].ovl = ovl;
                cands[n_cands].ub = ub;
                if (ub > max_ub) { max_ub = ub; seed_idx = n_cands; }
                n_cands++;
            }
        } else {
            for (uint32_t ovl = min_ovl; ovl <= max_normal; ++ovl) {
                uint32_t alen = n + m - ovl;
                if ((min_asm && alen < min_asm) || (max_asm && alen > max_asm)) continue;
                uint32_t pos1 = n - ovl;
                uint32_t matches = PEAR_COUNT_MATCH_NO_N_FN(r1_seq + pos1, r2_seq, ovl);
                uint32_t mm = ovl - matches;
                uint32_t high_mm = (mm > low_q_cnt) ? (mm - low_q_cnt) : 0u;
                int64_t ub = (int64_t)matches * SCALE - (int64_t)high_mm * HIGH_MM_PEN;
                cands[n_cands].pos1 = pos1;
                cands[n_cands].pos2 = 0;
                cands[n_cands].ovl = ovl;
                cands[n_cands].ub = ub;
                if (ub > max_ub) { max_ub = ub; seed_idx = n_cands; }
                n_cands++;
            }
            for (uint32_t shift = 1u; shift + min_ovl <= m; ++shift) {
                uint32_t rem = m - shift;
                uint32_t ovl = (n < rem) ? n : rem;
                if ((min_asm && ovl < min_asm) || (max_asm && ovl > max_asm)) continue;
                uint32_t matches = PEAR_COUNT_MATCH_NO_N_FN(r1_seq, r2_seq + shift, ovl);
                uint32_t mm = ovl - matches;
                uint32_t high_mm = (mm > low_q_cnt) ? (mm - low_q_cnt) : 0u;
                int64_t ub = (int64_t)matches * SCALE - (int64_t)high_mm * HIGH_MM_PEN;
                cands[n_cands].pos1 = 0;
                cands[n_cands].pos2 = shift;
                cands[n_cands].ovl = ovl;
                cands[n_cands].ub = ub;
                if (ub > max_ub) { max_ub = ub; seed_idx = n_cands; }
                n_cands++;
            }
        }
    } else {
        for (uint32_t ovl = min_ovl; ovl <= max_normal; ++ovl) {
            uint32_t alen = n + m - ovl;
            if ((min_asm && alen < min_asm) || (max_asm && alen > max_asm)) continue;
            uint32_t pos1 = n - ovl;
            uint32_t matches = 0, n_cols = 0;
            PEAR_COUNT_MATCH_N_FN(r1_seq + pos1, r2_seq, ovl, &matches, &n_cols);
            uint32_t mm = ovl - matches - n_cols;
            int64_t ub;
            if (is_noq) {
                ub = ((int64_t)matches - (int64_t)mm) * SCALE + (int64_t)n_cols * n_val;
            } else {
                uint32_t high_mm = (mm > low_q_cnt) ? (mm - low_q_cnt) : 0u;
                ub = (int64_t)matches * SCALE + (int64_t)n_cols * n_val - (int64_t)high_mm * HIGH_MM_PEN;
            }
            cands[n_cands].pos1 = pos1;
            cands[n_cands].pos2 = 0;
            cands[n_cands].ovl = ovl;
            cands[n_cands].ub = ub;
            if (ub > max_ub) { max_ub = ub; seed_idx = n_cands; }
            n_cands++;
        }
        for (uint32_t shift = 1u; shift + min_ovl <= m; ++shift) {
            uint32_t rem = m - shift;
            uint32_t ovl = (n < rem) ? n : rem;
            if ((min_asm && ovl < min_asm) || (max_asm && ovl > max_asm)) continue;
            uint32_t matches = 0, n_cols = 0;
            PEAR_COUNT_MATCH_N_FN(r1_seq, r2_seq + shift, ovl, &matches, &n_cols);
            uint32_t mm = ovl - matches - n_cols;
            int64_t ub;
            if (is_noq) {
                ub = ((int64_t)matches - (int64_t)mm) * SCALE + (int64_t)n_cols * n_val;
            } else {
                uint32_t high_mm = (mm > low_q_cnt) ? (mm - low_q_cnt) : 0u;
                ub = (int64_t)matches * SCALE + (int64_t)n_cols * n_val - (int64_t)high_mm * HIGH_MM_PEN;
            }
            cands[n_cands].pos1 = 0;
            cands[n_cands].pos2 = shift;
            cands[n_cands].ovl = ovl;
            cands[n_cands].ub = ub;
            if (ub > max_ub) { max_ub = ub; seed_idx = n_cands; }
            n_cands++;
        }
    }

    if (n_cands == 0) {
        if (cands != stack_cands) free(cands);
        return;
    }

    uint32_t best_idx = seed_idx;
    int64_t best_score;

    if (is_noq) {
        best_score = max_ub;
        best_idx = seed_idx;
    } else if (!has_n) {
        const PearCandOff *sc = &cands[seed_idx];
        best_score = pear_eval_exact_score_no_n(r1_seq + sc->pos1, r1_qual + sc->pos1,
                                                r2_seq + sc->pos2, r2_qual + sc->pos2,
                                                sc->ovl,
                                                cfg->score_match_lut, cfg->score_mismatch_lut);
        best_idx = seed_idx;
        for (uint32_t i = 0; i < n_cands; ++i) {
            if (i == seed_idx) continue;
            if (cands[i].ub < best_score) continue;
            if (cands[i].ub == best_score && i > best_idx) continue;
            int64_t s = pear_eval_exact_score_no_n(r1_seq + cands[i].pos1, r1_qual + cands[i].pos1,
                                                   r2_seq + cands[i].pos2, r2_qual + cands[i].pos2,
                                                   cands[i].ovl,
                                                   cfg->score_match_lut, cfg->score_mismatch_lut);
            if (s > best_score || (s == best_score && i < best_idx)) {
                best_score = s;
                best_idx = i;
            }
        }
    } else {
        const PearCandOff *sc = &cands[seed_idx];
        best_score = pear_eval_exact_score_n(r1_seq + sc->pos1, r1_qual + sc->pos1,
                                             r2_seq + sc->pos2, r2_qual + sc->pos2,
                                             sc->ovl,
                                             cfg->score_match_lut, cfg->score_mismatch_lut,
                                             cfg->score_n_val);
        best_idx = seed_idx;
        for (uint32_t i = 0; i < n_cands; ++i) {
            if (i == seed_idx) continue;
            if (cands[i].ub < best_score) continue;
            if (cands[i].ub == best_score && i > best_idx) continue;
            int64_t s = pear_eval_exact_score_n(r1_seq + cands[i].pos1, r1_qual + cands[i].pos1,
                                                r2_seq + cands[i].pos2, r2_qual + cands[i].pos2,
                                                cands[i].ovl,
                                                cfg->score_match_lut, cfg->score_mismatch_lut,
                                                cfg->score_n_val);
            if (s > best_score || (s == best_score && i < best_idx)) {
                best_score = s;
                best_idx = i;
            }
        }
    }

    PearCandOff winner = cands[best_idx];
    if (cands != stack_cands) free(cands);

    int32_t passed = (best_score > 0) ? 1 : 0;
    if (cfg->p_test_enabled) {
        int64_t best_oes;
        if (cfg->score_method == 1) {
            best_oes = best_score;
        } else if (!has_n) {
            best_oes = pear_eval_exact_score_no_n(r1_seq + winner.pos1, r1_qual + winner.pos1,
                                                 r2_seq + winner.pos2, r2_qual + winner.pos2,
                                                 winner.ovl,
                                                 cfg->oes_match_lut, cfg->oes_mismatch_lut);
        } else {
            best_oes = pear_eval_exact_score_n(r1_seq + winner.pos1, r1_qual + winner.pos1,
                                               r2_seq + winner.pos2, r2_qual + winner.pos2,
                                               winner.ovl,
                                               cfg->oes_match_lut, cfg->oes_mismatch_lut,
                                               cfg->oes_n_val);
        }
        uint32_t l_min = (cfg->test_method == 2) ? winner.ovl : min_ovl;
        if ((int32_t)l_min >= cfg->crit_len) {
            l_min = (uint32_t)(cfg->crit_len - 1);
        }
        int64_t crit = cfg->oes_crit_scaled[l_min];
        passed = (best_oes > crit) ? 1 : 0;
    }

    out->best_pos1 = (int32_t)winner.pos1;
    out->best_pos2 = (int32_t)winner.pos2;
    out->best_ovl = (int32_t)winner.ovl;
    out->assembled = passed;
}

#endif /* PEAR_SIMD_ALIGN_IMPL_H */
