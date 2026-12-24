#include "simd_kernels.h"

#include <stdlib.h>

#if defined(__x86_64__) || defined(_M_X64)
#include <cpuid.h>
#endif

typedef void (*CountMatchNFn)(const uint8_t *, const uint8_t *, size_t, uint32_t *, uint32_t *);
typedef void (*CountBasesFn)(const uint8_t *, size_t, uint64_t[5]);

static int32_t g_active_mode = PEAR_SIMD_SCALAR;
static CountMatchNFn g_count_match_n = pear_simd_count_match_n_scalar;
static CountBasesFn g_count_bases = pear_simd_count_bases_scalar;

#if defined(__x86_64__) || defined(_M_X64)
static uint64_t read_xcr0(void) {
    uint32_t eax = 0, edx = 0;
    __asm__ __volatile__("xgetbv" : "=a"(eax), "=d"(edx) : "c"(0));
    return ((uint64_t)edx << 32) | eax;
}

static int32_t detect_best_x86_simd(void) {
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (!__get_cpuid(1, &eax, &ebx, &ecx, &edx)) {
        return PEAR_SIMD_SCALAR;
    }
    int has_osxsave = (ecx & (1u << 27)) != 0;
    int has_avx = (ecx & (1u << 28)) != 0;
    if (!has_osxsave || !has_avx) {
        return PEAR_SIMD_SCALAR;
    }
    uint64_t xcr0 = read_xcr0();
    int os_avx = ((xcr0 & 0x6u) == 0x6u);
    int os_avx512 = ((xcr0 & 0xE6u) == 0xE6u);
    if (!os_avx) {
        return PEAR_SIMD_SCALAR;
    }

    unsigned int max_leaf = __get_cpuid_max(0, NULL);
    if (max_leaf < 7) {
        return PEAR_SIMD_SCALAR;
    }
    __cpuid_count(7, 0, eax, ebx, ecx, edx);
    int has_avx2 = (ebx & (1u << 5)) != 0;
    int has_avx512f = (ebx & (1u << 16)) != 0;
    int has_avx512bw = (ebx & (1u << 30)) != 0;
    int has_avx512vl = (ebx & (1u << 31)) != 0;

    if (os_avx512 && has_avx512f && has_avx512bw && has_avx512vl) {
        return PEAR_SIMD_AVX512;
    }
    if (has_avx2) {
        return PEAR_SIMD_AVX2;
    }
    return PEAR_SIMD_SCALAR;
}
#endif

int32_t pear_simd_init(int32_t requested_mode) {
#if defined(__x86_64__) || defined(_M_X64)
    int32_t hw = detect_best_x86_simd();
#else
    int32_t hw = PEAR_SIMD_SCALAR;
#endif
    int32_t chosen = hw;
    if (requested_mode == PEAR_SIMD_SCALAR) {
        chosen = PEAR_SIMD_SCALAR;
    } else if (requested_mode == PEAR_SIMD_AVX2) {
        chosen = (hw >= PEAR_SIMD_AVX2) ? PEAR_SIMD_AVX2 : hw;
    } else if (requested_mode == PEAR_SIMD_AVX512) {
        chosen = (hw >= PEAR_SIMD_AVX512) ? PEAR_SIMD_AVX512 : hw;
    }

    g_active_mode = chosen;
#if defined(__x86_64__) || defined(_M_X64)
    if (chosen == PEAR_SIMD_AVX512) {
        g_count_match_n = pear_simd_count_match_n_avx512;
        g_count_bases = pear_simd_count_bases_avx512;
    } else if (chosen == PEAR_SIMD_AVX2) {
        g_count_match_n = pear_simd_count_match_n_avx2;
        g_count_bases = pear_simd_count_bases_avx2;
    } else {
        g_count_match_n = pear_simd_count_match_n_scalar;
        g_count_bases = pear_simd_count_bases_scalar;
    }
#else
    g_count_match_n = pear_simd_count_match_n_scalar;
    g_count_bases = pear_simd_count_bases_scalar;
#endif
    return chosen;
}

int32_t pear_simd_active_mode(void) {
    return g_active_mode;
}

void pear_simd_count_bases(const uint8_t *seq, size_t len, uint64_t counts[5]) {
    g_count_bases(seq, len, counts);
}

static inline int64_t eval_exact_score(const uint8_t *a, const uint8_t *qa,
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
            if (ca == cb) {
                acc += (int64_t)match_lut[idx];
            } else {
                acc += (int64_t)mismatch_lut[idx];
            }
        }
    }
    return acc;
}

typedef struct {
    uint32_t pos1;
    uint32_t pos2;
    uint32_t ovl;
    int64_t ub;
} CandOff;

void pear_simd_align_pair(const uint8_t *r1_seq, const uint8_t *r1_qual, uint32_t n,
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

    /* Count bases with Q < 15 in R1 and R2 for provably exact upper bound */
    uint32_t low_q_cnt = 0;
    if (cfg->score_method != 3) {
        for (uint32_t i = 0; i < n; ++i) {
            low_q_cnt += (r1_qual[i] < 15u);
        }
        for (uint32_t i = 0; i < m; ++i) {
            low_q_cnt += (r2_qual[i] < 15u);
        }
    }

    CandOff stack_cands[1024];
    CandOff *cands = stack_cands;
    if (total_cap > 1024u) {
        cands = (CandOff *)malloc((size_t)total_cap * sizeof(CandOff));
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

    /* 1. Normal overlaps: ovl = min_ovl .. min(n, m), pos1 = n - ovl, pos2 = 0, alen = n + m - ovl */
    for (uint32_t ovl = min_ovl; ovl <= max_normal; ++ovl) {
        uint32_t alen = n + m - ovl;
        if ((min_asm && alen < min_asm) || (max_asm && alen > max_asm)) {
            continue;
        }
        uint32_t pos1 = n - ovl;
        uint32_t matches = 0, n_cols = 0;
        g_count_match_n(r1_seq + pos1, r2_seq, ovl, &matches, &n_cols);
        uint32_t mm = ovl - matches - n_cols;
        int64_t ub;
        if (cfg->score_method == 3) {
            ub = ((int64_t)matches - (int64_t)mm) * SCALE + (int64_t)n_cols * n_val;
        } else {
            uint32_t high_mm = (mm > low_q_cnt) ? (mm - low_q_cnt) : 0u;
            ub = (int64_t)matches * SCALE + (int64_t)n_cols * n_val - (int64_t)high_mm * HIGH_MM_PEN;
        }
        cands[n_cands].pos1 = pos1;
        cands[n_cands].pos2 = 0;
        cands[n_cands].ovl = ovl;
        cands[n_cands].ub = ub;
        if (ub > max_ub) {
            max_ub = ub;
            seed_idx = n_cands;
        }
        n_cands++;
    }

    /* 2. Read-through overlaps: shift = 1 .. (m - min_ovl), pos1 = 0, pos2 = shift, ovl = min(n, m - shift), alen = ovl */
    for (uint32_t shift = 1u; shift + min_ovl <= m; ++shift) {
        uint32_t rem = m - shift;
        uint32_t ovl = (n < rem) ? n : rem;
        uint32_t alen = ovl;
        if ((min_asm && alen < min_asm) || (max_asm && alen > max_asm)) {
            continue;
        }
        uint32_t matches = 0, n_cols = 0;
        g_count_match_n(r1_seq, r2_seq + shift, ovl, &matches, &n_cols);
        uint32_t mm = ovl - matches - n_cols;
        int64_t ub;
        if (cfg->score_method == 3) {
            ub = ((int64_t)matches - (int64_t)mm) * SCALE + (int64_t)n_cols * n_val;
        } else {
            uint32_t high_mm = (mm > low_q_cnt) ? (mm - low_q_cnt) : 0u;
            ub = (int64_t)matches * SCALE + (int64_t)n_cols * n_val - (int64_t)high_mm * HIGH_MM_PEN;
        }
        cands[n_cands].pos1 = 0;
        cands[n_cands].pos2 = shift;
        cands[n_cands].ovl = ovl;
        cands[n_cands].ub = ub;
        if (ub > max_ub) {
            max_ub = ub;
            seed_idx = n_cands;
        }
        n_cands++;
    }

    if (n_cands == 0) {
        if (cands != stack_cands) free(cands);
        return;
    }

    uint32_t best_idx = seed_idx;
    int64_t best_score;

    if (cfg->score_method == 3) {
        /* ub IS already the exact score; canonical first-max tie-break */
        best_score = max_ub;
        best_idx = seed_idx;
    } else {
        /* Seed with max_ub candidate so 99%+ of random offsets are pruned */
        const CandOff *sc = &cands[seed_idx];
        best_score = eval_exact_score(r1_seq + sc->pos1, r1_qual + sc->pos1,
                                      r2_seq + sc->pos2, r2_qual + sc->pos2,
                                      sc->ovl,
                                      cfg->score_match_lut, cfg->score_mismatch_lut,
                                      cfg->score_n_val);
        best_idx = seed_idx;

        for (uint32_t i = 0; i < n_cands; ++i) {
            if (i == seed_idx) continue;
            if (cands[i].ub < best_score) continue;
            if (cands[i].ub == best_score && i > best_idx) continue;
            int64_t s = eval_exact_score(r1_seq + cands[i].pos1, r1_qual + cands[i].pos1,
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

    CandOff winner = cands[best_idx];
    if (cands != stack_cands) free(cands);

    /* Statistical test using OES of the winning alignment */
    int32_t passed = (best_score > 0) ? 1 : 0;
    if (cfg->p_test_enabled) {
        int64_t best_oes;
        if (cfg->score_method == 1) {
            best_oes = best_score;
        } else {
            best_oes = eval_exact_score(r1_seq + winner.pos1, r1_qual + winner.pos1,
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
