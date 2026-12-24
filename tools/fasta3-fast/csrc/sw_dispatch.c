#include "sw_simd.h"
#include <stdlib.h>
#include <string.h>

static void *aligned_alloc_64(size_t bytes) {
    void *ptr = NULL;
    size_t sz = (bytes + 63u) & ~(size_t)63u;
    if (sz == 0) sz = 64;
    if (posix_memalign(&ptr, 64, sz) != 0) return NULL;
    memset(ptr, 0, sz);
    return ptr;
}

int fasta3_detect_simd(void) {
#if defined(__x86_64__) || defined(_M_X64)
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx512f") &&
        __builtin_cpu_supports("avx512bw") &&
        __builtin_cpu_supports("avx512vl")) {
        return FASTA3_SIMD_AVX512;
    }
    if (__builtin_cpu_supports("avx2")) {
        return FASTA3_SIMD_AVX2;
    }
#endif
    return FASTA3_SIMD_SCALAR;
}

Fasta3SwProfile *fasta3_sw_profile_create(
    const uint8_t *q, int32_t qlen,
    const int8_t *mat, int32_t alpha_size,
    int32_t gap_first, int32_t gap_ext,
    int32_t simd_mode)
{
    Fasta3SwProfile *p = (Fasta3SwProfile *)calloc(1, sizeof(Fasta3SwProfile));
    if (!p) return NULL;

    int32_t min_sc = 0, max_sc = 0;
    for (int32_t i = 0; i < alpha_size * alpha_size; ++i) {
        if (mat[i] < min_sc) min_sc = mat[i];
        if (mat[i] > max_sc) max_sc = mat[i];
    }

    p->qlen = qlen;
    p->alpha_size = alpha_size;
    p->gap_first = gap_first;
    p->gap_ext = gap_ext;
    p->bias = -min_sc;
    p->max_score = max_sc;
    p->u8_limit = 255 - (max_sc + p->bias);
    if (p->u8_limit < 0) p->u8_limit = 0;
    p->i16_limit = 32767 - max_sc;
    p->q_raw = q;
    p->mat = mat;

    /* Fall back to scalar if gap_ext > gap_first or negative gaps or tiny query */
    int32_t mode = simd_mode;
    if (gap_first < 0 || gap_ext < 0 || gap_ext > gap_first || qlen <= 0) {
        mode = FASTA3_SIMD_SCALAR;
    }
#if !(defined(__x86_64__) || defined(_M_X64))
    mode = FASTA3_SIMD_SCALAR;
#endif
    p->simd_mode = mode;

    if (mode == FASTA3_SIMD_AVX512) {
        p->lanes_u8 = 64;
        p->lanes_i16 = 32;
    } else if (mode == FASTA3_SIMD_AVX2) {
        p->lanes_u8 = 32;
        p->lanes_i16 = 16;
    } else {
        p->lanes_u8 = 1;
        p->lanes_i16 = 1;
        return p;
    }

    p->seg_len_u8 = (qlen + p->lanes_u8 - 1) / p->lanes_u8;
    p->seg_len_i16 = (qlen + p->lanes_i16 - 1) / p->lanes_i16;

    size_t u8_elems = (size_t)alpha_size * (size_t)p->seg_len_u8 * (size_t)p->lanes_u8;
    size_t i16_elems = (size_t)alpha_size * (size_t)p->seg_len_i16 * (size_t)p->lanes_i16;
    p->prof_u8 = (uint8_t *)aligned_alloc_64(u8_elems * sizeof(uint8_t));
    p->prof_i16 = (int16_t *)aligned_alloc_64(i16_elems * sizeof(int16_t));
    if (!p->prof_u8 || !p->prof_i16) {
        fasta3_sw_profile_free(p);
        return NULL;
    }

    int32_t bias = p->bias;
    for (int32_t sym = 0; sym < alpha_size; ++sym) {
        const int8_t *row = mat + (size_t)sym * (size_t)alpha_size;
        uint8_t *dst8 = p->prof_u8 + (size_t)sym * (size_t)p->seg_len_u8 * (size_t)p->lanes_u8;
        for (int32_t seg = 0; seg < p->seg_len_u8; ++seg) {
            for (int32_t lane = 0; lane < p->lanes_u8; ++lane) {
                int32_t qpos = lane * p->seg_len_u8 + seg;
                uint8_t val = 0; /* padded positions: -bias (safe, <= 0) */
                if (qpos < qlen) {
                    int32_t sc = (int32_t)row[q[qpos]] + bias;
                    if (sc < 0) sc = 0;
                    if (sc > 255) sc = 255;
                    val = (uint8_t)sc;
                }
                dst8[(size_t)seg * (size_t)p->lanes_u8 + (size_t)lane] = val;
            }
        }

        int16_t *dst16 = p->prof_i16 + (size_t)sym * (size_t)p->seg_len_i16 * (size_t)p->lanes_i16;
        for (int32_t seg = 0; seg < p->seg_len_i16; ++seg) {
            for (int32_t lane = 0; lane < p->lanes_i16; ++lane) {
                int32_t qpos = lane * p->seg_len_i16 + seg;
                int16_t val = (int16_t)(-bias); /* padded positions: min_score <= 0 */
                if (qpos < qlen) {
                    val = (int16_t)row[q[qpos]];
                }
                dst16[(size_t)seg * (size_t)p->lanes_i16 + (size_t)lane] = val;
            }
        }
    }

    return p;
}

void fasta3_sw_profile_free(Fasta3SwProfile *p) {
    if (!p) return;
    free(p->prof_u8);
    free(p->prof_i16);
    free(p);
}

void fasta3_sw_score_batch(
    const Fasta3SwProfile *p,
    const uint8_t *t_concat,
    const uint64_t *t_offsets,
    const uint32_t *t_lens,
    size_t n_targets,
    int32_t *out_scores)
{
    if (!p || n_targets == 0) return;

    int32_t qlen = p->qlen;
    if (qlen <= 0) {
        memset(out_scores, 0, n_targets * sizeof(int32_t));
        return;
    }

    size_t scalar_bytes = (size_t)(2 * qlen + 16) * sizeof(int32_t);
    size_t vec_bytes = 0;
    if (p->simd_mode == FASTA3_SIMD_AVX512) {
        size_t b8 = (size_t)3 * (size_t)p->seg_len_u8 * 64u;
        size_t b16 = (size_t)3 * (size_t)p->seg_len_i16 * 64u;
        vec_bytes = (b8 > b16) ? b8 : b16;
    } else if (p->simd_mode == FASTA3_SIMD_AVX2) {
        size_t b8 = (size_t)3 * (size_t)p->seg_len_u8 * 32u;
        size_t b16 = (size_t)3 * (size_t)p->seg_len_i16 * 32u;
        vec_bytes = (b8 > b16) ? b8 : b16;
    }
    size_t ws_bytes = (vec_bytes > scalar_bytes) ? vec_bytes : scalar_bytes;
    void *ws = aligned_alloc_64(ws_bytes);
    if (!ws) return;

    int use_u8 = (p->gap_first <= 255 && p->gap_ext <= 255 && p->u8_limit > 0);
    int use_i16 = (p->gap_first <= 32000 && p->gap_ext <= 32000 && p->i16_limit > 0);

    for (size_t idx = 0; idx < n_targets; ++idx) {
        int32_t tlen = (int32_t)t_lens[idx];
        if (tlen <= 0) {
            out_scores[idx] = 0;
            continue;
        }
        const uint8_t *t = t_concat + t_offsets[idx];
        int32_t sc = -1;

#if defined(__x86_64__) || defined(_M_X64)
        if (p->simd_mode == FASTA3_SIMD_AVX512) {
            if (use_u8) {
                sc = fasta3_sw_avx512_u8(p, t, tlen, ws);
            }
            if (sc < 0 && use_i16) {
                sc = fasta3_sw_avx512_i16(p, t, tlen, ws);
            }
        } else if (p->simd_mode == FASTA3_SIMD_AVX2) {
            if (use_u8) {
                sc = fasta3_sw_avx2_u8(p, t, tlen, ws);
            }
            if (sc < 0 && use_i16) {
                sc = fasta3_sw_avx2_i16(p, t, tlen, ws);
            }
        }
#endif
        if (sc < 0) {
            sc = fasta3_sw_scalar(
                p->q_raw, qlen, t, tlen,
                p->mat, p->alpha_size,
                p->gap_first, p->gap_ext,
                (int32_t *)ws);
        }
        out_scores[idx] = sc;
    }

    free(ws);
}
