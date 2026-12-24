#include "hmmbuild_kern.h"

#include <immintrin.h>
#include <stddef.h>
#include <stdint.h>

#if defined(__x86_64__) || defined(_M_X64)
static uint64_t read_xcr0(void) {
    uint32_t eax = 0, edx = 0;
    __asm__ __volatile__("xgetbv" : "=a"(eax), "=d"(edx) : "c"(0));
    return ((uint64_t)edx << 32) | eax;
}

static void cpuid_ex(uint32_t leaf, uint32_t subleaf, uint32_t out[4]) {
    __asm__ __volatile__("cpuid"
                         : "=a"(out[0]), "=b"(out[1]), "=c"(out[2]), "=d"(out[3])
                         : "a"(leaf), "c"(subleaf));
}

int hmm_cpu_simd_level(void) {
    uint32_t r[4] = {0, 0, 0, 0};
    cpuid_ex(0, 0, r);
    uint32_t max_leaf = r[0];
    if (max_leaf < 7) {
        return HMM_SIMD_SCALAR;
    }

    cpuid_ex(1, 0, r);
    int osxsave = (int)((r[2] >> 27) & 1u);
    int avx     = (int)((r[2] >> 28) & 1u);
    int fma     = (int)((r[2] >> 12) & 1u);
    if (!osxsave || !avx) {
        return HMM_SIMD_SCALAR;
    }
    uint64_t xcr0 = read_xcr0();
    int ymm_ok = ((xcr0 & 0x6u) == 0x6u);
    int zmm_ok = ((xcr0 & 0xE6u) == 0xE6u);

    cpuid_ex(7, 0, r);
    int avx2    = (int)((r[1] >> 5) & 1u);
    int avx512f = (int)((r[1] >> 16) & 1u);
    int avx512bw = (int)((r[1] >> 30) & 1u);

    if (zmm_ok && avx512f && avx512bw) {
        return HMM_SIMD_AVX512;
    }
    if (ymm_ok && avx2 && fma) {
        return HMM_SIMD_AVX2;
    }
    return HMM_SIMD_SCALAR;
}
#else
int hmm_cpu_simd_level(void) {
    return HMM_SIMD_SCALAR;
}
#endif

int hmm_resolve_simd(int requested) {
    int cap = hmm_cpu_simd_level();
    if (requested == HMM_SIMD_AUTO) {
        return cap;
    }
    if (requested == HMM_SIMD_AVX512 && cap < HMM_SIMD_AVX512) {
        return cap;
    }
    if (requested == HMM_SIMD_AVX2 && cap < HMM_SIMD_AVX2) {
        return cap;
    }
    if (requested < HMM_SIMD_SCALAR || requested > HMM_SIMD_AVX512) {
        return cap;
    }
    return requested;
}

const char *hmm_simd_name(int level) {
    switch (level) {
        case HMM_SIMD_AVX512: return "avx512";
        case HMM_SIMD_AVX2:   return "avx2";
        default:              return "scalar";
    }
}

/* ---- Column symbol counting ---- */

static void col_count_scalar(const uint8_t *col, uint32_t *counts, int32_t nseq, int32_t k_alpha) {
    for (int32_t i = 0; i < k_alpha + 1; ++i) {
        counts[i] = 0u;
    }
    for (int32_t i = 0; i < nseq; ++i) {
        uint8_t c = col[i];
        int32_t idx = (c < (uint8_t)k_alpha) ? (int32_t)c : k_alpha;
        counts[idx] += 1u;
    }
}

void hmm_col_count(
    const uint8_t *col,
    uint32_t *counts,
    int32_t nseq,
    int32_t k_alpha,
    int32_t simd_level
) {
    (void)simd_level;
    col_count_scalar(col, counts, nseq, k_alpha);
}

/* ---- Henikoff weight accumulation ---- */

static void henikoff_scalar(
    const uint8_t *col,
    const float *score_lut,
    float *weights,
    int32_t nseq,
    int32_t k_alpha
) {
    for (int32_t i = 0; i < nseq; ++i) {
        uint8_t c = col[i];
        int32_t idx = (c < (uint8_t)k_alpha) ? (int32_t)c : k_alpha;
        weights[i] += score_lut[idx];
    }
}

#if defined(__x86_64__) || defined(_M_X64)
__attribute__((target("avx2")))
static void henikoff_avx2(
    const uint8_t *col,
    const float *score_lut,
    float *weights,
    int32_t nseq,
    int32_t k_alpha
) {
    int32_t i = 0;
    float tmp[8];
    for (; i + 8 <= nseq; i += 8) {
        for (int j = 0; j < 8; ++j) {
            uint8_t c = col[i + j];
            tmp[j] = score_lut[(c < (uint8_t)k_alpha) ? (int32_t)c : k_alpha];
        }
        __m256 w = _mm256_loadu_ps(weights + i);
        __m256 s = _mm256_loadu_ps(tmp);
        w = _mm256_add_ps(w, s);
        _mm256_storeu_ps(weights + i, w);
    }
    for (; i < nseq; ++i) {
        uint8_t c = col[i];
        weights[i] += score_lut[(c < (uint8_t)k_alpha) ? (int32_t)c : k_alpha];
    }
}

__attribute__((target("avx512f")))
static void henikoff_avx512(
    const uint8_t *col,
    const float *score_lut,
    float *weights,
    int32_t nseq,
    int32_t k_alpha
) {
    int32_t i = 0;
    float tmp[16];
    for (; i + 16 <= nseq; i += 16) {
        for (int j = 0; j < 16; ++j) {
            uint8_t c = col[i + j];
            tmp[j] = score_lut[(c < (uint8_t)k_alpha) ? (int32_t)c : k_alpha];
        }
        __m512 w = _mm512_loadu_ps(weights + i);
        __m512 s = _mm512_loadu_ps(tmp);
        w = _mm512_add_ps(w, s);
        _mm512_storeu_ps(weights + i, w);
    }
    for (; i < nseq; ++i) {
        uint8_t c = col[i];
        weights[i] += score_lut[(c < (uint8_t)k_alpha) ? (int32_t)c : k_alpha];
    }
}
#endif

void hmm_henikoff_col_accum(
    const uint8_t *col,
    const float *score_lut,
    float *weights,
    int32_t nseq,
    int32_t k_alpha,
    int32_t simd_level
) {
#if defined(__x86_64__) || defined(_M_X64)
    int eff = hmm_resolve_simd(simd_level);
    if (eff == HMM_SIMD_AVX512) {
        henikoff_avx512(col, score_lut, weights, nseq, k_alpha);
        return;
    }
    if (eff == HMM_SIMD_AVX2) {
        henikoff_avx2(col, score_lut, weights, nseq, k_alpha);
        return;
    }
#else
    (void)simd_level;
#endif
    henikoff_scalar(col, score_lut, weights, nseq, k_alpha);
}

/* ---- Single-row Plan 7 Viterbi M/I update ---- */

static void viterbi_mi_scalar(
    int32_t m_len,
    const float *m_prev,
    const float *i_prev,
    const float *d_prev,
    const float *t_mm,
    const float *t_im,
    const float *t_dm,
    const float *t_mi,
    const float *t_ii,
    const float *emit_m,
    const float *emit_i,
    float entry_bias,
    float *m_curr,
    float *i_curr,
    uint8_t *tb_m,
    uint8_t *tb_i
) {
    for (int32_t k = 1; k <= m_len; ++k) {
        float sm = m_prev[k - 1] + t_mm[k - 1];
        float si = i_prev[k - 1] + t_im[k - 1];
        float sd = d_prev[k - 1] + t_dm[k - 1];

        float best = sm;
        uint8_t src = 0u;
        if (si > best) {
            best = si;
            src = 1u;
        }
        if (sd > best) {
            best = sd;
            src = 2u;
        }
        if (entry_bias > best) {
            best = entry_bias;
            src = 3u;
        }
        m_curr[k] = best + emit_m[k];
        tb_m[k] = src;

        float im = m_prev[k] + t_mi[k];
        float ii = i_prev[k] + t_ii[k];
        if (ii > im) {
            i_curr[k] = ii + emit_i[k];
            tb_i[k] = 1u;
        } else {
            i_curr[k] = im + emit_i[k];
            tb_i[k] = 0u;
        }
    }
}

#if defined(__x86_64__) || defined(_M_X64)
__attribute__((target("avx2")))
static void viterbi_mi_avx2(
    int32_t m_len,
    const float *m_prev,
    const float *i_prev,
    const float *d_prev,
    const float *t_mm,
    const float *t_im,
    const float *t_dm,
    const float *t_mi,
    const float *t_ii,
    const float *emit_m,
    const float *emit_i,
    float entry_bias,
    float *m_curr,
    float *i_curr,
    uint8_t *tb_m,
    uint8_t *tb_i
) {
    const __m256 v_entry = _mm256_set1_ps(entry_bias);
    const __m256i v_one  = _mm256_set1_epi32(1);
    const __m256i v_two  = _mm256_set1_epi32(2);
    const __m256i v_thr  = _mm256_set1_epi32(3);

    int32_t k = 1;
    for (; k + 8 <= m_len + 1; k += 8) {
        __m256 sm = _mm256_add_ps(_mm256_loadu_ps(m_prev + k - 1), _mm256_loadu_ps(t_mm + k - 1));
        __m256 si = _mm256_add_ps(_mm256_loadu_ps(i_prev + k - 1), _mm256_loadu_ps(t_im + k - 1));
        __m256 sd = _mm256_add_ps(_mm256_loadu_ps(d_prev + k - 1), _mm256_loadu_ps(t_dm + k - 1));

        __m256 best = sm;
        __m256i src = _mm256_setzero_si256();

        __m256 m_i = _mm256_cmp_ps(si, best, _CMP_GT_OQ);
        best = _mm256_blendv_ps(best, si, m_i);
        src  = _mm256_blendv_epi8(src, v_one, _mm256_castps_si256(m_i));

        __m256 m_d = _mm256_cmp_ps(sd, best, _CMP_GT_OQ);
        best = _mm256_blendv_ps(best, sd, m_d);
        src  = _mm256_blendv_epi8(src, v_two, _mm256_castps_si256(m_d));

        __m256 m_e = _mm256_cmp_ps(v_entry, best, _CMP_GT_OQ);
        best = _mm256_blendv_ps(best, v_entry, m_e);
        src  = _mm256_blendv_epi8(src, v_thr, _mm256_castps_si256(m_e));

        __m256 mc = _mm256_add_ps(best, _mm256_loadu_ps(emit_m + k));
        _mm256_storeu_ps(m_curr + k, mc);

        int32_t src_buf[8];
        _mm256_storeu_si256((__m256i *)src_buf, src);
        for (int j = 0; j < 8; ++j) {
            tb_m[k + j] = (uint8_t)src_buf[j];
        }

        __m256 im = _mm256_add_ps(_mm256_loadu_ps(m_prev + k), _mm256_loadu_ps(t_mi + k));
        __m256 ii = _mm256_add_ps(_mm256_loadu_ps(i_prev + k), _mm256_loadu_ps(t_ii + k));
        __m256 m_ii = _mm256_cmp_ps(ii, im, _CMP_GT_OQ);
        __m256 ibest = _mm256_blendv_ps(im, ii, m_ii);
        __m256 ic = _mm256_add_ps(ibest, _mm256_loadu_ps(emit_i + k));
        _mm256_storeu_ps(i_curr + k, ic);

        int32_t isrc_buf[8];
        __m256i isrc = _mm256_blendv_epi8(_mm256_setzero_si256(), v_one, _mm256_castps_si256(m_ii));
        _mm256_storeu_si256((__m256i *)isrc_buf, isrc);
        for (int j = 0; j < 8; ++j) {
            tb_i[k + j] = (uint8_t)isrc_buf[j];
        }
    }

    for (; k <= m_len; ++k) {
        float sm = m_prev[k - 1] + t_mm[k - 1];
        float si = i_prev[k - 1] + t_im[k - 1];
        float sd = d_prev[k - 1] + t_dm[k - 1];
        float best = sm;
        uint8_t src = 0u;
        if (si > best) { best = si; src = 1u; }
        if (sd > best) { best = sd; src = 2u; }
        if (entry_bias > best) { best = entry_bias; src = 3u; }
        m_curr[k] = best + emit_m[k];
        tb_m[k] = src;

        float im = m_prev[k] + t_mi[k];
        float ii = i_prev[k] + t_ii[k];
        if (ii > im) { i_curr[k] = ii + emit_i[k]; tb_i[k] = 1u; }
        else         { i_curr[k] = im + emit_i[k]; tb_i[k] = 0u; }
    }
}

__attribute__((target("avx512f")))
static void viterbi_mi_avx512(
    int32_t m_len,
    const float *m_prev,
    const float *i_prev,
    const float *d_prev,
    const float *t_mm,
    const float *t_im,
    const float *t_dm,
    const float *t_mi,
    const float *t_ii,
    const float *emit_m,
    const float *emit_i,
    float entry_bias,
    float *m_curr,
    float *i_curr,
    uint8_t *tb_m,
    uint8_t *tb_i
) {
    const __m512 v_entry = _mm512_set1_ps(entry_bias);
    const __m512i v_one  = _mm512_set1_epi32(1);
    const __m512i v_two  = _mm512_set1_epi32(2);
    const __m512i v_thr  = _mm512_set1_epi32(3);

    int32_t k = 1;
    for (; k + 16 <= m_len + 1; k += 16) {
        __m512 sm = _mm512_add_ps(_mm512_loadu_ps(m_prev + k - 1), _mm512_loadu_ps(t_mm + k - 1));
        __m512 si = _mm512_add_ps(_mm512_loadu_ps(i_prev + k - 1), _mm512_loadu_ps(t_im + k - 1));
        __m512 sd = _mm512_add_ps(_mm512_loadu_ps(d_prev + k - 1), _mm512_loadu_ps(t_dm + k - 1));

        __m512 best = sm;
        __m512i src = _mm512_setzero_si512();

        __mmask16 m_i = _mm512_cmp_ps_mask(si, best, _CMP_GT_OQ);
        best = _mm512_mask_blend_ps(m_i, best, si);
        src  = _mm512_mask_blend_epi32(m_i, src, v_one);

        __mmask16 m_d = _mm512_cmp_ps_mask(sd, best, _CMP_GT_OQ);
        best = _mm512_mask_blend_ps(m_d, best, sd);
        src  = _mm512_mask_blend_epi32(m_d, src, v_two);

        __mmask16 m_e = _mm512_cmp_ps_mask(v_entry, best, _CMP_GT_OQ);
        best = _mm512_mask_blend_ps(m_e, best, v_entry);
        src  = _mm512_mask_blend_epi32(m_e, src, v_thr);

        __m512 mc = _mm512_add_ps(best, _mm512_loadu_ps(emit_m + k));
        _mm512_storeu_ps(m_curr + k, mc);

        int32_t src_buf[16];
        _mm512_storeu_si512((__m512i *)src_buf, src);
        for (int j = 0; j < 16; ++j) {
            tb_m[k + j] = (uint8_t)src_buf[j];
        }
    }

    int32_t ki = 1;
    for (; ki + 16 <= m_len + 1; ki += 16) {
        __m512 im = _mm512_add_ps(_mm512_loadu_ps(m_prev + ki), _mm512_loadu_ps(t_mi + ki));
        __m512 ii = _mm512_add_ps(_mm512_loadu_ps(i_prev + ki), _mm512_loadu_ps(t_ii + ki));
        __mmask16 m_ii = _mm512_cmp_ps_mask(ii, im, _CMP_GT_OQ);
        __m512 ibest = _mm512_mask_blend_ps(m_ii, im, ii);
        __m512 ic = _mm512_add_ps(ibest, _mm512_loadu_ps(emit_i + ki));
        _mm512_storeu_ps(i_curr + ki, ic);

        int32_t isrc_buf[16];
        __m512i isrc = _mm512_mask_blend_epi32(m_ii, _mm512_setzero_si512(), v_one);
        _mm512_storeu_si512((__m512i *)isrc_buf, isrc);
        for (int j = 0; j < 16; ++j) {
            tb_i[ki + j] = (uint8_t)isrc_buf[j];
        }
    }

    for (; k <= m_len; ++k) {
        float sm = m_prev[k - 1] + t_mm[k - 1];
        float si = i_prev[k - 1] + t_im[k - 1];
        float sd = d_prev[k - 1] + t_dm[k - 1];
        float best = sm;
        uint8_t src = 0u;
        if (si > best) { best = si; src = 1u; }
        if (sd > best) { best = sd; src = 2u; }
        if (entry_bias > best) { best = entry_bias; src = 3u; }
        m_curr[k] = best + emit_m[k];
        tb_m[k] = src;

        float im = m_prev[k] + t_mi[k];
        float ii = i_prev[k] + t_ii[k];
        if (ii > im) { i_curr[k] = ii + emit_i[k]; tb_i[k] = 1u; }
        else         { i_curr[k] = im + emit_i[k]; tb_i[k] = 0u; }
    }
}
#endif

void hmm_viterbi_mi_row(
    int32_t m_len,
    const float *m_prev,
    const float *i_prev,
    const float *d_prev,
    const float *t_mm,
    const float *t_im,
    const float *t_dm,
    const float *t_mi,
    const float *t_ii,
    const float *emit_m,
    const float *emit_i,
    float entry_bias,
    float *m_curr,
    float *i_curr,
    uint8_t *tb_m,
    uint8_t *tb_i,
    int32_t simd_level
) {
#if defined(__x86_64__) || defined(_M_X64)
    int eff = hmm_resolve_simd(simd_level);
    if (eff == HMM_SIMD_AVX512) {
        viterbi_mi_avx512(m_len, m_prev, i_prev, d_prev, t_mm, t_im, t_dm, t_mi, t_ii, emit_m, emit_i, entry_bias, m_curr, i_curr, tb_m, tb_i);
        return;
    }
    if (eff == HMM_SIMD_AVX2) {
        viterbi_mi_avx2(m_len, m_prev, i_prev, d_prev, t_mm, t_im, t_dm, t_mi, t_ii, emit_m, emit_i, entry_bias, m_curr, i_curr, tb_m, tb_i);
        return;
    }
#else
    (void)simd_level;
#endif
    viterbi_mi_scalar(m_len, m_prev, i_prev, d_prev, t_mm, t_im, t_dm, t_mi, t_ii, emit_m, emit_i, entry_bias, m_curr, i_curr, tb_m, tb_i);
}
