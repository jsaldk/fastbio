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

/* ---- Full-sequence fused Plan 7 local Viterbi DP ---- */

static HmmViterbiResult viterbi_dp_scalar(
    int32_t m_len,
    int32_t seq_len,
    const uint8_t *encoded_seq,
    int32_t k_alpha,
    const float *t_mm,
    const float *t_im,
    const float *t_dm,
    const float *t_mi,
    const float *t_ii,
    const float *t_md,
    const float *t_dd,
    const float *emit_m,
    const float *emit_i,
    float entry_bias,
    float *dp_buf,
    uint8_t *tb
) {
    const float neg_inf = -1.0e20f;
    const size_t stride = (size_t)m_len + 1u;

    float *m_prev = dp_buf;
    float *i_prev = dp_buf + stride;
    float *d_prev = dp_buf + 2u * stride;
    float *m_curr = dp_buf + 3u * stride;
    float *i_curr = dp_buf + 4u * stride;
    float *d_curr = dp_buf + 5u * stride;

    for (size_t k = 0; k < stride; ++k) {
        m_prev[k] = neg_inf;
        i_prev[k] = neg_inf;
        d_prev[k] = neg_inf;
    }

    float best_score = neg_inf;
    int32_t best_i = 0;
    int32_t best_k = 1;

    for (int32_t i = 1; i <= seq_len; ++i) {
        int32_t a = (int32_t)encoded_seq[i - 1];
        if (a > k_alpha) {
            a = k_alpha;
        }
        const float *em = emit_m + (size_t)a * stride;
        const float *ei = emit_i + (size_t)a * stride;
        uint8_t *tb_row = tb + (size_t)i * stride;

        m_curr[0] = neg_inf;
        i_curr[0] = neg_inf;
        d_curr[0] = neg_inf;

        float d_prev_k = neg_inf;
        for (int32_t k = 1; k <= m_len; ++k) {
            float sm = m_prev[k - 1] + t_mm[k - 1];
            float si = i_prev[k - 1] + t_im[k - 1];
            float sd = d_prev[k - 1] + t_dm[k - 1];

            float best = sm;
            uint8_t src = 0u;
            if (si > best) { best = si; src = 1u; }
            if (sd > best) { best = sd; src = 2u; }
            if (entry_bias > best) { best = entry_bias; src = 3u; }
            float mc = best + em[k];
            m_curr[k] = mc;

            float im = m_prev[k] + t_mi[k];
            float ii = i_prev[k] + t_ii[k];
            uint8_t isrc;
            if (ii > im) {
                i_curr[k] = ii + ei[k];
                isrc = 1u;
            } else {
                i_curr[k] = im + ei[k];
                isrc = 0u;
            }

            uint8_t code = (uint8_t)(src | (isrc << 2));
            if (k == 1) {
                d_prev_k = neg_inf;
                d_curr[1] = neg_inf;
            } else {
                float dm = m_curr[k - 1] + t_md[k - 1];
                float dd = d_prev_k + t_dd[k - 1];
                if (dd > dm) {
                    d_prev_k = dd;
                    code |= 8u;
                } else {
                    d_prev_k = dm;
                }
                d_curr[k] = d_prev_k;
            }
            tb_row[k] = code;

            if (mc > best_score) {
                best_score = mc;
                best_i = i;
                best_k = k;
            }
        }

        float *tmp;
        tmp = m_prev; m_prev = m_curr; m_curr = tmp;
        tmp = i_prev; i_prev = i_curr; i_curr = tmp;
        tmp = d_prev; d_prev = d_curr; d_curr = tmp;
    }

    HmmViterbiResult res;
    res.score = best_score;
    res.best_i = best_i;
    res.best_k = best_k;
    return res;
}

#if defined(__x86_64__) || defined(_M_X64)
__attribute__((target("avx2")))
static float hmax256_ps(__m256 v) {
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 m  = _mm_max_ps(lo, hi);
    __m128 s1 = _mm_movehl_ps(m, m);
    m = _mm_max_ps(m, s1);
    __m128 s2 = _mm_shuffle_ps(m, m, 1);
    m = _mm_max_ss(m, s2);
    return _mm_cvtss_f32(m);
}

__attribute__((target("avx2")))
static HmmViterbiResult viterbi_dp_avx2(
    int32_t m_len,
    int32_t seq_len,
    const uint8_t *encoded_seq,
    int32_t k_alpha,
    const float *t_mm,
    const float *t_im,
    const float *t_dm,
    const float *t_mi,
    const float *t_ii,
    const float *t_md,
    const float *t_dd,
    const float *emit_m,
    const float *emit_i,
    float entry_bias,
    float *dp_buf,
    uint8_t *tb
) {
    const float neg_inf = -1.0e20f;
    const size_t stride = (size_t)m_len + 1u;

    float *m_prev = dp_buf;
    float *i_prev = dp_buf + stride;
    float *d_prev = dp_buf + 2u * stride;
    float *m_curr = dp_buf + 3u * stride;
    float *i_curr = dp_buf + 4u * stride;
    float *d_curr = dp_buf + 5u * stride;

    for (size_t k = 0; k < stride; ++k) {
        m_prev[k] = neg_inf;
        i_prev[k] = neg_inf;
        d_prev[k] = neg_inf;
    }

    const __m256 v_entry = _mm256_set1_ps(entry_bias);
    const __m256 v_zero_f = _mm256_set1_ps(neg_inf);
    const __m256i v_zero = _mm256_setzero_si256();
    const __m256i v_one  = _mm256_set1_epi32(1);
    const __m256i v_two  = _mm256_set1_epi32(2);
    const __m256i v_thr  = _mm256_set1_epi32(3);
    const __m256i v_four = _mm256_set1_epi32(4);

    float best_score = neg_inf;
    int32_t best_i = 0;
    int32_t best_k = 1;

    for (int32_t i = 1; i <= seq_len; ++i) {
        int32_t a = (int32_t)encoded_seq[i - 1];
        if (a > k_alpha) {
            a = k_alpha;
        }
        const float *em = emit_m + (size_t)a * stride;
        const float *ei = emit_i + (size_t)a * stride;
        uint8_t *tb_row = tb + (size_t)i * stride;

        m_curr[0] = neg_inf;
        i_curr[0] = neg_inf;
        d_curr[0] = neg_inf;

        __m256 v_row_max = v_zero_f;
        int32_t k = 1;
        for (; k + 8 <= m_len + 1; k += 8) {
            __m256 sm = _mm256_add_ps(_mm256_loadu_ps(m_prev + k - 1), _mm256_loadu_ps(t_mm + k - 1));
            __m256 si = _mm256_add_ps(_mm256_loadu_ps(i_prev + k - 1), _mm256_loadu_ps(t_im + k - 1));
            __m256 sd = _mm256_add_ps(_mm256_loadu_ps(d_prev + k - 1), _mm256_loadu_ps(t_dm + k - 1));

            __m256 best = sm;
            __m256i src = v_zero;

            __m256 m_i = _mm256_cmp_ps(si, best, _CMP_GT_OQ);
            best = _mm256_blendv_ps(best, si, m_i);
            src  = _mm256_blendv_epi8(src, v_one, _mm256_castps_si256(m_i));

            __m256 m_d = _mm256_cmp_ps(sd, best, _CMP_GT_OQ);
            best = _mm256_blendv_ps(best, sd, m_d);
            src  = _mm256_blendv_epi8(src, v_two, _mm256_castps_si256(m_d));

            __m256 m_e = _mm256_cmp_ps(v_entry, best, _CMP_GT_OQ);
            best = _mm256_blendv_ps(best, v_entry, m_e);
            src  = _mm256_blendv_epi8(src, v_thr, _mm256_castps_si256(m_e));

            __m256 mc = _mm256_add_ps(best, _mm256_loadu_ps(em + k));
            _mm256_storeu_ps(m_curr + k, mc);
            v_row_max = _mm256_max_ps(v_row_max, mc);

            __m256 im = _mm256_add_ps(_mm256_loadu_ps(m_prev + k), _mm256_loadu_ps(t_mi + k));
            __m256 ii = _mm256_add_ps(_mm256_loadu_ps(i_prev + k), _mm256_loadu_ps(t_ii + k));
            __m256 m_ii = _mm256_cmp_ps(ii, im, _CMP_GT_OQ);
            __m256 ic = _mm256_add_ps(_mm256_blendv_ps(im, ii, m_ii), _mm256_loadu_ps(ei + k));
            _mm256_storeu_ps(i_curr + k, ic);

            __m256i isrc = _mm256_blendv_epi8(v_zero, v_four, _mm256_castps_si256(m_ii));
            __m256i packed = _mm256_or_si256(src, isrc);
            __m256i p16 = _mm256_packus_epi32(packed, packed);
            __m128i lo = _mm256_castsi256_si128(p16);
            __m128i hi = _mm256_extracti128_si256(p16, 1);
            __m128i p8 = _mm_packus_epi16(_mm_unpacklo_epi64(lo, hi), _mm_setzero_si128());
            _mm_storel_epi64((__m128i *)(tb_row + k), p8);
        }

        float row_max = hmax256_ps(v_row_max);
        for (; k <= m_len; ++k) {
            float sm = m_prev[k - 1] + t_mm[k - 1];
            float si = i_prev[k - 1] + t_im[k - 1];
            float sd = d_prev[k - 1] + t_dm[k - 1];
            float best = sm;
            uint8_t src = 0u;
            if (si > best) { best = si; src = 1u; }
            if (sd > best) { best = sd; src = 2u; }
            if (entry_bias > best) { best = entry_bias; src = 3u; }
            float mc = best + em[k];
            m_curr[k] = mc;
            if (mc > row_max) {
                row_max = mc;
            }

            float im = m_prev[k] + t_mi[k];
            float ii = i_prev[k] + t_ii[k];
            uint8_t isrc;
            if (ii > im) { i_curr[k] = ii + ei[k]; isrc = 4u; }
            else         { i_curr[k] = im + ei[k]; isrc = 0u; }
            tb_row[k] = (uint8_t)(src | isrc);
        }

        /* Exact lazy-F D-state pass:
         * 1. Compute D_md[k] = m_curr[k-1] + t_md[k-1] in AVX2 for k=2..m_len.
         * 2. Check if any D_md[k] + t_dd[k] > D_md[k+1].
         * 3. Only if so, propagate exact D->D updates and set tb bit 3.
         * Bit-exact with the serial recurrence (strict > tie-breaking favors M->D).
         */
        d_curr[1] = neg_inf;
        __m256 v_d_any = _mm256_setzero_ps();
        int32_t kd = 2;
        for (; kd + 8 <= m_len; kd += 8) {
            __m256 dm = _mm256_add_ps(_mm256_loadu_ps(m_curr + kd - 1), _mm256_loadu_ps(t_md + kd - 1));
            _mm256_storeu_ps(d_curr + kd, dm);
            __m256 dm_next = _mm256_add_ps(_mm256_loadu_ps(m_curr + kd), _mm256_loadu_ps(t_md + kd));
            __m256 dd_prop = _mm256_add_ps(dm, _mm256_loadu_ps(t_dd + kd));
            v_d_any = _mm256_or_ps(v_d_any, _mm256_cmp_ps(dd_prop, dm_next, _CMP_GT_OQ));
        }
        int any_d = _mm256_movemask_ps(v_d_any);
        for (; kd <= m_len; ++kd) {
            float dm = m_curr[kd - 1] + t_md[kd - 1];
            d_curr[kd] = dm;
            if (kd > 2 && d_curr[kd - 1] + t_dd[kd - 1] > dm) {
                any_d = 1;
            }
        }
        if (any_d) {
            float d_prev_k = d_curr[2];
            for (int32_t kp = 3; kp <= m_len; ++kp) {
                float dd = d_prev_k + t_dd[kp - 1];
                if (dd > d_curr[kp]) {
                    d_prev_k = dd;
                    d_curr[kp] = dd;
                    tb_row[kp] |= 8u;
                } else {
                    d_prev_k = d_curr[kp];
                }
            }
        }

        if (row_max > best_score) {
            for (int32_t kb = 1; kb <= m_len; ++kb) {
                if (m_curr[kb] > best_score) {
                    best_score = m_curr[kb];
                    best_i = i;
                    best_k = kb;
                }
            }
        }

        float *tmp;
        tmp = m_prev; m_prev = m_curr; m_curr = tmp;
        tmp = i_prev; i_prev = i_curr; i_curr = tmp;
        tmp = d_prev; d_prev = d_curr; d_curr = tmp;
    }

    HmmViterbiResult res;
    res.score = best_score;
    res.best_i = best_i;
    res.best_k = best_k;
    return res;
}

__attribute__((target("avx512f")))
static HmmViterbiResult viterbi_dp_avx512(
    int32_t m_len,
    int32_t seq_len,
    const uint8_t *encoded_seq,
    int32_t k_alpha,
    const float *t_mm,
    const float *t_im,
    const float *t_dm,
    const float *t_mi,
    const float *t_ii,
    const float *t_md,
    const float *t_dd,
    const float *emit_m,
    const float *emit_i,
    float entry_bias,
    float *dp_buf,
    uint8_t *tb
) {
    const float neg_inf = -1.0e20f;
    const size_t stride = (size_t)m_len + 1u;

    float *m_prev = dp_buf;
    float *i_prev = dp_buf + stride;
    float *d_prev = dp_buf + 2u * stride;
    float *m_curr = dp_buf + 3u * stride;
    float *i_curr = dp_buf + 4u * stride;
    float *d_curr = dp_buf + 5u * stride;

    for (size_t k = 0; k < stride; ++k) {
        m_prev[k] = neg_inf;
        i_prev[k] = neg_inf;
        d_prev[k] = neg_inf;
    }

    const __m512 v_entry  = _mm512_set1_ps(entry_bias);
    const __m512 v_neginf = _mm512_set1_ps(neg_inf);
    const __m512i v_zero  = _mm512_setzero_si512();
    const __m512i v_one   = _mm512_set1_epi32(1);
    const __m512i v_two   = _mm512_set1_epi32(2);
    const __m512i v_thr   = _mm512_set1_epi32(3);
    const __m512i v_four  = _mm512_set1_epi32(4);

    float best_score = neg_inf;
    int32_t best_i = 0;
    int32_t best_k = 1;

    for (int32_t i = 1; i <= seq_len; ++i) {
        int32_t a = (int32_t)encoded_seq[i - 1];
        if (a > k_alpha) {
            a = k_alpha;
        }
        const float *em = emit_m + (size_t)a * stride;
        const float *ei = emit_i + (size_t)a * stride;
        uint8_t *tb_row = tb + (size_t)i * stride;

        m_curr[0] = neg_inf;
        i_curr[0] = neg_inf;
        d_curr[0] = neg_inf;

        __m512 v_row_max = v_neginf;
        int32_t k = 1;
        for (; k + 16 <= m_len + 1; k += 16) {
            __m512 sm = _mm512_add_ps(_mm512_loadu_ps(m_prev + k - 1), _mm512_loadu_ps(t_mm + k - 1));
            __m512 si = _mm512_add_ps(_mm512_loadu_ps(i_prev + k - 1), _mm512_loadu_ps(t_im + k - 1));
            __m512 sd = _mm512_add_ps(_mm512_loadu_ps(d_prev + k - 1), _mm512_loadu_ps(t_dm + k - 1));

            __m512 best = sm;
            __m512i src = v_zero;

            __mmask16 m_i = _mm512_cmp_ps_mask(si, best, _CMP_GT_OQ);
            best = _mm512_mask_blend_ps(m_i, best, si);
            src  = _mm512_mask_blend_epi32(m_i, src, v_one);

            __mmask16 m_d = _mm512_cmp_ps_mask(sd, best, _CMP_GT_OQ);
            best = _mm512_mask_blend_ps(m_d, best, sd);
            src  = _mm512_mask_blend_epi32(m_d, src, v_two);

            __mmask16 m_e = _mm512_cmp_ps_mask(v_entry, best, _CMP_GT_OQ);
            best = _mm512_mask_blend_ps(m_e, best, v_entry);
            src  = _mm512_mask_blend_epi32(m_e, src, v_thr);

            __m512 mc = _mm512_add_ps(best, _mm512_loadu_ps(em + k));
            _mm512_storeu_ps(m_curr + k, mc);
            v_row_max = _mm512_max_ps(v_row_max, mc);

            __m512 im = _mm512_add_ps(_mm512_loadu_ps(m_prev + k), _mm512_loadu_ps(t_mi + k));
            __m512 ii = _mm512_add_ps(_mm512_loadu_ps(i_prev + k), _mm512_loadu_ps(t_ii + k));
            __mmask16 m_ii = _mm512_cmp_ps_mask(ii, im, _CMP_GT_OQ);
            __m512 ic = _mm512_add_ps(_mm512_mask_blend_ps(m_ii, im, ii), _mm512_loadu_ps(ei + k));
            _mm512_storeu_ps(i_curr + k, ic);

            __m512i isrc = _mm512_mask_blend_epi32(m_ii, v_zero, v_four);
            __m512i packed = _mm512_or_si512(src, isrc);
            __m128i p8 = _mm512_cvtepi32_epi8(packed);
            _mm_storeu_si128((__m128i *)(tb_row + k), p8);
        }

        float row_max = _mm512_reduce_max_ps(v_row_max);
        for (; k <= m_len; ++k) {
            float sm = m_prev[k - 1] + t_mm[k - 1];
            float si = i_prev[k - 1] + t_im[k - 1];
            float sd = d_prev[k - 1] + t_dm[k - 1];
            float best = sm;
            uint8_t src = 0u;
            if (si > best) { best = si; src = 1u; }
            if (sd > best) { best = sd; src = 2u; }
            if (entry_bias > best) { best = entry_bias; src = 3u; }
            float mc = best + em[k];
            m_curr[k] = mc;
            if (mc > row_max) {
                row_max = mc;
            }

            float im = m_prev[k] + t_mi[k];
            float ii = i_prev[k] + t_ii[k];
            uint8_t isrc;
            if (ii > im) { i_curr[k] = ii + ei[k]; isrc = 4u; }
            else         { i_curr[k] = im + ei[k]; isrc = 0u; }
            tb_row[k] = (uint8_t)(src | isrc);
        }

        /* Exact lazy-F D-state pass in AVX-512 (unaligned loads/stores only). */
        d_curr[1] = neg_inf;
        __mmask16 d_any_mask = 0;
        int32_t kd = 2;
        for (; kd + 16 <= m_len; kd += 16) {
            __m512 dm = _mm512_add_ps(_mm512_loadu_ps(m_curr + kd - 1), _mm512_loadu_ps(t_md + kd - 1));
            _mm512_storeu_ps(d_curr + kd, dm);
            __m512 dm_next = _mm512_add_ps(_mm512_loadu_ps(m_curr + kd), _mm512_loadu_ps(t_md + kd));
            __m512 dd_prop = _mm512_add_ps(dm, _mm512_loadu_ps(t_dd + kd));
            d_any_mask |= _mm512_cmp_ps_mask(dd_prop, dm_next, _CMP_GT_OQ);
        }
        int any_d = (d_any_mask != 0);
        for (; kd <= m_len; ++kd) {
            float dm = m_curr[kd - 1] + t_md[kd - 1];
            d_curr[kd] = dm;
            if (kd > 2 && d_curr[kd - 1] + t_dd[kd - 1] > dm) {
                any_d = 1;
            }
        }
        if (any_d) {
            float d_prev_k = d_curr[2];
            for (int32_t kp = 3; kp <= m_len; ++kp) {
                float dd = d_prev_k + t_dd[kp - 1];
                if (dd > d_curr[kp]) {
                    d_prev_k = dd;
                    d_curr[kp] = dd;
                    tb_row[kp] |= 8u;
                } else {
                    d_prev_k = d_curr[kp];
                }
            }
        }

        if (row_max > best_score) {
            for (int32_t kb = 1; kb <= m_len; ++kb) {
                if (m_curr[kb] > best_score) {
                    best_score = m_curr[kb];
                    best_i = i;
                    best_k = kb;
                }
            }
        }

        float *tmp;
        tmp = m_prev; m_prev = m_curr; m_curr = tmp;
        tmp = i_prev; i_prev = i_curr; i_curr = tmp;
        tmp = d_prev; d_prev = d_curr; d_curr = tmp;
    }

    HmmViterbiResult res;
    res.score = best_score;
    res.best_i = best_i;
    res.best_k = best_k;
    return res;
}
#endif

HmmViterbiResult hmm_viterbi_dp(
    int32_t m_len,
    int32_t seq_len,
    const uint8_t *encoded_seq,
    int32_t k_alpha,
    const float *t_mm,
    const float *t_im,
    const float *t_dm,
    const float *t_mi,
    const float *t_ii,
    const float *t_md,
    const float *t_dd,
    const float *emit_m,
    const float *emit_i,
    float entry_bias,
    float *dp_buf,
    uint8_t *tb,
    int32_t simd_level
) {
#if defined(__x86_64__) || defined(_M_X64)
    int eff = hmm_resolve_simd(simd_level);
    if (eff == HMM_SIMD_AVX512) {
        return viterbi_dp_avx512(m_len, seq_len, encoded_seq, k_alpha, t_mm, t_im, t_dm, t_mi, t_ii, t_md, t_dd, emit_m, emit_i, entry_bias, dp_buf, tb);
    }
    if (eff == HMM_SIMD_AVX2) {
        return viterbi_dp_avx2(m_len, seq_len, encoded_seq, k_alpha, t_mm, t_im, t_dm, t_mi, t_ii, t_md, t_dd, emit_m, emit_i, entry_bias, dp_buf, tb);
    }
#else
    (void)simd_level;
#endif
    return viterbi_dp_scalar(m_len, seq_len, encoded_seq, k_alpha, t_mm, t_im, t_dm, t_mi, t_ii, t_md, t_dd, emit_m, emit_i, entry_bias, dp_buf, tb);
}

/* ---- 8-sequence lockstep Plan 7 local Viterbi DP (AVX2) ---- */

#if defined(__x86_64__) || defined(_M_X64)
__attribute__((target("avx2")))
static void viterbi_dp_batch8_avx2(
    int32_t m_len,
    int32_t max_len,
    const int32_t seq_lens[8],
    const uint8_t *encoded_batch,
    int32_t em_stride,
    const float *t_mm,
    const float *t_im,
    const float *t_dm,
    const float *t_mi,
    const float *t_ii,
    const float *t_md,
    const float *t_dd,
    const float *emit_m_ka,
    const float *emit_i_ka,
    float entry_bias,
    float *dp_buf,
    uint8_t *tb_batch,
    float out_scores[8],
    int32_t out_best_i[8],
    int32_t out_best_k[8]
) {
    const float neg_inf = -1.0e20f;
    if (m_len <= 0) {
        for (int s = 0; s < 8; ++s) {
            out_scores[s] = neg_inf;
            out_best_i[s] = 0;
            out_best_k[s] = 1;
        }
        return;
    }
    const size_t stride = (size_t)m_len + 1u;
    const size_t row_floats = stride * 8u;
    const size_t tb_row_stride = stride * 8u;

    float *m_prev = dp_buf;
    float *i_prev = dp_buf + row_floats;
    float *d_prev = dp_buf + 2u * row_floats;
    float *m_curr = dp_buf + 3u * row_floats;
    float *i_curr = dp_buf + 4u * row_floats;
    float *d_curr = dp_buf + 5u * row_floats;

    const __m256 v_neginf = _mm256_set1_ps(neg_inf);
    const __m256 v_entry  = _mm256_set1_ps(entry_bias);
    const __m256i v_zero  = _mm256_setzero_si256();
    const __m256i v_one   = _mm256_set1_epi32(1);
    const __m256i v_two   = _mm256_set1_epi32(2);
    const __m256i v_thr   = _mm256_set1_epi32(3);
    const __m256i v_four  = _mm256_set1_epi32(4);
    const __m256i v_eight = _mm256_set1_epi32(8);

    for (size_t k = 0; k < stride; ++k) {
        _mm256_storeu_ps(m_prev + k * 8u, v_neginf);
        _mm256_storeu_ps(i_prev + k * 8u, v_neginf);
        _mm256_storeu_ps(d_prev + k * 8u, v_neginf);
    }

    const __m256i v_seq_lens = _mm256_loadu_si256((const __m256i *)seq_lens);
    float best_score_arr[8];
    int32_t best_i_arr[8];
    int32_t best_k_arr[8];
    for (int s = 0; s < 8; ++s) {
        best_score_arr[s] = neg_inf;
        best_i_arr[s] = 0;
        best_k_arr[s] = 1;
    }
    __m256 v_best_score = v_neginf;

    for (int32_t i = 1; i <= max_len; ++i) {
        const uint8_t *ab = encoded_batch + (size_t)(i - 1) * 8u;
        const size_t a0 = ab[0], a1 = ab[1], a2 = ab[2], a3 = ab[3];
        const size_t a4 = ab[4], a5 = ab[5], a6 = ab[6], a7 = ab[7];

        const __m256i v_active = _mm256_cmpgt_epi32(v_seq_lens, _mm256_set1_epi32(i - 1));

        uint8_t *tb_row = tb_batch + (size_t)i * tb_row_stride;

        _mm256_storeu_ps(m_curr, v_neginf);
        _mm256_storeu_ps(i_curr, v_neginf);
        _mm256_storeu_ps(d_curr, v_neginf);

        __m256 v_row_max = v_neginf;
        const float *em_ptr = emit_m_ka + (size_t)em_stride;
        const float *ei_ptr = emit_i_ka + (size_t)em_stride;

        /* Hoisted k == 1 step (eliminates branch from inner loop). */
        __m256 v_mp_prev = _mm256_loadu_ps(m_prev + 8u);
        __m256 v_ip_prev = _mm256_loadu_ps(i_prev + 8u);
        __m256 v_dp_prev = _mm256_loadu_ps(d_prev + 8u);
        __m256 v_mc_prev;
        __m256 v_dk_prev = v_neginf;
        {
            __m256 sm = _mm256_add_ps(v_neginf, _mm256_set1_ps(t_mm[0]));
            __m256 si = _mm256_add_ps(v_neginf, _mm256_set1_ps(t_im[0]));
            __m256 sd = _mm256_add_ps(v_neginf, _mm256_set1_ps(t_dm[0]));
            __m256 best = sm;
            __m256i src = v_zero;
            __m256 m_i = _mm256_cmp_ps(si, best, _CMP_GT_OQ);
            best = _mm256_blendv_ps(best, si, m_i);
            src  = _mm256_blendv_epi8(src, v_one, _mm256_castps_si256(m_i));
            __m256 m_d = _mm256_cmp_ps(sd, best, _CMP_GT_OQ);
            best = _mm256_blendv_ps(best, sd, m_d);
            src  = _mm256_blendv_epi8(src, v_two, _mm256_castps_si256(m_d));
            __m256 m_e = _mm256_cmp_ps(v_entry, best, _CMP_GT_OQ);
            best = _mm256_blendv_ps(best, v_entry, m_e);
            src  = _mm256_blendv_epi8(src, v_thr, _mm256_castps_si256(m_e));

            __m256 v_em = _mm256_set_ps(
                em_ptr[a7], em_ptr[a6], em_ptr[a5], em_ptr[a4],
                em_ptr[a3], em_ptr[a2], em_ptr[a1], em_ptr[a0]);
            __m256 mc = _mm256_add_ps(best, v_em);
            _mm256_storeu_ps(m_curr + 8u, mc);
            v_row_max = _mm256_max_ps(v_row_max, mc);
            v_mc_prev = mc;

            __m256 im = _mm256_add_ps(v_mp_prev, _mm256_set1_ps(t_mi[1]));
            __m256 ii = _mm256_add_ps(v_ip_prev, _mm256_set1_ps(t_ii[1]));
            __m256 m_ii = _mm256_cmp_ps(ii, im, _CMP_GT_OQ);
            __m256 v_ei = _mm256_set_ps(
                ei_ptr[a7], ei_ptr[a6], ei_ptr[a5], ei_ptr[a4],
                ei_ptr[a3], ei_ptr[a2], ei_ptr[a1], ei_ptr[a0]);
            __m256 ic = _mm256_add_ps(_mm256_blendv_ps(im, ii, m_ii), v_ei);
            _mm256_storeu_ps(i_curr + 8u, ic);
            _mm256_storeu_ps(d_curr + 8u, v_neginf);

            __m256i isrc = _mm256_blendv_epi8(v_zero, v_four, _mm256_castps_si256(m_ii));
            __m256i packed = _mm256_or_si256(src, isrc);
            __m256i p16 = _mm256_packus_epi32(packed, packed);
            __m128i lo = _mm256_castsi256_si128(p16);
            __m128i hi = _mm256_extracti128_si256(p16, 1);
            __m128i p8 = _mm_packus_epi16(_mm_unpacklo_epi64(lo, hi), _mm_setzero_si128());
            _mm_storel_epi64((__m128i *)(tb_row + 8u), p8);

            em_ptr += em_stride;
            ei_ptr += em_stride;
        }

        for (int32_t k = 2; k <= m_len; ++k) {
            const size_t k8 = (size_t)k * 8u;

            __m256 sm = _mm256_add_ps(v_mp_prev, _mm256_set1_ps(t_mm[k - 1]));
            __m256 si = _mm256_add_ps(v_ip_prev, _mm256_set1_ps(t_im[k - 1]));
            __m256 sd = _mm256_add_ps(v_dp_prev, _mm256_set1_ps(t_dm[k - 1]));

            __m256 best = sm;
            __m256i src = v_zero;

            __m256 m_i = _mm256_cmp_ps(si, best, _CMP_GT_OQ);
            best = _mm256_blendv_ps(best, si, m_i);
            src  = _mm256_blendv_epi8(src, v_one, _mm256_castps_si256(m_i));

            __m256 m_d = _mm256_cmp_ps(sd, best, _CMP_GT_OQ);
            best = _mm256_blendv_ps(best, sd, m_d);
            src  = _mm256_blendv_epi8(src, v_two, _mm256_castps_si256(m_d));

            __m256 m_e = _mm256_cmp_ps(v_entry, best, _CMP_GT_OQ);
            best = _mm256_blendv_ps(best, v_entry, m_e);
            src  = _mm256_blendv_epi8(src, v_thr, _mm256_castps_si256(m_e));

            __m256 v_em = _mm256_set_ps(
                em_ptr[a7], em_ptr[a6], em_ptr[a5], em_ptr[a4],
                em_ptr[a3], em_ptr[a2], em_ptr[a1], em_ptr[a0]);
            __m256 mc = _mm256_add_ps(best, v_em);
            _mm256_storeu_ps(m_curr + k8, mc);
            v_row_max = _mm256_max_ps(v_row_max, mc);

            __m256 v_mp_k = _mm256_loadu_ps(m_prev + k8);
            __m256 v_ip_k = _mm256_loadu_ps(i_prev + k8);
            __m256 v_dp_k = _mm256_loadu_ps(d_prev + k8);

            __m256 im = _mm256_add_ps(v_mp_k, _mm256_set1_ps(t_mi[k]));
            __m256 ii = _mm256_add_ps(v_ip_k, _mm256_set1_ps(t_ii[k]));
            __m256 m_ii = _mm256_cmp_ps(ii, im, _CMP_GT_OQ);
            __m256 v_ei = _mm256_set_ps(
                ei_ptr[a7], ei_ptr[a6], ei_ptr[a5], ei_ptr[a4],
                ei_ptr[a3], ei_ptr[a2], ei_ptr[a1], ei_ptr[a0]);
            __m256 ic = _mm256_add_ps(_mm256_blendv_ps(im, ii, m_ii), v_ei);
            _mm256_storeu_ps(i_curr + k8, ic);

            __m256i isrc = _mm256_blendv_epi8(v_zero, v_four, _mm256_castps_si256(m_ii));
            __m256i packed = _mm256_or_si256(src, isrc);

            __m256 dm = _mm256_add_ps(v_mc_prev, _mm256_set1_ps(t_md[k - 1]));
            __m256 dd = _mm256_add_ps(v_dk_prev, _mm256_set1_ps(t_dd[k - 1]));
            __m256 m_dd = _mm256_cmp_ps(dd, dm, _CMP_GT_OQ);
            v_dk_prev = _mm256_blendv_ps(dm, dd, m_dd);
            _mm256_storeu_ps(d_curr + k8, v_dk_prev);
            __m256i dsrc = _mm256_blendv_epi8(v_zero, v_eight, _mm256_castps_si256(m_dd));
            packed = _mm256_or_si256(packed, dsrc);

            __m256i p16 = _mm256_packus_epi32(packed, packed);
            __m128i lo = _mm256_castsi256_si128(p16);
            __m128i hi = _mm256_extracti128_si256(p16, 1);
            __m128i p8 = _mm_packus_epi16(_mm_unpacklo_epi64(lo, hi), _mm_setzero_si128());
            _mm_storel_epi64((__m128i *)(tb_row + k8), p8);

            v_mp_prev = v_mp_k;
            v_ip_prev = v_ip_k;
            v_dp_prev = v_dp_k;
            v_mc_prev = mc;
            em_ptr += em_stride;
            ei_ptr += em_stride;
        }

        int improve_mask = _mm256_movemask_ps(_mm256_and_ps(
            _mm256_cmp_ps(v_row_max, v_best_score, _CMP_GT_OQ),
            _mm256_castsi256_ps(v_active)));
        if (improve_mask != 0) {
            for (int s = 0; s < 8; ++s) {
                if ((improve_mask >> s) & 1) {
                    float bs = best_score_arr[s];
                    int32_t bk = best_k_arr[s];
                    for (int32_t kb = 1; kb <= m_len; ++kb) {
                        float v = m_curr[(size_t)kb * 8u + (size_t)s];
                        if (v > bs) {
                            bs = v;
                            bk = kb;
                        }
                    }
                    best_score_arr[s] = bs;
                    best_i_arr[s] = i;
                    best_k_arr[s] = bk;
                }
            }
            v_best_score = _mm256_loadu_ps(best_score_arr);
        }

        float *tmp;
        tmp = m_prev; m_prev = m_curr; m_curr = tmp;
        tmp = i_prev; i_prev = i_curr; i_curr = tmp;
        tmp = d_prev; d_prev = d_curr; d_curr = tmp;
    }

    for (int s = 0; s < 8; ++s) {
        out_scores[s] = best_score_arr[s];
        out_best_i[s] = best_i_arr[s];
        out_best_k[s] = best_k_arr[s];
    }
}
#endif

void hmm_viterbi_dp_batch8(
    int32_t m_len,
    int32_t max_len,
    const int32_t seq_lens[8],
    const uint8_t *encoded_batch,
    int32_t em_stride,
    const float *t_mm,
    const float *t_im,
    const float *t_dm,
    const float *t_mi,
    const float *t_ii,
    const float *t_md,
    const float *t_dd,
    const float *emit_m_ka,
    const float *emit_i_ka,
    float entry_bias,
    float *dp_buf,
    uint8_t *tb_batch,
    float out_scores[8],
    int32_t out_best_i[8],
    int32_t out_best_k[8],
    int32_t simd_level
) {
#if defined(__x86_64__) || defined(_M_X64)
    int eff = hmm_resolve_simd(simd_level);
    if (eff >= HMM_SIMD_AVX2) {
        viterbi_dp_batch8_avx2(
            m_len, max_len, seq_lens, encoded_batch, em_stride,
            t_mm, t_im, t_dm, t_mi, t_ii, t_md, t_dd,
            emit_m_ka, emit_i_ka, entry_bias, dp_buf, tb_batch,
            out_scores, out_best_i, out_best_k);
        return;
    }
#else
    (void)simd_level;
#endif
    /* Scalar fallback (each sequence runs the exact scalar DP kernel into strided tb). */
    (void)m_len; (void)max_len; (void)seq_lens; (void)encoded_batch;
    (void)em_stride; (void)t_mm; (void)t_im; (void)t_dm; (void)t_mi;
    (void)t_ii; (void)t_md; (void)t_dd; (void)emit_m_ka; (void)emit_i_ka;
    (void)entry_bias; (void)dp_buf; (void)tb_batch;
    for (int s = 0; s < 8; ++s) {
        out_scores[s] = -1.0e20f;
        out_best_i[s] = 0;
        out_best_k[s] = 1;
    }
}
