/* Fast AVX2 8-way simultaneous ungapped diagonal scoring for prefilter `score_group`.
 * Exact match with scalar Kadane maximum (clamped to [0, 255] by caller). */
#include <immintrin.h>
#include <stdint.h>

#define ALPH 21

/* Score a single diagonal (tight unchecked C loop, exact i32 Kadane). */
int32_t mmsf_diag_single_avx2(const int8_t *prof, const uint8_t *t, int32_t len) {
    int32_t max = 0;
    int32_t score = 0;
    const int8_t *p = prof;
    int32_t pos = 0;
    for (; pos + 4 <= len; pos += 4) {
        score += (int32_t)p[t[pos]]; p += ALPH;
        if (score < 0) score = 0; else if (score > max) max = score;
        score += (int32_t)p[t[pos + 1]]; p += ALPH;
        if (score < 0) score = 0; else if (score > max) max = score;
        score += (int32_t)p[t[pos + 2]]; p += ALPH;
        if (score < 0) score = 0; else if (score > max) max = score;
        score += (int32_t)p[t[pos + 3]]; p += ALPH;
        if (score < 0) score = 0; else if (score > max) max = score;
    }
    for (; pos < len; pos++) {
        score += (int32_t)p[t[pos]]; p += ALPH;
        if (score < 0) score = 0; else if (score > max) max = score;
    }
    return max;
}

/* Score 8 targets on the same diagonal simultaneously using AVX2 8 x i32 lanes.
 * `lens[0] <= lens[1] <= ... <= lens[7]` (non-decreasing).
 * `ptrs[k]` is valid for `0..lens[k]`. Writes clamped [0, 255] scores into `out[0..8]`. */
void mmsf_diag_batch8_avx2(
    const int8_t *prof,
    const uint8_t *const ptrs[8],
    const int32_t lens[8],
    uint8_t out[8]
) {
    const __m256i vZero = _mm256_setzero_si256();
    __m256i vScore = vZero;
    __m256i vMax = vZero;

    const uint8_t *p0 = ptrs[0], *p1 = ptrs[1], *p2 = ptrs[2], *p3 = ptrs[3];
    const uint8_t *p4 = ptrs[4], *p5 = ptrs[5], *p6 = ptrs[6], *p7 = ptrs[7];
    const int8_t *pr = prof;

    int32_t pos = 0;
    int32_t first_active = 0;
    while (first_active < 8 && lens[first_active] == 0) first_active++;
    if (first_active == 8) {
        for (int k = 0; k < 8; k++) out[k] = 0;
        return;
    }

    /* Main 8-way segment when all 8 targets are active (common case: first_active == 0) */
    if (first_active == 0) {
        const int32_t lim = lens[0];
        for (; pos < lim; pos++) {
            __m256i vSub = _mm256_setr_epi32(
                pr[p0[pos]], pr[p1[pos]], pr[p2[pos]], pr[p3[pos]],
                pr[p4[pos]], pr[p5[pos]], pr[p6[pos]], pr[p7[pos]]
            );
            pr += ALPH;
            vScore = _mm256_max_epi32(_mm256_add_epi32(vScore, vSub), vZero);
            vMax = _mm256_max_epi32(vMax, vScore);
        }
    }

    int32_t sc[8] __attribute__((aligned(32)));
    int32_t mx[8] __attribute__((aligned(32)));
    _mm256_store_si256((__m256i *)sc, vScore);
    _mm256_store_si256((__m256i *)mx, vMax);

    /* Finish remaining tail for each target with len > pos */
    for (int k = first_active; k < 8; k++) {
        int32_t len = lens[k];
        if (pos < len) {
            const uint8_t *t = ptrs[k];
            const int8_t *pk = prof + (size_t)pos * ALPH;
            int32_t s = sc[k];
            int32_t m = mx[k];
            for (int32_t i = pos; i < len; i++) {
                s += (int32_t)pk[t[i]];
                pk += ALPH;
                if (s < 0) s = 0;
                else if (s > m) m = s;
            }
            mx[k] = m;
        }
    }

    for (int k = 0; k < 8; k++) {
        int32_t v = mx[k];
        out[k] = (uint8_t)(v > 255 ? 255 : v);
    }
}
