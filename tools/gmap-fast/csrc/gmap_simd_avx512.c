#include "gmap_simd.h"

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>

uint32_t gmap_count_mismatches_avx512(const uint8_t *q, const uint8_t *r, size_t len) {
    const __m512i vn = _mm512_set1_epi8((char)'N');
    uint32_t mm = 0;
    size_t i = 0;
    for (; i + 64 <= len; i += 64) {
        __m512i vq = _mm512_loadu_si512((const void *)(q + i));
        __m512i vr = _mm512_loadu_si512((const void *)(r + i));
        __mmask64 neq = _mm512_cmpneq_epi8_mask(vq, vr);
        __mmask64 qn = _mm512_cmpeq_epi8_mask(vq, vn);
        __mmask64 rn = _mm512_cmpeq_epi8_mask(vr, vn);
        __mmask64 bad = neq | qn | rn;
        mm += (uint32_t)__builtin_popcountll((unsigned long long)bad);
    }
    if (i < len) {
        size_t rem = len - i;
        __mmask64 k = (rem == 64) ? ~0ULL : ((1ULL << rem) - 1ULL);
        __m512i vq = _mm512_maskz_loadu_epi8(k, (const void *)(q + i));
        __m512i vr = _mm512_maskz_loadu_epi8(k, (const void *)(r + i));
        __mmask64 neq = _mm512_mask_cmpneq_epi8_mask(k, vq, vr);
        __mmask64 qn = _mm512_mask_cmpeq_epi8_mask(k, vq, vn);
        __mmask64 rn = _mm512_mask_cmpeq_epi8_mask(k, vr, vn);
        __mmask64 bad = neq | qn | rn;
        mm += (uint32_t)__builtin_popcountll((unsigned long long)bad);
    }
    return mm;
}

uint32_t gmap_count_mismatches_capped_avx512(
    const uint8_t *q, const uint8_t *r, size_t len, uint32_t max_mm) {
    const __m512i vn = _mm512_set1_epi8((char)'N');
    uint32_t mm = 0;
    size_t i = 0;
    for (; i + 64 <= len; i += 64) {
        __m512i vq = _mm512_loadu_si512((const void *)(q + i));
        __m512i vr = _mm512_loadu_si512((const void *)(r + i));
        __mmask64 neq = _mm512_cmpneq_epi8_mask(vq, vr);
        __mmask64 qn = _mm512_cmpeq_epi8_mask(vq, vn);
        __mmask64 rn = _mm512_cmpeq_epi8_mask(vr, vn);
        __mmask64 bad = neq | qn | rn;
        mm += (uint32_t)__builtin_popcountll((unsigned long long)bad);
        if (mm > max_mm) return mm;
    }
    if (i < len) {
        size_t rem = len - i;
        __mmask64 k = (rem == 64) ? ~0ULL : ((1ULL << rem) - 1ULL);
        __m512i vq = _mm512_maskz_loadu_epi8(k, (const void *)(q + i));
        __m512i vr = _mm512_maskz_loadu_epi8(k, (const void *)(r + i));
        __mmask64 neq = _mm512_mask_cmpneq_epi8_mask(k, vq, vr);
        __mmask64 qn = _mm512_mask_cmpeq_epi8_mask(k, vq, vn);
        __mmask64 rn = _mm512_mask_cmpeq_epi8_mask(k, vr, vn);
        __mmask64 bad = neq | qn | rn;
        mm += (uint32_t)__builtin_popcountll((unsigned long long)bad);
    }
    return mm;
}

void gmap_prefix_matches_avx512(
    const uint8_t *q, const uint8_t *left_ref, size_t len, uint32_t *pref) {
    const __m512i vn = _mm512_set1_epi8((char)'N');
    uint32_t acc = 0;
    pref[0] = 0;
    size_t i = 0;
    for (; i + 64 <= len; i += 64) {
        __m512i vq = _mm512_loadu_si512((const void *)(q + i));
        __m512i vr = _mm512_loadu_si512((const void *)(left_ref + i));
        __mmask64 eq = _mm512_cmpeq_epi8_mask(vq, vr);
        __mmask64 qn = _mm512_cmpeq_epi8_mask(vq, vn);
        uint64_t ok = (uint64_t)(eq & ~qn);
        if (ok == ~0ULL) {
            for (size_t b = 0; b < 64; b++) {
                pref[i + b + 1] = acc + (uint32_t)(b + 1);
            }
            acc += 64u;
        } else if (ok == 0ULL) {
            for (size_t b = 0; b < 64; b++) {
                pref[i + b + 1] = acc;
            }
        } else {
            for (size_t b = 0; b < 64; b++) {
                acc += (uint32_t)((ok >> b) & 1ULL);
                pref[i + b + 1] = acc;
            }
        }
    }
    for (; i < len; i++) {
        uint8_t a = q[i];
        uint8_t b = left_ref[i];
        if (a == b && a != 'N') acc++;
        pref[i + 1] = acc;
    }
}

void gmap_suffix_matches_avx512(
    const uint8_t *q, const uint8_t *right_ref, size_t len, uint32_t *suff) {
    const __m512i vn = _mm512_set1_epi8((char)'N');
    uint32_t acc = 0;
    suff[len] = 0;
    size_t i = len;
    while (i >= 64) {
        i -= 64;
        __m512i vq = _mm512_loadu_si512((const void *)(q + i));
        __m512i vr = _mm512_loadu_si512((const void *)(right_ref + i));
        __mmask64 eq = _mm512_cmpeq_epi8_mask(vq, vr);
        __mmask64 qn = _mm512_cmpeq_epi8_mask(vq, vn);
        uint64_t ok = (uint64_t)(eq & ~qn);
        if (ok == ~0ULL) {
            for (size_t b = 64; b > 0; b--) {
                suff[i + b - 1] = acc + (uint32_t)(65 - b);
            }
            acc += 64u;
        } else if (ok == 0ULL) {
            for (size_t b = 64; b > 0; b--) {
                suff[i + b - 1] = acc;
            }
        } else {
            for (size_t b = 64; b > 0; b--) {
                acc += (uint32_t)((ok >> (b - 1)) & 1ULL);
                suff[i + b - 1] = acc;
            }
        }
    }
    while (i > 0) {
        i--;
        uint8_t a = q[i];
        uint8_t b = right_ref[i];
        if (a == b && a != 'N') acc++;
        suff[i] = acc;
    }
}

#endif
