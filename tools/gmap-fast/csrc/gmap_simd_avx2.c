#include "gmap_simd.h"

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>

uint32_t gmap_count_mismatches_avx2(const uint8_t *q, const uint8_t *r, size_t len) {
    const __m256i vn = _mm256_set1_epi8((char)'N');
    uint32_t mm = 0;
    size_t i = 0;
    for (; i + 32 <= len; i += 32) {
        __m256i vq = _mm256_loadu_si256((const __m256i *)(q + i));
        __m256i vr = _mm256_loadu_si256((const __m256i *)(r + i));
        __m256i eq = _mm256_cmpeq_epi8(vq, vr);
        __m256i qn = _mm256_cmpeq_epi8(vq, vn);
        __m256i rn = _mm256_cmpeq_epi8(vr, vn);
        __m256i ok = _mm256_andnot_si256(_mm256_or_si256(qn, rn), eq);
        uint32_t ok_mask = (uint32_t)_mm256_movemask_epi8(ok);
        mm += (uint32_t)__builtin_popcount(~ok_mask);
    }
    for (; i < len; i++) {
        uint8_t a = q[i];
        uint8_t b = r[i];
        if (a != b || a == 'N' || b == 'N') mm++;
    }
    return mm;
}

uint32_t gmap_count_mismatches_capped_avx2(
    const uint8_t *q, const uint8_t *r, size_t len, uint32_t max_mm) {
    const __m256i vn = _mm256_set1_epi8((char)'N');
    uint32_t mm = 0;
    size_t i = 0;
    for (; i + 32 <= len; i += 32) {
        __m256i vq = _mm256_loadu_si256((const __m256i *)(q + i));
        __m256i vr = _mm256_loadu_si256((const __m256i *)(r + i));
        __m256i eq = _mm256_cmpeq_epi8(vq, vr);
        __m256i qn = _mm256_cmpeq_epi8(vq, vn);
        __m256i rn = _mm256_cmpeq_epi8(vr, vn);
        __m256i ok = _mm256_andnot_si256(_mm256_or_si256(qn, rn), eq);
        uint32_t ok_mask = (uint32_t)_mm256_movemask_epi8(ok);
        mm += (uint32_t)__builtin_popcount(~ok_mask);
        if (mm > max_mm) return mm;
    }
    for (; i < len; i++) {
        uint8_t a = q[i];
        uint8_t b = r[i];
        if (a != b || a == 'N' || b == 'N') {
            mm++;
            if (mm > max_mm) return mm;
        }
    }
    return mm;
}

void gmap_prefix_matches_avx2(
    const uint8_t *q, const uint8_t *left_ref, size_t len, uint32_t *pref) {
    const __m256i vn = _mm256_set1_epi8((char)'N');
    uint32_t acc = 0;
    pref[0] = 0;
    size_t i = 0;
    for (; i + 32 <= len; i += 32) {
        __m256i vq = _mm256_loadu_si256((const __m256i *)(q + i));
        __m256i vr = _mm256_loadu_si256((const __m256i *)(left_ref + i));
        __m256i eq = _mm256_cmpeq_epi8(vq, vr);
        __m256i qn = _mm256_cmpeq_epi8(vq, vn);
        __m256i ok = _mm256_andnot_si256(qn, eq);
        uint32_t mask = (uint32_t)_mm256_movemask_epi8(ok);
        if (mask == 0xFFFFFFFFu) {
            for (size_t b = 0; b < 32; b++) {
                pref[i + b + 1] = acc + (uint32_t)(b + 1);
            }
            acc += 32u;
        } else if (mask == 0u) {
            for (size_t b = 0; b < 32; b++) {
                pref[i + b + 1] = acc;
            }
        } else {
            for (size_t b = 0; b < 32; b++) {
                acc += (mask >> b) & 1u;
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

void gmap_suffix_matches_avx2(
    const uint8_t *q, const uint8_t *right_ref, size_t len, uint32_t *suff) {
    const __m256i vn = _mm256_set1_epi8((char)'N');
    uint32_t acc = 0;
    suff[len] = 0;
    size_t i = len;
    while (i >= 32) {
        i -= 32;
        __m256i vq = _mm256_loadu_si256((const __m256i *)(q + i));
        __m256i vr = _mm256_loadu_si256((const __m256i *)(right_ref + i));
        __m256i eq = _mm256_cmpeq_epi8(vq, vr);
        __m256i qn = _mm256_cmpeq_epi8(vq, vn);
        __m256i ok = _mm256_andnot_si256(qn, eq);
        uint32_t mask = (uint32_t)_mm256_movemask_epi8(ok);
        if (mask == 0xFFFFFFFFu) {
            for (size_t b = 32; b > 0; b--) {
                suff[i + b - 1] = acc + (uint32_t)(33 - b);
            }
            acc += 32u;
        } else if (mask == 0u) {
            for (size_t b = 32; b > 0; b--) {
                suff[i + b - 1] = acc;
            }
        } else {
            for (size_t b = 32; b > 0; b--) {
                acc += (mask >> (b - 1)) & 1u;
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
