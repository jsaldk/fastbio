#include "gmap_simd.h"

uint32_t gmap_count_mismatches_scalar(const uint8_t *q, const uint8_t *r, size_t len) {
    uint32_t mm = 0;
    for (size_t i = 0; i < len; i++) {
        uint8_t a = q[i];
        uint8_t b = r[i];
        if (a != b || a == 'N' || b == 'N') mm++;
    }
    return mm;
}

uint32_t gmap_count_mismatches_capped_scalar(
    const uint8_t *q, const uint8_t *r, size_t len, uint32_t max_mm) {
    uint32_t mm = 0;
    for (size_t i = 0; i < len; i++) {
        uint8_t a = q[i];
        uint8_t b = r[i];
        if (a != b || a == 'N' || b == 'N') {
            mm++;
            if (mm > max_mm) return mm;
        }
    }
    return mm;
}

void gmap_prefix_matches_scalar(
    const uint8_t *q, const uint8_t *left_ref, size_t len, uint32_t *pref) {
    uint32_t acc = 0;
    pref[0] = 0;
    for (size_t i = 0; i < len; i++) {
        uint8_t a = q[i];
        uint8_t b = left_ref[i];
        if (a == b && a != 'N') acc++;
        pref[i + 1] = acc;
    }
}

void gmap_suffix_matches_scalar(
    const uint8_t *q, const uint8_t *right_ref, size_t len, uint32_t *suff) {
    uint32_t acc = 0;
    suff[len] = 0;
    for (size_t i = len; i > 0; i--) {
        uint8_t a = q[i - 1];
        uint8_t b = right_ref[i - 1];
        if (a == b && a != 'N') acc++;
        suff[i - 1] = acc;
    }
}
