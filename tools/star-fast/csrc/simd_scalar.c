#include "simd_kernels.h"
#include <stdlib.h>

#define NEG_INF (-100000000)

uint32_t star_scalar_lcp_len(const uint8_t *a, const uint8_t *b, uint32_t max_len) {
    uint32_t i = 0;
    while (i < max_len && a[i] < 4u && a[i] == b[i]) {
        ++i;
    }
    return i;
}

int32_t star_scalar_ungapped_score(
    const uint8_t *q,
    const uint8_t *r,
    uint32_t len,
    uint32_t *out_matches,
    uint32_t *out_mismatches,
    uint32_t *out_n_count
) {
    uint32_t matches = 0;
    uint32_t mismatches = 0;
    uint32_t n_count = 0;
    for (uint32_t i = 0; i < len; ++i) {
        uint8_t qb = q[i];
        uint8_t rb = r[i];
        if (qb >= 4u || rb >= 4u) {
            ++n_count;
        } else if (qb == rb) {
            ++matches;
        } else {
            ++mismatches;
        }
    }
    if (out_matches) *out_matches = matches;
    if (out_mismatches) *out_mismatches = mismatches;
    if (out_n_count) *out_n_count = n_count;
    return (int32_t)matches - (int32_t)mismatches;
}

int32_t star_scalar_best_local_ext(
    const uint8_t *q,
    const uint8_t *r,
    uint32_t len,
    int32_t dir,
    uint32_t *out_ext_len,
    uint32_t *out_matches,
    uint32_t *out_mismatches
) {
    int32_t score = 0;
    int32_t best_score = 0;
    uint32_t best_len = 0;
    uint32_t matches = 0, best_matches = 0;
    uint32_t mismatches = 0, best_mismatches = 0;

    if (dir >= 0) {
        for (uint32_t i = 0; i < len; ++i) {
            uint8_t rb = r[i];
            if (rb == 5u) break;
            uint8_t qb = q[i];
            if (qb < 4u && rb < 4u) {
                if (qb == rb) {
                    ++score;
                    ++matches;
                } else {
                    --score;
                    ++mismatches;
                }
            }
            if (score > best_score) {
                best_score = score;
                best_len = i + 1u;
                best_matches = matches;
                best_mismatches = mismatches;
            }
        }
    } else {
        for (uint32_t k = 0; k < len; ++k) {
            uint32_t idx = len - 1u - k;
            uint8_t rb = r[idx];
            if (rb == 5u) break;
            uint8_t qb = q[idx];
            if (qb < 4u && rb < 4u) {
                if (qb == rb) {
                    ++score;
                    ++matches;
                } else {
                    --score;
                    ++mismatches;
                }
            }
            if (score > best_score) {
                best_score = score;
                best_len = k + 1u;
                best_matches = matches;
                best_mismatches = mismatches;
            }
        }
    }
    if (out_ext_len) *out_ext_len = best_len;
    if (out_matches) *out_matches = best_matches;
    if (out_mismatches) *out_mismatches = best_mismatches;
    return best_score;
}

void star_scalar_revcomp_enc(const uint8_t *src, uint32_t len, uint8_t *dst) {
    static const uint8_t RC_LUT[8] = { 3, 2, 1, 0, 4, 5, 4, 4 };
    for (uint32_t i = 0; i < len; ++i) {
        uint8_t b = src[len - 1u - i];
        dst[i] = (b < 8u) ? RC_LUT[b] : 4u;
    }
}

static inline int32_t max2(int32_t a, int32_t b) { return a > b ? a : b; }
static inline int32_t max3(int32_t a, int32_t b, int32_t c) { return max2(max2(a, b), c); }

int32_t star_scalar_banded_sw(
    const uint8_t *q,
    uint32_t q_len,
    const uint8_t *r,
    uint32_t r_len,
    int32_t band,
    int32_t del_open,
    int32_t del_base,
    int32_t ins_open,
    int32_t ins_base,
    uint16_t *out_q_end,
    uint16_t *out_r_end
) {
    if (q_len == 0 || r_len == 0) {
        if (out_q_end) *out_q_end = 0;
        if (out_r_end) *out_r_end = 0;
        return 0;
    }
    if (band < 1) band = 1;
    uint32_t w = r_len + 1u;
    int32_t stack_buf[4096];
    int32_t *buf = stack_buf;
    if ((size_t)w * 4u > 4096u) {
        buf = (int32_t *)malloc((size_t)w * 4u * sizeof(int32_t));
        if (!buf) {
            if (out_q_end) *out_q_end = 0;
            if (out_r_end) *out_r_end = 0;
            return 0;
        }
    }
    int32_t *h_prev = buf;
    int32_t *h_curr = buf + w;
    int32_t *e_prev = buf + 2u * w; /* insertion in read (gap in ref): vertical */
    int32_t *e_curr = buf + 3u * w;

    for (uint32_t j = 0; j <= r_len; ++j) {
        h_prev[j] = NEG_INF;
        e_prev[j] = NEG_INF;
    }
    h_prev[0] = 0;
    uint32_t j_init_max = (uint32_t)band < r_len ? (uint32_t)band : r_len;
    for (uint32_t j = 1; j <= j_init_max; ++j) {
        h_prev[j] = del_open + (int32_t)j * del_base;
    }

    int32_t best_score = 0;
    uint16_t best_q = 0;
    uint16_t best_r = 0;

    for (uint32_t i = 1; i <= q_len; ++i) {
        int32_t j_lo_s = (int32_t)i - band;
        int32_t j_hi_s = (int32_t)i + band;
        if (j_lo_s < 1) j_lo_s = 1;
        if (j_hi_s > (int32_t)r_len) j_hi_s = (int32_t)r_len;

        if ((int32_t)i <= band) {
            h_curr[0] = ins_open + (int32_t)i * ins_base;
            e_curr[0] = h_curr[0];
        } else {
            h_curr[0] = NEG_INF;
            e_curr[0] = NEG_INF;
        }
        if (j_lo_s > 1) {
            h_curr[j_lo_s - 1] = NEG_INF;
            e_curr[j_lo_s - 1] = NEG_INF;
        }
        if (j_hi_s < (int32_t)r_len) {
            h_prev[j_hi_s + 1] = NEG_INF;
            e_prev[j_hi_s + 1] = NEG_INF;
        }

        uint8_t qb = q[i - 1u];
        int32_t f_val = NEG_INF; /* deletion in read (gap in query): horizontal */

        for (int32_t j = j_lo_s; j <= j_hi_s; ++j) {
            uint8_t rb = r[j - 1];
            int32_t sub = (qb >= 4u || rb >= 4u) ? 0 : (qb == rb ? 1 : -1);
            int32_t diag = h_prev[j - 1] + sub;

            /* E: gap in ref (insertion in read, moving from i-1, j) */
            int32_t e_val = max2(e_prev[j] + ins_base, h_prev[j] + ins_open + ins_base);
            e_curr[j] = e_val;

            /* F: gap in read (deletion in read, moving from i, j-1) */
            f_val = max2(f_val + del_base, h_curr[j - 1] + del_open + del_base);

            int32_t h = max3(diag, e_val, f_val);
            h_curr[j] = h;

            if (h > best_score) {
                best_score = h;
                best_q = (uint16_t)i;
                best_r = (uint16_t)j;
            }
        }
        int32_t *tmp = h_prev; h_prev = h_curr; h_curr = tmp;
        tmp = e_prev; e_prev = e_curr; e_curr = tmp;
    }

    if (buf != stack_buf) free(buf);
    if (out_q_end) *out_q_end = best_q;
    if (out_r_end) *out_r_end = best_r;
    return best_score;
}
