#include "snap_simd.h"
#include <stdlib.h>
#include <string.h>

uint32_t snap_hamming_scalar(const uint8_t *ref, const uint8_t *read,
                             size_t len, uint32_t limit) {
    uint32_t d = 0;
    for (size_t i = 0; i < len; i++) {
        uint8_t a = ref[i];
        uint8_t b = read[i];
        if (a != b || a >= 4 || b >= 4) {
            d++;
            if (d > limit) {
                return limit + 1;
            }
        }
    }
    return d;
}

/*
 * Exact single-word (uint64_t) banded semi-global Myers / Hyyro (2003)
 * edit distance for band radius k <= 30 (width W = 2*k + 1 <= 61).
 * Requires ref_len >= read_len + 2*k.
 * Returns exact min edit distance (clamped to k+1 on miss) and sets
 * *out_end_pos to the exact tie-broken exclusive end offset in ref.
 */
static uint32_t snap_myers_banded_u64(const uint8_t *ref, size_t read_len,
                                      const uint8_t *read, uint32_t k,
                                      uint32_t *out_end_pos) {
    const uint32_t W = 2u * k + 1u;
    const uint64_t mask = (1ULL << W) - 1ULL;
    const uint64_t msb = 1ULL << (W - 1u);

    uint64_t peq[5] = {0, 0, 0, 0, 0};
    for (uint32_t u = 0; u < W; u++) {
        uint8_t b = ref[u];
        if (b < 4) peq[b] |= (1ULL << u);
    }

    uint64_t VP = 0;
    uint64_t VN = 0;
    int32_t score0 = 0;

    for (size_t i = 0; i < read_len; i++) {
        uint8_t r = read[i];
        uint64_t P = peq[r < 4 ? r : 4];
        uint64_t VP_s = ((VP >> 1) | msb) & mask;
        uint64_t VN_s = VN >> 1;
        uint64_t X = P | VN_s;
        uint64_t D0 = ((((X & VP_s) + VP_s) ^ VP_s) | X) & mask;
        uint64_t HP = (VN_s | ~(D0 | VP_s)) & mask;
        uint64_t HN = D0 & VP_s;
        score0 += (int32_t)(1u - (uint32_t)(D0 & 1ULL));
        uint64_t X_h = (HP << 1) & mask;
        VP = ((HN << 1) | ~(D0 | X_h)) & mask;
        VN = D0 & X_h;

        if (i + 1 < read_len) {
            peq[0] >>= 1;
            peq[1] >>= 1;
            peq[2] >>= 1;
            peq[3] >>= 1;
            uint8_t nb = ref[i + W];
            peq[nb < 4 ? nb : 4] |= msb;
            peq[4] = 0;
        }
    }

    int32_t d = score0;
    int32_t best = d;
    uint32_t best_u = 0;
    int32_t best_off = (int32_t)k;
    for (uint32_t u = 1; u < W; u++) {
        d += (int32_t)((VP >> u) & 1ULL) - (int32_t)((VN >> u) & 1ULL);
        int32_t off = (int32_t)u - (int32_t)k;
        if (off < 0) off = -off;
        if (d < best || (d == best && off < best_off)) {
            best = d;
            best_u = u;
            best_off = off;
        }
    }
    if (best < 0 || (uint32_t)best > k) {
        if (out_end_pos) *out_end_pos = (uint32_t)read_len;
        return k + 1u;
    }
    if (out_end_pos) *out_end_pos = (uint32_t)read_len + best_u;
    return (uint32_t)best;
}

/*
 * Exact semi-global banded Levenshtein distance.
 * Aligns read[0..read_len] to a substring of ref[0..ref_len].
 * Free starting offset is allowed in ref[0..min(ref_len, 2*max_dist)].
 * Out end position is the exclusive end offset j in ref achieving min dist
 * (tie-break: smallest |j - (read_len + max_dist)|, then smallest j).
 */
uint32_t snap_banded_scalar_with_hd(const uint8_t *ref, size_t ref_len,
                                    const uint8_t *read, size_t read_len,
                                    uint32_t max_dist, uint32_t precomputed_hd,
                                    uint32_t *out_end_pos) {
    if (read_len == 0) {
        if (out_end_pos) *out_end_pos = 0;
        return 0;
    }
    if (ref_len == 0) {
        if (out_end_pos) *out_end_pos = 0;
        return max_dist + 1;
    }

    const uint32_t inf = max_dist + 1;
    uint32_t width = (uint32_t)ref_len;
    if (width > 512) {
        uint16_t *buf = (uint16_t *)malloc((width + 1) * 2 * sizeof(uint16_t));
        if (!buf) {
            if (out_end_pos) *out_end_pos = (uint32_t)read_len;
            return inf;
        }
        uint16_t *prev = buf;
        uint16_t *curr = buf + (width + 1);
        for (uint32_t j = 0; j <= width; j++) {
            prev[j] = (j <= 2 * max_dist) ? 0 : (uint16_t)inf;
        }
        for (size_t i = 0; i < read_len; i++) {
            uint8_t r = read[i];
            curr[0] = (uint16_t)((i + 1 <= inf) ? (i + 1) : inf);
            uint32_t row_min = curr[0];
            for (uint32_t j = 1; j <= width; j++) {
                uint8_t g = ref[j - 1];
                uint32_t sub = prev[j - 1] + ((r != g || r >= 4 || g >= 4) ? 1u : 0u);
                uint32_t del = prev[j] + 1u;
                uint32_t ins = curr[j - 1] + 1u;
                uint32_t v = sub;
                if (del < v) v = del;
                if (ins < v) v = ins;
                if (v > inf) v = inf;
                curr[j] = (uint16_t)v;
                if (v < row_min) row_min = v;
            }
            if (row_min > max_dist) {
                free(buf);
                if (out_end_pos) *out_end_pos = (uint32_t)read_len;
                return inf;
            }
            uint16_t *tmp = prev; prev = curr; curr = tmp;
        }
        uint32_t best = inf;
        uint32_t best_j = (uint32_t)read_len;
        int64_t target = (int64_t)read_len + (int64_t)max_dist;
        int64_t best_off = 1 << 30;
        for (uint32_t j = 1; j <= width; j++) {
            uint32_t v = prev[j];
            int64_t off = (int64_t)j - target;
            if (off < 0) off = -off;
            if (v < best || (v == best && off < best_off)) {
                best = v;
                best_j = j;
                best_off = off;
            }
        }
        free(buf);
        if (out_end_pos) *out_end_pos = best_j;
        return best;
    }

    uint8_t buf_a[513];
    uint8_t buf_b[513];
    uint8_t *prev = buf_a;
    uint8_t *curr = buf_b;

    uint32_t eff_max = max_dist;
    uint32_t center_off = 0u;
    uint32_t use_centered = 0u;
    if (width >= read_len + max_dist) {
        uint32_t hd = precomputed_hd;
        if (hd == UINT32_MAX) {
            hd = snap_hamming_scalar(ref + max_dist, read, read_len, max_dist);
        }
        if (hd <= 1u) {
            if (out_end_pos) *out_end_pos = (uint32_t)(read_len + max_dist);
            return hd;
        }
        if (hd < eff_max) {
            eff_max = hd;
            center_off = max_dist - eff_max;
            use_centered = 1u;
        }
    }
    const uint8_t *bref = use_centered ? (ref + center_off) : ref;
    uint32_t bwidth = use_centered ? (uint32_t)(read_len + 2u * eff_max) : width;
    if (bwidth > width - center_off) bwidth = width - center_off;

    if (eff_max <= 30u && bwidth >= (uint32_t)(read_len + 2u * eff_max)) {
        uint32_t myers_end = 0;
        uint32_t md = snap_myers_banded_u64(bref, read_len, read, eff_max, &myers_end);
        if (md > eff_max) {
            if (use_centered) {
                if (out_end_pos) *out_end_pos = (uint32_t)(read_len + max_dist);
                return eff_max;
            }
            if (out_end_pos) *out_end_pos = (uint32_t)read_len;
            return inf;
        }
        if (out_end_pos) *out_end_pos = myers_end + center_off;
        return md;
    }

    const uint32_t binf = (eff_max + 1u <= 254u) ? (eff_max + 1u) : 254u;

    uint32_t free_start = 2u * eff_max;
    for (uint32_t j = 0; j <= bwidth; j++) {
        prev[j] = (j <= free_start) ? 0u : (uint8_t)binf;
    }

    uint32_t band_pad = eff_max;
    for (size_t i = 0; i < read_len; i++) {
        uint8_t r = read[i];
        uint32_t j_lo = (i > 0) ? (uint32_t)i : 1u;
        uint32_t j_hi = (uint32_t)(i + 1u + 2u * band_pad);
        if (j_hi > bwidth) j_hi = bwidth;

        if (j_lo > 1u) {
            curr[j_lo - 1u] = (uint8_t)binf;
        } else {
            curr[0] = (uint8_t)((i + 1u <= binf) ? (i + 1u) : binf);
        }
        prev[j_hi] = (i == 0 && j_hi <= free_start) ? 0u : (uint8_t)binf;
        if (j_hi < bwidth) {
            prev[j_hi + 1u] = (uint8_t)binf;
        }

        uint32_t row_min = binf;
        for (uint32_t j = j_lo; j <= j_hi; j++) {
            uint8_t g = bref[j - 1];
            uint32_t cost = (r != g || r >= 4 || g >= 4) ? 1u : 0u;
            uint32_t sub = prev[j - 1] + cost;
            uint32_t del = prev[j] + 1u;
            uint32_t ins = curr[j - 1] + 1u;
            uint32_t v = sub;
            if (del < v) v = del;
            if (ins < v) v = ins;
            curr[j] = (uint8_t)v;
            if (v < row_min) row_min = v;
        }
        if (row_min > eff_max) {
            if (use_centered) {
                if (out_end_pos) *out_end_pos = (uint32_t)(read_len + max_dist);
                return eff_max;
            }
            if (out_end_pos) *out_end_pos = (uint32_t)read_len;
            return inf;
        }
        uint8_t *tmp = prev; prev = curr; curr = tmp;
    }

    uint32_t best = binf;
    uint32_t best_j = (uint32_t)read_len;
    int64_t target = (int64_t)read_len + (int64_t)eff_max;
    int64_t best_off = 1 << 30;
    uint32_t end_lo = (uint32_t)read_len;
    if (end_lo == 0) end_lo = 1;
    uint32_t end_hi = (uint32_t)(read_len + 2u * eff_max);
    if (end_hi > bwidth) end_hi = bwidth;
    for (uint32_t j = end_lo; j <= end_hi; j++) {
        uint32_t v = prev[j];
        int64_t off = (int64_t)j - target;
        if (off < 0) off = -off;
        if (v < best || (v == best && off < best_off)) {
            best = v;
            best_j = j;
            best_off = off;
        }
    }
    if (best > eff_max) {
        if (use_centered) {
            if (out_end_pos) *out_end_pos = (uint32_t)(read_len + max_dist);
            return eff_max;
        }
        if (out_end_pos) *out_end_pos = (uint32_t)read_len;
        return inf;
    }
    if (out_end_pos) *out_end_pos = best_j + center_off;
    return best;
}

uint32_t snap_banded_scalar(const uint8_t *ref, size_t ref_len,
                            const uint8_t *read, size_t read_len,
                            uint32_t max_dist, uint32_t *out_end_pos) {
    return snap_banded_scalar_with_hd(ref, ref_len, read, read_len, max_dist, UINT32_MAX, out_end_pos);
}
