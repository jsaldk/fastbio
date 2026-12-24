#include <stdint.h>

extern "C" __global__ void snap_eval_cands_kernel(
    const uint8_t *genome,
    uint64_t genome_len,
    const uint8_t *reads_fwd,
    const uint8_t *reads_rc,
    const uint32_t *read_lens,
    const uint32_t *read_offs,
    const uint64_t *cand_pos,
    const uint8_t *cand_rc,
    const uint32_t *cand_read_idx,
    uint32_t total_cands,
    uint32_t max_dist,
    uint32_t *out_dists,
    uint32_t *out_ends
) {
    uint32_t cid = blockIdx.x * blockDim.x + threadIdx.x;
    if (cid >= total_cands) return;

    uint32_t ridx = cand_read_idx[cid];
    uint32_t rlen = read_lens[ridx];
    uint32_t roff = read_offs[ridx];
    const uint8_t *read = cand_rc[cid] ? (reads_rc + roff) : (reads_fwd + roff);

    uint64_t pos = cand_pos[cid];
    uint64_t win_start = (pos > (uint64_t)max_dist) ? (pos - (uint64_t)max_dist) : 0ULL;
    uint64_t win_end = pos + (uint64_t)rlen + (uint64_t)max_dist;
    if (win_end > genome_len) win_end = genome_len;
    if (win_end <= win_start || rlen == 0) {
        out_dists[cid] = (rlen == 0) ? 0u : (max_dist + 1u);
        out_ends[cid] = 0u;
        return;
    }

    uint32_t width = (uint32_t)(win_end - win_start);
    const uint8_t *ref = genome + win_start;
    uint32_t inf = max_dist + 1u;

    /* Fast exact/1-mismatch Hamming check centered at max_dist */
    if (width >= rlen + max_dist) {
        uint32_t hd = 0u;
        for (uint32_t i = 0; i < rlen; i++) {
            uint8_t a = ref[max_dist + i];
            uint8_t b = read[i];
            if (a != b || a >= 4u || b >= 4u) {
                hd++;
                if (hd > 1u) break;
            }
        }
        if (hd <= 1u) {
            out_dists[cid] = hd;
            out_ends[cid] = rlen + max_dist;
            return;
        }
    }

    if (width > 512u) {
        /* Safe fallback for unusually wide windows */
        uint32_t hd = 0u;
        uint32_t off = (width >= rlen + max_dist) ? max_dist : 0u;
        uint32_t cmp = (off + rlen <= width) ? rlen : (width - off);
        for (uint32_t i = 0; i < cmp; i++) {
            uint8_t a = ref[off + i];
            uint8_t b = read[i];
            if (a != b || a >= 4u || b >= 4u) {
                hd++;
                if (hd > max_dist) { hd = inf; break; }
            }
        }
        out_dists[cid] = hd;
        out_ends[cid] = off + cmp;
        return;
    }

    uint16_t prev[513];
    uint16_t curr[513];
    uint32_t free_start = 2u * max_dist;
    for (uint32_t j = 0; j <= width; j++) {
        prev[j] = (j <= free_start) ? 0u : (uint16_t)inf;
    }

    for (uint32_t i = 0; i < rlen; i++) {
        uint8_t r = read[i];
        uint32_t j_lo = (i > 0u) ? i : 1u;
        uint32_t j_hi = i + 1u + 2u * max_dist;
        if (j_hi > width) j_hi = width;

        if (j_lo > 1u) {
            curr[j_lo - 1u] = (uint16_t)inf;
        } else {
            curr[0] = (uint16_t)((i + 1u <= inf) ? (i + 1u) : inf);
        }
        prev[j_hi] = (i == 0u && j_hi <= free_start) ? 0u : (uint16_t)inf;
        if (j_hi < width) {
            prev[j_hi + 1u] = (uint16_t)inf;
        }

        uint32_t row_min = inf;
        for (uint32_t j = j_lo; j <= j_hi; j++) {
            uint8_t g = ref[j - 1u];
            uint32_t cost = (r != g || r >= 4u || g >= 4u) ? 1u : 0u;
            uint32_t sub = prev[j - 1u] + cost;
            uint32_t del = prev[j] + 1u;
            uint32_t ins = curr[j - 1u] + 1u;
            uint32_t v = sub;
            if (del < v) v = del;
            if (ins < v) v = ins;
            if (v > inf) v = inf;
            curr[j] = (uint16_t)v;
            if (v < row_min) row_min = v;
        }
        if (row_min > max_dist) {
            out_dists[cid] = inf;
            out_ends[cid] = rlen;
            return;
        }
        if (j_lo > 1u) prev[j_lo - 1u] = (uint16_t)inf;
        for (uint32_t j = j_lo; j <= j_hi; j++) {
            prev[j] = curr[j];
        }
        prev[0] = curr[0];
    }

    uint32_t best = inf;
    uint32_t best_j = rlen;
    int64_t target = (int64_t)rlen + (int64_t)max_dist;
    int64_t best_off = (int64_t)1 << 30;
    uint32_t end_lo = (rlen > 0u) ? rlen : 1u;
    uint32_t end_hi = rlen + 2u * max_dist;
    if (end_hi > width) end_hi = width;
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
    out_dists[cid] = best;
    out_ends[cid] = best_j;
}
