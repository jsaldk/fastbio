#include "simd_kernels.h"
#include <stdlib.h>
#include <string.h>

static inline void record_ssv_hit(
    int32_t pos,
    int32_t seq_len,
    int32_t win_pad_left,
    int32_t win_pad_right,
    uint8_t score,
    ifast_ssv_hit_t* out_hits,
    size_t* n_hits,
    size_t max_hits
) {
    int32_t s = pos - win_pad_left;
    if (s < 0) s = 0;
    int32_t e = pos + win_pad_right;
    if (e >= seq_len) e = seq_len - 1;
    if (*n_hits > 0 && s <= out_hits[*n_hits - 1].end + 1) {
        if (e > out_hits[*n_hits - 1].end) out_hits[*n_hits - 1].end = e;
        if (score > out_hits[*n_hits - 1].max_u8) out_hits[*n_hits - 1].max_u8 = score;
    } else if (*n_hits < max_hits) {
        out_hits[*n_hits].start = s;
        out_hits[*n_hits].end = e;
        out_hits[*n_hits].max_u8 = score;
        (*n_hits)++;
    }
}

size_t ifast_ssv_scan_scalar(
    const uint8_t* seq,
    size_t seq_len,
    const uint8_t* rbv,
    int32_t m_states,
    int32_t q_vecs,
    uint8_t bias_b,
    uint8_t thresh_u8,
    int32_t win_pad_left,
    int32_t win_pad_right,
    ifast_ssv_hit_t* out_hits,
    size_t max_hits
) {
    (void)q_vecs;
    if (seq_len == 0 || m_states <= 0) return 0;

    uint8_t stack_dp[2048];
    uint8_t* dp = (m_states <= 2048) ? stack_dp : (uint8_t*)malloc((size_t)m_states);
    if (!dp) return 0;
    memset(dp, 0, (size_t)m_states);

    size_t n_hits = 0;
    int32_t slen = (int32_t)seq_len;

    for (size_t i = 0; i < seq_len; ++i) {
        uint8_t sym = seq[i];
        if (sym > 4) sym = 4;
        const uint8_t* costs = rbv + (size_t)sym * (size_t)m_states;
        uint8_t prev = 0;
        uint8_t row_max = 0;
        int32_t k_max = m_states / 2;

        for (int32_t k = 0; k < m_states; ++k) {
            uint8_t cur = dp[k];
            uint32_t added = (uint32_t)prev + (uint32_t)bias_b;
            if (added > 255u) added = 255u;
            uint8_t c = costs[k];
            uint8_t val = (added > c) ? (uint8_t)(added - c) : 0;
            dp[k] = val;
            if (val > row_max) {
                row_max = val;
                k_max = k;
            }
            prev = cur;
        }

        if (row_max >= thresh_u8) {
            int32_t slack = win_pad_left - m_states;
            if (slack < 12) slack = 12;
            if (slack > 32) slack = 32;
            int32_t pl = (k_max + 1) + slack;
            int32_t pr = (m_states - k_max) + slack;
            if (pl > win_pad_left) pl = win_pad_left;
            if (pr > win_pad_right) pr = win_pad_right;
            record_ssv_hit((int32_t)i, slen, pl, pr, row_max, out_hits, &n_hits, max_hits);
        }
    }

    if (dp != stack_dp) free(dp);
    return n_hits;
}
