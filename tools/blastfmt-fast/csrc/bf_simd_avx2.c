#include "bf_simd.h"
#include <immintrin.h>

static inline void emit_interval(BfInterval *out, size_t cap, size_t *n, int *overflow, uint32_t from, uint32_t to) {
    if (*n < cap) {
        out[*n].from = from;
        out[*n].to = to;
    } else {
        *overflow = 1;
    }
    (*n)++;
}

int bf_scan_lower_avx2(
    const uint8_t *data, size_t len,
    uint32_t *pos, uint8_t *in_run, uint32_t *run_start,
    BfInterval *out, size_t cap, size_t *out_len
) {
    const __m256i v_nl = _mm256_set1_epi8('\n');
    const __m256i v_cr = _mm256_set1_epi8('\r');
    const __m256i v_sp = _mm256_set1_epi8(' ');
    const __m256i v_tb = _mm256_set1_epi8('\t');
    /* Map 'a'..'z' to signed [-128, -103] via sub ('a' + 128) and cmpgt -103 */
    const __m256i v_lo_off = _mm256_set1_epi8((char)(uint8_t)(0x80u - 'a'));
    const __m256i v_lo_lim = _mm256_set1_epi8((char)(int8_t)(-128 + 26));

    uint32_t p = *pos;
    uint8_t run = *in_run;
    uint32_t rs = *run_start;
    size_t n = *out_len;
    int overflow = 0;
    size_t i = 0;

    while (i + 32 <= len) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(data + i));
        __m256i ws = _mm256_or_si256(
            _mm256_or_si256(_mm256_cmpeq_epi8(v, v_nl), _mm256_cmpeq_epi8(v, v_cr)),
            _mm256_or_si256(_mm256_cmpeq_epi8(v, v_sp), _mm256_cmpeq_epi8(v, v_tb))
        );
        uint32_t ws_mask = (uint32_t)_mm256_movemask_epi8(ws);
        __m256i shifted = _mm256_add_epi8(v, v_lo_off);
        __m256i lo_v = _mm256_cmpgt_epi8(v_lo_lim, shifted);
        uint32_t lo_mask = (uint32_t)_mm256_movemask_epi8(lo_v);

        if (ws_mask == 0) {
            if (lo_mask == 0) {
                if (run) {
                    emit_interval(out, cap, &n, &overflow, rs, p - 1);
                    run = 0;
                }
                p += 32;
                i += 32;
                continue;
            }
            if (lo_mask == 0xFFFFFFFFu) {
                if (!run) {
                    run = 1;
                    rs = p;
                }
                p += 32;
                i += 32;
                continue;
            }
            uint32_t rem = 32;
            uint32_t cur_lo = lo_mask;
            while (rem > 0) {
                if (run) {
                    uint32_t inv = ~cur_lo;
                    uint32_t ones = (inv == 0) ? rem : (uint32_t)__builtin_ctz(inv);
                    if (ones > rem) ones = rem;
                    p += ones;
                    rem -= ones;
                    if (rem > 0) {
                        emit_interval(out, cap, &n, &overflow, rs, p - 1);
                        run = 0;
                        cur_lo >>= ones;
                    }
                } else {
                    uint32_t zeros = (cur_lo == 0) ? rem : (uint32_t)__builtin_ctz(cur_lo);
                    if (zeros > rem) zeros = rem;
                    p += zeros;
                    rem -= zeros;
                    if (rem > 0) {
                        run = 1;
                        rs = p;
                        cur_lo >>= zeros;
                    }
                }
            }
            i += 32;
            continue;
        }

        uint32_t non_ws = ~ws_mask;
        if ((lo_mask & non_ws) == 0) {
            if (run) {
                emit_interval(out, cap, &n, &overflow, rs, p - 1);
                run = 0;
            }
            p += (uint32_t)__builtin_popcount(non_ws);
            i += 32;
            continue;
        }
        if ((lo_mask & non_ws) == non_ws) {
            if (!run) {
                run = 1;
                rs = p;
            }
            p += (uint32_t)__builtin_popcount(non_ws);
            i += 32;
            continue;
        }

        /* Mixed whitespace + transition: walk only set non-ws bits. */
        while (non_ws) {
            int bit = __builtin_ctz(non_ws);
            uint32_t m = 1u << bit;
            non_ws &= (non_ws - 1u);
            if (lo_mask & m) {
                if (!run) {
                    run = 1;
                    rs = p;
                }
            } else if (run) {
                emit_interval(out, cap, &n, &overflow, rs, p - 1);
                run = 0;
            }
            p++;
        }
        i += 32;
    }

    if (i < len) {
        overflow |= bf_scan_lower_scalar(data + i, len - i, &p, &run, &rs, out, cap, &n);
    }

    *pos = p;
    *in_run = run;
    *run_start = rs;
    *out_len = n;
    return overflow;
}

size_t bf_find_byte_avx2(const uint8_t *data, size_t len, uint8_t needle) {
    const __m256i vn = _mm256_set1_epi8((char)needle);
    size_t i = 0;
    while (i + 32 <= len) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(data + i));
        uint32_t m = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, vn));
        if (m) {
            return i + (size_t)__builtin_ctz(m);
        }
        i += 32;
    }
    return i + bf_find_byte_scalar(data + i, len - i, needle);
}
