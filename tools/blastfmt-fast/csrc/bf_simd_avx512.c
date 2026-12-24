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

int bf_scan_lower_avx512(
    const uint8_t *data, size_t len,
    uint32_t *pos, uint8_t *in_run, uint32_t *run_start,
    BfInterval *out, size_t cap, size_t *out_len
) {
    const __m512i v_nl = _mm512_set1_epi8('\n');
    const __m512i v_cr = _mm512_set1_epi8('\r');
    const __m512i v_sp = _mm512_set1_epi8(' ');
    const __m512i v_tb = _mm512_set1_epi8('\t');
    const __m512i v_a  = _mm512_set1_epi8('a');
    const __m512i v_z  = _mm512_set1_epi8('z');

    uint32_t p = *pos;
    uint8_t run = *in_run;
    uint32_t rs = *run_start;
    size_t n = *out_len;
    int overflow = 0;
    size_t i = 0;

    while (i + 64 <= len) {
        /* Unaligned load only: zero aligned zmm memory ops. */
        __m512i v = _mm512_loadu_si512((const void *)(data + i));
        __mmask64 ws_mask = _mm512_cmpeq_epi8_mask(v, v_nl)
                          | _mm512_cmpeq_epi8_mask(v, v_cr)
                          | _mm512_cmpeq_epi8_mask(v, v_sp)
                          | _mm512_cmpeq_epi8_mask(v, v_tb);
        __mmask64 lo_mask = _mm512_cmpge_epu8_mask(v, v_a)
                          & _mm512_cmple_epu8_mask(v, v_z);

        if (ws_mask == 0) {
            if (lo_mask == 0) {
                if (run) {
                    emit_interval(out, cap, &n, &overflow, rs, p - 1);
                    run = 0;
                }
                p += 64;
                i += 64;
                continue;
            }
            if (lo_mask == ~0ULL) {
                if (!run) {
                    run = 1;
                    rs = p;
                }
                p += 64;
                i += 64;
                continue;
            }
            uint32_t rem = 64;
            uint64_t cur_lo = (uint64_t)lo_mask;
            while (rem > 0) {
                if (run) {
                    uint64_t inv = ~cur_lo;
                    uint32_t ones = (inv == 0) ? rem : (uint32_t)__builtin_ctzll(inv);
                    if (ones > rem) ones = rem;
                    p += ones;
                    rem -= ones;
                    if (rem > 0) {
                        emit_interval(out, cap, &n, &overflow, rs, p - 1);
                        run = 0;
                        cur_lo >>= ones;
                    }
                } else {
                    uint32_t zeros = (cur_lo == 0) ? rem : (uint32_t)__builtin_ctzll(cur_lo);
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
            i += 64;
            continue;
        }

        uint64_t non_ws = ~(uint64_t)ws_mask;
        uint64_t lo_nws = (uint64_t)lo_mask & non_ws;
        if (lo_nws == 0) {
            if (run) {
                emit_interval(out, cap, &n, &overflow, rs, p - 1);
                run = 0;
            }
            p += (uint32_t)__builtin_popcountll(non_ws);
            i += 64;
            continue;
        }
        if (lo_nws == non_ws) {
            if (!run) {
                run = 1;
                rs = p;
            }
            p += (uint32_t)__builtin_popcountll(non_ws);
            i += 64;
            continue;
        }

        while (non_ws) {
            int bit = __builtin_ctzll(non_ws);
            uint64_t m = 1ULL << bit;
            non_ws &= (non_ws - 1ULL);
            if ((uint64_t)lo_mask & m) {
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
        i += 64;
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

size_t bf_find_byte_avx512(const uint8_t *data, size_t len, uint8_t needle) {
    const __m512i vn = _mm512_set1_epi8((char)needle);
    size_t i = 0;
    while (i + 64 <= len) {
        __m512i v = _mm512_loadu_si512((const void *)(data + i));
        __mmask64 m = _mm512_cmpeq_epi8_mask(v, vn);
        if (m) {
            return i + (size_t)__builtin_ctzll((uint64_t)m);
        }
        i += 64;
    }
    return i + bf_find_byte_scalar(data + i, len - i, needle);
}
