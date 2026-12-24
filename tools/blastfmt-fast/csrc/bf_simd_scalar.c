#include "bf_simd.h"
#include <string.h>

static inline int is_ws(uint8_t c) {
    return c == '\n' || c == '\r' || c == ' ' || c == '\t';
}

int bf_scan_lower_scalar(
    const uint8_t *data, size_t len,
    uint32_t *pos, uint8_t *in_run, uint32_t *run_start,
    BfInterval *out, size_t cap, size_t *out_len
) {
    uint32_t p = *pos;
    uint8_t run = *in_run;
    uint32_t rs = *run_start;
    size_t n = *out_len;
    int overflow = 0;

    for (size_t i = 0; i < len; ++i) {
        uint8_t c = data[i];
        if (is_ws(c)) {
            continue;
        }
        int lo = (c >= 'a' && c <= 'z');
        if (lo) {
            if (!run) {
                run = 1;
                rs = p;
            }
        } else if (run) {
            if (n < cap) {
                out[n].from = rs;
                out[n].to = p - 1;
            } else {
                overflow = 1;
            }
            n++;
            run = 0;
        }
        p++;
    }

    *pos = p;
    *in_run = run;
    *run_start = rs;
    *out_len = n;
    return overflow;
}

size_t bf_find_byte_scalar(const uint8_t *data, size_t len, uint8_t needle) {
    const uint8_t *hit = (const uint8_t *)memchr(data, needle, len);
    return hit ? (size_t)(hit - data) : len;
}
