#include "cdbfasta_simd.h"

#include <string.h>

size_t cdbfasta_scan_fasta_starts_scalar(
    const uint8_t *buf,
    size_t len,
    uint8_t delim,
    int check_zero,
    uint64_t base_off,
    uint64_t *out,
    size_t cap) {
    size_t count = 0;
    if (len == 0) {
        return 0;
    }
    if (check_zero && buf[0] == delim) {
        if (out && count < cap) {
            out[count] = base_off;
        }
        count++;
    }
    size_t i = 0;
    while (i + 1 < len) {
        const uint8_t *p = (const uint8_t *)memchr(buf + i, '\n', len - 1 - i);
        if (!p) {
            break;
        }
        size_t idx = (size_t)(p - buf);
        if (buf[idx + 1] == delim) {
            if (out && count < cap) {
                out[count] = base_off + (uint64_t)(idx + 1);
            }
            count++;
        }
        i = idx + 1;
    }
    return count;
}

size_t cdbfasta_scan_newlines_scalar(
    const uint8_t *buf,
    size_t len,
    uint64_t base_off,
    uint64_t *out,
    size_t cap) {
    size_t count = 0;
    size_t i = 0;
    while (i < len) {
        const uint8_t *p = (const uint8_t *)memchr(buf + i, '\n', len - i);
        if (!p) {
            break;
        }
        size_t idx = (size_t)(p - buf);
        if (out && count < cap) {
            out[count] = base_off + (uint64_t)idx;
        }
        count++;
        i = idx + 1;
    }
    return count;
}

size_t cdbfasta_find_byte_scalar(const uint8_t *buf, size_t len, uint8_t needle) {
    if (len == 0) {
        return 0;
    }
    const uint8_t *p = (const uint8_t *)memchr(buf, (int)needle, len);
    return p ? (size_t)(p - buf) : len;
}

void cdbfasta_ascii_tolower_scalar(const uint8_t *src, uint8_t *dst, size_t len) {
    for (size_t i = 0; i < len; i++) {
        uint8_t c = src[i];
        dst[i] = (uint8_t)((c >= 'A' && c <= 'Z') ? (c + 32u) : c);
    }
}

void cdbfasta_djb_hash_batch(
    const uint8_t *buf,
    const uint64_t *offs,
    const uint32_t *lens,
    size_t n,
    int to_lower,
    uint32_t *out_hashes) {
    if (!to_lower) {
        for (size_t i = 0; i < n; i++) {
            const uint8_t *p = buf + offs[i];
            uint32_t l = lens[i];
            uint32_t h = 5381u;
            uint32_t j = 0;
            for (; j + 4 <= l; j += 4) {
                h = ((h << 5) + h) ^ (uint32_t)p[j];
                h = ((h << 5) + h) ^ (uint32_t)p[j + 1];
                h = ((h << 5) + h) ^ (uint32_t)p[j + 2];
                h = ((h << 5) + h) ^ (uint32_t)p[j + 3];
            }
            for (; j < l; j++) {
                h = ((h << 5) + h) ^ (uint32_t)p[j];
            }
            out_hashes[i] = h;
        }
    } else {
        for (size_t i = 0; i < n; i++) {
            const uint8_t *p = buf + offs[i];
            uint32_t l = lens[i];
            uint32_t h = 5381u;
            for (uint32_t j = 0; j < l; j++) {
                uint8_t c = p[j];
                if (c >= 'A' && c <= 'Z') {
                    c = (uint8_t)(c + 32u);
                }
                h = ((h << 5) + h) ^ (uint32_t)c;
            }
            out_hashes[i] = h;
        }
    }
}
