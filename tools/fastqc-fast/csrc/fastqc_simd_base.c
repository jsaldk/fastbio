#include "fastqc_simd.h"
#include <string.h>

static inline uint8_t up_ascii(uint8_t c) {
    return (c >= 'a' && c <= 'z') ? (uint8_t)(c - 32) : c;
}

static inline uint32_t load_u32_unaligned(const uint8_t *p) {
    uint32_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}

static inline uint64_t load_u64_unaligned(const uint8_t *p) {
    uint64_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}

/* Uppercase-masked 8-byte tails for default 12-bp adapters (bytes 4..12) */
static inline int match_tail8(const uint8_t *p, uint64_t pat) {
    return (load_u64_unaligned(p) & 0xDFDFDFDFDFDFDFDFULL) == pat;
}

uint32_t fastqc_accum_seq_u8_scalar(
    const uint8_t *seq,
    size_t len,
    size_t gc_trunc_len,
    uint8_t *acc_a,
    uint8_t *acc_c,
    uint8_t *acc_g,
    uint8_t *acc_t,
    uint8_t *acc_n
) {
    uint32_t gc = 0;
    size_t n1 = gc_trunc_len < len ? gc_trunc_len : len;
    for (size_t i = 0; i < n1; ++i) {
        uint8_t u = (uint8_t)(seq[i] & 0xDF);
        uint8_t is_c = (uint8_t)(u == 'C');
        uint8_t is_g = (uint8_t)(u == 'G');
        acc_a[i] += (uint8_t)(u == 'A');
        acc_c[i] += is_c;
        acc_g[i] += is_g;
        acc_t[i] += (uint8_t)(u == 'T');
        acc_n[i] += (uint8_t)(u == 'N');
        gc += (uint32_t)(is_c + is_g);
    }
    for (size_t i = n1; i < len; ++i) {
        uint8_t u = (uint8_t)(seq[i] & 0xDF);
        acc_a[i] += (uint8_t)(u == 'A');
        acc_c[i] += (uint8_t)(u == 'C');
        acc_g[i] += (uint8_t)(u == 'G');
        acc_t[i] += (uint8_t)(u == 'T');
        acc_n[i] += (uint8_t)(u == 'N');
    }
    return gc;
}

void fastqc_flush_u8_to_u64_scalar(uint8_t *src, uint64_t *dst, size_t len) {
    for (size_t i = 0; i < len; ++i) {
        dst[i] += (uint64_t)src[i];
        src[i] = 0;
    }
}

void fastqc_scan_qual_scalar(
    const uint8_t *qual,
    size_t len,
    uint16_t *qual_hist_qpos,
    size_t stride,
    uint8_t *out_min,
    uint8_t *out_max,
    uint64_t *out_sum
) {
    uint8_t mn = 255;
    uint8_t mx = 0;
    uint64_t sum = 0;
    size_t i = 0;
    for (; i + 4 <= len; i += 4) {
        uint8_t q0 = qual[i];
        uint8_t q1 = qual[i + 1];
        uint8_t q2 = qual[i + 2];
        uint8_t q3 = qual[i + 3];
        if (q0 < mn) mn = q0; if (q0 > mx) mx = q0; sum += q0;
        if (q1 < mn) mn = q1; if (q1 > mx) mx = q1; sum += q1;
        if (q2 < mn) mn = q2; if (q2 > mx) mx = q2; sum += q2;
        if (q3 < mn) mn = q3; if (q3 > mx) mx = q3; sum += q3;
        qual_hist_qpos[(size_t)(q0 & 0x7F) * stride + i]++;
        qual_hist_qpos[(size_t)(q1 & 0x7F) * stride + i + 1]++;
        qual_hist_qpos[(size_t)(q2 & 0x7F) * stride + i + 2]++;
        qual_hist_qpos[(size_t)(q3 & 0x7F) * stride + i + 3]++;
    }
    for (; i < len; ++i) {
        uint8_t q = qual[i];
        if (q < mn) mn = q;
        if (q > mx) mx = q;
        sum += q;
        qual_hist_qpos[(size_t)(q & 0x7F) * stride + i]++;
    }
    *out_min = mn;
    *out_max = mx;
    *out_sum = sum;
}

void fastqc_scan_default_adapters_scalar(const uint8_t *seq, size_t len, int32_t out_pos[3]) {
    out_pos[0] = -1;
    out_pos[1] = -1;
    out_pos[2] = -1;
    if (len < 12) return;
    static const uint8_t p0_b[4] = {'A','G','A','T'};
    static const uint8_t p1_b[4] = {'A','T','G','G'};
    static const uint8_t p2_b[4] = {'C','T','G','T'};
    static const uint8_t t0_b[8] = {'C','G','G','A','A','G','A','G'};
    static const uint8_t t1_b[8] = {'A','A','T','T','C','T','C','G'};
    static const uint8_t t2_b[8] = {'C','T','C','T','T','A','T','A'};
    uint32_t p0, p1, p2;
    uint64_t t0, t1, t2;
    memcpy(&p0, p0_b, 4); memcpy(&p1, p1_b, 4); memcpy(&p2, p2_b, 4);
    memcpy(&t0, t0_b, 8); memcpy(&t1, t1_b, 8); memcpy(&t2, t2_b, 8);
    size_t limit = len - 12;
    for (size_t i = 0; i <= limit; ++i) {
        uint32_t w = load_u32_unaligned(seq + i) & 0xDFDFDFDFU;
        if (w == p0) {
            if (out_pos[0] < 0 && match_tail8(seq + i + 4, t0)) out_pos[0] = (int32_t)i;
        } else if (w == p1) {
            if (out_pos[1] < 0 && match_tail8(seq + i + 4, t1)) out_pos[1] = (int32_t)i;
        } else if (w == p2) {
            if (out_pos[2] < 0 && match_tail8(seq + i + 4, t2)) out_pos[2] = (int32_t)i;
        }
    }
}

int32_t fastqc_find_adapter_scalar(
    const uint8_t *seq,
    size_t len,
    const uint8_t *adapter,
    size_t adapter_len
) {
    if (adapter_len == 0 || len < adapter_len) return -1;
    uint8_t a0 = adapter[0];
    size_t limit = len - adapter_len;
    for (size_t i = 0; i <= limit; ++i) {
        if (up_ascii(seq[i]) == a0) {
            size_t j = 1;
            while (j < adapter_len && up_ascii(seq[i + j]) == adapter[j]) {
                j++;
            }
            if (j == adapter_len) return (int32_t)i;
        }
    }
    return -1;
}
