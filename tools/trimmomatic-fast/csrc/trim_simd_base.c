#include "trim_simd.h"
#include <math.h>
#include <string.h>

static inline uint64_t pack_ch_fwd(uint8_t c) {
    switch (c) {
        case 'A': return 1ULL;
        case 'T': return 2ULL;
        case 'C': return 4ULL;
        case 'G': return 8ULL;
        default:  return 0ULL;
    }
}

static inline uint64_t pack_ch_rev(uint8_t c) {
    switch (c) {
        case 'A': return 2ULL;
        case 'T': return 1ULL;
        case 'C': return 8ULL;
        case 'G': return 4ULL;
        default:  return 0ULL;
    }
}

static inline uint64_t calc_single_mask(size_t rem) {
    if (rem >= 16) return UINT64_MAX;
    if (rem == 0) return 0ULL;
    return UINT64_MAX << ((16 - rem) * 4);
}

void tm_pack_external_scalar(const uint8_t *seq, size_t len, uint64_t *out) {
    if (len == 0) return;
    uint64_t pack = 0;
    size_t offset = 0;
    for (size_t i = 0; i < 15; i++) {
        uint64_t v = (offset < len) ? pack_ch_fwd(seq[offset]) : 0ULL;
        pack = (pack << 4) | v;
        offset++;
    }
    for (size_t i = 0; i < len; i++) {
        uint64_t v = (offset < len) ? pack_ch_fwd(seq[offset]) : 0ULL;
        pack = (pack << 4) | v;
        out[i] = pack;
        offset++;
    }
}

void tm_pack_palindrome_scalar(const uint8_t *prefix, size_t plen,
                               const uint8_t *seq, size_t slen,
                               int reverse, uint64_t *out) {
    size_t total = plen + slen;
    if (total < 16) return;
    uint64_t pack = 0;
    if (!reverse) {
        for (size_t i = 0; i < plen; i++) {
            pack = (pack << 4) | pack_ch_fwd(prefix[i]);
            if (i >= 15) out[i - 15] = pack;
        }
        for (size_t j = 0; j < slen; j++) {
            size_t idx = plen + j;
            pack = (pack << 4) | pack_ch_fwd(seq[j]);
            if (idx >= 15) out[idx - 15] = pack;
        }
    } else {
        for (size_t i = 0; i < plen; i++) {
            pack = (pack >> 4) | (pack_ch_rev(prefix[i]) << 60);
            if (i >= 15) out[i - 15] = pack;
        }
        for (size_t j = 0; j < slen; j++) {
            size_t idx = plen + j;
            pack = (pack >> 4) | (pack_ch_rev(seq[j]) << 60);
            if (idx >= 15) out[idx - 15] = pack;
        }
    }
}

size_t tm_scan_seeds_masked_scalar(const uint64_t *read_pack, size_t read_len, size_t max_i,
                                   const uint64_t *adapt_pack, size_t num_seeds,
                                   uint64_t fixed_mask, int stride, int max_bits,
                                   int32_t *out_offsets, size_t out_cap) {
    if (max_i == 0 || num_seeds == 0) return 0;
    size_t count = 0;
    for (size_t j = 0; j < num_seeds; j++) {
        uint64_t ap = adapt_pack[j];
        int32_t j_off = (int32_t)(j * (size_t)stride);
        for (size_t i = 0; i < max_i; i++) {
            uint64_t m = calc_single_mask(read_len - i) & fixed_mask;
            int bits = __builtin_popcountll((read_pack[i] ^ ap) & m);
            if (bits <= max_bits) {
                if (count < out_cap) {
                    out_offsets[count] = (int32_t)i - j_off;
                }
                count++;
            }
        }
    }
    return count;
}

static inline int base_to_2bit(uint8_t c) {
    switch (c) {
        case 'A': return 0;
        case 'C': return 1;
        case 'G': return 2;
        case 'T': return 3;
        default:  return -1;
    }
}

int64_t tm_scan_pigeonhole_3x5_scalar(const uint8_t *seq, size_t read_len, size_t max_i,
                                      const uint64_t *lut0, const uint64_t *lut1, const uint64_t *lut2,
                                      const uint8_t *seed_ascii16, const int32_t *seed_j_off,
                                      const uint32_t *seed_adapter_idx, size_t num_seeds,
                                      int seed_max_miss,
                                      TmSeedHit *out_hits, size_t out_cap) {
    if (max_i == 0 || num_seeds == 0) return 0;
    if (read_len > 1024) return -1;

    uint8_t b2[1024];
    for (size_t i = 0; i < read_len; i++) {
        int v = base_to_2bit(seq[i]);
        if (v < 0) return -1;
        b2[i] = (uint8_t)v;
    }

    size_t count = 0;
    size_t full_end = (read_len >= 16) ? (read_len - 15) : 0;
    if (full_end > max_i) full_end = max_i;

    if (full_end > 0) {
        uint16_t k5[1024];
        uint32_t code = ((uint32_t)b2[0] << 6) | ((uint32_t)b2[1] << 4) |
                        ((uint32_t)b2[2] << 2) | (uint32_t)b2[3];
        size_t n5 = full_end + 10;
        for (size_t p = 0; p < n5; p++) {
            code = ((code << 2) | (uint32_t)b2[p + 4]) & 0x3FFU;
            k5[p] = (uint16_t)code;
        }
        for (size_t i = 0; i < full_end; i++) {
            uint64_t cand = lut0[k5[i]] | lut1[k5[i + 5]] | lut2[k5[i + 10]];
            while (cand) {
                int s = __builtin_ctzll(cand);
                cand &= cand - 1;
                const uint8_t *ap = seed_ascii16 + (size_t)s * 16;
                int miss = 0;
                for (int k = 0; k < 16; k++) {
                    miss += (seq[i + (size_t)k] != ap[k]);
                }
                if (miss <= seed_max_miss) {
                    if (count < out_cap) {
                        out_hits[count].offset = (int32_t)i - seed_j_off[s];
                        out_hits[count].adapter_idx = seed_adapter_idx[s];
                    }
                    count++;
                }
            }
        }
    }

    for (size_t i = full_end; i < max_i; i++) {
        size_t rem = read_len - i;
        for (size_t s = 0; s < num_seeds; s++) {
            const uint8_t *ap = seed_ascii16 + s * 16;
            int miss = 0;
            for (size_t k = 0; k < rem; k++) {
                miss += (seq[i + k] != ap[k]);
            }
            if (miss <= seed_max_miss) {
                if (count < out_cap) {
                    out_hits[count].offset = (int32_t)i - seed_j_off[s];
                    out_hits[count].adapter_idx = seed_adapter_idx[s];
                }
                count++;
            }
        }
    }
    return (int64_t)count;
}

static inline uint32_t encode_5mer_ascii_fast(const uint8_t *s) {
    uint32_t w;
    memcpy(&w, s, 4);
    uint32_t lo4 = ((w & 0x06060606U) * 0x00820820U) >> 24;
    return lo4 | (((uint32_t)(s[4] >> 1) & 3U) << 8);
}

int64_t tm_scan_pigeonhole_3x5_packed_scalar(const uint8_t *seq, size_t read_len, size_t max_i,
                                             const uint64_t *lut_packed,
                                             const uint8_t *seed_ascii16, const int32_t *seed_j_off,
                                             const uint32_t *seed_adapter_idx, size_t num_seeds,
                                             int seed_max_miss,
                                             TmSeedHit *out_hits, size_t out_cap) {
    if (max_i == 0 || num_seeds == 0) return 0;

    for (size_t i = 0; i < read_len; i++) {
        uint8_t c = seq[i];
        if (c != 'A' && c != 'C' && c != 'G' && c != 'T') return -1;
    }

    size_t count = 0;
    size_t full_end = (read_len >= 16) ? (read_len - 15) : 0;
    if (full_end > max_i) full_end = max_i;

    if (full_end > 0) {
        size_t n5 = full_end + 10;
        for (size_t p = 0; p < n5; p++) {
            uint64_t m = lut_packed[encode_5mer_ascii_fast(seq + p)];
            if (!m) continue;
            uint64_t parts[3] = { m & 0x1FFFFFULL, (m >> 21) & 0x1FFFFFULL, (m >> 42) & 0x1FFFFFULL };
            for (int k = 0; k < 3; k++) {
                uint64_t cand = parts[k];
                if (!cand) continue;
                size_t off = (size_t)k * 5;
                if (p < off) continue;
                size_t i = p - off;
                if (i >= full_end) continue;
                do {
                    int s = __builtin_ctzll(cand);
                    cand &= cand - 1;
                    const uint8_t *ap = seed_ascii16 + (size_t)s * 16;
                    int miss = 0;
                    for (int b = 0; b < 16; b++) {
                        miss += (seq[i + (size_t)b] != ap[b]);
                    }
                    if (miss <= seed_max_miss) {
                        if (count < out_cap) {
                            out_hits[count].offset = (int32_t)i - seed_j_off[s];
                            out_hits[count].adapter_idx = seed_adapter_idx[s];
                        }
                        count++;
                    }
                } while (cand);
            }
        }
    }

    for (size_t i = full_end; i < max_i; i++) {
        size_t rem = read_len - i;
        for (size_t s = 0; s < num_seeds; s++) {
            const uint8_t *ap = seed_ascii16 + s * 16;
            int miss = 0;
            for (size_t k = 0; k < rem; k++) {
                miss += (seq[i + k] != ap[k]);
            }
            if (miss <= seed_max_miss) {
                if (count < out_cap) {
                    out_hits[count].offset = (int32_t)i - seed_j_off[s];
                    out_hits[count].adapter_idx = seed_adapter_idx[s];
                }
                count++;
            }
        }
    }
    return (int64_t)count;
}

int32_t tm_find_palindrome_hit_scalar(const uint64_t *pack1, size_t len1,
                                      const uint64_t *pack2, size_t len2,
                                      size_t prefix_len,
                                      int32_t start_count, int32_t max_count,
                                      int max_bits) {
    size_t min_len = (len1 < len2) ? len1 : len2;
    if (prefix_len >= min_len || start_count >= max_count) return -1;

    int32_t seed_skip = (prefix_len > 16) ? (int32_t)(prefix_len - 16) : 0;
    if (start_count < seed_skip) start_count = seed_skip;

    int32_t steps = start_count - seed_skip;
    int32_t evens = (start_count >> 1) - (seed_skip >> 1);
    int32_t max_ref_inc = (int32_t)(min_len - 1 - prefix_len);
    int32_t ref_inc = (evens < max_ref_inc) ? evens : max_ref_inc;

    size_t ref_idx = prefix_len + (size_t)ref_inc;
    size_t test_idx = (size_t)(seed_skip + (steps - ref_inc));
    int32_t count = start_count;

    while (count < max_count) {
        uint64_t ref1 = pack1[ref_idx];
        uint64_t ref2 = pack2[ref_idx];
        if ((test_idx < len2 && __builtin_popcountll(ref1 ^ pack2[test_idx]) <= max_bits) ||
            (test_idx < len1 && __builtin_popcountll(ref2 ^ pack1[test_idx]) <= max_bits)) {
            return count;
        }
        count++;
        size_t next_ref = ref_idx + 1;
        if ((count & 1) == 0 && next_ref < len1 && next_ref < len2) {
            ref_idx = next_ref;
        } else {
            test_idx++;
        }
    }
    return -1;
}

static inline uint8_t comp_acgt_strict(uint8_t c) {
    switch (c) {
        case 'A': return 'T';
        case 'T': return 'A';
        case 'C': return 'G';
        case 'G': return 'C';
        default:  return 0;
    }
}

int32_t tm_find_palindrome_hit_ascii_scalar(const uint8_t *p1, size_t plen1,
                                            const uint8_t *s1, size_t slen1,
                                            const uint8_t *p2, size_t plen2,
                                            const uint8_t *s2, size_t slen2,
                                            int32_t start_count, int32_t max_count,
                                            int seed_max_miss) {
    size_t total1 = plen1 + slen1;
    size_t total2 = plen2 + slen2;
    if (total1 < 16 || total2 < 16) return -1;
    if (total1 > 1024 || total2 > 1024) return -2;

    size_t len1 = total1 - 15;
    size_t len2 = total2 - 15;
    size_t min_len = (len1 < len2) ? len1 : len2;
    if (plen1 >= min_len || start_count >= max_count) return -1;

    uint8_t buf1[1024];
    uint8_t rev2[1024];
    memcpy(buf1, p1, plen1);
    memcpy(buf1 + plen1, s1, slen1);
    for (size_t i = 0; i < total1; i++) {
        uint8_t c = buf1[i];
        if (c != 'A' && c != 'C' && c != 'G' && c != 'T') return -2;
    }
    for (size_t i = 0; i < plen2; i++) {
        uint8_t rc = comp_acgt_strict(p2[i]);
        if (!rc) return -2;
        rev2[total2 - 1 - i] = rc;
    }
    for (size_t i = 0; i < slen2; i++) {
        uint8_t rc = comp_acgt_strict(s2[i]);
        if (!rc) return -2;
        rev2[total2 - 1 - (plen2 + i)] = rc;
    }

    int32_t seed_skip = (plen1 > 16) ? (int32_t)(plen1 - 16) : 0;
    if (start_count < seed_skip) start_count = seed_skip;
    int32_t steps = start_count - seed_skip;
    int32_t evens = (start_count >> 1) - (seed_skip >> 1);
    int32_t max_ref_inc = (int32_t)(min_len - 1 - plen1);
    int32_t ref_inc = (evens < max_ref_inc) ? evens : max_ref_inc;

    size_t ref_idx = plen1 + (size_t)ref_inc;
    size_t test_idx = (size_t)(seed_skip + (steps - ref_inc));
    size_t r2_off = total2 - 16;
    int32_t count = start_count;

    while (count < max_count) {
        if (test_idx < len2) {
            int miss = 0;
            const uint8_t *a = buf1 + ref_idx;
            const uint8_t *b = rev2 + (r2_off - test_idx);
            for (int k = 0; k < 16; k++) miss += (a[k] != b[k]);
            if (miss <= seed_max_miss) return count;
        }
        if (test_idx < len1) {
            int miss = 0;
            const uint8_t *a = buf1 + test_idx;
            const uint8_t *b = rev2 + (r2_off - ref_idx);
            for (int k = 0; k < 16; k++) miss += (a[k] != b[k]);
            if (miss <= seed_max_miss) return count;
        }
        count++;
        size_t next_ref = ref_idx + 1;
        if ((count & 1) == 0 && next_ref < len1 && next_ref < len2) {
            ref_idx = next_ref;
        } else {
            test_idx++;
        }
    }
    return -1;
}

size_t tm_leading_scalar(const uint8_t *seq, const uint8_t *qual, size_t len,
                         int phred_offset, int min_qual) {
    for (size_t i = 0; i < len; i++) {
        int q = (seq[i] == 'N') ? 0 : ((int)qual[i] - phred_offset);
        if (q >= min_qual) return i;
    }
    return len;
}

size_t tm_trailing_scalar(const uint8_t *seq, const uint8_t *qual, size_t len,
                          int phred_offset, int min_qual) {
    if (len <= 1) return 0;
    for (size_t i = len - 1; i > 0; i--) {
        int q = (seq[i] == 'N') ? 0 : ((int)qual[i] - phred_offset);
        if (q >= min_qual) return i + 1;
    }
    return 0;
}

int64_t tm_avgqual_sum_scalar(const uint8_t *seq, const uint8_t *qual, size_t len,
                              int phred_offset) {
    int64_t sum = 0;
    for (size_t i = 0; i < len; i++) {
        int q = (seq[i] == 'N') ? 0 : ((int)qual[i] - phred_offset);
        sum += q;
    }
    return sum;
}

void tm_compute_eff_qual_i16_scalar(const uint8_t *seq, const uint8_t *qual, size_t len,
                                    int phred_offset, int16_t *out) {
    for (size_t i = 0; i < len; i++) {
        out[i] = (seq[i] == 'N') ? 0 : (int16_t)((int)qual[i] - phred_offset);
    }
}

size_t tm_sliding_window_scalar(const uint8_t *seq, const uint8_t *qual, size_t len,
                                int phred_offset, int win_len, float req_qual) {
    if (win_len <= 0 || len < (size_t)win_len) return 0;
    float total_req = req_qual * (float)win_len;
    int32_t total = 0;
    for (size_t i = 0; i < (size_t)win_len; i++) {
        total += (seq[i] == 'N') ? 0 : ((int32_t)qual[i] - phred_offset);
    }
    if ((float)total < total_req) return 0;

    size_t keep = len;
    size_t limit = len - (size_t)win_len;
    for (size_t i = 0; i < limit; i++) {
        int32_t q_old = (seq[i] == 'N') ? 0 : ((int32_t)qual[i] - phred_offset);
        int32_t q_new = (seq[i + (size_t)win_len] == 'N') ? 0 : ((int32_t)qual[i + (size_t)win_len] - phred_offset);
        total = total - q_old + q_new;
        if ((float)total < total_req) {
            keep = i + (size_t)win_len;
            break;
        }
    }

    size_t i = keep;
    while (i > 1) {
        int32_t q_last = (seq[i - 1] == 'N') ? 0 : ((int32_t)qual[i - 1] - phred_offset);
        if ((float)q_last >= req_qual) break;
        i--;
    }
    return (i < 1) ? 0 : i;
}

void tm_phred_shift_scalar(const uint8_t *src, uint8_t *dst, size_t len, int delta) {
    for (size_t i = 0; i < len; i++) {
        dst[i] = (uint8_t)((int)src[i] + delta);
    }
}
