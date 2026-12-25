#include "trim_simd.h"
#include <immintrin.h>
#include <math.h>
#include <string.h>

static inline uint64_t calc_single_mask(size_t rem) {
    if (rem >= 16) return UINT64_MAX;
    if (rem == 0) return 0ULL;
    return UINT64_MAX << ((16 - rem) * 4);
}

static inline uint8_t pack_ch_fwd_u8(uint8_t c) {
    switch (c) {
        case 'A': return 1;
        case 'T': return 2;
        case 'C': return 4;
        case 'G': return 8;
        default:  return 0;
    }
}

static inline uint8_t pack_ch_rev_u8(uint8_t c) {
    switch (c) {
        case 'A': return 2;
        case 'T': return 1;
        case 'C': return 8;
        case 'G': return 4;
        default:  return 0;
    }
}

static inline void encode_bases_avx2(const uint8_t *seq, size_t len, int reverse, uint8_t *dst) {
    const __m256i vA = _mm256_set1_epi8('A');
    const __m256i vT = _mm256_set1_epi8('T');
    const __m256i vC = _mm256_set1_epi8('C');
    const __m256i vG = _mm256_set1_epi8('G');
    const __m256i mA = _mm256_set1_epi8(reverse ? 2 : 1);
    const __m256i mT = _mm256_set1_epi8(reverse ? 1 : 2);
    const __m256i mC = _mm256_set1_epi8(reverse ? 8 : 4);
    const __m256i mG = _mm256_set1_epi8(reverse ? 4 : 8);

    size_t i = 0;
    for (; i + 32 <= len; i += 32) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(seq + i));
        __m256i r = _mm256_and_si256(_mm256_cmpeq_epi8(v, vA), mA);
        r = _mm256_or_si256(r, _mm256_and_si256(_mm256_cmpeq_epi8(v, vT), mT));
        r = _mm256_or_si256(r, _mm256_and_si256(_mm256_cmpeq_epi8(v, vC), mC));
        r = _mm256_or_si256(r, _mm256_and_si256(_mm256_cmpeq_epi8(v, vG), mG));
        _mm256_storeu_si256((__m256i *)(dst + i), r);
    }
    if (!reverse) {
        for (; i < len; i++) dst[i] = pack_ch_fwd_u8(seq[i]);
    } else {
        for (; i < len; i++) dst[i] = pack_ch_rev_u8(seq[i]);
    }
}

void tm_pack_external_avx2(const uint8_t *seq, size_t len, uint64_t *out) {
    if (len == 0) return;
    uint8_t stack_nib[1040];
    if (len > 1024) {
        tm_pack_external_scalar(seq, len, out);
        return;
    }
    encode_bases_avx2(seq, len, 0, stack_nib);
    for (size_t i = 0; i < 16; i++) stack_nib[len + i] = 0;

    uint64_t pack = 0;
    for (size_t i = 0; i < 15; i++) {
        pack = (pack << 4) | (uint64_t)stack_nib[i];
    }
    for (size_t i = 0; i < len; i++) {
        pack = (pack << 4) | (uint64_t)stack_nib[i + 15];
        out[i] = pack;
    }
}

void tm_pack_palindrome_avx2(const uint8_t *prefix, size_t plen,
                             const uint8_t *seq, size_t slen,
                             int reverse, uint64_t *out) {
    size_t total = plen + slen;
    if (total < 16) return;
    if (total > 1024) {
        tm_pack_palindrome_scalar(prefix, plen, seq, slen, reverse, out);
        return;
    }
    uint8_t nib[1024];
    encode_bases_avx2(prefix, plen, reverse, nib);
    encode_bases_avx2(seq, slen, reverse, nib + plen);

    uint64_t pack = 0;
    if (!reverse) {
        for (size_t i = 0; i < 15; i++) {
            pack = (pack << 4) | (uint64_t)nib[i];
        }
        size_t n_out = total - 15;
        for (size_t i = 0; i < n_out; i++) {
            pack = (pack << 4) | (uint64_t)nib[i + 15];
            out[i] = pack;
        }
    } else {
        for (size_t i = 0; i < 15; i++) {
            pack = (pack >> 4) | ((uint64_t)nib[i] << 60);
        }
        size_t n_out = total - 15;
        for (size_t i = 0; i < n_out; i++) {
            pack = (pack >> 4) | ((uint64_t)nib[i + 15] << 60);
            out[i] = pack;
        }
    }
}

/* Compute 4 x 64-bit popcounts in one AVX2 register using pshufb + vpsadbw */
static inline __m256i popcnt_4x64_avx2(__m256i v, __m256i lut, __m256i mask0f, __m256i zero) {
    __m256i lo = _mm256_and_si256(v, mask0f);
    __m256i hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), mask0f);
    __m256i cnt8 = _mm256_add_epi8(_mm256_shuffle_epi8(lut, lo),
                                   _mm256_shuffle_epi8(lut, hi));
    return _mm256_sad_epu8(cnt8, zero);
}

size_t tm_scan_seeds_masked_avx2(const uint64_t *read_pack, size_t read_len, size_t max_i,
                                 const uint64_t *adapt_pack, size_t num_seeds,
                                 uint64_t fixed_mask, int stride, int max_bits,
                                 int32_t *out_offsets, size_t out_cap) {
    if (max_i == 0 || num_seeds == 0) return 0;

    const __m256i lut = _mm256_setr_epi8(
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4,
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4);
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    const __m256i zero = _mm256_setzero_si256();
    const __m256i v_fixed = _mm256_set1_epi64x((long long)fixed_mask);
    const __m256i v_thresh = _mm256_set1_epi64x((long long)(max_bits + 1));

    size_t full_end = (read_len >= 16) ? (read_len - 15) : 0;
    if (full_end > max_i) full_end = max_i;

    size_t count = 0;
    for (size_t j = 0; j < num_seeds; j++) {
        uint64_t ap = adapt_pack[j];
        __m256i v_ap = _mm256_set1_epi64x((long long)ap);
        int32_t j_off = (int32_t)(j * (size_t)stride);

        size_t i = 0;
        for (; i + 4 <= full_end; i += 4) {
            __m256i rv = _mm256_loadu_si256((const __m256i *)(read_pack + i));
            __m256i x = _mm256_xor_si256(rv, v_ap);
            if (fixed_mask != UINT64_MAX) {
                x = _mm256_and_si256(x, v_fixed);
            }
            __m256i cnt = popcnt_4x64_avx2(x, lut, mask0f, zero);
            __m256i cmp = _mm256_cmpgt_epi64(v_thresh, cnt);
            int m = _mm256_movemask_pd(_mm256_castsi256_pd(cmp));
            while (m) {
                int lane = __builtin_ctz(m);
                if (count < out_cap) {
                    out_offsets[count] = (int32_t)(i + (size_t)lane) - j_off;
                }
                count++;
                m &= m - 1;
            }
        }
        for (; i < max_i; i++) {
            uint64_t m = calc_single_mask(read_len - i) & fixed_mask;
            if (__builtin_popcountll((read_pack[i] ^ ap) & m) <= max_bits) {
                if (count < out_cap) {
                    out_offsets[count] = (int32_t)i - j_off;
                }
                count++;
            }
        }
    }
    return count;
}

static inline int base_to_2bit_avx2(uint8_t c) {
    switch (c) {
        case 'A': return 0;
        case 'C': return 1;
        case 'G': return 2;
        case 'T': return 3;
        default:  return -1;
    }
}

int64_t tm_scan_pigeonhole_3x5_avx2(const uint8_t *seq, size_t read_len, size_t max_i,
                                    const uint64_t *lut0, const uint64_t *lut1, const uint64_t *lut2,
                                    const uint8_t *seed_ascii16, const int32_t *seed_j_off,
                                    const uint32_t *seed_adapter_idx, size_t num_seeds,
                                    int seed_max_miss,
                                    TmSeedHit *out_hits, size_t out_cap) {
    if (max_i == 0 || num_seeds == 0) return 0;
    if (read_len > 1024) return -1;

    uint8_t b2[1024];
    const __m256i vA = _mm256_set1_epi8('A');
    const __m256i vC = _mm256_set1_epi8('C');
    const __m256i vG = _mm256_set1_epi8('G');
    const __m256i vT = _mm256_set1_epi8('T');
    const __m256i m1 = _mm256_set1_epi8(1);
    const __m256i m2 = _mm256_set1_epi8(2);
    const __m256i m3 = _mm256_set1_epi8(3);

    size_t p = 0;
    for (; p + 32 <= read_len; p += 32) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(seq + p));
        __m256i eA = _mm256_cmpeq_epi8(v, vA);
        __m256i eC = _mm256_cmpeq_epi8(v, vC);
        __m256i eG = _mm256_cmpeq_epi8(v, vG);
        __m256i eT = _mm256_cmpeq_epi8(v, vT);
        __m256i valid = _mm256_or_si256(_mm256_or_si256(eA, eC), _mm256_or_si256(eG, eT));
        if ((uint32_t)_mm256_movemask_epi8(valid) != 0xFFFFFFFFU) {
            return -1;
        }
        __m256i code = _mm256_or_si256(
            _mm256_and_si256(eC, m1),
            _mm256_or_si256(_mm256_and_si256(eG, m2), _mm256_and_si256(eT, m3)));
        _mm256_storeu_si256((__m256i *)(b2 + p), code);
    }
    for (; p < read_len; p++) {
        int v = base_to_2bit_avx2(seq[p]);
        if (v < 0) return -1;
        b2[p] = (uint8_t)v;
    }

    size_t count = 0;
    size_t full_end = (read_len >= 16) ? (read_len - 15) : 0;
    if (full_end > max_i) full_end = max_i;

    if (full_end > 0) {
        uint16_t k5[1024];
        uint32_t code = ((uint32_t)b2[0] << 6) | ((uint32_t)b2[1] << 4) |
                        ((uint32_t)b2[2] << 2) | (uint32_t)b2[3];
        size_t n5 = full_end + 10;
        for (size_t i = 0; i < n5; i++) {
            code = ((code << 2) | (uint32_t)b2[i + 4]) & 0x3FFU;
            k5[i] = (uint16_t)code;
        }
        for (size_t i = 0; i < full_end; i++) {
            uint64_t cand = lut0[k5[i]] | lut1[k5[i + 5]] | lut2[k5[i + 10]];
            if (!cand) continue;
            __m128i r = _mm_loadu_si128((const __m128i *)(seq + i));
            do {
                int s = __builtin_ctzll(cand);
                cand &= cand - 1;
                __m128i a = _mm_loadu_si128((const __m128i *)(seed_ascii16 + (size_t)s * 16));
                uint32_t neq = (~(uint32_t)_mm_movemask_epi8(_mm_cmpeq_epi8(r, a))) & 0xFFFFU;
                if (__builtin_popcount(neq) <= seed_max_miss) {
                    if (count < out_cap) {
                        out_hits[count].offset = (int32_t)i - seed_j_off[s];
                        out_hits[count].adapter_idx = seed_adapter_idx[s];
                    }
                    count++;
                }
            } while (cand);
        }
    }

    for (size_t i = full_end; i < max_i; i++) {
        size_t rem = read_len - i;
        uint8_t tail_buf[16] = {0};
        for (size_t k = 0; k < rem; k++) tail_buf[k] = seq[i + k];
        __m128i r = _mm_loadu_si128((const __m128i *)tail_buf);
        uint32_t mask = (1U << rem) - 1U;
        for (size_t s = 0; s < num_seeds; s++) {
            __m128i a = _mm_loadu_si128((const __m128i *)(seed_ascii16 + s * 16));
            uint32_t neq = (~(uint32_t)_mm_movemask_epi8(_mm_cmpeq_epi8(r, a))) & mask;
            if (__builtin_popcount(neq) <= seed_max_miss) {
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

static inline uint32_t encode_5mer_ascii_fast_avx2(const uint8_t *s) {
    uint32_t w;
    memcpy(&w, s, 4);
    uint32_t lo4 = ((w & 0x06060606U) * 0x00820820U) >> 24;
    return lo4 | (((uint32_t)(s[4] >> 1) & 3U) << 8);
}

static inline size_t verify_packed_cand_sse2(const uint8_t *seq, size_t i,
                                             uint32_t cand,
                                             const uint8_t *seed_ascii16,
                                             const int32_t *seed_j_off,
                                             const uint32_t *seed_adapter_idx,
                                             int seed_max_miss,
                                             TmSeedHit *out_hits, size_t out_cap,
                                             size_t count) {
    __m128i r = _mm_loadu_si128((const __m128i *)(seq + i));
    do {
        int s = __builtin_ctz(cand);
        cand &= cand - 1;
        __m128i a = _mm_loadu_si128((const __m128i *)(seed_ascii16 + (size_t)s * 16));
        uint32_t neq = (~(uint32_t)_mm_movemask_epi8(_mm_cmpeq_epi8(r, a))) & 0xFFFFU;
        if (__builtin_popcount(neq) <= seed_max_miss) {
            if (count < out_cap) {
                out_hits[count].offset = (int32_t)i - seed_j_off[s];
                out_hits[count].adapter_idx = seed_adapter_idx[s];
            }
            count++;
        }
    } while (cand);
    return count;
}

static inline size_t handle_packed_hit_avx2(uint64_t m, size_t p, size_t full_end,
                                            const uint8_t *seq,
                                            const uint8_t *seed_ascii16,
                                            const int32_t *seed_j_off,
                                            const uint32_t *seed_adapter_idx,
                                            int seed_max_miss,
                                            TmSeedHit *out_hits, size_t out_cap,
                                            size_t count) {
    uint32_t m0 = (uint32_t)(m & 0x1FFFFFULL);
    if (m0 && p < full_end) {
        count = verify_packed_cand_sse2(seq, p, m0, seed_ascii16, seed_j_off,
                                        seed_adapter_idx, seed_max_miss,
                                        out_hits, out_cap, count);
    }
    uint32_t m1 = (uint32_t)((m >> 21) & 0x1FFFFFULL);
    if (m1 && p >= 5 && (p - 5) < full_end) {
        count = verify_packed_cand_sse2(seq, p - 5, m1, seed_ascii16, seed_j_off,
                                        seed_adapter_idx, seed_max_miss,
                                        out_hits, out_cap, count);
    }
    uint32_t m2 = (uint32_t)((m >> 42) & 0x1FFFFFULL);
    if (m2 && p >= 10 && (p - 10) < full_end) {
        count = verify_packed_cand_sse2(seq, p - 10, m2, seed_ascii16, seed_j_off,
                                        seed_adapter_idx, seed_max_miss,
                                        out_hits, out_cap, count);
    }
    return count;
}

int64_t tm_scan_pigeonhole_3x5_packed_avx2(const uint8_t *seq, size_t read_len, size_t max_i,
                                           const uint64_t *lut_packed,
                                           const uint8_t *seed_ascii16, const int32_t *seed_j_off,
                                           const uint32_t *seed_adapter_idx, size_t num_seeds,
                                           int seed_max_miss,
                                           TmSeedHit *out_hits, size_t out_cap) {
    if (max_i == 0 || num_seeds == 0) return 0;

    const __m256i vA = _mm256_set1_epi8('A');
    const __m256i vC = _mm256_set1_epi8('C');
    const __m256i vG = _mm256_set1_epi8('G');
    const __m256i vT = _mm256_set1_epi8('T');

    size_t p = 0;
    for (; p + 32 <= read_len; p += 32) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(seq + p));
        __m256i valid = _mm256_or_si256(
            _mm256_or_si256(_mm256_cmpeq_epi8(v, vA), _mm256_cmpeq_epi8(v, vC)),
            _mm256_or_si256(_mm256_cmpeq_epi8(v, vG), _mm256_cmpeq_epi8(v, vT)));
        if ((uint32_t)_mm256_movemask_epi8(valid) != 0xFFFFFFFFU) {
            return -1;
        }
    }
    for (; p < read_len; p++) {
        uint8_t c = seq[p];
        if (c != 'A' && c != 'C' && c != 'G' && c != 'T') return -1;
    }

    size_t count = 0;
    size_t full_end = (read_len >= 16) ? (read_len - 15) : 0;
    if (full_end > max_i) full_end = max_i;

    if (full_end > 0) {
        size_t n5 = full_end + 10;
        for (size_t i = 0; i < n5; i++) {
            uint64_t m = lut_packed[encode_5mer_ascii_fast_avx2(seq + i)];
            if (m) {
                count = handle_packed_hit_avx2(m, i, full_end, seq, seed_ascii16, seed_j_off,
                                               seed_adapter_idx, seed_max_miss,
                                               out_hits, out_cap, count);
            }
        }
    }

    for (size_t i = full_end; i < max_i; i++) {
        size_t rem = read_len - i;
        uint8_t tail_buf[16] = {0};
        for (size_t k = 0; k < rem; k++) tail_buf[k] = seq[i + k];
        __m128i r = _mm_loadu_si128((const __m128i *)tail_buf);
        uint32_t mask = (1U << rem) - 1U;
        for (size_t s = 0; s < num_seeds; s++) {
            __m128i a = _mm_loadu_si128((const __m128i *)(seed_ascii16 + s * 16));
            uint32_t neq = (~(uint32_t)_mm_movemask_epi8(_mm_cmpeq_epi8(r, a))) & mask;
            if (__builtin_popcount(neq) <= seed_max_miss) {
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

int32_t tm_find_palindrome_hit_avx2(const uint64_t *pack1, size_t len1,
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

    if ((count & 1) != 0 && count < max_count) {
        if ((test_idx < len2 && __builtin_popcountll(pack1[ref_idx] ^ pack2[test_idx]) <= max_bits) ||
            (test_idx < len1 && __builtin_popcountll(pack2[ref_idx] ^ pack1[test_idx]) <= max_bits)) {
            return count;
        }
        count++;
        size_t next_ref = ref_idx + 1;
        if (next_ref < len1 && next_ref < len2) {
            ref_idx = next_ref;
        } else {
            test_idx++;
        }
    }

    const __m256i lut = _mm256_setr_epi8(
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4,
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4);
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    const __m256i zero = _mm256_setzero_si256();
    const __m256i v_thresh = _mm256_set1_epi64x((long long)(max_bits + 1));

    while (count + 8 <= max_count && ref_idx + 4 < min_len && test_idx + 5 <= min_len) {
        __m256i r1 = _mm256_loadu_si256((const __m256i *)(pack1 + ref_idx));
        __m256i r2 = _mm256_loadu_si256((const __m256i *)(pack2 + ref_idx));
        __m256i t2_e = _mm256_loadu_si256((const __m256i *)(pack2 + test_idx));
        __m256i t1_e = _mm256_loadu_si256((const __m256i *)(pack1 + test_idx));
        __m256i t2_o = _mm256_loadu_si256((const __m256i *)(pack2 + test_idx + 1));
        __m256i t1_o = _mm256_loadu_si256((const __m256i *)(pack1 + test_idx + 1));

        __m256i ce1 = _mm256_cmpgt_epi64(v_thresh, popcnt_4x64_avx2(_mm256_xor_si256(r1, t2_e), lut, mask0f, zero));
        __m256i ce2 = _mm256_cmpgt_epi64(v_thresh, popcnt_4x64_avx2(_mm256_xor_si256(r2, t1_e), lut, mask0f, zero));
        __m256i co1 = _mm256_cmpgt_epi64(v_thresh, popcnt_4x64_avx2(_mm256_xor_si256(r1, t2_o), lut, mask0f, zero));
        __m256i co2 = _mm256_cmpgt_epi64(v_thresh, popcnt_4x64_avx2(_mm256_xor_si256(r2, t1_o), lut, mask0f, zero));

        int me = _mm256_movemask_pd(_mm256_castsi256_pd(_mm256_or_si256(ce1, ce2)));
        int mo = _mm256_movemask_pd(_mm256_castsi256_pd(_mm256_or_si256(co1, co2)));
        if (me | mo) {
            for (int k = 0; k < 4; k++) {
                if ((me >> k) & 1) return count + 2 * k;
                if ((mo >> k) & 1) return count + 2 * k + 1;
            }
        }
        ref_idx += 4;
        test_idx += 4;
        count += 8;
    }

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

static inline uint8_t comp_acgt_strict_avx2(uint8_t c) {
    switch (c) {
        case 'A': return 'T';
        case 'T': return 'A';
        case 'C': return 'G';
        case 'G': return 'C';
        default:  return 0;
    }
}

static inline int validate_acgt_avx2(const uint8_t *buf, size_t len) {
    const __m256i vA = _mm256_set1_epi8('A');
    const __m256i vC = _mm256_set1_epi8('C');
    const __m256i vG = _mm256_set1_epi8('G');
    const __m256i vT = _mm256_set1_epi8('T');
    size_t i = 0;
    for (; i + 32 <= len; i += 32) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(buf + i));
        __m256i valid = _mm256_or_si256(
            _mm256_or_si256(_mm256_cmpeq_epi8(v, vA), _mm256_cmpeq_epi8(v, vC)),
            _mm256_or_si256(_mm256_cmpeq_epi8(v, vG), _mm256_cmpeq_epi8(v, vT)));
        if ((uint32_t)_mm256_movemask_epi8(valid) != 0xFFFFFFFFU) return 0;
    }
    for (; i < len; i++) {
        uint8_t c = buf[i];
        if (c != 'A' && c != 'C' && c != 'G' && c != 'T') return 0;
    }
    return 1;
}

static inline int revcomp_chunk_avx2(const uint8_t *src, size_t len, uint8_t *dst_end) {
    const __m256i vA = _mm256_set1_epi8('A');
    const __m256i vC = _mm256_set1_epi8('C');
    const __m256i vG = _mm256_set1_epi8('G');
    const __m256i vT = _mm256_set1_epi8('T');
    const __m256i rev_shuf = _mm256_setr_epi8(
        15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0,
        15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0);
    size_t i = 0;
    for (; i + 32 <= len; i += 32) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(src + i));
        __m256i eA = _mm256_cmpeq_epi8(v, vA);
        __m256i eT = _mm256_cmpeq_epi8(v, vT);
        __m256i eC = _mm256_cmpeq_epi8(v, vC);
        __m256i eG = _mm256_cmpeq_epi8(v, vG);
        __m256i valid = _mm256_or_si256(_mm256_or_si256(eA, eT), _mm256_or_si256(eC, eG));
        if ((uint32_t)_mm256_movemask_epi8(valid) != 0xFFFFFFFFU) return 0;
        __m256i c = _mm256_or_si256(
            _mm256_or_si256(_mm256_and_si256(eA, vT), _mm256_and_si256(eT, vA)),
            _mm256_or_si256(_mm256_and_si256(eC, vG), _mm256_and_si256(eG, vC)));
        c = _mm256_shuffle_epi8(c, rev_shuf);
        c = _mm256_permute2x128_si256(c, c, 0x01);
        _mm256_storeu_si256((__m256i *)(dst_end - i - 32), c);
    }
    for (; i < len; i++) {
        uint8_t rc = comp_acgt_strict_avx2(src[i]);
        if (!rc) return 0;
        dst_end[-1 - (ptrdiff_t)i] = rc;
    }
    return 1;
}

static inline int hamming16_sse2(const uint8_t *a, const uint8_t *b) {
    __m128i va = _mm_loadu_si128((const __m128i *)a);
    __m128i vb = _mm_loadu_si128((const __m128i *)b);
    uint32_t neq = (~(uint32_t)_mm_movemask_epi8(_mm_cmpeq_epi8(va, vb))) & 0xFFFFU;
    return __builtin_popcount(neq);
}

int32_t tm_find_palindrome_hit_ascii_avx2(const uint8_t *p1, size_t plen1,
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
    if (!validate_acgt_avx2(buf1, total1)) return -2;
    if (!revcomp_chunk_avx2(p2, plen2, rev2 + total2)) return -2;
    if (!revcomp_chunk_avx2(s2, slen2, rev2 + slen2)) return -2;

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

    if ((count & 1) != 0 && count < max_count) {
        if ((test_idx < len2 && hamming16_sse2(buf1 + ref_idx, rev2 + (r2_off - test_idx)) <= seed_max_miss) ||
            (test_idx < len1 && hamming16_sse2(buf1 + test_idx, rev2 + (r2_off - ref_idx)) <= seed_max_miss)) {
            return count;
        }
        count++;
        size_t next_ref = ref_idx + 1;
        if (next_ref < len1 && next_ref < len2) {
            ref_idx = next_ref;
        } else {
            test_idx++;
        }
    }

    while (count + 2 <= max_count && ref_idx + 1 < min_len && test_idx + 2 <= min_len) {
        int e1 = hamming16_sse2(buf1 + ref_idx, rev2 + (r2_off - test_idx)) <= seed_max_miss;
        int e2 = hamming16_sse2(buf1 + test_idx, rev2 + (r2_off - ref_idx)) <= seed_max_miss;
        int o1 = hamming16_sse2(buf1 + ref_idx, rev2 + (r2_off - (test_idx + 1))) <= seed_max_miss;
        int o2 = hamming16_sse2(buf1 + test_idx + 1, rev2 + (r2_off - ref_idx)) <= seed_max_miss;
        if (e1 | e2 | o1 | o2) {
            return (e1 | e2) ? count : (count + 1);
        }
        ref_idx++;
        test_idx++;
        count += 2;
    }

    while (count < max_count) {
        if ((test_idx < len2 && hamming16_sse2(buf1 + ref_idx, rev2 + (r2_off - test_idx)) <= seed_max_miss) ||
            (test_idx < len1 && hamming16_sse2(buf1 + test_idx, rev2 + (r2_off - ref_idx)) <= seed_max_miss)) {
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

size_t tm_leading_avx2(const uint8_t *seq, const uint8_t *qual, size_t len,
                       int phred_offset, int min_qual) {
    int thresh = min_qual + phred_offset;
    if (thresh < 0 || thresh > 255) {
        return tm_leading_scalar(seq, qual, len, phred_offset, min_qual);
    }
    const __m256i v_thresh = _mm256_set1_epi8((char)(uint8_t)thresh);
    const __m256i v_N = _mm256_set1_epi8('N');
    const int n_passes = (min_qual <= 0);

    size_t i = 0;
    for (; i + 32 <= len; i += 32) {
        __m256i q = _mm256_loadu_si256((const __m256i *)(qual + i));
        __m256i s = _mm256_loadu_si256((const __m256i *)(seq + i));
        __m256i ge = _mm256_cmpeq_epi8(_mm256_max_epu8(q, v_thresh), q);
        __m256i is_n = _mm256_cmpeq_epi8(s, v_N);
        __m256i ok = n_passes ? _mm256_or_si256(ge, is_n) : _mm256_andnot_si256(is_n, ge);
        uint32_t m = (uint32_t)_mm256_movemask_epi8(ok);
        if (m) return i + (size_t)__builtin_ctz(m);
    }
    for (; i < len; i++) {
        int q = (seq[i] == 'N') ? 0 : ((int)qual[i] - phred_offset);
        if (q >= min_qual) return i;
    }
    return len;
}

size_t tm_trailing_avx2(const uint8_t *seq, const uint8_t *qual, size_t len,
                        int phred_offset, int min_qual) {
    if (len <= 1) return 0;
    int thresh = min_qual + phred_offset;
    if (thresh < 0 || thresh > 255) {
        return tm_trailing_scalar(seq, qual, len, phred_offset, min_qual);
    }
    const __m256i v_thresh = _mm256_set1_epi8((char)(uint8_t)thresh);
    const __m256i v_N = _mm256_set1_epi8('N');
    const int n_passes = (min_qual <= 0);

    size_t end = len;
    while (end >= 33) {
        size_t pos = end - 32;
        __m256i q = _mm256_loadu_si256((const __m256i *)(qual + pos));
        __m256i s = _mm256_loadu_si256((const __m256i *)(seq + pos));
        __m256i ge = _mm256_cmpeq_epi8(_mm256_max_epu8(q, v_thresh), q);
        __m256i is_n = _mm256_cmpeq_epi8(s, v_N);
        __m256i ok = n_passes ? _mm256_or_si256(ge, is_n) : _mm256_andnot_si256(is_n, ge);
        uint32_t m = (uint32_t)_mm256_movemask_epi8(ok);
        if (m) {
            size_t highest = 31 - (size_t)__builtin_clz(m);
            return pos + highest + 1;
        }
        end = pos;
    }
    for (size_t i = end - 1; i > 0; i--) {
        int q = (seq[i] == 'N') ? 0 : ((int)qual[i] - phred_offset);
        if (q >= min_qual) return i + 1;
    }
    return 0;
}

void tm_compute_eff_qual_i16_avx2(const uint8_t *seq, const uint8_t *qual, size_t len,
                                  int phred_offset, int16_t *out) {
    const __m128i v_N = _mm_set1_epi8('N');
    const __m256i v_phred = _mm256_set1_epi16((short)phred_offset);
    size_t i = 0;
    for (; i + 16 <= len; i += 16) {
        __m128i q8 = _mm_loadu_si128((const __m128i *)(qual + i));
        __m128i s8 = _mm_loadu_si128((const __m128i *)(seq + i));
        __m128i is_n8 = _mm_cmpeq_epi8(s8, v_N);
        __m256i q16 = _mm256_sub_epi16(_mm256_cvtepu8_epi16(q8), v_phred);
        __m256i mask16 = _mm256_cvtepi8_epi16(is_n8);
        __m256i res = _mm256_andnot_si256(mask16, q16);
        _mm256_storeu_si256((__m256i *)(out + i), res);
    }
    for (; i < len; i++) {
        out[i] = (seq[i] == 'N') ? 0 : (int16_t)((int)qual[i] - phred_offset);
    }
}

int64_t tm_avgqual_sum_avx2(const uint8_t *seq, const uint8_t *qual, size_t len,
                            int phred_offset) {
    const __m128i v_N = _mm_set1_epi8('N');
    const __m256i v_phred = _mm256_set1_epi16((short)phred_offset);
    const __m256i v_ones = _mm256_set1_epi16(1);
    __m256i acc32 = _mm256_setzero_si256();
    size_t i = 0;
    for (; i + 16 <= len; i += 16) {
        __m128i q8 = _mm_loadu_si128((const __m128i *)(qual + i));
        __m128i s8 = _mm_loadu_si128((const __m128i *)(seq + i));
        __m128i is_n8 = _mm_cmpeq_epi8(s8, v_N);
        __m256i q16 = _mm256_sub_epi16(_mm256_cvtepu8_epi16(q8), v_phred);
        __m256i res = _mm256_andnot_si256(_mm256_cvtepi8_epi16(is_n8), q16);
        acc32 = _mm256_add_epi32(acc32, _mm256_madd_epi16(res, v_ones));
    }
    int32_t tmp[8];
    _mm256_storeu_si256((__m256i *)tmp, acc32);
    int64_t sum = (int64_t)tmp[0] + tmp[1] + tmp[2] + tmp[3] + tmp[4] + tmp[5] + tmp[6] + tmp[7];
    for (; i < len; i++) {
        sum += (seq[i] == 'N') ? 0 : ((int64_t)qual[i] - phred_offset);
    }
    return sum;
}

size_t tm_sliding_window_avx2(const uint8_t *seq, const uint8_t *qual, size_t len,
                              int phred_offset, int win_len, float req_qual) {
    if (win_len <= 0 || len < (size_t)win_len) return 0;
    if (len > 1024) {
        return tm_sliding_window_scalar(seq, qual, len, phred_offset, win_len, req_qual);
    }
    int16_t q[1024];
    tm_compute_eff_qual_i16_avx2(seq, qual, len, phred_offset, q);

    float total_req = req_qual * (float)win_len;
    int32_t total = 0;
    for (size_t i = 0; i < (size_t)win_len; i++) total += q[i];
    if ((float)total < total_req) return 0;

    size_t keep = len;
    if (win_len == 4 && total_req >= -32000.0f && total_req <= 32000.0f) {
        int16_t thresh16 = (int16_t)ceilf(total_req);
        __m256i v_thresh = _mm256_set1_epi16(thresh16);
        size_t k = 1;
        size_t max_k = len - 3; /* k in 1..=len-4 */
        for (; k + 16 <= max_k; k += 16) {
            __m256i s0 = _mm256_loadu_si256((const __m256i *)(q + k));
            __m256i s1 = _mm256_loadu_si256((const __m256i *)(q + k + 1));
            __m256i s2 = _mm256_loadu_si256((const __m256i *)(q + k + 2));
            __m256i s3 = _mm256_loadu_si256((const __m256i *)(q + k + 3));
            __m256i sum = _mm256_add_epi16(_mm256_add_epi16(s0, s1), _mm256_add_epi16(s2, s3));
            __m256i lt = _mm256_cmpgt_epi16(v_thresh, sum);
            uint32_t m = (uint32_t)_mm256_movemask_epi8(lt);
            if (m) {
                size_t lane = (size_t)__builtin_ctz(m) >> 1;
                keep = k + lane + 3;
                goto backtrack;
            }
        }
        for (; k < max_k; k++) {
            int32_t wsum = (int32_t)q[k] + q[k + 1] + q[k + 2] + q[k + 3];
            if ((float)wsum < total_req) {
                keep = k + 3;
                break;
            }
        }
    } else {
        size_t limit = len - (size_t)win_len;
        for (size_t i = 0; i < limit; i++) {
            total = total - q[i] + q[i + (size_t)win_len];
            if ((float)total < total_req) {
                keep = i + (size_t)win_len;
                break;
            }
        }
    }

backtrack:
    while (keep > 1 && (float)q[keep - 1] < req_qual) {
        keep--;
    }
    return (keep < 1) ? 0 : keep;
}

void tm_phred_shift_avx2(const uint8_t *src, uint8_t *dst, size_t len, int delta) {
    const __m256i v_delta = _mm256_set1_epi8((char)(int8_t)delta);
    size_t i = 0;
    for (; i + 32 <= len; i += 32) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(src + i));
        _mm256_storeu_si256((__m256i *)(dst + i), _mm256_add_epi8(v, v_delta));
    }
    for (; i < len; i++) {
        dst[i] = (uint8_t)((int)src[i] + delta);
    }
}
