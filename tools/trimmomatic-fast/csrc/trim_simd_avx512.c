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

static inline void encode_bases_avx512(const uint8_t *seq, size_t len, int reverse, uint8_t *dst) {
    const __m512i vA = _mm512_set1_epi8('A');
    const __m512i vT = _mm512_set1_epi8('T');
    const __m512i vC = _mm512_set1_epi8('C');
    const __m512i vG = _mm512_set1_epi8('G');
    const __m512i mA = _mm512_set1_epi8(reverse ? 2 : 1);
    const __m512i mT = _mm512_set1_epi8(reverse ? 1 : 2);
    const __m512i mC = _mm512_set1_epi8(reverse ? 8 : 4);
    const __m512i mG = _mm512_set1_epi8(reverse ? 4 : 8);

    size_t i = 0;
    for (; i + 64 <= len; i += 64) {
        __m512i v = _mm512_loadu_si512((const void *)(seq + i));
        __m512i r = _mm512_maskz_mov_epi8(_mm512_cmpeq_epi8_mask(v, vA), mA);
        r = _mm512_mask_mov_epi8(r, _mm512_cmpeq_epi8_mask(v, vT), mT);
        r = _mm512_mask_mov_epi8(r, _mm512_cmpeq_epi8_mask(v, vC), mC);
        r = _mm512_mask_mov_epi8(r, _mm512_cmpeq_epi8_mask(v, vG), mG);
        _mm512_storeu_si512((void *)(dst + i), r);
    }
    if (!reverse) {
        for (; i < len; i++) dst[i] = pack_ch_fwd_u8(seq[i]);
    } else {
        for (; i < len; i++) dst[i] = pack_ch_rev_u8(seq[i]);
    }
}

void tm_pack_external_avx512(const uint8_t *seq, size_t len, uint64_t *out) {
    if (len == 0) return;
    if (len > 1024) {
        tm_pack_external_scalar(seq, len, out);
        return;
    }
    uint8_t stack_nib[1040];
    encode_bases_avx512(seq, len, 0, stack_nib);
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

void tm_pack_palindrome_avx512(const uint8_t *prefix, size_t plen,
                               const uint8_t *seq, size_t slen,
                               int reverse, uint64_t *out) {
    size_t total = plen + slen;
    if (total < 16) return;
    if (total > 1024) {
        tm_pack_palindrome_scalar(prefix, plen, seq, slen, reverse, out);
        return;
    }
    uint8_t nib[1024];
    encode_bases_avx512(prefix, plen, reverse, nib);
    encode_bases_avx512(seq, slen, reverse, nib + plen);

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

/* Compute 8 x 64-bit popcounts using AVX-512BW pshufb + sad_epu8 (works without VPOPCNTDQ) */
static inline __m512i popcnt_8x64_avx512(__m512i v, __m512i lut, __m512i mask0f, __m512i zero) {
    __m512i lo = _mm512_and_si512(v, mask0f);
    __m512i hi = _mm512_and_si512(_mm512_srli_epi16(v, 4), mask0f);
    __m512i cnt8 = _mm512_add_epi8(_mm512_shuffle_epi8(lut, lo),
                                   _mm512_shuffle_epi8(lut, hi));
    return _mm512_sad_epu8(cnt8, zero);
}

size_t tm_scan_seeds_masked_avx512(const uint64_t *read_pack, size_t read_len, size_t max_i,
                                   const uint64_t *adapt_pack, size_t num_seeds,
                                   uint64_t fixed_mask, int stride, int max_bits,
                                   int32_t *out_offsets, size_t out_cap) {
    if (max_i == 0 || num_seeds == 0) return 0;

    const __m128i lut128 = _mm_setr_epi8(0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4);
    const __m512i lut = _mm512_broadcast_i32x4(lut128);
    const __m512i mask0f = _mm512_set1_epi8(0x0F);
    const __m512i zero = _mm512_setzero_si512();
    const __m512i v_fixed = _mm512_set1_epi64((long long)fixed_mask);
    const __m512i v_thresh = _mm512_set1_epi64((long long)(max_bits + 1));

    size_t full_end = (read_len >= 16) ? (read_len - 15) : 0;
    if (full_end > max_i) full_end = max_i;

    size_t count = 0;
    for (size_t j = 0; j < num_seeds; j++) {
        uint64_t ap = adapt_pack[j];
        __m512i v_ap = _mm512_set1_epi64((long long)ap);
        int32_t j_off = (int32_t)(j * (size_t)stride);

        size_t i = 0;
        for (; i + 8 <= full_end; i += 8) {
            __m512i rv = _mm512_loadu_si512((const void *)(read_pack + i));
            __m512i x = _mm512_xor_si512(rv, v_ap);
            if (fixed_mask != UINT64_MAX) {
                x = _mm512_and_si512(x, v_fixed);
            }
            __m512i cnt = popcnt_8x64_avx512(x, lut, mask0f, zero);
            unsigned int m = (unsigned int)_mm512_cmplt_epu64_mask(cnt, v_thresh);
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

static inline int base_to_2bit_avx512(uint8_t c) {
    switch (c) {
        case 'A': return 0;
        case 'C': return 1;
        case 'G': return 2;
        case 'T': return 3;
        default:  return -1;
    }
}

int64_t tm_scan_pigeonhole_3x5_avx512(const uint8_t *seq, size_t read_len, size_t max_i,
                                      const uint64_t *lut0, const uint64_t *lut1, const uint64_t *lut2,
                                      const uint8_t *seed_ascii16, const int32_t *seed_j_off,
                                      const uint32_t *seed_adapter_idx, size_t num_seeds,
                                      int seed_max_miss,
                                      TmSeedHit *out_hits, size_t out_cap) {
    if (max_i == 0 || num_seeds == 0) return 0;
    if (read_len > 1024) return -1;

    uint8_t b2[1024];
    const __m512i vA = _mm512_set1_epi8('A');
    const __m512i vC = _mm512_set1_epi8('C');
    const __m512i vG = _mm512_set1_epi8('G');
    const __m512i vT = _mm512_set1_epi8('T');
    const __m512i m1 = _mm512_set1_epi8(1);
    const __m512i m2 = _mm512_set1_epi8(2);
    const __m512i m3 = _mm512_set1_epi8(3);

    size_t p = 0;
    for (; p + 64 <= read_len; p += 64) {
        __m512i v = _mm512_loadu_si512((const void *)(seq + p));
        __mmask64 kA = _mm512_cmpeq_epi8_mask(v, vA);
        __mmask64 kC = _mm512_cmpeq_epi8_mask(v, vC);
        __mmask64 kG = _mm512_cmpeq_epi8_mask(v, vG);
        __mmask64 kT = _mm512_cmpeq_epi8_mask(v, vT);
        if ((uint64_t)(kA | kC | kG | kT) != UINT64_MAX) {
            return -1;
        }
        __m512i code = _mm512_maskz_mov_epi8(kC, m1);
        code = _mm512_mask_mov_epi8(code, kG, m2);
        code = _mm512_mask_mov_epi8(code, kT, m3);
        _mm512_storeu_si512((void *)(b2 + p), code);
    }
    for (; p < read_len; p++) {
        int v = base_to_2bit_avx512(seq[p]);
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

static inline uint32_t encode_5mer_ascii_fast_avx512(const uint8_t *s) {
    uint32_t w;
    memcpy(&w, s, 4);
    uint32_t lo4 = ((w & 0x06060606U) * 0x00820820U) >> 24;
    return lo4 | (((uint32_t)(s[4] >> 1) & 3U) << 8);
}

static inline size_t verify_packed_cand_sse2_z(const uint8_t *seq, size_t i,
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

static inline size_t handle_packed_hit_avx512(uint64_t m, size_t p, size_t full_end,
                                              const uint8_t *seq,
                                              const uint8_t *seed_ascii16,
                                              const int32_t *seed_j_off,
                                              const uint32_t *seed_adapter_idx,
                                              int seed_max_miss,
                                              TmSeedHit *out_hits, size_t out_cap,
                                              size_t count) {
    uint32_t m0 = (uint32_t)(m & 0x1FFFFFULL);
    if (m0 && p < full_end) {
        count = verify_packed_cand_sse2_z(seq, p, m0, seed_ascii16, seed_j_off,
                                          seed_adapter_idx, seed_max_miss,
                                          out_hits, out_cap, count);
    }
    uint32_t m1 = (uint32_t)((m >> 21) & 0x1FFFFFULL);
    if (m1 && p >= 5 && (p - 5) < full_end) {
        count = verify_packed_cand_sse2_z(seq, p - 5, m1, seed_ascii16, seed_j_off,
                                          seed_adapter_idx, seed_max_miss,
                                          out_hits, out_cap, count);
    }
    uint32_t m2 = (uint32_t)((m >> 42) & 0x1FFFFFULL);
    if (m2 && p >= 10 && (p - 10) < full_end) {
        count = verify_packed_cand_sse2_z(seq, p - 10, m2, seed_ascii16, seed_j_off,
                                          seed_adapter_idx, seed_max_miss,
                                          out_hits, out_cap, count);
    }
    return count;
}

int64_t tm_scan_pigeonhole_3x5_packed_avx512(const uint8_t *seq, size_t read_len, size_t max_i,
                                             const uint64_t *lut_packed,
                                             const uint8_t *seed_ascii16, const int32_t *seed_j_off,
                                             const uint32_t *seed_adapter_idx, size_t num_seeds,
                                             int seed_max_miss,
                                             TmSeedHit *out_hits, size_t out_cap) {
    if (max_i == 0 || num_seeds == 0) return 0;

    const __m512i vA = _mm512_set1_epi8('A');
    const __m512i vC = _mm512_set1_epi8('C');
    const __m512i vG = _mm512_set1_epi8('G');
    const __m512i vT = _mm512_set1_epi8('T');

    size_t p = 0;
    for (; p + 64 <= read_len; p += 64) {
        __m512i v = _mm512_loadu_si512((const void *)(seq + p));
        __mmask64 valid = _mm512_cmpeq_epi8_mask(v, vA) |
                          _mm512_cmpeq_epi8_mask(v, vC) |
                          _mm512_cmpeq_epi8_mask(v, vG) |
                          _mm512_cmpeq_epi8_mask(v, vT);
        if ((uint64_t)valid != UINT64_MAX) {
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
        size_t i = 0;
        for (; i + 4 <= n5; i += 4) {
            uint64_t m0 = lut_packed[encode_5mer_ascii_fast_avx512(seq + i)];
            uint64_t m1 = lut_packed[encode_5mer_ascii_fast_avx512(seq + i + 1)];
            uint64_t m2 = lut_packed[encode_5mer_ascii_fast_avx512(seq + i + 2)];
            uint64_t m3 = lut_packed[encode_5mer_ascii_fast_avx512(seq + i + 3)];
            if (__builtin_expect((m0 | m1 | m2 | m3) != 0, 0)) {
                if (m0) count = handle_packed_hit_avx512(m0, i, full_end, seq, seed_ascii16, seed_j_off, seed_adapter_idx, seed_max_miss, out_hits, out_cap, count);
                if (m1) count = handle_packed_hit_avx512(m1, i + 1, full_end, seq, seed_ascii16, seed_j_off, seed_adapter_idx, seed_max_miss, out_hits, out_cap, count);
                if (m2) count = handle_packed_hit_avx512(m2, i + 2, full_end, seq, seed_ascii16, seed_j_off, seed_adapter_idx, seed_max_miss, out_hits, out_cap, count);
                if (m3) count = handle_packed_hit_avx512(m3, i + 3, full_end, seq, seed_ascii16, seed_j_off, seed_adapter_idx, seed_max_miss, out_hits, out_cap, count);
            }
        }
        for (; i < n5; i++) {
            uint64_t m = lut_packed[encode_5mer_ascii_fast_avx512(seq + i)];
            if (__builtin_expect(m != 0, 0)) {
                count = handle_packed_hit_avx512(m, i, full_end, seq, seed_ascii16, seed_j_off, seed_adapter_idx, seed_max_miss, out_hits, out_cap, count);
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

int32_t tm_find_palindrome_hit_avx512(const uint64_t *pack1, size_t len1,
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

    const __m128i lut128 = _mm_setr_epi8(0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4);
    const __m512i lut = _mm512_broadcast_i32x4(lut128);
    const __m512i mask0f = _mm512_set1_epi8(0x0F);
    const __m512i zero = _mm512_setzero_si512();
    const __m512i v_thresh = _mm512_set1_epi64((long long)(max_bits + 1));

    while (count + 16 <= max_count && ref_idx + 8 < min_len && test_idx + 9 <= min_len) {
        __m512i r1 = _mm512_loadu_si512((const void *)(pack1 + ref_idx));
        __m512i r2 = _mm512_loadu_si512((const void *)(pack2 + ref_idx));
        __m512i t2_e = _mm512_loadu_si512((const void *)(pack2 + test_idx));
        __m512i t1_e = _mm512_loadu_si512((const void *)(pack1 + test_idx));
        __m512i t2_o = _mm512_loadu_si512((const void *)(pack2 + test_idx + 1));
        __m512i t1_o = _mm512_loadu_si512((const void *)(pack1 + test_idx + 1));

        unsigned int me = (unsigned int)(
            _mm512_cmplt_epu64_mask(popcnt_8x64_avx512(_mm512_xor_si512(r1, t2_e), lut, mask0f, zero), v_thresh) |
            _mm512_cmplt_epu64_mask(popcnt_8x64_avx512(_mm512_xor_si512(r2, t1_e), lut, mask0f, zero), v_thresh));
        unsigned int mo = (unsigned int)(
            _mm512_cmplt_epu64_mask(popcnt_8x64_avx512(_mm512_xor_si512(r1, t2_o), lut, mask0f, zero), v_thresh) |
            _mm512_cmplt_epu64_mask(popcnt_8x64_avx512(_mm512_xor_si512(r2, t1_o), lut, mask0f, zero), v_thresh));

        if (me | mo) {
            for (int k = 0; k < 8; k++) {
                if ((me >> k) & 1U) return count + 2 * k;
                if ((mo >> k) & 1U) return count + 2 * k + 1;
            }
        }
        ref_idx += 8;
        test_idx += 8;
        count += 16;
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

int32_t tm_find_palindrome_hit_ascii_avx512(const uint8_t *p1, size_t plen1,
                                            const uint8_t *s1, size_t slen1,
                                            const uint8_t *p2, size_t plen2,
                                            const uint8_t *s2, size_t slen2,
                                            int32_t start_count, int32_t max_count,
                                            int seed_max_miss) {
    /* Delegate to AVX2/SSE2 implementation to keep a single clean unaligned ZMM-free path */
    return tm_find_palindrome_hit_ascii_avx2(p1, plen1, s1, slen1, p2, plen2, s2, slen2,
                                             start_count, max_count, seed_max_miss);
}

size_t tm_leading_avx512(const uint8_t *seq, const uint8_t *qual, size_t len,
                         int phred_offset, int min_qual) {
    int thresh = min_qual + phred_offset;
    if (thresh < 0 || thresh > 255) {
        return tm_leading_scalar(seq, qual, len, phred_offset, min_qual);
    }
    const __m512i v_thresh = _mm512_set1_epi8((char)(uint8_t)thresh);
    const __m512i v_N = _mm512_set1_epi8('N');
    const int n_passes = (min_qual <= 0);

    size_t i = 0;
    for (; i + 64 <= len; i += 64) {
        __m512i q = _mm512_loadu_si512((const void *)(qual + i));
        __m512i s = _mm512_loadu_si512((const void *)(seq + i));
        __mmask64 ge = _mm512_cmpge_epu8_mask(q, v_thresh);
        __mmask64 is_n = _mm512_cmpeq_epi8_mask(s, v_N);
        uint64_t ok = n_passes ? (uint64_t)(ge | is_n) : (uint64_t)(ge & ~is_n);
        if (ok) return i + (size_t)__builtin_ctzll(ok);
    }
    for (; i < len; i++) {
        int q = (seq[i] == 'N') ? 0 : ((int)qual[i] - phred_offset);
        if (q >= min_qual) return i;
    }
    return len;
}

size_t tm_trailing_avx512(const uint8_t *seq, const uint8_t *qual, size_t len,
                          int phred_offset, int min_qual) {
    if (len <= 1) return 0;
    int thresh = min_qual + phred_offset;
    if (thresh < 0 || thresh > 255) {
        return tm_trailing_scalar(seq, qual, len, phred_offset, min_qual);
    }
    const __m512i v_thresh = _mm512_set1_epi8((char)(uint8_t)thresh);
    const __m512i v_N = _mm512_set1_epi8('N');
    const int n_passes = (min_qual <= 0);

    size_t end = len;
    while (end >= 65) {
        size_t pos = end - 64;
        __m512i q = _mm512_loadu_si512((const void *)(qual + pos));
        __m512i s = _mm512_loadu_si512((const void *)(seq + pos));
        __mmask64 ge = _mm512_cmpge_epu8_mask(q, v_thresh);
        __mmask64 is_n = _mm512_cmpeq_epi8_mask(s, v_N);
        uint64_t ok = n_passes ? (uint64_t)(ge | is_n) : (uint64_t)(ge & ~is_n);
        if (ok) {
            size_t highest = 63 - (size_t)__builtin_clzll(ok);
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

void tm_compute_eff_qual_i16_avx512(const uint8_t *seq, const uint8_t *qual, size_t len,
                                    int phred_offset, int16_t *out) {
    const __m256i v_N = _mm256_set1_epi8('N');
    const __m512i v_phred = _mm512_set1_epi16((short)phred_offset);
    size_t i = 0;
    for (; i + 32 <= len; i += 32) {
        __m256i q8 = _mm256_loadu_si256((const __m256i *)(qual + i));
        __m256i s8 = _mm256_loadu_si256((const __m256i *)(seq + i));
        __mmask32 not_n = _mm256_cmpneq_epi8_mask(s8, v_N);
        __m512i q16 = _mm512_sub_epi16(_mm512_cvtepu8_epi16(q8), v_phred);
        __m512i res = _mm512_maskz_mov_epi16(not_n, q16);
        _mm512_storeu_si512((void *)(out + i), res);
    }
    for (; i < len; i++) {
        out[i] = (seq[i] == 'N') ? 0 : (int16_t)((int)qual[i] - phred_offset);
    }
}

int64_t tm_avgqual_sum_avx512(const uint8_t *seq, const uint8_t *qual, size_t len,
                              int phred_offset) {
    const __m256i v_N = _mm256_set1_epi8('N');
    const __m512i v_phred = _mm512_set1_epi16((short)phred_offset);
    const __m512i v_ones = _mm512_set1_epi16(1);
    __m512i acc32 = _mm512_setzero_si512();
    size_t i = 0;
    for (; i + 32 <= len; i += 32) {
        __m256i q8 = _mm256_loadu_si256((const __m256i *)(qual + i));
        __m256i s8 = _mm256_loadu_si256((const __m256i *)(seq + i));
        __mmask32 not_n = _mm256_cmpneq_epi8_mask(s8, v_N);
        __m512i q16 = _mm512_sub_epi16(_mm512_cvtepu8_epi16(q8), v_phred);
        __m512i res = _mm512_maskz_mov_epi16(not_n, q16);
        acc32 = _mm512_add_epi32(acc32, _mm512_madd_epi16(res, v_ones));
    }
    int64_t sum = (int64_t)_mm512_reduce_add_epi32(acc32);
    for (; i < len; i++) {
        sum += (seq[i] == 'N') ? 0 : ((int64_t)qual[i] - phred_offset);
    }
    return sum;
}

size_t tm_sliding_window_avx512(const uint8_t *seq, const uint8_t *qual, size_t len,
                                int phred_offset, int win_len, float req_qual) {
    if (win_len <= 0 || len < (size_t)win_len) return 0;
    if (len > 1024) {
        return tm_sliding_window_scalar(seq, qual, len, phred_offset, win_len, req_qual);
    }
    int16_t q[1024];
    tm_compute_eff_qual_i16_avx512(seq, qual, len, phred_offset, q);

    float total_req = req_qual * (float)win_len;
    int32_t total = 0;
    for (size_t i = 0; i < (size_t)win_len; i++) total += q[i];
    if ((float)total < total_req) return 0;

    size_t keep = len;
    if (win_len == 4 && total_req >= -32000.0f && total_req <= 32000.0f) {
        int16_t thresh16 = (int16_t)ceilf(total_req);
        __m512i v_thresh = _mm512_set1_epi16(thresh16);
        size_t k = 1;
        size_t max_k = len - 3;
        for (; k + 32 <= max_k; k += 32) {
            __m512i s0 = _mm512_loadu_si512((const void *)(q + k));
            __m512i s1 = _mm512_loadu_si512((const void *)(q + k + 1));
            __m512i s2 = _mm512_loadu_si512((const void *)(q + k + 2));
            __m512i s3 = _mm512_loadu_si512((const void *)(q + k + 3));
            __m512i sum = _mm512_add_epi16(_mm512_add_epi16(s0, s1), _mm512_add_epi16(s2, s3));
            uint32_t m = (uint32_t)_mm512_cmplt_epi16_mask(sum, v_thresh);
            if (m) {
                size_t lane = (size_t)__builtin_ctz(m);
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

void tm_phred_shift_avx512(const uint8_t *src, uint8_t *dst, size_t len, int delta) {
    const __m512i v_delta = _mm512_set1_epi8((char)(int8_t)delta);
    size_t i = 0;
    for (; i + 64 <= len; i += 64) {
        __m512i v = _mm512_loadu_si512((const void *)(src + i));
        _mm512_storeu_si512((void *)(dst + i), _mm512_add_epi8(v, v_delta));
    }
    for (; i < len; i++) {
        dst[i] = (uint8_t)((int)src[i] + delta);
    }
}
