#include "makeblastdb_simd.h"
#include <immintrin.h>

/* CRITICAL AVX-512 ALIGNMENT RULE:
 * ALL memory loads/stores MUST use unaligned _mm512_loadu_si512 / _mm512_storeu_si512.
 * Construct constant zmm vectors via register broadcasts (vpbroadcastb/d / vbroadcasti32x4)
 * so GCC NEVER materializes 64-byte aligned vmovdqa64 (%rip), %zmm loads! */

static inline __m512i set1_u8_reg(uint8_t val) {
    uint32_t r = (uint32_t)val;
    __asm__("" : "+r"(r));
    return _mm512_set1_epi8((char)r);
}

static inline __m512i set1_u16_reg(uint16_t val) {
    uint32_t r = (uint32_t)val;
    __asm__("" : "+r"(r));
    return _mm512_set1_epi16((short)r);
}

static inline __m512i set1_u32_reg(uint32_t val) {
    uint32_t r = val;
    __asm__("" : "+r"(r));
    return _mm512_set1_epi32((int)r);
}

static inline __m512i bcast16_to_512(const uint8_t lut16[16]) {
    __m128i v128 = _mm_loadu_si128((const __m128i *)lut16);
    __asm__("" : "+x"(v128));
    return _mm512_broadcast_i32x4(v128);
}

static const uint8_t PROT_LUT_512[256] = {
    0xFE,0xFE,0xFE,0xFE,0xFE,0xFE,0xFE,0xFE, 0xFE,0xFE,0xFE,0xFE,0xFE,0xFE,0xFE,0xFE,
    0xFE,0xFE,0xFE,0xFE,0xFE,0xFE,0xFE,0xFE, 0xFE,0xFE,0xFE,0xFE,0xFE,0xFE,0xFE,0xFE,
    0xFE,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF, 0xFF,0xFF,  25,0xFF,0xFF,   0,0xFF,0xFF,
    0xFE,0xFE,0xFE,0xFE,0xFE,0xFE,0xFE,0xFE, 0xFE,0xFE,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,
    0xFF,   1,   2,   3,   4,   5,   6,   7,    8,   9,  27,  10,  11,  12,  13,  26,
      14,  15,  16,  17,  18,  24,  19,  20,   21,  22,  23,0xFF,0xFF,0xFF,0xFF,0xFF,
    0xFF,   1,   2,   3,   4,   5,   6,   7,    8,   9,  27,  10,  11,  12,  13,  26,
      14,  15,  16,  17,  18,  24,  19,  20,   21,  22,  23,0xFF,0xFF,0xFF,0xFF,0xFF,
    0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF, 0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,
    0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF, 0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,
    0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF, 0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,
    0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF, 0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,
    0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF, 0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,
    0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF, 0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,
    0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF, 0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,
    0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF, 0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,
};

static const uint8_t NUCL4_LUT_512[256] = {
    0xFE,0xFE,0xFE,0xFE,0xFE,0xFE,0xFE,0xFE, 0xFE,0xFE,0xFE,0xFE,0xFE,0xFE,0xFE,0xFE,
    0xFE,0xFE,0xFE,0xFE,0xFE,0xFE,0xFE,0xFE, 0xFE,0xFE,0xFE,0xFE,0xFE,0xFE,0xFE,0xFE,
    0xFE,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF, 0xFF,0xFF,0xFF,0xFF,0xFF,0xFE,0xFF,0xFF,
    0xFE,0xFE,0xFE,0xFE,0xFE,0xFE,0xFE,0xFE, 0xFE,0xFE,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,
    0xFF,   1,  14,   2,  13,0xFF,0xFF,   4,   11,0xFF,0xFF,  12,0xFF,   3,  15,0xFF,
    0xFF,0xFF,   5,   6,   8,   8,   7,   9,   15,  10,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,
    0xFF,   1,  14,   2,  13,0xFF,0xFF,   4,   11,0xFF,0xFF,  12,0xFF,   3,  15,0xFF,
    0xFF,0xFF,   5,   6,   8,   8,   7,   9,   15,  10,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,
    0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF, 0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,
    0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF, 0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,
    0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF, 0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,
    0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF, 0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,
    0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF, 0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,
    0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF, 0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,
    0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF, 0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,
    0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF, 0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,
};

size_t mbdb_scan_fasta_starts_avx512(
    const uint8_t *buf, size_t len, int check_zero,
    uint64_t base_off, uint64_t *out, size_t cap) {
    size_t n = 0;
    if (check_zero && len > 0 && buf[0] == '>') {
        if (n < cap) out[n] = base_off;
        n++;
    }
    if (len < 2) return n;
    const __m512i v_nl = set1_u8_reg('\n');
    const __m512i v_gt = set1_u8_reg('>');
    size_t i = 0;
    size_t limit = len - 1;
    while (i + 64 <= limit) {
        __m512i a = _mm512_loadu_si512((const void *)(buf + i));
        __m512i b = _mm512_loadu_si512((const void *)(buf + i + 1));
        __mmask64 m = _mm512_cmpeq_epi8_mask(a, v_nl) & _mm512_cmpeq_epi8_mask(b, v_gt);
        uint64_t bits = (uint64_t)m;
        while (bits) {
            unsigned tz = (unsigned)__builtin_ctzll(bits);
            if (n < cap) out[n] = base_off + (uint64_t)(i + tz + 1);
            n++;
            bits &= bits - 1;
        }
        i += 64;
    }
    for (; i < limit; i++) {
        if (buf[i] == '\n' && buf[i + 1] == '>') {
            if (n < cap) out[n] = base_off + (uint64_t)(i + 1);
            n++;
        }
    }
    return n;
}

size_t mbdb_encode_prot_strip_avx512(
    const uint8_t *src, size_t len, uint8_t *dst, uint8_t *invalid_char_out) {
    static const uint8_t k_lo[16] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 27, 10, 11, 12, 13, 26, 14};
    static const uint8_t k_hi[16] = {15, 16, 17, 18, 24, 19, 20, 21, 22, 23, 0, 0, 0, 0, 0, 0};
    const __m512i lut_lo = bcast16_to_512(k_lo);
    const __m512i lut_hi = bcast16_to_512(k_hi);
    const __m512i v_A = set1_u8_reg('A');
    const __m512i v_a = set1_u8_reg('a');
    const __m512i v_26 = set1_u8_reg(26);
    const __m512i v_32 = set1_u8_reg(32);
    const __m512i v_16 = set1_u8_reg(16);
    const __m512i v_15 = set1_u8_reg(15);

    size_t i = 0, w = 0;
    while (i + 64 <= len) {
        __m512i x = _mm512_loadu_si512((const void *)(src + i));
        __m512i lo_off = _mm512_sub_epi8(x, v_a);
        __mmask64 is_lower = _mm512_cmplt_epu8_mask(lo_off, v_26);
        __m512i up = _mm512_mask_sub_epi8(x, is_lower, x, v_32);
        __m512i idx = _mm512_sub_epi8(up, v_A);
        __mmask64 is_alpha = _mm512_cmplt_epu8_mask(idx, v_26);
        __mmask64 hi_sel = _mm512_cmpgt_epu8_mask(idx, v_15);

        __m512i v_lo = _mm512_shuffle_epi8(lut_lo, idx);
        __m512i v_hi = _mm512_shuffle_epi8(lut_hi, _mm512_sub_epi8(idx, v_16));
        __m512i enc = _mm512_mask_mov_epi8(v_lo, hi_sel, v_hi);

        uint64_t amask = (uint64_t)is_alpha;
        if (amask == ~0ULL) {
            _mm512_storeu_si512((void *)(dst + w), enc);
            w += 64;
            i += 64;
        } else {
            uint64_t non_alpha = ~amask;
            unsigned tz = (unsigned)__builtin_ctzll(non_alpha);
            if (tz > 0) {
                _mm512_storeu_si512((void *)(dst + w), enc);
                w += tz;
                i += tz;
            }
            uint8_t c = src[i];
            if (c == '\n' || c == '\r' || c == ' ' || c == '\t') {
                i++;
                while (i < len && (src[i] == '\n' || src[i] == '\r' || src[i] == ' ' || src[i] == '\t')) i++;
            } else {
                uint8_t pv = PROT_LUT_512[c];
                if (pv < 0xFE) {
                    dst[w++] = pv;
                } else if (pv == 0xFF) {
                    if (invalid_char_out) *invalid_char_out = c;
                    return (size_t)-1;
                }
                i++;
            }
        }
    }
    if (i < len) {
        size_t got = mbdb_encode_prot_strip_avx2(src + i, len - i, dst + w, invalid_char_out);
        if (got == (size_t)-1) return (size_t)-1;
        w += got;
    }
    return w;
}

int mbdb_pack_nucl_pure_acgt_avx512(
    const uint8_t *src, size_t len, uint8_t *dst_2na,
    size_t *out_nbases, uint8_t *invalid_char_out) {
    const __m512i v_20 = set1_u8_reg(0x20);
    const __m512i v_a = set1_u8_reg('a');
    const __m512i v_c = set1_u8_reg('c');
    const __m512i v_g = set1_u8_reg('g');
    const __m512i v_t = set1_u8_reg('t');
    const __m512i v_u = set1_u8_reg('u');
    const __m512i v_1 = set1_u8_reg(1);
    const __m512i v_2 = set1_u8_reg(2);
    const __m512i v_3 = set1_u8_reg(3);
    const __m512i mul4 = set1_u16_reg(0x0104);
    const __m512i mul16 = set1_u32_reg(0x00010010);

    size_t i = 0, nb = 0, wb = 0;
    uint8_t acc = 0;
    unsigned cnt = 0;

    while (i + 64 <= len) {
        if (cnt == 0) {
            __m512i x = _mm512_loadu_si512((const void *)(src + i));
            __m512i lo = _mm512_or_si512(x, v_20);
            __mmask64 ma = _mm512_cmpeq_epi8_mask(lo, v_a);
            __mmask64 mc = _mm512_cmpeq_epi8_mask(lo, v_c);
            __mmask64 mg = _mm512_cmpeq_epi8_mask(lo, v_g);
            __mmask64 mt = _mm512_cmpeq_epi8_mask(lo, v_t) | _mm512_cmpeq_epi8_mask(lo, v_u);
            __mmask64 valid = ma | mc | mg | mt;
            if ((uint64_t)valid == ~0ULL) {
                __m512i b2 = _mm512_setzero_si512();
                b2 = _mm512_mask_mov_epi8(b2, mc, v_1);
                b2 = _mm512_mask_mov_epi8(b2, mg, v_2);
                b2 = _mm512_mask_mov_epi8(b2, mt, v_3);
                __m512i p16 = _mm512_maddubs_epi16(b2, mul4);
                __m512i p32 = _mm512_madd_epi16(p16, mul16);
                __m128i out16 = _mm512_cvtepi32_epi8(p32);
                _mm_storeu_si128((__m128i *)(dst_2na + wb), out16);
                wb += 16;
                nb += 64;
                i += 64;
                continue;
            }
        }
        uint8_t c = src[i++];
        if (c <= ' ' || (c >= '0' && c <= '9') || c == '-') continue;
        uint8_t lo = c | 0x20u;
        uint8_t b2;
        if (lo == 'a') b2 = 0;
        else if (lo == 'c') b2 = 1;
        else if (lo == 'g') b2 = 2;
        else if (lo == 't' || lo == 'u') b2 = 3;
        else {
            switch (lo) {
                case 'm': case 'r': case 'w': case 's': case 'y': case 'k':
                case 'v': case 'h': case 'd': case 'b': case 'n': case 'x':
                    return 0;
                default:
                    if (invalid_char_out) *invalid_char_out = c;
                    return -1;
            }
        }
        acc = (uint8_t)((acc << 2) | b2);
        cnt++;
        nb++;
        if (cnt == 4) {
            dst_2na[wb++] = acc;
            acc = 0;
            cnt = 0;
        }
    }
    while (i < len) {
        uint8_t c = src[i++];
        if (c <= ' ' || (c >= '0' && c <= '9') || c == '-') continue;
        uint8_t lo = c | 0x20u;
        uint8_t b2;
        if (lo == 'a') b2 = 0;
        else if (lo == 'c') b2 = 1;
        else if (lo == 'g') b2 = 2;
        else if (lo == 't' || lo == 'u') b2 = 3;
        else {
            switch (lo) {
                case 'm': case 'r': case 'w': case 's': case 'y': case 'k':
                case 'v': case 'h': case 'd': case 'b': case 'n': case 'x':
                    return 0;
                default:
                    if (invalid_char_out) *invalid_char_out = c;
                    return -1;
            }
        }
        acc = (uint8_t)((acc << 2) | b2);
        cnt++;
        nb++;
        if (cnt == 4) {
            dst_2na[wb++] = acc;
            acc = 0;
            cnt = 0;
        }
    }
    if (cnt == 0) {
        dst_2na[wb++] = 0;
    } else {
        dst_2na[wb++] = (uint8_t)((acc << (8 - 2 * cnt)) | cnt);
    }
    *out_nbases = nb;
    return 1;
}

size_t mbdb_encode_nucl_4na_strip_avx512(
    const uint8_t *src, size_t len, uint8_t *dst, uint8_t *invalid_char_out) {
    static const uint8_t k_lo[16] = {1, 14, 2, 13, 0, 0, 4, 11, 0, 0, 12, 0, 3, 15, 0, 0};
    static const uint8_t k_hi[16] = {0, 5, 6, 8, 8, 7, 9, 15, 10, 0, 0, 0, 0, 0, 0, 0};
    const __m512i lut_lo = bcast16_to_512(k_lo);
    const __m512i lut_hi = bcast16_to_512(k_hi);
    const __m512i v_A = set1_u8_reg('A');
    const __m512i v_a = set1_u8_reg('a');
    const __m512i v_26 = set1_u8_reg(26);
    const __m512i v_32 = set1_u8_reg(32);
    const __m512i v_16 = set1_u8_reg(16);
    const __m512i v_15 = set1_u8_reg(15);
    const __m512i v_zero = _mm512_setzero_si512();

    size_t i = 0, w = 0;
    while (i + 64 <= len) {
        __m512i x = _mm512_loadu_si512((const void *)(src + i));
        __m512i lo_off = _mm512_sub_epi8(x, v_a);
        __mmask64 is_lower = _mm512_cmplt_epu8_mask(lo_off, v_26);
        __m512i up = _mm512_mask_sub_epi8(x, is_lower, x, v_32);
        __m512i idx = _mm512_sub_epi8(up, v_A);
        __mmask64 is_alpha = _mm512_cmplt_epu8_mask(idx, v_26);
        __mmask64 hi_sel = _mm512_cmpgt_epu8_mask(idx, v_15);
        __m512i v_lo = _mm512_shuffle_epi8(lut_lo, idx);
        __m512i v_hi = _mm512_shuffle_epi8(lut_hi, _mm512_sub_epi8(idx, v_16));
        __m512i enc = _mm512_mask_mov_epi8(v_lo, hi_sel, v_hi);
        __mmask64 valid = is_alpha & _mm512_cmpneq_epi8_mask(enc, v_zero);
        uint64_t vmask = (uint64_t)valid;
        if (vmask == ~0ULL) {
            _mm512_storeu_si512((void *)(dst + w), enc);
            w += 64;
            i += 64;
        } else {
            uint64_t inv = ~vmask;
            unsigned tz = (unsigned)__builtin_ctzll(inv);
            if (tz > 0) {
                _mm512_storeu_si512((void *)(dst + w), enc);
                w += tz;
                i += tz;
            }
            uint8_t c = src[i];
            if (c == '\n' || c == '\r' || c == ' ' || c == '\t') {
                i++;
                while (i < len && (src[i] == '\n' || src[i] == '\r' || src[i] == ' ' || src[i] == '\t')) i++;
            } else {
                uint8_t nv = NUCL4_LUT_512[c];
                if (nv < 0xFE) {
                    dst[w++] = nv;
                } else if (nv == 0xFF) {
                    if (invalid_char_out) *invalid_char_out = c;
                    return (size_t)-1;
                }
                i++;
            }
        }
    }
    if (i < len) {
        size_t got = mbdb_encode_nucl_4na_strip_avx2(src + i, len - i, dst + w, invalid_char_out);
        if (got == (size_t)-1) return (size_t)-1;
        w += got;
    }
    return w;
}

void mbdb_decode_prot_ncbistdaa_avx512(const uint8_t *src, size_t len, uint8_t *dst) {
    static const uint8_t k_lo[16] = {'-', 'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'K', 'L', 'M', 'N', 'P', 'Q'};
    static const uint8_t k_hi[16] = {'R', 'S', 'T', 'V', 'W', 'X', 'Y', 'Z', 'U', '*', 'O', 'J', 'X', 'X', 'X', 'X'};
    const __m512i lut_lo = bcast16_to_512(k_lo);
    const __m512i lut_hi = bcast16_to_512(k_hi);
    const __m512i v_1f = set1_u8_reg(0x1F);
    const __m512i v_0f = set1_u8_reg(0x0F);
    const __m512i v_10 = set1_u8_reg(0x10);
    size_t i = 0;
    while (i + 64 <= len) {
        __m512i x = _mm512_and_si512(_mm512_loadu_si512((const void *)(src + i)), v_1f);
        __mmask64 hi = _mm512_test_epi8_mask(x, v_10);
        __m512i lo_idx = _mm512_and_si512(x, v_0f);
        __m512i a = _mm512_shuffle_epi8(lut_lo, lo_idx);
        __m512i b = _mm512_shuffle_epi8(lut_hi, lo_idx);
        __m512i out = _mm512_mask_mov_epi8(a, hi, b);
        _mm512_storeu_si512((void *)(dst + i), out);
        i += 64;
    }
    if (i < len) {
        mbdb_decode_prot_ncbistdaa_avx2(src + i, len - i, dst + i);
    }
}

void mbdb_decode_nucl_2na_avx512(const uint8_t *src_2na, size_t n_bases, uint8_t *dst) {
    static const uint8_t k_dup4[16] = {0,0,0,0, 1,1,1,1, 2,2,2,2, 3,3,3,3};
    static const uint8_t k_lut[16]  = {'A','C','G','T', 0,0,0,0, 0,0,0,0, 0,0,0,0};
    const __m512i dup4 = bcast16_to_512(k_dup4);
    const __m512i lut = bcast16_to_512(k_lut);
    const __m512i m0 = set1_u32_reg(0x00000003);
    const __m512i m1 = set1_u32_reg(0x00000300);
    const __m512i m2 = set1_u32_reg(0x00030000);
    const __m512i m3 = set1_u32_reg(0x03000000);
    size_t full64 = n_bases >> 6;
    size_t o = 0;
    for (size_t k = 0; k < full64; k++) {
        __m128i in16 = _mm_loadu_si128((const __m128i *)(src_2na + k * 16));
        uint32_t w0 = (uint32_t)_mm_extract_epi32(in16, 0);
        uint32_t w1 = (uint32_t)_mm_extract_epi32(in16, 1);
        uint32_t w2 = (uint32_t)_mm_extract_epi32(in16, 2);
        uint32_t w3 = (uint32_t)_mm_extract_epi32(in16, 3);
        __m512i lanes = _mm512_set_epi32(
            0, 0, 0, (int)w3,
            0, 0, 0, (int)w2,
            0, 0, 0, (int)w1,
            0, 0, 0, (int)w0);
        __m512i rep = _mm512_shuffle_epi8(lanes, dup4);
        __m512i s6 = _mm512_and_si512(_mm512_srli_epi16(rep, 6), m0);
        __m512i s4 = _mm512_and_si512(_mm512_srli_epi16(rep, 4), m1);
        __m512i s2 = _mm512_and_si512(_mm512_srli_epi16(rep, 2), m2);
        __m512i s0 = _mm512_and_si512(rep,                        m3);
        __m512i idx = _mm512_or_si512(_mm512_or_si512(s6, s4), _mm512_or_si512(s2, s0));
        __m512i ascii = _mm512_shuffle_epi8(lut, idx);
        _mm512_storeu_si512((void *)(dst + o), ascii);
        o += 64;
    }
    size_t done = full64 << 6;
    if (done < n_bases) {
        mbdb_decode_nucl_2na_avx2(src_2na + (done >> 2), n_bases - done, dst + done);
    }
}

void mbdb_revcomp_iupac_avx512(const uint8_t *src, uint8_t *dst, size_t len) {
    static const uint8_t k_rev16[16] = {15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0};
    static const uint8_t k_comp_lo[16] = {'T','V','G','H','E','F','C','D','I','J','M','L','K','N','O','P'};
    static const uint8_t k_comp_hi[16] = {'Q','Y','S','A','A','B','W','X','R','Z', 0,0,0,0,0,0};
    const __m512i rev16 = bcast16_to_512(k_rev16);
    const __m512i comp_lo = bcast16_to_512(k_comp_lo);
    const __m512i comp_hi = bcast16_to_512(k_comp_hi);
    const __m512i v_A = set1_u8_reg('A');
    const __m512i v_26 = set1_u8_reg(26);
    const __m512i v_16 = set1_u8_reg(16);
    const __m512i v_15 = set1_u8_reg(15);

    size_t i = 0;
    while (i + 64 <= len) {
        __m512i x = _mm512_loadu_si512((const void *)(src + len - 64 - i));
        __m512i idx = _mm512_sub_epi8(x, v_A);
        __mmask64 is_up = _mm512_cmplt_epu8_mask(idx, v_26);
        if ((uint64_t)is_up == ~0ULL) {
            __mmask64 hi_sel = _mm512_cmpgt_epu8_mask(idx, v_15);
            __m512i c = _mm512_mask_mov_epi8(
                _mm512_shuffle_epi8(comp_lo, idx),
                hi_sel,
                _mm512_shuffle_epi8(comp_hi, _mm512_sub_epi8(idx, v_16)));
            /* Reverse 16-byte chunks, then reverse the four 128-bit lanes (3,2,1,0). */
            __m512i r = _mm512_shuffle_epi8(c, rev16);
            r = _mm512_shuffle_i32x4(r, r, 0x1B);
            _mm512_storeu_si512((void *)(dst + i), r);
        } else {
            mbdb_revcomp_iupac_scalar(src + len - 64 - i, dst + i, 64);
        }
        i += 64;
    }
    if (i < len) {
        mbdb_revcomp_iupac_avx2(src, dst + i, len - i);
    }
}
