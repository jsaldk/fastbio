#include "makeblastdb_simd.h"
#include <immintrin.h>

/* All AVX2 memory operations strictly use unaligned _mm256_loadu_si256 / _mm256_storeu_si256. */

static inline __m256i make_lut256(
    int8_t b0, int8_t b1, int8_t b2, int8_t b3,
    int8_t b4, int8_t b5, int8_t b6, int8_t b7,
    int8_t b8, int8_t b9, int8_t b10, int8_t b11,
    int8_t b12, int8_t b13, int8_t b14, int8_t b15) {
    return _mm256_setr_epi8(
        b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15,
        b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15);
}

size_t mbdb_scan_fasta_starts_avx2(
    const uint8_t *buf, size_t len, int check_zero,
    uint64_t base_off, uint64_t *out, size_t cap) {
    size_t n = 0;
    if (check_zero && len > 0 && buf[0] == '>') {
        if (n < cap) out[n] = base_off;
        n++;
    }
    if (len < 2) return n;
    const __m256i v_nl = _mm256_set1_epi8('\n');
    const __m256i v_gt = _mm256_set1_epi8('>');
    size_t i = 0;
    size_t limit = len - 1;
    while (i + 32 <= limit) {
        __m256i a = _mm256_loadu_si256((const __m256i *)(buf + i));
        __m256i b = _mm256_loadu_si256((const __m256i *)(buf + i + 1));
        __m256i m = _mm256_and_si256(_mm256_cmpeq_epi8(a, v_nl), _mm256_cmpeq_epi8(b, v_gt));
        uint32_t bits = (uint32_t)_mm256_movemask_epi8(m);
        while (bits) {
            unsigned tz = (unsigned)__builtin_ctz(bits);
            if (n < cap) out[n] = base_off + (uint64_t)(i + tz + 1);
            n++;
            bits &= bits - 1;
        }
        i += 32;
    }
    for (; i < limit; i++) {
        if (buf[i] == '\n' && buf[i + 1] == '>') {
            if (n < cap) out[n] = base_off + (uint64_t)(i + 1);
            n++;
        }
    }
    return n;
}

size_t mbdb_encode_prot_strip_avx2(
    const uint8_t *src, size_t len, uint8_t *dst, uint8_t *invalid_char_out) {
    /* A..P (0..15) -> 1,2,3,4,5,6,7,8,9,27,10,11,12,13,26,14 */
    const __m256i lut_lo = make_lut256(1, 2, 3, 4, 5, 6, 7, 8, 9, 27, 10, 11, 12, 13, 26, 14);
    /* Q..Z (16..25) -> 15,16,17,18,24,19,20,21,22,23 */
    const __m256i lut_hi = make_lut256(15, 16, 17, 18, 24, 19, 20, 21, 22, 23, 0, 0, 0, 0, 0, 0);
    const __m256i v_A = _mm256_set1_epi8('A');
    const __m256i v_a = _mm256_set1_epi8('a');
    const __m256i v_26 = _mm256_set1_epi8(26);
    const __m256i v_32 = _mm256_set1_epi8(32);
    const __m256i v_16 = _mm256_set1_epi8(16);
    const __m256i v_80 = _mm256_set1_epi8((int8_t)-128);

    size_t i = 0, w = 0;
    while (i + 32 <= len) {
        __m256i x = _mm256_loadu_si256((const __m256i *)(src + i));
        /* Fold a..z -> A..Z */
        __m256i lo_off = _mm256_sub_epi8(x, v_a);
        __m256i is_lower = _mm256_cmpgt_epi8(_mm256_xor_si256(v_26, v_80), _mm256_xor_si256(lo_off, v_80));
        __m256i up = _mm256_sub_epi8(x, _mm256_and_si256(is_lower, v_32));
        __m256i idx = _mm256_sub_epi8(up, v_A);
        __m256i is_alpha = _mm256_cmpgt_epi8(_mm256_xor_si256(v_26, v_80), _mm256_xor_si256(idx, v_80));
        uint32_t amask = (uint32_t)_mm256_movemask_epi8(is_alpha);

        /* Compute encoded vector for A..Z */
        __m256i hi_sel = _mm256_cmpgt_epi8(idx, _mm256_set1_epi8(15));
        __m256i v_lo = _mm256_shuffle_epi8(lut_lo, idx);
        __m256i v_hi = _mm256_shuffle_epi8(lut_hi, _mm256_sub_epi8(idx, v_16));
        __m256i enc = _mm256_blendv_epi8(v_lo, v_hi, hi_sel);

        if (amask == 0xFFFFFFFFu) {
            _mm256_storeu_si256((__m256i *)(dst + w), enc);
            w += 32;
            i += 32;
        } else {
            uint32_t non_alpha = ~amask;
            unsigned tz = (unsigned)__builtin_ctz(non_alpha);
            if (tz > 0) {
                /* Safe because caller guarantees dst cap >= len + 64 */
                _mm256_storeu_si256((__m256i *)(dst + w), enc);
                w += tz;
                i += tz;
            }
            /* Handle non-alpha bytes (typically '\n' or '\r') */
            uint8_t c = src[i];
            if (c == '\n' || c == '\r' || c == ' ' || c == '\t') {
                i++;
                while (i < len && (src[i] == '\n' || src[i] == '\r' || src[i] == ' ' || src[i] == '\t')) i++;
            } else {
                size_t got = mbdb_encode_prot_strip_scalar(src + i, 1, dst + w, invalid_char_out);
                if (got == (size_t)-1) return (size_t)-1;
                w += got;
                i++;
            }
        }
    }
    if (i < len) {
        size_t got = mbdb_encode_prot_strip_scalar(src + i, len - i, dst + w, invalid_char_out);
        if (got == (size_t)-1) return (size_t)-1;
        w += got;
    }
    return w;
}

int mbdb_pack_nucl_pure_acgt_avx2(
    const uint8_t *src, size_t len, uint8_t *dst_2na,
    size_t *out_nbases, uint8_t *invalid_char_out) {
    /* Strip whitespace + verify pure A/C/G/T/U while packing 32 bases -> 8 bytes when aligned to 4-base boundary */
    const __m256i v_20 = _mm256_set1_epi8(0x20);
    const __m256i v_a = _mm256_set1_epi8('a');
    const __m256i v_c = _mm256_set1_epi8('c');
    const __m256i v_g = _mm256_set1_epi8('g');
    const __m256i v_t = _mm256_set1_epi8('t');
    const __m256i v_u = _mm256_set1_epi8('u');
    const __m256i v_1 = _mm256_set1_epi8(1);
    const __m256i v_2 = _mm256_set1_epi8(2);
    const __m256i v_3 = _mm256_set1_epi8(3);
    const __m256i mul4 = _mm256_set1_epi16(0x0104); /* [4, 1] per pair of bytes */
    const __m256i mul16 = _mm256_set1_epi32(0x00010010); /* [16, 1] per pair of u16 */
    const __m256i shuf_pack = make_lut256(0, 4, 8, 12, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);

    size_t i = 0, nb = 0, wb = 0;
    uint8_t acc = 0;
    unsigned cnt = 0;

    while (i + 32 <= len) {
        if (cnt == 0) {
            __m256i x = _mm256_loadu_si256((const __m256i *)(src + i));
            __m256i lo = _mm256_or_si256(x, v_20);
            __m256i ma = _mm256_cmpeq_epi8(lo, v_a);
            __m256i mc = _mm256_cmpeq_epi8(lo, v_c);
            __m256i mg = _mm256_cmpeq_epi8(lo, v_g);
            __m256i mt = _mm256_or_si256(_mm256_cmpeq_epi8(lo, v_t), _mm256_cmpeq_epi8(lo, v_u));
            __m256i valid = _mm256_or_si256(_mm256_or_si256(ma, mc), _mm256_or_si256(mg, mt));
            uint32_t vmask = (uint32_t)_mm256_movemask_epi8(valid);
            if (vmask == 0xFFFFFFFFu) {
                /* All 32 bytes are pure A/C/G/T/U! Pack 32 bases -> 8 bytes in one shot. */
                __m256i b2 = _mm256_or_si256(
                    _mm256_or_si256(_mm256_and_si256(mc, v_1), _mm256_and_si256(mg, v_2)),
                    _mm256_and_si256(mt, v_3));
                /* Pair (b0,b1) -> b0*4 + b1 in u16 lanes */
                __m256i p16 = _mm256_maddubs_epi16(b2, mul4);
                /* Pair (p0,p1) -> p0*16 + p1 in u32 lanes */
                __m256i p32 = _mm256_madd_epi16(p16, mul16);
                __m256i packed = _mm256_shuffle_epi8(p32, shuf_pack);
                uint32_t lo4 = (uint32_t)_mm256_extract_epi32(packed, 0);
                uint32_t hi4 = (uint32_t)_mm256_extract_epi32(packed, 4);
                dst_2na[wb]     = (uint8_t)(lo4);
                dst_2na[wb + 1] = (uint8_t)(lo4 >> 8);
                dst_2na[wb + 2] = (uint8_t)(lo4 >> 16);
                dst_2na[wb + 3] = (uint8_t)(lo4 >> 24);
                dst_2na[wb + 4] = (uint8_t)(hi4);
                dst_2na[wb + 5] = (uint8_t)(hi4 >> 8);
                dst_2na[wb + 6] = (uint8_t)(hi4 >> 16);
                dst_2na[wb + 7] = (uint8_t)(hi4 >> 24);
                wb += 8;
                nb += 32;
                i += 32;
                continue;
            }
        }
        /* Scalar step until cnt == 0 or past whitespace/ambiguity */
        uint8_t c = src[i++];
        if (c <= ' ' || (c >= '0' && c <= '9') || c == '-') continue;
        uint8_t lo = c | 0x20u;
        uint8_t b2;
        if (lo == 'a') b2 = 0;
        else if (lo == 'c') b2 = 1;
        else if (lo == 'g') b2 = 2;
        else if (lo == 't' || lo == 'u') b2 = 3;
        else {
            /* Distinguish valid IUPAC ambiguity vs invalid char */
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

size_t mbdb_encode_nucl_4na_strip_avx2(
    const uint8_t *src, size_t len, uint8_t *dst, uint8_t *invalid_char_out) {
    /* A..P (0..15) -> 1,14,2,13,0,0,4,11,0,0,12,0,3,15,0,0 (0 means invalid!) */
    const __m256i lut_lo = make_lut256(1, 14, 2, 13, 0, 0, 4, 11, 0, 0, 12, 0, 3, 15, 0, 0);
    /* Q..Z (16..25) -> 0,5,6,8,8,7,9,15,10,0 */
    const __m256i lut_hi = make_lut256(0, 5, 6, 8, 8, 7, 9, 15, 10, 0, 0, 0, 0, 0, 0, 0);
    const __m256i v_A = _mm256_set1_epi8('A');
    const __m256i v_a = _mm256_set1_epi8('a');
    const __m256i v_26 = _mm256_set1_epi8(26);
    const __m256i v_32 = _mm256_set1_epi8(32);
    const __m256i v_16 = _mm256_set1_epi8(16);
    const __m256i v_80 = _mm256_set1_epi8((int8_t)-128);
    const __m256i v_zero = _mm256_setzero_si256();

    size_t i = 0, w = 0;
    while (i + 32 <= len) {
        __m256i x = _mm256_loadu_si256((const __m256i *)(src + i));
        __m256i lo_off = _mm256_sub_epi8(x, v_a);
        __m256i is_lower = _mm256_cmpgt_epi8(_mm256_xor_si256(v_26, v_80), _mm256_xor_si256(lo_off, v_80));
        __m256i up = _mm256_sub_epi8(x, _mm256_and_si256(is_lower, v_32));
        __m256i idx = _mm256_sub_epi8(up, v_A);
        __m256i is_alpha = _mm256_cmpgt_epi8(_mm256_xor_si256(v_26, v_80), _mm256_xor_si256(idx, v_80));
        __m256i hi_sel = _mm256_cmpgt_epi8(idx, _mm256_set1_epi8(15));
        __m256i v_lo = _mm256_shuffle_epi8(lut_lo, idx);
        __m256i v_hi = _mm256_shuffle_epi8(lut_hi, _mm256_sub_epi8(idx, v_16));
        __m256i enc = _mm256_blendv_epi8(v_lo, v_hi, hi_sel);
        __m256i nonzero = _mm256_cmpgt_epi8(enc, v_zero);
        __m256i valid = _mm256_and_si256(is_alpha, nonzero);
        uint32_t vmask = (uint32_t)_mm256_movemask_epi8(valid);
        if (vmask == 0xFFFFFFFFu) {
            _mm256_storeu_si256((__m256i *)(dst + w), enc);
            w += 32;
            i += 32;
        } else {
            uint32_t inv = ~vmask;
            unsigned tz = (unsigned)__builtin_ctz(inv);
            if (tz > 0) {
                _mm256_storeu_si256((__m256i *)(dst + w), enc);
                w += tz;
                i += tz;
            }
            uint8_t c = src[i];
            if (c == '\n' || c == '\r' || c == ' ' || c == '\t') {
                i++;
                while (i < len && (src[i] == '\n' || src[i] == '\r' || src[i] == ' ' || src[i] == '\t')) i++;
            } else {
                size_t got = mbdb_encode_nucl_4na_strip_scalar(src + i, 1, dst + w, invalid_char_out);
                if (got == (size_t)-1) return (size_t)-1;
                w += got;
                i++;
            }
        }
    }
    if (i < len) {
        size_t got = mbdb_encode_nucl_4na_strip_scalar(src + i, len - i, dst + w, invalid_char_out);
        if (got == (size_t)-1) return (size_t)-1;
        w += got;
    }
    return w;
}

void mbdb_decode_prot_ncbistdaa_avx2(const uint8_t *src, size_t len, uint8_t *dst) {
    const __m256i lut_lo = make_lut256('-', 'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'K', 'L', 'M', 'N', 'P', 'Q');
    const __m256i lut_hi = make_lut256('R', 'S', 'T', 'V', 'W', 'X', 'Y', 'Z', 'U', '*', 'O', 'J', 'X', 'X', 'X', 'X');
    const __m256i v_1f = _mm256_set1_epi8(0x1F);
    const __m256i v_0f = _mm256_set1_epi8(0x0F);
    const __m256i v_10 = _mm256_set1_epi8(0x10);
    size_t i = 0;
    while (i + 32 <= len) {
        __m256i x = _mm256_and_si256(_mm256_loadu_si256((const __m256i *)(src + i)), v_1f);
        __m256i hi = _mm256_cmpeq_epi8(_mm256_and_si256(x, v_10), v_10);
        __m256i lo_idx = _mm256_and_si256(x, v_0f);
        __m256i a = _mm256_shuffle_epi8(lut_lo, lo_idx);
        __m256i b = _mm256_shuffle_epi8(lut_hi, lo_idx);
        __m256i out = _mm256_blendv_epi8(a, b, hi);
        _mm256_storeu_si256((__m256i *)(dst + i), out);
        i += 32;
    }
    if (i < len) {
        mbdb_decode_prot_ncbistdaa_scalar(src + i, len - i, dst + i);
    }
}

void mbdb_decode_nucl_2na_avx2(const uint8_t *src_2na, size_t n_bases, uint8_t *dst) {
    /* Expand 8 packed bytes -> 32 ASCII bases per iteration */
    const __m256i dup4 = _mm256_setr_epi8(
        0,0,0,0, 1,1,1,1, 2,2,2,2, 3,3,3,3,
        0,0,0,0, 1,1,1,1, 2,2,2,2, 3,3,3,3);
    const __m256i lut = make_lut256('A', 'C', 'G', 'T', 0,0,0,0, 0,0,0,0, 0,0,0,0);
    const __m256i m3 = _mm256_set1_epi8(3);
    /* Shift each 4-byte group (b0,b1,b2,b3) by 6,4,2,0 bits using multiply-high trick or lane shifts:
     * byte k in 4-byte group sits at bit offset 6,4,2,0.
     * In u32 lane containing replicated byte B|B<<8|B<<16|B<<24:
     *   lane0 needs (B>>6)&3, lane1 needs (B>>4)&3, lane2 needs (B>>2)&3, lane3 needs B&3.
     * Multiply-shift: isolate pairs with shifts on u16! */
    const __m256i m_even_lo = _mm256_set1_epi32(0x00FF00FF);
    size_t full32 = n_bases >> 5;
    size_t o = 0;
    for (size_t k = 0; k < full32; k++) {
        uint32_t w0, w1;
        __builtin_memcpy(&w0, src_2na + k * 8, 4);
        __builtin_memcpy(&w1, src_2na + k * 8 + 4, 4);
        __m256i v = _mm256_set_epi32(0, 0, 0, (int)w1, 0, 0, 0, (int)w0);
        __m256i rep = _mm256_shuffle_epi8(v, dup4);
        /* Within each u32 [b, b, b, b]:
         * byte 0: shift right 6 -> (rep >> 6) & 0x03 at byte 0
         * byte 1: shift right 4 -> (rep >> 4) & 0x03 at byte 1
         * byte 2: shift right 2 -> (rep >> 2) & 0x03 at byte 2
         * byte 3: shift right 0 -> rep & 0x03 at byte 3 */
        __m256i s6 = _mm256_and_si256(_mm256_srli_epi16(rep, 6), _mm256_set1_epi32(0x00000003));
        __m256i s4 = _mm256_and_si256(_mm256_srli_epi16(rep, 4), _mm256_set1_epi32(0x00000300));
        __m256i s2 = _mm256_and_si256(_mm256_srli_epi16(rep, 2), _mm256_set1_epi32(0x00030000));
        __m256i s0 = _mm256_and_si256(rep,                        _mm256_set1_epi32(0x03000000));
        (void)m_even_lo;
        (void)m3;
        __m256i idx = _mm256_or_si256(_mm256_or_si256(s6, s4), _mm256_or_si256(s2, s0));
        __m256i ascii = _mm256_shuffle_epi8(lut, idx);
        _mm256_storeu_si256((__m256i *)(dst + o), ascii);
        o += 32;
    }
    size_t done = full32 << 5;
    if (done < n_bases) {
        mbdb_decode_nucl_2na_scalar(src_2na + (done >> 2), n_bases - done, dst + done);
    }
}

void mbdb_revcomp_iupac_avx2(const uint8_t *src, uint8_t *dst, size_t len) {
    /* Fast path for uppercase IUPAC A..Z; falls back per-block if non-uppercase */
    const __m256i rev16 = _mm256_setr_epi8(
        15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0,
        15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0);
    /* A..P (0..15) complement */
    const __m256i comp_lo = make_lut256('T','V','G','H','E','F','C','D','I','J','M','L','K','N','O','P');
    /* Q..Z (16..25) complement */
    const __m256i comp_hi = make_lut256('Q','Y','S','A','A','B','W','X','R','Z', 0,0,0,0,0,0);
    const __m256i v_A = _mm256_set1_epi8('A');
    const __m256i v_26 = _mm256_set1_epi8(26);
    const __m256i v_16 = _mm256_set1_epi8(16);
    const __m256i v_80 = _mm256_set1_epi8((int8_t)-128);

    size_t i = 0;
    while (i + 32 <= len) {
        __m256i x = _mm256_loadu_si256((const __m256i *)(src + len - 32 - i));
        __m256i idx = _mm256_sub_epi8(x, v_A);
        __m256i is_up = _mm256_cmpgt_epi8(_mm256_xor_si256(v_26, v_80), _mm256_xor_si256(idx, v_80));
        if ((uint32_t)_mm256_movemask_epi8(is_up) == 0xFFFFFFFFu) {
            __m256i hi_sel = _mm256_cmpgt_epi8(idx, _mm256_set1_epi8(15));
            __m256i c = _mm256_blendv_epi8(
                _mm256_shuffle_epi8(comp_lo, idx),
                _mm256_shuffle_epi8(comp_hi, _mm256_sub_epi8(idx, v_16)),
                hi_sel);
            __m256i r = _mm256_shuffle_epi8(c, rev16);
            r = _mm256_permute2x128_si256(r, r, 0x01);
            _mm256_storeu_si256((__m256i *)(dst + i), r);
        } else {
            mbdb_revcomp_iupac_scalar(src + len - 32 - i, dst + i, 32);
        }
        i += 32;
    }
    if (i < len) {
        mbdb_revcomp_iupac_scalar(src, dst + i, len - i);
    }
}
