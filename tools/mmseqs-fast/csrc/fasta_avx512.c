/* SIMD FASTA scanning helpers (AVX-512BW/VL): 64-byte scanning & whitespace stripping. */
#include <immintrin.h>
#include <stdint.h>
#include <stddef.h>

size_t mmsf_find_byte_avx512(const uint8_t *buf, size_t n, uint8_t needle) {
    const __m512i vN = _mm512_set1_epi8((char)needle);
    size_t i = 0;
    for (; i + 64 <= n; i += 64) {
        __mmask64 m = _mm512_cmpeq_epi8_mask(_mm512_loadu_si512((const void *)(buf + i)), vN);
        if (m) return i + (size_t)__builtin_ctzll((uint64_t)m);
    }
    for (; i < n; i++) {
        if (buf[i] == needle) return i;
    }
    return n;
}

size_t mmsf_copy_seq_avx512(const uint8_t *src, size_t n, uint8_t *dst, size_t *out_len) {
    const __m512i vSpace = _mm512_set1_epi8(' ');
    const __m512i vGt = _mm512_set1_epi8('>');
    size_t i = 0, o = 0;
    while (i + 64 <= n) {
        __m512i v = _mm512_loadu_si512((const void *)(src + i));
        __mmask64 gt_m = _mm512_cmpeq_epi8_mask(v, vGt);
        __mmask64 ws_m = _mm512_cmple_epu8_mask(v, vSpace);
        if ((gt_m | ws_m) == 0) {
            _mm512_storeu_si512((void *)(dst + o), v);
            i += 64;
            o += 64;
            continue;
        }
        size_t limit = gt_m ? (size_t)__builtin_ctzll((uint64_t)gt_m) : 64;
        for (size_t k = 0; k < limit; k++) {
            uint8_t c = src[i + k];
            if (c > (uint8_t)' ') dst[o++] = c;
        }
        if (gt_m) {
            *out_len = o;
            return i + limit;
        }
        i += 64;
    }
    while (i < n && src[i] != (uint8_t)'>') {
        uint8_t c = src[i++];
        if (c > (uint8_t)' ') dst[o++] = c;
    }
    *out_len = o;
    return i;
}
