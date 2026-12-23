/* SIMD FASTA scanning helpers (AVX2): find byte (e.g. '\n' or '>') and strip whitespace. */
#include <immintrin.h>
#include <stdint.h>
#include <stddef.h>

size_t mmsf_find_byte_avx2(const uint8_t *buf, size_t n, uint8_t needle) {
    const __m256i vN = _mm256_set1_epi8((char)needle);
    size_t i = 0;
    for (; i + 32 <= n; i += 32) {
        uint32_t m = (uint32_t)_mm256_movemask_epi8(
            _mm256_cmpeq_epi8(_mm256_loadu_si256((const __m256i *)(buf + i)), vN));
        if (m) return i + (size_t)__builtin_ctz(m);
    }
    for (; i < n; i++) {
        if (buf[i] == needle) return i;
    }
    return n;
}

/* Copy bytes > ' ' from src[0..n] until '>' or end; returns bytes consumed from src,
 * writes number of non-ws bytes emitted to *out_len. Fast path copies 32B chunks when
 * all 32 bytes are > ' ' and != '>'. */
size_t mmsf_copy_seq_avx2(const uint8_t *src, size_t n, uint8_t *dst, size_t *out_len) {
    const __m256i vSpace = _mm256_set1_epi8(' ');
    const __m256i vGt = _mm256_set1_epi8('>');
    size_t i = 0, o = 0;
    while (i + 32 <= n) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(src + i));
        uint32_t gt_m = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, vGt));
        /* bytes <= ' ' (signed: <= 0x20 and >= 0; note non-ASCII has bit 7 set -> treat as > ' ' via epu8) */
        __m256i le_sp = _mm256_cmpeq_epi8(_mm256_max_epu8(v, vSpace), vSpace);
        uint32_t ws_m = (uint32_t)_mm256_movemask_epi8(le_sp);
        if ((gt_m | ws_m) == 0) {
            _mm256_storeu_si256((__m256i *)(dst + o), v);
            i += 32;
            o += 32;
            continue;
        }
        size_t limit = gt_m ? (size_t)__builtin_ctz(gt_m) : 32;
        if (ws_m == 0) {
            /* Only '>' inside this 32B block; copy prefix up to '>'. */
            for (size_t k = 0; k < limit; k++) dst[o++] = src[i + k];
            *out_len = o;
            return i + limit;
        }
        /* Mixed whitespace (usually 1 newline) and possibly '>': scalar within this 32B block. */
        for (size_t k = 0; k < limit; k++) {
            uint8_t c = src[i + k];
            if (c > (uint8_t)' ') dst[o++] = c;
        }
        if (gt_m) {
            *out_len = o;
            return i + limit;
        }
        i += 32;
    }
    while (i < n && src[i] != (uint8_t)'>') {
        uint8_t c = src[i++];
        if (c > (uint8_t)' ') dst[o++] = c;
    }
    *out_len = o;
    return i;
}
