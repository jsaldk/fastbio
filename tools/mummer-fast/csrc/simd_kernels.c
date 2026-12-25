#include <stddef.h>
#include <stdint.h>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define MF_X86_64 1
#else
#define MF_X86_64 0
#endif

static int mf_cpu_level = -1;

static inline int mf_get_cpu_level(void) {
    int lvl = mf_cpu_level;
    if (__builtin_expect(lvl >= 0, 1)) {
        return lvl;
    }
#if MF_X86_64 && (defined(__GNUC__) || defined(__clang__))
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx512f")) {
        lvl = 2;
    } else if (__builtin_cpu_supports("avx2")) {
        lvl = 1;
    } else {
        lvl = 0;
    }
#else
    lvl = 0;
#endif
    mf_cpu_level = lvl;
    return lvl;
}

int mf_simd_level(void) {
    return mf_get_cpu_level();
}

static size_t mf_lcp_scalar(const uint8_t *a, const uint8_t *b, size_t max_len) {
    size_t i = 0;
    while (i + 8 <= max_len) {
        uint64_t va, vb;
        __builtin_memcpy(&va, a + i, 8);
        __builtin_memcpy(&vb, b + i, 8);
        uint64_t diff = va ^ vb;
        if (diff != 0) {
            return i + (size_t)(__builtin_ctzll(diff) >> 3);
        }
        i += 8;
    }
    while (i < max_len && a[i] == b[i]) {
        i++;
    }
    return i;
}

static size_t mf_lcp_rev_scalar(const uint8_t *a, const uint8_t *b, size_t max_len) {
    size_t i = 0;
    while (i < max_len && a[-(ptrdiff_t)i] == b[-(ptrdiff_t)i]) {
        i++;
    }
    return i;
}

static size_t mf_count_mm_scalar(const uint8_t *a, const uint8_t *b, size_t len) {
    size_t mm = 0;
    for (size_t i = 0; i < len; i++) {
        mm += (a[i] != b[i]);
    }
    return mm;
}

static inline uint8_t comp_byte(uint8_t c) {
    switch (c) {
        case 'A': return 'T';
        case 'C': return 'G';
        case 'G': return 'C';
        case 'T': return 'A';
        case 'U': return 'A';
        case 'a': return 't';
        case 'c': return 'g';
        case 'g': return 'c';
        case 't': return 'a';
        case 'u': return 'a';
        case 'M': return 'K';
        case 'R': return 'Y';
        case 'W': return 'W';
        case 'S': return 'S';
        case 'Y': return 'R';
        case 'K': return 'M';
        case 'V': return 'B';
        case 'H': return 'D';
        case 'D': return 'H';
        case 'B': return 'V';
        case 'm': return 'k';
        case 'r': return 'y';
        case 'w': return 'w';
        case 's': return 's';
        case 'y': return 'r';
        case 'k': return 'm';
        case 'v': return 'b';
        case 'h': return 'd';
        case 'd': return 'h';
        case 'b': return 'v';
        default:  return c;
    }
}

static void mf_revcomp_scalar(const uint8_t *src, uint8_t *dst, size_t len) {
    for (size_t i = 0; i < len; i++) {
        dst[i] = comp_byte(src[len - 1 - i]);
    }
}

static void mf_tolower_scalar(const uint8_t *src, uint8_t *dst, size_t len) {
    for (size_t i = 0; i < len; i++) {
        uint8_t c = src[i];
        dst[i] = (c >= 'A' && c <= 'Z') ? (uint8_t)(c + 32) : c;
    }
}

static void mf_toupper_scalar(const uint8_t *src, uint8_t *dst, size_t len) {
    for (size_t i = 0; i < len; i++) {
        uint8_t c = src[i];
        dst[i] = (c >= 'a' && c <= 'z') ? (uint8_t)(c - 32) : c;
    }
}

static void mf_banded_row_scalar(
    const int32_t *prev_h,
    const int32_t *prev_e,
    int32_t *cur_h,
    int32_t *cur_e,
    uint8_t *tb_row,
    const uint8_t *q_slice,
    uint8_t r_base,
    int32_t j_len,
    int32_t match_sc,
    int32_t mismatch_sc,
    int32_t gap_open,
    int32_t gap_ext
) {
    int32_t f = -1000000000;
    uint8_t f_from_ext = 0;
    for (int32_t k = 0; k < j_len; k++) {
        uint8_t qb = q_slice[k];
        int32_t sub = (r_base == qb && (r_base == 'a' || r_base == 'c' || r_base == 'g' || r_base == 't'))
                          ? match_sc
                          : mismatch_sc;
        int32_t diag = prev_h[k] + sub;
        int32_t e_open = prev_h[k + 1] - gap_open - gap_ext;
        int32_t e_ext = prev_e[k + 1] - gap_ext;
        int32_t e = e_open >= e_ext ? e_open : e_ext;
        uint8_t tb = (e_open >= e_ext) ? 0 : 4;
        int32_t h = diag;
        uint8_t dir = 0;
        if (e > h) {
            h = e;
            dir = 1;
        }
        if (f > h) {
            h = f;
            dir = 2;
        }
        cur_h[k] = h;
        cur_e[k] = e;
        tb_row[k] = (uint8_t)(dir | tb | f_from_ext);
        int32_t f_open = h - gap_open - gap_ext;
        int32_t f_ext = f - gap_ext;
        if (f_open >= f_ext) {
            f = f_open;
            f_from_ext = 0;
        } else {
            f = f_ext;
            f_from_ext = 8;
        }
    }
}

#if MF_X86_64 && (defined(__GNUC__) || defined(__clang__))

__attribute__((target("avx2")))
static size_t mf_lcp_avx2(const uint8_t *a, const uint8_t *b, size_t max_len) {
    size_t i = 0;
    while (i + 32 <= max_len) {
        __m256i va = _mm256_loadu_si256((const __m256i *)(a + i));
        __m256i vb = _mm256_loadu_si256((const __m256i *)(b + i));
        __m256i eq = _mm256_cmpeq_epi8(va, vb);
        uint32_t mask = (uint32_t)_mm256_movemask_epi8(eq);
        if (mask != 0xFFFFFFFFu) {
            return i + (size_t)__builtin_ctz(~mask);
        }
        i += 32;
    }
    return i + mf_lcp_scalar(a + i, b + i, max_len - i);
}

__attribute__((target("avx512f,avx512bw")))
static size_t mf_lcp_avx512(const uint8_t *a, const uint8_t *b, size_t max_len) {
    size_t i = 0;
    while (i + 64 <= max_len) {
        __m512i va = _mm512_loadu_si512((const void *)(a + i));
        __m512i vb = _mm512_loadu_si512((const void *)(b + i));
        uint64_t neq = (uint64_t)_mm512_cmpneq_epi8_mask(va, vb);
        if (neq != 0) {
            return i + (size_t)__builtin_ctzll(neq);
        }
        i += 64;
    }
    return i + mf_lcp_avx2(a + i, b + i, max_len - i);
}

__attribute__((target("avx2")))
static size_t mf_lcp_rev_avx2(const uint8_t *a, const uint8_t *b, size_t max_len) {
    size_t i = 0;
    while (i + 32 <= max_len) {
        __m256i va = _mm256_loadu_si256((const __m256i *)(a - (ptrdiff_t)i - 31));
        __m256i vb = _mm256_loadu_si256((const __m256i *)(b - (ptrdiff_t)i - 31));
        __m256i eq = _mm256_cmpeq_epi8(va, vb);
        uint32_t mask = (uint32_t)_mm256_movemask_epi8(eq);
        if (mask != 0xFFFFFFFFu) {
            return i + (size_t)__builtin_clz(~mask);
        }
        i += 32;
    }
    return i + mf_lcp_rev_scalar(a - (ptrdiff_t)i, b - (ptrdiff_t)i, max_len - i);
}

__attribute__((target("avx512f,avx512bw")))
static size_t mf_lcp_rev_avx512(const uint8_t *a, const uint8_t *b, size_t max_len) {
    size_t i = 0;
    while (i + 64 <= max_len) {
        __m512i va = _mm512_loadu_si512((const void *)(a - (ptrdiff_t)i - 63));
        __m512i vb = _mm512_loadu_si512((const void *)(b - (ptrdiff_t)i - 63));
        uint64_t neq = (uint64_t)_mm512_cmpneq_epi8_mask(va, vb);
        if (neq != 0) {
            return i + (size_t)__builtin_clzll(neq);
        }
        i += 64;
    }
    return i + mf_lcp_rev_avx2(a - (ptrdiff_t)i, b - (ptrdiff_t)i, max_len - i);
}

__attribute__((target("avx2")))
static size_t mf_count_mm_avx2(const uint8_t *a, const uint8_t *b, size_t len) {
    size_t i = 0, mm = 0;
    while (i + 32 <= len) {
        __m256i va = _mm256_loadu_si256((const __m256i *)(a + i));
        __m256i vb = _mm256_loadu_si256((const __m256i *)(b + i));
        __m256i eq = _mm256_cmpeq_epi8(va, vb);
        uint32_t mask = (uint32_t)_mm256_movemask_epi8(eq);
        mm += (size_t)__builtin_popcount(~mask);
        i += 32;
    }
    return mm + mf_count_mm_scalar(a + i, b + i, len - i);
}

__attribute__((target("avx512f,avx512bw")))
static size_t mf_count_mm_avx512(const uint8_t *a, const uint8_t *b, size_t len) {
    size_t i = 0, mm = 0;
    while (i + 64 <= len) {
        __m512i va = _mm512_loadu_si512((const void *)(a + i));
        __m512i vb = _mm512_loadu_si512((const void *)(b + i));
        uint64_t neq = (uint64_t)_mm512_cmpneq_epi8_mask(va, vb);
        mm += (size_t)__builtin_popcountll(neq);
        i += 64;
    }
    return mm + mf_count_mm_avx2(a + i, b + i, len - i);
}

__attribute__((target("avx2")))
static void mf_tolower_avx2(const uint8_t *src, uint8_t *dst, size_t len) {
    size_t i = 0;
    const __m256i vA = _mm256_set1_epi8('A' - 128);
    const __m256i vZ = _mm256_set1_epi8('Z' - 128);
    const __m256i vA_m1 = _mm256_set1_epi8('A' - 129);
    const __m256i vZ_p1 = _mm256_set1_epi8('Z' - 127);
    const __m256i v128 = _mm256_set1_epi8((char)-128);
    const __m256i v32 = _mm256_set1_epi8(32);
    (void)vA;
    (void)vZ;
    while (i + 32 <= len) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(src + i));
        __m256i shifted = _mm256_sub_epi8(v, v128);
        __m256i geA = _mm256_cmpgt_epi8(shifted, vA_m1);
        __m256i leZ = _mm256_cmpgt_epi8(vZ_p1, shifted);
        __m256i mask = _mm256_and_si256(geA, leZ);
        __m256i out = _mm256_add_epi8(v, _mm256_and_si256(mask, v32));
        _mm256_storeu_si256((__m256i *)(dst + i), out);
        i += 32;
    }
    mf_tolower_scalar(src + i, dst + i, len - i);
}

__attribute__((target("avx512f,avx512bw")))
static void mf_tolower_avx512(const uint8_t *src, uint8_t *dst, size_t len) {
    size_t i = 0;
    const __m512i vA = _mm512_set1_epi8('A');
    const __m512i vZ = _mm512_set1_epi8('Z');
    const __m512i v32 = _mm512_set1_epi8(32);
    while (i + 64 <= len) {
        __m512i v = _mm512_loadu_si512((const void *)(src + i));
        __mmask64 m = _mm512_cmpge_epu8_mask(v, vA) & _mm512_cmple_epu8_mask(v, vZ);
        __m512i out = _mm512_mask_add_epi8(v, m, v, v32);
        _mm512_storeu_si512((void *)(dst + i), out);
        i += 64;
    }
    mf_tolower_avx2(src + i, dst + i, len - i);
}

__attribute__((target("avx2")))
static void mf_toupper_avx2(const uint8_t *src, uint8_t *dst, size_t len) {
    size_t i = 0;
    const __m256i va = _mm256_set1_epi8('a' - 128);
    const __m256i vz = _mm256_set1_epi8('z' - 128);
    const __m256i va_m1 = _mm256_set1_epi8('a' - 129);
    const __m256i vz_p1 = _mm256_set1_epi8('z' - 127);
    const __m256i v128 = _mm256_set1_epi8((char)-128);
    const __m256i v32 = _mm256_set1_epi8(32);
    (void)va;
    (void)vz;
    while (i + 32 <= len) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(src + i));
        __m256i shifted = _mm256_sub_epi8(v, v128);
        __m256i gea = _mm256_cmpgt_epi8(shifted, va_m1);
        __m256i lez = _mm256_cmpgt_epi8(vz_p1, shifted);
        __m256i mask = _mm256_and_si256(gea, lez);
        __m256i out = _mm256_sub_epi8(v, _mm256_and_si256(mask, v32));
        _mm256_storeu_si256((__m256i *)(dst + i), out);
        i += 32;
    }
    mf_toupper_scalar(src + i, dst + i, len - i);
}

__attribute__((target("avx512f,avx512bw")))
static void mf_toupper_avx512(const uint8_t *src, uint8_t *dst, size_t len) {
    size_t i = 0;
    const __m512i va = _mm512_set1_epi8('a');
    const __m512i vz = _mm512_set1_epi8('z');
    const __m512i v32 = _mm512_set1_epi8(32);
    while (i + 64 <= len) {
        __m512i v = _mm512_loadu_si512((const void *)(src + i));
        __mmask64 m = _mm512_cmpge_epu8_mask(v, va) & _mm512_cmple_epu8_mask(v, vz);
        __m512i out = _mm512_mask_sub_epi8(v, m, v, v32);
        _mm512_storeu_si512((void *)(dst + i), out);
        i += 64;
    }
    mf_toupper_avx2(src + i, dst + i, len - i);
}

__attribute__((target("avx2")))
static void mf_revcomp_avx2(const uint8_t *src, uint8_t *dst, size_t len) {
    /* Fast AVX2 reverse + complement for pure ACGTacgt blocks, scalar fallback if IUPAC/other */
    const __m256i rev_idx = _mm256_setr_epi8(
        15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0,
        15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0
    );
    const __m256i v_case = _mm256_set1_epi8(0x20);
    const __m256i v_a = _mm256_set1_epi8('a');
    const __m256i v_c = _mm256_set1_epi8('c');
    const __m256i v_g = _mm256_set1_epi8('g');
    const __m256i v_t = _mm256_set1_epi8('t');
    const __m256i xor_at = _mm256_set1_epi8('a' ^ 't');
    const __m256i xor_cg = _mm256_set1_epi8('c' ^ 'g');

    size_t i = 0;
    while (i + 32 <= len) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(src + len - i - 32));
        __m256i lo = _mm256_or_si256(v, v_case);
        __m256i is_at = _mm256_or_si256(_mm256_cmpeq_epi8(lo, v_a), _mm256_cmpeq_epi8(lo, v_t));
        __m256i is_cg = _mm256_or_si256(_mm256_cmpeq_epi8(lo, v_c), _mm256_cmpeq_epi8(lo, v_g));
        __m256i valid = _mm256_or_si256(is_at, is_cg);
        if ((uint32_t)_mm256_movemask_epi8(valid) == 0xFFFFFFFFu) {
            __m256i comp = _mm256_xor_si256(
                v,
                _mm256_or_si256(_mm256_and_si256(is_at, xor_at), _mm256_and_si256(is_cg, xor_cg))
            );
            __m256i shuf = _mm256_shuffle_epi8(comp, rev_idx);
            __m256i rev = _mm256_permute2x128_si256(shuf, shuf, 0x01);
            _mm256_storeu_si256((__m256i *)(dst + i), rev);
        } else {
            for (size_t k = 0; k < 32; k++) {
                dst[i + k] = comp_byte(src[len - 1 - (i + k)]);
            }
        }
        i += 32;
    }
    for (; i < len; i++) {
        dst[i] = comp_byte(src[len - 1 - i]);
    }
}

__attribute__((target("avx512f,avx512bw")))
static void mf_revcomp_avx512(const uint8_t *src, uint8_t *dst, size_t len) {
    /* Delegate to AVX2 revcomp (handles 32B/iter cleanly, AVX-512 byte-reverse needs VBMI) */
    mf_revcomp_avx2(src, dst, len);
}

__attribute__((target("avx2")))
static void mf_banded_row_avx2(
    const int32_t *prev_h,
    const int32_t *prev_e,
    int32_t *cur_h,
    int32_t *cur_e,
    uint8_t *tb_row,
    const uint8_t *q_slice,
    uint8_t r_base,
    int32_t j_len,
    int32_t match_sc,
    int32_t mismatch_sc,
    int32_t gap_open,
    int32_t gap_ext
) {
    int32_t r_valid = (r_base == 'a' || r_base == 'c' || r_base == 'g' || r_base == 't');
    int32_t open_ext = gap_open + gap_ext;
    __m256i v_r = _mm256_set1_epi32((int32_t)r_base);
    __m256i v_match = _mm256_set1_epi32(r_valid ? match_sc : mismatch_sc);
    __m256i v_mis = _mm256_set1_epi32(mismatch_sc);
    __m256i v_oe = _mm256_set1_epi32(open_ext);
    __m256i v_ge = _mm256_set1_epi32(gap_ext);

    /* Vectorized vertical (E) + diagonal (H_diag) pass, then scalar horizontal (F) scan */
    int32_t k = 0;
    for (; k + 8 <= j_len; k += 8) {
        __m128i q8 = _mm_loadl_epi64((const __m128i *)(q_slice + k));
        __m256i q32 = _mm256_cvtepu8_epi32(q8);
        __m256i eq = _mm256_cmpeq_epi32(q32, v_r);
        __m256i sub = _mm256_blendv_epi8(v_mis, v_match, eq);

        __m256i ph = _mm256_loadu_si256((const __m256i *)(prev_h + k));
        __m256i diag = _mm256_add_epi32(ph, sub);

        __m256i ph1 = _mm256_loadu_si256((const __m256i *)(prev_h + k + 1));
        __m256i pe1 = _mm256_loadu_si256((const __m256i *)(prev_e + k + 1));
        __m256i e_open = _mm256_sub_epi32(ph1, v_oe);
        __m256i e_ext = _mm256_sub_epi32(pe1, v_ge);
        __m256i e = _mm256_max_epi32(e_open, e_ext);
        __m256i h = _mm256_max_epi32(diag, e);

        _mm256_storeu_si256((__m256i *)(cur_h + k), h);
        _mm256_storeu_si256((__m256i *)(cur_e + k), e);

        uint32_t e_wins = (uint32_t)_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(e, diag)));
        uint32_t e_is_ext = (uint32_t)_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(e_ext, e_open)));
        for (int32_t t = 0; t < 8; t++) {
            uint8_t dir = (uint8_t)((e_wins >> t) & 1u);
            uint8_t eflag = (uint8_t)(((e_is_ext >> t) & 1u) << 2);
            tb_row[k + t] = (uint8_t)(dir | eflag);
        }
    }
    for (; k < j_len; k++) {
        int32_t sub = (r_valid && r_base == q_slice[k]) ? match_sc : mismatch_sc;
        int32_t diag = prev_h[k] + sub;
        int32_t e_open = prev_h[k + 1] - open_ext;
        int32_t e_ext = prev_e[k + 1] - gap_ext;
        int32_t e = e_open >= e_ext ? e_open : e_ext;
        uint8_t eflag = (e_open >= e_ext) ? 0 : 4;
        int32_t h = diag;
        uint8_t dir = 0;
        if (e > h) {
            h = e;
            dir = 1;
        }
        cur_h[k] = h;
        cur_e[k] = e;
        tb_row[k] = (uint8_t)(dir | eflag);
    }

    int32_t f = -1000000000;
    uint8_t f_from_ext = 0;
    for (int32_t i = 0; i < j_len; i++) {
        int32_t h = cur_h[i];
        uint8_t tb = (uint8_t)(tb_row[i] | f_from_ext);
        if (f > h) {
            h = f;
            tb = (uint8_t)((tb & 0xFCu) | 2u);
            cur_h[i] = h;
        }
        tb_row[i] = tb;
        int32_t f_open = h - open_ext;
        int32_t f_ext = f - gap_ext;
        if (f_open >= f_ext) {
            f = f_open;
            f_from_ext = 0;
        } else {
            f = f_ext;
            f_from_ext = 8u;
        }
    }
}

__attribute__((target("avx512f,avx512bw")))
static void mf_banded_row_avx512(
    const int32_t *prev_h,
    const int32_t *prev_e,
    int32_t *cur_h,
    int32_t *cur_e,
    uint8_t *tb_row,
    const uint8_t *q_slice,
    uint8_t r_base,
    int32_t j_len,
    int32_t match_sc,
    int32_t mismatch_sc,
    int32_t gap_open,
    int32_t gap_ext
) {
    int32_t r_valid = (r_base == 'a' || r_base == 'c' || r_base == 'g' || r_base == 't');
    int32_t open_ext = gap_open + gap_ext;
    __m512i v_r = _mm512_set1_epi32((int32_t)r_base);
    __m512i v_match = _mm512_set1_epi32(r_valid ? match_sc : mismatch_sc);
    __m512i v_mis = _mm512_set1_epi32(mismatch_sc);
    __m512i v_oe = _mm512_set1_epi32(open_ext);
    __m512i v_ge = _mm512_set1_epi32(gap_ext);

    int32_t k = 0;
    for (; k + 16 <= j_len; k += 16) {
        __m128i q16 = _mm_loadu_si128((const __m128i *)(q_slice + k));
        __m512i q32 = _mm512_cvtepu8_epi32(q16);
        __mmask16 eq = _mm512_cmpeq_epi32_mask(q32, v_r);
        __m512i sub = _mm512_mask_mov_epi32(v_mis, eq, v_match);

        __m512i ph = _mm512_loadu_si512((const void *)(prev_h + k));
        __m512i diag = _mm512_add_epi32(ph, sub);

        __m512i ph1 = _mm512_loadu_si512((const void *)(prev_h + k + 1));
        __m512i pe1 = _mm512_loadu_si512((const void *)(prev_e + k + 1));
        __m512i e_open = _mm512_sub_epi32(ph1, v_oe);
        __m512i e_ext = _mm512_sub_epi32(pe1, v_ge);
        __m512i e = _mm512_max_epi32(e_open, e_ext);
        __m512i h = _mm512_max_epi32(diag, e);

        _mm512_storeu_si512((void *)(cur_h + k), h);
        _mm512_storeu_si512((void *)(cur_e + k), e);

        uint32_t e_wins = (uint32_t)_mm512_cmpgt_epi32_mask(e, diag);
        uint32_t e_is_ext = (uint32_t)_mm512_cmpgt_epi32_mask(e_ext, e_open);
        for (int32_t t = 0; t < 16; t++) {
            uint8_t dir = (uint8_t)((e_wins >> t) & 1u);
            uint8_t eflag = (uint8_t)(((e_is_ext >> t) & 1u) << 2);
            tb_row[k + t] = (uint8_t)(dir | eflag);
        }
    }
    for (; k < j_len; k++) {
        int32_t sub = (r_valid && r_base == q_slice[k]) ? match_sc : mismatch_sc;
        int32_t diag = prev_h[k] + sub;
        int32_t e_open = prev_h[k + 1] - open_ext;
        int32_t e_ext = prev_e[k + 1] - gap_ext;
        int32_t e = e_open >= e_ext ? e_open : e_ext;
        uint8_t eflag = (e_open >= e_ext) ? 0 : 4;
        int32_t h = diag;
        uint8_t dir = 0;
        if (e > h) {
            h = e;
            dir = 1;
        }
        cur_h[k] = h;
        cur_e[k] = e;
        tb_row[k] = (uint8_t)(dir | eflag);
    }

    int32_t f = -1000000000;
    uint8_t f_from_ext = 0;
    for (int32_t i = 0; i < j_len; i++) {
        int32_t h = cur_h[i];
        uint8_t tb = (uint8_t)(tb_row[i] | f_from_ext);
        if (f > h) {
            h = f;
            tb = (uint8_t)((tb & 0xFCu) | 2u);
            cur_h[i] = h;
        }
        tb_row[i] = tb;
        int32_t f_open = h - open_ext;
        int32_t f_ext = f - gap_ext;
        if (f_open >= f_ext) {
            f = f_open;
            f_from_ext = 0;
        } else {
            f = f_ext;
            f_from_ext = 8u;
        }
    }
}

#endif

size_t mf_lcp_extend(const uint8_t *a, const uint8_t *b, size_t max_len) {
#if MF_X86_64 && (defined(__GNUC__) || defined(__clang__))
    int lvl = mf_get_cpu_level();
    if (lvl >= 2) return mf_lcp_avx512(a, b, max_len);
    if (lvl >= 1) return mf_lcp_avx2(a, b, max_len);
#endif
    return mf_lcp_scalar(a, b, max_len);
}

size_t mf_lcp_extend_rev(const uint8_t *a, const uint8_t *b, size_t max_len) {
#if MF_X86_64 && (defined(__GNUC__) || defined(__clang__))
    int lvl = mf_get_cpu_level();
    if (lvl >= 2) return mf_lcp_rev_avx512(a, b, max_len);
    if (lvl >= 1) return mf_lcp_rev_avx2(a, b, max_len);
#endif
    return mf_lcp_rev_scalar(a, b, max_len);
}

size_t mf_count_mismatches(const uint8_t *a, const uint8_t *b, size_t len) {
#if MF_X86_64 && (defined(__GNUC__) || defined(__clang__))
    int lvl = mf_get_cpu_level();
    if (lvl >= 2) return mf_count_mm_avx512(a, b, len);
    if (lvl >= 1) return mf_count_mm_avx2(a, b, len);
#endif
    return mf_count_mm_scalar(a, b, len);
}

void mf_revcomp(const uint8_t *src, uint8_t *dst, size_t len) {
#if MF_X86_64 && (defined(__GNUC__) || defined(__clang__))
    int lvl = mf_get_cpu_level();
    if (lvl >= 2) { mf_revcomp_avx512(src, dst, len); return; }
    if (lvl >= 1) { mf_revcomp_avx2(src, dst, len); return; }
#endif
    mf_revcomp_scalar(src, dst, len);
}

void mf_to_lower(const uint8_t *src, uint8_t *dst, size_t len) {
#if MF_X86_64 && (defined(__GNUC__) || defined(__clang__))
    int lvl = mf_get_cpu_level();
    if (lvl >= 2) { mf_tolower_avx512(src, dst, len); return; }
    if (lvl >= 1) { mf_tolower_avx2(src, dst, len); return; }
#endif
    mf_tolower_scalar(src, dst, len);
}

void mf_to_upper(const uint8_t *src, uint8_t *dst, size_t len) {
#if MF_X86_64 && (defined(__GNUC__) || defined(__clang__))
    int lvl = mf_get_cpu_level();
    if (lvl >= 2) { mf_toupper_avx512(src, dst, len); return; }
    if (lvl >= 1) { mf_toupper_avx2(src, dst, len); return; }
#endif
    mf_toupper_scalar(src, dst, len);
}

void mf_banded_row(
    const int32_t *prev_h,
    const int32_t *prev_e,
    int32_t *cur_h,
    int32_t *cur_e,
    uint8_t *tb_row,
    const uint8_t *q_slice,
    uint8_t r_base,
    int32_t j_len,
    int32_t match_sc,
    int32_t mismatch_sc,
    int32_t gap_open,
    int32_t gap_ext
) {
#if MF_X86_64 && (defined(__GNUC__) || defined(__clang__))
    int lvl = mf_get_cpu_level();
    if (lvl >= 2) {
        mf_banded_row_avx512(prev_h, prev_e, cur_h, cur_e, tb_row, q_slice, r_base, j_len, match_sc, mismatch_sc, gap_open, gap_ext);
        return;
    }
    if (lvl >= 1) {
        mf_banded_row_avx2(prev_h, prev_e, cur_h, cur_e, tb_row, q_slice, r_base, j_len, match_sc, mismatch_sc, gap_open, gap_ext);
        return;
    }
#endif
    mf_banded_row_scalar(prev_h, prev_e, cur_h, cur_e, tb_row, q_slice, r_base, j_len, match_sc, mismatch_sc, gap_open, gap_ext);
}
