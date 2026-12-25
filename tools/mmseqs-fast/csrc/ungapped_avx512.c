// Striped 8-bit ungapped diagonal kernel (port of MMseqs2 SmithWaterman::ungapped_alignment), AVX-512BW.
// Lane k of vector i holds query position k*W + i; padding positions score 0 (value = bias).
#include <immintrin.h>
#include <stdint.h>
#include <string.h>

#define VL 64
#define ALPH 21

static inline uint8_t *align64(uint8_t *p) { return (uint8_t *)(((uintptr_t)p + 63) & ~(uintptr_t)63); }

void mmsf_ungapped_profile_avx512(const uint8_t *lin, int len, uint8_t bias, uint8_t *out) {
    int W = (len + VL - 1) / VL;
    if (W < 1) W = 1;
    uint8_t *o = align64(out);
    for (int r = 0; r < ALPH; r++)
        for (int i = 0; i < W; i++)
            for (int k = 0; k < VL; k++) {
                int pos = k * W + i;
                *o++ = pos < len ? lin[(size_t)r * len + pos] : bias;
            }
}

// whole-register byte shift towards higher lanes by one, zero fill
static inline __m512i shl1(__m512i a) {
    __m512i up16 = _mm512_alignr_epi64(a, _mm512_setzero_si512(), 6);
    return _mm512_alignr_epi8(a, up16, 15);
}

static inline int hmax_u8(__m512i v) {
    __m256i y = _mm256_max_epu8(_mm512_castsi512_si256(v), _mm512_extracti64x4_epi64(v, 1));
    __m128i m = _mm_max_epu8(_mm256_castsi256_si128(y), _mm256_extracti128_si256(y, 1));
    m = _mm_max_epu8(m, _mm_srli_si128(m, 8));
    m = _mm_max_epu8(m, _mm_srli_si128(m, 4));
    m = _mm_max_epu8(m, _mm_srli_si128(m, 2));
    m = _mm_max_epu8(m, _mm_srli_si128(m, 1));
    return _mm_extract_epi8(m, 0);
}

#define DEF_FIXED(WW)                                                                      \
    static int score_w##WW(const __m512i *prof, __m512i vb, const uint8_t *t, int n) {     \
        __m512i H[WW];                                                                     \
        for (int i = 0; i < WW; i++) H[i] = _mm512_setzero_si512();                        \
        __m512i M = _mm512_setzero_si512();                                                \
        for (int j = 0; j < n; j++) {                                                      \
            const __m512i *p = prof + (size_t)t[j] * WW;                                   \
            __m512i S = shl1(H[WW - 1]);                                                   \
            for (int i = WW - 1; i > 0; i--) {                                             \
                __m512i x = _mm512_subs_epu8(_mm512_adds_epu8(H[i - 1], _mm512_loadu_si512(p + i)), vb); \
                H[i] = x;                                                                  \
                M = _mm512_max_epu8(M, x);                                                 \
            }                                                                              \
            __m512i x = _mm512_subs_epu8(_mm512_adds_epu8(S, _mm512_loadu_si512(p)), vb);   \
            H[0] = x;                                                                      \
            M = _mm512_max_epu8(M, x);                                                     \
        }                                                                                  \
        return hmax_u8(M);                                                                 \
    }
DEF_FIXED(1)
DEF_FIXED(2)
DEF_FIXED(3)
DEF_FIXED(4)
DEF_FIXED(5)
DEF_FIXED(6)
DEF_FIXED(7)
DEF_FIXED(8)
DEF_FIXED(9)
DEF_FIXED(10)
DEF_FIXED(11)
DEF_FIXED(12)
DEF_FIXED(13)
DEF_FIXED(14)
DEF_FIXED(15)
DEF_FIXED(16)

// Shift bytes across 128-bit lane boundaries using one masked permutation.
__attribute__((target("avx512vbmi")))
static inline __m512i shl1_vbmi(__m512i v) {
    const __m512i indices = _mm512_set_epi32(
        0x3e3d3c3b, 0x3a393837, 0x36353433, 0x3231302f,
        0x2e2d2c2b, 0x2a292827, 0x26252423, 0x2221201f,
        0x1e1d1c1b, 0x1a191817, 0x16151413, 0x1211100f,
        0x0e0d0c0b, 0x0a090807, 0x06050403, 0x02010000);
    return _mm512_maskz_permutexvar_epi8((__mmask64)~1ULL, indices, v);
}

// 65..128 positions. Keep the two maxima independent until the final reduction.
__attribute__((target("avx512vbmi")))
static int score_vbmi_2(const __m512i *prof, __m512i vb, const uint8_t *t, int n) {
    __m512i a = _mm512_setzero_si512(), b = a, ma = a, mb = a;
    for (int j = 0; j < n; j++) {
        const __m512i *p = prof + (size_t)t[j] * 2;
        __m512i carry = shl1_vbmi(b);
        b = _mm512_subs_epu8(_mm512_adds_epu8(a, _mm512_load_si512(p + 1)), vb);
        a = _mm512_subs_epu8(_mm512_adds_epu8(carry, _mm512_load_si512(p)), vb);
        ma = _mm512_max_epu8(ma, a);
        mb = _mm512_max_epu8(mb, b);
    }
    return hmax_u8(_mm512_max_epu8(ma, mb));
}

typedef __m512i m512u __attribute__((__aligned__(1), __may_alias__));

static int score_generic(const __m512i *prof, int W, __m512i vb, const uint8_t *t, int n, uint8_t *a, uint8_t *b) {
    __m512i M = _mm512_setzero_si512();
    uint8_t *cur = a, *prev = b;
    memset(cur, 0, (size_t)W * 64);
    memset(prev, 0, (size_t)W * 64);
    for (int j = 0; j < n; j++) {
        const __m512i *p = prof + (size_t)t[j] * W;
        __m512i S = shl1(_mm512_loadu_si512((const m512u *)(cur + (size_t)(W - 1) * 64)));
        uint8_t *tmp = prev; prev = cur; cur = tmp;
        for (int i = 0; i < W; i++) {
            S = _mm512_subs_epu8(_mm512_adds_epu8(S, _mm512_loadu_si512((const m512u *)(p + i))), vb);
            _mm512_storeu_si512((m512u *)(cur + (size_t)i * 64), S);
            M = _mm512_max_epu8(M, S);
            S = _mm512_loadu_si512((const m512u *)(prev + (size_t)i * 64));
        }
    }
    return hmax_u8(M);
}

int mmsf_ungapped_score_avx512(const uint8_t *prof_raw, int len, uint8_t bias, const uint8_t *t, int n, uint8_t *work) {
    int W = (len + VL - 1) / VL;
    if (W < 1) W = 1;
    const __m512i *prof = (const __m512i *)align64((uint8_t *)prof_raw);
    __m512i vb = _mm512_set1_epi8((char)bias);
    switch (W) {
    case 1: return score_w1(prof, vb, t, n);
    case 2:
        if (__builtin_cpu_supports("avx512vbmi")) return score_vbmi_2(prof, vb, t, n);
        return score_w2(prof, vb, t, n);
    case 3: return score_w3(prof, vb, t, n);
    case 4: return score_w4(prof, vb, t, n);
    case 5: return score_w5(prof, vb, t, n);
    case 6: return score_w6(prof, vb, t, n);
    case 7: return score_w7(prof, vb, t, n);
    case 8: return score_w8(prof, vb, t, n);
    case 9: return score_w9(prof, vb, t, n);
    case 10: return score_w10(prof, vb, t, n);
    case 11: return score_w11(prof, vb, t, n);
    case 12: return score_w12(prof, vb, t, n);
    case 13: return score_w13(prof, vb, t, n);
    case 14: return score_w14(prof, vb, t, n);
    case 15: return score_w15(prof, vb, t, n);
    case 16: return score_w16(prof, vb, t, n);
    default: {
        uint8_t *a = align64(work);
        return score_generic(prof, W, vb, t, n, a, a + (size_t)W * 64);
    }
    }
}

