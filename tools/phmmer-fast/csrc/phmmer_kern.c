#include "phmmer_kern.h"

#include <immintrin.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#if defined(__x86_64__) || defined(_M_X64)
static uint64_t read_xcr0(void) {
    uint32_t eax = 0, edx = 0;
    __asm__ __volatile__("xgetbv" : "=a"(eax), "=d"(edx) : "c"(0));
    return ((uint64_t)edx << 32) | eax;
}

static void cpuid_ex(uint32_t leaf, uint32_t subleaf, uint32_t out[4]) {
    __asm__ __volatile__("cpuid"
                         : "=a"(out[0]), "=b"(out[1]), "=c"(out[2]), "=d"(out[3])
                         : "a"(leaf), "c"(subleaf));
}

int phmmer_cpu_simd_level(void) {
    static int cached = -1;
    if (cached >= 0) {
        return cached;
    }
    uint32_t r[4] = {0, 0, 0, 0};
    cpuid_ex(0, 0, r);
    if (r[0] < 7) {
        cached = PHMMER_SIMD_SCALAR;
        return cached;
    }

    cpuid_ex(1, 0, r);
    int osxsave = (int)((r[2] >> 27) & 1u);
    int avx     = (int)((r[2] >> 28) & 1u);
    int fma     = (int)((r[2] >> 12) & 1u);
    if (!osxsave || !avx) {
        cached = PHMMER_SIMD_SCALAR;
        return cached;
    }
    uint64_t xcr0 = read_xcr0();
    int ymm_ok = ((xcr0 & 0x6u) == 0x6u);
    int zmm_ok = ((xcr0 & 0xE6u) == 0xE6u);

    cpuid_ex(7, 0, r);
    int avx2     = (int)((r[1] >> 5) & 1u);
    int avx512f  = (int)((r[1] >> 16) & 1u);
    int avx512bw = (int)((r[1] >> 30) & 1u);

    if (zmm_ok && avx512f && avx512bw) {
        cached = PHMMER_SIMD_AVX512;
    } else if (ymm_ok && avx2 && fma) {
        cached = PHMMER_SIMD_AVX2;
    } else {
        cached = PHMMER_SIMD_SCALAR;
    }
    return cached;
}
#else
int phmmer_cpu_simd_level(void) {
    return PHMMER_SIMD_SCALAR;
}
#endif

int phmmer_resolve_simd(int requested) {
    int cap = phmmer_cpu_simd_level();
    if (requested == PHMMER_SIMD_AUTO) {
        return cap;
    }
    if (requested == PHMMER_SIMD_AVX512 && cap < PHMMER_SIMD_AVX512) {
        return cap;
    }
    if (requested == PHMMER_SIMD_AVX2 && cap < PHMMER_SIMD_AVX2) {
        return cap;
    }
    if (requested < PHMMER_SIMD_SCALAR || requested > PHMMER_SIMD_AVX512) {
        return cap;
    }
    return requested;
}

const char *phmmer_simd_name(int level) {
    switch (level) {
        case PHMMER_SIMD_AVX512: return "avx512";
        case PHMMER_SIMD_AVX2:   return "avx2";
        default:                 return "scalar";
    }
}

int32_t phmmer_msv_stripe_width(int32_t simd_level) {
    int level = phmmer_resolve_simd(simd_level);
    if (level == PHMMER_SIMD_AVX512) return 64;
    if (level == PHMMER_SIMD_AVX2) return 32;
    return 1;
}

void phmmer_msv_pack_striped_u8(
    const uint8_t *emit_u8,
    int32_t m_len,
    int32_t k_alpha,
    int32_t simd_level,
    uint8_t *striped_out
) {
    int32_t w = phmmer_msv_stripe_width(simd_level);
    int32_t q_seg = (m_len + w - 1) / w;
    size_t row_bytes = (size_t)q_seg * (size_t)w;
    for (int32_t a = 0; a <= k_alpha; ++a) {
        const uint8_t *src = emit_u8 + (size_t)a * (size_t)m_len;
        uint8_t *dst = striped_out + (size_t)a * row_bytes;
        memset(dst, 0, row_bytes);
        for (int32_t q = 0; q < q_seg; ++q) {
            for (int32_t lane = 0; lane < w; ++lane) {
                int32_t pos = lane * q_seg + q;
                if (pos < m_len) {
                    dst[(size_t)q * (size_t)w + (size_t)lane] = src[pos];
                }
            }
        }
    }
}

static inline uint8_t sat_add_u8(uint8_t a, uint8_t b) {
    uint16_t s = (uint16_t)a + (uint16_t)b;
    return (s > 255u) ? 255u : (uint8_t)s;
}

static inline uint8_t sat_sub_u8(uint8_t a, uint8_t b) {
    return (a > b) ? (uint8_t)(a - b) : 0u;
}

/* ---- Scalar ungapped local MSV uint8 ---- */

static uint8_t msv_u8_scalar(
    const uint8_t *seq,
    int32_t seq_len,
    const uint8_t *emit_u8,
    int32_t m_len,
    int32_t k_alpha,
    uint8_t bias_b,
    uint8_t *work
) {
    if (m_len <= 0 || seq_len <= 0) {
        return 0u;
    }
    uint8_t *prev = work;
    uint8_t *curr = work + (size_t)(m_len + 65);
    memset(prev, 0, (size_t)(m_len + 1));
    curr[0] = 0u;

    uint8_t best = 0u;
    for (int32_t t = 0; t < seq_len; ++t) {
        uint8_t a = seq[t];
        if (a > (uint8_t)k_alpha) {
            a = (uint8_t)k_alpha;
        }
        const uint8_t *row = emit_u8 + (size_t)a * (size_t)m_len;
        for (int32_t i = 0; i < m_len; ++i) {
            uint8_t sv = sat_add_u8(sat_sub_u8(prev[i], bias_b), row[i]);
            curr[i + 1] = sv;
            if (sv > best) {
                best = sv;
            }
        }
        if (best == 255u) {
            return 255u;
        }
        uint8_t *tmp = prev;
        prev = curr;
        curr = tmp;
        curr[0] = 0u;
    }
    return best;
}

#if defined(__x86_64__) || defined(_M_X64)
/* ---- AVX2 Farrar striped MSV uint8 (32 lanes, register-resident up to Q=16) ---- */

__attribute__((target("avx2")))
static inline __m256i slli_1byte_avx2(__m256i v) {
    __m256i carry = _mm256_permute2x128_si256(v, v, 0x08);
    return _mm256_alignr_epi8(v, carry, 15);
}

__attribute__((target("avx2")))
static uint8_t hmax_epu8_avx2(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i m = _mm_max_epu8(lo, hi);
    m = _mm_max_epu8(m, _mm_srli_si128(m, 8));
    m = _mm_max_epu8(m, _mm_srli_si128(m, 4));
    m = _mm_max_epu8(m, _mm_srli_si128(m, 2));
    m = _mm_max_epu8(m, _mm_srli_si128(m, 1));
    return (uint8_t)_mm_extract_epi8(m, 0);
}

#define MSV_AVX2_STEP(di, idx) do { \
    __m256i _ve = _mm256_loadu_si256(row + (idx)); \
    __m256i _cur = _mm256_adds_epu8(_mm256_subs_epu8(prev, vbias), _ve); \
    prev = (di); \
    (di) = _cur; \
    vbest = _mm256_max_epu8(vbest, _cur); \
} while (0)

#define MSV_AVX2_CASE1 \
    { __m256i d0 = _mm256_setzero_si256(); \
      for (int32_t t = 0; t < seq_len; ++t) { \
        uint8_t a = seq[t]; if (a > (uint8_t)k_alpha) a = (uint8_t)k_alpha; \
        const __m256i *row = (const __m256i *)(const void *)(striped_emit + (size_t)a * stride); \
        __m256i prev = slli_1byte_avx2(d0); \
        MSV_AVX2_STEP(d0, 0); \
      } return hmax_epu8_avx2(vbest); }

#define MSV_AVX2_DECL_N(N, LAST, BODY) \
    { __m256i d0=_mm256_setzero_si256(), d1=_mm256_setzero_si256(), d2=_mm256_setzero_si256(), \
              d3=_mm256_setzero_si256(), d4=_mm256_setzero_si256(), d5=_mm256_setzero_si256(), \
              d6=_mm256_setzero_si256(), d7=_mm256_setzero_si256(), d8=_mm256_setzero_si256(), \
              d9=_mm256_setzero_si256(); \
      (void)d0;(void)d1;(void)d2;(void)d3;(void)d4;(void)d5;(void)d6;(void)d7;(void)d8;(void)d9; \
      for (int32_t t = 0; t < seq_len; ++t) { \
        uint8_t a = seq[t]; if (a > (uint8_t)k_alpha) a = (uint8_t)k_alpha; \
        const __m256i *row = (const __m256i *)(const void *)(striped_emit + (size_t)a * stride); \
        __m256i prev = slli_1byte_avx2(LAST); \
        BODY \
      } return hmax_epu8_avx2(vbest); }

__attribute__((target("avx2")))
static uint8_t msv_striped_avx2(
    const uint8_t *seq,
    int32_t seq_len,
    const uint8_t *striped_emit,
    int32_t q_seg,
    int32_t k_alpha,
    uint8_t bias_b,
    uint8_t *work
) {
    if (q_seg <= 0 || seq_len <= 0) {
        return 0u;
    }
    const __m256i vbias = _mm256_set1_epi8((char)bias_b);
    const size_t stride = (size_t)q_seg * 32u;
    __m256i vbest = _mm256_setzero_si256();

    switch (q_seg) {
        case 1: MSV_AVX2_CASE1
        case 2: MSV_AVX2_DECL_N(2, d1, MSV_AVX2_STEP(d0,0); MSV_AVX2_STEP(d1,1);)
        case 3: MSV_AVX2_DECL_N(3, d2, MSV_AVX2_STEP(d0,0); MSV_AVX2_STEP(d1,1); MSV_AVX2_STEP(d2,2);)
        case 4: MSV_AVX2_DECL_N(4, d3, MSV_AVX2_STEP(d0,0); MSV_AVX2_STEP(d1,1); MSV_AVX2_STEP(d2,2); MSV_AVX2_STEP(d3,3);)
        case 5: MSV_AVX2_DECL_N(5, d4, MSV_AVX2_STEP(d0,0); MSV_AVX2_STEP(d1,1); MSV_AVX2_STEP(d2,2); MSV_AVX2_STEP(d3,3); MSV_AVX2_STEP(d4,4);)
        case 6: MSV_AVX2_DECL_N(6, d5, MSV_AVX2_STEP(d0,0); MSV_AVX2_STEP(d1,1); MSV_AVX2_STEP(d2,2); MSV_AVX2_STEP(d3,3); MSV_AVX2_STEP(d4,4); MSV_AVX2_STEP(d5,5);)
        case 7: MSV_AVX2_DECL_N(7, d6, MSV_AVX2_STEP(d0,0); MSV_AVX2_STEP(d1,1); MSV_AVX2_STEP(d2,2); MSV_AVX2_STEP(d3,3); MSV_AVX2_STEP(d4,4); MSV_AVX2_STEP(d5,5); MSV_AVX2_STEP(d6,6);)
        case 8: MSV_AVX2_DECL_N(8, d7, MSV_AVX2_STEP(d0,0); MSV_AVX2_STEP(d1,1); MSV_AVX2_STEP(d2,2); MSV_AVX2_STEP(d3,3); MSV_AVX2_STEP(d4,4); MSV_AVX2_STEP(d5,5); MSV_AVX2_STEP(d6,6); MSV_AVX2_STEP(d7,7);)
        case 9: MSV_AVX2_DECL_N(9, d8, MSV_AVX2_STEP(d0,0); MSV_AVX2_STEP(d1,1); MSV_AVX2_STEP(d2,2); MSV_AVX2_STEP(d3,3); MSV_AVX2_STEP(d4,4); MSV_AVX2_STEP(d5,5); MSV_AVX2_STEP(d6,6); MSV_AVX2_STEP(d7,7); MSV_AVX2_STEP(d8,8);)
        case 10: MSV_AVX2_DECL_N(10, d9, MSV_AVX2_STEP(d0,0); MSV_AVX2_STEP(d1,1); MSV_AVX2_STEP(d2,2); MSV_AVX2_STEP(d3,3); MSV_AVX2_STEP(d4,4); MSV_AVX2_STEP(d5,5); MSV_AVX2_STEP(d6,6); MSV_AVX2_STEP(d7,7); MSV_AVX2_STEP(d8,8); MSV_AVX2_STEP(d9,9);)
        default: break;
    }

    /* General striped path for arbitrarily long profiles */
    uint8_t *dp = work;
    for (int32_t q = 0; q < q_seg; ++q) {
        _mm256_storeu_si256((__m256i *)(void *)(dp + (size_t)q * 32u), _mm256_setzero_si256());
    }
    for (int32_t t = 0; t < seq_len; ++t) {
        uint8_t a = seq[t];
        if (a > (uint8_t)k_alpha) a = (uint8_t)k_alpha;
        const uint8_t *row = striped_emit + (size_t)a * stride;
        __m256i prev = slli_1byte_avx2(_mm256_loadu_si256((const __m256i *)(const void *)(dp + (size_t)(q_seg - 1) * 32u)));
        for (int32_t q = 0; q < q_seg; ++q) {
            __m256i ve = _mm256_loadu_si256((const __m256i *)(const void *)(row + (size_t)q * 32u));
            __m256i old = _mm256_loadu_si256((const __m256i *)(const void *)(dp + (size_t)q * 32u));
            __m256i cur = _mm256_adds_epu8(_mm256_subs_epu8(prev, vbias), ve);
            _mm256_storeu_si256((__m256i *)(void *)(dp + (size_t)q * 32u), cur);
            prev = old;
            vbest = _mm256_max_epu8(vbest, cur);
        }
    }
    return hmax_epu8_avx2(vbest);
}

/* ---- AVX-512 Farrar striped MSV uint8 (64 lanes, STRICT unaligned ZMM memory ops only) ---- */

__attribute__((target("avx512f,avx512bw")))
static inline __m512i slli_1byte_avx512(__m512i v) {
    __m512i carry = _mm512_maskz_shuffle_i64x2(0xFC, v, v, 0x90);
    return _mm512_alignr_epi8(v, carry, 15);
}

__attribute__((target("avx512f,avx512bw")))
static uint8_t hmax_epu8_avx512(__m512i v) {
    __m256i lo = _mm512_castsi512_si256(v);
    __m256i hi = _mm512_extracti64x4_epi64(v, 1);
    __m256i m256 = _mm256_max_epu8(lo, hi);
    __m128i m = _mm_max_epu8(_mm256_castsi256_si128(m256), _mm256_extracti128_si256(m256, 1));
    m = _mm_max_epu8(m, _mm_srli_si128(m, 8));
    m = _mm_max_epu8(m, _mm_srli_si128(m, 4));
    m = _mm_max_epu8(m, _mm_srli_si128(m, 2));
    m = _mm_max_epu8(m, _mm_srli_si128(m, 1));
    return (uint8_t)_mm_extract_epi8(m, 0);
}

#define MSV_AVX512_STEP(di, idx) do { \
    __m512i _ve = _mm512_loadu_si512((const void *)(row + (size_t)(idx) * 64u)); \
    __m512i _cur = _mm512_adds_epu8(_mm512_subs_epu8(prev, vbias), _ve); \
    prev = (di); \
    (di) = _cur; \
    vbest = _mm512_max_epu8(vbest, _cur); \
} while (0)

#define MSV_AVX512_CASE1 \
    { const __m512i vbias = _mm512_set1_epi8((char)bias_b); \
      __m512i vbest = _mm512_setzero_si512(); \
      __m512i d0 = _mm512_setzero_si512(); \
      for (int32_t t = 0; t < seq_len; ++t) { \
        uint8_t a = seq[t]; if (a > (uint8_t)k_alpha) a = (uint8_t)k_alpha; \
        const uint8_t *row = striped_emit + (size_t)a * stride; \
        __m512i prev = slli_1byte_avx512(d0); \
        MSV_AVX512_STEP(d0, 0); \
      } return hmax_epu8_avx512(vbest); }

#define MSV_AVX512_DECL_N(LAST, BODY) \
    { const __m512i vbias = _mm512_set1_epi8((char)bias_b); \
      __m512i vbest = _mm512_setzero_si512(); \
      __m512i d0=_mm512_setzero_si512(), d1=_mm512_setzero_si512(), d2=_mm512_setzero_si512(), \
              d3=_mm512_setzero_si512(), d4=_mm512_setzero_si512(), d5=_mm512_setzero_si512(), \
              d6=_mm512_setzero_si512(), d7=_mm512_setzero_si512(); \
      (void)d0;(void)d1;(void)d2;(void)d3;(void)d4;(void)d5;(void)d6;(void)d7; \
      for (int32_t t = 0; t < seq_len; ++t) { \
        uint8_t a = seq[t]; if (a > (uint8_t)k_alpha) a = (uint8_t)k_alpha; \
        const uint8_t *row = striped_emit + (size_t)a * stride; \
        __m512i prev = slli_1byte_avx512(LAST); \
        BODY \
      } return hmax_epu8_avx512(vbest); }

__attribute__((target("avx512f,avx512bw"), noinline))
static uint8_t msv_striped_avx512_general(
    const uint8_t *seq,
    int32_t seq_len,
    const uint8_t *striped_emit,
    int32_t q_seg,
    int32_t k_alpha,
    uint8_t bias_b,
    uint8_t *work
) {
    const size_t stride = (size_t)q_seg * 64u;
    uint8_t *dp = work;
    memset(dp, 0, stride);
    const __m512i vbias_g = _mm512_set1_epi8((char)bias_b);
    __m512i vbest_g = _mm512_setzero_si512();
    for (int32_t t = 0; t < seq_len; ++t) {
        uint8_t a = seq[t];
        if (a > (uint8_t)k_alpha) a = (uint8_t)k_alpha;
        const uint8_t *row = striped_emit + (size_t)a * stride;
        __m512i prev = slli_1byte_avx512(_mm512_loadu_si512((const void *)(dp + (size_t)(q_seg - 1) * 64u)));
        for (int32_t q = 0; q < q_seg; ++q) {
            __m512i ve = _mm512_loadu_si512((const void *)(row + (size_t)q * 64u));
            __m512i old = _mm512_loadu_si512((const void *)(dp + (size_t)q * 64u));
            __m512i cur = _mm512_adds_epu8(_mm512_subs_epu8(prev, vbias_g), ve);
            _mm512_storeu_si512((void *)(dp + (size_t)q * 64u), cur);
            prev = old;
            vbest_g = _mm512_max_epu8(vbest_g, cur);
        }
    }
    return hmax_epu8_avx512(vbest_g);
}

__attribute__((target("avx512f,avx512bw")))
static uint8_t msv_striped_avx512(
    const uint8_t *seq,
    int32_t seq_len,
    const uint8_t *striped_emit,
    int32_t q_seg,
    int32_t k_alpha,
    uint8_t bias_b,
    uint8_t *work
) {
    if (q_seg <= 0 || seq_len <= 0) {
        return 0u;
    }
    const size_t stride = (size_t)q_seg * 64u;

    /* Exact register-resident specializations up to M <= 512 (zero stack spills, zero aligned ZMM ops) */
    switch (q_seg) {
        case 1: MSV_AVX512_CASE1
        case 2: MSV_AVX512_DECL_N(d1, MSV_AVX512_STEP(d0,0); MSV_AVX512_STEP(d1,1);)
        case 3: MSV_AVX512_DECL_N(d2, MSV_AVX512_STEP(d0,0); MSV_AVX512_STEP(d1,1); MSV_AVX512_STEP(d2,2);)
        case 4: MSV_AVX512_DECL_N(d3, MSV_AVX512_STEP(d0,0); MSV_AVX512_STEP(d1,1); MSV_AVX512_STEP(d2,2); MSV_AVX512_STEP(d3,3);)
        case 5: MSV_AVX512_DECL_N(d4, MSV_AVX512_STEP(d0,0); MSV_AVX512_STEP(d1,1); MSV_AVX512_STEP(d2,2); MSV_AVX512_STEP(d3,3); MSV_AVX512_STEP(d4,4);)
        case 6: MSV_AVX512_DECL_N(d5, MSV_AVX512_STEP(d0,0); MSV_AVX512_STEP(d1,1); MSV_AVX512_STEP(d2,2); MSV_AVX512_STEP(d3,3); MSV_AVX512_STEP(d4,4); MSV_AVX512_STEP(d5,5);)
        case 7: MSV_AVX512_DECL_N(d6, MSV_AVX512_STEP(d0,0); MSV_AVX512_STEP(d1,1); MSV_AVX512_STEP(d2,2); MSV_AVX512_STEP(d3,3); MSV_AVX512_STEP(d4,4); MSV_AVX512_STEP(d5,5); MSV_AVX512_STEP(d6,6);)
        case 8: MSV_AVX512_DECL_N(d7, MSV_AVX512_STEP(d0,0); MSV_AVX512_STEP(d1,1); MSV_AVX512_STEP(d2,2); MSV_AVX512_STEP(d3,3); MSV_AVX512_STEP(d4,4); MSV_AVX512_STEP(d5,5); MSV_AVX512_STEP(d6,6); MSV_AVX512_STEP(d7,7);)
        default: return msv_striped_avx512_general(seq, seq_len, striped_emit, q_seg, k_alpha, bias_b, work);
    }
}
#endif

uint8_t phmmer_msv_striped_u8(
    const uint8_t *seq,
    int32_t seq_len,
    const uint8_t *striped_emit,
    int32_t q_seg,
    int32_t k_alpha,
    uint8_t bias_b,
    uint8_t *work,
    int32_t simd_level
) {
    int level = phmmer_resolve_simd(simd_level);
#if defined(__x86_64__) || defined(_M_X64)
    if (level == PHMMER_SIMD_AVX512) {
        return msv_striped_avx512(seq, seq_len, striped_emit, q_seg, k_alpha, bias_b, work);
    }
    if (level == PHMMER_SIMD_AVX2) {
        return msv_striped_avx2(seq, seq_len, striped_emit, q_seg, k_alpha, bias_b, work);
    }
#endif
    return msv_u8_scalar(seq, seq_len, striped_emit, q_seg, k_alpha, bias_b, work);
}

void phmmer_msv_striped_batch_u8(
    const uint8_t *seqs_flat,
    const uint64_t *offsets,
    int32_t start_idx,
    int32_t end_idx,
    const uint8_t *striped_emit,
    int32_t q_seg,
    int32_t k_alpha,
    uint8_t bias_b,
    uint8_t *out_scores,
    uint8_t *work,
    int32_t simd_level
) {
    int level = phmmer_resolve_simd(simd_level);
    for (int32_t idx = start_idx; idx < end_idx; ++idx) {
        uint64_t s = offsets[idx];
        uint64_t e = offsets[idx + 1];
        int32_t slen = (int32_t)(e - s);
        const uint8_t *seq = seqs_flat + s;
#if defined(__x86_64__) || defined(_M_X64)
        if (level == PHMMER_SIMD_AVX512) {
            out_scores[idx - start_idx] = msv_striped_avx512(seq, slen, striped_emit, q_seg, k_alpha, bias_b, work);
            continue;
        }
        if (level == PHMMER_SIMD_AVX2) {
            out_scores[idx - start_idx] = msv_striped_avx2(seq, slen, striped_emit, q_seg, k_alpha, bias_b, work);
            continue;
        }
#endif
        out_scores[idx - start_idx] = msv_u8_scalar(seq, slen, striped_emit, q_seg, k_alpha, bias_b, work);
    }
}

uint8_t phmmer_msv_u8(
    const uint8_t *seq,
    int32_t seq_len,
    const uint8_t *emit_u8,
    int32_t m_len,
    int32_t k_alpha,
    uint8_t bias_b,
    uint8_t tbm_b,
    uint8_t tec_b,
    uint8_t *work,
    int32_t simd_level
) {
    (void)tbm_b;
    (void)tec_b;
    (void)simd_level;
    return msv_u8_scalar(seq, seq_len, emit_u8, m_len, k_alpha, bias_b, work);
}

/* ---- Exact fixed-point int32 local Viterbi (Smith-Waterman-Gotoh) ---- */

static inline int32_t max2_i32(int32_t a, int32_t b) { return a > b ? a : b; }
static inline int32_t max3_i32(int32_t a, int32_t b, int32_t c) { return max2_i32(max2_i32(a, b), c); }

static int32_t viterbi_i32_scalar(
    const uint8_t *seq,
    int32_t seq_len,
    const int32_t *emit_i32,
    int32_t m_len,
    int32_t k_alpha,
    int32_t gap_open,
    int32_t gap_ext,
    int32_t *work_i32,
    int32_t *out_end_m,
    int32_t *out_end_t
) {
    if (m_len <= 0 || seq_len <= 0) {
        if (out_end_m) *out_end_m = 0;
        if (out_end_t) *out_end_t = 0;
        return 0;
    }
    const int32_t NEG_INF = -1000000000;
    int32_t *m_prev = work_i32;
    int32_t *m_curr = work_i32 + (size_t)(m_len + 1);
    int32_t *i_prev = work_i32 + 2u * (size_t)(m_len + 1);
    int32_t *i_curr = work_i32 + 3u * (size_t)(m_len + 1);

    for (int32_t j = 0; j <= m_len; ++j) {
        m_prev[j] = 0;
        i_prev[j] = NEG_INF;
    }

    int32_t best = 0;
    int32_t best_m = 0;
    int32_t best_t = 0;
    int32_t go_ext = gap_open + gap_ext;

    for (int32_t t = 0; t < seq_len; ++t) {
        uint8_t a = seq[t];
        if (a > (uint8_t)k_alpha) {
            a = (uint8_t)k_alpha;
        }
        const int32_t *row = emit_i32 + (size_t)a * (size_t)m_len;
        m_curr[0] = 0;
        i_curr[0] = NEG_INF;
        int32_t d_val = NEG_INF;

        for (int32_t j = 1; j <= m_len; ++j) {
            int32_t e_open = m_prev[j] - go_ext;
            int32_t e_ext  = i_prev[j] - gap_ext;
            int32_t i_val  = max2_i32(e_open, e_ext);
            i_curr[j] = i_val;

            int32_t d_open = m_curr[j - 1] - go_ext;
            int32_t d_ext  = d_val - gap_ext;
            d_val = max2_i32(d_open, d_ext);

            int32_t diag = max3_i32(m_prev[j - 1], i_prev[j - 1], 0);
            int32_t sc = max3_i32(diag + row[j - 1], i_val, d_val);
            if (sc < 0) sc = 0;
            m_curr[j] = sc;

            if (sc > best) {
                best = sc;
                best_m = j;
                best_t = t + 1;
            }
        }
        int32_t *tp = m_prev; m_prev = m_curr; m_curr = tp;
        tp = i_prev; i_prev = i_curr; i_curr = tp;
    }

    if (out_end_m) *out_end_m = best_m;
    if (out_end_t) *out_end_t = best_t;
    return best;
}

#if defined(__x86_64__) || defined(_M_X64)
__attribute__((target("avx2")))
static int32_t viterbi_i32_avx2(
    const uint8_t *seq,
    int32_t seq_len,
    const int32_t *emit_i32,
    int32_t m_len,
    int32_t k_alpha,
    int32_t gap_open,
    int32_t gap_ext,
    int32_t *work_i32,
    int32_t *out_end_m,
    int32_t *out_end_t
) {
    if (m_len <= 0 || seq_len <= 0) {
        if (out_end_m) *out_end_m = 0;
        if (out_end_t) *out_end_t = 0;
        return 0;
    }
    const int32_t NEG_INF = -1000000000;
    int32_t *m_prev = work_i32;
    int32_t *m_curr = work_i32 + (size_t)(m_len + 1);
    int32_t *i_prev = work_i32 + 2u * (size_t)(m_len + 1);
    int32_t *i_curr = work_i32 + 3u * (size_t)(m_len + 1);

    for (int32_t j = 0; j <= m_len; ++j) {
        m_prev[j] = 0;
        i_prev[j] = NEG_INF;
    }

    int32_t best = 0;
    int32_t best_m = 0;
    int32_t best_t = 0;
    int32_t go_ext = gap_open + gap_ext;

    const __m256i vzero = _mm256_setzero_si256();
    const __m256i vgoe  = _mm256_set1_epi32(go_ext);
    const __m256i vge   = _mm256_set1_epi32(gap_ext);

    for (int32_t t = 0; t < seq_len; ++t) {
        uint8_t a = seq[t];
        if (a > (uint8_t)k_alpha) {
            a = (uint8_t)k_alpha;
        }
        const int32_t *row = emit_i32 + (size_t)a * (size_t)m_len;
        m_curr[0] = 0;
        i_curr[0] = NEG_INF;

        int32_t j = 1;
        for (; j + 8 <= m_len + 1; j += 8) {
            __m256i mp  = _mm256_loadu_si256((const __m256i *)(const void *)(m_prev + j));
            __m256i ip  = _mm256_loadu_si256((const __m256i *)(const void *)(i_prev + j));
            __m256i mp1 = _mm256_loadu_si256((const __m256i *)(const void *)(m_prev + j - 1));
            __m256i ip1 = _mm256_loadu_si256((const __m256i *)(const void *)(i_prev + j - 1));
            __m256i em  = _mm256_loadu_si256((const __m256i *)(const void *)(row + j - 1));

            __m256i iv = _mm256_max_epi32(_mm256_sub_epi32(mp, vgoe), _mm256_sub_epi32(ip, vge));
            _mm256_storeu_si256((__m256i *)(void *)(i_curr + j), iv);

            __m256i diag = _mm256_max_epi32(_mm256_max_epi32(mp1, ip1), vzero);
            __m256i sc = _mm256_max_epi32(_mm256_add_epi32(diag, em), iv);
            sc = _mm256_max_epi32(sc, vzero);
            _mm256_storeu_si256((__m256i *)(void *)(m_curr + j), sc);
        }
        for (; j <= m_len; ++j) {
            int32_t iv = max2_i32(m_prev[j] - go_ext, i_prev[j] - gap_ext);
            i_curr[j] = iv;
            int32_t diag = max3_i32(m_prev[j - 1], i_prev[j - 1], 0);
            int32_t sc = max3_i32(diag + row[j - 1], iv, 0);
            m_curr[j] = sc;
        }

        int32_t d_val = NEG_INF;
        for (int32_t k = 1; k <= m_len; ++k) {
            int32_t d_cand = max2_i32(m_curr[k - 1] - go_ext, d_val - gap_ext);
            d_val = d_cand;
            int32_t sc = m_curr[k];
            if (d_val > sc) {
                sc = d_val;
                m_curr[k] = sc;
            }
            if (sc > best) {
                best = sc;
                best_m = k;
                best_t = t + 1;
            }
        }

        int32_t *tp = m_prev; m_prev = m_curr; m_curr = tp;
        tp = i_prev; i_prev = i_curr; i_curr = tp;
    }

    if (out_end_m) *out_end_m = best_m;
    if (out_end_t) *out_end_t = best_t;
    return best;
}

__attribute__((target("avx512f,avx512bw")))
static int32_t viterbi_i32_avx512(
    const uint8_t *seq,
    int32_t seq_len,
    const int32_t *emit_i32,
    int32_t m_len,
    int32_t k_alpha,
    int32_t gap_open,
    int32_t gap_ext,
    int32_t *work_i32,
    int32_t *out_end_m,
    int32_t *out_end_t
) {
    if (m_len <= 0 || seq_len <= 0) {
        if (out_end_m) *out_end_m = 0;
        if (out_end_t) *out_end_t = 0;
        return 0;
    }
    const int32_t NEG_INF = -1000000000;
    int32_t *m_prev = work_i32;
    int32_t *m_curr = work_i32 + (size_t)(m_len + 1);
    int32_t *i_prev = work_i32 + 2u * (size_t)(m_len + 1);
    int32_t *i_curr = work_i32 + 3u * (size_t)(m_len + 1);

    for (int32_t j = 0; j <= m_len; ++j) {
        m_prev[j] = 0;
        i_prev[j] = NEG_INF;
    }

    int32_t best = 0;
    int32_t best_m = 0;
    int32_t best_t = 0;
    int32_t go_ext = gap_open + gap_ext;

    const __m512i vzero = _mm512_setzero_si512();
    const __m512i vgoe  = _mm512_set1_epi32(go_ext);
    const __m512i vge   = _mm512_set1_epi32(gap_ext);

    for (int32_t t = 0; t < seq_len; ++t) {
        uint8_t a = seq[t];
        if (a > (uint8_t)k_alpha) {
            a = (uint8_t)k_alpha;
        }
        const int32_t *row = emit_i32 + (size_t)a * (size_t)m_len;
        m_curr[0] = 0;
        i_curr[0] = NEG_INF;

        int32_t j = 1;
        for (; j + 16 <= m_len + 1; j += 16) {
            __m512i mp  = _mm512_loadu_si512((const void *)(m_prev + j));
            __m512i ip  = _mm512_loadu_si512((const void *)(i_prev + j));
            __m512i mp1 = _mm512_loadu_si512((const void *)(m_prev + j - 1));
            __m512i ip1 = _mm512_loadu_si512((const void *)(i_prev + j - 1));
            __m512i em  = _mm512_loadu_si512((const void *)(row + j - 1));

            __m512i iv = _mm512_max_epi32(_mm512_sub_epi32(mp, vgoe), _mm512_sub_epi32(ip, vge));
            _mm512_storeu_si512((void *)(i_curr + j), iv);

            __m512i diag = _mm512_max_epi32(_mm512_max_epi32(mp1, ip1), vzero);
            __m512i sc = _mm512_max_epi32(_mm512_add_epi32(diag, em), iv);
            sc = _mm512_max_epi32(sc, vzero);
            _mm512_storeu_si512((void *)(m_curr + j), sc);
        }
        for (; j <= m_len; ++j) {
            int32_t iv = max2_i32(m_prev[j] - go_ext, i_prev[j] - gap_ext);
            i_curr[j] = iv;
            int32_t diag = max3_i32(m_prev[j - 1], i_prev[j - 1], 0);
            int32_t sc = max3_i32(diag + row[j - 1], iv, 0);
            m_curr[j] = sc;
        }

        int32_t d_val = NEG_INF;
        for (int32_t k = 1; k <= m_len; ++k) {
            int32_t d_cand = max2_i32(m_curr[k - 1] - go_ext, d_val - gap_ext);
            d_val = d_cand;
            int32_t sc = m_curr[k];
            if (d_val > sc) {
                sc = d_val;
                m_curr[k] = sc;
            }
            if (sc > best) {
                best = sc;
                best_m = k;
                best_t = t + 1;
            }
        }

        int32_t *tp = m_prev; m_prev = m_curr; m_curr = tp;
        tp = i_prev; i_prev = i_curr; i_curr = tp;
    }

    if (out_end_m) *out_end_m = best_m;
    if (out_end_t) *out_end_t = best_t;
    return best;
}
#endif

int32_t phmmer_viterbi_i32(
    const uint8_t *seq,
    int32_t seq_len,
    const int32_t *emit_i32,
    int32_t m_len,
    int32_t k_alpha,
    int32_t gap_open,
    int32_t gap_ext,
    int32_t *work_i32,
    int32_t *out_end_m,
    int32_t *out_end_t,
    int32_t simd_level
) {
    int level = phmmer_resolve_simd(simd_level);
#if defined(__x86_64__) || defined(_M_X64)
    if (level == PHMMER_SIMD_AVX512) {
        return viterbi_i32_avx512(seq, seq_len, emit_i32, m_len, k_alpha, gap_open, gap_ext, work_i32, out_end_m, out_end_t);
    }
    if (level == PHMMER_SIMD_AVX2) {
        return viterbi_i32_avx2(seq, seq_len, emit_i32, m_len, k_alpha, gap_open, gap_ext, work_i32, out_end_m, out_end_t);
    }
#endif
    return viterbi_i32_scalar(seq, seq_len, emit_i32, m_len, k_alpha, gap_open, gap_ext, work_i32, out_end_m, out_end_t);
}
