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
    static _Atomic int cached = -1;
    int level = __atomic_load_n(&cached, __ATOMIC_ACQUIRE);
    if (level >= 0) {
        return level;
    }
    int detected = PHMMER_SIMD_SCALAR;
    uint32_t r[4] = {0, 0, 0, 0};
    cpuid_ex(0, 0, r);
    if (r[0] >= 7) {
        cpuid_ex(1, 0, r);
        int osxsave = (int)((r[2] >> 27) & 1u);
        int avx     = (int)((r[2] >> 28) & 1u);
        int fma     = (int)((r[2] >> 12) & 1u);
        if (osxsave && avx) {
            uint64_t xcr0 = read_xcr0();
            int ymm_ok = ((xcr0 & 0x6u) == 0x6u);
            int zmm_ok = ((xcr0 & 0xE6u) == 0xE6u);

            cpuid_ex(7, 0, r);
            int avx2     = (int)((r[1] >> 5) & 1u);
            int avx512f  = (int)((r[1] >> 16) & 1u);
            int avx512bw = (int)((r[1] >> 30) & 1u);

            if (zmm_ok && avx512f && avx512bw) {
                detected = PHMMER_SIMD_AVX512;
            } else if (ymm_ok && avx2 && fma) {
                detected = PHMMER_SIMD_AVX2;
            }
        }
    }
    __atomic_store_n(&cached, detected, __ATOMIC_RELEASE);
    return detected;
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
    size_t seq_len,
    const uint8_t *emit_u8,
    int32_t m_len,
    int32_t k_alpha,
    uint8_t bias_b,
    uint8_t *work
) {
    if (m_len <= 0 || seq_len == 0) {
        return 0u;
    }
    uint8_t *dp = work;
    memset(dp, 0, (size_t)m_len);

    uint8_t best = 0u;
    for (size_t t = 0; t < seq_len; ++t) {
        uint8_t a = seq[t];
        if (a > (uint8_t)k_alpha) {
            a = (uint8_t)k_alpha;
        }
        const uint8_t *row = emit_u8 + (size_t)a * (size_t)m_len;
        uint8_t prev = 0u;
        uint8_t row_best = best;
        for (int32_t i = 0; i < m_len; ++i) {
            uint8_t old = dp[i];
            uint8_t sv = sat_add_u8(sat_sub_u8(prev, bias_b), row[i]);
            dp[i] = sv;
            prev = old;
            if (sv > row_best) {
                row_best = sv;
            }
        }
        best = row_best;
        if (best == 255u) {
            return 255u;
        }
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

#define MSV_AVX2_STEP2(di, idx, vb) do { \
    __m256i _ve = _mm256_loadu_si256(row + (idx)); \
    __m256i _cur = _mm256_adds_epu8(_mm256_subs_epu8(prev, vbias), _ve); \
    prev = (di); \
    (di) = _cur; \
    (vb) = _mm256_max_epu8((vb), _cur); \
} while (0)

#define MSV_AVX2_CASE1 \
    { __m256i d0 = _mm256_setzero_si256(); \
      for (size_t t = 0; t < seq_len; ++t) { \
        uint8_t a = seq[t]; if (a > (uint8_t)k_alpha) a = (uint8_t)k_alpha; \
        const __m256i *row = (const __m256i *)(const void *)(striped_emit + (size_t)a * stride); \
        __m256i prev = slli_1byte_avx2(d0); \
        MSV_AVX2_STEP2(d0, 0, vbest); \
        if ((t & 31u) == 31u && _mm256_movemask_epi8(_mm256_cmpeq_epi8(vbest, _mm256_set1_epi8((char)255)))) return 255u; \
      } return hmax_epu8_avx2(vbest); }

#define MSV_AVX2_DECL_N(N, LAST, BODY) \
    { __m256i vbest1 = _mm256_setzero_si256(); \
      __m256i d0=_mm256_setzero_si256(), d1=_mm256_setzero_si256(), d2=_mm256_setzero_si256(), \
              d3=_mm256_setzero_si256(), d4=_mm256_setzero_si256(), d5=_mm256_setzero_si256(), \
              d6=_mm256_setzero_si256(), d7=_mm256_setzero_si256(), d8=_mm256_setzero_si256(), \
              d9=_mm256_setzero_si256(), d10=_mm256_setzero_si256(), d11=_mm256_setzero_si256(); \
      (void)d0;(void)d1;(void)d2;(void)d3;(void)d4;(void)d5;(void)d6;(void)d7;(void)d8;(void)d9;(void)d10;(void)d11; \
      for (size_t t = 0; t < seq_len; ++t) { \
        uint8_t a = seq[t]; if (a > (uint8_t)k_alpha) a = (uint8_t)k_alpha; \
        const __m256i *row = (const __m256i *)(const void *)(striped_emit + (size_t)a * stride); \
        __m256i prev = slli_1byte_avx2(LAST); \
        BODY \
        if ((t & 31u) == 31u && _mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_max_epu8(vbest, vbest1), _mm256_set1_epi8((char)255)))) return 255u; \
      } return hmax_epu8_avx2(_mm256_max_epu8(vbest, vbest1)); }

__attribute__((target("avx2")))
static uint8_t msv_striped_avx2(
    const uint8_t *seq,
    size_t seq_len,
    const uint8_t *striped_emit,
    int32_t q_seg,
    int32_t k_alpha,
    uint8_t bias_b,
    uint8_t *work
) {
    if (q_seg <= 0 || seq_len == 0) {
        return 0u;
    }
    const __m256i vbias = _mm256_set1_epi8((char)bias_b);
    const size_t stride = (size_t)q_seg * 32u;
    __m256i vbest = _mm256_setzero_si256();

    switch (q_seg) {
        case 1: MSV_AVX2_CASE1
        case 2: MSV_AVX2_DECL_N(2, d1, MSV_AVX2_STEP2(d0,0,vbest); MSV_AVX2_STEP2(d1,1,vbest1);)
        case 3: MSV_AVX2_DECL_N(3, d2, MSV_AVX2_STEP2(d0,0,vbest); MSV_AVX2_STEP2(d1,1,vbest1); MSV_AVX2_STEP2(d2,2,vbest);)
        case 4: MSV_AVX2_DECL_N(4, d3, MSV_AVX2_STEP2(d0,0,vbest); MSV_AVX2_STEP2(d1,1,vbest1); MSV_AVX2_STEP2(d2,2,vbest); MSV_AVX2_STEP2(d3,3,vbest1);)
        case 5: MSV_AVX2_DECL_N(5, d4, MSV_AVX2_STEP2(d0,0,vbest); MSV_AVX2_STEP2(d1,1,vbest1); MSV_AVX2_STEP2(d2,2,vbest); MSV_AVX2_STEP2(d3,3,vbest1); MSV_AVX2_STEP2(d4,4,vbest);)
        case 6: MSV_AVX2_DECL_N(6, d5, MSV_AVX2_STEP2(d0,0,vbest); MSV_AVX2_STEP2(d1,1,vbest1); MSV_AVX2_STEP2(d2,2,vbest); MSV_AVX2_STEP2(d3,3,vbest1); MSV_AVX2_STEP2(d4,4,vbest); MSV_AVX2_STEP2(d5,5,vbest1);)
        case 7: MSV_AVX2_DECL_N(7, d6, MSV_AVX2_STEP2(d0,0,vbest); MSV_AVX2_STEP2(d1,1,vbest1); MSV_AVX2_STEP2(d2,2,vbest); MSV_AVX2_STEP2(d3,3,vbest1); MSV_AVX2_STEP2(d4,4,vbest); MSV_AVX2_STEP2(d5,5,vbest1); MSV_AVX2_STEP2(d6,6,vbest);)
        case 8: MSV_AVX2_DECL_N(8, d7, MSV_AVX2_STEP2(d0,0,vbest); MSV_AVX2_STEP2(d1,1,vbest1); MSV_AVX2_STEP2(d2,2,vbest); MSV_AVX2_STEP2(d3,3,vbest1); MSV_AVX2_STEP2(d4,4,vbest); MSV_AVX2_STEP2(d5,5,vbest1); MSV_AVX2_STEP2(d6,6,vbest); MSV_AVX2_STEP2(d7,7,vbest1);)
        case 9: MSV_AVX2_DECL_N(9, d8, MSV_AVX2_STEP2(d0,0,vbest); MSV_AVX2_STEP2(d1,1,vbest1); MSV_AVX2_STEP2(d2,2,vbest); MSV_AVX2_STEP2(d3,3,vbest1); MSV_AVX2_STEP2(d4,4,vbest); MSV_AVX2_STEP2(d5,5,vbest1); MSV_AVX2_STEP2(d6,6,vbest); MSV_AVX2_STEP2(d7,7,vbest1); MSV_AVX2_STEP2(d8,8,vbest);)
        case 10: MSV_AVX2_DECL_N(10, d9, MSV_AVX2_STEP2(d0,0,vbest); MSV_AVX2_STEP2(d1,1,vbest1); MSV_AVX2_STEP2(d2,2,vbest); MSV_AVX2_STEP2(d3,3,vbest1); MSV_AVX2_STEP2(d4,4,vbest); MSV_AVX2_STEP2(d5,5,vbest1); MSV_AVX2_STEP2(d6,6,vbest); MSV_AVX2_STEP2(d7,7,vbest1); MSV_AVX2_STEP2(d8,8,vbest); MSV_AVX2_STEP2(d9,9,vbest1);)
        case 11: MSV_AVX2_DECL_N(11, d10, MSV_AVX2_STEP2(d0,0,vbest); MSV_AVX2_STEP2(d1,1,vbest1); MSV_AVX2_STEP2(d2,2,vbest); MSV_AVX2_STEP2(d3,3,vbest1); MSV_AVX2_STEP2(d4,4,vbest); MSV_AVX2_STEP2(d5,5,vbest1); MSV_AVX2_STEP2(d6,6,vbest); MSV_AVX2_STEP2(d7,7,vbest1); MSV_AVX2_STEP2(d8,8,vbest); MSV_AVX2_STEP2(d9,9,vbest1); MSV_AVX2_STEP2(d10,10,vbest);)
        case 12: MSV_AVX2_DECL_N(12, d11, MSV_AVX2_STEP2(d0,0,vbest); MSV_AVX2_STEP2(d1,1,vbest1); MSV_AVX2_STEP2(d2,2,vbest); MSV_AVX2_STEP2(d3,3,vbest1); MSV_AVX2_STEP2(d4,4,vbest); MSV_AVX2_STEP2(d5,5,vbest1); MSV_AVX2_STEP2(d6,6,vbest); MSV_AVX2_STEP2(d7,7,vbest1); MSV_AVX2_STEP2(d8,8,vbest); MSV_AVX2_STEP2(d9,9,vbest1); MSV_AVX2_STEP2(d10,10,vbest); MSV_AVX2_STEP2(d11,11,vbest1);)
        default: break;
    }

    /* General striped path (4x unrolled over q + periodic early-255 exit) */
    const __m256i v255 = _mm256_set1_epi8((char)255);
    uint8_t *dp = work;
    memset(dp, 0, stride);
    for (size_t t = 0; t < seq_len; ++t) {
        uint8_t a = seq[t];
        if (a > (uint8_t)k_alpha) a = (uint8_t)k_alpha;
        const uint8_t *row = striped_emit + (size_t)a * stride;
        __m256i prev = slli_1byte_avx2(_mm256_loadu_si256((const __m256i *)(const void *)(dp + (size_t)(q_seg - 1) * 32u)));
        int32_t q = 0;
        for (; q + 4 <= q_seg; q += 4) {
            size_t off = (size_t)q * 32u;
            __m256i o0 = _mm256_loadu_si256((const __m256i *)(const void *)(dp + off));
            __m256i o1 = _mm256_loadu_si256((const __m256i *)(const void *)(dp + off + 32u));
            __m256i o2 = _mm256_loadu_si256((const __m256i *)(const void *)(dp + off + 64u));
            __m256i o3 = _mm256_loadu_si256((const __m256i *)(const void *)(dp + off + 96u));
            __m256i e0 = _mm256_loadu_si256((const __m256i *)(const void *)(row + off));
            __m256i e1 = _mm256_loadu_si256((const __m256i *)(const void *)(row + off + 32u));
            __m256i e2 = _mm256_loadu_si256((const __m256i *)(const void *)(row + off + 64u));
            __m256i e3 = _mm256_loadu_si256((const __m256i *)(const void *)(row + off + 96u));
            __m256i c0 = _mm256_adds_epu8(_mm256_subs_epu8(prev, vbias), e0);
            __m256i c1 = _mm256_adds_epu8(_mm256_subs_epu8(o0,   vbias), e1);
            __m256i c2 = _mm256_adds_epu8(_mm256_subs_epu8(o1,   vbias), e2);
            __m256i c3 = _mm256_adds_epu8(_mm256_subs_epu8(o2,   vbias), e3);
            _mm256_storeu_si256((__m256i *)(void *)(dp + off),       c0);
            _mm256_storeu_si256((__m256i *)(void *)(dp + off + 32u), c1);
            _mm256_storeu_si256((__m256i *)(void *)(dp + off + 64u), c2);
            _mm256_storeu_si256((__m256i *)(void *)(dp + off + 96u), c3);
            prev = o3;
            __m256i m01 = _mm256_max_epu8(c0, c1);
            __m256i m23 = _mm256_max_epu8(c2, c3);
            vbest = _mm256_max_epu8(vbest, _mm256_max_epu8(m01, m23));
        }
        for (; q < q_seg; ++q) {
            __m256i ve = _mm256_loadu_si256((const __m256i *)(const void *)(row + (size_t)q * 32u));
            __m256i old = _mm256_loadu_si256((const __m256i *)(const void *)(dp + (size_t)q * 32u));
            __m256i cur = _mm256_adds_epu8(_mm256_subs_epu8(prev, vbias), ve);
            _mm256_storeu_si256((__m256i *)(void *)(dp + (size_t)q * 32u), cur);
            prev = old;
            vbest = _mm256_max_epu8(vbest, cur);
        }
        if ((t & 31) == 31 && _mm256_movemask_epi8(_mm256_cmpeq_epi8(vbest, v255))) {
            return 255u;
        }
    }
    return hmax_epu8_avx2(vbest);
}

/* 2-target interleaved AVX2 MSV for q_seg <= 4 (hides slli_1byte dependency latency) */
__attribute__((target("avx2")))
static void msv_striped_avx2_x2(
    const uint8_t *seq0, size_t len0,
    const uint8_t *seq1, size_t len1,
    const uint8_t *striped_emit,
    int32_t q_seg,
    int32_t k_alpha,
    uint8_t bias_b,
    uint8_t *out0,
    uint8_t *out1
) {
    const __m256i vbias = _mm256_set1_epi8((char)bias_b);
    const size_t stride = (size_t)q_seg * 32u;
    size_t n_min = len0 < len1 ? len0 : len1;
    __m256i a0=_mm256_setzero_si256(), a1=_mm256_setzero_si256(), a2=_mm256_setzero_si256(), a3=_mm256_setzero_si256();
    __m256i b0=_mm256_setzero_si256(), b1=_mm256_setzero_si256(), b2=_mm256_setzero_si256(), b3=_mm256_setzero_si256();
    __m256i va = _mm256_setzero_si256(), vb = _mm256_setzero_si256();

    if (q_seg == 1) {
        for (size_t t = 0; t < n_min; ++t) {
            uint8_t c0 = seq0[t]; if (c0 > (uint8_t)k_alpha) c0 = (uint8_t)k_alpha;
            uint8_t c1 = seq1[t]; if (c1 > (uint8_t)k_alpha) c1 = (uint8_t)k_alpha;
            const __m256i *r0 = (const __m256i *)(const void *)(striped_emit + (size_t)c0 * stride);
            const __m256i *r1 = (const __m256i *)(const void *)(striped_emit + (size_t)c1 * stride);
            a0 = _mm256_adds_epu8(_mm256_subs_epu8(slli_1byte_avx2(a0), vbias), _mm256_loadu_si256(r0));
            b0 = _mm256_adds_epu8(_mm256_subs_epu8(slli_1byte_avx2(b0), vbias), _mm256_loadu_si256(r1));
            va = _mm256_max_epu8(va, a0);
            vb = _mm256_max_epu8(vb, b0);
        }
        for (size_t t = n_min; t < len0; ++t) {
            uint8_t c0 = seq0[t]; if (c0 > (uint8_t)k_alpha) c0 = (uint8_t)k_alpha;
            const __m256i *r0 = (const __m256i *)(const void *)(striped_emit + (size_t)c0 * stride);
            a0 = _mm256_adds_epu8(_mm256_subs_epu8(slli_1byte_avx2(a0), vbias), _mm256_loadu_si256(r0));
            va = _mm256_max_epu8(va, a0);
        }
        for (size_t t = n_min; t < len1; ++t) {
            uint8_t c1 = seq1[t]; if (c1 > (uint8_t)k_alpha) c1 = (uint8_t)k_alpha;
            const __m256i *r1 = (const __m256i *)(const void *)(striped_emit + (size_t)c1 * stride);
            b0 = _mm256_adds_epu8(_mm256_subs_epu8(slli_1byte_avx2(b0), vbias), _mm256_loadu_si256(r1));
            vb = _mm256_max_epu8(vb, b0);
        }
    } else if (q_seg == 2) {
        for (size_t t = 0; t < n_min; ++t) {
            uint8_t c0 = seq0[t]; if (c0 > (uint8_t)k_alpha) c0 = (uint8_t)k_alpha;
            uint8_t c1 = seq1[t]; if (c1 > (uint8_t)k_alpha) c1 = (uint8_t)k_alpha;
            const __m256i *r0 = (const __m256i *)(const void *)(striped_emit + (size_t)c0 * stride);
            const __m256i *r1 = (const __m256i *)(const void *)(striped_emit + (size_t)c1 * stride);
            __m256i pa = slli_1byte_avx2(a1), pb = slli_1byte_avx2(b1);
            __m256i na0 = _mm256_adds_epu8(_mm256_subs_epu8(pa, vbias), _mm256_loadu_si256(r0));
            __m256i nb0 = _mm256_adds_epu8(_mm256_subs_epu8(pb, vbias), _mm256_loadu_si256(r1));
            a1 = _mm256_adds_epu8(_mm256_subs_epu8(a0, vbias), _mm256_loadu_si256(r0 + 1));
            b1 = _mm256_adds_epu8(_mm256_subs_epu8(b0, vbias), _mm256_loadu_si256(r1 + 1));
            a0 = na0; b0 = nb0;
            va = _mm256_max_epu8(va, _mm256_max_epu8(a0, a1));
            vb = _mm256_max_epu8(vb, _mm256_max_epu8(b0, b1));
        }
        for (size_t t = n_min; t < len0; ++t) {
            uint8_t c0 = seq0[t]; if (c0 > (uint8_t)k_alpha) c0 = (uint8_t)k_alpha;
            const __m256i *r0 = (const __m256i *)(const void *)(striped_emit + (size_t)c0 * stride);
            __m256i na0 = _mm256_adds_epu8(_mm256_subs_epu8(slli_1byte_avx2(a1), vbias), _mm256_loadu_si256(r0));
            a1 = _mm256_adds_epu8(_mm256_subs_epu8(a0, vbias), _mm256_loadu_si256(r0 + 1));
            a0 = na0;
            va = _mm256_max_epu8(va, _mm256_max_epu8(a0, a1));
        }
        for (size_t t = n_min; t < len1; ++t) {
            uint8_t c1 = seq1[t]; if (c1 > (uint8_t)k_alpha) c1 = (uint8_t)k_alpha;
            const __m256i *r1 = (const __m256i *)(const void *)(striped_emit + (size_t)c1 * stride);
            __m256i nb0 = _mm256_adds_epu8(_mm256_subs_epu8(slli_1byte_avx2(b1), vbias), _mm256_loadu_si256(r1));
            b1 = _mm256_adds_epu8(_mm256_subs_epu8(b0, vbias), _mm256_loadu_si256(r1 + 1));
            b0 = nb0;
            vb = _mm256_max_epu8(vb, _mm256_max_epu8(b0, b1));
        }
    } else if (q_seg == 3) {
        for (size_t t = 0; t < n_min; ++t) {
            uint8_t c0 = seq0[t]; if (c0 > (uint8_t)k_alpha) c0 = (uint8_t)k_alpha;
            uint8_t c1 = seq1[t]; if (c1 > (uint8_t)k_alpha) c1 = (uint8_t)k_alpha;
            const __m256i *r0 = (const __m256i *)(const void *)(striped_emit + (size_t)c0 * stride);
            const __m256i *r1 = (const __m256i *)(const void *)(striped_emit + (size_t)c1 * stride);
            __m256i na0 = _mm256_adds_epu8(_mm256_subs_epu8(slli_1byte_avx2(a2), vbias), _mm256_loadu_si256(r0));
            __m256i nb0 = _mm256_adds_epu8(_mm256_subs_epu8(slli_1byte_avx2(b2), vbias), _mm256_loadu_si256(r1));
            __m256i na1 = _mm256_adds_epu8(_mm256_subs_epu8(a0, vbias), _mm256_loadu_si256(r0 + 1));
            __m256i nb1 = _mm256_adds_epu8(_mm256_subs_epu8(b0, vbias), _mm256_loadu_si256(r1 + 1));
            a2 = _mm256_adds_epu8(_mm256_subs_epu8(a1, vbias), _mm256_loadu_si256(r0 + 2));
            b2 = _mm256_adds_epu8(_mm256_subs_epu8(b1, vbias), _mm256_loadu_si256(r1 + 2));
            a0 = na0; a1 = na1; b0 = nb0; b1 = nb1;
            va = _mm256_max_epu8(va, _mm256_max_epu8(_mm256_max_epu8(a0, a1), a2));
            vb = _mm256_max_epu8(vb, _mm256_max_epu8(_mm256_max_epu8(b0, b1), b2));
        }
        for (size_t t = n_min; t < len0; ++t) {
            uint8_t c0 = seq0[t]; if (c0 > (uint8_t)k_alpha) c0 = (uint8_t)k_alpha;
            const __m256i *r0 = (const __m256i *)(const void *)(striped_emit + (size_t)c0 * stride);
            __m256i na0 = _mm256_adds_epu8(_mm256_subs_epu8(slli_1byte_avx2(a2), vbias), _mm256_loadu_si256(r0));
            __m256i na1 = _mm256_adds_epu8(_mm256_subs_epu8(a0, vbias), _mm256_loadu_si256(r0 + 1));
            a2 = _mm256_adds_epu8(_mm256_subs_epu8(a1, vbias), _mm256_loadu_si256(r0 + 2));
            a0 = na0; a1 = na1;
            va = _mm256_max_epu8(va, _mm256_max_epu8(_mm256_max_epu8(a0, a1), a2));
        }
        for (size_t t = n_min; t < len1; ++t) {
            uint8_t c1 = seq1[t]; if (c1 > (uint8_t)k_alpha) c1 = (uint8_t)k_alpha;
            const __m256i *r1 = (const __m256i *)(const void *)(striped_emit + (size_t)c1 * stride);
            __m256i nb0 = _mm256_adds_epu8(_mm256_subs_epu8(slli_1byte_avx2(b2), vbias), _mm256_loadu_si256(r1));
            __m256i nb1 = _mm256_adds_epu8(_mm256_subs_epu8(b0, vbias), _mm256_loadu_si256(r1 + 1));
            b2 = _mm256_adds_epu8(_mm256_subs_epu8(b1, vbias), _mm256_loadu_si256(r1 + 2));
            b0 = nb0; b1 = nb1;
            vb = _mm256_max_epu8(vb, _mm256_max_epu8(_mm256_max_epu8(b0, b1), b2));
        }
    } else {
        for (size_t t = 0; t < n_min; ++t) {
            uint8_t c0 = seq0[t]; if (c0 > (uint8_t)k_alpha) c0 = (uint8_t)k_alpha;
            uint8_t c1 = seq1[t]; if (c1 > (uint8_t)k_alpha) c1 = (uint8_t)k_alpha;
            const __m256i *r0 = (const __m256i *)(const void *)(striped_emit + (size_t)c0 * stride);
            const __m256i *r1 = (const __m256i *)(const void *)(striped_emit + (size_t)c1 * stride);
            __m256i na0 = _mm256_adds_epu8(_mm256_subs_epu8(slli_1byte_avx2(a3), vbias), _mm256_loadu_si256(r0));
            __m256i nb0 = _mm256_adds_epu8(_mm256_subs_epu8(slli_1byte_avx2(b3), vbias), _mm256_loadu_si256(r1));
            __m256i na1 = _mm256_adds_epu8(_mm256_subs_epu8(a0, vbias), _mm256_loadu_si256(r0 + 1));
            __m256i nb1 = _mm256_adds_epu8(_mm256_subs_epu8(b0, vbias), _mm256_loadu_si256(r1 + 1));
            __m256i na2 = _mm256_adds_epu8(_mm256_subs_epu8(a1, vbias), _mm256_loadu_si256(r0 + 2));
            __m256i nb2 = _mm256_adds_epu8(_mm256_subs_epu8(b1, vbias), _mm256_loadu_si256(r1 + 2));
            a3 = _mm256_adds_epu8(_mm256_subs_epu8(a2, vbias), _mm256_loadu_si256(r0 + 3));
            b3 = _mm256_adds_epu8(_mm256_subs_epu8(b2, vbias), _mm256_loadu_si256(r1 + 3));
            a0 = na0; a1 = na1; a2 = na2;
            b0 = nb0; b1 = nb1; b2 = nb2;
            va = _mm256_max_epu8(va, _mm256_max_epu8(_mm256_max_epu8(a0, a1), _mm256_max_epu8(a2, a3)));
            vb = _mm256_max_epu8(vb, _mm256_max_epu8(_mm256_max_epu8(b0, b1), _mm256_max_epu8(b2, b3)));
        }
        for (size_t t = n_min; t < len0; ++t) {
            uint8_t c0 = seq0[t]; if (c0 > (uint8_t)k_alpha) c0 = (uint8_t)k_alpha;
            const __m256i *r0 = (const __m256i *)(const void *)(striped_emit + (size_t)c0 * stride);
            __m256i na0 = _mm256_adds_epu8(_mm256_subs_epu8(slli_1byte_avx2(a3), vbias), _mm256_loadu_si256(r0));
            __m256i na1 = _mm256_adds_epu8(_mm256_subs_epu8(a0, vbias), _mm256_loadu_si256(r0 + 1));
            __m256i na2 = _mm256_adds_epu8(_mm256_subs_epu8(a1, vbias), _mm256_loadu_si256(r0 + 2));
            a3 = _mm256_adds_epu8(_mm256_subs_epu8(a2, vbias), _mm256_loadu_si256(r0 + 3));
            a0 = na0; a1 = na1; a2 = na2;
            va = _mm256_max_epu8(va, _mm256_max_epu8(_mm256_max_epu8(a0, a1), _mm256_max_epu8(a2, a3)));
        }
        for (size_t t = n_min; t < len1; ++t) {
            uint8_t c1 = seq1[t]; if (c1 > (uint8_t)k_alpha) c1 = (uint8_t)k_alpha;
            const __m256i *r1 = (const __m256i *)(const void *)(striped_emit + (size_t)c1 * stride);
            __m256i nb0 = _mm256_adds_epu8(_mm256_subs_epu8(slli_1byte_avx2(b3), vbias), _mm256_loadu_si256(r1));
            __m256i nb1 = _mm256_adds_epu8(_mm256_subs_epu8(b0, vbias), _mm256_loadu_si256(r1 + 1));
            __m256i nb2 = _mm256_adds_epu8(_mm256_subs_epu8(b1, vbias), _mm256_loadu_si256(r1 + 2));
            b3 = _mm256_adds_epu8(_mm256_subs_epu8(b2, vbias), _mm256_loadu_si256(r1 + 3));
            b0 = nb0; b1 = nb1; b2 = nb2;
            vb = _mm256_max_epu8(vb, _mm256_max_epu8(_mm256_max_epu8(b0, b1), _mm256_max_epu8(b2, b3)));
        }
    }
    *out0 = hmax_epu8_avx2(va);
    *out1 = hmax_epu8_avx2(vb);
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
      const __m512i v255 = _mm512_set1_epi8((char)255); \
      __m512i vbest = _mm512_setzero_si512(); \
      __m512i d0 = _mm512_setzero_si512(); \
      for (size_t t = 0; t < seq_len; ++t) { \
        uint8_t a = seq[t]; if (a > (uint8_t)k_alpha) a = (uint8_t)k_alpha; \
        const uint8_t *row = striped_emit + (size_t)a * stride; \
        __m512i prev = slli_1byte_avx512(d0); \
        MSV_AVX512_STEP(d0, 0); \
        if ((t & 31u) == 31u && _mm512_cmpeq_epi8_mask(vbest, v255)) return 255u; \
      } return hmax_epu8_avx512(vbest); }

#define MSV_AVX512_DECL_N(LAST, BODY) \
    { const __m512i vbias = _mm512_set1_epi8((char)bias_b); \
      const __m512i v255 = _mm512_set1_epi8((char)255); \
      __m512i vbest = _mm512_setzero_si512(); \
      __m512i d0=_mm512_setzero_si512(), d1=_mm512_setzero_si512(), d2=_mm512_setzero_si512(), \
              d3=_mm512_setzero_si512(), d4=_mm512_setzero_si512(), d5=_mm512_setzero_si512(), \
              d6=_mm512_setzero_si512(), d7=_mm512_setzero_si512(), d8=_mm512_setzero_si512(), \
              d9=_mm512_setzero_si512(), d10=_mm512_setzero_si512(), d11=_mm512_setzero_si512(); \
      (void)d0;(void)d1;(void)d2;(void)d3;(void)d4;(void)d5;(void)d6;(void)d7;(void)d8;(void)d9;(void)d10;(void)d11; \
      for (size_t t = 0; t < seq_len; ++t) { \
        uint8_t a = seq[t]; if (a > (uint8_t)k_alpha) a = (uint8_t)k_alpha; \
        const uint8_t *row = striped_emit + (size_t)a * stride; \
        __m512i prev = slli_1byte_avx512(LAST); \
        BODY \
        if ((t & 31u) == 31u && _mm512_cmpeq_epi8_mask(vbest, v255)) return 255u; \
      } return hmax_epu8_avx512(vbest); }

__attribute__((target("avx512f,avx512bw"), noinline))
static uint8_t msv_striped_avx512_general(
    const uint8_t *seq,
    size_t seq_len,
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
    const __m512i v255 = _mm512_set1_epi8((char)255);
    __m512i vbest_g = _mm512_setzero_si512();
    for (size_t t = 0; t < seq_len; ++t) {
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
        if ((t & 31u) == 31u && _mm512_cmpeq_epi8_mask(vbest_g, v255)) {
            return 255u;
        }
    }
    return hmax_epu8_avx512(vbest_g);
}

__attribute__((target("avx512f,avx512bw")))
static uint8_t msv_striped_avx512(
    const uint8_t *seq,
    size_t seq_len,
    const uint8_t *striped_emit,
    int32_t q_seg,
    int32_t k_alpha,
    uint8_t bias_b,
    uint8_t *work
) {
    if (q_seg <= 0 || seq_len == 0) {
        return 0u;
    }
    const size_t stride = (size_t)q_seg * 64u;

    /* Exact register-resident specializations up to M <= 768 (zero stack spills, zero aligned ZMM ops) */
    switch (q_seg) {
        case 1: MSV_AVX512_CASE1
        case 2: MSV_AVX512_DECL_N(d1, MSV_AVX512_STEP(d0,0); MSV_AVX512_STEP(d1,1);)
        case 3: MSV_AVX512_DECL_N(d2, MSV_AVX512_STEP(d0,0); MSV_AVX512_STEP(d1,1); MSV_AVX512_STEP(d2,2);)
        case 4: MSV_AVX512_DECL_N(d3, MSV_AVX512_STEP(d0,0); MSV_AVX512_STEP(d1,1); MSV_AVX512_STEP(d2,2); MSV_AVX512_STEP(d3,3);)
        case 5: MSV_AVX512_DECL_N(d4, MSV_AVX512_STEP(d0,0); MSV_AVX512_STEP(d1,1); MSV_AVX512_STEP(d2,2); MSV_AVX512_STEP(d3,3); MSV_AVX512_STEP(d4,4);)
        case 6: MSV_AVX512_DECL_N(d5, MSV_AVX512_STEP(d0,0); MSV_AVX512_STEP(d1,1); MSV_AVX512_STEP(d2,2); MSV_AVX512_STEP(d3,3); MSV_AVX512_STEP(d4,4); MSV_AVX512_STEP(d5,5);)
        case 7: MSV_AVX512_DECL_N(d6, MSV_AVX512_STEP(d0,0); MSV_AVX512_STEP(d1,1); MSV_AVX512_STEP(d2,2); MSV_AVX512_STEP(d3,3); MSV_AVX512_STEP(d4,4); MSV_AVX512_STEP(d5,5); MSV_AVX512_STEP(d6,6);)
        case 8: MSV_AVX512_DECL_N(d7, MSV_AVX512_STEP(d0,0); MSV_AVX512_STEP(d1,1); MSV_AVX512_STEP(d2,2); MSV_AVX512_STEP(d3,3); MSV_AVX512_STEP(d4,4); MSV_AVX512_STEP(d5,5); MSV_AVX512_STEP(d6,6); MSV_AVX512_STEP(d7,7);)
        case 9: MSV_AVX512_DECL_N(d8, MSV_AVX512_STEP(d0,0); MSV_AVX512_STEP(d1,1); MSV_AVX512_STEP(d2,2); MSV_AVX512_STEP(d3,3); MSV_AVX512_STEP(d4,4); MSV_AVX512_STEP(d5,5); MSV_AVX512_STEP(d6,6); MSV_AVX512_STEP(d7,7); MSV_AVX512_STEP(d8,8);)
        case 10: MSV_AVX512_DECL_N(d9, MSV_AVX512_STEP(d0,0); MSV_AVX512_STEP(d1,1); MSV_AVX512_STEP(d2,2); MSV_AVX512_STEP(d3,3); MSV_AVX512_STEP(d4,4); MSV_AVX512_STEP(d5,5); MSV_AVX512_STEP(d6,6); MSV_AVX512_STEP(d7,7); MSV_AVX512_STEP(d8,8); MSV_AVX512_STEP(d9,9);)
        case 11: MSV_AVX512_DECL_N(d10, MSV_AVX512_STEP(d0,0); MSV_AVX512_STEP(d1,1); MSV_AVX512_STEP(d2,2); MSV_AVX512_STEP(d3,3); MSV_AVX512_STEP(d4,4); MSV_AVX512_STEP(d5,5); MSV_AVX512_STEP(d6,6); MSV_AVX512_STEP(d7,7); MSV_AVX512_STEP(d8,8); MSV_AVX512_STEP(d9,9); MSV_AVX512_STEP(d10,10);)
        case 12: MSV_AVX512_DECL_N(d11, MSV_AVX512_STEP(d0,0); MSV_AVX512_STEP(d1,1); MSV_AVX512_STEP(d2,2); MSV_AVX512_STEP(d3,3); MSV_AVX512_STEP(d4,4); MSV_AVX512_STEP(d5,5); MSV_AVX512_STEP(d6,6); MSV_AVX512_STEP(d7,7); MSV_AVX512_STEP(d8,8); MSV_AVX512_STEP(d9,9); MSV_AVX512_STEP(d10,10); MSV_AVX512_STEP(d11,11);)
        default: return msv_striped_avx512_general(seq, seq_len, striped_emit, q_seg, k_alpha, bias_b, work);
    }
}
#endif

uint8_t phmmer_msv_striped_u8(
    const uint8_t *seq,
    size_t seq_len,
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
    int32_t idx = start_idx;
#if defined(__x86_64__) || defined(_M_X64)
    if (level == PHMMER_SIMD_AVX2 && q_seg >= 1 && q_seg <= 4) {
        for (; idx + 1 < end_idx; idx += 2) {
            uint64_t s0 = offsets[idx], e0 = offsets[idx + 1];
            uint64_t s1 = offsets[idx + 1], e1 = offsets[idx + 2];
            msv_striped_avx2_x2(
                seqs_flat + s0, (size_t)(e0 - s0),
                seqs_flat + s1, (size_t)(e1 - s1),
                striped_emit, q_seg, k_alpha, bias_b,
                &out_scores[idx - start_idx],
                &out_scores[idx + 1 - start_idx]
            );
        }
    }
#endif
    for (; idx < end_idx; ++idx) {
        uint64_t s = offsets[idx];
        uint64_t e = offsets[idx + 1];
        size_t slen = (size_t)(e - s);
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
    size_t seq_len,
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

/* ---- Sub-striped L1-resident register-tiled MSV for arbitrary query lengths ---- */

#define PHMMER_TILE_Q 8

void phmmer_msv_pack_tiled_u8(
    const uint8_t *emit_u8,
    int32_t m_len,
    int32_t k_alpha,
    int32_t simd_level,
    uint8_t *tiled_out
) {
    int level = phmmer_resolve_simd(simd_level);
    int32_t w = phmmer_msv_stripe_width(level);
    if (w <= 1) {
        memcpy(tiled_out, emit_u8, (size_t)(k_alpha + 1) * (size_t)m_len);
        return;
    }
    int32_t c_max = PHMMER_TILE_Q * w;
    if (m_len <= c_max) {
        phmmer_msv_pack_striped_u8(emit_u8, m_len, k_alpha, level, tiled_out);
        return;
    }
    uint8_t *dst_chunk = tiled_out;
    for (int32_t pos0 = 0; pos0 < m_len; pos0 += c_max) {
        int32_t clen = m_len - pos0;
        if (clen > c_max) clen = c_max;
        int32_t q_c = (clen + w - 1) / w;
        size_t row_bytes = (size_t)q_c * (size_t)w;
        for (int32_t a = 0; a <= k_alpha; ++a) {
            const uint8_t *src = emit_u8 + (size_t)a * (size_t)m_len + (size_t)pos0;
            uint8_t *dst = dst_chunk + (size_t)a * row_bytes;
            memset(dst, 0, row_bytes);
            for (int32_t q = 0; q < q_c; ++q) {
                for (int32_t lane = 0; lane < w; ++lane) {
                    int32_t p = lane * q_c + q;
                    if (p < clen) {
                        dst[(size_t)q * (size_t)w + (size_t)lane] = src[p];
                    }
                }
            }
        }
        dst_chunk += (size_t)(k_alpha + 1) * row_bytes;
    }
}

#if defined(__x86_64__) || defined(_M_X64)
__attribute__((target("avx2")))
static uint8_t msv_tiled_avx2_chunk10(
    const uint8_t *seq,
    int32_t blk_len,
    const uint8_t *chunk_emit,
    int32_t k_alpha,
    uint8_t bias_b,
    int has_in,
    int has_out,
    uint8_t *carry_buf,
    uint8_t *prev_carry_io,
    uint8_t *state_dp,
    int init_zero
) {
    const __m256i vbias = _mm256_set1_epi8((char)bias_b);
    const size_t stride = (size_t)PHMMER_TILE_Q * 32u;
    __m256i vbest = _mm256_setzero_si256();
    __m256i vbest1 = _mm256_setzero_si256();
    __m256i d0, d1, d2, d3, d4, d5, d6, d7;
    if (init_zero) {
        d0=d1=d2=d3=d4=d5=d6=d7=_mm256_setzero_si256();
    } else {
        d0 = _mm256_loadu_si256((const __m256i *)(const void *)(state_dp + 0*32));
        d1 = _mm256_loadu_si256((const __m256i *)(const void *)(state_dp + 1*32));
        d2 = _mm256_loadu_si256((const __m256i *)(const void *)(state_dp + 2*32));
        d3 = _mm256_loadu_si256((const __m256i *)(const void *)(state_dp + 3*32));
        d4 = _mm256_loadu_si256((const __m256i *)(const void *)(state_dp + 4*32));
        d5 = _mm256_loadu_si256((const __m256i *)(const void *)(state_dp + 5*32));
        d6 = _mm256_loadu_si256((const __m256i *)(const void *)(state_dp + 6*32));
        d7 = _mm256_loadu_si256((const __m256i *)(const void *)(state_dp + 7*32));
    }

    uint8_t prev_carry = *prev_carry_io;
    for (int32_t t = 0; t < blk_len; ++t) {
        uint8_t a = seq[t];
        if (a > (uint8_t)k_alpha) a = (uint8_t)k_alpha;
        const __m256i *row = (const __m256i *)(const void *)(chunk_emit + (size_t)a * stride);
        __m256i prev = slli_1byte_avx2(d7);
        if (has_in) {
            uint8_t cin = prev_carry;
            prev_carry = carry_buf[t];
            prev = _mm256_or_si256(prev, _mm256_zextsi128_si256(_mm_cvtsi32_si128((int)cin)));
        }
        MSV_AVX2_STEP2(d0, 0, vbest);
        MSV_AVX2_STEP2(d1, 1, vbest1);
        MSV_AVX2_STEP2(d2, 2, vbest);
        MSV_AVX2_STEP2(d3, 3, vbest1);
        MSV_AVX2_STEP2(d4, 4, vbest);
        MSV_AVX2_STEP2(d5, 5, vbest1);
        MSV_AVX2_STEP2(d6, 6, vbest);
        MSV_AVX2_STEP2(d7, 7, vbest1);
        if (has_out) {
            carry_buf[t] = (uint8_t)_mm_extract_epi8(_mm256_extracti128_si256(d7, 1), 15);
        }
        if ((t & 31) == 31 && _mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_max_epu8(vbest, vbest1), _mm256_set1_epi8((char)255)))) {
            return 255u;
        }
    }
    *prev_carry_io = prev_carry;
    if (state_dp) {
        _mm256_storeu_si256((__m256i *)(void *)(state_dp + 0*32), d0);
        _mm256_storeu_si256((__m256i *)(void *)(state_dp + 1*32), d1);
        _mm256_storeu_si256((__m256i *)(void *)(state_dp + 2*32), d2);
        _mm256_storeu_si256((__m256i *)(void *)(state_dp + 3*32), d3);
        _mm256_storeu_si256((__m256i *)(void *)(state_dp + 4*32), d4);
        _mm256_storeu_si256((__m256i *)(void *)(state_dp + 5*32), d5);
        _mm256_storeu_si256((__m256i *)(void *)(state_dp + 6*32), d6);
        _mm256_storeu_si256((__m256i *)(void *)(state_dp + 7*32), d7);
    }
    return hmax_epu8_avx2(_mm256_max_epu8(vbest, vbest1));
}

__attribute__((target("avx2")))
static uint8_t msv_tiled_avx2_tail(
    const uint8_t *seq,
    int32_t blk_len,
    const uint8_t *chunk_emit,
    int32_t q_c,
    int32_t k_alpha,
    uint8_t bias_b,
    const uint8_t *carry_buf,
    uint8_t *prev_carry_io,
    uint8_t *state_dp,
    int init_zero
) {
    const __m256i vbias = _mm256_set1_epi8((char)bias_b);
    const __m256i v255 = _mm256_set1_epi8((char)255);
    const size_t stride = (size_t)q_c * 32u;
    __m256i vbest = _mm256_setzero_si256();
    __m256i vbest1 = _mm256_setzero_si256();
    __m256i d[PHMMER_TILE_Q];
    if (init_zero) {
        for (int32_t q = 0; q < q_c; ++q) d[q] = _mm256_setzero_si256();
    } else {
        for (int32_t q = 0; q < q_c; ++q) {
            d[q] = _mm256_loadu_si256((const __m256i *)(const void *)(state_dp + (size_t)q * 32u));
        }
    }
    uint8_t prev_carry = *prev_carry_io;
    for (int32_t t = 0; t < blk_len; ++t) {
        uint8_t a = seq[t];
        if (a > (uint8_t)k_alpha) a = (uint8_t)k_alpha;
        const __m256i *row = (const __m256i *)(const void *)(chunk_emit + (size_t)a * stride);
        uint8_t cin = prev_carry;
        prev_carry = carry_buf[t];
        __m256i prev = _mm256_or_si256(
            slli_1byte_avx2(d[q_c - 1]),
            _mm256_zextsi128_si256(_mm_cvtsi32_si128((int)cin))
        );
        for (int32_t q = 0; q < q_c; ++q) {
            __m256i ve = _mm256_loadu_si256(row + q);
            __m256i cur = _mm256_adds_epu8(_mm256_subs_epu8(prev, vbias), ve);
            prev = d[q];
            d[q] = cur;
            if ((q & 1) == 0) vbest = _mm256_max_epu8(vbest, cur);
            else vbest1 = _mm256_max_epu8(vbest1, cur);
        }
        if ((t & 31) == 31 && _mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_max_epu8(vbest, vbest1), v255))) {
            return 255u;
        }
    }
    *prev_carry_io = prev_carry;
    if (state_dp) {
        for (int32_t q = 0; q < q_c; ++q) {
            _mm256_storeu_si256((__m256i *)(void *)(state_dp + (size_t)q * 32u), d[q]);
        }
    }
    return hmax_epu8_avx2(_mm256_max_epu8(vbest, vbest1));
}

__attribute__((target("avx2")))
static uint8_t msv_tiled_avx2(
    const uint8_t *seq,
    size_t seq_len,
    const uint8_t *tiled_emit,
    int32_t m_len,
    int32_t k_alpha,
    uint8_t bias_b,
    uint8_t *work
) {
    if (m_len <= 0 || seq_len == 0) return 0u;
    const int32_t c_max = PHMMER_TILE_Q * 32;
    if (m_len <= c_max) {
        int32_t q_seg = (m_len + 31) / 32;
        return msv_striped_avx2(seq, seq_len, tiled_emit, q_seg, k_alpha, bias_b, work);
    }
    int32_t n_chunks = (m_len + c_max - 1) / c_max;
    uint8_t carry_buf[4096];
    uint8_t best = 0u;

    if (seq_len <= 4096u) {
        const uint8_t *c_emit = tiled_emit;
        for (int32_t ci = 0; ci < n_chunks; ++ci) {
            int32_t clen = m_len - ci * c_max;
            if (clen > c_max) clen = c_max;
            int32_t q_c = (clen + 31) / 32;
            uint8_t pc = 0u;
            uint8_t sc;
            if (q_c == PHMMER_TILE_Q && (ci + 1 < n_chunks || clen == c_max)) {
                sc = msv_tiled_avx2_chunk10(
                    seq, (int32_t)seq_len, c_emit, k_alpha, bias_b,
                    ci > 0, ci + 1 < n_chunks, carry_buf, &pc, NULL, 1
                );
            } else {
                sc = msv_tiled_avx2_tail(
                    seq, (int32_t)seq_len, c_emit, q_c, k_alpha, bias_b,
                    carry_buf, &pc, NULL, 1
                );
            }
            if (sc == 255u) return 255u;
            if (sc > best) best = sc;
            c_emit += (size_t)(k_alpha + 1) * (size_t)q_c * 32u;
        }
        return best;
    }

    /* Long target sequence (>4096): stream in 4096-residue time blocks, saving only
     * q_c * 32 state bytes + 1 carry byte per chunk in `work`. */
    uint8_t *dp_state = work;
    uint8_t *prev_carries = work + (size_t)((m_len + 31) / 32 + n_chunks) * 32u;
    memset(prev_carries, 0, (size_t)n_chunks);
    for (size_t t0 = 0; t0 < seq_len; ) {
        size_t rem = seq_len - t0;
        int32_t blk = rem > 4096u ? 4096 : (int32_t)rem;
        int init_z = (t0 == 0);
        const uint8_t *c_emit = tiled_emit;
        uint8_t *c_dp = dp_state;
        for (int32_t ci = 0; ci < n_chunks; ++ci) {
            int32_t clen = m_len - ci * c_max;
            if (clen > c_max) clen = c_max;
            int32_t q_c = (clen + 31) / 32;
            uint8_t sc;
            if (q_c == PHMMER_TILE_Q && (ci + 1 < n_chunks || clen == c_max)) {
                sc = msv_tiled_avx2_chunk10(
                    seq + t0, blk, c_emit, k_alpha, bias_b,
                    ci > 0, ci + 1 < n_chunks, carry_buf, &prev_carries[ci], c_dp, init_z
                );
            } else {
                sc = msv_tiled_avx2_tail(
                    seq + t0, blk, c_emit, q_c, k_alpha, bias_b,
                    carry_buf, &prev_carries[ci], c_dp, init_z
                );
            }
            if (sc == 255u) return 255u;
            if (sc > best) best = sc;
            c_emit += (size_t)(k_alpha + 1) * (size_t)q_c * 32u;
            c_dp += (size_t)q_c * 32u;
        }
        t0 += (size_t)blk;
    }
    return best;
}

__attribute__((target("avx512f,avx512bw")))
static uint8_t msv_tiled_avx512_chunk10(
    const uint8_t *seq,
    int32_t blk_len,
    const uint8_t *chunk_emit,
    int32_t k_alpha,
    uint8_t bias_b,
    int has_in,
    int has_out,
    uint8_t *carry_buf,
    uint8_t *prev_carry_io,
    uint8_t *state_dp,
    int init_zero
) {
    const __m512i vbias = _mm512_set1_epi8((char)bias_b);
    const __m512i v255 = _mm512_set1_epi8((char)255);
    const size_t stride = (size_t)PHMMER_TILE_Q * 64u;
    __m512i vbest = _mm512_setzero_si512();
    __m512i d0, d1, d2, d3, d4, d5, d6, d7;
    if (init_zero) {
        d0=d1=d2=d3=d4=d5=d6=d7=_mm512_setzero_si512();
    } else {
        d0 = _mm512_loadu_si512((const void *)(state_dp + 0*64));
        d1 = _mm512_loadu_si512((const void *)(state_dp + 1*64));
        d2 = _mm512_loadu_si512((const void *)(state_dp + 2*64));
        d3 = _mm512_loadu_si512((const void *)(state_dp + 3*64));
        d4 = _mm512_loadu_si512((const void *)(state_dp + 4*64));
        d5 = _mm512_loadu_si512((const void *)(state_dp + 5*64));
        d6 = _mm512_loadu_si512((const void *)(state_dp + 6*64));
        d7 = _mm512_loadu_si512((const void *)(state_dp + 7*64));
    }

    uint8_t prev_carry = *prev_carry_io;
    for (int32_t t = 0; t < blk_len; ++t) {
        uint8_t a = seq[t];
        if (a > (uint8_t)k_alpha) a = (uint8_t)k_alpha;
        const uint8_t *row = chunk_emit + (size_t)a * stride;
        __m512i prev = slli_1byte_avx512(d7);
        if (has_in) {
            uint8_t cin = prev_carry;
            prev_carry = carry_buf[t];
            prev = _mm512_or_si512(prev, _mm512_zextsi128_si512(_mm_cvtsi32_si128((int)cin)));
        }
        MSV_AVX512_STEP(d0, 0); MSV_AVX512_STEP(d1, 1); MSV_AVX512_STEP(d2, 2);
        MSV_AVX512_STEP(d3, 3); MSV_AVX512_STEP(d4, 4); MSV_AVX512_STEP(d5, 5);
        MSV_AVX512_STEP(d6, 6); MSV_AVX512_STEP(d7, 7);
        if (has_out) {
            carry_buf[t] = (uint8_t)_mm_extract_epi8(_mm512_extracti32x4_epi32(d7, 3), 15);
        }
        if ((t & 31) == 31 && _mm512_cmpeq_epi8_mask(vbest, v255)) {
            return 255u;
        }
    }
    *prev_carry_io = prev_carry;
    if (state_dp) {
        _mm512_storeu_si512((void *)(state_dp + 0*64), d0);
        _mm512_storeu_si512((void *)(state_dp + 1*64), d1);
        _mm512_storeu_si512((void *)(state_dp + 2*64), d2);
        _mm512_storeu_si512((void *)(state_dp + 3*64), d3);
        _mm512_storeu_si512((void *)(state_dp + 4*64), d4);
        _mm512_storeu_si512((void *)(state_dp + 5*64), d5);
        _mm512_storeu_si512((void *)(state_dp + 6*64), d6);
        _mm512_storeu_si512((void *)(state_dp + 7*64), d7);
    }
    return hmax_epu8_avx512(vbest);
}

__attribute__((target("avx512f,avx512bw")))
static uint8_t msv_tiled_avx512_tail(
    const uint8_t *seq,
    int32_t blk_len,
    const uint8_t *chunk_emit,
    int32_t q_c,
    int32_t k_alpha,
    uint8_t bias_b,
    const uint8_t *carry_buf,
    uint8_t *prev_carry_io,
    uint8_t *state_dp,
    int init_zero
) {
    const __m512i vbias = _mm512_set1_epi8((char)bias_b);
    const __m512i v255 = _mm512_set1_epi8((char)255);
    const size_t stride = (size_t)q_c * 64u;
    __m512i vbest = _mm512_setzero_si512();
    __m512i d[PHMMER_TILE_Q];
    if (init_zero) {
        for (int32_t q = 0; q < q_c; ++q) d[q] = _mm512_setzero_si512();
    } else {
        for (int32_t q = 0; q < q_c; ++q) {
            d[q] = _mm512_loadu_si512((const void *)(state_dp + (size_t)q * 64u));
        }
    }
    uint8_t prev_carry = *prev_carry_io;
    for (int32_t t = 0; t < blk_len; ++t) {
        uint8_t a = seq[t];
        if (a > (uint8_t)k_alpha) a = (uint8_t)k_alpha;
        const uint8_t *row = chunk_emit + (size_t)a * stride;
        uint8_t cin = prev_carry;
        prev_carry = carry_buf[t];
        __m512i prev = _mm512_or_si512(
            slli_1byte_avx512(d[q_c - 1]),
            _mm512_zextsi128_si512(_mm_cvtsi32_si128((int)cin))
        );
        for (int32_t q = 0; q < q_c; ++q) {
            __m512i ve = _mm512_loadu_si512((const void *)(row + (size_t)q * 64u));
            __m512i cur = _mm512_adds_epu8(_mm512_subs_epu8(prev, vbias), ve);
            prev = d[q];
            d[q] = cur;
            vbest = _mm512_max_epu8(vbest, cur);
        }
        if ((t & 31) == 31 && _mm512_cmpeq_epi8_mask(vbest, v255)) {
            return 255u;
        }
    }
    *prev_carry_io = prev_carry;
    if (state_dp) {
        for (int32_t q = 0; q < q_c; ++q) {
            _mm512_storeu_si512((void *)(state_dp + (size_t)q * 64u), d[q]);
        }
    }
    return hmax_epu8_avx512(vbest);
}

__attribute__((target("avx512f,avx512bw")))
static uint8_t msv_tiled_avx512(
    const uint8_t *seq,
    size_t seq_len,
    const uint8_t *tiled_emit,
    int32_t m_len,
    int32_t k_alpha,
    uint8_t bias_b,
    uint8_t *work
) {
    if (m_len <= 0 || seq_len == 0) return 0u;
    const int32_t c_max = PHMMER_TILE_Q * 64;
    if (m_len <= c_max) {
        int32_t q_seg = (m_len + 63) / 64;
        return msv_striped_avx512(seq, seq_len, tiled_emit, q_seg, k_alpha, bias_b, work);
    }
    int32_t n_chunks = (m_len + c_max - 1) / c_max;
    uint8_t carry_buf[4096];
    uint8_t best = 0u;
    if (seq_len <= 4096u) {
        const uint8_t *c_emit = tiled_emit;
        for (int32_t ci = 0; ci < n_chunks; ++ci) {
            int32_t clen = m_len - ci * c_max;
            if (clen > c_max) clen = c_max;
            int32_t q_c = (clen + 63) / 64;
            uint8_t pc = 0u;
            uint8_t sc;
            if (q_c == PHMMER_TILE_Q && (ci + 1 < n_chunks || clen == c_max)) {
                sc = msv_tiled_avx512_chunk10(
                    seq, (int32_t)seq_len, c_emit, k_alpha, bias_b,
                    ci > 0, ci + 1 < n_chunks, carry_buf, &pc, NULL, 1
                );
            } else {
                sc = msv_tiled_avx512_tail(
                    seq, (int32_t)seq_len, c_emit, q_c, k_alpha, bias_b,
                    carry_buf, &pc, NULL, 1
                );
            }
            if (sc == 255u) return 255u;
            if (sc > best) best = sc;
            c_emit += (size_t)(k_alpha + 1) * (size_t)q_c * 64u;
        }
        return best;
    }
    uint8_t *dp_state = work;
    uint8_t *prev_carries = work + (size_t)((m_len + 63) / 64 + n_chunks) * 64u;
    memset(prev_carries, 0, (size_t)n_chunks);
    for (size_t t0 = 0; t0 < seq_len; ) {
        size_t rem = seq_len - t0;
        int32_t blk = rem > 4096u ? 4096 : (int32_t)rem;
        int init_z = (t0 == 0);
        const uint8_t *c_emit = tiled_emit;
        uint8_t *c_dp = dp_state;
        for (int32_t ci = 0; ci < n_chunks; ++ci) {
            int32_t clen = m_len - ci * c_max;
            if (clen > c_max) clen = c_max;
            int32_t q_c = (clen + 63) / 64;
            uint8_t sc;
            if (q_c == PHMMER_TILE_Q && (ci + 1 < n_chunks || clen == c_max)) {
                sc = msv_tiled_avx512_chunk10(
                    seq + t0, blk, c_emit, k_alpha, bias_b,
                    ci > 0, ci + 1 < n_chunks, carry_buf, &prev_carries[ci], c_dp, init_z
                );
            } else {
                sc = msv_tiled_avx512_tail(
                    seq + t0, blk, c_emit, q_c, k_alpha, bias_b,
                    carry_buf, &prev_carries[ci], c_dp, init_z
                );
            }
            if (sc == 255u) return 255u;
            if (sc > best) best = sc;
            c_emit += (size_t)(k_alpha + 1) * (size_t)q_c * 64u;
            c_dp += (size_t)q_c * 64u;
        }
        t0 += (size_t)blk;
    }
    return best;
}
#endif

size_t phmmer_msv_plan_blocks(size_t seq_len, size_t *out_last_blk) {
    size_t n_blocks = 0;
    size_t last_blk = 0;
    for (size_t t0 = 0; t0 < seq_len; ) {
        size_t rem = seq_len - t0;
        size_t blk = rem > 4096u ? 4096u : rem;
        n_blocks += 1u;
        last_blk = blk;
        t0 += blk;
    }
    if (out_last_blk) {
        *out_last_blk = last_blk;
    }
    return n_blocks;
}

size_t phmmer_msv_pair_nmin(size_t len0, size_t len1) {
    return len0 < len1 ? len0 : len1;
}

uint8_t phmmer_msv_tiled_u8(
    const uint8_t *seq,
    size_t seq_len,
    const uint8_t *tiled_emit,
    int32_t m_len,
    int32_t k_alpha,
    uint8_t bias_b,
    uint8_t *work,
    int32_t simd_level
) {
    int level = phmmer_resolve_simd(simd_level);
#if defined(__x86_64__) || defined(_M_X64)
    if (level == PHMMER_SIMD_AVX512) {
        return msv_tiled_avx512(seq, seq_len, tiled_emit, m_len, k_alpha, bias_b, work);
    }
    if (level == PHMMER_SIMD_AVX2) {
        return msv_tiled_avx2(seq, seq_len, tiled_emit, m_len, k_alpha, bias_b, work);
    }
#endif
    return msv_u8_scalar(seq, seq_len, tiled_emit, m_len, k_alpha, bias_b, work);
}

void phmmer_msv_tiled_batch_u8(
    const uint8_t *seqs_flat,
    const uint64_t *offsets,
    int32_t start_idx,
    int32_t end_idx,
    const uint8_t *tiled_emit,
    int32_t m_len,
    int32_t k_alpha,
    uint8_t bias_b,
    uint8_t *out_scores,
    uint8_t *work,
    int32_t simd_level
) {
    int level = phmmer_resolve_simd(simd_level);
    int32_t idx = start_idx;
#if defined(__x86_64__) || defined(_M_X64)
    if (level == PHMMER_SIMD_AVX2 && m_len > 0 && m_len <= 128) {
        int32_t q_seg = (m_len + 31) / 32;
        for (; idx + 1 < end_idx; idx += 2) {
            uint64_t s0 = offsets[idx], e0 = offsets[idx + 1];
            uint64_t s1 = offsets[idx + 1], e1 = offsets[idx + 2];
            msv_striped_avx2_x2(
                seqs_flat + s0, (size_t)(e0 - s0),
                seqs_flat + s1, (size_t)(e1 - s1),
                tiled_emit, q_seg, k_alpha, bias_b,
                &out_scores[idx - start_idx],
                &out_scores[idx + 1 - start_idx]
            );
        }
    }
#endif
    for (; idx < end_idx; ++idx) {
        uint64_t s = offsets[idx];
        uint64_t e = offsets[idx + 1];
        size_t slen = (size_t)(e - s);
        const uint8_t *seq = seqs_flat + s;
#if defined(__x86_64__) || defined(_M_X64)
        if (level == PHMMER_SIMD_AVX512) {
            out_scores[idx - start_idx] = msv_tiled_avx512(seq, slen, tiled_emit, m_len, k_alpha, bias_b, work);
            continue;
        }
        if (level == PHMMER_SIMD_AVX2) {
            out_scores[idx - start_idx] = msv_tiled_avx2(seq, slen, tiled_emit, m_len, k_alpha, bias_b, work);
            continue;
        }
#endif
        out_scores[idx - start_idx] = msv_u8_scalar(seq, slen, tiled_emit, m_len, k_alpha, bias_b, work);
    }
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
    int32_t *m_row = work_i32;
    int32_t *i_row = work_i32 + (size_t)(m_len + 1);

    memset(m_row, 0, (size_t)(m_len + 1) * sizeof(int32_t));
    for (int32_t j = 0; j <= m_len; ++j) {
        i_row[j] = NEG_INF;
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
        int32_t mp_left = 0;
        int32_t ip_left = NEG_INF;
        int32_t mc_left = 0;
        int32_t d_val = NEG_INF;

        for (int32_t j = 1; j <= m_len; ++j) {
            int32_t mp = m_row[j];
            int32_t ip = i_row[j];

            int32_t e_open = mp - go_ext;
            int32_t e_ext  = ip - gap_ext;
            int32_t i_val  = max2_i32(e_open, e_ext);
            i_row[j] = i_val;

            int32_t d_open = mc_left - go_ext;
            int32_t d_ext  = d_val - gap_ext;
            d_val = max2_i32(d_open, d_ext);

            int32_t diag = max3_i32(mp_left, ip_left, 0);
            int32_t sc = max3_i32(diag + row[j - 1], i_val, d_val);
            if (sc < 0) sc = 0;
            m_row[j] = sc;

            mp_left = mp;
            ip_left = ip;
            mc_left = sc;

            if (sc > best) {
                best = sc;
                best_m = j;
                best_t = t + 1;
            }
        }
    }

    if (out_end_m) *out_end_m = best_m;
    if (out_end_t) *out_end_t = best_t;
    return best;
}

#if defined(__x86_64__) || defined(_M_X64)
__attribute__((target("avx2")))
static inline __m256i slli_1lane_i32_avx2(__m256i v, int32_t fill) {
    __m256i cross = _mm256_permute2x128_si256(_mm256_set1_epi32(fill), v, 0x20);
    return _mm256_alignr_epi8(v, cross, 12);
}

__attribute__((target("avx2")))
static inline __m256i slli_2lane_i32_avx2(__m256i v, int32_t fill) {
    __m256i cross = _mm256_permute2x128_si256(_mm256_set1_epi32(fill), v, 0x20);
    return _mm256_alignr_epi8(v, cross, 8);
}

__attribute__((target("avx2")))
static inline __m256i slli_4lane_i32_avx2(__m256i v, int32_t fill) {
    return _mm256_permute2x128_si256(_mm256_set1_epi32(fill), v, 0x20);
}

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
    if (gap_open < 0 || gap_ext <= 0 || gap_ext >= 10000000) {
        return viterbi_i32_scalar(seq, seq_len, emit_i32, m_len, k_alpha, gap_open, gap_ext, work_i32, out_end_m, out_end_t);
    }
    const int32_t NEG_INF = -1000000000;
    int32_t *m_prev = work_i32;
    int32_t *m_curr = work_i32 + (size_t)(m_len + 1);
    int32_t *i_prev = work_i32 + 2u * (size_t)(m_len + 1);
    int32_t *i_curr = work_i32 + 3u * (size_t)(m_len + 1);

    memset(m_prev, 0, (size_t)(m_len + 1) * sizeof(int32_t));
    for (int32_t j = 0; j <= m_len; ++j) {
        i_prev[j] = NEG_INF;
    }

    int32_t best = 0;
    int32_t best_m = 0;
    int32_t best_t = 0;
    int32_t go_ext = gap_open + gap_ext;

    const __m256i vzero = _mm256_setzero_si256();
    const __m256i vgoe  = _mm256_set1_epi32(go_ext);
    const __m256i vge   = _mm256_set1_epi32(gap_ext);
    const __m256i vge2  = _mm256_set1_epi32(2 * gap_ext);
    const __m256i vge4  = _mm256_set1_epi32(4 * gap_ext);
    __m256i vbest = vzero;

    for (int32_t t = 0; t < seq_len; ++t) {
        uint8_t a = seq[t];
        if (a > (uint8_t)k_alpha) {
            a = (uint8_t)k_alpha;
        }
        const int32_t *row = emit_i32 + (size_t)a * (size_t)m_len;
        m_curr[0] = 0;
        i_curr[0] = NEG_INF;

        int32_t d_val = NEG_INF;
        int32_t prev_m = 0;
        __m256i vrow_max = vzero;
        int tail_gt = 0;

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

            /* Lazy-D skip: when d_val <= gap_ext, prev_m <= go_ext, and all sc <= go_ext,
             * every d_curr[j..j+7] <= 0 <= sc, so D cannot affect this chunk or the next. */
            if (d_val <= gap_ext && prev_m <= go_ext && !_mm256_movemask_epi8(_mm256_cmpgt_epi32(sc, vgoe))) {
                d_val = NEG_INF;
                prev_m = 0;
            } else {
                __m256i sc_s1 = slli_1lane_i32_avx2(sc, prev_m);
                __m256i d = _mm256_sub_epi32(sc_s1, vgoe);
                int32_t d0_in = d_val - gap_ext;
                __m256i vd0 = _mm256_set_epi32(NEG_INF, NEG_INF, NEG_INF, NEG_INF, NEG_INF, NEG_INF, NEG_INF, d0_in);
                d = _mm256_max_epi32(d, vd0);
                d = _mm256_max_epi32(d, slli_1lane_i32_avx2(_mm256_sub_epi32(d, vge),  NEG_INF));
                d = _mm256_max_epi32(d, slli_2lane_i32_avx2(_mm256_sub_epi32(d, vge2), NEG_INF));
                d = _mm256_max_epi32(d, slli_4lane_i32_avx2(_mm256_sub_epi32(d, vge4), NEG_INF));
                sc = _mm256_max_epi32(sc, d);
                d_val = _mm256_extract_epi32(d, 7);
                prev_m = _mm256_extract_epi32(sc, 7);
            }

            _mm256_storeu_si256((__m256i *)(void *)(m_curr + j), sc);
            vrow_max = _mm256_max_epi32(vrow_max, sc);
        }
        for (; j <= m_len; ++j) {
            int32_t iv = max2_i32(m_prev[j] - go_ext, i_prev[j] - gap_ext);
            i_curr[j] = iv;
            int32_t diag = max3_i32(m_prev[j - 1], i_prev[j - 1], 0);
            int32_t sc = max3_i32(diag + row[j - 1], iv, 0);
            d_val = max2_i32(prev_m - go_ext, d_val - gap_ext);
            if (d_val > sc) sc = d_val;
            m_curr[j] = sc;
            prev_m = sc;
            if (sc > best) tail_gt = 1;
        }

        if (tail_gt || _mm256_movemask_epi8(_mm256_cmpgt_epi32(vrow_max, vbest))) {
            for (int32_t k = 1; k <= m_len; ++k) {
                int32_t sc = m_curr[k];
                if (sc > best) {
                    best = sc;
                    best_m = k;
                    best_t = t + 1;
                }
            }
            vbest = _mm256_set1_epi32(best);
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
    if (gap_open < 0 || gap_ext <= 0 || gap_ext >= 10000000) {
        return viterbi_i32_scalar(seq, seq_len, emit_i32, m_len, k_alpha, gap_open, gap_ext, work_i32, out_end_m, out_end_t);
    }
    const int32_t NEG_INF = -1000000000;
    int32_t *m_prev = work_i32;
    int32_t *m_curr = work_i32 + (size_t)(m_len + 1);
    int32_t *i_prev = work_i32 + 2u * (size_t)(m_len + 1);
    int32_t *i_curr = work_i32 + 3u * (size_t)(m_len + 1);

    memset(m_prev, 0, (size_t)(m_len + 1) * sizeof(int32_t));
    for (int32_t j = 0; j <= m_len; ++j) {
        i_prev[j] = NEG_INF;
    }

    int32_t best = 0;
    int32_t best_m = 0;
    int32_t best_t = 0;
    int32_t go_ext = gap_open + gap_ext;

    const __m512i vzero = _mm512_setzero_si512();
    const __m512i vneg  = _mm512_set1_epi32(NEG_INF);
    const __m512i vgoe  = _mm512_set1_epi32(go_ext);
    const __m512i vge   = _mm512_set1_epi32(gap_ext);
    const __m512i vge2  = _mm512_set1_epi32(2 * gap_ext);
    const __m512i vge4  = _mm512_set1_epi32(4 * gap_ext);
    const __m512i vge8  = _mm512_set1_epi32(8 * gap_ext);
    const __m512i idx_s1 = _mm512_set_epi32(14,13,12,11,10,9,8,7,6,5,4,3,2,1,0,0);
    const __m512i idx_s2 = _mm512_set_epi32(13,12,11,10,9,8,7,6,5,4,3,2,1,0,0,0);
    const __m512i idx_s4 = _mm512_set_epi32(11,10,9,8,7,6,5,4,3,2,1,0,0,0,0,0);
    const __m512i idx_s8 = _mm512_set_epi32(7,6,5,4,3,2,1,0,0,0,0,0,0,0,0,0);
    __m512i vbest = vzero;

    for (int32_t t = 0; t < seq_len; ++t) {
        uint8_t a = seq[t];
        if (a > (uint8_t)k_alpha) {
            a = (uint8_t)k_alpha;
        }
        const int32_t *row = emit_i32 + (size_t)a * (size_t)m_len;
        m_curr[0] = 0;
        i_curr[0] = NEG_INF;

        int32_t d_val = NEG_INF;
        int32_t prev_m = 0;
        __m512i vrow_max = vzero;
        int tail_gt = 0;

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

            if (d_val <= gap_ext && prev_m <= go_ext && !_mm512_cmpgt_epi32_mask(sc, vgoe)) {
                d_val = NEG_INF;
                prev_m = 0;
            } else {
                __m512i sc_s1 = _mm512_mask_permutexvar_epi32(_mm512_set1_epi32(prev_m), 0xFFFEu, idx_s1, sc);
                __m512i d = _mm512_sub_epi32(sc_s1, vgoe);
                int32_t d0_in = d_val - gap_ext;
                d = _mm512_mask_max_epi32(d, 0x0001u, d, _mm512_set1_epi32(d0_in));
                d = _mm512_max_epi32(d, _mm512_mask_permutexvar_epi32(vneg, 0xFFFEu, idx_s1, _mm512_sub_epi32(d, vge)));
                d = _mm512_max_epi32(d, _mm512_mask_permutexvar_epi32(vneg, 0xFFFCu, idx_s2, _mm512_sub_epi32(d, vge2)));
                d = _mm512_max_epi32(d, _mm512_mask_permutexvar_epi32(vneg, 0xFFF0u, idx_s4, _mm512_sub_epi32(d, vge4)));
                d = _mm512_max_epi32(d, _mm512_mask_permutexvar_epi32(vneg, 0xFF00u, idx_s8, _mm512_sub_epi32(d, vge8)));
                sc = _mm512_max_epi32(sc, d);
                __m128i d_top = _mm512_extracti32x4_epi32(d, 3);
                __m128i s_top = _mm512_extracti32x4_epi32(sc, 3);
                d_val = _mm_extract_epi32(d_top, 3);
                prev_m = _mm_extract_epi32(s_top, 3);
            }

            _mm512_storeu_si512((void *)(m_curr + j), sc);
            vrow_max = _mm512_max_epi32(vrow_max, sc);
        }
        for (; j <= m_len; ++j) {
            int32_t iv = max2_i32(m_prev[j] - go_ext, i_prev[j] - gap_ext);
            i_curr[j] = iv;
            int32_t diag = max3_i32(m_prev[j - 1], i_prev[j - 1], 0);
            int32_t sc = max3_i32(diag + row[j - 1], iv, 0);
            d_val = max2_i32(prev_m - go_ext, d_val - gap_ext);
            if (d_val > sc) sc = d_val;
            m_curr[j] = sc;
            prev_m = sc;
            if (sc > best) tail_gt = 1;
        }

        if (tail_gt || _mm512_cmpgt_epi32_mask(vrow_max, vbest)) {
            for (int32_t k = 1; k <= m_len; ++k) {
                int32_t sc = m_curr[k];
                if (sc > best) {
                    best = sc;
                    best_m = k;
                    best_t = t + 1;
                }
            }
            vbest = _mm512_set1_epi32(best);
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

/* ---- Packed 1-byte/cell Viterbi traceback DP for null2 (scalar / AVX2 / AVX-512) ---- */

static void viterbi_tb_i32_scalar(
    const uint8_t *seq,
    int32_t t_len,
    const int32_t *emit_i32,
    int32_t m_len,
    int32_t m_win,
    int32_t k_alpha,
    int32_t gap_open,
    int32_t gap_ext,
    int32_t *work_i32,
    uint8_t *tb_packed
) {
    const int32_t NEG_INF = -1000000000;
    const size_t cols = (size_t)(m_win + 1);
    int32_t *m_prev = work_i32;
    int32_t *m_curr = work_i32 + cols;
    int32_t *i_prev = work_i32 + 2u * cols;
    int32_t *i_curr = work_i32 + 3u * cols;

    memset(m_prev, 0, cols * sizeof(int32_t));
    for (int32_t j = 0; j <= m_win; ++j) i_prev[j] = NEG_INF;
    memset(tb_packed, 0, cols);

    int32_t go_ext = gap_open + gap_ext;
    for (int32_t ti = 0; ti < t_len; ++ti) {
        uint8_t a = seq[ti];
        if (a > (uint8_t)k_alpha) a = (uint8_t)k_alpha;
        const int32_t *row = emit_i32 + (size_t)a * (size_t)m_len;
        uint8_t *tb_row = tb_packed + (size_t)(ti + 1) * cols;

        m_curr[0] = 0;
        i_curr[0] = NEG_INF;
        tb_row[0] = 0;

        int32_t d_val = NEG_INF;
        for (int32_t j = 1; j <= m_win; ++j) {
            int32_t from_m_i = m_prev[j] - go_ext;
            int32_t from_i_i = i_prev[j] - gap_ext;
            uint8_t tbi = (from_i_i > from_m_i) ? 1u : 0u;
            int32_t iv = tbi ? from_i_i : from_m_i;
            i_curr[j] = iv;

            int32_t mp1 = m_prev[j - 1];
            int32_t ip1 = i_prev[j - 1];
            int32_t diag;
            uint8_t diag_src;
            if (ip1 > mp1 && ip1 > 0) {
                diag = ip1; diag_src = 2u;
            } else if (mp1 > 0) {
                diag = mp1; diag_src = 1u;
            } else {
                diag = 0; diag_src = 3u;
            }
            int32_t match_sc = diag + row[j - 1];
            int32_t sc = 0;
            uint8_t tbm = 0u;
            if (match_sc > 0) { sc = match_sc; tbm = diag_src; }
            if (iv > sc) { sc = iv; tbm = 4u; }

            int32_t from_m_d = m_curr[j - 1] - go_ext;
            int32_t from_d_d = d_val - gap_ext;
            uint8_t tbd = (from_d_d > from_m_d) ? 1u : 0u;
            d_val = tbd ? from_d_d : from_m_d;
            if (d_val > sc) { sc = d_val; tbm = 5u; }

            m_curr[j] = sc;
            tb_row[j] = (uint8_t)(tbm | (tbi << 3) | (tbd << 4));
        }
        int32_t *tp = m_prev; m_prev = m_curr; m_curr = tp;
        tp = i_prev; i_prev = i_curr; i_curr = tp;
    }
}

#if defined(__x86_64__) || defined(_M_X64)
__attribute__((target("avx2")))
static inline uint64_t pack8_i32_to_u8_avx2(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i p16 = _mm_packus_epi32(lo, hi);
    __m128i p8 = _mm_packus_epi16(p16, p16);
    return (uint64_t)_mm_cvtsi128_si64(p8);
}

__attribute__((target("avx2")))
static void viterbi_tb_i32_avx2(
    const uint8_t *seq,
    int32_t t_len,
    const int32_t *emit_i32,
    int32_t m_len,
    int32_t m_win,
    int32_t k_alpha,
    int32_t gap_open,
    int32_t gap_ext,
    int32_t *work_i32,
    uint8_t *tb_packed
) {
    if (gap_open < 0 || gap_ext <= 0 || gap_ext >= 10000000) {
        viterbi_tb_i32_scalar(seq, t_len, emit_i32, m_len, m_win, k_alpha, gap_open, gap_ext, work_i32, tb_packed);
        return;
    }
    const int32_t NEG_INF = -1000000000;
    const size_t cols = (size_t)(m_win + 1);
    int32_t *m_prev = work_i32;
    int32_t *m_curr = work_i32 + cols;
    int32_t *i_prev = work_i32 + 2u * cols;
    int32_t *i_curr = work_i32 + 3u * cols;

    memset(m_prev, 0, cols * sizeof(int32_t));
    for (int32_t j = 0; j <= m_win; ++j) i_prev[j] = NEG_INF;
    memset(tb_packed, 0, cols);

    int32_t go_ext = gap_open + gap_ext;
    const __m256i vzero = _mm256_setzero_si256();
    const __m256i vgoe  = _mm256_set1_epi32(go_ext);
    const __m256i vge   = _mm256_set1_epi32(gap_ext);
    const __m256i vge2  = _mm256_set1_epi32(2 * gap_ext);
    const __m256i vge4  = _mm256_set1_epi32(4 * gap_ext);
    const __m256i v1 = _mm256_set1_epi32(1);
    const __m256i v2 = _mm256_set1_epi32(2);
    const __m256i v3 = _mm256_set1_epi32(3);
    const __m256i v4 = _mm256_set1_epi32(4);
    const __m256i v5 = _mm256_set1_epi32(5);
    const __m256i v8 = _mm256_set1_epi32(8);
    const __m256i v16 = _mm256_set1_epi32(16);

    for (int32_t ti = 0; ti < t_len; ++ti) {
        uint8_t a = seq[ti];
        if (a > (uint8_t)k_alpha) a = (uint8_t)k_alpha;
        const int32_t *row = emit_i32 + (size_t)a * (size_t)m_len;
        uint8_t *tb_row = tb_packed + (size_t)(ti + 1) * cols;

        m_curr[0] = 0;
        i_curr[0] = NEG_INF;
        tb_row[0] = 0;

        int32_t d_val = NEG_INF;
        int32_t prev_m = 0;
        int32_t j = 1;
        for (; j + 8 <= m_win + 1; j += 8) {
            __m256i mp  = _mm256_loadu_si256((const __m256i *)(const void *)(m_prev + j));
            __m256i ip  = _mm256_loadu_si256((const __m256i *)(const void *)(i_prev + j));
            __m256i mp1 = _mm256_loadu_si256((const __m256i *)(const void *)(m_prev + j - 1));
            __m256i ip1 = _mm256_loadu_si256((const __m256i *)(const void *)(i_prev + j - 1));
            __m256i em  = _mm256_loadu_si256((const __m256i *)(const void *)(row + j - 1));

            __m256i fmi = _mm256_sub_epi32(mp, vgoe);
            __m256i fii = _mm256_sub_epi32(ip, vge);
            __m256i m_tbi = _mm256_cmpgt_epi32(fii, fmi);
            __m256i iv = _mm256_max_epi32(fmi, fii);
            _mm256_storeu_si256((__m256i *)(void *)(i_curr + j), iv);
            __m256i tbi_bits = _mm256_and_si256(m_tbi, v8);

            /* diag: if ip1 > mp1 && ip1 > 0 -> (ip1, 2); else if mp1 > 0 -> (mp1, 1); else -> (0, 3) */
            __m256i mp1_gt0 = _mm256_cmpgt_epi32(mp1, vzero);
            __m256i ip1_gt0 = _mm256_cmpgt_epi32(ip1, vzero);
            __m256i ip1_gt_mp1 = _mm256_cmpgt_epi32(ip1, mp1);
            __m256i use_ip1 = _mm256_and_si256(ip1_gt0, ip1_gt_mp1);

            __m256i diag = _mm256_blendv_epi8(vzero, mp1, mp1_gt0);
            __m256i dsrc = _mm256_blendv_epi8(v3, v1, mp1_gt0);
            diag = _mm256_blendv_epi8(diag, ip1, use_ip1);
            dsrc = _mm256_blendv_epi8(dsrc, v2, use_ip1);

            __m256i match_sc = _mm256_add_epi32(diag, em);
            __m256i m_gt0 = _mm256_cmpgt_epi32(match_sc, vzero);
            __m256i sc = _mm256_blendv_epi8(vzero, match_sc, m_gt0);
            __m256i tbm = _mm256_blendv_epi8(vzero, dsrc, m_gt0);

            __m256i iv_gt = _mm256_cmpgt_epi32(iv, sc);
            sc = _mm256_blendv_epi8(sc, iv, iv_gt);
            tbm = _mm256_blendv_epi8(tbm, v4, iv_gt);

            __m256i tbd_bits = vzero;
            if (d_val <= gap_ext && prev_m <= go_ext && !_mm256_movemask_epi8(_mm256_cmpgt_epi32(sc, vgoe))) {
                d_val = NEG_INF;
                prev_m = 0;
            } else {
                __m256i sc_s1 = slli_1lane_i32_avx2(sc, prev_m);
                __m256i d = _mm256_sub_epi32(sc_s1, vgoe);
                int32_t d0_in = d_val - gap_ext;
                __m256i vd0 = _mm256_set_epi32(NEG_INF, NEG_INF, NEG_INF, NEG_INF, NEG_INF, NEG_INF, NEG_INF, d0_in);
                d = _mm256_max_epi32(d, vd0);
                d = _mm256_max_epi32(d, slli_1lane_i32_avx2(_mm256_sub_epi32(d, vge),  NEG_INF));
                d = _mm256_max_epi32(d, slli_2lane_i32_avx2(_mm256_sub_epi32(d, vge2), NEG_INF));
                d = _mm256_max_epi32(d, slli_4lane_i32_avx2(_mm256_sub_epi32(d, vge4), NEG_INF));

                __m256i d_gt = _mm256_cmpgt_epi32(d, sc);
                __m256i sc_new = _mm256_blendv_epi8(sc, d, d_gt);
                tbm = _mm256_blendv_epi8(tbm, v5, d_gt);

                /* Exact tbd: from_d_d > from_m_d using updated m_curr[k-1] and d[k-1] */
                __m256i d_prev = slli_1lane_i32_avx2(d, d_val);
                __m256i m_prev_s = slli_1lane_i32_avx2(sc_new, prev_m);
                __m256i m_tbd = _mm256_cmpgt_epi32(_mm256_sub_epi32(d_prev, vge), _mm256_sub_epi32(m_prev_s, vgoe));
                tbd_bits = _mm256_and_si256(m_tbd, v16);

                sc = sc_new;
                d_val = _mm256_extract_epi32(d, 7);
                prev_m = _mm256_extract_epi32(sc, 7);
            }

            _mm256_storeu_si256((__m256i *)(void *)(m_curr + j), sc);
            uint64_t packed = pack8_i32_to_u8_avx2(_mm256_or_si256(_mm256_or_si256(tbm, tbi_bits), tbd_bits));
            memcpy(tb_row + j, &packed, 8);
        }
        for (; j <= m_win; ++j) {
            int32_t from_m_i = m_prev[j] - go_ext;
            int32_t from_i_i = i_prev[j] - gap_ext;
            uint8_t tbi = (from_i_i > from_m_i) ? 1u : 0u;
            int32_t iv = tbi ? from_i_i : from_m_i;
            i_curr[j] = iv;

            int32_t mp1 = m_prev[j - 1];
            int32_t ip1 = i_prev[j - 1];
            int32_t diag;
            uint8_t diag_src;
            if (ip1 > mp1 && ip1 > 0) {
                diag = ip1; diag_src = 2u;
            } else if (mp1 > 0) {
                diag = mp1; diag_src = 1u;
            } else {
                diag = 0; diag_src = 3u;
            }
            int32_t match_sc = diag + row[j - 1];
            int32_t sc = 0;
            uint8_t tbm = 0u;
            if (match_sc > 0) { sc = match_sc; tbm = diag_src; }
            if (iv > sc) { sc = iv; tbm = 4u; }

            int32_t from_m_d = prev_m - go_ext;
            int32_t from_d_d = d_val - gap_ext;
            uint8_t tbd = (from_d_d > from_m_d) ? 1u : 0u;
            d_val = tbd ? from_d_d : from_m_d;
            if (d_val > sc) { sc = d_val; tbm = 5u; }

            m_curr[j] = sc;
            prev_m = sc;
            tb_row[j] = (uint8_t)(tbm | (tbi << 3) | (tbd << 4));
        }

        int32_t *tp = m_prev; m_prev = m_curr; m_curr = tp;
        tp = i_prev; i_prev = i_curr; i_curr = tp;
    }
}

__attribute__((target("avx512f,avx512bw")))
static void viterbi_tb_i32_avx512(
    const uint8_t *seq,
    int32_t t_len,
    const int32_t *emit_i32,
    int32_t m_len,
    int32_t m_win,
    int32_t k_alpha,
    int32_t gap_open,
    int32_t gap_ext,
    int32_t *work_i32,
    uint8_t *tb_packed
) {
    if (gap_open < 0 || gap_ext <= 0 || gap_ext >= 10000000) {
        viterbi_tb_i32_scalar(seq, t_len, emit_i32, m_len, m_win, k_alpha, gap_open, gap_ext, work_i32, tb_packed);
        return;
    }
    const int32_t NEG_INF = -1000000000;
    const size_t cols = (size_t)(m_win + 1);
    int32_t *m_prev = work_i32;
    int32_t *m_curr = work_i32 + cols;
    int32_t *i_prev = work_i32 + 2u * cols;
    int32_t *i_curr = work_i32 + 3u * cols;

    memset(m_prev, 0, cols * sizeof(int32_t));
    for (int32_t j = 0; j <= m_win; ++j) i_prev[j] = NEG_INF;
    memset(tb_packed, 0, cols);

    int32_t go_ext = gap_open + gap_ext;
    const __m512i vzero = _mm512_setzero_si512();
    const __m512i vneg  = _mm512_set1_epi32(NEG_INF);
    const __m512i vgoe  = _mm512_set1_epi32(go_ext);
    const __m512i vge   = _mm512_set1_epi32(gap_ext);
    const __m512i vge2  = _mm512_set1_epi32(2 * gap_ext);
    const __m512i vge4  = _mm512_set1_epi32(4 * gap_ext);
    const __m512i vge8  = _mm512_set1_epi32(8 * gap_ext);
    const __m512i idx_s1 = _mm512_set_epi32(14,13,12,11,10,9,8,7,6,5,4,3,2,1,0,0);
    const __m512i idx_s2 = _mm512_set_epi32(13,12,11,10,9,8,7,6,5,4,3,2,1,0,0,0);
    const __m512i idx_s4 = _mm512_set_epi32(11,10,9,8,7,6,5,4,3,2,1,0,0,0,0,0);
    const __m512i idx_s8 = _mm512_set_epi32(7,6,5,4,3,2,1,0,0,0,0,0,0,0,0,0);
    const __m512i v1 = _mm512_set1_epi32(1);
    const __m512i v2 = _mm512_set1_epi32(2);
    const __m512i v3 = _mm512_set1_epi32(3);
    const __m512i v4 = _mm512_set1_epi32(4);
    const __m512i v5 = _mm512_set1_epi32(5);
    const __m512i v8 = _mm512_set1_epi32(8);
    const __m512i v16 = _mm512_set1_epi32(16);

    for (int32_t ti = 0; ti < t_len; ++ti) {
        uint8_t a = seq[ti];
        if (a > (uint8_t)k_alpha) a = (uint8_t)k_alpha;
        const int32_t *row = emit_i32 + (size_t)a * (size_t)m_len;
        uint8_t *tb_row = tb_packed + (size_t)(ti + 1) * cols;

        m_curr[0] = 0;
        i_curr[0] = NEG_INF;
        tb_row[0] = 0;

        int32_t d_val = NEG_INF;
        int32_t prev_m = 0;
        int32_t j = 1;
        for (; j + 16 <= m_win + 1; j += 16) {
            __m512i mp  = _mm512_loadu_si512((const void *)(m_prev + j));
            __m512i ip  = _mm512_loadu_si512((const void *)(i_prev + j));
            __m512i mp1 = _mm512_loadu_si512((const void *)(m_prev + j - 1));
            __m512i ip1 = _mm512_loadu_si512((const void *)(i_prev + j - 1));
            __m512i em  = _mm512_loadu_si512((const void *)(row + j - 1));

            __m512i fmi = _mm512_sub_epi32(mp, vgoe);
            __m512i fii = _mm512_sub_epi32(ip, vge);
            __mmask16 m_tbi = _mm512_cmpgt_epi32_mask(fii, fmi);
            __m512i iv = _mm512_max_epi32(fmi, fii);
            _mm512_storeu_si512((void *)(i_curr + j), iv);
            __m512i tbi_bits = _mm512_maskz_mov_epi32(m_tbi, v8);

            __mmask16 mp1_gt0 = _mm512_cmpgt_epi32_mask(mp1, vzero);
            __mmask16 use_ip1 = _mm512_cmpgt_epi32_mask(ip1, vzero) & _mm512_cmpgt_epi32_mask(ip1, mp1);
            __m512i diag = _mm512_mask_mov_epi32(vzero, mp1_gt0, mp1);
            __m512i dsrc = _mm512_mask_mov_epi32(v3, mp1_gt0, v1);
            diag = _mm512_mask_mov_epi32(diag, use_ip1, ip1);
            dsrc = _mm512_mask_mov_epi32(dsrc, use_ip1, v2);

            __m512i match_sc = _mm512_add_epi32(diag, em);
            __mmask16 m_gt0 = _mm512_cmpgt_epi32_mask(match_sc, vzero);
            __m512i sc = _mm512_mask_mov_epi32(vzero, m_gt0, match_sc);
            __m512i tbm = _mm512_mask_mov_epi32(vzero, m_gt0, dsrc);

            __mmask16 iv_gt = _mm512_cmpgt_epi32_mask(iv, sc);
            sc = _mm512_mask_mov_epi32(sc, iv_gt, iv);
            tbm = _mm512_mask_mov_epi32(tbm, iv_gt, v4);

            __m512i tbd_bits = vzero;
            if (d_val <= gap_ext && prev_m <= go_ext && !_mm512_cmpgt_epi32_mask(sc, vgoe)) {
                d_val = NEG_INF;
                prev_m = 0;
            } else {
                __m512i sc_s1 = _mm512_mask_permutexvar_epi32(_mm512_set1_epi32(prev_m), 0xFFFEu, idx_s1, sc);
                __m512i d = _mm512_sub_epi32(sc_s1, vgoe);
                int32_t d0_in = d_val - gap_ext;
                d = _mm512_mask_max_epi32(d, 0x0001u, d, _mm512_set1_epi32(d0_in));
                d = _mm512_max_epi32(d, _mm512_mask_permutexvar_epi32(vneg, 0xFFFEu, idx_s1, _mm512_sub_epi32(d, vge)));
                d = _mm512_max_epi32(d, _mm512_mask_permutexvar_epi32(vneg, 0xFFFCu, idx_s2, _mm512_sub_epi32(d, vge2)));
                d = _mm512_max_epi32(d, _mm512_mask_permutexvar_epi32(vneg, 0xFFF0u, idx_s4, _mm512_sub_epi32(d, vge4)));
                d = _mm512_max_epi32(d, _mm512_mask_permutexvar_epi32(vneg, 0xFF00u, idx_s8, _mm512_sub_epi32(d, vge8)));

                __mmask16 d_gt = _mm512_cmpgt_epi32_mask(d, sc);
                __m512i sc_new = _mm512_mask_mov_epi32(sc, d_gt, d);
                tbm = _mm512_mask_mov_epi32(tbm, d_gt, v5);

                __m512i d_prev = _mm512_mask_permutexvar_epi32(_mm512_set1_epi32(d_val), 0xFFFEu, idx_s1, d);
                __m512i m_prev_s = _mm512_mask_permutexvar_epi32(_mm512_set1_epi32(prev_m), 0xFFFEu, idx_s1, sc_new);
                __mmask16 m_tbd = _mm512_cmpgt_epi32_mask(_mm512_sub_epi32(d_prev, vge), _mm512_sub_epi32(m_prev_s, vgoe));
                tbd_bits = _mm512_maskz_mov_epi32(m_tbd, v16);

                sc = sc_new;
                __m128i d_top = _mm512_extracti32x4_epi32(d, 3);
                __m128i s_top = _mm512_extracti32x4_epi32(sc, 3);
                d_val = _mm_extract_epi32(d_top, 3);
                prev_m = _mm_extract_epi32(s_top, 3);
            }

            _mm512_storeu_si512((void *)(m_curr + j), sc);
            __m512i tbv = _mm512_or_si512(_mm512_or_si512(tbm, tbi_bits), tbd_bits);
            __m128i tb16 = _mm512_cvtepi32_epi8(tbv);
            _mm_storeu_si128((__m128i *)(void *)(tb_row + j), tb16);
        }
        for (; j <= m_win; ++j) {
            int32_t from_m_i = m_prev[j] - go_ext;
            int32_t from_i_i = i_prev[j] - gap_ext;
            uint8_t tbi = (from_i_i > from_m_i) ? 1u : 0u;
            int32_t iv = tbi ? from_i_i : from_m_i;
            i_curr[j] = iv;

            int32_t mp1 = m_prev[j - 1];
            int32_t ip1 = i_prev[j - 1];
            int32_t diag;
            uint8_t diag_src;
            if (ip1 > mp1 && ip1 > 0) {
                diag = ip1; diag_src = 2u;
            } else if (mp1 > 0) {
                diag = mp1; diag_src = 1u;
            } else {
                diag = 0; diag_src = 3u;
            }
            int32_t match_sc = diag + row[j - 1];
            int32_t sc = 0;
            uint8_t tbm = 0u;
            if (match_sc > 0) { sc = match_sc; tbm = diag_src; }
            if (iv > sc) { sc = iv; tbm = 4u; }

            int32_t from_m_d = prev_m - go_ext;
            int32_t from_d_d = d_val - gap_ext;
            uint8_t tbd = (from_d_d > from_m_d) ? 1u : 0u;
            d_val = tbd ? from_d_d : from_m_d;
            if (d_val > sc) { sc = d_val; tbm = 5u; }

            m_curr[j] = sc;
            prev_m = sc;
            tb_row[j] = (uint8_t)(tbm | (tbi << 3) | (tbd << 4));
        }

        int32_t *tp = m_prev; m_prev = m_curr; m_curr = tp;
        tp = i_prev; i_prev = i_curr; i_curr = tp;
    }
}
#endif

void phmmer_viterbi_tb_i32(
    const uint8_t *seq,
    int32_t t_len,
    const int32_t *emit_i32,
    int32_t m_len,
    int32_t m_win,
    int32_t k_alpha,
    int32_t gap_open,
    int32_t gap_ext,
    int32_t *work_i32,
    uint8_t *tb_packed,
    int32_t simd_level
) {
    if (t_len <= 0 || m_win <= 0 || m_len <= 0) return;
    int level = phmmer_resolve_simd(simd_level);
#if defined(__x86_64__) || defined(_M_X64)
    if (level == PHMMER_SIMD_AVX512) {
        viterbi_tb_i32_avx512(seq, t_len, emit_i32, m_len, m_win, k_alpha, gap_open, gap_ext, work_i32, tb_packed);
        return;
    }
    if (level == PHMMER_SIMD_AVX2) {
        viterbi_tb_i32_avx2(seq, t_len, emit_i32, m_len, m_win, k_alpha, gap_open, gap_ext, work_i32, tb_packed);
        return;
    }
#endif
    viterbi_tb_i32_scalar(seq, t_len, emit_i32, m_len, m_win, k_alpha, gap_open, gap_ext, work_i32, tb_packed);
}
