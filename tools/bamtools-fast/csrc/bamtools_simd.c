#include "bamtools_simd.h"

#include <string.h>

#if defined(__x86_64__) || defined(_M_X64)
#include <cpuid.h>
#include <immintrin.h>

static uint64_t bt_xgetbv0(void) {
    uint32_t eax, edx;
    __asm__ volatile("xgetbv" : "=a"(eax), "=d"(edx) : "c"(0));
    return ((uint64_t)edx << 32) | eax;
}

int bt_simd_detect(void) {
    unsigned int eax, ebx, ecx, edx;
    if (!__get_cpuid(1, &eax, &ebx, &ecx, &edx)) {
        return BT_SIMD_SCALAR;
    }
    int osxsave = (ecx & (1u << 27)) != 0;
    int avx = (ecx & (1u << 28)) != 0;
    if (!osxsave || !avx) {
        return BT_SIMD_SCALAR;
    }
    uint64_t xcr0 = bt_xgetbv0();
    int avx_os = (xcr0 & 0x6u) == 0x6u;
    if (!avx_os) {
        return BT_SIMD_SCALAR;
    }
    unsigned int max_leaf = __get_cpuid_max(0, NULL);
    if (max_leaf >= 7) {
        __cpuid_count(7, 0, eax, ebx, ecx, edx);
        int has_avx2 = (ebx & (1u << 5)) != 0;
        int has_avx512f = (ebx & (1u << 16)) != 0;
        int has_avx512bw = (ebx & (1u << 30)) != 0;
        int has_avx512vl = (ebx & (1u << 31)) != 0;
        int avx512_os = (xcr0 & 0xE6u) == 0xE6u;
        if (avx512_os && has_avx512f && has_avx512bw && has_avx512vl) {
            return BT_SIMD_AVX512;
        }
        if (has_avx2) {
            return BT_SIMD_AVX2;
        }
    }
    return BT_SIMD_SCALAR;
}
#else
int bt_simd_detect(void) {
    return BT_SIMD_SCALAR;
}
#endif

static const char BT_SEQ_LUT[16] = "=ACMGRSVTWYHKDBN";

static void bt_stats_scalar(
    const uint16_t *flags,
    const uint8_t *mapqs,
    size_t n,
    uint64_t out[16]
) {
    uint64_t mapped = 0, fwd = 0, rev = 0, qcfail = 0, dup = 0;
    uint64_t paired = 0, proper = 0, both_mapped = 0;
    uint64_t first = 0, second = 0, singletons = 0;
    uint64_t mapq_sum = 0, secondary = 0, supp = 0;

    for (size_t i = 0; i < n; ++i) {
        uint16_t f = flags[i];
        int is_paired = (f & 0x0001u) != 0;
        int is_proper = (f & 0x0002u) != 0;
        int is_unmap  = (f & 0x0004u) != 0;
        int is_munmap = (f & 0x0008u) != 0;
        int is_rev    = (f & 0x0010u) != 0;
        int is_first  = (f & 0x0040u) != 0;
        int is_second = (f & 0x0080u) != 0;
        int is_sec    = (f & 0x0100u) != 0;
        int is_qc     = (f & 0x0200u) != 0;
        int is_dup    = (f & 0x0400u) != 0;
        int is_supp   = (f & 0x0800u) != 0;

        if (!is_unmap) {
            mapped++;
        }
        if (is_rev) rev++; else fwd++;
        if (is_qc) qcfail++;
        if (is_dup) dup++;
        if (is_sec) secondary++;
        if (is_supp) supp++;
        if (is_paired) {
            paired++;
            if (is_proper) proper++;
            if (!is_unmap && !is_munmap) both_mapped++;
            if (!is_unmap && is_munmap) singletons++;
            if (is_first) first++;
            if (is_second) second++;
        }
        mapq_sum += mapqs[i];
    }

    out[0]  += n;
    out[1]  += mapped;
    out[2]  += fwd;
    out[3]  += rev;
    out[4]  += qcfail;
    out[5]  += dup;
    out[6]  += paired;
    out[7]  += proper;
    out[8]  += both_mapped;
    out[9]  += first;
    out[10] += second;
    out[11] += singletons;
    out[12] += mapq_sum;
    out[13] += secondary;
    out[14] += supp;
}

static void bt_filter_scalar(
    const uint16_t *flags,
    const uint8_t *mapqs,
    size_t n,
    uint16_t req_bits,
    uint16_t exc_bits,
    uint8_t min_mapq,
    uint8_t max_mapq,
    uint8_t exact_mode,
    uint16_t exact_flag,
    uint8_t *out_mask
) {
    for (size_t i = 0; i < n; ++i) {
        uint16_t f = flags[i];
        uint8_t q = mapqs[i];
        uint8_t ok = 1;
        if (exact_mode && f != exact_flag) ok = 0;
        if ((f & req_bits) != req_bits) ok = 0;
        if ((f & exc_bits) != 0) ok = 0;
        if (q < min_mapq || q > max_mapq) ok = 0;
        out_mask[i] = ok;
    }
}

static void bt_decode_seq_scalar(const uint8_t *packed, size_t len, uint8_t *out) {
    size_t full = len >> 1;
    for (size_t i = 0; i < full; ++i) {
        uint8_t b = packed[i];
        out[2 * i]     = (uint8_t)BT_SEQ_LUT[b >> 4];
        out[2 * i + 1] = (uint8_t)BT_SEQ_LUT[b & 0x0Fu];
    }
    if (len & 1u) {
        uint8_t b = packed[full];
        out[len - 1] = (uint8_t)BT_SEQ_LUT[b >> 4];
    }
}

static void bt_encode_qual_scalar(const uint8_t *qual, size_t len, uint8_t *out) {
    for (size_t i = 0; i < len; ++i) {
        out[i] = (uint8_t)(qual[i] + 33u);
    }
}

#if defined(__x86_64__) || defined(_M_X64)

__attribute__((target("avx2")))
static void bt_stats_avx2(
    const uint16_t *flags,
    const uint8_t *mapqs,
    size_t n,
    uint64_t out[16]
) {
    uint64_t mapped = 0, fwd = 0, rev = 0, qcfail = 0, dup = 0;
    uint64_t paired = 0, proper = 0, both_mapped = 0;
    uint64_t first = 0, second = 0, singletons = 0;
    uint64_t mapq_sum = 0, secondary = 0, supp = 0;

    const __m256i v_zero = _mm256_setzero_si256();
    const __m256i v_pair = _mm256_set1_epi16(0x0001);
    const __m256i v_prop = _mm256_set1_epi16(0x0002);
    const __m256i v_unmp = _mm256_set1_epi16(0x0004);
    const __m256i v_munm = _mm256_set1_epi16(0x0008);
    const __m256i v_rev  = _mm256_set1_epi16(0x0010);
    const __m256i v_fst  = _mm256_set1_epi16(0x0040);
    const __m256i v_snd  = _mm256_set1_epi16(0x0080);
    const __m256i v_sec  = _mm256_set1_epi16(0x0100);
    const __m256i v_qc   = _mm256_set1_epi16(0x0200);
    const __m256i v_dup  = _mm256_set1_epi16(0x0400);
    const __m256i v_supp = _mm256_set1_epi16(0x0800);

    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        __m256i f = _mm256_loadu_si256((const __m256i *)(flags + i));
        __m256i m_unmap = _mm256_cmpeq_epi16(_mm256_and_si256(f, v_unmp), v_zero); // all-1 if mapped
        __m256i m_pair  = _mm256_cmpgt_epi16(_mm256_and_si256(f, v_pair), v_zero);
        __m256i m_rev   = _mm256_cmpgt_epi16(_mm256_and_si256(f, v_rev), v_zero);
        __m256i m_munm  = _mm256_cmpgt_epi16(_mm256_and_si256(f, v_munm), v_zero);
        __m256i m_prop  = _mm256_cmpgt_epi16(_mm256_and_si256(f, v_prop), v_zero);
        __m256i m_fst   = _mm256_cmpgt_epi16(_mm256_and_si256(f, v_fst), v_zero);
        __m256i m_snd   = _mm256_cmpgt_epi16(_mm256_and_si256(f, v_snd), v_zero);
        __m256i m_sec   = _mm256_cmpgt_epi16(_mm256_and_si256(f, v_sec), v_zero);
        __m256i m_qc    = _mm256_cmpgt_epi16(_mm256_and_si256(f, v_qc), v_zero);
        __m256i m_dup   = _mm256_cmpgt_epi16(_mm256_and_si256(f, v_dup), v_zero);
        __m256i m_supp  = _mm256_cmpgt_epi16(_mm256_and_si256(f, v_supp), v_zero);

        uint32_t bm_map = (uint32_t)_mm256_movemask_epi8(m_unmap);
        uint32_t bm_rev = (uint32_t)_mm256_movemask_epi8(m_rev);
        uint32_t bm_fwd = ~bm_rev;
        uint32_t bm_pr  = (uint32_t)_mm256_movemask_epi8(m_pair);
        uint32_t bm_pp  = (uint32_t)_mm256_movemask_epi8(_mm256_and_si256(m_pair, m_prop));
        uint32_t bm_bm  = (uint32_t)_mm256_movemask_epi8(_mm256_andnot_si256(m_munm, _mm256_and_si256(m_pair, m_unmap)));
        uint32_t bm_sgl = (uint32_t)_mm256_movemask_epi8(_mm256_and_si256(m_munm, _mm256_and_si256(m_pair, m_unmap)));
        uint32_t bm_fst = (uint32_t)_mm256_movemask_epi8(_mm256_and_si256(m_pair, m_fst));
        uint32_t bm_snd = (uint32_t)_mm256_movemask_epi8(_mm256_and_si256(m_pair, m_snd));
        uint32_t bm_sec = (uint32_t)_mm256_movemask_epi8(m_sec);
        uint32_t bm_qc  = (uint32_t)_mm256_movemask_epi8(m_qc);
        uint32_t bm_dup = (uint32_t)_mm256_movemask_epi8(m_dup);
        uint32_t bm_sup = (uint32_t)_mm256_movemask_epi8(m_supp);

        mapped      += (uint64_t)(__builtin_popcount(bm_map) >> 1);
        fwd         += (uint64_t)(__builtin_popcount(bm_fwd) >> 1);
        rev         += (uint64_t)(__builtin_popcount(bm_rev) >> 1);
        paired      += (uint64_t)(__builtin_popcount(bm_pr) >> 1);
        proper      += (uint64_t)(__builtin_popcount(bm_pp) >> 1);
        both_mapped += (uint64_t)(__builtin_popcount(bm_bm) >> 1);
        singletons  += (uint64_t)(__builtin_popcount(bm_sgl) >> 1);
        first       += (uint64_t)(__builtin_popcount(bm_fst) >> 1);
        second      += (uint64_t)(__builtin_popcount(bm_snd) >> 1);
        secondary   += (uint64_t)(__builtin_popcount(bm_sec) >> 1);
        qcfail      += (uint64_t)(__builtin_popcount(bm_qc) >> 1);
        dup         += (uint64_t)(__builtin_popcount(bm_dup) >> 1);
        supp        += (uint64_t)(__builtin_popcount(bm_sup) >> 1);

        __m128i q = _mm_loadu_si128((const __m128i *)(mapqs + i));
        __m128i s = _mm_sad_epu8(q, _mm_setzero_si128());
        mapq_sum += (uint64_t)_mm_extract_epi64(s, 0) + (uint64_t)_mm_extract_epi64(s, 1);
    }

    out[0]  += i;
    out[1]  += mapped;
    out[2]  += fwd;
    out[3]  += rev;
    out[4]  += qcfail;
    out[5]  += dup;
    out[6]  += paired;
    out[7]  += proper;
    out[8]  += both_mapped;
    out[9]  += first;
    out[10] += second;
    out[11] += singletons;
    out[12] += mapq_sum;
    out[13] += secondary;
    out[14] += supp;

    if (i < n) {
        bt_stats_scalar(flags + i, mapqs + i, n - i, out);
    }
}

__attribute__((target("avx512f,avx512bw,avx512vl")))
static void bt_stats_avx512(
    const uint16_t *flags,
    const uint8_t *mapqs,
    size_t n,
    uint64_t out[16]
) {
    uint64_t mapped = 0, fwd = 0, rev = 0, qcfail = 0, dup = 0;
    uint64_t paired = 0, proper = 0, both_mapped = 0;
    uint64_t first = 0, second = 0, singletons = 0;
    uint64_t mapq_sum = 0, secondary = 0, supp = 0;

    const __m512i v_zero = _mm512_setzero_si512();
    const __m512i v_pair = _mm512_set1_epi16(0x0001);
    const __m512i v_prop = _mm512_set1_epi16(0x0002);
    const __m512i v_unmp = _mm512_set1_epi16(0x0004);
    const __m512i v_munm = _mm512_set1_epi16(0x0008);
    const __m512i v_rev  = _mm512_set1_epi16(0x0010);
    const __m512i v_fst  = _mm512_set1_epi16(0x0040);
    const __m512i v_snd  = _mm512_set1_epi16(0x0080);
    const __m512i v_sec  = _mm512_set1_epi16(0x0100);
    const __m512i v_qc   = _mm512_set1_epi16(0x0200);
    const __m512i v_dup  = _mm512_set1_epi16(0x0400);
    const __m512i v_supp = _mm512_set1_epi16(0x0800);

    size_t i = 0;
    for (; i + 32 <= n; i += 32) {
        __m512i f = _mm512_loadu_si512((const void *)(flags + i));
        __mmask32 k_map  = _mm512_cmpeq_epu16_mask(_mm512_and_si512(f, v_unmp), v_zero);
        __mmask32 k_pair = _mm512_cmpneq_epu16_mask(_mm512_and_si512(f, v_pair), v_zero);
        __mmask32 k_prop = _mm512_cmpneq_epu16_mask(_mm512_and_si512(f, v_prop), v_zero);
        __mmask32 k_munm = _mm512_cmpneq_epu16_mask(_mm512_and_si512(f, v_munm), v_zero);
        __mmask32 k_rev  = _mm512_cmpneq_epu16_mask(_mm512_and_si512(f, v_rev), v_zero);
        __mmask32 k_fst  = _mm512_cmpneq_epu16_mask(_mm512_and_si512(f, v_fst), v_zero);
        __mmask32 k_snd  = _mm512_cmpneq_epu16_mask(_mm512_and_si512(f, v_snd), v_zero);
        __mmask32 k_sec  = _mm512_cmpneq_epu16_mask(_mm512_and_si512(f, v_sec), v_zero);
        __mmask32 k_qc   = _mm512_cmpneq_epu16_mask(_mm512_and_si512(f, v_qc), v_zero);
        __mmask32 k_dup  = _mm512_cmpneq_epu16_mask(_mm512_and_si512(f, v_dup), v_zero);
        __mmask32 k_supp = _mm512_cmpneq_epu16_mask(_mm512_and_si512(f, v_supp), v_zero);

        mapped      += (uint64_t)__builtin_popcount(k_map);
        rev         += (uint64_t)__builtin_popcount(k_rev);
        fwd         += (uint64_t)__builtin_popcount(~k_rev);
        paired      += (uint64_t)__builtin_popcount(k_pair);
        proper      += (uint64_t)__builtin_popcount(k_pair & k_prop);
        both_mapped += (uint64_t)__builtin_popcount(k_pair & k_map & ~k_munm);
        singletons  += (uint64_t)__builtin_popcount(k_pair & k_map & k_munm);
        first       += (uint64_t)__builtin_popcount(k_pair & k_fst);
        second      += (uint64_t)__builtin_popcount(k_pair & k_snd);
        secondary   += (uint64_t)__builtin_popcount(k_sec);
        qcfail      += (uint64_t)__builtin_popcount(k_qc);
        dup         += (uint64_t)__builtin_popcount(k_dup);
        supp        += (uint64_t)__builtin_popcount(k_supp);

        __m256i q = _mm256_loadu_si256((const __m256i *)(mapqs + i));
        __m256i s = _mm256_sad_epu8(q, _mm256_setzero_si256());
        mapq_sum += (uint64_t)_mm256_extract_epi64(s, 0)
                  + (uint64_t)_mm256_extract_epi64(s, 1)
                  + (uint64_t)_mm256_extract_epi64(s, 2)
                  + (uint64_t)_mm256_extract_epi64(s, 3);
    }

    out[0]  += i;
    out[1]  += mapped;
    out[2]  += fwd;
    out[3]  += rev;
    out[4]  += qcfail;
    out[5]  += dup;
    out[6]  += paired;
    out[7]  += proper;
    out[8]  += both_mapped;
    out[9]  += first;
    out[10] += second;
    out[11] += singletons;
    out[12] += mapq_sum;
    out[13] += secondary;
    out[14] += supp;

    if (i < n) {
        bt_stats_scalar(flags + i, mapqs + i, n - i, out);
    }
}

__attribute__((target("avx2")))
static void bt_filter_avx2(
    const uint16_t *flags,
    const uint8_t *mapqs,
    size_t n,
    uint16_t req_bits,
    uint16_t exc_bits,
    uint8_t min_mapq,
    uint8_t max_mapq,
    uint8_t exact_mode,
    uint16_t exact_flag,
    uint8_t *out_mask
) {
    const __m256i v_zero = _mm256_setzero_si256();
    const __m256i v_req  = _mm256_set1_epi16((int16_t)req_bits);
    const __m256i v_exc  = _mm256_set1_epi16((int16_t)exc_bits);
    const __m256i v_exf  = _mm256_set1_epi16((int16_t)exact_flag);
    const __m256i v_minq = _mm256_set1_epi16((int16_t)min_mapq);
    const __m256i v_maxq = _mm256_set1_epi16((int16_t)max_mapq);
    const __m256i v_one  = _mm256_set1_epi16(1);

    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        __m256i f = _mm256_loadu_si256((const __m256i *)(flags + i));
        __m128i q8 = _mm_loadu_si128((const __m128i *)(mapqs + i));
        __m256i q = _mm256_cvtepu8_epi16(q8);

        __m256i ok = _mm256_cmpeq_epi16(_mm256_and_si256(f, v_req), v_req);
        ok = _mm256_and_si256(ok, _mm256_cmpeq_epi16(_mm256_and_si256(f, v_exc), v_zero));
        if (exact_mode) {
            ok = _mm256_and_si256(ok, _mm256_cmpeq_epi16(f, v_exf));
        }
        __m256i ge_min = _mm256_cmpeq_epi16(_mm256_min_epu16(q, v_minq), v_minq);
        __m256i le_max = _mm256_cmpeq_epi16(_mm256_max_epu16(q, v_maxq), v_maxq);
        ok = _mm256_and_si256(ok, _mm256_and_si256(ge_min, le_max));

        __m256i res16 = _mm256_and_si256(ok, v_one);
        __m128i lo = _mm256_castsi256_si128(res16);
        __m128i hi = _mm256_extracti128_si256(res16, 1);
        __m128i packed = _mm_packus_epi16(lo, hi);
        _mm_storeu_si128((__m128i *)(out_mask + i), packed);
    }

    if (i < n) {
        bt_filter_scalar(flags + i, mapqs + i, n - i, req_bits, exc_bits,
                         min_mapq, max_mapq, exact_mode, exact_flag, out_mask + i);
    }
}

__attribute__((target("avx512f,avx512bw,avx512vl")))
static void bt_filter_avx512(
    const uint16_t *flags,
    const uint8_t *mapqs,
    size_t n,
    uint16_t req_bits,
    uint16_t exc_bits,
    uint8_t min_mapq,
    uint8_t max_mapq,
    uint8_t exact_mode,
    uint16_t exact_flag,
    uint8_t *out_mask
) {
    const __m512i v_zero = _mm512_setzero_si512();
    const __m512i v_req  = _mm512_set1_epi16((int16_t)req_bits);
    const __m512i v_exc  = _mm512_set1_epi16((int16_t)exc_bits);
    const __m512i v_exf  = _mm512_set1_epi16((int16_t)exact_flag);
    const __m256i v_minq = _mm256_set1_epi8((int8_t)min_mapq);
    const __m256i v_maxq = _mm256_set1_epi8((int8_t)max_mapq);

    size_t i = 0;
    for (; i + 32 <= n; i += 32) {
        __m512i f = _mm512_loadu_si512((const void *)(flags + i));
        __m256i q = _mm256_loadu_si256((const __m256i *)(mapqs + i));

        __mmask32 k = _mm512_cmpeq_epu16_mask(_mm512_and_si512(f, v_req), v_req);
        k &= _mm512_cmpeq_epu16_mask(_mm512_and_si512(f, v_exc), v_zero);
        if (exact_mode) {
            k &= _mm512_cmpeq_epu16_mask(f, v_exf);
        }
        k &= _mm256_cmpge_epu8_mask(q, v_minq);
        k &= _mm256_cmple_epu8_mask(q, v_maxq);

        __m256i out = _mm256_maskz_set1_epi8(k, 1);
        _mm256_storeu_si256((__m256i *)(out_mask + i), out);
    }

    if (i < n) {
        bt_filter_scalar(flags + i, mapqs + i, n - i, req_bits, exc_bits,
                         min_mapq, max_mapq, exact_mode, exact_flag, out_mask + i);
    }
}

__attribute__((target("avx2")))
static void bt_decode_seq_avx2(const uint8_t *packed, size_t len, uint8_t *out) {
    const __m256i lut = _mm256_broadcastsi128_si256(
        _mm_loadu_si128((const __m128i *)BT_SEQ_LUT)
    );
    const __m256i mask0f = _mm256_set1_epi8(0x0F);

    size_t i = 0;
    while (i + 64 <= len) {
        __m256i b = _mm256_loadu_si256((const __m256i *)(packed + (i >> 1)));
        __m256i hi = _mm256_and_si256(_mm256_srli_epi16(b, 4), mask0f);
        __m256i lo = _mm256_and_si256(b, mask0f);
        __m256i c_hi = _mm256_shuffle_epi8(lut, hi);
        __m256i c_lo = _mm256_shuffle_epi8(lut, lo);

        __m256i p0 = _mm256_unpacklo_epi8(c_hi, c_lo);
        __m256i p1 = _mm256_unpackhi_epi8(c_hi, c_lo);
        __m256i o0 = _mm256_permute2x128_si256(p0, p1, 0x20);
        __m256i o1 = _mm256_permute2x128_si256(p0, p1, 0x31);
        _mm256_storeu_si256((__m256i *)(out + i), o0);
        _mm256_storeu_si256((__m256i *)(out + i + 32), o1);
        i += 64;
    }
    if (i < len) {
        bt_decode_seq_scalar(packed + (i >> 1), len - i, out + i);
    }
}

__attribute__((target("avx512f,avx512bw,avx512vl")))
static void bt_decode_seq_avx512(const uint8_t *packed, size_t len, uint8_t *out) {
    const __m512i lut = _mm512_broadcast_i32x4(
        _mm_loadu_si128((const __m128i *)BT_SEQ_LUT)
    );
    const __m512i mask0f = _mm512_set1_epi8(0x0F);

    size_t i = 0;
    while (i + 128 <= len) {
        __m512i b = _mm512_loadu_si512((const void *)(packed + (i >> 1)));
        __m512i hi = _mm512_and_si512(_mm512_srli_epi16(b, 4), mask0f);
        __m512i lo = _mm512_and_si512(b, mask0f);
        __m512i c_hi = _mm512_shuffle_epi8(lut, hi);
        __m512i c_lo = _mm512_shuffle_epi8(lut, lo);

        __m512i p0 = _mm512_unpacklo_epi8(c_hi, c_lo);
        __m512i p1 = _mm512_unpackhi_epi8(c_hi, c_lo);
        // 128-bit lanes are interleaved in p0/p1: [0,2,4,6] and [1,3,5,7]
        static const int64_t IDX0_DATA[8] = {0, 1, 8, 9, 2, 3, 10, 11};
        static const int64_t IDX1_DATA[8] = {4, 5, 12, 13, 6, 7, 14, 15};
        const void *p_idx0 = IDX0_DATA;
        const void *p_idx1 = IDX1_DATA;
        __asm__ volatile("" : "+r"(p_idx0), "+r"(p_idx1));
        __m512i idx0 = _mm512_loadu_si512(p_idx0);
        __m512i idx1 = _mm512_loadu_si512(p_idx1);
        __m512i o0 = _mm512_permutex2var_epi64(p0, idx0, p1);
        __m512i o1 = _mm512_permutex2var_epi64(p0, idx1, p1);
        _mm512_storeu_si512((void *)(out + i), o0);
        _mm512_storeu_si512((void *)(out + i + 64), o1);
        i += 128;
    }
    if (i < len) {
        bt_decode_seq_scalar(packed + (i >> 1), len - i, out + i);
    }
}

__attribute__((target("avx2")))
static void bt_encode_qual_avx2(const uint8_t *qual, size_t len, uint8_t *out) {
    const __m256i v33 = _mm256_set1_epi8(33);
    size_t i = 0;
    for (; i + 32 <= len; i += 32) {
        __m256i q = _mm256_loadu_si256((const __m256i *)(qual + i));
        _mm256_storeu_si256((__m256i *)(out + i), _mm256_add_epi8(q, v33));
    }
    for (; i < len; ++i) {
        out[i] = (uint8_t)(qual[i] + 33u);
    }
}

__attribute__((target("avx512f,avx512bw,avx512vl")))
static void bt_encode_qual_avx512(const uint8_t *qual, size_t len, uint8_t *out) {
    const __m512i v33 = _mm512_set1_epi8(33);
    size_t i = 0;
    for (; i + 64 <= len; i += 64) {
        __m512i q = _mm512_loadu_si512((const void *)(qual + i));
        _mm512_storeu_si512((void *)(out + i), _mm512_add_epi8(q, v33));
    }
    for (; i < len; ++i) {
        out[i] = (uint8_t)(qual[i] + 33u);
    }
}

#endif

void bt_simd_stats_batch(
    const uint16_t *flags,
    const uint8_t *mapqs,
    size_t n,
    uint64_t out[16],
    int level
) {
#if defined(__x86_64__) || defined(_M_X64)
    if (level == BT_SIMD_AVX512) {
        bt_stats_avx512(flags, mapqs, n, out);
        return;
    }
    if (level == BT_SIMD_AVX2) {
        bt_stats_avx2(flags, mapqs, n, out);
        return;
    }
#else
    (void)level;
#endif
    bt_stats_scalar(flags, mapqs, n, out);
}

void bt_simd_filter_batch(
    const uint16_t *flags,
    const uint8_t *mapqs,
    size_t n,
    uint16_t req_bits,
    uint16_t exc_bits,
    uint8_t min_mapq,
    uint8_t max_mapq,
    uint8_t exact_mode,
    uint16_t exact_flag,
    uint8_t *out_mask,
    int level
) {
#if defined(__x86_64__) || defined(_M_X64)
    if (level == BT_SIMD_AVX512) {
        bt_filter_avx512(flags, mapqs, n, req_bits, exc_bits,
                         min_mapq, max_mapq, exact_mode, exact_flag, out_mask);
        return;
    }
    if (level == BT_SIMD_AVX2) {
        bt_filter_avx2(flags, mapqs, n, req_bits, exc_bits,
                       min_mapq, max_mapq, exact_mode, exact_flag, out_mask);
        return;
    }
#else
    (void)level;
#endif
    bt_filter_scalar(flags, mapqs, n, req_bits, exc_bits,
                     min_mapq, max_mapq, exact_mode, exact_flag, out_mask);
}

void bt_simd_decode_seq(const uint8_t *packed, size_t len, uint8_t *out, int level) {
#if defined(__x86_64__) || defined(_M_X64)
    if (level == BT_SIMD_AVX512) {
        bt_decode_seq_avx512(packed, len, out);
        return;
    }
    if (level == BT_SIMD_AVX2) {
        bt_decode_seq_avx2(packed, len, out);
        return;
    }
#else
    (void)level;
#endif
    bt_decode_seq_scalar(packed, len, out);
}

void bt_simd_encode_qual(const uint8_t *qual, size_t len, uint8_t *out, int level) {
#if defined(__x86_64__) || defined(_M_X64)
    if (level == BT_SIMD_AVX512) {
        bt_encode_qual_avx512(qual, len, out);
        return;
    }
    if (level == BT_SIMD_AVX2) {
        bt_encode_qual_avx2(qual, len, out);
        return;
    }
#else
    (void)level;
#endif
    bt_encode_qual_scalar(qual, len, out);
}

/* Slicing-by-8 IEEE CRC32 (ISO 3309 / RFC 1952) */
static uint32_t bt_crc32_tables[8][256];
static int bt_crc32_init_done = 0;

static void bt_crc32_init(void) {
    if (bt_crc32_init_done) return;
    for (uint32_t i = 0; i < 256; ++i) {
        uint32_t c = i;
        for (int j = 0; j < 8; ++j) {
            c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
        }
        bt_crc32_tables[0][i] = c;
    }
    for (int t = 1; t < 8; ++t) {
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = bt_crc32_tables[t - 1][i];
            bt_crc32_tables[t][i] = (c >> 8) ^ bt_crc32_tables[0][c & 0xFFu];
        }
    }
    bt_crc32_init_done = 1;
}

uint32_t bt_crc32(uint32_t crc, const uint8_t *buf, size_t len) {
    bt_crc32_init();
    uint32_t c = ~crc;
    while (len >= 8) {
        uint32_t lo, hi;
        memcpy(&lo, buf, 4);
        memcpy(&hi, buf + 4, 4);
        lo ^= c;
        c = bt_crc32_tables[7][lo & 0xFFu]
          ^ bt_crc32_tables[6][(lo >> 8) & 0xFFu]
          ^ bt_crc32_tables[5][(lo >> 16) & 0xFFu]
          ^ bt_crc32_tables[4][(lo >> 24) & 0xFFu]
          ^ bt_crc32_tables[3][hi & 0xFFu]
          ^ bt_crc32_tables[2][(hi >> 8) & 0xFFu]
          ^ bt_crc32_tables[1][(hi >> 16) & 0xFFu]
          ^ bt_crc32_tables[0][(hi >> 24) & 0xFFu];
        buf += 8;
        len -= 8;
    }
    while (len > 0) {
        c = (c >> 8) ^ bt_crc32_tables[0][(c ^ *buf++) & 0xFFu];
        --len;
    }
    return ~c;
}
