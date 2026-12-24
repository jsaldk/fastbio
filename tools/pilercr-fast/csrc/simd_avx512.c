#include "simd_kernels.h"

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>

void pilercr_scan_blocks_avx512(
    const uint8_t *seq,
    uint64_t seq_len,
    uint64_t block_start_idx,
    uint64_t block_count,
    uint32_t d_min,
    uint32_t d_max,
    uint32_t seed_k,
    uint32_t verify_len,
    uint32_t verify_min_matches,
    uint8_t *out_block_flags
) {
    const __m512i v4 = _mm512_set1_epi8(4);
    const __m128i v4_128 = _mm_set1_epi8(4);

    for (uint64_t bi = 0ULL; bi < block_count; ++bi) {
        uint64_t base = (block_start_idx + bi) * 256ULL;
        const uint8_t *a = seq + base;
        __m512i va0 = _mm512_loadu_si512((const void *)(a + 0));
        __m512i va1 = _mm512_loadu_si512((const void *)(a + 64));
        __m512i va2 = _mm512_loadu_si512((const void *)(a + 128));
        __m512i va3 = _mm512_loadu_si512((const void *)(a + 192));
        __m128i vat = _mm_loadu_si128((const __m128i *)(a + 256));

        __mmask64 vm0 = _mm512_cmplt_epu8_mask(va0, v4);
        __mmask64 vm1 = _mm512_cmplt_epu8_mask(va1, v4);
        __mmask64 vm2 = _mm512_cmplt_epu8_mask(va2, v4);
        __mmask64 vm3 = _mm512_cmplt_epu8_mask(va3, v4);
        __mmask16 vmt = _mm_cmplt_epu8_mask(vat, v4_128);

        uint8_t found = 0u;
        for (uint32_t d = d_min; d <= d_max; ++d) {
            const uint8_t *b = a + d;
            uint64_t m0 = (uint64_t)_mm512_mask_cmpeq_epi8_mask(
                vm0, va0, _mm512_loadu_si512((const void *)(b + 0)));
            uint64_t m1 = (uint64_t)_mm512_mask_cmpeq_epi8_mask(
                vm1, va1, _mm512_loadu_si512((const void *)(b + 64)));
            uint64_t m2 = (uint64_t)_mm512_mask_cmpeq_epi8_mask(
                vm2, va2, _mm512_loadu_si512((const void *)(b + 128)));
            uint64_t m3 = (uint64_t)_mm512_mask_cmpeq_epi8_mask(
                vm3, va3, _mm512_loadu_si512((const void *)(b + 192)));
            uint64_t mt = (uint64_t)_mm_mask_cmpeq_epi8_mask(
                vmt, vat, _mm_loadu_si128((const __m128i *)(b + 256)));

            if (pilercr_check_masks_256(
                    seq, seq_len, base, d, seed_k, verify_len, verify_min_matches,
                    m0, m1, m2, m3, mt)) {
                found = 1u;
                break;
            }
        }
        out_block_flags[bi] = found;
    }
}

size_t pilercr_find_lag_seeds_avx512(
    const uint8_t *region,
    size_t limit,
    uint32_t d,
    uint32_t seed_k,
    uint32_t *out_pos,
    size_t out_cap
) {
    if (limit < (size_t)seed_k || out_cap == 0u) return 0u;
    size_t max_start = limit - (size_t)seed_k + 1u;
    size_t cnt = 0u;
    const uint8_t *b = region + d;
    const __m512i v4 = _mm512_set1_epi8(4);
    const __m128i v4_128 = _mm_set1_epi8(4);

    size_t p = 0u;
    while (p + 80u <= limit) {
        __m512i va0 = _mm512_loadu_si512((const void *)(region + p));
        __m128i vat = _mm_loadu_si128((const __m128i *)(region + p + 64u));
        __mmask64 vm0 = _mm512_cmplt_epu8_mask(va0, v4);
        __mmask16 vmt = _mm_cmplt_epu8_mask(vat, v4_128);
        uint64_t m0 = (uint64_t)_mm512_mask_cmpeq_epi8_mask(
            vm0, va0, _mm512_loadu_si512((const void *)(b + p)));
        uint64_t mt = (uint64_t)_mm_mask_cmpeq_epi8_mask(
            vmt, vat, _mm_loadu_si128((const __m128i *)(b + p + 64u)));
        uint64_t r = pilercr_run_mask64(m0, mt, seed_k);
        while (r != 0ULL) {
            uint32_t bit = (uint32_t)__builtin_ctzll(r);
            r &= (r - 1ULL);
            size_t pos = p + (size_t)bit;
            if (pos < max_start && !pilercr_is_trivial_seed(region, (uint64_t)pos, seed_k)) {
                out_pos[cnt++] = (uint32_t)pos;
                if (cnt == out_cap) return cnt;
            }
        }
        p += 64u;
    }

    for (; p < max_start; ++p) {
        int ok = 1;
        for (uint32_t k = 0u; k < seed_k; ++k) {
            uint8_t x = region[p + (size_t)k];
            if (x >= 4u || x != b[p + (size_t)k]) {
                ok = 0;
                break;
            }
        }
        if (ok && !pilercr_is_trivial_seed(region, (uint64_t)p, seed_k)) {
            out_pos[cnt++] = (uint32_t)p;
            if (cnt == out_cap) return cnt;
        }
    }
    return cnt;
}
#endif
