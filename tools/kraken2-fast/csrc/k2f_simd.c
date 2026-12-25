/* kraken2-fast C SIMD kernels with runtime CPUID dispatch.
 *
 * Compiled without any global -march flag: each kernel carries its own
 * target attribute and Rust selects one after CPUID (AVX-512 -> AVX2 ->
 * scalar), so the binary never executes unsupported instructions.
 *
 * Probe semantics (Kraken 2 CompactHashTable::Get, LINEAR_PROBING build):
 *   scan cells idx, idx+1, ... ; the first cell that is empty (value == 0)
 *   or whose stored key equals hc >> (32 + value_bits) ends the search;
 *   result = that cell's value (0 when empty).
 * The vector kernels test 16 consecutive cells at once; probes that run past
 * 16 cells or would wrap around the table end use the scalar loop.
 */
#include <stdint.h>
#include <stddef.h>
#if defined(__x86_64__)
#include <immintrin.h>
#endif

int k2f_simd_level(void) {
#if defined(__x86_64__)
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
        __builtin_cpu_supports("avx512vl") && __builtin_cpu_supports("avx512dq"))
        return 2;
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("bmi2"))
        return 1;
#endif
    return 0;
}

static inline uint32_t probe_scalar(const uint32_t *table, uint64_t capacity, uint32_t vb, uint32_t vmask,
                                    uint64_t hc, uint64_t first_idx, uint64_t idx) {
    uint32_t key = (uint32_t)(hc >> (32 + vb));
    for (;;) {
        uint32_t c = table[idx];
        uint32_t v = c & vmask;
        if (!v) return 0;
        if ((c >> vb) == key) return v;
        if (++idx == capacity) idx = 0;
        if (idx == first_idx) return 0;
    }
}

#define PF_DIST 24
#define NO_PROBE UINT64_MAX

static inline void prefetch_cells(const uint32_t *table, uint64_t idx) {
    /* One 64-byte cache line holds 16 uint32_t cells. Only prefetch the next
     * line when the probe starts near a cache-line boundary, avoiding ~2x
     * wasted DRAM bandwidth at multi-thread concurrency. */
    __builtin_prefetch(table + idx, 0, 2);
    if (__builtin_expect((idx & 15) >= 13, 0))
        __builtin_prefetch(table + idx + 15, 0, 2);
}

void k2f_probe_scalar(const uint32_t *table, uint64_t capacity, uint32_t vb, const uint64_t *hc,
                      const uint64_t *idx, uint32_t *out, size_t n) {
    uint32_t vmask = (uint32_t)((1ull << vb) - 1);
    for (size_t j = 0; j < n && j < PF_DIST; j++)
        if (idx[j] != NO_PROBE) __builtin_prefetch(table + idx[j], 0, 2);
    for (size_t j = 0; j < n; j++) {
        if (j + PF_DIST < n && idx[j + PF_DIST] != NO_PROBE) __builtin_prefetch(table + idx[j + PF_DIST], 0, 2);
        out[j] = idx[j] == NO_PROBE ? 0 : probe_scalar(table, capacity, vb, vmask, hc[j], idx[j], idx[j]);
    }
}

#if defined(__x86_64__)
__attribute__((target("avx2,bmi,bmi2")))
static inline uint32_t probe_avx2_aligned(const uint32_t *table, uint64_t capacity, uint32_t vb, uint32_t vmask,
                                          __m256i vm, __m256i zero, __m128i shift, uint64_t hc, uint64_t i0) {
    uint64_t a0 = i0 & ~7ULL;
    if (__builtin_expect(a0 + 16 > capacity, 0)) {
        return probe_scalar(table, capacity, vb, vmask, hc, i0, i0);
    }
    const __m256i key = _mm256_set1_epi32((int)(uint32_t)(hc >> (32 + vb)));
    uint32_t off = (uint32_t)(i0 & 7ULL);
    __m256i a = _mm256_loadu_si256((const __m256i *)(table + a0));
    __m256i ea = _mm256_cmpeq_epi32(_mm256_and_si256(a, vm), zero);
    __m256i ka = _mm256_cmpeq_epi32(_mm256_srl_epi32(a, shift), key);
    uint32_t ma = (uint32_t)_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_or_si256(ea, ka)));
    ma &= (0xFFu << off);
    if (__builtin_expect(ma != 0, 1)) {
        return table[a0 + (uint32_t)__builtin_ctz(ma)] & vmask;
    }
    __m256i b = _mm256_loadu_si256((const __m256i *)(table + a0 + 8));
    __m256i eb = _mm256_cmpeq_epi32(_mm256_and_si256(b, vm), zero);
    __m256i kb = _mm256_cmpeq_epi32(_mm256_srl_epi32(b, shift), key);
    uint32_t mb = (uint32_t)_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_or_si256(eb, kb)));
    if (__builtin_expect(mb != 0, 1)) {
        return table[a0 + 8 + (uint32_t)__builtin_ctz(mb)] & vmask;
    }
    uint64_t nx = a0 + 16 == capacity ? 0 : a0 + 16;
    return nx == i0 ? 0 : probe_scalar(table, capacity, vb, vmask, hc, i0, nx);
}

__attribute__((target("avx2,bmi,bmi2")))
void k2f_probe_avx2_nomask(const uint32_t *table, uint64_t capacity, uint32_t vb, const uint64_t *hc,
                           const uint64_t *idx, uint32_t *out, size_t n) {
    uint32_t vmask = (uint32_t)((1ull << vb) - 1);
    const __m256i vm = _mm256_set1_epi32((int)vmask);
    const __m256i zero = _mm256_setzero_si256();
    const __m128i shift = _mm_cvtsi32_si128((int)vb);
    for (size_t j = 0; j < n && j < PF_DIST; j++)
        prefetch_cells(table, idx[j]);
    for (size_t j = 0; j < n; j++) {
        if (j + PF_DIST < n) prefetch_cells(table, idx[j + PF_DIST]);
        out[j] = probe_avx2_aligned(table, capacity, vb, vmask, vm, zero, shift, hc[j], idx[j]);
    }
}

__attribute__((target("avx2,bmi,bmi2")))
void k2f_probe_avx2(const uint32_t *table, uint64_t capacity, uint32_t vb, const uint64_t *hc,
                    const uint64_t *idx, uint32_t *out, size_t n) {
    uint32_t vmask = (uint32_t)((1ull << vb) - 1);
    const __m256i vm = _mm256_set1_epi32((int)vmask);
    const __m256i zero = _mm256_setzero_si256();
    const __m128i shift = _mm_cvtsi32_si128((int)vb);
    for (size_t j = 0; j < n && j < PF_DIST; j++)
        if (idx[j] != NO_PROBE) prefetch_cells(table, idx[j]);
    for (size_t j = 0; j < n; j++) {
        if (j + PF_DIST < n && idx[j + PF_DIST] != NO_PROBE) prefetch_cells(table, idx[j + PF_DIST]);
        uint64_t i0 = idx[j];
        if (i0 == NO_PROBE) { out[j] = 0; continue; }
        out[j] = probe_avx2_aligned(table, capacity, vb, vmask, vm, zero, shift, hc[j], i0);
    }
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512dq,bmi,bmi2")))
void k2f_probe_avx512(const uint32_t *table, uint64_t capacity, uint32_t vb, const uint64_t *hc,
                      const uint64_t *idx, uint32_t *out, size_t n) {
    uint32_t vmask = (uint32_t)((1ull << vb) - 1);
    const __m512i vm = _mm512_set1_epi32((int)vmask);
    const __m128i shift = _mm_cvtsi32_si128((int)vb);
    for (size_t j = 0; j < n && j < PF_DIST; j++)
        if (idx[j] != NO_PROBE) prefetch_cells(table, idx[j]);
    for (size_t j = 0; j < n; j++) {
        if (j + PF_DIST < n && idx[j + PF_DIST] != NO_PROBE) prefetch_cells(table, idx[j + PF_DIST]);
        uint64_t i0 = idx[j];
        if (i0 == NO_PROBE) { out[j] = 0; continue; }
        if (__builtin_expect(i0 + 16 > capacity, 0)) {
            out[j] = probe_scalar(table, capacity, vb, vmask, hc[j], i0, i0);
            continue;
        }
        const __m512i key = _mm512_set1_epi32((int)(uint32_t)(hc[j] >> (32 + vb)));
        __m512i c = _mm512_loadu_si512((const void *)(table + i0));
        __mmask16 empty = _mm512_testn_epi32_mask(c, vm);
        __mmask16 match = _mm512_cmpeq_epi32_mask(_mm512_srl_epi32(c, shift), key);
        uint32_t stop = (uint32_t)(empty | match);
        if (__builtin_expect(stop != 0, 1)) {
            out[j] = table[i0 + (uint32_t)__builtin_ctz(stop)] & vmask;
        } else {
            uint64_t nx = i0 + 16 == capacity ? 0 : i0 + 16;
            out[j] = nx == i0 ? 0 : probe_scalar(table, capacity, vb, vmask, hc[j], i0, nx);
        }
    }
}
#endif
