#ifndef MINCED_SIMD_H
#define MINCED_SIMD_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define MINCED_SIMD_AUTO   (-1)
#define MINCED_SIMD_SCALAR (0)
#define MINCED_SIMD_AVX2   (1)
#define MINCED_SIMD_AVX512 (2)

int minced_simd_active_level(void);
void minced_simd_set_level(int level);

size_t minced_simd_scan_chunk(
    const uint8_t *seq,
    size_t seq_len,
    size_t start_pos,
    size_t end_pos_excl,
    uint32_t k,
    uint32_t step,
    uint32_t d_min,
    uint32_t d_max,
    uint32_t *out_pos,
    size_t out_cap
);

/* Internal per-ISA implementations */
size_t minced_simd_scan_chunk_scalar(
    const uint8_t *seq, size_t seq_len,
    size_t start_pos, size_t end_pos_excl,
    uint32_t k, uint32_t step, uint32_t d_min, uint32_t d_max,
    uint32_t *out_pos, size_t out_cap);

#if defined(__x86_64__) || defined(_M_X64)
size_t minced_simd_scan_chunk_avx2(
    const uint8_t *seq, size_t seq_len,
    size_t start_pos, size_t end_pos_excl,
    uint32_t k, uint32_t step, uint32_t d_min, uint32_t d_max,
    uint32_t *out_pos, size_t out_cap);

size_t minced_simd_scan_chunk_avx512(
    const uint8_t *seq, size_t seq_len,
    size_t start_pos, size_t end_pos_excl,
    uint32_t k, uint32_t step, uint32_t d_min, uint32_t d_max,
    uint32_t *out_pos, size_t out_cap);
#endif

#ifdef __cplusplus
}
#endif

#endif /* MINCED_SIMD_H */
