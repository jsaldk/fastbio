#ifndef KFAST_SIMD_H
#define KFAST_SIMD_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Flat open-addressed k-mer hash slot (16 bytes, 4 slots per cache line). */
typedef struct KfastSlot {
    uint64_t key;           /* Canonical 2-bit k-mer, UINT64_MAX = empty */
    uint32_t contig_id;     /* Contig index */
    uint32_t pos_and_sense; /* Bits 0..30: k-mer offset in contig; bit 31: canonical sense on contig */
} KfastSlot;

#define KFAST_EMPTY_KEY   UINT64_MAX
#define KFAST_MISS_CONTIG UINT32_MAX

/* Runtime SIMD level: 0 = scalar, 1 = AVX2, 2 = AVX-512 */
int kfast_simd_level(void);
const char *kfast_simd_name(void);

/* Encode ASCII DNA sequence to 2-bit (A=0, C=1, G=2, T/U=3, invalid=0xFF).
 * Returns the number of invalid (non-ACGTU) bases found. */
size_t kfast_encode_2bit(const uint8_t *seq, uint8_t *out, size_t len);

/* Extract all rolling canonical k-mers from 2-bit encoded sequence.
 * out_canon[i] holds canonical k-mer at position i, or UINT64_MAX if window contains 0xFF.
 * out_sense[i] is 1 if forward is canonical, 0 if reverse-complement is canonical.
 * Returns number of positions written (len >= k ? len - k + 1 : 0). */
size_t kfast_extract_kmers(const uint8_t *enc, size_t len, uint32_t k,
                           uint64_t *out_canon, uint8_t *out_sense);

/* Batched k-mer hash + software-prefetched linear probing on flat open-addressed table.
 * For each i in [0, n), looks up kmers[i] (skipping UINT64_MAX -> KFAST_MISS_CONTIG).
 * Writes out_contig[i] (KFAST_MISS_CONTIG on miss) and out_pos_sense[i]. */
void kfast_probe_batch(const KfastSlot *table, uint64_t cap,
                       const uint64_t *kmers, size_t n,
                       uint32_t *out_contig, uint32_t *out_pos_sense);

/* Fast sorted u32 array intersection: out = a intersect b.
 * Returns number of elements written to out. */
size_t kfast_intersect_u32(const uint32_t *a, size_t na,
                           const uint32_t *b, size_t nb,
                           uint32_t *out);

/* Internal per-ISA implementations */
size_t kfast_encode_2bit_scalar(const uint8_t *seq, uint8_t *out, size_t len);
size_t kfast_extract_kmers_scalar(const uint8_t *enc, size_t len, uint32_t k,
                                  uint64_t *out_canon, uint8_t *out_sense);
void   kfast_probe_batch_scalar(const KfastSlot *table, uint64_t cap,
                                const uint64_t *kmers, size_t n,
                                uint32_t *out_contig, uint32_t *out_pos_sense);
size_t kfast_intersect_u32_scalar(const uint32_t *a, size_t na,
                                  const uint32_t *b, size_t nb,
                                  uint32_t *out);

#if defined(__x86_64__) || defined(_M_X64)
size_t kfast_encode_2bit_avx2(const uint8_t *seq, uint8_t *out, size_t len);
void   kfast_probe_batch_avx2(const KfastSlot *table, uint64_t cap,
                              const uint64_t *kmers, size_t n,
                              uint32_t *out_contig, uint32_t *out_pos_sense);
size_t kfast_intersect_u32_avx2(const uint32_t *a, size_t na,
                                const uint32_t *b, size_t nb,
                                uint32_t *out);

size_t kfast_encode_2bit_avx512(const uint8_t *seq, uint8_t *out, size_t len);
void   kfast_probe_batch_avx512(const KfastSlot *table, uint64_t cap,
                                const uint64_t *kmers, size_t n,
                                uint32_t *out_contig, uint32_t *out_pos_sense);
size_t kfast_intersect_u32_avx512(const uint32_t *a, size_t na,
                                  const uint32_t *b, size_t nb,
                                  uint32_t *out);
#endif

static inline uint64_t kfast_hash64(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}

static inline uint64_t kfast_fast_range(uint64_t h, uint64_t cap) {
    return (uint64_t)(((__uint128_t)h * (__uint128_t)cap) >> 64);
}

#ifdef __cplusplus
}
#endif

#endif /* KFAST_SIMD_H */
