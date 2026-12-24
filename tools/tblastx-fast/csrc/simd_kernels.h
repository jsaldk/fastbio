#ifndef TBLASTX_SIMD_KERNELS_H
#define TBLASTX_SIMD_KERNELS_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define TBLASTX_SIMD_SCALAR 0
#define TBLASTX_SIMD_AVX2   1
#define TBLASTX_SIMD_AVX512 2

#define TBLASTX_Q_BLOCK_MAX       2048
#define TBLASTX_CPU_SUPER_MAX     61440
#define TBLASTX_CPU_DIAG_SIZE     65536
#define TBLASTX_CPU_DIAG_MASK     65535u

typedef struct {
    uint32_t q_start;
    uint32_t q_end;
    uint32_t s_frame_idx;
    uint32_t s_start;
    uint32_t s_end;
    int32_t  score;
} TblastxSimdHsp;

int tblastx_simd_detect(void);
void tblastx_simd_set_override(int level);
int tblastx_simd_active(void);
const char *tblastx_simd_name(int level);

size_t tblastx_translate_frame(
    const uint8_t *nt,
    size_t nt_len,
    int32_t frame,
    const uint8_t *codon_table64,
    uint8_t *rc_scratch,
    uint8_t *out_aa
);

size_t tblastx_encode_words(
    const uint8_t *s_seq,
    size_t s_len,
    uint32_t word_size,
    uint16_t *out_words
);

/* High-throughput L2-resident single-pass super-block scan (65,536-entry zero-memset ring buffer).
 * q_local entries in `entries` are < TBLASTX_CPU_SUPER_MAX (61,440).
 * `*io_diag_base` advances across subject frames with ZERO memset between frames.
 */
uint32_t tblastx_scan_superblock(
    const uint8_t *q_concat,
    uint32_t q_concat_len,
    uint32_t q_base,
    const uint32_t *offsets,
    const uint16_t *entries,
    const uint32_t *bitset,
    const uint8_t *s_seq,
    uint32_t s_len,
    const uint16_t *s_words,
    uint32_t n_words,
    uint32_t s_frame_idx,
    uint32_t word_size,
    int32_t window_size,
    int32_t xdrop_raw,
    int32_t min_score,
    const int8_t *mat26x26,
    uint32_t *diag_buf,
    uint32_t *io_diag_base,
    TblastxSimdHsp *out_hsps,
    uint32_t max_hsps
);

/* Internal ISA-specific implementations */
size_t tblastx_translate_frame_scalar(const uint8_t *, size_t, int32_t, const uint8_t *, uint8_t *, uint8_t *);
size_t tblastx_encode_words_scalar(const uint8_t *, size_t, uint32_t, uint16_t *);
uint32_t tblastx_scan_superblock_scalar(
    const uint8_t *, uint32_t, uint32_t, const uint32_t *, const uint16_t *, const uint32_t *,
    const uint8_t *, uint32_t, const uint16_t *, uint32_t, uint32_t, uint32_t,
    int32_t, int32_t, int32_t, const int8_t *, uint32_t *, uint32_t *, TblastxSimdHsp *, uint32_t);

#if defined(__x86_64__) || defined(_M_X64)
size_t tblastx_translate_frame_avx2(const uint8_t *, size_t, int32_t, const uint8_t *, uint8_t *, uint8_t *);
size_t tblastx_encode_words_avx2(const uint8_t *, size_t, uint32_t, uint16_t *);
uint32_t tblastx_scan_superblock_avx2(
    const uint8_t *, uint32_t, uint32_t, const uint32_t *, const uint16_t *, const uint32_t *,
    const uint8_t *, uint32_t, const uint16_t *, uint32_t, uint32_t, uint32_t,
    int32_t, int32_t, int32_t, const int8_t *, uint32_t *, uint32_t *, TblastxSimdHsp *, uint32_t);

size_t tblastx_translate_frame_avx512(const uint8_t *, size_t, int32_t, const uint8_t *, uint8_t *, uint8_t *);
size_t tblastx_encode_words_avx512(const uint8_t *, size_t, uint32_t, uint16_t *);
uint32_t tblastx_scan_superblock_avx512(
    const uint8_t *, uint32_t, uint32_t, const uint32_t *, const uint16_t *, const uint32_t *,
    const uint8_t *, uint32_t, const uint16_t *, uint32_t, uint32_t, uint32_t,
    int32_t, int32_t, int32_t, const int8_t *, uint32_t *, uint32_t *, TblastxSimdHsp *, uint32_t);
#endif

#ifdef __cplusplus
}
#endif

#endif /* TBLASTX_SIMD_KERNELS_H */
