#ifndef PSIBLAST_SIMD_KERNELS_H
#define PSIBLAST_SIMD_KERNELS_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define PSIBLAST_ALPHA_SIZE  26
#define PSIBLAST_PSSM_STRIDE 32
#define PSIBLAST_SENTINEL    25
#define PSIBLAST_NEG_INF     (-1000000000)

typedef struct {
    uint32_t subj_oid;
    uint32_t q_start;
    uint32_t q_end;
    uint32_t s_start;
    uint32_t s_end;
    uint32_t seed_q;
    uint32_t seed_s;
    int32_t  score;
} SimdRawHit;

typedef struct {
    uint32_t q_idx;
    uint32_t subj_oid;
    uint32_t q_start;
    uint32_t q_end;
    uint32_t s_start;
    uint32_t s_end;
    uint32_t seed_q;
    uint32_t seed_s;
    int32_t  score;
    uint32_t _pad;
} SimdGroupHit;

/* Runtime CPUID dispatch: 0 = scalar, 1 = AVX2, 2 = AVX-512 */
int         psiblast_simd_active_isa(void);
const char *psiblast_simd_isa_name(void);

/* Vectorized NCBIstdaa (0..27) -> compact AA (0..25) conversion. */
void psiblast_simd_decode_ncbistdaa(
    const uint8_t *src,
    uint32_t       len,
    uint8_t       *dst
);

/* Scan subject OID range [oid_begin .. oid_end) against a query PSSM + L1-resident W=3 lookup.
   Uses Altschul (1997) exact two-hit diagonal array (4 bytes/diag, s_end suppression,
   left-to-s1 connectivity early-out) — 100% mathematically bit-exact with GPU persistent kernel! */
uint32_t psiblast_simd_scan_pssm_chunk(
    const uint8_t  *subj_concat,
    const uint32_t *subj_offsets,
    const uint32_t *subj_lens,
    uint32_t        oid_begin,
    uint32_t        oid_end,
    const int8_t   *pssm_32,
    uint32_t        q_len,
    const uint32_t *pv_250,
    const uint32_t *offsets_8001,
    const uint32_t *entries,
    int32_t         window_size,
    int32_t         x_drop_ungap,
    int32_t         ungapped_cutoff,
    int32_t        *diag_last,
    uint32_t        diag_size,
    SimdRawHit     *out_hits,
    uint32_t        max_hits
);

/* Multi-query group W=3 two-hit scanner: shares 1 subject pass + MUL400/MUL20 + pv_250 +
   offsets_8001 across M queries while keeping per-member exact diag_last slices so output is
   100% bit-exact identical to single-query scan and GPU.
   Packed entries: (member_idx << 20) | (q_pos & 0xFFFFF). */
uint32_t psiblast_simd_scan_pssm_group_chunk(
    const uint8_t       *subj_concat,
    const uint32_t      *subj_offsets,
    const uint32_t      *subj_lens,
    uint32_t             oid_begin,
    uint32_t             oid_end,
    uint32_t             num_members,
    const int8_t *const *pssm_ptrs,
    const uint32_t      *q_lens,
    const int32_t       *ungapped_cutoffs,
    const uint32_t      *diag_offsets,
    const uint32_t      *diag_masks,
    const uint32_t      *pv_250,
    const uint32_t      *offsets_8001,
    const uint32_t      *packed_entries,
    int32_t              window_size,
    int32_t              x_drop_ungap,
    int32_t             *diag_pool,
    uint32_t             diag_pool_len,
    SimdGroupHit        *out_hits,
    uint32_t             max_hits
);

/* Ultra-fast L1D-resident direct-cell W=3 two-hit scanner (`cell_8000` 32 KB + `uint16_t diag_last` 1 KB).
   Single 32-bit load replaces pv_250, offsets_8001, and 80% of entries[] loads;
   uses exact int32 fallback for any rare sequence with s_len >= 28000 -> 100% bit-exact! */
uint32_t psiblast_fast_scan_pssm_chunk(
    const uint8_t  *subj_concat,
    const uint32_t *subj_offsets,
    const uint32_t *subj_lens,
    uint32_t        oid_begin,
    uint32_t        oid_end,
    const int8_t   *pssm_32,
    uint32_t        q_len,
    const uint32_t *cell_8000,
    const uint16_t *overflow_u16,
    int32_t         window_size,
    int32_t         x_drop_ungap,
    int32_t         ungapped_cutoff,
    uint16_t       *diag16,
    uint32_t        diag_size,
    SimdRawHit     *out_hits,
    uint32_t        max_hits
);

/* Ultra-fast multi-query direct-cell W=3 two-hit scanner:
   Packs up to 8 active queries (q_len < 4096) into 15-bit `(m << 12) | q_pos` entries inside
   ONE 32 KB `cell_8000` table + `uint16_t overflow_u16` + L1D-resident `uint16_t diag_pool`!
   Shares 1 subject DB pass + 3-mer encoding across M queries while staying 100% bit-exact! */
uint32_t psiblast_fast_scan_pssm_group_chunk(
    const uint8_t       *subj_concat,
    const uint32_t      *subj_offsets,
    const uint32_t      *subj_lens,
    uint32_t             oid_begin,
    uint32_t             oid_end,
    uint32_t             num_members,
    const int8_t *const *pssm_ptrs,
    const uint32_t      *q_lens,
    const int32_t       *ungapped_cutoffs,
    const uint32_t      *diag_offsets,
    const uint32_t      *diag_masks,
    const uint32_t      *cell_8000,
    const uint16_t      *overflow_u16,
    int32_t              window_size,
    int32_t              x_drop_ungap,
    uint16_t            *diag_pool_u16,
    uint32_t             diag_pool_len,
    SimdGroupHit        *out_hits,
    uint32_t             max_hits
);

/* Exact C11 position-specific affine-gap X-drop half-alignment traceback (dir = +1 or -1).
   Writes edit ops into out_ops (0=Match, 1=DelInSubj, 2=DelInQuery) in alignment order,
   sets *out_len, *out_best_i, *out_best_j, and returns best raw score. */
int32_t psiblast_c_pssm_half_traceback(
    const int8_t  *pssm_32,
    int32_t        q_len,
    int32_t        seed_q,
    const uint8_t *s_seq,
    int32_t        s_len,
    int32_t        seed_s,
    int32_t        dir,
    int32_t        gap_open,
    int32_t        gap_extend,
    int32_t        x_drop_final,
    uint8_t       *out_ops,
    int32_t        out_ops_cap,
    int32_t       *out_ops_len,
    int32_t       *out_best_i,
    int32_t       *out_best_j
);

/* Exact position-specific affine-gap X-drop half-extension (dir = +1 forward, -1 reverse). */
int32_t psiblast_simd_pssm_gapped_half(
    const int8_t  *pssm_32,
    int32_t        q_len,
    int32_t        seed_q,
    const uint8_t *s_seq,
    int32_t        s_len,
    int32_t        seed_s,
    int32_t        dir,
    int32_t        gap_open,
    int32_t        gap_extend,
    int32_t        x_drop_gap,
    int32_t       *scratch_h,
    int32_t       *scratch_e,
    int32_t        scratch_cap
);

/* ISA-specific entrypoints */
void psiblast_scalar_decode_ncbistdaa(const uint8_t *src, uint32_t len, uint8_t *dst);
void psiblast_avx2_decode_ncbistdaa(const uint8_t *src, uint32_t len, uint8_t *dst);
void psiblast_avx512_decode_ncbistdaa(const uint8_t *src, uint32_t len, uint8_t *dst);

uint32_t psiblast_scalar_scan_pssm_chunk(
    const uint8_t *subj_concat, const uint32_t *subj_offsets, const uint32_t *subj_lens,
    uint32_t oid_begin, uint32_t oid_end, const int8_t *pssm_32, uint32_t q_len,
    const uint32_t *pv_250, const uint32_t *offsets_8001, const uint32_t *entries,
    int32_t window_size, int32_t x_drop_ungap, int32_t ungapped_cutoff,
    int32_t *diag_last, uint32_t diag_size,
    SimdRawHit *out_hits, uint32_t max_hits);

uint32_t psiblast_avx2_scan_pssm_chunk(
    const uint8_t *subj_concat, const uint32_t *subj_offsets, const uint32_t *subj_lens,
    uint32_t oid_begin, uint32_t oid_end, const int8_t *pssm_32, uint32_t q_len,
    const uint32_t *pv_250, const uint32_t *offsets_8001, const uint32_t *entries,
    int32_t window_size, int32_t x_drop_ungap, int32_t ungapped_cutoff,
    int32_t *diag_last, uint32_t diag_size,
    SimdRawHit *out_hits, uint32_t max_hits);

uint32_t psiblast_avx512_scan_pssm_chunk(
    const uint8_t *subj_concat, const uint32_t *subj_offsets, const uint32_t *subj_lens,
    uint32_t oid_begin, uint32_t oid_end, const int8_t *pssm_32, uint32_t q_len,
    const uint32_t *pv_250, const uint32_t *offsets_8001, const uint32_t *entries,
    int32_t window_size, int32_t x_drop_ungap, int32_t ungapped_cutoff,
    int32_t *diag_last, uint32_t diag_size,
    SimdRawHit *out_hits, uint32_t max_hits);

int32_t psiblast_scalar_pssm_gapped_half(
    const int8_t *pssm_32, int32_t q_len, int32_t seed_q,
    const uint8_t *s_seq, int32_t s_len, int32_t seed_s,
    int32_t dir, int32_t gap_open, int32_t gap_extend, int32_t x_drop_gap,
    int32_t *scratch_h, int32_t *scratch_e, int32_t scratch_cap);

int32_t psiblast_avx2_pssm_gapped_half(
    const int8_t *pssm_32, int32_t q_len, int32_t seed_q,
    const uint8_t *s_seq, int32_t s_len, int32_t seed_s,
    int32_t dir, int32_t gap_open, int32_t gap_extend, int32_t x_drop_gap,
    int32_t *scratch_h, int32_t *scratch_e, int32_t scratch_cap);

int32_t psiblast_avx512_pssm_gapped_half(
    const int8_t *pssm_32, int32_t q_len, int32_t seed_q,
    const uint8_t *s_seq, int32_t s_len, int32_t seed_s,
    int32_t dir, int32_t gap_open, int32_t gap_extend, int32_t x_drop_gap,
    int32_t *scratch_h, int32_t *scratch_e, int32_t scratch_cap);

#ifdef __cplusplus
}
#endif

#endif
