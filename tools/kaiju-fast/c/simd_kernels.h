/* Copyright (c) 2026 jsaldk
 * Licensed under GPL-3.0-or-later */

#ifndef KAIJU_SIMD_KERNELS_H
#define KAIJU_SIMD_KERNELS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define KAIJU_MAX_FAST_ALEN 24

/* 192-byte cache-line-aligned block covering 128 BWT positions:
 *   line 0 (0..63):    bwt_lo[0..64]   (positions base+0 .. base+63)
 *   line 1 (64..127):  occ_mid[0..24]  (u16 counts at base+64 relative to superblock) + pad
 *   line 2 (128..191): bwt_hi[0..64]   (positions base+64 .. base+127)
 */
typedef struct __attribute__((aligned(64))) {
    uint8_t  bwt_lo[64];
    uint16_t occ_mid[KAIJU_MAX_FAST_ALEN];
    uint8_t  _pad[16];
    uint8_t  bwt_hi[64];
} KaijuBlock128;

typedef struct {
    const KaijuBlock128 *blocks;
    const uint64_t      *super_occ;  /* [n_super * KAIJU_MAX_FAST_ALEN], includes C[c] */
    const uint64_t      *c_starts;   /* [alen + 1], c_starts[alen] = bwtlen */
    const uint32_t      *lut32;      /* optional [2 * 20^lut_k] when bwtlen <= UINT32_MAX */
    const uint64_t      *lut64;      /* optional [2 * 20^lut_k] when bwtlen > UINT32_MAX */
    const uint8_t       *bitset6;    /* optional [8_000_000] 20^6 6-mer existence bitset */
    const uint8_t       *sym2lut;    /* [256] maps BWT symbol -> 0..19 or 255 */
    uint64_t             bwtlen;
    uint32_t             alen;
    uint32_t             lut_k;      /* 0 (disabled), 3, 4, or 5 */
    uint32_t             lut_stride; /* 20^(lut_k - 1) */
} KaijuFastFmi;

typedef struct {
    uint64_t start;
    uint32_t len;
    int32_t  qi;
    int32_t  ql;
} KaijuMatch;

/* Public runtime-dispatched entry points */
const char *kaiju_simd_backend_name(void);

uint8_t  kaiju_fmi_bwt_at(const KaijuFastFmi *f, uint64_t k);
uint64_t kaiju_fmi_occ(const KaijuFastFmi *f, uint8_t c, uint64_t k);
uint64_t kaiju_fmi_lf_current(const KaijuFastFmi *f, uint64_t k, uint8_t *out_c);
void     kaiju_fmi_occ_all(const KaijuFastFmi *f, uint64_t k, uint64_t *out_occ);
uint64_t kaiju_fmi_update_si(const KaijuFastFmi *f, uint8_t c,
                             uint64_t si0, uint64_t si1,
                             uint64_t *out0, uint64_t *out1);
uint32_t kaiju_fmi_bwt_mask_small(const KaijuFastFmi *f, uint64_t si0, uint64_t si1);

void kaiju_fmi_get_suffix_batch(const KaijuFastFmi *f,
                                const uint8_t *sa, uint32_t chpt_exp, uint32_t nbytes,
                                uint32_t pbits, uint64_t check_mask, uint64_t nseq_bias,
                                const uint64_t *ks, uint32_t *out_iseq, size_t count);

void kaiju_fmi_build_bitset6_branch(const KaijuFastFmi *f, const uint8_t *lut2sym,
                                    const uint32_t *lut4_32, const uint64_t *lut4_64,
                                    uint32_t a0, uint8_t *out_branch_400k,
                                    uint32_t *out_lut5_32, uint64_t *out_lut5_64);

size_t kaiju_fmi_greedy_exact(const KaijuFastFmi *f, const uint8_t *seq,
                              int32_t len, int32_t min_l,
                              KaijuMatch *out, size_t max_out);

size_t kaiju_fmi_max_matches(const KaijuFastFmi *f, const uint8_t *seq,
                             int32_t len, int32_t min_l, int32_t max_matches,
                             int32_t stop_j_if_empty,
                             KaijuMatch *out, size_t max_out);

int32_t kaiju_fmi_extend_with_start(const KaijuFastFmi *f, const uint8_t *seq,
                                    int32_t len, int32_t min_l,
                                    uint64_t si0, uint64_t si1, int32_t offset,
                                    KaijuMatch *out);

void kaiju_dna_to_2bit_pair(const uint8_t *dna, size_t len, uint8_t *fwd, uint8_t *rc);

/* Per-ISA backend symbols */
#define KAIJU_DECL_BACKEND(PREFIX)                                                         \
    uint8_t  PREFIX##_fmi_bwt_at(const KaijuFastFmi *f, uint64_t k);                      \
    uint64_t PREFIX##_fmi_occ(const KaijuFastFmi *f, uint8_t c, uint64_t k);              \
    uint64_t PREFIX##_fmi_lf_current(const KaijuFastFmi *f, uint64_t k, uint8_t *out_c);  \
    void     PREFIX##_fmi_occ_all(const KaijuFastFmi *f, uint64_t k, uint64_t *out_occ);  \
    uint64_t PREFIX##_fmi_update_si(const KaijuFastFmi *f, uint8_t c,                     \
                                    uint64_t si0, uint64_t si1,                           \
                                    uint64_t *out0, uint64_t *out1);                      \
    uint32_t PREFIX##_fmi_bwt_mask_small(const KaijuFastFmi *f, uint64_t si0, uint64_t si1); \
    void     PREFIX##_fmi_get_suffix_batch(const KaijuFastFmi *f,                         \
                                           const uint8_t *sa, uint32_t chpt_exp,          \
                                           uint32_t nbytes, uint32_t pbits,               \
                                           uint64_t check_mask, uint64_t nseq_bias,       \
                                           const uint64_t *ks, uint32_t *out_iseq,        \
                                           size_t count);                                 \
    void     PREFIX##_fmi_build_bitset6_branch(const KaijuFastFmi *f, const uint8_t *lut2sym, \
                                               const uint32_t *lut4_32, const uint64_t *lut4_64, \
                                               uint32_t a0, uint8_t *out_branch_400k,     \
                                               uint32_t *out_lut5_32, uint64_t *out_lut5_64); \
    size_t   PREFIX##_fmi_greedy_exact(const KaijuFastFmi *f, const uint8_t *seq,         \
                                       int32_t len, int32_t min_l,                        \
                                       KaijuMatch *out, size_t max_out);                  \
    size_t   PREFIX##_fmi_max_matches(const KaijuFastFmi *f, const uint8_t *seq,          \
                                      int32_t len, int32_t min_l, int32_t max_matches,    \
                                      int32_t stop_j_if_empty,                            \
                                      KaijuMatch *out, size_t max_out);                   \
    int32_t  PREFIX##_fmi_extend_with_start(const KaijuFastFmi *f, const uint8_t *seq,    \
                                            int32_t len, int32_t min_l,                   \
                                            uint64_t si0, uint64_t si1, int32_t offset,   \
                                            KaijuMatch *out);                             \
    void     PREFIX##_dna_to_2bit_pair(const uint8_t *dna, size_t len,                    \
                                       uint8_t *fwd, uint8_t *rc);

KAIJU_DECL_BACKEND(kaiju_scalar)
#if defined(__x86_64__)
KAIJU_DECL_BACKEND(kaiju_avx2)
KAIJU_DECL_BACKEND(kaiju_avx512)
#endif

#ifdef __cplusplus
}
#endif

#endif /* KAIJU_SIMD_KERNELS_H */
