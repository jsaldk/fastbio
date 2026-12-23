/* Copyright (c) 2026 jsaldk
 * Licensed under GPL-3.0-or-later */

#include "simd_kernels.h"
#include <stdatomic.h>

typedef enum {
    KAIJU_ISA_UNINIT = 0,
    KAIJU_ISA_SCALAR = 1,
    KAIJU_ISA_AVX2   = 2,
    KAIJU_ISA_AVX512 = 3
} KaijuIsa;

static _Atomic int g_isa = KAIJU_ISA_UNINIT;

static inline int kaiju_detect_isa(void) {
    int isa = atomic_load_explicit(&g_isa, memory_order_relaxed);
    if (__builtin_expect(isa != KAIJU_ISA_UNINIT, 1)) {
        return isa;
    }
    int detected = KAIJU_ISA_SCALAR;
#if defined(__x86_64__)
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx512f") &&
        __builtin_cpu_supports("avx512bw") &&
        __builtin_cpu_supports("avx512vl")) {
        detected = KAIJU_ISA_AVX512;
    } else if (__builtin_cpu_supports("avx2")) {
        detected = KAIJU_ISA_AVX2;
    }
#endif
    atomic_store_explicit(&g_isa, detected, memory_order_relaxed);
    return detected;
}

const char *kaiju_simd_backend_name(void) {
    switch (kaiju_detect_isa()) {
        case KAIJU_ISA_AVX512: return "avx512";
        case KAIJU_ISA_AVX2:   return "avx2";
        default:               return "scalar";
    }
}

uint8_t kaiju_fmi_bwt_at(const KaijuFastFmi *f, uint64_t k) {
#if defined(__x86_64__)
    int isa = kaiju_detect_isa();
    if (isa == KAIJU_ISA_AVX512) return kaiju_avx512_fmi_bwt_at(f, k);
    if (isa == KAIJU_ISA_AVX2)   return kaiju_avx2_fmi_bwt_at(f, k);
#endif
    return kaiju_scalar_fmi_bwt_at(f, k);
}

uint64_t kaiju_fmi_occ(const KaijuFastFmi *f, uint8_t c, uint64_t k) {
#if defined(__x86_64__)
    int isa = kaiju_detect_isa();
    if (isa == KAIJU_ISA_AVX512) return kaiju_avx512_fmi_occ(f, c, k);
    if (isa == KAIJU_ISA_AVX2)   return kaiju_avx2_fmi_occ(f, c, k);
#endif
    return kaiju_scalar_fmi_occ(f, c, k);
}

uint64_t kaiju_fmi_lf_current(const KaijuFastFmi *f, uint64_t k, uint8_t *out_c) {
#if defined(__x86_64__)
    int isa = kaiju_detect_isa();
    if (isa == KAIJU_ISA_AVX512) return kaiju_avx512_fmi_lf_current(f, k, out_c);
    if (isa == KAIJU_ISA_AVX2)   return kaiju_avx2_fmi_lf_current(f, k, out_c);
#endif
    return kaiju_scalar_fmi_lf_current(f, k, out_c);
}

void kaiju_fmi_occ_all(const KaijuFastFmi *f, uint64_t k, uint64_t *out_occ) {
#if defined(__x86_64__)
    int isa = kaiju_detect_isa();
    if (isa == KAIJU_ISA_AVX512) { kaiju_avx512_fmi_occ_all(f, k, out_occ); return; }
    if (isa == KAIJU_ISA_AVX2)   { kaiju_avx2_fmi_occ_all(f, k, out_occ); return; }
#endif
    kaiju_scalar_fmi_occ_all(f, k, out_occ);
}

uint64_t kaiju_fmi_update_si(const KaijuFastFmi *f, uint8_t c,
                             uint64_t si0, uint64_t si1,
                             uint64_t *out0, uint64_t *out1) {
#if defined(__x86_64__)
    int isa = kaiju_detect_isa();
    if (isa == KAIJU_ISA_AVX512) return kaiju_avx512_fmi_update_si(f, c, si0, si1, out0, out1);
    if (isa == KAIJU_ISA_AVX2)   return kaiju_avx2_fmi_update_si(f, c, si0, si1, out0, out1);
#endif
    return kaiju_scalar_fmi_update_si(f, c, si0, si1, out0, out1);
}

uint32_t kaiju_fmi_bwt_mask_small(const KaijuFastFmi *f, uint64_t si0, uint64_t si1) {
#if defined(__x86_64__)
    int isa = kaiju_detect_isa();
    if (isa == KAIJU_ISA_AVX512) return kaiju_avx512_fmi_bwt_mask_small(f, si0, si1);
    if (isa == KAIJU_ISA_AVX2)   return kaiju_avx2_fmi_bwt_mask_small(f, si0, si1);
#endif
    return kaiju_scalar_fmi_bwt_mask_small(f, si0, si1);
}

void kaiju_fmi_get_suffix_batch(const KaijuFastFmi *f,
                                const uint8_t *sa, uint32_t chpt_exp, uint32_t nbytes,
                                uint32_t pbits, uint64_t check_mask, uint64_t nseq_bias,
                                const uint64_t *ks, uint32_t *out_iseq, size_t count) {
#if defined(__x86_64__)
    int isa = kaiju_detect_isa();
    if (isa == KAIJU_ISA_AVX512) {
        kaiju_avx512_fmi_get_suffix_batch(f, sa, chpt_exp, nbytes, pbits, check_mask, nseq_bias, ks, out_iseq, count);
        return;
    }
    if (isa == KAIJU_ISA_AVX2) {
        kaiju_avx2_fmi_get_suffix_batch(f, sa, chpt_exp, nbytes, pbits, check_mask, nseq_bias, ks, out_iseq, count);
        return;
    }
#endif
    kaiju_scalar_fmi_get_suffix_batch(f, sa, chpt_exp, nbytes, pbits, check_mask, nseq_bias, ks, out_iseq, count);
}

void kaiju_fmi_build_bitset6_branch(const KaijuFastFmi *f, const uint8_t *lut2sym,
                                    const uint32_t *lut4_32, const uint64_t *lut4_64,
                                    uint32_t a0, uint8_t *out_branch_400k,
                                    uint32_t *out_lut5_32, uint64_t *out_lut5_64) {
#if defined(__x86_64__)
    int isa = kaiju_detect_isa();
    if (isa == KAIJU_ISA_AVX512) {
        kaiju_avx512_fmi_build_bitset6_branch(f, lut2sym, lut4_32, lut4_64, a0, out_branch_400k, out_lut5_32, out_lut5_64);
        return;
    }
    if (isa == KAIJU_ISA_AVX2) {
        kaiju_avx2_fmi_build_bitset6_branch(f, lut2sym, lut4_32, lut4_64, a0, out_branch_400k, out_lut5_32, out_lut5_64);
        return;
    }
#endif
    kaiju_scalar_fmi_build_bitset6_branch(f, lut2sym, lut4_32, lut4_64, a0, out_branch_400k, out_lut5_32, out_lut5_64);
}

size_t kaiju_fmi_greedy_exact(const KaijuFastFmi *f, const uint8_t *seq,
                              int32_t len, int32_t min_l,
                              KaijuMatch *out, size_t max_out) {
#if defined(__x86_64__)
    int isa = kaiju_detect_isa();
    if (isa == KAIJU_ISA_AVX512) return kaiju_avx512_fmi_greedy_exact(f, seq, len, min_l, out, max_out);
    if (isa == KAIJU_ISA_AVX2)   return kaiju_avx2_fmi_greedy_exact(f, seq, len, min_l, out, max_out);
#endif
    return kaiju_scalar_fmi_greedy_exact(f, seq, len, min_l, out, max_out);
}

size_t kaiju_fmi_max_matches(const KaijuFastFmi *f, const uint8_t *seq,
                             int32_t len, int32_t min_l, int32_t max_matches,
                             int32_t stop_j_if_empty,
                             KaijuMatch *out, size_t max_out) {
#if defined(__x86_64__)
    int isa = kaiju_detect_isa();
    if (isa == KAIJU_ISA_AVX512) return kaiju_avx512_fmi_max_matches(f, seq, len, min_l, max_matches, stop_j_if_empty, out, max_out);
    if (isa == KAIJU_ISA_AVX2)   return kaiju_avx2_fmi_max_matches(f, seq, len, min_l, max_matches, stop_j_if_empty, out, max_out);
#endif
    return kaiju_scalar_fmi_max_matches(f, seq, len, min_l, max_matches, stop_j_if_empty, out, max_out);
}

int32_t kaiju_fmi_extend_with_start(const KaijuFastFmi *f, const uint8_t *seq,
                                    int32_t len, int32_t min_l,
                                    uint64_t si0, uint64_t si1, int32_t offset,
                                    KaijuMatch *out) {
#if defined(__x86_64__)
    int isa = kaiju_detect_isa();
    if (isa == KAIJU_ISA_AVX512) return kaiju_avx512_fmi_extend_with_start(f, seq, len, min_l, si0, si1, offset, out);
    if (isa == KAIJU_ISA_AVX2)   return kaiju_avx2_fmi_extend_with_start(f, seq, len, min_l, si0, si1, offset, out);
#endif
    return kaiju_scalar_fmi_extend_with_start(f, seq, len, min_l, si0, si1, offset, out);
}

void kaiju_dna_to_2bit_pair(const uint8_t *dna, size_t len, uint8_t *fwd, uint8_t *rc) {
#if defined(__x86_64__)
    int isa = kaiju_detect_isa();
    if (isa == KAIJU_ISA_AVX512) { kaiju_avx512_dna_to_2bit_pair(dna, len, fwd, rc); return; }
    if (isa == KAIJU_ISA_AVX2)   { kaiju_avx2_dna_to_2bit_pair(dna, len, fwd, rc); return; }
#endif
    kaiju_scalar_dna_to_2bit_pair(dna, len, fwd, rc);
}
