#ifndef FAMSA_KERNELS_H
#define FAMSA_KERNELS_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

// ISA levels returned by famsa_cpu_detect_isa()
#define FAMSA_ISA_SCALAR 0
#define FAMSA_ISA_AVX2   1
#define FAMSA_ISA_AVX512 2

int famsa_cpu_detect_isa(void);

// Build 64-bit bitmasks U[25 * W] for a query sequence (symbols in 0..24; only 0..19 match)
void famsa_cpu_build_bitmasks_u64(
    const uint8_t* query_seq,
    uint32_t query_len,
    uint64_t* out_u,
    uint32_t W);

// Compute LCS between 1 query (bitmasks U[25 * W]) and n_targets target sequences.
// Target sequences are given by pointers target_seqs[0..n_targets-1] and target_lens[0..n_targets-1].
// Writes LCS lengths into out_lcs[0..n_targets-1].
void famsa_cpu_lcs_one_vs_many(
    const uint64_t* U,
    uint32_t W,
    const uint8_t* const* target_seqs,
    const uint32_t* target_lens,
    uint32_t n_targets,
    uint32_t* out_lcs);

// ISA-specific implementations (called via dispatch in famsa_cpu_base.c)
void famsa_cpu_lcs_scalar(
    const uint64_t* U,
    uint32_t W,
    const uint8_t* const* target_seqs,
    const uint32_t* target_lens,
    uint32_t n_targets,
    uint32_t* out_lcs);

void famsa_cpu_lcs_avx2(
    const uint64_t* U,
    uint32_t W,
    const uint8_t* const* target_seqs,
    const uint32_t* target_lens,
    uint32_t n_targets,
    uint32_t* out_lcs);

void famsa_cpu_lcs_avx512(
    const uint64_t* U,
    uint32_t W,
    const uint8_t* const* target_seqs,
    const uint32_t* target_lens,
    uint32_t n_targets,
    uint32_t* out_lcs);

#ifdef __cplusplus
}
#endif

#endif // FAMSA_KERNELS_H
