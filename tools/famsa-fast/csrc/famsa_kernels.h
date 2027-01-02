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

// Exact Prim candidate filter combining length lower bound and 20-AA composition L1 upper bound.
// Returns the number of candidates written to out_idx/out_ptrs/out_lens.
uint32_t famsa_cpu_filter_prim_u8(
    const uint8_t* q_hist32,
    uint32_t q_len,
    const uint8_t* part_hists32,
    const uint32_t* part_lens,
    const uint8_t* const* part_ptrs,
    const double* part_d,
    uint32_t n_part,
    const double* pow075_lut,
    uint32_t* out_idx,
    const uint8_t** out_ptrs,
    uint32_t* out_lens,
    uint64_t* out_pass_len);

uint32_t famsa_cpu_filter_prim_u8_scalar(
    const uint8_t* q_hist32,
    uint32_t q_len,
    const uint8_t* part_hists32,
    const uint32_t* part_lens,
    const uint8_t* const* part_ptrs,
    const double* part_d,
    uint32_t n_part,
    const double* pow075_lut,
    uint32_t* out_idx,
    const uint8_t** out_ptrs,
    uint32_t* out_lens,
    uint64_t* out_pass_len);

uint32_t famsa_cpu_filter_prim_u8_avx2(
    const uint8_t* q_hist32,
    uint32_t q_len,
    const uint8_t* part_hists32,
    const uint32_t* part_lens,
    const uint8_t* const* part_ptrs,
    const double* part_d,
    uint32_t n_part,
    const double* pow075_lut,
    uint32_t* out_idx,
    const uint8_t** out_ptrs,
    uint32_t* out_lens,
    uint64_t* out_pass_len);

// Build 64-bit bitmasks U[25 * W] for a query sequence (symbols in 0..24; only 0..19 match)
void famsa_cpu_build_bitmasks_u64(
    const uint8_t* query_seq,
    uint32_t query_len,
    uint64_t* out_u,
    uint32_t W);

// Build 24*24*W 128-bit pair masks from U[25 * W]:
// out_pair_u[((c0 * 24 + c1) * W + w) * 2 + 0] = U[c0 * W + w]
// out_pair_u[((c0 * 24 + c1) * W + w) * 2 + 1] = U[c1 * W + w]
void famsa_cpu_build_pair_masks_u128(
    const uint64_t* U,
    uint32_t W,
    uint64_t* out_pair_u);

void famsa_cpu_build_pair_masks_u128_avx2(
    const uint64_t* U,
    uint32_t W,
    uint64_t* out_pair_u);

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

// Same as famsa_cpu_lcs_one_vs_many, using precomputed pair_u (when non-NULL) on AVX2.
void famsa_cpu_lcs_one_vs_many_pm(
    const uint64_t* U,
    const uint64_t* pair_u,
    uint32_t W,
    const uint8_t* const* target_seqs,
    const uint32_t* target_lens,
    uint32_t n_targets,
    uint32_t* out_lcs);

void famsa_cpu_lcs_avx2_pm(
    const uint64_t* U,
    const uint64_t* pair_u,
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

// Stage 2/3 SIMD-accelerated profile-profile DP row computation:
// Computes t[j] = sum_k col1_cnts[k] * s2_soa[col1_syms[k]][j] for j in [j_start..=j_end]
// using unit-stride SoA AVX-512 (8x i64) / AVX2 (4x i64) / scalar.
void famsa_cpu_dp_dot_row(
    const int64_t* s2_soa,      // 30 * stride_j (sym * stride_j + j)
    uint32_t stride_j,
    const uint32_t* col1_syms,
    const int64_t* col1_cnts,
    uint32_t col1_size,
    uint32_t j_start,
    uint32_t j_end,
    int64_t* out_t);

void famsa_cpu_dp_dot_row_scalar(
    const int64_t* s2_soa, uint32_t stride_j,
    const uint32_t* col1_syms, const int64_t* col1_cnts, uint32_t col1_size,
    uint32_t j_start, uint32_t j_end, int64_t* out_t);

void famsa_cpu_dp_dot_row_avx2(
    const int64_t* s2_soa, uint32_t stride_j,
    const uint32_t* col1_syms, const int64_t* col1_cnts, uint32_t col1_size,
    uint32_t j_start, uint32_t j_end, int64_t* out_t);

void famsa_cpu_dp_dot_row_avx512(
    const int64_t* s2_soa, uint32_t stride_j,
    const uint32_t* col1_syms, const int64_t* col1_cnts, uint32_t col1_size,
    uint32_t j_start, uint32_t j_end, int64_t* out_t);

// In-place profile merge SIMD helpers (stride = 32 elements per column; 24 amino acids).
void famsa_cpu_merge_seqprof_h_run(
    int32_t* counters32,
    int64_t* scores32,
    uint32_t j_lo,
    uint32_t j_hi,
    uint32_t gap_slot,
    int64_t gc);

void famsa_cpu_merge_seqprof_h_run_scalar(
    int32_t* counters32,
    int64_t* scores32,
    uint32_t j_lo,
    uint32_t j_hi,
    uint32_t gap_slot,
    int64_t gc);

void famsa_cpu_merge_seqprof_h_run_avx2(
    int32_t* counters32,
    int64_t* scores32,
    uint32_t j_lo,
    uint32_t j_hi,
    uint32_t gap_slot,
    int64_t gc);

void famsa_cpu_merge_col_d(
    int32_t* dst_c32,
    const int32_t* src_c32,
    int64_t* dst_s32,
    const int64_t* src_s32);

void famsa_cpu_merge_col_d_scalar(
    int32_t* dst_c32,
    const int32_t* src_c32,
    int64_t* dst_s32,
    const int64_t* src_s32);

void famsa_cpu_merge_col_d_avx2(
    int32_t* dst_c32,
    const int32_t* src_c32,
    int64_t* dst_s32,
    const int64_t* src_s32);

void famsa_cpu_add_gc_24(int64_t* dst_s32, int64_t gc);
void famsa_cpu_add_gc_24_scalar(int64_t* dst_s32, int64_t gc);
void famsa_cpu_add_gc_24_avx2(int64_t* dst_s32, int64_t gc);

// Fused branchless Seq-vs-Seq DP row kernel (exact FAMSA 2.5.2 AlignSeqSeq: t_H >= t_V, 2-way H/V)
void famsa_cpu_dp_row_seqseq(
    const int64_t* prev_d, const int64_t* prev_h, const int64_t* prev_v,
    int64_t* curr_d, int64_t* curr_h, int64_t* curr_v,
    const int64_t* score_row,
    const uint8_t* seq2_syms,
    int64_t h_go, int64_t h_ge,
    int64_t v_go, int64_t v_ge,
    uint32_t j_start, uint32_t j_end,
    uint8_t* dp_row);

void famsa_cpu_dp_row_seqseq_scalar(
    const int64_t* prev_d, const int64_t* prev_h, const int64_t* prev_v,
    int64_t* curr_d, int64_t* curr_h, int64_t* curr_v,
    const int64_t* score_row,
    const uint8_t* seq2_syms,
    int64_t h_go, int64_t h_ge,
    int64_t v_go, int64_t v_ge,
    uint32_t j_start, uint32_t j_end,
    uint8_t* dp_row);

void famsa_cpu_dp_row_seqseq_avx2(
    const int64_t* prev_d, const int64_t* prev_h, const int64_t* prev_v,
    int64_t* curr_d, int64_t* curr_h, int64_t* curr_v,
    const int64_t* score_row,
    const uint8_t* seq2_syms,
    int64_t h_go, int64_t h_ge,
    int64_t v_go, int64_t v_ge,
    uint32_t j_start, uint32_t j_end,
    uint8_t* dp_row);

void famsa_cpu_dp_row_seqseq_avx512(
    const int64_t* prev_d, const int64_t* prev_h, const int64_t* prev_v,
    int64_t* curr_d, int64_t* curr_h, int64_t* curr_v,
    const int64_t* score_row,
    const uint8_t* seq2_syms,
    int64_t h_go, int64_t h_ge,
    int64_t v_go, int64_t v_ge,
    uint32_t j_start, uint32_t j_end,
    uint8_t* dp_row);

// Fused branchless profile-profile DP row kernels for interior cells (i > 1, j >= j_start >= 2).
// Writes curr_{d,h,v}[j_start..=j_end] and dp_row[j_start..=j_end] with exact FAMSA 2.5.2 tie rules.
void famsa_cpu_dp_row_seqprof(
    const int64_t* prev_d, const int64_t* prev_h, const int64_t* prev_v,
    int64_t* curr_d, int64_t* curr_h, int64_t* curr_v,
    const int64_t* t_row,
    const int64_t* gaps_p2_change,
    const int64_t* h_start,
    const int64_t* h_cont,
    const int64_t* v_start,
    const int64_t* v_cont,
    uint32_t j_start,
    uint32_t j_end,
    uint8_t* dp_row);

void famsa_cpu_dp_row_seqprof_scalar(
    const int64_t* prev_d, const int64_t* prev_h, const int64_t* prev_v,
    int64_t* curr_d, int64_t* curr_h, int64_t* curr_v,
    const int64_t* t_row,
    const int64_t* gaps_p2_change,
    const int64_t* h_start,
    const int64_t* h_cont,
    const int64_t* v_start,
    const int64_t* v_cont,
    uint32_t j_start,
    uint32_t j_end,
    uint8_t* dp_row);

void famsa_cpu_dp_row_seqprof_avx2(
    const int64_t* prev_d, const int64_t* prev_h, const int64_t* prev_v,
    int64_t* curr_d, int64_t* curr_h, int64_t* curr_v,
    const int64_t* t_row,
    const int64_t* gaps_p2_change,
    const int64_t* h_start,
    const int64_t* h_cont,
    const int64_t* v_start,
    const int64_t* v_cont,
    uint32_t j_start,
    uint32_t j_end,
    uint8_t* dp_row);

void famsa_cpu_dp_row_seqprof_avx512(
    const int64_t* prev_d, const int64_t* prev_h, const int64_t* prev_v,
    int64_t* curr_d, int64_t* curr_h, int64_t* curr_v,
    const int64_t* t_row,
    const int64_t* gaps_p2_change,
    const int64_t* h_start,
    const int64_t* h_cont,
    const int64_t* v_start,
    const int64_t* v_cont,
    uint32_t j_start,
    uint32_t j_end,
    uint8_t* dp_row);

void famsa_cpu_dp_row_profprof(
    const int64_t* prev_d, const int64_t* prev_h, const int64_t* prev_v,
    int64_t* curr_d, int64_t* curr_h, int64_t* curr_v,
    const int64_t* t_row,
    const int64_t* gaps_p2_change,
    const int64_t* p2_n_sym,
    const int64_t* v_gap_start,
    const int64_t* v_gap_cont,
    int64_t col1_n_non_gaps,
    int64_t row_delta_t,
    int64_t row_h_start,
    int64_t row_h_cont,
    uint32_t j_start,
    uint32_t j_end,
    uint8_t* dp_row);

void famsa_cpu_dp_row_profprof_scalar(
    const int64_t* prev_d, const int64_t* prev_h, const int64_t* prev_v,
    int64_t* curr_d, int64_t* curr_h, int64_t* curr_v,
    const int64_t* t_row,
    const int64_t* gaps_p2_change,
    const int64_t* p2_n_sym,
    const int64_t* v_gap_start,
    const int64_t* v_gap_cont,
    int64_t col1_n_non_gaps,
    int64_t row_delta_t,
    int64_t row_h_start,
    int64_t row_h_cont,
    uint32_t j_start,
    uint32_t j_end,
    uint8_t* dp_row);

void famsa_cpu_dp_row_profprof_avx2(
    const int64_t* prev_d, const int64_t* prev_h, const int64_t* prev_v,
    int64_t* curr_d, int64_t* curr_h, int64_t* curr_v,
    const int64_t* t_row,
    const int64_t* gaps_p2_change,
    const int64_t* p2_n_sym,
    const int64_t* v_gap_start,
    const int64_t* v_gap_cont,
    int64_t col1_n_non_gaps,
    int64_t row_delta_t,
    int64_t row_h_start,
    int64_t row_h_cont,
    uint32_t j_start,
    uint32_t j_end,
    uint8_t* dp_row);

void famsa_cpu_dp_row_profprof_avx512(
    const int64_t* prev_d, const int64_t* prev_h, const int64_t* prev_v,
    int64_t* curr_d, int64_t* curr_h, int64_t* curr_v,
    const int64_t* t_row,
    const int64_t* gaps_p2_change,
    const int64_t* p2_n_sym,
    const int64_t* v_gap_start,
    const int64_t* v_gap_cont,
    int64_t col1_n_non_gaps,
    int64_t row_delta_t,
    int64_t row_h_start,
    int64_t row_h_cont,
    uint32_t j_start,
    uint32_t j_end,
    uint8_t* dp_row);

#ifdef __cplusplus
}
#endif

#endif // FAMSA_KERNELS_H
