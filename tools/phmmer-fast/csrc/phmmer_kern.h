#ifndef PHMMER_KERN_H
#define PHMMER_KERN_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define PHMMER_SIMD_AUTO   0
#define PHMMER_SIMD_SCALAR 1
#define PHMMER_SIMD_AVX2   2
#define PHMMER_SIMD_AVX512 3

/* Runtime CPUID detection (cached) and level resolution. */
int phmmer_cpu_simd_level(void);
int phmmer_resolve_simd(int requested);
const char *phmmer_simd_name(int level);

/*
 * Exact ungapped saturating uint8 local MSV filter recurrence
 * (mathematically invariant to SIMD stripe width W = 1, 32, 64, or CUDA):
 *   prev[i] = (t == 0 || i == 0) ? 0 : dp[t-1][i-1]
 *   dp[t][i] = sat_add_u8(sat_sub_u8(prev[i], bias_b), emit_u8[a * m_len + i])
 *   score = max_{t, i} dp[t][i]
 */
uint8_t phmmer_msv_u8(
    const uint8_t *seq,
    size_t seq_len,
    const uint8_t *emit_u8,
    int32_t m_len,
    int32_t k_alpha,
    uint8_t bias_b,
    uint8_t tbm_b,
    uint8_t tec_b,
    uint8_t *work,
    int32_t simd_level
);

/*
 * Striped width W for a given resolved SIMD level:
 *   AVX-512 -> 64, AVX2 -> 32, scalar -> 1.
 */
int32_t phmmer_msv_stripe_width(int32_t simd_level);

/*
 * Pack row-major emit_u8[(k_alpha+1) * m_len] into Farrar striped layout:
 *   q_seg = (m_len + W - 1) / W
 *   striped_out[(a * q_seg + q) * W + lane] = emit_u8[a * m_len + (lane * q_seg + q)] (0 if OOB)
 * `striped_out` must hold (k_alpha + 1) * q_seg * W bytes.
 */
void phmmer_msv_pack_striped_u8(
    const uint8_t *emit_u8,
    int32_t m_len,
    int32_t k_alpha,
    int32_t simd_level,
    uint8_t *striped_out
);

/*
 * Ultra-fast Farrar striped uint8 local MSV score using pre-packed profile.
 * Keeps DP vectors in registers for q_seg <= 16 (zero DP memory traffic).
 * `work` must hold at least q_seg * W bytes (used only when q_seg > 16).
 */
uint8_t phmmer_msv_striped_u8(
    const uint8_t *seq,
    size_t seq_len,
    const uint8_t *striped_emit,
    int32_t q_seg,
    int32_t k_alpha,
    uint8_t bias_b,
    uint8_t *work,
    int32_t simd_level
);

/*
 * Batch striped MSV across `n_targets` target sequences.
 */
void phmmer_msv_striped_batch_u8(
    const uint8_t *seqs_flat,
    const uint64_t *offsets,
    int32_t start_idx,
    int32_t end_idx,
    const uint8_t *striped_emit,
    int32_t q_seg,
    int32_t k_alpha,
    uint8_t bias_b,
    uint8_t *out_scores,
    uint8_t *work,
    int32_t simd_level
);

/*
 * Sub-striped register-tiled uint8 local MSV (100% bit-exact with scalar/striped).
 * Splits queries into independent L1-resident chunks of Q_CHUNK*W positions
 * (320 for AVX2, 640 for AVX-512), keeping all DP vectors 100% in SIMD registers
 * with zero per-residue DP memory traffic for arbitrarily long queries.
 */
void phmmer_msv_pack_tiled_u8(
    const uint8_t *emit_u8,
    int32_t m_len,
    int32_t k_alpha,
    int32_t simd_level,
    uint8_t *tiled_out
);

uint8_t phmmer_msv_tiled_u8(
    const uint8_t *seq,
    size_t seq_len,
    const uint8_t *tiled_emit,
    int32_t m_len,
    int32_t k_alpha,
    uint8_t bias_b,
    uint8_t *work,
    int32_t simd_level
);

/* Overflow-free 64-bit MSV block stepping & pair length helpers (used by tiled/paired kernels & tests). */
size_t phmmer_msv_plan_blocks(size_t seq_len, size_t *out_last_blk);
size_t phmmer_msv_pair_nmin(size_t len0, size_t len1);

void phmmer_msv_tiled_batch_u8(
    const uint8_t *seqs_flat,
    const uint64_t *offsets,
    int32_t start_idx,
    int32_t end_idx,
    const uint8_t *tiled_emit,
    int32_t m_len,
    int32_t k_alpha,
    uint8_t bias_b,
    uint8_t *out_scores,
    uint8_t *work,
    int32_t simd_level
);

/*
 * Exact fixed-point int32 local Viterbi score (no traceback).
 */
int32_t phmmer_viterbi_i32(
    const uint8_t *seq,
    int32_t seq_len,
    const int32_t *emit_i32,
    int32_t m_len,
    int32_t k_alpha,
    int32_t gap_open,
    int32_t gap_ext,
    int32_t *work_i32,
    int32_t *out_end_m,
    int32_t *out_end_t,
    int32_t simd_level
);

/*
 * Exact fixed-point int32 local Viterbi DP filling a packed 1-byte/cell
 * traceback matrix for null2 composition-bias traceback.
 * Byte layout: bits 0..2 = tb_m (0..5), bit 3 = tb_i (0..1), bit 4 = tb_d (0..1).
 * `tb_packed` must hold (t_len + 1) * (m_win + 1) bytes.
 * `work_i32` must hold at least 4 * (m_win + 1) int32s.
 */
void phmmer_viterbi_tb_i32(
    const uint8_t *seq,
    int32_t t_len,
    const int32_t *emit_i32,
    int32_t m_len,
    int32_t m_win,
    int32_t k_alpha,
    int32_t gap_open,
    int32_t gap_ext,
    int32_t *work_i32,
    uint8_t *tb_packed,
    int32_t simd_level
);

#ifdef __cplusplus
}
#endif

#endif /* PHMMER_KERN_H */
