/*
 * mafft-fast CUDA C ABI (loaded dynamically via dlopen; zero link-time CUDA
 * dependency in the main binary).
 *
 * Implements warp-per-pair register-only __shfl_up_sync anti-diagonal wavefront
 * all-pairs DP + L2-hot device traceback for L-INS-i (L__align11) and G-INS-i
 * (G__align11), matching the exact integer recurrence of csrc/mafft_dp_template.h.
 */
#ifndef MAFFT_CUDA_H
#define MAFFT_CUDA_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Returns 1 if CUDA device `gpu_id` (or 0 if < 0) is usable, else 0. */
int mafft_cuda_available(int gpu_id);

/* Writes a single-line human-readable GPU description into `buf`.
 * Returns 0 on success, non-zero on error. */
int mafft_cuda_device_info(int gpu_id, char *buf, int buf_len);

/* Align `n_pairs` pairs (pair_i[p], pair_j[p]) on GPU `gpu_id`.
 *
 * Sequences are pre-encoded to alphabet codes in [0, n_alpha_stride - 1],
 * where index (n_alpha_stride - 1) is the all-zero row/col for unscored chars.
 * `mtx` is row-major [n_alpha_stride * n_alpha_stride].
 *
 * Outputs per pair p:
 *   out_score[p] : maxwm (local) or final wm (global)
 *   out_off1[p]  : offset1 in seq1 (0 for global)
 *   out_off2[p]  : offset2 in seq2 (0 for global)
 *   out_nops[p]  : number of ops written to out_ops[op_offs[p]..], or -1 if
 *                  this pair exceeded GPU scratch limits (caller falls back)
 *   out_ops      : forward op stream (0=Match, 1=Delete, 2=Insert)
 *
 * Returns 0 on success, non-zero on CUDA/alloc error.
 */
int mafft_cuda_align_pairs(
    int gpu_id,
    int is_global,
    int head_gap,
    int tail_gap,
    int n_seqs,
    const uint8_t *flat_seqs,
    const int32_t *seq_offs,
    const int32_t *seq_lens,
    int n_alpha_stride,
    const int32_t *mtx,
    int32_t open_pen,
    int32_t ext_pen,
    int32_t thr,
    int n_pairs,
    const int32_t *pair_i,
    const int32_t *pair_j,
    int32_t *out_score,
    int32_t *out_off1,
    int32_t *out_off2,
    int32_t *out_nops,
    const int64_t *op_offs,
    uint8_t *out_ops
);

#ifdef __cplusplus
}
#endif

#endif
