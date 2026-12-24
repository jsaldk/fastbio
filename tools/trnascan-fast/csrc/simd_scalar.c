#include "simd_kernels.h"

void trnascan_stage1_scan_scalar(
    const uint8_t *enc_seq,
    size_t seq_len,
    size_t n_blocks,
    uint32_t max_ba_dist,
    int32_t b_prefilter,
    int32_t t_arm_thresh,
    int32_t t_arm_strong,
    int32_t a_thresh,
    uint8_t *out_flags)
{
    if (n_blocks == 0) return;
    size_t max_p = (seq_len >= 11) ? (seq_len - 11) : 0;

    for (size_t blk = 0; blk < n_blocks; ++blk) {
        size_t p_start = blk * 64;
        size_t p_end = p_start + 64;
        if (seq_len < 11 || p_start > max_p) {
            out_flags[blk] = 0;
            continue;
        }
        if (p_end > max_p + 1) p_end = max_p + 1;

        uint8_t flag = 0;
        for (size_t p = p_start; p < p_end; ++p) {
            if ((flag & 1) == 0) {
                int32_t bf = 0;
                for (size_t k = 0; k < 11; ++k) {
                    uint8_t b = enc_seq[p + k];
                    if (b > 4) b = 4;
                    bf += (int32_t)TRNA_B_FWD[k][b];
                }
                if (bf >= b_prefilter) {
                    int32_t t_arm = bf + trna_eval_t_stem(enc_seq, seq_len, p);
                    if (t_arm >= t_arm_thresh) {
                        if (t_arm >= t_arm_strong ||
                            trna_has_a_box_fwd(enc_seq, seq_len, p, max_ba_dist, a_thresh)) {
                            flag |= 1;
                        }
                    }
                }
            }
            if ((flag & 2) == 0) {
                int32_t br = 0;
                for (size_t k = 0; k < 11; ++k) {
                    uint8_t b = enc_seq[p + k];
                    if (b > 4) b = 4;
                    br += (int32_t)TRNA_B_REV[k][b];
                }
                if (br >= b_prefilter) {
                    int32_t t_arm = br + trna_eval_t_stem(enc_seq, seq_len, p);
                    if (t_arm >= t_arm_thresh) {
                        if (t_arm >= t_arm_strong ||
                            trna_has_a_box_rev(enc_seq, seq_len, p, max_ba_dist, a_thresh)) {
                            flag |= 2;
                        }
                    }
                }
            }
            if (flag == 3) break;
        }
        out_flags[blk] = flag;
    }
}
