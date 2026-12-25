#include "simd_kernels.h"

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>

void trnascan_stage1_scan_avx512(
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
    if (seq_len < 11) {
        for (size_t blk = 0; blk < n_blocks; ++blk) out_flags[blk] = 0;
        return;
    }

    __m512i lut_fwd[11];
    __m512i lut_rev[11];
    for (int k = 0; k < 11; ++k) {
        __m128i lf = _mm_loadu_si128((const __m128i *)TRNA_B_FWD[k]);
        __m128i lr = _mm_loadu_si128((const __m128i *)TRNA_B_REV[k]);
        lut_fwd[k] = _mm512_broadcast_i32x4(lf);
        lut_rev[k] = _mm512_broadcast_i32x4(lr);
    }

    const __m512i v_four = _mm512_set1_epi8(4);
    int32_t pre_m1 = b_prefilter - 1;
    if (pre_m1 < -128) pre_m1 = -128;
    if (pre_m1 > 127) pre_m1 = 127;
    const __m512i v_thresh = _mm512_set1_epi8((char)pre_m1);

    size_t max_p = seq_len - 11;

    for (size_t blk = 0; blk < n_blocks; ++blk) {
        size_t p_start = blk * 64;
        if (p_start > max_p) {
            out_flags[blk] = 0;
            continue;
        }
        size_t p_end = p_start + 64;
        if (p_end > max_p + 1) p_end = max_p + 1;

        uint8_t flag = 0;
        size_t p = p_start;

        if (p + 64 <= p_end && p + 74 <= seq_len) {
            __m512i acc_f = _mm512_setzero_si512();
            __m512i acc_r = _mm512_setzero_si512();

            if (p + 80 <= seq_len) {
                __m512i w0 = _mm512_min_epu8(_mm512_loadu_si512((const void *)(enc_seq + p)), v_four);
                __m512i w1 = _mm512_min_epu8(_mm512_loadu_si512((const void *)(enc_seq + p + 16)), v_four);
                acc_f = _mm512_add_epi8(acc_f, _mm512_shuffle_epi8(lut_fwd[0], w0));
                acc_r = _mm512_add_epi8(acc_r, _mm512_shuffle_epi8(lut_rev[0], w0));
                acc_f = _mm512_add_epi8(acc_f, _mm512_shuffle_epi8(lut_fwd[1], _mm512_alignr_epi8(w1, w0, 1)));
                acc_r = _mm512_add_epi8(acc_r, _mm512_shuffle_epi8(lut_rev[1], _mm512_alignr_epi8(w1, w0, 1)));
                acc_f = _mm512_add_epi8(acc_f, _mm512_shuffle_epi8(lut_fwd[2], _mm512_alignr_epi8(w1, w0, 2)));
                acc_r = _mm512_add_epi8(acc_r, _mm512_shuffle_epi8(lut_rev[2], _mm512_alignr_epi8(w1, w0, 2)));
                acc_f = _mm512_add_epi8(acc_f, _mm512_shuffle_epi8(lut_fwd[3], _mm512_alignr_epi8(w1, w0, 3)));
                acc_r = _mm512_add_epi8(acc_r, _mm512_shuffle_epi8(lut_rev[3], _mm512_alignr_epi8(w1, w0, 3)));
                acc_f = _mm512_add_epi8(acc_f, _mm512_shuffle_epi8(lut_fwd[4], _mm512_alignr_epi8(w1, w0, 4)));
                acc_r = _mm512_add_epi8(acc_r, _mm512_shuffle_epi8(lut_rev[4], _mm512_alignr_epi8(w1, w0, 4)));
                acc_f = _mm512_add_epi8(acc_f, _mm512_shuffle_epi8(lut_fwd[5], _mm512_alignr_epi8(w1, w0, 5)));
                acc_r = _mm512_add_epi8(acc_r, _mm512_shuffle_epi8(lut_rev[5], _mm512_alignr_epi8(w1, w0, 5)));
                acc_f = _mm512_add_epi8(acc_f, _mm512_shuffle_epi8(lut_fwd[6], _mm512_alignr_epi8(w1, w0, 6)));
                acc_r = _mm512_add_epi8(acc_r, _mm512_shuffle_epi8(lut_rev[6], _mm512_alignr_epi8(w1, w0, 6)));
                acc_f = _mm512_add_epi8(acc_f, _mm512_shuffle_epi8(lut_fwd[7], _mm512_alignr_epi8(w1, w0, 7)));
                acc_r = _mm512_add_epi8(acc_r, _mm512_shuffle_epi8(lut_rev[7], _mm512_alignr_epi8(w1, w0, 7)));
                acc_f = _mm512_add_epi8(acc_f, _mm512_shuffle_epi8(lut_fwd[8], _mm512_alignr_epi8(w1, w0, 8)));
                acc_r = _mm512_add_epi8(acc_r, _mm512_shuffle_epi8(lut_rev[8], _mm512_alignr_epi8(w1, w0, 8)));
                acc_f = _mm512_add_epi8(acc_f, _mm512_shuffle_epi8(lut_fwd[9], _mm512_alignr_epi8(w1, w0, 9)));
                acc_r = _mm512_add_epi8(acc_r, _mm512_shuffle_epi8(lut_rev[9], _mm512_alignr_epi8(w1, w0, 9)));
                acc_f = _mm512_add_epi8(acc_f, _mm512_shuffle_epi8(lut_fwd[10], _mm512_alignr_epi8(w1, w0, 10)));
                acc_r = _mm512_add_epi8(acc_r, _mm512_shuffle_epi8(lut_rev[10], _mm512_alignr_epi8(w1, w0, 10)));
            } else {
                for (int k = 0; k < 11; ++k) {
                    __m512i raw = _mm512_loadu_si512((const void *)(enc_seq + p + (size_t)k));
                    __m512i idx = _mm512_min_epu8(raw, v_four);
                    acc_f = _mm512_add_epi8(acc_f, _mm512_shuffle_epi8(lut_fwd[k], idx));
                    acc_r = _mm512_add_epi8(acc_r, _mm512_shuffle_epi8(lut_rev[k], idx));
                }
            }

            uint64_t mf = (uint64_t)_mm512_cmpgt_epi8_mask(acc_f, v_thresh);
            if (mf != 0) {
                int8_t scores_f[64];
                _mm512_storeu_si512((void *)scores_f, acc_f);
                while (mf != 0) {
                    int bit = __builtin_ctzll(mf);
                    mf &= mf - 1;
                    size_t pos = p + (size_t)bit;
                    int32_t bf = (int32_t)scores_f[bit];
                    int32_t t_arm = bf + trna_eval_t_stem(enc_seq, seq_len, pos);
                    if (t_arm >= t_arm_thresh) {
                        if (t_arm >= t_arm_strong ||
                            trna_has_a_box_fwd(enc_seq, seq_len, pos, max_ba_dist, a_thresh)) {
                            flag |= 1;
                            break;
                        }
                    }
                }
            }

            uint64_t mr = (uint64_t)_mm512_cmpgt_epi8_mask(acc_r, v_thresh);
            if (mr != 0) {
                int8_t scores_r[64];
                _mm512_storeu_si512((void *)scores_r, acc_r);
                while (mr != 0) {
                    int bit = __builtin_ctzll(mr);
                    mr &= mr - 1;
                    size_t pos = p + (size_t)bit;
                    int32_t br = (int32_t)scores_r[bit];
                    int32_t t_arm = br + trna_eval_t_stem(enc_seq, seq_len, pos);
                    if (t_arm >= t_arm_thresh) {
                        if (t_arm >= t_arm_strong ||
                            trna_has_a_box_rev(enc_seq, seq_len, pos, max_ba_dist, a_thresh)) {
                            flag |= 2;
                            break;
                        }
                    }
                }
            }
            p += 64;
        }

        /* Scalar tail */
        for (; p < p_end && flag != 3; ++p) {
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
        }
        out_flags[blk] = flag;
    }
}
#endif
