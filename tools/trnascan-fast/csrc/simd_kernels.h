#ifndef TRNASCAN_SIMD_KERNELS_H
#define TRNASCAN_SIMD_KERNELS_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* SIMD backend selectors */
#define TRNASCAN_SIMD_AUTO   0
#define TRNASCAN_SIMD_SCALAR 1
#define TRNASCAN_SIMD_AVX2   2
#define TRNASCAN_SIMD_AVX512 3

/*
 * Shared exact integer Stage 1 scoring tables (derived from published tRNA
 * Sprinzl 1998 / Pavesi et al. 1994 / Lowe & Eddy 1997 consensus motifs).
 * Base encoding: 0=A, 1=C, 2=G, 3=T, 4=N (values >=4 treated as N).
 *
 * 11-nt B-box (Sprinzl 52..62: R52 G53 T54 T55 C56 R57 A58 N59 Y60 C61 Y62).
 * Sum across all 11 positions is strictly within [-64, +86] -> exact in int8_t!
 */
static const int8_t TRNA_B_FWD[11][16] = {
    /* k=0  (52) */ {  2,  0,  3,  0, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4 },
    /* k=1  (53) */ { -3, -5, 10, -5, -8, -8, -8, -8, -8, -8, -8, -8, -8, -8, -8, -8 },
    /* k=2  (54) */ {  1, -4, -5, 10, -8, -8, -8, -8, -8, -8, -8, -8, -8, -8, -8, -8 },
    /* k=3  (55) */ { -5, -3, -6, 11, -8, -8, -8, -8, -8, -8, -8, -8, -8, -8, -8, -8 },
    /* k=4  (56) */ { -6, 11, -6, -2, -8, -8, -8, -8, -8, -8, -8, -8, -8, -8, -8, -8 },
    /* k=5  (57) */ {  7, -5,  8, -5, -8, -8, -8, -8, -8, -8, -8, -8, -8, -8, -8, -8 },
    /* k=6  (58) */ { 10, -4, -2, -4, -8, -8, -8, -8, -8, -8, -8, -8, -8, -8, -8, -8 },
    /* k=7  (59) */ {  3,  0,  2,  2, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4 },
    /* k=8  (60) */ { -2,  5, -4,  7, -6, -6, -6, -6, -6, -6, -6, -6, -6, -6, -6, -6 },
    /* k=9  (61) */ { -5, 10, -5, -2, -8, -8, -8, -8, -8, -8, -8, -8, -8, -8, -8, -8 },
    /* k=10 (62) */ {  0,  3,  0,  2, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4 },
};

/* Reverse-complement of TRNA_B_FWD: B_REV[k][b] = B_FWD[10-k][3-b] for b<4 */
static const int8_t TRNA_B_REV[11][16] = {
    /* k=0  <- 10 */ {  2,  0,  3,  0, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4 },
    /* k=1  <- 9  */ { -2, -5, 10, -5, -8, -8, -8, -8, -8, -8, -8, -8, -8, -8, -8, -8 },
    /* k=2  <- 8  */ {  7, -4,  5, -2, -6, -6, -6, -6, -6, -6, -6, -6, -6, -6, -6, -6 },
    /* k=3  <- 7  */ {  2,  2,  0,  3, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4 },
    /* k=4  <- 6  */ { -4, -2, -4, 10, -8, -8, -8, -8, -8, -8, -8, -8, -8, -8, -8, -8 },
    /* k=5  <- 5  */ { -5,  8, -5,  7, -8, -8, -8, -8, -8, -8, -8, -8, -8, -8, -8, -8 },
    /* k=6  <- 4  */ { -2, -6, 11, -6, -8, -8, -8, -8, -8, -8, -8, -8, -8, -8, -8, -8 },
    /* k=7  <- 3  */ { 11, -6, -3, -5, -8, -8, -8, -8, -8, -8, -8, -8, -8, -8, -8, -8 },
    /* k=8  <- 2  */ { 10, -5, -4,  1, -8, -8, -8, -8, -8, -8, -8, -8, -8, -8, -8, -8 },
    /* k=9  <- 1  */ { -5, 10, -5, -3, -8, -8, -8, -8, -8, -8, -8, -8, -8, -8, -8, -8 },
    /* k=10 <- 0  */ {  0,  3,  0,  2, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4 },
};

/* 7-nt core A-box (Sprinzl 8..14: T8 R9 G10 Y11 N12 N13 A14) */
static const int8_t TRNA_A_FWD[7][5] = {
    /* 8  */ { -2, -2, -3,  8, -4 },
    /* 9  */ {  4, -1,  4, -1, -4 },
    /* 10 */ {  0, -3,  8, -2, -4 },
    /* 11 */ { -2,  5, -2,  4, -4 },
    /* 12 */ {  1,  2,  2,  2, -2 },
    /* 13 */ {  1,  3,  1,  3, -2 },
    /* 14 */ {  8, -3,  0, -3, -4 },
};

/* Reverse-complement of TRNA_A_FWD: A_REV[k][b] = A_FWD[6-k][3-b] for b<4 */
static const int8_t TRNA_A_REV[7][5] = {
    /* 0 <- 6 */ { -3,  0, -3,  8, -4 },
    /* 1 <- 5 */ {  3,  1,  3,  1, -2 },
    /* 2 <- 4 */ {  2,  2,  2,  1, -2 },
    /* 3 <- 3 */ {  4, -2,  5, -2, -4 },
    /* 4 <- 2 */ { -2,  8, -3,  0, -4 },
    /* 5 <- 1 */ { -1,  4, -1,  4, -4 },
    /* 6 <- 0 */ {  8, -3, -2, -2, -4 },
};

/* Symmetric Watson-Crick + G-U base pair score table (5x5) */
static const int8_t TRNA_PAIR_SCORE[5][5] = {
    /* A */ { -4, -4, -4,  5, -4 },
    /* C */ { -4, -4,  6, -4, -4 },
    /* G */ { -4,  6, -4,  3, -4 },
    /* T */ {  5, -4,  3, -4, -4 },
    /* N */ { -4, -4, -4, -4, -4 },
};

static inline int32_t trna_eval_t_stem(const uint8_t *enc, size_t seq_len, size_t p) {
    /* T-stem pairs: (p-3+i, p+13-i) for i=0..4; symmetric for + and - strands! */
    if (p < 3 || p + 13 >= seq_len) return -20;
    int32_t s = 0;
    for (size_t i = 0; i < 5; ++i) {
        uint8_t b1 = enc[p - 3 + i];
        uint8_t b2 = enc[p + 13 - i];
        if (b1 > 4) b1 = 4;
        if (b2 > 4) b2 = 4;
        s += (int32_t)TRNA_PAIR_SCORE[b1][b2];
    }
    return s;
}

static inline int32_t trna_has_a_box_fwd(
    const uint8_t *enc,
    size_t seq_len,
    size_t p,
    uint32_t max_ba_dist,
    int32_t a_thresh)
{
    /* t_pos = p - 3; A-box (pos 8) is upstream in [t_pos - max_ba_dist, t_pos - 24] */
    if (p < 27) return 0;
    size_t t_pos = p - 3;
    size_t lo = (t_pos > (size_t)max_ba_dist) ? (t_pos - (size_t)max_ba_dist) : 0;
    size_t hi = (t_pos >= 24) ? (t_pos - 24) : 0;
    if (lo > hi || hi + 14 > seq_len) {
        if (seq_len < 14) return 0;
        if (hi + 14 > seq_len) hi = seq_len - 14;
        if (lo > hi) return 0;
    }
    for (size_t a = lo; a <= hi; ++a) {
        int32_t sc = 0;
        for (size_t k = 0; k < 7; ++k) {
            uint8_t b = enc[a + k];
            if (b > 4) b = 4;
            sc += (int32_t)TRNA_A_FWD[k][b];
        }
        if (sc + 10 < a_thresh) continue;
        /* Check conserved G18-G19 in [a+8 .. a+13] */
        int32_t gg_bonus = -4;
        for (size_t g = a + 8; g <= a + 12 && g + 1 < seq_len; ++g) {
            if (enc[g] == 2 && enc[g + 1] == 2) {
                gg_bonus = 10;
                break;
            }
            if (enc[g] == 2 && gg_bonus < 3) {
                gg_bonus = 3;
            }
        }
        if (sc + gg_bonus >= a_thresh) return 1;
    }
    return 0;
}

static inline int32_t trna_has_a_box_rev(
    const uint8_t *enc,
    size_t seq_len,
    size_t p,
    uint32_t max_ba_dist,
    int32_t a_thresh)
{
    /* Reverse-strand B-box at p: T-arm 5' end on - strand is t_end_g = p + 13.
       A-box 7-mer on genomic coords spans [a .. a+6] where a+6 is Sprinzl pos 8 (downstream on + = upstream on -).
       Distance from t_end_g to pos 8 (a+6) is in [24 .. max_ba_dist], so a in [t_end_g + 18 .. t_end_g + max_ba_dist - 6]. */
    size_t t_end_g = p + 13;
    size_t lo = t_end_g + 18;
    size_t hi = t_end_g + (size_t)max_ba_dist;
    if (hi >= 6) hi -= 6;
    if (seq_len < 7 || lo + 7 > seq_len) return 0;
    if (hi + 7 > seq_len) hi = seq_len - 7;
    if (lo > hi) return 0;

    for (size_t a = lo; a <= hi; ++a) {
        int32_t sc = 0;
        for (size_t k = 0; k < 7; ++k) {
            uint8_t b = enc[a + k];
            if (b > 4) b = 4;
            sc += (int32_t)TRNA_A_REV[k][b];
        }
        if (sc + 10 < a_thresh) continue;
        /* Reverse-complement of G18-G19 is C-C (1,1) at genomic [a-7 .. a-2] (exact mirror of [a+8..a+13]) */
        int32_t cc_bonus = -4;
        if (a >= 3) {
            size_t g_lo = (a >= 7) ? (a - 7) : 0;
            size_t g_hi = a - 3;
            for (size_t g = g_lo; g <= g_hi && g + 1 < seq_len; ++g) {
                if (enc[g] == 1 && enc[g + 1] == 1) {
                    cc_bonus = 10;
                    break;
                }
                if (enc[g] == 1 && cc_bonus < 3) {
                    cc_bonus = 3;
                }
            }
        }
        if (sc + cc_bonus >= a_thresh) return 1;
    }
    return 0;
}

int32_t trnascan_simd_detect_best(void);
const char *trnascan_simd_name(int32_t kind);

void trnascan_stage1_scan_blocks(
    int32_t simd_mode,
    const uint8_t *enc_seq,
    size_t seq_len,
    size_t n_blocks,
    uint32_t max_ba_dist,
    int32_t b_prefilter,
    int32_t t_arm_thresh,
    int32_t t_arm_strong,
    int32_t a_thresh,
    uint8_t *out_flags);

void trnascan_stage1_scan_scalar(
    const uint8_t *enc_seq,
    size_t seq_len,
    size_t n_blocks,
    uint32_t max_ba_dist,
    int32_t b_prefilter,
    int32_t t_arm_thresh,
    int32_t t_arm_strong,
    int32_t a_thresh,
    uint8_t *out_flags);

void trnascan_stage1_scan_avx2(
    const uint8_t *enc_seq,
    size_t seq_len,
    size_t n_blocks,
    uint32_t max_ba_dist,
    int32_t b_prefilter,
    int32_t t_arm_thresh,
    int32_t t_arm_strong,
    int32_t a_thresh,
    uint8_t *out_flags);

void trnascan_stage1_scan_avx512(
    const uint8_t *enc_seq,
    size_t seq_len,
    size_t n_blocks,
    uint32_t max_ba_dist,
    int32_t b_prefilter,
    int32_t t_arm_thresh,
    int32_t t_arm_strong,
    int32_t a_thresh,
    uint8_t *out_flags);

#ifdef __cplusplus
}
#endif

#endif /* TRNASCAN_SIMD_KERNELS_H */
