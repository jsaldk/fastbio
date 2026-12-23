#ifndef MM2_SIMD_H
#define MM2_SIMD_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define MM2_NEG_INF (-1000000000)

typedef struct {
    int32_t max_dist_x;
    int32_t max_dist_y;
    int32_t bw;
    int32_t max_iter;
    int32_t avg_span_num;
} Mm2ChainParams;

typedef struct {
    int32_t match_a;
    int32_t mismatch_b;
    int32_t ambig;
    int32_t o1;
    int32_t e1;
    int32_t o2;
    int32_t e2;
    int32_t zdrop;
    int32_t end_bonus;
    int32_t band;
    int32_t mode; /* 0 = global gap-fill, 1 = Z-drop extension */
} Mm2AlignParams;

typedef struct {
    int32_t score;
    int32_t max_q;
    int32_t max_t;
    int32_t n_cigar;
    int32_t zdropped;
} Mm2AlignResult;

/* ISA levels: 0 = scalar, 1 = avx2, 2 = avx512 */
int32_t mm2_cpu_isa_level(void);
void mm2_set_force_isa(int32_t level); /* -1 = auto, 0 = scalar, 1 = avx2, 2 = avx512 */

/* Chaining DP */
void mm2_chain_dp_scalar(
    const uint64_t* rid_rev,
    const int32_t* x,
    const int32_t* y,
    const int32_t* w,
    int32_t n,
    const Mm2ChainParams* p,
    int32_t* out_f,
    int32_t* out_p);

void mm2_chain_dp_avx2(
    const uint64_t* rid_rev,
    const int32_t* x,
    const int32_t* y,
    const int32_t* w,
    int32_t n,
    const Mm2ChainParams* p,
    int32_t* out_f,
    int32_t* out_p);

void mm2_chain_dp_avx512(
    const uint64_t* rid_rev,
    const int32_t* x,
    const int32_t* y,
    const int32_t* w,
    int32_t n,
    const Mm2ChainParams* p,
    int32_t* out_f,
    int32_t* out_p);

void mm2_chain_dp(
    const uint64_t* rid_rev,
    const int32_t* x,
    const int32_t* y,
    const int32_t* w,
    int32_t n,
    const Mm2ChainParams* p,
    int32_t* out_f,
    int32_t* out_p);

/* Banded two-piece affine-gap KSW2 alignment (scalar / AVX2 / AVX-512 / dispatched) */
/* Scratch sizes needed:
 *   dp_buf:   at least 16 * (qlen + 4) int32_t elements
 *   t_rev:    at least (tlen + 16) uint8_t elements
 *   tb_buf:   at least (qlen + tlen + 2) * (((k_max - k_min) >> 1) + 2) uint8_t elements
 *   cigar:    at least (qlen + tlen + 2) uint32_t elements
 */
void mm2_ksw2_extd2_scalar(
    const uint8_t* q, int32_t qlen,
    const uint8_t* t, int32_t tlen,
    const Mm2AlignParams* p,
    int32_t* dp_buf,
    uint8_t* t_rev,
    uint8_t* tb_buf,
    uint32_t* cigar_out,
    Mm2AlignResult* res);

void mm2_ksw2_extd2_avx2(
    const uint8_t* q, int32_t qlen,
    const uint8_t* t, int32_t tlen,
    const Mm2AlignParams* p,
    int32_t* dp_buf,
    uint8_t* t_rev,
    uint8_t* tb_buf,
    uint32_t* cigar_out,
    Mm2AlignResult* res);

void mm2_ksw2_extd2_avx512(
    const uint8_t* q, int32_t qlen,
    const uint8_t* t, int32_t tlen,
    const Mm2AlignParams* p,
    int32_t* dp_buf,
    uint8_t* t_rev,
    uint8_t* tb_buf,
    uint32_t* cigar_out,
    Mm2AlignResult* res);

void mm2_ksw2_extd2(
    const uint8_t* q, int32_t qlen,
    const uint8_t* t, int32_t tlen,
    const Mm2AlignParams* p,
    int32_t* dp_buf,
    uint8_t* t_rev,
    uint8_t* tb_buf,
    uint32_t* cigar_out,
    Mm2AlignResult* res);

/* Shared inline helpers for 100% bit-exact math across all backends */
static inline int32_t mm2_floor_div2(int32_t x) {
    return (x >= 0) ? (x >> 1) : -((-x + 1) >> 1);
}

static inline int32_t mm2_ceil_div2(int32_t x) {
    return mm2_floor_div2(x + 1);
}

static inline int32_t mm2_ilog2_pos(int32_t dd) {
    /* Exact floor(log2(dd)) for 1 <= dd <= 16777215 using bit-exact clz */
    return 31 - __builtin_clz((uint32_t)dd);
}

static inline int32_t mm2_div100(int32_t v) {
    /* Exact integer division v / 100 for 0 <= v <= 2147483647 */
    return (int32_t)(((uint64_t)(uint32_t)v * 0x51EB851FULL) >> 37);
}

static inline int32_t mm2_chain_beta(int32_t dd, int32_t avg_span_num) {
    if (dd == 0) return 0;
    return mm2_div100(dd * avg_span_num) + (mm2_ilog2_pos(dd) >> 1);
}

static inline int32_t mm2_sub_score(uint8_t qa, uint8_t tb, int32_t match_a, int32_t mismatch_b, int32_t ambig) {
    if (qa >= 4 || tb >= 4) return ambig;
    return (qa == tb) ? match_a : -mismatch_b;
}

static inline void mm2_compute_band(
    int32_t qlen, int32_t tlen, int32_t band, int32_t mode,
    int32_t* out_k_min, int32_t* out_k_max, int32_t* out_diag_stride
) {
    int32_t k_min, k_max;
    if (mode == 0) {
        int32_t diff = tlen - qlen;
        k_min = (diff < 0 ? diff : 0) - band;
        k_max = (diff > 0 ? diff : 0) + band;
    } else {
        k_min = -band;
        k_max = band;
    }
    if (k_min < -qlen) k_min = -qlen;
    if (k_max > tlen) k_max = tlen;
    *out_k_min = k_min;
    *out_k_max = k_max;
    *out_diag_stride = ((k_max - k_min) >> 1) + 2;
}

static inline int32_t mm2_traceback_cigar(
    const uint8_t* tb_buf,
    int32_t diag_stride,
    int32_t k_max,
    int32_t end_i,
    int32_t end_j,
    uint32_t* cigar_out
) {
    int32_t ci = end_i;
    int32_t cj = end_j;
    int32_t state = 0;
    int32_t n_ops = 0;

    while (ci > 0 && cj > 0) {
        int32_t d = ci + cj;
        int32_t i_lo_band = mm2_ceil_div2(d - k_max);
        uint8_t b = tb_buf[(size_t)d * (size_t)diag_stride + (size_t)(ci - i_lo_band)];
        if (state == 0) {
            state = (int32_t)(b & 7u);
        }
        uint32_t op;
        if (state == 0) {
            op = 0u; /* M */
            ci -= 1;
            cj -= 1;
            state = 0;
        } else if (state == 1) {
            op = 2u; /* D */
            cj -= 1;
            state = (b & 8u) ? 1 : 0;
        } else if (state == 2) {
            op = 1u; /* I */
            ci -= 1;
            state = (b & 16u) ? 2 : 0;
        } else if (state == 3) {
            op = 2u; /* D */
            cj -= 1;
            state = (b & 32u) ? 3 : 0;
        } else {
            op = 1u; /* I */
            ci -= 1;
            state = (b & 64u) ? 4 : 0;
        }
        if (n_ops > 0 && (cigar_out[n_ops - 1] & 0xFu) == op) {
            cigar_out[n_ops - 1] += 16u;
        } else {
            cigar_out[n_ops++] = (1u << 4) | op;
        }
    }
    if (ci > 0) {
        if (n_ops > 0 && (cigar_out[n_ops - 1] & 0xFu) == 1u) {
            cigar_out[n_ops - 1] += ((uint32_t)ci << 4);
        } else {
            cigar_out[n_ops++] = ((uint32_t)ci << 4) | 1u;
        }
    }
    if (cj > 0) {
        if (n_ops > 0 && (cigar_out[n_ops - 1] & 0xFu) == 2u) {
            cigar_out[n_ops - 1] += ((uint32_t)cj << 4);
        } else {
            cigar_out[n_ops++] = ((uint32_t)cj << 4) | 2u;
        }
    }
    /* Reverse to forward order */
    for (int32_t l = 0, r = n_ops - 1; l < r; ++l, --r) {
        uint32_t tmp = cigar_out[l];
        cigar_out[l] = cigar_out[r];
        cigar_out[r] = tmp;
    }
    return n_ops;
}

#ifdef __cplusplus
}
#endif

#endif /* MM2_SIMD_H */
