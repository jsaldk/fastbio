#ifndef DIAMOND_FAST_SIMD_KERNELS_H
#define DIAMOND_FAST_SIMD_KERNELS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    uint8_t  offsets[16];
    uint32_t weight;
    uint32_t span;
    uint64_t bloom_off;
    uint32_t bloom_mask;
    uint32_t bucket_mask;
    uint64_t bucket_off;
    uint64_t entry_off;
    uint32_t num_entries;
    uint32_t pad;
} DfShapeDesc;

typedef struct {
    uint32_t qid;
    uint32_t tid;
    int32_t  diag;
    int32_t  d_lo;
    int32_t  d_hi;
    int32_t  score;
} DfUngappedHit;

typedef struct {
    uint32_t qid;
    uint32_t tid;
    int32_t  center_diag;
    int32_t  band_half;
} DfSwTask;

typedef struct {
    int32_t score;
    int32_t q_end;
    int32_t t_end;
    int32_t pad;
} DfSwScoreResult;

typedef struct {
    const uint8_t*     q_seqs;
    const uint8_t*     q_red;
    const uint64_t*    q_offsets;
    const uint32_t*    q_lengths;
    uint32_t           num_queries;
    const DfShapeDesc* shapes;
    uint32_t           num_shapes;
    const uint64_t*    bloom_words;
    const uint32_t*    bucket_starts;
    const uint64_t*    entry_keys;
    const uint64_t*    entry_vals;
    const int8_t*      mat32;
    int32_t            xdrop_ungap;
    int32_t            ungapped_cutoff;
} DfSeedCtx;

typedef void (*DfEmitHitFn)(void* ctx, DfUngappedHit hit);

int         df_simd_isa_id(void);
const char* df_simd_isa_name(void);

uint64_t df_mask_tantan_periods_dispatch(const uint8_t* red, size_t len, uint32_t max_p);
uint64_t df_mask_tantan_periods_scalar(const uint8_t* red, size_t len, uint32_t max_p);
uint64_t df_mask_tantan_periods_avx2(const uint8_t* red, size_t len, uint32_t max_p);
uint64_t df_mask_tantan_periods_avx512(const uint8_t* red, size_t len, uint32_t max_p);

void df_scan_targets_dispatch(
    const DfSeedCtx* ctx,
    const uint8_t*   t_seqs,
    const uint64_t*  t_offsets,
    const uint32_t*  t_lengths,
    uint32_t         t_lo,
    uint32_t         t_hi,
    DfEmitHitFn      emit,
    void*            emit_ctx);

void df_banded_sw_batch_dispatch(
    const DfSwTask*  tasks,
    size_t           num_tasks,
    const uint8_t*   q_seqs,
    const int8_t*    q_bias,
    const uint64_t*  q_offsets,
    const uint32_t*  q_lengths,
    const uint8_t*   t_seqs,
    const uint64_t*  t_offsets,
    const uint32_t*  t_lengths,
    const int8_t*    mat32,
    int32_t          gap_open,
    int32_t          gap_extend,
    DfSwScoreResult* out);

/* Per-ISA entry points */
void df_scan_targets_scalar(
    const DfSeedCtx* ctx, const uint8_t* t_seqs, const uint64_t* t_offsets,
    const uint32_t* t_lengths, uint32_t t_lo, uint32_t t_hi, DfEmitHitFn emit, void* emit_ctx);
void df_scan_targets_avx2(
    const DfSeedCtx* ctx, const uint8_t* t_seqs, const uint64_t* t_offsets,
    const uint32_t* t_lengths, uint32_t t_lo, uint32_t t_hi, DfEmitHitFn emit, void* emit_ctx);
void df_scan_targets_avx512(
    const DfSeedCtx* ctx, const uint8_t* t_seqs, const uint64_t* t_offsets,
    const uint32_t* t_lengths, uint32_t t_lo, uint32_t t_hi, DfEmitHitFn emit, void* emit_ctx);

void df_banded_sw_batch_scalar(
    const DfSwTask* tasks, size_t num_tasks,
    const uint8_t* q_seqs, const int8_t* q_bias, const uint64_t* q_offsets, const uint32_t* q_lengths,
    const uint8_t* t_seqs, const uint64_t* t_offsets, const uint32_t* t_lengths,
    const int8_t* mat32, int32_t gap_open, int32_t gap_extend, DfSwScoreResult* out);
void df_banded_sw_batch_avx2(
    const DfSwTask* tasks, size_t num_tasks,
    const uint8_t* q_seqs, const int8_t* q_bias, const uint64_t* q_offsets, const uint32_t* q_lengths,
    const uint8_t* t_seqs, const uint64_t* t_offsets, const uint32_t* t_lengths,
    const int8_t* mat32, int32_t gap_open, int32_t gap_extend, DfSwScoreResult* out);
void df_banded_sw_batch_avx512(
    const DfSwTask* tasks, size_t num_tasks,
    const uint8_t* q_seqs, const int8_t* q_bias, const uint64_t* q_offsets, const uint32_t* q_lengths,
    const uint8_t* t_seqs, const uint64_t* t_offsets, const uint32_t* t_lengths,
    const int8_t* mat32, int32_t gap_open, int32_t gap_extend, DfSwScoreResult* out);

/* Inline helpers shared bit-for-bit by scalar, AVX2, AVX-512 */
static inline uint64_t df_mix64(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}

static const uint8_t DF_AA_TO_RED13[32] = {
    0, 2, 4, 3, 10, 4, 3, 11, 9, 5, 6, 2, 6, 7, 12, 1,
    1, 8, 7, 5,  3, 3, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13
};

static inline int32_t df_ungapped_xdrop(
    const uint8_t* q, int32_t qlen, int32_t qpos,
    const uint8_t* t, int32_t tlen, int32_t tpos,
    const int8_t* mat32, int32_t xdrop) {
    int32_t best_r = 0, cur = 0;
    int32_t qi = qpos, ti = tpos;
    while (qi < qlen && ti < tlen) {
        cur += (int32_t)mat32[((uint32_t)(q[qi] & 0x1Fu) << 5) | (uint32_t)(t[ti] & 0x1Fu)];
        if (cur > best_r) {
            best_r = cur;
        } else if (best_r - cur > xdrop) {
            break;
        }
        qi++;
        ti++;
    }
    int32_t best_l = 0;
    cur = 0;
    qi = qpos - 1;
    ti = tpos - 1;
    while (qi >= 0 && ti >= 0) {
        cur += (int32_t)mat32[((uint32_t)(q[qi] & 0x1Fu) << 5) | (uint32_t)(t[ti] & 0x1Fu)];
        if (cur > best_l) {
            best_l = cur;
        } else if (best_l - cur > xdrop) {
            break;
        }
        qi--;
        ti--;
    }
    return best_r + best_l;
}

#ifdef __cplusplus
}
#endif

#endif /* DIAMOND_FAST_SIMD_KERNELS_H */
