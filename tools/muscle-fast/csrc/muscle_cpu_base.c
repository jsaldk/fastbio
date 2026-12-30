/* muscle_cpu_base.c - portable x86-64 baseline unit + runtime ISA dispatch. */
#include "muscle_kernels.h"

#define MF_SUFFIX(n) mf_base_##n
#include "muscle_dp_impl.h"
#undef MF_SUFFIX

/* implemented in muscle_cpu_avx2.c / muscle_cpu_avx512.c */
uint32_t mf_avx2_pair_post(const mf_hmm_t *, const uint8_t *, uint32_t, const uint8_t *, uint32_t,
                           float *, uint32_t *, mf_entry_t *, float *);
void mf_avx2_pair_post_batch(const mf_hmm_t *, mf_pair_task_t *, uint32_t, float *, uint64_t);
uint64_t mf_avx2_batch_work_floats(const mf_pair_task_t *, uint32_t);
void mf_avx2_cons_pair(const mf_sparse_store_t *, uint32_t, uint32_t, float, float *, float *);
void mf_avx2_build_post_rows(const mf_sparse_store_t *, uint32_t, uint32_t, uint32_t, const uint32_t *,
                             const uint32_t *, const uint64_t *, const uint32_t *, const uint32_t *,
                             uint32_t, const uint32_t *, const uint32_t *, const uint64_t *, uint32_t, float *);
uint32_t mf_avx2_ea_dp_traceback_simd(const float *, uint32_t, uint32_t, float *, uint8_t *, uint8_t *, float *);
uint32_t mf_avx2_align_profiles(const mf_sparse_store_t *, uint32_t, const uint32_t *, const uint32_t *, const uint64_t *,
                                uint32_t, const uint32_t *, const uint32_t *, const uint64_t *,
                                uint32_t, uint32_t, float *, float *, uint8_t *, uint8_t *, float *);
uint32_t mf_avx512_pair_post(const mf_hmm_t *, const uint8_t *, uint32_t, const uint8_t *, uint32_t,
                             float *, uint32_t *, mf_entry_t *, float *);
void mf_avx512_pair_post_batch(const mf_hmm_t *, mf_pair_task_t *, uint32_t, float *, uint64_t);
uint64_t mf_avx512_batch_work_floats(const mf_pair_task_t *, uint32_t);
void mf_avx512_cons_pair(const mf_sparse_store_t *, uint32_t, uint32_t, float, float *, float *);
void mf_avx512_build_post_rows(const mf_sparse_store_t *, uint32_t, uint32_t, uint32_t, const uint32_t *,
                               const uint32_t *, const uint64_t *, const uint32_t *, const uint32_t *,
                               uint32_t, const uint32_t *, const uint32_t *, const uint64_t *, uint32_t, float *);
uint32_t mf_avx512_ea_dp_traceback_simd(const float *, uint32_t, uint32_t, float *, uint8_t *, uint8_t *, float *);
uint32_t mf_avx512_align_profiles(const mf_sparse_store_t *, uint32_t, const uint32_t *, const uint32_t *, const uint64_t *,
                                  uint32_t, const uint32_t *, const uint32_t *, const uint64_t *,
                                  uint32_t, uint32_t, float *, float *, uint8_t *, uint8_t *, float *);

static int g_isa = -1;
static int g_forced = -1;

static int detect_isa(void) {
    __builtin_cpu_init();
    int avx2 = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
    int avx512 = avx2 && __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
                 __builtin_cpu_supports("avx512vl") && __builtin_cpu_supports("avx512dq");
    if (avx512) return 3;
    if (avx2) return 2;
    return 0;
}

int mf_cpu_isa(void) {
    if (g_isa < 0) {
        int d = detect_isa();
        if (g_forced >= 0 && g_forced <= d) d = g_forced;
        g_isa = d;
    }
    return g_isa;
}

void mf_force_isa(int level) {
    g_forced = level;
    g_isa = -1;
}

uint64_t mf_pair_work_floats(uint32_t lx, uint32_t ly) { return mf_base_work_floats(lx, ly); }

void mf_fwd_full(const mf_hmm_t *h, const uint8_t *x, uint32_t lx, const uint8_t *y, uint32_t ly, float *f) {
    mf_base_fwd_full(h, x, lx, y, ly, f);
}
void mf_bwd_full(const mf_hmm_t *h, const uint8_t *x, uint32_t lx, const uint8_t *y, uint32_t ly, float *f) {
    mf_base_bwd_full(h, x, lx, y, ly, f);
}

uint32_t mf_pair_post(const mf_hmm_t *h, const uint8_t *x, uint32_t lx, const uint8_t *y, uint32_t ly,
                      float *work, uint32_t *offsets, mf_entry_t *entries, float *ea) {
    switch (mf_cpu_isa()) {
    case 3: return mf_avx512_pair_post(h, x, lx, y, ly, work, offsets, entries, ea);
    case 2: return mf_avx2_pair_post(h, x, lx, y, ly, work, offsets, entries, ea);
    default: return mf_base_pair_post_scalar(h, x, lx, y, ly, work, offsets, entries, ea);
    }
}

uint64_t mf_pair_batch_work_floats(const mf_pair_task_t *t, uint32_t count) {
    switch (mf_cpu_isa()) {
    case 3: return mf_avx512_batch_work_floats(t, count);
    case 2: return mf_avx2_batch_work_floats(t, count);
    default: {
        uint64_t m = 0;
        for (uint32_t k = 0; k < count; ++k) {
            uint64_t w = mf_base_work_floats(t[k].lx, t[k].ly);
            if (w > m) m = w;
        }
        return m;
    }
    }
}

void mf_pair_post_batch(const mf_hmm_t *h, mf_pair_task_t *t, uint32_t count, float *work, uint64_t wf) {
    switch (mf_cpu_isa()) {
    case 3: mf_avx512_pair_post_batch(h, t, count, work, wf); return;
    case 2: mf_avx2_pair_post_batch(h, t, count, work, wf); return;
    default:
        for (uint32_t k = 0; k < count; ++k)
            t[k].nnz = mf_base_pair_post_scalar(h, t[k].x, t[k].lx, t[k].y, t[k].ly, work, t[k].offsets,
                                                t[k].entries, &t[k].ea);
    }
}

void mf_cons_pair(const mf_sparse_store_t *s, uint32_t X, uint32_t Y, float inv_n, float *out, float *acc) {
    switch (mf_cpu_isa()) {
    case 3: mf_avx512_cons_pair(s, X, Y, inv_n, out, acc); return;
    case 2: mf_avx2_cons_pair(s, X, Y, inv_n, out, acc); return;
    default: mf_base_cons_pair(s, X, Y, inv_n, out, acc);
    }
}

uint32_t mf_align_profiles(const mf_sparse_store_t *s,
                           uint32_t n1, const uint32_t *smi1, const uint32_t *p2c1, const uint64_t *p2c1_off,
                           uint32_t n2, const uint32_t *smi2, const uint32_t *p2c2, const uint64_t *p2c2_off,
                           uint32_t c1, uint32_t c2, float *post, float *dprows, uint8_t *tb,
                           uint8_t *path, float *score) {
    switch (mf_cpu_isa()) {
    case 3: return mf_avx512_align_profiles(s, n1, smi1, p2c1, p2c1_off, n2, smi2, p2c2, p2c2_off, c1, c2, post, dprows, tb, path, score);
    case 2: return mf_avx2_align_profiles(s, n1, smi1, p2c1, p2c1_off, n2, smi2, p2c2, p2c2_off, c1, c2, post, dprows, tb, path, score);
    default: return mf_base_align_profiles(s, n1, smi1, p2c1, p2c1_off, n2, smi2, p2c2, p2c2_off, c1, c2, post, dprows, tb, path, score);
    }
}

void mf_build_post_slice(const mf_sparse_store_t *s,
                         uint32_t a_lo, uint32_t a_hi,
                         const uint32_t *smi1, const uint32_t *p2c1, const uint64_t *p2c1_off,
                         uint32_t n2, const uint32_t *smi2, const uint32_t *p2c2, const uint64_t *p2c2_off,
                         uint32_t c1, uint32_t c2, float *post) {
    mf_base_build_post_slice(s, a_lo, a_hi, smi1, p2c1, p2c1_off, n2, smi2, p2c2, p2c2_off, c1, c2, post);
}

void mf_build_post_rows(const mf_sparse_store_t *s,
                        uint32_t c1_lo, uint32_t c1_hi,
                        uint32_t n1, const uint32_t *smi1, const uint32_t *p2c1, const uint64_t *p2c1_off,
                        const uint32_t *pos_lo1, const uint32_t *pos_hi1,
                        uint32_t n2, const uint32_t *smi2, const uint32_t *p2c2, const uint64_t *p2c2_off,
                        uint32_t c2, float *post_strip) {
    switch (mf_cpu_isa()) {
    case 3: mf_avx512_build_post_rows(s, c1_lo, c1_hi, n1, smi1, p2c1, p2c1_off, pos_lo1, pos_hi1, n2, smi2, p2c2, p2c2_off, c2, post_strip); return;
    case 2: mf_avx2_build_post_rows(s, c1_lo, c1_hi, n1, smi1, p2c1, p2c1_off, pos_lo1, pos_hi1, n2, smi2, p2c2, p2c2_off, c2, post_strip); return;
    default: mf_base_build_post_rows(s, c1_lo, c1_hi, n1, smi1, p2c1, p2c1_off, pos_lo1, pos_hi1, n2, smi2, p2c2, p2c2_off, c2, post_strip);
    }
}

uint32_t mf_ea_dp_traceback(const float *post, uint32_t c1, uint32_t c2,
                            float *dprows, uint8_t *tb, uint8_t *path, float *score) {
    switch (mf_cpu_isa()) {
    case 3: return mf_avx512_ea_dp_traceback_simd(post, c1, c2, dprows, tb, path, score);
    case 2: return mf_avx2_ea_dp_traceback_simd(post, c1, c2, dprows, tb, path, score);
    default: return mf_base_ea_dp_traceback(post, c1, c2, dprows, tb, path, score);
    }
}
