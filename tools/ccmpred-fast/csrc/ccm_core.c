/*
 * ccm_core.c — Clean-room C11 multithreaded PLM engine for ccmpred-fast.
 *
 * Implements:
 *   1. Exact runtime CPUID SIMD dispatch (scalar / AVX2 / AVX-512)
 *   2. Deterministic mutex+condvar pthread worker pool (zero spin-wait livelock)
 *   3. Exact sequence reweighting at identity threshold > id_thresh * L
 *   4. Precomputed per-column CSR index for scatter-free backward accumulation
 *   5. Symmetric Potts-model pseudolikelihood maximization via Fletcher-Reeves
 *      Conjugate Gradient with Nocedal-Wright Eq. (3.60) step prediction &
 *      Armijo backtracking (parallel deterministic vector ops)
 *   6. 20x20 Frobenius norm contact scoring + APC + optional [0,1] renormalization
 */

#include "ccm.h"
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void set_err(char *buf, int32_t cap, const char *msg) {
    if (buf && cap > 0) {
        snprintf(buf, (size_t)cap, "%s", msg);
    }
}

static void *aligned_alloc64(size_t bytes) {
    if (bytes == 0) {
        bytes = 64;
    }
    void *ptr = NULL;
    if (posix_memalign(&ptr, 64, bytes) != 0) {
        return NULL;
    }
    return ptr;
}

int32_t ccm_detect_simd(void) {
#if defined(__x86_64__) || defined(_M_X64)
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx512f") &&
        __builtin_cpu_supports("avx512bw") &&
        __builtin_cpu_supports("avx512vl") &&
        __builtin_cpu_supports("avx512dq")) {
        return CCM_SIMD_AVX512;
    }
    if (__builtin_cpu_supports("avx2")) {
        return CCM_SIMD_AVX2;
    }
#endif
    return CCM_SIMD_SCALAR;
}

static int32_t resolve_simd(int32_t requested, char *err_buf, int32_t err_cap) {
    int32_t avail = ccm_detect_simd();
    if (requested == CCM_SIMD_AUTO) {
        return avail;
    }
    if (requested == CCM_SIMD_SCALAR) {
        return CCM_SIMD_SCALAR;
    }
    if (requested == CCM_SIMD_AVX2) {
        if (avail < CCM_SIMD_AVX2) {
            set_err(err_buf, err_cap, "AVX2 requested via --simd avx2, but CPU does not support AVX2");
            return -1;
        }
        return CCM_SIMD_AVX2;
    }
    if (requested == CCM_SIMD_AVX512) {
        if (avail < CCM_SIMD_AVX512) {
            set_err(err_buf, err_cap, "AVX-512 requested via --simd avx512, but CPU does not support AVX-512");
            return -1;
        }
        return CCM_SIMD_AVX512;
    }
    set_err(err_buf, err_cap, "Invalid SIMD mode");
    return -1;
}

/* ---------- Reusable pthread worker pool (no spin-wait barriers) ---------- */

typedef void (*PoolTaskFn)(void *ctx, int32_t tid, int32_t nthreads);

typedef struct {
    int32_t         nthreads;
    pthread_t      *threads;
    pthread_mutex_t mu;
    pthread_cond_t  cv_start;
    pthread_cond_t  cv_done;
    PoolTaskFn      fn;
    void           *ctx;
    uint64_t        gen;
    int32_t         remaining;
    int32_t         shutdown;
} ThreadPool;

typedef struct {
    ThreadPool *pool;
    int32_t     tid;
} WorkerArg;

static void *pool_worker(void *arg) {
    WorkerArg *wa = (WorkerArg *)arg;
    ThreadPool *p = wa->pool;
    int32_t tid = wa->tid;
    free(wa);

    uint64_t seen = 0;
    for (;;) {
        pthread_mutex_lock(&p->mu);
        while (!p->shutdown && p->gen == seen) {
            pthread_cond_wait(&p->cv_start, &p->mu);
        }
        if (p->shutdown) {
            pthread_mutex_unlock(&p->mu);
            return NULL;
        }
        seen = p->gen;
        PoolTaskFn fn = p->fn;
        void *ctx = p->ctx;
        pthread_mutex_unlock(&p->mu);

        fn(ctx, tid, p->nthreads);

        pthread_mutex_lock(&p->mu);
        p->remaining -= 1;
        if (p->remaining == 0) {
            pthread_cond_signal(&p->cv_done);
        }
        pthread_mutex_unlock(&p->mu);
    }
}

static int pool_init(ThreadPool *p, int32_t nthreads) {
    memset(p, 0, sizeof(*p));
    if (nthreads < 1) {
        nthreads = 1;
    }
    p->nthreads = nthreads;
    if (nthreads == 1) {
        return 0;
    }
    pthread_mutex_init(&p->mu, NULL);
    pthread_cond_init(&p->cv_start, NULL);
    pthread_cond_init(&p->cv_done, NULL);
    p->threads = (pthread_t *)calloc((size_t)(nthreads - 1), sizeof(pthread_t));
    if (!p->threads) {
        return -1;
    }
    for (int32_t t = 1; t < nthreads; ++t) {
        WorkerArg *wa = (WorkerArg *)malloc(sizeof(WorkerArg));
        if (!wa) {
            p->nthreads = t;
            return -1;
        }
        wa->pool = p;
        wa->tid = t;
        if (pthread_create(&p->threads[t - 1], NULL, pool_worker, wa) != 0) {
            free(wa);
            p->nthreads = t;
            return -1;
        }
    }
    return 0;
}

static void pool_run(ThreadPool *p, PoolTaskFn fn, void *ctx) {
    if (p->nthreads <= 1) {
        fn(ctx, 0, 1);
        return;
    }
    pthread_mutex_lock(&p->mu);
    p->fn = fn;
    p->ctx = ctx;
    p->remaining = p->nthreads - 1;
    p->gen += 1;
    pthread_cond_broadcast(&p->cv_start);
    pthread_mutex_unlock(&p->mu);

    fn(ctx, 0, p->nthreads);

    pthread_mutex_lock(&p->mu);
    while (p->remaining > 0) {
        pthread_cond_wait(&p->cv_done, &p->mu);
    }
    pthread_mutex_unlock(&p->mu);
}

static void pool_destroy(ThreadPool *p) {
    if (p->nthreads <= 1) {
        return;
    }
    pthread_mutex_lock(&p->mu);
    p->shutdown = 1;
    pthread_cond_broadcast(&p->cv_start);
    pthread_mutex_unlock(&p->mu);
    for (int32_t t = 1; t < p->nthreads; ++t) {
        pthread_join(p->threads[t - 1], NULL);
    }
    free(p->threads);
    pthread_cond_destroy(&p->cv_start);
    pthread_cond_destroy(&p->cv_done);
    pthread_mutex_destroy(&p->mu);
}

/* ---------- Parallel Reweighting ---------- */

typedef void (*ReweightBlockFn)(const uint8_t *, int32_t, int32_t,
                                int32_t, int32_t, int32_t, int32_t, uint32_t *);

typedef struct {
    const uint8_t  *seqs_pad;
    int32_t         l_pad;
    int32_t         tail_zeros;
    int32_t         nrow;
    int32_t         min_id;
    ReweightBlockFn fn;
    uint32_t       *tls_counts;
    _Atomic int32_t next_row;
} ReweightCtx;

static void reweight_worker(void *vctx, int32_t tid, int32_t nthreads) {
    (void)nthreads;
    ReweightCtx *c = (ReweightCtx *)vctx;
    uint32_t *mine = c->tls_counts + (size_t)tid * (size_t)c->nrow;
    memset(mine, 0, (size_t)c->nrow * sizeof(uint32_t));
    const int32_t chunk = 16;
    for (;;) {
        int32_t m0 = atomic_fetch_add(&c->next_row, chunk);
        if (m0 >= c->nrow) {
            break;
        }
        int32_t m1 = m0 + chunk;
        if (m1 > c->nrow) {
            m1 = c->nrow;
        }
        c->fn(c->seqs_pad, c->l_pad, c->tail_zeros, m0, m1, c->nrow, c->min_id, mine);
    }
}

/* ---------- Parallel Unpack e_u -> e_t[L][L][21][24] ---------- */

static inline size_t pair_index(int32_t i, int32_t j, int32_t ncol) {
    return (size_t)i * (size_t)ncol - ((size_t)i * (size_t)(i + 1)) / 2u + (size_t)(j - i - 1);
}

typedef struct {
    int32_t         ncol;
    const float    *e_u;
    float          *e_t;
    _Atomic int32_t next_i;
} UnpackCtx;

static void unpack_worker(void *vctx, int32_t tid, int32_t nthreads) {
    (void)tid;
    (void)nthreads;
    UnpackCtx *c = (UnpackCtx *)vctx;
    int32_t L = c->ncol;
    size_t site_stride = (size_t)L * 21u * 24u;
    for (;;) {
        int32_t i = atomic_fetch_add(&c->next_i, 1);
        if (i >= L) {
            break;
        }
        float *ei = c->e_t + (size_t)i * site_stride;
        memset(ei + (size_t)i * (21u * 24u), 0, 21u * 24u * sizeof(float));
        for (int32_t j = 0; j < L; ++j) {
            if (j == i) continue;
            float *eij = ei + (size_t)j * (21u * 24u);
            if (i < j) {
                const float *src = c->e_u + pair_index(i, j, L) * 441u;
                for (int b = 0; b < 21; ++b) {
                    float *dst = eij + (size_t)b * 24u;
                    for (int a = 0; a < 21; ++a) {
                        dst[a] = src[a * 21 + b];
                    }
                    dst[21] = 0.0f; dst[22] = 0.0f; dst[23] = 0.0f;
                }
            } else {
                const float *src = c->e_u + pair_index(j, i, L) * 441u;
                for (int b = 0; b < 21; ++b) {
                    float *dst = eij + (size_t)b * 24u;
                    memcpy(dst, src + b * 21, 21u * sizeof(float));
                    dst[21] = 0.0f; dst[22] = 0.0f; dst[23] = 0.0f;
                }
            }
        }
    }
}

/* ---------- Parallel Site Forward+Backward ---------- */

typedef double (*SiteFgFn)(int32_t, int32_t, int32_t,
                           const uint8_t *, const uint8_t *,
                           const int32_t *, const int32_t *,
                           const float *, const float *, const float *,
                           float *, float *, float *);

typedef struct {
    int32_t         nrow;
    int32_t         ncol;
    const uint8_t  *x_row;
    const uint8_t  *x_col;
    const int32_t  *col_off;
    const int32_t  *col_idx;
    const float    *weights;
    const float    *v_pad;
    const float    *e_t;
    float          *tls_diff;  /* [nthreads * nrow * 24] */
    float          *gv_out;
    float          *ge_raw_t;
    double         *nll_sites;
    SiteFgFn        fn;
    _Atomic int32_t next_i;
} SiteFgCtx;

static void site_fg_worker(void *vctx, int32_t tid, int32_t nthreads) {
    (void)nthreads;
    SiteFgCtx *c = (SiteFgCtx *)vctx;
    int32_t L = c->ncol;
    size_t site_stride = (size_t)L * 21u * 24u;
    float *my_diff = c->tls_diff + (size_t)tid * (size_t)c->nrow * 24u;
    for (;;) {
        int32_t i = atomic_fetch_add(&c->next_i, 1);
        if (i >= L) {
            break;
        }
        c->nll_sites[i] = c->fn(
            i,
            c->nrow,
            L,
            c->x_row,
            c->x_col,
            c->col_off,
            c->col_idx,
            c->weights,
            c->v_pad + (size_t)i * 24u,
            c->e_t + (size_t)i * site_stride,
            my_diff,
            c->gv_out + (size_t)i * 20u,
            c->ge_raw_t + (size_t)i * site_stride
        );
    }
}

/* ---------- Parallel Symmetrize ge_raw_t + L2 reg -> g_eu ---------- */

typedef struct {
    int32_t         ncol;
    double          two_lam_e;
    const float    *e_u;
    const float    *ge_raw_t;
    float          *g_eu;
    double         *reg_e_rows;
    _Atomic int32_t next_i;
} SymGradCtx;

static void sym_grad_worker(void *vctx, int32_t tid, int32_t nthreads) {
    (void)tid;
    (void)nthreads;
    SymGradCtx *c = (SymGradCtx *)vctx;
    int32_t L = c->ncol;
    size_t site_stride = (size_t)L * 21u * 24u;
    float two_le = (float)c->two_lam_e;
    for (;;) {
        int32_t i = atomic_fetch_add(&c->next_i, 1);
        if (i >= L) {
            break;
        }
        double sum_sq = 0.0;
        const float *ge_i = c->ge_raw_t + (size_t)i * site_stride;
        for (int32_t j = i + 1; j < L; ++j) {
            size_t pidx = pair_index(i, j, L);
            const float *eu_p = c->e_u + pidx * 441u;
            float *gu_p = c->g_eu + pidx * 441u;
            const float *g_ij_t = ge_i + (size_t)j * (21u * 24u);
            const float *g_ji_t = c->ge_raw_t + (size_t)j * site_stride + (size_t)i * (21u * 24u);
            for (int a = 0; a < 21; ++a) {
                const float *gji_a = g_ji_t + (size_t)a * 24u;
                for (int b = 0; b < 21; ++b) {
                    float ev = eu_p[a * 21 + b];
                    sum_sq += (double)ev * (double)ev;
                    gu_p[a * 21 + b] = g_ij_t[b * 24 + a] + gji_a[b] + two_le * ev;
                }
            }
        }
        c->reg_e_rows[i] = sum_sq;
    }
}

/* ---------- Parallel Deterministic Vector Ops (fixed 4096-element blocks) ---------- */

#define CCM_VEC_BLK 4096u

typedef struct {
    const float *a;
    const float *b;
    size_t       n;
    size_t       nblocks;
    double      *partials;
    _Atomic size_t next_blk;
} DotCtx;

static void dot_worker(void *vctx, int32_t tid, int32_t nthreads) {
    (void)tid;
    (void)nthreads;
    DotCtx *c = (DotCtx *)vctx;
    for (;;) {
        size_t blk = atomic_fetch_add(&c->next_blk, 1);
        if (blk >= c->nblocks) break;
        size_t lo = blk * CCM_VEC_BLK;
        size_t hi = lo + CCM_VEC_BLK;
        if (hi > c->n) hi = c->n;
        double s = 0.0;
        const float *a = c->a;
        const float *b = c->b;
        for (size_t k = lo; k < hi; ++k) {
            s += (double)a[k] * (double)b[k];
        }
        c->partials[blk] = s;
    }
}

static double parallel_dot(ThreadPool *pool, const float *a, const float *b,
                           size_t n, double *partials) {
    if (n == 0) return 0.0;
    size_t nblocks = (n + CCM_VEC_BLK - 1u) / CCM_VEC_BLK;
    DotCtx ctx = { a, b, n, nblocks, partials, 0 };
    pool_run(pool, dot_worker, &ctx);
    double sum = 0.0;
    for (size_t blk = 0; blk < nblocks; ++blk) {
        sum += partials[blk];
    }
    return sum;
}

static double full_dot_par(ThreadPool *pool, const float *a, const float *b,
                           size_t n_v, size_t n_total, double *partials) {
    double sv = parallel_dot(pool, a, b, n_v, partials);
    double se = parallel_dot(pool, a + n_v, b + n_v, n_total - n_v, partials);
    return sv + 2.0 * se;
}

typedef struct {
    float       *dst;
    const float *x;
    const float *d;
    float        alpha;
    size_t       n;
    int32_t      mode; /* 0: dst = x + alpha*d, 1: dst = -x + alpha*dst */
} VecOpCtx;

static void vecop_worker(void *vctx, int32_t tid, int32_t nthreads) {
    VecOpCtx *c = (VecOpCtx *)vctx;
    size_t chunk = (c->n + (size_t)nthreads - 1u) / (size_t)nthreads;
    size_t lo = (size_t)tid * chunk;
    size_t hi = lo + chunk;
    if (hi > c->n) hi = c->n;
    if (lo >= hi) return;
    float a = c->alpha;
    if (c->mode == 0) {
        for (size_t k = lo; k < hi; ++k) {
            c->dst[k] = c->x[k] + a * c->d[k];
        }
    } else if (a == 0.0f) {
        for (size_t k = lo; k < hi; ++k) {
            c->dst[k] = -c->x[k];
        }
    } else {
        for (size_t k = lo; k < hi; ++k) {
            c->dst[k] = -c->x[k] + a * c->dst[k];
        }
    }
}

static void axpy_par(ThreadPool *pool, float *dst, const float *x,
                     const float *d, double alpha, size_t n) {
    VecOpCtx ctx = { dst, x, d, (float)alpha, n, 0 };
    pool_run(pool, vecop_worker, &ctx);
}

static void update_cg_dir_par(ThreadPool *pool, float *d, const float *g,
                              double beta, size_t n) {
    VecOpCtx ctx = { d, g, NULL, (float)beta, n, 1 };
    pool_run(pool, vecop_worker, &ctx);
}

/* ---------- Evaluation Wrapper ---------- */

typedef struct {
    ThreadPool    *pool;
    int32_t        nrow;
    int32_t        ncol;
    size_t         n_v;
    size_t         n_e;
    size_t         n_total;
    double         lambda_v;
    double         lambda_e;
    const uint8_t *x_row;
    const uint8_t *x_col;
    const int32_t *col_off;
    const int32_t *col_idx;
    const float   *weights;
    SiteFgFn       site_fg_fn;
    float         *v_pad;
    float         *e_t;
    float         *ge_raw_t;
    float         *tls_diff;
    double        *nll_sites;
    double        *reg_e_rows;
    int32_t        eval_count;
} EvalState;

static double eval_fg(EvalState *st, const float *x, float *g) {
    st->eval_count += 1;
    int32_t L = st->ncol;
    const float *v = x;
    const float *e_u = x + st->n_v;
    float *gv = g;
    float *g_eu = g + st->n_v;

    for (int32_t i = 0; i < L; ++i) {
        float *dst = st->v_pad + (size_t)i * 24u;
        memcpy(dst, v + (size_t)i * 20u, 20u * sizeof(float));
        dst[20] = 0.0f; dst[21] = 0.0f; dst[22] = 0.0f; dst[23] = 0.0f;
    }

    UnpackCtx uctx = { L, e_u, st->e_t, 0 };
    pool_run(st->pool, unpack_worker, &uctx);

    SiteFgCtx sctx = {
        st->nrow, L, st->x_row, st->x_col, st->col_off, st->col_idx,
        st->weights, st->v_pad, st->e_t, st->tls_diff,
        gv, st->ge_raw_t, st->nll_sites, st->site_fg_fn, 0
    };
    pool_run(st->pool, site_fg_worker, &sctx);

    SymGradCtx gctx = {
        L, 2.0 * st->lambda_e, e_u, st->ge_raw_t, g_eu, st->reg_e_rows, 0
    };
    pool_run(st->pool, sym_grad_worker, &gctx);

    double nll = 0.0;
    for (int32_t i = 0; i < L; ++i) {
        nll += st->nll_sites[i];
    }
    double sum_v2 = 0.0;
    float lv_f = (float)st->lambda_v;
    for (size_t k = 0; k < st->n_v; ++k) {
        double vk = (double)v[k];
        sum_v2 += vk * vk;
        gv[k] += lv_f * v[k];
    }
    double sum_eu2 = 0.0;
    for (int32_t i = 0; i < L; ++i) {
        sum_eu2 += st->reg_e_rows[i];
    }
    return nll + 0.5 * st->lambda_v * sum_v2 + st->lambda_e * sum_eu2;
}

/* ---------- Post-Processing: Frobenius Norm + APC + Renorm ---------- */

void ccm_compute_scores(
    int32_t      ncol,
    const float *e_u,
    int32_t      no_apc,
    int32_t      renorm,
    double      *mat_out,
    double      *x_norm_out
) {
    int32_t L = ncol;
    memset(mat_out, 0, (size_t)L * (size_t)L * sizeof(double));
    double total_e2 = 0.0;

    for (int32_t i = 0; i < L; ++i) {
        for (int32_t j = i + 1; j < L; ++j) {
            const float *blk = e_u + pair_index(i, j, L) * 441u;
            double s20 = 0.0;
            double s21 = 0.0;
            for (int a = 0; a < 21; ++a) {
                for (int b = 0; b < 21; ++b) {
                    double v = (double)blk[a * 21 + b];
                    double v2 = v * v;
                    s21 += v2;
                    if (a < 20 && b < 20) {
                        s20 += v2;
                    }
                }
            }
            total_e2 += s21;
            double f = sqrt(s20);
            mat_out[(size_t)i * (size_t)L + (size_t)j] = f;
            mat_out[(size_t)j * (size_t)L + (size_t)i] = f;
        }
    }
    if (x_norm_out) {
        *x_norm_out = sqrt(total_e2);
    }

    if (!no_apc) {
        double *rm = (double *)calloc((size_t)L, sizeof(double));
        double tot = 0.0;
        for (int32_t i = 0; i < L; ++i) {
            double s = 0.0;
            for (int32_t j = 0; j < L; ++j) {
                s += mat_out[(size_t)i * (size_t)L + (size_t)j];
            }
            rm[i] = s / (double)L;
            tot += s;
        }
        tot /= (double)L * (double)L;
        if (tot > 0.0) {
            double min_off = INFINITY;
            for (int32_t i = 0; i < L; ++i) {
                for (int32_t j = 0; j < L; ++j) {
                    if (i == j) {
                        mat_out[(size_t)i * (size_t)L + (size_t)j] = 0.0;
                        continue;
                    }
                    double val = mat_out[(size_t)i * (size_t)L + (size_t)j] - (rm[i] * rm[j]) / tot;
                    mat_out[(size_t)i * (size_t)L + (size_t)j] = val;
                    if (val < min_off) {
                        min_off = val;
                    }
                }
            }
            for (int32_t i = 0; i < L; ++i) {
                for (int32_t j = 0; j < L; ++j) {
                    if (i != j) {
                        double val = mat_out[(size_t)i * (size_t)L + (size_t)j] - min_off;
                        mat_out[(size_t)i * (size_t)L + (size_t)j] = (val < 0.0 && val > -1e-15) ? 0.0 : val;
                    }
                }
            }
        }
        free(rm);
    }

    if (renorm) {
        double mn = INFINITY;
        double mx = -INFINITY;
        for (int32_t i = 0; i < L; ++i) {
            for (int32_t j = 0; j < L; ++j) {
                if (i == j) continue;
                double v = mat_out[(size_t)i * (size_t)L + (size_t)j];
                if (v < mn) mn = v;
                if (v > mx) mx = v;
            }
        }
        double span = mx - mn;
        for (int32_t i = 0; i < L; ++i) {
            for (int32_t j = 0; j < L; ++j) {
                if (i == j) {
                    mat_out[(size_t)i * (size_t)L + (size_t)j] = 0.0;
                } else if (span > 0.0) {
                    mat_out[(size_t)i * (size_t)L + (size_t)j] =
                        (mat_out[(size_t)i * (size_t)L + (size_t)j] - mn) / span;
                } else {
                    mat_out[(size_t)i * (size_t)L + (size_t)j] = 0.0;
                }
            }
        }
    }
}

/* ---------- Main CPU Entry Point ---------- */

int32_t ccm_cpu_run(
    const uint8_t   *seqs,
    const CcmParams *params,
    float           *v_io,
    float           *e_u_io,
    double          *mat_out,
    CcmStats        *stats,
    char            *err_buf,
    int32_t          err_cap
) {
    if (!seqs || !params || !v_io || !e_u_io || !mat_out || !stats) {
        set_err(err_buf, err_cap, "Null pointer argument to ccm_cpu_run");
        return -1;
    }
    int32_t N = params->nrow;
    int32_t L = params->ncol;
    if (N < 1 || L < 2) {
        set_err(err_buf, err_cap, "Invalid MSA dimensions (require N>=1, L>=2)");
        return -1;
    }

    int32_t simd = resolve_simd(params->simd_mode, err_buf, err_cap);
    if (simd < 0) {
        return -1;
    }

    ReweightBlockFn rw_fn = ccm_reweight_block_scalar;
    SiteFgFn fg_fn = ccm_site_fg_scalar;
    if (simd == CCM_SIMD_AVX512) {
        rw_fn = ccm_reweight_block_avx512;
        fg_fn = ccm_site_fg_avx512;
    } else if (simd == CCM_SIMD_AVX2) {
        rw_fn = ccm_reweight_block_avx2;
        fg_fn = ccm_site_fg_avx2;
    }

    int32_t nthreads = params->threads < 1 ? 1 : params->threads;
    if (nthreads > L && nthreads > N) {
        nthreads = (L > N) ? L : N;
    }
    ThreadPool pool;
    if (pool_init(&pool, nthreads) != 0) {
        set_err(err_buf, err_cap, "Failed to initialize worker thread pool");
        return -1;
    }

    /* 1. Prepare padded row-major MSA, col-major X_col, and per-column CSR index. */
    int32_t l_pad = (L + 63) & ~63;
    int32_t tail_zeros = l_pad - L;
    uint8_t *seqs_pad = (uint8_t *)aligned_alloc64((size_t)N * (size_t)l_pad);
    uint8_t *x_col = (uint8_t *)aligned_alloc64((size_t)L * (size_t)N);
    int32_t *col_off = (int32_t *)malloc((size_t)L * 22u * sizeof(int32_t));
    int32_t *col_idx = (int32_t *)malloc((size_t)L * (size_t)N * sizeof(int32_t));
    uint32_t *tls_counts = (uint32_t *)calloc((size_t)nthreads * (size_t)N, sizeof(uint32_t));
    float *weights = (float *)aligned_alloc64((size_t)N * sizeof(float));
    if (!seqs_pad || !x_col || !col_off || !col_idx || !tls_counts || !weights) {
        free(seqs_pad); free(x_col); free(col_off); free(col_idx);
        free(tls_counts); free(weights);
        pool_destroy(&pool);
        set_err(err_buf, err_cap, "Out of memory preparing alignment buffers");
        return -1;
    }

    for (int32_t n = 0; n < N; ++n) {
        const uint8_t *src = seqs + (size_t)n * (size_t)L;
        uint8_t *dst = seqs_pad + (size_t)n * (size_t)l_pad;
        memcpy(dst, src, (size_t)L);
        if (tail_zeros > 0) {
            memset(dst + L, 0, (size_t)tail_zeros);
        }
        for (int32_t j = 0; j < L; ++j) {
            x_col[(size_t)j * (size_t)N + (size_t)n] = src[j];
        }
    }

    /* Build per-column CSR bucket index in increasing n = 0..N-1 order. */
    for (int32_t j = 0; j < L; ++j) {
        const uint8_t *xj = x_col + (size_t)j * (size_t)N;
        int32_t *off_j = col_off + (size_t)j * 22u;
        int32_t *idx_j = col_idx + (size_t)j * (size_t)N;
        int32_t cnt[21];
        memset(cnt, 0, sizeof(cnt));
        for (int32_t n = 0; n < N; ++n) {
            cnt[xj[n]] += 1;
        }
        int32_t cur = 0;
        for (int b = 0; b < 21; ++b) {
            off_j[b] = cur;
            cur += cnt[b];
        }
        off_j[21] = cur;
        int32_t pos[21];
        memcpy(pos, off_j, 21u * sizeof(int32_t));
        for (int32_t n = 0; n < N; ++n) {
            uint8_t b = xj[n];
            idx_j[pos[b]++] = n;
        }
    }

    int32_t min_id = (int32_t)ceil(params->id_thresh * (double)L) + 1;
    ReweightCtx rwctx = { seqs_pad, l_pad, tail_zeros, N, min_id, rw_fn, tls_counts, 0 };
    pool_run(&pool, reweight_worker, &rwctx);

    double b_eff = 0.0;
    double w_min = INFINITY;
    double w_max = 0.0;
    for (int32_t n = 0; n < N; ++n) {
        uint32_t cnt = 0;
        for (int32_t t = 0; t < nthreads; ++t) {
            cnt += tls_counts[(size_t)t * (size_t)N + (size_t)n];
        }
        if (cnt < 1u) cnt = 1u;
        double wn = 1.0 / (double)cnt;
        weights[n] = (float)wn;
        b_eff += wn;
        if (wn < w_min) w_min = wn;
        if (wn > w_max) w_max = wn;
    }
    free(seqs_pad);
    free(tls_counts);

    /* 2. Allocate optimizer & evaluation workspaces. */
    size_t n_pairs = ((size_t)L * (size_t)(L - 1)) / 2u;
    size_t n_v = (size_t)L * 20u;
    size_t n_e = n_pairs * 441u;
    size_t n_total = n_v + n_e;
    size_t max_blocks = (n_total + CCM_VEC_BLK - 1u) / CCM_VEC_BLK;

    float *x = (float *)aligned_alloc64(n_total * sizeof(float));
    float *x_try = (float *)aligned_alloc64(n_total * sizeof(float));
    float *g = (float *)aligned_alloc64(n_total * sizeof(float));
    float *g_prev = (float *)aligned_alloc64(n_total * sizeof(float));
    float *d = (float *)aligned_alloc64(n_total * sizeof(float));
    float *v_pad = (float *)aligned_alloc64((size_t)L * 24u * sizeof(float));
    float *e_t = (float *)aligned_alloc64((size_t)L * (size_t)L * 21u * 24u * sizeof(float));
    float *ge_raw_t = (float *)aligned_alloc64((size_t)L * (size_t)L * 21u * 24u * sizeof(float));
    float *tls_diff = (float *)aligned_alloc64((size_t)nthreads * (size_t)N * 24u * sizeof(float));
    double *nll_sites = (double *)calloc((size_t)L, sizeof(double));
    double *reg_e_rows = (double *)calloc((size_t)L, sizeof(double));
    double *partials = (double *)calloc(max_blocks + 1u, sizeof(double));
    double *f_hist = (double *)calloc((size_t)(params->max_iter + 2), sizeof(double));

    if (!x || !x_try || !g || !g_prev || !d || !v_pad || !e_t || !ge_raw_t ||
        !tls_diff || !nll_sites || !reg_e_rows || !partials || !f_hist) {
        free(x); free(x_try); free(g); free(g_prev); free(d);
        free(v_pad); free(e_t); free(ge_raw_t); free(tls_diff);
        free(nll_sites); free(reg_e_rows); free(partials); free(f_hist);
        free(x_col); free(col_off); free(col_idx); free(weights);
        pool_destroy(&pool);
        set_err(err_buf, err_cap, "Out of memory allocating PLM workspace");
        return -1;
    }

    /* 3. Initialize parameters (unweighted count + 1 pseudocount log-odds, or -i INIFILE). */
    if (params->has_init) {
        memcpy(x, v_io, n_v * sizeof(float));
        memcpy(x + n_v, e_u_io, n_e * sizeof(float));
    } else {
        memset(x, 0, n_total * sizeof(float));
        for (int32_t i = 0; i < L; ++i) {
            const int32_t *off_i = col_off + (size_t)i * 22u;
            double denom = (double)(off_i[21] - off_i[20] + 1);
            for (int a = 0; a < 20; ++a) {
                double ca = (double)(off_i[a + 1] - off_i[a] + 1);
                x[(size_t)i * 20u + (size_t)a] = (float)log(ca / denom);
            }
        }
    }

    EvalState est;
    est.pool = &pool;
    est.nrow = N;
    est.ncol = L;
    est.n_v = n_v;
    est.n_e = n_e;
    est.n_total = n_total;
    est.lambda_v = params->lambda_v;
    est.lambda_e = params->lfactor * (double)(L - 1);
    est.x_row = seqs;
    est.x_col = x_col;
    est.col_off = col_off;
    est.col_idx = col_idx;
    est.weights = weights;
    est.site_fg_fn = fg_fn;
    est.v_pad = v_pad;
    est.e_t = e_t;
    est.ge_raw_t = ge_raw_t;
    est.tls_diff = tls_diff;
    est.nll_sites = nll_sites;
    est.reg_e_rows = reg_e_rows;
    est.eval_count = 0;

    /* 4. Fletcher-Reeves CG with Nocedal-Wright Eq. (3.60) step & Armijo backtracking. */
    double fx = eval_fg(&est, x, g);
    f_hist[0] = fx;
    int32_t iters_done = 0;
    int32_t status = 0;

    if (params->max_iter > 0) {
        update_cg_dir_par(&pool, d, g, 0.0, n_total);
        const double c1 = 1e-4;
        double g_norm_sq = full_dot_par(&pool, g, g, n_v, n_total, partials);
        double dnorm = sqrt(g_norm_sq);
        double step = (dnorm > 0.0) ? (1.0 / dnorm) : 1e-4;

        for (int32_t it = 1; it <= params->max_iter; ++it) {
            double dg0 = full_dot_par(&pool, d, g, n_v, n_total, partials);
            if (dg0 >= 0.0) {
                update_cg_dir_par(&pool, d, g, 0.0, n_total);
                dg0 = full_dot_par(&pool, d, g, n_v, n_total, partials);
                if (dg0 >= 0.0) break;
                dnorm = sqrt(g_norm_sq);
                step = (dnorm > 0.0) ? (1.0 / dnorm) : 1e-4;
            }

            double f0 = fx;
            double alpha = step;
            int accepted = 0;
            /* Backtracking Armijo + slope-retention (dgn <= 0.20 * dg0) with halving. */
            for (int ls = 0; ls < 12; ++ls) {
                axpy_par(&pool, x_try, x, d, alpha, n_total);
                double fn = eval_fg(&est, x_try, g_prev);
                double dgn = full_dot_par(&pool, d, g_prev, n_v, n_total, partials);
                if (fn <= f0 + c1 * alpha * dg0 && (dgn <= 0.20 * dg0 || ls >= 10)) {
                    accepted = 1;
                    fx = fn;
                    break;
                }
                alpha *= 0.5;
            }

            if (!accepted) {
                status = 1;
                break;
            }

            /* Swap x <- x_try by pointer swap (zero-copy!). */
            float *x_old = x;
            x = x_try;
            x_try = x_old;

            /* Fletcher-Reeves CG update under full symmetric norm (reuse cached g_norm_sq). */
            double g_old_sq = g_norm_sq;
            double g_new_sq = full_dot_par(&pool, g_prev, g_prev, n_v, n_total, partials);
            double beta = (g_old_sq > 0.0) ? (g_new_sq / g_old_sq) : 0.0;
            g_norm_sq = g_new_sq;

            float *g_tmp = g;
            g = g_prev;
            g_prev = g_tmp;

            update_cg_dir_par(&pool, d, g, beta, n_total);
            double dg_new = full_dot_par(&pool, d, g, n_v, n_total, partials);
            if (dg_new >= 0.0) {
                update_cg_dir_par(&pool, d, g, 0.0, n_total);
                dg_new = full_dot_par(&pool, d, g, n_v, n_total, partials);
            }

            /* Nocedal-Wright Eq. (3.60) slope-ratio step prediction. */
            if (dg_new < 0.0) {
                double next_step = alpha * (dg0 / dg_new);
                if (next_step < 1e-10) next_step = 1e-10;
                step = next_step;
            } else {
                step = alpha;
            }

            iters_done = it;
            f_hist[it] = fx;

            double xnorm2 = full_dot_par(&pool, x, x, n_v, n_total, partials);
            if (sqrt(g_new_sq) <= 1e-5 * fmax(1.0, sqrt(xnorm2))) {
                break;
            }
            if (params->last_k > 0 && it >= params->last_k && params->epsilon > 0.0) {
                double prev_f = f_hist[it - params->last_k];
                double delta = (prev_f - fx) / fmax(1.0, fabs(fx));
                if (delta < params->epsilon) {
                    break;
                }
            }
        }
    }

    memcpy(v_io, x, n_v * sizeof(float));
    memcpy(e_u_io, x + n_v, n_e * sizeof(float));

    double x_norm = 0.0;
    ccm_compute_scores(L, e_u_io, params->no_apc, params->renorm, mat_out, &x_norm);

    stats->b_eff = b_eff;
    stats->w_mean = b_eff / (double)N;
    stats->w_min = w_min;
    stats->w_max = w_max;
    stats->final_fx = fx;
    stats->x_norm = x_norm;
    stats->iters = iters_done;
    stats->evals = est.eval_count;
    stats->simd_used = simd;
    stats->status = status;

    free(x); free(x_try); free(g); free(g_prev); free(d);
    free(v_pad); free(e_t); free(ge_raw_t); free(tls_diff);
    free(nll_sites); free(reg_e_rows); free(partials); free(f_hist);
    free(x_col); free(col_off); free(col_idx); free(weights);
    pool_destroy(&pool);
    return 0;
}
