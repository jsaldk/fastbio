/* fpocket-fast CPU Monte-Carlo volume kernels with runtime CPUID dispatch
 * (AVX-512 -> AVX2 -> scalar). Compiled with -ffp-contract=off so every
 * path performs the same IEEE single-precision operations as the Rust and
 * CUDA code. No -march flags: wide paths use per-function target attributes.
 */
#include "fpf_mc.h"
#include <immintrin.h>
#include <stddef.h>

static inline uint64_t mix64(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static inline void sample_point_span(const FpfMcJob *j, float sx0, float sy0, float sz0, uint64_t s,
                                     float *x, float *y, float *z) {
    uint64_t b = j->seed + s * 2u;
    uint64_t h1 = mix64(b);
    uint64_t h2 = mix64(b + 1u);
    const float K = 1.0f / 16777216.0f;
    float ux = (float)(h1 >> 40) * K;
    float uy = (float)((h1 >> 16) & 0xffffffULL) * K;
    float uz = (float)(h2 >> 40) * K;
    *x = j->bmin[0] + ux * sx0;
    *y = j->bmin[1] + uy * sy0;
    *z = j->bmin[2] + uz * sz0;
}

static inline long clampl(long v, long hi) { return v < 0 ? 0 : (v > hi ? hi : v); }

/* Cell lookup. Spheres are binned with a 1e-4 A + 0.01 % margin, so the
 * reciprocal multiply (instead of a division) can never miss a sphere. */
typedef struct {
    double lo[3], inv[3];
    float span[3];
    long hi[3], d0, d1;
} CellMap;

static inline CellMap cell_map(const FpfMcJob *j) {
    CellMap m;
    for (int d = 0; d < 3; d++) {
        m.lo[d] = j->lo[d];
        m.inv[d] = 1.0 / j->cs[d];
        m.span[d] = j->bmax[d] - j->bmin[d];
        m.hi[d] = j->dims[d] - 1;
    }
    m.d0 = j->dims[0];
    m.d1 = j->dims[1];
    return m;
}

static inline uint32_t cell_of(const CellMap *m, float x, float y, float z) {
    long ix = clampl((long)(((double)x - m->lo[0]) * m->inv[0]), m->hi[0]);
    long iy = clampl((long)(((double)y - m->lo[1]) * m->inv[1]), m->hi[1]);
    long iz = clampl((long)(((double)z - m->lo[2]) * m->inv[2]), m->hi[2]);
    return (uint32_t)((iz * m->d1 + iy) * m->d0 + ix);
}

static int hit_scalar(const float *sx, const float *sy, const float *sz, const float *sr2, uint32_t a, uint32_t b,
                      float x, float y, float z) {
    for (uint32_t k = a; k < b; k++) {
        float xt = sx[k] - x, yt = sy[k] - y, zt = sz[k] - z;
        float d = xt * xt + yt * yt;
        d = d + zt * zt;
        if (sr2[k] > d) return 1;
    }
    return 0;
}

static void job_scalar(const FpfMcJob *j, const uint32_t *cs, const float *sx, const float *sy, const float *sz,
                       const float *sr2, uint32_t *counts) {
    const uint32_t *cst = cs + j->cell_off;
    CellMap cm = cell_map(j);
    const uint32_t soff = j->sph_off;
    for (uint64_t s = 0, rep = 0; rep < FPF_MC_REPS; rep++) {
        uint32_t cnt = counts[rep];
        for (uint32_t it = 0; it < j->niter; it++, s++) {
            float x, y, z;
            sample_point_span(j, cm.span[0], cm.span[1], cm.span[2], s, &x, &y, &z);
            uint32_t c = cell_of(&cm, x, y, z);
            uint32_t a = soff + cst[c], b = soff + cst[c + 1];
            if (a == b) continue;
            if (hit_scalar(sx, sy, sz, sr2, a, b, x, y, z)) cnt++;
        }
        counts[rep] = cnt;
    }
}

__attribute__((target("avx2"))) static void job_avx2(const FpfMcJob *j, const uint32_t *cs, const float *sx,
                                                    const float *sy, const float *sz, const float *sr2,
                                                    uint32_t *counts) {
    const uint32_t *cst = cs + j->cell_off;
    CellMap cm = cell_map(j);
    const uint32_t soff = j->sph_off;
    for (uint64_t s = 0, rep = 0; rep < FPF_MC_REPS; rep++) {
        uint32_t cnt = counts[rep];
        for (uint32_t it = 0; it < j->niter; it++, s++) {
            float x, y, z;
            sample_point_span(j, cm.span[0], cm.span[1], cm.span[2], s, &x, &y, &z);
            uint32_t c = cell_of(&cm, x, y, z);
            uint32_t a = soff + cst[c], b = soff + cst[c + 1];
            if (a == b) continue;
            int hit = 0;
            uint32_t k = a;
            if (k + 8 <= b) {
                __m256 vx = _mm256_set1_ps(x), vy = _mm256_set1_ps(y), vz = _mm256_set1_ps(z);
                for (; k + 8 <= b; k += 8) {
                    __m256 xt = _mm256_sub_ps(_mm256_loadu_ps(sx + k), vx);
                    __m256 yt = _mm256_sub_ps(_mm256_loadu_ps(sy + k), vy);
                    __m256 zt = _mm256_sub_ps(_mm256_loadu_ps(sz + k), vz);
                    __m256 d = _mm256_add_ps(_mm256_mul_ps(xt, xt), _mm256_mul_ps(yt, yt));
                    d = _mm256_add_ps(d, _mm256_mul_ps(zt, zt));
                    if (_mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(sr2 + k), d, _CMP_GT_OQ))) {
                        hit = 1;
                        break;
                    }
                }
            }
            if (!hit) hit = hit_scalar(sx, sy, sz, sr2, k, b, x, y, z);
            if (hit) cnt++;
        }
        counts[rep] = cnt;
    }
}

__attribute__((target("avx512f"))) static void job_avx512(const FpfMcJob *j, const uint32_t *cs, const float *sx,
                                                         const float *sy, const float *sz, const float *sr2,
                                                         uint32_t *counts) {
    const uint32_t *cst = cs + j->cell_off;
    CellMap cm = cell_map(j);
    const uint32_t soff = j->sph_off;
    for (uint64_t s = 0, rep = 0; rep < FPF_MC_REPS; rep++) {
        uint32_t cnt = counts[rep];
        for (uint32_t it = 0; it < j->niter; it++, s++) {
            float x, y, z;
            sample_point_span(j, cm.span[0], cm.span[1], cm.span[2], s, &x, &y, &z);
            uint32_t c = cell_of(&cm, x, y, z);
            uint32_t a = soff + cst[c], b = soff + cst[c + 1];
            if (a == b) continue;
            __m512 vx = _mm512_set1_ps(x), vy = _mm512_set1_ps(y), vz = _mm512_set1_ps(z);
            int hit = 0;
            for (uint32_t k = a; k < b; k += 16) {
                uint32_t left = b - k;
                __mmask16 m = left >= 16 ? (__mmask16)0xffff : (__mmask16)((1u << left) - 1u);
                __m512 xt = _mm512_sub_ps(_mm512_maskz_loadu_ps(m, sx + k), vx);
                __m512 yt = _mm512_sub_ps(_mm512_maskz_loadu_ps(m, sy + k), vy);
                __m512 zt = _mm512_sub_ps(_mm512_maskz_loadu_ps(m, sz + k), vz);
                __m512 d = _mm512_add_ps(_mm512_mul_ps(xt, xt), _mm512_mul_ps(yt, yt));
                d = _mm512_add_ps(d, _mm512_mul_ps(zt, zt));
                if (_mm512_mask_cmp_ps_mask(m, _mm512_maskz_loadu_ps(m, sr2 + k), d, _CMP_GT_OQ)) {
                    hit = 1;
                    break;
                }
            }
            if (hit) cnt++;
        }
        counts[rep] = cnt;
    }
}

typedef void (*job_fn)(const FpfMcJob *, const uint32_t *, const float *, const float *, const float *,
                       const float *, uint32_t *);

static int g_level = 0; /* 1 scalar, 2 avx2, 3 avx512 */

static int detect_level(void) {
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx512f")) return 3;
    if (__builtin_cpu_supports("avx2")) return 2;
    return 1;
}

int fpf_cpu_force(int level) {
    int best = detect_level();
    if (level <= 0 || level > best) level = best;
    __atomic_store_n(&g_level, level, __ATOMIC_RELAXED);
    return level;
}

static int level(void) {
    int l = __atomic_load_n(&g_level, __ATOMIC_RELAXED);
    if (l == 0) l = fpf_cpu_force(0);
    return l;
}

const char *fpf_cpu_path(void) {
    switch (level()) {
    case 3: return "avx512";
    case 2: return "avx2";
    default: return "scalar";
    }
}

void fpf_mc_job_cpu(const FpfMcJob *job, const uint32_t *cell_start, const float *sx, const float *sy,
                    const float *sz, const float *sr2, uint32_t *counts) {
    job_fn f = job_scalar;
    switch (level()) {
    case 3: f = job_avx512; break;
    case 2: f = job_avx2; break;
    default: break;
    }
    f(job, cell_start, sx, sy, sz, sr2, counts);
}
