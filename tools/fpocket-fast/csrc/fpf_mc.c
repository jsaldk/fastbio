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

__attribute__((target("avx2"))) static inline int hit_avx2_sse(const float *sx, const float *sy, const float *sz,
                                                               const float *sr2, uint32_t a, uint32_t b,
                                                               float x, float y, float z) {
    uint32_t k = a;
    if (k + 8 <= b) {
        __m256 vx = _mm256_set1_ps(x), vy = _mm256_set1_ps(y), vz = _mm256_set1_ps(z);
        for (; k + 8 <= b; k += 8) {
            __m256 xt = _mm256_sub_ps(_mm256_loadu_ps(sx + k), vx);
            __m256 yt = _mm256_sub_ps(_mm256_loadu_ps(sy + k), vy);
            __m256 zt = _mm256_sub_ps(_mm256_loadu_ps(sz + k), vz);
            __m256 d = _mm256_add_ps(_mm256_mul_ps(xt, xt), _mm256_mul_ps(yt, yt));
            d = _mm256_add_ps(d, _mm256_mul_ps(zt, zt));
            if (_mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(sr2 + k), d, _CMP_GT_OQ))) return 1;
        }
    }
    if (k + 4 <= b) {
        __m128 vx = _mm_set1_ps(x), vy = _mm_set1_ps(y), vz = _mm_set1_ps(z);
        __m128 xt = _mm_sub_ps(_mm_loadu_ps(sx + k), vx);
        __m128 yt = _mm_sub_ps(_mm_loadu_ps(sy + k), vy);
        __m128 zt = _mm_sub_ps(_mm_loadu_ps(sz + k), vz);
        __m128 d = _mm_add_ps(_mm_mul_ps(xt, xt), _mm_mul_ps(yt, yt));
        d = _mm_add_ps(d, _mm_mul_ps(zt, zt));
        if (_mm_movemask_ps(_mm_cmpgt_ps(_mm_loadu_ps(sr2 + k), d))) return 1;
        k += 4;
    }
    for (; k < b; k++) {
        float xt = sx[k] - x, yt = sy[k] - y, zt = sz[k] - z;
        float d = xt * xt + yt * yt;
        d = d + zt * zt;
        if (sr2[k] > d) return 1;
    }
    return 0;
}

__attribute__((target("avx2"))) static void job_avx2(const FpfMcJob *j, const uint32_t *cs, const float *sx,
                                                    const float *sy, const float *sz, const float *sr2,
                                                    uint32_t *counts) {
    const uint32_t *cst = cs + j->cell_off;
    CellMap cm = cell_map(j);
    const uint32_t soff = j->sph_off;
    const float bx0 = j->bmin[0], by0 = j->bmin[1], bz0 = j->bmin[2];
    const float sp0 = cm.span[0], sp1 = cm.span[1], sp2 = cm.span[2];
    const uint64_t seed = j->seed;
    const float K = 1.0f / 16777216.0f;
    const __m256d vlo0 = _mm256_set1_pd(cm.lo[0]), vlo1 = _mm256_set1_pd(cm.lo[1]), vlo2 = _mm256_set1_pd(cm.lo[2]);
    const __m256d vinv0 = _mm256_set1_pd(cm.inv[0]), vinv1 = _mm256_set1_pd(cm.inv[1]), vinv2 = _mm256_set1_pd(cm.inv[2]);
    const __m128i vzero = _mm_setzero_si128();
    const __m128i vhi0 = _mm_set1_epi32((int)cm.hi[0]);
    const __m128i vhi1 = _mm_set1_epi32((int)cm.hi[1]);
    const __m128i vhi2 = _mm_set1_epi32((int)cm.hi[2]);
    const __m128i vd0 = _mm_set1_epi32((int)cm.d0);
    const __m128i vd1 = _mm_set1_epi32((int)cm.d1);
    for (uint64_t s = 0, rep = 0; rep < FPF_MC_REPS; rep++) {
        uint32_t cnt = counts[rep];
        uint32_t it = 0;
        for (; it + 4 <= j->niter; it += 4, s += 4) {
            uint64_t b0 = seed + s * 2u;
            uint64_t h1_0 = mix64(b0),      h2_0 = mix64(b0 + 1u);
            uint64_t h1_1 = mix64(b0 + 2u), h2_1 = mix64(b0 + 3u);
            uint64_t h1_2 = mix64(b0 + 4u), h2_2 = mix64(b0 + 5u);
            uint64_t h1_3 = mix64(b0 + 6u), h2_3 = mix64(b0 + 7u);

            float x0 = bx0 + (float)(h1_0 >> 40) * K * sp0;
            float y0 = by0 + (float)((h1_0 >> 16) & 0xffffffULL) * K * sp1;
            float z0 = bz0 + (float)(h2_0 >> 40) * K * sp2;
            float x1 = bx0 + (float)(h1_1 >> 40) * K * sp0;
            float y1 = by0 + (float)((h1_1 >> 16) & 0xffffffULL) * K * sp1;
            float z1 = bz0 + (float)(h2_1 >> 40) * K * sp2;
            float x2 = bx0 + (float)(h1_2 >> 40) * K * sp0;
            float y2 = by0 + (float)((h1_2 >> 16) & 0xffffffULL) * K * sp1;
            float z2 = bz0 + (float)(h2_2 >> 40) * K * sp2;
            float x3 = bx0 + (float)(h1_3 >> 40) * K * sp0;
            float y3 = by0 + (float)((h1_3 >> 16) & 0xffffffULL) * K * sp1;
            float z3 = bz0 + (float)(h2_3 >> 40) * K * sp2;

            __m256d vx = _mm256_cvtps_pd(_mm_setr_ps(x0, x1, x2, x3));
            __m256d vy = _mm256_cvtps_pd(_mm_setr_ps(y0, y1, y2, y3));
            __m256d vz = _mm256_cvtps_pd(_mm_setr_ps(z0, z1, z2, z3));
            __m128i ix = _mm_min_epi32(_mm_max_epi32(_mm256_cvttpd_epi32(_mm256_mul_pd(_mm256_sub_pd(vx, vlo0), vinv0)), vzero), vhi0);
            __m128i iy = _mm_min_epi32(_mm_max_epi32(_mm256_cvttpd_epi32(_mm256_mul_pd(_mm256_sub_pd(vy, vlo1), vinv1)), vzero), vhi1);
            __m128i iz = _mm_min_epi32(_mm_max_epi32(_mm256_cvttpd_epi32(_mm256_mul_pd(_mm256_sub_pd(vz, vlo2), vinv2)), vzero), vhi2);
            __m128i vc = _mm_add_epi32(_mm_mullo_epi32(_mm_add_epi32(_mm_mullo_epi32(iz, vd1), iy), vd0), ix);
            uint32_t c_arr[4];
            _mm_storeu_si128((__m128i *)c_arr, vc);

            uint32_t a0 = soff + cst[c_arr[0]], e0 = soff + cst[c_arr[0] + 1];
            uint32_t a1 = soff + cst[c_arr[1]], e1 = soff + cst[c_arr[1] + 1];
            uint32_t a2 = soff + cst[c_arr[2]], e2 = soff + cst[c_arr[2] + 1];
            uint32_t a3 = soff + cst[c_arr[3]], e3 = soff + cst[c_arr[3] + 1];

            if (a0 != e0 && hit_avx2_sse(sx, sy, sz, sr2, a0, e0, x0, y0, z0)) cnt++;
            if (a1 != e1 && hit_avx2_sse(sx, sy, sz, sr2, a1, e1, x1, y1, z1)) cnt++;
            if (a2 != e2 && hit_avx2_sse(sx, sy, sz, sr2, a2, e2, x2, y2, z2)) cnt++;
            if (a3 != e3 && hit_avx2_sse(sx, sy, sz, sr2, a3, e3, x3, y3, z3)) cnt++;
        }
        for (; it < j->niter; it++, s++) {
            float x, y, z;
            sample_point_span(j, sp0, sp1, sp2, s, &x, &y, &z);
            uint32_t c = cell_of(&cm, x, y, z);
            uint32_t a = soff + cst[c], b = soff + cst[c + 1];
            if (a != b && hit_avx2_sse(sx, sy, sz, sr2, a, b, x, y, z)) cnt++;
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

static void asa_atom_scalar(int n_sph, const double *sph_x, const double *sph_y, const double *sph_z,
                            double ax, double ay, double az, double rr,
                            int n_uv, const float *uv_x, const float *uv_y, const float *uv_z, const float *uv_r2,
                            int n_nb, const float *nx, const float *ny, const float *nz,
                            const double *nlim, const uint8_t *napol_flag,
                            int track_pol, int *napol_out, int *npol_out, int *nnb_out) {
    int napol = 0, npol = 0, nnb = 0;
    for (int k = 0; k < n_sph; k++) {
        float x = (float)(ax + sph_x[k] * rr);
        float y = (float)(ay + sph_y[k] * rr);
        float z = (float)(az + sph_z[k] * rr);
        int in_pocket = 0;
        for (int u = 0; u < n_uv; u++) {
            float dx = x - uv_x[u], dy = y - uv_y[u], dz = z - uv_z[u];
            float d = (dx * dx + dy * dy) + dz * dz;
            if (d <= uv_r2[u]) {
                in_pocket = 1;
                break;
            }
        }
        if (!in_pocket) continue;
        int buried = 0;
        for (int j = 0; j < n_nb; j++) {
            float dx = x - nx[j], dy = y - ny[j], dz = z - nz[j];
            float d = (dx * dx + dy * dy) + dz * dz;
            if ((double)d < nlim[j]) {
                if (track_pol) {
                    if (napol_flag[j]) napol++;
                    else npol++;
                }
                buried = 1;
                break;
            }
        }
        if (!buried) nnb++;
    }
    *napol_out = napol;
    *npol_out = npol;
    *nnb_out = nnb;
}

__attribute__((target("avx2"))) static void asa_atom_avx2(
    int n_sph, const double *sph_x, const double *sph_y, const double *sph_z,
    double ax, double ay, double az, double rr,
    int n_uv, const float *uv_x, const float *uv_y, const float *uv_z, const float *uv_r2,
    int n_nb, const float *nx, const float *ny, const float *nz,
    const double *nlim, const uint8_t *napol_flag,
    int track_pol, int *napol_out, int *npol_out, int *nnb_out) {
    int napol = 0, npol = 0, nnb = 0;
    __m256d vax = _mm256_set1_pd(ax);
    __m256d vay = _mm256_set1_pd(ay);
    __m256d vaz = _mm256_set1_pd(az);
    __m256d vrr = _mm256_set1_pd(rr);
    int k = 0;
    for (; k + 8 <= n_sph; k += 8) {
        __m128 xlo = _mm256_cvtpd_ps(_mm256_add_pd(vax, _mm256_mul_pd(_mm256_loadu_pd(sph_x + k), vrr)));
        __m128 xhi = _mm256_cvtpd_ps(_mm256_add_pd(vax, _mm256_mul_pd(_mm256_loadu_pd(sph_x + k + 4), vrr)));
        __m256 vpx = _mm256_insertf128_ps(_mm256_castps128_ps256(xlo), xhi, 1);

        __m128 ylo = _mm256_cvtpd_ps(_mm256_add_pd(vay, _mm256_mul_pd(_mm256_loadu_pd(sph_y + k), vrr)));
        __m128 yhi = _mm256_cvtpd_ps(_mm256_add_pd(vay, _mm256_mul_pd(_mm256_loadu_pd(sph_y + k + 4), vrr)));
        __m256 vpy = _mm256_insertf128_ps(_mm256_castps128_ps256(ylo), yhi, 1);

        __m128 zlo = _mm256_cvtpd_ps(_mm256_add_pd(vaz, _mm256_mul_pd(_mm256_loadu_pd(sph_z + k), vrr)));
        __m128 zhi = _mm256_cvtpd_ps(_mm256_add_pd(vaz, _mm256_mul_pd(_mm256_loadu_pd(sph_z + k + 4), vrr)));
        __m256 vpz = _mm256_insertf128_ps(_mm256_castps128_ps256(zlo), zhi, 1);

        unsigned alive = 0u;
        for (int u = 0; u < n_uv && alive != 0xffu; u++) {
            __m256 dx = _mm256_sub_ps(vpx, _mm256_set1_ps(uv_x[u]));
            __m256 dy = _mm256_sub_ps(vpy, _mm256_set1_ps(uv_y[u]));
            __m256 dz = _mm256_sub_ps(vpz, _mm256_set1_ps(uv_z[u]));
            __m256 d = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(dx, dx), _mm256_mul_ps(dy, dy)), _mm256_mul_ps(dz, dz));
            alive |= (unsigned)_mm256_movemask_ps(_mm256_cmp_ps(d, _mm256_set1_ps(uv_r2[u]), _CMP_LE_OQ));
        }
        if (alive == 0u) continue;
        for (int j = 0; j < n_nb && alive != 0u; j++) {
            __m256 dx = _mm256_sub_ps(vpx, _mm256_set1_ps(nx[j]));
            __m256 dy = _mm256_sub_ps(vpy, _mm256_set1_ps(ny[j]));
            __m256 dz = _mm256_sub_ps(vpz, _mm256_set1_ps(nz[j]));
            __m256 d = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(dx, dx), _mm256_mul_ps(dy, dy)), _mm256_mul_ps(dz, dz));
            __m256d vlim = _mm256_set1_pd(nlim[j]);
            __m256d d_lo = _mm256_cvtps_pd(_mm256_castps256_ps128(d));
            __m256d d_hi = _mm256_cvtps_pd(_mm256_extractf128_ps(d, 1));
            unsigned m_lo = (unsigned)_mm256_movemask_pd(_mm256_cmp_pd(d_lo, vlim, _CMP_LT_OQ));
            unsigned m_hi = (unsigned)_mm256_movemask_pd(_mm256_cmp_pd(d_hi, vlim, _CMP_LT_OQ));
            unsigned newly = alive & (m_lo | (m_hi << 4));
            if (newly) {
                if (track_pol) {
                    int cnt = __builtin_popcount(newly);
                    if (napol_flag[j]) napol += cnt;
                    else npol += cnt;
                }
                alive &= ~newly;
            }
        }
        nnb += __builtin_popcount(alive);
    }
    if (k < n_sph) {
        int ta = 0, tp = 0, tn = 0;
        asa_atom_scalar(n_sph - k, sph_x + k, sph_y + k, sph_z + k, ax, ay, az, rr,
                        n_uv, uv_x, uv_y, uv_z, uv_r2,
                        n_nb, nx, ny, nz, nlim, napol_flag, track_pol, &ta, &tp, &tn);
        napol += ta;
        npol += tp;
        nnb += tn;
    }
    *napol_out = napol;
    *npol_out = npol;
    *nnb_out = nnb;
}

__attribute__((target("avx512f"))) static void asa_atom_avx512(
    int n_sph, const double *sph_x, const double *sph_y, const double *sph_z,
    double ax, double ay, double az, double rr,
    int n_uv, const float *uv_x, const float *uv_y, const float *uv_z, const float *uv_r2,
    int n_nb, const float *nx, const float *ny, const float *nz,
    const double *nlim, const uint8_t *napol_flag,
    int track_pol, int *napol_out, int *npol_out, int *nnb_out) {
    int napol = 0, npol = 0, nnb = 0;
    __m512d vax = _mm512_set1_pd(ax);
    __m512d vay = _mm512_set1_pd(ay);
    __m512d vaz = _mm512_set1_pd(az);
    __m512d vrr = _mm512_set1_pd(rr);
    int k = 0;
    for (; k + 16 <= n_sph; k += 16) {
        __m256 xlo = _mm512_cvtpd_ps(_mm512_add_pd(vax, _mm512_mul_pd(_mm512_loadu_pd(sph_x + k), vrr)));
        __m256 xhi = _mm512_cvtpd_ps(_mm512_add_pd(vax, _mm512_mul_pd(_mm512_loadu_pd(sph_x + k + 8), vrr)));
        __m512 vpx = _mm512_castpd_ps(_mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_castps_pd(xlo)), _mm256_castps_pd(xhi), 1));

        __m256 ylo = _mm512_cvtpd_ps(_mm512_add_pd(vay, _mm512_mul_pd(_mm512_loadu_pd(sph_y + k), vrr)));
        __m256 yhi = _mm512_cvtpd_ps(_mm512_add_pd(vay, _mm512_mul_pd(_mm512_loadu_pd(sph_y + k + 8), vrr)));
        __m512 vpy = _mm512_castpd_ps(_mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_castps_pd(ylo)), _mm256_castps_pd(yhi), 1));

        __m256 zlo = _mm512_cvtpd_ps(_mm512_add_pd(vaz, _mm512_mul_pd(_mm512_loadu_pd(sph_z + k), vrr)));
        __m256 zhi = _mm512_cvtpd_ps(_mm512_add_pd(vaz, _mm512_mul_pd(_mm512_loadu_pd(sph_z + k + 8), vrr)));
        __m512 vpz = _mm512_castpd_ps(_mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_castps_pd(zlo)), _mm256_castps_pd(zhi), 1));

        unsigned alive = 0u;
        for (int u = 0; u < n_uv && alive != 0xffffu; u++) {
            __m512 dx = _mm512_sub_ps(vpx, _mm512_set1_ps(uv_x[u]));
            __m512 dy = _mm512_sub_ps(vpy, _mm512_set1_ps(uv_y[u]));
            __m512 dz = _mm512_sub_ps(vpz, _mm512_set1_ps(uv_z[u]));
            __m512 d = _mm512_add_ps(_mm512_add_ps(_mm512_mul_ps(dx, dx), _mm512_mul_ps(dy, dy)), _mm512_mul_ps(dz, dz));
            alive |= (unsigned)_mm512_cmp_ps_mask(d, _mm512_set1_ps(uv_r2[u]), _CMP_LE_OQ);
        }
        if (alive == 0u) continue;
        for (int j = 0; j < n_nb && alive != 0u; j++) {
            __m512 dx = _mm512_sub_ps(vpx, _mm512_set1_ps(nx[j]));
            __m512 dy = _mm512_sub_ps(vpy, _mm512_set1_ps(ny[j]));
            __m512 dz = _mm512_sub_ps(vpz, _mm512_set1_ps(nz[j]));
            __m512 d = _mm512_add_ps(_mm512_add_ps(_mm512_mul_ps(dx, dx), _mm512_mul_ps(dy, dy)), _mm512_mul_ps(dz, dz));
            __m512d vlim = _mm512_set1_pd(nlim[j]);
            __m512d d_lo = _mm512_cvtps_pd(_mm512_castps512_ps256(d));
            __m512d d_hi = _mm512_cvtps_pd(_mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(d), 1)));
            unsigned m_lo = (unsigned)_mm512_cmp_pd_mask(d_lo, vlim, _CMP_LT_OQ);
            unsigned m_hi = (unsigned)_mm512_cmp_pd_mask(d_hi, vlim, _CMP_LT_OQ);
            unsigned newly = alive & (m_lo | (m_hi << 8));
            if (newly) {
                if (track_pol) {
                    int cnt = __builtin_popcount(newly);
                    if (napol_flag[j]) napol += cnt;
                    else npol += cnt;
                }
                alive &= ~newly;
            }
        }
        nnb += __builtin_popcount(alive);
    }
    if (k < n_sph) {
        int ta = 0, tp = 0, tn = 0;
        asa_atom_scalar(n_sph - k, sph_x + k, sph_y + k, sph_z + k, ax, ay, az, rr,
                        n_uv, uv_x, uv_y, uv_z, uv_r2,
                        n_nb, nx, ny, nz, nlim, napol_flag, track_pol, &ta, &tp, &tn);
        napol += ta;
        npol += tp;
        nnb += tn;
    }
    *napol_out = napol;
    *npol_out = npol;
    *nnb_out = nnb;
}

void fpf_asa_atom_cpu(int n_sph, const double *sph_x, const double *sph_y, const double *sph_z,
                      double ax, double ay, double az, double rr,
                      int n_uv, const float *uv_x, const float *uv_y, const float *uv_z, const float *uv_r2,
                      int n_nb, const float *nx, const float *ny, const float *nz,
                      const double *nlim, const uint8_t *napol_flag,
                      int track_pol, int *napol_out, int *npol_out, int *nnb_out) {
    switch (level()) {
    case 3:
        asa_atom_avx512(n_sph, sph_x, sph_y, sph_z, ax, ay, az, rr,
                        n_uv, uv_x, uv_y, uv_z, uv_r2,
                        n_nb, nx, ny, nz, nlim, napol_flag, track_pol, napol_out, npol_out, nnb_out);
        break;
    case 2:
        asa_atom_avx2(n_sph, sph_x, sph_y, sph_z, ax, ay, az, rr,
                      n_uv, uv_x, uv_y, uv_z, uv_r2,
                      n_nb, nx, ny, nz, nlim, napol_flag, track_pol, napol_out, npol_out, nnb_out);
        break;
    default:
        asa_atom_scalar(n_sph, sph_x, sph_y, sph_z, ax, ay, az, rr,
                        n_uv, uv_x, uv_y, uv_z, uv_r2,
                        n_nb, nx, ny, nz, nlim, napol_flag, track_pol, napol_out, npol_out, nnb_out);
        break;
    }
}
