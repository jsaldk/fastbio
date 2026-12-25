/* Runtime-dispatched SIMD Needleman-Wunsch DP kernels (AVX2 / AVX-512).
 * Uses strictly IEEE-754 float arithmetic (no FMA, no reassociation) so
 * AVX-512, AVX2, scalar, and CUDA produce bit-identical alignments. */
#include "usa_simd.h"
#include <immintrin.h>
#include <string.h>

#ifndef USA_ISA
#define USA_ISA 0
#endif

#if USA_ISA == 2 || USA_ISA == 3

#if USA_ISA == 2
#define W 8
#define FN usa_dp_avx2
typedef __m256 vf;
typedef __m256 vm;
#define VZERO() _mm256_setzero_ps()
#define VSET1(x) _mm256_set1_ps(x)
#define VLOAD(p) _mm256_loadu_ps(p)
#define VADD(a, b) _mm256_add_ps(a, b)
#define VSUB(a, b) _mm256_sub_ps(a, b)
#define VMUL(a, b) _mm256_mul_ps(a, b)
#define VDIV(a, b) _mm256_div_ps(a, b)
#define VGE(a, b) _mm256_cmp_ps(a, b, _CMP_GE_OQ)
#define MAND(a, b) _mm256_and_ps(a, b)
#define MZERO() _mm256_setzero_ps()
#define BLEND(m, a, b) _mm256_blendv_ps(a, b, m)
#define MBITS(m) ((unsigned)_mm256_movemask_ps(m))
#define LANE_LAST(v) _mm_cvtss_f32(_mm_permute_ps(_mm256_extractf128_ps(v, 1), 0xff))
static const int shift_idx_arr[8] = {0, 0, 1, 2, 3, 4, 5, 6};
#define SHIFT_DECL __m256i shidx = _mm256_loadu_si256((const __m256i *)shift_idx_arr)
#define VSHIFT_IN(v, x) _mm256_blend_ps(_mm256_permutevar8x32_ps(v, shidx), _mm256_set1_ps(x), 1)
#define MSHIFT_IN(m, bit) _mm256_blend_ps(_mm256_permutevar8x32_ps(m, shidx), (bit) ? _mm256_castsi256_ps(_mm256_set1_epi32(-1)) : _mm256_setzero_ps(), 1)
#define MLANE_LAST(m) ((MBITS(m) >> 7) & 1u)
#define MFROMBITS(bits) mask_from_bits8(bits)
static inline vm mask_from_bits8(unsigned b)
{
    const __m256i sel = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
    __m256i v = _mm256_and_si256(_mm256_set1_epi32((int)b), sel);
    return _mm256_castsi256_ps(_mm256_cmpeq_epi32(v, sel));
}
static inline vf gather_scores(const float *base, int stride, unsigned valid)
{
    const __m256i lane = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    __m256i idx = _mm256_mullo_epi32(lane, _mm256_set1_epi32(stride));
    vm m = mask_from_bits8(valid);
    return _mm256_mask_i32gather_ps(_mm256_setzero_ps(), base, idx, m, 4);
}
#else
#define W 16
#define FN usa_dp_avx512
typedef __m512 vf;
typedef __mmask16 vm;
#define VZERO() _mm512_setzero_ps()
#define VSET1(x) _mm512_set1_ps(x)
#define VLOAD(p) _mm512_loadu_ps(p)
#define VADD(a, b) _mm512_add_ps(a, b)
#define VSUB(a, b) _mm512_sub_ps(a, b)
#define VMUL(a, b) _mm512_mul_ps(a, b)
#define VDIV(a, b) _mm512_div_ps(a, b)
#define VGE(a, b) _mm512_cmp_ps_mask(a, b, _CMP_GE_OQ)
#define MAND(a, b) ((vm)((a) & (b)))
#define MZERO() ((vm)0)
#define BLEND(m, a, b) _mm512_mask_blend_ps(m, a, b)
#define MBITS(m) ((unsigned)(m))
#define LANE_LAST(v) _mm_cvtss_f32(_mm_permute_ps(_mm512_extractf32x4_ps(v, 3), 0xff))
#define SHIFT_DECL __m512i shidx = _mm512_setr_epi32(0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14)
#define VSHIFT_IN(v, x) _mm512_mask_blend_ps(1, _mm512_permutexvar_ps(shidx, v), _mm512_set1_ps(x))
#define MSHIFT_IN(m, bit) ((vm)((((unsigned)(m)) << 1) | ((bit) ? 1u : 0u)))
#define MLANE_LAST(m) ((((unsigned)(m)) >> 15) & 1u)
#define MFROMBITS(bits) ((vm)(bits))
static inline vf gather_scores(const float *base, int stride, unsigned valid)
{
    __m512i idx = _mm512_mullo_epi32(
        _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15),
        _mm512_set1_epi32(stride));
    return _mm512_mask_i32gather_ps(_mm512_setzero_ps(), (__mmask16)valid, idx, base, 4);
}
#endif

#define BYTES_PER_STEP (W / 8)
#define G 2

static inline void put_bits(uint8_t *p, unsigned v)
{
#if W == 8
    p[0] = (uint8_t)v;
#else
    p[0] = (uint8_t)v;
    p[1] = (uint8_t)(v >> 8);
#endif
}

static inline unsigned get_bit(const uint8_t *p, int k)
{
    return (p[k >> 3] >> (k & 7)) & 1u;
}

void FN(const usa_dp_args *a)
{
    const int n1 = a->n1, n2 = a->n2;
    const int nb = (n2 + W - 1) / W;
    const int L = n1 + W;
    const vf vgap = VSET1(a->gap);
    const vf one = VSET1(1.0f);
    const vf vrc = VSET1(a->rc);
    SHIFT_DECL;

    float *rx = a->scratch;
    float *ry = rx + (n1 + 3 * W);
    float *rz = ry + (n1 + 3 * W);
    float *pv = rz + (n1 + 3 * W);
    float *nv = pv + (n1 + 3 * W);
    uint8_t *pd = (uint8_t *)(nv + (n1 + 3 * W));
    uint8_t *nd = pd + (n1 + 3 * W);
    uint8_t *dirb = a->bits;
    uint8_t *vb = a->bits + (size_t)nb * L * BYTES_PER_STEP;

    if (a->implicit) {
        for (int p = 0; p < n1 + 3 * W; p++) {
            int i = n1 + W - p;
            if (i >= 1 && i <= n1) {
                rx[p] = a->xr[i];
                ry[p] = a->yr[i];
                rz[p] = a->zr[i];
            } else {
                rx[p] = 0.0f;
                ry[p] = 0.0f;
                rz[p] = 0.0f;
            }
        }
    }
    for (int i = 0; i < n1 + 3 * W; i++) {
        pv[i] = 0.0f; pd[i] = 0; nv[i] = 0.0f; nd[i] = 0;
    }

    for (int b0 = 0; b0 < nb; b0 += G) {
        const int ng = (nb - b0) < G ? (nb - b0) : G;
        vf X2[G], Y2[G], Z2[G], P1[G], L1[G], LASTV[G];
        vm P1d[G];
        unsigned colvalid[G];
        uint8_t *db[G], *vbb[G];
        float lastv[G];
        unsigned lastd[G];
        for (int g = 0; g < G; g++) {
            const int b = b0 + g;
            const int J0 = 1 + b * W;
            colvalid[g] = 0;
            for (int k = 0; k < W; k++) {
                if (g < ng && J0 + k <= n2) colvalid[g] |= 1u << k;
            }
            float tx[W], ty[W], tz[W];
            for (int k = 0; k < W; k++) {
                int j = J0 + k;
                int ok = a->implicit && g < ng && j <= n2;
                tx[k] = ok ? a->x2[j] : 0.0f;
                ty[k] = ok ? a->y2[j] : 0.0f;
                tz[k] = ok ? a->z2[j] : 0.0f;
            }
            X2[g] = VLOAD(tx); Y2[g] = VLOAD(ty); Z2[g] = VLOAD(tz);
            P1[g] = VZERO(); L1[g] = VZERO(); P1d[g] = MZERO(); LASTV[g] = VZERO();
            db[g] = dirb + (size_t)(b < nb ? b : 0) * L * BYTES_PER_STEP;
            vbb[g] = vb + (size_t)(b < nb ? b : 0) * L * BYTES_PER_STEP;
            lastv[g] = 0.0f; lastd[g] = 0;
        }
        const int T = n1 + W - 1 + (ng - 1) * W;
        for (int t = 1; t <= T; t++) {
            float inv[G];
            unsigned ind[G];
            for (int g = 0; g < ng; g++) {
                int s = t - g * W;
                if (g == 0) {
                    inv[0] = (s >= 1 && s < n1 + 3 * W) ? pv[s] : 0.0f;
                    ind[0] = (s >= 1 && s < n1 + 3 * W) ? pd[s] : 0;
                } else {
                    inv[g] = lastv[g - 1];
                    ind[g] = lastd[g - 1];
                }
            }
            for (int g = 0; g < ng; g++) {
                const int s = t - g * W;
                if (s < 1 || s >= n1 + W) continue;
                const int b = b0 + g;
                vf L2 = L1[g];
                L1[g] = VSHIFT_IN(P1[g], inv[g]);
                vm L1d = MSHIFT_IN(P1d[g], ind[g]);
                vf S;
                if (a->implicit) {
                    int p = n1 + W - s;
                    vf dx = VSUB(VLOAD(rx + p), X2[g]);
                    vf dy = VSUB(VLOAD(ry + p), Y2[g]);
                    vf dz = VSUB(VLOAD(rz + p), Z2[g]);
                    vf dd = VADD(VADD(VMUL(dx, dx), VMUL(dy, dy)), VMUL(dz, dz));
                    S = VDIV(one, VADD(VMUL(dd, vrc), one));
                } else {
                    unsigned lo = (s > n1) ? (unsigned)(s - n1) : 0u;
                    unsigned hi = (s < W) ? (unsigned)s : (unsigned)W;
                    unsigned valid = (lo < hi) ? (((1u << (hi - lo)) - 1u) << lo) : 0u;
                    valid &= colvalid[g];
                    S = gather_scores(a->score + (size_t)(1 + b * W) * (size_t)(n1 + 1) + (size_t)s, n1, valid);
                }
                vf D = VADD(L2, S);
                vf H = BLEND(P1d[g], P1[g], VADD(P1[g], vgap));
                vf V = BLEND(L1d, L1[g], VADD(L1[g], vgap));
                vm path = MAND(VGE(D, H), VGE(D, V));
                vm vge = VGE(V, H);
                vf val = BLEND(path, BLEND(vge, H, V), D);
                if (s < W) {
                    unsigned act = (1u << s) - 1u;
                    vm am = MFROMBITS(act);
                    val = BLEND(am, VZERO(), val);
                    path = MAND(path, am);
                }
                put_bits(db[g] + (size_t)s * BYTES_PER_STEP, MBITS(path));
                put_bits(vbb[g] + (size_t)s * BYTES_PER_STEP, MBITS(vge));
                P1[g] = val;
                P1d[g] = path;
                LASTV[g] = val;
            }
            for (int g = 0; g < ng; g++) {
                int s = t - g * W;
                if (s < 1 || s >= n1 + W) { lastv[g] = 0.0f; lastd[g] = 0; continue; }
                lastv[g] = LANE_LAST(LASTV[g]);
                lastd[g] = MLANE_LAST(P1d[g]);
                if (g == ng - 1) {
                    int il = s - (W - 1);
                    if (il >= 1 && il <= n1) { nv[il] = lastv[g]; nd[il] = (uint8_t)lastd[g]; }
                }
            }
        }
        float *tv = pv; pv = nv; nv = tv;
        uint8_t *td = pd; pd = nd; nd = td;
        for (int i = n1 + 1; i < n1 + 3 * W; i++) { pv[i] = 0.0f; pd[i] = 0; }
    }

    int *invmap = a->invmap;
    for (int j = 1; j <= n2; j++) invmap[j] = -1;
    int i = n1, j = n2;
    while (i > 0 && j > 0) {
        int b = (j - 1) / W, k = (j - 1) % W, s = i + k;
        size_t off = ((size_t)b * L + (size_t)s) * BYTES_PER_STEP;
        if (get_bit(dirb + off, k)) {
            invmap[j] = i;
            i--; j--;
        } else if (get_bit(vb + off, k)) {
            j--;
        } else {
            i--;
        }
    }
}

#if USA_ISA == 2
void usa_rot_dist_inv_avx2(int n,
                           const float *ax, const float *ay, const float *az,
                           const float *bx, const float *by, const float *bz,
                           const double u[3][3], const double t[3], float rc,
                           float *dis2_out, float *inv_out)
{
    const __m256d u00 = _mm256_set1_pd(u[0][0]), u01 = _mm256_set1_pd(u[0][1]), u02 = _mm256_set1_pd(u[0][2]), t0 = _mm256_set1_pd(t[0]);
    const __m256d u10 = _mm256_set1_pd(u[1][0]), u11 = _mm256_set1_pd(u[1][1]), u12 = _mm256_set1_pd(u[1][2]), t1 = _mm256_set1_pd(t[1]);
    const __m256d u20 = _mm256_set1_pd(u[2][0]), u21 = _mm256_set1_pd(u[2][1]), u22 = _mm256_set1_pd(u[2][2]), t2 = _mm256_set1_pd(t[2]);
    const __m256 vrc = _mm256_set1_ps(rc);
    const __m256 vone = _mm256_set1_ps(1.0f);
    int k = 0;
    for (; k + 8 <= n; k += 8) {
        __m256d x0 = _mm256_cvtps_pd(_mm_loadu_ps(ax + k));
        __m256d y0 = _mm256_cvtps_pd(_mm_loadu_ps(ay + k));
        __m256d z0 = _mm256_cvtps_pd(_mm_loadu_ps(az + k));
        __m256d x1 = _mm256_cvtps_pd(_mm_loadu_ps(ax + k + 4));
        __m256d y1 = _mm256_cvtps_pd(_mm_loadu_ps(ay + k + 4));
        __m256d z1 = _mm256_cvtps_pd(_mm_loadu_ps(az + k + 4));

        __m256d rx0 = _mm256_add_pd(_mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(u00, x0), _mm256_mul_pd(u01, y0)), t0), _mm256_mul_pd(u02, z0));
        __m256d ry0 = _mm256_add_pd(_mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(u10, x0), _mm256_mul_pd(u11, y0)), t1), _mm256_mul_pd(u12, z0));
        __m256d rz0 = _mm256_add_pd(_mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(u20, x0), _mm256_mul_pd(u21, y0)), t2), _mm256_mul_pd(u22, z0));

        __m256d rx1 = _mm256_add_pd(_mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(u00, x1), _mm256_mul_pd(u01, y1)), t0), _mm256_mul_pd(u02, z1));
        __m256d ry1 = _mm256_add_pd(_mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(u10, x1), _mm256_mul_pd(u11, y1)), t1), _mm256_mul_pd(u12, z1));
        __m256d rz1 = _mm256_add_pd(_mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(u20, x1), _mm256_mul_pd(u21, y1)), t2), _mm256_mul_pd(u22, z1));

        __m256 rx = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm256_cvtpd_ps(rx0)), _mm256_cvtpd_ps(rx1), 1);
        __m256 ry = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm256_cvtpd_ps(ry0)), _mm256_cvtpd_ps(ry1), 1);
        __m256 rz = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm256_cvtpd_ps(rz0)), _mm256_cvtpd_ps(rz1), 1);

        __m256 dx = _mm256_sub_ps(rx, _mm256_loadu_ps(bx + k));
        __m256 dy = _mm256_sub_ps(ry, _mm256_loadu_ps(by + k));
        __m256 dz = _mm256_sub_ps(rz, _mm256_loadu_ps(bz + k));
        __m256 d2 = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(dx, dx), _mm256_mul_ps(dy, dy)), _mm256_mul_ps(dz, dz));
        __m256 iv = _mm256_div_ps(vone, _mm256_add_ps(_mm256_mul_ps(d2, vrc), vone));
        _mm256_storeu_ps(dis2_out + k, d2);
        _mm256_storeu_ps(inv_out + k, iv);
    }
    for (; k < n; k++) {
        double x = (double)ax[k], y = (double)ay[k], z = (double)az[k];
        float rx = (float)(((u[0][0] * x + u[0][1] * y) + t[0]) + u[0][2] * z);
        float ry = (float)(((u[1][0] * x + u[1][1] * y) + t[1]) + u[1][2] * z);
        float rz = (float)(((u[2][0] * x + u[2][1] * y) + t[2]) + u[2][2] * z);
        float dx = rx - bx[k], dy = ry - by[k], dz = rz - bz[k];
        float d2 = (dx * dx + dy * dy) + dz * dz;
        dis2_out[k] = d2;
        inv_out[k] = 1.0f / (d2 * rc + 1.0f);
    }
}
#else
void usa_rot_dist_inv_avx512(int n,
                             const float *ax, const float *ay, const float *az,
                             const float *bx, const float *by, const float *bz,
                             const double u[3][3], const double t[3], float rc,
                             float *dis2_out, float *inv_out)
{
    const __m512d u00 = _mm512_set1_pd(u[0][0]), u01 = _mm512_set1_pd(u[0][1]), u02 = _mm512_set1_pd(u[0][2]), t0 = _mm512_set1_pd(t[0]);
    const __m512d u10 = _mm512_set1_pd(u[1][0]), u11 = _mm512_set1_pd(u[1][1]), u12 = _mm512_set1_pd(u[1][2]), t1 = _mm512_set1_pd(t[1]);
    const __m512d u20 = _mm512_set1_pd(u[2][0]), u21 = _mm512_set1_pd(u[2][1]), u22 = _mm512_set1_pd(u[2][2]), t2 = _mm512_set1_pd(t[2]);
    const __m512 vrc = _mm512_set1_ps(rc);
    const __m512 vone = _mm512_set1_ps(1.0f);
    int k = 0;
    for (; k + 16 <= n; k += 16) {
        __m512d x0 = _mm512_cvtps_pd(_mm256_loadu_ps(ax + k));
        __m512d y0 = _mm512_cvtps_pd(_mm256_loadu_ps(ay + k));
        __m512d z0 = _mm512_cvtps_pd(_mm256_loadu_ps(az + k));
        __m512d x1 = _mm512_cvtps_pd(_mm256_loadu_ps(ax + k + 8));
        __m512d y1 = _mm512_cvtps_pd(_mm256_loadu_ps(ay + k + 8));
        __m512d z1 = _mm512_cvtps_pd(_mm256_loadu_ps(az + k + 8));

        __m512d rx0 = _mm512_add_pd(_mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(u00, x0), _mm512_mul_pd(u01, y0)), t0), _mm512_mul_pd(u02, z0));
        __m512d ry0 = _mm512_add_pd(_mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(u10, x0), _mm512_mul_pd(u11, y0)), t1), _mm512_mul_pd(u12, z0));
        __m512d rz0 = _mm512_add_pd(_mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(u20, x0), _mm512_mul_pd(u21, y0)), t2), _mm512_mul_pd(u22, z0));

        __m512d rx1 = _mm512_add_pd(_mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(u00, x1), _mm512_mul_pd(u01, y1)), t0), _mm512_mul_pd(u02, z1));
        __m512d ry1 = _mm512_add_pd(_mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(u10, x1), _mm512_mul_pd(u11, y1)), t1), _mm512_mul_pd(u12, z1));
        __m512d rz1 = _mm512_add_pd(_mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(u20, x1), _mm512_mul_pd(u21, y1)), t2), _mm512_mul_pd(u22, z1));

        __m512 rx = _mm512_insertf32x8(_mm512_castps256_ps512(_mm512_cvtpd_ps(rx0)), _mm512_cvtpd_ps(rx1), 1);
        __m512 ry = _mm512_insertf32x8(_mm512_castps256_ps512(_mm512_cvtpd_ps(ry0)), _mm512_cvtpd_ps(ry1), 1);
        __m512 rz = _mm512_insertf32x8(_mm512_castps256_ps512(_mm512_cvtpd_ps(rz0)), _mm512_cvtpd_ps(rz1), 1);

        __m512 dx = _mm512_sub_ps(rx, _mm512_loadu_ps(bx + k));
        __m512 dy = _mm512_sub_ps(ry, _mm512_loadu_ps(by + k));
        __m512 dz = _mm512_sub_ps(rz, _mm512_loadu_ps(bz + k));
        __m512 d2 = _mm512_add_ps(_mm512_add_ps(_mm512_mul_ps(dx, dx), _mm512_mul_ps(dy, dy)), _mm512_mul_ps(dz, dz));
        __m512 iv = _mm512_div_ps(vone, _mm512_add_ps(_mm512_mul_ps(d2, vrc), vone));
        _mm512_storeu_ps(dis2_out + k, d2);
        _mm512_storeu_ps(inv_out + k, iv);
    }
    for (; k < n; k++) {
        double x = (double)ax[k], y = (double)ay[k], z = (double)az[k];
        float rx = (float)(((u[0][0] * x + u[0][1] * y) + t[0]) + u[0][2] * z);
        float ry = (float)(((u[1][0] * x + u[1][1] * y) + t[1]) + u[1][2] * z);
        float rz = (float)(((u[2][0] * x + u[2][1] * y) + t[2]) + u[2][2] * z);
        float dx = rx - bx[k], dy = ry - by[k], dz = rz - bz[k];
        float d2 = (dx * dx + dy * dy) + dz * dz;
        dis2_out[k] = d2;
        inv_out[k] = 1.0f / (d2 * rc + 1.0f);
    }
}
#endif

#endif
