/* ISA-specific kernels, compiled once per ISA level (see build.rs):
 *   TMF_ISA == 2 : AVX2, 8 float lanes
 *   TMF_ISA == 3 : AVX-512F/BW/VL/DQ, 16 float lanes
 * Only exactly-rounded IEEE operations are used (add, mul, div, compare,
 * blend); there is no FMA and no reassociation. */
#include "tmf_simd.h"
#include <immintrin.h>
#include <string.h>

#ifndef TMF_ISA
#define TMF_ISA 0
#endif

#if TMF_ISA == 2 || TMF_ISA == 3

#if TMF_ISA == 2
#define W 8
#define FN tmf_dp_avx2
#define FN_ROTX tmf_rotx_dist2_avx2
typedef __m256 vf;
typedef __m256 vm;                   /* lane mask as all-ones float */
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
#define BLEND(m, a, b) _mm256_blendv_ps(a, b, m)   /* m ? b : a */
#define MBITS(m) ((unsigned)_mm256_movemask_ps(m))
#define LANE_LAST(v) _mm_cvtss_f32(_mm_permute_ps(_mm256_extractf128_ps(v, 1), 0xff))
static const int shift_idx_arr[8] = {0, 0, 1, 2, 3, 4, 5, 6};
#define SHIFT_DECL __m256i shidx = _mm256_loadu_si256((const __m256i *)shift_idx_arr)
/* shift lanes up by one, lane 0 <- x */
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
/* masked gather of explicit scores: lane k reads base[k*stride] */
static inline vf gather_scores(const float *base, int stride, unsigned valid)
{
    const __m256i lane = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    __m256i idx = _mm256_mullo_epi32(lane, _mm256_set1_epi32(stride));
    vm m = mask_from_bits8(valid);
    return _mm256_mask_i32gather_ps(_mm256_setzero_ps(), base, idx, m, 4);
}
#else
#define W 16
#define FN tmf_dp_avx512
#define FN_ROTX tmf_rotx_dist2_avx512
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
    __m512i idx = _mm512_mullo_epi32(_mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15),
                                     _mm512_set1_epi32(stride));
    return _mm512_mask_i32gather_ps(_mm512_setzero_ps(), (__mmask16)valid, idx, base, 4);
}
#endif

#define BYTES_PER_STEP (W / 8)
#ifndef G
#if TMF_ISA == 3
#define G 1
#else
#define G 4
#endif
#endif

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

void FN(const tmf_dp_args *a)
{
    const int n1 = a->n1, n2 = a->n2;
    const int nb = (n2 + W - 1) / W;
    const int L = n1 + W;                /* steps per block: s = 1 .. n1+W-1 */
    const float gap = a->gap;
    const vf vgap = VSET1(gap);
    const vf one = VSET1(1.0f);
    const vf vrc = VSET1(a->rc);
    SHIFT_DECL;

    /* scratch layout */
    float *rx = a->scratch;                   /* reversed rotated chain 1     */
    float *ry = rx + (n1 + 3 * W);
    float *rz = ry + (n1 + 3 * W);
    float *pv = rz + (n1 + 3 * W);            /* boundary column values       */
    float *nv = pv + (n1 + 3 * W);
    uint8_t *pd = (uint8_t *)(nv + (n1 + 3 * W)); /* boundary column dirs     */
    uint8_t *nd = pd + (n1 + 3 * W);
    uint8_t *dirb = a->bits;
    uint8_t *vb = a->bits + (size_t)nb * L * BYTES_PER_STEP;

    /* rev[p] holds row i = n1 + W - p; lanes k=0..W-1 at step s read rows
     * s, s-1, ..., s-W+1, i.e. rev[n1+W-s .. n1+2W-1-s] (contiguous). */
    if (a->implicit) {
        for (int p = 0; p < n1 + 3 * W; p++) {
            int i = n1 + W - p;
            if (i >= 1 && i <= n1) { rx[p] = a->xr[i]; ry[p] = a->yr[i]; rz[p] = a->zr[i]; }
            else { rx[p] = 0.0f; ry[p] = 0.0f; rz[p] = 0.0f; }
        }
    }
    for (int i = 0; i < n1 + 3 * W; i++) { pv[i] = 0.0f; pd[i] = 0; nv[i] = 0.0f; nd[i] = 0; }

    /* Groups of G consecutive column blocks run as one super-wavefront:
     * block g of a group lags W*g steps, so at each iteration the G block
     * updates are independent (they only read the previous iteration) and
     * the boundary column passes between blocks in registers. */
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
            for (int k = 0; k < W; k++) if (g < ng && J0 + k <= n2) colvalid[g] |= 1u << k;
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
        if (a->implicit) {
            const int steady_lo = G * W;
            const int steady_hi = n1;
            const int can_steady = (ng == G) && (steady_lo <= steady_hi);
            for (int t = 1; t <= T; ) {
                if (can_steady && t >= steady_lo && t <= steady_hi) {
                    /* Hot steady-state: all G blocks active, W <= s <= n1, no boundary checks. */
                    for (; t <= steady_hi; t++) {
                        vf S[G];
                        for (int g = 0; g < G; g++) {
                            const int s = t - g * W;
                            const int p = n1 + W - s;
                            vf dx = VSUB(VLOAD(rx + p), X2[g]);
                            vf dy = VSUB(VLOAD(ry + p), Y2[g]);
                            vf dz = VSUB(VLOAD(rz + p), Z2[g]);
                            vf dd = VADD(VADD(VMUL(dx, dx), VMUL(dy, dy)), VMUL(dz, dz));
                            S[g] = VDIV(one, VADD(VMUL(dd, vrc), one));
                        }
                        float inv0 = pv[t];
                        unsigned ind0 = pd[t];
                        float nlastv[G];
                        unsigned nlastd[G];
                        for (int g = 0; g < G; g++) {
                            const int s = t - g * W;
                            const float iv = (g == 0) ? inv0 : lastv[g - 1];
                            const unsigned id = (g == 0) ? ind0 : lastd[g - 1];
                            vf L2 = L1[g];
                            L1[g] = VSHIFT_IN(P1[g], iv);
                            vm L1d = MSHIFT_IN(P1d[g], id);
                            vf D = VADD(L2, S[g]);
                            vf H = BLEND(P1d[g], P1[g], VADD(P1[g], vgap));
                            vf V = BLEND(L1d, L1[g], VADD(L1[g], vgap));
                            vm path = MAND(VGE(D, H), VGE(D, V));
                            vm vge = VGE(V, H);
                            vf val = BLEND(path, BLEND(vge, H, V), D);
                            put_bits(db[g] + (size_t)s * BYTES_PER_STEP, MBITS(path));
                            put_bits(vbb[g] + (size_t)s * BYTES_PER_STEP, MBITS(vge));
                            P1[g] = val;
                            P1d[g] = path;
                            nlastv[g] = LANE_LAST(val);
                            nlastd[g] = MLANE_LAST(path);
                        }
                        for (int g = 0; g < G; g++) {
                            lastv[g] = nlastv[g];
                            lastd[g] = nlastd[g];
                        }
                        const int il = t - (G - 1) * W - (W - 1);
                        nv[il] = nlastv[G - 1];
                        nd[il] = (uint8_t)nlastd[G - 1];
                    }
                    continue;
                }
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
                    vf L2 = L1[g];
                    L1[g] = VSHIFT_IN(P1[g], inv[g]);
                    vm L1d = MSHIFT_IN(P1d[g], ind[g]);
                    int p = n1 + W - s;
                    vf dx = VSUB(VLOAD(rx + p), X2[g]);
                    vf dy = VSUB(VLOAD(ry + p), Y2[g]);
                    vf dz = VSUB(VLOAD(rz + p), Z2[g]);
                    vf dd = VADD(VADD(VMUL(dx, dx), VMUL(dy, dy)), VMUL(dz, dz));
                    vf S = VDIV(one, VADD(VMUL(dd, vrc), one));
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
                t++;
            }
        } else {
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
                    unsigned valid = 0;
                    for (int k = 0; k < W; k++) {
                        int i = s - k;
                        if (i >= 1 && i <= n1) valid |= 1u << k;
                    }
                    valid &= colvalid[g];
                    vf S = gather_scores(a->score + (size_t)(1 + b * W) * (size_t)(n1 + 1) + (size_t)s, n1, valid);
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
        }
        float *tv = pv; pv = nv; nv = tv;
        uint8_t *td = pd; pd = nd; nd = td;
        for (int i = n1 + 1; i < n1 + 3 * W; i++) { pv[i] = 0.0f; pd[i] = 0; }
    }

    /* traceback */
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

void FN_ROTX(const double u[3][3], const double t[3],
             const float *x1, const float *y1, const float *z1,
             const float *x2, const float *y2, const float *z2,
             int n, float rc,
             float *xt, float *yt, float *zt,
             float *dis2_out, float *inv_out)
{
    const double u00 = u[0][0], u01 = u[0][1], u02 = u[0][2], t0 = t[0];
    const double u10 = u[1][0], u11 = u[1][1], u12 = u[1][2], t1 = t[1];
    const double u20 = u[2][0], u21 = u[2][1], u22 = u[2][2], t2 = t[2];
    int i = 0;

#if TMF_ISA == 3
    const __m512d vu00 = _mm512_set1_pd(u00), vu01 = _mm512_set1_pd(u01), vu02 = _mm512_set1_pd(u02), vt0 = _mm512_set1_pd(t0);
    const __m512d vu10 = _mm512_set1_pd(u10), vu11 = _mm512_set1_pd(u11), vu12 = _mm512_set1_pd(u12), vt1 = _mm512_set1_pd(t1);
    const __m512d vu20 = _mm512_set1_pd(u20), vu21 = _mm512_set1_pd(u21), vu22 = _mm512_set1_pd(u22), vt2 = _mm512_set1_pd(t2);
    const __m512 vrc16 = _mm512_set1_ps(rc);
    const __m512 vone16 = _mm512_set1_ps(1.0f);
    for (; i + 16 <= n; i += 16) {
        __m512d dx0 = _mm512_cvtps_pd(_mm256_loadu_ps(x1 + i));
        __m512d dy0 = _mm512_cvtps_pd(_mm256_loadu_ps(y1 + i));
        __m512d dz0 = _mm512_cvtps_pd(_mm256_loadu_ps(z1 + i));
        __m256 xx0 = _mm512_cvtpd_ps(_mm512_add_pd(_mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(vu00, dx0), _mm512_mul_pd(vu01, dy0)), vt0), _mm512_mul_pd(vu02, dz0)));
        __m256 yy0 = _mm512_cvtpd_ps(_mm512_add_pd(_mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(vu10, dx0), _mm512_mul_pd(vu11, dy0)), vt1), _mm512_mul_pd(vu12, dz0)));
        __m256 zz0 = _mm512_cvtpd_ps(_mm512_add_pd(_mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(vu20, dx0), _mm512_mul_pd(vu21, dy0)), vt2), _mm512_mul_pd(vu22, dz0)));

        __m512d dx1 = _mm512_cvtps_pd(_mm256_loadu_ps(x1 + i + 8));
        __m512d dy1 = _mm512_cvtps_pd(_mm256_loadu_ps(y1 + i + 8));
        __m512d dz1 = _mm512_cvtps_pd(_mm256_loadu_ps(z1 + i + 8));
        __m256 xx1 = _mm512_cvtpd_ps(_mm512_add_pd(_mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(vu00, dx1), _mm512_mul_pd(vu01, dy1)), vt0), _mm512_mul_pd(vu02, dz1)));
        __m256 yy1 = _mm512_cvtpd_ps(_mm512_add_pd(_mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(vu10, dx1), _mm512_mul_pd(vu11, dy1)), vt1), _mm512_mul_pd(vu12, dz1)));
        __m256 zz1 = _mm512_cvtpd_ps(_mm512_add_pd(_mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(vu20, dx1), _mm512_mul_pd(vu21, dy1)), vt2), _mm512_mul_pd(vu22, dz1)));

        __m512 xx = _mm512_insertf32x8(_mm512_castps256_ps512(xx0), xx1, 1);
        __m512 yy = _mm512_insertf32x8(_mm512_castps256_ps512(yy0), yy1, 1);
        __m512 zz = _mm512_insertf32x8(_mm512_castps256_ps512(zz0), zz1, 1);
        if (xt) {
            _mm512_storeu_ps(xt + i, xx);
            _mm512_storeu_ps(yt + i, yy);
            _mm512_storeu_ps(zt + i, zz);
        }
        __m512 ex = _mm512_sub_ps(xx, _mm512_loadu_ps(x2 + i));
        __m512 ey = _mm512_sub_ps(yy, _mm512_loadu_ps(y2 + i));
        __m512 ez = _mm512_sub_ps(zz, _mm512_loadu_ps(z2 + i));
        __m512 d2 = _mm512_add_ps(_mm512_add_ps(_mm512_mul_ps(ex, ex), _mm512_mul_ps(ey, ey)), _mm512_mul_ps(ez, ez));
        if (dis2_out) _mm512_storeu_ps(dis2_out + i, d2);
        if (inv_out) _mm512_storeu_ps(inv_out + i, _mm512_div_ps(vone16, _mm512_add_ps(_mm512_mul_ps(d2, vrc16), vone16)));
    }
    const __m256 vrc = _mm256_set1_ps(rc);
    const __m256 vone = _mm256_set1_ps(1.0f);
    for (; i + 8 <= n; i += 8) {
        __m512d dx = _mm512_cvtps_pd(_mm256_loadu_ps(x1 + i));
        __m512d dy = _mm512_cvtps_pd(_mm256_loadu_ps(y1 + i));
        __m512d dz = _mm512_cvtps_pd(_mm256_loadu_ps(z1 + i));
        __m256 xx = _mm512_cvtpd_ps(_mm512_add_pd(_mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(vu00, dx), _mm512_mul_pd(vu01, dy)), vt0), _mm512_mul_pd(vu02, dz)));
        __m256 yy = _mm512_cvtpd_ps(_mm512_add_pd(_mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(vu10, dx), _mm512_mul_pd(vu11, dy)), vt1), _mm512_mul_pd(vu12, dz)));
        __m256 zz = _mm512_cvtpd_ps(_mm512_add_pd(_mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(vu20, dx), _mm512_mul_pd(vu21, dy)), vt2), _mm512_mul_pd(vu22, dz)));
        if (xt) {
            _mm256_storeu_ps(xt + i, xx);
            _mm256_storeu_ps(yt + i, yy);
            _mm256_storeu_ps(zt + i, zz);
        }
        __m256 ex = _mm256_sub_ps(xx, _mm256_loadu_ps(x2 + i));
        __m256 ey = _mm256_sub_ps(yy, _mm256_loadu_ps(y2 + i));
        __m256 ez = _mm256_sub_ps(zz, _mm256_loadu_ps(z2 + i));
        __m256 d2 = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(ex, ex), _mm256_mul_ps(ey, ey)), _mm256_mul_ps(ez, ez));
        if (dis2_out) _mm256_storeu_ps(dis2_out + i, d2);
        if (inv_out) _mm256_storeu_ps(inv_out + i, _mm256_div_ps(vone, _mm256_add_ps(_mm256_mul_ps(d2, vrc), vone)));
    }
#else
    const __m256d vu00 = _mm256_set1_pd(u00), vu01 = _mm256_set1_pd(u01), vu02 = _mm256_set1_pd(u02), vt0 = _mm256_set1_pd(t0);
    const __m256d vu10 = _mm256_set1_pd(u10), vu11 = _mm256_set1_pd(u11), vu12 = _mm256_set1_pd(u12), vt1 = _mm256_set1_pd(t1);
    const __m256d vu20 = _mm256_set1_pd(u20), vu21 = _mm256_set1_pd(u21), vu22 = _mm256_set1_pd(u22), vt2 = _mm256_set1_pd(t2);
    const __m256 vrc8 = _mm256_set1_ps(rc);
    const __m256 vone8 = _mm256_set1_ps(1.0f);
    for (; i + 8 <= n; i += 8) {
        __m256d dx0 = _mm256_cvtps_pd(_mm_loadu_ps(x1 + i));
        __m256d dy0 = _mm256_cvtps_pd(_mm_loadu_ps(y1 + i));
        __m256d dz0 = _mm256_cvtps_pd(_mm_loadu_ps(z1 + i));
        __m128 xx0 = _mm256_cvtpd_ps(_mm256_add_pd(_mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(vu00, dx0), _mm256_mul_pd(vu01, dy0)), vt0), _mm256_mul_pd(vu02, dz0)));
        __m128 yy0 = _mm256_cvtpd_ps(_mm256_add_pd(_mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(vu10, dx0), _mm256_mul_pd(vu11, dy0)), vt1), _mm256_mul_pd(vu12, dz0)));
        __m128 zz0 = _mm256_cvtpd_ps(_mm256_add_pd(_mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(vu20, dx0), _mm256_mul_pd(vu21, dy0)), vt2), _mm256_mul_pd(vu22, dz0)));

        __m256d dx1 = _mm256_cvtps_pd(_mm_loadu_ps(x1 + i + 4));
        __m256d dy1 = _mm256_cvtps_pd(_mm_loadu_ps(y1 + i + 4));
        __m256d dz1 = _mm256_cvtps_pd(_mm_loadu_ps(z1 + i + 4));
        __m128 xx1 = _mm256_cvtpd_ps(_mm256_add_pd(_mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(vu00, dx1), _mm256_mul_pd(vu01, dy1)), vt0), _mm256_mul_pd(vu02, dz1)));
        __m128 yy1 = _mm256_cvtpd_ps(_mm256_add_pd(_mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(vu10, dx1), _mm256_mul_pd(vu11, dy1)), vt1), _mm256_mul_pd(vu12, dz1)));
        __m128 zz1 = _mm256_cvtpd_ps(_mm256_add_pd(_mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(vu20, dx1), _mm256_mul_pd(vu21, dy1)), vt2), _mm256_mul_pd(vu22, dz1)));

        __m256 xx = _mm256_insertf128_ps(_mm256_castps128_ps256(xx0), xx1, 1);
        __m256 yy = _mm256_insertf128_ps(_mm256_castps128_ps256(yy0), yy1, 1);
        __m256 zz = _mm256_insertf128_ps(_mm256_castps128_ps256(zz0), zz1, 1);
        if (xt) {
            _mm256_storeu_ps(xt + i, xx);
            _mm256_storeu_ps(yt + i, yy);
            _mm256_storeu_ps(zt + i, zz);
        }
        __m256 ex = _mm256_sub_ps(xx, _mm256_loadu_ps(x2 + i));
        __m256 ey = _mm256_sub_ps(yy, _mm256_loadu_ps(y2 + i));
        __m256 ez = _mm256_sub_ps(zz, _mm256_loadu_ps(z2 + i));
        __m256 d2 = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(ex, ex), _mm256_mul_ps(ey, ey)), _mm256_mul_ps(ez, ez));
        if (dis2_out) _mm256_storeu_ps(dis2_out + i, d2);
        if (inv_out) _mm256_storeu_ps(inv_out + i, _mm256_div_ps(vone8, _mm256_add_ps(_mm256_mul_ps(d2, vrc8), vone8)));
    }
    const __m128 vrc = _mm_set1_ps(rc);
    const __m128 vone = _mm_set1_ps(1.0f);
    for (; i + 4 <= n; i += 4) {
        __m256d dx = _mm256_cvtps_pd(_mm_loadu_ps(x1 + i));
        __m256d dy = _mm256_cvtps_pd(_mm_loadu_ps(y1 + i));
        __m256d dz = _mm256_cvtps_pd(_mm_loadu_ps(z1 + i));
        __m128 xx = _mm256_cvtpd_ps(_mm256_add_pd(_mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(vu00, dx), _mm256_mul_pd(vu01, dy)), vt0), _mm256_mul_pd(vu02, dz)));
        __m128 yy = _mm256_cvtpd_ps(_mm256_add_pd(_mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(vu10, dx), _mm256_mul_pd(vu11, dy)), vt1), _mm256_mul_pd(vu12, dz)));
        __m128 zz = _mm256_cvtpd_ps(_mm256_add_pd(_mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(vu20, dx), _mm256_mul_pd(vu21, dy)), vt2), _mm256_mul_pd(vu22, dz)));
        if (xt) {
            _mm_storeu_ps(xt + i, xx);
            _mm_storeu_ps(yt + i, yy);
            _mm_storeu_ps(zt + i, zz);
        }
        __m128 ex = _mm_sub_ps(xx, _mm_loadu_ps(x2 + i));
        __m128 ey = _mm_sub_ps(yy, _mm_loadu_ps(y2 + i));
        __m128 ez = _mm_sub_ps(zz, _mm_loadu_ps(z2 + i));
        __m128 d2 = _mm_add_ps(_mm_add_ps(_mm_mul_ps(ex, ex), _mm_mul_ps(ey, ey)), _mm_mul_ps(ez, ez));
        if (dis2_out) _mm_storeu_ps(dis2_out + i, d2);
        if (inv_out) _mm_storeu_ps(inv_out + i, _mm_div_ps(vone, _mm_add_ps(_mm_mul_ps(d2, vrc), vone)));
    }
#endif

    for (; i < n; i++) {
        double x = (double)x1[i], y = (double)y1[i], z = (double)z1[i];
        float xx = (float)(((u00 * x + u01 * y) + t0) + u02 * z);
        float yy = (float)(((u10 * x + u11 * y) + t1) + u12 * z);
        float zz = (float)(((u20 * x + u21 * y) + t2) + u22 * z);
        if (xt) { xt[i] = xx; yt[i] = yy; zt[i] = zz; }
        float ex = xx - x2[i], ey = yy - y2[i], ez = zz - z2[i];
        float d2 = (ex * ex + ey * ey) + ez * ez;
        if (dis2_out) dis2_out[i] = d2;
        if (inv_out) inv_out[i] = 1.0f / (d2 * rc + 1.0f);
    }
}

#endif
