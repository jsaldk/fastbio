/* Runtime-dispatched SIMD Needleman-Wunsch DP and rotation-scoring kernels (AVX2 / AVX-512).
 * Uses strictly IEEE-754 float/double arithmetic (no FMA, no reassociation) so
 * AVX-512, AVX2, scalar, and CUDA produce 100% bit-identical alignments. */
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
typedef __m256i vi;
#define VZERO() _mm256_setzero_ps()
#define VSET1(x) _mm256_set1_ps(x)
#define VLOAD(p) _mm256_loadu_ps(p)
#define VILOAD(p) _mm256_loadu_si256((const __m256i *)(p))
#define VADD(a, b) _mm256_add_ps(a, b)
#define VSUB(a, b) _mm256_sub_ps(a, b)
#define VMUL(a, b) _mm256_mul_ps(a, b)
#define VDIV(a, b) _mm256_div_ps(a, b)
#define VMAX(a, b) _mm256_max_ps(a, b)
#define VGE(a, b) _mm256_cmp_ps(a, b, _CMP_GE_OQ)
#define MAND(a, b) _mm256_and_ps(a, b)
#define MZERO() _mm256_setzero_ps()
#define BLEND(m, a, b) _mm256_blendv_ps(a, b, m)
#define MBITS(m) ((unsigned)_mm256_movemask_ps(m))
#define LANE_LAST(v) _mm_cvtss_f32(_mm_permute_ps(_mm256_extractf128_ps(v, 1), 0xff))
#define ADD_MASKED(v, m, delta) _mm256_add_ps((v), _mm256_and_ps((m), (delta)))
#define CMPEQ_SS(a, b) _mm256_castsi256_ps(_mm256_cmpeq_epi32((a), (b)))
#define SELECT_SS_ONE(eq, one) _mm256_and_ps((eq), (one))
#define ADD_SS_HALF(s, eq, half) _mm256_add_ps((s), _mm256_and_ps((eq), (half)))
#define SHIFT_DECL \
    const __m256i shidx = _mm256_setr_epi32(0, 0, 1, 2, 3, 4, 5, 6); \
    const __m256i idx_last = _mm256_set1_epi32(7)
#define VSHIFT_IN_MEM(v, ptr) _mm256_blend_ps(_mm256_permutevar8x32_ps((v), shidx), _mm256_broadcast_ss(ptr), 1)
#define VSHIFT_IN_PREV(v, pv) _mm256_blend_ps(_mm256_permutevar8x32_ps((v), shidx), _mm256_permutevar8x32_ps((pv), idx_last), 1)
#define MSHIFT_IN_MEM(m, ptr) _mm256_blend_ps(_mm256_permutevar8x32_ps((m), shidx), _mm256_castsi256_ps(_mm256_set1_epi32(*(ptr))), 1)
#define MSHIFT_IN_PREV(m, pm) _mm256_blend_ps(_mm256_permutevar8x32_ps((m), shidx), _mm256_permutevar8x32_ps((pm), idx_last), 1)
#define MLANE_LAST_I32(m) (-(int32_t)((MBITS(m) >> 7) & 1u))
#define MFROMBITS(bits) mask_from_bits8(bits)
static inline vm mask_from_bits8(unsigned b)
{
    const __m256i sel = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
    __m256i v = _mm256_and_si256(_mm256_set1_epi32((int)b), sel);
    return _mm256_castsi256_ps(_mm256_cmpeq_epi32(v, sel));
}
#else
#define W 16
#define FN usa_dp_avx512
typedef __m512 vf;
typedef __mmask16 vm;
typedef __m512i vi;
#define VZERO() _mm512_setzero_ps()
#define VSET1(x) _mm512_set1_ps(x)
#define VLOAD(p) _mm512_loadu_ps(p)
#define VILOAD(p) _mm512_loadu_si512((const void *)(p))
#define VADD(a, b) _mm512_add_ps(a, b)
#define VSUB(a, b) _mm512_sub_ps(a, b)
#define VMUL(a, b) _mm512_mul_ps(a, b)
#define VDIV(a, b) _mm512_div_ps(a, b)
#define VMAX(a, b) _mm512_max_ps(a, b)
#define VGE(a, b) _mm512_cmp_ps_mask(a, b, _CMP_GE_OQ)
#define MAND(a, b) ((vm)((a) & (b)))
#define MZERO() ((vm)0)
#define BLEND(m, a, b) _mm512_mask_blend_ps(m, a, b)
#define MBITS(m) ((unsigned)(m))
#define LANE_LAST(v) _mm_cvtss_f32(_mm_permute_ps(_mm512_extractf32x4_ps(v, 3), 0xff))
#define ADD_MASKED(v, m, delta) _mm512_mask_add_ps((v), (m), (v), (delta))
#define CMPEQ_SS(a, b) _mm512_cmpeq_epi32_mask((a), (b))
#define SELECT_SS_ONE(eq, one) _mm512_maskz_mov_ps((eq), (one))
#define ADD_SS_HALF(s, eq, half) _mm512_mask_add_ps((s), (eq), (s), (half))
#define SHIFT_DECL \
    const __m512i shidx = _mm512_setr_epi32(0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14); \
    const __m512i idx_last = _mm512_set1_epi32(15)
#define VSHIFT_IN_MEM(v, ptr) _mm512_mask_blend_ps(1, _mm512_permutexvar_ps(shidx, (v)), _mm512_set1_ps(*(ptr)))
#define VSHIFT_IN_PREV(v, pv) _mm512_mask_blend_ps(1, _mm512_permutexvar_ps(shidx, (v)), _mm512_permutexvar_ps(idx_last, (pv)))
#define MSHIFT_IN_MEM(m, ptr) ((vm)((((unsigned)(m)) << 1) | ((unsigned)(*(ptr)) & 1u)))
#define MSHIFT_IN_PREV(m, pm) ((vm)((((unsigned)(m)) << 1) | ((((unsigned)(pm)) >> 15) & 1u)))
#define MLANE_LAST_I32(m) ((int32_t)((((unsigned)(m)) >> 15) & 1u))
#define MFROMBITS(bits) ((vm)(bits))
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

/* Compute score vector S for strip g at antidiagonal index s (p = n1 + W - s). */
#define COMPUTE_S_MODE1(S, p, g) do { \
    vf dx = VSUB(VLOAD(rx + (p)), X2[g]); \
    vf dy = VSUB(VLOAD(ry + (p)), Y2[g]); \
    vf dz = VSUB(VLOAD(rz + (p)), Z2[g]); \
    vf dd = VADD(VADD(VMUL(dx, dx), VMUL(dy, dy)), VMUL(dz, dz)); \
    (S) = VDIV(one, VADD(VMUL(dd, vrc), one)); \
} while (0)

#define COMPUTE_S_MODE2(S, p, g) do { \
    vm eq = CMPEQ_SS(VILOAD(rsec + (p)), SEC2[g]); \
    (S) = SELECT_SS_ONE(eq, one); \
} while (0)

#define COMPUTE_S_MODE3(S, p, g) do { \
    vf dx = VSUB(VLOAD(rx + (p)), X2[g]); \
    vf dy = VSUB(VLOAD(ry + (p)), Y2[g]); \
    vf dz = VSUB(VLOAD(rz + (p)), Z2[g]); \
    vf dd = VADD(VADD(VMUL(dx, dx), VMUL(dy, dy)), VMUL(dz, dz)); \
    vf sd = VDIV(one, VADD(VMUL(dd, vrc), one)); \
    vm eq = CMPEQ_SS(VILOAD(rsec + (p)), SEC2[g]); \
    (S) = ADD_SS_HALF(sd, eq, vhalf); \
} while (0)

/* Generate specialized DP core for each (MODE, HAS_GAP) combination.
 * Branchless steady-state loop for t in [G*W .. n1] when ng == G. */
#define DEFINE_DP_KERNEL(KNAME, MODE, HAS_GAP) \
static void KNAME(const usa_dp_args *a, \
                  const float *rx, const float *ry, const float *rz, const int32_t *rsec, \
                  float *pv, float *nv, int32_t *pd, int32_t *nd, \
                  uint8_t *dirb, uint8_t *vb) \
{ \
    const int n1 = a->n1, n2 = a->n2; \
    const int nb = (n2 + W - 1) / W; \
    const int L = n1 + W; \
    const vf vgap = VSET1(a->gap); \
    const vf one = VSET1(1.0f); \
    const vf vhalf = VSET1(0.5f); \
    const vf vrc = VSET1(a->rc); \
    SHIFT_DECL; \
    (void)vgap; (void)vhalf; (void)vrc; \
    (void)rx; (void)ry; (void)rz; (void)rsec; (void)pd; (void)nd; \
    \
    for (int b0 = 0; b0 < nb; b0 += G) { \
        const int ng = (nb - b0) < G ? (nb - b0) : G; \
        vf X2[G], Y2[G], Z2[G], P1[G], L1[G]; \
        vi SEC2[G]; \
        vm P1d[G]; \
        uint8_t *db[G], *vbb[G]; \
        for (int g = 0; g < G; g++) { \
            const int b = b0 + g; \
            const int J0 = 1 + b * W; \
            if ((MODE) == 1 || (MODE) == 3) { \
                float tx[W], ty[W], tz[W]; \
                for (int k = 0; k < W; k++) { \
                    int j = J0 + k; \
                    int ok = g < ng && j <= n2; \
                    tx[k] = ok ? a->x2[j] : 0.0f; \
                    ty[k] = ok ? a->y2[j] : 0.0f; \
                    tz[k] = ok ? a->z2[j] : 0.0f; \
                } \
                X2[g] = VLOAD(tx); Y2[g] = VLOAD(ty); Z2[g] = VLOAD(tz); \
            } \
            if ((MODE) == 2 || (MODE) == 3) { \
                int32_t ts[W]; \
                for (int k = 0; k < W; k++) { \
                    int j = J0 + k; \
                    ts[k] = (g < ng && j <= n2) ? a->sec2[j] : -1; \
                } \
                SEC2[g] = VILOAD(ts); \
            } \
            P1[g] = VZERO(); L1[g] = VZERO(); P1d[g] = MZERO(); \
            db[g] = dirb + (size_t)(b < nb ? b : 0) * L * BYTES_PER_STEP; \
            vbb[g] = vb + (size_t)(b < nb ? b : 0) * L * BYTES_PER_STEP; \
        } \
        (void)X2; (void)Y2; (void)Z2; (void)SEC2; (void)P1d; \
        \
        const int T = n1 + W - 1 + (ng - 1) * W; \
        if (ng == G && n1 >= G * W) { \
            const int t_steady_lo = G * W; \
            const int t_steady_hi = n1; \
            /* Prologue: t = 1 .. G*W - 1 */ \
            for (int t = 1; t < t_steady_lo; t++) { \
                vf carry_v = P1[0]; \
                vm carry_d = P1d[0]; \
                (void)carry_d; \
                for (int g = 0; g < G; g++) { \
                    const int s = t - g * W; \
                    vf next_cv = P1[g]; \
                    vm next_cd = P1d[g]; \
                    (void)next_cd; \
                    if (s >= 1) { \
                        vf L2 = L1[g]; \
                        if (g == 0) { \
                            L1[0] = VSHIFT_IN_MEM(P1[0], pv + s); \
                        } else { \
                            L1[g] = VSHIFT_IN_PREV(P1[g], carry_v); \
                        } \
                        vf S; \
                        int p = n1 + W - s; \
                        if ((MODE) == 1) { COMPUTE_S_MODE1(S, p, g); } \
                        else if ((MODE) == 2) { COMPUTE_S_MODE2(S, p, g); } \
                        else { COMPUTE_S_MODE3(S, p, g); } \
                        vf D = VADD(L2, S); \
                        vf H, V; \
                        if (HAS_GAP) { \
                            vm L1d = (g == 0) ? MSHIFT_IN_MEM(P1d[0], pd + s) \
                                              : MSHIFT_IN_PREV(P1d[g], carry_d); \
                            H = ADD_MASKED(P1[g], P1d[g], vgap); \
                            V = ADD_MASKED(L1[g], L1d, vgap); \
                        } else { \
                            H = P1[g]; \
                            V = L1[g]; \
                        } \
                        vf hv = VMAX(H, V); \
                        vm vge = VGE(V, H); \
                        vm path = VGE(D, hv); \
                        vf val = VMAX(D, hv); \
                        if (s < W) { \
                            unsigned act = (1u << s) - 1u; \
                            vm am = MFROMBITS(act); \
                            val = BLEND(am, VZERO(), val); \
                            path = MAND(path, am); \
                        } \
                        put_bits(db[g] + (size_t)s * BYTES_PER_STEP, MBITS(path)); \
                        put_bits(vbb[g] + (size_t)s * BYTES_PER_STEP, MBITS(vge)); \
                        P1[g] = val; \
                        if (HAS_GAP) P1d[g] = path; \
                        if (g == G - 1 && s >= W) { \
                            int il = s - (W - 1); \
                            nv[il] = LANE_LAST(val); \
                            if (HAS_GAP) nd[il] = MLANE_LAST_I32(path); \
                        } \
                    } \
                    carry_v = next_cv; \
                    carry_d = next_cd; \
                } \
            } \
            /* Branchless steady-state: t = G*W .. n1 (all G strips active, W <= s <= n1) */ \
            for (int t = t_steady_lo; t <= t_steady_hi; t++) { \
                /* Strip 0 */ \
                const int s0 = t; \
                vf old_P1_0 = P1[0]; \
                vm old_P1d_0 = P1d[0]; \
                (void)old_P1d_0; \
                { \
                    vf L2 = L1[0]; \
                    L1[0] = VSHIFT_IN_MEM(P1[0], pv + s0); \
                    vf S; \
                    int p = n1 + W - s0; \
                    if ((MODE) == 1) { COMPUTE_S_MODE1(S, p, 0); } \
                    else if ((MODE) == 2) { COMPUTE_S_MODE2(S, p, 0); } \
                    else { COMPUTE_S_MODE3(S, p, 0); } \
                    vf D = VADD(L2, S); \
                    vf H, V; \
                    if (HAS_GAP) { \
                        vm L1d = MSHIFT_IN_MEM(P1d[0], pd + s0); \
                        H = ADD_MASKED(P1[0], P1d[0], vgap); \
                        V = ADD_MASKED(L1[0], L1d, vgap); \
                    } else { \
                        H = P1[0]; \
                        V = L1[0]; \
                    } \
                    vf hv = VMAX(H, V); \
                    vm vge = VGE(V, H); \
                    vm path = VGE(D, hv); \
                    vf val = VMAX(D, hv); \
                    put_bits(db[0] + (size_t)s0 * BYTES_PER_STEP, MBITS(path)); \
                    put_bits(vbb[0] + (size_t)s0 * BYTES_PER_STEP, MBITS(vge)); \
                    P1[0] = val; \
                    if (HAS_GAP) P1d[0] = path; \
                } \
                /* Strip 1 */ \
                { \
                    const int s1 = t - W; \
                    vf L2 = L1[1]; \
                    L1[1] = VSHIFT_IN_PREV(P1[1], old_P1_0); \
                    vf S; \
                    int p = n1 + W - s1; \
                    if ((MODE) == 1) { COMPUTE_S_MODE1(S, p, 1); } \
                    else if ((MODE) == 2) { COMPUTE_S_MODE2(S, p, 1); } \
                    else { COMPUTE_S_MODE3(S, p, 1); } \
                    vf D = VADD(L2, S); \
                    vf H, V; \
                    if (HAS_GAP) { \
                        vm L1d = MSHIFT_IN_PREV(P1d[1], old_P1d_0); \
                        H = ADD_MASKED(P1[1], P1d[1], vgap); \
                        V = ADD_MASKED(L1[1], L1d, vgap); \
                    } else { \
                        H = P1[1]; \
                        V = L1[1]; \
                    } \
                    vf hv = VMAX(H, V); \
                    vm vge = VGE(V, H); \
                    vm path = VGE(D, hv); \
                    vf val = VMAX(D, hv); \
                    put_bits(db[1] + (size_t)s1 * BYTES_PER_STEP, MBITS(path)); \
                    put_bits(vbb[1] + (size_t)s1 * BYTES_PER_STEP, MBITS(vge)); \
                    P1[1] = val; \
                    if (HAS_GAP) P1d[1] = path; \
                    int il = s1 - (W - 1); \
                    nv[il] = LANE_LAST(val); \
                    if (HAS_GAP) nd[il] = MLANE_LAST_I32(path); \
                } \
            } \
            /* Epilogue: t = n1 + 1 .. T */ \
            for (int t = t_steady_hi + 1; t <= T; t++) { \
                vf carry_v = P1[0]; \
                vm carry_d = P1d[0]; \
                (void)carry_d; \
                for (int g = 0; g < G; g++) { \
                    const int s = t - g * W; \
                    vf next_cv = P1[g]; \
                    vm next_cd = P1d[g]; \
                    (void)next_cd; \
                    if (s >= 1 && s < L) { \
                        vf L2 = L1[g]; \
                        if (g == 0) { \
                            L1[0] = VSHIFT_IN_MEM(P1[0], pv + s); \
                        } else { \
                            L1[g] = VSHIFT_IN_PREV(P1[g], carry_v); \
                        } \
                        vf S; \
                        int p = n1 + W - s; \
                        if ((MODE) == 1) { COMPUTE_S_MODE1(S, p, g); } \
                        else if ((MODE) == 2) { COMPUTE_S_MODE2(S, p, g); } \
                        else { COMPUTE_S_MODE3(S, p, g); } \
                        vf D = VADD(L2, S); \
                        vf H, V; \
                        if (HAS_GAP) { \
                            vm L1d = (g == 0) ? MSHIFT_IN_MEM(P1d[0], pd + s) \
                                              : MSHIFT_IN_PREV(P1d[g], carry_d); \
                            H = ADD_MASKED(P1[g], P1d[g], vgap); \
                            V = ADD_MASKED(L1[g], L1d, vgap); \
                        } else { \
                            H = P1[g]; \
                            V = L1[g]; \
                        } \
                        vf hv = VMAX(H, V); \
                        vm vge = VGE(V, H); \
                        vm path = VGE(D, hv); \
                        vf val = VMAX(D, hv); \
                        put_bits(db[g] + (size_t)s * BYTES_PER_STEP, MBITS(path)); \
                        put_bits(vbb[g] + (size_t)s * BYTES_PER_STEP, MBITS(vge)); \
                        P1[g] = val; \
                        if (HAS_GAP) P1d[g] = path; \
                        if (g == G - 1) { \
                            int il = s - (W - 1); \
                            if (il >= 1 && il <= n1) { \
                                nv[il] = LANE_LAST(val); \
                                if (HAS_GAP) nd[il] = MLANE_LAST_I32(path); \
                            } \
                        } \
                    } else if (s >= L) { \
                        P1[g] = VZERO(); \
                        if (HAS_GAP) P1d[g] = MZERO(); \
                    } \
                    carry_v = next_cv; \
                    carry_d = next_cd; \
                } \
            } \
        } else { \
            /* Tail block (ng < G) or short sequence (n1 < G*W) */ \
            for (int t = 1; t <= T; t++) { \
                vf carry_v = P1[0]; \
                vm carry_d = P1d[0]; \
                (void)carry_d; \
                for (int g = 0; g < ng; g++) { \
                    const int s = t - g * W; \
                    vf next_cv = P1[g]; \
                    vm next_cd = P1d[g]; \
                    (void)next_cd; \
                    if (s >= 1 && s < L) { \
                        vf L2 = L1[g]; \
                        if (g == 0) { \
                            L1[0] = VSHIFT_IN_MEM(P1[0], pv + s); \
                        } else { \
                            L1[g] = VSHIFT_IN_PREV(P1[g], carry_v); \
                        } \
                        vf S; \
                        int p = n1 + W - s; \
                        if ((MODE) == 1) { COMPUTE_S_MODE1(S, p, g); } \
                        else if ((MODE) == 2) { COMPUTE_S_MODE2(S, p, g); } \
                        else { COMPUTE_S_MODE3(S, p, g); } \
                        vf D = VADD(L2, S); \
                        vf H, V; \
                        if (HAS_GAP) { \
                            vm L1d = (g == 0) ? MSHIFT_IN_MEM(P1d[0], pd + s) \
                                              : MSHIFT_IN_PREV(P1d[g], carry_d); \
                            H = ADD_MASKED(P1[g], P1d[g], vgap); \
                            V = ADD_MASKED(L1[g], L1d, vgap); \
                        } else { \
                            H = P1[g]; \
                            V = L1[g]; \
                        } \
                        vf hv = VMAX(H, V); \
                        vm vge = VGE(V, H); \
                        vm path = VGE(D, hv); \
                        vf val = VMAX(D, hv); \
                        if (s < W) { \
                            unsigned act = (1u << s) - 1u; \
                            vm am = MFROMBITS(act); \
                            val = BLEND(am, VZERO(), val); \
                            path = MAND(path, am); \
                        } \
                        put_bits(db[g] + (size_t)s * BYTES_PER_STEP, MBITS(path)); \
                        put_bits(vbb[g] + (size_t)s * BYTES_PER_STEP, MBITS(vge)); \
                        P1[g] = val; \
                        if (HAS_GAP) P1d[g] = path; \
                        if (g == ng - 1) { \
                            int il = s - (W - 1); \
                            if (il >= 1 && il <= n1) { \
                                nv[il] = LANE_LAST(val); \
                                if (HAS_GAP) nd[il] = MLANE_LAST_I32(path); \
                            } \
                        } \
                    } else if (s >= L) { \
                        P1[g] = VZERO(); \
                        if (HAS_GAP) P1d[g] = MZERO(); \
                    } \
                    carry_v = next_cv; \
                    carry_d = next_cd; \
                } \
            } \
        } \
        float *tv = pv; pv = nv; nv = tv; \
        if (HAS_GAP) { int32_t *td = pd; pd = nd; nd = td; } \
        for (int i = n1 + 1; i < n1 + 3 * W; i++) { \
            pv[i] = 0.0f; \
            if (HAS_GAP) pd[i] = 0; \
        } \
    } \
}

DEFINE_DP_KERNEL(dp_k_m1_gap, 1, 1)
DEFINE_DP_KERNEL(dp_k_m1_nogap, 1, 0)
DEFINE_DP_KERNEL(dp_k_m2_gap, 2, 1)
DEFINE_DP_KERNEL(dp_k_m3_gap, 3, 1)

void FN(const usa_dp_args *a)
{
    const int n1 = a->n1, n2 = a->n2;
    const int nb = (n2 + W - 1) / W;
    const int L = n1 + W;
    const int stride_s = n1 + 3 * W;

    float *rx = a->scratch;
    float *ry = rx + stride_s;
    float *rz = ry + stride_s;
    int32_t *rsec = (int32_t *)(rz + stride_s);
    float *pv = (float *)(rsec + stride_s);
    float *nv = pv + stride_s;
    int32_t *pd = (int32_t *)(nv + stride_s);
    int32_t *nd = pd + stride_s;
    uint8_t *dirb = a->bits;
    uint8_t *vb = a->bits + (size_t)nb * L * BYTES_PER_STEP;

    if (a->implicit == 1 || a->implicit == 3) {
        for (int p = 0; p < stride_s; p++) {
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
    if (a->implicit == 2 || a->implicit == 3) {
        for (int p = 0; p < stride_s; p++) {
            int i = n1 + W - p;
            rsec[p] = (i >= 1 && i <= n1) ? a->sec1[i] : 0;
        }
    }
    memset(pv, 0, (size_t)stride_s * sizeof(float));
    memset(nv, 0, (size_t)stride_s * sizeof(float));
    if (a->gap != 0.0f) {
        memset(pd, 0, (size_t)stride_s * sizeof(int32_t));
        memset(nd, 0, (size_t)stride_s * sizeof(int32_t));
    }

    if (a->implicit == 1) {
        if (a->gap == 0.0f) {
            dp_k_m1_nogap(a, rx, ry, rz, rsec, pv, nv, pd, nd, dirb, vb);
        } else {
            dp_k_m1_gap(a, rx, ry, rz, rsec, pv, nv, pd, nd, dirb, vb);
        }
    } else if (a->implicit == 2) {
        dp_k_m2_gap(a, rx, ry, rz, rsec, pv, nv, pd, nd, dirb, vb);
    } else {
        dp_k_m3_gap(a, rx, ry, rz, rsec, pv, nv, pd, nd, dirb, vb);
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
static const uint8_t g_c8[256][8] = {
    {0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0}, {1,0,0,0,0,0,0,0}, {0,1,0,0,0,0,0,0},
    {2,0,0,0,0,0,0,0}, {0,2,0,0,0,0,0,0}, {1,2,0,0,0,0,0,0}, {0,1,2,0,0,0,0,0},
    {3,0,0,0,0,0,0,0}, {0,3,0,0,0,0,0,0}, {1,3,0,0,0,0,0,0}, {0,1,3,0,0,0,0,0},
    {2,3,0,0,0,0,0,0}, {0,2,3,0,0,0,0,0}, {1,2,3,0,0,0,0,0}, {0,1,2,3,0,0,0,0},
    {4,0,0,0,0,0,0,0}, {0,4,0,0,0,0,0,0}, {1,4,0,0,0,0,0,0}, {0,1,4,0,0,0,0,0},
    {2,4,0,0,0,0,0,0}, {0,2,4,0,0,0,0,0}, {1,2,4,0,0,0,0,0}, {0,1,2,4,0,0,0,0},
    {3,4,0,0,0,0,0,0}, {0,3,4,0,0,0,0,0}, {1,3,4,0,0,0,0,0}, {0,1,3,4,0,0,0,0},
    {2,3,4,0,0,0,0,0}, {0,2,3,4,0,0,0,0}, {1,2,3,4,0,0,0,0}, {0,1,2,3,4,0,0,0},
    {5,0,0,0,0,0,0,0}, {0,5,0,0,0,0,0,0}, {1,5,0,0,0,0,0,0}, {0,1,5,0,0,0,0,0},
    {2,5,0,0,0,0,0,0}, {0,2,5,0,0,0,0,0}, {1,2,5,0,0,0,0,0}, {0,1,2,5,0,0,0,0},
    {3,5,0,0,0,0,0,0}, {0,3,5,0,0,0,0,0}, {1,3,5,0,0,0,0,0}, {0,1,3,5,0,0,0,0},
    {2,3,5,0,0,0,0,0}, {0,2,3,5,0,0,0,0}, {1,2,3,5,0,0,0,0}, {0,1,2,3,5,0,0,0},
    {4,5,0,0,0,0,0,0}, {0,4,5,0,0,0,0,0}, {1,4,5,0,0,0,0,0}, {0,1,4,5,0,0,0,0},
    {2,4,5,0,0,0,0,0}, {0,2,4,5,0,0,0,0}, {1,2,4,5,0,0,0,0}, {0,1,2,4,5,0,0,0},
    {3,4,5,0,0,0,0,0}, {0,3,4,5,0,0,0,0}, {1,3,4,5,0,0,0,0}, {0,1,3,4,5,0,0,0},
    {2,3,4,5,0,0,0,0}, {0,2,3,4,5,0,0,0}, {1,2,3,4,5,0,0,0}, {0,1,2,3,4,5,0,0},
    {6,0,0,0,0,0,0,0}, {0,6,0,0,0,0,0,0}, {1,6,0,0,0,0,0,0}, {0,1,6,0,0,0,0,0},
    {2,6,0,0,0,0,0,0}, {0,2,6,0,0,0,0,0}, {1,2,6,0,0,0,0,0}, {0,1,2,6,0,0,0,0},
    {3,6,0,0,0,0,0,0}, {0,3,6,0,0,0,0,0}, {1,3,6,0,0,0,0,0}, {0,1,3,6,0,0,0,0},
    {2,3,6,0,0,0,0,0}, {0,2,3,6,0,0,0,0}, {1,2,3,6,0,0,0,0}, {0,1,2,3,6,0,0,0},
    {4,6,0,0,0,0,0,0}, {0,4,6,0,0,0,0,0}, {1,4,6,0,0,0,0,0}, {0,1,4,6,0,0,0,0},
    {2,4,6,0,0,0,0,0}, {0,2,4,6,0,0,0,0}, {1,2,4,6,0,0,0,0}, {0,1,2,4,6,0,0,0},
    {3,4,6,0,0,0,0,0}, {0,3,4,6,0,0,0,0}, {1,3,4,6,0,0,0,0}, {0,1,3,4,6,0,0,0},
    {2,3,4,6,0,0,0,0}, {0,2,3,4,6,0,0,0}, {1,2,3,4,6,0,0,0}, {0,1,2,3,4,6,0,0},
    {5,6,0,0,0,0,0,0}, {0,5,6,0,0,0,0,0}, {1,5,6,0,0,0,0,0}, {0,1,5,6,0,0,0,0},
    {2,5,6,0,0,0,0,0}, {0,2,5,6,0,0,0,0}, {1,2,5,6,0,0,0,0}, {0,1,2,5,6,0,0,0},
    {3,5,6,0,0,0,0,0}, {0,3,5,6,0,0,0,0}, {1,3,5,6,0,0,0,0}, {0,1,3,5,6,0,0,0},
    {2,3,5,6,0,0,0,0}, {0,2,3,5,6,0,0,0}, {1,2,3,5,6,0,0,0}, {0,1,2,3,5,6,0,0},
    {4,5,6,0,0,0,0,0}, {0,4,5,6,0,0,0,0}, {1,4,5,6,0,0,0,0}, {0,1,4,5,6,0,0,0},
    {2,4,5,6,0,0,0,0}, {0,2,4,5,6,0,0,0}, {1,2,4,5,6,0,0,0}, {0,1,2,4,5,6,0,0},
    {3,4,5,6,0,0,0,0}, {0,3,4,5,6,0,0,0}, {1,3,4,5,6,0,0,0}, {0,1,3,4,5,6,0,0},
    {2,3,4,5,6,0,0,0}, {0,2,3,4,5,6,0,0}, {1,2,3,4,5,6,0,0}, {0,1,2,3,4,5,6,0},
    {7,0,0,0,0,0,0,0}, {0,7,0,0,0,0,0,0}, {1,7,0,0,0,0,0,0}, {0,1,7,0,0,0,0,0},
    {2,7,0,0,0,0,0,0}, {0,2,7,0,0,0,0,0}, {1,2,7,0,0,0,0,0}, {0,1,2,7,0,0,0,0},
    {3,7,0,0,0,0,0,0}, {0,3,7,0,0,0,0,0}, {1,3,7,0,0,0,0,0}, {0,1,3,7,0,0,0,0},
    {2,3,7,0,0,0,0,0}, {0,2,3,7,0,0,0,0}, {1,2,3,7,0,0,0,0}, {0,1,2,3,7,0,0,0},
    {4,7,0,0,0,0,0,0}, {0,4,7,0,0,0,0,0}, {1,4,7,0,0,0,0,0}, {0,1,4,7,0,0,0,0},
    {2,4,7,0,0,0,0,0}, {0,2,4,7,0,0,0,0}, {1,2,4,7,0,0,0,0}, {0,1,2,4,7,0,0,0},
    {3,4,7,0,0,0,0,0}, {0,3,4,7,0,0,0,0}, {1,3,4,7,0,0,0,0}, {0,1,3,4,7,0,0,0},
    {2,3,4,7,0,0,0,0}, {0,2,3,4,7,0,0,0}, {1,2,3,4,7,0,0,0}, {0,1,2,3,4,7,0,0},
    {5,7,0,0,0,0,0,0}, {0,5,7,0,0,0,0,0}, {1,5,7,0,0,0,0,0}, {0,1,5,7,0,0,0,0},
    {2,5,7,0,0,0,0,0}, {0,2,5,7,0,0,0,0}, {1,2,5,7,0,0,0,0}, {0,1,2,5,7,0,0,0},
    {3,5,7,0,0,0,0,0}, {0,3,5,7,0,0,0,0}, {1,3,5,7,0,0,0,0}, {0,1,3,5,7,0,0,0},
    {2,3,5,7,0,0,0,0}, {0,2,3,5,7,0,0,0}, {1,2,3,5,7,0,0,0}, {0,1,2,3,5,7,0,0},
    {4,5,7,0,0,0,0,0}, {0,4,5,7,0,0,0,0}, {1,4,5,7,0,0,0,0}, {0,1,4,5,7,0,0,0},
    {2,4,5,7,0,0,0,0}, {0,2,4,5,7,0,0,0}, {1,2,4,5,7,0,0,0}, {0,1,2,4,5,7,0,0},
    {3,4,5,7,0,0,0,0}, {0,3,4,5,7,0,0,0}, {1,3,4,5,7,0,0,0}, {0,1,3,4,5,7,0,0},
    {2,3,4,5,7,0,0,0}, {0,2,3,4,5,7,0,0}, {1,2,3,4,5,7,0,0}, {0,1,2,3,4,5,7,0},
    {6,7,0,0,0,0,0,0}, {0,6,7,0,0,0,0,0}, {1,6,7,0,0,0,0,0}, {0,1,6,7,0,0,0,0},
    {2,6,7,0,0,0,0,0}, {0,2,6,7,0,0,0,0}, {1,2,6,7,0,0,0,0}, {0,1,2,6,7,0,0,0},
    {3,6,7,0,0,0,0,0}, {0,3,6,7,0,0,0,0}, {1,3,6,7,0,0,0,0}, {0,1,3,6,7,0,0,0},
    {2,3,6,7,0,0,0,0}, {0,2,3,6,7,0,0,0}, {1,2,3,6,7,0,0,0}, {0,1,2,3,6,7,0,0},
    {4,6,7,0,0,0,0,0}, {0,4,6,7,0,0,0,0}, {1,4,6,7,0,0,0,0}, {0,1,4,6,7,0,0,0},
    {2,4,6,7,0,0,0,0}, {0,2,4,6,7,0,0,0}, {1,2,4,6,7,0,0,0}, {0,1,2,4,6,7,0,0},
    {3,4,6,7,0,0,0,0}, {0,3,4,6,7,0,0,0}, {1,3,4,6,7,0,0,0}, {0,1,3,4,6,7,0,0},
    {2,3,4,6,7,0,0,0}, {0,2,3,4,6,7,0,0}, {1,2,3,4,6,7,0,0}, {0,1,2,3,4,6,7,0},
    {5,6,7,0,0,0,0,0}, {0,5,6,7,0,0,0,0}, {1,5,6,7,0,0,0,0}, {0,1,5,6,7,0,0,0},
    {2,5,6,7,0,0,0,0}, {0,2,5,6,7,0,0,0}, {1,2,5,6,7,0,0,0}, {0,1,2,5,6,7,0,0},
    {3,5,6,7,0,0,0,0}, {0,3,5,6,7,0,0,0}, {1,3,5,6,7,0,0,0}, {0,1,3,5,6,7,0,0},
    {2,3,5,6,7,0,0,0}, {0,2,3,5,6,7,0,0}, {1,2,3,5,6,7,0,0}, {0,1,2,3,5,6,7,0},
    {4,5,6,7,0,0,0,0}, {0,4,5,6,7,0,0,0}, {1,4,5,6,7,0,0,0}, {0,1,4,5,6,7,0,0},
    {2,4,5,6,7,0,0,0}, {0,2,4,5,6,7,0,0}, {1,2,4,5,6,7,0,0}, {0,1,2,4,5,6,7,0},
    {3,4,5,6,7,0,0,0}, {0,3,4,5,6,7,0,0}, {1,3,4,5,6,7,0,0}, {0,1,3,4,5,6,7,0},
    {2,3,4,5,6,7,0,0}, {0,2,3,4,5,6,7,0}, {1,2,3,4,5,6,7,0}, {0,1,2,3,4,5,6,7},
};

float usa_rot_score_d8_avx2(int n,
                            const float *ax, const float *ay, const float *az,
                            const float *bx, const float *by, const float *bz,
                            const double u[3][3], const double t[3],
                            float rc, float d82)
{
    const __m256d u00 = _mm256_set1_pd(u[0][0]), u01 = _mm256_set1_pd(u[0][1]), u02 = _mm256_set1_pd(u[0][2]), t0 = _mm256_set1_pd(t[0]);
    const __m256d u10 = _mm256_set1_pd(u[1][0]), u11 = _mm256_set1_pd(u[1][1]), u12 = _mm256_set1_pd(u[1][2]), t1 = _mm256_set1_pd(t[1]);
    const __m256d u20 = _mm256_set1_pd(u[2][0]), u21 = _mm256_set1_pd(u[2][1]), u22 = _mm256_set1_pd(u[2][2]), t2 = _mm256_set1_pd(t[2]);
    const __m256 vrc = _mm256_set1_ps(rc);
    const __m256 vone = _mm256_set1_ps(1.0f);
    const __m256 vd82 = _mm256_set1_ps(d82);
    float sc = 0.0f;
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
        __m256 cmp = _mm256_cmp_ps(d2, vd82, _CMP_LE_OQ);
        if (_mm256_movemask_ps(cmp)) {
            __m256 iv = _mm256_and_ps(cmp, _mm256_div_ps(vone, _mm256_add_ps(_mm256_mul_ps(d2, vrc), vone)));
            float tmp[8];
            _mm256_storeu_ps(tmp, iv);
            sc = (((((((sc + tmp[0]) + tmp[1]) + tmp[2]) + tmp[3]) + tmp[4]) + tmp[5]) + tmp[6]) + tmp[7];
        }
    }
    for (; k < n; k++) {
        double x = (double)ax[k], y = (double)ay[k], z = (double)az[k];
        float rx = (float)(((u[0][0] * x + u[0][1] * y) + t[0]) + u[0][2] * z);
        float ry = (float)(((u[1][0] * x + u[1][1] * y) + t[1]) + u[1][2] * z);
        float rz = (float)(((u[2][0] * x + u[2][1] * y) + t[2]) + u[2][2] * z);
        float dx = rx - bx[k], dy = ry - by[k], dz = rz - bz[k];
        float d2 = (dx * dx + dy * dy) + dz * dz;
        if (d2 <= d82) sc = sc + (1.0f / (d2 * rc + 1.0f));
    }
    return sc;
}

float usa_rot_score_tm_avx2(int n,
                            const float *ax, const float *ay, const float *az,
                            const float *bx, const float *by, const float *bz,
                            const double u[3][3], const double t[3],
                            float rc, float d_tmp2, float d82, int use_d8,
                            float *dis2_out, int *ia_out, int *n_cut_out)
{
    const __m256d u00 = _mm256_set1_pd(u[0][0]), u01 = _mm256_set1_pd(u[0][1]), u02 = _mm256_set1_pd(u[0][2]), t0 = _mm256_set1_pd(t[0]);
    const __m256d u10 = _mm256_set1_pd(u[1][0]), u11 = _mm256_set1_pd(u[1][1]), u12 = _mm256_set1_pd(u[1][2]), t1 = _mm256_set1_pd(t[1]);
    const __m256d u20 = _mm256_set1_pd(u[2][0]), u21 = _mm256_set1_pd(u[2][1]), u22 = _mm256_set1_pd(u[2][2]), t2 = _mm256_set1_pd(t[2]);
    const __m256 vrc = _mm256_set1_ps(rc);
    const __m256 vone = _mm256_set1_ps(1.0f);
    const __m256 vdtmp2 = _mm256_set1_ps(d_tmp2);
    float sc = 0.0f;
    int n_cut = 0;
    int k = 0;
    if (use_d8) {
        const __m256 vd82 = _mm256_set1_ps(d82);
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
            _mm256_storeu_ps(dis2_out + k, d2);

            unsigned mcut = (unsigned)_mm256_movemask_ps(_mm256_cmp_ps(d2, vdtmp2, _CMP_LT_OQ));
            if (mcut) {
                __m256i offs = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)g_c8[mcut]));
                __m256i idxs = _mm256_add_epi32(_mm256_set1_epi32(k + 1), offs);
                _mm256_storeu_si256((__m256i *)(ia_out + n_cut + 1), idxs);
                n_cut += __builtin_popcount(mcut);
            }

            __m256 cmp_d8 = _mm256_cmp_ps(d2, vd82, _CMP_LE_OQ);
            if (_mm256_movemask_ps(cmp_d8)) {
                __m256 iv = _mm256_and_ps(cmp_d8, _mm256_div_ps(vone, _mm256_add_ps(_mm256_mul_ps(d2, vrc), vone)));
                float tmp[8];
                _mm256_storeu_ps(tmp, iv);
                sc = (((((((sc + tmp[0]) + tmp[1]) + tmp[2]) + tmp[3]) + tmp[4]) + tmp[5]) + tmp[6]) + tmp[7];
            }
        }
    } else {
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
            _mm256_storeu_ps(dis2_out + k, d2);

            unsigned mcut = (unsigned)_mm256_movemask_ps(_mm256_cmp_ps(d2, vdtmp2, _CMP_LT_OQ));
            if (mcut) {
                __m256i offs = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)g_c8[mcut]));
                __m256i idxs = _mm256_add_epi32(_mm256_set1_epi32(k + 1), offs);
                _mm256_storeu_si256((__m256i *)(ia_out + n_cut + 1), idxs);
                n_cut += __builtin_popcount(mcut);
            }

            __m256 iv = _mm256_div_ps(vone, _mm256_add_ps(_mm256_mul_ps(d2, vrc), vone));
            float tmp[8];
            _mm256_storeu_ps(tmp, iv);
            sc = (((((((sc + tmp[0]) + tmp[1]) + tmp[2]) + tmp[3]) + tmp[4]) + tmp[5]) + tmp[6]) + tmp[7];
        }
    }
    for (; k < n; k++) {
        double x = (double)ax[k], y = (double)ay[k], z = (double)az[k];
        float rx = (float)(((u[0][0] * x + u[0][1] * y) + t[0]) + u[0][2] * z);
        float ry = (float)(((u[1][0] * x + u[1][1] * y) + t[1]) + u[1][2] * z);
        float rz = (float)(((u[2][0] * x + u[2][1] * y) + t[2]) + u[2][2] * z);
        float dx = rx - bx[k], dy = ry - by[k], dz = rz - bz[k];
        float d2 = (dx * dx + dy * dy) + dz * dz;
        dis2_out[k] = d2;
        if (d2 < d_tmp2) ia_out[++n_cut] = k + 1;
        if (!use_d8 || d2 <= d82) sc = sc + (1.0f / (d2 * rc + 1.0f));
    }
    *n_cut_out = n_cut;
    return sc;
}

void usa_u3b_sums_packed_avx2(const double *xy_packed, const int *idx, int start, int n, double out15[15])
{
    __m256d vs1 = _mm256_setzero_pd();
    __m256d vs2 = _mm256_setzero_pd();
    __m256d vsx = _mm256_setzero_pd();
    __m256d vsy = _mm256_setzero_pd();
    __m256d vsz = _mm256_setzero_pd();
    if (!idx) {
        const double *p = xy_packed + (size_t)start * 8;
        for (int m = 0; m < n; m++, p += 8) {
            __m256d c1 = _mm256_loadu_pd(p);
            __m256d c2 = _mm256_loadu_pd(p + 4);
            vs1 = _mm256_add_pd(vs1, c1);
            vs2 = _mm256_add_pd(vs2, c2);
            vsx = _mm256_add_pd(vsx, _mm256_mul_pd(_mm256_broadcast_sd(p + 0), c2));
            vsy = _mm256_add_pd(vsy, _mm256_mul_pd(_mm256_broadcast_sd(p + 1), c2));
            vsz = _mm256_add_pd(vsz, _mm256_mul_pd(_mm256_broadcast_sd(p + 2), c2));
        }
    } else {
        for (int m = 0; m < n; m++) {
            const double *p = xy_packed + (size_t)idx[m] * 8;
            __m256d c1 = _mm256_loadu_pd(p);
            __m256d c2 = _mm256_loadu_pd(p + 4);
            vs1 = _mm256_add_pd(vs1, c1);
            vs2 = _mm256_add_pd(vs2, c2);
            vsx = _mm256_add_pd(vsx, _mm256_mul_pd(_mm256_broadcast_sd(p + 0), c2));
            vsy = _mm256_add_pd(vsy, _mm256_mul_pd(_mm256_broadcast_sd(p + 1), c2));
            vsz = _mm256_add_pd(vsz, _mm256_mul_pd(_mm256_broadcast_sd(p + 2), c2));
        }
    }
    double t[4];
    _mm256_storeu_pd(t, vs1); out15[0] = t[0]; out15[1] = t[1]; out15[2] = t[2];
    _mm256_storeu_pd(t, vs2); out15[3] = t[0]; out15[4] = t[1]; out15[5] = t[2];
    _mm256_storeu_pd(t, vsx); out15[6] = t[0]; out15[7] = t[1]; out15[8] = t[2];
    _mm256_storeu_pd(t, vsy); out15[9] = t[0]; out15[10] = t[1]; out15[11] = t[2];
    _mm256_storeu_pd(t, vsz); out15[12] = t[0]; out15[13] = t[1]; out15[14] = t[2];
}

void usa_u3b_sums_ab_avx2(const double *a_dbl, const double *b_dbl, int n, double out15[15])
{
    __m256d vs1 = _mm256_setzero_pd();
    __m256d vs2 = _mm256_setzero_pd();
    __m256d vsx = _mm256_setzero_pd();
    __m256d vsy = _mm256_setzero_pd();
    __m256d vsz = _mm256_setzero_pd();
    const double *pa = a_dbl;
    const double *pb = b_dbl;
    for (int m = 0; m < n; m++, pa += 4, pb += 4) {
        __m256d c1 = _mm256_loadu_pd(pa);
        __m256d c2 = _mm256_loadu_pd(pb);
        vs1 = _mm256_add_pd(vs1, c1);
        vs2 = _mm256_add_pd(vs2, c2);
        vsx = _mm256_add_pd(vsx, _mm256_mul_pd(_mm256_broadcast_sd(pa + 0), c2));
        vsy = _mm256_add_pd(vsy, _mm256_mul_pd(_mm256_broadcast_sd(pa + 1), c2));
        vsz = _mm256_add_pd(vsz, _mm256_mul_pd(_mm256_broadcast_sd(pa + 2), c2));
    }
    double t[4];
    _mm256_storeu_pd(t, vs1); out15[0] = t[0]; out15[1] = t[1]; out15[2] = t[2];
    _mm256_storeu_pd(t, vs2); out15[3] = t[0]; out15[4] = t[1]; out15[5] = t[2];
    _mm256_storeu_pd(t, vsx); out15[6] = t[0]; out15[7] = t[1]; out15[8] = t[2];
    _mm256_storeu_pd(t, vsy); out15[9] = t[0]; out15[10] = t[1]; out15[11] = t[2];
    _mm256_storeu_pd(t, vsz); out15[12] = t[0]; out15[13] = t[1]; out15[14] = t[2];
}
#else
float usa_rot_score_d8_avx512(int n,
                              const float *ax, const float *ay, const float *az,
                              const float *bx, const float *by, const float *bz,
                              const double u[3][3], const double t[3],
                              float rc, float d82)
{
    const __m512d u00 = _mm512_set1_pd(u[0][0]), u01 = _mm512_set1_pd(u[0][1]), u02 = _mm512_set1_pd(u[0][2]), t0 = _mm512_set1_pd(t[0]);
    const __m512d u10 = _mm512_set1_pd(u[1][0]), u11 = _mm512_set1_pd(u[1][1]), u12 = _mm512_set1_pd(u[1][2]), t1 = _mm512_set1_pd(t[1]);
    const __m512d u20 = _mm512_set1_pd(u[2][0]), u21 = _mm512_set1_pd(u[2][1]), u22 = _mm512_set1_pd(u[2][2]), t2 = _mm512_set1_pd(t[2]);
    const __m512 vrc = _mm512_set1_ps(rc);
    const __m512 vone = _mm512_set1_ps(1.0f);
    const __m512 vd82 = _mm512_set1_ps(d82);
    float sc = 0.0f;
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
        __mmask16 m = _mm512_cmp_ps_mask(d2, vd82, _CMP_LE_OQ);
        if (m) {
            __m512 iv = _mm512_maskz_div_ps(m, vone, _mm512_add_ps(_mm512_mul_ps(d2, vrc), vone));
            float tmp[16];
            _mm512_storeu_ps(tmp, iv);
            for (int lane = 0; lane < 16; lane++) sc = sc + tmp[lane];
        }
    }
    for (; k < n; k++) {
        double x = (double)ax[k], y = (double)ay[k], z = (double)az[k];
        float rx = (float)(((u[0][0] * x + u[0][1] * y) + t[0]) + u[0][2] * z);
        float ry = (float)(((u[1][0] * x + u[1][1] * y) + t[1]) + u[1][2] * z);
        float rz = (float)(((u[2][0] * x + u[2][1] * y) + t[2]) + u[2][2] * z);
        float dx = rx - bx[k], dy = ry - by[k], dz = rz - bz[k];
        float d2 = (dx * dx + dy * dy) + dz * dz;
        if (d2 <= d82) sc = sc + (1.0f / (d2 * rc + 1.0f));
    }
    return sc;
}

float usa_rot_score_tm_avx512(int n,
                              const float *ax, const float *ay, const float *az,
                              const float *bx, const float *by, const float *bz,
                              const double u[3][3], const double t[3],
                              float rc, float d_tmp2, float d82, int use_d8,
                              float *dis2_out, int *ia_out, int *n_cut_out)
{
    const __m512d u00 = _mm512_set1_pd(u[0][0]), u01 = _mm512_set1_pd(u[0][1]), u02 = _mm512_set1_pd(u[0][2]), t0 = _mm512_set1_pd(t[0]);
    const __m512d u10 = _mm512_set1_pd(u[1][0]), u11 = _mm512_set1_pd(u[1][1]), u12 = _mm512_set1_pd(u[1][2]), t1 = _mm512_set1_pd(t[1]);
    const __m512d u20 = _mm512_set1_pd(u[2][0]), u21 = _mm512_set1_pd(u[2][1]), u22 = _mm512_set1_pd(u[2][2]), t2 = _mm512_set1_pd(t[2]);
    const __m512 vrc = _mm512_set1_ps(rc);
    const __m512 vone = _mm512_set1_ps(1.0f);
    const __m512 vdtmp2 = _mm512_set1_ps(d_tmp2);
    const __m512i vseq = _mm512_setr_epi32(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16);
    float sc = 0.0f;
    int n_cut = 0;
    int k = 0;
    if (use_d8) {
        const __m512 vd82 = _mm512_set1_ps(d82);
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
            _mm512_storeu_ps(dis2_out + k, d2);

            __mmask16 mcut = _mm512_cmp_ps_mask(d2, vdtmp2, _CMP_LT_OQ);
            if (mcut) {
                __m512i idxs = _mm512_add_epi32(_mm512_set1_epi32(k), vseq);
                _mm512_mask_compressstoreu_epi32(ia_out + n_cut + 1, mcut, idxs);
                n_cut += __builtin_popcount((unsigned)mcut);
            }

            __mmask16 md8 = _mm512_cmp_ps_mask(d2, vd82, _CMP_LE_OQ);
            if (md8) {
                __m512 iv = _mm512_maskz_div_ps(md8, vone, _mm512_add_ps(_mm512_mul_ps(d2, vrc), vone));
                float tmp[16];
                _mm512_storeu_ps(tmp, iv);
                for (int lane = 0; lane < 16; lane++) sc = sc + tmp[lane];
            }
        }
    } else {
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
            _mm512_storeu_ps(dis2_out + k, d2);

            __mmask16 mcut = _mm512_cmp_ps_mask(d2, vdtmp2, _CMP_LT_OQ);
            if (mcut) {
                __m512i idxs = _mm512_add_epi32(_mm512_set1_epi32(k), vseq);
                _mm512_mask_compressstoreu_epi32(ia_out + n_cut + 1, mcut, idxs);
                n_cut += __builtin_popcount((unsigned)mcut);
            }

            __m512 iv = _mm512_div_ps(vone, _mm512_add_ps(_mm512_mul_ps(d2, vrc), vone));
            float tmp[16];
            _mm512_storeu_ps(tmp, iv);
            for (int lane = 0; lane < 16; lane++) sc = sc + tmp[lane];
        }
    }
    for (; k < n; k++) {
        double x = (double)ax[k], y = (double)ay[k], z = (double)az[k];
        float rx = (float)(((u[0][0] * x + u[0][1] * y) + t[0]) + u[0][2] * z);
        float ry = (float)(((u[1][0] * x + u[1][1] * y) + t[1]) + u[1][2] * z);
        float rz = (float)(((u[2][0] * x + u[2][1] * y) + t[2]) + u[2][2] * z);
        float dx = rx - bx[k], dy = ry - by[k], dz = rz - bz[k];
        float d2 = (dx * dx + dy * dy) + dz * dz;
        dis2_out[k] = d2;
        if (d2 < d_tmp2) ia_out[++n_cut] = k + 1;
        if (!use_d8 || d2 <= d82) sc = sc + (1.0f / (d2 * rc + 1.0f));
    }
    *n_cut_out = n_cut;
    return sc;
}
#endif

#endif
