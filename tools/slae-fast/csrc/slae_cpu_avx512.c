#include "slae_cpu_kernels.h"

#include <immintrin.h>

static inline __m512 avx512_expf_v2(__m512 x) {
    const __m512 max_x = _mm512_set1_ps(88.3762626647949f);
    const __m512 min_x = _mm512_set1_ps(-88.3762626647949f);
    x = _mm512_min_ps(_mm512_max_ps(x, min_x), max_x);

    const __m512 log2e = _mm512_set1_ps(1.44269504088896341f);
    const __m512 ln2_hi = _mm512_set1_ps(0.693359375f);
    const __m512 ln2_lo = _mm512_set1_ps(-2.12194440e-4f);

    __m512 fx = _mm512_roundscale_ps(_mm512_mul_ps(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512 r = _mm512_fnmadd_ps(fx, ln2_hi, x);
    r = _mm512_fnmadd_ps(fx, ln2_lo, r);

    __m512 p = _mm512_set1_ps(1.9875691500e-4f);
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.3981999507e-3f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(8.3334519073e-3f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(4.1665795894e-2f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.6666665459e-1f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(5.0000001201e-1f));
    __m512 r2 = _mm512_mul_ps(r, r);
    __m512 y = _mm512_fmadd_ps(p, r2, _mm512_add_ps(r, _mm512_set1_ps(1.0f)));

    __m512i emm0 = _mm512_cvtps_epi32(fx);
    emm0 = _mm512_add_epi32(emm0, _mm512_set1_epi32(127));
    emm0 = _mm512_slli_epi32(emm0, 23);
    return _mm512_mul_ps(y, _mm512_castsi512_ps(emm0));
}

static inline __m512 avx512_silu_v2(__m512 v) {
    __m512 neg_v = _mm512_sub_ps(_mm512_setzero_ps(), v);
    __m512 denom = _mm512_add_ps(_mm512_set1_ps(1.0f), avx512_expf_v2(neg_v));
    return _mm512_div_ps(v, denom);
}

/* AVX-512 BF16 GEMM using the same VNNI-packed B_packed layout as AMX.
 * Processes 4 rows x 32 cols per inner K loop using _mm512_dpbf16_ps. */
void slae_cpu_avx512_gemm_bf16(
    int M, int N, int K,
    const uint16_t *A_bf16, int lda,
    const uint16_t *B_packed,
    float *C_f32, int ldc_f32,
    uint16_t *C_bf16, int ldc_bf16,
    int apply_silu
) {
    const int k_blocks = K / 32;
    const size_t b_panel_stride = (size_t)k_blocks * 512;

    for (int m = 0; m < M; ++m) {
        const uint16_t *a_row = A_bf16 + (size_t)m * lda;
        for (int n0 = 0; n0 < N; n0 += 32) {
            int nb = n0 / 16;
            const uint16_t *b0 = B_packed + (size_t)nb * b_panel_stride;
            const uint16_t *b1 = B_packed + (size_t)(nb + 1) * b_panel_stride;

            __m512 acc0 = _mm512_setzero_ps();
            __m512 acc1 = _mm512_setzero_ps();

            for (int kb = 0; kb < k_blocks; ++kb) {
                const uint32_t *a_pairs = (const uint32_t *)(a_row + kb * 32);
                const uint16_t *bp0 = b0 + (size_t)kb * 512;
                const uint16_t *bp1 = b1 + (size_t)kb * 512;
                for (int kk = 0; kk < 16; ++kk) {
                    __m512bh av = (__m512bh)_mm512_set1_epi32((int)a_pairs[kk]);
                    __m512bh bv0 = (__m512bh)_mm512_loadu_si512((const __m512i *)(bp0 + kk * 32));
                    __m512bh bv1 = (__m512bh)_mm512_loadu_si512((const __m512i *)(bp1 + kk * 32));
                    acc0 = _mm512_dpbf16_ps(acc0, av, bv0);
                    acc1 = _mm512_dpbf16_ps(acc1, av, bv1);
                }
            }

            if (apply_silu) {
                acc0 = avx512_silu_v2(acc0);
                acc1 = avx512_silu_v2(acc1);
            }
            if (C_f32) {
                float *dst = C_f32 + (size_t)m * ldc_f32 + n0;
                _mm512_storeu_ps(dst, acc0);
                _mm512_storeu_ps(dst + 16, acc1);
            }
            if (C_bf16) {
                __m512bh bh = _mm512_cvtne2ps_pbh(acc1, acc0);
                _mm512_storeu_si512((__m512i *)(C_bf16 + (size_t)m * ldc_bf16 + n0), (__m512i)bh);
            }
        }
    }
}

static inline void store_f32_to_bf16_64(const __m512 v[4], uint16_t *dst) {
    __m512bh b0 = _mm512_cvtne2ps_pbh(v[1], v[0]);
    __m512bh b1 = _mm512_cvtne2ps_pbh(v[3], v[2]);
    _mm512_storeu_si512((__m512i *)(dst), (__m512i)b0);
    _mm512_storeu_si512((__m512i *)(dst + 32), (__m512i)b1);
}

void slae_cpu_tp0_sparse_avx512_bf16(
    int n_tile,
    int a0,
    int e0,
    const uint32_t *row_ptr,
    const float *sh,
    const float *w0_all,
    const float *env0,
    uint16_t *tp0_g0_bf16,
    uint16_t *tp0_g1_bf16,
    uint16_t *tp0_g2_bf16,
    uint16_t *buf_bf16
) {
    const __m512 C_INV_SQRT3 = _mm512_set1_ps(0.5773502588f);
    const __m512 C_INV_SQRT5 = _mm512_set1_ps(0.4472135901f);
    const __m512 C_0316 = _mm512_set1_ps(0.3162277639f);
    const __m512 C_0547 = _mm512_set1_ps(0.5477225184f);
    const __m512 C_0632 = _mm512_set1_ps(0.6324555278f);
    const __m512 C_0707 = _mm512_set1_ps(0.7071067691f);
    const __m512 C_0408 = _mm512_set1_ps(0.4082482755f);
    const __m512 C_0816 = _mm512_set1_ps(0.8164965510f);
    const __m512 C_0534 = _mm512_set1_ps(0.5345224738f);
    const __m512 C_0462 = _mm512_set1_ps(0.4629100561f);
    const __m512 C_0267 = _mm512_set1_ps(0.2672612369f);

    for (int local_a = 0; local_a < n_tile; ++local_a) {
        int ga = a0 + local_a;
        uint32_t re0 = row_ptr[ga];
        uint32_t re1 = row_ptr[ga + 1];
        const float *ev = env0 + (size_t)local_a * 576;

        __m512 b[9][4];
        for (int i = 0; i < 9; ++i) {
            for (int c = 0; c < 4; ++c) {
                b[i][c] = _mm512_loadu_ps(ev + i * 64 + c * 16);
            }
        }

        for (uint32_t ge = re0; ge < re1; ++ge) {
            size_t le = (size_t)(ge - (uint32_t)e0);
            const float *se = sh + le * 9;
            const float *we = w0_all + le * 384;

            __m512 wl[3][4];
            for (int l = 0; l < 3; ++l) {
                for (int c = 0; c < 4; ++c) {
                    wl[l][c] = _mm512_loadu_ps(we + l * 64 + c * 16);
                }
            }

            static const int WIDX[9] = {0, 1, 1, 1, 2, 2, 2, 2, 2};
            __m512 a[9][4];
            for (int i = 0; i < 9; ++i) {
                __m512 sv = _mm512_set1_ps(se[i]);
                int l = WIDX[i];
                for (int c = 0; c < 4; ++c) {
                    a[i][c] = _mm512_mul_ps(sv, wl[l][c]);
                }
            }

            __m512 o[4];
            uint16_t *g0 = tp0_g0_bf16 + le * 192;
            uint16_t *sca = buf_bf16 + le * 1216 + 1024;
            uint16_t *g1 = tp0_g1_bf16 + le * 3 * 256;
            uint16_t *g2 = tp0_g2_bf16 + le * 5 * 256;

            /* Group 0 (k=0,1,2) */
            for (int c = 0; c < 4; ++c) o[c] = _mm512_mul_ps(a[0][c], b[0][c]);
            store_f32_to_bf16_64(o, g0 + 0); store_f32_to_bf16_64(o, sca + 0);

            for (int c = 0; c < 4; ++c) {
                __m512 s = _mm512_mul_ps(a[1][c], b[1][c]);
                s = _mm512_fmadd_ps(a[2][c], b[2][c], s);
                s = _mm512_fmadd_ps(a[3][c], b[3][c], s);
                o[c] = _mm512_mul_ps(C_INV_SQRT3, s);
            }
            store_f32_to_bf16_64(o, g0 + 64); store_f32_to_bf16_64(o, sca + 64);

            for (int c = 0; c < 4; ++c) {
                __m512 s = _mm512_mul_ps(a[4][c], b[4][c]);
                s = _mm512_fmadd_ps(a[5][c], b[5][c], s);
                s = _mm512_fmadd_ps(a[6][c], b[6][c], s);
                s = _mm512_fmadd_ps(a[7][c], b[7][c], s);
                s = _mm512_fmadd_ps(a[8][c], b[8][c], s);
                o[c] = _mm512_mul_ps(C_INV_SQRT5, s);
            }
            store_f32_to_bf16_64(o, g0 + 128); store_f32_to_bf16_64(o, sca + 128);

            /* Group 1 (k=3..14) */
            for (int m = 0; m < 3; ++m) {
                for (int c = 0; c < 4; ++c) o[c] = _mm512_mul_ps(a[0][c], b[1 + m][c]);
                store_f32_to_bf16_64(o, g1 + m * 256 + 0);
                for (int c = 0; c < 4; ++c) o[c] = _mm512_mul_ps(a[1 + m][c], b[0][c]);
                store_f32_to_bf16_64(o, g1 + m * 256 + 64);
            }
            /* p=2: k=9,10,11 */
            for (int c = 0; c < 4; ++c) {
                __m512 s = _mm512_mul_ps(C_0547, _mm512_sub_ps(_mm512_add_ps(_mm512_mul_ps(a[2][c], b[5][c]), _mm512_mul_ps(a[3][c], b[4][c])), _mm512_mul_ps(a[1][c], b[8][c])));
                o[c] = _mm512_fnmadd_ps(C_0316, _mm512_mul_ps(a[1][c], b[6][c]), s);
            }
            store_f32_to_bf16_64(o, g1 + 0 * 256 + 128);
            for (int c = 0; c < 4; ++c) {
                __m512 s = _mm512_mul_ps(C_0547, _mm512_add_ps(_mm512_mul_ps(a[1][c], b[5][c]), _mm512_mul_ps(a[3][c], b[7][c])));
                o[c] = _mm512_fmadd_ps(C_0632, _mm512_mul_ps(a[2][c], b[6][c]), s);
            }
            store_f32_to_bf16_64(o, g1 + 1 * 256 + 128);
            for (int c = 0; c < 4; ++c) {
                __m512 s = _mm512_mul_ps(C_0547, _mm512_add_ps(_mm512_add_ps(_mm512_mul_ps(a[1][c], b[4][c]), _mm512_mul_ps(a[2][c], b[7][c])), _mm512_mul_ps(a[3][c], b[8][c])));
                o[c] = _mm512_fnmadd_ps(C_0316, _mm512_mul_ps(a[3][c], b[6][c]), s);
            }
            store_f32_to_bf16_64(o, g1 + 2 * 256 + 128);
            /* p=3: k=12,13,14 */
            for (int c = 0; c < 4; ++c) {
                __m512 s = _mm512_mul_ps(C_0547, _mm512_sub_ps(_mm512_add_ps(_mm512_mul_ps(a[4][c], b[3][c]), _mm512_mul_ps(a[5][c], b[2][c])), _mm512_mul_ps(a[8][c], b[1][c])));
                o[c] = _mm512_fnmadd_ps(C_0316, _mm512_mul_ps(a[6][c], b[1][c]), s);
            }
            store_f32_to_bf16_64(o, g1 + 0 * 256 + 192);
            for (int c = 0; c < 4; ++c) {
                __m512 s = _mm512_mul_ps(C_0547, _mm512_add_ps(_mm512_mul_ps(a[5][c], b[1][c]), _mm512_mul_ps(a[7][c], b[3][c])));
                o[c] = _mm512_fmadd_ps(C_0632, _mm512_mul_ps(a[6][c], b[2][c]), s);
            }
            store_f32_to_bf16_64(o, g1 + 1 * 256 + 192);
            for (int c = 0; c < 4; ++c) {
                __m512 s = _mm512_mul_ps(C_0547, _mm512_add_ps(_mm512_add_ps(_mm512_mul_ps(a[4][c], b[1][c]), _mm512_mul_ps(a[7][c], b[2][c])), _mm512_mul_ps(a[8][c], b[3][c])));
                o[c] = _mm512_fnmadd_ps(C_0316, _mm512_mul_ps(a[6][c], b[3][c]), s);
            }
            store_f32_to_bf16_64(o, g1 + 2 * 256 + 192);

            /* Group 2 (k=15..34) */
            for (int m = 0; m < 5; ++m) {
                for (int c = 0; c < 4; ++c) o[c] = _mm512_mul_ps(a[0][c], b[4 + m][c]);
                store_f32_to_bf16_64(o, g2 + m * 256 + 0);
                for (int c = 0; c < 4; ++c) o[c] = _mm512_mul_ps(a[4 + m][c], b[0][c]);
                store_f32_to_bf16_64(o, g2 + m * 256 + 128);
            }
            /* p=1: k=20..24 */
            for (int c = 0; c < 4; ++c) o[c] = _mm512_mul_ps(C_0707, _mm512_add_ps(_mm512_mul_ps(a[1][c], b[3][c]), _mm512_mul_ps(a[3][c], b[1][c])));
            store_f32_to_bf16_64(o, g2 + 0 * 256 + 64);
            for (int c = 0; c < 4; ++c) o[c] = _mm512_mul_ps(C_0707, _mm512_add_ps(_mm512_mul_ps(a[1][c], b[2][c]), _mm512_mul_ps(a[2][c], b[1][c])));
            store_f32_to_bf16_64(o, g2 + 1 * 256 + 64);
            for (int c = 0; c < 4; ++c) {
                __m512 s = _mm512_mul_ps(C_0816, _mm512_mul_ps(a[2][c], b[2][c]));
                o[c] = _mm512_fnmadd_ps(C_0408, _mm512_add_ps(_mm512_mul_ps(a[1][c], b[1][c]), _mm512_mul_ps(a[3][c], b[3][c])), s);
            }
            store_f32_to_bf16_64(o, g2 + 2 * 256 + 64);
            for (int c = 0; c < 4; ++c) o[c] = _mm512_mul_ps(C_0707, _mm512_add_ps(_mm512_mul_ps(a[2][c], b[3][c]), _mm512_mul_ps(a[3][c], b[2][c])));
            store_f32_to_bf16_64(o, g2 + 3 * 256 + 64);
            for (int c = 0; c < 4; ++c) o[c] = _mm512_mul_ps(C_0707, _mm512_sub_ps(_mm512_mul_ps(a[3][c], b[3][c]), _mm512_mul_ps(a[1][c], b[1][c])));
            store_f32_to_bf16_64(o, g2 + 4 * 256 + 64);
            /* p=3: k=30..34 */
            for (int c = 0; c < 4; ++c) {
                __m512 s = _mm512_mul_ps(C_0462, _mm512_add_ps(_mm512_mul_ps(a[5][c], b[7][c]), _mm512_mul_ps(a[7][c], b[5][c])));
                o[c] = _mm512_fnmadd_ps(C_0534, _mm512_add_ps(_mm512_mul_ps(a[4][c], b[6][c]), _mm512_mul_ps(a[6][c], b[4][c])), s);
            }
            store_f32_to_bf16_64(o, g2 + 0 * 256 + 192);
            for (int c = 0; c < 4; ++c) {
                __m512 t1 = _mm512_sub_ps(_mm512_add_ps(_mm512_mul_ps(a[4][c], b[7][c]), _mm512_mul_ps(a[7][c], b[4][c])), _mm512_add_ps(_mm512_mul_ps(a[5][c], b[8][c]), _mm512_mul_ps(a[8][c], b[5][c])));
                __m512 t2 = _mm512_add_ps(_mm512_mul_ps(a[5][c], b[6][c]), _mm512_mul_ps(a[6][c], b[5][c]));
                o[c] = _mm512_fmadd_ps(C_0267, t2, _mm512_mul_ps(C_0462, t1));
            }
            store_f32_to_bf16_64(o, g2 + 1 * 256 + 192);
            for (int c = 0; c < 4; ++c) {
                __m512 t1 = _mm512_sub_ps(_mm512_mul_ps(a[6][c], b[6][c]), _mm512_add_ps(_mm512_mul_ps(a[4][c], b[4][c]), _mm512_mul_ps(a[8][c], b[8][c])));
                __m512 t2 = _mm512_add_ps(_mm512_mul_ps(a[5][c], b[5][c]), _mm512_mul_ps(a[7][c], b[7][c]));
                o[c] = _mm512_fmadd_ps(C_0267, t2, _mm512_mul_ps(C_0534, t1));
            }
            store_f32_to_bf16_64(o, g2 + 2 * 256 + 192);
            for (int c = 0; c < 4; ++c) {
                __m512 t1 = _mm512_add_ps(_mm512_add_ps(_mm512_mul_ps(a[4][c], b[5][c]), _mm512_mul_ps(a[5][c], b[4][c])), _mm512_add_ps(_mm512_mul_ps(a[7][c], b[8][c]), _mm512_mul_ps(a[8][c], b[7][c])));
                __m512 t2 = _mm512_add_ps(_mm512_mul_ps(a[6][c], b[7][c]), _mm512_mul_ps(a[7][c], b[6][c]));
                o[c] = _mm512_fmadd_ps(C_0267, t2, _mm512_mul_ps(C_0462, t1));
            }
            store_f32_to_bf16_64(o, g2 + 3 * 256 + 192);
            for (int c = 0; c < 4; ++c) {
                __m512 t1 = _mm512_sub_ps(_mm512_mul_ps(a[7][c], b[7][c]), _mm512_mul_ps(a[5][c], b[5][c]));
                __m512 t2 = _mm512_add_ps(_mm512_mul_ps(a[6][c], b[8][c]), _mm512_mul_ps(a[8][c], b[6][c]));
                o[c] = _mm512_fnmadd_ps(C_0534, t2, _mm512_mul_ps(C_0462, t1));
            }
            store_f32_to_bf16_64(o, g2 + 4 * 256 + 192);
        }
    }
}
