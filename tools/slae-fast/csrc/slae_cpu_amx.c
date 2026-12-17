#include "slae_cpu_kernels.h"

#include <immintrin.h>
#include <math.h>
#include <string.h>

typedef struct __attribute__((aligned(64))) {
    uint8_t palette_id;
    uint8_t start_row;
    uint8_t reserved_0[14];
    uint16_t colsb[16];
    uint8_t rows[16];
} tilecfg_t;

static inline __m512 avx512_expf(__m512 x) {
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
    __m512 pow2n = _mm512_castsi512_ps(emm0);
    return _mm512_mul_ps(y, pow2n);
}

static inline __m512 avx512_silu(__m512 v) {
    __m512 neg_v = _mm512_sub_ps(_mm512_setzero_ps(), v);
    __m512 denom = _mm512_add_ps(_mm512_set1_ps(1.0f), avx512_expf(neg_v));
    return _mm512_div_ps(v, denom);
}

/* L2-cache-blocked AMX-BF16 GEMM + fused AVX-512 SiLU + BF16 conversion.
 * Blocks N in strips of N_BLK=256 (512 KB of B_packed for K=1024) so weights stay
 * resident in Sapphire Rapids' 2 MB private L2 across all M rows. */
void slae_cpu_amx_gemm_bf16(
    int M_pad, int N, int K,
    const uint16_t *A_bf16, int lda,
    const uint16_t *B_packed,
    float *C_f32, int ldc_f32,
    uint16_t *C_bf16, int ldc_bf16,
    int apply_silu
) {
    tilecfg_t cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.palette_id = 1;
    for (int t = 0; t < 8; ++t) {
        cfg.rows[t] = 16;
        cfg.colsb[t] = 64;
    }
    _tile_loadconfig(&cfg);

    const int k_blocks = K / 32;
    const size_t b_panel_stride = (size_t)k_blocks * 512;
    const int a_stride_bytes = lda * (int)sizeof(uint16_t);
    const int N_BLK = 256;

    float tmp00[16 * 16] __attribute__((aligned(64)));
    float tmp01[16 * 16] __attribute__((aligned(64)));
    float tmp10[16 * 16] __attribute__((aligned(64)));
    float tmp11[16 * 16] __attribute__((aligned(64)));

    for (int n_blk = 0; n_blk < N; n_blk += N_BLK) {
        int n_end = (n_blk + N_BLK < N) ? (n_blk + N_BLK) : N;

        for (int m0 = 0; m0 < M_pad; m0 += 32) {
            const uint16_t *a_row0 = A_bf16 + (size_t)m0 * lda;
            const uint16_t *a_row1 = A_bf16 + (size_t)(m0 + 16) * lda;

            for (int n0 = n_blk; n0 < n_end; n0 += 32) {
                int nb = n0 / 16;
                const uint16_t *b0 = B_packed + (size_t)nb * b_panel_stride;
                const uint16_t *b1 = B_packed + (size_t)(nb + 1) * b_panel_stride;

                _tile_zero(0);
                _tile_zero(1);
                _tile_zero(2);
                _tile_zero(3);

                for (int kb = 0; kb < k_blocks; ++kb) {
                    int k0 = kb * 32;
                    _tile_loadd(4, a_row0 + k0, a_stride_bytes);
                    _tile_loadd(6, b0 + (size_t)kb * 512, 64);
                    _tile_dpbf16ps(0, 4, 6);

                    _tile_loadd(5, a_row1 + k0, a_stride_bytes);
                    _tile_dpbf16ps(2, 5, 6);

                    _tile_loadd(7, b1 + (size_t)kb * 512, 64);
                    _tile_dpbf16ps(1, 4, 7);
                    _tile_dpbf16ps(3, 5, 7);
                }

                _tile_stored(0, tmp00, 64);
                _tile_stored(1, tmp01, 64);
                _tile_stored(2, tmp10, 64);
                _tile_stored(3, tmp11, 64);

                for (int r = 0; r < 16; ++r) {
                    __m512 v0 = _mm512_load_ps(tmp00 + r * 16);
                    __m512 v1 = _mm512_load_ps(tmp01 + r * 16);
                    if (apply_silu) {
                        v0 = avx512_silu(v0);
                        v1 = avx512_silu(v1);
                    }
                    if (C_f32) {
                        float *dst = C_f32 + (size_t)(m0 + r) * ldc_f32 + n0;
                        _mm512_storeu_ps(dst, v0);
                        _mm512_storeu_ps(dst + 16, v1);
                    }
                    if (C_bf16) {
                        __m512bh bh = _mm512_cvtne2ps_pbh(v1, v0);
                        _mm512_storeu_si512((__m512i *)(C_bf16 + (size_t)(m0 + r) * ldc_bf16 + n0), (__m512i)bh);
                    }
                }
                for (int r = 0; r < 16; ++r) {
                    __m512 v0 = _mm512_load_ps(tmp10 + r * 16);
                    __m512 v1 = _mm512_load_ps(tmp11 + r * 16);
                    if (apply_silu) {
                        v0 = avx512_silu(v0);
                        v1 = avx512_silu(v1);
                    }
                    if (C_f32) {
                        float *dst = C_f32 + (size_t)(m0 + 16 + r) * ldc_f32 + n0;
                        _mm512_storeu_ps(dst, v0);
                        _mm512_storeu_ps(dst + 16, v1);
                    }
                    if (C_bf16) {
                        __m512bh bh = _mm512_cvtne2ps_pbh(v1, v0);
                        _mm512_storeu_si512((__m512i *)(C_bf16 + (size_t)(m0 + 16 + r) * ldc_bf16 + n0), (__m512i)bh);
                    }
                }
            }
        }
    }

    _tile_release();
}
