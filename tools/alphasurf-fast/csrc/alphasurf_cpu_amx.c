/* Isolated Intel AMX-BF16 tile GEMM translation unit (runtime CPUID gated). */
#include "alphasurf_cpu_kernels.h"

#include <immintrin.h>
#include <string.h>

typedef struct __attribute__((aligned(64))) {
    uint8_t palette_id;
    uint8_t start_row;
    uint8_t reserved_0[14];
    uint16_t colsb[16];
    uint8_t rows[16];
} tilecfg_t;

void alphasurf_cpu_amx_gemm_bf16_bias(
    int M_pad, int N, int K,
    const uint16_t *A_bf16, int lda,
    const uint16_t *B_packed,
    const float *bias,
    float *C_f32, int ldc_f32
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

                if (bias) {
                    __m512 bv0 = _mm512_loadu_ps(bias + n0);
                    __m512 bv1 = _mm512_loadu_ps(bias + n0 + 16);
                    for (int r = 0; r < 16; ++r) {
                        float *dst0 = C_f32 + (size_t)(m0 + r) * ldc_f32 + n0;
                        _mm512_storeu_ps(dst0, _mm512_add_ps(_mm512_load_ps(tmp00 + r * 16), bv0));
                        _mm512_storeu_ps(dst0 + 16, _mm512_add_ps(_mm512_load_ps(tmp01 + r * 16), bv1));

                        float *dst1 = C_f32 + (size_t)(m0 + 16 + r) * ldc_f32 + n0;
                        _mm512_storeu_ps(dst1, _mm512_add_ps(_mm512_load_ps(tmp10 + r * 16), bv0));
                        _mm512_storeu_ps(dst1 + 16, _mm512_add_ps(_mm512_load_ps(tmp11 + r * 16), bv1));
                    }
                } else {
                    for (int r = 0; r < 16; ++r) {
                        float *dst0 = C_f32 + (size_t)(m0 + r) * ldc_f32 + n0;
                        _mm512_storeu_ps(dst0, _mm512_load_ps(tmp00 + r * 16));
                        _mm512_storeu_ps(dst0 + 16, _mm512_load_ps(tmp01 + r * 16));

                        float *dst1 = C_f32 + (size_t)(m0 + 16 + r) * ldc_f32 + n0;
                        _mm512_storeu_ps(dst1, _mm512_load_ps(tmp10 + r * 16));
                        _mm512_storeu_ps(dst1 + 16, _mm512_load_ps(tmp11 + r * 16));
                    }
                }
            }
        }
    }

    _tile_release();
}
