#include "catapro_cpu_kernels.h"

#include <immintrin.h>
#include <string.h>

typedef struct __attribute__((aligned(64))) {
    uint8_t palette_id;
    uint8_t start_row;
    uint8_t reserved_0[14];
    uint16_t colsb[16];
    uint8_t rows[16];
} tilecfg_t;

/* L2-cache-blocked AMX-BF16 GEMM + optional fused ReLU + BF16 conversion.
 * Caller may split along M (multiple of 32) and/or N (multiple of 32) across Rayon threads. */
void catapro_cpu_amx_gemm_bf16(
    int M_pad, int N, int K,
    const uint16_t *A_bf16, int lda,
    const uint16_t *B_packed,
    float *C_f32, int ldc_f32,
    uint16_t *C_bf16, int ldc_bf16,
    int act_mode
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
    const int N_BLK = (K >= 4096) ? 64 : 256;
    const __m512 zero = _mm512_setzero_ps();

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
                    __m512 v0 = _mm512_loadu_ps(tmp00 + r * 16);
                    __m512 v1 = _mm512_loadu_ps(tmp01 + r * 16);
                    if (act_mode == CATAPRO_ACT_RELU) {
                        v0 = _mm512_max_ps(v0, zero);
                        v1 = _mm512_max_ps(v1, zero);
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
                    __m512 v0 = _mm512_loadu_ps(tmp10 + r * 16);
                    __m512 v1 = _mm512_loadu_ps(tmp11 + r * 16);
                    if (act_mode == CATAPRO_ACT_RELU) {
                        v0 = _mm512_max_ps(v0, zero);
                        v1 = _mm512_max_ps(v1, zero);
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
