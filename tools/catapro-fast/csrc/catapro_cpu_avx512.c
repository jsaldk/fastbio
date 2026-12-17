#include "catapro_cpu_kernels.h"

#include <immintrin.h>

/* AVX-512 BF16 VNNI GEMM using the same packed B layout as AMX. */
void catapro_cpu_avx512_gemm_bf16(
    int M, int N, int K,
    const uint16_t *A_bf16, int lda,
    const uint16_t *B_packed,
    float *C_f32, int ldc_f32,
    uint16_t *C_bf16, int ldc_bf16,
    int act_mode
) {
    const int k_blocks = K / 32;
    const size_t b_panel_stride = (size_t)k_blocks * 512;
    const __m512 zero = _mm512_setzero_ps();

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

            if (act_mode == CATAPRO_ACT_RELU) {
                acc0 = _mm512_max_ps(acc0, zero);
                acc1 = _mm512_max_ps(acc1, zero);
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
