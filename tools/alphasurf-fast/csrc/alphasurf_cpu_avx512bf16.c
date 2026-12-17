/* Isolated AVX-512 BF16 GEMM + fast vector f32->bf16 conversion (runtime CPUID gated). */
#include "alphasurf_cpu_kernels.h"

#include <immintrin.h>
#include <string.h>

void alphasurf_cpu_avx512bf16_f32_to_bf16(const float *src, uint16_t *dst, size_t n) {
    size_t i = 0;
    for (; i + 31 < n; i += 32) {
        __m512 lo = _mm512_loadu_ps(src + i);
        __m512 hi = _mm512_loadu_ps(src + i + 16);
        __m512bh packed = _mm512_cvtne2ps_pbh(hi, lo);
        _mm512_storeu_si512((__m512i *)(dst + i), (__m512i)packed);
    }
    for (; i + 15 < n; i += 16) {
        __m512 lo = _mm512_loadu_ps(src + i);
        __m256bh packed = _mm512_cvtneps_pbh(lo);
        _mm256_storeu_si256((__m256i *)(dst + i), (__m256i)packed);
    }
    for (; i < n; i++) {
        uint32_t u;
        memcpy(&u, src + i, sizeof(u));
        if ((u & 0x7f800000u) == 0x7f800000u) {
            dst[i] = (uint16_t)((u >> 16) | ((u & 0x007fffffu) ? 0x0040u : 0u));
        } else {
            uint32_t lsb = (u >> 16) & 1u;
            dst[i] = (uint16_t)((u + 0x7fffu + lsb) >> 16);
        }
    }
}

void alphasurf_cpu_avx512_gemm_bf16_bias(
    int M, int N, int K,
    const uint16_t *A_bf16, int lda,
    const uint16_t *B_packed,
    const float *bias,
    float *C_f32, int ldc_f32
) {
    const int k_blocks = K / 32;
    const size_t b_panel_stride = (size_t)k_blocks * 512;

    for (int m = 0; m < M; ++m) {
        const uint16_t *ar = A_bf16 + (size_t)m * lda;
        float *cr = C_f32 + (size_t)m * ldc_f32;
        for (int n0 = 0; n0 < N; n0 += 16) {
            int nb = n0 / 16;
            const uint16_t *bp = B_packed + (size_t)nb * b_panel_stride;
            __m512 acc = bias ? _mm512_loadu_ps(bias + n0) : _mm512_setzero_ps();
            for (int kb = 0; kb < k_blocks; ++kb) {
                const uint16_t *ak = ar + kb * 32;
                const uint16_t *bk = bp + (size_t)kb * 512;
                for (int kp = 0; kp < 16; ++kp) {
                    uint32_t pair = (uint32_t)ak[2 * kp] | ((uint32_t)ak[2 * kp + 1] << 16);
                    __m512bh av = (__m512bh)_mm512_set1_epi32((int)pair);
                    __m512bh bv = (__m512bh)_mm512_loadu_si512((const __m512i *)(bk + kp * 32));
                    acc = _mm512_dpbf16_ps(acc, av, bv);
                }
            }
            _mm512_storeu_ps(cr + n0, acc);
        }
    }
}
