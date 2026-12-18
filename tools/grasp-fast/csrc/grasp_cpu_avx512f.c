#include "grasp_cpu_kernels.h"
#include <immintrin.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

static inline float fast_elu(float z) {
    return z > 0.0f ? z : expf(z) - 1.0f;
}

void grasp_linear_avx512f(
    const float* A, const float* B, const float* bias,
    float* C, int M, int N, int K, int apply_elu)
{
    for (int i = 0; i < M; ++i) {
        const float* a_row = A + (size_t)i * K;
        float* c_row = C + (size_t)i * N;
        for (int j = 0; j < N; ++j) {
            const float* b_row = B + (size_t)j * K;
            __m512 acc0 = _mm512_setzero_ps();
            __m512 acc1 = _mm512_setzero_ps();
            int k = 0;
            for (; k + 32 <= K; k += 32) {
                acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a_row + k),      _mm512_loadu_ps(b_row + k),      acc0);
                acc1 = _mm512_fmadd_ps(_mm512_loadu_ps(a_row + k + 16), _mm512_loadu_ps(b_row + k + 16), acc1);
            }
            for (; k + 16 <= K; k += 16) {
                acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a_row + k), _mm512_loadu_ps(b_row + k), acc0);
            }
            float acc = _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1)) + (bias ? bias[j] : 0.0f);
            for (; k < K; ++k) {
                acc += a_row[k] * b_row[k];
            }
            c_row[j] = apply_elu ? fast_elu(acc) : acc;
        }
    }
}

void grasp_gatv2_layer_avx512f(
    int n_nodes,
    const uint32_t* row_ptr,
    const uint32_t* src,
    const float* edge_attr,
    const float* x_l,
    const float* x_r,
    const float* lin_edge_w_T,
    const float* att,
    const float* aggr_w,
    const float* aggr_b,
    float* out)
{
    int max_deg = 256;
    for (int i = 0; i < n_nodes; ++i) {
        int d = (int)(row_ptr[i + 1] - row_ptr[i]);
        if (d > max_deg) max_deg = d;
    }
    float* scores = (float*)malloc((size_t)max_deg * 4 * sizeof(float));
    const __m512 v_zero = _mm512_setzero_ps();
    const __m512 v_slope = _mm512_set1_ps(0.2f);

    __m512 v_att[4];
    for (int h = 0; h < 4; ++h) {
        v_att[h] = _mm512_loadu_ps(att + h * 16);
    }

    for (int i = 0; i < n_nodes; ++i) {
        uint32_t start = row_ptr[i];
        uint32_t end = row_ptr[i + 1];
        int deg = (int)(end - start);
        const float* xr_i = x_r + (size_t)i * 64;

        __m512 v_xr[4];
        for (int h = 0; h < 4; ++h) {
            v_xr[h] = _mm512_loadu_ps(xr_i + h * 16);
        }

        float max_s[4] = {-1e30f, -1e30f, -1e30f, -1e30f};

        for (int k = 0; k < deg; ++k) {
            uint32_t e = start + (uint32_t)k;
            uint32_t j = src[e];
            const float* xl_j = x_l + (size_t)j * 64;
            const float* ea = edge_attr + (size_t)e * 7;

            for (int h = 0; h < 4; ++h) {
                int h_off = h * 16;
                __m512 z = _mm512_add_ps(v_xr[h], _mm512_loadu_ps(xl_j + h_off));
                for (int d = 0; d < 7; ++d) {
                    if (ea[d] != 0.0f) {
                        z = _mm512_fmadd_ps(_mm512_set1_ps(ea[d]), _mm512_loadu_ps(lin_edge_w_T + d * 64 + h_off), z);
                    }
                }
                __mmask16 neg = _mm512_cmp_ps_mask(z, v_zero, _CMP_LT_OQ);
                z = _mm512_mask_mul_ps(z, neg, z, v_slope);
                float s = _mm512_reduce_add_ps(_mm512_mul_ps(z, v_att[h]));
                scores[k * 4 + h] = s;
                if (s > max_s[h]) max_s[h] = s;
            }
        }

        float denom[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int k = 0; k < deg; ++k) {
            for (int h = 0; h < 4; ++h) {
                float ex = expf(scores[k * 4 + h] - max_s[h]);
                scores[k * 4 + h] = ex;
                denom[h] += ex;
            }
        }
        float inv_denom[4];
        for (int h = 0; h < 4; ++h) inv_denom[h] = 1.0f / denom[h];

        __m512 v_sum[4];
        for (int h = 0; h < 4; ++h) v_sum[h] = _mm512_setzero_ps();

        for (int k = 0; k < deg; ++k) {
            uint32_t j = src[start + (uint32_t)k];
            const float* xl_j = x_l + (size_t)j * 64;
            for (int h = 0; h < 4; ++h) {
                __m512 va = _mm512_set1_ps(scores[k * 4 + h] * inv_denom[h]);
                v_sum[h] = _mm512_fmadd_ps(va, _mm512_loadu_ps(xl_j + h * 16), v_sum[h]);
            }
        }

        __m512 v_inv_deg = _mm512_set1_ps(1.0f / (float)deg);
        float* out_i = out + (size_t)i * 64;
        for (int h = 0; h < 4; ++h) {
            __m512 v_mean = _mm512_mul_ps(v_sum[h], v_inv_deg);
            float* o_h = out_i + h * 16;
            for (int co = 0; co < 16; ++co) {
                const float* w_row = aggr_w + co * 32;
                __m512 p = _mm512_mul_ps(_mm512_loadu_ps(w_row), v_mean);
                p = _mm512_fmadd_ps(_mm512_loadu_ps(w_row + 16), v_sum[h], p);
                o_h[co] = aggr_b[co] + _mm512_reduce_add_ps(p);
            }
        }
    }

    free(scores);
}
