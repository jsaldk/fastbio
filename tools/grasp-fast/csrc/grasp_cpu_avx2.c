#include "grasp_cpu_kernels.h"
#include <immintrin.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

static inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(s);
    s = _mm_add_ps(s, shuf);
    shuf = _mm_movehl_ps(shuf, s);
    s = _mm_add_ss(s, shuf);
    return _mm_cvtss_f32(s);
}

static inline float fast_elu(float z) {
    return z > 0.0f ? z : expf(z) - 1.0f;
}

void grasp_linear_avx2(
    const float* A, const float* B, const float* bias,
    float* C, int M, int N, int K, int apply_elu)
{
    for (int i = 0; i < M; ++i) {
        const float* a_row = A + (size_t)i * K;
        float* c_row = C + (size_t)i * N;
        for (int j = 0; j < N; ++j) {
            const float* b_row = B + (size_t)j * K;
            __m256 acc0 = _mm256_setzero_ps();
            __m256 acc1 = _mm256_setzero_ps();
            int k = 0;
            for (; k + 16 <= K; k += 16) {
                acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a_row + k),     _mm256_loadu_ps(b_row + k),     acc0);
                acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a_row + k + 8), _mm256_loadu_ps(b_row + k + 8), acc1);
            }
            for (; k + 8 <= K; k += 8) {
                acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a_row + k), _mm256_loadu_ps(b_row + k), acc0);
            }
            float acc = hsum256_ps(_mm256_add_ps(acc0, acc1)) + (bias ? bias[j] : 0.0f);
            for (; k < K; ++k) {
                acc += a_row[k] * b_row[k];
            }
            c_row[j] = apply_elu ? fast_elu(acc) : acc;
        }
    }
}

void grasp_gatv2_layer_avx2(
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
    const __m256 v_zero = _mm256_setzero_ps();
    const __m256 v_slope = _mm256_set1_ps(0.2f);

    __m256 att_lo[4], att_hi[4];
    for (int h = 0; h < 4; ++h) {
        att_lo[h] = _mm256_loadu_ps(att + h * 16);
        att_hi[h] = _mm256_loadu_ps(att + h * 16 + 8);
    }

    for (int i = 0; i < n_nodes; ++i) {
        uint32_t start = row_ptr[i];
        uint32_t end = row_ptr[i + 1];
        int deg = (int)(end - start);
        const float* xr_i = x_r + (size_t)i * 64;

        __m256 xr_lo[4], xr_hi[4];
        for (int h = 0; h < 4; ++h) {
            xr_lo[h] = _mm256_loadu_ps(xr_i + h * 16);
            xr_hi[h] = _mm256_loadu_ps(xr_i + h * 16 + 8);
        }

        float max_s[4] = {-1e30f, -1e30f, -1e30f, -1e30f};

        for (int k = 0; k < deg; ++k) {
            uint32_t e = start + (uint32_t)k;
            uint32_t j = src[e];
            const float* xl_j = x_l + (size_t)j * 64;
            const float* ea = edge_attr + (size_t)e * 7;

            for (int h = 0; h < 4; ++h) {
                int h_off = h * 16;
                __m256 z_lo = _mm256_add_ps(xr_lo[h], _mm256_loadu_ps(xl_j + h_off));
                __m256 z_hi = _mm256_add_ps(xr_hi[h], _mm256_loadu_ps(xl_j + h_off + 8));

                for (int d = 0; d < 7; ++d) {
                    if (ea[d] != 0.0f) {
                        __m256 ve = _mm256_set1_ps(ea[d]);
                        z_lo = _mm256_fmadd_ps(ve, _mm256_loadu_ps(lin_edge_w_T + d * 64 + h_off), z_lo);
                        z_hi = _mm256_fmadd_ps(ve, _mm256_loadu_ps(lin_edge_w_T + d * 64 + h_off + 8), z_hi);
                    }
                }

                __m256 m_lo = _mm256_cmp_ps(z_lo, v_zero, _CMP_LT_OQ);
                __m256 m_hi = _mm256_cmp_ps(z_hi, v_zero, _CMP_LT_OQ);
                z_lo = _mm256_blendv_ps(z_lo, _mm256_mul_ps(z_lo, v_slope), m_lo);
                z_hi = _mm256_blendv_ps(z_hi, _mm256_mul_ps(z_hi, v_slope), m_hi);

                __m256 prod = _mm256_fmadd_ps(z_lo, att_lo[h], _mm256_mul_ps(z_hi, att_hi[h]));
                float s = hsum256_ps(prod);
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

        __m256 sum_lo[4], sum_hi[4];
        for (int h = 0; h < 4; ++h) {
            sum_lo[h] = _mm256_setzero_ps();
            sum_hi[h] = _mm256_setzero_ps();
        }

        for (int k = 0; k < deg; ++k) {
            uint32_t j = src[start + (uint32_t)k];
            const float* xl_j = x_l + (size_t)j * 64;
            for (int h = 0; h < 4; ++h) {
                __m256 va = _mm256_set1_ps(scores[k * 4 + h] * inv_denom[h]);
                int h_off = h * 16;
                sum_lo[h] = _mm256_fmadd_ps(va, _mm256_loadu_ps(xl_j + h_off), sum_lo[h]);
                sum_hi[h] = _mm256_fmadd_ps(va, _mm256_loadu_ps(xl_j + h_off + 8), sum_hi[h]);
            }
        }

        __m256 v_inv_deg = _mm256_set1_ps(1.0f / (float)deg);
        float* out_i = out + (size_t)i * 64;
        for (int h = 0; h < 4; ++h) {
            __m256 m_lo = _mm256_mul_ps(sum_lo[h], v_inv_deg);
            __m256 m_hi = _mm256_mul_ps(sum_hi[h], v_inv_deg);
            float* o_h = out_i + h * 16;
            for (int co = 0; co < 16; ++co) {
                const float* w_row = aggr_w + co * 32;
                __m256 p0 = _mm256_mul_ps(_mm256_loadu_ps(w_row),      m_lo);
                p0 = _mm256_fmadd_ps(_mm256_loadu_ps(w_row + 8),  m_hi, p0);
                p0 = _mm256_fmadd_ps(_mm256_loadu_ps(w_row + 16), sum_lo[h], p0);
                p0 = _mm256_fmadd_ps(_mm256_loadu_ps(w_row + 24), sum_hi[h], p0);
                o_h[co] = aggr_b[co] + hsum256_ps(p0);
            }
        }
    }

    free(scores);
}
