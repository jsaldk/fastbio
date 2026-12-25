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

void grasp_linear_bt_avx2(
    const float* A, const float* B_T, const float* bias,
    float* C, int i_start, int i_end, int N, int K, int mode)
{
    int accum = (mode >= 2);
    int apply_elu = (mode == 1 || mode == 3);
    int i = i_start;
    // 4-row x 16-col register-blocked outer-product microkernel (zero horizontal reductions)
    for (; i + 4 <= i_end; i += 4) {
        const float* a0 = A + (size_t)(i + 0) * K;
        const float* a1 = A + (size_t)(i + 1) * K;
        const float* a2 = A + (size_t)(i + 2) * K;
        const float* a3 = A + (size_t)(i + 3) * K;
        float* c0 = C + (size_t)(i + 0) * N;
        float* c1 = C + (size_t)(i + 1) * N;
        float* c2 = C + (size_t)(i + 2) * N;
        float* c3 = C + (size_t)(i + 3) * N;

        int j = 0;
        for (; j + 16 <= N; j += 16) {
            __m256 b0 = bias ? _mm256_loadu_ps(bias + j)     : _mm256_setzero_ps();
            __m256 b1 = bias ? _mm256_loadu_ps(bias + j + 8) : _mm256_setzero_ps();
            __m256 r00 = accum ? _mm256_add_ps(_mm256_loadu_ps(c0 + j), b0)     : b0;
            __m256 r01 = accum ? _mm256_add_ps(_mm256_loadu_ps(c0 + j + 8), b1) : b1;
            __m256 r10 = accum ? _mm256_add_ps(_mm256_loadu_ps(c1 + j), b0)     : b0;
            __m256 r11 = accum ? _mm256_add_ps(_mm256_loadu_ps(c1 + j + 8), b1) : b1;
            __m256 r20 = accum ? _mm256_add_ps(_mm256_loadu_ps(c2 + j), b0)     : b0;
            __m256 r21 = accum ? _mm256_add_ps(_mm256_loadu_ps(c2 + j + 8), b1) : b1;
            __m256 r30 = accum ? _mm256_add_ps(_mm256_loadu_ps(c3 + j), b0)     : b0;
            __m256 r31 = accum ? _mm256_add_ps(_mm256_loadu_ps(c3 + j + 8), b1) : b1;

            const float* bp = B_T + j;
            for (int k = 0; k < K; ++k) {
                __m256 w0 = _mm256_loadu_ps(bp);
                __m256 w1 = _mm256_loadu_ps(bp + 8);
                __m256 av0 = _mm256_set1_ps(a0[k]);
                __m256 av1 = _mm256_set1_ps(a1[k]);
                __m256 av2 = _mm256_set1_ps(a2[k]);
                __m256 av3 = _mm256_set1_ps(a3[k]);
                r00 = _mm256_fmadd_ps(av0, w0, r00);
                r01 = _mm256_fmadd_ps(av0, w1, r01);
                r10 = _mm256_fmadd_ps(av1, w0, r10);
                r11 = _mm256_fmadd_ps(av1, w1, r11);
                r20 = _mm256_fmadd_ps(av2, w0, r20);
                r21 = _mm256_fmadd_ps(av2, w1, r21);
                r30 = _mm256_fmadd_ps(av3, w0, r30);
                r31 = _mm256_fmadd_ps(av3, w1, r31);
                bp += N;
            }
            _mm256_storeu_ps(c0 + j,     r00); _mm256_storeu_ps(c0 + j + 8, r01);
            _mm256_storeu_ps(c1 + j,     r10); _mm256_storeu_ps(c1 + j + 8, r11);
            _mm256_storeu_ps(c2 + j,     r20); _mm256_storeu_ps(c2 + j + 8, r21);
            _mm256_storeu_ps(c3 + j,     r30); _mm256_storeu_ps(c3 + j + 8, r31);
        }
        // Tail columns (e.g. final N=2)
        for (; j < N; ++j) {
            float bv = bias ? bias[j] : 0.0f;
            float s0 = accum ? c0[j] + bv : bv;
            float s1 = accum ? c1[j] + bv : bv;
            float s2 = accum ? c2[j] + bv : bv;
            float s3 = accum ? c3[j] + bv : bv;
            const float* bp = B_T + j;
            for (int k = 0; k < K; ++k) {
                float w = *bp;
                s0 += a0[k] * w;
                s1 += a1[k] * w;
                s2 += a2[k] * w;
                s3 += a3[k] * w;
                bp += N;
            }
            c0[j] = s0; c1[j] = s1; c2[j] = s2; c3[j] = s3;
        }
        if (apply_elu) {
            for (int jj = 0; jj < N; ++jj) {
                if (c0[jj] <= 0.0f) c0[jj] = expf(c0[jj]) - 1.0f;
                if (c1[jj] <= 0.0f) c1[jj] = expf(c1[jj]) - 1.0f;
                if (c2[jj] <= 0.0f) c2[jj] = expf(c2[jj]) - 1.0f;
                if (c3[jj] <= 0.0f) c3[jj] = expf(c3[jj]) - 1.0f;
            }
        }
    }
    // Tail rows (0..3)
    for (; i < i_end; ++i) {
        const float* a0 = A + (size_t)i * K;
        float* c0 = C + (size_t)i * N;
        int j = 0;
        for (; j + 16 <= N; j += 16) {
            __m256 b0 = bias ? _mm256_loadu_ps(bias + j)     : _mm256_setzero_ps();
            __m256 b1 = bias ? _mm256_loadu_ps(bias + j + 8) : _mm256_setzero_ps();
            __m256 r00 = accum ? _mm256_add_ps(_mm256_loadu_ps(c0 + j), b0)     : b0;
            __m256 r01 = accum ? _mm256_add_ps(_mm256_loadu_ps(c0 + j + 8), b1) : b1;
            const float* bp = B_T + j;
            for (int k = 0; k < K; ++k) {
                __m256 av0 = _mm256_set1_ps(a0[k]);
                r00 = _mm256_fmadd_ps(av0, _mm256_loadu_ps(bp),     r00);
                r01 = _mm256_fmadd_ps(av0, _mm256_loadu_ps(bp + 8), r01);
                bp += N;
            }
            _mm256_storeu_ps(c0 + j,     r00);
            _mm256_storeu_ps(c0 + j + 8, r01);
        }
        for (; j < N; ++j) {
            float bv = bias ? bias[j] : 0.0f;
            float s0 = accum ? c0[j] + bv : bv;
            const float* bp = B_T + j;
            for (int k = 0; k < K; ++k) {
                s0 += a0[k] * (*bp);
                bp += N;
            }
            c0[j] = s0;
        }
        if (apply_elu) {
            for (int jj = 0; jj < N; ++jj) {
                if (c0[jj] <= 0.0f) c0[jj] = expf(c0[jj]) - 1.0f;
            }
        }
    }
}

void grasp_instance_norm_avx2(
    const float* in, const float* residual,
    const float* weight, const float* bias,
    float* out, int M, int C, int apply_elu)
{
    if (M <= 0) return;
    double mean_buf[128];
    double var_buf[128];
    double* mean = (C <= 128) ? mean_buf : (double*)malloc((size_t)C * sizeof(double));
    double* var  = (C <= 128) ? var_buf  : (double*)malloc((size_t)C * sizeof(double));
    memset(mean, 0, (size_t)C * sizeof(double));
    memset(var,  0, (size_t)C * sizeof(double));

    for (int i = 0; i < M; ++i) {
        const float* row = in + (size_t)i * C;
        int c = 0;
        for (; c + 4 <= C; c += 4) {
            __m256d vd = _mm256_cvtps_pd(_mm_loadu_ps(row + c));
            _mm256_storeu_pd(mean + c, _mm256_add_pd(_mm256_loadu_pd(mean + c), vd));
        }
        for (; c < C; ++c) mean[c] += (double)row[c];
    }
    double inv_m = 1.0 / (double)M;
    for (int c = 0; c < C; ++c) mean[c] *= inv_m;

    for (int i = 0; i < M; ++i) {
        const float* row = in + (size_t)i * C;
        int c = 0;
        for (; c + 4 <= C; c += 4) {
            __m256d vd = _mm256_sub_pd(_mm256_cvtps_pd(_mm_loadu_ps(row + c)), _mm256_loadu_pd(mean + c));
            _mm256_storeu_pd(var + c, _mm256_fmadd_pd(vd, vd, _mm256_loadu_pd(var + c)));
        }
        for (; c < C; ++c) {
            double d = (double)row[c] - mean[c];
            var[c] += d * d;
        }
    }

    float scale_buf[128];
    float shift_buf[128];
    float* scale = (C <= 128) ? scale_buf : (float*)malloc((size_t)C * sizeof(float));
    float* shift = (C <= 128) ? shift_buf : (float*)malloc((size_t)C * sizeof(float));
    for (int c = 0; c < C; ++c) {
        double v = var[c] * inv_m;
        double inv_std = 1.0 / sqrt(v + 1e-5);
        scale[c] = (float)(inv_std * (double)weight[c]);
        shift[c] = (float)((double)bias[c] - mean[c] * inv_std * (double)weight[c]);
    }

    for (int i = 0; i < M; ++i) {
        const float* row = in + (size_t)i * C;
        float* o_row = out + (size_t)i * C;
        int c = 0;
        if (residual) {
            const float* r_row = residual + (size_t)i * C;
            for (; c + 8 <= C; c += 8) {
                __m256 y = _mm256_fmadd_ps(_mm256_loadu_ps(row + c), _mm256_loadu_ps(scale + c), _mm256_loadu_ps(shift + c));
                y = _mm256_add_ps(y, _mm256_loadu_ps(r_row + c));
                _mm256_storeu_ps(o_row + c, y);
            }
            for (; c < C; ++c) o_row[c] = row[c] * scale[c] + shift[c] + r_row[c];
        } else {
            for (; c + 8 <= C; c += 8) {
                __m256 y = _mm256_fmadd_ps(_mm256_loadu_ps(row + c), _mm256_loadu_ps(scale + c), _mm256_loadu_ps(shift + c));
                _mm256_storeu_ps(o_row + c, y);
            }
            for (; c < C; ++c) o_row[c] = row[c] * scale[c] + shift[c];
        }
        if (apply_elu) {
            for (int k = 0; k < C; ++k) {
                if (o_row[k] <= 0.0f) o_row[k] = expf(o_row[k]) - 1.0f;
            }
        }
    }

    if (C > 128) {
        free(mean);
        free(var);
        free(scale);
        free(shift);
    }
}

void grasp_gatv2_layer_range_avx2(
    int i_start,
    int i_end,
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
    float scores_stack[256 * 4];
    float* scores_heap = NULL;
    int heap_cap = 0;
    const __m256 v_zero = _mm256_setzero_ps();
    const __m256 v_slope = _mm256_set1_ps(0.2f);

    __m256 att_lo[4], att_hi[4];
    for (int h = 0; h < 4; ++h) {
        att_lo[h] = _mm256_loadu_ps(att + h * 16);
        att_hi[h] = _mm256_loadu_ps(att + h * 16 + 8);
    }

    for (int i = i_start; i < i_end; ++i) {
        uint32_t start = row_ptr[i];
        uint32_t end = row_ptr[i + 1];
        int deg = (int)(end - start);
        float* scores = scores_stack;
        if (deg > 256) {
            if (deg > heap_cap) {
                heap_cap = deg;
                free(scores_heap);
                scores_heap = (float*)malloc((size_t)heap_cap * 4 * sizeof(float));
            }
            scores = scores_heap;
        }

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

            // Load x_r + x_l once across all 4 heads (8 YMM registers)
            __m256 z_lo[4], z_hi[4];
            for (int h = 0; h < 4; ++h) {
                int h_off = h * 16;
                z_lo[h] = _mm256_add_ps(xr_lo[h], _mm256_loadu_ps(xl_j + h_off));
                z_hi[h] = _mm256_add_ps(xr_hi[h], _mm256_loadu_ps(xl_j + h_off + 8));
            }

            // Check ea[d] != 0 ONCE per edge instead of 4x per edge
            for (int d = 0; d < 7; ++d) {
                float ead = ea[d];
                if (ead != 0.0f) {
                    __m256 ve = _mm256_set1_ps(ead);
                    const float* wd = lin_edge_w_T + d * 64;
                    z_lo[0] = _mm256_fmadd_ps(ve, _mm256_loadu_ps(wd),      z_lo[0]);
                    z_hi[0] = _mm256_fmadd_ps(ve, _mm256_loadu_ps(wd + 8),  z_hi[0]);
                    z_lo[1] = _mm256_fmadd_ps(ve, _mm256_loadu_ps(wd + 16), z_lo[1]);
                    z_hi[1] = _mm256_fmadd_ps(ve, _mm256_loadu_ps(wd + 24), z_hi[1]);
                    z_lo[2] = _mm256_fmadd_ps(ve, _mm256_loadu_ps(wd + 32), z_lo[2]);
                    z_hi[2] = _mm256_fmadd_ps(ve, _mm256_loadu_ps(wd + 40), z_hi[2]);
                    z_lo[3] = _mm256_fmadd_ps(ve, _mm256_loadu_ps(wd + 48), z_lo[3]);
                    z_hi[3] = _mm256_fmadd_ps(ve, _mm256_loadu_ps(wd + 56), z_hi[3]);
                }
            }

            for (int h = 0; h < 4; ++h) {
                __m256 m_lo = _mm256_cmp_ps(z_lo[h], v_zero, _CMP_LT_OQ);
                __m256 m_hi = _mm256_cmp_ps(z_hi[h], v_zero, _CMP_LT_OQ);
                __m256 zl = _mm256_blendv_ps(z_lo[h], _mm256_mul_ps(z_lo[h], v_slope), m_lo);
                __m256 zh = _mm256_blendv_ps(z_hi[h], _mm256_mul_ps(z_hi[h], v_slope), m_hi);
                __m256 prod = _mm256_fmadd_ps(zl, att_lo[h], _mm256_mul_ps(zh, att_hi[h]));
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

    free(scores_heap);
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
    grasp_gatv2_layer_range_avx2(
        0, n_nodes, row_ptr, src, edge_attr, x_l, x_r, lin_edge_w_T, att, aggr_w, aggr_b, out);
}
