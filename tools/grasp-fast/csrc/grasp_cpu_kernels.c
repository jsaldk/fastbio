#include "grasp_cpu_kernels.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

#if defined(__x86_64__) || defined(_M_X64)
#include <cpuid.h>
uint32_t grasp_cpu_detect_caps(void) {
    uint32_t caps = 0;
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (__get_cpuid_max(0, NULL) >= 7) {
        __cpuid_count(1, 0, eax, ebx, ecx, edx);
        int has_osxsave = (ecx & (1u << 27)) != 0;
        int has_fma = (ecx & (1u << 12)) != 0;
        if (has_osxsave) {
            unsigned int xcr0_lo, xcr0_hi;
            __asm__ volatile("xgetbv" : "=a"(xcr0_lo), "=d"(xcr0_hi) : "c"(0));
            int ymm_ok = (xcr0_lo & 0x6) == 0x6;
            int zmm_ok = (xcr0_lo & 0xE6) == 0xE6;
            __cpuid_count(7, 0, eax, ebx, ecx, edx);
            if (ymm_ok && has_fma && (ebx & (1u << 5))) {
                caps |= GRASP_CPU_AVX2;
            }
            if (zmm_ok && has_fma && (ebx & (1u << 16))) {
                caps |= GRASP_CPU_AVX512F;
            }
        }
    }
    return caps;
}
#else
uint32_t grasp_cpu_detect_caps(void) { return 0; }
#endif

static inline float fast_elu(float z) {
    return z > 0.0f ? z : expf(z) - 1.0f;
}

void grasp_linear_base(
    const float* A, const float* B, const float* bias,
    float* C, int M, int N, int K, int apply_elu)
{
    for (int i = 0; i < M; ++i) {
        const float* a_row = A + (size_t)i * K;
        float* c_row = C + (size_t)i * N;
        for (int j = 0; j < N; ++j) {
            const float* b_row = B + (size_t)j * K;
            float acc = bias ? bias[j] : 0.0f;
            for (int k = 0; k < K; ++k) {
                acc += a_row[k] * b_row[k];
            }
            c_row[j] = apply_elu ? fast_elu(acc) : acc;
        }
    }
}

void grasp_linear_bt_base(
    const float* A, const float* B_T, const float* bias,
    float* C, int i_start, int i_end, int N, int K, int mode)
{
    int accum = (mode >= 2);
    int apply_elu = (mode == 1 || mode == 3);
    for (int i = i_start; i < i_end; ++i) {
        const float* a_row = A + (size_t)i * K;
        float* c_row = C + (size_t)i * N;
        if (accum) {
            if (bias) {
                for (int j = 0; j < N; ++j) c_row[j] += bias[j];
            }
        } else if (bias) {
            memcpy(c_row, bias, (size_t)N * sizeof(float));
        } else {
            memset(c_row, 0, (size_t)N * sizeof(float));
        }
        for (int k = 0; k < K; ++k) {
            float av = a_row[k];
            const float* b_row = B_T + (size_t)k * N;
            for (int j = 0; j < N; ++j) {
                c_row[j] += av * b_row[j];
            }
        }
        if (apply_elu) {
            for (int j = 0; j < N; ++j) {
                c_row[j] = fast_elu(c_row[j]);
            }
        }
    }
}

void grasp_instance_norm_base(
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
        for (int c = 0; c < C; ++c) {
            mean[c] += (double)row[c];
        }
    }
    double inv_m = 1.0 / (double)M;
    for (int c = 0; c < C; ++c) {
        mean[c] *= inv_m;
    }
    for (int i = 0; i < M; ++i) {
        const float* row = in + (size_t)i * C;
        for (int c = 0; c < C; ++c) {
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
        if (residual) {
            const float* r_row = residual + (size_t)i * C;
            for (int c = 0; c < C; ++c) {
                float y = row[c] * scale[c] + shift[c] + r_row[c];
                o_row[c] = apply_elu ? fast_elu(y) : y;
            }
        } else {
            for (int c = 0; c < C; ++c) {
                float y = row[c] * scale[c] + shift[c];
                o_row[c] = apply_elu ? fast_elu(y) : y;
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

void grasp_gatv2_layer_range_base(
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
        float max_s[4] = {-1e30f, -1e30f, -1e30f, -1e30f};

        for (int k = 0; k < deg; ++k) {
            uint32_t e = start + (uint32_t)k;
            uint32_t j = src[e];
            const float* xl_j = x_l + (size_t)j * 64;
            const float* ea = edge_attr + (size_t)e * 7;

            float ep[64];
            memset(ep, 0, sizeof(ep));
            for (int d = 0; d < 7; ++d) {
                float ead = ea[d];
                if (ead != 0.0f) {
                    const float* w_d = lin_edge_w_T + d * 64;
                    for (int ch = 0; ch < 64; ++ch) {
                        ep[ch] += ead * w_d[ch];
                    }
                }
            }

            for (int h = 0; h < 4; ++h) {
                int h_off = h * 16;
                float s = 0.0f;
                for (int c = 0; c < 16; ++c) {
                    int ch = h_off + c;
                    float z = xr_i[ch] + xl_j[ch] + ep[ch];
                    if (z < 0.0f) z *= 0.2f;
                    s += z * att[ch];
                }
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

        float sum_agg[64];
        memset(sum_agg, 0, sizeof(sum_agg));
        for (int k = 0; k < deg; ++k) {
            uint32_t j = src[start + (uint32_t)k];
            const float* xl_j = x_l + (size_t)j * 64;
            for (int h = 0; h < 4; ++h) {
                float a = scores[k * 4 + h] * inv_denom[h];
                int h_off = h * 16;
                for (int c = 0; c < 16; ++c) {
                    sum_agg[h_off + c] += a * xl_j[h_off + c];
                }
            }
        }

        float inv_deg = 1.0f / (float)deg;
        float* out_i = out + (size_t)i * 64;
        for (int h = 0; h < 4; ++h) {
            const float* s_h = sum_agg + h * 16;
            float* o_h = out_i + h * 16;
            for (int co = 0; co < 16; ++co) {
                const float* w_row = aggr_w + co * 32;
                float acc = aggr_b[co];
                for (int ci = 0; ci < 16; ++ci) {
                    acc += w_row[ci] * (s_h[ci] * inv_deg);
                    acc += w_row[16 + ci] * s_h[ci];
                }
                o_h[co] = acc;
            }
        }
    }

    free(scores_heap);
}

void grasp_gatv2_layer_base(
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
    grasp_gatv2_layer_range_base(
        0, n_nodes, row_ptr, src, edge_attr, x_l, x_r, lin_edge_w_T, att, aggr_w, aggr_b, out);
}
