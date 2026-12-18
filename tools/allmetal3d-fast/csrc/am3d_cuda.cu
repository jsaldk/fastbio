#include "am3d_kernels.h"
#include <cuda_runtime.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define AM3D_F (64 * 64 * 33)
#define CUDA_CHECK(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        return -1; \
    } \
} while (0)

#define CUDA_CHECK_PTR(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        return NULL; \
    } \
} while (0)

/* =========================================================================
 * Self-Contained 64-Point Radix-2 FFT Device Helper (ZERO libcufft!)
 * Each 64-point FFT is computed cooperatively by 32 threads (1 warp) in shared memory.
 * ========================================================================= */
__constant__ uint8_t d_BITREV64[64] = {
     0, 32, 16, 48,  8, 40, 24, 56,  4, 36, 20, 52, 12, 44, 28, 60,
     2, 34, 18, 50, 10, 42, 26, 58,  6, 38, 22, 54, 14, 46, 30, 62,
     1, 33, 17, 49,  9, 41, 25, 57,  5, 37, 21, 53, 13, 45, 29, 61,
     3, 35, 19, 51, 11, 43, 27, 59,  7, 39, 23, 55, 15, 47, 31, 63
};

__device__ __forceinline__ void fft64_warp_smem(float* s_re, float* s_im, int lane, float dir_sign) {
    /* Bit-reversal via temporary registers (2 elements per lane) */
    float r0 = s_re[d_BITREV64[lane]];
    float i0 = s_im[d_BITREV64[lane]];
    float r1 = s_re[d_BITREV64[lane + 32]];
    float i1 = s_im[d_BITREV64[lane + 32]];
    __syncwarp();
    s_re[lane]      = r0; s_im[lane]      = i0;
    s_re[lane + 32] = r1; s_im[lane + 32] = i1;
    __syncwarp();

    /* 6 radix-2 butterfly stages (32 butterflies per stage = 1 per lane) */
    #pragma unroll
    for (int stage = 0; stage < 6; ++stage) {
        int half = 1 << stage;
        int len = half << 1;
        int group = lane >> stage;
        int j = lane & (half - 1);
        int u = group * len + j;
        int v = u + half;

        float ang = (-6.2831853071795864769f * dir_sign) * (float)j / (float)len;
        float wr, wi;
        __sincosf(ang, &wi, &wr);

        float ur = s_re[u], ui = s_im[u];
        float vr = s_re[v], vi = s_im[v];
        float tr = vr * wr - vi * wi;
        float ti = vr * wi + vi * wr;

        s_re[u] = ur + tr;
        s_im[u] = ui + ti;
        s_re[v] = ur - tr;
        s_im[v] = ui - ti;
        __syncwarp();
    }
}

/* Pruned Forward 3D R2C FFT for N_vol volumes of [32, 32, 32] -> [N_vol, 64, 64, 33] complex
 * Pass 1 (W): grid = (N_vol * 32 * 32 / 4), block = 128 (4 warps per block) */
__global__ void k_fft3d_r2c_pass1_w(const float* __restrict__ in32, float2* __restrict__ tmp1, int n_vol, int flip_spatial) {
    __shared__ float sm_re[4][64];
    __shared__ float sm_im[4][64];
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row_idx = blockIdx.x * 4 + warp_id;
    int total_rows = n_vol * 1024;
    if (row_idx >= total_rows) return;

    int vol = row_idx >> 10;
    int rem = row_idx & 1023;
    int d = rem >> 5;
    int h = rem & 31;

    float* sre = sm_re[warp_id];
    float* sim = sm_im[warp_id];

    const float* base = in32 + (size_t)vol * 32768;
    float v;
    if (flip_spatial) {
        v = base[((size_t)(31 - d) * 32 + (31 - h)) * 32 + (31 - lane)];
    } else {
        v = base[((size_t)d * 32 + h) * 32 + lane];
    }
    sre[lane] = v;        sim[lane] = 0.0f;
    sre[lane + 32] = 0.0f; sim[lane + 32] = 0.0f;
    __syncwarp();

    fft64_warp_smem(sre, sim, lane, 1.0f);

    float2* dst = tmp1 + (size_t)row_idx * 33;
    dst[lane] = make_float2(sre[lane], sim[lane]);
    if (lane == 0) dst[32] = make_float2(sre[32], sim[32]);
}

/* Pass 2 (H): tmp1[n_vol, 32, 32, 33] -> tmp2[n_vol, 32, 64, 33] */
__global__ void k_fft3d_r2c_pass2_h(const float2* __restrict__ tmp1, float2* __restrict__ tmp2, int n_vol) {
    __shared__ float sm_re[4][64];
    __shared__ float sm_im[4][64];
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int col_idx = blockIdx.x * 4 + warp_id;
    int total_cols = n_vol * 32 * 33;
    if (col_idx >= total_cols) return;

    int w = col_idx % 33;
    int tmp = col_idx / 33;
    int d = tmp & 31;
    int vol = tmp >> 5;

    float* sre = sm_re[warp_id];
    float* sim = sm_im[warp_id];

    float2 v = tmp1[(((size_t)vol * 32 + d) * 32 + lane) * 33 + w];
    sre[lane] = v.x;       sim[lane] = v.y;
    sre[lane + 32] = 0.0f; sim[lane + 32] = 0.0f;
    __syncwarp();

    fft64_warp_smem(sre, sim, lane, 1.0f);

    size_t base = ((size_t)vol * 32 + d) * 64 * 33 + w;
    tmp2[base + (size_t)lane * 33]        = make_float2(sre[lane], sim[lane]);
    tmp2[base + (size_t)(lane + 32) * 33] = make_float2(sre[lane + 32], sim[lane + 32]);
}

/* Pass 3 (D): tmp2[n_vol, 32, 64, 33] -> out_spec[F, n_vol] (if transpose_to_f_first) OR [n_vol, F] */
__global__ void k_fft3d_r2c_pass3_d(const float2* __restrict__ tmp2, float2* __restrict__ out_spec, int n_vol, int out_stride_vol, int out_offset_vol) {
    __shared__ float sm_re[4][64];
    __shared__ float sm_im[4][64];
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int col_idx = blockIdx.x * 4 + warp_id;
    int total_cols = n_vol * 64 * 33;
    if (col_idx >= total_cols) return;

    int hw = col_idx % (64 * 33);
    int vol = col_idx / (64 * 33);

    float* sre = sm_re[warp_id];
    float* sim = sm_im[warp_id];

    float2 v = tmp2[((size_t)vol * 32 + lane) * (64 * 33) + hw];
    sre[lane] = v.x;       sim[lane] = v.y;
    sre[lane + 32] = 0.0f; sim[lane + 32] = 0.0f;
    __syncwarp();

    fft64_warp_smem(sre, sim, lane, 1.0f);

    /* Write directly into [F, out_stride_vol] layout at column (out_offset_vol + vol) */
    int f0 = lane * (64 * 33) + hw;
    int f1 = (lane + 32) * (64 * 33) + hw;
    out_spec[(size_t)f0 * out_stride_vol + (out_offset_vol + vol)] = make_float2(sre[lane], sim[lane]);
    out_spec[(size_t)f1 * out_stride_vol + (out_offset_vol + vol)] = make_float2(sre[lane + 32], sim[lane + 32]);
}

/* Pruned Inverse 3D C2R IFFT:
 * Input: Y_hat[F, n_vol] -> Output: out32[n_vol, 32, 32, 32] cropped at [16..48]^3 + bias + ReLU */
__global__ void k_ifft3d_c2r_pass1_d(const float2* __restrict__ y_hat, float2* __restrict__ tmp1, int n_vol) {
    __shared__ float sm_re[4][64];
    __shared__ float sm_im[4][64];
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int col_idx = blockIdx.x * 4 + warp_id;
    int total_cols = n_vol * 64 * 33;
    if (col_idx >= total_cols) return;

    int hw = col_idx % (64 * 33);
    int vol = col_idx / (64 * 33);

    float* sre = sm_re[warp_id];
    float* sim = sm_im[warp_id];

    int f0 = lane * (64 * 33) + hw;
    int f1 = (lane + 32) * (64 * 33) + hw;
    float2 v0 = y_hat[(size_t)f0 * n_vol + vol];
    float2 v1 = y_hat[(size_t)f1 * n_vol + vol];
    sre[lane] = v0.x;      sim[lane] = v0.y;
    sre[lane + 32] = v1.x; sim[lane + 32] = v1.y;
    __syncwarp();

    fft64_warp_smem(sre, sim, lane, -1.0f);

    /* Keep only d in 16..47 -> tmp1[n_vol, 32, 64, 33] */
    tmp1[((size_t)vol * 32 + lane) * (64 * 33) + hw] = make_float2(sre[lane + 16], sim[lane + 16]);
}

__global__ void k_ifft3d_c2r_pass2_h(const float2* __restrict__ tmp1, float2* __restrict__ tmp2, int n_vol) {
    __shared__ float sm_re[4][64];
    __shared__ float sm_im[4][64];
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int col_idx = blockIdx.x * 4 + warp_id;
    int total_cols = n_vol * 32 * 33;
    if (col_idx >= total_cols) return;

    int w = col_idx % 33;
    int tmp = col_idx / 33;
    int d = tmp & 31;
    int vol = tmp >> 5;

    float* sre = sm_re[warp_id];
    float* sim = sm_im[warp_id];

    size_t base = ((size_t)vol * 32 + d) * 64 * 33 + w;
    float2 v0 = tmp1[base + (size_t)lane * 33];
    float2 v1 = tmp1[base + (size_t)(lane + 32) * 33];
    sre[lane] = v0.x;      sim[lane] = v0.y;
    sre[lane + 32] = v1.x; sim[lane + 32] = v1.y;
    __syncwarp();

    fft64_warp_smem(sre, sim, lane, -1.0f);

    /* Keep only h in 16..47 -> tmp2[n_vol, 32, 32, 33] */
    tmp2[(((size_t)vol * 32 + d) * 32 + lane) * 33 + w] = make_float2(sre[lane + 16], sim[lane + 16]);
}

__global__ void k_ifft3d_c2r_pass3_w_crop_relu(
    const float2* __restrict__ tmp2,
    float* __restrict__ out32,
    const float* __restrict__ bias32,
    int n_vol
) {
    __shared__ float sm_re[4][64];
    __shared__ float sm_im[4][64];
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row_idx = blockIdx.x * 4 + warp_id;
    int total_rows = n_vol * 1024;
    if (row_idx >= total_rows) return;

    int vol = row_idx >> 10;
    int oc = vol & 31; /* n_vol = B * 32 */

    float* sre = sm_re[warp_id];
    float* sim = sm_im[warp_id];

    const float2* src = tmp2 + (size_t)row_idx * 33;
    float2 v = src[lane];
    sre[lane] = v.x;
    sim[lane] = v.y;
    if (lane == 0) {
        float2 v32 = src[32];
        sre[32] = v32.x;
        sim[32] = v32.y;
    } else {
        /* Hermitian symmetry: k = 64 - lane (33..63) */
        sre[64 - lane] =  v.x;
        sim[64 - lane] = -v.y;
    }
    __syncwarp();

    fft64_warp_smem(sre, sim, lane, -1.0f);

    float val = sre[lane + 16] * (1.0f / 262144.0f) + bias32[oc];
    out32[(size_t)row_idx * 32 + lane] = (val > 0.0f) ? val : 0.0f;
}

/* Batched Frequency-Domain Complex GEMM for conv5:
 * W_hat: [F, 32, 40] (float2)
 * X_hat: [F, B, 40]  (float2)
 * Y_hat: [F, B, 32]  (float2)
 * Each block handles 1 frequency bin f, 32 threads (oc = threadIdx.x) loop over b in 0..B-1. */
__global__ void k_conv5_freq_cgemm(
    const float2* __restrict__ w_hat,
    const float2* __restrict__ x_hat,
    float2* __restrict__ y_hat,
    int B
) {
    int f = blockIdx.x;
    int oc = threadIdx.x; /* 0..31 */
    if (f >= AM3D_F || oc >= 32) return;

    const float2* w_row = w_hat + ((size_t)f * 32 + oc) * 40;
    for (int b = 0; b < B; ++b) {
        const float2* x_row = x_hat + ((size_t)f * B + b) * 40;
        float re = 0.0f, im = 0.0f;
        #pragma unroll 4
        for (int ic = 0; ic < 40; ++ic) {
            float2 w = w_row[ic];
            float2 x = x_row[ic];
            re = fmaf(w.x, x.x, re);
            re = fmaf(-w.y, x.y, re);
            im = fmaf(w.x, x.y, im);
            im = fmaf(w.y, x.x, im);
        }
        y_hat[((size_t)f * B + b) * 32 + oc] = make_float2(re, im);
    }
}

/* =========================================================================
 * 2D im2col + Bias/Act Kernels for kd-sliced Conv3d k=6 padding="same"
 * ========================================================================= */
/* in: [B, c_in, 32, 32, 32]
 * col: [c_in * 36, B * d_cnt * 1024] for a specific kd in 0..5 and d in [d0, d0+d_cnt) */
__global__ void k_im2col_2d_k6(
    const float* __restrict__ in,
    float* __restrict__ col,
    int B, int c_in, int d0, int d_cnt, int kd
) {
    int N = B * d_cnt * 1024;
    int K = c_in * 36;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)K * N;
    if (idx >= total) return;

    int k = (int)(idx / N);
    int n = (int)(idx % N);

    int ic = k / 36;
    int khkw = k % 36;
    int kh = khkw / 6;
    int kw = khkw % 6;

    int b = n / (d_cnt * 1024);
    int rem = n % (d_cnt * 1024);
    int dd = rem >> 10;
    int hw = rem & 1023;
    int h = hw >> 5;
    int w = hw & 31;

    int id = d0 + dd + kd - 2;
    int ih = h + kh - 2;
    int iw = w + kw - 2;

    float v = 0.0f;
    if (id >= 0 && id < 32 && ih >= 0 && ih < 32 && iw >= 0 && iw < 32) {
        v = in[((((size_t)b * c_in + ic) * 32 + id) * 32 + ih) * 32 + iw];
    }
    col[idx] = v;
}

/* Scatter out_chunk[c_out, B * d_cnt * 1024] -> out[B, c_out, 32, 32, 32] with bias + act */
__global__ void k_scatter_bias_act(
    const float* __restrict__ out_chunk,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int B, int c_out, int d0, int d_cnt, int act
) {
    int N = B * d_cnt * 1024;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)c_out * N;
    if (idx >= total) return;

    int oc = (int)(idx / N);
    int n = (int)(idx % N);

    int b = n / (d_cnt * 1024);
    int rem = n % (d_cnt * 1024);
    int dd = rem >> 10;
    int hw = rem & 1023;

    float v = out_chunk[idx] + bias[oc];
    if (act == 1) {
        v = (v > 0.0f) ? v : 0.0f;
    } else if (act == 2) {
        v = 1.0f / (1.0f + expf(-v));
    }
    out[(((size_t)b * c_out + oc) * 32 + (d0 + dd)) * 1024 + hw] = v;
}

/* Repack weight [c_out, c_in, 6, 6, 6] -> [6][c_out][c_in * 36] on host */
static float* host_repack_k6_kd(const float* w, int c_out, int c_in) {
    size_t plane = (size_t)c_out * c_in * 36;
    float* dst = (float*)malloc(6 * plane * sizeof(float));
    for (int kd = 0; kd < 6; ++kd) {
        float* d_kd = dst + (size_t)kd * plane;
        for (int oc = 0; oc < c_out; ++oc) {
            float* d_row = d_kd + (size_t)oc * (c_in * 36);
            for (int ic = 0; ic < c_in; ++ic) {
                const float* src = w + ((((size_t)oc * c_in + ic) * 6 + kd) * 6) * 6;
                memcpy(d_row + (size_t)ic * 36, src, 36 * sizeof(float));
            }
        }
    }
    return dst;
}

/* =========================================================================
 * Self-Contained 64x64x16 Shared-Memory Register-Tiled FP32 SGEMM (ZERO libcublas!)
 * Row-major: C[M, N] = (accum ? C[M, N] : 0) + A[M, K] * B[K, N]
 * ========================================================================= */
__global__ void k_sgemm_tiled(
    int M, int N, int K,
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C,
    int accum
) {
    __shared__ float sA[16][65];
    __shared__ float sB[16][65];

    const int tid = threadIdx.x; /* 0..255 */
    const int tx = tid & 15;     /* 0..15 -> 4 cols */
    const int ty = tid >> 4;     /* 0..15 -> 4 rows */
    const int row_base = blockIdx.y * 64;
    const int col_base = blockIdx.x * 64;

    float acc[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            acc[i][j] = 0.0f;

    for (int k0 = 0; k0 < K; k0 += 16) {
        /* Load 64x16 tile of A -> sA[kk][mm] (256 threads * 4 elems = 1024) */
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            int idx = tid + p * 256;
            int mm = idx >> 4; /* 0..63 */
            int kk = idx & 15; /* 0..15 */
            int gm = row_base + mm;
            int gk = k0 + kk;
            sA[kk][mm] = (gm < M && gk < K) ? A[(size_t)gm * K + gk] : 0.0f;
        }
        /* Load 16x64 tile of B -> sB[kk][nn] */
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            int idx = tid + p * 256;
            int kk = idx >> 6; /* 0..15 */
            int nn = idx & 63; /* 0..63 */
            int gk = k0 + kk;
            int gn = col_base + nn;
            sB[kk][nn] = (gk < K && gn < N) ? B[(size_t)gk * N + gn] : 0.0f;
        }
        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            float a0 = sA[kk][ty * 4 + 0];
            float a1 = sA[kk][ty * 4 + 1];
            float a2 = sA[kk][ty * 4 + 2];
            float a3 = sA[kk][ty * 4 + 3];
            float b0 = sB[kk][tx * 4 + 0];
            float b1 = sB[kk][tx * 4 + 1];
            float b2 = sB[kk][tx * 4 + 2];
            float b3 = sB[kk][tx * 4 + 3];
            acc[0][0] = fmaf(a0, b0, acc[0][0]); acc[0][1] = fmaf(a0, b1, acc[0][1]);
            acc[0][2] = fmaf(a0, b2, acc[0][2]); acc[0][3] = fmaf(a0, b3, acc[0][3]);
            acc[1][0] = fmaf(a1, b0, acc[1][0]); acc[1][1] = fmaf(a1, b1, acc[1][1]);
            acc[1][2] = fmaf(a1, b2, acc[1][2]); acc[1][3] = fmaf(a1, b3, acc[1][3]);
            acc[2][0] = fmaf(a2, b0, acc[2][0]); acc[2][1] = fmaf(a2, b1, acc[2][1]);
            acc[2][2] = fmaf(a2, b2, acc[2][2]); acc[2][3] = fmaf(a2, b3, acc[2][3]);
            acc[3][0] = fmaf(a3, b0, acc[3][0]); acc[3][1] = fmaf(a3, b1, acc[3][1]);
            acc[3][2] = fmaf(a3, b2, acc[3][2]); acc[3][3] = fmaf(a3, b3, acc[3][3]);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int gm = row_base + ty * 4 + i;
        if (gm < M) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int gn = col_base + tx * 4 + j;
                if (gn < N) {
                    size_t cidx = (size_t)gm * N + gn;
                    if (accum) C[cidx] += acc[i][j];
                    else       C[cidx]  = acc[i][j];
                }
            }
        }
    }
}

static inline void launch_sgemm(int M, int N, int K, const float* d_A, const float* d_B, float* d_C, int accum) {
    dim3 grid((N + 63) / 64, (M + 63) / 64);
    k_sgemm_tiled<<<grid, 256>>>(M, N, K, d_A, d_B, d_C, accum);
}

/* =========================================================================
 * CUDA LocationModel Context
 * ========================================================================= */
typedef struct {
    float *d_w1, *d_b1;
    float *d_w2, *d_b2;
    float *d_w3, *d_b3;
    float *d_w4, *d_b4;
    float2* d_w5_hat; /* [F, 32, 40] */
    float *d_b5;
    float *d_w6, *d_b6;
    float *d_w7, *d_b7;
    size_t base_vram_bytes;
    size_t peak_vram_bytes;
} Am3dCudaLocCtx;

static float* upload_repacked_k6(const float* h_w, int c_out, int c_in, size_t* vram_acc) {
    float* repacked = host_repack_k6_kd(h_w, c_out, c_in);
    size_t bytes = (size_t)6 * c_out * c_in * 36 * sizeof(float);
    float* d_ptr = NULL;
    if (cudaMalloc(&d_ptr, bytes) != cudaSuccess) { free(repacked); return NULL; }
    cudaMemcpy(d_ptr, repacked, bytes, cudaMemcpyHostToDevice);
    free(repacked);
    *vram_acc += bytes;
    return d_ptr;
}

static float* upload_vec(const float* h_v, int n, size_t* vram_acc) {
    size_t bytes = (size_t)n * sizeof(float);
    float* d_ptr = NULL;
    if (cudaMalloc(&d_ptr, bytes) != cudaSuccess) return NULL;
    cudaMemcpy(d_ptr, h_v, bytes, cudaMemcpyHostToDevice);
    *vram_acc += bytes;
    return d_ptr;
}

int am3d_cuda_available(char* dev_name, int name_len, size_t* total_mem_bytes) {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) return 0;
    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) return 0;
    if (dev_name && name_len > 0) {
        strncpy(dev_name, prop.name, (size_t)name_len - 1);
        dev_name[name_len - 1] = '\0';
    }
    if (total_mem_bytes) *total_mem_bytes = prop.totalGlobalMem;
    return 1;
}

void* am3d_cuda_loc_create(const Am3dLocationWeights* w) {
    Am3dCudaLocCtx* ctx = (Am3dCudaLocCtx*)calloc(1, sizeof(Am3dCudaLocCtx));

    size_t vram = 0;
    ctx->d_w1 = upload_repacked_k6(w->conv1_w, 40, 8, &vram);   ctx->d_b1 = upload_vec(w->conv1_b, 40, &vram);
    ctx->d_w2 = upload_repacked_k6(w->conv2_w, 80, 40, &vram);  ctx->d_b2 = upload_vec(w->conv2_b, 80, &vram);
    ctx->d_w3 = upload_repacked_k6(w->conv3_w, 200, 80, &vram); ctx->d_b3 = upload_vec(w->conv3_b, 200, &vram);
    ctx->d_w4 = upload_repacked_k6(w->conv4_w, 40, 200, &vram); ctx->d_b4 = upload_vec(w->conv4_b, 40, &vram);
    ctx->d_w6 = upload_repacked_k6(w->conv6_w, 16, 32, &vram);  ctx->d_b6 = upload_vec(w->conv6_b, 16, &vram);
    ctx->d_w7 = upload_repacked_k6(w->conv7_w, 1, 16, &vram);   ctx->d_b7 = upload_vec(w->conv7_b, 1, &vram);
    ctx->d_b5 = upload_vec(w->conv5_b, 32, &vram);

    /* Allocate d_w5_hat [F, 32 * 40] complex (~1.38 GB) and compute 3D R2C FFT on GPU */
    size_t w5_hat_bytes = (size_t)AM3D_F * 32 * 40 * sizeof(float2);
    CUDA_CHECK_PTR(cudaMalloc(&ctx->d_w5_hat, w5_hat_bytes));
    vram += w5_hat_bytes;

    /* Process 1 oc (40 volumes) at a time to keep temporary FFT scratch small (~35 MB) */
    float* d_w5_oc = NULL;
    float2* d_tmp1 = NULL;
    float2* d_tmp2 = NULL;
    CUDA_CHECK_PTR(cudaMalloc(&d_w5_oc, (size_t)40 * 32768 * sizeof(float)));
    CUDA_CHECK_PTR(cudaMalloc(&d_tmp1, (size_t)40 * 32 * 32 * 33 * sizeof(float2)));
    CUDA_CHECK_PTR(cudaMalloc(&d_tmp2, (size_t)40 * 32 * 64 * 33 * sizeof(float2)));

    for (int oc = 0; oc < 32; ++oc) {
        CUDA_CHECK_PTR(cudaMemcpy(
            d_w5_oc,
            w->conv5_w + (size_t)oc * 40 * 32768,
            (size_t)40 * 32768 * sizeof(float),
            cudaMemcpyHostToDevice
        ));
        k_fft3d_r2c_pass1_w<<<(40 * 1024 + 3) / 4, 128>>>(d_w5_oc, d_tmp1, 40, 1);
        k_fft3d_r2c_pass2_h<<<(40 * 32 * 33 + 3) / 4, 128>>>(d_tmp1, d_tmp2, 40);
        k_fft3d_r2c_pass3_d<<<(40 * 64 * 33 + 3) / 4, 128>>>(d_tmp2, ctx->d_w5_hat, 40, 32 * 40, oc * 40);
    }
    CUDA_CHECK_PTR(cudaDeviceSynchronize());
    cudaFree(d_w5_oc);
    cudaFree(d_tmp1);
    cudaFree(d_tmp2);

    ctx->base_vram_bytes = vram;
    ctx->peak_vram_bytes = vram;
    return ctx;
}

void am3d_cuda_loc_destroy(void* ctxp) {
    if (!ctxp) return;
    Am3dCudaLocCtx* ctx = (Am3dCudaLocCtx*)ctxp;
    cudaFree(ctx->d_w1); cudaFree(ctx->d_b1);
    cudaFree(ctx->d_w2); cudaFree(ctx->d_b2);
    cudaFree(ctx->d_w3); cudaFree(ctx->d_b3);
    cudaFree(ctx->d_w4); cudaFree(ctx->d_b4);
    cudaFree(ctx->d_w5_hat); cudaFree(ctx->d_b5);
    cudaFree(ctx->d_w6); cudaFree(ctx->d_b6);
    cudaFree(ctx->d_w7); cudaFree(ctx->d_b7);
    free(ctx);
}

size_t am3d_cuda_peak_vram_bytes(void* ctxp) {
    if (!ctxp) return 0;
    return ((Am3dCudaLocCtx*)ctxp)->peak_vram_bytes;
}

static int gpu_conv3d_same_k6(
    const float* d_in, int B, int c_in,
    const float* d_w_kd, const float* d_bias, int c_out,
    float* d_out, float* d_col, float* d_out_chunk,
    int d_chunk, int act
) {
    const int K2d = c_in * 36;
    const size_t w_plane = (size_t)c_out * K2d;

    for (int d0 = 0; d0 < 32; d0 += d_chunk) {
        int d_cnt = (d0 + d_chunk <= 32) ? d_chunk : (32 - d0);
        int N = B * d_cnt * 1024;
        size_t col_elems = (size_t)K2d * N;
        int blocks_col = (int)((col_elems + 255) / 256);

        for (int kd = 0; kd < 6; ++kd) {
            k_im2col_2d_k6<<<blocks_col, 256>>>(d_in, d_col, B, c_in, d0, d_cnt, kd);
            launch_sgemm(c_out, N, K2d, d_w_kd + (size_t)kd * w_plane, d_col, d_out_chunk, kd > 0);
        }
        size_t out_elems = (size_t)c_out * N;
        int blocks_out = (int)((out_elems + 255) / 256);
        k_scatter_bias_act<<<blocks_out, 256>>>(d_out_chunk, d_bias, d_out, B, c_out, d0, d_cnt, act);
    }
    return 0;
}

int am3d_cuda_loc_forward(
    void* ctxp,
    const float* h_input_boxes,
    float* h_output_boxes,
    int n_boxes,
    int batch_size
) {
    Am3dCudaLocCtx* ctx = (Am3dCudaLocCtx*)ctxp;
    if (n_boxes <= 0) return 0;
    if (batch_size <= 0) batch_size = 4;
    if (batch_size > n_boxes) batch_size = n_boxes;
    if (batch_size > 8) batch_size = 8;

    const int Bmax = batch_size;
    /* Choose d_chunk so d_col stays <= ~240 MB: max K2d = 200*36 = 7200; N = Bmax * d_chunk * 1024 */
    int d_chunk = 2;
    if (Bmax <= 2) d_chunk = 8;
    else if (Bmax <= 4) d_chunk = 4;

    float *d_in = NULL, *d_bufA = NULL, *d_bufB = NULL, *d_out = NULL;
    float *d_col = NULL, *d_out_chunk = NULL;
    float2 *d_xhat = NULL, *d_yhat = NULL, *d_tmp1 = NULL, *d_tmp2 = NULL;

    size_t ws = 0;
    size_t sz_in = (size_t)Bmax * 8 * 32768 * sizeof(float);
    size_t sz_buf = (size_t)Bmax * 200 * 32768 * sizeof(float);
    size_t sz_out = (size_t)Bmax * 32768 * sizeof(float);
    size_t sz_col = (size_t)200 * 36 * Bmax * d_chunk * 1024 * sizeof(float);
    size_t sz_och = (size_t)200 * Bmax * d_chunk * 1024 * sizeof(float);
    size_t sz_xhat = (size_t)AM3D_F * Bmax * 40 * sizeof(float2);
    size_t sz_yhat = (size_t)AM3D_F * Bmax * 32 * sizeof(float2);
    size_t sz_tmp1 = (size_t)Bmax * 40 * 32 * 64 * 33 * sizeof(float2);
    size_t sz_tmp2 = (size_t)Bmax * 40 * 32 * 64 * 33 * sizeof(float2);

    CUDA_CHECK(cudaMalloc(&d_in, sz_in)); ws += sz_in;
    CUDA_CHECK(cudaMalloc(&d_bufA, sz_buf)); ws += sz_buf;
    CUDA_CHECK(cudaMalloc(&d_bufB, sz_buf)); ws += sz_buf;
    CUDA_CHECK(cudaMalloc(&d_out, sz_out)); ws += sz_out;
    CUDA_CHECK(cudaMalloc(&d_col, sz_col)); ws += sz_col;
    CUDA_CHECK(cudaMalloc(&d_out_chunk, sz_och)); ws += sz_och;
    CUDA_CHECK(cudaMalloc(&d_xhat, sz_xhat)); ws += sz_xhat;
    CUDA_CHECK(cudaMalloc(&d_yhat, sz_yhat)); ws += sz_yhat;
    CUDA_CHECK(cudaMalloc(&d_tmp1, sz_tmp1)); ws += sz_tmp1;
    CUDA_CHECK(cudaMalloc(&d_tmp2, sz_tmp2)); ws += sz_tmp2;

    size_t total_vram = ctx->base_vram_bytes + ws;
    if (total_vram > ctx->peak_vram_bytes) ctx->peak_vram_bytes = total_vram;

    for (int start = 0; start < n_boxes; start += Bmax) {
        int B = (start + Bmax <= n_boxes) ? Bmax : (n_boxes - start);
        CUDA_CHECK(cudaMemcpy(
            d_in,
            h_input_boxes + (size_t)start * 8 * 32768,
            (size_t)B * 8 * 32768 * sizeof(float),
            cudaMemcpyHostToDevice
        ));

        if (gpu_conv3d_same_k6(d_in,   B,   8, ctx->d_w1, ctx->d_b1,  40, d_bufA, d_col, d_out_chunk, d_chunk, 1) != 0) goto err;
        if (gpu_conv3d_same_k6(d_bufA, B,  40, ctx->d_w2, ctx->d_b2,  80, d_bufB, d_col, d_out_chunk, d_chunk, 1) != 0) goto err;
        if (gpu_conv3d_same_k6(d_bufB, B,  80, ctx->d_w3, ctx->d_b3, 200, d_bufA, d_col, d_out_chunk, d_chunk, 1) != 0) goto err;
        if (gpu_conv3d_same_k6(d_bufA, B, 200, ctx->d_w4, ctx->d_b4,  40, d_bufB, d_col, d_out_chunk, d_chunk, 1) != 0) goto err;

        /* conv5 via pruned 64^3 3D FFT */
        int n_in_vol = B * 40;
        k_fft3d_r2c_pass1_w<<<(n_in_vol * 1024 + 3) / 4, 128>>>(d_bufB, d_tmp1, n_in_vol, 0);
        k_fft3d_r2c_pass2_h<<<(n_in_vol * 32 * 33 + 3) / 4, 128>>>(d_tmp1, d_tmp2, n_in_vol);
        k_fft3d_r2c_pass3_d<<<(n_in_vol * 64 * 33 + 3) / 4, 128>>>(d_tmp2, d_xhat, n_in_vol, n_in_vol, 0);

        k_conv5_freq_cgemm<<<AM3D_F, 32>>>(ctx->d_w5_hat, d_xhat, d_yhat, B);

        int n_out_vol = B * 32;
        k_ifft3d_c2r_pass1_d<<<(n_out_vol * 64 * 33 + 3) / 4, 128>>>(d_yhat, d_tmp1, n_out_vol);
        k_ifft3d_c2r_pass2_h<<<(n_out_vol * 32 * 33 + 3) / 4, 128>>>(d_tmp1, d_tmp2, n_out_vol);
        k_ifft3d_c2r_pass3_w_crop_relu<<<(n_out_vol * 1024 + 3) / 4, 128>>>(d_tmp2, d_bufA, ctx->d_b5, n_out_vol);

        if (gpu_conv3d_same_k6(d_bufA, B, 32, ctx->d_w6, ctx->d_b6, 16, d_bufB, d_col, d_out_chunk, d_chunk, 1) != 0) goto err;
        if (gpu_conv3d_same_k6(d_bufB, B, 16, ctx->d_w7, ctx->d_b7,  1, d_out,  d_col, d_out_chunk, d_chunk, 2) != 0) goto err;

        CUDA_CHECK(cudaMemcpy(
            h_output_boxes + (size_t)start * 32768,
            d_out,
            (size_t)B * 32768 * sizeof(float),
            cudaMemcpyDeviceToHost
        ));
    }

    cudaFree(d_in); cudaFree(d_bufA); cudaFree(d_bufB); cudaFree(d_out);
    cudaFree(d_col); cudaFree(d_out_chunk);
    cudaFree(d_xhat); cudaFree(d_yhat); cudaFree(d_tmp1); cudaFree(d_tmp2);
    return 0;

err:
    cudaFree(d_in); cudaFree(d_bufA); cudaFree(d_bufB); cudaFree(d_out);
    cudaFree(d_col); cudaFree(d_out_chunk);
    cudaFree(d_xhat); cudaFree(d_yhat); cudaFree(d_tmp1); cudaFree(d_tmp2);
    return -1;
}

/* IdentityModel is tiny (only 1-5 predicted metal sites per protein, <20 ms on CPU),
 * so we provide a fast GPU stub or run on GPU; here we implement GPU ConvID1..6 + MLP cleanly. */
__global__ void k_im2col_valid_k4(
    const float* __restrict__ in, float* __restrict__ col,
    int c_in, int S, int So
) {
    int N = So * So * So;
    int K = c_in * 64;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)K * N) return;
    int k = (int)(idx / N);
    int n = (int)(idx % N);
    int ic = k >> 6;
    int k64 = k & 63;
    int kd = k64 >> 4;
    int kh = (k64 >> 2) & 3;
    int kw = k64 & 3;
    int d = n / (So * So);
    int rem = n % (So * So);
    int h = rem / So;
    int w = rem % So;
    col[idx] = in[(((size_t)ic * S + (d + kd)) * S + (h + kh)) * S + (w + kw)];
}

__global__ void k_bias_lrelu(float* x, const float* bias, int C, int N, int apply_lrelu) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)C * N) return;
    int c = (int)(idx / N);
    float v = x[idx] + bias[c];
    if (apply_lrelu && v < 0.0f) v *= 0.2f;
    x[idx] = v;
}

__global__ void k_maxpool3d_2_lrelu(const float* in, float* out, int C, int S) {
    int So = S / 2;
    int N = So * So * So;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)C * N) return;
    int c = (int)(idx / N);
    int n = (int)(idx % N);
    int d = n / (So * So);
    int rem = n % (So * So);
    int h = rem / So;
    int w = rem % So;
    const float* base = in + (size_t)c * S * S * S;
    float m = -1e30f;
    for (int dd = 0; dd < 2; ++dd)
        for (int hh = 0; hh < 2; ++hh)
            for (int ww = 0; ww < 2; ++ww) {
                float v = base[((size_t)(2*d+dd)*S + (2*h+hh))*S + (2*w+ww)];
                if (v > m) m = v;
            }
    out[idx] = (m >= 0.0f) ? m : (0.2f * m);
}

static void host_linear_lrelu(const float* in, int in_d, const float* w, const float* b, float* out, int out_d, int lrelu) {
    for (int o = 0; o < out_d; ++o) {
        float s = b[o];
        const float* wr = w + (size_t)o * in_d;
        for (int i = 0; i < in_d; ++i) s += wr[i] * in[i];
        out[o] = (lrelu && s < 0.0f) ? (0.2f * s) : s;
    }
}

static void host_softmax(float* x, int n) {
    float mx = x[0];
    for (int i = 1; i < n; ++i) if (x[i] > mx) mx = x[i];
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) { x[i] = expf(x[i] - mx); sum += x[i]; }
    for (int i = 0; i < n; ++i) x[i] /= sum;
}

static int gpu_conv_valid_k4(
    const float* d_in, int c_in, int S,
    const float* d_w, const float* d_b, int c_out, float* d_out, float* d_col, int lrelu
) {
    int So = S - 3;
    int N = So * So * So;
    int K = c_in * 64;
    k_im2col_valid_k4<<<(int)(((size_t)K * N + 255) / 256), 256>>>(d_in, d_col, c_in, S, So);
    launch_sgemm(c_out, N, K, d_w, d_col, d_out, 0);
    k_bias_lrelu<<<(int)(((size_t)c_out * N + 255) / 256), 256>>>(d_out, d_b, c_out, N, lrelu);
    return 0;
}

int am3d_cuda_id_forward(
    const Am3dIdentityWeights* w,
    const float* h_input_boxes,
    const float* h_probs,
    float* h_out_id,
    float* h_out_geo,
    int n_sites
) {
    if (n_sites <= 0) return 0;

    size_t dummy = 0;
    float *d_w1 = upload_vec(w->conv1_w, 60*8*64, &dummy),   *d_b1 = upload_vec(w->conv1_b, 60, &dummy);
    float *d_w2 = upload_vec(w->conv2_w, 100*60*64, &dummy), *d_b2 = upload_vec(w->conv2_b, 100, &dummy);
    float *d_w4 = upload_vec(w->conv4_w, 80*100*64, &dummy), *d_b4 = upload_vec(w->conv4_b, 80, &dummy);
    float *d_w5 = upload_vec(w->conv5_w, 30*80*64, &dummy),  *d_b5 = upload_vec(w->conv5_b, 30, &dummy);
    float *d_w6 = upload_vec(w->conv6_w, 20*30*64, &dummy),  *d_b6 = upload_vec(w->conv6_b, 20, &dummy);

    float *d_in = NULL, *d_a = NULL, *d_b = NULL, *d_col = NULL;
    CUDA_CHECK(cudaMalloc(&d_in, (size_t)8 * 32768 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_a,  (size_t)100 * 26 * 26 * 26 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_b,  (size_t)100 * 29 * 29 * 29 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_col, (size_t)60 * 64 * 26 * 26 * 26 * sizeof(float)));

    float fp[1281], h1[250], h2[100];
    for (int s = 0; s < n_sites; ++s) {
        CUDA_CHECK(cudaMemcpy(d_in, h_input_boxes + (size_t)s * 8 * 32768, (size_t)8 * 32768 * sizeof(float), cudaMemcpyHostToDevice));
        if (gpu_conv_valid_k4(d_in, 8, 32, d_w1, d_b1, 60, d_b, d_col, 1) != 0) break;
        if (gpu_conv_valid_k4(d_b, 60, 29, d_w2, d_b2, 100, d_a, d_col, 0) != 0) break;
        k_maxpool3d_2_lrelu<<<(100 * 13 * 13 * 13 + 255) / 256, 256>>>(d_a, d_b, 100, 26);
        if (gpu_conv_valid_k4(d_b, 100, 13, d_w4, d_b4, 80, d_a, d_col, 1) != 0) break;
        if (gpu_conv_valid_k4(d_a, 80, 10, d_w5, d_b5, 30, d_b, d_col, 1) != 0) break;
        if (gpu_conv_valid_k4(d_b, 30, 7, d_w6, d_b6, 20, d_a, d_col, 1) != 0) break;

        CUDA_CHECK(cudaMemcpy(fp, d_a, 1280 * sizeof(float), cudaMemcpyDeviceToHost));
        fp[1280] = h_probs[s];

        host_linear_lrelu(fp, 1281, w->fc1_id_w, w->fc1_id_b, h1, 250, 1);
        host_linear_lrelu(h1, 250,  w->fc2_id_w, w->fc2_id_b, h2, 100, 1);
        host_linear_lrelu(h2, 100,  w->fc3_id_w, w->fc3_id_b, h_out_id + (size_t)s * 6, 6, 0);
        host_softmax(h_out_id + (size_t)s * 6, 6);

        host_linear_lrelu(fp, 1281, w->fc1_geo_w, w->fc1_geo_b, h1, 250, 1);
        host_linear_lrelu(h1, 250,  w->fc2_geo_w, w->fc2_geo_b, h2, 100, 1);
        host_linear_lrelu(h2, 100,  w->fc3_geo_w, w->fc3_geo_b, h_out_geo + (size_t)s * 7, 7, 0);
        host_softmax(h_out_geo + (size_t)s * 7, 7);
    }

    cudaFree(d_w1); cudaFree(d_b1); cudaFree(d_w2); cudaFree(d_b2);
    cudaFree(d_w4); cudaFree(d_b4); cudaFree(d_w5); cudaFree(d_b5);
    cudaFree(d_w6); cudaFree(d_b6);
    cudaFree(d_in); cudaFree(d_a); cudaFree(d_b); cudaFree(d_col);
    return 0;
}
