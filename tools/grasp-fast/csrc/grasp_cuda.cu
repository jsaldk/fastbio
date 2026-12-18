#include "grasp_cuda.h"
#include <cuda_runtime.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void set_err(char* buf, size_t len, const char* msg) {
    if (buf && len > 0) {
        snprintf(buf, len, "%s", msg);
    }
}

#define CUDA_CHECK_RET(call, err_buf, err_len, ret_val) \
    do { \
        cudaError_t _e = (call); \
        if (_e != cudaSuccess) { \
            if (err_buf && err_len > 0) { \
                snprintf(err_buf, err_len, "CUDA error %s:%d: %s", __FILE__, __LINE__, cudaGetErrorString(_e)); \
            } \
            return (ret_val); \
        } \
    } while (0)

__device__ __forceinline__ float d_elu(float z) {
    return z > 0.0f ? z : expf(z) - 1.0f;
}

// 1 block per channel c (0..C-1), 256 threads per block.
// Computes exact double-precision mean/var across M nodes, then affine + optional residual + optional ELU.
__global__ void instance_norm_kernel(
    const float* __restrict__ in,
    const float* __restrict__ residual,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int M, int C, int apply_elu)
{
    int c = blockIdx.x;
    if (c >= C) return;

    __shared__ double s_sum[256];
    int tid = threadIdx.x;

    double local_sum = 0.0;
    for (int i = tid; i < M; i += blockDim.x) {
        local_sum += (double)in[(size_t)i * C + c];
    }
    s_sum[tid] = local_sum;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) s_sum[tid] += s_sum[tid + stride];
        __syncthreads();
    }
    double mean = s_sum[0] / (double)M;
    __syncthreads();

    double local_var = 0.0;
    for (int i = tid; i < M; i += blockDim.x) {
        double d = (double)in[(size_t)i * C + c] - mean;
        local_var += d * d;
    }
    s_sum[tid] = local_var;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) s_sum[tid] += s_sum[tid + stride];
        __syncthreads();
    }
    double var = s_sum[0] / (double)M;
    double inv_std = rsqrt(var + 1e-5);
    float scale = (float)(inv_std * (double)weight[c]);
    float shift = (float)((double)bias[c] - mean * inv_std * (double)weight[c]);

    for (int i = tid; i < M; i += blockDim.x) {
        size_t idx = (size_t)i * C + c;
        float y = in[idx] * scale + shift;
        if (residual) y += residual[idx];
        out[idx] = apply_elu ? d_elu(y) : y;
    }
}

// Tiled FP32 linear: C[M, N] = A[M, K] @ B[N, K]^T + bias[N] (optional) + optional ELU
// Block: (16, 16), each thread computes 1 output element.
__global__ void linear_tiled_kernel(
    const float* __restrict__ A,
    const float* __restrict__ B,
    const float* __restrict__ bias,
    float* __restrict__ C,
    int M, int N, int K, int apply_elu)
{
    __shared__ float As[16][16];
    __shared__ float Bs[16][16];

    int row = blockIdx.y * 16 + threadIdx.y;
    int col = blockIdx.x * 16 + threadIdx.x;

    float acc = 0.0f;
    int tiles = (K + 15) / 16;
    for (int t = 0; t < tiles; ++t) {
        int k_a = t * 16 + threadIdx.x;
        int k_b = t * 16 + threadIdx.y;
        As[threadIdx.y][threadIdx.x] = (row < M && k_a < K) ? A[(size_t)row * K + k_a] : 0.0f;
        Bs[threadIdx.y][threadIdx.x] = (col < N && k_b < K) ? B[(size_t)col * K + k_b] : 0.0f;
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            acc = fmaf(As[threadIdx.y][k], Bs[k][threadIdx.x], acc);
        }
        __syncthreads();
    }

    if (row < M && col < N) {
        if (bias) acc += bias[col];
        C[(size_t)row * N + col] = apply_elu ? d_elu(acc) : acc;
    }
}

// Copy [N, 64] into JK buffer [N, 832] at column offset layer_idx * 64
__global__ void copy_to_jk_kernel(
    const float* __restrict__ src,
    float* __restrict__ jk,
    int N, int layer_idx)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = N * 64;
    if (idx < total) {
        int row = idx >> 6;
        int col = idx & 63;
        jk[(size_t)row * 832 + layer_idx * 64 + col] = src[idx];
    }
}

// Fused GATv2 + Online Softmax + MultiAggregation(['mean','sum'], mode='proj')
// 1 block of 64 threads per node i:
//   head h = threadIdx.x >> 4 (0..3)
//   chan c = threadIdx.x & 15 (0..15)
// Within each warp (32 threads), lanes 0..15 are head 0/2 and lanes 16..31 are head 1/3.
// 16-lane butterfly __shfl_xor_sync with offsets 8, 4, 2, 1 stays strictly inside each 16-lane half-warp!
__global__ void gatv2_fused_kernel(
    int n_nodes,
    const uint32_t* __restrict__ row_ptr,
    const uint32_t* __restrict__ src,
    const float* __restrict__ edge_attr,
    const float* __restrict__ x_l,
    const float* __restrict__ x_r,
    const float* __restrict__ lin_edge_w_T, // [7, 64]
    const float* __restrict__ att,          // [64]
    const float* __restrict__ aggr_w,       // [16, 32]
    const float* __restrict__ aggr_b,       // [16]
    float* __restrict__ out)
{
    int i = blockIdx.x;
    if (i >= n_nodes) return;

    int tid = threadIdx.x; // 0..63
    int h = tid >> 4;      // 0..3
    int c = tid & 15;      // 0..15

    uint32_t start = row_ptr[i];
    uint32_t end = row_ptr[i + 1];
    int deg = (int)(end - start);

    float xr_val = x_r[(size_t)i * 64 + tid];
    float att_val = att[tid];

    // Preload the 7 edge weight entries for this channel tid into registers
    float ew0 = lin_edge_w_T[0 * 64 + tid];
    float ew1 = lin_edge_w_T[1 * 64 + tid];
    float ew2 = lin_edge_w_T[2 * 64 + tid];
    float ew3 = lin_edge_w_T[3 * 64 + tid];
    float ew4 = lin_edge_w_T[4 * 64 + tid];
    float ew5 = lin_edge_w_T[5 * 64 + tid];
    float ew6 = lin_edge_w_T[6 * 64 + tid];

    float m = -1e30f;
    float l = 0.0f;
    float acc = 0.0f;

    for (uint32_t e = start; e < end; ++e) {
        uint32_t j = src[e];
        float xl_val = x_l[(size_t)j * 64 + tid];
        const float* ea = edge_attr + (size_t)e * 7;

        float ep = fmaf(ea[0], ew0,
                   fmaf(ea[1], ew1,
                   fmaf(ea[2], ew2,
                   fmaf(ea[3], ew3,
                   fmaf(ea[4], ew4,
                   fmaf(ea[5], ew5, ea[6] * ew6))))));

        float z = xr_val + xl_val + ep;
        z = (z > 0.0f) ? z : (0.2f * z);
        float s = z * att_val;

        // 16-lane half-warp butterfly reduction
        s += __shfl_xor_sync(0xFFFFFFFFu, s, 8);
        s += __shfl_xor_sync(0xFFFFFFFFu, s, 4);
        s += __shfl_xor_sync(0xFFFFFFFFu, s, 2);
        s += __shfl_xor_sync(0xFFFFFFFFu, s, 1);

        float m_new = fmaxf(m, s);
        float scale_old = expf(m - m_new);
        float w_cur = expf(s - m_new);
        l = l * scale_old + w_cur;
        acc = fmaf(acc, scale_old, w_cur * xl_val);
        m = m_new;
    }

    __shared__ float s_sum_agg[4][16];
    s_sum_agg[h][c] = acc / l;
    __syncthreads();

    float inv_deg = 1.0f / (float)deg;
    const float* w_row = aggr_w + c * 32;
    float res = aggr_b[c];
    #pragma unroll
    for (int ci = 0; ci < 16; ++ci) {
        float sv = s_sum_agg[h][ci];
        res = fmaf(w_row[ci], sv * inv_deg, res);
        res = fmaf(w_row[16 + ci], sv, res);
    }
    out[(size_t)i * 64 + tid] = res;
}

__global__ void softmax2_kernel(
    const float* __restrict__ logits,
    float* __restrict__ probs_pos,
    int N)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        float l0 = logits[(size_t)i * 2];
        float l1 = logits[(size_t)i * 2 + 1];
        float m = fmaxf(l0, l1);
        float e0 = expf(l0 - m);
        float e1 = expf(l1 - m);
        probs_pos[i] = e1 / (e0 + e1);
    }
}

struct GraspCudaCtx {
    int device_id;
    char device_name[256];
    cudaStream_t stream;
    size_t weight_bytes;
    size_t peak_vram_bytes;

    // Resident GPU weights
    float* d_pre_norm_w;
    float* d_pre_norm_b;
    float* d_enc0_w;
    float* d_enc1_w;
    float* d_enc1_b;
    float* d_enc3_w;
    float* d_enc4_w;
    float* d_enc4_b;

    float* d_att[12];
    float* d_aggr_w[12];
    float* d_aggr_b[12];
    float* d_lin_l_w[12];
    float* d_lin_r_w[12];
    float* d_lin_edge_w_T[12];
    float* d_norm_w[12];
    float* d_norm_b[12];

    float* d_dec_w[6];
    float* d_dec_b[6];

    // Dynamic graph/activation workspace
    int cap_nodes;
    int cap_edges;
    float* d_x_in;        // [N, 60]
    uint32_t* d_row_ptr;  // [N + 1]
    uint32_t* d_src;      // [E]
    float* d_edge_attr;   // [E, 7]

    float* d_buf_x0;      // [N, 60]
    float* d_buf_a;       // [N, 64]
    float* d_buf_b;       // [N, 64]
    float* d_x_l;         // [N, 64]
    float* d_x_r;         // [N, 64]
    float* d_jk;          // [N, 832]
    float* d_dec0;        // [N, 256]
    float* d_dec1;        // [N, 128]
    float* d_logits;      // [N, 2]
    float* d_probs;       // [N]
};

static int upload_f32(float** dst, const float* src, size_t n, size_t* total_bytes, char* eb, size_t el) {
    size_t bytes = n * sizeof(float);
    CUDA_CHECK_RET(cudaMalloc((void**)dst, bytes), eb, el, -1);
    CUDA_CHECK_RET(cudaMemcpy(*dst, src, bytes, cudaMemcpyHostToDevice), eb, el, -1);
    *total_bytes += bytes;
    return 0;
}

static void free_workspace(GraspCudaCtx* ctx) {
    cudaFree(ctx->d_x_in);
    cudaFree(ctx->d_row_ptr);
    cudaFree(ctx->d_src);
    cudaFree(ctx->d_edge_attr);
    cudaFree(ctx->d_buf_x0);
    cudaFree(ctx->d_buf_a);
    cudaFree(ctx->d_buf_b);
    cudaFree(ctx->d_x_l);
    cudaFree(ctx->d_x_r);
    cudaFree(ctx->d_jk);
    cudaFree(ctx->d_dec0);
    cudaFree(ctx->d_dec1);
    cudaFree(ctx->d_logits);
    cudaFree(ctx->d_probs);
    ctx->d_x_in = NULL;
    ctx->d_row_ptr = NULL;
    ctx->d_src = NULL;
    ctx->d_edge_attr = NULL;
    ctx->d_buf_x0 = NULL;
    ctx->d_buf_a = NULL;
    ctx->d_buf_b = NULL;
    ctx->d_x_l = NULL;
    ctx->d_x_r = NULL;
    ctx->d_jk = NULL;
    ctx->d_dec0 = NULL;
    ctx->d_dec1 = NULL;
    ctx->d_logits = NULL;
    ctx->d_probs = NULL;
    ctx->cap_nodes = 0;
    ctx->cap_edges = 0;
}

static int ensure_workspace(GraspCudaCtx* ctx, int n_nodes, int n_edges, char* eb, size_t el) {
    if (n_nodes <= ctx->cap_nodes && n_edges <= ctx->cap_edges) {
        return 0;
    }
    free_workspace(ctx);
    int cn = (n_nodes < 1024) ? 1024 : n_nodes + (n_nodes / 4);
    int ce = (n_edges < 32768) ? 32768 : n_edges + (n_edges / 4);

    size_t ws_bytes = 0;
    #define ALLOC_WS(ptr, count, type) \
        do { \
            size_t _b = (size_t)(count) * sizeof(type); \
            CUDA_CHECK_RET(cudaMalloc((void**)&(ptr), _b), eb, el, -1); \
            ws_bytes += _b; \
        } while (0)

    ALLOC_WS(ctx->d_x_in, (size_t)cn * 60, float);
    ALLOC_WS(ctx->d_row_ptr, (size_t)cn + 1, uint32_t);
    ALLOC_WS(ctx->d_src, (size_t)ce, uint32_t);
    ALLOC_WS(ctx->d_edge_attr, (size_t)ce * 7, float);

    ALLOC_WS(ctx->d_buf_x0, (size_t)cn * 60, float);
    ALLOC_WS(ctx->d_buf_a, (size_t)cn * 64, float);
    ALLOC_WS(ctx->d_buf_b, (size_t)cn * 64, float);
    ALLOC_WS(ctx->d_x_l, (size_t)cn * 64, float);
    ALLOC_WS(ctx->d_x_r, (size_t)cn * 64, float);
    ALLOC_WS(ctx->d_jk, (size_t)cn * 832, float);
    ALLOC_WS(ctx->d_dec0, (size_t)cn * 256, float);
    ALLOC_WS(ctx->d_dec1, (size_t)cn * 128, float);
    ALLOC_WS(ctx->d_logits, (size_t)cn * 2, float);
    ALLOC_WS(ctx->d_probs, (size_t)cn, float);

    #undef ALLOC_WS

    ctx->cap_nodes = cn;
    ctx->cap_edges = ce;
    size_t total = ctx->weight_bytes + ws_bytes;
    if (total > ctx->peak_vram_bytes) ctx->peak_vram_bytes = total;
    return 0;
}

extern "C" void* grasp_cuda_create(
    int device_id,
    const GraspCudaWeightsDesc* w,
    char* err_buf,
    size_t err_buf_len)
{
    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess || count <= 0) {
        set_err(err_buf, err_buf_len, "No CUDA GPU available");
        return NULL;
    }
    if (device_id < 0 || device_id >= count) device_id = 0;
    if (cudaSetDevice(device_id) != cudaSuccess) {
        set_err(err_buf, err_buf_len, "cudaSetDevice failed");
        return NULL;
    }
    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, device_id) != cudaSuccess) {
        set_err(err_buf, err_buf_len, "cudaGetDeviceProperties failed");
        return NULL;
    }

    GraspCudaCtx* ctx = (GraspCudaCtx*)calloc(1, sizeof(GraspCudaCtx));
    if (!ctx) {
        set_err(err_buf, err_buf_len, "calloc failed");
        return NULL;
    }
    ctx->device_id = device_id;
    snprintf(ctx->device_name, sizeof(ctx->device_name), "%s (sm_%d%d)", prop.name, prop.major, prop.minor);
    if (cudaStreamCreate(&ctx->stream) != cudaSuccess) {
        free(ctx);
        set_err(err_buf, err_buf_len, "cudaStreamCreate failed");
        return NULL;
    }

    size_t wb = 0;
    int rc = 0;
    rc |= upload_f32(&ctx->d_pre_norm_w, w->pre_norm_w, 60, &wb, err_buf, err_buf_len);
    rc |= upload_f32(&ctx->d_pre_norm_b, w->pre_norm_b, 60, &wb, err_buf, err_buf_len);
    rc |= upload_f32(&ctx->d_enc0_w, w->enc0_w, 64 * 60, &wb, err_buf, err_buf_len);
    rc |= upload_f32(&ctx->d_enc1_w, w->enc1_w, 64, &wb, err_buf, err_buf_len);
    rc |= upload_f32(&ctx->d_enc1_b, w->enc1_b, 64, &wb, err_buf, err_buf_len);
    rc |= upload_f32(&ctx->d_enc3_w, w->enc3_w, 64 * 64, &wb, err_buf, err_buf_len);
    rc |= upload_f32(&ctx->d_enc4_w, w->enc4_w, 64, &wb, err_buf, err_buf_len);
    rc |= upload_f32(&ctx->d_enc4_b, w->enc4_b, 64, &wb, err_buf, err_buf_len);

    for (int l = 0; l < 12 && rc == 0; ++l) {
        rc |= upload_f32(&ctx->d_att[l], w->att[l], 64, &wb, err_buf, err_buf_len);
        rc |= upload_f32(&ctx->d_aggr_w[l], w->aggr_w[l], 16 * 32, &wb, err_buf, err_buf_len);
        rc |= upload_f32(&ctx->d_aggr_b[l], w->aggr_b[l], 16, &wb, err_buf, err_buf_len);
        rc |= upload_f32(&ctx->d_lin_l_w[l], w->lin_l_w[l], 64 * 64, &wb, err_buf, err_buf_len);
        rc |= upload_f32(&ctx->d_lin_r_w[l], w->lin_r_w[l], 64 * 64, &wb, err_buf, err_buf_len);
        rc |= upload_f32(&ctx->d_lin_edge_w_T[l], w->lin_edge_w_T[l], 7 * 64, &wb, err_buf, err_buf_len);
        rc |= upload_f32(&ctx->d_norm_w[l], w->norm_w[l], 64, &wb, err_buf, err_buf_len);
        rc |= upload_f32(&ctx->d_norm_b[l], w->norm_b[l], 64, &wb, err_buf, err_buf_len);
    }

    const int dec_in[6]  = {832, 256, 128, 64, 32, 16};
    const int dec_out[6] = {256, 128,  64, 32, 16,  2};
    for (int i = 0; i < 6 && rc == 0; ++i) {
        rc |= upload_f32(&ctx->d_dec_w[i], w->dec_w[i], (size_t)dec_out[i] * dec_in[i], &wb, err_buf, err_buf_len);
        rc |= upload_f32(&ctx->d_dec_b[i], w->dec_b[i], (size_t)dec_out[i], &wb, err_buf, err_buf_len);
    }

    if (rc != 0) {
        grasp_cuda_destroy(ctx);
        return NULL;
    }
    ctx->weight_bytes = wb;
    ctx->peak_vram_bytes = wb;
    return ctx;
}

extern "C" void grasp_cuda_destroy(void* vctx) {
    if (!vctx) return;
    GraspCudaCtx* ctx = (GraspCudaCtx*)vctx;
    cudaSetDevice(ctx->device_id);
    free_workspace(ctx);

    cudaFree(ctx->d_pre_norm_w);
    cudaFree(ctx->d_pre_norm_b);
    cudaFree(ctx->d_enc0_w);
    cudaFree(ctx->d_enc1_w);
    cudaFree(ctx->d_enc1_b);
    cudaFree(ctx->d_enc3_w);
    cudaFree(ctx->d_enc4_w);
    cudaFree(ctx->d_enc4_b);
    for (int l = 0; l < 12; ++l) {
        cudaFree(ctx->d_att[l]);
        cudaFree(ctx->d_aggr_w[l]);
        cudaFree(ctx->d_aggr_b[l]);
        cudaFree(ctx->d_lin_l_w[l]);
        cudaFree(ctx->d_lin_r_w[l]);
        cudaFree(ctx->d_lin_edge_w_T[l]);
        cudaFree(ctx->d_norm_w[l]);
        cudaFree(ctx->d_norm_b[l]);
    }
    for (int i = 0; i < 6; ++i) {
        cudaFree(ctx->d_dec_w[i]);
        cudaFree(ctx->d_dec_b[i]);
    }
    if (ctx->stream) cudaStreamDestroy(ctx->stream);
    free(ctx);
}

extern "C" const char* grasp_cuda_device_name(const void* vctx) {
    if (!vctx) return "unknown";
    return ((const GraspCudaCtx*)vctx)->device_name;
}

extern "C" size_t grasp_cuda_peak_vram_bytes(const void* vctx) {
    if (!vctx) return 0;
    return ((const GraspCudaCtx*)vctx)->peak_vram_bytes;
}

static void launch_linear(
    cudaStream_t stream,
    const float* A, const float* B, const float* bias,
    float* C, int M, int N, int K, int apply_elu)
{
    dim3 block(16, 16);
    dim3 grid((N + 15) / 16, (M + 15) / 16);
    linear_tiled_kernel<<<grid, block, 0, stream>>>(A, B, bias, C, M, N, K, apply_elu);
}

extern "C" int grasp_cuda_infer(
    void* vctx,
    int n_nodes,
    int n_edges,
    const float* h_x,
    const uint32_t* h_row_ptr,
    const uint32_t* h_src,
    const float* h_edge_attr,
    float* h_logits_out,
    float* h_probs_out,
    char* err_buf,
    size_t err_buf_len)
{
    if (!vctx || n_nodes <= 0) {
        set_err(err_buf, err_buf_len, "Invalid arguments to grasp_cuda_infer");
        return -1;
    }
    GraspCudaCtx* ctx = (GraspCudaCtx*)vctx;
    CUDA_CHECK_RET(cudaSetDevice(ctx->device_id), err_buf, err_buf_len, -1);
    if (ensure_workspace(ctx, n_nodes, n_edges, err_buf, err_buf_len) != 0) {
        return -1;
    }

    cudaStream_t st = ctx->stream;
    CUDA_CHECK_RET(cudaMemcpyAsync(ctx->d_x_in, h_x, (size_t)n_nodes * 60 * sizeof(float), cudaMemcpyHostToDevice, st), err_buf, err_buf_len, -1);
    CUDA_CHECK_RET(cudaMemcpyAsync(ctx->d_row_ptr, h_row_ptr, ((size_t)n_nodes + 1) * sizeof(uint32_t), cudaMemcpyHostToDevice, st), err_buf, err_buf_len, -1);
    CUDA_CHECK_RET(cudaMemcpyAsync(ctx->d_src, h_src, (size_t)n_edges * sizeof(uint32_t), cudaMemcpyHostToDevice, st), err_buf, err_buf_len, -1);
    CUDA_CHECK_RET(cudaMemcpyAsync(ctx->d_edge_attr, h_edge_attr, (size_t)n_edges * 7 * sizeof(float), cudaMemcpyHostToDevice, st), err_buf, err_buf_len, -1);

    // 1. pre_norm: InstanceNorm(60)
    instance_norm_kernel<<<60, 256, 0, st>>>(
        ctx->d_x_in, NULL, ctx->d_pre_norm_w, ctx->d_pre_norm_b, ctx->d_buf_x0, n_nodes, 60, 0);

    // 2. encoder: Linear(60->64) -> IN -> ELU -> Linear(64->64) -> IN -> ELU
    launch_linear(st, ctx->d_buf_x0, ctx->d_enc0_w, NULL, ctx->d_buf_a, n_nodes, 64, 60, 0);
    instance_norm_kernel<<<64, 256, 0, st>>>(
        ctx->d_buf_a, NULL, ctx->d_enc1_w, ctx->d_enc1_b, ctx->d_buf_b, n_nodes, 64, 1);

    launch_linear(st, ctx->d_buf_b, ctx->d_enc3_w, NULL, ctx->d_buf_a, n_nodes, 64, 64, 0);
    instance_norm_kernel<<<64, 256, 0, st>>>(
        ctx->d_buf_a, NULL, ctx->d_enc4_w, ctx->d_enc4_b, ctx->d_buf_b, n_nodes, 64, 1);

    // Store encoder output at JK slot 0 (d_buf_b holds current x)
    int copy_blocks = (n_nodes * 64 + 255) / 256;
    copy_to_jk_kernel<<<copy_blocks, 256, 0, st>>>(ctx->d_buf_b, ctx->d_jk, n_nodes, 0);

    float* cur_x = ctx->d_buf_b;
    float* tmp_out = ctx->d_buf_a;

    // 3. 12 GATv2 blocks
    for (int l = 0; l < 12; ++l) {
        launch_linear(st, cur_x, ctx->d_lin_l_w[l], NULL, ctx->d_x_l, n_nodes, 64, 64, 0);
        launch_linear(st, cur_x, ctx->d_lin_r_w[l], NULL, ctx->d_x_r, n_nodes, 64, 64, 0);

        gatv2_fused_kernel<<<n_nodes, 64, 0, st>>>(
            n_nodes, ctx->d_row_ptr, ctx->d_src, ctx->d_edge_attr,
            ctx->d_x_l, ctx->d_x_r, ctx->d_lin_edge_w_T[l],
            ctx->d_att[l], ctx->d_aggr_w[l], ctx->d_aggr_b[l], tmp_out);

        // norm_out = InstanceNorm(tmp_out); next_x = ELU(cur_x + norm_out)
        // We can write directly back into tmp_out? No, tmp_out is input to IN, so write into d_x_l (free now!) then swap!
        float* next_x = ctx->d_x_l;
        instance_norm_kernel<<<64, 256, 0, st>>>(
            tmp_out, cur_x, ctx->d_norm_w[l], ctx->d_norm_b[l], next_x, n_nodes, 64, 1);

        // Copy next_x to cur_x (or ping-pong) and JK slot l+1
        copy_to_jk_kernel<<<copy_blocks, 256, 0, st>>>(next_x, ctx->d_jk, n_nodes, l + 1);
        CUDA_CHECK_RET(cudaMemcpyAsync(cur_x, next_x, (size_t)n_nodes * 64 * sizeof(float), cudaMemcpyDeviceToDevice, st), err_buf, err_buf_len, -1);
    }

    // 4. 6-layer MLP decoder: 832 -> 256 -> 128 -> 64 -> 32 -> 16 -> 2
    launch_linear(st, ctx->d_jk,   ctx->d_dec_w[0], ctx->d_dec_b[0], ctx->d_dec0,   n_nodes, 256, 832, 1);
    launch_linear(st, ctx->d_dec0, ctx->d_dec_w[1], ctx->d_dec_b[1], ctx->d_dec1,   n_nodes, 128, 256, 1);
    launch_linear(st, ctx->d_dec1, ctx->d_dec_w[2], ctx->d_dec_b[2], ctx->d_buf_a,  n_nodes,  64, 128, 1);
    launch_linear(st, ctx->d_buf_a,ctx->d_dec_w[3], ctx->d_dec_b[3], ctx->d_buf_b,  n_nodes,  32,  64, 1);
    launch_linear(st, ctx->d_buf_b,ctx->d_dec_w[4], ctx->d_dec_b[4], ctx->d_buf_a,  n_nodes,  16,  32, 1);
    launch_linear(st, ctx->d_buf_a,ctx->d_dec_w[5], ctx->d_dec_b[5], ctx->d_logits, n_nodes,   2,  16, 0);

    // 5. Softmax -> probs_pos
    softmax2_kernel<<<(n_nodes + 255) / 256, 256, 0, st>>>(ctx->d_logits, ctx->d_probs, n_nodes);

    if (h_logits_out) {
        CUDA_CHECK_RET(cudaMemcpyAsync(h_logits_out, ctx->d_logits, (size_t)n_nodes * 2 * sizeof(float), cudaMemcpyDeviceToHost, st), err_buf, err_buf_len, -1);
    }
    if (h_probs_out) {
        CUDA_CHECK_RET(cudaMemcpyAsync(h_probs_out, ctx->d_probs, (size_t)n_nodes * sizeof(float), cudaMemcpyDeviceToHost, st), err_buf, err_buf_len, -1);
    }
    CUDA_CHECK_RET(cudaStreamSynchronize(st), err_buf, err_buf_len, -1);
    return 0;
}
