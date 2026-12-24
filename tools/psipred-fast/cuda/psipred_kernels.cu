#include <stdint.h>

#define S1_FEAT_DIM   41
#define S1_NUM_IN     1435
#define S1_CONV_K     369
#define S1_NUM_CONV   1215
#define S1_SPLIT_K    1172
#define S1_NUM_HID    40
#define S1_NUM_OUT    3

#define S2_WIN_HALF   7
#define S2_NUM_IN     64
#define S2_NUM_HID    25
#define S2_NUM_OUT    3

#define L1_BM 64
#define L1_BN 64
#define L1_TK 32

extern "C" {

/* Stage-1 Layer 1 (Part 1: k in [0, 1172), reads feat_slab only).
 * Grid: (ceil(n_res / 64), ceil(1172 / 64)), Block: 256 threads (16x16 -> 4x4 outputs/thread).
 * Zero integer divisions in inner loop; exact IEEE-754 non-FMA parity (__fadd_rn + __fmul_rn).
 */
__global__ void psipred_s1_layer1_part1(
    const float * __restrict__ feat_slab,
    const uint32_t * __restrict__ res_feat_row,
    uint32_t n_res,
    const float * __restrict__ w1,
    const float * __restrict__ b1,
    float * __restrict__ h1_out
) {
    const int tid = threadIdx.x;
    const int r_base = blockIdx.x * L1_BM;
    const int k_base = blockIdx.y * L1_BN;
    if (k_base >= S1_SPLIT_K) return;

    const int off_min = (k_base * 41) / 45;
    const int k_last = (k_base + L1_BN - 1 < S1_SPLIT_K) ? (k_base + L1_BN - 1) : (S1_SPLIT_K - 1);
    const int off_max = (k_last * 41) / 45;

    __shared__ float x_smem[L1_BM][96];
    __shared__ float w_smem[L1_BN][L1_TK + 1];
    __shared__ uint32_t row_off_smem[L1_BM];

    if (tid < L1_BM) {
        int r = r_base + tid;
        row_off_smem[tid] = (r < (int)n_res) ? (res_feat_row[r] * S1_FEAT_DIM) : 0u;
    }
    __syncthreads();

    const int ty = tid >> 4;   /* 0..15 -> 4 residues: ty + {0,16,32,48} */
    const int tx = tid & 15;   /* 0..15 -> 4 neurons:  tx + {0,16,32,48} */

    const int kk[4] = { k_base + tx, k_base + tx + 16, k_base + tx + 32, k_base + tx + 48 };
    const int dd[4] = {
        (kk[0] < S1_SPLIT_K) ? (((kk[0] * 41) / 45) - off_min) : 0,
        (kk[1] < S1_SPLIT_K) ? (((kk[1] * 41) / 45) - off_min) : 0,
        (kk[2] < S1_SPLIT_K) ? (((kk[2] * 41) / 45) - off_min) : 0,
        (kk[3] < S1_SPLIT_K) ? (((kk[3] * 41) / 45) - off_min) : 0
    };

    float acc[4][4];
    #pragma unroll
    for (int n = 0; n < 4; ++n) {
        float bv = (kk[n] < S1_SPLIT_K) ? b1[kk[n]] : 0.0f;
        acc[0][n] = bv;
        acc[1][n] = bv;
        acc[2][n] = bv;
        acc[3][n] = bv;
    }

    for (int j0 = 0; j0 < S1_CONV_K; j0 += L1_TK) {
        int tk = S1_CONV_K - j0;
        if (tk > L1_TK) tk = L1_TK;
        int cur_span = tk + (off_max - off_min);

        /* Coalesced X tile load [64][cur_span] with zero integer division */
        #pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            int mr = ty + (rr << 4);
            int r = r_base + mr;
            uint32_t roff = row_off_smem[mr];
            for (int c = tx; c < cur_span; c += 16) {
                int f = off_min + j0 + c;
                x_smem[mr][c] = (r < (int)n_res && f < S1_NUM_IN)
                    ? __ldg(&feat_slab[(size_t)roff + (size_t)f])
                    : 0.0f;
            }
        }

        /* Coalesced W tile load [64][tk] with zero integer division */
        #pragma unroll
        for (int nn = 0; nn < 4; ++nn) {
            int nk = ty + (nn << 4);
            int gk = k_base + nk;
            for (int c = tx; c < tk; c += 16) {
                w_smem[nk][c] = (gk < S1_SPLIT_K)
                    ? __ldg(&w1[(size_t)gk * S1_CONV_K + (size_t)(j0 + c)])
                    : 0.0f;
            }
        }
        __syncthreads();

        for (int t = 0; t < tk; ++t) {
            float wv0 = w_smem[tx +  0][t];
            float wv1 = w_smem[tx + 16][t];
            float wv2 = w_smem[tx + 32][t];
            float wv3 = w_smem[tx + 48][t];

            int c0 = t + dd[0];
            int c1 = t + dd[1];
            int c2 = t + dd[2];
            int c3 = t + dd[3];

            #pragma unroll
            for (int rr = 0; rr < 4; ++rr) {
                int mr = ty + (rr << 4);
                acc[rr][0] = __fadd_rn(acc[rr][0], __fmul_rn(x_smem[mr][c0], wv0));
                acc[rr][1] = __fadd_rn(acc[rr][1], __fmul_rn(x_smem[mr][c1], wv1));
                acc[rr][2] = __fadd_rn(acc[rr][2], __fmul_rn(x_smem[mr][c2], wv2));
                acc[rr][3] = __fadd_rn(acc[rr][3], __fmul_rn(x_smem[mr][c3], wv3));
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int n = 0; n < 4; ++n) {
        if (kk[n] < S1_SPLIT_K) {
            #pragma unroll
            for (int rr = 0; rr < 4; ++rr) {
                int r = r_base + ty + (rr << 4);
                if (r < (int)n_res) {
                    float v = acc[rr][n];
                    h1_out[(size_t)r * S1_NUM_CONV + kk[n]] = (v > 0.0f) ? v : 0.0f;
                }
            }
        }
    }
}

/* Stage-1 Layer 1 (Part 2: k in [1172, 1215), reads feat_slab for < 1435 and h1[0..40] for >= 1435).
 * Grid: (ceil(n_res / 64), 1), Block: 256 threads.
 */
__global__ void psipred_s1_layer1_part2(
    const float * __restrict__ feat_slab,
    const uint32_t * __restrict__ res_feat_row,
    uint32_t n_res,
    const float * __restrict__ w1,
    const float * __restrict__ b1,
    float * __restrict__ h1_io
) {
    const int tid = threadIdx.x;
    const int r_base = blockIdx.x * L1_BM;
    const int k_base = S1_SPLIT_K + blockIdx.y * L1_BN;
    if (k_base >= S1_NUM_CONV) return;

    const int off_min = (k_base * 41) / 45;
    const int k_last = (k_base + L1_BN - 1 < S1_NUM_CONV) ? (k_base + L1_BN - 1) : (S1_NUM_CONV - 1);
    const int off_max = (k_last * 41) / 45;

    __shared__ float x_smem[L1_BM][96];
    __shared__ float w_smem[L1_BN][L1_TK + 1];
    __shared__ uint32_t row_off_smem[L1_BM];

    if (tid < L1_BM) {
        int r = r_base + tid;
        row_off_smem[tid] = (r < (int)n_res) ? (res_feat_row[r] * S1_FEAT_DIM) : 0u;
    }
    __syncthreads();

    const int ty = tid >> 4;
    const int tx = tid & 15;

    const int kk[4] = { k_base + tx, k_base + tx + 16, k_base + tx + 32, k_base + tx + 48 };
    const int dd[4] = {
        (kk[0] < S1_NUM_CONV) ? (((kk[0] * 41) / 45) - off_min) : 0,
        (kk[1] < S1_NUM_CONV) ? (((kk[1] * 41) / 45) - off_min) : 0,
        (kk[2] < S1_NUM_CONV) ? (((kk[2] * 41) / 45) - off_min) : 0,
        (kk[3] < S1_NUM_CONV) ? (((kk[3] * 41) / 45) - off_min) : 0
    };

    float acc[4][4];
    #pragma unroll
    for (int n = 0; n < 4; ++n) {
        float bv = (kk[n] < S1_NUM_CONV) ? b1[kk[n]] : 0.0f;
        acc[0][n] = bv;
        acc[1][n] = bv;
        acc[2][n] = bv;
        acc[3][n] = bv;
    }

    for (int j0 = 0; j0 < S1_CONV_K; j0 += L1_TK) {
        int tk = S1_CONV_K - j0;
        if (tk > L1_TK) tk = L1_TK;
        int cur_span = tk + (off_max - off_min);

        #pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            int mr = ty + (rr << 4);
            int r = r_base + mr;
            uint32_t roff = row_off_smem[mr];
            for (int c = tx; c < cur_span; c += 16) {
                int f = off_min + j0 + c;
                float v = 0.0f;
                if (r < (int)n_res) {
                    if (f < S1_NUM_IN) {
                        v = __ldg(&feat_slab[(size_t)roff + (size_t)f]);
                    } else if (f < S1_NUM_IN + 40) {
                        v = h1_io[(size_t)r * S1_NUM_CONV + (size_t)(f - S1_NUM_IN)];
                    }
                }
                x_smem[mr][c] = v;
            }
        }

        #pragma unroll
        for (int nn = 0; nn < 4; ++nn) {
            int nk = ty + (nn << 4);
            int gk = k_base + nk;
            for (int c = tx; c < tk; c += 16) {
                w_smem[nk][c] = (gk < S1_NUM_CONV)
                    ? __ldg(&w1[(size_t)gk * S1_CONV_K + (size_t)(j0 + c)])
                    : 0.0f;
            }
        }
        __syncthreads();

        for (int t = 0; t < tk; ++t) {
            float wv0 = w_smem[tx +  0][t];
            float wv1 = w_smem[tx + 16][t];
            float wv2 = w_smem[tx + 32][t];
            float wv3 = w_smem[tx + 48][t];

            int c0 = t + dd[0];
            int c1 = t + dd[1];
            int c2 = t + dd[2];
            int c3 = t + dd[3];

            #pragma unroll
            for (int rr = 0; rr < 4; ++rr) {
                int mr = ty + (rr << 4);
                acc[rr][0] = __fadd_rn(acc[rr][0], __fmul_rn(x_smem[mr][c0], wv0));
                acc[rr][1] = __fadd_rn(acc[rr][1], __fmul_rn(x_smem[mr][c1], wv1));
                acc[rr][2] = __fadd_rn(acc[rr][2], __fmul_rn(x_smem[mr][c2], wv2));
                acc[rr][3] = __fadd_rn(acc[rr][3], __fmul_rn(x_smem[mr][c3], wv3));
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int n = 0; n < 4; ++n) {
        if (kk[n] < S1_NUM_CONV) {
            #pragma unroll
            for (int rr = 0; rr < 4; ++rr) {
                int r = r_base + ty + (rr << 4);
                if (r < (int)n_res) {
                    float v = acc[rr][n];
                    h1_io[(size_t)r * S1_NUM_CONV + kk[n]] = (v > 0.0f) ? v : 0.0f;
                }
            }
        }
    }
}

/* Fused Stage-1 Layer 2 (1215 -> 40 ReLU) + Layer 3 (40 -> 3 sigmoid) + ensemble accumulation.
 * Grid: (ceil(n_res / 64)), Block: 256 threads. Zero integer divisions in inner loop.
 */
__global__ void psipred_s1_layer23_accum(
    const float * __restrict__ h1_in,
    uint32_t n_res,
    const float * __restrict__ w2,
    const float * __restrict__ b2,
    const float * __restrict__ w3,
    const float * __restrict__ b3,
    float * __restrict__ avout,
    float * __restrict__ confsum,
    int is_first_model,
    int is_last_model
) {
    const int tid = threadIdx.x;
    const int r_base = blockIdx.x * L1_BM;

    __shared__ float h1_smem[L1_BM][33];
    __shared__ float w2_smem[S1_NUM_HID][33];
    __shared__ float h2_smem[L1_BM][S1_NUM_HID + 1];

    const int ty = tid >> 4;
    const int tx = tid & 15;
    const int h0 = tx;
    const int h1 = tx + 16;
    const int h2 = tx + 32;

    float a00 = b2[h0], a10 = a00, a20 = a00, a30 = a00;
    float a01 = b2[h1], a11 = a01, a21 = a01, a31 = a01;
    float a02 = (h2 < S1_NUM_HID) ? b2[h2] : 0.0f;
    float a12 = a02, a22 = a02, a32 = a02;

    for (int k0 = 0; k0 < S1_NUM_CONV; k0 += 32) {
        int tk = S1_NUM_CONV - k0;
        if (tk > 32) tk = 32;

        #pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            int mr = ty + (rr << 4);
            int r = r_base + mr;
            for (int c = tx; c < tk; c += 16) {
                h1_smem[mr][c] = (r < (int)n_res)
                    ? h1_in[(size_t)r * S1_NUM_CONV + (size_t)(k0 + c)]
                    : 0.0f;
            }
        }
        #pragma unroll
        for (int nn = 0; nn < 3; ++nn) {
            int hh = ty + (nn << 4);
            if (hh < S1_NUM_HID) {
                for (int c = tx; c < tk; c += 16) {
                    w2_smem[hh][c] = __ldg(&w2[(size_t)hh * S1_NUM_CONV + (size_t)(k0 + c)]);
                }
            }
        }
        __syncthreads();

        for (int t = 0; t < tk; ++t) {
            float x0 = h1_smem[ty +  0][t];
            float x1 = h1_smem[ty + 16][t];
            float x2 = h1_smem[ty + 32][t];
            float x3 = h1_smem[ty + 48][t];

            float wv0 = w2_smem[h0][t];
            a00 = __fadd_rn(a00, __fmul_rn(x0, wv0));
            a10 = __fadd_rn(a10, __fmul_rn(x1, wv0));
            a20 = __fadd_rn(a20, __fmul_rn(x2, wv0));
            a30 = __fadd_rn(a30, __fmul_rn(x3, wv0));

            float wv1 = w2_smem[h1][t];
            a01 = __fadd_rn(a01, __fmul_rn(x0, wv1));
            a11 = __fadd_rn(a11, __fmul_rn(x1, wv1));
            a21 = __fadd_rn(a21, __fmul_rn(x2, wv1));
            a31 = __fadd_rn(a31, __fmul_rn(x3, wv1));

            if (h2 < S1_NUM_HID) {
                float wv2 = w2_smem[h2][t];
                a02 = __fadd_rn(a02, __fmul_rn(x0, wv2));
                a12 = __fadd_rn(a12, __fmul_rn(x1, wv2));
                a22 = __fadd_rn(a22, __fmul_rn(x2, wv2));
                a32 = __fadd_rn(a32, __fmul_rn(x3, wv2));
            }
        }
        __syncthreads();
    }

    h2_smem[ty +  0][h0] = (a00 > 0.0f) ? a00 : 0.0f;
    h2_smem[ty + 16][h0] = (a10 > 0.0f) ? a10 : 0.0f;
    h2_smem[ty + 32][h0] = (a20 > 0.0f) ? a20 : 0.0f;
    h2_smem[ty + 48][h0] = (a30 > 0.0f) ? a30 : 0.0f;

    h2_smem[ty +  0][h1] = (a01 > 0.0f) ? a01 : 0.0f;
    h2_smem[ty + 16][h1] = (a11 > 0.0f) ? a11 : 0.0f;
    h2_smem[ty + 32][h1] = (a21 > 0.0f) ? a21 : 0.0f;
    h2_smem[ty + 48][h1] = (a31 > 0.0f) ? a31 : 0.0f;

    if (h2 < S1_NUM_HID) {
        h2_smem[ty +  0][h2] = (a02 > 0.0f) ? a02 : 0.0f;
        h2_smem[ty + 16][h2] = (a12 > 0.0f) ? a12 : 0.0f;
        h2_smem[ty + 32][h2] = (a22 > 0.0f) ? a22 : 0.0f;
        h2_smem[ty + 48][h2] = (a32 > 0.0f) ? a32 : 0.0f;
    }
    __syncthreads();

    if (tid < L1_BM) {
        int r = r_base + tid;
        if (r < (int)n_res) {
            float z0 = b3[0];
            float z1 = b3[1];
            float z2 = b3[2];
            for (int h = 0; h < S1_NUM_HID; ++h) {
                float x = h2_smem[tid][h];
                z0 = __fadd_rn(z0, __fmul_rn(x, w3[0 * S1_NUM_HID + h]));
                z1 = __fadd_rn(z1, __fmul_rn(x, w3[1 * S1_NUM_HID + h]));
                z2 = __fadd_rn(z2, __fmul_rn(x, w3[2 * S1_NUM_HID + h]));
            }
            float o0 = 1.0f / (1.0f + expf(-z0));
            float o1 = 1.0f / (1.0f + expf(-z1));
            float o2 = 1.0f / (1.0f + expf(-z2));

            double mx = (o0 > o1) ? ((o0 > o2) ? (double)o0 : (double)o2) : ((o1 > o2) ? (double)o1 : (double)o2);
            double mn = (o0 < o1) ? ((o0 < o2) ? (double)o0 : (double)o2) : ((o1 < o2) ? (double)o1 : (double)o2);
            float conf = (float)(2.0 * mx + mn - (double)o0 - (double)o1 - (double)o2);

            float s0 = is_first_model ? 0.0f : avout[(size_t)r * 3 + 0];
            float s1 = is_first_model ? 0.0f : avout[(size_t)r * 3 + 1];
            float s2 = is_first_model ? 0.0f : avout[(size_t)r * 3 + 2];
            float cs = is_first_model ? 0.0f : confsum[r];

            s0 = __fadd_rn(s0, __fmul_rn(conf, o0));
            s1 = __fadd_rn(s1, __fmul_rn(conf, o1));
            s2 = __fadd_rn(s2, __fmul_rn(conf, o2));
            cs = __fadd_rn(cs, conf);

            if (is_last_model) {
                avout[(size_t)r * 3 + 0] = s0 / cs;
                avout[(size_t)r * 3 + 1] = s1 / cs;
                avout[(size_t)r * 3 + 2] = s2 / cs;
            } else {
                avout[(size_t)r * 3 + 0] = s0;
                avout[(size_t)r * 3 + 1] = s1;
                avout[(size_t)r * 3 + 2] = s2;
                confsum[r] = cs;
            }
        }
    }
}

/* Stage-2 single iteration across n_seqs sequences (1 block per sequence, 128 threads). */
__global__ void psipred_s2_iter_kernel(
    const float * __restrict__ in_probs,
    const uint32_t * __restrict__ seq_offsets,
    uint32_t n_seqs,
    const float * __restrict__ w1,
    const float * __restrict__ b1,
    const float * __restrict__ w2,
    const float * __restrict__ b2,
    float * __restrict__ out_probs
) {
    uint32_t s = blockIdx.x;
    if (s >= n_seqs) return;
    int tid = threadIdx.x;

    uint32_t start = seq_offsets[s];
    uint32_t end = seq_offsets[s + 1];
    int seqlen = (int)(end - start);
    if (seqlen <= 0) return;

    __shared__ float av_s[3];
    if (tid == 0) {
        float sc = 0.0f, sh = 0.0f, se = 0.0f;
        for (int i = 0; i < seqlen; ++i) {
            sc = __fadd_rn(sc, in_probs[(size_t)(start + i) * 3 + 0]);
            sh = __fadd_rn(sh, in_probs[(size_t)(start + i) * 3 + 1]);
            se = __fadd_rn(se, in_probs[(size_t)(start + i) * 3 + 2]);
        }
        av_s[0] = sc / (float)seqlen;
        av_s[1] = sh / (float)seqlen;
        av_s[2] = se / (float)seqlen;
    }
    __syncthreads();

    float av_c = av_s[0];
    float av_h = av_s[1];
    float av_e = av_s[2];
    float log_len = (float)log((double)seqlen);

    for (int winpos = tid; winpos < seqlen; winpos += blockDim.x) {
        float inp[S2_NUM_IN];
        for (int wj = 0; wj < 15; ++wj) {
            int pos = winpos + (wj - S2_WIN_HALF);
            int fb = wj * 4;
            if (pos >= 0 && pos < seqlen) {
                size_t idx = (size_t)(start + pos) * 3;
                inp[fb + 0] = in_probs[idx + 0];
                inp[fb + 1] = in_probs[idx + 1];
                inp[fb + 2] = in_probs[idx + 2];
                inp[fb + 3] = 0.0f;
            } else {
                inp[fb + 0] = 0.0f;
                inp[fb + 1] = 0.0f;
                inp[fb + 2] = 0.0f;
                inp[fb + 3] = 1.0f;
            }
        }
        inp[60] = av_c;
        inp[61] = av_h;
        inp[62] = av_e;
        inp[63] = log_len;

        float hid[S2_NUM_HID];
        for (int h = 0; h < S2_NUM_HID; ++h) {
            float acc = b1[h];
            const float *wh = w1 + (size_t)h * S2_NUM_IN;
            for (int j = 0; j < S2_NUM_IN; ++j) {
                acc = __fadd_rn(acc, __fmul_rn(inp[j], __ldg(&wh[j])));
            }
            hid[h] = (acc > 0.0f) ? acc : 0.0f;
        }

        for (int o = 0; o < S2_NUM_OUT; ++o) {
            float acc = b2[o];
            const float *wo = w2 + (size_t)o * S2_NUM_HID;
            for (int h = 0; h < S2_NUM_HID; ++h) {
                acc = __fadd_rn(acc, __fmul_rn(hid[h], __ldg(&wo[h])));
            }
            out_probs[(size_t)(start + winpos) * 3 + o] = 1.0f / (1.0f + expf(-acc));
        }
    }
}

} /* extern "C" */
