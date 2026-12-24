#include <stdint.h>

__device__ __forceinline__ uint8_t d_sat_add_u8(uint8_t a, uint8_t b) {
    uint32_t s = (uint32_t)a + (uint32_t)b;
    return (s > 255u) ? (uint8_t)255u : (uint8_t)s;
}

__device__ __forceinline__ uint8_t d_sat_sub_u8(uint8_t a, uint8_t b) {
    return (a > b) ? (uint8_t)(a - b) : (uint8_t)0u;
}

extern "C" __global__ void kern_msv_u8_batch(
    const uint8_t *__restrict__ seqs_flat,
    const uint64_t *__restrict__ offsets,
    int32_t n_targets,
    const uint8_t *__restrict__ emit_u8,
    int32_t m_len,
    int32_t k_alpha,
    uint8_t bias_b,
    uint8_t tbm_b,
    uint8_t tec_b,
    uint8_t *__restrict__ work_pool,
    int32_t work_stride,
    uint8_t *__restrict__ out_scores
) {
    int32_t tid = (int32_t)(blockIdx.x * blockDim.x + threadIdx.x);
    int32_t n_threads = (int32_t)(gridDim.x * blockDim.x);
    if (m_len <= 0) {
        for (int32_t idx = tid; idx < n_targets; idx += n_threads) {
            out_scores[idx] = 0u;
        }
        return;
    }

    uint8_t *slot = work_pool + (size_t)tid * (size_t)work_stride;
    int32_t half = m_len + 1;

    for (int32_t idx = tid; idx < n_targets; idx += n_threads) {
        uint64_t s = offsets[idx];
        uint64_t e = offsets[idx + 1];
        int32_t seq_len = (int32_t)(e - s);
        if (seq_len <= 0) {
            out_scores[idx] = 0u;
            continue;
        }

        const uint8_t *seq = seqs_flat + s;
        uint8_t *prev = slot;
        uint8_t *curr = slot + half;

        for (int32_t j = 0; j < half; ++j) {
            prev[j] = 0u;
        }
        curr[0] = 0u;

        uint8_t best = 0u;
        for (int32_t t = 0; t < seq_len; ++t) {
            uint8_t a = seq[t];
            if (a > (uint8_t)k_alpha) {
                a = (uint8_t)k_alpha;
            }
            const uint8_t *row = emit_u8 + (size_t)a * (size_t)m_len;

            for (int32_t i = 0; i < m_len; ++i) {
                uint8_t sv = d_sat_add_u8(d_sat_sub_u8(prev[i], bias_b), row[i]);
                curr[i + 1] = sv;
                if (sv > best) {
                    best = sv;
                }
            }
            if (best == 255u) {
                break;
            }
            uint8_t *tmp = prev;
            prev = curr;
            curr = tmp;
            curr[0] = 0u;
        }
        out_scores[idx] = best;
    }
}

__device__ __forceinline__ int32_t d_max2(int32_t a, int32_t b) { return a > b ? a : b; }
__device__ __forceinline__ int32_t d_max3(int32_t a, int32_t b, int32_t c) { return d_max2(d_max2(a, b), c); }

extern "C" __global__ void kern_viterbi_i32_batch(
    const uint8_t *__restrict__ seqs_flat,
    const uint64_t *__restrict__ offsets,
    const int32_t *__restrict__ cand_indices,
    int32_t n_cands,
    const int32_t *__restrict__ emit_i32,
    int32_t m_len,
    int32_t k_alpha,
    int32_t gap_open,
    int32_t gap_ext,
    int32_t *__restrict__ work_pool,
    int32_t work_stride_i32,
    int32_t *__restrict__ out_scores,
    int32_t *__restrict__ out_end_m,
    int32_t *__restrict__ out_end_t
) {
    int32_t tid = (int32_t)(blockIdx.x * blockDim.x + threadIdx.x);
    int32_t n_threads = (int32_t)(gridDim.x * blockDim.x);
    const int32_t NEG_INF = -1000000000;
    int32_t row_len = m_len + 1;
    int32_t go_ext = gap_open + gap_ext;

    int32_t *slot = work_pool + (size_t)tid * (size_t)work_stride_i32;

    for (int32_t ci = tid; ci < n_cands; ci += n_threads) {
        int32_t idx = cand_indices[ci];
        uint64_t s = offsets[idx];
        uint64_t e = offsets[idx + 1];
        int32_t seq_len = (int32_t)(e - s);
        if (m_len <= 0 || seq_len <= 0) {
            out_scores[ci] = 0;
            out_end_m[ci] = 0;
            out_end_t[ci] = 0;
            continue;
        }
        const uint8_t *seq = seqs_flat + s;
        int32_t *m_prev = slot;
        int32_t *m_curr = slot + row_len;
        int32_t *i_prev = slot + 2 * row_len;
        int32_t *i_curr = slot + 3 * row_len;

        for (int32_t j = 0; j < row_len; ++j) {
            m_prev[j] = 0;
            i_prev[j] = NEG_INF;
        }

        int32_t best = 0;
        int32_t best_m = 0;
        int32_t best_t = 0;

        for (int32_t t = 0; t < seq_len; ++t) {
            uint8_t a = seq[t];
            if (a > (uint8_t)k_alpha) {
                a = (uint8_t)k_alpha;
            }
            const int32_t *row = emit_i32 + (size_t)a * (size_t)m_len;
            m_curr[0] = 0;
            i_curr[0] = NEG_INF;
            int32_t d_val = NEG_INF;

            for (int32_t j = 1; j <= m_len; ++j) {
                int32_t iv = d_max2(m_prev[j] - go_ext, i_prev[j] - gap_ext);
                i_curr[j] = iv;
                d_val = d_max2(m_curr[j - 1] - go_ext, d_val - gap_ext);
                int32_t diag = d_max3(m_prev[j - 1], i_prev[j - 1], 0);
                int32_t sc = d_max3(diag + row[j - 1], iv, d_val);
                if (sc < 0) sc = 0;
                m_curr[j] = sc;
                if (sc > best) {
                    best = sc;
                    best_m = j;
                    best_t = t + 1;
                }
            }
            int32_t *tp = m_prev; m_prev = m_curr; m_curr = tp;
            tp = i_prev; i_prev = i_curr; i_curr = tp;
        }

        out_scores[ci] = best;
        out_end_m[ci] = best_m;
        out_end_t[ci] = best_t;
    }
}
