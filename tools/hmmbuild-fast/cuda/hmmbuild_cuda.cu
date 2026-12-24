#include <stdint.h>

extern "C" __global__ void kern_henikoff_weights(
    const uint8_t *cols_cm,
    const float *score_luts,
    float *weights_out,
    int32_t n_match_cols,
    int32_t nseq,
    int32_t k_alpha
) {
    int32_t i = (int32_t)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= nseq) {
        return;
    }
    int32_t lut_stride = k_alpha + 1;
    float acc = 0.0f;
    for (int32_t mk = 0; mk < n_match_cols; ++mk) {
        uint8_t c = cols_cm[(size_t)mk * (size_t)nseq + (size_t)i];
        int32_t idx = (c < (uint8_t)k_alpha) ? (int32_t)c : k_alpha;
        acc += score_luts[(size_t)mk * (size_t)lut_stride + (size_t)idx];
    }
    weights_out[i] = acc;
}

extern "C" __global__ void kern_viterbi_batch(
    int32_t m_len,
    int32_t k_alpha,
    int32_t n_seqs,
    const uint8_t *seq_data,
    const int32_t *seq_offsets,
    const int32_t *seq_lengths,
    const float *t_mm,
    const float *t_im,
    const float *t_dm,
    const float *t_mi,
    const float *t_ii,
    const float *t_md,
    const float *t_dd,
    const float *emit_m,
    const float *emit_i,
    float entry_bias,
    float *workspace,
    float *scores_out,
    int32_t *end_i_out,
    int32_t *end_k_out
) {
    int32_t s = (int32_t)(blockIdx.x * blockDim.x + threadIdx.x);
    if (s >= n_seqs) {
        return;
    }

    int32_t stride = m_len + 1;
    int32_t len = seq_lengths[s];
    int32_t off = seq_offsets[s];
    const float NEG_INF = -1.0e20f;

    if (len <= 0 || m_len <= 0) {
        scores_out[s] = 0.0f;
        end_i_out[s] = 0;
        end_k_out[s] = 1;
        return;
    }

    /* Coalesced layout: 6 buffers of size (stride * n_seqs) */
    size_t plane = (size_t)stride * (size_t)n_seqs;
    float *m_prev = workspace + 0 * plane;
    float *i_prev = workspace + 1 * plane;
    float *d_prev = workspace + 2 * plane;
    float *m_curr = workspace + 3 * plane;
    float *i_curr = workspace + 4 * plane;
    float *d_curr = workspace + 5 * plane;

    for (int32_t k = 0; k <= m_len; ++k) {
        size_t pos = (size_t)k * (size_t)n_seqs + (size_t)s;
        m_prev[pos] = NEG_INF;
        i_prev[pos] = NEG_INF;
        d_prev[pos] = NEG_INF;
    }

    float best_score = NEG_INF;
    int32_t best_i = 0;
    int32_t best_k = 1;

    for (int32_t i = 1; i <= len; ++i) {
        uint8_t c = seq_data[off + i - 1];
        int32_t a = (c < (uint8_t)k_alpha) ? (int32_t)c : k_alpha;
        const float *em = emit_m + (size_t)a * (size_t)stride;
        const float *ei = emit_i + (size_t)a * (size_t)stride;

        m_curr[(size_t)s] = NEG_INF;
        i_curr[(size_t)s] = NEG_INF;
        d_curr[(size_t)s] = NEG_INF;

        for (int32_t k = 1; k <= m_len; ++k) {
            size_t pk_prev = (size_t)(k - 1) * (size_t)n_seqs + (size_t)s;
            size_t pk = (size_t)k * (size_t)n_seqs + (size_t)s;

            float sm = m_prev[pk_prev] + t_mm[k - 1];
            float si = i_prev[pk_prev] + t_im[k - 1];
            float sd = d_prev[pk_prev] + t_dm[k - 1];
            float best = sm;
            if (si > best) best = si;
            if (sd > best) best = sd;
            if (entry_bias > best) best = entry_bias;
            float mc = best + em[k];
            m_curr[pk] = mc;

            float im = m_prev[pk] + t_mi[k];
            float ii = i_prev[pk] + t_ii[k];
            float ic = ((ii > im) ? ii : im) + ei[k];
            i_curr[pk] = ic;

            float dc = NEG_INF;
            if (k >= 2) {
                float dm = m_curr[pk_prev] + t_md[k - 1];
                float dd = d_curr[pk_prev] + t_dd[k - 1];
                dc = (dd > dm) ? dd : dm;
            }
            d_curr[pk] = dc;

            if (mc > best_score) {
                best_score = mc;
                best_i = i;
                best_k = k;
            }
        }

        float *tmp;
        tmp = m_prev; m_prev = m_curr; m_curr = tmp;
        tmp = i_prev; i_prev = i_curr; i_curr = tmp;
        tmp = d_prev; d_prev = d_curr; d_curr = tmp;
    }

    scores_out[s] = (best_score <= NEG_INF * 0.5f) ? 0.0f : best_score;
    end_i_out[s] = best_i;
    end_k_out[s] = best_k;
}
