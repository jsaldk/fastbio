#include "plmc_cpu_kernels.h"

#include <immintrin.h>
#include <math.h>
#include <string.h>

static inline int avx2_eq_u8(const uint8_t *a, const uint8_t *b, int n_sites) {
    int n = 0;
    int id = 0;
    for (; n + 32 <= n_sites; n += 32) {
        __m256i va = _mm256_loadu_si256((const __m256i *)(a + n));
        __m256i vb = _mm256_loadu_si256((const __m256i *)(b + n));
        uint32_t m = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(va, vb));
        id += __builtin_popcount(m);
    }
    for (; n < n_sites; ++n) {
        id += (a[n] == b[n]);
    }
    return id;
}

void plmc_avx2_reweight_rows_u8(
    const uint8_t *seqs_pad,
    int n_seqs,
    int stride_bytes,
    int n_sites,
    int s_start,
    int s_end,
    int cutoff_int,
    uint32_t *local_counts
) {
    int s = s_start;
    int n_vec = n_sites & ~31;
    /* 4-row unrolled outer loop to amortize loading row_t 4x */
    for (; s + 4 <= s_end; s += 4) {
        const uint8_t *r0 = seqs_pad + (size_t)(s + 0) * (size_t)stride_bytes;
        const uint8_t *r1 = seqs_pad + (size_t)(s + 1) * (size_t)stride_bytes;
        const uint8_t *r2 = seqs_pad + (size_t)(s + 2) * (size_t)stride_bytes;
        const uint8_t *r3 = seqs_pad + (size_t)(s + 3) * (size_t)stride_bytes;
        uint32_t c0 = 0, c1 = 0, c2 = 0, c3 = 0;

        /* Within-group pairs among s..s+3 */
        if (avx2_eq_u8(r0, r1, n_sites) >= cutoff_int) { c0++; c1++; }
        if (avx2_eq_u8(r0, r2, n_sites) >= cutoff_int) { c0++; c2++; }
        if (avx2_eq_u8(r0, r3, n_sites) >= cutoff_int) { c0++; c3++; }
        if (avx2_eq_u8(r1, r2, n_sites) >= cutoff_int) { c1++; c2++; }
        if (avx2_eq_u8(r1, r3, n_sites) >= cutoff_int) { c1++; c3++; }
        if (avx2_eq_u8(r2, r3, n_sites) >= cutoff_int) { c2++; c3++; }

        for (int t = s + 4; t < n_seqs; ++t) {
            const uint8_t *rt = seqs_pad + (size_t)t * (size_t)stride_bytes;
            int id0 = 0, id1 = 0, id2 = 0, id3 = 0;
            for (int n = 0; n < n_vec; n += 32) {
                __m256i vt = _mm256_loadu_si256((const __m256i *)(rt + n));
                __m256i v0 = _mm256_loadu_si256((const __m256i *)(r0 + n));
                __m256i v1 = _mm256_loadu_si256((const __m256i *)(r1 + n));
                __m256i v2 = _mm256_loadu_si256((const __m256i *)(r2 + n));
                __m256i v3 = _mm256_loadu_si256((const __m256i *)(r3 + n));
                id0 += __builtin_popcount((uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(v0, vt)));
                id1 += __builtin_popcount((uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(v1, vt)));
                id2 += __builtin_popcount((uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(v2, vt)));
                id3 += __builtin_popcount((uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(v3, vt)));
            }
            for (int n = n_vec; n < n_sites; ++n) {
                uint8_t bt = rt[n];
                id0 += (r0[n] == bt);
                id1 += (r1[n] == bt);
                id2 += (r2[n] == bt);
                id3 += (r3[n] == bt);
            }
            uint32_t ct = 0;
            if (id0 >= cutoff_int) { c0++; ct++; }
            if (id1 >= cutoff_int) { c1++; ct++; }
            if (id2 >= cutoff_int) { c2++; ct++; }
            if (id3 >= cutoff_int) { c3++; ct++; }
            local_counts[t] += ct;
        }
        local_counts[s + 0] += c0;
        local_counts[s + 1] += c1;
        local_counts[s + 2] += c2;
        local_counts[s + 3] += c3;
    }
    for (; s < s_end; ++s) {
        const uint8_t *rs = seqs_pad + (size_t)s * (size_t)stride_bytes;
        uint32_t cs = 0;
        for (int t = s + 1; t < n_seqs; ++t) {
            const uint8_t *rt = seqs_pad + (size_t)t * (size_t)stride_bytes;
            if (avx2_eq_u8(rs, rt, n_sites) >= cutoff_int) {
                cs++;
                local_counts[t]++;
            }
        }
        local_counts[s] += cs;
    }
}

static inline void avx2_add_f64_vec(double *dst, const double *src, int q_pad) {
    int a = 0;
    for (; a + 4 <= q_pad; a += 4) {
        __m256d vd = _mm256_loadu_pd(dst + a);
        __m256d vs = _mm256_loadu_pd(src + a);
        _mm256_storeu_pd(dst + a, _mm256_add_pd(vd, vs));
    }
    for (; a < q_pad; ++a) dst[a] += src[a];
}

static inline void avx2_add_f32_vec(float *dst, const float *src, int q_pad) {
    int a = 0;
    for (; a + 8 <= q_pad; a += 8) {
        __m256 vd = _mm256_loadu_ps(dst + a);
        __m256 vs = _mm256_loadu_ps(src + a);
        _mm256_storeu_ps(dst + a, _mm256_add_ps(vd, vs));
    }
    for (; a < q_pad; ++a) dst[a] += src[a];
}

double plmc_avx2_site_eval_f64(
    int site_i, int n_sites, int n_seqs, int q, int q_pad, int gap_reduce,
    const uint8_t *seq_t, const double *weights, const double *h_i,
    const double *w_i, double *d_i, double *dh_i, double *scratch_h
) {
    const int S_BATCH = 256;
    const int J_BLK = 16;
    int active_s[256];
    uint8_t active_si[256];
    double site_fx = 0.0;
    const uint8_t *seq_i = seq_t + (size_t)site_i * (size_t)n_seqs;
    const size_t j_stride = (size_t)q * (size_t)q_pad;
    const int fast_q24 = (q_pad == 24);

    for (int s0 = 0; s0 < n_seqs; s0 += S_BATCH) {
        int s1 = s0 + S_BATCH;
        if (s1 > n_seqs) s1 = n_seqs;
        int n_act = 0;
        for (int s = s0; s < s1; ++s) {
            uint8_t si = seq_i[s];
            if (gap_reduce && si >= (uint8_t)q) continue;
            active_s[n_act] = s;
            active_si[n_act] = si;
            double *hu = scratch_h + (size_t)n_act * (size_t)q_pad;
            for (int a = 0; a < q; ++a) hu[a] = h_i[a];
            for (int a = q; a < q_pad; ++a) hu[a] = 0.0;
            n_act++;
        }
        if (n_act == 0) continue;

        /* Forward: J_BLK-tiled + 2-way YMM register blocking for q_pad==24 */
        if (fast_q24) {
            for (int j0 = 0; j0 < n_sites; j0 += J_BLK) {
                int j1 = j0 + J_BLK;
                if (j1 > n_sites) j1 = n_sites;
                int u = 0;
                for (; u + 2 <= n_act; u += 2) {
                    int s_a = active_s[u], s_b = active_s[u + 1];
                    double *h0p = scratch_h + (size_t)u * 24;
                    double *h1p = scratch_h + (size_t)(u + 1) * 24;
                    __m256d h00 = _mm256_loadu_pd(h0p + 0);
                    __m256d h01 = _mm256_loadu_pd(h0p + 4);
                    __m256d h02 = _mm256_loadu_pd(h0p + 8);
                    __m256d h03 = _mm256_loadu_pd(h0p + 12);
                    __m256d h04 = _mm256_loadu_pd(h0p + 16);
                    __m256d h05 = _mm256_loadu_pd(h0p + 20);
                    __m256d h10 = _mm256_loadu_pd(h1p + 0);
                    __m256d h11 = _mm256_loadu_pd(h1p + 4);
                    __m256d h12 = _mm256_loadu_pd(h1p + 8);
                    __m256d h13 = _mm256_loadu_pd(h1p + 12);
                    __m256d h14 = _mm256_loadu_pd(h1p + 16);
                    __m256d h15 = _mm256_loadu_pd(h1p + 20);
                    for (int j = j0; j < j1; ++j) {
                        if (j == site_i) continue;
                        const uint8_t *seq_j = seq_t + (size_t)j * (size_t)n_seqs;
                        const double *w_j = w_i + (size_t)j * j_stride;
                        uint8_t b0 = seq_j[s_a], b1 = seq_j[s_b];
                        if (b0 < (uint8_t)q) {
                            const double *w = w_j + (size_t)b0 * 24;
                            h00 = _mm256_add_pd(h00, _mm256_loadu_pd(w + 0));
                            h01 = _mm256_add_pd(h01, _mm256_loadu_pd(w + 4));
                            h02 = _mm256_add_pd(h02, _mm256_loadu_pd(w + 8));
                            h03 = _mm256_add_pd(h03, _mm256_loadu_pd(w + 12));
                            h04 = _mm256_add_pd(h04, _mm256_loadu_pd(w + 16));
                            h05 = _mm256_add_pd(h05, _mm256_loadu_pd(w + 20));
                        }
                        if (b1 < (uint8_t)q) {
                            const double *w = w_j + (size_t)b1 * 24;
                            h10 = _mm256_add_pd(h10, _mm256_loadu_pd(w + 0));
                            h11 = _mm256_add_pd(h11, _mm256_loadu_pd(w + 4));
                            h12 = _mm256_add_pd(h12, _mm256_loadu_pd(w + 8));
                            h13 = _mm256_add_pd(h13, _mm256_loadu_pd(w + 12));
                            h14 = _mm256_add_pd(h14, _mm256_loadu_pd(w + 16));
                            h15 = _mm256_add_pd(h15, _mm256_loadu_pd(w + 20));
                        }
                    }
                    _mm256_storeu_pd(h0p + 0,  h00);
                    _mm256_storeu_pd(h0p + 4,  h01);
                    _mm256_storeu_pd(h0p + 8,  h02);
                    _mm256_storeu_pd(h0p + 12, h03);
                    _mm256_storeu_pd(h0p + 16, h04);
                    _mm256_storeu_pd(h0p + 20, h05);
                    _mm256_storeu_pd(h1p + 0,  h10);
                    _mm256_storeu_pd(h1p + 4,  h11);
                    _mm256_storeu_pd(h1p + 8,  h12);
                    _mm256_storeu_pd(h1p + 12, h13);
                    _mm256_storeu_pd(h1p + 16, h14);
                    _mm256_storeu_pd(h1p + 20, h15);
                }
                for (; u < n_act; ++u) {
                    int s_a = active_s[u];
                    double *hp = scratch_h + (size_t)u * 24;
                    __m256d h00 = _mm256_loadu_pd(hp + 0);
                    __m256d h01 = _mm256_loadu_pd(hp + 4);
                    __m256d h02 = _mm256_loadu_pd(hp + 8);
                    __m256d h03 = _mm256_loadu_pd(hp + 12);
                    __m256d h04 = _mm256_loadu_pd(hp + 16);
                    __m256d h05 = _mm256_loadu_pd(hp + 20);
                    for (int j = j0; j < j1; ++j) {
                        if (j == site_i) continue;
                        uint8_t b = seq_t[(size_t)j * (size_t)n_seqs + s_a];
                        if (b < (uint8_t)q) {
                            const double *w = w_i + (size_t)j * j_stride + (size_t)b * 24;
                            h00 = _mm256_add_pd(h00, _mm256_loadu_pd(w + 0));
                            h01 = _mm256_add_pd(h01, _mm256_loadu_pd(w + 4));
                            h02 = _mm256_add_pd(h02, _mm256_loadu_pd(w + 8));
                            h03 = _mm256_add_pd(h03, _mm256_loadu_pd(w + 12));
                            h04 = _mm256_add_pd(h04, _mm256_loadu_pd(w + 16));
                            h05 = _mm256_add_pd(h05, _mm256_loadu_pd(w + 20));
                        }
                    }
                    _mm256_storeu_pd(hp + 0,  h00);
                    _mm256_storeu_pd(hp + 4,  h01);
                    _mm256_storeu_pd(hp + 8,  h02);
                    _mm256_storeu_pd(hp + 12, h03);
                    _mm256_storeu_pd(hp + 16, h04);
                    _mm256_storeu_pd(hp + 20, h05);
                }
            }
        } else {
            for (int j = 0; j < n_sites; ++j) {
                if (j == site_i) continue;
                const uint8_t *seq_j = seq_t + (size_t)j * (size_t)n_seqs;
                const double *w_j = w_i + (size_t)j * j_stride;
                for (int u = 0; u < n_act; ++u) {
                    uint8_t b = seq_j[active_s[u]];
                    if (b < (uint8_t)q) {
                        avx2_add_f64_vec(
                            scratch_h + (size_t)u * (size_t)q_pad,
                            w_j + (size_t)b * (size_t)q_pad,
                            q_pad
                        );
                    }
                }
            }
        }

        /* Softmax + loss + dH + D */
        for (int u = 0; u < n_act; ++u) {
            double *hu = scratch_h + (size_t)u * (size_t)q_pad;
            uint8_t si = active_si[u];
            double w = weights[active_s[u]];
            double mx = hu[0];
            for (int a = 1; a < q; ++a) {
                if (hu[a] > mx) mx = hu[a];
            }
            double h_si = hu[si] - mx;
            double z = 0.0;
            for (int a = 0; a < q; ++a) {
                double p = exp(hu[a] - mx);
                hu[a] = p;
                z += p;
            }
            site_fx += w * (log(z) - h_si);
            double w_over_z = w / z;
            for (int a = 0; a < q; ++a) {
                double dval = hu[a] * w_over_z;
                hu[a] = dval;
                dh_i[a] += dval;
            }
            for (int a = q; a < q_pad; ++a) hu[a] = 0.0;
            hu[si] -= w;
            dh_i[si] -= w;
        }

        /* Backward: run-length coalesced accumulation avoids x86 store-forwarding stalls */
        for (int j = 0; j < n_sites; ++j) {
            if (j == site_i) continue;
            const uint8_t *seq_j = seq_t + (size_t)j * (size_t)n_seqs;
            double *d_j = d_i + (size_t)j * j_stride;
            if (fast_q24) {
                uint8_t prev_b = 255;
                __m256d a0 = _mm256_setzero_pd(), a1 = _mm256_setzero_pd();
                __m256d a2 = _mm256_setzero_pd(), a3 = _mm256_setzero_pd();
                __m256d a4 = _mm256_setzero_pd(), a5 = _mm256_setzero_pd();
                for (int u = 0; u < n_act; ++u) {
                    uint8_t b = seq_j[active_s[u]];
                    if (b >= (uint8_t)q) continue;
                    const double *du = scratch_h + (size_t)u * 24;
                    if (b == prev_b) {
                        a0 = _mm256_add_pd(a0, _mm256_loadu_pd(du + 0));
                        a1 = _mm256_add_pd(a1, _mm256_loadu_pd(du + 4));
                        a2 = _mm256_add_pd(a2, _mm256_loadu_pd(du + 8));
                        a3 = _mm256_add_pd(a3, _mm256_loadu_pd(du + 12));
                        a4 = _mm256_add_pd(a4, _mm256_loadu_pd(du + 16));
                        a5 = _mm256_add_pd(a5, _mm256_loadu_pd(du + 20));
                    } else {
                        if (prev_b < (uint8_t)q) {
                            double *db = d_j + (size_t)prev_b * 24;
                            _mm256_storeu_pd(db + 0,  _mm256_add_pd(_mm256_loadu_pd(db + 0),  a0));
                            _mm256_storeu_pd(db + 4,  _mm256_add_pd(_mm256_loadu_pd(db + 4),  a1));
                            _mm256_storeu_pd(db + 8,  _mm256_add_pd(_mm256_loadu_pd(db + 8),  a2));
                            _mm256_storeu_pd(db + 12, _mm256_add_pd(_mm256_loadu_pd(db + 12), a3));
                            _mm256_storeu_pd(db + 16, _mm256_add_pd(_mm256_loadu_pd(db + 16), a4));
                            _mm256_storeu_pd(db + 20, _mm256_add_pd(_mm256_loadu_pd(db + 20), a5));
                        }
                        prev_b = b;
                        a0 = _mm256_loadu_pd(du + 0);
                        a1 = _mm256_loadu_pd(du + 4);
                        a2 = _mm256_loadu_pd(du + 8);
                        a3 = _mm256_loadu_pd(du + 12);
                        a4 = _mm256_loadu_pd(du + 16);
                        a5 = _mm256_loadu_pd(du + 20);
                    }
                }
                if (prev_b < (uint8_t)q) {
                    double *db = d_j + (size_t)prev_b * 24;
                    _mm256_storeu_pd(db + 0,  _mm256_add_pd(_mm256_loadu_pd(db + 0),  a0));
                    _mm256_storeu_pd(db + 4,  _mm256_add_pd(_mm256_loadu_pd(db + 4),  a1));
                    _mm256_storeu_pd(db + 8,  _mm256_add_pd(_mm256_loadu_pd(db + 8),  a2));
                    _mm256_storeu_pd(db + 12, _mm256_add_pd(_mm256_loadu_pd(db + 12), a3));
                    _mm256_storeu_pd(db + 16, _mm256_add_pd(_mm256_loadu_pd(db + 16), a4));
                    _mm256_storeu_pd(db + 20, _mm256_add_pd(_mm256_loadu_pd(db + 20), a5));
                }
            } else {
                for (int u = 0; u < n_act; ++u) {
                    uint8_t b = seq_j[active_s[u]];
                    if (b < (uint8_t)q) {
                        avx2_add_f64_vec(
                            d_j + (size_t)b * (size_t)q_pad,
                            scratch_h + (size_t)u * (size_t)q_pad,
                            q_pad
                        );
                    }
                }
            }
        }
    }
    return site_fx;
}

double plmc_avx2_site_eval_f32(
    int site_i, int n_sites, int n_seqs, int q, int q_pad, int gap_reduce,
    const uint8_t *seq_t, const float *weights, const float *h_i,
    const float *w_i, float *d_i, float *dh_i, float *scratch_h
) {
    const int S_BATCH = 256;
    const int J_BLK = 16;
    int active_s[256];
    uint8_t active_si[256];
    double site_fx = 0.0;
    const uint8_t *seq_i = seq_t + (size_t)site_i * (size_t)n_seqs;
    const size_t j_stride = (size_t)q * (size_t)q_pad;
    const int fast_q24 = (q_pad == 24);

    for (int s0 = 0; s0 < n_seqs; s0 += S_BATCH) {
        int s1 = s0 + S_BATCH;
        if (s1 > n_seqs) s1 = n_seqs;
        int n_act = 0;
        for (int s = s0; s < s1; ++s) {
            uint8_t si = seq_i[s];
            if (gap_reduce && si >= (uint8_t)q) continue;
            active_s[n_act] = s;
            active_si[n_act] = si;
            float *hu = scratch_h + (size_t)n_act * (size_t)q_pad;
            for (int a = 0; a < q; ++a) hu[a] = h_i[a];
            for (int a = q; a < q_pad; ++a) hu[a] = 0.0f;
            n_act++;
        }
        if (n_act == 0) continue;

        /* Forward: J_BLK-tiled + 2-way YMM register blocking for q_pad==24 */
        if (fast_q24) {
            for (int j0 = 0; j0 < n_sites; j0 += J_BLK) {
                int j1 = j0 + J_BLK;
                if (j1 > n_sites) j1 = n_sites;
                int u = 0;
                for (; u + 2 <= n_act; u += 2) {
                    int s_a = active_s[u], s_b = active_s[u + 1];
                    float *h0p = scratch_h + (size_t)u * 24;
                    float *h1p = scratch_h + (size_t)(u + 1) * 24;
                    __m256 h00 = _mm256_loadu_ps(h0p), h01 = _mm256_loadu_ps(h0p + 8), h02 = _mm256_loadu_ps(h0p + 16);
                    __m256 h10 = _mm256_loadu_ps(h1p), h11 = _mm256_loadu_ps(h1p + 8), h12 = _mm256_loadu_ps(h1p + 16);
                    for (int j = j0; j < j1; ++j) {
                        if (j == site_i) continue;
                        const uint8_t *seq_j = seq_t + (size_t)j * (size_t)n_seqs;
                        const float *w_j = w_i + (size_t)j * j_stride;
                        uint8_t b0 = seq_j[s_a], b1 = seq_j[s_b];
                        if (b0 < (uint8_t)q) {
                            const float *w = w_j + (size_t)b0 * 24;
                            h00 = _mm256_add_ps(h00, _mm256_loadu_ps(w));
                            h01 = _mm256_add_ps(h01, _mm256_loadu_ps(w + 8));
                            h02 = _mm256_add_ps(h02, _mm256_loadu_ps(w + 16));
                        }
                        if (b1 < (uint8_t)q) {
                            const float *w = w_j + (size_t)b1 * 24;
                            h10 = _mm256_add_ps(h10, _mm256_loadu_ps(w));
                            h11 = _mm256_add_ps(h11, _mm256_loadu_ps(w + 8));
                            h12 = _mm256_add_ps(h12, _mm256_loadu_ps(w + 16));
                        }
                    }
                    _mm256_storeu_ps(h0p, h00); _mm256_storeu_ps(h0p + 8, h01); _mm256_storeu_ps(h0p + 16, h02);
                    _mm256_storeu_ps(h1p, h10); _mm256_storeu_ps(h1p + 8, h11); _mm256_storeu_ps(h1p + 16, h12);
                }
                for (; u < n_act; ++u) {
                    int s_a = active_s[u];
                    float *hp = scratch_h + (size_t)u * 24;
                    __m256 h00 = _mm256_loadu_ps(hp), h01 = _mm256_loadu_ps(hp + 8), h02 = _mm256_loadu_ps(hp + 16);
                    for (int j = j0; j < j1; ++j) {
                        if (j == site_i) continue;
                        uint8_t b = seq_t[(size_t)j * (size_t)n_seqs + s_a];
                        if (b < (uint8_t)q) {
                            const float *w = w_i + (size_t)j * j_stride + (size_t)b * 24;
                            h00 = _mm256_add_ps(h00, _mm256_loadu_ps(w));
                            h01 = _mm256_add_ps(h01, _mm256_loadu_ps(w + 8));
                            h02 = _mm256_add_ps(h02, _mm256_loadu_ps(w + 16));
                        }
                    }
                    _mm256_storeu_ps(hp, h00); _mm256_storeu_ps(hp + 8, h01); _mm256_storeu_ps(hp + 16, h02);
                }
            }
        } else {
            for (int j = 0; j < n_sites; ++j) {
                if (j == site_i) continue;
                const uint8_t *seq_j = seq_t + (size_t)j * (size_t)n_seqs;
                const float *w_j = w_i + (size_t)j * j_stride;
                for (int u = 0; u < n_act; ++u) {
                    uint8_t b = seq_j[active_s[u]];
                    if (b < (uint8_t)q) {
                        avx2_add_f32_vec(
                            scratch_h + (size_t)u * (size_t)q_pad,
                            w_j + (size_t)b * (size_t)q_pad,
                            q_pad
                        );
                    }
                }
            }
        }

        /* Softmax + loss (FP64 accum) + dH + D */
        for (int u = 0; u < n_act; ++u) {
            float *hu = scratch_h + (size_t)u * (size_t)q_pad;
            uint8_t si = active_si[u];
            double w = (double)weights[active_s[u]];
            float mx = hu[0];
            for (int a = 1; a < q; ++a) {
                if (hu[a] > mx) mx = hu[a];
            }
            double h_si = (double)hu[si] - (double)mx;
            double z = 0.0;
            for (int a = 0; a < q; ++a) {
                double p = exp((double)hu[a] - (double)mx);
                hu[a] = (float)p;
                z += p;
            }
            site_fx += w * (log(z) - h_si);
            float w_over_z = (float)(w / z);
            float wf = (float)w;
            for (int a = 0; a < q; ++a) {
                float dval = hu[a] * w_over_z;
                hu[a] = dval;
                dh_i[a] += dval;
            }
            for (int a = q; a < q_pad; ++a) hu[a] = 0.0f;
            hu[si] -= wf;
            dh_i[si] -= wf;
        }

        /* Backward */
        for (int j = 0; j < n_sites; ++j) {
            if (j == site_i) continue;
            const uint8_t *seq_j = seq_t + (size_t)j * (size_t)n_seqs;
            float *d_j = d_i + (size_t)j * j_stride;
            if (fast_q24) {
                uint8_t prev_b = 255;
                __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps();
                for (int u = 0; u < n_act; ++u) {
                    uint8_t b = seq_j[active_s[u]];
                    if (b >= (uint8_t)q) continue;
                    const float *du = scratch_h + (size_t)u * 24;
                    if (b == prev_b) {
                        a0 = _mm256_add_ps(a0, _mm256_loadu_ps(du + 0));
                        a1 = _mm256_add_ps(a1, _mm256_loadu_ps(du + 8));
                        a2 = _mm256_add_ps(a2, _mm256_loadu_ps(du + 16));
                    } else {
                        if (prev_b < (uint8_t)q) {
                            float *db = d_j + (size_t)prev_b * 24;
                            _mm256_storeu_ps(db + 0,  _mm256_add_ps(_mm256_loadu_ps(db + 0),  a0));
                            _mm256_storeu_ps(db + 8,  _mm256_add_ps(_mm256_loadu_ps(db + 8),  a1));
                            _mm256_storeu_ps(db + 16, _mm256_add_ps(_mm256_loadu_ps(db + 16), a2));
                        }
                        prev_b = b;
                        a0 = _mm256_loadu_ps(du + 0);
                        a1 = _mm256_loadu_ps(du + 8);
                        a2 = _mm256_loadu_ps(du + 16);
                    }
                }
                if (prev_b < (uint8_t)q) {
                    float *db = d_j + (size_t)prev_b * 24;
                    _mm256_storeu_ps(db + 0,  _mm256_add_ps(_mm256_loadu_ps(db + 0),  a0));
                    _mm256_storeu_ps(db + 8,  _mm256_add_ps(_mm256_loadu_ps(db + 8),  a1));
                    _mm256_storeu_ps(db + 16, _mm256_add_ps(_mm256_loadu_ps(db + 16), a2));
                }
            } else {
                for (int u = 0; u < n_act; ++u) {
                    uint8_t b = seq_j[active_s[u]];
                    if (b < (uint8_t)q) {
                        avx2_add_f32_vec(
                            d_j + (size_t)b * (size_t)q_pad,
                            scratch_h + (size_t)u * (size_t)q_pad,
                            q_pad
                        );
                    }
                }
            }
        }
    }
    return site_fx;
}

static inline double hsum256_pd(__m256d v) {
    __m128d lo = _mm256_castpd256_pd128(v);
    __m128d hi = _mm256_extractf128_pd(v, 1);
    __m128d s = _mm_add_pd(lo, hi);
    return _mm_cvtsd_f64(s) + _mm_cvtsd_f64(_mm_unpackhi_pd(s, s));
}

double plmc_avx2_dot_f64(const double *a, const double *b, size_t n) {
    __m256d s0 = _mm256_setzero_pd();
    __m256d s1 = _mm256_setzero_pd();
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        s0 = _mm256_fmadd_pd(_mm256_loadu_pd(a + i),     _mm256_loadu_pd(b + i),     s0);
        s1 = _mm256_fmadd_pd(_mm256_loadu_pd(a + i + 4), _mm256_loadu_pd(b + i + 4), s1);
    }
    double acc = hsum256_pd(_mm256_add_pd(s0, s1));
    for (; i < n; ++i) acc += a[i] * b[i];
    return acc;
}

void plmc_avx2_axpy_f64(double *y, const double *x, double alpha, size_t n) {
    __m256d va = _mm256_set1_pd(alpha);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_pd(y + i,     _mm256_fmadd_pd(va, _mm256_loadu_pd(x + i),     _mm256_loadu_pd(y + i)));
        _mm256_storeu_pd(y + i + 4, _mm256_fmadd_pd(va, _mm256_loadu_pd(x + i + 4), _mm256_loadu_pd(y + i + 4)));
    }
    for (; i < n; ++i) y[i] += alpha * x[i];
}

void plmc_avx2_copy_axpy_f64(double *dst, const double *xp, const double *d, double step, size_t n) {
    __m256d vs = _mm256_set1_pd(step);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_pd(dst + i,     _mm256_fmadd_pd(vs, _mm256_loadu_pd(d + i),     _mm256_loadu_pd(xp + i)));
        _mm256_storeu_pd(dst + i + 4, _mm256_fmadd_pd(vs, _mm256_loadu_pd(d + i + 4), _mm256_loadu_pd(xp + i + 4)));
    }
    for (; i < n; ++i) dst[i] = xp[i] + step * d[i];
}

void plmc_avx2_diff_dots_f64(
    double *s, const double *x, const double *xp,
    double *y, const double *g, const double *gp,
    size_t n, double *out_ys, double *out_yy
) {
    __m256d vys = _mm256_setzero_pd();
    __m256d vyy = _mm256_setzero_pd();
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        __m256d vs = _mm256_sub_pd(_mm256_loadu_pd(x + i), _mm256_loadu_pd(xp + i));
        __m256d vy = _mm256_sub_pd(_mm256_loadu_pd(g + i), _mm256_loadu_pd(gp + i));
        _mm256_storeu_pd(s + i, vs);
        _mm256_storeu_pd(y + i, vy);
        vys = _mm256_fmadd_pd(vy, vs, vys);
        vyy = _mm256_fmadd_pd(vy, vy, vyy);
    }
    double ys = hsum256_pd(vys);
    double yy = hsum256_pd(vyy);
    for (; i < n; ++i) {
        double si = x[i] - xp[i];
        double yi = g[i] - gp[i];
        s[i] = si;
        y[i] = yi;
        ys += yi * si;
        yy += yi * yi;
    }
    *out_ys = ys;
    *out_yy = yy;
}

double plmc_avx2_dot_f32(const float *a, const float *b, size_t n) {
    __m256d s0 = _mm256_setzero_pd();
    __m256d s1 = _mm256_setzero_pd();
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256d a0 = _mm256_cvtps_pd(_mm_loadu_ps(a + i));
        __m256d b0 = _mm256_cvtps_pd(_mm_loadu_ps(b + i));
        __m256d a1 = _mm256_cvtps_pd(_mm_loadu_ps(a + i + 4));
        __m256d b1 = _mm256_cvtps_pd(_mm_loadu_ps(b + i + 4));
        s0 = _mm256_fmadd_pd(a0, b0, s0);
        s1 = _mm256_fmadd_pd(a1, b1, s1);
    }
    double acc = hsum256_pd(_mm256_add_pd(s0, s1));
    for (; i < n; ++i) acc += (double)a[i] * (double)b[i];
    return acc;
}

void plmc_avx2_axpy_f32(float *y, const float *x, float alpha, size_t n) {
    __m256 va = _mm256_set1_ps(alpha);
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        _mm256_storeu_ps(y + i,     _mm256_fmadd_ps(va, _mm256_loadu_ps(x + i),     _mm256_loadu_ps(y + i)));
        _mm256_storeu_ps(y + i + 8, _mm256_fmadd_ps(va, _mm256_loadu_ps(x + i + 8), _mm256_loadu_ps(y + i + 8)));
    }
    for (; i < n; ++i) y[i] += alpha * x[i];
}

void plmc_avx2_copy_axpy_f32(float *dst, const float *xp, const float *d, float step, size_t n) {
    __m256 vs = _mm256_set1_ps(step);
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        _mm256_storeu_ps(dst + i,     _mm256_fmadd_ps(vs, _mm256_loadu_ps(d + i),     _mm256_loadu_ps(xp + i)));
        _mm256_storeu_ps(dst + i + 8, _mm256_fmadd_ps(vs, _mm256_loadu_ps(d + i + 8), _mm256_loadu_ps(xp + i + 8)));
    }
    for (; i < n; ++i) dst[i] = xp[i] + step * d[i];
}

void plmc_avx2_diff_dots_f32(
    float *s, const float *x, const float *xp,
    float *y, const float *g, const float *gp,
    size_t n, double *out_ys, double *out_yy
) {
    __m256d vys = _mm256_setzero_pd();
    __m256d vyy = _mm256_setzero_pd();
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        __m128 vsf = _mm_sub_ps(_mm_loadu_ps(x + i), _mm_loadu_ps(xp + i));
        __m128 vyf = _mm_sub_ps(_mm_loadu_ps(g + i), _mm_loadu_ps(gp + i));
        _mm_storeu_ps(s + i, vsf);
        _mm_storeu_ps(y + i, vyf);
        __m256d vsd = _mm256_cvtps_pd(vsf);
        __m256d vyd = _mm256_cvtps_pd(vyf);
        vys = _mm256_fmadd_pd(vyd, vsd, vys);
        vyy = _mm256_fmadd_pd(vyd, vyd, vyy);
    }
    double ys = hsum256_pd(vys);
    double yy = hsum256_pd(vyy);
    for (; i < n; ++i) {
        float si = x[i] - xp[i];
        float yi = g[i] - gp[i];
        s[i] = si;
        y[i] = yi;
        ys += (double)yi * (double)si;
        yy += (double)yi * (double)yi;
    }
    *out_ys = ys;
    *out_yy = yy;
}
