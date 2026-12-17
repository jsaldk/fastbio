#include "plmc_cpu_kernels.h"

#include <immintrin.h>
#include <math.h>
#include <string.h>

static inline int avx512_eq_u8(const uint8_t *a, const uint8_t *b, int n_sites) {
    int n = 0;
    int id = 0;
    for (; n + 64 <= n_sites; n += 64) {
        __m512i va = _mm512_loadu_si512((const void *)(a + n));
        __m512i vb = _mm512_loadu_si512((const void *)(b + n));
        __mmask64 m = _mm512_cmpeq_epi8_mask(va, vb);
        id += __builtin_popcountll((unsigned long long)m);
    }
    int rem = n_sites - n;
    if (rem > 0) {
        __mmask64 km = (rem == 64) ? ~0ULL : ((1ULL << rem) - 1ULL);
        __m512i va = _mm512_maskz_loadu_epi8(km, (const void *)(a + n));
        __m512i vb = _mm512_maskz_loadu_epi8(km, (const void *)(b + n));
        __mmask64 m = _mm512_mask_cmpeq_epi8_mask(km, va, vb);
        id += __builtin_popcountll((unsigned long long)m);
    }
    return id;
}

void plmc_avx512_reweight_rows_u8(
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
    int n_vec = n_sites & ~63;
    int rem = n_sites - n_vec;
    __mmask64 tail_km = (rem > 0) ? ((1ULL << rem) - 1ULL) : 0ULL;

    for (; s + 4 <= s_end; s += 4) {
        const uint8_t *r0 = seqs_pad + (size_t)(s + 0) * (size_t)stride_bytes;
        const uint8_t *r1 = seqs_pad + (size_t)(s + 1) * (size_t)stride_bytes;
        const uint8_t *r2 = seqs_pad + (size_t)(s + 2) * (size_t)stride_bytes;
        const uint8_t *r3 = seqs_pad + (size_t)(s + 3) * (size_t)stride_bytes;
        uint32_t c0 = 0, c1 = 0, c2 = 0, c3 = 0;

        if (avx512_eq_u8(r0, r1, n_sites) >= cutoff_int) { c0++; c1++; }
        if (avx512_eq_u8(r0, r2, n_sites) >= cutoff_int) { c0++; c2++; }
        if (avx512_eq_u8(r0, r3, n_sites) >= cutoff_int) { c0++; c3++; }
        if (avx512_eq_u8(r1, r2, n_sites) >= cutoff_int) { c1++; c2++; }
        if (avx512_eq_u8(r1, r3, n_sites) >= cutoff_int) { c1++; c3++; }
        if (avx512_eq_u8(r2, r3, n_sites) >= cutoff_int) { c2++; c3++; }

        for (int t = s + 4; t < n_seqs; ++t) {
            const uint8_t *rt = seqs_pad + (size_t)t * (size_t)stride_bytes;
            int id0 = 0, id1 = 0, id2 = 0, id3 = 0;
            for (int n = 0; n < n_vec; n += 64) {
                __m512i vt = _mm512_loadu_si512((const void *)(rt + n));
                __m512i v0 = _mm512_loadu_si512((const void *)(r0 + n));
                __m512i v1 = _mm512_loadu_si512((const void *)(r1 + n));
                __m512i v2 = _mm512_loadu_si512((const void *)(r2 + n));
                __m512i v3 = _mm512_loadu_si512((const void *)(r3 + n));
                id0 += __builtin_popcountll((unsigned long long)_mm512_cmpeq_epi8_mask(v0, vt));
                id1 += __builtin_popcountll((unsigned long long)_mm512_cmpeq_epi8_mask(v1, vt));
                id2 += __builtin_popcountll((unsigned long long)_mm512_cmpeq_epi8_mask(v2, vt));
                id3 += __builtin_popcountll((unsigned long long)_mm512_cmpeq_epi8_mask(v3, vt));
            }
            if (rem > 0) {
                __m512i vt = _mm512_maskz_loadu_epi8(tail_km, (const void *)(rt + n_vec));
                __m512i v0 = _mm512_maskz_loadu_epi8(tail_km, (const void *)(r0 + n_vec));
                __m512i v1 = _mm512_maskz_loadu_epi8(tail_km, (const void *)(r1 + n_vec));
                __m512i v2 = _mm512_maskz_loadu_epi8(tail_km, (const void *)(r2 + n_vec));
                __m512i v3 = _mm512_maskz_loadu_epi8(tail_km, (const void *)(r3 + n_vec));
                id0 += __builtin_popcountll((unsigned long long)_mm512_mask_cmpeq_epi8_mask(tail_km, v0, vt));
                id1 += __builtin_popcountll((unsigned long long)_mm512_mask_cmpeq_epi8_mask(tail_km, v1, vt));
                id2 += __builtin_popcountll((unsigned long long)_mm512_mask_cmpeq_epi8_mask(tail_km, v2, vt));
                id3 += __builtin_popcountll((unsigned long long)_mm512_mask_cmpeq_epi8_mask(tail_km, v3, vt));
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
            if (avx512_eq_u8(rs, rt, n_sites) >= cutoff_int) {
                cs++;
                local_counts[t]++;
            }
        }
        local_counts[s] += cs;
    }
}

static inline void avx512_add_f64_vec(double *dst, const double *src, int q_pad) {
    int a = 0;
    for (; a + 8 <= q_pad; a += 8) {
        _mm512_storeu_pd(dst + a, _mm512_add_pd(_mm512_loadu_pd(dst + a), _mm512_loadu_pd(src + a)));
    }
    for (; a < q_pad; ++a) dst[a] += src[a];
}

static inline void avx512_add_f32_vec(float *dst, const float *src, int q_pad) {
    int a = 0;
    for (; a + 16 <= q_pad; a += 16) {
        _mm512_storeu_ps(dst + a, _mm512_add_ps(_mm512_loadu_ps(dst + a), _mm512_loadu_ps(src + a)));
    }
    for (; a < q_pad; ++a) dst[a] += src[a];
}

double plmc_avx512_site_eval_f64(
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

        /* Forward: J_BLK-tiled + 4-way ZMM register blocking for q_pad==24 */
        if (fast_q24) {
            for (int j0 = 0; j0 < n_sites; j0 += J_BLK) {
                int j1 = j0 + J_BLK;
                if (j1 > n_sites) j1 = n_sites;
                int u = 0;
                for (; u + 4 <= n_act; u += 4) {
                    int s_a = active_s[u + 0], s_b = active_s[u + 1], s_c = active_s[u + 2], s_d = active_s[u + 3];
                    double *h0p = scratch_h + (size_t)(u + 0) * 24;
                    double *h1p = scratch_h + (size_t)(u + 1) * 24;
                    double *h2p = scratch_h + (size_t)(u + 2) * 24;
                    double *h3p = scratch_h + (size_t)(u + 3) * 24;
                    __m512d h00 = _mm512_loadu_pd(h0p),     h01 = _mm512_loadu_pd(h0p + 8),  h02 = _mm512_loadu_pd(h0p + 16);
                    __m512d h10 = _mm512_loadu_pd(h1p),     h11 = _mm512_loadu_pd(h1p + 8),  h12 = _mm512_loadu_pd(h1p + 16);
                    __m512d h20 = _mm512_loadu_pd(h2p),     h21 = _mm512_loadu_pd(h2p + 8),  h22 = _mm512_loadu_pd(h2p + 16);
                    __m512d h30 = _mm512_loadu_pd(h3p),     h31 = _mm512_loadu_pd(h3p + 8),  h32 = _mm512_loadu_pd(h3p + 16);
                    for (int j = j0; j < j1; ++j) {
                        if (j == site_i) continue;
                        const uint8_t *seq_j = seq_t + (size_t)j * (size_t)n_seqs;
                        const double *w_j = w_i + (size_t)j * j_stride;
                        uint8_t b0 = seq_j[s_a], b1 = seq_j[s_b], b2 = seq_j[s_c], b3 = seq_j[s_d];
                        if (b0 < (uint8_t)q) {
                            const double *w = w_j + (size_t)b0 * 24;
                            h00 = _mm512_add_pd(h00, _mm512_loadu_pd(w));
                            h01 = _mm512_add_pd(h01, _mm512_loadu_pd(w + 8));
                            h02 = _mm512_add_pd(h02, _mm512_loadu_pd(w + 16));
                        }
                        if (b1 < (uint8_t)q) {
                            const double *w = w_j + (size_t)b1 * 24;
                            h10 = _mm512_add_pd(h10, _mm512_loadu_pd(w));
                            h11 = _mm512_add_pd(h11, _mm512_loadu_pd(w + 8));
                            h12 = _mm512_add_pd(h12, _mm512_loadu_pd(w + 16));
                        }
                        if (b2 < (uint8_t)q) {
                            const double *w = w_j + (size_t)b2 * 24;
                            h20 = _mm512_add_pd(h20, _mm512_loadu_pd(w));
                            h21 = _mm512_add_pd(h21, _mm512_loadu_pd(w + 8));
                            h22 = _mm512_add_pd(h22, _mm512_loadu_pd(w + 16));
                        }
                        if (b3 < (uint8_t)q) {
                            const double *w = w_j + (size_t)b3 * 24;
                            h30 = _mm512_add_pd(h30, _mm512_loadu_pd(w));
                            h31 = _mm512_add_pd(h31, _mm512_loadu_pd(w + 8));
                            h32 = _mm512_add_pd(h32, _mm512_loadu_pd(w + 16));
                        }
                    }
                    _mm512_storeu_pd(h0p, h00); _mm512_storeu_pd(h0p + 8, h01); _mm512_storeu_pd(h0p + 16, h02);
                    _mm512_storeu_pd(h1p, h10); _mm512_storeu_pd(h1p + 8, h11); _mm512_storeu_pd(h1p + 16, h12);
                    _mm512_storeu_pd(h2p, h20); _mm512_storeu_pd(h2p + 8, h21); _mm512_storeu_pd(h2p + 16, h22);
                    _mm512_storeu_pd(h3p, h30); _mm512_storeu_pd(h3p + 8, h31); _mm512_storeu_pd(h3p + 16, h32);
                }
                for (; u < n_act; ++u) {
                    int s_a = active_s[u];
                    double *hp = scratch_h + (size_t)u * 24;
                    __m512d h00 = _mm512_loadu_pd(hp), h01 = _mm512_loadu_pd(hp + 8), h02 = _mm512_loadu_pd(hp + 16);
                    for (int j = j0; j < j1; ++j) {
                        if (j == site_i) continue;
                        uint8_t b = seq_t[(size_t)j * (size_t)n_seqs + s_a];
                        if (b < (uint8_t)q) {
                            const double *w = w_i + (size_t)j * j_stride + (size_t)b * 24;
                            h00 = _mm512_add_pd(h00, _mm512_loadu_pd(w));
                            h01 = _mm512_add_pd(h01, _mm512_loadu_pd(w + 8));
                            h02 = _mm512_add_pd(h02, _mm512_loadu_pd(w + 16));
                        }
                    }
                    _mm512_storeu_pd(hp, h00); _mm512_storeu_pd(hp + 8, h01); _mm512_storeu_pd(hp + 16, h02);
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
                        avx512_add_f64_vec(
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

        /* Backward: register-coalesced run-length accumulation avoids x86 store-forwarding stalls */
        for (int j = 0; j < n_sites; ++j) {
            if (j == site_i) continue;
            const uint8_t *seq_j = seq_t + (size_t)j * (size_t)n_seqs;
            double *d_j = d_i + (size_t)j * j_stride;
            if (fast_q24) {
                uint8_t prev_b = 255;
                __m512d a0 = _mm512_setzero_pd(), a1 = _mm512_setzero_pd(), a2 = _mm512_setzero_pd();
                for (int u = 0; u < n_act; ++u) {
                    uint8_t b = seq_j[active_s[u]];
                    if (b >= (uint8_t)q) continue;
                    const double *du = scratch_h + (size_t)u * 24;
                    if (b == prev_b) {
                        a0 = _mm512_add_pd(a0, _mm512_loadu_pd(du + 0));
                        a1 = _mm512_add_pd(a1, _mm512_loadu_pd(du + 8));
                        a2 = _mm512_add_pd(a2, _mm512_loadu_pd(du + 16));
                    } else {
                        if (prev_b < (uint8_t)q) {
                            double *db = d_j + (size_t)prev_b * 24;
                            _mm512_storeu_pd(db + 0,  _mm512_add_pd(_mm512_loadu_pd(db + 0),  a0));
                            _mm512_storeu_pd(db + 8,  _mm512_add_pd(_mm512_loadu_pd(db + 8),  a1));
                            _mm512_storeu_pd(db + 16, _mm512_add_pd(_mm512_loadu_pd(db + 16), a2));
                        }
                        prev_b = b;
                        a0 = _mm512_loadu_pd(du + 0);
                        a1 = _mm512_loadu_pd(du + 8);
                        a2 = _mm512_loadu_pd(du + 16);
                    }
                }
                if (prev_b < (uint8_t)q) {
                    double *db = d_j + (size_t)prev_b * 24;
                    _mm512_storeu_pd(db + 0,  _mm512_add_pd(_mm512_loadu_pd(db + 0),  a0));
                    _mm512_storeu_pd(db + 8,  _mm512_add_pd(_mm512_loadu_pd(db + 8),  a1));
                    _mm512_storeu_pd(db + 16, _mm512_add_pd(_mm512_loadu_pd(db + 16), a2));
                }
            } else {
                for (int u = 0; u < n_act; ++u) {
                    uint8_t b = seq_j[active_s[u]];
                    if (b < (uint8_t)q) {
                        avx512_add_f64_vec(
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

double plmc_avx512_site_eval_f32(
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
    const int fast_q32 = (q_pad == 32);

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

        /* Forward: J_BLK-tiled + 4-way ZMM register blocking for q_pad==24 */
        if (fast_q24) {
            for (int j0 = 0; j0 < n_sites; j0 += J_BLK) {
                int j1 = j0 + J_BLK;
                if (j1 > n_sites) j1 = n_sites;
                int u = 0;
                for (; u + 4 <= n_act; u += 4) {
                    int s_a = active_s[u + 0], s_b = active_s[u + 1], s_c = active_s[u + 2], s_d = active_s[u + 3];
                    float *h0p = scratch_h + (size_t)(u + 0) * 24;
                    float *h1p = scratch_h + (size_t)(u + 1) * 24;
                    float *h2p = scratch_h + (size_t)(u + 2) * 24;
                    float *h3p = scratch_h + (size_t)(u + 3) * 24;
                    __m512 h00 = _mm512_loadu_ps(h0p); __m256 h01 = _mm256_loadu_ps(h0p + 16);
                    __m512 h10 = _mm512_loadu_ps(h1p); __m256 h11 = _mm256_loadu_ps(h1p + 16);
                    __m512 h20 = _mm512_loadu_ps(h2p); __m256 h21 = _mm256_loadu_ps(h2p + 16);
                    __m512 h30 = _mm512_loadu_ps(h3p); __m256 h31 = _mm256_loadu_ps(h3p + 16);
                    for (int j = j0; j < j1; ++j) {
                        if (j == site_i) continue;
                        const uint8_t *seq_j = seq_t + (size_t)j * (size_t)n_seqs;
                        const float *w_j = w_i + (size_t)j * j_stride;
                        uint8_t b0 = seq_j[s_a], b1 = seq_j[s_b], b2 = seq_j[s_c], b3 = seq_j[s_d];
                        if (b0 < (uint8_t)q) {
                            const float *w = w_j + (size_t)b0 * 24;
                            h00 = _mm512_add_ps(h00, _mm512_loadu_ps(w));
                            h01 = _mm256_add_ps(h01, _mm256_loadu_ps(w + 16));
                        }
                        if (b1 < (uint8_t)q) {
                            const float *w = w_j + (size_t)b1 * 24;
                            h10 = _mm512_add_ps(h10, _mm512_loadu_ps(w));
                            h11 = _mm256_add_ps(h11, _mm256_loadu_ps(w + 16));
                        }
                        if (b2 < (uint8_t)q) {
                            const float *w = w_j + (size_t)b2 * 24;
                            h20 = _mm512_add_ps(h20, _mm512_loadu_ps(w));
                            h21 = _mm256_add_ps(h21, _mm256_loadu_ps(w + 16));
                        }
                        if (b3 < (uint8_t)q) {
                            const float *w = w_j + (size_t)b3 * 24;
                            h30 = _mm512_add_ps(h30, _mm512_loadu_ps(w));
                            h31 = _mm256_add_ps(h31, _mm256_loadu_ps(w + 16));
                        }
                    }
                    _mm512_storeu_ps(h0p, h00); _mm256_storeu_ps(h0p + 16, h01);
                    _mm512_storeu_ps(h1p, h10); _mm256_storeu_ps(h1p + 16, h11);
                    _mm512_storeu_ps(h2p, h20); _mm256_storeu_ps(h2p + 16, h21);
                    _mm512_storeu_ps(h3p, h30); _mm256_storeu_ps(h3p + 16, h31);
                }
                for (; u < n_act; ++u) {
                    int s_a = active_s[u];
                    float *hp = scratch_h + (size_t)u * 24;
                    __m512 h00 = _mm512_loadu_ps(hp); __m256 h01 = _mm256_loadu_ps(hp + 16);
                    for (int j = j0; j < j1; ++j) {
                        if (j == site_i) continue;
                        uint8_t b = seq_t[(size_t)j * (size_t)n_seqs + s_a];
                        if (b < (uint8_t)q) {
                            const float *w = w_i + (size_t)j * j_stride + (size_t)b * 24;
                            h00 = _mm512_add_ps(h00, _mm512_loadu_ps(w));
                            h01 = _mm256_add_ps(h01, _mm256_loadu_ps(w + 16));
                        }
                    }
                    _mm512_storeu_ps(hp, h00); _mm256_storeu_ps(hp + 16, h01);
                }
            }
        } else {
            for (int j = 0; j < n_sites; ++j) {
                if (j == site_i) continue;
                const uint8_t *seq_j = seq_t + (size_t)j * (size_t)n_seqs;
                const float *w_j = w_i + (size_t)j * j_stride;
                if (fast_q32) {
                    for (int u = 0; u < n_act; ++u) {
                        uint8_t b = seq_j[active_s[u]];
                        if (b < (uint8_t)q) {
                            const float *wb = w_j + (size_t)b * 32;
                            float *hu = scratch_h + (size_t)u * 32;
                            _mm512_storeu_ps(hu + 0,  _mm512_add_ps(_mm512_loadu_ps(hu + 0),  _mm512_loadu_ps(wb + 0)));
                            _mm512_storeu_ps(hu + 16, _mm512_add_ps(_mm512_loadu_ps(hu + 16), _mm512_loadu_ps(wb + 16)));
                        }
                    }
                } else {
                    for (int u = 0; u < n_act; ++u) {
                        uint8_t b = seq_j[active_s[u]];
                        if (b < (uint8_t)q) {
                            avx512_add_f32_vec(
                                scratch_h + (size_t)u * (size_t)q_pad,
                                w_j + (size_t)b * (size_t)q_pad,
                                q_pad
                            );
                        }
                    }
                }
            }
        }

        /* Softmax + loss + dH + D */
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
            if (fast_q32) {
                for (int u = 0; u < n_act; ++u) {
                    uint8_t b = seq_j[active_s[u]];
                    if (b < (uint8_t)q) {
                        float *db = d_j + (size_t)b * 32;
                        const float *du = scratch_h + (size_t)u * 32;
                        _mm512_storeu_ps(db + 0,  _mm512_add_ps(_mm512_loadu_ps(db + 0),  _mm512_loadu_ps(du + 0)));
                        _mm512_storeu_ps(db + 16, _mm512_add_ps(_mm512_loadu_ps(db + 16), _mm512_loadu_ps(du + 16)));
                    }
                }
            } else if (fast_q24) {
                uint8_t prev_b = 255;
                __m512 a0 = _mm512_setzero_ps();
                __m256 a1 = _mm256_setzero_ps();
                for (int u = 0; u < n_act; ++u) {
                    uint8_t b = seq_j[active_s[u]];
                    if (b >= (uint8_t)q) continue;
                    const float *du = scratch_h + (size_t)u * 24;
                    if (b == prev_b) {
                        a0 = _mm512_add_ps(a0, _mm512_loadu_ps(du + 0));
                        a1 = _mm256_add_ps(a1, _mm256_loadu_ps(du + 16));
                    } else {
                        if (prev_b < (uint8_t)q) {
                            float *db = d_j + (size_t)prev_b * 24;
                            _mm512_storeu_ps(db + 0,  _mm512_add_ps(_mm512_loadu_ps(db + 0),  a0));
                            _mm256_storeu_ps(db + 16, _mm256_add_ps(_mm256_loadu_ps(db + 16), a1));
                        }
                        prev_b = b;
                        a0 = _mm512_loadu_ps(du + 0);
                        a1 = _mm256_loadu_ps(du + 16);
                    }
                }
                if (prev_b < (uint8_t)q) {
                    float *db = d_j + (size_t)prev_b * 24;
                    _mm512_storeu_ps(db + 0,  _mm512_add_ps(_mm512_loadu_ps(db + 0),  a0));
                    _mm256_storeu_ps(db + 16, _mm256_add_ps(_mm256_loadu_ps(db + 16), a1));
                }
            } else {
                for (int u = 0; u < n_act; ++u) {
                    uint8_t b = seq_j[active_s[u]];
                    if (b < (uint8_t)q) {
                        avx512_add_f32_vec(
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

double plmc_avx512_dot_f64(const double *a, const double *b, size_t n) {
    __m512d s0 = _mm512_setzero_pd();
    __m512d s1 = _mm512_setzero_pd();
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        s0 = _mm512_fmadd_pd(_mm512_loadu_pd(a + i),     _mm512_loadu_pd(b + i),     s0);
        s1 = _mm512_fmadd_pd(_mm512_loadu_pd(a + i + 8), _mm512_loadu_pd(b + i + 8), s1);
    }
    double acc = _mm512_reduce_add_pd(_mm512_add_pd(s0, s1));
    for (; i < n; ++i) acc += a[i] * b[i];
    return acc;
}

void plmc_avx512_axpy_f64(double *y, const double *x, double alpha, size_t n) {
    __m512d va = _mm512_set1_pd(alpha);
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        _mm512_storeu_pd(y + i,     _mm512_fmadd_pd(va, _mm512_loadu_pd(x + i),     _mm512_loadu_pd(y + i)));
        _mm512_storeu_pd(y + i + 8, _mm512_fmadd_pd(va, _mm512_loadu_pd(x + i + 8), _mm512_loadu_pd(y + i + 8)));
    }
    for (; i < n; ++i) y[i] += alpha * x[i];
}

void plmc_avx512_copy_axpy_f64(double *dst, const double *xp, const double *d, double step, size_t n) {
    __m512d vs = _mm512_set1_pd(step);
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        _mm512_storeu_pd(dst + i,     _mm512_fmadd_pd(vs, _mm512_loadu_pd(d + i),     _mm512_loadu_pd(xp + i)));
        _mm512_storeu_pd(dst + i + 8, _mm512_fmadd_pd(vs, _mm512_loadu_pd(d + i + 8), _mm512_loadu_pd(xp + i + 8)));
    }
    for (; i < n; ++i) dst[i] = xp[i] + step * d[i];
}

void plmc_avx512_diff_dots_f64(
    double *s, const double *x, const double *xp,
    double *y, const double *g, const double *gp,
    size_t n, double *out_ys, double *out_yy
) {
    __m512d vys = _mm512_setzero_pd();
    __m512d vyy = _mm512_setzero_pd();
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m512d vs = _mm512_sub_pd(_mm512_loadu_pd(x + i), _mm512_loadu_pd(xp + i));
        __m512d vy = _mm512_sub_pd(_mm512_loadu_pd(g + i), _mm512_loadu_pd(gp + i));
        _mm512_storeu_pd(s + i, vs);
        _mm512_storeu_pd(y + i, vy);
        vys = _mm512_fmadd_pd(vy, vs, vys);
        vyy = _mm512_fmadd_pd(vy, vy, vyy);
    }
    double ys = _mm512_reduce_add_pd(vys);
    double yy = _mm512_reduce_add_pd(vyy);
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

double plmc_avx512_dot_f32(const float *a, const float *b, size_t n) {
    __m512d s0 = _mm512_setzero_pd();
    __m512d s1 = _mm512_setzero_pd();
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        __m512d a0 = _mm512_cvtps_pd(_mm256_loadu_ps(a + i));
        __m512d b0 = _mm512_cvtps_pd(_mm256_loadu_ps(b + i));
        __m512d a1 = _mm512_cvtps_pd(_mm256_loadu_ps(a + i + 8));
        __m512d b1 = _mm512_cvtps_pd(_mm256_loadu_ps(b + i + 8));
        s0 = _mm512_fmadd_pd(a0, b0, s0);
        s1 = _mm512_fmadd_pd(a1, b1, s1);
    }
    double acc = _mm512_reduce_add_pd(_mm512_add_pd(s0, s1));
    for (; i < n; ++i) acc += (double)a[i] * (double)b[i];
    return acc;
}

void plmc_avx512_axpy_f32(float *y, const float *x, float alpha, size_t n) {
    __m512 va = _mm512_set1_ps(alpha);
    size_t i = 0;
    for (; i + 32 <= n; i += 32) {
        _mm512_storeu_ps(y + i,      _mm512_fmadd_ps(va, _mm512_loadu_ps(x + i),      _mm512_loadu_ps(y + i)));
        _mm512_storeu_ps(y + i + 16, _mm512_fmadd_ps(va, _mm512_loadu_ps(x + i + 16), _mm512_loadu_ps(y + i + 16)));
    }
    for (; i < n; ++i) y[i] += alpha * x[i];
}

void plmc_avx512_copy_axpy_f32(float *dst, const float *xp, const float *d, float step, size_t n) {
    __m512 vs = _mm512_set1_ps(step);
    size_t i = 0;
    for (; i + 32 <= n; i += 32) {
        _mm512_storeu_ps(dst + i,      _mm512_fmadd_ps(vs, _mm512_loadu_ps(d + i),      _mm512_loadu_ps(xp + i)));
        _mm512_storeu_ps(dst + i + 16, _mm512_fmadd_ps(vs, _mm512_loadu_ps(d + i + 16), _mm512_loadu_ps(xp + i + 16)));
    }
    for (; i < n; ++i) dst[i] = xp[i] + step * d[i];
}

void plmc_avx512_diff_dots_f32(
    float *s, const float *x, const float *xp,
    float *y, const float *g, const float *gp,
    size_t n, double *out_ys, double *out_yy
) {
    __m512d vys = _mm512_setzero_pd();
    __m512d vyy = _mm512_setzero_pd();
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 vsf = _mm256_sub_ps(_mm256_loadu_ps(x + i), _mm256_loadu_ps(xp + i));
        __m256 vyf = _mm256_sub_ps(_mm256_loadu_ps(g + i), _mm256_loadu_ps(gp + i));
        _mm256_storeu_ps(s + i, vsf);
        _mm256_storeu_ps(y + i, vyf);
        __m512d vsd = _mm512_cvtps_pd(vsf);
        __m512d vyd = _mm512_cvtps_pd(vyf);
        vys = _mm512_fmadd_pd(vyd, vsd, vys);
        vyy = _mm512_fmadd_pd(vyd, vyd, vyy);
    }
    double ys = _mm512_reduce_add_pd(vys);
    double yy = _mm512_reduce_add_pd(vyy);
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
