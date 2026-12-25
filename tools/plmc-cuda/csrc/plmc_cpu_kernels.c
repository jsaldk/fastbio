#include "plmc_cpu_kernels.h"

#include <math.h>
#include <string.h>

static uint32_t g_cpu_caps = 0;
static int g_cpu_inited = 0;

uint32_t plmc_cpu_init(void) {
    if (__atomic_load_n(&g_cpu_inited, __ATOMIC_ACQUIRE)) {
        return __atomic_load_n(&g_cpu_caps, __ATOMIC_RELAXED);
    }
    uint32_t caps = 0;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) {
        caps |= PLMC_CPU_AVX2;
    }
    if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
        __builtin_cpu_supports("fma")) {
        caps |= PLMC_CPU_AVX512;
    }
#endif
    __atomic_store_n(&g_cpu_caps, caps, __ATOMIC_RELAXED);
    __atomic_store_n(&g_cpu_inited, 1, __ATOMIC_RELEASE);
    return caps;
}

static inline uint32_t get_cpu_caps(void) {
    if (__builtin_expect(__atomic_load_n(&g_cpu_inited, __ATOMIC_ACQUIRE), 1)) {
        return __atomic_load_n(&g_cpu_caps, __ATOMIC_RELAXED);
    }
    return plmc_cpu_init();
}

int plmc_cpu_seq_eq_u8(const uint8_t *a, const uint8_t *b, int n_sites) {
    int id = 0;
    for (int i = 0; i < n_sites; ++i) {
        id += (a[i] == b[i]);
    }
    return id;
}

static void scalar_reweight_rows_u8(
    const uint8_t *seqs_pad,
    int n_seqs,
    int stride_bytes,
    int n_sites,
    int s_start,
    int s_end,
    int cutoff_int,
    uint32_t *local_counts
) {
    for (int s = s_start; s < s_end; ++s) {
        const uint8_t *row_s = seqs_pad + (size_t)s * (size_t)stride_bytes;
        uint32_t cnt_s = 0;
        for (int t = s + 1; t < n_seqs; ++t) {
            const uint8_t *row_t = seqs_pad + (size_t)t * (size_t)stride_bytes;
            int id = 0;
            for (int n = 0; n < n_sites; ++n) {
                id += (row_s[n] == row_t[n]);
            }
            if (id >= cutoff_int) {
                cnt_s += 1;
                local_counts[t] += 1;
            }
        }
        local_counts[s] += cnt_s;
    }
}

void plmc_cpu_reweight_rows_u8(
    const uint8_t *seqs_pad,
    int n_seqs,
    int stride_bytes,
    int n_sites,
    int s_start,
    int s_end,
    int cutoff_int,
    uint32_t *local_counts
) {
    uint32_t caps = get_cpu_caps();
    if (caps & PLMC_CPU_AVX512) {
        plmc_avx512_reweight_rows_u8(
            seqs_pad, n_seqs, stride_bytes, n_sites, s_start, s_end, cutoff_int, local_counts
        );
    } else if (caps & PLMC_CPU_AVX2) {
        plmc_avx2_reweight_rows_u8(
            seqs_pad, n_seqs, stride_bytes, n_sites, s_start, s_end, cutoff_int, local_counts
        );
    } else {
        scalar_reweight_rows_u8(
            seqs_pad, n_seqs, stride_bytes, n_sites, s_start, s_end, cutoff_int, local_counts
        );
    }
}

static double scalar_site_eval_f64(
    int site_i,
    int n_sites,
    int n_seqs,
    int q,
    int q_pad,
    int gap_reduce,
    const uint8_t *seq_t,
    const double *weights,
    const double *h_i,
    const double *w_i,
    double *d_i,
    double *dh_i,
    double *scratch_h
) {
    const int S_BATCH = 64;
    int active_s[64];
    uint8_t active_si[64];
    double site_fx = 0.0;
    const uint8_t *seq_i = seq_t + (size_t)site_i * (size_t)n_seqs;
    const size_t j_stride = (size_t)q * (size_t)q_pad;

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

        /* Forward: j outside, u inside -> w_j stays hot in L1 cache. */
        for (int j = 0; j < n_sites; ++j) {
            if (j == site_i) continue;
            const uint8_t *seq_j = seq_t + (size_t)j * (size_t)n_seqs;
            const double *w_j = w_i + (size_t)j * j_stride;
            for (int u = 0; u < n_act; ++u) {
                uint8_t b = seq_j[active_s[u]];
                if (b < (uint8_t)q) {
                    const double *wb = w_j + (size_t)b * (size_t)q_pad;
                    double *hu = scratch_h + (size_t)u * (size_t)q_pad;
                    for (int a = 0; a < q; ++a) {
                        hu[a] += wb[a];
                    }
                }
            }
        }

        /* Softmax + loss + dH + overwrite scratch_h with D[u, a] */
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
            hu[si] -= w;
            dh_i[si] -= w;
        }

        /* Backward: j outside, u inside -> d_j stays hot in L1 cache. */
        for (int j = 0; j < n_sites; ++j) {
            if (j == site_i) continue;
            const uint8_t *seq_j = seq_t + (size_t)j * (size_t)n_seqs;
            double *d_j = d_i + (size_t)j * j_stride;
            for (int u = 0; u < n_act; ++u) {
                uint8_t b = seq_j[active_s[u]];
                if (b < (uint8_t)q) {
                    double *db = d_j + (size_t)b * (size_t)q_pad;
                    const double *du = scratch_h + (size_t)u * (size_t)q_pad;
                    for (int a = 0; a < q; ++a) {
                        db[a] += du[a];
                    }
                }
            }
        }
    }
    return site_fx;
}

static double scalar_site_eval_f32(
    int site_i,
    int n_sites,
    int n_seqs,
    int q,
    int q_pad,
    int gap_reduce,
    const uint8_t *seq_t,
    const float *weights,
    const float *h_i,
    const float *w_i,
    float *d_i,
    float *dh_i,
    float *scratch_h
) {
    const int S_BATCH = 64;
    int active_s[64];
    uint8_t active_si[64];
    double site_fx = 0.0;
    const uint8_t *seq_i = seq_t + (size_t)site_i * (size_t)n_seqs;
    const size_t j_stride = (size_t)q * (size_t)q_pad;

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

        for (int j = 0; j < n_sites; ++j) {
            if (j == site_i) continue;
            const uint8_t *seq_j = seq_t + (size_t)j * (size_t)n_seqs;
            const float *w_j = w_i + (size_t)j * j_stride;
            for (int u = 0; u < n_act; ++u) {
                uint8_t b = seq_j[active_s[u]];
                if (b < (uint8_t)q) {
                    const float *wb = w_j + (size_t)b * (size_t)q_pad;
                    float *hu = scratch_h + (size_t)u * (size_t)q_pad;
                    for (int a = 0; a < q; ++a) {
                        hu[a] += wb[a];
                    }
                }
            }
        }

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
            hu[si] -= wf;
            dh_i[si] -= wf;
        }

        for (int j = 0; j < n_sites; ++j) {
            if (j == site_i) continue;
            const uint8_t *seq_j = seq_t + (size_t)j * (size_t)n_seqs;
            float *d_j = d_i + (size_t)j * j_stride;
            for (int u = 0; u < n_act; ++u) {
                uint8_t b = seq_j[active_s[u]];
                if (b < (uint8_t)q) {
                    float *db = d_j + (size_t)b * (size_t)q_pad;
                    const float *du = scratch_h + (size_t)u * (size_t)q_pad;
                    for (int a = 0; a < q; ++a) {
                        db[a] += du[a];
                    }
                }
            }
        }
    }
    return site_fx;
}

double plmc_cpu_site_eval_f64(
    int site_i, int n_sites, int n_seqs, int q, int q_pad, int gap_reduce,
    const uint8_t *seq_t, const double *weights, const double *h_i,
    const double *w_i, double *d_i, double *dh_i, double *scratch_h
) {
    uint32_t caps = get_cpu_caps();
    if (caps & PLMC_CPU_AVX512) {
        return plmc_avx512_site_eval_f64(
            site_i, n_sites, n_seqs, q, q_pad, gap_reduce,
            seq_t, weights, h_i, w_i, d_i, dh_i, scratch_h
        );
    } else if (caps & PLMC_CPU_AVX2) {
        return plmc_avx2_site_eval_f64(
            site_i, n_sites, n_seqs, q, q_pad, gap_reduce,
            seq_t, weights, h_i, w_i, d_i, dh_i, scratch_h
        );
    }
    return scalar_site_eval_f64(
        site_i, n_sites, n_seqs, q, q_pad, gap_reduce,
        seq_t, weights, h_i, w_i, d_i, dh_i, scratch_h
    );
}

double plmc_cpu_site_eval_f32(
    int site_i, int n_sites, int n_seqs, int q, int q_pad, int gap_reduce,
    const uint8_t *seq_t, const float *weights, const float *h_i,
    const float *w_i, float *d_i, float *dh_i, float *scratch_h
) {
    uint32_t caps = get_cpu_caps();
    if (caps & PLMC_CPU_AVX512) {
        return plmc_avx512_site_eval_f32(
            site_i, n_sites, n_seqs, q, q_pad, gap_reduce,
            seq_t, weights, h_i, w_i, d_i, dh_i, scratch_h
        );
    } else if (caps & PLMC_CPU_AVX2) {
        return plmc_avx2_site_eval_f32(
            site_i, n_sites, n_seqs, q, q_pad, gap_reduce,
            seq_t, weights, h_i, w_i, d_i, dh_i, scratch_h
        );
    }
    return scalar_site_eval_f32(
        site_i, n_sites, n_seqs, q, q_pad, gap_reduce,
        seq_t, weights, h_i, w_i, d_i, dh_i, scratch_h
    );
}

double plmc_cpu_dot_f64(const double *a, const double *b, size_t n) {
    uint32_t caps = get_cpu_caps();
    if (caps & PLMC_CPU_AVX512) return plmc_avx512_dot_f64(a, b, n);
    if (caps & PLMC_CPU_AVX2) return plmc_avx2_dot_f64(a, b, n);
    double acc = 0.0;
    for (size_t i = 0; i < n; ++i) acc += a[i] * b[i];
    return acc;
}

void plmc_cpu_axpy_f64(double *y, const double *x, double alpha, size_t n) {
    uint32_t caps = get_cpu_caps();
    if (caps & PLMC_CPU_AVX512) { plmc_avx512_axpy_f64(y, x, alpha, n); return; }
    if (caps & PLMC_CPU_AVX2) { plmc_avx2_axpy_f64(y, x, alpha, n); return; }
    for (size_t i = 0; i < n; ++i) y[i] += alpha * x[i];
}

void plmc_cpu_copy_axpy_f64(double *dst, const double *xp, const double *d, double step, size_t n) {
    uint32_t caps = get_cpu_caps();
    if (caps & PLMC_CPU_AVX512) { plmc_avx512_copy_axpy_f64(dst, xp, d, step, n); return; }
    if (caps & PLMC_CPU_AVX2) { plmc_avx2_copy_axpy_f64(dst, xp, d, step, n); return; }
    for (size_t i = 0; i < n; ++i) dst[i] = xp[i] + step * d[i];
}

void plmc_cpu_diff_dots_f64(
    double *s, const double *x, const double *xp,
    double *y, const double *g, const double *gp,
    size_t n, double *out_ys, double *out_yy
) {
    uint32_t caps = get_cpu_caps();
    if (caps & PLMC_CPU_AVX512) { plmc_avx512_diff_dots_f64(s, x, xp, y, g, gp, n, out_ys, out_yy); return; }
    if (caps & PLMC_CPU_AVX2) { plmc_avx2_diff_dots_f64(s, x, xp, y, g, gp, n, out_ys, out_yy); return; }
    double ys = 0.0, yy = 0.0;
    for (size_t i = 0; i < n; ++i) {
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

double plmc_cpu_dot_f32(const float *a, const float *b, size_t n) {
    uint32_t caps = get_cpu_caps();
    if (caps & PLMC_CPU_AVX512) return plmc_avx512_dot_f32(a, b, n);
    if (caps & PLMC_CPU_AVX2) return plmc_avx2_dot_f32(a, b, n);
    double acc = 0.0;
    for (size_t i = 0; i < n; ++i) acc += (double)a[i] * (double)b[i];
    return acc;
}

void plmc_cpu_axpy_f32(float *y, const float *x, float alpha, size_t n) {
    uint32_t caps = get_cpu_caps();
    if (caps & PLMC_CPU_AVX512) { plmc_avx512_axpy_f32(y, x, alpha, n); return; }
    if (caps & PLMC_CPU_AVX2) { plmc_avx2_axpy_f32(y, x, alpha, n); return; }
    for (size_t i = 0; i < n; ++i) y[i] += alpha * x[i];
}

void plmc_cpu_copy_axpy_f32(float *dst, const float *xp, const float *d, float step, size_t n) {
    uint32_t caps = get_cpu_caps();
    if (caps & PLMC_CPU_AVX512) { plmc_avx512_copy_axpy_f32(dst, xp, d, step, n); return; }
    if (caps & PLMC_CPU_AVX2) { plmc_avx2_copy_axpy_f32(dst, xp, d, step, n); return; }
    for (size_t i = 0; i < n; ++i) dst[i] = xp[i] + step * d[i];
}

void plmc_cpu_diff_dots_f32(
    float *s, const float *x, const float *xp,
    float *y, const float *g, const float *gp,
    size_t n, double *out_ys, double *out_yy
) {
    uint32_t caps = get_cpu_caps();
    if (caps & PLMC_CPU_AVX512) { plmc_avx512_diff_dots_f32(s, x, xp, y, g, gp, n, out_ys, out_yy); return; }
    if (caps & PLMC_CPU_AVX2) { plmc_avx2_diff_dots_f32(s, x, xp, y, g, gp, n, out_ys, out_yy); return; }
    double ys = 0.0, yy = 0.0;
    for (size_t i = 0; i < n; ++i) {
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
