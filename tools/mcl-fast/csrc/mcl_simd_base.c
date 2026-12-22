#include "mcl_simd.h"
#include <math.h>
#include <string.h>

size_t mcl_scatter_init_f32_scalar(
    float *acc,
    uint32_t *touched,
    const uint32_t *rows,
    const float *vals,
    size_t len,
    float a)
{
    size_t nt = 0;
    for (size_t k = 0; k < len; k++) {
        float p = a * vals[k];
        uint32_t idx = rows[k];
        acc[idx] = p;
        touched[nt] = idx;
        nt += (size_t)(p > 0.0f);
    }
    return nt;
}

void mcl_scatter_add_f32_scalar(
    float *acc,
    uint32_t *touched,
    size_t *n_touched,
    const uint32_t *rows,
    const float *vals,
    size_t len,
    float a)
{
    size_t nt = *n_touched;
    for (size_t k = 0; k < len; k++) {
        uint32_t idx = rows[k];
        float prev = acc[idx];
        float next = prev + a * vals[k];
        acc[idx] = next;
        touched[nt] = idx;
        nt += (size_t)(prev == 0.0f && next > 0.0f);
    }
    *n_touched = nt;
}

static inline void scatter_group_w_scalar(
    float *acc,
    uint32_t *touched,
    size_t *n_touched,
    const uint32_t *rows,
    const float *vals,
    size_t len,
    const float *aw,
    size_t w)
{
    size_t nt = *n_touched;
    if (nt == 0) {
        for (size_t k = 0; k < len; k++) {
            uint32_t idx = rows[k];
            float b = vals[k];
            float *dst = acc + (size_t)idx * w;
            for (size_t l = 0; l < w; l++) {
                dst[l] = aw[l] * b;
            }
            touched[k] = idx;
        }
        *n_touched = len;
        return;
    }
    for (size_t k = 0; k < len; k++) {
        uint32_t idx = rows[k];
        float b = vals[k];
        float *dst = acc + (size_t)idx * w;
        float any = 0.0f;
        for (size_t l = 0; l < w; l++) {
            any += dst[l];
            dst[l] += aw[l] * b;
        }
        touched[nt] = idx;
        nt += (size_t)(any == 0.0f);
    }
    *n_touched = nt;
}

void mcl_scatter_group8_f32_scalar(
    float *acc8, uint32_t *touched, size_t *n_touched,
    const uint32_t *rows, const float *vals, size_t len, const float *a8)
{
    scatter_group_w_scalar(acc8, touched, n_touched, rows, vals, len, a8, 8);
}

void mcl_scatter_group16_f32_scalar(
    float *acc16, uint32_t *touched, size_t *n_touched,
    const uint32_t *rows, const float *vals, size_t len, const float *a16)
{
    scatter_group_w_scalar(acc16, touched, n_touched, rows, vals, len, a16, 16);
}

size_t mcl_extract_zero_partition_f32_scalar(
    float *acc,
    const uint32_t *touched,
    size_t m,
    float thresh,
    double pct_frac,
    uint32_t *out_idx,
    float *out_val,
    double *out_kept_mass,
    size_t *out_pruned_len)
{
    size_t front = 0;
    double mass = 0.0;
    for (size_t i = 0; i < m; i++) {
        uint32_t idx = touched[i];
        float v = acc[idx];
        if (v >= thresh) {
            out_idx[front] = idx;
            out_val[front] = v;
            front++;
            mass += (double)v;
        }
    }
    *out_kept_mass = mass;
    if (mass >= pct_frac) {
        for (size_t i = 0; i < m; i++) {
            acc[touched[i]] = 0.0f;
        }
        *out_pruned_len = 0;
    } else {
        size_t pos = front;
        for (size_t i = 0; i < m; i++) {
            uint32_t idx = touched[i];
            float v = acc[idx];
            acc[idx] = 0.0f;
            if (v < thresh && v > 0.0f) {
                out_idx[pos] = idx;
                out_val[pos] = v;
                pos++;
            }
        }
        *out_pruned_len = pos - front;
    }
    return front;
}

static inline void extract_zero_group_w_scalar(
    float *acc,
    const uint32_t *touched,
    size_t m,
    float thresh,
    double pct_frac,
    size_t lane_cap,
    uint32_t *kept_idx,
    float *kept_val,
    size_t *kept_cnt,
    double *kept_mass,
    uint32_t *pruned_idx,
    float *pruned_val,
    size_t *pruned_cnt,
    size_t w)
{
    for (size_t l = 0; l < w; l++) {
        kept_cnt[l] = 0;
        kept_mass[l] = 0.0;
        pruned_cnt[l] = 0;
    }
    for (size_t t = 0; t < m; t++) {
        uint32_t idx = touched[t];
        float *src = acc + (size_t)idx * w;
        for (size_t l = 0; l < w; l++) {
            float v = src[l];
            if (v >= thresh) {
                size_t p = l * lane_cap + kept_cnt[l]++;
                kept_idx[p] = idx;
                kept_val[p] = v;
                kept_mass[l] += (double)v;
            }
        }
    }
    unsigned int need_rec = 0;
    for (size_t l = 0; l < w; l++) {
        if (kept_mass[l] < pct_frac) need_rec |= (1u << l);
    }
    if (need_rec == 0) {
        for (size_t t = 0; t < m; t++) {
            float *src = acc + (size_t)touched[t] * w;
            memset(src, 0, w * sizeof(float));
        }
    } else {
        for (size_t t = 0; t < m; t++) {
            uint32_t idx = touched[t];
            float *src = acc + (size_t)idx * w;
            for (size_t l = 0; l < w; l++) {
                float v = src[l];
                src[l] = 0.0f;
                if (((need_rec >> l) & 1u) && v > 0.0f && v < thresh) {
                    size_t p = l * lane_cap + pruned_cnt[l]++;
                    pruned_idx[p] = idx;
                    pruned_val[p] = v;
                }
            }
        }
    }
}

void mcl_extract_zero_group8_f32_scalar(
    float *acc8, const uint32_t *touched, size_t m, float thresh, double pct_frac, size_t lane_cap,
    uint32_t *kept_idx, float *kept_val, size_t *kept_cnt, double *kept_mass,
    uint32_t *pruned_idx, float *pruned_val, size_t *pruned_cnt)
{
    extract_zero_group_w_scalar(
        acc8, touched, m, thresh, pct_frac, lane_cap,
        kept_idx, kept_val, kept_cnt, kept_mass,
        pruned_idx, pruned_val, pruned_cnt, 8);
}

void mcl_extract_zero_group16_f32_scalar(
    float *acc16, const uint32_t *touched, size_t m, float thresh, double pct_frac, size_t lane_cap,
    uint32_t *kept_idx, float *kept_val, size_t *kept_cnt, double *kept_mass,
    uint32_t *pruned_idx, float *pruned_val, size_t *pruned_cnt)
{
    extract_zero_group_w_scalar(
        acc16, touched, m, thresh, pct_frac, lane_cap,
        kept_idx, kept_val, kept_cnt, kept_mass,
        pruned_idx, pruned_val, pruned_cnt, 16);
}

void mcl_inflate_norm_f32_scalar(
    float *vals,
    size_t n,
    float infl,
    double *out_sum_sq,
    float *out_max)
{
    if (n == 0) {
        *out_sum_sq = 0.0;
        *out_max = 0.0f;
        return;
    }

    double sum = 0.0;
    if (infl == 2.0f) {
        for (size_t i = 0; i < n; i++) {
            float v = vals[i];
            v = v * v;
            vals[i] = v;
            sum += (double)v;
        }
    } else if (infl == 3.0f) {
        for (size_t i = 0; i < n; i++) {
            float v = vals[i];
            v = v * v * v;
            vals[i] = v;
            sum += (double)v;
        }
    } else if (infl == 4.0f) {
        for (size_t i = 0; i < n; i++) {
            float v = vals[i];
            float t = v * v;
            v = t * t;
            vals[i] = v;
            sum += (double)v;
        }
    } else if (infl == 1.5f) {
        for (size_t i = 0; i < n; i++) {
            float v = vals[i];
            v = v * sqrtf(v);
            vals[i] = v;
            sum += (double)v;
        }
    } else if (infl == 2.5f) {
        for (size_t i = 0; i < n; i++) {
            float v = vals[i];
            v = v * v * sqrtf(v);
            vals[i] = v;
            sum += (double)v;
        }
    } else if (infl == 1.0f) {
        for (size_t i = 0; i < n; i++) {
            sum += (double)vals[i];
        }
    } else {
        for (size_t i = 0; i < n; i++) {
            float v = powf(vals[i], infl);
            vals[i] = v;
            sum += (double)v;
        }
    }

    if (sum <= 0.0) {
        float u = (float)(1.0 / (double)n);
        for (size_t i = 0; i < n; i++) vals[i] = u;
        *out_sum_sq = (double)n * (double)u * (double)u;
        *out_max = u;
        return;
    }

    float inv = (float)(1.0 / sum);
    double sum_sq = 0.0;
    float max_v = 0.0f;
    for (size_t i = 0; i < n; i++) {
        float v = vals[i] * inv;
        vals[i] = v;
        sum_sq += (double)v * (double)v;
        if (v > max_v) max_v = v;
    }
    *out_sum_sq = sum_sq;
    *out_max = max_v;
}
