#include "vrna_simd.h"

int32_t vrna_min_add_i32_scalar(const int32_t *a, const int32_t *b, int len) {
    int32_t m0 = VRNA_INF, m1 = VRNA_INF, m2 = VRNA_INF, m3 = VRNA_INF;
    int k = 0;
    for (; k + 4 <= len; k += 4) {
        int32_t s0 = a[k] + b[k];
        int32_t s1 = a[k + 1] + b[k + 1];
        int32_t s2 = a[k + 2] + b[k + 2];
        int32_t s3 = a[k + 3] + b[k + 3];
        if (s0 < m0) m0 = s0;
        if (s1 < m1) m1 = s1;
        if (s2 < m2) m2 = s2;
        if (s3 < m3) m3 = s3;
    }
    int32_t best = m0 < m1 ? m0 : m1;
    int32_t b23 = m2 < m3 ? m2 : m3;
    if (b23 < best) best = b23;
    for (; k < len; ++k) {
        int32_t s = a[k] + b[k];
        if (s < best) best = s;
    }
    return best;
}

void vrna_min_add4_i32_scalar(const int32_t *a,
                              const int32_t *b0, const int32_t *b1,
                              const int32_t *b2, const int32_t *b3,
                              int len, int32_t out[4]) {
    int32_t m0 = VRNA_INF, m1 = VRNA_INF, m2 = VRNA_INF, m3 = VRNA_INF;
    for (int k = 0; k < len; ++k) {
        int32_t av = a[k];
        int32_t s0 = av + b0[k]; if (s0 < m0) m0 = s0;
        int32_t s1 = av + b1[k]; if (s1 < m1) m1 = s1;
        int32_t s2 = av + b2[k]; if (s2 < m2) m2 = s2;
        int32_t s3 = av + b3[k]; if (s3 < m3) m3 = s3;
    }
    out[0] = m0; out[1] = m1; out[2] = m2; out[3] = m3;
}

int32_t vrna_int_generic_min_i32_scalar(const int32_t *c_mmi_base,
                                        int stride,
                                        const int32_t *size_ninio_rev,
                                        int i, int j) {
    /* Generic internal loops: u1 >= 2, u2 >= 2, 6 <= u1 + u2 <= 30, q - p >= 4 */
    int span = j - i;
    int max_u_sum = span - 6; /* p - q >= -4 => (i+1+u1) + 4 <= j-1-u2 => u1+u2 <= span - 6 */
    if (max_u_sum > 30) max_u_sum = 30;
    if (max_u_sum < 6) return VRNA_INF;

    int u1_max = max_u_sum - 2;
    if (u1_max > 28) u1_max = 28;

    int32_t best = VRNA_INF;
    for (int u1 = 2; u1 <= u1_max; ++u1) {
        int p = i + 1 + u1;
        int u2_min = (u1 == 2) ? 4 : (u1 == 3 ? 3 : 2);
        int u2_max = max_u_sum - u1;
        if (u2_max < u2_min) continue;
        /* q runs from q_lo = j - 1 - u2_max to q_hi = j - 1 - u2_min (inclusive) */
        int q_lo = j - 1 - u2_max;
        int count = u2_max - u2_min + 1;
        const int32_t *cp = c_mmi_base + (size_t)p * (size_t)stride + q_lo;
        /* size_ninio_rev[u1 * 32 + (30 - u2)] = internal[u1 + u2] + ninio(|u1 - u2|) */
        const int32_t *sn = size_ninio_rev + u1 * 32 + (30 - u2_max);
        for (int t = 0; t < count; ++t) {
            int32_t v = cp[t] + sn[t];
            if (v < best) best = v;
        }
    }
    return best;
}

double vrna_dot_f64_scalar(const double *a, const double *b, int len) {
    double acc[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    int k = 0;
    for (; k + 8 <= len; k += 8) {
        acc[0] = acc[0] + (a[k + 0] * b[k + 0]);
        acc[1] = acc[1] + (a[k + 1] * b[k + 1]);
        acc[2] = acc[2] + (a[k + 2] * b[k + 2]);
        acc[3] = acc[3] + (a[k + 3] * b[k + 3]);
        acc[4] = acc[4] + (a[k + 4] * b[k + 4]);
        acc[5] = acc[5] + (a[k + 5] * b[k + 5]);
        acc[6] = acc[6] + (a[k + 6] * b[k + 6]);
        acc[7] = acc[7] + (a[k + 7] * b[k + 7]);
    }
    double tail = 0.0;
    for (; k < len; ++k) {
        tail = tail + (a[k] * b[k]);
    }
    double s04 = acc[0] + acc[4];
    double s15 = acc[1] + acc[5];
    double s26 = acc[2] + acc[6];
    double s37 = acc[3] + acc[7];
    double even = s04 + s26;
    double odd  = s15 + s37;
    return (even + odd) + tail;
}
