#include "enzymm_cpu_kernels.h"
#include <immintrin.h>

static inline int verify_cold6_scalar(
    const float *ax, const float *ay, const float *az,
    int32_t a_res_seq, uint16_t a_chain, int chain_mode,
    int idx,
    const float *bx0, const float *by0, const float *bz0,
    const float *bx1, const float *by1, const float *bz1,
    const float *bx2, const float *by2, const float *bz2,
    const int32_t *b_res_seq,
    const uint16_t *b_chain,
    const float *lo2_9,
    const float *hi2_9
) {
    if (chain_mode == 0) {
        if (b_res_seq[idx] == a_res_seq) return 0;
    } else if (chain_mode == 1) {
        if (b_res_seq[idx] == a_res_seq || b_chain[idx] != a_chain) return 0;
    } else {
        if (b_chain[idx] == a_chain) return 0;
    }
    float dx, dy, dz, d2;
    dx = ax[0] - bx1[idx]; dy = ay[0] - by1[idx]; dz = az[0] - bz1[idx];
    d2 = dx * dx + dy * dy + dz * dz;
    if (d2 < lo2_9[1] || d2 > hi2_9[1]) return 0;

    dx = ax[0] - bx2[idx]; dy = ay[0] - by2[idx]; dz = az[0] - bz2[idx];
    d2 = dx * dx + dy * dy + dz * dz;
    if (d2 < lo2_9[2] || d2 > hi2_9[2]) return 0;

    dx = ax[1] - bx0[idx]; dy = ay[1] - by0[idx]; dz = az[1] - bz0[idx];
    d2 = dx * dx + dy * dy + dz * dz;
    if (d2 < lo2_9[3] || d2 > hi2_9[3]) return 0;

    dx = ax[1] - bx2[idx]; dy = ay[1] - by2[idx]; dz = az[1] - bz2[idx];
    d2 = dx * dx + dy * dy + dz * dz;
    if (d2 < lo2_9[5] || d2 > hi2_9[5]) return 0;

    dx = ax[2] - bx0[idx]; dy = ay[2] - by0[idx]; dz = az[2] - bz0[idx];
    d2 = dx * dx + dy * dy + dz * dz;
    if (d2 < lo2_9[6] || d2 > hi2_9[6]) return 0;

    dx = ax[2] - bx1[idx]; dy = ay[2] - by1[idx]; dz = az[2] - bz1[idx];
    d2 = dx * dx + dy * dy + dz * dz;
    if (d2 < lo2_9[7] || d2 > hi2_9[7]) return 0;

    return 1;
}

int enzymm_filter_triplets_soa_avx2(
    const float *ax, const float *ay, const float *az,
    int32_t a_res_seq, uint16_t a_chain, int chain_mode,
    int n,
    const float *bx0, const float *by0, const float *bz0,
    const float *bx1, const float *by1, const float *bz1,
    const float *bx2, const float *by2, const float *bz2,
    const int32_t *b_res_seq,
    const uint16_t *b_chain,
    const float *lo2_9,
    const float *hi2_9,
    uint32_t *out_idx
) {
    int cnt = 0;
    int j = 0;
    if (n >= 8) {
        const __m256 vax0 = _mm256_set1_ps(ax[0]);
        const __m256 vay0 = _mm256_set1_ps(ay[0]);
        const __m256 vaz0 = _mm256_set1_ps(az[0]);
        const __m256 vlo0 = _mm256_set1_ps(lo2_9[0]);
        const __m256 vhi0 = _mm256_set1_ps(hi2_9[0]);

        const __m256 vax1 = _mm256_set1_ps(ax[1]);
        const __m256 vay1 = _mm256_set1_ps(ay[1]);
        const __m256 vaz1 = _mm256_set1_ps(az[1]);
        const __m256 vlo4 = _mm256_set1_ps(lo2_9[4]);
        const __m256 vhi4 = _mm256_set1_ps(hi2_9[4]);

        const __m256 vax2 = _mm256_set1_ps(ax[2]);
        const __m256 vay2 = _mm256_set1_ps(ay[2]);
        const __m256 vaz2 = _mm256_set1_ps(az[2]);
        const __m256 vlo8 = _mm256_set1_ps(lo2_9[8]);
        const __m256 vhi8 = _mm256_set1_ps(hi2_9[8]);

        for (; j + 8 <= n; j += 8) {
            __m256 dx0 = _mm256_sub_ps(vax0, _mm256_loadu_ps(bx0 + j));
            __m256 dy0 = _mm256_sub_ps(vay0, _mm256_loadu_ps(by0 + j));
            __m256 dz0 = _mm256_sub_ps(vaz0, _mm256_loadu_ps(bz0 + j));
            __m256 d20 = _mm256_fmadd_ps(dz0, dz0, _mm256_fmadd_ps(dy0, dy0, _mm256_mul_ps(dx0, dx0)));
            __m256 ok = _mm256_and_ps(
                _mm256_cmp_ps(d20, vlo0, _CMP_GE_OQ),
                _mm256_cmp_ps(d20, vhi0, _CMP_LE_OQ)
            );
            int m = _mm256_movemask_ps(ok);
            if (!m) continue;

            __m256 dx1 = _mm256_sub_ps(vax1, _mm256_loadu_ps(bx1 + j));
            __m256 dy1 = _mm256_sub_ps(vay1, _mm256_loadu_ps(by1 + j));
            __m256 dz1 = _mm256_sub_ps(vaz1, _mm256_loadu_ps(bz1 + j));
            __m256 d21 = _mm256_fmadd_ps(dz1, dz1, _mm256_fmadd_ps(dy1, dy1, _mm256_mul_ps(dx1, dx1)));
            __m256 ok1 = _mm256_and_ps(
                _mm256_cmp_ps(d21, vlo4, _CMP_GE_OQ),
                _mm256_cmp_ps(d21, vhi4, _CMP_LE_OQ)
            );
            m &= _mm256_movemask_ps(ok1);
            if (!m) continue;

            __m256 dx2 = _mm256_sub_ps(vax2, _mm256_loadu_ps(bx2 + j));
            __m256 dy2 = _mm256_sub_ps(vay2, _mm256_loadu_ps(by2 + j));
            __m256 dz2 = _mm256_sub_ps(vaz2, _mm256_loadu_ps(bz2 + j));
            __m256 d22 = _mm256_fmadd_ps(dz2, dz2, _mm256_fmadd_ps(dy2, dy2, _mm256_mul_ps(dx2, dx2)));
            __m256 ok2 = _mm256_and_ps(
                _mm256_cmp_ps(d22, vlo8, _CMP_GE_OQ),
                _mm256_cmp_ps(d22, vhi8, _CMP_LE_OQ)
            );
            m &= _mm256_movemask_ps(ok2);

            while (m) {
                int bit = __builtin_ctz(m);
                m &= m - 1;
                int idx = j + bit;
                if (verify_cold6_scalar(
                        ax, ay, az, a_res_seq, a_chain, chain_mode, idx,
                        bx0, by0, bz0, bx1, by1, bz1, bx2, by2, bz2,
                        b_res_seq, b_chain, lo2_9, hi2_9)) {
                    out_idx[cnt++] = (uint32_t)idx;
                }
            }
        }
    }

    const float ax0 = ax[0], ay0 = ay[0], az0 = az[0];
    const float lo0 = lo2_9[0], hi0 = hi2_9[0];
    const float ax1 = ax[1], ay1 = ay[1], az1 = az[1];
    const float lo4 = lo2_9[4], hi4 = hi2_9[4];
    const float ax2 = ax[2], ay2 = ay[2], az2 = az[2];
    const float lo8 = lo2_9[8], hi8 = hi2_9[8];
    for (; j < n; ++j) {
        float dx = ax0 - bx0[j];
        float dy = ay0 - by0[j];
        float dz = az0 - bz0[j];
        float d2 = dx * dx + dy * dy + dz * dz;
        if (d2 < lo0 || d2 > hi0) continue;
        dx = ax1 - bx1[j]; dy = ay1 - by1[j]; dz = az1 - bz1[j];
        d2 = dx * dx + dy * dy + dz * dz;
        if (d2 < lo4 || d2 > hi4) continue;
        dx = ax2 - bx2[j]; dy = ay2 - by2[j]; dz = az2 - bz2[j];
        d2 = dx * dx + dy * dy + dz * dz;
        if (d2 < lo8 || d2 > hi8) continue;
        if (verify_cold6_scalar(
                ax, ay, az, a_res_seq, a_chain, chain_mode, j,
                bx0, by0, bz0, bx1, by1, bz1, bx2, by2, bz2,
                b_res_seq, b_chain, lo2_9, hi2_9)) {
            out_idx[cnt++] = (uint32_t)j;
        }
    }
    return cnt;
}
