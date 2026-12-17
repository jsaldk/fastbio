#include "enzymm_cpu_kernels.h"
#include <immintrin.h>

static inline int verify_cold8_scalar512(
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
    dx = ax[1] - bx1[idx]; dy = ay[1] - by1[idx]; dz = az[1] - bz1[idx];
    d2 = dx * dx + dy * dy + dz * dz;
    if (d2 < lo2_9[4] || d2 > hi2_9[4]) return 0;

    dx = ax[2] - bx2[idx]; dy = ay[2] - by2[idx]; dz = az[2] - bz2[idx];
    d2 = dx * dx + dy * dy + dz * dz;
    if (d2 < lo2_9[8] || d2 > hi2_9[8]) return 0;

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

int enzymm_filter_triplets_soa_avx512f(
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
    if (n >= 4) {
        const __m512 vax0 = _mm512_set1_ps(ax[0]);
        const __m512 vay0 = _mm512_set1_ps(ay[0]);
        const __m512 vaz0 = _mm512_set1_ps(az[0]);
        const __m512 vlo0 = _mm512_set1_ps(lo2_9[0]);
        const __m512 vhi0 = _mm512_set1_ps(hi2_9[0]);

        for (; j + 16 <= n; j += 16) {
            __m512 dx = _mm512_sub_ps(vax0, _mm512_loadu_ps(bx0 + j));
            __m512 dy = _mm512_sub_ps(vay0, _mm512_loadu_ps(by0 + j));
            __m512 dz = _mm512_sub_ps(vaz0, _mm512_loadu_ps(bz0 + j));
            __m512 d2 = _mm512_fmadd_ps(dz, dz, _mm512_fmadd_ps(dy, dy, _mm512_mul_ps(dx, dx)));
            __mmask16 ge = _mm512_cmp_ps_mask(d2, vlo0, _CMP_GE_OQ);
            uint32_t um = (uint32_t)_mm512_mask_cmp_ps_mask(ge, d2, vhi0, _CMP_LE_OQ);
            while (um) {
                int bit = __builtin_ctz(um);
                um &= um - 1;
                int idx = j + bit;
                if (verify_cold8_scalar512(
                        ax, ay, az, a_res_seq, a_chain, chain_mode, idx,
                        bx0, by0, bz0, bx1, by1, bz1, bx2, by2, bz2,
                        b_res_seq, b_chain, lo2_9, hi2_9)) {
                    out_idx[cnt++] = (uint32_t)idx;
                }
            }
        }

        int rem = n - j;
        if (rem >= 4) {
            __mmask16 km = (__mmask16)((1u << rem) - 1u);
            __m512 dx = _mm512_sub_ps(vax0, _mm512_maskz_loadu_ps(km, bx0 + j));
            __m512 dy = _mm512_sub_ps(vay0, _mm512_maskz_loadu_ps(km, by0 + j));
            __m512 dz = _mm512_sub_ps(vaz0, _mm512_maskz_loadu_ps(km, bz0 + j));
            __m512 d2 = _mm512_fmadd_ps(dz, dz, _mm512_fmadd_ps(dy, dy, _mm512_mul_ps(dx, dx)));
            __mmask16 ge = _mm512_mask_cmp_ps_mask(km, d2, vlo0, _CMP_GE_OQ);
            uint32_t um = (uint32_t)_mm512_mask_cmp_ps_mask(ge, d2, vhi0, _CMP_LE_OQ);
            while (um) {
                int bit = __builtin_ctz(um);
                um &= um - 1;
                int idx = j + bit;
                if (verify_cold8_scalar512(
                        ax, ay, az, a_res_seq, a_chain, chain_mode, idx,
                        bx0, by0, bz0, bx1, by1, bz1, bx2, by2, bz2,
                        b_res_seq, b_chain, lo2_9, hi2_9)) {
                    out_idx[cnt++] = (uint32_t)idx;
                }
            }
            return cnt;
        }
    }

    const float ax0 = ax[0], ay0 = ay[0], az0 = az[0];
    const float lo0 = lo2_9[0], hi0 = hi2_9[0];
    for (; j < n; ++j) {
        float dx = ax0 - bx0[j];
        float dy = ay0 - by0[j];
        float dz = az0 - bz0[j];
        float d2 = dx * dx + dy * dy + dz * dz;
        if (d2 < lo0 || d2 > hi0) continue;
        if (verify_cold8_scalar512(
                ax, ay, az, a_res_seq, a_chain, chain_mode, j,
                bx0, by0, bz0, bx1, by1, bz1, bx2, by2, bz2,
                b_res_seq, b_chain, lo2_9, hi2_9)) {
            out_idx[cnt++] = (uint32_t)j;
        }
    }
    return cnt;
}
