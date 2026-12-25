#include "enzymm_cpu_kernels.h"

#define ENZYMM_CPU_INITED (1u << 31)
static uint32_t g_cpu_caps = 0;

uint32_t enzymm_cpu_init(void) {
    uint32_t cur = __atomic_load_n(&g_cpu_caps, __ATOMIC_ACQUIRE);
    if (__builtin_expect((cur & ENZYMM_CPU_INITED) != 0, 1)) {
        return cur & ~ENZYMM_CPU_INITED;
    }
    uint32_t caps = 0;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) {
        caps |= ENZYMM_CPU_AVX2;
    }
    if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("fma")) {
        caps |= ENZYMM_CPU_AVX512F;
    }
#endif
    __atomic_store_n(&g_cpu_caps, caps | ENZYMM_CPU_INITED, __ATOMIC_RELEASE);
    return caps;
}

static inline int check_one(
    const float *ax, const float *ay, const float *az,
    int32_t a_res_seq, uint16_t a_chain, int chain_mode,
    int j,
    const float *bx0, const float *by0, const float *bz0,
    const float *bx1, const float *by1, const float *bz1,
    const float *bx2, const float *by2, const float *bz2,
    const int32_t *b_res_seq,
    const uint16_t *b_chain,
    const float *lo2_9,
    const float *hi2_9
) {
    if (chain_mode == 0) {
        if (b_res_seq[j] == a_res_seq) return 0;
    } else if (chain_mode == 1) {
        if (b_res_seq[j] == a_res_seq || b_chain[j] != a_chain) return 0;
    } else {
        if (b_chain[j] == a_chain) return 0;
    }
    float dx, dy, dz, d2;
    /* Check diagonal pairs first (more independent than intra-residue neighbors) */
    dx = ax[0] - bx0[j]; dy = ay[0] - by0[j]; dz = az[0] - bz0[j];
    d2 = dx * dx + dy * dy + dz * dz;
    if (d2 < lo2_9[0] || d2 > hi2_9[0]) return 0;
    /* (1, 1) */
    dx = ax[1] - bx1[j]; dy = ay[1] - by1[j]; dz = az[1] - bz1[j];
    d2 = dx * dx + dy * dy + dz * dz;
    if (d2 < lo2_9[4] || d2 > hi2_9[4]) return 0;
    /* (2, 2) */
    dx = ax[2] - bx2[j]; dy = ay[2] - by2[j]; dz = az[2] - bz2[j];
    d2 = dx * dx + dy * dy + dz * dz;
    if (d2 < lo2_9[8] || d2 > hi2_9[8]) return 0;
    /* (0, 1) */
    dx = ax[0] - bx1[j]; dy = ay[0] - by1[j]; dz = az[0] - bz1[j];
    d2 = dx * dx + dy * dy + dz * dz;
    if (d2 < lo2_9[1] || d2 > hi2_9[1]) return 0;
    /* (0, 2) */
    dx = ax[0] - bx2[j]; dy = ay[0] - by2[j]; dz = az[0] - bz2[j];
    d2 = dx * dx + dy * dy + dz * dz;
    if (d2 < lo2_9[2] || d2 > hi2_9[2]) return 0;
    /* (1, 0) */
    dx = ax[1] - bx0[j]; dy = ay[1] - by0[j]; dz = az[1] - bz0[j];
    d2 = dx * dx + dy * dy + dz * dz;
    if (d2 < lo2_9[3] || d2 > hi2_9[3]) return 0;
    /* (1, 2) */
    dx = ax[1] - bx2[j]; dy = ay[1] - by2[j]; dz = az[1] - bz2[j];
    d2 = dx * dx + dy * dy + dz * dz;
    if (d2 < lo2_9[5] || d2 > hi2_9[5]) return 0;
    /* (2, 0) */
    dx = ax[2] - bx0[j]; dy = ay[2] - by0[j]; dz = az[2] - bz0[j];
    d2 = dx * dx + dy * dy + dz * dz;
    if (d2 < lo2_9[6] || d2 > hi2_9[6]) return 0;
    /* (2, 1) */
    dx = ax[2] - bx1[j]; dy = ay[2] - by1[j]; dz = az[2] - bz1[j];
    d2 = dx * dx + dy * dy + dz * dz;
    if (d2 < lo2_9[7] || d2 > hi2_9[7]) return 0;
    return 1;
}

int enzymm_filter_triplets_soa_scalar(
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
    for (int j = 0; j < n; ++j) {
        if (check_one(ax, ay, az, a_res_seq, a_chain, chain_mode, j,
                      bx0, by0, bz0, bx1, by1, bz1, bx2, by2, bz2,
                      b_res_seq, b_chain, lo2_9, hi2_9)) {
            out_idx[cnt++] = (uint32_t)j;
        }
    }
    return cnt;
}

int enzymm_filter_triplets_soa(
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
    uint32_t caps = __atomic_load_n(&g_cpu_caps, __ATOMIC_ACQUIRE);
    if (__builtin_expect(!(caps & ENZYMM_CPU_INITED), 0)) {
        caps = enzymm_cpu_init();
    } else {
        caps &= ~ENZYMM_CPU_INITED;
    }
    if (n >= 16 && (caps & ENZYMM_CPU_AVX512F)) {
        return enzymm_filter_triplets_soa_avx512f(
            ax, ay, az, a_res_seq, a_chain, chain_mode, n,
            bx0, by0, bz0, bx1, by1, bz1, bx2, by2, bz2,
            b_res_seq, b_chain, lo2_9, hi2_9, out_idx
        );
    }
    if (n >= 8 && (caps & ENZYMM_CPU_AVX2)) {
        return enzymm_filter_triplets_soa_avx2(
            ax, ay, az, a_res_seq, a_chain, chain_mode, n,
            bx0, by0, bz0, bx1, by1, bz1, bx2, by2, bz2,
            b_res_seq, b_chain, lo2_9, hi2_9, out_idx
        );
    }
    return enzymm_filter_triplets_soa_scalar(
        ax, ay, az, a_res_seq, a_chain, chain_mode, n,
        bx0, by0, bz0, bx1, by1, bz1, bx2, by2, bz2,
        b_res_seq, b_chain, lo2_9, hi2_9, out_idx
    );
}

int enzymm_filter_triplets_indexed(
    const float *ax, const float *ay, const float *az,
    int32_t a_res_seq, uint16_t a_chain, int chain_mode,
    int n_in, const uint32_t *in_idx,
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
    for (int i = 0; i < n_in; ++i) {
        uint32_t j = in_idx[i];
        if (check_one(ax, ay, az, a_res_seq, a_chain, chain_mode, (int)j,
                      bx0, by0, bz0, bx1, by1, bz1, bx2, by2, bz2,
                      b_res_seq, b_chain, lo2_9, hi2_9)) {
            out_idx[cnt++] = j;
        }
    }
    return cnt;
}
