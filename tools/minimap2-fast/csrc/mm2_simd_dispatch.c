#include "mm2_simd.h"
#include <stdlib.h>
#include <string.h>

static volatile int32_t g_detected_isa = -1;
static volatile int32_t g_forced_isa = -1;

static int32_t detect_isa(void) {
    int32_t lvl = 0;
#if defined(__x86_64__) || defined(_M_X64)
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx512f") &&
        __builtin_cpu_supports("avx512bw") &&
        __builtin_cpu_supports("avx512vl") &&
        __builtin_cpu_supports("avx512dq")) {
        lvl = 2;
    } else if (__builtin_cpu_supports("avx2")) {
        lvl = 1;
    }
#endif
    const char* env = getenv("MINIMAP2_FAST_ISA");
    if (env != NULL && env[0] != '\0') {
        if (strcmp(env, "scalar") == 0) return 0;
        if (strcmp(env, "avx2") == 0 && lvl >= 1) return 1;
        if (strcmp(env, "avx512") == 0 && lvl >= 2) return 2;
    }
    return lvl;
}

int32_t mm2_cpu_isa_level(void) {
    int32_t forced = g_forced_isa;
    if (forced >= 0) return forced;
    int32_t det = g_detected_isa;
    if (det < 0) {
        det = detect_isa();
        g_detected_isa = det;
    }
    return det;
}

void mm2_set_force_isa(int32_t level) {
    g_forced_isa = level;
}

void mm2_chain_dp(
    const uint64_t* rid_rev,
    const int32_t* x,
    const int32_t* y,
    const int32_t* w,
    int32_t n,
    const Mm2ChainParams* p,
    int32_t* out_f,
    int32_t* out_p
) {
    int32_t lvl = mm2_cpu_isa_level();
    if (lvl >= 2) {
        mm2_chain_dp_avx512(rid_rev, x, y, w, n, p, out_f, out_p);
    } else if (lvl >= 1) {
        mm2_chain_dp_avx2(rid_rev, x, y, w, n, p, out_f, out_p);
    } else {
        mm2_chain_dp_scalar(rid_rev, x, y, w, n, p, out_f, out_p);
    }
}

void mm2_ksw2_extd2(
    const uint8_t* q, int32_t qlen,
    const uint8_t* t, int32_t tlen,
    const Mm2AlignParams* p,
    int32_t* dp_buf,
    uint8_t* t_rev,
    uint8_t* tb_buf,
    uint32_t* cigar_out,
    Mm2AlignResult* res
) {
    int32_t lvl = mm2_cpu_isa_level();
    if (lvl >= 2) {
        mm2_ksw2_extd2_avx512(q, qlen, t, tlen, p, dp_buf, t_rev, tb_buf, cigar_out, res);
    } else if (lvl >= 1) {
        mm2_ksw2_extd2_avx2(q, qlen, t, tlen, p, dp_buf, t_rev, tb_buf, cigar_out, res);
    } else {
        mm2_ksw2_extd2_scalar(q, qlen, t, tlen, p, dp_buf, t_rev, tb_buf, cigar_out, res);
    }
}
