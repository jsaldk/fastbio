#include "simd_kernels.h"

#include <math.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>

#ifdef AF_HAVE_X86_SIMD
#include <cpuid.h>
#endif

static atomic_int g_simd_level = -1;

static int detect_hw_simd(void) {
#ifdef AF_HAVE_X86_SIMD
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (!__get_cpuid(0, &eax, &ebx, &ecx, &edx)) {
        return AF_SIMD_SCALAR;
    }
    if (eax < 7) {
        return AF_SIMD_SCALAR;
    }
    __get_cpuid(1, &eax, &ebx, &ecx, &edx);
    int has_osxsave = (ecx & (1u << 27)) != 0;
    int has_avx     = (ecx & (1u << 28)) != 0;
    if (!has_osxsave || !has_avx) {
        return AF_SIMD_SCALAR;
    }
    unsigned int xcr0_lo = 0, xcr0_hi = 0;
    __asm__ __volatile__("xgetbv" : "=a"(xcr0_lo), "=d"(xcr0_hi) : "c"(0));
    int os_ymm = (xcr0_lo & 0x6u) == 0x6u;
    int os_zmm = (xcr0_lo & 0xE6u) == 0xE6u;

    __get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx);
    int has_avx2     = (ebx & (1u << 5)) != 0;
    int has_avx512f  = (ebx & (1u << 16)) != 0;
    int has_avx512bw = (ebx & (1u << 30)) != 0;

    if (os_zmm && has_avx512f && has_avx512bw) {
        return AF_SIMD_AVX512;
    }
    if (os_ymm && has_avx2) {
        return AF_SIMD_AVX2;
    }
#endif
    return AF_SIMD_SCALAR;
}

int af_simd_level(void) {
    int lvl = atomic_load_explicit(&g_simd_level, memory_order_acquire);
    if (lvl >= 0) {
        return lvl;
    }
    int hw = detect_hw_simd();
    const char *env = getenv("ARAGORN_SIMD");
    if (env != NULL && env[0] != '\0') {
        if (strcmp(env, "scalar") == 0) {
            hw = AF_SIMD_SCALAR;
        } else if (strcmp(env, "avx2") == 0 && hw >= AF_SIMD_AVX2) {
            hw = AF_SIMD_AVX2;
        } else if (strcmp(env, "avx512") == 0 && hw >= AF_SIMD_AVX512) {
            hw = AF_SIMD_AVX512;
        }
    }
    atomic_store_explicit(&g_simd_level, hw, memory_order_release);
    return hw;
}

const char *af_simd_name(void) {
    switch (af_simd_level()) {
        case AF_SIMD_AVX512: return "avx512";
        case AF_SIMD_AVX2:   return "avx2";
        default:             return "scalar";
    }
}

void af_revcomp(const uint8_t *src, uint8_t *dst, size_t n) {
#ifdef AF_HAVE_X86_SIMD
    int lvl = af_simd_level();
    if (lvl == AF_SIMD_AVX512) {
        af_revcomp_avx512(src, dst, n);
        return;
    }
    if (lvl == AF_SIMD_AVX2) {
        af_revcomp_avx2(src, dst, n);
        return;
    }
#endif
    af_revcomp_scalar(src, dst, n);
}

size_t af_find_tstems(
    const uint8_t *seq,
    size_t lseq,
    size_t loffset,
    size_t roffset,
    int is_tmrna,
    uint8_t thresh1,
    double thresh2,
    uint32_t *out_pos,
    int32_t *out_stem,
    int32_t *out_loop,
    double *out_energy,
    size_t max_out
) {
    if (lseq + 8 <= roffset) {
        return 0;
    }
    size_t ss = loffset;
    size_t start = ss + 6;
    size_t sl = lseq - roffset + 8;
    if (start >= sl) {
        return 0;
    }
#ifdef AF_HAVE_X86_SIMD
    int lvl = af_simd_level();
    if (lvl == AF_SIMD_AVX512) {
        return af_find_tstems_avx512(
            seq, start, sl, ss, is_tmrna, thresh1, thresh2,
            out_pos, out_stem, out_loop, out_energy, max_out);
    }
    if (lvl == AF_SIMD_AVX2) {
        return af_find_tstems_avx2(
            seq, start, sl, ss, is_tmrna, thresh1, thresh2,
            out_pos, out_stem, out_loop, out_energy, max_out);
    }
#endif
    return af_find_tstems_scalar(
        seq, start, sl, ss, is_tmrna, thresh1, thresh2,
        out_pos, out_stem, out_loop, out_energy, max_out);
}

size_t af_find_astem5(
    const uint8_t *seq,
    size_t start,
    size_t end_incl,
    const uint8_t *astem3,
    int n3,
    uint8_t scan_thresh,
    double energy_thresh,
    uint32_t *out_pos,
    double *out_energy,
    size_t max_out
) {
#ifdef AF_HAVE_X86_SIMD
    int lvl = af_simd_level();
    if (lvl == AF_SIMD_AVX512) {
        return af_find_astem5_avx512(
            seq, start, end_incl, astem3, n3, scan_thresh, energy_thresh,
            out_pos, out_energy, max_out);
    }
    if (lvl == AF_SIMD_AVX2) {
        return af_find_astem5_avx2(
            seq, start, end_incl, astem3, n3, scan_thresh, energy_thresh,
            out_pos, out_energy, max_out);
    }
#endif
    return af_find_astem5_scalar(
        seq, start, end_incl, astem3, n3, scan_thresh, energy_thresh,
        out_pos, out_energy, max_out);
}

size_t af_find_cstem5_scored(
    const uint8_t *seq,
    size_t start,
    size_t end_excl,
    const uint8_t *cpos,
    size_t sc_c,
    double min_energy,
    uint32_t *out_pos,
    int32_t *out_stem,
    int32_t *out_loop,
    double *out_energy,
    size_t max_out
) {
    if (end_excl < start + 5) {
        return 0;
    }
    /* Maximum possible 6-bp CBEM score is 6 * 6.0 = 36.0. */
    if (min_energy > 36.0001) {
        return 0;
    }
    /*
     * Safe SIMD scan threshold: max 5-bp CBEM per scan point is 3.4 (G-T wobble),
     * plus up to +6.0 if cloop == 9 triggers 6-bp stem promotion.
     */
    uint8_t scan_thresh = 5;
    if (min_energy > 23.0) {
        int req = (int)ceil((min_energy - 6.0 - 1e-9) / 3.4);
        if (req > 10) {
            return 0;
        }
        if (req > 5) {
            scan_thresh = (uint8_t)req;
        }
    }
#ifdef AF_HAVE_X86_SIMD
    int lvl = af_simd_level();
    if (lvl == AF_SIMD_AVX512) {
        return af_find_cstem5_scored_avx512(
            seq, start, end_excl, cpos, sc_c, min_energy, scan_thresh,
            out_pos, out_stem, out_loop, out_energy, max_out);
    }
    if (lvl == AF_SIMD_AVX2) {
        return af_find_cstem5_scored_avx2(
            seq, start, end_excl, cpos, sc_c, min_energy, scan_thresh,
            out_pos, out_stem, out_loop, out_energy, max_out);
    }
#endif
    return af_find_cstem5_scored_scalar(
        seq, start, end_excl, cpos, sc_c, min_energy, scan_thresh,
        out_pos, out_stem, out_loop, out_energy, max_out);
}

size_t af_find_resume_candidates(
    const uint8_t *seq,
    size_t start,
    size_t end_excl,
    uint8_t thresh,
    uint32_t *out_pos,
    uint8_t *out_c,
    size_t max_out
) {
#ifdef AF_HAVE_X86_SIMD
    int lvl = af_simd_level();
    if (lvl == AF_SIMD_AVX512) {
        return af_find_resume_candidates_avx512(
            seq, start, end_excl, thresh, out_pos, out_c, max_out);
    }
    if (lvl == AF_SIMD_AVX2) {
        return af_find_resume_candidates_avx2(
            seq, start, end_excl, thresh, out_pos, out_c, max_out);
    }
#endif
    return af_find_resume_candidates_scalar(
        seq, start, end_excl, thresh, out_pos, out_c, max_out);
}

int af_eval_tmrna_cstem(
    const uint8_t *seq,
    size_t sa,
    size_t tpos,
    double min_c_energy,
    double *out_energy,
    int32_t *out_var,
    int32_t *out_dloop
) {
#ifdef AF_HAVE_X86_SIMD
    int lvl = af_simd_level();
    if (lvl >= AF_SIMD_AVX2) {
        return af_eval_tmrna_cstem_avx2(
            seq, sa, tpos, min_c_energy, out_energy, out_var, out_dloop);
    }
#endif
    return af_eval_tmrna_cstem_scalar(
        seq, sa, tpos, min_c_energy, out_energy, out_var, out_dloop);
}
