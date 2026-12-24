#include "ufasta_simd.h"

#if defined(__x86_64__) || defined(_M_X64)
static uint64_t read_xcr0(void) {
    uint32_t eax, edx;
    __asm__ volatile("xgetbv" : "=a"(eax), "=d"(edx) : "c"(0));
    return ((uint64_t)edx << 32) | eax;
}

static void do_cpuid(uint32_t leaf, uint32_t subleaf, uint32_t out[4]) {
    __asm__ volatile("cpuid"
                     : "=a"(out[0]), "=b"(out[1]), "=c"(out[2]), "=d"(out[3])
                     : "a"(leaf), "c"(subleaf));
}

static int cpu_has_avx2(void) {
    uint32_t r[4];
    do_cpuid(0, 0, r);
    if (r[0] < 7) return 0;
    do_cpuid(1, 0, r);
    if (!((r[2] >> 27) & 1u) || !((r[2] >> 28) & 1u)) return 0;
    uint64_t xcr0 = read_xcr0();
    if ((xcr0 & 0x6u) != 0x6u) return 0;
    do_cpuid(7, 0, r);
    return (r[1] >> 5) & 1u;
}

static int cpu_has_avx512(void) {
    if (!cpu_has_avx2()) return 0;
    uint64_t xcr0 = read_xcr0();
    if ((xcr0 & 0xE6u) != 0xE6u) return 0;
    uint32_t r[4];
    do_cpuid(7, 0, r);
    /* AVX512F (bit 16), AVX512BW (bit 30), AVX512VL (bit 31) */
    uint32_t ebx = r[1];
    return ((ebx >> 16) & 1u) && ((ebx >> 30) & 1u) && ((ebx >> 31) & 1u);
}
#endif

static int g_active_id = UFASTA_SIMD_SCALAR;

static size_t (*g_find_byte)(const uint8_t *, size_t, uint8_t) = ufasta_find_byte_scalar;
static uint64_t (*g_count_byte)(const uint8_t *, size_t, uint8_t) = ufasta_count_byte_scalar;
static size_t (*g_copy_strip_nl)(const uint8_t *, size_t, uint8_t *) = ufasta_copy_strip_nl_scalar;
static size_t (*g_copy_strip_ws)(const uint8_t *, size_t, uint8_t *) = ufasta_copy_strip_ws_scalar;
static size_t (*g_copy_strip_nl_case)(const uint8_t *, size_t, uint8_t *, int, int) = ufasta_copy_strip_nl_case_scalar;
static void (*g_revcomp_bytes)(const uint8_t *, size_t, uint8_t *) = ufasta_revcomp_bytes_scalar;

int ufasta_simd_init(int requested_mode) {
    int id = UFASTA_SIMD_SCALAR;
#if defined(__x86_64__) || defined(_M_X64)
    int has_avx2 = cpu_has_avx2();
    int has_avx512 = cpu_has_avx512();
    if (requested_mode == 1) {
        id = UFASTA_SIMD_SCALAR;
    } else if (requested_mode == 2) {
        id = has_avx2 ? UFASTA_SIMD_AVX2 : UFASTA_SIMD_SCALAR;
    } else if (requested_mode == 3) {
        id = has_avx512 ? UFASTA_SIMD_AVX512 : (has_avx2 ? UFASTA_SIMD_AVX2 : UFASTA_SIMD_SCALAR);
    } else {
        id = has_avx512 ? UFASTA_SIMD_AVX512 : (has_avx2 ? UFASTA_SIMD_AVX2 : UFASTA_SIMD_SCALAR);
    }
#else
    (void)requested_mode;
#endif
    g_active_id = id;
    if (id == UFASTA_SIMD_SCALAR) {
        g_find_byte = ufasta_find_byte_scalar;
        g_count_byte = ufasta_count_byte_scalar;
        g_copy_strip_nl = ufasta_copy_strip_nl_scalar;
        g_copy_strip_ws = ufasta_copy_strip_ws_scalar;
        g_copy_strip_nl_case = ufasta_copy_strip_nl_case_scalar;
        g_revcomp_bytes = ufasta_revcomp_bytes_scalar;
    }
#if defined(__x86_64__) || defined(_M_X64)
    else if (id == UFASTA_SIMD_AVX2) {
        g_find_byte = ufasta_find_byte_avx2;
        g_count_byte = ufasta_count_byte_avx2;
        g_copy_strip_nl = ufasta_copy_strip_nl_avx2;
        g_copy_strip_ws = ufasta_copy_strip_ws_avx2;
        g_copy_strip_nl_case = ufasta_copy_strip_nl_case_avx2;
        g_revcomp_bytes = ufasta_revcomp_bytes_avx2;
    } else if (id == UFASTA_SIMD_AVX512) {
        g_find_byte = ufasta_find_byte_avx512;
        g_count_byte = ufasta_count_byte_avx512;
        g_copy_strip_nl = ufasta_copy_strip_nl_avx512;
        g_copy_strip_ws = ufasta_copy_strip_ws_avx512;
        g_copy_strip_nl_case = ufasta_copy_strip_nl_case_avx512;
        g_revcomp_bytes = ufasta_revcomp_bytes_avx512;
    }
#endif
    return id;
}

int ufasta_simd_active_id(void) {
    return g_active_id;
}

const char *ufasta_simd_active_name(void) {
    switch (g_active_id) {
        case UFASTA_SIMD_AVX512: return "avx512";
        case UFASTA_SIMD_AVX2:   return "avx2";
        default:                 return "scalar";
    }
}

size_t ufasta_find_byte(const uint8_t *buf, size_t len, uint8_t needle) {
    return g_find_byte(buf, len, needle);
}

uint64_t ufasta_count_byte(const uint8_t *buf, size_t len, uint8_t needle) {
    return g_count_byte(buf, len, needle);
}

size_t ufasta_copy_strip_nl(const uint8_t *src, size_t len, uint8_t *dst) {
    return g_copy_strip_nl(src, len, dst);
}

size_t ufasta_copy_strip_ws(const uint8_t *src, size_t len, uint8_t *dst) {
    return g_copy_strip_ws(src, len, dst);
}

size_t ufasta_copy_strip_nl_case(const uint8_t *src, size_t len, uint8_t *dst, int to_upper, int strip_ws) {
    return g_copy_strip_nl_case(src, len, dst, to_upper, strip_ws);
}

void ufasta_revcomp_bytes(const uint8_t *src, size_t len, uint8_t *dst) {
    g_revcomp_bytes(src, len, dst);
}
