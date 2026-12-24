#include "gffread_simd.h"

#if defined(__x86_64__) || defined(_M_X64)
#include <cpuid.h>

static int x86_has_xsave_avx_os(void) {
    unsigned int eax, ebx, ecx, edx;
    if (!__get_cpuid(1, &eax, &ebx, &ecx, &edx)) return 0;
    if (!((ecx & (1u << 27)) && (ecx & (1u << 28)))) return 0;
    unsigned int lo, hi;
    __asm__ volatile ("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
    return (lo & 0x6u) == 0x6u;
}

static int x86_has_avx512_os(void) {
    unsigned int eax, ebx, ecx, edx;
    if (!__get_cpuid(1, &eax, &ebx, &ecx, &edx)) return 0;
    if (!(ecx & (1u << 27))) return 0;
    unsigned int lo, hi;
    __asm__ volatile ("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
    if ((lo & 0xE6u) != 0xE6u) return 0;
    if (!__get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx)) return 0;
    const unsigned int need = (1u << 16) | (1u << 30) | (1u << 31); /* F, BW, VL */
    return (ebx & need) == need;
}

static int x86_has_avx2(void) {
    if (!x86_has_xsave_avx_os()) return 0;
    unsigned int eax, ebx, ecx, edx;
    if (!__get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx)) return 0;
    return (ebx & (1u << 5)) != 0;
}

int gff_simd_detect(void) {
    if (x86_has_avx512_os()) return GFF_SIMD_AVX512;
    if (x86_has_avx2()) return GFF_SIMD_AVX2;
    return GFF_SIMD_SCALAR;
}
#else
int gff_simd_detect(void) {
    return GFF_SIMD_SCALAR;
}
#endif

int gff_simd_resolve(int requested) {
    int cap = gff_simd_detect();
    if (requested < 0) return cap;
    if (requested > cap) return cap;
    return requested;
}

size_t gff_find_newline(const uint8_t *buf, size_t len, int level) {
#if defined(__x86_64__) || defined(_M_X64)
    if (level >= GFF_SIMD_AVX512) return gff_find_newline_avx512(buf, len);
    if (level == GFF_SIMD_AVX2) return gff_find_newline_avx2(buf, len);
#else
    (void)level;
#endif
    return gff_find_newline_scalar(buf, len);
}

void gff_dna_upper_copy(const uint8_t *src, uint8_t *dst, size_t len, int level) {
#if defined(__x86_64__) || defined(_M_X64)
    if (level >= GFF_SIMD_AVX512) { gff_dna_upper_copy_avx512(src, dst, len); return; }
    if (level == GFF_SIMD_AVX2) { gff_dna_upper_copy_avx2(src, dst, len); return; }
#else
    (void)level;
#endif
    gff_dna_upper_copy_scalar(src, dst, len);
}

void gff_dna_revcomp_copy(const uint8_t *src, uint8_t *dst, size_t len, int level) {
#if defined(__x86_64__) || defined(_M_X64)
    if (level >= GFF_SIMD_AVX512) { gff_dna_revcomp_copy_avx512(src, dst, len); return; }
    if (level == GFF_SIMD_AVX2) { gff_dna_revcomp_copy_avx2(src, dst, len); return; }
#else
    (void)level;
#endif
    gff_dna_revcomp_copy_scalar(src, dst, len);
}

size_t gff_translate_codons(const uint8_t *dna, size_t dna_len, uint8_t *prot, int level) {
#if defined(__x86_64__) || defined(_M_X64)
    if (level >= GFF_SIMD_AVX512) return gff_translate_codons_avx512(dna, dna_len, prot);
    if (level == GFF_SIMD_AVX2) return gff_translate_codons_avx2(dna, dna_len, prot);
#else
    (void)level;
#endif
    return gff_translate_codons_scalar(dna, dna_len, prot);
}

size_t gff_find_stop(const uint8_t *prot, size_t len, int level) {
#if defined(__x86_64__) || defined(_M_X64)
    if (level >= GFF_SIMD_AVX512) return gff_find_stop_avx512(prot, len);
    if (level == GFF_SIMD_AVX2) return gff_find_stop_avx2(prot, len);
#else
    (void)level;
#endif
    return gff_find_stop_scalar(prot, len);
}

size_t gff_split_tabs(const uint8_t *line, size_t len, size_t *out_starts, size_t *out_lens, size_t max_fields, int level) {
#if defined(__x86_64__) || defined(_M_X64)
    if (level >= GFF_SIMD_AVX512) return gff_split_tabs_avx512(line, len, out_starts, out_lens, max_fields);
    if (level == GFF_SIMD_AVX2) return gff_split_tabs_avx2(line, len, out_starts, out_lens, max_fields);
#else
    (void)level;
#endif
    return gff_split_tabs_scalar(line, len, out_starts, out_lens, max_fields);
}
