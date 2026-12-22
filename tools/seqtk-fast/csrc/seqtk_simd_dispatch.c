#include "seqtk_simd.h"
#include <stdatomic.h>

static atomic_int g_simd_level = -1;

static inline int detect_level(void) {
    int lvl = atomic_load_explicit(&g_simd_level, memory_order_relaxed);
    if (__builtin_expect(lvl >= 0, 1)) return lvl;
#if defined(__x86_64__)
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx512f") &&
        __builtin_cpu_supports("avx512bw") &&
        __builtin_cpu_supports("avx512vl")) {
        lvl = 2;
    } else if (__builtin_cpu_supports("avx2")) {
        lvl = 1;
    } else {
        lvl = 0;
    }
#else
    lvl = 0;
#endif
    atomic_store_explicit(&g_simd_level, lvl, memory_order_relaxed);
    return lvl;
}

int seqtk_simd_level(void) {
    return detect_level();
}

const char *seqtk_simd_name(void) {
    switch (detect_level()) {
        case 2: return "avx512";
        case 1: return "avx2";
        default: return "scalar";
    }
}

void seqtk_revcomp_copy(const uint8_t *src, uint8_t *dst, size_t len) {
#if defined(__x86_64__)
    int lvl = detect_level();
    if (lvl == 2) { seqtk_revcomp_copy_avx512(src, dst, len); return; }
    if (lvl == 1) { seqtk_revcomp_copy_avx2(src, dst, len); return; }
#endif
    seqtk_revcomp_copy_scalar(src, dst, len);
}

void seqtk_revcomp_inplace(uint8_t *seq, size_t len) {
#if defined(__x86_64__)
    int lvl = detect_level();
    if (lvl == 2) { seqtk_revcomp_inplace_avx512(seq, len); return; }
    if (lvl == 1) { seqtk_revcomp_inplace_avx2(seq, len); return; }
#endif
    seqtk_revcomp_inplace_scalar(seq, len);
}

void seqtk_reverse_copy(const uint8_t *src, uint8_t *dst, size_t len) {
#if defined(__x86_64__)
    int lvl = detect_level();
    if (lvl == 2) { seqtk_reverse_copy_avx512(src, dst, len); return; }
    if (lvl == 1) { seqtk_reverse_copy_avx2(src, dst, len); return; }
#endif
    seqtk_reverse_copy_scalar(src, dst, len);
}

void seqtk_reverse_inplace(uint8_t *buf, size_t len) {
#if defined(__x86_64__)
    int lvl = detect_level();
    if (lvl == 2) { seqtk_reverse_inplace_avx512(buf, len); return; }
    if (lvl == 1) { seqtk_reverse_inplace_avx2(buf, len); return; }
#endif
    seqtk_reverse_inplace_scalar(buf, len);
}

void seqtk_comp_counts(const uint8_t *seq, size_t len, uint8_t prev_b,
                       uint8_t next_b, int upper_only, int64_t cnt[11]) {
#if defined(__x86_64__)
    int lvl = detect_level();
    if (lvl == 2) { seqtk_comp_counts_avx512(seq, len, prev_b, next_b, upper_only, cnt); return; }
    if (lvl == 1) { seqtk_comp_counts_avx2(seq, len, prev_b, next_b, upper_only, cnt); return; }
#endif
    seqtk_comp_counts_scalar(seq, len, prev_b, next_b, upper_only, cnt);
}

void seqtk_qual_mask(uint8_t *seq, const uint8_t *qual, size_t len,
                     int qual_thres, int max_q, uint8_t mask_chr) {
#if defined(__x86_64__)
    int lvl = detect_level();
    if (lvl == 2) { seqtk_qual_mask_avx512(seq, qual, len, qual_thres, max_q, mask_chr); return; }
    if (lvl == 1) { seqtk_qual_mask_avx2(seq, qual, len, qual_thres, max_q, mask_chr); return; }
#endif
    seqtk_qual_mask_scalar(seq, qual, len, qual_thres, max_q, mask_chr);
}

void seqtk_to_upper(uint8_t *seq, size_t len) {
#if defined(__x86_64__)
    int lvl = detect_level();
    if (lvl == 2) { seqtk_to_upper_avx512(seq, len); return; }
    if (lvl == 1) { seqtk_to_upper_avx2(seq, len); return; }
#endif
    seqtk_to_upper_scalar(seq, len);
}

void seqtk_to_upper_copy(const uint8_t *src, uint8_t *dst, size_t len) {
#if defined(__x86_64__)
    int lvl = detect_level();
    if (lvl == 2) { seqtk_to_upper_copy_avx512(src, dst, len); return; }
    if (lvl == 1) { seqtk_to_upper_copy_avx2(src, dst, len); return; }
#endif
    seqtk_to_upper_copy_scalar(src, dst, len);
}

int seqtk_has_ambig(const uint8_t *seq, size_t len) {
#if defined(__x86_64__)
    int lvl = detect_level();
    if (lvl == 2) return seqtk_has_ambig_avx512(seq, len);
    if (lvl == 1) return seqtk_has_ambig_avx2(seq, len);
#endif
    return seqtk_has_ambig_scalar(seq, len);
}

void seqtk_shift_qual(uint8_t *qual, size_t len, int8_t delta) {
#if defined(__x86_64__)
    int lvl = detect_level();
    if (lvl == 2) { seqtk_shift_qual_avx512(qual, len, delta); return; }
    if (lvl == 1) { seqtk_shift_qual_avx2(qual, len, delta); return; }
#endif
    seqtk_shift_qual_scalar(qual, len, delta);
}

int seqtk_all_qual_ge(const uint8_t *qual, size_t len, int8_t thresh) {
#if defined(__x86_64__)
    int lvl = detect_level();
    if (lvl == 2) return seqtk_all_qual_ge_avx512(qual, len, thresh);
    if (lvl == 1) return seqtk_all_qual_ge_avx2(qual, len, thresh);
#endif
    return seqtk_all_qual_ge_scalar(qual, len, thresh);
}

void seqtk_fqchk_accum_u16(const uint8_t *seq, const uint8_t *qual, size_t len,
                           uint16_t *b_pos, uint16_t *q_pos) {
#if defined(__x86_64__)
    int lvl = detect_level();
    if (lvl == 2) { seqtk_fqchk_accum_u16_avx512(seq, qual, len, b_pos, q_pos); return; }
    if (lvl == 1) { seqtk_fqchk_accum_u16_avx2(seq, qual, len, b_pos, q_pos); return; }
#endif
    seqtk_fqchk_accum_u16_scalar(seq, qual, len, b_pos, q_pos);
}

size_t seqtk_find_next_n15(const uint8_t *seq, size_t len, size_t start) {
#if defined(__x86_64__)
    int lvl = detect_level();
    if (lvl == 2) return seqtk_find_next_n15_avx512(seq, len, start);
    if (lvl == 1) return seqtk_find_next_n15_avx2(seq, len, start);
#endif
    return seqtk_find_next_n15_scalar(seq, len, start);
}

size_t seqtk_find_next_het(const uint8_t *seq, size_t len, size_t start) {
#if defined(__x86_64__)
    int lvl = detect_level();
    if (lvl == 2) return seqtk_find_next_het_avx512(seq, len, start);
    if (lvl == 1) return seqtk_find_next_het_avx2(seq, len, start);
#endif
    return seqtk_find_next_het_scalar(seq, len, start);
}

size_t seqtk_find_next_gc_hit(const uint8_t *seq, size_t len, size_t start,
                              int is_at) {
#if defined(__x86_64__)
    int lvl = detect_level();
    if (lvl == 2) return seqtk_find_next_gc_hit_avx512(seq, len, start, is_at);
    if (lvl == 1) return seqtk_find_next_gc_hit_avx2(seq, len, start, is_at);
#endif
    return seqtk_find_next_gc_hit_scalar(seq, len, start, is_at);
}
