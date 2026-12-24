#ifndef UFASTA_SIMD_H
#define UFASTA_SIMD_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* SIMD backend IDs */
#define UFASTA_SIMD_SCALAR 0
#define UFASTA_SIMD_AVX2   1
#define UFASTA_SIMD_AVX512 2

/* Runtime selection: 0=auto, 1=scalar, 2=avx2, 3=avx512 */
int ufasta_simd_init(int requested_mode);
int ufasta_simd_active_id(void);
const char *ufasta_simd_active_name(void);

/* Zero-copy POSIX mmap + writev helpers */
int ufasta_mmap_file(const char *path, const uint8_t **out_ptr, size_t *out_len);
void ufasta_munmap_file(const uint8_t *ptr, size_t len);
int ufasta_writev_all(int fd, const uint8_t *const *ptrs, const size_t *lens, size_t count);

/* Core kernels (dispatched) */
size_t ufasta_find_byte(const uint8_t *buf, size_t len, uint8_t needle);
uint64_t ufasta_count_byte(const uint8_t *buf, size_t len, uint8_t needle);
size_t ufasta_copy_strip_nl(const uint8_t *src, size_t len, uint8_t *dst);
size_t ufasta_copy_strip_ws(const uint8_t *src, size_t len, uint8_t *dst);
size_t ufasta_copy_strip_nl_case(const uint8_t *src, size_t len, uint8_t *dst, int to_upper, int strip_ws);
void ufasta_revcomp_bytes(const uint8_t *src, size_t len, uint8_t *dst);

/* Backend implementations: scalar */
size_t ufasta_find_byte_scalar(const uint8_t *buf, size_t len, uint8_t needle);
uint64_t ufasta_count_byte_scalar(const uint8_t *buf, size_t len, uint8_t needle);
size_t ufasta_copy_strip_nl_scalar(const uint8_t *src, size_t len, uint8_t *dst);
size_t ufasta_copy_strip_ws_scalar(const uint8_t *src, size_t len, uint8_t *dst);
size_t ufasta_copy_strip_nl_case_scalar(const uint8_t *src, size_t len, uint8_t *dst, int to_upper, int strip_ws);
void ufasta_revcomp_bytes_scalar(const uint8_t *src, size_t len, uint8_t *dst);

/* Shared complement lookup table (256 bytes) */
extern const uint8_t ufasta_comp_lut[256];

#if defined(__x86_64__) || defined(_M_X64)
/* Backend implementations: AVX2 */
size_t ufasta_find_byte_avx2(const uint8_t *buf, size_t len, uint8_t needle);
uint64_t ufasta_count_byte_avx2(const uint8_t *buf, size_t len, uint8_t needle);
size_t ufasta_copy_strip_nl_avx2(const uint8_t *src, size_t len, uint8_t *dst);
size_t ufasta_copy_strip_ws_avx2(const uint8_t *src, size_t len, uint8_t *dst);
size_t ufasta_copy_strip_nl_case_avx2(const uint8_t *src, size_t len, uint8_t *dst, int to_upper, int strip_ws);
void ufasta_revcomp_bytes_avx2(const uint8_t *src, size_t len, uint8_t *dst);

/* Backend implementations: AVX-512F/BW/VL */
size_t ufasta_find_byte_avx512(const uint8_t *buf, size_t len, uint8_t needle);
uint64_t ufasta_count_byte_avx512(const uint8_t *buf, size_t len, uint8_t needle);
size_t ufasta_copy_strip_nl_avx512(const uint8_t *src, size_t len, uint8_t *dst);
size_t ufasta_copy_strip_ws_avx512(const uint8_t *src, size_t len, uint8_t *dst);
size_t ufasta_copy_strip_nl_case_avx512(const uint8_t *src, size_t len, uint8_t *dst, int to_upper, int strip_ws);
void ufasta_revcomp_bytes_avx512(const uint8_t *src, size_t len, uint8_t *dst);
#endif

#ifdef __cplusplus
}
#endif

#endif /* UFASTA_SIMD_H */
