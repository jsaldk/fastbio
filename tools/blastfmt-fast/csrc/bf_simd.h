#ifndef BF_SIMD_H
#define BF_SIMD_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    uint32_t from;
    uint32_t to;
} BfInterval;

/*
 * Scans a raw FASTA sequence body slice [data, data + len) skipping ASCII whitespace
 * ('\n', '\r', ' ', '\t'). Tracks lowercase ('a'..'z') runs in 0-based sequence coords.
 *
 * State carried across chunk calls:
 *   *pos      : current 0-based sequence coordinate
 *   *in_run   : 1 if currently inside a lowercase run, 0 otherwise
 *   *run_start: start coordinate of the open run (if *in_run == 1)
 *
 * Appends completed intervals to out[0..cap) and updates *out_len.
 * If an interval would exceed cap, increments *out_len (so caller sees required count)
 * and stops writing past cap. Returns 0 on success, 1 if buffer overflowed.
 */
typedef int (*bf_scan_lower_fn)(
    const uint8_t *data,
    size_t len,
    uint32_t *pos,
    uint8_t *in_run,
    uint32_t *run_start,
    BfInterval *out,
    size_t cap,
    size_t *out_len
);

typedef size_t (*bf_find_byte_fn)(const uint8_t *data, size_t len, uint8_t needle);

/* SIMD mode constants matching Rust enum */
#define BF_SIMD_AUTO   0
#define BF_SIMD_SCALAR 1
#define BF_SIMD_AVX2   2
#define BF_SIMD_AVX512 3

int bf_simd_detect(void);
const char *bf_simd_name(int mode);

int bf_scan_lower_scalar(
    const uint8_t *data, size_t len,
    uint32_t *pos, uint8_t *in_run, uint32_t *run_start,
    BfInterval *out, size_t cap, size_t *out_len
);
int bf_scan_lower_avx2(
    const uint8_t *data, size_t len,
    uint32_t *pos, uint8_t *in_run, uint32_t *run_start,
    BfInterval *out, size_t cap, size_t *out_len
);
int bf_scan_lower_avx512(
    const uint8_t *data, size_t len,
    uint32_t *pos, uint8_t *in_run, uint32_t *run_start,
    BfInterval *out, size_t cap, size_t *out_len
);

size_t bf_find_byte_scalar(const uint8_t *data, size_t len, uint8_t needle);
size_t bf_find_byte_avx2(const uint8_t *data, size_t len, uint8_t needle);
size_t bf_find_byte_avx512(const uint8_t *data, size_t len, uint8_t needle);

int bf_scan_lower_dispatch(
    int mode,
    const uint8_t *data, size_t len,
    uint32_t *pos, uint8_t *in_run, uint32_t *run_start,
    BfInterval *out, size_t cap, size_t *out_len
);

size_t bf_find_byte_dispatch(int mode, const uint8_t *data, size_t len, uint8_t needle);

#ifdef __cplusplus
}
#endif

#endif /* BF_SIMD_H */
