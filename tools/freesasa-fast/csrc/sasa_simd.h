#ifndef FREESASA_FAST_SIMD_H
#define FREESASA_FAST_SIMD_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ISA levels returned by freesasa_simd_isa_level() */
#define FREESASA_ISA_SCALAR  0
#define FREESASA_ISA_AVX2    1
#define FREESASA_ISA_AVX512F 2

int freesasa_simd_isa_level(void);
const char *freesasa_simd_isa_name(void);

/* Flat spatial grid view passed from Rust (read-only during compute) */
typedef struct {
    int nx, ny, nz;
    int n_atoms;
    const uint32_t *cell_start;
    const uint32_t *cell_end;
    const uint16_t *slot_cx;
    const uint16_t *slot_cy;
    const uint16_t *slot_cz;
    /* Cell-ordered f64 arrays (for exact scalar + SR borderline verification) */
    const double *sx;
    const double *sy;
    const double *sz;
    const double *sr;
    const double *sr2;
    /* Cell-ordered f32 arrays (padded with 16 sentinel entries at end) */
    const float *sx32;
    const float *sy32;
    const float *sz32;
    const float *sr32;
    const float *sr2_32;
} FreeSasaGrid;

/*
 * Shrake & Rupley chunk engine: computes SASA for sorted atom slots [start, end).
 * Sphere point arrays px/py/pz (f64) and px32/py32/pz32 (f32) must be padded to
 * a multiple of 32 elements.
 */
void freesasa_sr_chunk(
    const FreeSasaGrid *grid,
    int start,
    int end,
    int n_points,
    const double *px,
    const double *py,
    const double *pz,
    const float *px32,
    const float *py32,
    const float *pz32,
    double *out_areas,
    int isa_override
);

/*
 * Lee & Richards chunk engine: computes SASA for sorted atom slots [start, end).
 * z_unit, r_unit (f64) and z_unit32, r_unit32 (f32) have length n_slices.
 */
void freesasa_lr_chunk(
    const FreeSasaGrid *grid,
    int start,
    int end,
    int n_slices,
    const double *z_unit,
    const double *r_unit,
    const float *z_unit32,
    const float *r_unit32,
    double *out_areas,
    int isa_override
);

#ifdef __cplusplus
}
#endif

#endif /* FREESASA_FAST_SIMD_H */
