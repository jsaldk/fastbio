/* fpocket-fast: Monte-Carlo pocket volume kernels (shared by CPU SIMD and CUDA).
 *
 * One job = one pocket. Spheres are binned into a uniform cell grid over the
 * sampling box; every sample is tested only against the spheres of its cell.
 * Sample i of a job uses a counter-based splitmix64 stream, so the hit counts
 * are identical on every backend and independent of threading.
 */
#ifndef FPF_MC_H
#define FPF_MC_H
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define FPF_MC_REPS 100

typedef struct {
    float bmin[3];
    float bmax[3];
    double lo[3];      /* grid origin (= bmin as double) */
    double cs[3];      /* cell size */
    int32_t dims[3];
    uint32_t niter;    /* samples per repetition */
    uint64_t seed;
    uint32_t cell_off; /* offset into cell_start (dims product + 1 entries) */
    uint32_t sph_off;  /* offset added to cell_start values */
    uint32_t pad[2];
} FpfMcJob;

/* Name of the selected CPU path: "avx512", "avx2" or "scalar". */
const char *fpf_cpu_path(void);
/* Force a path (0 auto, 1 scalar, 2 avx2, 3 avx512); returns the active one. */
int fpf_cpu_force(int level);

/* Count hits of one job into counts[FPF_MC_REPS] (zeroed by the caller). */
void fpf_mc_job_cpu(const FpfMcJob *job, const uint32_t *cell_start, const float *sx, const float *sy,
                    const float *sz, const float *sr2, uint32_t *counts);

/* Runtime-dispatched fused SIMD ASA per-atom evaluation (sphere point generation,
 * alpha-sphere in-pocket filter, and neighbor burial with bit-exact IEEE-754 semantics). */
void fpf_asa_atom_cpu(int n_sph, const double *sph_x, const double *sph_y, const double *sph_z,
                      double ax, double ay, double az, double rr,
                      int n_uv, const float *uv_x, const float *uv_y, const float *uv_z, const float *uv_r2,
                      int n_nb, const float *nx, const float *ny, const float *nz,
                      const double *nlim, const uint8_t *napol_flag,
                      int track_pol,
                      int *napol_out, int *npol_out, int *nnb_out);

#ifdef __cplusplus
}
#endif
#endif
