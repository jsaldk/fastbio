// C ABI of the dlopen-able CUDA backend of hhsuite-fast.
#ifndef HHSF_CUDA_H_
#define HHSF_CUDA_H_
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

#define HHSF_CUDA_ABI 1

// Probe: returns number of devices (<=0 on failure), fills device-0 name, runtime and driver versions.
int hhsf_cuda_probe(char* name, int name_len, int* runtime_version, int* driver_version);
// Select device and create the context. Returns 0 on success.
int hhsf_cuda_init(int device);
// ABI version of this library.
int hhsf_cuda_abi(void);
// Peak device memory used by this process' allocations (bytes) since init.
uint64_t hhsf_cuda_peak_bytes(void);

// One batch of HMM-HMM Viterbi alignments (first pass, no excluded cells).
// Layouts (all host pointers, row-major):
//   q_p  [(lq+1)*20]   query emission probabilities (row 0 unused)
//   q_tr [(lq+1)*7]    query transitions per row in order I2I,M2I,M2M,M2D,D2M,D2D,I2M (log2)
//   t_p  [rows*20], t_tr [rows*7]  templates concatenated; template k occupies rows
//        t_row_off[k] .. t_row_off[k]+t_len[k] (row 0 of each template included)
// Outputs per template: score, i2, j2 (end cell), nsteps, matched_cols and the
// backtrace path written from path_off[k]: steps 1..nsteps at path_off[k]+s
// (step 1 = last aligned pair), as i, j and state (2=MM,3=GD,4=IM,5=DG,6=MI).
// path_off capacity per template must be >= lq + t_len[k] + 2.
typedef struct {
  int lq;
  int ntemplates;
  int local;              // 1: local (Smith-Waterman like), 0: global
  float shift;
  float penalty_gap_query;
  float penalty_gap_template;
  const float* q_p;
  const float* q_tr;
  const float* t_p;
  const float* t_tr;
  const int64_t* t_row_off;
  const int* t_len;
  const int64_t* path_off;
  int64_t path_total;     // total path capacity (elements)
  int64_t t_rows_total;   // total template rows
  float* score;
  int* i2;
  int* j2;
  int* nsteps;
  int* matched_cols;
  int* path_i;
  int* path_j;
  unsigned char* path_state;
} HhsfViterbiBatch;

// Returns 0 on success, a CUDA error code otherwise (message via hhsf_cuda_last_error).
int hhsf_cuda_viterbi(const HhsfViterbiBatch* b);
const char* hhsf_cuda_last_error(void);

#ifdef __cplusplus
}
#endif
#endif
