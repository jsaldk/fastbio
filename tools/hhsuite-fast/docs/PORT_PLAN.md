# hhsuite-fast port plan

Goal: a native Rust (+ SIMD + CUDA via dlopen) re-implementation of HH-suite 3.3.0
`hhsearch`, `hhblits` and `hhmake` whose output (hit ranking, Score, E-value, P-value,
Prob, alignments, `-oa3m`) is identical to upstream.

## Parity strategy

Upstream is compiled without `-ffast-math` and without FMA, so a straight port that keeps
the floating-point operation order and the C promotion rules reproduces upstream
bit-for-bit. Every stage is checked against an instrumented upstream build that dumps
its intermediate state (floats as hex bit patterns):

| dump tag          | what                                                            |
|-------------------|-----------------------------------------------------------------|
| `q_read`          | query HMM after ReadQueryFile (before NeutralizeTags)           |
| `q_prep`          | query HMM after PrepareQueryHMM (one record per search round)   |
| `q_prefilter`     | hhblits prefilter query profile (CSBlast-admix CRF pseudocounts)|
| `t_read`/`t_prep` | every template before / after PrepareTemplateHMM (altali pass 1)|
| `vit`             | each Viterbi hit (all altali passes) before P-values            |
| `hits_scored`     | hit list after sort + CalculatePvalues (+ hhblits E-values)     |
| `hits_realigned`  | hit list after MAC realignment                                  |
| `hits_final`      | hit list as printed to the .hhr                                 |
| `pre1_raw`, `pre1_kept`, `pre2_kept` | hhblits prefilter stage 1 / 2                 |

`src/hmm.rs::dump` parses these records. The harness dumps are produced by
`scripts/make_harness.sh` (not shipped).

Rules that matter for bit parity:
- C `float` -> `f32`, C `double` -> `f64`; `float x = 1.0 / s;` is a double division.
- Check which libm overload upstream calls: `objdump -dr <obj>.o | grep PLT32` shows
  `logf` vs `log`, `powf` vs `pow`, `log2f` vs `log2`.
- Keep loop and summation order. Never use `mul_add`.
- Ties: reproduce upstream sort algorithms exactly (libstdc++ `std::sort` introsort,
  upstream `List::SortList` quicksort) where tie order reaches the output.

## Module ownership

| module | upstream source | 
|---|---|
| util, params, matrices, hmm (model) | util-inl.h, hhdecl.cpp, hhmatrices.cpp, hhhmm.h |
| hhm, alignment | hhhmm.cpp (Read, WriteToFile), hhalignment.cpp, hhmake.cpp |
| pseudo, crf | hhhmm.cpp (pseudocounts, null model), cs/*, hhfunc.cpp |
| viterbi, posterior, hit | hhviterbi*.cpp, hhposteriordecoder*.cpp, hh*algorithm.cpp, hhbacktracemac.cpp, hhhit*.cpp, hhhitlist.cpp (scoring) |
| hhr, ffindex, prefilter | hhhitlist.cpp (Print*), hhfullalignment.cpp, hhhalfalignment.cpp, ffindex, hhprefilter.cpp |
| search, gpu, main | hhblits.cpp, hhsearch.cpp, CUDA backend |
