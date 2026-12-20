# hmmer-fast

| | |
|---|---|
| **Original Tool** | [HMMER 3.4](http://hmmer.org) (`hmmsearch`, `hmmscan`, `hmmpress`) — [EddyRivasLab/hmmer](https://github.com/EddyRivasLab/hmmer), with the [Easel](https://github.com/EddyRivasLab/easel) library |
| **Original Authors** | Sean R. Eddy and the HMMER development team (Eddy/Rivas Lab, Harvard University; formerly HHMI Janelia) |
| **Paper** | Eddy SR (2011). *Accelerated Profile HMM Searches.* PLoS Comput Biol 7(10): e1002195. [doi:10.1371/journal.pcbi.1002195](https://doi.org/10.1371/journal.pcbi.1002195) |
| **Upstream License** | BSD-3-Clause (HMMER 3.4 and Easel) |

This native implementation is provided purely for convenience and runtime speed — all scientific credit belongs to the original authors 🙏. Please cite their paper!

`hmmer-fast` is a clean-room Rust + SIMD + CUDA reimplementation of HMMER 3.4 `hmmsearch` and
`hmmscan` for protein profile HMMs, plus `hmmpress`. It accepts the same command lines and
reproduces the hit sets, scores, E-values, biases, domain coordinates and alignments of C HMMER
3.4 exactly (details and one caveat under *Parity*). It is a single binary that links only
`libc`, `libm` and `libgcc_s`. CUDA support is loaded at run time with `dlopen`.

## Speed (Before → After vs C HMMER 3.4, same node, same `--cpu 16`)

Cohorts: **hmmsearch**: 200 Pfam-A 33.1 models against all of Swiss-Prot (575,748 sequences,
209 M residues; 115.1 M comparisons). **hmmscan**: 2,007 Swiss-Prot sequences against all of
Pfam-A 33.1 (18,259 models; 36.6 M comparisons). Wall time of the whole command; RAM is peak
resident set. *Before* is hmmer-fast 0.1.0 (fastbio v0.3.1; the GPU ran only the SSV filter), *After* is
0.2.0 (this version). Every output below is identical to serial C HMMER 3.4 (0 differing lines; see *Parity*).

```text
GPU  (Intel Xeon E5-2680 v4, AVX2, 16 threads + NVIDIA RTX A5000)
Command    C HMMER 3.4   Before            After             Speedup vs C     RAM Before -> After   GPU memory
hmmsearch  1271.8 s      154.1 s ( 8.3x)   67.8 s (18.8x)    8.3x -> 18.8x    1159 MB -> 608 MB     228 -> 488 MiB
hmmscan     719.5 s       25.6 s (28.2x)   12.6 s (57.1x)   28.2x -> 57.1x     494 MB -> 391 MB     210 -> 280 MiB

  throughput (After): hmmsearch 1.70 M comparisons/s, hmmscan 2.91 M comparisons/s
  CUDA 12 backend on the same GPU: hmmsearch 68.7 s, hmmscan 13.0 s (same output bytes)

CPU  (same node, --device cpu)
hmmsearch  1271.8 s      183.0 s ( 6.9x)  141.7 s ( 9.0x)                     1021 MB -> 387 MB     -
hmmscan     719.5 s       27.0 s (26.6x)   21.6 s (33.3x)                      392 MB -> 207 MB     -

CPU  (AMD EPYC 7452, AVX2, 16 threads; mean of 2 runs)
hmmsearch  1215.3 s      113.3 s (10.7x)   81.5 s (14.9x)                      978 MB -> 393 MB     -
hmmscan     788.7 s       15.1 s (52.2x)   10.8 s (73.0x)                      370 MB -> 215 MB     -
```

* **The GPU now runs the whole filter cascade** (SSV, bias, Viterbi, Forward, and Forward +
  Backward + posterior decoding for the Forward survivors), not just SSV. On `hmmsearch` the
  filter stages that took 367 + 53 + 257 + 220 CPU-thread-seconds in CPU mode take 6 + 4 + 4 +
  76 on the GPU path. What remains is domain definition on the CPU threads (stochastic trace
  ensembles and envelope rescoring, about 590 thread-seconds of the 68 s run). That stage is
  now the limit on `hmmsearch`, and it is why the GPU gain is larger on `hmmscan`, where
  domain definition is a smaller share.
* Host RAM went down in every mode. `hmmsearch` on the GPU peaks at about 610 MB, from short
  bursts while a group of hit-heavy models is open. The CPU mode stays under 400 MB.
* On the EPYC node the CPU mode on its own beats C HMMER by 14.9x (`hmmsearch`) and 73x
  (`hmmscan`). On the 2016-era Xeon GPU node, the GPU path is 2.1x (`hmmsearch`) and 1.7x
  (`hmmscan`) faster than that node's own CPU mode.
* C HMMER's `hmmsearch` used only about one core on average at `--cpu 16` in these runs (`ps`
  showed 91 % CPU on the EPYC node), so `--cpu 16` is its realistic speed on this input, not an
  under-provisioned baseline. C HMMER times are single runs from the same nodes.
* GPU numbers: Before and After measured in the same job on an otherwise idle RTX A5000 (After
  is the mean of 2 runs: 68.0/67.6 s and 12.8/12.5 s). These are shared nodes: the numbers show
  the size of the gain, not a tight confidence interval.

## Parity with C HMMER 3.4

Compared against unmodified C HMMER 3.4 output (`-o`, `--tblout`, `--domtblout`), ignoring only
the run-specific header lines (date, working directory, timings, command echo, file names):

* **5 cohorts × 3 files, identical in every configuration tested**: AVX-512, AVX2 and portable
  SIMD; 1 thread and 8/16 threads; GPU with CUDA 13 and with CUDA 12; GPU and CPU on a GPU
  node. The CUDA 13, CUDA 12 and CPU outputs are also byte-identical to each other.
  The cohorts are 4 globin models × 45 sequences, 300 models × 300 sequences, 200 Pfam-A models
  × 20,000 Swiss-Prot sequences (default thresholds and `--noali --cut_ga`) and `hmmscan` of 500
  sequences against 2,000 Pfam-A models.
* **Full-size runs** (the speed cohorts above): GPU (CUDA 13 and CUDA 12) and CPU output are
  byte-identical on all six files, and identical to single-threaded (`--cpu 1`) C HMMER 3.4
  (0 differing lines). Against 16-thread C HMMER, `--tblout`, `--domtblout` and `-o` are
  identical in every score, E-value, bias, coordinate and alignment. The only differences are
  column padding in a few queries (in `-o`, also where a long description is cut). Cause: C
  HMMER decides whether to keep a hit while the search runs, using the number of sequences seen
  so far as Z (`p7_pipeline.c`), and sizes the name column from every hit it kept, including
  ones that end up unreported, so its own output varies with thread scheduling. Two 16-thread C HMMER runs on the same input differ from each other by
  the same kind of difference (114 of 3,573,320 lines in `-o`, all description cuts). hmmer-fast
  takes the name width from the hits it keeps, which gives one stable result.
* The `.hfp` pack written by `hmmer-fast hmmpress` gives the same `hmmscan` output as the ASCII
  HMM file.

Run the parity tests yourself with the commands under *Tests* below.


## Drop-In Usage

```bash
# same syntax as HMMER 3.4
hmmsearch [options] <hmmfile> <seqdb>
hmmscan   [options] <hmmdb> <seqfile>
hmmpress  [-f] <hmmfile>              # writes <hmmfile>.hfp (binary pack for fast hmmscan)

# examples
hmmsearch --cpu 16 --tblout hits.tbl --domtblout hits.dom -E 1e-5 Pfam-A.hmm proteins.fa > hits.out
hmmscan   --cut_ga --noali --domtblout doms.tbl Pfam-A.hmm queries.fa > scan.out
```

The binary is multi-call: run it as `hmmer-fast hmmsearch ...`, or through the
`wrappers/hmmsearch`, `wrappers/hmmscan` and `wrappers/hmmpress` scripts (or symlinks with those
names). The wrappers find the binary next to themselves, in `../bin`, `../lib`, via
`$HMMER_FAST_BIN`, or on `PATH`. There are no hardcoded install paths.

Supported options: `-o`, `--tblout`, `--domtblout`, `--acc`, `--noali`, `--notextw`, `--textw`,
`-E`, `-T`, `--domE`, `--domT`, `--incE`, `--incT`, `--incdomE`, `--incdomT`, `--cut_ga`,
`--cut_nc`, `--cut_tc`, `--max`, `--F1`, `--F2`, `--F3`, `--nobias`, `--nonull2`, `-Z`, `--domZ`,
`--seed`, and `--cpu` (also `--threads` / `-threads`; `HMMER_NCPU` is honoured). hmmer-fast adds
two options of its own:

| option | meaning |
|---|---|
| `--device auto\|cuda\|cpu` | `auto` (default) uses a CUDA GPU when one is usable and falls back to CPU SIMD; `cuda` fails if none is usable; `cpu` never touches the GPU |
| `--info` | print the version, the selected CPU ISA (AVX-512 / AVX2 / portable), the thread count and the GPU backend, then exit |

`hmmscan` reads the `.hfp` pack written by `hmmer-fast hmmpress` when one is present, and the
ASCII HMM file otherwise. C HMMER's `.h3m/.h3f/.h3i/.h3p` files are not needed and are ignored.
Inputs are FASTA (plain text) and HMMER3 ASCII profile files (3/a to 3/f).

Not implemented, and rejected with an error and exit status 1 (never silently ignored): `-A`,
`--pfamtblout`, `--stall`, `--mpi`, `--tformat`/`--qformat` other than FASTA, any other option
HMMER 3.4 has that is not in the list above. Also not covered: the other HMMER programs
(`phmmer`, `jackhmmer`, `nhmmer`, `hmmbuild`, ...) and nucleotide models. Option errors are
printed to standard error as `Error: ...` (HMMER 3.4 prints `Failed to parse command line: ...`
to standard output); the exit status is the same.

## How it is fast

* **Exact, clean-room filters.** The SSV/MSV filter (8-bit) and the Viterbi filter (16-bit) use
  saturating max-plus integer arithmetic, so the result of every DP cell does not depend on the
  evaluation order. hmmer-fast evaluates them in its own layouts, not HMMER's striped layout:
  * **SSV/MSV ("diagonal-lane circular table").** Every SIMD lane follows one DP diagonal of a
    model laid out on a circular table, so each cell is one unaligned load plus a saturating
    subtract and a max. It runs 64 cells per AVX-512 instruction (32 on AVX2), and needs no lazy-F
    or striped fix-up passes.
  * **Viterbi (lane-batched).** Each 16-bit lane holds a *different target sequence*, so the
    D→D chain is computed straight down the model with no lazy-F loop. Emission lookups are
    `vpermw` (AVX-512) or 4×`vpshufb` (AVX2).

  The scores are bit-identical to HMMER's: the filter pass counts match the C pipeline
  statistics on every test cohort.
* **Reference-order float stages.** Forward/Backward, posterior decoding, domain definition,
  null2 and optimal-accuracy alignment run only on the few filter survivors (typically <1% of
  pairs). They are evaluated in the same 4-lane SSE order with the same `expf`/`logf`
  approximations and the same flush-to-zero settings as C HMMER, so every score, E-value and
  alignment matches bit for bit.
* **Threads that cannot livelock.** Work items (model × sequence range) are handed out from an
  atomic counter, and threads only ever block in `join`. `hmmsearch --cpu 8` pinned to one core
  with `taskset -c 0` completes at about single-core speed (29 s for 200 models × 20,000
  sequences). GPU and CPU stages hand work over through bounded channels and condition
  variables; nothing spins.
* **Streaming in bounded memory.** Models are processed in groups sized by a memory budget, the
  target database is streamed through a read-ahead thread, and hit lists are bounded per group.
* **GPU filter cascade.** On a GPU, every filter stage up to domain decoding runs on the
  device: SSV for all (model, sequence) pairs, then the bias filter, the Viterbi filter, the
  Forward parser, and a fused Forward + Backward + posterior-decoding kernel for the Forward
  survivors. The kernels are warp-per-comparison: one warp owns one (model, sequence) pair and
  keeps the DP row in registers; the Viterbi D→D chain is an exact max-plus warp scan, and the
  Forward/Backward serial chains are passed lane to lane in C HMMER's order, so every float
  result has the same bits as the CPU path. A kernel that cannot certify a result bit-exact (or
  a model too wide for a warp, or a target longer than 4,000 residues) flags the comparison and
  the CPU code finishes it. Between stages the host applies the P-value gates with the CPU's own
  functions, so every pass/fail decision is the CPU's.
* **GPU and CPU overlap.** While the GPU filters sequence batch *k+1*, the CPU threads run
  domain definition, null2, alignment and hit construction on the survivors of batch *k*. A
  feedback loop moves a share of the Forward/Backward work between GPU and CPU so that neither
  side waits for the other.
* **Two CUDA backends.** CUDA 13 (`sm_75`–`sm_120` + PTX) and CUDA 12 (`sm_75`–`sm_90` + PTX)
  backends are both shipped and loaded with `dlopen`. The CUDA 13 backend is tried first and
  the CUDA 12 one is the fallback for older drivers. Without a usable GPU, `--device auto`
  runs the CPU SIMD path.

On patents: HMMER's SSE filters use Farrar's striped layout. hmmer-fast's filter kernels do
not; they use the diagonal and lane-batched layouts described above. The float post-processing
stages reproduce HMMER's 4-lane order only so that the results are bit-identical, and they run
only on the small fraction of filter survivors.

## Building

```bash
cargo build --release                                                  # CPU binary (runtime AVX-512/AVX2/portable dispatch)
scripts/build_cuda.sh <outdir> /usr/local/cuda-13.x /usr/local/cuda-12.x   # optional GPU backends
scripts/stage_dist.sh <dist> <cargo_target_dir> /usr/local/cuda-13.x /usr/local/cuda-12.x
cargo test --release
```

### Tests

`cargo test --release` runs the unit and kernel tests, which need no data. The parity tests
compare against output of an unmodified C HMMER 3.4 and are `#[ignore]`d by default. To run
them, produce the reference outputs with C HMMER (`hmmsearch`/`hmmscan` with `-o`, `--tblout`,
`--domtblout`, for the same HMM and FASTA inputs) and point the tests at them:

```bash
HMMER_FAST_TEST_DATA=<dir with the .hmm/.fa inputs> HMMER_FAST_TEST_REF=<dir with C HMMER outputs> \
HMMER_FAST_TEST_OUT=<scratch dir> cargo test --release -- --ignored
```

Never build with `-C target-cpu=native`: ISA selection happens at run time, and
`HMMER_FAST_ISA=avx512|avx2|portable` overrides it for testing. The CUDA `.so` files are looked up
in `HMMER_FAST_CUDA_DIR`, next to the binary, and in `../lib` relative to it (the dist layout).

`libhmmer_fast.so` exports a small C ABI: `hmmer_fast_main(argc, argv)` (where `argv[0]` is
`hmmsearch`, `hmmscan` or `hmmpress`) and `hmmer_fast_version()`.

## License

BSD-3-Clause, like the upstream HMMER/Easel code whose algorithms this reimplements.
