# jackhmmer-fast

| | |
|---|---|
| **Original Tool** | [HMMER 3.4](http://hmmer.org) (`phmmer`, `jackhmmer`) — [EddyRivasLab/hmmer](https://github.com/EddyRivasLab/hmmer), with the [Easel](https://github.com/EddyRivasLab/easel) library |
| **Original Authors** | Sean R. Eddy and the HMMER development team (Eddy/Rivas Lab, Harvard University; formerly HHMI Janelia) |
| **Paper** | Eddy SR (2011). *Accelerated Profile HMM Searches.* PLoS Comput Biol 7(10): e1002195. [doi:10.1371/journal.pcbi.1002195](https://doi.org/10.1371/journal.pcbi.1002195); Eddy SR (2008). *A Probabilistic Model of Local Sequence Alignment That Simplifies Statistical Significance Estimation.* PLoS Comput Biol 4(5): e1000069. [doi:10.1371/journal.pcbi.1000069](https://doi.org/10.1371/journal.pcbi.1000069) |
| **Upstream License** | BSD-3-Clause (HMMER 3.4 and Easel) |

This native implementation is provided purely for convenience and runtime speed — all scientific credit belongs to the original authors 🙏. Please cite their papers!

`jackhmmer-fast` is a clean-room, zero-dependency pure-Rust + AVX-512/AVX2 SIMD + **optional dual CUDA 13 / CUDA 12 (`dlopen`)** drop-in acceleration of **HMMER 3.4 `phmmer` and `jackhmmer`**.

- **Pure CPU by default (`--device cpu`, 0 MiB VRAM, zero CUDA init):** Runs immediately on any x86-64 CPU with runtime ISA dispatch (`AVX-512 -> AVX2 -> portable scalar`) without touching the GPU or loading any CUDA library.
- **Optional GPU acceleration (`--device gpu` / `--gpu 1` / `--device auto`):** Dynamically loads `libjackhmmer_fast_cuda.so` (CUDA 13: `sm_75`–`sm_120` + PTX) or `libjackhmmer_fast_cuda_cu12.so` (CUDA 12: `sm_75`–`sm_90` + PTX) via `dlopen`.
- **Single compact binary:** Links **only** `libc`, `libm`, and `libgcc_s` (zero external Rust crates, built-in streaming gzip/DEFLATE reader for `.fa.gz` queries and databases).
- **100% byte-exact determinism:** Every CPU thread count (`1t`, `16t`, `32t`, oversubscribed `taskset -c 0 --cpu 8`), CPU ISA (`portable`, `AVX2`, `AVX-512`), GPU architecture (`L40`, `L4`, `RTX A5000`), and CUDA runtime (`CU13`, `CU12`) produces identical SHA-256 output bytes.

## Speed vs Stock HMMER 3.4 (CPU Default vs Optional GPU)

Cohort: real enzyme protein queries (19 diverse enzyme families & 100 enzyme queries) searched against **full UniProtKB/Swiss-Prot** (575,748 sequences, 209 M residues). Wall time measured end-to-end including FASTA parsing, E-value calibration, iterative MSA/HMM construction, and tabular output.

```text
CPU Default (AMD EPYC 7452, AVX2, --device cpu, 0 MiB VRAM)
Workload                        Threads   Stock HMMER 3.4   jackhmmer-fast   Speedup   RAM Before -> After   VRAM
phmmer (19q x 575k Swiss-Prot)  --cpu 2   33.90 s           15.93 s          2.13x     37 MB -> 327 MB       0 MiB
phmmer (19q x 575k Swiss-Prot)  --cpu 16  23.21 s            4.12 s          5.63x    186 MB -> 387 MB       0 MiB
phmmer (19q x 575k Swiss-Prot)  --cpu 32  23.21 s (16t)      3.39 s          6.85x    186 MB -> 396 MB       0 MiB
phmmer (100q x 575k Swiss-Prot) --cpu 16 116.78 s           22.20 s          5.26x    282 MB -> 463 MB       0 MiB
phmmer (100q x 575k Swiss-Prot) --cpu 32 116.78 s (16t)     18.33 s          6.37x    282 MB -> 519 MB       0 MiB
jackhmmer -N 3 (19q x 575k)     --cpu 2  129.40 s           57.71 s          2.24x     86 MB -> 426 MB       0 MiB
jackhmmer -N 3 (19q x 575k)     --cpu 16  82.32 s           17.67 s          4.66x    405 MB -> 474 MB       0 MiB
jackhmmer -N 3 (19q x 575k)     --cpu 32  82.32 s (16t)     14.23 s          5.78x    405 MB -> 509 MB       0 MiB

Optional GPU (--device gpu / --gpu 1; dual CUDA 13 & CUDA 12, byte-identical to CPU)
GPU Node                 Backend  phmmer 19q x 575k   phmmer 100q x 575k  jackhmmer -N 3 19q x 575k   Peak RAM        Peak VRAM
NVIDIA L40 (142 SMs)     CU13      6.61 s (8.93x*)     37.03 s            25.92 s                     512–840 MB      594 / 736 MiB
NVIDIA L40 (142 SMs)     CU12      6.50 s (9.09x*)     39.43 s            26.12 s                     619–844 MB      594 / 736 MiB
NVIDIA L4 (58 SMs)       CU13      6.73 s              —                  26.28 s                     615–838 MB      350 / 606 MiB
NVIDIA L4 (58 SMs)       CU12      6.45 s              —                  26.48 s                     616–844 MB      350 / 606 MiB
NVIDIA RTX A5000 (64 SM) CU13      8.57 s              —                  35.18 s                     618–849 MB      368 / 704 MiB
NVIDIA RTX A5000 (64 SM) CU12      8.60 s              —                  35.36 s                     619–849 MB      368 / 704 MiB
```

*Same-node matched comparison on the `NVIDIA L40` Slurm shard (1 physical host core / 2 threads): stock `phmmer-3.4` (`59.06 s`, 53 MB RAM) -> `jackhmmer-fast` default pure-CPU (`26.08 s`, `2.26x`, 328 MB RAM, 0 MiB VRAM) -> `jackhmmer-fast --device gpu` (`6.61 s` CU13 / `6.50 s` CU12, `8.93x–9.09x` vs stock and `3.95x–4.01x` vs same-node CPU).*

## v0.2.0 CPU Release (Before -> After vs v0.1.0)

Key v0.2.0 CPU improvements (pure CPU default, 0 MiB VRAM, zero `libcuda` loads):
- **3-phase decoupled filter pipeline:** Separates SSV/MSV+bias, length-sorted full-wave SIMD Viterbi (`8*W` chunks across the full batch per model), and length-matched 2-way Forward/Backward + DomainDef post-processing with LPT scheduling. Eliminates the per-range Viterbi wave underfill at high thread counts (e.g., summed Viterbi thread-time dropped `3.0x–3.4x` at 16 threads).
- **40M-residue database batching:** Cuts per-batch thread-pool barriers `4x` while maximizing SIMD wave width and cross-model LPT balance.
- **TJB lookup table & FASTA batch reserve:** Replaces repeated `ln()`/`round()` calls in `tjb_b(l)` for `l < 4096` with a 4 KiB table and reserves contiguous `dsq` capacity per read chunk in `FastaReader`.

Median of 3 end-to-end runs on AMD EPYC 7452 (AVX2, `--device cpu`, 0 MiB VRAM, UniProtKB/Swiss-Prot real enzyme queries):

```text
Workload (Swiss-Prot)           Threads   v0.1.0     v0.2.0     Speedup   Peak RSS (v0.1.0 -> v0.2.0)   Parity
phmmer (11 enzymes x 100k)      --cpu 1    4.480 s    4.460 s   1.00x      71.6 MiB ->  72.6 MiB       exact
phmmer (11 enzymes x 100k)      --cpu 8    1.050 s    0.800 s   1.31x     108.3 MiB -> 119.1 MiB       exact
phmmer (11 enzymes x 100k)      --cpu 16   0.960 s    0.550 s   1.75x     118.6 MiB -> 162.7 MiB       exact
phmmer (11 enzymes x 575k full) --cpu 8    5.680 s    3.170 s   1.79x     345.9 MiB -> 356.4 MiB       exact
phmmer (11 enzymes x 575k full) --cpu 16   4.830 s    1.990 s   2.43x     362.5 MiB -> 399.2 MiB       exact
jackhmmer -N 3 (11 enz x 100k)  --cpu 1   14.070 s   13.690 s   1.03x      91.9 MiB ->  86.7 MiB       exact
jackhmmer -N 3 (11 enz x 100k)  --cpu 8    3.530 s    2.240 s   1.58x     131.8 MiB -> 135.0 MiB       exact
jackhmmer -N 3 (11 enz x 100k)  --cpu 16   2.830 s    1.490 s   1.90x     161.3 MiB -> 184.4 MiB       exact
phmmer (8 short seqs x 100k)    --cpu 1    1.580 s    1.630 s   0.97x      66.0 MiB ->  64.8 MiB       exact
phmmer (8 short seqs x 100k)    --cpu 8    0.410 s    0.400 s   1.03x      67.0 MiB ->  66.8 MiB       exact
phmmer (8 short seqs x 100k)    --cpu 16   0.340 s    0.330 s   1.03x      64.0 MiB ->  63.8 MiB       exact
```

## v0.2.1 CPU Release (Before -> After vs v0.2.0)

Key v0.2.1 CPU + RSS improvements (pure CPU default, 0 MiB VRAM, zero `libcuda` loads, 100% public `SeqBatch` API compatibility preserved):
- **Compact flat UTF-8 `SeqBatch` arenas & direct `pread` parallel plain-FASTA DB reader (`src/seqio.rs`, `src/driver.rs`):** eliminates ~1.15M per-sequence `String` heap allocations on Swiss-Prot (`read_batch_compact`), parses `>= 2 MiB` regular plain-FASTA databases across worker threads with `EINTR` retry and fail-closed EOF/validation, and disables target-DB caching on single-group `phmmer` passes (`-2.3x` to `-5.0x` peak RSS).
- **2-row speculative fused Viterbi kernel with shared `lookup2` emission loads (`src/vit.rs`):** fuses consecutive rows `i` and `i+1` whenever `xj <= BASE_W`, halving profile transition/emission broadcasts and DP row memory traffic with lossless 1-row fallback on high-scoring hits (`-15%` Viterbi thread time).
- **2-way AVX2 + multi-threaded deterministic calibration (`src/calibrate.rs`, `src/hmmbuild.rs`, `src/driver.rs`):** scores Forward calibration pairs via `forward_parser_pair` and MSV pairs via `ssv_xe_pair`, parallelizing across idle threads when active queries `< --cpu` (`1.46x–1.76x` faster single-query `jackhmmer`/`phmmer`).
- **256-bit 2-stripe `decoding_avx2` (`src/decoding.rs`), balanced SSV tile splitting (`src/msv.rs`), and `Mode::Search` `per_seq` elimination (`src/engine.rs`).**

Median of 3 interleaved runs after warmup on an x86-64 AVX2 host (`--device cpu`, 0 MiB VRAM, full UniProtKB/Swiss-Prot 575,748 sequences & 100k slice; 100% SHA-256 byte-exact `--tblout` and `--domtblout` vs v0.2.0):

```text
Workload (Swiss-Prot)            Threads   v0.2.0(s)  v0.2.1(s)  Speedup   Peak RSS (v0.2.0 -> v0.2.1)   Parity
--------------------------------+--------+----------+----------+---------+-----------------------------+-------
phmmer (1 query x 575k full)     --cpu 16     0.950      0.546     1.74x    261.2 MiB ->  55.4 MiB       EXACT
phmmer (1 query x 575k full)     --cpu 8      0.941      0.596     1.58x    266.0 MiB ->  53.3 MiB       EXACT
phmmer (1 query x 100k)          --cpu 1      0.475      0.438     1.08x     55.0 MiB ->  50.3 MiB       EXACT
phmmer (4 queries x 575k full)   --cpu 16     1.159      1.089     1.06x    337.1 MiB -> 118.4 MiB       EXACT
phmmer (16 queries x 575k full)  --cpu 16     3.543      3.451     1.03x    402.8 MiB -> 177.2 MiB       EXACT
phmmer (16 queries x 100k)       --cpu 1     16.228     15.950     1.02x     80.2 MiB ->  73.1 MiB       EXACT
jackhmmer -N 3 (1q x 575k full)  --cpu 16     1.679      0.956     1.76x    270.7 MiB -> 235.6 MiB       EXACT
jackhmmer -N 3 (1q x 575k full)  --cpu 8      1.661      1.139     1.46x    271.8 MiB -> 237.2 MiB       EXACT
jackhmmer -N 3 (4q x 100k)       --cpu 1      6.789      6.578     1.03x     68.1 MiB ->  60.2 MiB       EXACT
jackhmmer -N 3 (4q x 100k)       --cpu 8      1.327      1.157     1.15x    107.8 MiB ->  93.9 MiB       EXACT
jackhmmer -N 3 (4q x 100k)       --cpu 16     0.998      0.799     1.25x    139.2 MiB -> 122.9 MiB       EXACT
jackhmmer -N 3 (4q x 100k port.) --cpu 8      1.643      1.539     1.07x    106.7 MiB ->  95.1 MiB       EXACT
jackhmmer -N 3 (16q x 575k full) --cpu 16    11.056     10.456     1.06x    517.1 MiB -> 480.3 MiB       EXACT
```

## Parity with Stock HMMER 3.4

Evaluated head-to-head against untouched stock `phmmer-3.4` and `jackhmmer-3.4`:

```text
Cohort                              Stock Hits   Fast Hits   Overlap   Jaccard   Recall    Precision   Exact Scores (<=0.1 bit)
phmmer (19 enzymes x 50k SProt)            241         241       241   100.00%   100.00%   100.00%     241/241 (100.00%, max diff 0.00)
phmmer domtblout (19q x 50k SProt)         439         439       439   100.00%   100.00%   100.00%     439/439 exact domain coords/scores
phmmer (19 enzymes x 575k SProt)         2,620       2,620     2,620   100.00%   100.00%   100.00%     2,620/2,620 (100.00%, max diff 0.00)
phmmer (100 enzymes x 575k SProt)       31,307      31,307    31,307   100.00%   100.00%   100.00%     31,307/31,307 (100.00%, max diff 0.00)
jackhmmer -N 3 (19q x 50k SProt)         1,223       1,212     1,202    97.49%    98.28%    99.17%     15/19 families 100.0% exact Jaccard
jackhmmer -N 3 (19q x 575k SProt)       13,158      13,618    13,020    94.65%    98.95%    95.61%     13,020/13,158 homologs recovered
```

- **Exact single-sequence calibration:** Karlin-Altschul BLOSUM62 conditional emissions, Eddy (2008) finite-length `lambda = ln(2) + 1.44 / (M * H_bits)`, fixed-lambda Gumbel MLE for MSV/Viterbi `mu`, and 2-parameter Gumbel MLE quantile-anchored exponential tail `tau` match stock HMMER 3.4 `STATS LOCAL` to 4 decimal places (`0.0000` difference).
- **Iterative rounds (2..N):** Posterior/optimal-accuracy MSA construction (preserving original query `#=GC RF` architecture), Henikoff & Henikoff (1994) position-based sequence weights normalized per non-gap residue count, entropy weighting (`--eent`, `--ere 0.59`, `--esigma 45.0`), and Sjölander et al. (1996) 9-component protein Dirichlet mixture prior (`blocks9`, plus `--plaplace` and `--pnone`).
- **Determinism:** 100% byte-identical output across `CPU 1t == CPU 16t == portable scalar == AVX2 == taskset -c 0 (--cpu 8) == L40 CU13 == L40 CU12 == L4 CU13 == L4 CU12 == A5000 CU13 == A5000 CU12 == CUDA_VISIBLE_DEVICES="" --device auto`.

## Drop-In Usage

```bash
# Identical CLI syntax to HMMER 3.4 (pure CPU by default, 0 MiB VRAM)
phmmer    --cpu 16 --tblout hits.tbl --domtblout hits.dom -A hits.sto queries.faa.gz swissprot.faa.gz > hits.out
jackhmmer -N 5 --cpu 16 --tblout hits.tbl --domtblout hits.dom --chkhmm chk --chkali chk query.faa swissprot.faa > jack.out

# Or via multi-call subcommand
jackhmmer-fast phmmer    [options] <seqfile> <seqdb>
jackhmmer-fast jackhmmer [options] <seqfile> <seqdb>

# Optional CUDA GPU acceleration (opt-in; byte-identical to CPU)
jackhmmer-fast phmmer    --device gpu --cpu 16 --tblout hits.tbl queries.faa swissprot.faa > /dev/null
jackhmmer-fast jackhmmer --gpu 1 -N 5 --cpu 16 --tblout hits.tbl queries.faa swissprot.faa > /dev/null
jackhmmer-fast jackhmmer --device auto -N 5 queries.faa swissprot.faa > jack.out
```

Supported HMMER 3.4 flags: `-N`, `-o`, `-A`, `--tblout`, `--domtblout`, `--pfamtblout`, `--chkhmm`, `--chkali`, `--acc`, `--noali`, `--notextw`, `--textw`, `--popen`, `--pextend`, `--mx` (`BLOSUM62/45/50/80/90`, `PAM30/70/250`), `--mxfile`, `-E`, `-T`, `--domE`, `--domT`, `--incE`, `--incT`, `--incdomE`, `--incdomT`, `--max`, `--F1`, `--F2`, `--F3`, `--nobias`, `--nonull2`, `--fragthresh`, `--symfrac`, `--wpb`, `--wgsc`, `--wblosum`, `--wid`, `--wnone`, `--eent`, `--eentexp`, `--eclust`, `--enone`, `--eset`, `--ere`, `--esigma`, `--eid`, `--pnone`, `--plaplace`, `--EmL`, `--EmN`, `--EvL`, `--EvN`, `--EfL`, `--EfN`, `--Eft`, `-Z`, `--domZ`, `--seed`, `--qformat fasta`, `--tformat fasta`, `--cpu` (`--threads`).

Additional device/inspection flags:
- `--device cpu|gpu|auto` (`cpu` default, 0 VRAM, zero CUDA init)
- `--gpu 0|1` (`0` default; `1` requires a usable CUDA GPU and fails closed if none is present)
- `--info` (prints build version, detected CPU ISA, thread count, and optional CUDA backend)

Environment overrides:
- `JACKHMMER_FAST_CUDA_LIB`: explicit path to `libjackhmmer_fast_cuda.so` or `libjackhmmer_fast_cuda_cu12.so`
- `JACKHMMER_FAST_CUDA_DIR`: directory searched for CUDA backend `.so` files
- `JACKHMMER_FAST_ISA`: force CPU ISA (`avx512`, `avx2`, `portable`)
- `JACKHMMER_FAST_VERBOSE=1`: log active device, ISA, threads, and backend path to stderr

## Building & Testing

```bash
cargo build --release --offline
cargo test --release --offline

# Optional dual CUDA 13 + CUDA 12 backends (static cudart, -fPIC -fvisibility=hidden)
scripts/build_cuda.sh dist/lib /usr/local/cuda-13 /usr/local/cuda-12
```
